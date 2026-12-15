"""Dispatch the verified vectorized TopK in the existing ragged selector path."""

from contextvars import ContextVar
import ctypes as ct
from functools import lru_cache,wraps
import json
from pathlib import Path


BASE = Path(__file__).parent
ACTIVE = ContextVar('r14_topk_vector_mode',default=(False,False))
SAMPLE = ContextVar('r14_topk_vector_audit',default=None)


@lru_cache(maxsize=1)
def selection():
    return {(r['layer'],r['score_width'],r['query_rows']):r['threads']
            for r in json.loads((BASE/'m13-vector-scopes.json').read_text())}


@lru_cache(maxsize=2)
def launch_for(threads):
    library = ct.CDLL(str(BASE/f'm13_native_topk_{threads}.so'))
    launch = library.m8_launch
    launch.argtypes = [ct.c_void_p]*5 + [ct.c_int]*2 + [ct.c_size_t]
    launch.restype = ct.c_int
    return launch


def mode(batch,path):
    flag = getattr(batch,'_r14_m13_active',None)
    if flag is None:
        try:
            flag = path is not None and 'm13' in Path(path).read_text().strip().split('+')
        except FileNotFoundError:
            flag = False
        batch._r14_m13_active = flag
    return flag


def gate(function,path,diagnostic):
    @wraps(function)
    def invoke(backend,layer,x,q_lora,pos,forward_batch,*args,**kwargs):
        active = mode(forward_batch,path)
        token = ACTIVE.set((active,active and diagnostic(forward_batch)))
        sample = SAMPLE.set(None)
        try:
            return function(backend,layer,x,q_lora,pos,forward_batch,*args,**kwargs)
        finally:
            SAMPLE.reset(sample)
            ACTIVE.reset(token)
    return invoke


def select(native,scores,lengths,offsets,out,masked):
    import cp8_attention
    if cp8_attention.enabled and not masked and cp8_attention.vector_topk(native,scores,lengths,offsets,out):
        return
    enabled,audit = ACTIVE.get()
    if enabled:
        import torch
        from r14_attention_live_entry import SCORE_LAYER

        rows,width = scores.shape
        threads = selection().get((SCORE_LAYER.get(),width,rows))
        from r14_attention_m19_live import PLAN, launcher

        plan = PLAN.get()
        samples = 2048
        if plan is not None and rows in plan['bands']:
            threads,samples = plan['threads'],plan['samples']
        if (threads and not masked and scores.dtype == torch.float32
                and scores.is_cuda and scores.is_contiguous() and scores.data_ptr()%16 == 0
                and width%4 == 0 and lengths.shape == offsets.shape == (rows,)
                and out.shape == (rows,512)
                and all(t.dtype==torch.int32 and t.is_contiguous() and t.device==scores.device
                        for t in (lengths,offsets,out))
                and not torch.cuda.is_current_stream_capturing()):
            stream = torch.cuda.current_stream(scores.device).cuda_stream
            execute = launch_for(threads) if samples==2048 else launcher(threads,samples)
            error = execute(scores.data_ptr(),lengths.data_ptr(),offsets.data_ptr(),
                                        out.data_ptr(),None,rows,width,stream)
            if not error:
                if audit:
                    subset = torch.arange(16,device=scores.device)*(rows-1)//15
                    SAMPLE.set((scores.data_ptr(),subset))
                return
            print('R14_M13_LAUNCH_FAILURE',SCORE_LAYER.get(),width,rows,scores.device.index,error,flush=True)
    native(scores,lengths,out_offsets=offsets,out_indices=out)


def audit(native,scores,lengths,offsets,k_slots,pages,raw):
    sample = SAMPLE.get()
    if sample is None:
        return
    SAMPLE.set(None)
    import torch
    from lightop.attention import dsv41_ragged_topk_postprocess
    from r14_attention_live_entry import SCORE_LAYER
    from sglang.srt.runtime_context import get_parallel

    pointer,rows = sample
    if pointer != scores.data_ptr():
        raise RuntimeError('M13 diagnostic has a stale score band')
    slab = scores.index_select(0,rows)
    q_len = lengths.index_select(0,rows)
    start = offsets.index_select(0,rows)
    expected = torch.empty((len(rows),512),device=scores.device,dtype=torch.int32)
    selection_indices = torch.empty_like(expected)
    logical = torch.empty_like(expected) if raw is not None else None
    native(slab,q_len,out_offsets=start,out_indices=selection_indices)
    dsv41_ragged_topk_postprocess(slab,selection_indices,start,k_slots,expected,logical,False)
    exact_page = torch.equal(pages.index_select(0,rows),expected)
    exact_raw = raw is None or torch.equal(raw.index_select(0,rows),logical)
    print('R14_M13_CHECK',SCORE_LAYER.get(),scores.shape[1],scores.shape[0],
          get_parallel().attn_cp_rank,int(exact_page),int(exact_raw),flush=True)


def transform(source):
    head,mark,tail = source.partition('    def _low_ratio_index_topk_chunked(\n')
    body,boundary,rest = tail.partition('\n    def ')
    call = '''            topk_transform_ragged_v2(
                logits,
                compress_lens[rows],
                out_offsets=ks[rows],
                out_indices=selected,
            )
'''
    block = '            # Release all logits views before allocating the next budget tile.\n'
    if not mark or not boundary or body.count(call) != 1 or body.count(block) != 1:
        raise RuntimeError('Cannot locate the live ragged TopK boundary')
    body = body.replace(call,'''            from r14_attention_m13_live import select as _r14_vector_topk

            _r14_vector_topk(topk_transform_ragged_v2, logits, compress_lens[rows], ks[rows],
                             selected, indexer.uses_candidates and not indexer.is_candidate_source)
''',1)
    body = body.replace(block,'''            from r14_attention_m13_live import audit as _r14_vector_audit

            _r14_vector_audit(topk_transform_ragged_v2, logits, compress_lens[rows], ks[rows],
                              k_slots, page_indices[rows, :topk],
                              raw_indices[rows, :topk] if raw_indices is not None else None)
'''+block,1)
    return head+mark+body+boundary+rest
