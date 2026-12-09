"""Run the replay-qualified Hygon score work split on exact serving shapes."""

from contextvars import ContextVar
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path


ARM = 'm4'
ACTIVE = ContextVar('r14_m4_active',default=False)
SAMPLE = ContextVar('r14_m4_audit_sample',default=None)
BASE = Path(__file__).parent


def enabled_in_batch(batch,mode_path):
    if mode_path is None:
        return False
    cached = getattr(batch,'_r14_native_m4_enabled',None)
    if cached is None:
        try:
            cached = ARM in Path(mode_path).read_text().strip().split('+')
        except FileNotFoundError:
            cached = False
        batch._r14_native_m4_enabled = cached
    return cached


@lru_cache(maxsize=1)
def load():
    owner = ct.CDLL(str(BASE/'m4_native_score.so'))
    launch = owner.m4_launch
    launch.argtypes = [ct.c_void_p]*7 + [ct.c_int]*4 + [ct.c_size_t]
    launch.restype = ct.c_int
    return launch


@lru_cache(maxsize=1)
def selection():
    data = json.loads((BASE/'m4-native-scopes.json').read_text())
    return {(r['layer'],r['key_rows'],r['query_rows']):r['splits'] for r in data}


@lru_cache(maxsize=1)
def served_widths():
    return {(layer,(keys+3)//4*4,rows) for layer,keys,rows in selection()}


def invoke(q, k, scales, weights, start, stop, out, splits):
    import torch

    pointers = [x.data_ptr() for x in (q,k,scales,weights,start,stop,out)]
    return load()(*pointers,q.shape[0],k.shape[0],out.shape[1],splits,
                  torch.cuda.current_stream(q.device).cuda_stream)


def run(layer, diagnostic, native, out, q, kv, weights, start, stop, width, options):
    import torch

    query, scale_q = q
    k, scales = kv
    splits = selection().get((layer,k.shape[0],query.shape[0]))
    from r14_attention_m19_live import PLAN

    plan = PLAN.get()
    if plan is not None and query.shape[0] in plan['bands']:
        splits = plan['splits']
    if splits is None or scale_q is not None or options.get('candidate_blocks') is not None:
        if diagnostic and (layer,width,query.shape[0]) in served_widths():
            print('R14_M4_MISS',layer,width,query.shape[0],k.shape[0],query.device.index,flush=True)
        return None
    tensors = (query,k,scales,weights,start,stop,out)
    if (query.dtype != torch.bfloat16 or k.dtype not in (torch.int8,torch.uint8)
            or tuple(t.dtype for t in tensors[2:]) != (torch.int32,torch.float32,torch.int32,
                                                      torch.int32,torch.float32)
            or k.shape != (k.shape[0],64) or scales.shape != (k.shape[0],)
            or query.shape != (query.shape[0],32,128) or weights.shape != query.shape[:2]
            or start.shape != stop.shape or start.shape != (query.shape[0],)
            or width != (k.shape[0]+3)//4*4 or out.shape != (query.shape[0],width)
            or not query.is_cuda or torch.cuda.is_current_stream_capturing()
            or any(not x.is_contiguous() or x.device != query.device for x in tensors)):
        if diagnostic:
            print('R14_M4_INPUT_GUARD',layer,width,query.device.index,
                  [(tuple(x.shape),str(x.dtype),tuple(x.stride())) for x in tensors],flush=True)
        return None
    error = invoke(query,k,scales,weights,start,stop,out,splits)
    if error:
        print('R14_M4_LAUNCH_FAILURE',layer,width,query.shape[0],error,flush=True)
        return None
    if diagnostic:
        count = query.shape[0]
        positions = torch.arange(16,device=query.device)
        rows = positions+count-16 if layer == 20 else positions*(count-1)//15
        lo,hi = start.index_select(0,rows),stop.index_select(0,rows)
        reference = native((query.index_select(0,rows),None),kv,weights.index_select(0,rows),
                           lo,hi,width,**options)
        actual = out.index_select(0,rows)
        valid = torch.arange(width,device=query.device)[None,:] < (hi-lo)[:,None]
        exact = torch.equal(actual.view(torch.int32)[valid],reference.view(torch.int32)[valid])
        SAMPLE.set((out.data_ptr(),rows,reference,exact))
    return out


def audit_band(scores, start, lengths, k_slots, pages, raw, topk, publish,
               publish_tail, query_lengths, segments, indexer):
    import torch

    from lightop.attention import dsv41_ragged_topk_postprocess
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2
    from sglang.srt.layers.attention.dsv4.candidate_indexer import select_candidate_blocks
    from sglang.srt.runtime_context import get_parallel
    from r14_attention_live_entry import SCORE_LAYER

    sample = SAMPLE.get()
    if sample is None:
        return
    SAMPLE.set(None)
    pointer, rows, reference, score_exact = sample
    if (pointer != scores.data_ptr() or len(segments) != 1
            or (publish is None and indexer.uses_candidates)):
        raise RuntimeError('Unexpected Indexer band shape for the M4 audit')
    offsets = start.index_select(0,rows)
    visible = lengths.index_select(0,rows)
    publication_exact = True
    if publish is not None:
        request, lc, base, lo, hi = segments[0]
        publication_base = 0 if publish_tail is None else query_lengths[request]-publish_tail[request]
        publication_first = max(lo,base+publication_base)
        if publication_first < hi:
            in_publication = rows >= publication_first-lo
            published_rows = rows[in_publication]+lo-base-publication_base
            if published_rows.numel():
                emitted = publish[request]
                if int(published_rows.max()) >= emitted.shape[0] or int(published_rows.min()) < 0:
                    raise RuntimeError(f'M4 publication rows outside compact output: {emitted.shape}')
                slab = reference[in_publication,:lc].contiguous()
                cut = visible[in_publication,None]
                slab.masked_fill_(torch.arange(lc,device=slab.device)[None,:]>=cut,-torch.inf)
                _, expected = select_candidate_blocks(slab,cut,indexer.candidate_topk_blocks,
                                                     indexer.candidate_block_size,return_block_ids=True)
                publication_exact = torch.equal(expected,emitted.index_select(0,published_rows))
                print('R14_M4_PUBLISH',SCORE_LAYER.get(),scores.shape[1],get_parallel().attn_cp_rank,
                      len(published_rows),int(publication_exact),flush=True)
                reference[in_publication,:lc] = slab
    shape = (len(rows),topk)
    picked = torch.empty(shape,device=rows.device,dtype=torch.int32)
    expected_pages = torch.empty_like(picked)
    expected_raw = None if raw is None else torch.empty_like(picked)
    topk_transform_ragged_v2(reference,visible,out_offsets=offsets,out_indices=picked)
    dsv41_ragged_topk_postprocess(reference,picked,offsets,k_slots,expected_pages,expected_raw,False)
    pages_exact = torch.equal(expected_pages,pages.index_select(0,rows))
    raw_exact = raw is None or torch.equal(expected_raw,raw.index_select(0,rows))
    rank = get_parallel().attn_cp_rank
    print('R14_M4_CHECK',SCORE_LAYER.get(),scores.shape[1],scores.shape[0],rank,
          int(score_exact),int(pages_exact),int(raw_exact),int(publication_exact),flush=True)
    return score_exact,pages_exact,raw_exact,publication_exact


def transform_backend(source):
    prefix, marker, rest = source.partition('    def _low_ratio_index_topk_chunked(\n')
    body, suffix, tail = rest.partition('\n    def ')
    anchor = '            # Release all logits views before allocating the next budget tile.\n'
    if not marker or not suffix or body.count(anchor) != 1:
        raise RuntimeError('Cannot verify the live Indexer TopK boundary')
    inserted = '''            from r14_attention_score_m4_live import SAMPLE, audit_band

            if SAMPLE.get() is not None:
                audit_band(logits, ks[rows], compress_lens[rows], k_slots, page_indices[rows, :topk],
                           None if raw_indices is None else raw_indices[rows, :topk],
                           topk, publish, publish_tail, q_lens_cpu, segments, indexer)
'''
    return prefix + marker + body.replace(anchor,inserted + anchor,1) + suffix + tail


def transform_entry(source):
    output_view = '    output = scratch.view(-1)[:q[0].shape[0]*width].view(q[0].shape[0],width)\n'
    replacements = (
        ('BACKEND = ', 'import r14_attention_score_m4_live as _m4_score\n\n\nBACKEND = '),
        ('        token = SCORE_LAYER.set(layer_id)\n',
         '        m4_token = _m4_score.ACTIVE.set(layer_id is not None and _m4_score.enabled_in_batch(forward_batch,MODE_FILE))\n'
         '        token = SCORE_LAYER.set(layer_id)\n'),
        ('            SCORE_LAYER.reset(token)\n',
         '            _m4_score.ACTIVE.reset(m4_token)\n'
         '            _m4_score.SAMPLE.set(None)\n'
         '            SCORE_LAYER.reset(token)\n'),
        (output_view,output_view+'''    if _m4_score.ACTIVE.get():
        tuned = _m4_score.run(SCORE_LAYER.get(),SCORE_AUDIT.get(),native,output,
                              q,kv,weights,start,stop,width,options)
        if tuned is not None:
            return tuned
    elif SCORE_AUDIT.get() and (SCORE_LAYER.get(),width,q[0].shape[0]) in _m4_score.served_widths():
        print('R14_M4_MODE_DISABLED',SCORE_LAYER.get(),width,q[0].shape[0],q[0].device.index,flush=True)
'''),
        ('    return source\n\n\nif __name__',
         '    return _m4_score.transform_backend(source)\n\n\nif __name__'),
    )
    for anchor,replacement in replacements:
        if source.count(anchor) != 1:
            raise RuntimeError(f'Cannot verify live M4 entry boundary {anchor!r}')
        source = source.replace(anchor,replacement,1)
    return source
