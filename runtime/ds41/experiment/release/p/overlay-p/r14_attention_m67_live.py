"""Request-scoped attention preparation and selection for real PD validation."""

from contextvars import ContextVar
import ctypes as ct
from functools import cache, wraps
import json
import os
from pathlib import Path

import r14_attention_m46_live as tail


ROOT = Path(__file__).parent
NONCE = os.environ.get('SCNET_R14_ATTENTION_AUDIT', '')
DEFAULT = os.environ.get('SCNET_M67_DEFAULT') == '1'
PREFIX = f'scnet-m67-{NONCE}-'
AUDIT_PREFIX = f'r14-attention-{NONCE}-'
SOURCE = ContextVar('scnet_m67_sources', default=None)
TOPK_CHECK = ContextVar('scnet_m67_topk_check', default=None)


@cache
def plans():
    return json.loads((ROOT / 'm67-attention-plan.json').read_text())


def request(batch):
    ids = getattr(batch, 'rids', None)
    if ids is None or len(ids) != 1:
        return '', False, False
    rid = ids[0]
    audit = bool(NONCE and rid.startswith(AUDIT_PREFIX) and '-m67-audit-' in rid)
    tagged = bool(NONCE and rid.startswith(PREFIX))
    enabled = audit or (rid.startswith(PREFIX + 'trial-') if tagged else DEFAULT)
    return rid, enabled, audit


def with_sources(function):
    @wraps(function)
    def run(backend, *, layer, x, q_lora, positions, forward_batch, run_compressor, run_indexer):
        mode = request(forward_batch)
        scope = SOURCE.set((forward_batch, mode[1], mode[2]))
        try:
            return function(backend, layer=layer, x=x, q_lora=q_lora, positions=positions,
                            forward_batch=forward_batch, run_compressor=run_compressor, run_indexer=run_indexer)
        finally:
            SOURCE.reset(scope)
    return run


def with_indexer(function):
    @wraps(function)
    def run(backend, layer, x, q_lora, pos, batch, *args, **kw):
        _, enabled, _ = request(batch)
        masked = (enabled and bool(plans().get('l20_selector'))
                  and layer.layer_id == 20 and layer.compress_ratio == 1 and q_lora.shape[0] == tail.ROWS)
        state = tail.ACTIVE.set(masked)
        check = TOPK_CHECK.set(None)
        try:
            return function(backend, layer, x, q_lora, pos, batch, *args, **kw)
        finally:
            TOPK_CHECK.reset(check)
            tail.ACTIVE.reset(state)
    return run


@cache
def query_operator(size):
    from r14_m67_indexed_query_kernel import implementation

    return implementation(3, size, size // 2, 2)


def query(indexer, layer, q_lora, positions, batch):
    import torch
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4
    from sglang.srt.runtime_context import get_parallel

    rid, enabled, audit = request(batch)
    rows = q_lora.shape[0]
    stage = plans()['query'].get(f'{layer.layer_id}:{rows}')
    prefixes = batch.extend_prefix_lens_cpu
    supported = (stage is not None and q_lora.is_cuda and q_lora.dtype == torch.bfloat16
                 and q_lora.shape == (rows, 1280) and positions.shape == (rows,)
                 and indexer.index_head_dim == 128 and indexer.rope_head_dim == 64
                 and indexer.n_local_heads == 32 and not torch.cuda.is_current_stream_capturing()
                 and prefixes is not None and len(prefixes) == 1
                 and batch.forward_mode.is_context_parallel_extend())
    if rid.startswith(PREFIX) and layer.layer_id == plans()['witness_layer'] and rows == 4096:
        if prefixes is not None and len(prefixes) == 1 and int(prefixes[0]) == 0:
            if get_parallel().attn_cp_rank == 0:
                print('SCNET_M67_ROUTED', rid, int(supported and enabled), flush=True)
    if not (enabled and supported):
        return indexer.queries(q_lora, layer.freqs_cis[positions])
    projected, _ = indexer.wq_b(q_lora)
    raw = projected.view(rows, 32, 128)
    if not raw.is_contiguous() or raw.dtype != torch.bfloat16:
        return _rope_fq4(raw, layer.freqs_cis[positions], 64)
    actual = query_operator(stage)(raw, layer.freqs_cis.contiguous(), positions.contiguous())
    if audit:
        expected = _rope_fq4(raw, layer.freqs_cis[positions], 64)
        exact = expected.view(torch.int16).equal(actual.view(torch.int16))
        print('SCNET_M67_Q', int(prefixes[0]), layer.layer_id, rows, get_parallel().attn_cp_rank,
              int(exact), flush=True)
    return actual


@cache
def library(file, entry, args):
    module = ct.CDLL(str(ROOT / file))
    function = getattr(module, entry)
    function.argtypes = list(args)
    function.restype = ct.c_int
    return function


def publish_extra(pool, layer, latent, freqs, slots):
    import torch
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4
    from sglang.srt.runtime_context import get_parallel

    context = SOURCE.get()
    layer_row = (layer.layer_id, latent.shape[0])
    if (context is None or not context[1] or list(layer_row) not in plans()['extra']
            or type(pool).__name__ != 'CpCacheLayerSplitDeepSeekV4TokenToKVPool'
            or pool.get_extra_key_layout(layer.layer_id) is not KVLayout.V4 or pool.uniform_fp8
            or pool._unified_kv or not latent.is_contiguous() or latent.shape[-1] != 512
            or latent.dtype != torch.bfloat16 or not latent.is_cuda
            or getattr(pool, 'supports_fp8_rope_fq_store', False) is True
            or torch.cuda.is_current_stream_capturing()):
        return False
    if not pool._owns_extra_key_layer_id(layer.layer_id):
        return False
    owner = pool._owner_compress_layer_item(layer.layer_id)
    pages = owner.compress_kv_pool.get_key_buffer(owner.compress_layer_id).view(torch.uint8)
    page_size = pool.get_extra_key_page_size(layer.layer_id)
    if not (pages.is_contiguous() and pages.shape[1] == KVLayout.V4.page_bytes(page_size)):
        return False
    slots64 = slots.to(torch.int64).contiguous()
    if context[2]:
        reference = _rope_fq4(latent, freqs, 64, compressed_kv=True)
        pool.set_extra_key_buffer_fused(layer_id=layer.layer_id, loc=slots, cache_k=reference)
        selected = (slots64.clamp_min(0) // page_size).unique()
        previous = pages.index_select(0, selected)
    pool._extra_full_read_key = None
    call = library('m67_rope_store.so', 'scnet_rope_store',
                   (ct.c_void_p,) * 4 + (ct.c_int, ct.c_int64, ct.c_int64, ct.c_size_t))
    stream = torch.cuda.current_stream(latent.device).cuda_stream
    coords = freqs.contiguous()
    pointers = tuple(t.data_ptr() for t in (latent, coords, pages, slots64))
    result = call(*pointers, latent.shape[0], page_size, pages.shape[1], stream)
    if result:
        raise RuntimeError(f'The exact Extra page writer returned HIP status {result}')
    if context[2]:
        match = previous.equal(pages.index_select(0, selected))
        prefix = int(context[0].extend_prefix_lens_cpu[0])
        print('SCNET_M67_EXTRA', prefix, *layer_row, get_parallel().attn_cp_rank, int(match), flush=True)
    return True


def with_select(parent):
    @wraps(parent)
    def select(native, scores, lengths, offsets, out, masked):
        import torch
        from r14_attention_live_entry import SCORE_AUDIT, SCORE_LAYER

        active = tail.ACTIVE.get() and SCORE_LAYER.get() == 20 and scores.shape[1] == tail.WIDTH and not masked
        if not active:
            return parent(native, scores, lengths, offsets, out, masked)
        assert scores.is_contiguous() and lengths.is_contiguous() and offsets.is_contiguous() and out.is_contiguous()
        call = library('m67_l20_topk.so', 'm8_launch', (ct.c_void_p,) * 5 + (ct.c_int,) * 2 + (ct.c_size_t,))
        stream = torch.cuda.current_stream(scores.device).cuda_stream
        error = call(scores.data_ptr(), lengths.data_ptr(), offsets.data_ptr(), out.data_ptr(), None,
                     *scores.shape, stream)
        if error:
            raise RuntimeError(f'The verified 130K selector returned HIP status {error}')
        if SCORE_AUDIT.get():
            TOPK_CHECK.set(scores.data_ptr())
    return select


def with_compute(parent):
    def compute(native, scratch, q, kv, weights, start, stop, width, **options):
        import torch
        from r14_attention_live_entry import SCORE_AUDIT, SCORE_LAYER
        from sglang.srt.runtime_context import get_parallel

        split = plans().get('l20_splits') if tail.ACTIVE.get() and width == tail.WIDTH else None
        if not split or scratch is None or options.get('candidate_blocks') is not None:
            return parent(native, scratch, q, kv, weights, start, stop, width, **options)
        rows = q[0].shape[0]
        output = scratch[:rows]
        tensors = (q[0], kv[0], kv[1], weights, start, stop, output)
        if (q[1] is not None or q[0].dtype != torch.bfloat16 or kv[0].shape != (width, 64)
                or not all(t.is_contiguous() for t in tensors)):
            return parent(native, scratch, q, kv, weights, start, stop, width, **options)
        call = library('m67_l20_score.so', 'm4_launch', (ct.c_void_p,) * 7 + (ct.c_int,) * 4 + (ct.c_size_t,))
        stream = torch.cuda.current_stream(output.device).cuda_stream
        result = call(*(tensor.data_ptr() for tensor in tensors), rows, width, width, split, stream)
        if result:
            raise RuntimeError(f'The verified 130K scorer returned HIP status {result}')
        if SCORE_AUDIT.get():
            print('SCNET_M67_SCORED', SCORE_LAYER.get(), rows, get_parallel().attn_cp_rank, flush=True)
        return output
    return tail.with_score(compute)


def with_selection_audit(parent):
    @wraps(parent)
    def audit(native, scores, lengths, offsets, slots, pages, raw):
        parent(native, scores, lengths, offsets, slots, pages, raw)
        if TOPK_CHECK.get() != scores.data_ptr():
            return
        TOPK_CHECK.set(None)
        import torch
        from lightop.attention import dsv41_ragged_topk_postprocess
        from sglang.srt.runtime_context import get_parallel

        picked = torch.empty_like(pages)
        expected = torch.empty_like(pages)
        logical = torch.empty_like(raw) if raw is not None else None
        native(scores, lengths, out_offsets=offsets, out_indices=picked)
        dsv41_ragged_topk_postprocess(scores, picked, offsets, slots, expected, logical, False)
        match = pages.equal(expected) and (logical is None or raw.equal(logical))
        print('SCNET_M67_TOPK', scores.shape[0], get_parallel().attn_cp_rank, int(match), flush=True)
    return audit


def transform(source, include_extra=False):
    query_line = '        q = indexer.queries(q_lora, layer.freqs_cis[pos])  # [T, H, 128] fp4 grid\n'
    new_query = ('        from r14_attention_m67_live import query as _m67_query\n\n'
                 '        q = _m67_query(indexer, layer, q_lora, pos, forward_batch)\n')
    if query_line not in source:
        query_line = ('        q = indexer.queries(q_lora,layer.freqs_cis[pos]) '
                      'if prepared_indexer is None else prepared_indexer[0]\n')
        new_query = ('        from r14_attention_m67_live import query as _m67_query\n\n'
                     '        q = (_m67_query(indexer, layer, q_lora, pos, forward_batch) '
                     'if prepared_indexer is None else prepared_indexer[0])\n')
    pairs = [
        ('    def _forward_low_ratio_sources_cp(\n',
         '    from r14_attention_m67_live import with_sources as _m67_sources\n\n'
         '    @_m67_sources\n    def _forward_low_ratio_sources_cp(\n'),
        (query_line, new_query),
    ]
    if include_extra:
        pairs.append(('        if pool.get_extra_key_layout(layer.layer_id) is KVLayout.V41_FP4:\n',
         '        from r14_attention_m67_live import publish_extra as _m67_extra\n\n'
         '        if _m67_extra(pool, layer, latent, freqs, slots):\n'
         '            return\n'
         '        if pool.get_extra_key_layout(layer.layer_id) is KVLayout.V41_FP4:\n'))
    for before, after in pairs:
        if source.count(before) != 1:
            raise RuntimeError(f'The Prefill source changed near {before.strip()}')
        source = source.replace(before, after, 1)
    return source
