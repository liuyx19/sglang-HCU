"""Scope the verified INT8 projection bucket and attention-side mHC scheduling."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
import json
import os
from pathlib import Path


ROOT = Path(__file__).parent
NONCE = os.environ.get('SCNET_M80_NONCE', '')
DEFAULT = os.environ.get('SCNET_M80_DEFAULT') == '1'
TRIAL = f'scnet-m80-{NONCE}-'
AUDIT = f'r14-attention-{NONCE}-'
STATS = ContextVar('scnet_m80_stats', default=None)


@cache
def plans():
    return json.loads((ROOT / 'm80-plan.json').read_text())


def request(batch):
    ids = getattr(batch, 'rids', None)
    if not ids:
        return '', False, False
    if len(ids)>1:
        return '', DEFAULT and not any(r.startswith((TRIAL,AUDIT)) for r in ids), False
    rid = ids[0]
    audit = bool(NONCE and rid.startswith(AUDIT) and '-m80-audit-' in rid)
    tagged = bool(NONCE and rid.startswith(TRIAL))
    enabled = audit or (rid.startswith(TRIAL + 'trial-') if tagged else DEFAULT)
    return rid, enabled, audit


def eligible(batch, tensor):
    import torch
    from sglang.srt.runtime_context import get_parallel

    prefixes = getattr(batch, 'extend_prefix_lens_cpu', None)
    return (prefixes is not None and len(prefixes) > 0
            and batch.forward_mode.is_context_parallel_extend()
            and tensor.is_cuda and tensor.dtype == torch.bfloat16
            and not torch.cuda.is_current_stream_capturing()
            and get_parallel().attn_cp_size == 8)


def identity(batch):
    from sglang.srt.runtime_context import get_parallel

    return int(batch.extend_prefix_lens_cpu[0]), get_parallel().attn_cp_rank


@cache
def padded_projection():
    import scnet_module_replay_entry as replay
    from r14_attention_m80_native import projection

    return projection(replay)


def use_bucket(layer, rows, positions, batch):
    import torch

    rid, enabled, audit = request(batch)
    shape = rows.shape[0]
    fit = (shape >= 1024 and ((shape+511)//512*512-shape)*12 <= shape and shape%512 != 0 and layer.layer_id <= 20
           and rows.ndim == 3 and rows.shape[1:] == (64, 512) and rows.is_contiguous()
           and positions.shape == (shape,) and positions.is_contiguous()
           and positions.dtype == torch.int64 and eligible(batch, rows))
    if fit and NONCE and rid.startswith(TRIAL) and layer.layer_id == 20:
        _, rank = identity(batch)
        if rank == 0:
            print('SCNET_M80_ROUTED', rid, int(enabled), flush=True)
    import cp8_fusion
    if (cp8_fusion.enabled(shape) and enabled and not audit and (layer.wo_a.weight.shape==(8192,4096) and layer.wo_a.weight_scale.shape==(8192,1) and layer.wo_a.weight.is_contiguous() and layer.wo_a.weight_scale.is_contiguous())
            and rows.shape[1:] == (64, 512) and rows.is_contiguous()
            and positions.shape == (shape,) and positions.is_contiguous()
            and positions.dtype == torch.int64 and eligible(batch, rows)):
        return True, ('cp8', fit)
    return (enabled and fit), audit


def project(layer, inputs, positions, batch, audit):
    import torch
    import scnet_module_replay_entry as replay

    import stack_evidence as evidence
    if evidence.folder:evidence.hit("woa",layer.layer_id,len(inputs))
    angular = positions, torch.view_as_real(layer.freqs_cis)
    weight = layer.wo_a
    if isinstance(audit, tuple) and audit[0] == 'cp8':
        import cp8_fusion
        with replay.projection_mode(layer):
            return cp8_fusion.output(inputs, weight, angular, audit[1], padded_projection, replay)
    with replay.projection_mode(layer):
        encoded = padded_projection()(inputs, weight.weight, weight.weight_scale, 8, 1024,
                                      angular=angular, bucket=(inputs.shape[0]+511)//512*512)[:inputs.shape[0]]
    if audit and layer.layer_id in (0, 2, 8, 14, 20):
        from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
        from sglang.srt.layers.quantization import w8a8_int8

        # The candidate has finished reading this storage on the same stream.
        heads = inputs.view(inputs.shape[0], 64, 512)
        fused_rope_inplace(heads[..., -64:], None, layer.freqs_cis, positions=positions, inverse=True)
        with replay.projection_mode(layer):
            reference = w8a8_int8.grouped(inputs, weight, 8, 1024)
        same = (encoded.quantized.equal(reference.quantized)
                and encoded.scales.view(torch.int32).equal(reference.scales.view(torch.int32)))
        prefix, rank = identity(batch)
        print('SCNET_M80_BUCKET', prefix, layer.layer_id, inputs.shape[0], rank, int(same), flush=True)
    return encoded


class DeferredStatistics:
    def __init__(self, ops, layer, batch, residual, marker, audit):
        self.ops = ops
        self.layer = layer
        self.batch = batch
        self.residual = residual
        self.marker = marker
        self.audit = audit
        self.stream = None
        self.values = None

    def start(self, marker):
        if self.marker != marker or self.values is not None:
            return
        import scnet_module_replay_entry as replay

        self.stream = replay.side_stream(self.residual.device, 'm80-attn-stats')
        self.ops.fork_stats_stream(self.stream)
        self.values = self.ops.mix_stats(self.layer.attn_hc, self.residual, self.stream)

    def finish(self, inherited):
        if self.values is None:
            return inherited
        import torch

        torch.cuda.current_stream(self.residual.device).wait_stream(self.stream)
        if self.audit:
            control = self.ops.mix_stats(self.layer.attn_hc, self.residual)
            same = all(a.view(torch.int32).equal(b.view(torch.int32))
                       for a, b in zip(control, self.values, strict=True))
            prefix, rank = identity(self.batch)
            print('SCNET_M80_MHC', prefix, self.layer.layer_id, self.residual.shape[0], rank, int(same), flush=True)
        return self.values


@contextmanager
def statistics(ops, layer, batch, residual, inherited):
    rid, enabled, audit = request(batch)
    markers = plans()['statistics']
    marker = markers.get(f'{layer.layer_id}:{residual.shape[0]}', 'before-output-projection' if layer.layer_id==0 else 'before-core' if layer.layer_id==20 else None)
    scoped = (DeferredStatistics(ops, layer, batch, residual, marker, audit)
              if enabled and inherited is None and marker is not None and eligible(batch, residual) else None)
    if scoped is None:
        yield None
        return
    previous = STATS.set(scoped)
    try:
        yield scoped
    finally:
        STATS.reset(previous)


def statistics_stage(marker):
    deferred = STATS.get()
    if deferred is not None:
        deferred.start(marker)


def write_extra(pool, layer, latent, freqs, slots):
    import ctypes as ct

    import torch
    from r14_attention_m67_live import SOURCE, library
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4

    source = SOURCE.get()
    select = plans()['compressed'].get(str(layer.layer_id))
    if (source is None or select is None or latent.ndim != 2 or not latent.shape[0] or latent.shape[1]!=512
            or freqs.dtype not in (torch.float32,torch.complex64)
            or freqs.numel()*freqs.element_size()!=latent.shape[0]*64*4
            or slots.numel()!=latent.shape[0] or slots.dtype not in (torch.int32,torch.int64)
            or freqs.device!=latent.device or slots.device!=latent.device
            or not latent.is_contiguous() or not eligible(source[0], latent)
            or type(pool).__name__ != 'CpCacheLayerSplitDeepSeekV4TokenToKVPool'
            or not pool._owns_extra_key_layer_id(layer.layer_id)
            or pool.get_extra_key_layout(layer.layer_id) is not KVLayout.V4
            or pool.uniform_fp8 or pool._unified_kv or layer.rope_head_dim != 64
            or getattr(pool, 'supports_fp8_rope_fq_store', False) is True):
        return False
    _, enabled, audit = request(source[0])
    if not enabled:
        return False
    owner = pool._owner_compress_layer_item(layer.layer_id)
    pages = owner.compress_kv_pool.get_key_buffer(owner.compress_layer_id).view(torch.uint8)
    page_size = pool.get_extra_key_page_size(layer.layer_id)
    if page_size != 128 or not pages.is_contiguous() or pages.shape[1] != KVLayout.V4.page_bytes(page_size):
        return False
    coords = freqs.contiguous()
    slots64 = slots.to(torch.int64).contiguous()
    if audit:
        expected = _rope_fq4(latent, freqs, 64, compressed_kv=True)
        pool.set_extra_key_buffer_fused(layer_id=layer.layer_id, loc=slots, cache_k=expected)
        selection = (slots64.clamp_min(0) // page_size).unique()
        old = pages.index_select(0, selection)
        del expected
    pool._extra_full_read_key = None
    function = library('m80_extra.so', 'scnet_rope_store',
                       (ct.c_void_p,) * 4 + (ct.c_int, ct.c_int64, ct.c_int64, ct.c_int, ct.c_size_t))
    addresses = [part.data_ptr() for part in (latent, coords, pages, slots64)]
    code = function(*addresses, latent.shape[0], page_size, pages.shape[1], select,
                    torch.cuda.current_stream(latent.device).cuda_stream)
    if code:
        raise RuntimeError(f'The verified compressor writer returned HIP status {code}')
    if audit:
        matched = old.equal(pages.index_select(0, selection))
        prefix, rank = identity(source[0])
        print('SCNET_M80_EXTRA', prefix, layer.layer_id, latent.shape[0], rank, int(matched), flush=True)
    return True


def transform_backend(source):
    marker = '        if pool.get_extra_key_layout(layer.layer_id) is KVLayout.V41_FP4:\n'
    assert source.count(marker) == 1
    return source.replace(marker, '''        from r14_attention_m80_live import write_extra as _m80_extra

        if _m80_extra(pool, layer, latent, freqs, slots):
            return
''' + marker)


def transform(source):
    def replace(before, after):
        nonlocal source
        if source.count(before) != 1:
            raise RuntimeError(f'Cannot locate the retained attention path near {before.strip()}')
        source = source.replace(before, after, 1)

    replace('_FP8_WO_A_GEMM = envs.', 'import cp8_attention as _cp8\nimport r14_attention_m80_live as _m80\n\n\n_FP8_WO_A_GEMM = envs.')
    replace('        attn_k = kv if kv is not None else q\n',
            '        attn_k = kv if kv is not None else q\n        _m80.statistics_stage("before-core")\n')
    replace('            o = o[:, tp_slice, :]\n        if (\n            self.wo_a_fp8',
            '            o = o[:, tp_slice, :]\n        _m80.statistics_stage("before-output-projection")\n'
            '        if (\n            self.wo_a_fp8')
    replace('            if _is_npu:\n                cos4, sin4 = self._get_npu_rope_position_cache(\n',
            '''            m80_bucket, m80_audit = (
                _m80.use_bucket(self, o, positions, forward_batch)
                if _is_hcu and self.wo_a_int8 and inv_rope is None and not fuse_rope_wo_a
                and not get_forward().sp_active else (False, False)
            )
            if _is_npu:
                cos4, sin4 = self._get_npu_rope_position_cache(
''')
    replace('            elif inv_rope is None and not fuse_rope_wo_a:\n',
            '            elif inv_rope is None and not fuse_rope_wo_a and not m80_bucket:\n')
    replace('            if self.wo_a_int8:\n                if _is_hcu and not get_forward().sp_active',
            '''            if self.wo_a_int8:
                if m80_bucket:
                    o = _m80.project(self, o, positions, forward_batch, m80_audit)
                elif _is_hcu and not get_forward().sp_active''')

    anchor='            attn_q = q_padded if q_padded is not None else q\n'
    replace(anchor,anchor+'            if q_padded is None and not is_in_breakable_cuda_graph():\n'
                          '                _cp8.arm(self,forward_batch,attn_q,positions,inv_rope,get_forward().sp_active)\n')
    start = '            tail_graph_runner = get_forward().dsv41_tail_graph_runner\n'
    end = '            del x\n            return mhc.run_attn_post('
    assert source.count(start) == 1
    first, _, tail = source.partition(start)
    body, found, last = tail.partition(end)
    if not found or 'y = self.self_attn(' not in body:
        raise RuntimeError('Cannot wrap the attention sublayer with the mHC scope')
    block = start + body
    scope = '''            with _m80.statistics(mhc, self, forward_batch, residual, attn_precomputed) as m80_stats:
'''
    joined = '''            if m80_stats is not None:
                attn_precomputed = m80_stats.finish(attn_precomputed)
'''
    source = first + scope + ''.join('    ' + line if line.strip() else line
                                      for line in block.splitlines(keepends=True)) + joined + end + last
    return source
