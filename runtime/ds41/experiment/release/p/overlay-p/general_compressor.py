"""Move the row-local compressor before CP gather without changing ring writes."""
from contextlib import contextmanager


def geometry(layer, x, batch, total, ratio):
    import torch
    from sglang.srt.layers.attention.dsa.utils import is_dsa_prefill_cp_round_robin_split
    from sglang.srt.layers.cp.utils import enable_cp_v2
    from sglang.srt.runtime_context import get_parallel

    cp = get_parallel().attn_cp_size
    extents = batch.extend_seq_lens_cpu
    meta = batch.attn_cp_metadata
    return (
        layer.compress_ratio == ratio and meta is not None and cp > 1
        and extents is not None and total > 0 and sum(map(int, extents)) == total
        and x.ndim == 2 and x.shape[1] == 5120 and x.shape[0] * cp >= total
        and x.dtype == torch.bfloat16 and x.is_cuda
        and batch.forward_mode.is_context_parallel_extend()
        and is_dsa_prefill_cp_round_robin_split() and not enable_cp_v2()
        and getattr(meta, 'gather_index', None) is None
        and not torch.cuda.is_current_stream_capturing()
    )


def verify(layer, x, batch, total, gather, output):
    from stack_evidence import folder, hit
    if folder:
        hit('compressed-cp-transfer', layer.compress_ratio, layer.layer_id,
            len(batch.extend_seq_lens_cpu), total, x.shape[0])


def c1(layer, x, batch, total, gather):
    import torch
    import module_scope_c1_entry as orig
    value = None
    if not geometry(layer, x, batch, total, 1):
        return value
    local, _ = layer.compressor.project(x.contiguous())
    normalized = layer.compressor.finish(local).contiguous()
    output = gather(normalized, batch, torch.cuda.current_stream())[:total]
    verify(layer, x, batch, total, gather, output)
    return output


def c2(layer, x, batch, total, gather):
    import torch
    import module_scope_cp_transform as orig
    value = None
    if not geometry(layer, x, batch, total, 2):
        return value
    if not layer.compressor.use_fused_gate:
        return None
    projected = layer.compressor.project_fused(x.contiguous())
    # The existing downstream operator reads req, absolute position, padding,
    # and the ring for each request, including an unmatched first or last row.
    joined = gather(projected.contiguous(), batch, torch.cuda.current_stream())[:total]
    output = joined.split(512, dim=-1)
    verify(layer, x, batch, total, gather, output)
    return output


