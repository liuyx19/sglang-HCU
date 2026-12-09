"""Keep the same model and EP placement while fusing Down with coalesced writes."""

from contextvars import ContextVar
from functools import lru_cache
import mmap
import os
from pathlib import Path
import struct

import torch

from f24_down_return import DirectReturn
from f1_live_gate import ROWS


with open(os.environ['SCNET_F25_CONTROL'], 'r+b', buffering=0) as file:
    shared = mmap.mmap(file.fileno(), 4096, access=mmap.ACCESS_WRITE)
ENABLED = ContextVar('scnet_f25', default=False)


def tally(rank, field):
    offset = 64 + 64 * rank + 8 * field
    count, = struct.unpack_from('<Q', shared, offset)
    struct.pack_into('<Q', shared, offset, count + 1)
    return count


def dispatch(native, hidden_states, topk_ids, topk_weights, experts, buf, *, activation_clamp=None):
    if (hidden_states.shape[0] not in ROWS or buf.num_experts != 384 or buf.num_topk != 6
            or buf.group.size() != 8 or hidden_states.shape[1] != 5120 or buf.intermediate_hidden != 2304
            or activation_clamp is None or torch.cuda.is_current_stream_capturing()):
        return native(hidden_states, topk_ids, topk_weights, experts, buf, activation_clamp=activation_clamp)

    mode, rank = shared[0], buf.group.rank()
    if mode == 0:
        tally(rank, 0)
    elif mode == 2:
        reference = native(hidden_states, topk_ids, topk_weights, experts, buf, activation_clamp=activation_clamp)
        stride = max(1, len(reference) // 32)
        offset = (int(experts.layer_id) * 11 + rank * 7) % stride
        samples = slice(offset, None, stride)
        expected = reference[samples].clone()
        del reference

    enabled = ENABLED.set(mode != 0)
    try:
        output = native(hidden_states, topk_ids, topk_weights, experts, buf, activation_clamp=activation_clamp)
    finally:
        ENABLED.reset(enabled)
    if mode == 2:
        tally(rank, 2 if torch.equal(expected, output[samples]) else 3)
    return output


@lru_cache(maxsize=1)
def launch():
    return DirectReturn(Path(__file__).with_name('down_return.so')).launch


def use(device_rows, rank_partials, block_m, n_loop, workspace):
    return (ENABLED.get() and device_rows and not rank_partials and (block_m, n_loop) == (64, 4)
            and os.environ.get('MEGAMOE_W4A8_REUSE_COMBINE', '1') == '1'
            and workspace.combine.is_contiguous())


def fuse(p, weights, quant, scale, indices, routes):
    packed, weight_scale = weights
    offset = p.combine.data_ptr() - p.buffer.data_ptr()
    if (packed.shape[0] != 48 or packed.numel() != 48 * 5120 * 1152
            or not all(x.is_contiguous() for x in (quant, packed, scale, weight_scale, indices, routes))
            or weight_scale.numel() != 48 * 5120 or offset < 0 or offset % 16):
        raise RuntimeError('Unexpected W4A8 Down weights or canonical return buffer')
    args = (quant, packed, scale, weight_scale, indices, routes, p.buffer)
    stream = torch.cuda.current_stream(quant.device).cuda_stream
    status = launch()(*(value.data_ptr() for value in args), len(routes), len(packed),
                      p.num_max_tokens_per_rank, offset, stream)
    tally(p.group.rank(), 4 if status else 1)
    if status:
        raise RuntimeError(f'F25 fused Down and return returned HIP status {status}')


def rewrite_moe(source):
    target = '            y = _run_standalone_hcu_w4a8_mega_moe(\n'
    assert source.count(target) == 1
    return source.replace(target, '''            from f25_live_gate import dispatch as _f25_dispatch

            y = _f25_dispatch(_run_standalone_hcu_w4a8_mega_moe,
''', 1)


def rewrite_w4a8(source):
    start = '        grouped_gemm((act, act_scale), l2_weights, down, indices, block_m=block_m2, n_loop=n_loop2)\n'
    finish = '    rank_barrier(p, rank_idx=rank, num_ranks=ranks, barrier_signal_slot_base=20)\n'
    assert source.count(start) == source.count(finish) == 1
    lead, call, rest = source.partition(start)
    branch, barrier, tail = rest.partition(finish)
    assert 'w4a8_ext.scatter_routes' in branch and 'w4a8_ext.scatter_rank_partials' in branch
    alternative = '''        from f25_live_gate import fuse as _f25_fuse, use as _f25_use

        if _f25_use(device_rows, rank_partials, block_m2, n_loop2, p):
            _f25_fuse(p, l2_weights, act, act_scale, indices, routes)
        else:
'''
    return lead + alternative + ''.join('    ' + line for line in (call + branch).splitlines(keepends=True)) + barrier + tail
