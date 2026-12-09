"""Request-serial controls for testing the validated F1 kernel on Prefill."""

import ctypes
import mmap
import os
from pathlib import Path
import struct

import torch


ROWS = (3828, 3962, 4096)
RECORD = struct.Struct('<5Q')
BASE = 64
STRIDE = 64
CONTROL_SIZE = 4096
AUDIT_ROWS = 512

with open(os.environ['SCNET_F1_CONTROL'], 'r+b', buffering=0) as control:
    shared = mmap.mmap(control.fileno(), CONTROL_SIZE, access=mmap.ACCESS_WRITE)

library = ctypes.CDLL(str(Path(__file__).with_name('wave_swiglu.so')))
launch = library.launch_wave_swiglu
launch.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.c_int] * 2
                   + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p])
launch.restype = ctypes.c_int


def tally(rank, field):
    offset = BASE + rank * STRIDE + field * 8
    current, = struct.unpack_from('<Q', shared, offset)
    struct.pack_into('<Q', shared, offset, current + 1)
    return current


def apply(native, workspace, rank, tokens, hidden, intermediate, x, limit, rows,
          *, expect_m, output, scales):
    eligible = (tokens in ROWS and hidden == 5120 and intermediate == 2304
                and workspace.num_experts == 384 and workspace.num_topk == 6
                and workspace.group.size() == 8)
    if not eligible:
        return native(x, limit, rows, expect_m=expect_m, output=output, scales=scales)
    mode = shared[0]
    if mode == 0:
        if getattr(workspace, '_f1_reference', None) is not None:
            workspace._f1_reference = None
        tally(rank, 0)
        return native(x, limit, rows, expect_m=expect_m, output=output, scales=scales)

    status = launch(x.data_ptr(), output.data_ptr(), scales.data_ptr(), rows.data_ptr(),
                    x.shape[1], expect_m, limit, 1, torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        tally(rank, 4)
        return native(x, limit, rows, expect_m=expect_m, output=output, scales=scales)
    visit = tally(rank, 1)

    if mode == 2:
        active = int(rows.item())
        if not 0 <= active <= x.shape[1]:
            tally(rank, 3)
            return native(x, limit, rows, expect_m=expect_m, output=output, scales=scales)
        if active:
            buffers = getattr(workspace, '_f1_reference', None)
            if buffers is None:
                buffers = (output.new_empty((1, AUDIT_ROWS, 2304)), scales.new_empty((1, AUDIT_ROWS, 1)),
                           rows.new_empty(1))
                workspace._f1_reference = buffers
            span = min(active, AUDIT_ROWS)
            aligned_starts = (active - span) // 64 + 1
            start = ((visit * 17 + rank * 7) % aligned_starts) * 64
            end = start + span
            ref, ref_scale = (tensor[:, :span] for tensor in buffers[:2])
            count = buffers[2].fill_(span)
            native(x[:, start:end], limit, count, expect_m=span,
                   output=ref, scales=ref_scale)
            if not (torch.equal(output[:, start:end], ref) and torch.equal(scales[:, start:end], ref_scale)):
                tally(rank, 3)
                return native(x, limit, rows, expect_m=expect_m, output=output, scales=scales)
        tally(rank, 2)


def rewrite(source):
    anchor = '            fuse_silu_mul_clamp_quant_ep(\n'
    if source.count(anchor) != 1:
        raise RuntimeError('F1 could not locate the routed expert activation call')
    return source.replace(anchor, '''            from f1_live_gate import apply as _f1_apply
            _f1_apply(fuse_silu_mul_clamp_quant_ep, p, rank, tokens, hidden, intermediate,
''', 1)
