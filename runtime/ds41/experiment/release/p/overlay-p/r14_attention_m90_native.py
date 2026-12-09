import ctypes as ct
from functools import lru_cache
from pathlib import Path
import torch


@lru_cache
def load(variant, directory):
    folder = Path(__file__).with_name(directory)
    call = ct.CDLL(str(folder / f'{variant}.so')).scnet_mhc_statistics
    call.argtypes = [ct.c_void_p] * 11 + [ct.c_int] * 3 + [ct.c_float] * 2 + [ct.c_size_t]
    call.restype = ct.c_int
    return call


def statistics(operator, residual, parts, scale, base, iterations, rms, epsilon, tf32, tile=1):
    device = residual.device
    rows = residual.shape[0]
    storage_rows = (rows + tile - 1) // tile * tile
    part = torch.empty((80, storage_rows, 24), dtype=torch.float32, device=device)
    squares = torch.empty((80, storage_rows), dtype=torch.float32, device=device)
    pre = torch.empty((rows, 4), dtype=torch.float32, device=device)
    post = torch.empty_like(pre)
    comb = torch.empty((rows, 4, 4), dtype=torch.float32, device=device)
    weights = [item.data_ptr() for item in parts]
    if tf32:
        weights.append(None)
    pointers = (residual.data_ptr(), *weights, part.data_ptr(), squares.data_ptr(),
                scale.data_ptr(), base.data_ptr(), pre.data_ptr(), post.data_ptr(), comb.data_ptr())
    status = operator(*pointers, rows, int(tf32), iterations, rms, epsilon,
                      torch.cuda.current_stream(device).cuda_stream)
    if status:
        raise RuntimeError(f'The mHC dataflow candidate returned HIP status {status}')
    return pre, post, comb


