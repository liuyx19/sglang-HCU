import ctypes as ct
from functools import lru_cache
import inspect
from pathlib import Path

import torch


BUCKET = 4096
GROUPS = 8
WIDTH = 4096


@lru_cache
def kernel():
    path = Path(__file__).with_name('m77-rope-quant-bucket') / 'quantize.so'
    function = ct.CDLL(str(path)).scnet_inverse_rope_quantize_padded
    function.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 4 + [ct.c_size_t]
    function.restype = ct.c_int
    return function


def pack(source, target, scales, angular, pitch, bucket):
    positions, frequencies = angular
    tensors = (source, target, scales, positions, frequencies)
    args = [tensor.data_ptr() for tensor in tensors]
    status = kernel()(*args, bucket * GROUPS, source.shape[0], pitch, 128,
                      torch.cuda.current_stream(source.device).cuda_stream)
    if status:
        raise RuntimeError(f'The fused INT8 bucket quantizer returned HIP status {status}')


def projection(replay):
    from sglang.kernels.ops.gemm import dsv41_int8

    source = inspect.getsource(dsv41_int8._project_packed)
    marker = '*,output_dtype=None'
    assert source.count(marker) == 1
    source = source.replace(marker, '*,angular,bucket,capture=False,output_dtype=None')
    source = source.replace('m=x.shape[0]', 'm=bucket')
    source = source.replace('x=x.contiguous();batches,', 'batches,')
    launch, = (line for line in source.splitlines(keepends=True) if 'quant._per_token_quant_int8[' in line)
    source = source.replace(launch, ' _m77_pack(x,q,xs,angular,pitch,m)\n')
    epilogue = ' ops.gemm(q,packed,raw,plan)\n'
    assert source.count(epilogue) == 1
    source = source[:source.index(epilogue) + len(epilogue)]
    source += (' result = _replay.maybe_fused_projection(x, raw, xs, s, y, group_major)\n'
               ' assert isinstance(result, _replay.FusedProjectionInput)\n'
               ' return (result, q, xs) if capture else result\n')
    namespace = dict(vars(dsv41_int8), _m77_pack=pack, _replay=replay)
    exec(compile(source, '<packed INT8 WoA with virtual row bucket>', 'exec'), namespace)
    return namespace['_project_packed']


