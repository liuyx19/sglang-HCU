"""Submit Down projection and return writes as one native launch."""

import ctypes as ct

import torch


class DirectReturn:
    def __init__(self, binary, weights=None):
        self.binary = ct.CDLL(str(binary))
        self.launch = self.binary.launch_down_direct_return
        self.launch.argtypes = [ct.c_void_p] * 7 + [ct.c_int] * 3 + [ct.c_uint64, ct.c_void_p]
        self.launch.restype = ct.c_int
        if weights is not None:
            self.packed, self.scales = weights

    def __call__(self, workspace, tokens, quant, scale, indices, routes, output, active, block_m, n_loop):
        assert (workspace.group.size(), workspace.num_topk, workspace.hidden) == (8, 6, 5120)
        assert (quant.shape[1], block_m, n_loop) == (2304, 64, 4)
        capacity = workspace.num_max_tokens_per_rank
        assert tokens <= capacity and len(routes) == len(indices) == len(output)
        offset = workspace.combine.data_ptr() - workspace.buffer.data_ptr()
        assert offset >= 0 and offset % 16 == 0
        args = (quant, self.packed, scale, self.scales, indices, routes, workspace.buffer)
        stream = torch.cuda.current_stream(quant.device).cuda_stream
        status = self.launch(*(value.data_ptr() for value in args), len(routes), len(self.packed), capacity,
                             offset, stream)
        if status:
            raise RuntimeError(f'Fused Down and return returned HIP status {status}')
