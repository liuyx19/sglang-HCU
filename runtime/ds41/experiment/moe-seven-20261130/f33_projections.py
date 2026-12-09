"""Native projection calls for one compact packed expert replica."""

import ctypes as ct

import torch


LOCAL, WIDTH, MID = 48, 5120, 2304


class CompactProjections:
    def __init__(self, path, gate, down):
        self.gate_binary = ct.CDLL(str(path / 'gate.so'))
        self.down_binary = ct.CDLL(str(path / 'down.so'))
        self.gate = self.gate_binary.launch_compact_gate
        self.gate.argtypes = [ct.c_void_p] * 8 + [ct.c_int, ct.c_void_p]
        self.gate.restype = ct.c_int
        self.down = self.down_binary.launch_compact_down
        self.down.argtypes = [ct.c_void_p] * 9 + [ct.c_int] * 3 + [ct.c_uint64, ct.c_void_p]
        self.down.restype = ct.c_int
        self.gate_replica = gate
        self.down_replica = down

    def project(self, inputs, weights, output, indices, *, block_m, n_loop):
        values, scale = inputs
        packed, weight_scale = weights
        assert (block_m, n_loop, values.shape[1], len(packed)) == (64, 4, WIDTH, LOCAL)
        args = (values, packed, output, scale, weight_scale, indices, *self.gate_replica)
        stream = torch.cuda.current_stream(values.device).cuda_stream
        if status := self.gate(*(arg.data_ptr() for arg in args), len(indices), stream):
            raise RuntimeError(f'Compact Gate/Up HIP status {status}')

    def return_rows(self, workspace, weights, quant, scale, indices, routes, block_m, n_loop):
        assert (block_m, n_loop, quant.shape[1], len(weights[0])) == (64, 4, MID, LOCAL)
        offset = workspace.combine.data_ptr() - workspace.buffer.data_ptr()
        assert offset >= 0 and offset % 16 == 0 and workspace.combine.is_contiguous()
        args = (quant, weights[0], scale, weights[1], indices, routes, workspace.buffer, *self.down_replica)
        stream = torch.cuda.current_stream(quant.device).cuda_stream
        if status := self.down(*(arg.data_ptr() for arg in args), len(routes), LOCAL + 1,
                               workspace.num_max_tokens_per_rank, offset, stream):
            raise RuntimeError(f'Compact Down/return HIP status {status}')

    def bind_return(self, weights):
        def down(workspace, tokens, quant, scale, indices, routes, output, active, block_m, n_loop):
            assert tokens <= workspace.num_max_tokens_per_rank
            self.return_rows(workspace, weights, quant, scale, indices, routes, block_m, n_loop)

        return down
