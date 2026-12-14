"""PyTorch binding for the FlashMLA-HCU sparse prefill C API."""

import ctypes
import os
from pathlib import Path

import torch

__all__ = ["SparsePrefill"]


def _check(tensor, name, shape, dtype, device):
    if (
        tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous {dtype} with shape {shape} on {device}")


class SparsePrefill:
    """Load a compiled FlashMLA-HCU library and launch it on the current stream."""

    def __init__(self, library=None):
        if library is None:
            library = os.environ.get("FLASHMLA_HCU_LIBRARY")
        if library is None:
            library = Path(__file__).resolve().parents[3] / "build/libflashmla_hcu.so"
        self._library = ctypes.CDLL(str(Path(library).resolve()))
        self._launch = self._library.flashmla_hcu_sparse_prefill
        self._launch.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_int] * 3
            + [ctypes.c_float, ctypes.c_size_t]
        )
        self._launch.restype = ctypes.c_int

    def __call__(self, q, kv, indices, *, scale=512**-0.5, sink=None, lengths=None):
        """Return (output, maximum, logsumexp) for contiguous gfx936 tensors."""
        if q.device.type != "cuda" or torch.version.hip is None:
            raise ValueError("FlashMLA-HCU needs a PyTorch HIP device")
        if q.ndim != 3 or kv.ndim != 3 or indices.ndim != 3:
            raise ValueError("q, kv and indices must be rank-3 tensors")
        query_rows, kv_rows, topk = q.shape[0], kv.shape[0], indices.shape[-1]
        if query_rows <= 0 or kv_rows <= 0 or topk not in (128, 640):
            raise ValueError("expected positive row counts and top-k of 128 or 640")
        device = q.device
        _check(q, "q", (query_rows, 64, 512), torch.bfloat16, device)
        _check(kv, "kv", (kv_rows, 1, 512), torch.bfloat16, device)
        _check(indices, "indices", (query_rows, 1, topk), torch.int32, device)
        if sink is not None:
            _check(sink, "sink", (64,), torch.float32, device)
        if lengths is not None:
            _check(lengths, "lengths", (query_rows,), torch.int32, device)

        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device)
            out = torch.empty_like(q)
            maximum = torch.empty((query_rows, 64), dtype=torch.float32, device=device)
            lse = torch.empty_like(maximum)
            status = self._launch(
                q.data_ptr(), kv.data_ptr(), indices.data_ptr(),
                sink.data_ptr() if sink is not None else None,
                lengths.data_ptr() if lengths is not None else None,
                out.data_ptr(), maximum.data_ptr(), lse.data_ptr(),
                query_rows, kv_rows, topk, scale, stream.cuda_stream,
            )
            if status:
                raise RuntimeError(f"flashmla_hcu_sparse_prefill returned HIP error {status}")
            for tensor in (q, kv, indices, sink, lengths):
                if tensor is not None:
                    tensor.record_stream(stream)
        return out, maximum, lse
