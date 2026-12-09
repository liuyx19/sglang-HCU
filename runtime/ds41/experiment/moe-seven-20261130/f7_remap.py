"""Map logical-equivalent physical expert IDs in one GPU launch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _remap(in_ids, choices, out_ids, elements: tl.constexpr, block: tl.constexpr,
           stripe: tl.constexpr, topk: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    ids = tl.load(in_ids + index, mask=index < elements, other=-1)
    safe_ids = tl.where(ids >= 0, ids, 0)
    if stripe:
        bucket = (((index // topk) * 0x45d9f3b) >> 7) & 15
        safe_ids += bucket * 384
    selected = tl.load(choices + safe_ids, mask=(index < elements) & (ids >= 0), other=-1)
    tl.store(out_ids + index, selected, mask=index < elements)


def torch_remap(ids, choices):
    selected = choices[ids.clamp_min(0).long()]
    return torch.where(ids >= 0, selected, -1).to(ids.dtype)


def fused_remap(ids, choices):
    if not ids.is_contiguous() or not choices.is_contiguous():
        return torch_remap(ids, choices)
    output = torch.empty_like(ids)
    if ids.numel():
        _remap[(triton.cdiv(ids.numel(), 256),)](ids, choices, output, ids.numel(), 256, False, 6, num_warps=4)
    return output


def fused_stripe(ids, choices):
    if ids.ndim != 2 or ids.shape[1] != 6 or not ids.is_contiguous() or choices.shape != (16, 384):
        raise ValueError('Unexpected striped physical route table.')
    if not choices.is_contiguous():
        raise ValueError('The rank-local lookup table must be contiguous.')
    output = torch.empty_like(ids)
    if ids.numel():
        _remap[(triton.cdiv(ids.numel(), 256),)](ids, choices, output, ids.numel(), 256, True, 6, num_warps=4)
    return output
