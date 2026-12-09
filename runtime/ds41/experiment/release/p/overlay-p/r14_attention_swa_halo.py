"""Move only valid SWA history rows between durable and compact staging pages."""

import triton
import triton.language as tl


@triton.jit
def _history_rows(cache, ids, packet, page_rows: tl.constexpr,
                  page_bytes: tl.constexpr, to_cache: tl.constexpr):
    row = tl.program_id(0)
    location = tl.load(ids + row)
    base = cache + (location // page_rows) * page_bytes
    item = location % page_rows
    data = base + item * 576
    factors = base + page_rows * 576 + item * 8
    wire = packet + row * 584
    low = tl.arange(0,512)
    high = 512 + tl.arange(0,64)
    scale = tl.arange(0,8)
    if to_cache:
        tl.store(data + low, tl.load(wire + low), location >= 0)
        tl.store(data + high, tl.load(wire + high), location >= 0)
        tl.store(factors + scale, tl.load(wire + 576 + scale), (location >= 0) & (scale < 7))
    else:
        tl.store(wire + low, tl.load(data + low, location >= 0, other=0))
        tl.store(wire + high, tl.load(data + high, location >= 0, other=0))
        tl.store(wire + 576 + scale, tl.load(factors + scale, (location >= 0) & (scale < 7), other=0))


def move_history(cache, slots, payload, page_rows, *, writing=False):
    assert slots.ndim == 1 and slots.is_contiguous()
    assert cache.stride(1) == 1 and payload.is_contiguous()
    assert payload.shape == (slots.numel(), 584)
    if slots.numel():
        _history_rows[(slots.numel(),)](cache, slots, payload, page_rows,
                                     cache.stride(0), writing, num_warps=4)


@triton.jit
def _paged_copy(source, source_rows, target, target_rows, count: tl.constexpr,
                page: tl.constexpr, stride: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0) * block + tl.arange(0, block)
    src = tl.load(source_rows + row, row < count, other=-1)
    dst = tl.load(target_rows + row, row < count, other=-1)
    visible = (src[:,None] >= 0) & (dst[:,None] >= 0)
    src, dst = tl.maximum(src,0), tl.maximum(dst,0)
    src_page, dst_page = source + (src // page) * stride, target + (dst // page) * stride
    src_pos, dst_pos = src % page, dst % page
    src_data, dst_data = src_page[:,None] + src_pos[:,None]*576, dst_page[:,None] + dst_pos[:,None]*576
    src_scale = src_page[:,None] + page*576 + src_pos[:,None]*8
    dst_scale = dst_page[:,None] + page*576 + dst_pos[:,None]*8
    low, high, scales = tl.arange(0,512), 512+tl.arange(0,64), tl.arange(0,8)
    tl.store(dst_data + low[None,:], tl.load(src_data + low[None,:],visible,other=0), visible)
    tl.store(dst_data + high[None,:], tl.load(src_data + high[None,:],visible,other=0), visible)
    scale_mask = visible & (scales[None,:] < 7)
    tl.store(dst_scale + scales[None,:], tl.load(src_scale + scales[None,:],scale_mask,other=0),
             scale_mask)


def copy_paged_rows(source, source_rows, target, target_rows, page, *, block=8):
    assert source_rows.numel() == target_rows.numel()
    assert source_rows.is_contiguous() and target_rows.is_contiguous()
    assert source.stride(0) == target.stride(0) and source.stride(1) == target.stride(1) == 1
    if source_rows.numel():
        _paged_copy[(triton.cdiv(source_rows.numel(),block),)](
            source,source_rows,target,target_rows,source_rows.numel(),page,source.stride(0),
            block,num_warps=4)
