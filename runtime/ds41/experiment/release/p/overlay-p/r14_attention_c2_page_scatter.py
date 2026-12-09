"""C2 receive-side byte placement for Indexer and Extra KV pages."""

import triton
import triton.language as tl


@triton.jit
def packet_source(row, half:tl.constexpr):
    pair_row = row // 4
    return (row % 4)*2 + pair_row // half, pair_row % half


@triton.jit
def scatter_index(packets, slots, result, packet_bytes:tl.constexpr, index_page:tl.constexpr,
                  half:tl.constexpr, block:tl.constexpr):
    row = tl.program_id(0)*block+tl.arange(0,block)
    source_rank, source_row = packet_source(row,half)
    source = packets + source_rank*packet_bytes
    loc = tl.load(slots+row)
    visible = loc[:,None]>0
    destination = result + (loc//index_page)*(index_page*68)
    in_page = loc%index_page
    key = tl.arange(0,64)
    data = tl.load(source[:,None]+source_row[:,None]*64+key[None,:])
    tl.store(destination[:,None]+in_page[:,None]*64+key[None,:],data,visible)
    exp = tl.arange(0,4)
    scales = tl.load(source[:,None]+half*64+source_row[:,None]*4+exp[None,:])
    tl.store(destination[:,None]+index_page*64+in_page[:,None]*4+exp[None,:],scales,visible)


@triton.jit
def scatter_extra(packets, slots, result, packet_bytes:tl.constexpr, page_bytes:tl.constexpr,
                  page_size:tl.constexpr, half:tl.constexpr, block:tl.constexpr):
    row = tl.program_id(0)*block+tl.arange(0,block)
    source_rank, source_row = packet_source(row,half)
    source = packets+source_rank*packet_bytes+half*68+(source_row//page_size)*page_bytes
    src_in_page = source_row%page_size
    loc = tl.load(slots+row)
    visible = loc[:,None]>0
    destination = result+(loc//page_size)*page_bytes
    dst_in_page = loc%page_size
    latent = tl.arange(0,512)
    lo = tl.load(source[:,None]+src_in_page[:,None]*576+latent[None,:])
    tl.store(destination[:,None]+dst_in_page[:,None]*576+latent[None,:],lo,visible)
    tail = tl.arange(0,64)
    hi = tl.load(source[:,None]+src_in_page[:,None]*576+512+tail[None,:])
    tl.store(destination[:,None]+dst_in_page[:,None]*576+512+tail[None,:],hi,visible)
    exp = tl.arange(0,8)
    scale_lo = tl.load(source[:,None]+page_size*576+src_in_page[:,None]*8+exp[None,:],exp[None,:]<7,0)
    tl.store(destination[:,None]+page_size*576+dst_in_page[:,None]*8+exp[None,:],scale_lo,visible & (exp[None,:]<7))
