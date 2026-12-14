"""Start the exact C1 Extra cache transfer once Indexer K is ready."""

from dataclasses import dataclass
import mmap
import os
import struct
import sys

import torch

from attention_swa_owner import replace_once
from r14_attention_m141_c1_live import HELPERS, CHUNK, PAGE, History, check


BACKEND = 'sglang.srt.layers.attention.deepseek_v4_backend'
A8 = os.environ.get('SCNET_A8_C2') == '1'

with open(os.environ['SCNET_A6_CONTROL'], 'r+b', buffering=0) as control:
    shared = mmap.mmap(control.fileno(), 4096, access=mmap.ACCESS_WRITE)


@dataclass
class Pending:
    history: History
    ratio: int
    page: int
    transfer: torch.Tensor
    selected: torch.Tensor
    physical_pages: torch.Tensor
    read_indices: torch.Tensor
    max_pages: int
    owner_buffer: torch.Tensor | None
    owner_rank: int
    warm: int
    audit: bool


def tally(rank, field):
    offset = 64 + 64 * rank + 8 * field
    count, = struct.unpack_from('<Q', shared, offset)
    struct.pack_into('<Q', shared, offset, count + 1)


def launch(backend, pool, layer, batch):
    layer_id, ratio = layer.layer_id, layer.compress_ratio
    if ((layer_id, ratio) != (20, 1) and not (A8 and ratio == 2 and layer_id in (2, 8, 14))
            or getattr(pool, 'cp_size', None) != 8
            or pool.request_window is not None or torch.cuda.is_current_stream_capturing()):
        return
    extents, contexts = batch.extend_seq_lens_cpu, batch.seq_lens_cpu
    if (not batch.forward_mode.is_context_parallel_extend() or extents is None or contexts is None
            or not batch.rids or len(extents)!=len(contexts) or len(extents)!=len(batch.rids)):
        return
    ends,adds=tuple(map(int,contexts)),tuple(map(int,extents))
    page=pool.get_extra_key_page_size(layer_id)
    if (min(adds)<pool.cp_size or any(n<e for n,e in zip(ends,adds))
            or page!=PAGE//ratio or pool.get_extra_key_layout(layer_id).name!='V4'):
        return
    packed=len(ends)>1
    context=ends if packed else ends[0]
    extent=sum(adds)
    prefix=0 if packed else context-extent
    mode = shared[0]
    if mode == 0:
        tally(pool.cp_rank, 0)
        if ratio == 1:
            pool._a6_history = None
        return

    from sglang.srt.environ import envs
    from sglang.srt.mem_cache.cp_cache_layer_split import deepseek_v4_pool as installed

    cache = backend.forward_metadata.sparse_prefill_cache
    if cache is None or cache.num_reqs != len(ends) or not envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.get():
        return
    read_indices = cache.ensure_compressed(ratio, backend.forward_metadata.core_attn_metadata.page_table,
                                           page).flat_token_ids
    arena = pool._get_staging_buffer(pool._extra_family_name(ratio))
    start = 0
    if ratio == 1:
        alternatives = (pool._staging.get_existing(pool._extra_family_name(r))
                        for r in pool.kv_pools if r not in (0, 1))
        lower_bytes = max((x.nbytes for x in alternatives if x is not None and x.data_ptr() == arena.data_ptr()), default=0)
        page_bytes = arena.stride(0) * arena.element_size()
        start = (lower_bytes + page_bytes - 1) // page_bytes
    # The sparse backend supports compact segments as well as a fixed padded
    # stride per sequence. Each segment starts on its own physical page.
    lengths=[max(1,n//ratio) for n in ends]
    strides=lengths if getattr(cache,'compact_seq_lens_cpu',None) is not None else [max(lengths)]*len(ends)
    pages=sum((n+page-1)//page for n in lengths)
    if start+pages>arena.shape[0] or read_indices.numel()!=sum(strides):
        return
    rid=tuple(batch.rids) if packed else batch.rids[0]
    prior=History(rid,layer_id,prefix,arena.data_ptr(),start)
    warm=prefix//page if not packed and ratio==1 and getattr(pool,'_a6_history',None)==prior else 0
    base=0
    chunks=[]
    for length,pitch in zip(lengths,strides):
        chunks.append(read_indices[base:base+length:page])
        base+=pitch
    physical=((torch.cat(chunks) if packed else chunks[0])//page).long().contiguous()
    selected = torch.full((start + pages,), -1, device=physical.device, dtype=torch.int32)
    selected[start:].copy_(physical)
    transfer = arena[start:start + pages]
    source = pool.source_layer_of(layer_id)
    owner = pool._get_layer_owner_rank(source)
    cache_pool = pool.kv_pools[ratio]
    owner_buffer = cache_pool.kv_buffer[pool._low_owner_local_by_source[source]] if pool.cp_rank == owner else None

    pool.wait_layer_transfer(layer_id)
    pool._clear_extra_read_state()
    pool._extra_full_read_key = None
    comm = installed.get_pynccl_broadcast_comm()
    marker = 'SCNET_A6_C1_EARLY_DELTA' if ratio == 1 else 'SCNET_A8_C2_EARLY_FULL'
    with torch.profiler.record_function(marker):
        with pool._broadcast_slots.launch('extra', layer_id, physical.device):
            if warm < pages:
                incoming = transfer[warm:]
                if owner_buffer is not None:
                    torch.index_select(owner_buffer, 0, physical[warm:], out=incoming)
                with comm.change_state(enable=True):
                    comm.broadcast(incoming, owner)
            physical.record_stream(torch.cuda.current_stream(physical.device))
    import stack_evidence as evidence
    if evidence.folder:evidence.hit("early-pages",layer_id,len(ends),pages,warm)
    pool._a6_pending = Pending(History(rid, layer_id, context, arena.data_ptr(), start), ratio, page, transfer,
                               selected, physical, read_indices, pool._pool_num_pages(cache_pool),
                               owner_buffer, owner, warm, mode == 2)


def finish(pool, batch, layer, indices, **kwargs):
    pending = getattr(pool, '_a6_pending', None)
    if pending is None:
        if layer==20:pool._a6_history=None
        return pool.prefetch_low_ratio_extra_layer(layer, indices, **kwargs)
    packed=len(batch.rids)>1
    rid=tuple(batch.rids) if packed else batch.rids[0]
    stop=tuple(map(int,batch.seq_lens_cpu)) if packed else int(batch.seq_lens_cpu[0])
    if (pending.history.layer!=layer or pending.history.rid!=rid or pending.history.stop!=stop):
        raise RuntimeError('C1 transfer was not consumed by its originating chunk')
    from sglang.srt.mem_cache.cp_cache_layer_split import deepseek_v4_pool as installed

    selected_cache = pool._batch_active_pages[pool._extra_family_name(pending.ratio)]
    selected_cache.selected_pages = pending.selected
    selected_cache.static_selected_pages = True
    # No device data from the transfer enters the index-only remap.
    pool._extra_remapped_indices = installed.remap_indices_to_staging(
        indices, pending.selected, pending.page, pending.max_pages, static_selected_pages=True)
    pool._extra_staging_layer_id = pool._extra_remapped_layer_id = layer
    if pool.source_layer_of(layer) == layer:
        pool._extra_full_read_key = (pending.ratio, layer)
    pool._a6_pending = None
    if pending.ratio == 1:
        pool._a6_history = pending.history
    tally(pool.cp_rank, 1)
    if pending.audit:
        if packed:
            # Compare actual physical source bytes with the resulting staged
            # bytes, independently on each page at the owner.
            pool._broadcast_slots.finish('extra',layer)
            if pending.owner_buffer is not None:
                for lo in range(0,len(pending.physical_pages),32):
                    src=pending.owner_buffer.index_select(0,pending.physical_pages[lo:lo+32])
                    assert torch.equal(src,pending.transfer[lo:lo+32])
        elif pending.ratio == 1:
            check(pool, layer, pending.history.stop, pending.warm, pending.transfer, pending.owner_buffer,
                  pending.owner_rank, pending.physical_pages, pending.read_indices, pending.selected, pending.max_pages)
        else:
            check_c2(pool, layer, pending, installed)
        tally(pool.cp_rank, 2)


def check_c2(pool, layer, pending, installed):
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel

    pool._broadcast_slots.finish('extra', layer)
    group = get_parallel().attn_cp_group.device_group
    owner = dist.get_global_rank(group, pending.owner_rank)
    exact = True
    for start in range(0, pending.transfer.shape[0], 128):
        interval = slice(start, start + 128)
        expected = torch.empty_like(pending.transfer[interval])
        if pending.owner_buffer is not None:
            torch.index_select(pending.owner_buffer, 0, pending.physical_pages[interval], out=expected)
        dist.broadcast(expected, src=owner, group=group)
        exact &= torch.equal(expected, pending.transfer[interval])
    remapped = installed.remap_indices_to_staging(pending.read_indices, pending.selected, pending.page,
                                                    pending.max_pages, static_selected_pages=True)
    logical = torch.arange(remapped.numel(), device=remapped.device, dtype=remapped.dtype)
    print('SCNET_A8_C2', pending.history.stop, layer, pool.cp_rank, int(exact),
          int(torch.equal(remapped, logical)), flush=True)


def transform_backend(source):
    beginning, method = source.split('    def _low_ratio_index_topk_dense(', 1)
    method = replace_once(method, '        q = _m67_query(indexer, layer, q_lora, pos, forward_batch)\n',
                          '        from a6_live_gate import launch as _a6_launch\n'
                          '        _a6_launch(self, pool, layer, forward_batch)\n\n'
                          '        q = _m67_query(indexer, layer, q_lora, pos, forward_batch)\n')
    return beginning + '    def _low_ratio_index_topk_dense(' + method


def transform_helpers(source):
    return replace_once(source, '            pool.prefetch_low_ratio_extra_layer(\n                layer_id,',
                        '            from a6_live_gate import finish as _a6_finish\n\n'
                        '            _a6_finish(\n                pool, forward_batch, layer_id,')


def install(entry):
    for module, transform in ((BACKEND, transform_backend), (HELPERS, transform_helpers)):
        if module in sys.modules:
            raise RuntimeError(f'A6 hook installed after {module}')
        existing = entry.transforms.get(module)
        entry.transforms[module] = (transform if existing is None else
                                    lambda source, old=existing, patch=transform: patch(old(source)))
