"""Retain immutable C1 pages in unused high addresses of the existing Extra arena."""

from dataclasses import dataclass
import os
import sys

from attention_swa_owner import replace_once


HELPERS = 'sglang.srt.mem_cache.cp_cache_layer_split.deepseek_v4_helpers'
CHUNK = 32768
PAGE = 256
ARM = os.environ.get('SCNET_C1_HISTORY_ARM','m141')
NONCE = os.environ.get(f'SCNET_{ARM.upper()}_NONCE','')
DEFAULT = os.environ.get(f'SCNET_{ARM.upper()}_DEFAULT') == '1'


@dataclass
class History:
    rid: str
    layer: int
    stop: int
    arena: int
    start: int


def mode(batch):
    ids = getattr(batch,'rids',None)
    if not ids or len(ids) != 1:
        return '',False,False,False
    rid, = ids
    trial = f'scnet-{ARM}-{NONCE}-'
    audit = bool(NONCE and rid.startswith(f'r14-attention-{NONCE}-') and f'-{ARM}-audit-' in rid)
    tagged = bool(NONCE and rid.startswith(trial))
    enabled = audit or (rid.startswith(trial+'trial-') if tagged else DEFAULT)
    return rid,enabled,audit,tagged


def stage(pool, batch, layer_id, indices, *, read_indices, num_reqs, read_token_capacity,
          cache_full_read):
    if pool.compression_ratios[layer_id] != 1:
        return pool.prefetch_low_ratio_extra_layer(layer_id,indices,read_indices=read_indices,
            num_reqs=num_reqs,read_token_capacity=read_token_capacity,cache_full_read=cache_full_read)

    import torch
    from sglang.srt.mem_cache.cp_cache_layer_split import deepseek_v4_pool as installed

    def original():
        pool._m141_c1_history = None
        return pool.prefetch_low_ratio_extra_layer(layer_id,indices,read_indices=read_indices,
            num_reqs=num_reqs,read_token_capacity=read_token_capacity,cache_full_read=cache_full_read)

    rid,enabled,audit,tagged = mode(batch)
    extents = batch.extend_seq_lens_cpu
    contexts = batch.seq_lens_cpu
    if tagged and layer_id == 20 and pool.cp_rank == 0 and contexts is not None and len(contexts) == 1:
        if int(contexts[0]) == CHUNK:
            print(f'SCNET_{ARM.upper()}_ROUTED',rid,int(enabled),flush=True)
    if not (enabled and layer_id == 20 and pool.cp_size == 8 and cache_full_read and num_reqs == 1
            and read_indices is not None and extents is not None and len(extents) == 1
            and contexts is not None and len(contexts) == 1 and int(extents[0]) >= 30000
            and int(extents[0]) % 8 == 0 and pool.request_window is None
            and not torch.cuda.is_current_stream_capturing()):
        return original()
    context,extent = int(contexts[0]),int(extents[0])
    prefix = context-extent
    if not (context <= 262144 and prefix >= 0 and prefix % CHUNK == 0
            and read_indices.numel() == context and pool.get_extra_key_page_size(layer_id) == PAGE
            and pool.get_extra_key_layout(layer_id).name == 'V4'):
        return original()
    cache = pool.kv_pools[1]
    arena = pool._get_staging_buffer('extra_c1')
    others = [pool._staging.get_existing(pool._extra_family_name(ratio)) for ratio in pool.kv_pools
              if ratio not in (0,1)]
    lower_bytes = max((b.nbytes for b in others if b is not None and b.data_ptr() == arena.data_ptr()),
                      default=0)
    page_bytes = arena.stride(0)*arena.element_size()
    start = (lower_bytes+page_bytes-1)//page_bytes
    pages = (context+PAGE-1)//PAGE
    if start+pages > arena.shape[0]:
        return original()

    prior = getattr(pool,'_m141_c1_history',None)
    warm = (prefix//PAGE if prior is not None and
            (prior.rid,prior.layer,prior.stop,prior.arena,prior.start) ==
            (rid,layer_id,prefix,arena.data_ptr(),start) else 0)
    assert warm <= pages
    physical_pages = (read_indices[::PAGE]//PAGE).long().contiguous()
    max_pages = pool._pool_num_pages(cache)
    selected = torch.full((start+pages,),-1,device=indices.device,dtype=torch.int32)
    selected[start:].copy_(physical_pages)
    read_cache = pool._batch_active_pages['extra_c1']
    source = pool.source_layer_of(layer_id)
    owner_rank = pool._get_layer_owner_rank(source)
    owner = pool.cp_rank == owner_rank
    owner_buffer = cache.kv_buffer[pool._low_owner_local_by_source[source]] if owner else None

    pool.wait_layer_transfer(layer_id)
    pool._clear_extra_read_state()
    pool._extra_full_read_key = None
    pool._broadcast_slots.clear('extra')
    read_cache.selected_pages = selected
    read_cache.static_selected_pages = True
    comm = installed.get_pynccl_broadcast_comm()
    with pool._broadcast_slots.launch('extra',layer_id,indices.device):
        if warm < pages:
            incoming = arena[start+warm:start+pages]
            if owner:
                torch.index_select(owner_buffer,0,physical_pages[warm:],out=incoming)
            with comm.change_state(enable=True):
                comm.broadcast(incoming,owner_rank)
        # Keep the generic pool indices valid for every downstream consumer.
        pool._extra_remapped_indices = installed.remap_indices_to_staging(
            indices,selected,PAGE,max_pages,static_selected_pages=True)
        stream = torch.cuda.current_stream(indices.device)
        for value in (physical_pages,selected,indices):
            value.record_stream(stream)
    pool._extra_staging_layer_id = layer_id
    pool._extra_remapped_layer_id = layer_id
    if source == layer_id:
        pool._extra_full_read_key = (1,source)
    pool._m141_c1_history = History(rid,layer_id,context,arena.data_ptr(),start)

    if audit:
        check(pool,layer_id,context,warm,arena[start:start+pages],owner_buffer,owner_rank,
              physical_pages,read_indices,selected,max_pages)


def check(pool, layer, context, warm, stage_view, owner_buffer, owner_rank,
          physical_pages, read_indices, selected, max_pages):
    import torch
    import torch.distributed as dist
    from sglang.srt.mem_cache.cp_cache_layer_split import deepseek_v4_pool as installed
    from sglang.srt.runtime_context import get_parallel

    pool._broadcast_slots.finish('extra',layer)
    group = get_parallel().attn_cp_group.device_group
    owner = dist.get_global_rank(group,owner_rank)
    same = True
    for start in range(0,stage_view.shape[0],128):
        interval = slice(start,start+128)
        reference = torch.empty_like(stage_view[interval])
        if owner_buffer is not None:
            torch.index_select(owner_buffer,0,physical_pages[interval],out=reference)
        dist.broadcast(reference,src=owner,group=group)
        same = torch.equal(reference,stage_view[interval]) and same
    rebased = installed.remap_indices_to_staging(read_indices,selected,PAGE,max_pages,
                                               static_selected_pages=True)
    pos = selected.numel()-stage_view.shape[0]
    expected = torch.arange(context,device=rebased.device,dtype=rebased.dtype)+pos*PAGE
    print('SCNET_M141_C1',context,layer,pool.cp_rank,warm,int(same),int(torch.equal(rebased,expected)),flush=True)


def transform(source):
    before = '            pool.prefetch_low_ratio_extra_layer(\n                layer_id,'
    after = ('            from r14_attention_m141_c1_live import stage as _m141_stage\n\n'
             '            _m141_stage(\n                pool, forward_batch, layer_id,')
    return replace_once(source,before,after)


def install(entry):
    if HELPERS in sys.modules:
        raise RuntimeError('LayerSplit helpers were loaded before the C1 page-retention hook')
    parent = entry.transforms.get(HELPERS)
    entry.transforms[HELPERS] = transform if parent is None else lambda source:transform(parent(source))
