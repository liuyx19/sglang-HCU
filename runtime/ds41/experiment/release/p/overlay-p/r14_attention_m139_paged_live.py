"""One native-page SWA AllGather used directly by the sparse prefill consumer."""

from dataclasses import dataclass


@dataclass
class Wire:
    layer: int
    state: object
    data: object
    indices: object
    original: object
    owner_buffer: object
    page: int


def launch_wire(pool,state,query_indices,owner_buffer,staging,page,original):
    import torch
    from sglang.kernels.ops.attention.dsv4 import fused_k_norm_rope_flashmla
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.layers.utils import hcu_cp_utils as cp
    from sglang.srt.runtime_context import get_parallel
    from r14_attention_swa_halo import copy_paged_rows

    values = state.values
    rank = pool.cp_rank
    local, positions, durable_slots = values['kv'],values['positions'],values['swa_loc']
    rows = state.extent//8
    history = original.numel()-state.extent
    local_pages = (rows+page-1)//page
    cards = get_parallel().attn_cp_group
    packet_pages = local_pages+int(history>0)
    stride = staging.stride(0)
    assert local.shape == (rows,512) and positions.numel() == state.extent
    assert durable_slots.numel() == state.extent and staging.shape[1] == stride
    identity = (positions.data_ptr(), original.data_ptr(), durable_slots.data_ptr(),history,packet_pages)
    cached = getattr(state.batch,'_m139_paged_meta',None)
    if cached is None or cached[0] != identity:
        logical = torch.arange(state.extent,device=local.device,dtype=torch.int32)
        current_wire = (logical%8)*packet_pages*page + logical//8
        local_write = torch.arange(rows,device=local.device,dtype=torch.int32)
        halo_write = torch.arange(history,device=local.device,dtype=torch.int32)+local_pages*page
        cached = (identity,current_wire,local_write,halo_write,positions[rank::8].contiguous(),
                  original,positions,durable_slots)
        state.batch._m139_paged_meta = cached
    _,current_wire,local_write,halo_write,local_positions,*_ = cached
    history_ids = original[:history].contiguous()
    halo_read = halo_write+state.owner*packet_pages*page
    wire_ids = torch.cat((halo_read,current_wire)).to(original.dtype)
    wire_ids.masked_fill_(original < 0,-1)
    with cp.use_symmetric_memory(cards,disabled=not cp.is_allocation_symmetric()):
        send = torch.empty((packet_pages,stride),device=local.device,dtype=torch.uint8)
        gathered = torch.empty((8*packet_pages,stride),device=local.device,dtype=torch.uint8)

    def exchange():
        fused_k_norm_rope_flashmla(kv=local,kv_weight=values['kv_weight'],eps=values['eps'],
            freqs_cis=values['freqs_cis'],positions=local_positions,out_loc=local_write,
            kvcache=send,page_size=page,layout=KVLayout.V4)
        if history and owner_buffer is not None:
            copy_paged_rows(owner_buffer,history_ids,send,halo_write,page,block=4)
        cp.attn_cp_all_gather_into_tensor(gathered,send)
        if owner_buffer is not None:
            block = 16 if state.layout.endswith('-16') else 8
            copy_paged_rows(gathered,current_wire,owner_buffer,durable_slots,page,block=block)

    from contextlib import nullcontext

    marked = torch.profiler.record_function(f'SCNET_A30_SWA_L{state.layer}') if state.layer in (0, 1) else nullcontext()
    with marked:
        if state.layout == 'paged-collective':
            exchange()
            with pool._broadcast_slots.launch('swa',state.layer,query_indices.device):
                pass
        else:
            with pool._broadcast_slots.launch('swa',state.layer,query_indices.device):
                exchange()
                stream = torch.cuda.current_stream(query_indices.device)
                for tensor in (send,gathered,history_ids,halo_write,local_write,current_wire,local_positions,*values.values()):
                    if isinstance(tensor,torch.Tensor):
                        tensor.record_stream(stream)
    pool._m139_wire = Wire(state.layer,state,gathered,wire_ids,original,owner_buffer,page)


def verify_wire(pool,wire):
    state = wire.state
    if not state.audit:
        return

    import torch
    import torch.distributed as dist
    from sglang.srt.layers.cp.utils import cp_materialize_global_token_order
    from sglang.srt.runtime_context import get_parallel
    from r14_attention_swa_halo import move_history

    values = state.values
    group = get_parallel().attn_cp_group.device_group
    owner_global = dist.get_global_rank(group,state.owner)
    n_rows = wire.original.numel()
    data = torch.empty((n_rows,584),device=wire.data.device,dtype=torch.uint8)
    seen_owner = torch.empty_like(data) if wire.owner_buffer is not None else None
    if seen_owner is not None:
        move_history(wire.owner_buffer,wire.original,seen_owner,wire.page)
    global_k = cp_materialize_global_token_order(
        values['kv'],state.batch,torch.cuda.current_stream(wire.data.device))
    pool.set_swa_key_buffer_radix_fused_norm_rope(**{**values,'kv':global_k})
    del global_k
    expected = torch.empty_like(data)
    if wire.owner_buffer is not None:
        move_history(wire.owner_buffer,wire.original,expected,wire.page)
    dist.broadcast(expected,src=owner_global,group=group)
    move_history(wire.data,wire.indices,data,wire.page)
    owned = True if seen_owner is None else torch.equal(seen_owner,expected)
    matches = bool(torch.equal(expected,data)), bool(owned)
    print('SCNET_M133_SWA',state.context,wire.layer,pool.cp_rank,
          int(matches[0]),int(matches[1]),flush=True)
    return matches
