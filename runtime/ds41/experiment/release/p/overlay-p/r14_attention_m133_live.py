"""Scoped CP8 SWA staging with physical history and local current rows."""

from contextvars import ContextVar
from dataclasses import dataclass
import os

from attention_swa_owner import materialize as gather_k, remap_meta, replace_once


POOL = 'sglang.srt.mem_cache.cp_cache_layer_split.deepseek_v4_pool'
BACKEND = 'sglang.srt.layers.attention.deepseek_v4_backend'
PENDING = ContextVar('m133_swa_pending', default=None)
ARM = os.environ.get('SCNET_SWA_ARM','m133')
NONCE = os.environ.get(f'SCNET_{ARM.upper()}_NONCE', '')
DEFAULT = os.environ.get(f'SCNET_{ARM.upper()}_DEFAULT') == '1'
PARENT_ARM = os.environ.get('SCNET_SWA_PARENT_ARM','m133')
PARENT_SWA = ARM != PARENT_ARM and os.environ.get(f'SCNET_{PARENT_ARM.upper()}_DEFAULT') == '1'


@dataclass
class Store:
    batch: object
    layer: int
    context: int
    extent: int
    owner: int
    audit: bool
    layout: str
    values: dict


def prepare(layer, backend, pool, batch, overlap):
    if layer.compress_ratio == 0:
        from a30_swa_gate import prepare as pure_swa

        return pure_swa(Store, layer, backend, pool, batch, overlap)
    import torch
    from r14_attention_live_entry import CONFIG
    from sglang.srt.runtime_context import get_parallel

    rids = getattr(batch, 'rids', None)
    if not rids:return None
    if len(rids)>1 or (batch.extend_seq_lens_cpu is not None and sum(batch.extend_seq_lens_cpu)%8):
        from a30_swa_gate import eligible
        from ragged_swa import layout
        if not (overlap and (DEFAULT or PARENT_SWA) and layer.compress_ratio==2 and layer.indexer is None and layer.compressor is None):
            return None
        # Reuse the CP layout eligibility independently of layer type.
        from types import SimpleNamespace
        view=SimpleNamespace(layer_id=0,compress_ratio=0,indexer=None,compressor=None)
        if not eligible(view,backend,pool,batch):return None
        geom=layout(batch,pool.sliding_window)
        cache=backend.forward_metadata.sparse_prefill_cache
        if geom is None or cache is None or cache.swa_token_ids.numel()!=geom.rows+sum(geom.halos):return None
        return Store(batch,layer.layer_id,sum(batch.seq_lens_cpu),geom.rows,pool._get_layer_owner_rank(layer.layer_id),False,'paged-ragged',{}),False
    rid = rids[0]
    trial_prefix = f'scnet-{ARM}-{NONCE}-'
    tagged = bool(NONCE and rid.startswith(trial_prefix))
    audit = bool(NONCE and rid.startswith(f'r14-attention-{NONCE}-') and f'-{ARM}-audit-' in rid)
    contexts, extents = batch.seq_lens_cpu, batch.extend_seq_lens_cpu
    metadata = backend.forward_metadata
    cache = getattr(metadata, 'sparse_prefill_cache', None)
    if audit and layer.layer_id in (3,4) and getattr(pool,'cp_rank',-1) == 0:
        print('SCNET_SWA_ELIGIBILITY',layer.layer_id,int(overlap),layer.compress_ratio,
              int(layer.indexer is not None),int(layer.compressor is not None),
              list(contexts) if contexts is not None else [],
              list(extents) if extents is not None else [],
              getattr(cache,'num_reqs',0),0 if cache is None else cache.swa_token_ids.numel(),
              int(batch.attn_cp_metadata is not None),int(metadata.late_layer_tail is not None),
              int(pool.request_window is not None),pool.get_swa_key_layout().name,flush=True)
    if not (overlap and layer.compress_ratio == 2 and layer.indexer is None
            and layer.compressor is None and contexts is not None and len(contexts) == 1
            and extents is not None and len(extents) == 1 and int(extents[0]) > 0
            and int(extents[0]) % 8 == 0 and cache is not None and cache.num_reqs == 1
            and batch.attn_cp_metadata is not None and not torch.cuda.is_current_stream_capturing()
            and metadata.late_layer_tail is None and pool.request_window is None
            and pool.get_swa_key_layout().name == 'V4'
            and get_parallel().attn_cp_size == 8):
        return None
    context, extent = int(contexts[0]), int(extents[0])
    enabled = audit or (rid.startswith(trial_prefix + 'trial-') if tagged else DEFAULT)
    if tagged and layer.layer_id == 3 and context == 32768 and pool.cp_rank == 0:
        print(f'SCNET_{ARM.upper()}_ROUTED',rid,int(enabled),flush=True)
    if not enabled and not PARENT_SWA:
        return None
    history = min(context - extent, pool.sliding_window - 1)
    if cache.swa_token_ids.numel() != history + extent:
        return None
    owner = pool._get_layer_owner_rank(layer.layer_id)
    trial=None
    entry={'layout':'paged-collective-overlap'}
    if entry['layout'].startswith('paged-'):
        from sglang.srt.layers.attention.dsa.utils import is_dsa_prefill_cp_round_robin_split
        from sglang.srt.layers.cp.utils import enable_cp_v2

        if (enable_cp_v2() or not is_dsa_prefill_cp_round_robin_split()
                or getattr(batch.attn_cp_metadata,'gather_index',None) is not None):
            return None
    return (Store(batch,layer.layer_id,context,extent,owner,audit and trial is not None,entry['layout'],{}),
            entry['layout'] == 'physical-rank-major-halo')


def gather(function, active, x, batch, stream):
    if active is not None and active[0].layout.startswith('paged-'):
        return x,False
    use_rank_major = active is not None and active[1]
    return gather_k(function, ('h3',) if use_rank_major else (), x, batch, stream)


def store(pool, active, rank_major, **values):
    write = pool.set_swa_key_buffer_radix_fused_norm_rope
    if active is None:
        write(**values)
        return None
    state, _ = active
    if state.layout.startswith('paged-'):
        state.values = values
        return state
    if rank_major:
        positions, slots = remap_meta(state.batch, values['positions'], values['swa_loc'])
        values = {**values, 'positions': positions, 'swa_loc': slots}
    write(**values)
    state.values = values
    return state


def prefetch(function, pool, layer, batch, local_write):
    token = PENDING.set(local_write)
    try:
        function(pool, layer, batch)
    finally:
        PENDING.reset(token)


def launch(function, pool, layer, indices, owner_buf, staging, selected, page, capacity, static,
           read_indices):
    state = PENDING.get()
    pool._m133_swa_workspace = None
    pool._m139_wire = None
    if state is None:
        return function(layer, indices, owner_buf, staging, selected, page, capacity,
                        broadcast_kind='swa', remap_indices=False, selected_pages_static=static)

    import torch
    from sglang.kernels.ops.attention.dsv4 import fused_k_norm_rope_flashmla
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.mem_cache.cp_cache_layer_split import deepseek_v4_pool as installed
    from r14_attention_swa_halo import move_history

    if state.layout=='paged-ragged':
        from ragged_swa import launch as launch_ragged
        return launch_ragged(pool,state,indices,owner_buf,staging,page,read_indices)
    history = min(state.context - state.extent, pool.sliding_window - 1)
    assert state.layer == layer and read_indices is not None
    assert read_indices.numel() == history + state.extent and page == 256
    values = state.values
    full_slots = values['swa_loc']
    past_slots = read_indices[:history]
    assert full_slots.numel() == state.extent
    if state.layout.startswith('paged-'):
        from r14_attention_m139_paged_live import launch_wire

        return launch_wire(pool,state,indices,owner_buf,staging,page,read_indices)
    # All Reuse layers share the same physical destination mapping for this chunk.
    key = (full_slots.data_ptr(), read_indices.data_ptr(), selected.data_ptr(), history)
    saved = getattr(state.batch, '_m133_swa_remaps', None)
    if saved is None or saved[0] != key:
        remap = installed.remap_indices_to_staging
        local_slots = remap(full_slots, selected, page, capacity, static_selected_pages=static)
        compact_reads = remap(read_indices, selected, page, capacity, static_selected_pages=static)
        saved = (key, local_slots.contiguous(), compact_reads.contiguous(), full_slots, read_indices, selected)
        state.batch._m133_swa_remaps = saved
    _, local_slots, compact_reads, *_ = saved
    compact_past = compact_reads[:history]
    owner = pool.cp_rank == state.owner
    assert owner == (owner_buf is not None)
    # The workspace consumer can read original slots on the owner, avoiding
    # the full staging copy on that rank.
    pool._m133_swa_workspace = (layer, owner, state, selected, compact_reads, read_indices)
    packet = torch.empty((history, 584),device=indices.device,dtype=torch.uint8) if history else None
    comm = installed.get_pynccl_broadcast_comm()
    with pool._broadcast_slots.launch('swa', layer, indices.device):
        if history:
            if owner:
                move_history(owner_buf, past_slots, packet, page)
            with comm.change_state(enable=True):
                comm.broadcast(packet, state.owner)
            if not owner:
                move_history(staging, compact_past, packet, page, writing=True)
        if not owner:
            fused_k_norm_rope_flashmla(kv=values['kv'],kv_weight=values['kv_weight'],
                eps=values['eps'],freqs_cis=values['freqs_cis'],positions=values['positions'],
                out_loc=local_slots,kvcache=staging,page_size=page,layout=KVLayout.V4)
        stream = torch.cuda.current_stream(indices.device)
        for value in (packet,past_slots,compact_reads,local_slots,*values.values()):
            if isinstance(value,torch.Tensor):
                value.record_stream(stream)


def workspace(pool, layer, original):
    """Select the appropriate source only at the existing SWA dequant boundary."""
    wire = getattr(pool,'_m139_wire',None)
    if wire is not None and wire.layer == layer:
        assert original is wire.original
        return wire.data,wire.indices
    info = getattr(pool, '_m133_swa_workspace', None)
    if info is None or info[0] != layer:
        return pool.get_swa_key_buffer_radix(layer), pool.remap_flat_token_ids_for_read(
            layer, original, family='swa')
    _, owner, state, selected, compact, earlier = info
    assert original is earlier
    return (pool.get_swa_raw_buffer(layer), original) if owner else (
        pool.get_swa_key_buffer_radix(layer), compact)


def verify(pool, layer):
    import torch
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel
    from r14_attention_swa_halo import move_history

    wire = getattr(pool,'_m139_wire',None)
    if wire is not None and wire.layer == layer:
        from r14_attention_m139_paged_live import verify_wire

        result = verify_wire(pool,wire)
        if layer in (0, 1):
            from a30_swa_gate import record

            record(pool, layer, result)
        return result
    info = getattr(pool, '_m133_swa_workspace', None)
    if info is None or info[0] != layer or not info[2].audit:
        return
    _, owner, state, selected, compact, original = info
    staging = pool._get_staging_buffer('swa')
    reference = torch.empty_like(staging[:selected.numel()])
    page = pool.get_swa_key_page_size()
    base = pool.get_swa_raw_buffer(layer) if owner else None
    if owner:
        torch.index_select(base, 0, selected.clamp_min(0).long(), out=reference)
    group = get_parallel().attn_cp_group.device_group
    dist.broadcast(reference, src=dist.get_global_rank(group,state.owner), group=group)
    expected = torch.empty((original.numel(),584),device=staging.device,dtype=torch.uint8)
    observed = torch.empty_like(expected)
    move_history(reference, compact, expected, page)
    move_history(base if owner else staging, original if owner else compact, observed, page)
    durable = True
    if owner:
        # For the rank-major arm, compare the actual durable producer first
        # with the unmodified logical iteration over the same input rows.
        values = state.values
        positions, slots = values['positions'], values['swa_loc']
        ordered_states = getattr(state.batch, '_r14_swa_rank_major_meta', None)
        if ordered_states is not None and ordered_states[1][0] is positions:
            from sglang.srt.layers.utils.hcu_cp_utils import _interleave_cp_output
            kv = _interleave_cp_output(values['kv'].clone(),8)
            pool.set_swa_key_buffer_radix_fused_norm_rope(
                **{**values, 'kv':kv,'positions':ordered_states[2],'swa_loc':ordered_states[3]})
            after = torch.empty_like(observed)
            move_history(base, original, after, page)
            durable = torch.equal(after, observed)
    print('SCNET_M133_SWA',state.context,layer,pool.cp_rank,int(torch.equal(expected,observed)),
          int(durable),flush=True)


def transform_model(source):
    # Reuse the exact attachment points validated by the earlier owner-store
    # experiment while binding a different gather and publication protocol.
    from attention_swa_owner import transform_model as owner_hook

    installed = 'from attention_swa_owner import candidates as _swa_arms, materialize as _swa_materialize'
    code = source if installed in source else owner_hook(source)
    replacements = (
        (installed,
         'from r14_attention_m133_live import prepare as _swa_arms, gather as _swa_materialize'),
        ('from attention_swa_owner import store as _swa_owner_store',
         'from r14_attention_m133_live import store as _swa_owner_store'),
        ('self, swa_pool, forward_batch, swa_arms, swa_rank_major,',
         'swa_pool, swa_arms, swa_rank_major,'),
        ('from attention_swa_owner import prefetch as _prefetch_owner_swa',
         'from r14_attention_m133_live import prefetch as _prefetch_owner_swa'),
        ("getattr(pool, '_r14_owner_write_audit', None)",
         "(getattr(pool, '_m133_swa_workspace', None) or getattr(pool, '_m139_wire', None))"),
        ('from attention_swa_owner import verify as _verify_owner_swa',
         'from r14_attention_m133_live import verify as _verify_owner_swa'),
        ('else forward_batch.positions[: kv.shape[0]]',
         'else forward_batch.positions[: (swa_arms[0].extent if swa_arms is not None else kv.shape[0])]'),
    )
    for old, new in replacements:
        code = replace_once(code,old,new)
    code=replace_once(code,'                swa_arms = _swa_arms(', '                forward_batch._stack_local_kv_rows = len(kv)\n                swa_arms = _swa_arms(')
    return code


def transform_pool(source):
    from attention_swa_owner import transform_pool as owner_hook

    installed = 'from attention_swa_owner import launch as _launch_owner_write'
    code = source if installed in source else owner_hook(source)
    code = replace_once(code, installed,
                        'from r14_attention_m133_live import launch as _launch_owner_write')
    return replace_once(code, 'selected_pages,page_size,max_pages,swa_cache.static_selected_pages)',
                        'selected_pages,page_size,max_pages,swa_cache.static_selected_pages,read_indices)')


def transform_backend(source):
    old = '''        swa_token_ids = cache.swa_token_ids
        if is_cp_cache_layer_split_deepseek_v4_pool(token_to_kv_pool):
            swa_token_ids = token_to_kv_pool.remap_flat_token_ids_for_read(
                layer_id, swa_token_ids, family="swa"
            )
'''
    new = '''        swa_token_ids = cache.swa_token_ids
        swa_read_buffer = None
        if is_cp_cache_layer_split_deepseek_v4_pool(token_to_kv_pool):
            from r14_attention_m133_live import workspace as _m133_workspace

            swa_read_buffer, swa_token_ids = _m133_workspace(token_to_kv_pool, layer_id, swa_token_ids)
'''
    code = replace_once(source,old,new)
    source_buffer = ('swa_read_buffer if swa_read_buffer is not None else '
                     'token_to_kv_pool.get_swa_key_buffer_radix(layer_id)')
    code = replace_once(code, '                token_to_kv_pool.get_swa_key_buffer_radix(layer_id).view(torch.uint8),',
                        f'                ({source_buffer}).view(torch.uint8),')
    return replace_once(code, '                token_to_kv_pool.get_swa_key_buffer_radix(layer_id),\n                swa_token_ids,',
                        f'                ({source_buffer}),\n                swa_token_ids,')


def install(entry, model):
    import sys

    for symbol, transform in ((model,transform_model),(POOL,transform_pool),(BACKEND,transform_backend)):
        if symbol in sys.modules:
            raise RuntimeError(f'{symbol} was loaded before the SWA publication hook')
        previous = entry.transforms.get(symbol)
        entry.transforms[symbol] = (transform if previous is None else
                                    lambda source, fn=transform, parent=previous: fn(parent(source)))
