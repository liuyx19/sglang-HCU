"""Defer the stock Reuse-layer owner store to its existing SWA broadcast stream."""

from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial


POOL = 'sglang.srt.mem_cache.cp_cache_layer_split.deepseek_v4_pool'
PENDING = ContextVar('reuse_swa_owner_write', default=None)


@dataclass
class OwnerWrite:
    layer: int
    context: int
    audit: bool
    overlap: bool
    write: object
    reference_write: object


def candidates(layer, backend, pool, batch, overlap):
    import torch
    from r14_attention_live_entry import CONFIG, current_arms
    from sglang.srt.runtime_context import get_parallel

    spans = batch.seq_lens_cpu
    extent = batch.extend_seq_lens_cpu
    allowed = (overlap and layer.compress_ratio == 2 and layer.indexer is None
                and layer.compressor is None and spans is not None and len(spans) == 1
                and extent is not None and len(extent) == 1 and int(extent[0]) % 8 == 0
                and batch.attn_cp_metadata is not None and not torch.cuda.is_current_stream_capturing()
                and backend.forward_metadata.late_layer_tail is None and get_parallel().attn_cp_size == 8)
    if not allowed:
        return ()
    arms = current_arms(batch)
    context = int(spans[0])
    owner = pool._get_layer_owner_rank(layer.layer_id)
    return tuple(name for name in ('h2','h3') if name in arms and any(
        e['context']==context and e['layer']==layer.layer_id and e['owner']==owner
        and e['rows']==int(extent[0])//8 for e in CONFIG.get(name,())))


def materialize(function, active, x, batch, stream):
    if 'h3' not in active:
        return function(x,batch,stream), False

    from sglang.srt.layers.attention.dsa.utils import is_dsa_prefill_cp_round_robin_split
    from sglang.srt.layers.cp.utils import enable_cp_v2
    from sglang.srt.layers.utils import hcu_cp_utils as cp
    from sglang.srt.runtime_context import get_parallel

    if (enable_cp_v2() or not is_dsa_prefill_cp_round_robin_split()
            or getattr(batch.attn_cp_metadata,'gather_index',None) is not None):
        return function(x,batch,stream), False
    with cp.use_symmetric_memory(get_parallel().attn_cp_group,disabled=not cp.is_allocation_symmetric()):
        raw = x.new_empty((x.shape[0]*8,*x.shape[1:]))
    cp.attn_cp_all_gather_into_tensor(raw,x)
    return raw, True


def remap_meta(batch, positions, slots):
    key = (tuple(batch.rids or ()),int(batch.seq_lens_cpu[0]),positions.data_ptr(),slots.data_ptr(),
           tuple(positions.shape),tuple(slots.shape))
    current = getattr(batch,'_r14_swa_rank_major_meta',None)
    if current is not None and current[0] == key:
        return current[1]
    data = tuple(t.reshape(-1,8).T.contiguous().reshape(t.shape) for t in (positions,slots))
    batch._r14_swa_rank_major_meta = (key,data,positions,slots)
    return data


def store(layer, pool, batch, active, rank_major, **kwargs):
    from r14_attention_live_entry import audit_requested

    overlap = 'h2' in active
    write = pool.set_swa_key_buffer_radix_fused_norm_rope
    if not overlap and not rank_major:
        write(**kwargs)
        return None
    debug = audit_requested(batch)
    original = kwargs
    if rank_major:
        positions, slots = remap_meta(batch,kwargs['positions'],kwargs['swa_loc'])
        kwargs = {**kwargs,'positions':positions,'swa_loc':slots}
    ref = None
    if debug and pool._owns_swa_layer_id(layer.layer_id):
        if rank_major:
            from sglang.srt.layers.utils.hcu_cp_utils import _interleave_cp_output

            # Keep the rank-major buffer intact for the candidate writer.
            ordered = _interleave_cp_output(original['kv'].clone(),8)
            original = {**original,'kv':ordered}
        ref = partial(write,**original)
    return OwnerWrite(layer.layer_id,int(batch.seq_lens_cpu[0]),debug,overlap,partial(write,**kwargs),ref)


def prefetch(function, pool, layer, forward_batch, writer):
    token = PENDING.set(writer)
    try:
        function(pool,layer,forward_batch)
    finally:
        PENDING.reset(token)


def launch(function, pool, layer, indices, owner_buf, staging, selected, page, capacity, static):
    import torch

    deferred = PENDING.get()
    arguments = {'broadcast_kind':'swa', 'remap_indices':False, 'selected_pages_static':static}
    payload = (layer,indices,owner_buf,staging,selected,page,capacity)
    if deferred is None:
        function(*payload,**arguments)
        return
    assert deferred.layer == layer
    if deferred.audit:
        if owner_buf is not None:
            deferred.reference_write()
        page_ids = selected.clamp_min(0) if static else selected
        active = max(1, selected.numel())
        reference = torch.empty_like(staging[:active])
        if owner_buf is not None:
            if selected.numel():
                torch.index_select(owner_buf,0,page_ids.long(),out=reference)
            else:
                reference.copy_(owner_buf[:1])
        pool._r14_owner_write_audit = (layer,deferred.context,reference,staging[:active],pool._get_layer_owner_rank(layer))
    if not deferred.overlap:
        if owner_buf is not None:
            deferred.write()
        function(*payload,**arguments)
        return
    with pool._broadcast_slots.launch('swa',layer,indices.device):
        if owner_buf is not None:
            deferred.write()
        function(*payload,**arguments,in_broadcast_slot=True)
        # The callback's tensor lifetime extends to the side stream's next use.
        if owner_buf is not None:
            stream = torch.cuda.current_stream(indices.device)
            for value in deferred.write.keywords.values():
                if isinstance(value,torch.Tensor):
                    value.record_stream(stream)


def verify(pool, layer):
    import torch
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel

    record = getattr(pool,'_r14_owner_write_audit',None)
    if record is None:
        return
    pool._r14_owner_write_audit = None
    expected_layer,context,reference,staging,owner = record
    assert expected_layer == layer
    parallel = get_parallel()
    group = parallel.attn_cp_group.device_group
    dist.broadcast(reference,src=dist.get_global_rank(group,owner),group=group)
    print('H2_ATTN_SWA_CHECK',context,layer,parallel.attn_cp_rank,int(torch.equal(reference,staging)),flush=True)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('The Reuse SWA path differs at ' + old.strip()[:75])
    return text.replace(old,new,1)


def transform_model(source):
    head, mark, tail = source.partition('    def _forward_prepare(\n')
    code, end, rest = tail.partition('\n    def ')
    assert mark and end
    line = '        x_linear = x_quant if x_quant is not None else x\n'
    code = replace_once(code,line,line+'        pending_swa_owner_store = None\n')
    before = '''                kv = cp_materialize_global_token_order(
                    kv.contiguous(),
                    forward_batch,
                    torch.cuda.current_stream(),
                )
                tail = attn_backend.forward_metadata.late_layer_tail
'''
    code = replace_once(code,before,'''                from attention_swa_owner import candidates as _swa_arms, materialize as _swa_materialize

                swa_pool = get_token_to_kv_pool()
                swa_arms = _swa_arms(self,attn_backend,swa_pool,forward_batch,overlap_layer_split_prefetch)
                kv, swa_rank_major = _swa_materialize(
                    cp_materialize_global_token_order,swa_arms,kv.contiguous(),forward_batch,torch.cuda.current_stream(),
                )
                tail = attn_backend.forward_metadata.late_layer_tail
''')
    call = '                get_token_to_kv_pool().set_swa_key_buffer_radix_fused_norm_rope(\n'
    code = replace_once(code,call,'''                from attention_swa_owner import store as _swa_owner_store

                pending_swa_owner_store = _swa_owner_store(
                    self, swa_pool, forward_batch, swa_arms, swa_rank_major,
''')
    call = '            maybe_prefetch_cp_kv_swa(pool, self.layer_id, forward_batch)\n'
    code = replace_once(code,call,'''            if pending_swa_owner_store is None:
                maybe_prefetch_cp_kv_swa(pool, self.layer_id, forward_batch)
            else:
                from attention_swa_owner import prefetch as _prefetch_owner_swa

                _prefetch_owner_swa(maybe_prefetch_cp_kv_swa,pool,self.layer_id,forward_batch,pending_swa_owner_store)
''')
    check = '            maybe_wait_cp_kv_swa_prefetch(pool, self.layer_id, forward_batch)\n'
    rest = replace_once(rest,check,check+'''            if getattr(pool, '_r14_owner_write_audit', None) is not None:
                from attention_swa_owner import verify as _verify_owner_swa

                _verify_owner_swa(pool,self.layer_id)
''')
    return head+mark+code+end+rest


def transform_pool(source):
    head, mark, tail = source.partition('    def prefetch_swa_layer(\n')
    code, end, rest = tail.partition('\n    def wait_swa_prefetch(')
    assert mark and end
    old = '''        self._compact_broadcast_for_read(
            layer_id,
            indices,
            owner_buf,
            staging,
            selected_pages,
            page_size,
            max_pages,
            broadcast_kind="swa",
            remap_indices=False,
            selected_pages_static=swa_cache.static_selected_pages,
        )
'''
    call = '''        from attention_swa_owner import launch as _launch_owner_write

        _launch_owner_write(self._compact_broadcast_for_read,self,layer_id,indices,owner_buf,staging,
                            selected_pages,page_size,max_pages,swa_cache.static_selected_pages)
'''
    return head+mark+replace_once(code,old,call)+end+rest


def install(entry, model):
    from sys import modules

    if POOL in modules:
        raise RuntimeError('LayerSplit pool loaded before the H2 import hook')
    model_parent = entry.transforms[model]
    pool_parent = entry.transforms.get(POOL)
    entry.transforms[model] = lambda source: transform_model(model_parent(source))
    entry.transforms[POOL] = transform_pool if pool_parent is None else lambda source: transform_pool(pool_parent(source))
