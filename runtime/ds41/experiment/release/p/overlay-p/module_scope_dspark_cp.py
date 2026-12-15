"""Native DSPARK operation order with bounded CP scratch. No change to draft or KV math."""
MODEL='sglang.srt.models.deepseek_v4'
DRAFT='sglang.srt.models.deepseek_v4_dspark'
WORKER='sglang.srt.speculative.dspark_components.dspark_worker_v2'
INJECTOR='sglang.srt.speculative.dspark_components.dspark_kv_inject'
LIMIT=128*1024**2
_checked=False

from xf_flow import draft as draft_transform, injector as injector_transform
def replace(s,a,b):
    assert s.count(a)==1, a[:100]
    return s.replace(a,b)

def defer(model,x,batch,tail):
    import torch
    from sglang.srt.layers.attention.dsa.utils import is_dsa_prefill_cp_round_robin_split
    batch._ds_cp_parts=None
    if (not getattr(model,'_ds_cp_bounded_enabled',False) or tail is not None or
        not batch.forward_mode.is_extend_without_speculative() or
        batch.encoder_swa_replay or getattr(batch,'pd_hidden_capture_layer_ids',None) is not None or
        not isinstance(x,torch.Tensor) or x.ndim not in (2,3) or x.shape[0]==0 or
        model.cp_size<=1 or not is_dsa_prefill_cp_round_robin_split() or
        getattr(batch.attn_cp_metadata,'gather_index',None) is not None or
        torch.cuda.is_current_stream_capturing()):
        return False
    nr=x.shape[0]
    bytes_full=x.numel()*x.element_size()*model.cp_size
    if bytes_full<=LIMIT:return False
    # Each local row corresponds to cp_size consecutive global rows.
    cap=max(1,LIMIT//(bytes_full//nr))
    part=1<<(cap.bit_length()-1)
    batch._ds_cp_parts=(int(model.cp_size),int(part))
    return True

def bounded_inject(worker,target,parts,cache_loc,positions,state_slot,final_pos,indices,projected):
    global _checked
    from types import SimpleNamespace
    import torch
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.layers.utils.hcu_cp_utils import cp_all_gather_rerange_output
    cp,rows=parts
    assert indices is None and not projected and worker._is_pd_prefill and worker._draft_is_moe
    n=positions.shape[0]
    assert cache_loc.shape[0]==n and n<=cp*target.shape[0] and target.ndim==2
    from xf_flow import compact
    if compact(worker,target,parts,cache_loc,positions,state_slot,final_pos):return
    par=get_parallel()
    # The equal interleave code only reads gather_index. No batch object or old
    # allocation needs to survive across the model -> draft worker handoff.
    fb=SimpleNamespace(attn_cp_metadata=SimpleNamespace(gather_index=None))
    stream=torch.cuda.current_stream()
    chunks=0
    for start in range(0,target.shape[0],rows):
        lo=cp*start
        if lo>=n:break
        local=target[start:start+rows].contiguous()
        gathered=cp_all_gather_rerange_output(local,cp,fb,stream,chunk_large_output=True)
        assert gathered.shape==(local.shape[0]*cp,local.shape[1])
        if not _checked:
            rank=par.attn_cp_group.rank_in_group
            assert torch.equal(gathered[rank::cp].contiguous().view(torch.uint8),local.view(torch.uint8))
        hi=min(lo+gathered.shape[0],n)
        worker._kv_injector.inject_target_hidden(
            target_hidden=gathered[:hi-lo],cache_loc=cache_loc[lo:hi],positions=positions[lo:hi],
            state_slot=None if state_slot is None else state_slot[lo:hi],
            final_pos=None if final_pos is None else final_pos[lo:hi],
            target_hidden_is_projected=False)
        del gathered,local
        chunks+=1
    if not _checked:
        import os
        nbytes=rows*cp*target.shape[1]*target.element_size()
        os.write(1,f'DSPARK_CP_ORDER_OK {rank} segments {chunks} actual {n} local_rows {rows} max_bytes {nbytes}\n'.encode())
        _checked=True

def model_transform(source):
    source=replace(source,"            if capture_dspark:\n                pd_aux_hidden = (\n",
        "            from module_scope_dspark_cp import defer as _ds_defer\n"
        "            if capture_dspark and not _ds_defer(self, pd_aux_hidden, forward_batch, tail):\n"
        "                pd_aux_hidden = (\n")
    # LogitsProcessor normally indexes the *global* last row of the aux
    # tensor, even under FULL capture. The result is unconditionally
    # overwritten by the model's PD output below. Never expose rank-local aux
    # rows to global logit indices; the LM head still uses global main states.
    key="            logits_metadata,\n            aux_hidden_states,\n            hidden_states_before_norm=(\n"
    source=replace(source,key,
        "            logits_metadata,\n"
        "            None if getattr(forward_batch, '_ds_cp_parts', None) is not None else aux_hidden_states,\n"
        "            hidden_states_before_norm=(\n")
    return replace(source,"            packed_pd_aux_hidden = pack_aux_hidden_states(pd_aux_hidden_states)\n",
        "            packed_pd_aux_hidden = pack_aux_hidden_states(pd_aux_hidden_states)\n"
        "            output._ds_cp_parts = getattr(forward_batch,'_ds_cp_parts',None)\n")

def worker_transform(source):
    marker="        if self._target_hidden_projection_enabled and get_parallel().tp_rank == 0:\n"
    source=replace(source,marker,
        "        if _is_hcu and self._is_pd_prefill and self._draft_is_moe and self.ps.pp_size == 1 and not self._target_hidden_projection_enabled:\n"
        "            _target = self.target_worker.model_runner.model\n"
        "            if getattr(_target,'model',None) is not None: _target.model._ds_cp_bounded_enabled = True\n"+marker)
    old="""            self._kv_injector.inject_target_hidden(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
                state_slot=state_slot,
                final_pos=final_pos,
                target_hidden_is_projected=target_hidden_is_projected,
            )
"""
    key=old+"        elif self._use_full_projection_prefill:\n"
    block="""            _parts = getattr(logits_output,'_ds_cp_parts',None)
            if _parts is not None:
                from module_scope_dspark_cp import bounded_inject
                bounded_inject(self,target_hidden,_parts,cache_loc,positions,state_slot,final_pos,
                               token_indices,target_hidden_is_projected)
            else:
"""
    return replace(source,key,block+''.join('    '+s for s in old.splitlines(True))+
        "        elif self._use_full_projection_prefill:\n")
