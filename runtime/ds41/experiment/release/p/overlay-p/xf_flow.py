"""Pressure-aware CP scheduling + single-owner DSPARK projection on X449E."""
from xp_mode import policy,cfg,log
from types import SimpleNamespace
import threading
_local=threading.local()

def owner_ok(s,running):
    cid=s.chunked_req
    owner=cid if cid is not None else s.waiting_queue[0] if len(s.waiting_queue)==1 else None
    pending=getattr(getattr(s,'disagg_prefill_bootstrap_queue',None),'queue',None)
    return bool(owner is not None and len(s.waiting_queue)+int(cid is not None)==1
             and (cid is None or getattr(cid,'_xf_stream',False))
             and not pending and not s.disagg_prefill_inflight_queue
             and running.is_empty() and not getattr(owner,'is_retracted',False)
             and not getattr(owner,'is_chunked_preempted',False)
             and not s.enable_hierarchical_cache and not s.enable_lmcache)

def join_vote(src):
    # A new admission already runs a CPU MIN vote in the E PD scheduler.
    # Carry the pressure bit in the same message. No second poll for small
    # requests, cache hits or co-batches. Continuations recompute pressure.
    def rep(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    rep('        if (burst or (check_result and _xp_policy(1))) and self.tp_size>1:\n',
        '        self._xf_room_vote=None\n'
        '        if (burst or (check_result and _xp_policy(1))) and self.tp_size>1:\n')
    rep("            vote=torch.tensor([int(defer)],dtype=torch.int32,device='cpu')\n",
        '            from xf_flow import owner_ok as _xf_owner_ok\n'
        '            score=_xf_owner_ok(self,running_batch) if _xp_policy(4) else False\n'
        "            vote=torch.tensor([int(defer),int(score)],dtype=torch.int32,device='cpu')\n")
    rep('            defer=bool(vote.item())\n',
        '            defer,self._xf_room_vote=map(bool,vote.tolist())\n')
    return src

def plan(s, running, native, limited):
    # This function is reached from the same PrefillAdder on every CP rank.
    # Elect exactly one owner. The scheduler may have outstanding PD transfers
    # even when its ordinary running batch is empty.
    if not policy(4) or native==limited or not native or not limited:
        return None
    from sglang.srt.runtime_context import get_parallel
    if (get_parallel().attn_dp_size!=1 or get_parallel().pp_size!=1
        or get_parallel().attn_cp_size<=1 or s.enable_priority_preemption or s.is_mixed_chunk):
        return None
    cid=s.chunked_req
    owner=cid if cid is not None else s.waiting_queue[0] if len(s.waiting_queue)==1 else None
    eligible=getattr(s,'_xf_room_vote',None) if cid is None else None
    if eligible is not None:
        return (owner,native) if eligible else None
    eligible=owner_ok(s,running)
    if s.tp_size>1:
        import torch
        vote=torch.tensor([int(eligible)],dtype=torch.int32,device='cpu')
        torch.distributed.all_reduce(vote,op=torch.distributed.ReduceOp.MIN,group=s.tp_cpu_group)
        eligible=bool(vote.item())
    return (owner,native) if eligible else None

def grant(req,adder,decision,continued=False):
    # Prefix match is complete at this point. A chunk's own computed tokens
    # do not count as reusable history from a previous request.
    # A single small miss must stay on E, too. Budget is for *remaining*
    # work, after prefix lookup. No API, request length or fixture identity.
    ok=(decision is not None and req is decision[0] and not adder.can_run_list
        and (getattr(req,'_xf_stream',False) if continued else int(req.prefix_len)==0)
        and not getattr(req,'storage_hit_length',0)
        and (continued or (adder.rem_chunk_tokens is not None
             and min(len(req.full_untruncated_fill_ids)-int(req.prefix_len),
                     int(adder.rem_input_tokens))>adder.rem_chunk_tokens)))
    req._xf_stream=bool(ok)
    if ok:
        adder.rem_chunk_tokens=min(int(decision[1]),int(adder.rem_input_tokens))

def enter(batch):
    reqs=getattr(batch,'reqs',None)
    _local.level=policy(4) if reqs and len(reqs)==1 and getattr(reqs[0],'_xf_stream',False) else 0
    if cfg().get('profile'):
        from sglang.srt.runtime_context import get_parallel
        if get_parallel().tp_rank==0:
            log('FLOW',run=cfg()['run'],level=_local.level,n=len(reqs or []),rows=sum(batch.extend_lens))

def exit_batch():
    _local.level=0

def native_scores():
    return getattr(_local,'level',0) in (2,3,4)

def compact(worker,target,parts,cache_loc,positions,state_slot,final_pos):
    # Only eliminate duplicate projection if the local BLAS shape is identical
    # to the original bounded CP path. No changes to the tail or to quantization.
    level=getattr(_local,'level',0)
    if level not in (3,4,5):return False
    cp,rows=parts
    n=positions.shape[0]
    if target.ndim!=2 or target.shape[0]!=rows*cp or target.shape[0]*cp!=n:return False
    import torch
    if target.dtype!=torch.bfloat16 or torch.cuda.is_current_stream_capturing():return False
    from sglang.srt.layers.utils.hcu_cp_utils import cp_all_gather_rerange_output
    from sglang.kernels.ops.speculative.dspark.dspark_draft_model import CommitKvProj
    from sglang.srt.runtime_context import get_parallel
    model=worker.draft_model
    kws=[s.self_attn.wkv for s in model.stages]
    stream=torch.cuda.current_stream()
    fb=SimpleNamespace(attn_cp_metadata=SimpleNamespace(gather_index=None))
    def gather(x):
        return cp_all_gather_rerange_output(x.contiguous(),cp,fb,stream,chunk_large_output=True)
    def projections(x):
        main=model.project_target_hidden(x.contiguous())
        return CommitKvProj.execute(main_x=main,wkv_linears=kws)
    local=projections(target)
    widths=[i.size(1) for i in local]
    packed=torch.cat(local,dim=-1)
    allkv=gather(packed)
    rank=get_parallel().tp_rank
    if level==4:
        # Validate on real requests, then use the original injection exactly once.
        # No shadows or blocking reads in the production path.
        mismatch=0
        for start in range(0,target.shape[0],rows):
            ref=torch.cat(projections(gather(target[start:start+rows])),dim=-1)
            real=allkv[start*cp:(start+rows)*cp]
            assert ref.shape==real.shape and ref.dtype==real.dtype
            mismatch+=int((ref.view(torch.uint8)!=real.view(torch.uint8)).sum().item())
        log('XFCHECK',rank=rank,rows=n,cols=widths,bytes=allkv.numel()*allkv.element_size(),mismatch=mismatch)
        return False
    worker._kv_injector.inject_projected_context(
        projected_context=allkv,cache_loc=cache_loc,positions=positions,
        state_slot=state_slot,final_pos=final_pos,xf_widths=widths)
    if cfg().get('profile') and rank==0:
        log('XFLOCAL',run=cfg()['run'],rows=n,cols=widths,source=target.shape[1])
    return True

def schedule(src):
    def rep(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    rep('        chunked_prefill_size=_xp_cap(self,chunked_prefill_size)\n',
        '        from xf_flow import plan as _xf_plan, grant as _xf_grant\n'
        '        _xf_base=chunked_prefill_size\n'
        '        chunked_prefill_size=_xp_cap(self,chunked_prefill_size)\n'
        '        _xf_room=_xf_plan(self,running_batch,_xf_base,chunked_prefill_size)\n')
    rep('            self.chunked_req.init_next_round_input()\n',
        '            self.chunked_req.init_next_round_input()\n'
        '            _xf_grant(self.chunked_req,adder,_xf_room,True)\n')
    rep('            res = adder.add_one_req(\n',
        '            _xf_grant(req,adder,_xf_room)\n'
        '            res = adder.add_one_req(\n')
    return src

def injector(s):
    a='        final_pos: Optional[torch.Tensor] = None,\n    ) -> None:\n        if projected_context is None'
    b='        final_pos: Optional[torch.Tensor] = None,\n        xf_widths=None,\n    ) -> None:\n        if projected_context is None'
    assert s.count(a)==1
    s=s.replace(a,b)
    a='            with torch.inference_mode():\n                self.draft_model.write_projected_context_kv(\n'
    b='''            with torch.inference_mode():
                if xf_widths is not None:
                    kvs=[part.contiguous() for part in projected_context.split(xf_widths,dim=-1)]
                    self.draft_model._xf_write_kv(kvs,swa_loc,positions,pool)
                    return
                self.draft_model.write_projected_context_kv(
'''
    assert s.count(a)==1
    return s.replace(a,b)

def draft(s):
    a='        # Under unified_kv the swa_kv_pool is None; the caller passes a unified\n'
    assert s.count(a)==1
    return s.replace(a,'        return self._xf_write_kv(kvs,swa_loc,positions,pool)\n\n    def _xf_write_kv(self,kvs,swa_loc,positions,pool):\n        swa_loc=swa_loc.to(torch.int32)\n'+a)
