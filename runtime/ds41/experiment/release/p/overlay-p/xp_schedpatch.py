"""Bounded result-first scheduling for a disaggregated prefill worker."""
import time
from xp_mode import policy,cfg,log

def released(reqs):
    if not reqs:return
    from sglang.srt.runtime_context import get_parallel
    if get_parallel().tp_rank!=0:return
    mode=cfg()
    if not mode.get('profile'):return
    t=time.perf_counter()
    for req in reqs:
        r=req.time_stats
        log('TERM',run=mode['run'],release=t,created=getattr(r,'created_time',0),
            entry=getattr(r,'forward_entry_time',0),pref=getattr(r,'prefill_finished_time',0),
            submit=getattr(r,'prefill_transfer_queue_entry_time',0),kv=getattr(r,'prefill_kv_transfer_finish_time',0),
            complete=getattr(r,'completion_time',0),tokens=len(req.origin_input_ids))

def defer_for_result(s,last_batch,running):
    # No request token rule. Keep the native chunking and abort paths.
    mode=policy(1)
    if not mode or s.chunked_req is not None or not running.is_empty() or s.enable_priority_preemption:
        return False
    if last_batch is not None and len(s.result_queue)==1:
        s._xp_poll_count=0
        return True
    if mode>=2 and s.disagg_prefill_inflight_queue:
        # Give the previous KV copies a few existing intake/poll passes to
        # finish before issuing another forward. Never wait without a bound.
        i=getattr(s,'_xp_poll_count',0)
        budget=16 if mode==2 else 48
        if i<budget:
            s._xp_poll_count=i+1
            return True
    s._xp_poll_count=0
    return False

def adapt(src):
    main=src.index('    def get_next_disagg_prefill_batch_to_run(')
    end=src.index('    def event_loop_normal_disagg_prefill(',main)
    part=src[main:end]
    old='        if burst and self.tp_size>1:\n'
    assert part.count(old)==1
    part=part.replace(old,'''\x20       check_result=(bool(self.waiting_queue) and self.chunked_req is None and
                      get_parallel().attn_dp_size==1 and get_parallel().pp_size==1 and
                      hasattr(self,'result_queue'))
        drain=False
        if check_result:
            from xp_schedpatch import defer_for_result as _xp_defer
            drain=_xp_defer(self,last_batch,running_batch)
            if drain:defer=True
        from xp_mode import policy as _xp_policy
        if (burst or (check_result and _xp_policy(1))) and self.tp_size>1:
''')
    s=src[:main]+part+src[end:]
    old='        # Stream requests which have finished transfer\n'
    assert s.count(old)==1
    from xf_flow import join_vote
    s=join_vote(s)
    return s.replace(old,'        from xp_schedpatch import released as _xp_release\n        _xp_release(done_reqs)\n'+old)


def bounded_rows(s,original):
    # Sizing only from the Q-output layout of the current backend and CP.
    # Per-rank R20 output scratch, in 64 MiB slabs. The whole CP group uses
    # identical geometry, never a rank-local free-memory measurement.
    blocks=policy(3)
    if not blocks or not original:return original
    from sglang.srt.runtime_context import get_parallel
    par=get_parallel()
    cp=int(getattr(par,'attn_cp_size',getattr(s,'attn_cp_size',1)))
    if cp==1:
        cp=int(getattr(getattr(par,'attn_cp_group',None),'world_size',1))
    if cp<=1:return original
    model=s.model_config
    config=getattr(model,'hf_text_config',None) or model.hf_config
    cfg=getattr(config,'text_config',None) or config
    heads=int(getattr(cfg,'num_attention_heads',None) or getattr(model,'num_attention_heads',None) or 64)
    d=int(getattr(cfg,'head_dim',None) or getattr(model,'head_dim',None) or 512)
    tp=max(1,int(par.attn_tp_size))
    rank_heads=max(64,(heads+tp-1)//tp)
    elt=int(getattr(model.dtype,'itemsize',2))
    per_row=rank_heads*d*max(2,elt)
    unit=max(1,int(s.page_size))*cp
    capacity=((blocks<<26)//per_row)*cp
    n=(capacity//unit)*unit
    adjusted=min(int(original),n) if n>=unit else original
    key=(int(original),adjusted,cp,rank_heads,d,per_row)
    if getattr(s,'_xp_maxlast',None)!=key:
        s._xp_maxlast=key
        if par.tp_rank==0:
            log('CAP',run=cfg_run(),capacity=key,budget=blocks<<26)
    return adjusted

def cfg_run():return cfg()['run']

def shape_cap(src):
    marker='        adder = PrefillAdder(\n'
    assert src.count(marker)==1
    from xf_flow import schedule
    return schedule(src.replace(marker,"        from xp_schedpatch import bounded_rows as _xp_cap\n        chunked_prefill_size=_xp_cap(self,chunked_prefill_size)\n"+marker))
