"""X449D P timings and segmented DSPARK policy. No changes to MoE or to FP precision."""
from time import perf_counter as now
from xp_mode import cfg,log
import threading

def stamp(cursor):
    if cursor is None:return
    import torch
    e=torch.cuda.Event(enable_timing=True)
    e.record()
    cursor[1].append(e)
    cursor[2].append(now())

def start(batch):
    import xf_flow
    xf_flow.enter(batch)
    import cp8_query
    cp8_query.install()
    from sglang.srt.runtime_context import get_parallel
    if get_parallel().tp_rank!=0:return None
    mode=cfg()
    if not mode.get('profile'):return None
    v=dict(run=mode['run'],at=now())
    try:
        def lst(xs):
            return [int(x) for x in xs] if isinstance(xs,(list,tuple)) else []
        v.update(ext=lst(getattr(batch,'extend_lens',[])),base=lst(getattr(batch,'prefix_lens',[])))
        v['reqs']=[{name:getattr(getattr(r,'time_stats',None),name,0.) for name in (
           'created_time','tokenize_finish_time','prefill_bootstrap_queue_entry_time',
           'bootstrap_done_time','wait_queue_entry_time','forward_entry_time',
           'last_forward_entry_time')} for r in getattr(batch,'reqs',[]) or []]
    except Exception:v['miss']=1
    c=(v,[],[])
    stamp(c)
    return c

def readout(c,dev):
    import torch,time
    meta,ev,t=c
    try:
        with torch.cuda.device(dev):
            for i in range(3000):
                if ev[-1].query():
                    meta['event']=[round(a.elapsed_time(b),4)for a,b in zip(ev,ev[1:])]
                    break
                time.sleep(.01)
        log('P',**meta)
    except Exception as e:
        log('EVENT_ERR',err=str(e)[:100])

def finish(c,l):
    import xf_flow
    xf_flow.exit_batch()
    if c is None:return
    import torch
    stamp(c)
    info,ev,times=c
    info.update(done=now(),host=[round((b-a)*1e3,4) for a,b in zip(times,times[1:])],
      seg=getattr(l,'_ds_cp_parts',None))
    threading.Thread(target=readout,args=(c,torch.cuda.current_device()),daemon=True).start()

def adapt(source):
    a=source.index('    def _forward_prefill(')
    b=source.index('    def _forward_idle_prefill(',a)
    s=source[a:b]
    for key,chunk in [
        ('batch_output = self.target_worker.forward_batch_generation(',
            'from xp_prefill import start as _start, stamp as _stamp, finish as _finish\n        _p_measure=_start(batch)'),
        ('logits_output = batch_output.logits_output','_stamp(_p_measure)'),
        ('if not hcu_pp_context:', '_stamp(_p_measure)'),
        ('# Avoid copying large hidden-state buffers to CPU','_finish(_p_measure,logits_output)')]:
        assert s.count('        '+key)==1,key
        s=s.replace('        '+key,'        '+chunk+'\n        '+key)
    return source[:a]+s+source[b:]

# Changing the number of collectives must give every CP rank the exact same
# decision. Every CP rank runs on one P host. A deployment switch
# is made only AT REST. Use a shared mmap control word
# for policy decisions (no TTL), so rank-local cache timers cannot diverge.
def install_track():
    import module_entry,module_scope_dspark_cp as scope
    old=module_entry.transforms[scope.WORKER]
    import xp_positions
    module_entry.transforms[scope.WORKER]=lambda s:xp_positions.adapt(adapt(old(s)))
    orig=scope.defer
    def defer(model,x,batch,tail):
        eligible=orig(model,x,batch,tail)
        if not eligible:return False
        from xp_mode import policy
        pick=policy()
        if pick in (1,2):
            cp,rows=batch._ds_cp_parts
            size=x.numel()*x.element_size()*cp
            # When two tiles fit in a single bounded buffer there is no need
            # to launch the projection and dispatch pipeline twice.
            if pick==1 and size<=2*scope.LIMIT:
                batch._ds_cp_parts=(cp,int(x.shape[0]))
            elif pick==2:
                cap=2*scope.LIMIT//(size//x.shape[0])
                tiles=(x.shape[0]+cap-1)//cap
                avg=(x.shape[0]+tiles-1)//tiles
                part=min(cap,((avg+31)//32)*32)
                batch._ds_cp_parts=(int(cp),int(part))
        return True
    scope.defer=defer
    _install_logit_limit(module_entry)


# Two independent allocation failures were seen on the P side. The cap on
# attention output rows does not bound the width of the history score matrix.
# Take the tighter of the native row limit and a 128 MiB transient buffer.
# Do not alter the score, the key range, the selection algorithm or the CP KV layout.
def _install_logit_limit(entry):
    import sys,functools
    key='sglang.srt.layers.attention.mqa_logits_utils'
    prior=entry.patches.get(key)
    def patch(mod):
        old=mod.dsv41_mqa_logits_rows_per_chunk
        if getattr(old,'_xp_guard',False):return
        from xp_mode import policy
        printed=set()
        @functools.wraps(old)
        def rows(*,num_rows,num_cols,device_index):
            native=old(num_rows=num_rows,num_cols=num_cols,device_index=device_index)
            from xf_flow import native_scores
            if native_scores() or not policy(3) or num_rows<1 or num_cols<1:return native
            limit=128*1024*1024
            stride=num_cols*mod.MQA_LOGITS_BYTES_PER_ELEM
            if num_rows*stride<=limit or mod.torch.cuda.is_current_stream_capturing():return native
            cap=max(1,limit//stride)
            if cap>=32:cap=cap//32*32
            if native is not None and native<=cap:return native
            mode=cfg()
            if mode.get('profile') and mode['run']not in printed:
                printed.add(mode['run'])
                log('HISTCAP',run=mode['run'],rows=num_rows,cols=num_cols,
                    native=native,step=cap,fp32_bytes=mod.MQA_LOGITS_BYTES_PER_ELEM,limit=limit)
            return cap
        rows._xp_guard=True
        mod.dsv41_mqa_logits_rows_per_chunk=rows
    if key in sys.modules:
        patch(sys.modules[key])
    else:
        def both(mod):
            if prior:prior(mod)
            patch(mod)
        entry.patches[key]=both
