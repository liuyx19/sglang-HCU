"""In-process, same-weight MoE replay with per-rank raw paired timing."""
from contextvars import ContextVar
from contextlib import ExitStack
import hashlib
import importlib.util
import sys
import json
import mmap
import os
from pathlib import Path
import struct
import time

ROOT=Path(os.environ['SCNET_SUBCHAIN_ROOT'])
with (ROOT/'suite-control.bin').open('r+b',buffering=0) as f:
    CONTROL=mmap.mmap(f.fileno(),4096,access=mmap.ACCESS_READ)
CTX=ContextVar('seven_moe_context',default=None)
ACTIVE=ContextVar('seven_candidate',default=None)
SPEC={};EPOCH=-1
SEEN=set()
STREAMS={}
PLUGINS={}
FORWARD_OVERRIDE=None

def enabled(name):
    return name in (ACTIVE.get() or '').split('+')

def plugin(name,plan):
    descriptor=plan.get('plugins',{}).get(name)
    if descriptor is None:raise RuntimeError(f'{name} requires an implemented, hashed plugin')
    file=descriptor['file'];assert Path(file).name==file
    key=file,descriptor['sha256']
    if key not in PLUGINS:
        path=ROOT/'plugins'/file
        assert hashlib.sha256(path.read_bytes()).hexdigest()==descriptor['sha256']
        module_name='seven_plugin_'+name+'_'+descriptor['sha256'][:12]
        loader=importlib.util.spec_from_file_location(module_name,path)
        module=importlib.util.module_from_spec(loader);sys.modules[module_name]=module;loader.loader.exec_module(module)
        assert module.CANDIDATE==name
        if name in ("DG-THREE","FLASHMLA-R20"):
            from cp8_attention import bind
            bind(module,name,plan)
        PLUGINS[key]=module
    return PLUGINS[key]

def spec():
    global SPEC,EPOCH
    epoch=struct.unpack_from('<Q',CONTROL,8)[0]
    if epoch!=EPOCH:
        SPEC=json.loads((ROOT/'suite-plan.json').read_text());EPOCH=epoch
        import stack_evidence
        stack_evidence.configure(SPEC.get("fused_expert",{}).get("general_witness"))
    return SPEC

"""Batch metadata shared by the FFN producer, router and complete expert consumer."""
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class PrefillRows:
    rows_by_rank: tuple
    rank: int
    # When CP pads activations to a common extent, Gate receives the runtime's
    # valid-token tensor. Do not infer a per-sequence row mask from prompt length.
    padded_extent: int

def batch_rows(batch, rows, capacity):
    if batch is None or getattr(batch,'encoder_swa_replay',False):
        return None
    if not batch.forward_mode.is_extend_without_speculative():
        return None
    from sglang.srt.runtime_context import get_parallel
    rank=get_parallel().attn_cp_rank
    meta=getattr(batch,'attn_cp_metadata',None)
    counts=getattr(meta,'per_rank_actual_token',None)
    if counts is not None:
        if len(counts)!=8:return None
        counts=tuple(int(n) for n in counts)
        if min(counts)<0 or max(counts)>capacity:return None
        if rows not in (counts[rank],max(counts)):return None
    else:
        # Without CP the schedule is replicated across the EP group.
        if not 0<=rows<=capacity:return None
        counts=(rows,)*8
    view=getattr(batch,'_general_moe_rows',None)
    if view is None or view.rows_by_rank!=counts or view.padded_extent!=rows or view.rank!=rank:
        view=PrefillRows(counts,rank,rows)
        batch._general_moe_rows=view
    return view

def eligible(moe,x,batch):
    if CONTROL[0]==3 and spec().get('general_prefill'):
        return (x.ndim==2 and x.shape[1]==5120 and int(moe.layer_id) in range(21)
                and batch_rows(batch,len(x),4096) is not None)
    return False

def current(moe,x,batch):
    return dict(layer=int(moe.layer_id),context=int(batch.seq_lens_cpu[0]) if len(batch.seq_lens_cpu) else 0,rows=len(x))

def selected(info,plan):return info['layer'] in plan['layers']

def observe(moe,batch,x,ids,weights):
    if CONTROL[0]!=1 or not eligible(moe,x,batch):return
    plan=spec();info=current(moe,x,batch)
    if not selected(info,plan):return
    import torch
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    rank=get_parallel().moe_ep_rank
    key=EPOCH,rank,info['layer'],info['context']
    if key in SEEN:return
    SEEN.add(key)
    folder=ROOT/'captures'/plan['name'];folder.mkdir(parents=True,exist_ok=True)
    meta=get_global_expert_location_metadata()
    mapping=meta.physical_to_logical_map_cpu[info['layer']].reshape(-1).long()
    cpu_ids=ids.detach().cpu().long()
    payload=dict(info,rank=rank,physical_ids=cpu_ids,weights=weights.detach().cpu().float(),mapping=mapping)
    path=folder/f'layer{info["layer"]}-context{info["context"]}-rank{rank}.pt'
    torch.save(payload,path)
    print('SEVEN_CAPTURE',plan['name'],rank,info,flush=True)

def d1(module,moe,x,batch,ids):
    import torch
    if x.device not in STREAMS:STREAMS[x.device]=torch.cuda.Stream(device=x.device)
    side=STREAMS[x.device];main=torch.cuda.current_stream(x.device)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        x.record_stream(side)
        if ids is not None and isinstance(ids,torch.Tensor) and ids.is_cuda:ids.record_stream(side)
        y=module['_run_mega_routed'](moe,x,batch,ids,len(x))
    shared=moe._forward_shared_experts(x)
    main.wait_stream(side);y.record_stream(main)
    if shared is not None:y.add_(shared)
    return y

def invoke(parent,module,moe,x,batch,ids,candidate):
    token=ACTIVE.set(candidate)
    try:
        with ExitStack() as stack:
            for name in (candidate or '').split('+'):
                if name in CTX.get()['plan'].get('plugins',{}):
                    stack.enter_context(plugin(name,CTX.get()['plan']).install(module,moe,x,batch,CTX.get()['plan']))
            return (FORWARD_OVERRIDE or parent)(moe,x,batch,ids)
    finally:ACTIVE.reset(token)

def benchmark(parent,module,moe,x,batch,ids,plan,info):
    import torch
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel
    parallel=get_parallel();rank=parallel.moe_ep_rank
    group=parallel.moe_ep_group.cpu_group
    candidate=plan['candidate']
    for name in candidate.split('+'):
        if name in plan.get('plugins',{}):plugin(name,plan)
        else:raise RuntimeError(f'{name} requires a hashed plugin')
    repetitions=int(plan.get('repetitions',15))
    torch.cuda.synchronize(x.device)
    reference=parent(moe,x,batch,ids).clone()
    trial=None;error=None
    try:
        trial=invoke(parent,module,moe,x,batch,ids,candidate)
        exact=bool(torch.equal(reference,trial))
    except (ImportError,NameError,TypeError,AttributeError,ValueError,AssertionError) as exc:
        error=repr(exc);exact=False
    flags=[None]*8
    dist.all_gather_object(flags,exact,group=group)
    if not all(flags):
        path=ROOT/'module-results'/plan['name'];path.mkdir(parents=True,exist_ok=True)
        diagnostic=None
        if trial is not None:
            delta=reference.float()-trial.float();changed=reference!=trial
            diagnostic=dict(different=int(changed.sum()),total=reference.numel(),max_abs=float(delta.abs().max()),reference_first=reference.flatten()[:8].tolist(),trial_first=trial.flatten()[:8].tolist())
        (path/f'layer{info["layer"]}-context{info["context"]}-rank{rank}.json').write_text(json.dumps(dict(info,rank=rank,candidate=candidate,exact=False,flags=flags,error=error,diagnostic=diagnostic)))
        torch.cuda.synchronize(x.device);torch.cuda.empty_cache()
        return parent(moe,x,batch,ids)
    for _ in range(2):
        invoke(parent,module,moe,x,batch,ids,None)
        invoke(parent,module,moe,x,batch,ids,candidate)
    rows=[];output=trial
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    for repeat in range(repetitions):
        row={}
        order=('parent','parent-aa','trial');order=order[repeat%3:]+order[:repeat%3]
        for arm in order:
            dist.barrier(group=group)
            torch.cuda.synchronize(x.device)
            begin=time.perf_counter();a.record()
            output=invoke(parent,module,moe,x,batch,ids,candidate if arm=='trial' else None)
            b.record();b.synchronize()
            row[arm]=dict(gpu_ms=a.elapsed_time(b),wall_ms=(time.perf_counter()-begin)*1000)
            if arm=='trial':exact=exact and bool(torch.equal(reference,output))
        rows.append(row)
    folder=ROOT/'module-results'/plan['name'];folder.mkdir(parents=True,exist_ok=True)
    payload=dict(info,rank=rank,candidate=candidate,exact=exact,samples=rows,
                 scope='same real FFN input through routed+shared experts to final MoE output',time=time.time())
    target=folder/f'layer{info["layer"]}-context{info["context"]}-rank{rank}.json'
    target.write_text(json.dumps(payload)+'\n')
    print('SEVEN_MODULE',plan['name'],rank,info,exact,flush=True)
    del reference,trial,output
    torch.cuda.synchronize(x.device);torch.cuda.empty_cache()
    return parent(moe,x,batch,ids)

def forward(parent,module,moe,x,batch,ids):
    mode=CONTROL[0]
    if mode==0 or not eligible(moe,x,batch):return parent(moe,x,batch,ids)
    plan=spec();info=current(moe,x,batch)
    if mode==3 and 'cases' in plan:
        case=plan['cases'].get(f'{info["layer"]}:{info["rows"]}')
        if case is None:return parent(moe,x,batch,ids)
        plan=dict(plan,**case)
    ctx=CTX.set(dict(info,moe=moe,plan=plan))
    try:
        if not selected(info,plan):return parent(moe,x,batch,ids)
        if mode==1:return parent(moe,x,batch,ids)
        if mode==2:
            key=EPOCH,info['layer'],info['context']
            if key not in SEEN:
                SEEN.add(key)
                return benchmark(parent,module,moe,x,batch,ids,plan,info)
            return parent(moe,x,batch,ids)
        if mode==3:return invoke(parent,module,moe,x,batch,ids,plan.get('candidate'))
        raise ValueError(f'Unknown suite mode {mode}')
    finally:CTX.reset(ctx)
