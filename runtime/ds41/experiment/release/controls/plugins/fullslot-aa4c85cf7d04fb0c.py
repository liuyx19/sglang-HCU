"""Full-coverage one-slot experiment with constant 49-slot execution namespace."""
from contextlib import contextmanager
from pathlib import Path
from functools import wraps
import hashlib,json,os,time

CANDIDATE='MOE-FULLSLOT'
DEPENDENCIES={'seven_plugin_base.py': 'f12c9df15c234b1253a4f44692bc01345eb7320b6499273e1b5e9f53823b30b8', 'seven_native.py': '96a65c783da7d918f0aca7cc9592f41e67149a158d97e53990360f52647d1129', 'seven_runtime.py': 'deee47b36e123049784b8b76970cbb23cb91ea6c2ddff4f4c17ea1612cf52eb9', 'f33_projections.py': 'ee0104cb2614e64fdc9f382207df4e41db71487d4884407132762b876abd14fb', 'f7_remap.py': 'dddf763397b75c46e49b15dc66728b2b5aca29e6aff3ac75e5e73b6386f68c86', 'kernels/gate.so': '1a4df34811bec5d0e38a8f1a991ab50a9b47169e065f2f8a6b55243c34109119', 'kernels/down.so': 'ddc5d5a51c82dffb371b078e0bbdaa8e7a4bf40a75e0fb70bfdb7cf502939ab8'}  # DEPENDENCY_HASHES
ROOT=Path('/experiment/moe-fullslot-20261201')
_base=None
_plans={}
_tables={}
_installed=False
_active={}
_seen=set()
_source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_released=set()
_moes={}


def resident(moe,topology):
    helper=base();old=helper.original_replica()
    assert len(moe.experts.mega_l1_weights)==2 and len(moe.experts.mega_l2_weights)==2
    key=(int(moe.layer_id),tuple(topology),moe.experts.mega_l1_weights[0].data_ptr())
    if key not in helper._cache:
        os.environ.setdefault('SCNET_SEVEN_ROOT',str(helper.OLD_ROOT))
        helper._cache[key]=old.Replica(moe,{'replica':{'hot_physical_by_rank':list(topology),'targets_by_hot':{}}})
    return key,helper._cache[key]


def release_once(plan):
    if not plan.get('release_replicas') or plan['name'] in _released:return
    _released.add(plan['name'])
    if _base is not None:
        import gc,torch
        import torch.distributed as dist
        from sglang.srt.runtime_context import get_parallel
        _base._cache.clear();_base._lookup.clear();_tables.clear()
        gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
        dist.barrier(group=get_parallel().moe_ep_group.cpu_group)

def request_length(batch):
    values=getattr(batch,'orig_seq_lens_cpu',None)
    try:return int(values[0]) if values is not None and len(values)==1 else None
    except (TypeError,ValueError,IndexError):return None


def workspace_state():
    import sys
    module=sys.modules.get('sglang.srt.layers.moe.mega_moe')
    buffers=getattr(module,'_MEGA_MOE_SYMM_BUFFER',{})
    rows=[]
    for key,buffer in buffers.items():
        cached=getattr(buffer,'_w4a8_workspace',None)
        if cached is not None:
            rows.append(dict(buffer_key=str(key),capacity=cached[0][0],
                allocations=getattr(buffer,'_w4a8_workspace_allocations',None),
                tensor_ptrs=[v.data_ptr() for v in cached[1:] if hasattr(v,'data_ptr')]))
    return rows

@contextmanager
def native_check(module,plan,stamp):
    if not plan.get('verify',False):
        yield;return
    import torch
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel
    parent=module['_run_standalone_hcu_w4a8_mega_moe']
    name,length,layer,context,rank=stamp
    def run(*args,**kwargs):
        reference=parent(*args,**kwargs).clone();result=parent(*args,**kwargs)
        exact=bool(torch.equal(reference,result));flags=[None]*8
        dist.all_gather_object(flags,exact,group=get_parallel().moe_ep_group.cpu_group)
        path=ROOT/'correctness'/name;path.mkdir(parents=True,exist_ok=True)
        (path/f'n{length}-l{layer}-c{context}-r{rank}.json').write_text(json.dumps(dict(
            length=length,layer=layer,context=context,rank=rank,exact=exact,all_exact=all(flags),
            changed=int((reference!=result).sum()),redirected=0)))
        return result
    module['_run_standalone_hcu_w4a8_mega_moe']=run
    try:yield
    finally:module['_run_standalone_hcu_w4a8_mega_moe']=parent

def base():
    global _base
    if _base is None:
        import importlib.util
        assert (ROOT.parent/'moe-seven-20261130/suite-control.bin').read_bytes()[0]==0
        for name,sha in DEPENDENCIES.items():
            assert hashlib.sha256((ROOT.parent/'moe-seven-20261130'/name).read_bytes()).hexdigest()==sha,name
        path=ROOT/'frozen-source-affinity.py'
        assert hashlib.sha256(path.read_bytes()).hexdigest()=='348b3e14f3d47838cad5567afd0f5a5f0c73f83b9fd1857f36bd5749648e6048'
        spec=importlib.util.spec_from_file_location('fullslot_shared_affinity',path)
        _base=importlib.util.module_from_spec(spec);spec.loader.exec_module(_base)
    return _base

def policies(plan):
    sha=plan['policy_sha256']
    if sha not in _plans:
        blob=(ROOT/plan['policy_file']).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==sha
        _plans[sha]=json.loads(blob)
    return _plans[sha]

def install_envelope():
    global _installed
    if _installed:return
    import torch
    import subchain_runtime as runtime
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
    from sglang.srt.runtime_context import get_parallel
    # Retire pre-SHA-guard diagnostic wrappers from an earlier calibration hash.
    # Their native forwarding remains, while their events and writes stay off.
    for plugin in runtime.PLUGINS.values():
        if getattr(plugin,'CANDIDATE',None)==CANDIDATE and getattr(plugin,'__file__',None)!=__file__:
            old_base=getattr(plugin,'_base',None)
            assert old_base is None or not old_base._cache,'Old diagnostic replica allocations require explicit teardown'
            plugin.CANDIDATE='MOE-FULLSLOT-RETIRED'
    parent=DeepseekV4ForCausalLM.forward
    @wraps(parent)
    def forward(self,input_ids,positions,forward_batch,*args,**kwargs):
        batch=forward_batch
        enabled=(runtime.CONTROL[0]==3 and batch.forward_mode.is_extend_without_speculative()
            and len(batch.seq_lens_cpu)==1 and not getattr(batch,'encoder_swa_replay',False))
        plan=runtime.spec() if enabled else {}
        enabled=enabled and plan.get('candidate')==CANDIDATE and plan.get('envelope',False) and request_length(batch) in (130000,260000)
        enabled=enabled and plan.get('plugins',{}).get(CANDIDATE,{}).get('sha256')==_source_sha
        if not enabled:return parent(self,input_ids,positions,batch,*args,**kwargs)
        n=int(batch.orig_seq_lens_cpu[0]);c=int(batch.seq_lens_cpu[0]);rank=get_parallel().moe_ep_rank
        key=(plan['name'],n,rank)
        if c==32768:
            torch.cuda.reset_peak_memory_stats()
            a=torch.cuda.Event(enable_timing=True);a.record()
            _active[key]=dict(begin=a,cpu_begin=time.perf_counter(),hits=[],moe_events=[],memory_begin=torch.cuda.memory_allocated(),workspace_begin=workspace_state())
            if plan['arm']=='A':release_once(plan)
            # Establish the entire persistent replica set before attention starts.
            # Setup remains timed on the first warmup; measured cohorts reuse it.
            if plan['arm']!='A' and set(_moes)==set(range(21)):
                assert set(_moes)==set(range(21)),sorted(_moes)
                placement=policies(plan)['topology']
                before=torch.cuda.memory_allocated()
                for layer in range(21):resident(_moes[layer],placement[str(layer)])
                _active[key]['resident_setup_allocated_delta']=torch.cuda.memory_allocated()-before
        result=parent(self,input_ids,positions,batch,*args,**kwargs)
        if c==n and key in _active:
            state=_active.pop(key);b=torch.cuda.Event(enable_timing=True);b.record();b.synchronize()
            memory_stats=torch.cuda.memory_stats()
            path=ROOT/'envelopes'/plan['name'];path.mkdir(parents=True,exist_ok=True)
            row=dict(name=plan['name'],arm=plan['arm'],length=n,rank=rank,
                plugin_file=__file__,plugin_sha256=_source_sha,policy_sha256=plan['policy_sha256'],pid=os.getpid(),
                gpu_ms=state['begin'].elapsed_time(b),cpu_begin=state['cpu_begin'],cpu_end=time.perf_counter(),
                hits=state['hits'],allocated_begin=state['memory_begin'],allocated_end=torch.cuda.memory_allocated(),
                workspace_begin=state['workspace_begin'],workspace_end=workspace_state(),
                resident_layers=[] if _base is None else [dict(layer=k[0],topology=list(k[1]),weight_ptr=k[2]) for k in _base._cache],
                resident_setup_allocated_delta=state.get('resident_setup_allocated_delta',0),
                resident_storages=resident_storages(),dependency_hashes=DEPENDENCIES,
                moe_events=[dict(layer=l,context=c,ms=a.elapsed_time(b)) for l,c,a,b in state['moe_events']],
                max_allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.memory_reserved(),
                inactive_split_bytes=memory_stats.get('inactive_split_bytes.all.current'),
                allocation_retries=memory_stats.get('num_alloc_retries'),oom_count=memory_stats.get('num_ooms'),
                allocator_backend=torch.cuda.get_allocator_backend(),
                free_bytes=torch.cuda.mem_get_info()[0])
            (path/f'n{n}-r{rank}.json').write_text(json.dumps(row))
        return result
    DeepseekV4ForCausalLM.forward=forward;_installed=True


def resident_storages():
    if _base is None:return []
    rows=[]
    for key,value in _base._cache.items():
        original={v.untyped_storage().data_ptr() for v in (*value.experts.mega_l1_weights,*value.experts.mega_l2_weights)}
        tensors=(*value.projection.gate_replica,*value.projection.down_replica)
        seen=set();storages=[]
        for tensor in tensors:
            storage=tensor.untyped_storage();ptr=storage.data_ptr()
            if ptr not in seen:
                storages.append(dict(ptr=ptr,bytes=storage.nbytes(),new_allocation=ptr not in original));seen.add(ptr)
        rows.append(dict(layer=key[0],storages=storages))
    return rows

@contextmanager
def implementation(module,moe,x,batch,plan):
    import os,torch
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    if request_length(batch) not in (130000,260000):
        yield;return
    install_envelope()
    rank=get_parallel().moe_ep_rank;layer=int(moe.layer_id)
    _moes[layer]=moe
    length=int(batch.orig_seq_lens_cpu[0]);context=int(batch.seq_lens_cpu[0]);arm=plan['arm']
    stamp=(plan['name'],length,layer,context,rank)
    state=_active.get((plan['name'],length,rank))
    if state is not None:state['hits'].append([layer,context])
    if arm=='A':
        # First-prime fallback; later cohorts release before their first attention.
        if layer==0:release_once(plan)
        with native_check(module,plan,stamp):yield
        return
    p=policies(plan)
    scope_key=f'{length}:{layer}:{context}'
    if scope_key not in p['policies']:
        with native_check(module,plan,stamp):yield
        return
    policy=p['policies'][scope_key]
    actual_mapping=get_global_expert_location_metadata().physical_to_logical_map_cpu[layer].reshape(-1)
    assert actual_mapping.tolist()==p['physical_mapping'][str(layer)],('training/runtime placement mismatch',layer)
    topology=tuple(p['topology'][str(layer)])
    helper=base();old=helper.original_replica()
    key,replica=resident(moe,topology)
    if arm=='B':
        with native_check(module,plan,stamp):yield
        return
    route_key=(key,plan['policy_sha256'],length,context,'identity' if arm=='C' else arm)
    if route_key not in _tables:
        table=torch.arange(384,dtype=torch.int64)
        table=(table//48*49+table%48)[None].expand(16,384).clone()
        if arm!='C' and (arm=='D' or policy['enabled']):
            for source,bucket,expert,target in policy['source_bucket_targets']:
                if source==rank:
                    assert topology[target]==expert
                    table[bucket,expert]=target*49+48
        mapping=get_global_expert_location_metadata().physical_to_logical_map_cpu[layer].reshape(-1)
        expanded=torch.stack([mapping[e] for r in range(8) for e in (*range(r*48,(r+1)*48),topology[r])])
        assert torch.equal(expanded[table],mapping[None].expand(16,384))
        _tables[route_key]=table.to(x.device)
    table=_tables[route_key]
    parent=module['_run_standalone_hcu_w4a8_mega_moe']
    def run(hidden,ids,weights,experts,buffer,**kwargs):
        assert buffer.num_experts==384
        verify=plan.get('verify',False) and stamp not in _seen
        # Verify the actual routed boundary, without changing shared expert math.
        if verify:
            import megamoe.w4a8 as native
            fn=native.w4a8_mega_moe
            native.w4a8_mega_moe=replica._native_parent
            try:reference=parent(hidden,ids,weights,experts,buffer,**kwargs).clone()
            finally:native.w4a8_mega_moe=fn
        redirected=replica.remap(ids,table)
        buffer.num_experts=392
        try:result=parent(hidden,redirected,weights,replica.proxy_experts,buffer,**kwargs)
        finally:buffer.num_experts=384
        if verify:
            exact=bool(torch.equal(reference,result));flags=[None]*8
            dist.all_gather_object(flags,exact,group=get_parallel().moe_ep_group.cpu_group)
            path=ROOT/'correctness'/plan['name'];path.mkdir(parents=True,exist_ok=True)
            (path/f'n{length}-l{layer}-c{context}-r{rank}.json').write_text(json.dumps(dict(
                length=length,layer=layer,context=context,rank=rank,exact=exact,all_exact=all(flags),
                changed=int((reference!=result).sum()),max_abs=float((reference.float()-result.float()).abs().max()),
                redirected=int(((ids>=0)&(redirected!=(ids//48*49+ids%48))).sum()))))
            _seen.add(stamp)
            if not all(flags):return reference
        return result
    import megamoe.w4a8 as native
    replica._native_parent=native.w4a8_mega_moe
    module['_run_standalone_hcu_w4a8_mega_moe']=run
    try:
        with old.install_native(replica.function):yield
    finally:module['_run_standalone_hcu_w4a8_mega_moe']=parent

@contextmanager
def install(module,moe,x,batch,plan):
    import torch
    from sglang.srt.runtime_context import get_parallel
    length=request_length(batch)
    if length not in (130000,260000):
        yield;return
    rank=get_parallel().moe_ep_rank
    state=_active.get((plan['name'],length,rank))
    if state is not None:
        a=torch.cuda.Event(enable_timing=True);a.record()
    try:
        with implementation(module,moe,x,batch,plan):yield
    finally:
        if state is not None:
            b=torch.cuda.Event(enable_timing=True);b.record()
            state['moe_events'].append((int(moe.layer_id),int(batch.seq_lens_cpu[0]),a,b))
