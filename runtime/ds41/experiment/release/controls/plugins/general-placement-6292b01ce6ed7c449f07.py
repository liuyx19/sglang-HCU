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
    return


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

def route_scope(policy,batch,layer):
    return None,None

@contextmanager
def implementation(module,moe,x,batch,plan):
    import os,torch
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    install_envelope()
    rank=get_parallel().moe_ep_rank;layer=int(moe.layer_id)
    _moes[layer]=moe
    length,context=route_scope(policies(plan),batch,layer);arm=plan['arm']
    stamp=(plan['name'],length,layer,context,rank)
    state=_active.get((plan['name'],length,rank))
    if state is not None:state['hits'].append([layer,context])
    if arm=='A':
        # First-prime fallback; later cohorts release before their first attention.
        if layer==0:release_once(plan)
        with native_check(module,plan,stamp):yield
        return
    p=policies(plan)
    policy=p['by_layer'][str(layer)]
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
