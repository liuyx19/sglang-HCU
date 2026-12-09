"""Event-free P3 production path, with optional actual-call load witnesses."""
from contextlib import contextmanager
from pathlib import Path
import hashlib,importlib.util,json,os
CANDIDATE='MOE-P14-PRODUCTION'
SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
MODULES={};SEEN=set()
@contextmanager
def install(module,moe,x,batch,plan):
    import subchain_runtime as runtime
    from sglang.srt.runtime_context import get_parallel
    descriptor=plan['variant_sha256'];path=Path(plan['variant_file'])
    if descriptor not in MODULES:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==descriptor
        spec=importlib.util.spec_from_file_location('p14_production_variants_'+descriptor[:12],path)
        loaded=importlib.util.module_from_spec(spec);spec.loader.exec_module(loaded);MODULES[descriptor]=loaded
    v=MODULES[descriptor];d=runtime.plugin('MOE-FULLSLOT',plan['parent_plan'])
    n=d.request_length(batch);context=int(batch.seq_lens_cpu[0]);layer=int(moe.layer_id);rank=get_parallel().moe_ep_rank
    key=f'{n}:{layer}:{context}';selected=plan['selection'].get(key,'D');calls=[0]
    with v.apply(module,moe,x,batch,plan,selected):
        if plan.get('witness') and selected=='P3':
            _,rep=d.resident(moe,tuple(d.policies(plan['parent_plan'])['topology'][str(layer)]))
            active=rep.projection.return_rows
            assert isinstance(active,v.ScheduledDown)
            def counted(*args,**kwargs):
                result=active(*args,**kwargs);calls[0]+=1;return result
            rep.projection.return_rows=counted
            try:yield
            finally:rep.projection.return_rows=active
        else:yield
    stamp=plan['name'],key,rank
    if plan.get('witness') and stamp not in SEEN:
        SEEN.add(stamp);folder=Path(plan['output']);folder.mkdir(exist_ok=True,parents=True)
        lib=v.binary('p3','p3_down')
        if selected=='P3':assert calls[0]>0
        (folder/f'n{n}-l{layer}-c{context}-r{rank}.json').write_text(json.dumps(dict(
            key=key,rank=rank,pid=os.getpid(),selected=selected,actual_p3_calls=calls[0],
            plugin_sha256=SHA,variant_sha256=descriptor,parent_plugin_sha256=d._source_sha,
            parent_policy_sha256=plan['parent_plan']['policy_sha256'],library=str(lib),
            library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),candidate_revision=plan['candidate_revision'])))
