"""Paired complete-MoE test on real live inputs; always restore retained D."""
from contextlib import contextmanager
from pathlib import Path
import hashlib,json,importlib.util,time,os
CANDIDATE='MOE-P14-UNIT'
SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
VARIANTS={}

def variants(plan):
    sha=plan['variant_sha256'];path=Path(plan['variant_file'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    if sha not in VARIANTS:
        loader=importlib.util.spec_from_file_location('p14_variants_'+sha[:12],path)
        m=importlib.util.module_from_spec(loader);loader.loader.exec_module(m);VARIANTS[sha]=m
    return VARIANTS[sha]

@contextmanager
def install(module,moe,x,batch,plan):
    import torch,subchain_runtime as runtime
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel
    d=runtime.plugin('MOE-FULLSLOT',plan['parent_plan']);v=variants(plan)
    parallel=get_parallel();rank=parallel.moe_ep_rank;group=parallel.moe_ep_group.cpu_group
    n=d.request_length(batch);context=int(batch.seq_lens_cpu[0]);layer=int(moe.layer_id)
    key=f'{n}:{layer}:{context}';parent=module['_subchain_parent_forward'];previous=runtime.FORWARD_OVERRIDE
    selected=plan.get('selection',{}).get(key,plan.get('selected','D'))
    if selected=='D' or (plan.get('scope_keys') is not None and key not in plan['scope_keys']):
        with d.install(module,moe,x,batch,plan['parent_plan']):yield
        return
    def run(arm,ids):
        with v.apply(module,moe,x,batch,plan,arm):return parent(moe,x,batch,ids)
    def replay(actual_moe,hidden,actual_batch,ids):
        assert actual_moe is moe and hidden is x and actual_batch is batch
        before=d.workspace_state();records=[];first_failure=None
        reference=run('D',ids).clone();trial=run(selected,ids)
        exact=bool(torch.equal(reference,trial));flags=[None]*8
        dist.all_gather_object(flags,exact,group=group)
        if all(flags):
            for _ in range(2):run('D',ids);run(selected,ids)
            for repeat in range(int(plan.get('repetitions',15))):
                row={};order=['parent','parent-aa','trial'];order=order[repeat%3:]+order[:repeat%3]
                for arm in order:
                    dist.barrier(group=group);torch.cuda.synchronize(x.device)
                    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                    start=time.perf_counter();a.record();output=run(selected if arm=='trial' else 'D',ids)
                    b.record();b.synchronize();end=time.perf_counter()
                    row[arm]=dict(gpu_ms=a.elapsed_time(b),cpu_begin=start,cpu_end=end)
                    same=bool(torch.equal(reference,output));exact=exact and same
                    if not same and first_failure is None:
                        delta=(reference.float()-output.float()).abs()
                        first_failure=dict(arm=arm,repeat=repeat,changed=int((reference!=output).sum()),max_abs=float(delta.max()))
                records.append(row)
        flags=[None]*8;dist.all_gather_object(flags,exact,group=group)
        path=Path(plan['output']);path.mkdir(parents=True,exist_ok=True)
        after=d.workspace_state()
        assert before==after, "MoE arena capacity or pointers changed during comparison"
        row=dict(length=n,layer=layer,context=context,rank=rank,pid=os.getpid(),selected=selected,exact=exact,all_exact=all(flags),
            rows=records,plugin_sha256=SHA,variant_sha256=plan['variant_sha256'],parent_plugin_sha256=d._source_sha,
            parent_policy_sha256=plan['parent_plan']['policy_sha256'],candidate_policies=plan.get('candidate_policies',{}),
            workspace_before=before,workspace_after=after,scope='Complete routed+shared MoE input-ready through final output consumer readiness',time=time.time())
        if first_failure is not None:row['first_failure']=first_failure
        if not all(flags):
            delta=(reference.float()-trial.float()).abs()
            row.update(changed=int((reference!=trial).sum()),max_abs=float(delta.max()))
        (path/f'n{n}-l{layer}-c{context}-r{rank}.json').write_text(json.dumps(row))
        del reference,trial
        return run('D',ids)
    runtime.FORWARD_OVERRIDE=replay
    try:yield
    finally:runtime.FORWARD_OVERRIDE=previous
