"""Resident immutable hot-expert replicas; no shared cross-layer replica slot."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import os,time,sys
import torch
import torch.distributed as dist
from seven_plugin_base import Proxy,shadow,install_native
CANDIDATE='E1'
CACHE={}

class Experts:
    def __init__(self,original,groups):self.original=original;self.mega_w4a8_combine_groups=groups
    def __getattr__(self,name):return getattr(self.original,name)

class Replica(Proxy):
    def __init__(self,moe,plan):
        super().__init__()
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
        import importlib.util
        self.experts=moe.experts;rank=get_parallel().moe_ep_rank
        group=get_parallel().moe_ep_group.device_group
        layer=int(moe.layer_id);strategy=plan['replica']
        hot_by_rank=strategy.get('hot_physical_by_rank',[strategy.get('hot_physical',0)]*8)
        original=get_global_expert_location_metadata().physical_to_logical_map_cpu[layer].reshape(-1).tolist()
        packed=[];start=time.perf_counter()
        for value in (*self.experts.mega_l1_weights,*self.experts.mega_l2_weights):
            owner,slot=divmod(hot_by_rank[rank],48)
            replica=value[slot] if owner==rank else torch.empty_like(value[0])
            scratch=torch.empty_like(value[0])
            for receiver,hot in enumerate(hot_by_rank):
                source,index=divmod(hot,48)
                if source==receiver:continue
                packet=value[index] if rank==source else scratch
                dist.broadcast(packet,src=dist.get_global_rank(group,source),group=group)
                if rank==receiver:replica.copy_(packet)
            packed.append(replica)
        torch.cuda.synchronize()
        root=Path(os.environ['SCNET_SEVEN_ROOT'])
        loader=importlib.util.spec_from_file_location('seven_compact_projections',root/'f33_projections.py')
        helper=importlib.util.module_from_spec(loader);loader.loader.exec_module(helper)
        self.projection=helper.CompactProjections(root/'kernels',tuple(packed[:2]),tuple(packed[2:]))
        name='seven_f7_remap_helper'
        if name not in sys.modules:
            loader=importlib.util.spec_from_file_location(name,root/'f7_remap.py')
            helper=importlib.util.module_from_spec(loader);sys.modules[name]=helper;loader.loader.exec_module(helper)
        self.remap=sys.modules[name].fused_stripe
        expanded=[e for r in range(8) for e in (*original[r*48:(r+1)*48],original[hot_by_rank[r]])]
        self.groups=torch.tensor(expanded,device=packed[0].device,dtype=torch.int32)//48
        choices_by_hot=strategy.get('targets_by_hot')
        if choices_by_hot is None:choices_by_hot={str(strategy['hot_physical']):strategy['targets']}
        table=torch.arange(384,device=packed[0].device,dtype=torch.int64)
        table=(table//48*49+table%48)[None].expand(16,384).clone()
        for hot,choices in choices_by_hot.items():
            hot=int(hot);assert len(choices)==16
            for bucket,target in enumerate(choices):
                if target==hot//48:continue
                assert hot_by_rank[target]==hot
                table[bucket,hot]=target*49+48
        mapping=torch.tensor(expanded,device=table.device)
        reference=torch.tensor(original,device=table.device)[None].expand(16,384)
        assert torch.equal(mapping[table],reference)
        self.table=table;self.proxy_experts=Experts(self.experts,self.groups)
        self.function=shadow(self.patch,self)
        print('SEVEN_E1_RESIDENT',layer,rank,sum(v.nbytes for v in packed),(time.perf_counter()-start)*1000,flush=True)
    def patch(self,code):
        for name in ('l1_weights','l2_weights'):
            old=f'_check_weights({name}, local_experts,';assert code.count(old)==1
            code=code.replace(old,f'_check_weights({name}, local_experts-1,',1)
        old='        if _f25_use(device_rows, rank_partials, block_m2, n_loop2, p):\n'
        assert code.count(old)==1
        code=code.replace(old,'''        if True:
            assert device_rows and not rank_partials
            _seven.projection.return_rows(p,l2_weights,act,act_scale,indices,routes,block_m2,n_loop2)
        elif _f25_use(device_rows, rank_partials, block_m2, n_loop2, p):
''',1)
        old='            from f1_live_gate import apply as _f1_apply\n';assert code.count(old)==1
        return code.replace(old,'            _f1_apply = _seven.activation\n',1)
    def activation(self,native,p,*args,**kwargs):
        from f1_live_gate import apply
        p.num_experts=384
        try:return apply(native,p,*args,**kwargs)
        finally:p.num_experts=392
    def gate(self,native,p,inputs,weights,out,indices,routes,block_m,n_loop):
        self.projection.project(inputs,weights,out,indices,block_m=block_m,n_loop=n_loop)

@contextmanager
def install(module,moe,x,batch,plan):
    import json
    key=int(moe.layer_id),json.dumps(plan['replica'],sort_keys=True),moe.experts.mega_l1_weights[0].data_ptr()
    if key not in CACHE:CACHE[key]=Replica(moe,plan)
    replica=CACHE[key]
    parent=module['_run_standalone_hcu_w4a8_mega_moe']
    def run(hidden,ids,weights,experts,buf,**settings):
        assert buf.num_experts==384
        out=replica.remap(ids,replica.table)
        buf.num_experts=392
        try:return parent(hidden,out,weights,replica.proxy_experts,buf,**settings)
        finally:buf.num_experts=384
    module['_run_standalone_hcu_w4a8_mega_moe']=run
    try:
        with install_native(replica.function):yield
    finally:module['_run_standalone_hcu_w4a8_mega_moe']=parent
