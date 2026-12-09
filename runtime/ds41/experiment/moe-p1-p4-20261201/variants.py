"""Incremental candidates over the retained D implementation, without new weights."""
from contextlib import contextmanager
from types import SimpleNamespace
from pathlib import Path
import ctypes as ct
import hashlib,json
import torch
R=Path('/experiment/moe-p1-p4-20261201')
P2={};P3={};POLICY_VERIFIED=set()
KERNEL_SHA={'p2': 'a7001e915386eb13d23f3fc095ed9d85cb811efe92d18164a4178a20aaa17677', 'p3': '299ed77165da2920ac796ed5422a3d4956d2aea1ff3015c07925f82f396cda81'}

def binary(name,stem):
    sha=KERNEL_SHA[name]
    path=R/'build'/(stem+'-'+sha[:16]+'.so')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    return path

class PeerGrouped:
    def __init__(self,old):
        self.old=old;self.cache={};self.lib=ct.CDLL(str(binary('p2','p2_routes')))
        self.lib.p2_count.argtypes=[ct.c_void_p]*4+[ct.c_int]*3+[ct.c_void_p]
        self.lib.p2_gather.argtypes=[ct.c_void_p]*9+[ct.c_int]*3+[ct.c_void_p]
    def __getattr__(self,name):return getattr(self.old,name)
    def count_routes(self,sym,ranks,experts,capacity,topk,hidden,rank,alignment):
        if (ranks,experts,topk,hidden,alignment)!=(8,392,6,5120,64):
            return self.old.count_routes(sym,ranks,experts,capacity,topk,hidden,rank,alignment)
        key=sym.data_ptr()
        if key not in self.cache:
            self.cache[key]=[torch.empty(392,device=sym.device,dtype=torch.int32),torch.empty(50,device=sym.device,dtype=torch.int32),torch.empty(392,device=sym.device,dtype=torch.int32)]
        counts,offsets,bases=self.cache[key]
        status=self.lib.p2_count(sym.data_ptr(),counts.data_ptr(),offsets.data_ptr(),bases.data_ptr(),experts,capacity,rank,torch.cuda.current_stream(sym.device).cuda_stream)
        if status:raise RuntimeError(f'P2 count HIP {status}')
        return offsets
    def gather_routes(self,sym,offsets,routes,indices,x,scale,ranks,experts,capacity,topk,hidden,rank,device_rows,inverse,weights):
        if (ranks,experts,topk,hidden)!=(8,392,6,5120) or not device_rows or inverse is None:
            return self.old.gather_routes(sym,offsets,routes,indices,x,scale,ranks,experts,capacity,topk,hidden,rank,device_rows,inverse,weights)
        counts,actual,bases=self.cache[sym.data_ptr()];assert actual is offsets
        routes.fill_(-1);indices.fill_(-1);inverse.fill_(-1)
        args=(sym,counts,bases,routes,indices,inverse,weights,x,scale)
        status=self.lib.p2_gather(*(v.data_ptr() for v in args),experts,capacity,rank,torch.cuda.current_stream(sym.device).cuda_stream)
        if status:raise RuntimeError(f'P2 gather HIP {status}')

class ScheduledDown:
    def __init__(self,original):
        self.original=original;self.cache={};self.lib=ct.CDLL(str(binary('p3','p3_down')))
        self.lib.p3_keys.argtypes=[ct.c_void_p]*3+[ct.c_int]*3+[ct.c_void_p]
        self.lib.p3_order.argtypes=[ct.c_void_p]*2+[ct.c_int,ct.c_void_p]
        self.lib.launch_scheduled_down.argtypes=[ct.c_void_p]*9+[ct.c_int]*3+[ct.c_uint64,ct.c_void_p,ct.c_void_p]
    def __call__(self,p,weights,quant,scale,indices,routes,block_m,n_loop):
        from sglang.srt.runtime_context import get_parallel
        assert (block_m,n_loop,quant.shape[1],len(weights[0]))==(64,4,2304,48)
        tiles=(len(routes)+63)//64;key=(quant.device,tiles)
        if key not in self.cache:
            self.cache[key]=(torch.empty(tiles,dtype=torch.int64,device=quant.device),torch.empty(8,dtype=torch.int32,device=quant.device),torch.empty(tiles,dtype=torch.int32,device=quant.device))
        keys,counters,order=self.cache[key];stream=torch.cuda.current_stream(quant.device).cuda_stream
        status=self.lib.p3_keys(routes.data_ptr(),keys.data_ptr(),counters.data_ptr(),len(routes),p.num_max_tokens_per_rank,get_parallel().moe_ep_rank,stream)
        if status:raise RuntimeError(f'P3 keys HIP {status}')
        permutation=torch.argsort(keys,stable=True)
        status=self.lib.p3_order(permutation.data_ptr(),order.data_ptr(),tiles,stream)
        if status:raise RuntimeError(f'P3 order HIP {status}')
        args=(quant,weights[0],scale,weights[1],indices,routes,p.buffer,*self.original.down_replica)
        offset=p.combine.data_ptr()-p.buffer.data_ptr()
        status=self.lib.launch_scheduled_down(*(v.data_ptr() for v in args),len(routes),49,p.num_max_tokens_per_rank,offset,order.data_ptr(),stream)
        if status:raise RuntimeError(f'P3 down HIP {status}')

@contextmanager
def apply(module,moe,x,batch,plan,selected):
    import subchain_runtime as runtime
    d=runtime.plugin('MOE-FULLSLOT',plan['parent_plan'])
    names=set(selected.split('+')) if selected!='D' else set()
    parent=plan['parent_plan'];value=dict(parent)
    if 'P1' in names:
        descriptor=plan['candidate_policies']['P1']
        identity=(descriptor['path'],descriptor['sha256'])
        if identity not in POLICY_VERIFIED:
            assert hashlib.sha256(Path(descriptor['path']).read_bytes()).hexdigest()==descriptor['sha256']
            POLICY_VERIFIED.add(identity)
        value.update(policy_file=descriptor['path'],policy_sha256=descriptor['sha256'])
    _,rep=d.resident(moe,tuple(d.policies(parent)['topology'][str(int(moe.layer_id))]))
    scope=rep.function.__globals__;old_ext=scope['w4a8_ext'];old_return=rep.projection.return_rows
    try:
        if 'P2' in names:
            key=id(old_ext)
            if key not in P2:P2[key]=PeerGrouped(old_ext)
            scope['w4a8_ext']=P2[key]
        if 'P3' in names:
            key=id(rep.projection)
            if key not in P3:P3[key]=ScheduledDown(rep.projection)
            rep.projection.return_rows=P3[key]
        with d.install(module,moe,x,batch,value):yield
    finally:
        scope['w4a8_ext']=old_ext;rep.projection.return_rows=old_return
