"""Candidate implementations at the existing expert runner boundaries."""
from seven_runtime import ACTIVE,CTX,enabled
import ctypes as ct
import os
from pathlib import Path

COMM=None
DIRECT=None

def comm():
    global COMM
    if COMM is None:
        COMM=ct.CDLL(str(Path(os.environ['SCNET_SEVEN_ROOT'])/'kernels/seven_comm.so'))
        COMM.seven_build_tasks.argtypes=[ct.c_void_p]*2+[ct.c_int]*4+[ct.c_void_p]
        COMM.seven_count_tasks.argtypes=[ct.c_void_p]*5+[ct.c_int]*3+[ct.c_void_p]
        COMM.seven_gather_tasks.argtypes=[ct.c_void_p]*11+[ct.c_int]*3+[ct.c_void_p]
        COMM.seven_source_count.argtypes=[ct.c_void_p]*3+[ct.c_int]*3+[ct.c_void_p]
        COMM.seven_source_layout.argtypes=[ct.c_void_p]*8+[ct.c_int]*3+[ct.c_void_p]
    return COMM

def workspace_rows(rows,ranks,capacity,experts,alignment,tokens):
    # One stable upper-bound workspace across baseline and source-grouped trials
    # avoids reallocating/aliasing a multi-GB arena on every A/B call.
    return ((ranks*capacity*6 + max(49,experts)*(alignment-1)+alignment-1)//alignment)*alignment

class Tasks:
    def __init__(self,p):
        import torch
        from sglang.srt.runtime_context import get_parallel
        from seven_ipc import PeerTensor
        self.local=torch.empty(8+8*p.num_max_tokens_per_rank*6,dtype=torch.int32,device=p.buffer.device)
        self.peers=PeerTensor(self.local,get_parallel().moe_ep_group.cpu_group,
                              Path(os.environ['SCNET_SEVEN_ROOT'])/'kernels/seven_comm.so')
        self.prefix=torch.empty(9,dtype=torch.int32,device=p.buffer.device)
        self.counts=torch.empty(p.num_experts//8,dtype=torch.int32,device=p.buffer.device)
        self.offsets=torch.empty(p.num_experts//8+1,dtype=torch.int32,device=p.buffer.device)

def before_barrier(p,tokens):
    if not enabled('D2'):return
    import torch
    if not hasattr(p,'_seven_tasks'):p._seven_tasks=Tasks(p)
    t=p._seven_tasks;t.local[:8].zero_()
    stream=torch.cuda.current_stream(p.buffer.device).cuda_stream
    status=comm().seven_build_tasks(p.buffer.data_ptr(),t.local.data_ptr(),p.num_experts,
                                   p.num_max_tokens_per_rank,tokens,p.group.rank(),stream)
    if status:raise RuntimeError(f'D2 task build HIP status {status}')

def count_routes(native,p,args,alignment):
    if enabled('D3'):
        import torch
        if not hasattr(p,'_seven_source_counts'):
            p._seven_source_counts=torch.empty(p.num_experts,dtype=torch.int32,device=p.buffer.device)
            p._seven_source_offsets=torch.empty(p.num_experts+1,dtype=torch.int32,device=p.buffer.device)
        p._seven_source_counts.zero_()
        stream=torch.cuda.current_stream(p.buffer.device).cuda_stream
        status=comm().seven_source_count(p.buffer.data_ptr(),p._seven_source_counts.data_ptr(),
            p._seven_source_offsets.data_ptr(),p.num_experts,p.num_max_tokens_per_rank,p.group.rank(),stream)
        if status:raise RuntimeError(f'D3 count HIP status {status}')
        bound=workspace_rows(0,8,p.num_max_tokens_per_rank,p.num_experts//8,64,0)
        p._seven_d3_active=int(p._seven_source_offsets[-1].item())<=bound
        if not p._seven_d3_active:return native.count_routes(p.buffer,*args,alignment)
        return p._seven_source_offsets
    if not enabled('D2'):return native.count_routes(p.buffer,*args,alignment)
    import torch
    assert alignment==64
    t=p._seven_tasks;t.counts.zero_()
    stream=torch.cuda.current_stream(p.buffer.device).cuda_stream
    status=comm().seven_count_tasks(p.buffer.data_ptr(),t.peers.pointers.data_ptr(),t.prefix.data_ptr(),
        t.counts.data_ptr(),t.offsets.data_ptr(),p.num_experts,p.num_max_tokens_per_rank,p.group.rank(),stream)
    if status:raise RuntimeError(f'D2 count HIP status {status}')
    return t.offsets

def gather_routes(native,p,offsets,routes,indices,x,scale,args,device_rows,inverse,weights):
    if enabled('D3') and getattr(p,'_seven_d3_active',False):
        import torch
        assert device_rows and inverse is not None and weights is not None
        p._seven_source_counts.zero_();routes.fill_(-1);indices.fill_(-1);inverse.fill_(-1)
        stream=torch.cuda.current_stream(p.buffer.device).cuda_stream
        tensors=(p.buffer,p._seven_source_counts,offsets,routes,indices,inverse,weights,scale)
        status=comm().seven_source_layout(*(v.data_ptr() for v in tensors),p.num_experts,
            p.num_max_tokens_per_rank,p.group.rank(),stream)
        if status:raise RuntimeError(f'D3 layout HIP status {status}')
        return
    if not enabled('D2'):
        return native.gather_routes(p.buffer,offsets,routes,indices,x,scale,*args,device_rows,inverse,weights)
    import torch
    assert device_rows and inverse is not None and weights is not None
    t=p._seven_tasks;t.counts.zero_();routes.fill_(-1);indices.fill_(-1);inverse.fill_(-1)
    stream=torch.cuda.current_stream(p.buffer.device).cuda_stream
    tensors=(p.buffer,t.peers.pointers,t.prefix,t.counts,offsets,routes,indices,inverse,weights,x,scale)
    status=comm().seven_gather_tasks(*(v.data_ptr() for v in tensors),p.num_experts,
                                   p.num_max_tokens_per_rank,p.group.rank(),stream)
    if status:raise RuntimeError(f'D2 gather HIP status {status}')

def gate(native,p,inputs,weights,out,indices,routes,block_m,n_loop):
    if enabled('D3') and getattr(p,'_seven_d3_active',False):
        global DIRECT
        import torch
        if DIRECT is None:
            DIRECT=ct.CDLL(str(Path(os.environ['SCNET_SEVEN_ROOT'])/'kernels/direct_gate.so'))
            DIRECT.seven_direct_gate.argtypes=[ct.c_void_p]*7+[ct.c_int]*2+[ct.c_uint64,ct.c_void_p]
        assert len(weights[0])==48 and (block_m,n_loop)==(64,4)
        stream=torch.cuda.current_stream(p.buffer.device).cuda_stream
        tensors=(weights[0],out,inputs[1],weights[1],indices,routes,p.buffer)
        offset=p.x.data_ptr()-p.buffer.data_ptr()
        status=DIRECT.seven_direct_gate(*(v.data_ptr() for v in tensors),len(indices),
                                        p.num_max_tokens_per_rank,offset,stream)
        if status:raise RuntimeError(f'D3 Gate/Up HIP status {status}')
        return
    if enabled('E2'):
        from megamoe.w4a8 import w4a8_ext
        context=CTX.get()
        modes=context['plan'].get('gate_modes_by_rank')
        mode=int(modes[p.group.rank()] if modes else context['plan'].get('gate_mode',10644))
        return w4a8_ext.gemm(inputs[0],weights[0],out,inputs[1],weights[1],indices,mode)
    return native(inputs,weights,out,indices,block_m=block_m,n_loop=n_loop)
