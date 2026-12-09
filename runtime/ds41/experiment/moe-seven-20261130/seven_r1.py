"""Per token Top6 readiness before canonical combine; retain reuse barrier."""
from contextlib import contextmanager
import ctypes as ct
import os
from pathlib import Path
import torch
from seven_plugin_base import Proxy,shadow,install_native
CANDIDATE='R1'
CACHE={}

class Ready(Proxy):
    def __init__(self):
        super().__init__();root=Path(os.environ['SCNET_SEVEN_ROOT'])/'kernels'
        self.down=ct.CDLL(str(root/'r1_down.so')).launch_down_direct_return
        self.down.argtypes=[ct.c_void_p]*7+[ct.c_int]*3+[ct.c_uint64,ct.c_void_p,ct.c_void_p]
        self.combine=ct.CDLL(str(root/'seven_return.so')).seven_ready_combine
        self.combine.argtypes=[ct.c_void_p]*4+[ct.c_int]*2+[ct.c_uint64]*3+[ct.c_void_p]*2
        self.side=torch.cuda.Stream();self.function=shadow(self.patch,self)
        self.states={}
    def patch(self,code):
        old='            _f25_fuse(p, l2_weights, act, act_scale, indices, routes)\n';assert code.count(old)==1
        code=code.replace(old,'            _seven.return_rows(p,l2_weights,act,act_scale,indices,routes)\n',1)
        start='    rank_barrier(p, rank_idx=rank, num_ranks=ranks, barrier_signal_slot_base=20)\n'
        end='    # Combine reads only local slots.'
        a,mark,rest=code.partition(start);assert mark and end in rest
        _,tail=rest.split(end,1)
        return a+'''    _seven.finish(p,y,combine_group_map,tokens)
    rank_barrier(p, rank_idx=rank, num_ranks=ranks, barrier_signal_slot_base=20)
'''+end+tail
    def state(self,p):
        from seven_ipc import PeerTensor
        from sglang.srt.runtime_context import get_parallel
        key=p.buffer.data_ptr()
        if key not in self.states:
            flags=torch.zeros(p.num_max_tokens_per_rank*6,device=p.buffer.device,dtype=torch.int32)
            peers=PeerTensor(flags,get_parallel().moe_ep_group.cpu_group,
                Path(os.environ['SCNET_SEVEN_ROOT'])/'kernels/seven_comm.so')
            self.states[key]=(flags,peers,torch.zeros(1,device=flags.device,dtype=torch.int32))
        return self.states[key]
    def before_barrier(self,p,tokens):
        self.base.before_barrier(p,tokens)
        flags,peers,error=self.state(p);flags.zero_();error.zero_()
    def return_rows(self,p,weights,quant,scale,indices,routes):
        main=torch.cuda.current_stream();self.side.wait_stream(main)
        flags,peers,error=self.state(p)
        args=(quant,weights[0],scale,weights[1],indices,routes,p.buffer)
        with torch.cuda.stream(self.side):
            status=self.down(*(v.data_ptr() for v in args),len(routes),len(weights[0]),
                p.num_max_tokens_per_rank,p.combine.data_ptr()-p.buffer.data_ptr(),peers.pointers.data_ptr(),self.side.cuda_stream)
        if status:raise RuntimeError(f'R1 producer HIP status {status}')
    def finish(self,p,y,groups,tokens):
        flags,peers,error=self.state(p)
        main=torch.cuda.current_stream();base=p.buffer.data_ptr()
        y.fill_(float('nan'))
        status=self.combine(base,flags.data_ptr(),groups.data_ptr() if groups is not None else None,y.data_ptr(),
            tokens,p.num_max_tokens_per_rank,p.topk_idx.data_ptr()-base,p.topk_weights.data_ptr()-base,
            p.combine.data_ptr()-base,error.data_ptr(),main.cuda_stream)
        if status:raise RuntimeError(f'R1 consumer HIP status {status}')
        main.wait_stream(self.side)

@contextmanager
def install(module,moe,x,batch,plan):
    device=x.device
    if device not in CACHE:CACHE[device]=Ready()
    with install_native(CACHE[device].function):yield
