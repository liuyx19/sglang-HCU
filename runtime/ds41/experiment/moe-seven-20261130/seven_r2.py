"""Bounded tile writer overlaps local Down production; same canonical combine."""
from contextlib import contextmanager
import ctypes as ct
import os
from pathlib import Path
import torch
from seven_plugin_base import Proxy,shadow,install_native
CANDIDATE='R2'
CACHE={}
class Writer(Proxy):
    def __init__(self):
        super().__init__();root=Path(os.environ['SCNET_SEVEN_ROOT'])/'kernels'
        self.down=ct.CDLL(str(root/'r2_down.so')).launch_down_direct_return
        self.down.argtypes=[ct.c_void_p]*7+[ct.c_int]*3+[ct.c_uint64]+[ct.c_void_p]*3
        self.writer=ct.CDLL(str(root/'seven_return.so')).seven_return_tiles
        self.writer.argtypes=[ct.c_void_p]*6+[ct.c_int,ct.c_uint64]+[ct.c_void_p]*2
        self.side=torch.cuda.Stream();self.flags={};self.function=shadow(self.patch,self)
    def patch(self,code):
        old='            _f25_fuse(p, l2_weights, act, act_scale, indices, routes)\n';assert code.count(old)==1
        return code.replace(old,'            _seven.return_rows(p,l2_weights,act,act_scale,indices,routes,down)\n',1)
    def return_rows(self,p,weights,quant,scale,indices,routes,down):
        key=p.buffer.data_ptr(),len(indices)
        if key not in self.flags:
            self.flags[key]=(torch.zeros((len(indices)+63)//64,device=quant.device,dtype=torch.int32),
                             torch.zeros(1,device=quant.device,dtype=torch.int32))
        flags,error=self.flags[key];flags.zero_();error.zero_()
        main=torch.cuda.current_stream();self.side.wait_stream(main)
        offset=p.combine.data_ptr()-p.buffer.data_ptr()
        with torch.cuda.stream(self.side):
            args=p.buffer,down,routes,indices,p._w4a8_active_rows,flags
            status=self.writer(*(v.data_ptr() for v in args),p.num_max_tokens_per_rank,offset,error.data_ptr(),self.side.cuda_stream)
        if status:raise RuntimeError(f'R2 writer HIP status {status}')
        args=quant,weights[0],scale,weights[1],indices,routes,p.buffer
        status=self.down(*(v.data_ptr() for v in args),len(routes),len(weights[0]),p.num_max_tokens_per_rank,
                         offset,down.data_ptr(),flags.data_ptr(),main.cuda_stream)
        if status:raise RuntimeError(f'R2 producer HIP status {status}')
        main.wait_stream(self.side)

@contextmanager
def install(module,moe,x,batch,plan):
    if x.device not in CACHE:CACHE[x.device]=Writer()
    with install_native(CACHE[x.device].function):yield
