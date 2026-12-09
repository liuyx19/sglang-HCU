"""Mirror the loaded MegaMoE fine-grained symmetric allocation and imports."""
from contextlib import contextmanager
import ctypes as ct
import ctypes.util
import torch
import torch.distributed as dist

def backend_mode():
    import megamoe
    return megamoe._C,megamoe._dcu_peer_memory_mode()=='fabric'

def share(backend,fabric,pointer,handle,group,device):
    handles=[None]*dist.get_world_size(group)
    dist.all_gather_object(handles,handle,group=group);rank=dist.get_rank(group=group)
    opening=backend.open_hip_fabric_handles if fabric else backend.open_hip_ipc_handles
    addresses=opening(handles,rank);addresses[rank]=pointer
    return addresses,torch.tensor(addresses,device=device,dtype=torch.uint64)

class RawSignals:
    def __init__(self,count,device,group):
        self.count=count;self.device=device;self.backend,self.fabric=backend_mode()
        allocate=self.backend.allocate_hip_fabric_signal_buffer if self.fabric else self.backend.allocate_hip_ipc_signal_buffer
        self.pointer,handle=allocate(count*4)
        self.addresses,self.pointers=share(self.backend,self.fabric,self.pointer,handle,group,device)
        self.library=ct.CDLL(ctypes.util.find_library('amdhip64') or 'libamdhip64.so')
        self.library.hipMemsetAsync.argtypes=[ct.c_void_p,ct.c_int,ct.c_size_t,ct.c_void_p]
        self.library.hipMemcpy.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_int]
    def data_ptr(self):return self.pointer
    def zero_(self):
        status=self.library.hipMemsetAsync(self.pointer,0,self.count*4,torch.cuda.current_stream(self.device).cuda_stream)
        if status:raise RuntimeError(f'Native signal clear status {status}')
        return self
    def cpu(self):
        out=torch.empty(self.count,dtype=torch.int32)
        status=self.library.hipMemcpy(out.data_ptr(),self.pointer,self.count*4,2)
        if status:raise RuntimeError(f'Native signal readback status {status}')
        return out
    def __getitem__(self,index):return self.cpu()[index]

class NativePeerTensor:
    def __init__(self,tensor,cpu_group,library=None):
        self.backend,self.fabric=backend_mode()
        allocate=(self.backend.allocate_hip_fabric_buffer if self.fabric else self.backend.allocate_hip_ipc_buffer)
        self.raw,self.pointer,handle=allocate(tensor.numel()*tensor.element_size())
        assert self.raw.is_cuda and self.raw.dtype==torch.int8
        # Preserve the Tensor object the caller owns, replace only its storage.
        tensor.set_(self.raw.view(tensor.dtype).view(tensor.shape))
        self.tensor=tensor
        self.addresses,self.pointers=share(self.backend,self.fabric,self.pointer,handle,cpu_group,tensor.device)
        # Native allocation/mappings are retained for the serving process lifetime.

@contextmanager
def peer_scope():
    import seven_ipc
    old=seven_ipc.PeerTensor;seven_ipc.PeerTensor=NativePeerTensor
    try:yield
    finally:seven_ipc.PeerTensor=old
