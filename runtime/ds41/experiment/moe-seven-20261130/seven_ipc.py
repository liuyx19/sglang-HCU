"""Persistent HIP IPC mappings, held until the serving worker exits."""
import ctypes as ct
from pathlib import Path
import torch
import torch.distributed as dist

class PeerTensor:
    def __init__(self, tensor, cpu_group, library):
        self.tensor=tensor
        self.lib=ct.CDLL(str(library))
        self.lib.m150_handle_size.restype=ct.c_size_t
        self.lib.m150_export.argtypes=(ct.c_void_p,ct.c_void_p,ct.POINTER(ct.c_size_t))
        self.lib.m150_import.argtypes=(ct.c_void_p,ct.POINTER(ct.c_void_p))
        size=self.lib.m150_handle_size()
        raw=ct.create_string_buffer(size);offset=ct.c_size_t()
        torch.cuda.synchronize(tensor.device)
        rc=self.lib.m150_export(tensor.data_ptr(),raw,ct.byref(offset))
        records=[None]*8
        dist.all_gather_object(records,(rc,raw.raw,offset.value),group=cpu_group)
        if any(r[0] for r in records):raise RuntimeError(f'HIP export failed: {[r[0] for r in records]}')
        rank=dist.get_rank(group=cpu_group);pointers=[];self.mappings=[]
        for r,(status,handle,off) in enumerate(records):
            if r==rank:
                pointers.append(tensor.data_ptr());continue
            base=ct.c_void_p()
            status=self.lib.m150_import(ct.create_string_buffer(handle,size=size),ct.byref(base))
            if status:raise RuntimeError(f'HIP import {r} failed: {status}')
            self.mappings.append(base)
            pointers.append(base.value+off)
        self.pointers=torch.tensor(pointers,dtype=torch.uint64,device=tensor.device)
        # Do not close mappings between layer/case replays: peers may still hold
        # GPU references. The process lifecycle owns these imports.
