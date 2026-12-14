"""Guarded integration into the existing eight-worker prefill entry."""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as ct
import stack_evidence as evidence
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from statistics import median

CANDIDATE="DG-THREE"
PATCHES=[]
AUDIT={}
HITS={}
READY_MAIN={}
PTR=ct.c_void_p
PROMPT_LENGTH=ContextVar("three_prompt_length",default=None)

@lru_cache(None)
def installed_matches(path,digest):
    p=Path(path)
    return p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==digest

def backend_ready(spec):
    path,digest=spec
    if path in READY_MAIN:return True
    if not installed_matches(path,digest):return False
    try:READY_MAIN[path]=ct.CDLL(path,mode=os.RTLD_NOLOAD|os.RTLD_NOW)
    except OSError:return False
    return True

def with_length_scope(old):
    def forward(layer,x,positions,forward_batch,*args,**kw):
        lengths=getattr(forward_batch,"orig_seq_lens_cpu",None)
        n=int(lengths[0]) if lengths is not None and len(lengths)==1 else None
        mark=PROMPT_LENGTH.set(n)
        try:return old(layer,x,positions,forward_batch,*args,**kw)
        finally:PROMPT_LENGTH.reset(mark)
    return forward

@lru_cache(None)
def function(path,sha,name):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
    f=getattr(ct.CDLL(path),name)
    f.argtypes=([PTR]*7+[ct.c_int]*5+[PTR] if name=="dg_hist_score"
                else [ct.POINTER(PTR)]+[ct.c_int]*4+[ct.c_float]*3+[PTR])
    f.restype=ct.c_int
    return f

def policy():
    import subchain_runtime as rt
    return rt.spec().get("three") if rt.CONTROL[0]==3 else None

def timed(a,b):
    import torch
    rows=[]
    for i in range(9):
        row={}
        for j in range(3):
            key,fn=(("A1",a),("A2",a),("B",b))[(i+j)%3]
            lo=torch.cuda.Event(enable_timing=True);hi=torch.cuda.Event(enable_timing=True)
            lo.record();v=fn();hi.record();hi.synchronize();del v
            row[key]=lo.elapsed_time(hi)
        rows.append(row)
    return rows

def add(sp,key):
    d=HITS.setdefault(sp["label"],{})
    d[key]=d.get(key,0)+1

def wrap_score(old):
    def score(native,scratch,q,kv,weights,start,stop,width,**options):
        import torch
        ref=lambda:old(native,scratch,q,kv,weights,start,stop,width,**options)
        sp=policy()
        if not sp or sp["arm"] not in ("A","B","shadow") or "score" not in sp["enabled"]:return ref()
        qr=q[0];kl=kv[0].shape[0];m=len(qr)
        if (m<1 or kl<1 or width<4 or width%4 or width>(1<<20) or kl>(1<<20) or q[1] is not None or
            options.get("candidate_blocks") is not None or qr.shape[1:]!=(32,128) or kv[0].shape!=(kl,64)
            or qr.dtype!=torch.bfloat16 or kv[0].dtype not in (torch.int8,torch.uint8)
            or kv[1].dtype!=torch.int32 or weights.dtype!=torch.float32 or start.dtype!=torch.int32 or stop.dtype!=torch.int32
            or weights.shape!=(m,32) or start.shape!=(m,) or stop.shape!=(m,) or kv[1].shape!=(kl,)
            or not all(v.is_contiguous() and v.device==qr.device for v in (qr,*kv,weights,start,stop))
            or torch.cuda.is_current_stream_capturing()):return ref()
        m4=False
        if scratch is not None:
            if (scratch.dtype!=torch.float32 or scratch.device!=qr.device or not scratch.is_contiguous() or scratch.numel()<m*width):return ref()
            import r14_attention_live_entry as entry
            import r14_attention_score_m4_live as m4score
            from r14_attention_m19_live import PLAN
            plan=PLAN.get()
            m4=m4score.ACTIVE.get() and ((entry.SCORE_LAYER.get(),kl,m) in m4score.selection()
                  or (plan is not None and m in plan["bands"]))
        masked=(scratch is not None and sp.get("reuse_masked",False) and entry.CONFIG.get("a1_mode")=="masked")
        key=f"score-{kl}-"+("m4" if m4 else "scratch" if scratch is not None else "fresh")
        if sp.get("only") and key not in sp["only"]:return ref()
        add(sp,key)
        if sp["arm"]=="A":return ref()
        split=1 << (max(1,min(32,524288//kl)).bit_length()-1)
        mode=0
        split=min(split,(m+31)//32)
        if m4 or masked:mode+=2
        if evidence.folder:evidence.hit("historical-score",m,kl,width)
        f=function(sp["dir"]+"/score.so",sp["hash"]["score.so"],"dg_hist_score")
        stream=torch.cuda.current_stream(qr.device).cuda_stream
        ptr=[v.data_ptr() for v in (qr,*kv,weights,start,stop)]
        def run():
            out=(scratch.reshape(-1)[:m*width].view(m,width) if scratch is not None else
                 torch.empty((m,width),device=qr.device,dtype=torch.float32))
            rc=f(*ptr,out.data_ptr(),m,kl,width,split,mode,stream)
            if rc:raise RuntimeError(("score launch",rc))
            return out
        if sp["arm"]=="shadow":
            tag=sp["label"]+":"+key
            if tag not in AUDIT:
                ref_out=ref(); cpu=ref_out.cpu();del ref_out
                # When reusing masked storage, demand identical overwrite footprints
                # in addition to checking every defined FP32 score against production.
                same_padding=True
                if masked:
                    view=scratch.reshape(-1)[:m*width].view(m,width)
                    view.fill_(7.25)
                    ref_out=ref();expected=ref_out.cpu();del ref_out
                    view.fill_(7.25)
                other=run()
                dif=0
                lengths=(stop-start).cpu()
                col=torch.arange(width,device="cpu")[None,:]
                for r in range(0,m,32):
                    valid=col<lengths[r:r+32,None]
                    diff=cpu[r:r+32].view(torch.int32)!=other[r:r+32].cpu().view(torch.int32)
                    dif+=int((diff&valid).sum())
                    if masked:
                        same_padding &= expected[r:r+32].view(torch.int32).equal(other[r:r+32].cpu().view(torch.int32))
                del other
                if masked:del expected
                ok=dif==0 and same_padding
                AUDIT[tag]=dict(key=key,m=m,wrong=dif+int(not same_padding),padding_exact=same_padding,measure=timed(ref,run) if ok else [])
                if masked:
                    view.copy_(cpu)
                    return view
                del cpu
            return ref()
        return run()
    return score

def wrap_mhc(old):
    def call(*a,**kw):
        import torch
        sp=policy()
        ref=lambda:old(*a,**kw)
        if not sp or sp["arm"] not in ("A","B","shadow") or "mhc" not in sp["enabled"]:return ref()
        if sp.get("mhc_parent") and not backend_ready(sp["mhc_parent"]):return ref()
        if len(a)!=13 or set(kw)!={"fn_packed"} or a[0].ndim!=2 or a[0].shape[1]!=5120 or a[0].shape[0]<32 or torch.cuda.is_current_stream_capturing() or a[12]!=20:return ref()
        m,h=a[0].shape;packed=kw["fn_packed"]
        shapes=[(m,h),(m,4,h),(m,4),(m,4),(m,4,4),(24,4*h),(3,),(24,),(h,),(2*24*4*h,)]
        types=[torch.bfloat16]*2+[torch.float32]*6+[torch.bfloat16]*2
        vals=(*a[:9],packed)
        if not all(isinstance(v,torch.Tensor) and v.device==a[0].device and v.is_contiguous() and
                   tuple(v.shape)==shape and v.dtype==dtype for v,shape,dtype in zip(vals,shapes,types)):return ref()
        key=f"mhc-{m}"
        if sp.get("only") and key not in sp["only"]:return ref()
        add(sp,key)
        if sp["arm"]=="A":return ref()
        if evidence.folder:evidence.hit("dg-mhc",m,h)
        lib=sp["mhc"];f=function(sp.get("mhc_dir",sp["dir"])+"/"+lib,sp["hash"][lib],"dg_mhc")
        ptr=[v.data_ptr() for v in vals];stream=torch.cuda.current_stream(a[0].device).cuda_stream
        def run():
            z,u,pre,post,comb=[torch.empty_like(a[j]) for j in (1,0,2,3,4)]
            tmp=a[4].new_empty((m,4,32))
            ptrs=(PTR*16)(*ptr,*(x.data_ptr() for x in (z,u,pre,post,comb,tmp)))
            rc=f(ptrs,m,h,4,20,*a[9:12],stream)
            if rc:raise RuntimeError(("mhc launch",rc))
            return z,u,(pre,post,comb)
        if sp["arm"]=="shadow":
            tag=sp["label"]+":"+key
            if tag not in AUDIT:
                z,u,co=ref();cpu=[v.cpu() for v in (z,u,*co)];del z,u,co
                z,u,co=run();exact=all(v.cpu().view(torch.uint8).equal(w.view(torch.uint8)) for v,w in zip((z,u,*co),cpu))
                del z,u,co,cpu
                AUDIT[tag]=dict(key=key,wrong=int(not exact),measure=timed(ref,run) if exact else [])
            return ref()
        return run()
    return call

@contextmanager
def install(module,moe,x,batch,plan):
    import subchain_runtime as rt
    import r14_attention_live_entry as scores
    from sglang.kernels.ops.layernorm import mhc
    from sglang.srt.runtime_context import get_parallel
    sp=plan["three"];rank=int(get_parallel().attn_cp_rank)
    if sp["arm"] in ("drain","teardown"):
        folder=Path(sp["out"])/sp["label"]
        if not (folder/f"r{rank}.json").exists():
            folder.mkdir(parents=True,exist_ok=True)
            p=folder/f"r{rank}.tmp";p.write_text(json.dumps(dict(rank=rank,pid=os.getpid(),audit=AUDIT,hits=HITS)));p.replace(folder/f"r{rank}.json")
    if sp["arm"]=="teardown":
        for obj,name,old,new in reversed(PATCHES):
            assert getattr(obj,name) is new
            setattr(obj,name,old)
        PATCHES.clear()
    elif not PATCHES:
        if sp.get("score_lengths"):
            from sglang.srt.models.deepseek_v4 import MQALayer
            old=MQALayer.forward
            new=with_length_scope(old)
            MQALayer.forward=new
            PATCHES.append((MQALayer,"forward",old,new))
        for target,obj,name,wrapper in (("score",scores,"compute_score",wrap_score),("mhc",mhc,"mhc_mega_boundary",wrap_mhc)):
            if target in sp["enabled"]:
                old=getattr(obj,name); new=wrapper(old);setattr(obj,name,new);PATCHES.append((obj,name,old,new))
    with rt.plugin("FLASHMLA-R20",plan).install(module,moe,x,batch,plan):yield
