"""CP8 Q expansion with RoPE and small-row input projection."""
import torch
import triton
import triton.language as tl

import cp8_attention as state


def enabled(t):
    return state.active() and state.on(1) and t>=512


def fused(a,b,sa,sb,positions,table,ops):
    t = len(a)
    z = torch.empty((t,32768),device=a.device,dtype=torch.bfloat16)
    bm,bn = (256,128) if t >= 3072 else (128,256)
    expand[(triton.cdiv(t,bm)*(32768//bn),)](a,b,sa,sb,z,positions,torch.view_as_real(table),t,
                                      bm,bn,64,
                                      num_warps=8,num_stages=2)
    if state.check('query',t):
        from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
        ref=ops.blaslt_scaled_mm(a,b,scale_a=sa,scale_b=sb,out_dtype=torch.bfloat16,bias=None)
        fused_rope_inplace(ref.view(t,64,512)[...,-64:],None,table,positions=positions)
        if not torch.equal(z,ref):
            raise ValueError(("CP8 Q", t, sum(int((x!=y).sum(dtype=torch.int32)) for x,y in zip(z.split(64),ref.split(64)))))
    return z


@triton.jit
def expand(A,B,SA,SB,C,POS,F,T,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid = tl.program_id(0)
    m = (pid % tl.cdiv(T,BM)) * BM + tl.arange(0,BM)
    start = (pid // tl.cdiv(T,BM)) * BN
    n = start + tl.arange(0,BN)
    k = tl.arange(0,BK)
    acc = tl.full((BM,BN),0,tl.int32)
    for i in range(1280//BK):
        a = tl.load(A+(m[:,None]%T)*1280+i*BK+k[None,:])
        b = tl.load(B+n[None,:]*1280+i*BK+k[:,None])
        acc = tl.dot(a,b,acc,out_dtype=tl.int32)
    sx = tl.load(SA+m,m<T,0.)
    sw = tl.load(SB+n)
    z = (acc.to(tl.float32)*(sx[:,None]*sw[None,:])).to(tl.bfloat16)
    if (start+BN)%512 == 0:
        pos = tl.load(POS+m,m<T,0)
        d = tl.arange(0,BN)
        v = z.to(tl.float32)
        freq = tl.load(F+pos[:,None]*64+(d%64)[None,:],(d>=BN-64)[None,:],0.)
        c,s = tl.split(tl.reshape(freq,(BM,BN//2,2)))
        cs = tl.reshape(tl.join(c,c),(BM,BN))
        sn = tl.reshape(tl.join(s,s),(BM,BN))
        y = tl.where((d%2==0)[None,:], v*sn, -v*sn)
        rot = tl.reshape(tl.flip(tl.reshape(y,(BM,BN//2,2)),2),(BM,BN))
        z = tl.where((d>=BN-64)[None,:], (v*cs+rot).to(tl.bfloat16), z)
    tl.store(C+m[:,None]*32768+n[None,:],z,m[:,None]<T)


@triton.jit
def linear(A,B,SA,SB,C,T,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,
           BK:tl.constexpr):
    p = tl.program_id(0)
    mt = tl.cdiv(T,BM)
    mi, ni = p % mt, p // mt
    m = mi*BM + tl.arange(0,BM)
    n = ni*BN + tl.arange(0,BN)
    j = tl.arange(0,BK)
    acc = tl.full((BM,BN),0,tl.int32)
    for i in range(K//BK):
        a = tl.load(A+(m[:,None]%T)*K+i*BK+j[None,:])
        b = tl.load(B+n[None,:]*K+i*BK+j[:,None])
        acc = tl.dot(a,b,acc,out_dtype=tl.int32)
    sx = tl.load(SA+m,m<T,0.)
    sw = tl.load(SB+n)
    z = (acc.to(tl.float32)*sx[:,None])*sw[None,:]
    tl.store(C+m[:,None]*N+n[None,:],z.to(tl.bfloat16),m[:,None]<T)


def run(a,b,sa,sb):
    t,k = a.shape
    n = b.shape[1]
    bm,bn,bk,waves,stages = 32,128,64,4,2
    z = torch.empty((t,n),device=a.device,dtype=torch.bfloat16)
    linear[(triton.cdiv(t,bm)*(n//bn),)](a,b,sa,sb,z,t,n,k,bm,bn,bk,
                                         num_warps=waves,num_stages=stages)
    return z


from functools import lru_cache
@lru_cache(None)
def install():
    from sglang.srt.layers.quantization.compressed_tensors import quant_ops as ops
    original = ops.triton_scaled_mm

    def mm(a,b,scale_a,scale_b,out_dtype,bias=None,best_config=None):
        def parent():
            return original(a,b,scale_a,scale_b,out_dtype,bias,best_config)
        t,k = a.shape
        n = b.shape[1]
        if (not state.on(32) or not state.active() or (k,n)!=(5120,1792) or not 1 <= t <= 16 or bias is not None
                or a.dtype!=torch.int8 or b.dtype!=torch.int8 or out_dtype!=torch.bfloat16
                or b.stride()!=(1,k) or not a.is_contiguous() or not scale_a.is_contiguous()
                or not scale_b.is_contiguous() or scale_a.numel()!=t or scale_b.numel()!=n):
            return parent()
        answer = run(a,b,scale_a,scale_b)
        if state.check('tiny',t) and not torch.equal(answer,parent()):
            raise ValueError(("CP8 input projection", t,k,n))
        return answer
    ops.triton_scaled_mm = mm
