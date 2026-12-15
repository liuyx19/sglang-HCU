"""CP8 grouped output projection and WoB input quantization."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

import cp8_attention as state


def enabled(t):
    return state.active() and state.on(2) and (1<=t<=16 or t>=512)


@triton.jit
def grouped_mm(Q, W, C, XS, WS, T, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    g = tl.program_id(1)
    pid = tl.program_id(0)
    m = pid // (1024 // BN) * BM + tl.arange(0, BM)
    n = pid % (1024 // BN) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.int32)
    for i in range(4096 // BK):
        a = tl.load(Q + ((m[:, None] % T) * 8 + g) * 4096 + i * BK + k[None, :])
        b = tl.load(W + (g * 1024 + n[None, :]) * 4096 + i * BK + k[:, None])
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    ptr = C + (m[:, None] * 8 + g) * 1024 + n[None, :]
    sx = tl.load(XS + m * 8 + g, m < T, 0.)
    sw = tl.load(WS + g * 1024 + n)
    z = (acc.to(tl.float32) * sx[:, None]) * sw[None, :]
    tl.store(ptr, z.to(tl.bfloat16), m[:, None] < T)


@triton.jit
def requant_bf16(X, Q, S):
    row = tl.program_id(0)
    off = row * 8192 + tl.arange(0, 8192)
    v = tl.load(X + off).to(tl.float32)
    a = tl.maximum(tl.max(tl.abs(v)), 1e-10)
    tl.store(Q + off, libdevice.nearbyint(v * (127 / a)).to(tl.int8))
    tl.store(S + row, a / 127)


def project(x, w, s, quantize, replay):
    t = len(x)
    q,xs = quantize(x)
    raw = torch.empty((t,8192),device=x.device,dtype=torch.bfloat16)
    grouped_mm[(triton.cdiv(t,64)*4,8)](
        q,w,raw,xs,s,t,64,256,64,num_warps=4,num_stages=2)
    y = torch.empty_like(raw,dtype=torch.int8)
    scales = torch.empty((t,1),device=x.device,dtype=torch.float32)
    requant_bf16[(t,)](raw,y,scales,num_warps=8,num_stages=1,enable_fp_fusion=False)
    return replay.FusedProjectionInput(y,scales,x.dtype)


def output(x, weight, angular, bucket, padded, replay):
    from r14_attention_m80_native import pack
    from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
    from sglang.kernels.ops.gemm import dsv41_int8 as native
    from lightop.quant import per_token_quant_int8
    t = len(x)
    prepared = state.take(x,angular)
    pos, table = angular
    w, s = weight.weight, weight.weight_scale
    assert replay._ff1 and replay.enabled("FF1") and w.is_contiguous() and s.is_contiguous()
    assert w.shape == (8192,4096) and s.shape == (8192,1) and table.is_contiguous()

    def reference():
        if bucket:
            return padded()(x, w, s, 8, 1024, angular=angular, bucket=triton.cdiv(t,512)*512)[:t]
        a = x.clone().view(t,64,512)
        fused_rope_inplace(a[..., -64:], None, torch.view_as_complex(table), positions=pos, inverse=True)
        a = a.view(t,8,4096)
        if t < 1024:
            z = native._project_unpacked(a, w, s, 8, 1024)
            return replay.FusedProjectionInput(*per_token_quant_int8(z.flatten(1)), x.dtype)
        return project(a,w,s,native.quantize,replay)

    def run(bm,bn,bk,waves,stages):
        if prepared is None:
            q = torch.empty((t,8,4096), device=x.device, dtype=torch.int8)
            xs = torch.empty((t,8,1), device=x.device, dtype=torch.float32)
            pack(x,q,xs,angular,4096,t)
        else:
            q,xs = prepared
        z = torch.empty((t,8192), device=x.device, dtype=x.dtype)
        grouped_mm[(triton.cdiv(t,bm)*(1024//bn),8)](
            q,w,z,xs,s,t,bm,bn,bk,num_warps=waves,num_stages=stages)
        if t < 1024:
            return replay.FusedProjectionInput(*per_token_quant_int8(z), x.dtype)
        y = torch.empty_like(z,dtype=torch.int8)
        scale = torch.empty((t,1), device=x.device, dtype=torch.float32)
        requant_bf16[(t,)](z,y,scale,num_warps=8,num_stages=1,enable_fp_fusion=False)
        return replay.FusedProjectionInput(y,scale,x.dtype)

    if t <= 16:
        result = run(16,128,128,4,2)
    elif t < 1024:
        result = run(64,128,128,4,2)
    elif t < 2048:
        result = run(128,256,64,8,2)
    else:
        result = run(128,128,128,8,2)
    if state.check('woa',t):
        ref = reference()
        if not torch.equal(ref.quantized,result.quantized) or not torch.equal(ref.scales,result.scales):
            raise ValueError(("CP8 WoB input",t,bucket))
    return result
