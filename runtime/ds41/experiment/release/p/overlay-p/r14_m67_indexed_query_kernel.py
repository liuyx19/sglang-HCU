import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def rotate_quantize(input, freqs, position, output, n:tl.constexpr, tile:tl.constexpr,
                    mode:tl.constexpr, floor:tl.constexpr, zero:tl.constexpr, divide:tl.constexpr):
    head = tl.program_id(0)*tile+tl.arange(0,tile)
    token = tl.load(position+head//32,head<n,other=0)
    col = tl.arange(0,128)
    x = input+head[:,None]*128
    value = tl.load(x+col[None,:],head[:,None]<n,other=0).to(tl.float32)
    is_rotated = col>=64
    in_tail = (head[:,None]<n) & is_rotated[None,:]
    pair = col & ~1
    real = tl.load(x+pair[None,:],in_tail,other=0).to(tl.float32)
    imag = tl.load(x+pair[None,:]+1,in_tail,other=0).to(tl.float32)
    coeffs = freqs+token[:,None]*64+(pair[None,:]-64)
    cos = tl.load(coeffs,in_tail,other=1)
    sin = tl.load(coeffs+1,in_tail,other=0)
    if mode==0:
        real_out = real*cos-imag*sin
        imag_out = real*sin+imag*cos
    elif mode==1:
        real_out = tl.fma(real,cos,-imag*sin)
        imag_out = tl.fma(real,sin,imag*cos)
    elif mode==2:
        real_out = tl.fma(-imag,sin,real*cos)
        imag_out = tl.fma(imag,cos,real*sin)
    else:
        real_out = real*cos-imag*sin
        imag_out = tl.fma(imag,cos,real*sin)
    rotation = tl.where((col%2)[None,:]==0,real_out,imag_out).to(tl.bfloat16).to(tl.float32)
    value = tl.where(is_rotated[None,:],rotation,value)
    x_groups = tl.reshape(value,(tile,4,32))
    maxima = tl.maximum(tl.max(tl.abs(x_groups),2),floor)
    maxima = tl.div_rn(maxima,6.) if divide else maxima*(1./6.)
    bits = maxima.to(tl.int32,bitcast=True)
    exponent = ((bits>>23)&255)+((bits&0x7fffff)!=0).to(tl.int32)
    scale = (exponent<<23).to(tl.float32,bitcast=True)
    normalized = tl.minimum(tl.maximum(x_groups/scale[:,:,None],-6.),6.)
    magnitude = tl.abs(normalized)
    step = tl.where(magnitude<2.,.5,tl.where(magnitude<4.,1.,2.))
    sign = tl.where(normalized>0,1.,tl.where(normalized<0,-1.,0.))
    target = libdevice.rint(magnitude/step)*step*sign*scale[:,:,None]
    if zero==1:
        target = tl.where(target==0.,0.,target)
    elif zero==2:
        signed_zero = (x_groups.to(tl.int32,bitcast=True)&(-2147483648)).to(tl.float32,bitcast=True)
        target = tl.where(target==0.,signed_zero,target)
    output_ptr = output+head[:,None]*128+col[None,:]
    tl.store(output_ptr,tl.reshape(target,(tile,128)),head[:,None]<n)


def implementation(mode,tile,waves,zero=0,divide=False):
    def run(values, table, positions):
        from sglang.kernels.ops.attention.dsv4.torch_quant import FP4_AMAX_FLOOR

        assert values.shape[1:]==(32,128) and values.is_contiguous()
        assert table.is_contiguous() and positions.is_contiguous()
        result = torch.empty_like(values)
        count = values.shape[0]*32
        rotate_quantize[(triton.cdiv(count,tile),)](
            values,torch.view_as_real(table),positions,result,count,tile,mode,FP4_AMAX_FLOOR,zero,divide,
            num_warps=waves,enable_fp_fusion=False,
        )
        return result
    return run

