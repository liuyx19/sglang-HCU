"""Per-forward CP8 dispatch and single-consumer output handoff."""
from contextvars import ContextVar
from contextlib import contextmanager
from xp_mode import policy
from types import SimpleNamespace
from functools import lru_cache
import ctypes as ct
from pathlib import Path
import torch
_SCOPE=ContextVar("cp8_attention_scope", default=None)
_ONCE=set()
def on(bit):
    return bool(policy(6)&bit)

@contextmanager
def live(batch):
    s=SimpleNamespace(angular=None,prepared=None,ptr=None,stream=None,active=False)
    if policy(6) and batch.forward_mode.is_context_parallel_extend():
        from sglang.srt.runtime_context import get_parallel
        s.active=get_parallel().attn_cp_size==8 and not torch.cuda.is_current_stream_capturing()
    token=_SCOPE.set(s)
    try:
        yield
        if s.prepared is not None:raise RuntimeError("Packed output has no WoA consumer")
    finally:
        _SCOPE.reset(token)

def active():
    s=_SCOPE.get()
    return s is not None and s.active

def check(name,t):
    if not policy(7):return False
    key=name, (t+511)//512 if t>32 else 0
    if key in _ONCE:return False
    _ONCE.add(key)
    print('X449F_AUDIT',name,t,flush=True)
    return True

def __getattr__(name):
    if name=='audit':return bool(policy(7))
    if name=='enabled':return active()
    raise AttributeError(name)

def arm(layer,batch,x,pos,inv,sp):
    if not on(4) or not on(2) or not active():return
    import r14_attention_m80_live as m
    import scnet_module_replay_entry as replay
    import cp8_fusion
    if not layer.wo_a_int8 or layer.wo_a_fp8 or inv is not None or sp:return
    if layer.use_fused_wo_a or not cp8_fusion.enabled(len(x)):return
    _,enabled,audit=m.request(batch)
    w=layer.wo_a
    if (not enabled or audit or not m.eligible(batch,x) or x.shape[1:]!=(64,512) or
        not replay.enabled('FF1') or w.weight.shape!=(8192,4096) or w.weight_scale.shape!=(8192,1)
        or w.weight.dtype!=torch.int8 or not w.weight.is_contiguous() or not w.weight_scale.is_contiguous()
        or pos.shape!=(len(x),) or not pos.is_contiguous() or pos.dtype!=torch.int64
        or not layer.freqs_cis.is_contiguous() or layer.freqs_cis.dtype!=torch.complex64
        or layer.freqs_cis.shape[1:]!=(32,) or layer.freqs_cis.device!=x.device or pos.device!=x.device):
        return
    scope=_SCOPE.get()
    scope.angular=(pos,torch.view_as_real(layer.freqs_cis))
    scope.ptr=x.data_ptr()
    scope.stream=torch.cuda.current_stream(x.device).cuda_stream

def invoke(original,spec,values):
    s=_SCOPE.get()
    q=values['q']
    if (s is not None and s.angular is not None and s.prepared is None and
        s.ptr==q.data_ptr() and s.stream==torch.cuda.current_stream(q.device).cuda_stream
        and s.angular[0].numel()==len(q) and values['indices'].shape[-1] in (128,640)):
        return flash_to_woa(original,spec,values)
    return original(spec,values)

def bind(mod,name,plan):
    if name=='FLASHMLA-R20':
        original=mod.invoke
        mod.invoke=lambda spec,values:invoke(original,spec,values)
    elif name=='DG-THREE':
        from cp8_score import wrap
        origin=mod.wrap_score
        mod.wrap_score=lambda parent:wrap(origin(parent),mod,plan.get('three'))

def take(x, angular):
    s=_SCOPE.get()
    if s is None or s.prepared is None:return
    ptr,ints,scales=s.prepared
    s.prepared=None
    if (x.data_ptr()!=ptr or any(a.data_ptr()!=b.data_ptr() for a,b in zip(s.angular,angular))
            or s.stream!=torch.cuda.current_stream(x.device).cuda_stream):
        raise RuntimeError("Unexpected WoA consumer or rotary inputs")
    return ints,scales

def vector_topk(native,scores,lengths,offsets,out):
    from r14_attention_m19_live import launcher
    rows,width = scores.shape
    if (not on(16) or rows<1 or width%4 or width<65536
            or width>1048576 or rows*width>=2**31):return False
    samples=4096 if width<=128*1024 else 8192
    audit=check('topk-'+str(samples),rows)
    if (not samples or scores.dtype!=torch.float32 or not scores.is_contiguous()
            or not scores.is_cuda or scores.data_ptr()%16 or out.shape!=(rows,512)
            or lengths.shape!=offsets.shape or lengths.shape!=(rows,)
            or not all(t.is_contiguous() and t.dtype==torch.int32 and t.device==scores.device
                       for t in (out,lengths,offsets)) or torch.cuda.is_current_stream_capturing()):
        return False
    fn = launcher(1024,samples)
    rc = fn(scores.data_ptr(),lengths.data_ptr(),offsets.data_ptr(),out.data_ptr(),None,
            rows,width,torch.cuda.current_stream(scores.device).cuda_stream)
    if rc:
        raise RuntimeError(('M19 TopK',rc))
    if audit:
        ref = torch.empty_like(out)
        native(scores,lengths,out_offsets=offsets,out_indices=ref)
        mismatch = int((out.sort(1).values!=ref.sort(1).values).sum())
        if mismatch:
            raise ValueError(('M19 TopK set',rows,width,mismatch))
    return True


def flash_to_woa(fn, spec, values):
    s=_SCOPE.get()
    angular_input=s.angular
    audit=check("pack-"+str(values["indices"].shape[-1]),len(values["q"]))
    from r14_attention_m80_native import pack
    assert s.prepared is None
    csa = values['indices'].size(-1)==640
    order = torch.full_like(values['indices'],-1) if csa and audit else None
    ints, scales, mx, lse = packed(values,angular_input,order,csa)
    # Only the view and dtype of the returned tensor reach the WoA hook.
    # Use an identity-checked handle and avoid allocating BF16 storage.
    handle = values["q"]
    if audit:
        if csa:
            handle, maximum, normalizer = replay_csa(values,order)
        else:
            handle, maximum, normalizer = fn(spec,values)
        q, xs = torch.empty_like(ints), torch.empty_like(scales)
        pack(handle,q,xs,angular_input,4096,len(handle))
        diff = [sum(int((x!=y).sum(dtype=torch.int32)) for x,y in zip(a.split(64),b.split(64))) for a,b in
                ((q,ints),(xs,scales),(maximum,mx),(normalizer,lse))]
        if any(diff):
            raise ValueError(("FlashMLA to WoA mismatch",diff))
    s.prepared = (handle.data_ptr(),ints,scales)
    return handle,mx,lse


@lru_cache(None)
def library(kind='pack'):
    dll = ct.CDLL(str(Path(__file__).resolve().with_name(f"libcp8_{kind}.so")))
    symbol,n = {'pack':('cp8_flash_pack',11),'csa':('cp8_csa_pack',12),
                'replay':('flashmla_hcu_sparse_prefill',8)}[kind]
    call = getattr(dll,symbol)
    call.argtypes = [ct.c_void_p]*n + [ct.c_int]*3 + [ct.c_float,ct.c_size_t]
    call.restype = ct.c_int
    return call


def replay_csa(values,order):
    q,kv,ids = values['q'],values['kv'],values['indices']
    valid = (ids>=0) & (ids<len(kv))
    if values.get('topk_length') is not None:
        valid &= torch.arange(640,device=q.device) < values['topk_length'].view(-1,1,1)
    lens = valid.sum((1,2),dtype=torch.int32)
    if not torch.equal(order.sort(-1).values, torch.where(valid,ids,-1).sort(-1).values):
        raise ValueError('CSA index multiset changed')
    if not torch.equal(order>=0,torch.arange(640,device=q.device)<lens.view(-1,1,1)):
        raise ValueError('invalid CSA index prefix')
    out = torch.empty_like(q)
    mx = torch.empty(q.shape[:2],device=q.device,dtype=torch.float32)
    lse = torch.empty_like(mx)
    ts = [q,kv,order,values.get('attn_sink'),lens,out,mx,lse]
    rc = library('replay')(*[t.data_ptr() if t is not None else None for t in ts],
                           len(q),len(kv),640,values['sm_scale'],torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(('cp8_replay',rc))
    return out,mx,lse


def packed(values, angular, order=None, csa=False):
    q,kv,ids = values['q'],values['kv'],values['indices']
    pos,table = angular
    assert pos.dtype == torch.int64 and pos.shape == (len(q),) and pos.is_contiguous()
    assert table.is_contiguous() and table.shape[1:] == (32,2) and table.dtype==torch.float32
    out = torch.empty((len(q),8,4096),device=q.device,dtype=torch.int8)
    scales = torch.empty((len(q),8,1),device=q.device,dtype=torch.float32)
    mx = torch.empty((len(q),64),device=q.device,dtype=torch.float32)
    lse = torch.empty_like(mx)
    ts = [pos,table,scales,q,kv,ids,values.get('attn_sink'),values.get('topk_length'),out,mx,lse]
    if csa:
        ts.insert(0,order)
    rc = library('csa' if csa else 'pack')(*[t.data_ptr() if t is not None else None for t in ts],len(q),len(kv),
                   ids.shape[-1],values['sm_scale'],torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(('cp8_flash_pack',rc))
    return out,scales,mx,lse
