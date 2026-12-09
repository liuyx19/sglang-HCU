"""Produce the final striped routes and quantized EP operands in one upstream dispatch."""
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _produce_ep(x, ids, weights, choices, out_x, out_scale, out_ids, out_weights,
                H:tl.constexpr, TOPK:tl.constexpr, BLOCK:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,BLOCK)
    values=tl.load(x+row*H+col,col<H,other=0).to(tl.float32)
    high=tl.maximum(tl.max(tl.abs(values)),1.e-10)
    scale=high/127.
    quant=libdevice.nearbyint(values*(127./high)).to(tl.int8)
    tl.store(out_x+row*H+col,quant,col<H)
    tl.store(out_scale+row,scale)
    slot=tl.arange(0,8)
    expert=tl.load(ids+row*TOPK+slot,slot<TOPK,other=-1)
    weight=tl.load(weights+row*TOPK+slot,slot<TOPK,other=0)
    bucket=((row*0x45d9f3b)>>7)&15
    physical=tl.load(choices+bucket*384+tl.maximum(expert,0),(slot<TOPK)&(expert>=0),other=-1)
    tl.store(out_ids+row*TOPK+slot,physical,slot<TOPK)
    tl.store(out_weights+row*TOPK+slot,weight,slot<TOPK)


def produce_ep(x, ids, weights, choices, buffer):
    assert x.shape[1]==5120 and ids.shape==(len(x),6) and weights.shape==ids.shape and choices.shape==(16,384)
    assert all(v.is_contiguous() and v.device==x.device for v in (x,ids,weights,choices))
    _produce_ep[(len(x),)](x,ids,weights,choices,buffer.x,buffer.x_sf,buffer.topk_idx,buffer.topk_weights,
                          5120,6,8192,num_warps=8,num_stages=1)

"""SGLang prefill integration of the independently built EP8 expert kernel."""
from contextlib import contextmanager
from collections import deque
import ctypes as ct
import hashlib
import json
import os
import weakref
from pathlib import Path

CANDIDATE='FULL-MEGAMOE'
STATE={}
LAST=None
VISITS=[]
SWITCHES=0
PENDING={}
SCORE_ORIGINAL=None
SCORE_WRAPPER=None
SCORE_BORROWED=None
SCORE_PENDING=False
SCORE_COUNTS={}
FORWARD_ORIGINAL=None
FORWARD_WRAPPER=None
FALLBACK_EVENTS=deque(maxlen=256)
WORKSPACE_EVENTS=deque(maxlen=256)


def install_forward_guard():
    """Native fallbacks must never see the in-place shared packed layout."""
    global FORWARD_ORIGINAL,FORWARD_WRAPPER
    if FORWARD_ORIGINAL is not None:return
    import subchain_runtime as runtime
    prior=runtime.forward
    def forward(parent,module,moe,x,batch,ids):
        mode=int(runtime.CONTROL[0])
        if mode==2:
            raise RuntimeError('Direct-parent benchmark mode2 is unsupported while the full-fusion guard is installed; use registered mode3 units')
        plan=runtime.spec() if mode==3 else {}
        eligible=mode==3 and runtime.eligible(moe,x,batch)
        # Match the original forward's effective case merge exactly. A
        # missing case goes directly native before any plugin is entered.
        if eligible and 'cases' in plan:
            case=plan['cases'].get(f'{int(moe.layer_id)}:{x.shape[0]}')
            plan={} if case is None else dict(plan,**case)
        spec=plan.get('fused_expert',{})
        active=(plan.get('candidate')==CANDIDATE and spec.get('arm') in ('B','prepare_packed','drain_packed','native_view_check')
                and eligible and runtime.selected(runtime.current(moe,x,batch),plan))
        layer=int(moe.layer_id)
        record=STATE.get('weights',{}).get(layer)
        if record is not None and record['packed'] and not active:
            import torch
            force_native=spec.get('arm') in ('shadow','native_weights_check','prepare_native','drain','teardown')
            FALLBACK_EVENTS.append(dict(layer=layer,rows=int(x.shape[0]),mode=mode,candidate=plan.get('candidate'),arm=spec.get('arm'),
                rids=list(getattr(batch,'rids',[]) or []),original_lengths=list(getattr(batch,'orig_seq_lens_cpu',[]) or []),force_native=force_native,
                owner_device=STATE.get('owner_device'),owner_stream=STATE.get('owner_stream'),current_device=int(torch.cuda.current_device()),current_stream=int(torch.cuda.current_stream().cuda_stream)))
            if force_native:
                switch_one(STATE,layer,False)
                with native_workspace_view(STATE):return prior(parent,module,moe,x,batch,ids)
            known=(mode in (0,1) or not eligible or plan.get('candidate') in (None,CANDIDATE,'DG-THREE','MOE-P14-PRODUCTION','MOE-FULLSLOT'))
            with native_weights_view(STATE,layer,moe,module,known_order=known):
                return prior(parent,module,moe,x,batch,ids)
        if STATE and not active:
            with native_workspace_view(STATE):return prior(parent,module,moe,x,batch,ids)
        return prior(parent,module,moe,x,batch,ids)
    runtime.forward=forward;FORWARD_ORIGINAL=prior;FORWARD_WRAPPER=forward

@contextmanager
def _native_weights_view(state,layer,moe,module,*,known_order=True):
    """Supply exact native shared weights without changing their packed owner."""
    import torch
    record=state.get('weights',{}).get(layer)
    if record is None or not record['packed']:
        yield 'native_layout';return
    capture=module.get('get_is_capture_mode')
    flydsl=module.get('_use_amd_flydsl_mega_moe')
    same_owner_stream=(state.get('owner_device')==int(torch.cuda.current_device())
                       and state.get('owner_stream')==int(torch.cuda.current_stream().cuda_stream))
    safe=(same_owner_stream and callable(flydsl) and not flydsl() and known_order and module.get('_is_hcu') is True and callable(capture) and not capture()
          and not torch.cuda.is_current_stream_capturing()
          and os.getenv('SGLANG_HCU_W4A8_SHARED_OVERLAP','0')!='1')
    shared=getattr(moe,'shared_experts',None)
    safe=safe and shared is not None and shared.gate_up_proj.weight is record['weights'][0] and shared.down_proj.weight is record['weights'][1]
    if not safe:
        switch_one(state,layer,False);yield 'native_layout';return
    settle_borrow()
    saved=[w.data for w in record['weights']];views=[]
    # Leased staging tensors are unused by the in-place fused path. Native
    # shared work consumes them before the native routed workspace overwrites
    # them. No aliased owner byte is changed, and no new GPU storage is added.
    for i,(w,temp) in enumerate(zip(record['weights'],state['packed'])):
        native=temp.as_strided(w.shape,w.stride())
        target=shared_layout(native,i==0)
        target.copy_(raw_weight(w).view(target.shape))
        views.append(native)
    try:
        for w,v in zip(record['weights'],views):w.data=v
        yield 'temporary_native_views'
    finally:
        for w,data in zip(record['weights'],saved):w.data=data



@contextmanager
def native_workspace_view(state):
    """Observe existing hot native full-capacity ownership; never shrink key."""
    from megamoe import w4a8
    parent=w4a8.w4a8_mega_moe
    def run(y,l1,l2,p,*args,**kwargs):
        if p is not state.get('buf'):return parent(y,l1,l2,p,*args,**kwargs)
        base=state['workspace'];assert p._w4a8_workspace is base
        import subchain_runtime as runtime
        spec=runtime.spec().get('fused_expert',{})
        source=w4a8.__subchain_source
        assert 'required_rows = rows' in source and 'max(49, local_experts)' in source and 'rows = required_rows' in source
        source_sha=hashlib.sha256(source.encode()).hexdigest()
        if spec.get('audit_dir') and not state.get('native_hot_source_saved'):
            folder=Path(spec['audit_dir']);folder.mkdir(parents=True,exist_ok=True)
            (folder/f'native-hot-source-rank{state["rank"]}.py').write_text(source)
            state['native_hot_source_saved']=True
        # Untimed probes observe the executed hot function's return locals,
        # rather than infer its key from the unmodified on-disk source.
        probe=spec.get('workspace_probe',False) or spec.get('arm')=='native_view_check'
        snapshots=[]
        if probe:
            import sys
            assert sys.getprofile() is None,'Workspace probe must not replace another profiler'
            def capture(frame,event,arg):
                if event=='return' and frame.f_code.co_name=='w4a8_mega_moe' and frame.f_locals.get('p') is p:
                    f=frame.f_locals
                    snapshots.append(dict(required_rows=int(f['required_rows']),rows=int(f['rows']),key=list(f['key']),
                        cached_key=list(f['cached'][0]),x_shape=list(f['x'].shape),down_shape=list(f['down'].shape),
                        filename=frame.f_code.co_filename,codeobject_sha256=hashlib.sha256(__import__('marshal').dumps(frame.f_code)).hexdigest(),tokens=int(f['tokens'])))
            sys.setprofile(capture)
        allocations=getattr(p,'_w4a8_workspace_allocations',None)
        try:result=parent(y,l1,l2,p,*args,**kwargs)
        finally:
            if probe:sys.setprofile(None)
        assert p._w4a8_workspace is base and p._w4a8_workspace[-1].data_ptr()==state['arena'].data_ptr()
        allocations_after=getattr(p,'_w4a8_workspace_allocations',None)
        assert allocations_after==allocations
        if probe:assert len(snapshots)==1,'Need this invocation actual owner native frame'
        state['last_native_workspace']=dict(buffer_id=id(p),buffer_ptr=p.buffer.data_ptr(),num_experts=p.num_experts,
            tokens=int(y.shape[0]),rows=int(base[0][0]),key=list(base[0]),l1_shape=list(l1[0].shape),l2_shape=list(l2[0].shape),
            arena_ptr=base[-1].data_ptr(),owner_arena_ptr=state['arena'].data_ptr(),sliced_arena_ptr=base[-1].data_ptr(),
            owner_identity_same=True,retained_native_workspace=True,allocation_counter_present=allocations is not None,allocation_counter_before=allocations,allocation_counter_after=allocations_after,extra_workspace_allocations=(allocations_after-allocations) if allocations is not None else None,native_hot_source_sha256=source_sha,
            executed_native_frame=snapshots[0] if probe else None)
        state['native_workspace_count']=state.get('native_workspace_count',0)+1
        WORKSPACE_EVENTS.append(dict(state['last_native_workspace'],call=state['native_workspace_count']))
        return result
    w4a8.w4a8_mega_moe=run
    try:yield
    finally:w4a8.w4a8_mega_moe=parent

@contextmanager
def native_weights_view(state,layer,moe,module,*,known_order=True):
    with native_workspace_view(state):
        with _native_weights_view(state,layer,moe,module,known_order=known_order) as strategy:yield strategy


def remove_forward_guard():
    global FORWARD_ORIGINAL,FORWARD_WRAPPER
    if FORWARD_ORIGINAL is None:return
    import subchain_runtime as runtime
    assert runtime.forward is FORWARD_WRAPPER
    runtime.forward=FORWARD_ORIGINAL;FORWARD_ORIGINAL=FORWARD_WRAPPER=None

def development_ack(spec,rank,moe,batch):
    directory=spec.get('development_ack')
    if not directory or int(moe.layer_id)!=20 or int(batch.seq_lens_cpu[0])!=int(batch.orig_seq_lens_cpu[0]):return
    folder=Path(directory);folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'rank{rank}.json'
    record=dict(rank=rank,pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],
        library_sha256=STATE['sha'],plugin_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        context=int(batch.seq_lens_cpu[0]),layer=int(moe.layer_id),sample=spec['sample'],
        ordinary_task_calls=int(STATE['module_count']())-STATE['module_counter_base'],
        cooperative_calls=int(STATE['lib'].cooperative_module_launch_count()),
        device_errors=int(STATE['errors'].count_nonzero()),raw_entries30=STATE.get('raw_entries30',0),
        layers=sorted(STATE['weights']),all_packed=all(v['packed'] for v in STATE['weights'].values()),
        native_fallback_guard_installed=FORWARD_WRAPPER is not None,visits_recorded=len(VISITS))
    tmp=path.with_suffix('.next');tmp.write_text(json.dumps(record));tmp.replace(path)


def settle_borrow():
    global SCORE_PENDING
    if SCORE_PENDING:
        import torch
        torch.cuda.synchronize()
        SCORE_PENDING=False


def install_score_retry():
    global SCORE_ORIGINAL,SCORE_WRAPPER
    if SCORE_ORIGINAL is not None:return
    import torch
    import r14_attention_live_entry as attention
    original=attention.create_score_scope
    def create(q,width,step,lengths,blocks):
        global SCORE_BORROWED,SCORE_PENDING
        try:
            return original(q,width,step,lengths,blocks)
        except torch.OutOfMemoryError:
            if not STATE or q.device!=STATE['arena'].device or torch.cuda.is_current_stream_capturing():raise
            rows=min(int(step),q.shape[0])
            arena=STATE['arena'].view(torch.float32).view(-1)
            if not (0<rows*width<=arena.numel()):raise
            if SCORE_BORROWED is not None and SCORE_BORROWED() is not None:raise
        # The checked score allocators create one contiguous FP32 tensor of
        # this shape. All expert work is finished before leasing that arena.
        torch.cuda.synchronize(q.device)
        view=arena[:rows*width].view(rows,width)
        SCORE_BORROWED=weakref.ref(view)
        SCORE_PENDING=True
        import subchain_runtime as runtime
        sample=runtime.spec()['fused_expert']['sample']
        SCORE_COUNTS[sample]=SCORE_COUNTS.get(sample,0)+1
        return view
    attention.create_score_scope=create
    SCORE_ORIGINAL,SCORE_WRAPPER=original,create


def remove_score_retry():
    global SCORE_ORIGINAL,SCORE_WRAPPER,SCORE_BORROWED
    if SCORE_ORIGINAL is None:return
    import r14_attention_live_entry as attention
    assert attention.create_score_scope is SCORE_WRAPPER
    attention.create_score_scope=SCORE_ORIGINAL
    SCORE_ORIGINAL=SCORE_WRAPPER=SCORE_BORROWED=None


class Args(ct.Structure):
    _fields_=[(n,ct.c_void_p) for n in
              'peers signals counts offsets routes experts error x act w1 w2 r1 r2 scale act_scale s1 s2 rs1 rs2 gate out group'.split()]
    _fields_ += [(n,ct.c_uint64) for n in 'xo so io wo co'.split()]
    _fields_ += [(n,ct.c_int) for n in 'rank tokens capacity max_rows epoch'.split()]
    _fields_ += [(n,ct.c_void_p) for n in 'ticks inverse sw1 sw2 swscale1 swscale2 sg sd sq ss recv_stats shared_pack audit_shared_raw'.split()]


class RawInput30(ct.Structure):
    _fields_=[(n,ct.c_void_p) for n in 'x ids weights table'.split()]
    _fields_ += [(n,ct.c_int) for n in 'id_bytes table_bytes enabled reserved'.split()]


def raw_descriptor30(hidden,ids,weights,table):
    import torch
    if not (hidden.dtype==torch.bfloat16 and weights.dtype==torch.float32
            and ids.dtype in (torch.int32,torch.int64) and table.dtype in (torch.int32,torch.int64)
            and hidden.ndim==2 and hidden.shape[1]==5120 and ids.shape==(len(hidden),6)
            and weights.shape==ids.shape and table.shape==(16,384)
            and hidden.data_ptr()%16==0
            and all(v.is_contiguous() and v.device==hidden.device for v in (hidden,ids,weights,table))):
        return None
    return RawInput30(hidden.data_ptr(),ids.data_ptr(),weights.data_ptr(),table.data_ptr(),ids.element_size(),table.element_size(),1,0)


def shared_layout(w,gate):
    import torch
    k,n=w.shape
    assert w.dtype==torch.int8 and (k,n)==((5120,4608) if gate else (2304,5120))
    # Split existing axes without materializing a transpose. One device copy
    # produces the final lane/fragment layout, including Gate/Up pairing.
    if gate:
        src=w.T.view(2,n//128,2,2,16,k//32,4,8).permute(1,5,0,2,6,4,3,7)
    else:
        src=w.T.view(n//128,4,2,16,k//32,4,8).permute(0,4,1,5,3,2,6)
    return src


def pack_shared(w,gate,dest):
    src=shared_layout(w,gate)
    dest.view(src.shape).copy_(src)
    return dest


def raw_weight(w):
    assert w.is_contiguous() or w.T.is_contiguous()
    return w.detach().as_strided((w.numel(),),(1,))


def weight_hash(w):
    return hashlib.sha256(raw_weight(w).cpu().numpy()).hexdigest()


def switch_one(state,layer,packed):
    global SWITCHES
    import torch
    record=state['weights'][layer]
    if record['packed']==packed:return
    torch.cuda.synchronize()
    for i,(w,tmp) in enumerate(zip(record['weights'],state['packed'])):
        view=shared_layout(w,i==0)
        raw=raw_weight(w)
        assert view.data_ptr()==raw.data_ptr() and raw.numel()==tmp.numel()
        if packed:
            tmp.view(view.shape).copy_(view)
            raw.copy_(tmp)
        else:
            tmp.copy_(raw)
            view.copy_(tmp.view(view.shape))
    torch.cuda.synchronize()
    record['packed']=packed
    SWITCHES+=1


def switch_all(state,packed):
    for layer in state.get('weights',{}):switch_one(state,layer,packed)


def initialize(spec,p):
    import torch
    import torch.distributed as dist
    from megamoe import _C
    from sglang.srt.runtime_context import get_parallel
    rank=p.group.rank();dev=p.buffer.device
    path=Path(spec['file'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec['sha256']
    lib=ct.CDLL(str(path))
    assert lib.uses_cooperative_module()==0 and lib.uses_finite_task_progress()==1
    module_count=lib.ordinary_task_launch_count
    module_count.argtypes=[];module_count.restype=ct.c_uint64
    lib.launch_moe.argtypes=[ct.POINTER(Args),ct.c_int,ct.c_int,ct.c_void_p,ct.POINTER(ct.c_int)]
    lib.launch_moe_raw.argtypes=[ct.POINTER(Args),ct.POINTER(RawInput30),ct.c_int,ct.c_int,ct.c_void_p,ct.POINTER(ct.c_int)]
    lib.initialize_task_state.argtypes=[ct.c_void_p]
    task_state=torch.zeros(lib.task_state_words(),device=dev,dtype=torch.int32)
    lim=(ct.c_int*3)();assert lib.prepare_moe(3,ct.byref(lim))==0
    assert lib.pairs_w8_fragments_gate()==lib.pairs_w8_fragments_down()==1 and not hasattr(lib,'needs_paired_weights')
    stream=torch.cuda.current_stream(dev).cuda_stream
    lut=ct.create_string_buffer(131072)
    lib.initialize_exact_bf16_silu.argtypes=[ct.c_void_p,ct.c_void_p]
    assert lib.initialize_exact_bf16_silu(stream,ct.addressof(lut))==0
    assert hashlib.sha256(lut.raw).hexdigest()=='891019f11e175dd9c1cc2c2f3c19db9cf197ea03afe6f4417259d06b109e9b8d'
    sp,handle=_C.allocate_hip_ipc_signal_buffer(128)
    hip=ct.CDLL('libamdhip64.so');hip.hipMemset.argtypes=[ct.c_void_p,ct.c_int,ct.c_size_t]
    assert hip.hipMemset(sp,0,128)==0
    torch.cuda.synchronize(dev)
    handles=[None]*8
    dist.all_gather_object(handles,handle,group=get_parallel().moe_ep_group.cpu_group)
    sig=_C.open_hip_ipc_handles(handles,rank);sig[rank]=sp
    cap=p.num_max_tokens_per_rank
    new=lambda shape,dtype:torch.empty(shape,device=dev,dtype=dtype)
    i=torch.int32;b=torch.bfloat16;q=torch.int8;f=torch.float32
    cached=p._w4a8_workspace
    (rows,hidden,inter),routes,experts,x,scale,gate,_,_,down=cached
    assert (hidden,inter)==(5120,2304) and rows>=8*cap*6+49*63
    assert down.is_contiguous() and gate.data_ptr()==down.data_ptr() and down.dtype==b
    arena=down.view(torch.uint8).view(-1)
    gate=arena[:rows*2304*2].view(b)
    act=arena[rows*2304*2:rows*2304*3].view(q)
    cursor=rows*2304*3
    def lease(count,dtype):
        nonlocal cursor
        begin=(cursor+255)//256*256
        cursor=begin+count*torch.empty((),dtype=dtype,device='cpu').element_size()
        assert cursor<=arena.numel(),('workspace lease',cursor,arena.numel())
        return arena[begin:cursor].view(dtype)
    buffers=dict(peers=torch.tensor(p.handle.buffer_ptrs,device=dev,dtype=torch.int64),
        signals=torch.tensor(sig,device=dev,dtype=torch.int64),counts=new(512,i),offsets=new(50+2*cap,i),
        routes=routes,experts=experts,x=x,act=act,scale=scale,act_scale=lease(rows,f),
        gate=gate,inverse=lease(8*cap*6,i),sg=lease(cap*4608,b),sd=lease(cap*5120,b),
        sq=lease(cap*2304,q),ss=lease(cap,f),recv_stats=torch.zeros(49,device=dev,dtype=i),
        shared_pack=lease(cap*5120,q))
    shared_weights=(lease(5120*4608,q),lease(2304*5120,q))
    arg=Args()
    for k,v in buffers.items():setattr(arg,k,v.data_ptr())
    if hasattr(lib,'permits_unused_inverse'):arg.inverse=None
    for k,v in zip('xo so io wo co'.split(),(p.x,p.x_sf,p.topk_idx,p.topk_weights,p.combine)):
        setattr(arg,k,v.data_ptr()-p.buffer.data_ptr())
    arg.rank=rank;arg.capacity=cap;arg.max_rows=rows
    errors=torch.zeros(16384,device=dev,dtype=i)
    resident=spec.get('weight_mode')=='resident'
    slab=new((21,5120*4608+2304*5120),q) if resident else None
    # Bind non-owning C++ state only after every fallible preparation.
    assert lib.initialize_task_state(task_state.data_ptr())==0
    libraries={(str(path),spec['sha256']):dict(lib=lib,module_count=module_count,limits=list(lim))}
    return dict(lib=lib,arg=arg,buffers=buffers,packed=shared_weights,slab=slab,ready_layers={},weights={},
                inplace=spec.get('weight_mode')=='inplace',errors=errors,sig=sig,sp=sp,rank=rank,owner_device=int(torch.cuda.current_device()),owner_stream=int(stream),workspace=cached,
                pid=os.getpid(),sha=spec['sha256'],buf=p,arena=down,used=ct.c_int(),limits=list(lim),
                module_count=module_count,module_counter_base=int(module_count()),task_state=task_state,lazy_pack=bool(spec.get('allow_lazy_pack',False)),libraries=libraries,library_path=str(path),library_sample=spec['sample'])


def select_library(state,spec):
    """Switch only between explicitly primed, identical-buffer-ABI kernels."""
    path=Path(spec['file']);key=(str(path),spec['sha256'])
    if (state['library_path'],state['sha'])==key:
        state['library_sample']=spec['sample'];return
    assert state['library_sample']!=spec['sample'],'A sample cannot mix libraries'
    if key not in state['libraries']:
        assert spec.get('allow_library_load',False),'Kernel library must be primed before timing'
        import torch
        assert hashlib.sha256(path.read_bytes()).hexdigest()==key[1]
        lib=ct.CDLL(str(path));lib.initialize_task_state.argtypes=[ct.c_void_p]
        assert lib.uses_cooperative_module()==0 and lib.uses_finite_task_progress()==1
        assert lib.task_state_words()==state['task_state'].numel()
        assert lib.pairs_w8_fragments_gate()==lib.pairs_w8_fragments_down()==1 and not hasattr(lib,'needs_paired_weights')
        for flag in ('has_inline_raw_producer','emits_packed_activation','shared_weight_panel_8','emits_shared_product',
                     'pairs_shared_panels','shared_wave_product_layout','emits_shared_down_transposed_four'):
            assert getattr(lib,flag)()==getattr(state['lib'],flag)()==1,('Incompatible kernel layout',flag)
        # These markers are necessary, not a full ABI proof. Registered tests
        # additionally bind source/Args layout and execute untimed A→B→A.
        lib.launch_moe.argtypes=[ct.POINTER(Args),ct.c_int,ct.c_int,ct.c_void_p,ct.POINTER(ct.c_int)]
        lib.launch_moe_raw.argtypes=[ct.POINTER(Args),ct.POINTER(RawInput30),ct.c_int,ct.c_int,ct.c_void_p,ct.POINTER(ct.c_int)]
        count=lib.ordinary_task_launch_count;count.argtypes=[];count.restype=ct.c_uint64
        lim=(ct.c_int*3)();assert lib.prepare_moe(3,ct.byref(lim))==0
        lib.initialize_exact_bf16_silu.argtypes=[ct.c_void_p,ct.c_void_p]
        lut=ct.create_string_buffer(131072)
        assert lib.initialize_exact_bf16_silu(torch.cuda.current_stream().cuda_stream,ct.addressof(lut))==0
        assert hashlib.sha256(lut.raw).hexdigest()=='891019f11e175dd9c1cc2c2f3c19db9cf197ea03afe6f4417259d06b109e9b8d'
        assert lib.initialize_task_state(state['task_state'].data_ptr())==0
        state['libraries'][key]=dict(lib=lib,module_count=count,limits=list(lim))
    entry=state['libraries'][key]
    state.update(entry,sha=key[1],library_path=key[0],library_sample=spec['sample'],module_counter_base=int(entry['module_count']()))


def launch(state,moe,rep,y,l1,l2,p,groups,stats,shadow,raw_input30=None):
    import torch
    shared=moe.shared_experts
    g,d=shared.gate_up_proj,shared.down_proj
    if state['inplace']:
        layer=int(moe.layer_id)
        if layer not in state['weights']:
            assert shadow or state.get('lazy_pack',False)
            weights=(g.weight,d.weight)
            state['weights'][layer]=dict(weights=weights,hashes=[weight_hash(w) for w in weights],packed=False)
            state['ready_layers'][layer]=True
        if shadow or (state.get('lazy_pack',False) and not state['weights'][layer]['packed']):switch_one(state,layer,True)
        assert state['weights'][layer]['packed']
        packed_gate,packed_down=raw_weight(g.weight),raw_weight(d.weight)
    elif state['slab'] is None:
        packed_gate,packed_down=state['packed']
        pack_shared(g.weight,True,packed_gate)
        pack_shared(d.weight,False,packed_down)
    else:
        layer=int(moe.layer_id);identity=(g.weight.data_ptr(),d.weight.data_ptr())
        row=state['slab'][layer]
        packed_gate,packed_down=row.split((5120*4608,2304*5120))
        if layer not in state['ready_layers']:
            pack_shared(g.weight,True,packed_gate);pack_shared(d.weight,False,packed_down)
            state['ready_layers'][layer]=identity
        else:assert state['ready_layers'][layer]==identity
    assert state['buf'] is p and state['arena'].data_ptr()==p._w4a8_workspace[-1].data_ptr()
    assert groups.dtype==torch.int32 and groups.numel()==392 and y.is_contiguous()
    a=state['arg'];a.epoch+=1;a.tokens=len(y)
    a.error=state['errors'].data_ptr()+4*(a.epoch%state['errors'].numel())
    a.recv_stats=(stats if stats is not None else state['buffers']['recv_stats']).data_ptr()
    w,s=rep.projection.gate_replica;v,t=rep.projection.down_replica
    fields=dict(w1=l1[0],s1=l1[1],w2=l2[0],s2=l2[1],r1=w,rs1=s,r2=v,rs2=t,
                sw1=packed_gate,sw2=packed_down,
                swscale1=g.weight_scale,swscale2=d.weight_scale,out=y,group=groups)
    for k,val in fields.items():setattr(a,k,val.data_ptr())
    if raw_input30 is not None:
        status=state['lib'].launch_moe_raw(ct.byref(a),ct.byref(raw_input30),3,320,torch.cuda.current_stream(y.device).cuda_stream,ct.byref(state['used']))
        state['raw_entries30']=state.get('raw_entries30',0)+int(status==0)
    else:
        status=state['lib'].launch_moe(ct.byref(a),3,320,torch.cuda.current_stream(y.device).cuda_stream,ct.byref(state['used']))
    if status:raise RuntimeError(('MegaMoE finite-task ordinary launch',status))


def flush(spec,rank):
    global LAST,VISITS,SWITCHES
    if LAST==spec['sample']:return
    if LAST is not None:
        module_calls=int(STATE['module_count']())-STATE['module_counter_base'] if STATE else 0
        PENDING[LAST]=dict(rank=rank,pid=os.getpid(),visits=VISITS,score_retries=SCORE_COUNTS.pop(LAST,0),sha256=STATE.get('sha'),
                           resident_layers=len(STATE.get('ready_layers',{})),layout_switches=SWITCHES,
                           blocks=STATE['used'].value if STATE else None,raw_entries30=STATE.get('raw_entries30',0),fallback_events=list(FALLBACK_EVENTS),native_workspace_events=list(WORKSPACE_EVENTS),
                           cooperative_module_path=False,module_submission_calls=0,
                           ordinary_task_path=module_calls>0,ordinary_task_calls=module_calls,cooperative_calls=int(STATE['lib'].cooperative_module_launch_count()) if STATE else 0)
    if spec['arm'] in ('drain','drain_packed','teardown'):
        error=int(STATE['errors'].count_nonzero()) if STATE else 0
        for tag,record in PENDING.items():
            path=Path(spec['audit_dir'])/tag
            path.mkdir(parents=True,exist_ok=True)
            (path/f'rank{rank}.json').write_text(json.dumps(dict(record,error=error)))
        PENDING.clear()
        import gc,torch
        gc.collect();torch.cuda.empty_cache()
    SWITCHES=0
    if STATE.get('inplace') and spec['arm'] in ('prepare_packed','prepare_native','drain','teardown'):
        switch_all(STATE,spec['arm']=='prepare_packed')
        if spec['arm']=='teardown':
            verified={}
            for layer,r in STATE['weights'].items():
                actual=[weight_hash(w) for w in r['weights']]
                assert actual==r['hashes'],('shared weight round trip',layer)
                verified[layer]=actual
            out=Path(spec['audit_dir'])/'restored-weights'
            out.mkdir(parents=True,exist_ok=True)
            (out/f'rank{rank}.json').write_text(json.dumps(verified))
    FALLBACK_EVENTS.clear();WORKSPACE_EVENTS.clear()
    LAST=spec['sample'];VISITS=[]
    if STATE:STATE['raw_entries30']=0
    if STATE:STATE['module_counter_base']=int(STATE['module_count']())


def release():
    if not STATE:return
    import torch
    import torch.distributed as dist
    from megamoe import _C
    from sglang.srt.runtime_context import get_parallel
    torch.cuda.synchronize()
    dist.barrier(group=get_parallel().moe_ep_group.cpu_group)
    _C.close_hip_ipc_handles([v for i,v in enumerate(STATE['sig']) if i!=STATE['rank']])
    dist.barrier(group=get_parallel().moe_ep_group.cpu_group)
    _C.free_hip_ipc_signal_buffer(STATE['sp'])
    for entry in STATE['libraries'].values():assert entry['lib'].release_task_state()==0
    STATE.clear()


def current_ep49_protocol30(module,moe,x,owner,plan):
    """Recognize the installed ABI, without classifying the request length."""
    import inspect,torch
    leaf=module.get('_run_standalone_hcu_w4a8_mega_moe')
    if not inspect.isfunction(leaf) or leaf.__code__.co_filename!=str(owner.__file__):return None
    closure=inspect.getclosurevars(leaf).nonlocals
    replica=closure.get('replica');table=closure.get('table')
    if replica is None or not torch.is_tensor(table):return None
    if not (table.shape==(16,384) and table.dtype in (torch.int32,torch.int64)
            and table.device==x.device and table.is_contiguous()
            and getattr(replica,'experts',None) is moe.experts):return None
    # The recognized immutable parent wrapper already verifies actual physical
    # placement and expanded[table] equivalence before it installs this closure.
    topology=owner.policies(plan)['topology'].get(str(int(moe.layer_id)))
    if topology is None or len(topology)!=8:return None
    _,expected=owner.resident(moe,tuple(topology))
    if replica is not expected:return None
    groups=getattr(replica,'groups',None)
    if not (torch.is_tensor(groups) and groups.dtype==torch.int32 and groups.numel()==392
            and groups.device==x.device and groups.is_contiguous()
            and replica.proxy_experts.mega_w4a8_combine_groups is groups):return None
    return replica,table


@contextmanager
def install(module,moe,x,batch,plan):
    import torch
    import subchain_runtime as runtime
    from megamoe import w4a8
    from sglang.srt.runtime_context import get_parallel
    spec=plan['fused_expert'];rank=int(get_parallel().moe_ep_rank)
    bridge=runtime.plugin('DG-THREE',plan)
    settle_borrow()
    flush(spec,rank)
    with bridge.install(module,moe,x,batch,plan):
        mode=spec['arm']
        if mode=='teardown':
            remove_score_retry()
            release()
            remove_forward_guard()
            yield
            return
        install_forward_guard()
        install_score_retry()
        if mode=='native_view_check':
            layer=int(moe.layer_id);parent=module['_subchain_parent_forward'];previous=runtime.FORWARD_OVERRIDE
            assert previous is None and STATE['weights'][layer]['packed']
            def check_view(*args):
                STATE.pop('last_native_workspace',None);before_count=STATE.get('native_workspace_count',0)
                with native_weights_view(STATE,layer,moe,module) as strategy:
                    assert strategy=='temporary_native_views'
                    hashes=[weight_hash(w) for w in STATE['weights'][layer]['weights']]
                    assert hashes==STATE['weights'][layer]['hashes']
                    trial=parent(*args).clone()
                assert STATE.get('native_workspace_count',0)==before_count+1 and 'last_native_workspace' in STATE
                trial_receipt=dict(STATE['last_native_workspace'])
                STATE.pop('last_native_workspace',None);before_count=STATE.get('native_workspace_count',0)
                switch_one(STATE,layer,False)
                with native_workspace_view(STATE):reference=parent(*args).clone()
                assert STATE.get('native_workspace_count',0)==before_count+1 and 'last_native_workspace' in STATE
                assert STATE['last_native_workspace']==trial_receipt
                switch_one(STATE,layer,True)
                assert STATE['buf']._w4a8_workspace is STATE['workspace']
                assert STATE['buf']._w4a8_workspace[-1].data_ptr()==STATE['arena'].data_ptr()
                different=int(torch.count_nonzero(trial.view(torch.int16)!=reference.view(torch.int16)))
                import torch.distributed as dist
                flags=[None]*8;dist.all_gather_object(flags,different==0,group=get_parallel().moe_ep_group.cpu_group)
                assert all(flags),('Native temporary-view output mismatch',layer,different,flags)
                folder=Path(spec['audit_dir'])/'native-view-proof'/spec['sample'];folder.mkdir(parents=True,exist_ok=True)
                path=folder/f'rank{rank}.json';rows=json.loads(path.read_bytes()) if path.exists() else []
                rows.append(dict(native_workspace=STATE['last_native_workspace'],layer=layer,context=int(batch.seq_lens_cpu[0]),rows=len(x),different=different,all8exact=True,native_weight_sha256=hashes,strategy=strategy,owner_device=STATE['owner_device'],owner_stream=STATE['owner_stream'],current_device=int(torch.cuda.current_device()),current_stream=int(torch.cuda.current_stream().cuda_stream)))
                path.write_text(json.dumps(rows));return reference
            runtime.FORWARD_OVERRIDE=check_view
            try:yield
            finally:runtime.FORWARD_OVERRIDE=previous
            return
        if mode=='native_weights_check':
            layer=int(moe.layer_id)
            record=STATE.get('weights',{}).get(layer)
            assert record is not None and not record['packed']
            actual=[weight_hash(w) for w in record['weights']]
            assert actual==record['hashes'],('Native fallback shared weights changed',layer)
            folder=Path(spec['audit_dir'])/'native-layout';folder.mkdir(parents=True,exist_ok=True)
            path=folder/f'rank{rank}.json'
            rows=json.loads(path.read_bytes()) if path.exists() else {}
            rows[str(layer)]=dict(packed=False,native_sha256=actual)
            path.write_text(json.dumps(rows))
            yield
            return
        if mode=='inspect':
            native=w4a8.w4a8_mega_moe
            def inspect(y,l1,l2,p,*args,**kw):
                ret=native(y,l1,l2,p,*args,**kw)
                cached=p._w4a8_workspace
                g=moe.shared_experts.gate_up_proj.weight;d=moe.shared_experts.down_proj.weight
                group=kw.get('combine_group_map')
                VISITS.append(dict(layer=int(moe.layer_id),context=int(batch.seq_lens_cpu[0]),rows=len(y),
                    experts=p.num_experts,cap=p.num_max_tokens_per_rank,workspace=list(cached[0]),
                    weights=[list(g.shape),list(d.shape)],types=[str(g.dtype),str(d.dtype)],
                    groups=None if group is None else [str(group.dtype),group.numel()],
                    clamp=kw.get('activation_clamp'),extra=sorted(kw.keys()-{'combine_group_map','activation_clamp'}),
                    arena=bool(cached[5].data_ptr()==cached[-1].data_ptr() and cached[-1].is_contiguous())))
                return ret
            w4a8.w4a8_mega_moe=inspect
            try:yield
            finally:w4a8.w4a8_mega_moe=native
            return
        if mode in ('prepare_packed','drain_packed'):mode='B'
        if mode not in ('shadow','B'):
            yield
            return
        dp=plan['flashmla_r20']['parent_plan']['parent_plan']
        d=runtime.plugin('MOE-FULLSLOT',dp)
        layer=int(moe.layer_id);context=int(batch.seq_lens_cpu[0])
        protocol30=current_ep49_protocol30(module,moe,x,d,dp)
        if protocol30 is None:
            with native_weights_view(STATE,layer,moe,module):yield
            return
        rep,table=protocol30
        parent=module['_subchain_parent_forward']
        previous=runtime.FORWARD_OVERRIDE
        native=w4a8.w4a8_mega_moe
        routed=module['run_mega_routed_experts']
        leaf=module['_run_standalone_hcu_w4a8_mega_moe']
        raw_input30=None
        def fused_leaf(hidden,ids,weights,experts,buffer,*,activation_clamp=None):
            nonlocal raw_input30
            # Original logical routes enter here, before the D stripe map.
            # One producer writes final routes and native INT8 operands directly.
            assert buffer.num_experts==384 and activation_clamp==10.
            raw_input30=raw_descriptor30(hidden,ids,weights,table)
            if raw_input30 is None:produce_ep(hidden,ids,weights,table,buffer)
            buffer.num_experts=392
            try:
                y=torch.empty(hidden.shape,dtype=torch.bfloat16,device=hidden.device)
                proxy=rep.proxy_experts
                kernel(y,proxy.mega_l1_weights,proxy.mega_l2_weights,buffer,
                       activation_clamp=activation_clamp,combine_group_map=proxy.mega_w4a8_combine_groups)
                return y
            finally:
                buffer.num_experts=384
                raw_input30=None
        def scaled(*args,**kw):
            assert kw['routed_scaling_factor']==1.5 and kw['activation_clamp']==10.
            return routed(*args,**dict(kw,routed_scaling_factor=1.0))
        def kernel(y,l1,l2,p,cumulative_local_expert_recv_stats=None,*,activation_clamp=None,combine_group_map=None,**kw):
            assert not kw and p.num_experts==392 and activation_clamp==10 and p.num_topk==6
            if not STATE:STATE.update(initialize(spec,p))
            select_library(STATE,spec)
            launch(STATE,moe,rep,y,l1,l2,p,combine_group_map,cumulative_local_expert_recv_stats,mode=='shadow',raw_input30=raw_input30)
            calls.append(1)
        def fused(*args):
            ref=parent(*args) if mode=='shadow' else None
            existed='_forward_shared_experts' in moe.__dict__
            prior=moe._forward_shared_experts
            try:
                moe._forward_shared_experts=lambda *a,**kw:None
                module['run_mega_routed_experts']=scaled
                w4a8.w4a8_mega_moe=kernel
                if spec.get('fused_input'):module['_run_standalone_hcu_w4a8_mega_moe']=fused_leaf
                result=parent(*args)
            finally:
                module['_run_standalone_hcu_w4a8_mega_moe']=leaf
                w4a8.w4a8_mega_moe=native
                module['run_mega_routed_experts']=routed
                if existed:moe._forward_shared_experts=prior
                else:delattr(moe,'_forward_shared_experts')
                if mode=='shadow' and STATE.get('inplace') and layer in STATE['weights']:
                    switch_one(STATE,layer,False)
            assert calls==[1],('expected one complete expert kernel',calls)
            mismatch=int(torch.count_nonzero(result.view(torch.int16)!=ref.view(torch.int16))) if ref is not None else None
            if spec.get('record_visits',True):VISITS.append((layer,context,len(result),mismatch))
            development_ack(spec,rank,moe,batch)
            return ref if ref is not None else result
        calls=[]
        assert previous is None
        runtime.FORWARD_OVERRIDE=fused
        try:yield
        finally:runtime.FORWARD_OVERRIDE=previous

"""Symmetric consumer-boundary events; no nested/kernel instrumentation."""
import time as _unit_time
_UNIT_INSTALL=install
_UNIT_RECORDS={}
_UNIT_ORIGINS={}
def _unit_flush(spec,rank):
    import torch
    if not _UNIT_RECORDS:return
    torch.cuda.synchronize()
    for sample,records in _UNIT_RECORDS.items():
        origin=_UNIT_ORIGINS[sample];data=[]
        for record in records:
            a=record.pop('a');b=record.pop('b')
            record['points']=[dict(name='context_total',start_ms=origin.elapsed_time(a),end_ms=origin.elapsed_time(b),elapsed_ms=a.elapsed_time(b))]
            data.append(record)
        folder=Path(spec['gap31_dir'])/sample;folder.mkdir(parents=True,exist_ok=True)
        (folder/f'rank{rank}.json').write_text(json.dumps(dict(rank=rank,sample=sample,records=data,
             clock_domain='rank-local events; compare durations only, no absolute cross-rank alignment',
             observer='exactly2 boundary events per actual MoE on both arms, no inner wrapping or device ticks')))
    _UNIT_RECORDS.clear();_UNIT_ORIGINS.clear()
_UNIT_IDENTITY_SEEN=set()
def _unit_library_identity(plan,actual_device):
    import ctypes,hashlib,os
    import torch
    import subchain_runtime as runtime
    from sglang.srt.runtime_context import get_parallel
    spec=plan['flashmla_r20'];rank=int(get_parallel().attn_cp_rank)
    target=Path(spec['library_ack'])/f'rank{rank}.json'
    if str(target) in _UNIT_IDENTITY_SEEN:return
    key=(spec['library'],spec['library_sha256'])
    plugin=runtime.plugin('FLASHMLA-R20',plan)
    assert key in plugin.LIBRARIES, 'Actual attention library has not been loaded in this worker'
    handle,call,_=plugin.LIBRARIES[key];path=Path(key[0])
    with path.open('rb') as stream:
        stat=os.fstat(stream.fileno())
        assert hashlib.sha256(stream.read()).hexdigest()==key[1]
    file_id=lambda v:(v.st_dev,v.st_ino,v.st_size,v.st_mtime_ns)
    assert file_id(stat)==file_id(path.stat())
    inode=str(stat.st_ino);device=f'{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}'
    maps=[line for line in Path('/proc/self/maps').read_text().splitlines()
          if len(line.split())>=5 and line.split()[3]==device and line.split()[4]==inode]
    entry=ctypes.cast(call,ctypes.c_void_p).value
    assert any(int(line.split()[0].split('-')[0],16)<=entry<int(line.split()[0].split('-')[1],16)
               and 'x' in line.split()[1] for line in maps)
    assert file_id(stat)==file_id(path.stat())
    rank=int(get_parallel().attn_cp_rank);folder=Path(spec['library_ack']);folder.mkdir(parents=True,exist_ok=True)
    target=folder/f'rank{rank}.json';ticks=Path('/proc/self/stat').read_text().split()[21]
    record=dict(rank=rank,pid=os.getpid(),start_ticks=ticks,library=str(path),library_sha256=key[1],
                entry_address=entry,maps=maps,mapped_inode=inode,mapped_device=device,
                source_revision=spec['source_revision'],actual_cached_handle_verified=True,
                device=str(actual_device),current_device=torch.cuda.current_device())
    if target.exists():
        existing=json.loads(target.read_bytes())
        assert all(existing[k]==record[k] for k in ('rank','pid','start_ticks','library_sha256','entry_address'))
    else:target.write_text(json.dumps(record))
    _UNIT_IDENTITY_SEEN.add(str(target))

@contextmanager
def install(module,moe,x,batch,plan):
    import torch
    from sglang.srt.runtime_context import get_parallel
    spec=plan['fused_expert'];rank=int(get_parallel().moe_ep_rank)
    if spec['arm'] in ('drain','teardown'):
        try:
            with _UNIT_INSTALL(module,moe,x,batch,plan):yield
        finally:_unit_flush(spec,rank)
        return
    if not spec.get('gap31'):
        with _UNIT_INSTALL(module,moe,x,batch,plan):yield
        if spec['arm']=='load':_unit_library_identity(plan,x.device)
        return
    sample=spec['sample'];a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
    if sample not in _UNIT_ORIGINS:_UNIT_ORIGINS[sample]=a;_UNIT_RECORDS[sample]=[]
    start_stream=int(torch.cuda.current_stream().cuda_stream)
    start=_unit_time.perf_counter_ns();a.record()
    with _UNIT_INSTALL(module,moe,x,batch,plan):yield
    b.record();stop=_unit_time.perf_counter_ns()
    _UNIT_RECORDS[sample].append(dict(layer=int(moe.layer_id),context=int(batch.seq_lens_cpu[0]),rows=len(x),
         cpu_context_enter_ns=start,cpu_context_exit_ns=stop,start_stream=start_stream,end_stream=int(torch.cuda.current_stream().cuda_stream),a=a,b=b))
