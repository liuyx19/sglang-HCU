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
    task_state=torch.zeros(_d41_task_schema(spec,lib),device=dev,dtype=torch.int32) # zero all 2053 words once, including tail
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
    _d41_check_schema_spec(spec)
    _d41_switch_guard(state,spec)
    path=Path(spec['file']);key=(str(path),spec['sha256'])
    if (state['library_path'],state['sha'])==key:
        assert _d41_task_schema(spec,state['lib'])==state['task_state'].numel()
        state['library_sample']=spec['sample'];return
    assert state['library_sample']!=spec['sample'],'A sample cannot mix libraries'
    if key not in state['libraries']:
        assert spec.get('allow_library_load',False),'Kernel library must be primed before timing'
        import torch
        assert hashlib.sha256(path.read_bytes()).hexdigest()==key[1]
        lib=ct.CDLL(str(path));lib.initialize_task_state.argtypes=[ct.c_void_p]
        assert lib.uses_cooperative_module()==0 and lib.uses_finite_task_progress()==1
        assert _d41_task_schema(spec,lib)==state['task_state'].numel()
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
    assert _d41_task_schema(spec,entry['lib'])==state['task_state'].numel()
    state.update(entry,sha=key[1],library_path=key[0],library_sample=spec['sample'],module_counter_base=int(entry['module_count']()))


def launch(state,moe,rep,y,l1,l2,p,groups,stats,shadow,raw_input30=None,placement_meta=None):
    import torch
    _direct41_pre_launch(state)
    _direct41_register_lifetime(state,(y,stats)) # before the complete GM05 enqueue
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
    # The verified owner.resident() and proxy identity establish the
    # mapping before we bind any addresses, including an empty rank.
    if groups is not rep.groups or not isinstance(placement_meta,tuple) or len(placement_meta)!=8:
        raise RuntimeError('Unverified physical expert placement')
    dev=state['lib']
    cache=state.get('_astra_owner_abi')
    if cache is None or cache[0] is not dev:
        worker=dev.bind_next_placement
        worker.argtypes=[ct.POINTER(Args),ct.POINTER(ct.c_int)]
        worker.restype=ct.c_int
        cache=(dev,worker,{})
        state['_astra_owner_abi']=cache
        print('ASTRA_OWNER_BINDING_V1',a.rank,state['sha'],flush=True)
    vector=cache[2].get(placement_meta)
    if vector is None:
        if any(type(v)is not int or not 0<=v<384 for v in placement_meta):
            raise RuntimeError('Replica slot outside placement')
        vector=(ct.c_int*8)(*placement_meta)
        cache[2][placement_meta]=vector
    if cache[1](ct.byref(a),vector)!=0:raise RuntimeError('Physical binding rejected at current epoch')
    if raw_input30 is not None:
        if raw_input30.reserved==3:
            direct=state.get('_direct41')
            if direct is None or shadow:raise RuntimeError('Direct41 descriptor outside owned B arm')
            status=direct.launch(state,raw_input30)
        else:
            status=state['lib'].launch_moe_raw(ct.byref(a),ct.byref(raw_input30),3,320,torch.cuda.current_stream(y.device).cuda_stream,ct.byref(state['used']))
        state['raw_entries30']=state.get('raw_entries30',0)+int(status==0)
    else:
        status=state['lib'].launch_moe(ct.byref(a),3,320,torch.cuda.current_stream(y.device).cuda_stream,ct.byref(state['used']))
    if status:
        direct=state.get('_direct41')
        if direct is not None:direct.poisoned=True
        raise RuntimeError(('MegaMoE finite-task ordinary launch',status))
    direct=state.get('_direct41')
    if direct is not None:direct.note_owned(state,(y,l1,l2,groups,stats))


def flush(spec,rank):
    global LAST,VISITS,SWITCHES
    if LAST==spec['sample']:return
    if LAST is not None:
        module_calls=int(STATE['module_count']())-STATE['module_counter_base'] if STATE else 0
        PENDING[LAST]=dict(lifetime_diagnostics=_d41_lifetime_report(STATE,LAST),diagnostic_io_counts=_d41_diag_counts(LAST),direct_receipts=_d41_receipts(STATE,LAST),learned_gate_rows=list(_gate_rows),rank=rank,pid=os.getpid(),visits=VISITS,score_retries=SCORE_COUNTS.pop(LAST,0),sha256=STATE.get('sha'),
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
    _gate_rows.clear()
    LAST=spec['sample'];VISITS=[]
    if STATE:STATE['raw_entries30']=0
    if STATE:STATE['module_counter_base']=int(STATE['module_count']())


def release():
    if not STATE:return
    _direct41_unknown(STATE,'release without explicit successful EP8 disarm')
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
    _gate_scratch.clear()
    _lut_owners.clear()
    _pack34_clear()
    STATE.clear()


def current_ep49_protocol30(module,moe,x,owner,plan):
    """Recognize the installed ABI, without classifying the request length."""
    import inspect,torch
    leaf=module.get('_run_standalone_hcu_w4a8_mega_moe')
    if not inspect.isfunction(leaf) or leaf.__code__.co_filename!=str(owner.__file__):return None
    closure={k:c.cell_contents for k,c in zip(leaf.__code__.co_freevars,leaf.__closure__ or ())}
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
    return replica,table,tuple(topology)


@contextmanager
def install(module,moe,x,batch,plan):
    import torch
    import subchain_runtime as runtime
    from megamoe import w4a8
    from sglang.srt.runtime_context import get_parallel
    spec=plan['fused_expert'];rank=int(get_parallel().moe_ep_rank)
    _d41_diag_control(spec,rank)
    _direct41_before_install(STATE,spec)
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
            _direct41_unknown(STATE,'unverified protocol30 owner')
            with native_weights_view(STATE,layer,moe,module):yield
            return
        rep,table,placement_meta=protocol30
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
            direct=STATE.get('_direct41')
            if direct is not None and direct.flight is not None:
                raw_input30=direct.descriptor(hidden,ids,weights,table,buffer)
            else:
                _direct41_register_lifetime(STATE,(hidden,ids,weights)) # raw0 local inputs, before any producer
                raw_input30=raw_descriptor30(hidden,ids,weights,table)
                if raw_input30 is None:
                    _direct41_unknown(STATE,'external produce_ep IPC writer')
                    produce_ep(hidden,ids,weights,table,buffer)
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
            launch(STATE,moe,rep,y,l1,l2,p,combine_group_map,cumulative_local_expert_recv_stats,mode=='shadow',raw_input30=raw_input30,placement_meta=placement_meta)
            calls.append(1)
        def fused(*args):
            input_hash=_d41_tensor_hash(x) if spec.get('record_boundary_hash',False) else None
            if len(x)==0 and mode=='B':
                if STATE['owner_stream']!=int(torch.cuda.current_stream(x.device).cuda_stream):
                    raise RuntimeError('Empty participant stream differs')
                ctrl=STATE.get('_direct41')
                if ctrl is not None and ctrl.flight is not None:raise RuntimeError('Empty rank inherited a route')
                empty=RawInput30(None,None,None,table.data_ptr(),4,table.element_size(),1,0)
                proxy=rep.proxy_experts
                y=torch.empty_like(x)
                launch(STATE,moe,rep,y,proxy.mega_l1_weights,proxy.mega_l2_weights,STATE['buf'],
                       proxy.mega_w4a8_combine_groups,None,False,raw_input30=empty,placement_meta=placement_meta)
                return y
            ref=parent(*args) if mode=='shadow' else None
            existed='_forward_shared_experts' in moe.__dict__
            prior=moe._forward_shared_experts
            try:
                moe._forward_shared_experts=lambda *a,**kw:None
                module['run_mega_routed_experts']=scaled
                w4a8.w4a8_mega_moe=kernel
                if spec.get('fused_input'):module['_run_standalone_hcu_w4a8_mega_moe']=fused_leaf
                with _fast_scope(module,moe,x,spec,STATE,(table,d,dp,rep,leaf,batch) if mode=='B' and spec.get('fused_input') else None):
                    result=parent(*args)
            finally:
                module['_run_standalone_hcu_w4a8_mega_moe']=leaf
                w4a8.w4a8_mega_moe=native
                module['run_mega_routed_experts']=routed
                _direct41_no_orphan(STATE)
                if existed:moe._forward_shared_experts=prior
                else:delattr(moe,'_forward_shared_experts')
                if mode=='shadow' and STATE.get('inplace') and layer in STATE['weights']:
                    switch_one(STATE,layer,False)
            assert calls==[1],('expected one complete expert kernel',calls)
            if spec.get('general_witness'):
                path=Path(spec['general_witness'])/f'rank{rank}.jsonl'
                view=getattr(batch,'_general_moe_rows',None)
                with path.open('a') as f:
                    f.write(json.dumps(dict(layer=layer,ctx=tuple(map(int,batch.seq_lens_cpu)),rows=len(x),
                        replica_rows=int((STATE['buf'].topk_idx[:len(x)]%49==48).sum().item()), rids=list(batch.rids or []), increments=tuple(map(int,batch.extend_seq_lens_cpu)) if batch.extend_seq_lens_cpu is not None else (),
                        rank_rows=view.rows_by_rank if view else None,mode=STATE['_symmetric_validation'][0],
                        epoch=STATE['arg'].epoch,lib=STATE['sha'],calls=len(calls)))+'\n')

            mismatch=int(torch.count_nonzero(result.view(torch.int16)!=ref.view(torch.int16))) if ref is not None else None
            if spec.get('record_visits',True):VISITS.append((layer,context,len(result),mismatch))
            development_ack(spec,rank,moe,batch)
            _d41_boundary(spec,rank,layer,context,input_hash,ref if ref is not None else result,ref is not None,batch,moe)
            _d41_identity(spec,rank)
            return ref if ref is not None else result
        calls=[]
        assert previous is None
        runtime.FORWARD_OVERRIDE=fused
        try:yield
        finally:runtime.FORWARD_OVERRIDE=previous

"""Stage 1 service source fragment. The control plan supplies a verified gate ELF.

Only native projection and the arithmetic return from biased_topk_lightop_impl
are replaced. select_experts, its consumers, and the TopK module are untouched.
This fragment is appended to a *new* service_fused.py by build_stage1.py.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock


_gate_current = ContextVar("gm05_router_ticket", default=None)
_gate_lock = Lock()
_gate_libraries = {}
_gate_scratch = {}
_gate_counts = {"native": 0, "projected": 0, "consumed": 0}
from collections import deque
_gate_rows = deque(maxlen=8192)


def _gate_tensor(tensor, shape, dtype, device):
    return (tensor is not None and tensor.dtype == dtype
            and tuple(tensor.shape) == tuple(shape) and tensor.device == device
            and tensor.is_contiguous())


def _gate_supported(moe, x):
    import torch
    import sglang.srt.layers.moe.topk as top
    import sglang.kernels.ops.gemm.bf16_fp32 as gemm
    from sglang.srt.models.deepseek_v2 import MoEGate
    # Exact policy documented for the native N=384 route. Unrecognized paths
    # (including hash routing, modified projections, overrides) use the parent.
    if (type(moe.gate) is not MoEGate or type(moe.topk) is not top.TopK
            or not moe.gate.is_deepseek_v4 or moe.is_hash or moe.is_nextn
            or not top._is_hcu or top._use_aiter or not top._use_lightop_sqrtsoftplus_v41_gate
            or gemm._linear_bf16_fp32_algo not in ("cublas", "auto")
            or top.get_exec().deterministic.enable_deterministic_inference
            or top.get_exec().moe.ep_dispatch_algorithm != "static"
            or top.get_moe_a2a_backend().is_deepep()
            or "forward" in moe.gate.__dict__ or torch.cuda.is_current_stream_capturing()
            or not x.is_cuda or x.ndim != 2 or x.shape[0] <= moe.gate.tiny_router_gemm_max_tokens):
        return False
    # Any pre/post hook may mutate inputs or logits in-place. Its outputs and
    # all its original observations remain untouched through the native route.
    import torch.nn.modules.module as nnmod
    if (moe.gate._forward_hooks or moe.gate._forward_pre_hooks
            or moe.topk._forward_hooks or moe.topk._forward_pre_hooks
            or nnmod._global_forward_hooks or nnmod._global_forward_pre_hooks):
        return False
    cfg = moe.topk.topk_config
    flags = (top.envs.SGLANG_SIMULATE_UNIFORM_EXPERTS,
             top.envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS,
             top.envs.SGLANG_SIMULATED_EXPERT_BALANCE)
    return (not any(flag.get() for flag in flags)
            and cfg.output_format in (None, top.TopKOutputFormat.STANDARD)
            and cfg.scoring_func == "sqrtsoftplus" and cfg.sqrtsoftplus_log1p
            and cfg.renormalize and cfg.top_k == 6 and not cfg.use_grouped_topk
            and cfg.num_fused_shared_experts == 0 and cfg.custom_routing_function is None
            and not cfg.apply_routed_scaling_factor_on_output and cfg.routed_scaling_factor == 1.5
            and _gate_tensor(x, (len(x), 5120), torch.bfloat16, x.device)
            and _gate_tensor(moe.gate.weight, (384, 5120), torch.bfloat16, x.device)
            and _gate_tensor(cfg.correction_bias, (384,), torch.float32, x.device)
            and x.data_ptr() % 16 == 0 and moe.gate.weight.data_ptr() % 16 == 0)


def _gate_launch(moe, x, config, capacity):
    import ctypes as c
    import hashlib
    from pathlib import Path
    import torch
    key = (config["library_path"], config["sha256"])
    if key not in _gate_libraries:
        path = Path(key[0])
        if hashlib.sha256(path.read_bytes()).hexdigest() != key[1]:
            raise RuntimeError("MegaGate ELF identity mismatch")
        lib = c.CDLL(str(path))
        launch = lib.launch_mega_gate
        launch.argtypes = ([c.c_void_p] * 10 + [c.c_int, c.c_void_p, c.c_int,
                                                 c.c_int, c.c_int, c.c_void_p])
        launch.restype = c.c_int
        _gate_libraries[key] = (lib, launch)
    _, launch = _gate_libraries[key]
    stream = torch.cuda.current_stream(x.device)
    skey = (x.device, int(stream.cuda_stream), int(capacity), key)
    if skey not in _gate_scratch:
        _gate_scratch[skey] = (
            torch.empty((capacity, 384), dtype=torch.float32, device=x.device),
            torch.zeros((capacity + 31) // 32, dtype=torch.int32, device=x.device))
    scores, counters = _gate_scratch[skey]
    weights = torch.empty((len(x), 6), dtype=torch.float32, device=x.device)
    ids = torch.empty((len(x), 6), dtype=torch.int32, device=x.device)
    logits = torch.empty((len(x), 384), dtype=torch.float32, device=x.device)
    status = launch(x.data_ptr(), moe.gate.weight.data_ptr(), moe.topk.topk_config.correction_bias.data_ptr(),
                    scores.data_ptr(), counters.data_ptr(), weights.data_ptr(), ids.data_ptr(),
                    None, logits.data_ptr(), None, 0, None, 0, len(x), int(config["variant"]),
                    stream.cuda_stream)
    if status:
        raise RuntimeError(f"MegaGate launch returned HIP error {status}")
    return logits, weights, ids


@contextmanager
def _gate_scope(moe, x, spec, state):
    cfg = spec.get("router_gate")
    if not cfg:
        yield
        return
    buf = state.get("buf")
    why=None
    if buf is None or len(x)==0 or len(x)>buf.num_max_tokens_per_rank:
        why="invalid_scope"
    elif not _gate_supported(moe,x):
        if moe.is_hash:why="hash"
        elif moe.is_nextn:why="nextn"
        elif len(x)<=moe.gate.tiny_router_gemm_max_tokens:why="tiny"
        else:why="unsupported"
    elif not _gate_lock.acquire(blocking=False):
        why="busy"
    if why is not None:
        _gate_counts["native"] += 1
        def typename(obj):
            return type(obj).__module__+"."+type(obj).__qualname__
        details=dict(reason=why,model=typename(moe),gate=typename(moe.gate),
            is_v4=moe.is_deepseek_v4,is_hash=moe.is_hash,is_nextn=moe.is_nextn,
            num_hash_layers=getattr(moe.config,"num_hash_layers",0),
            tiny_limit=moe.gate.tiny_router_gemm_max_tokens,rows=len(x),
            capacity=None if buf is None else buf.num_max_tokens_per_rank)
        _gate_rows.append((int(moe.layer_id),len(x),"hash" if moe.is_hash else "native",None,details))
        yield
        return
    try:
        import sglang.srt.layers.moe.topk as top
        native_gate = moe.gate.forward
        native_select = top.biased_topk_lightop_impl
        ticket = object()
        projected = []
        consumed = []
        audit = []

        def project(hidden, *args, **kwargs):
            if _gate_current.get() is not ticket or hidden is not x:
                return native_gate(hidden, *args, **kwargs)
            if projected or args or set(kwargs) - {"forward_batch"}:
                raise RuntimeError("Unexpected native gate call signature or duplicate projection")
            outputs, actual = _lut_launch(moe, x, cfg, buf.num_max_tokens_per_rank, allow_warm=bool(spec.get('allow_library_load', False)))
            if spec.get('allow_library_load'):
                _pack34_record(spec,cfg,actual[-1])
            audit.append(actual)
            projected.append(outputs)
            _gate_counts["projected"] += 1
            return outputs[0]

        def select(*args, **kwargs):
            if (_gate_current.get() is not ticket or not projected
                    or kwargs.get("gating_output") is not projected[0][0]):
                return native_select(*args, **kwargs)
            if (args or consumed or kwargs.get("hidden_states") is not x
                    or kwargs.get("correction_bias") is not moe.topk.topk_config.correction_bias
                    or kwargs.get("expert_location_dispatch_info") is None
                    or kwargs["expert_location_dispatch_info"].ep_dispatch_algorithm != "static"
                    or kwargs.get("topk") != 6 or not kwargs.get("renormalize")
                    or kwargs.get("scoring_func") != "sqrtsoftplus"
                    or kwargs.get("num_fused_shared_experts") != 0
                    or kwargs.get("apply_routed_scaling_factor_on_output")
                    or not kwargs.get("sqrtsoftplus_log1p")):
                raise RuntimeError("Actual native selection contract changed")
            consumed.append(True)
            _gate_counts["consumed"] += 1
            return projected[0][1:]

        token = _gate_current.set(ticket)
        try:
            moe.gate.forward = project
            top.biased_topk_lightop_impl = select
            yield
            if len(projected) != 1 or len(consumed) != 1:
                raise RuntimeError("Gate path did not execute one projection and one routed selection")
            _gate_rows.append((int(moe.layer_id), len(x), "gate", cfg["sha256"], audit[0]))
        finally:
            top.biased_topk_lightop_impl = native_select
            delattr(moe.gate, "forward")
            _gate_current.reset(token)
    finally:
        _gate_lock.release()

"""Append to the independent stage-one service implementation after source review."""
import ctypes as _gc
import hashlib as _ghash
from pathlib import Path as _GPath


_lut_handles = {}
_lut_owners = {}
_lut_python = {}


def _gate_hash(data):
    return _ghash.sha256(data).hexdigest()


def _gate_digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Expected an actual lowercase SHA-256")
    return value


def _lut_contract(config):
    _gate_digest(config["hsaco_sha256"])
    backend = config["backend"]
    variants = {"hip-lut": (38,), "triton-lut": (12, 13, 14)}
    if backend not in variants or config["variant"] not in variants[backend]:
        raise ValueError("Unrecognized Gate LUT entry/variant")
    for name in ("hip_source_sha256", "sha256", "table_sha256", "table_proof_sha256"):
        _gate_digest(config[name])
    if backend == "triton-lut":
        _gate_digest(config["triton_source_sha256"])
        if not config.get("triton_path"):
            raise ValueError("Exact Triton source path required")


def _lut_handle(config):
    key = (config["library_path"], config["sha256"])
    if key not in _lut_handles:
        path = _GPath(key[0])
        stamp = path.stat()
        if _gate_hash(path.read_bytes()) != key[1]:
            raise ValueError("Gate initialization ELF digest changed")
        lib = _gc.CDLL(str(path))
        init = lib.initialize_gate_table
        init.argtypes = [_gc.c_void_p, _gc.c_void_p]
        init.restype = _gc.c_int
        launch = lib.launch_mega_gate_lut
        launch.argtypes = [_gc.c_void_p]*10 + [_gc.c_int,_gc.c_void_p,_gc.c_int,_gc.c_int,_gc.c_int,_gc.c_void_p,_gc.c_void_p]
        launch.restype = _gc.c_int
        import os
        device = f"{os.major(stamp.st_dev):02x}:{os.minor(stamp.st_dev):02x}"
        offsets = [_gc.cast(fn, _gc.c_void_p).value for fn in (init,launch)]
        mappings = [line.split() for line in _GPath("/proc/self/maps").read_text().splitlines()]
        for addr in offsets:
            if not any(len(row) >= 5 and row[3] == device and row[4] == str(stamp.st_ino)
                       and "x" in row[1] and int(row[0].split("-")[0],16) <= addr < int(row[0].split("-")[1],16)
                       for row in mappings):
                raise RuntimeError("Gate host entry missing from expected mapped ELF")
        current=path.stat()
        if (current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns)!=(stamp.st_dev,stamp.st_ino,stamp.st_size,stamp.st_mtime_ns):
            raise RuntimeError("Gate ELF changed during load")
        _lut_handles[key]=(lib,init,launch)
    return _lut_handles[key]


def _lut_import(config):
    import importlib.util, sys
    path = _GPath(config["triton_path"])
    digest = config["triton_source_sha256"]
    key = (str(path), digest)
    if key not in _lut_python:
        source=path.read_bytes()
        if _gate_hash(source)!=digest:
            raise ValueError("Triton source differs from registered bytes")
        name="_sglang_gm05_gate_"+digest
        spec=importlib.util.spec_from_file_location(name,path)
        mod=importlib.util.module_from_spec(spec)
        sys.modules[name]=mod
        try:
            exec(compile(source,str(path),"exec"),mod.__dict__)
            if _gate_hash(path.read_bytes())!=digest:
                raise RuntimeError("Triton source changed during JIT function definition")
        except BaseException:
            sys.modules.pop(name,None)
            raise
        _lut_python[key]=mod
    return _lut_python[key]


def _lut_scratch(x, stream, capacity, config, allow_warm):
    import torch
    tag=(str(x.device),int(stream.cuda_stream),capacity,config["library_path"],config["sha256"],
         config["table_sha256"],config["table_proof_sha256"],config["backend"],
         config.get("triton_source_sha256"),config["variant"])
    if tag not in _lut_owners:
        if not allow_warm:
            raise RuntimeError("Unwarmed Gate owner stream in measured arm")
        _lut_contract(config)
        _,init,launch=_lut_handle(config)
        table=torch.empty(65536,dtype=torch.float32,device=x.device)
        if init(table.data_ptr(),stream.cuda_stream)!=0:
            raise RuntimeError("Gate LUT initialization failed")
        identity=torch.arange(384,dtype=torch.int32,device=x.device)
        # Host readback is limited to the warmup arm, per owner stream.
        if _gate_hash(table.cpu().numpy().tobytes())!=config["table_sha256"]:
            raise ValueError("Actual P stream LUT differs from admitted native table")
        s=dict(table=table,identity=identity,launch=launch,jit={},proof=config["table_proof_sha256"])
        if config["backend"]=="hip-lut":
            s["scores"]=torch.empty((capacity,384),dtype=torch.float32,device=x.device)
            s["counters"]=torch.zeros((capacity+31)//32,dtype=torch.int32,device=x.device)
        else:
            s["module"]=_lut_import(config)
        _lut_owners[tag]=s
    return _lut_owners[tag]


def _jit_digest(compiled):
    blob=compiled.asm.get("hsaco")
    if isinstance(blob,(bytes,bytearray,memoryview)):
        return _gate_hash(bytes(blob))
    if isinstance(blob,(str,_GPath)) and _GPath(blob).is_file():
        return _gate_hash(_GPath(blob).read_bytes())
    raise RuntimeError("Actual Triton gfx936 HSACO unavailable for warm identity check")


def _lut_launch(moe,x,config,capacity,allow_warm):
    import torch
    with torch.cuda.device(x.device):
        stream=torch.cuda.current_stream(x.device)
        owner=_lut_scratch(x,stream,capacity,config,allow_warm)
        weight,bias=moe.gate.weight,moe.topk.topk_config.correction_bias
        weight, asset_proof = _pack34_weight(moe,weight,stream,config,allow_warm)
        n=len(x)
        backend=config["backend"]
        if backend=="hip-lut":
            ids=torch.empty((n,6),dtype=torch.int32,device=x.device)
            weights=torch.empty((n,6),dtype=torch.float32,device=x.device)
            logits=torch.empty((n,384),dtype=torch.float32,device=x.device)
            status=owner["launch"](x.data_ptr(),weight.data_ptr(),bias.data_ptr(),
                owner["scores"].data_ptr(),owner["counters"].data_ptr(),weights.data_ptr(),ids.data_ptr(),
                None,logits.data_ptr(),None,0,None,0,n,config["variant"],stream.cuda_stream,owner["table"].data_ptr())
            if status:raise RuntimeError(f"HIP LUT Gate launch failed: {status}")
            image=config["sha256"]
        else:
            # M is constexpr in this specific implementation. Record each
            # actual signature during warmup, so first-time JIT is excluded.
            sig=(n,tuple(t.data_ptr()%16 for t in (x,weight,bias)))
            if sig not in owner["jit"] and not allow_warm:
                raise RuntimeError("Unwarmed Triton specialization in measured arm")
            ids,weights,logits,compiled=owner["module"].run(x,weight,bias,owner["identity"],None,
                config["variant"],debug=True,table=owner["table"])
            if sig not in owner["jit"]:
                if _gate_hash(_GPath(config["triton_path"]).read_bytes())!=config["triton_source_sha256"]:
                    raise RuntimeError("Triton source changed at specialization time")
                owner["jit"][sig]=(compiled.hash,_jit_digest(compiled))
            compiler_id,image=owner["jit"][sig]
            if compiled.hash!=compiler_id:
                raise RuntimeError("Changed Triton specialization in measured arm")
        if not (_gate_tensor(logits,(n,384),torch.float32,x.device)
                and _gate_tensor(ids,(n,6),torch.int32,x.device)
                and _gate_tensor(weights,(n,6),torch.float32,x.device)):
            raise RuntimeError("Gate did not provide genuine native-shaped logits and raw selections")
        identity=(backend,config["variant"],config["table_sha256"],config["hip_source_sha256"],
                  config.get("triton_source_sha256"),image)
        return (logits,weights,ids),(*identity,asset_proof)

"""Appended bounded static-weight implementation for the variant 34 service draft."""
import struct as _pack_struct


_pack34_assets = {}
_pack34_functions = {}
_pack34_receipts = set()
_pack34_generation = 0
_WEIGHT34_BYTES = 384 * 5120 * 2


def _pack34_clear():
    global _pack34_generation
    _pack34_assets.clear()
    _pack34_generation += 1


def _pack34_expected(raw):
    if len(raw) != _WEIGHT34_BYTES:
        raise ValueError("Unexpected BF16 router weight byte count")
    # CPU byte permutation, independent of the HIP implementation. The innermost
    # 128 bytes are 64 BF16 values. No floating-point conversions take place.
    result=bytearray(len(raw))
    pos=0
    for part in range(3):
        for tile in range(80):
            for row in range(128):
                src=((part*128+row)*80+tile)*128
                result[pos:pos+128]=raw[src:src+128]
                pos+=128
    return bytes(result)


def _pack34_hsaco(so):
    start=so.index(b"\x7fELF",1)
    elf=memoryview(so)[start:]
    if (elf[:6].tobytes()!=b"\x7fELF\x02\x01" or _pack_struct.unpack_from("<H",elf,18)[0]!=224):
        raise ValueError("Expected ELF64 little-endian AMDGPU code object in loaded HIP library")
    offset=_pack_struct.unpack_from("<Q",elf,40)[0]
    width,count=_pack_struct.unpack_from("<HH",elf,58)
    if width!=64 or not count or offset+count*width>len(elf):
        raise ValueError("Bad AMDGPU section extent")
    end=offset+width*count
    for i in range(count):
        entry=_pack_struct.unpack_from("<IIQQQQIIQQ",elf,offset+i*width)
        if entry[1]!=8:
            end=max(end,entry[4]+entry[5])
    if end>len(elf):raise ValueError("Truncated AMDGPU section")
    return _gate_hash(elf[:end])


def _pack34_function(cfg):
    import os
    key=(cfg["library_path"],cfg["sha256"],cfg["hip_source_sha256"],cfg["hsaco_sha256"])
    if key not in _pack34_functions:
        path=_GPath(cfg["library_path"])
        with path.open("rb") as f:
            stat=os.fstat(f.fileno());image=f.read()
        if _gate_hash(image)!=cfg["sha256"] or _pack34_hsaco(image)!=cfg["hsaco_sha256"]:
            raise ValueError("Actual HIP library/embedded HSACO differs from admitted build")
        lib,_,_=_lut_handle(cfg)
        pack=lib.pack_gate_weight
        pack.argtypes=[_gc.c_void_p,_gc.c_void_p,_gc.c_void_p]
        pack.restype=_gc.c_int
        addr=_gc.cast(pack,_gc.c_void_p).value
        dev=f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}"
        rows=[line.split() for line in _GPath("/proc/self/maps").read_text().splitlines()]
        if not any(len(r)>=5 and r[3]==dev and r[4]==str(stat.st_ino) and "x" in r[1]
                   and int(r[0].split("-")[0],16)<=addr<int(r[0].split("-")[1],16) for r in rows):
            raise RuntimeError("pack_gate_weight does not resolve into the verified process mapping")
        new=path.stat()
        if (new.st_dev,new.st_ino,new.st_size,new.st_mtime_ns)!=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns):
            raise RuntimeError("Packed Gate ELF changed while establishing mapping")
        _pack34_functions[key]=pack
    return _pack34_functions[key]


def _pack34_signature(weight):
    try:
        version=int(weight._version)
    except RuntimeError as exc:
        raise RuntimeError("Cannot cache a router weight without a tracked version; select native or explicitly publish a versioned weight") from exc
    return (version,str(weight.device),str(weight.dtype),tuple(weight.shape),tuple(weight.stride()),
            int(weight.storage_offset()),int(weight.data_ptr()),int(weight.untyped_storage().data_ptr()))


def _pack34_read(tensor):
    import torch
    return tensor.detach().view(torch.uint8).cpu().contiguous().numpy().tobytes()


def _pack34_prepare(weight,stream,cfg):
    import torch
    import time
    begin=time.perf_counter()
    if (str(weight.dtype)!="torch.bfloat16" or tuple(weight.shape)!=(384,5120)
            or not weight.is_contiguous() or weight.data_ptr()%16):
        raise ValueError("Weight layout outside admitted BF16 router contract")
    input_bytes=_pack34_read(weight)
    expected=_pack34_expected(input_bytes)
    packed=torch.empty_like(weight)
    if packed.data_ptr()==weight.data_ptr():raise RuntimeError("Packing destination overlaps source")
    pack=_pack34_function(cfg)
    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
    a.record(stream)
    st=pack(weight.data_ptr(),packed.data_ptr(),stream.cuda_stream)
    if st:raise RuntimeError(f"pack_gate_weight returned HIP error {st}")
    b.record(stream)
    actual=_pack34_read(packed)
    if actual!=expected:
        raise ValueError("Actual packed weights differ from independent byte permutation")
    return packed,(_gate_hash(input_bytes),_gate_hash(actual),a.elapsed_time(b),(time.perf_counter()-begin)*1000.)


def _pack34_weight(moe,weight,stream,cfg,allow_warm):
    # Key is stable across a weight replacement. This detects replacements and
    # prevents an unwitnessed new Tensor at the same allocator address winning.
    key=(str(weight.device),int(stream.cuda_stream),int(moe.layer_id))
    library=(cfg["library_path"],cfg["sha256"],cfg["hip_source_sha256"],cfg["hsaco_sha256"],cfg["table_sha256"])
    sig=_pack34_signature(weight)
    item=_pack34_assets.get(key)
    if item is not None:
        if item[0] is not moe or item[1] is not weight or item[2]!=sig or item[3]!=library:
            raise RuntimeError("Router weight or library generation changed; explicitly quiesce, clear and warm this stage")
        return item[4],item[5]
    if not allow_warm:
        raise RuntimeError("Unprepared packed router weight in measured arm")
    packed,(original_sha,packed_sha,pack_ms,setup_ms)=_pack34_prepare(weight,stream,cfg)
    if _pack34_signature(weight)!=sig:
        raise RuntimeError("Router weight changed during warm asset construction")
    proof=(int(moe.layer_id),int(stream.cuda_stream),sig[0],original_sha,packed_sha,
           cfg["hsaco_sha256"],_WEIGHT34_BYTES,pack_ms,setup_ms,_pack34_generation)
    _pack34_assets[key]=(moe,weight,sig,library,packed,proof)
    return packed,proof


def _pack34_record(spec,cfg,proof):
    if not spec.get("identity_dir") or not spec.get("allow_library_load"):return
    import json,os
    from sglang.srt.runtime_context import get_parallel
    rank=int(get_parallel().moe_ep_rank)
    layer,stream,version,original,packed,hsaco,bytes_,pack_ms,setup_ms,generation=proof
    fid=f"r{rank}-l{layer}-s{stream:x}-p{os.getpid()}-v{version}-g{generation}-{original[:12]}.json"
    path=_GPath(spec["identity_dir"])/"packed34"/fid
    if path in _pack34_receipts:return
    record=dict(rank=rank,layer=layer,stream=stream,pid=os.getpid(),version=version,generation=generation,
                original_weight_sha256=original,packed_sha256=packed,gpu_readback_equals_cpu_permutation=True,
                weight_bytes=bytes_,hip_source_sha256=cfg["hip_source_sha256"],elf_sha256=cfg["sha256"],
                hsaco_sha256=hsaco,table_sha256=cfg["table_sha256"],one_time_pack_ms=pack_ms,
                one_time_setup_ms=setup_ms)
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        if json.loads(path.read_bytes())!=record:raise ValueError("Existing packed asset receipt differs")
    else:
        with path.open("x",encoding="utf8") as out:json.dump(record,out)
    _pack34_receipts.add(path)

_FAST_SOURCE={'topk.py': 'a11198e8a14ad1ad668bf14bc80f19582bbf2ebf75b2ff50806f12a515c85fc1', 'mega_moe.py': '3c93ed0afb6db008a0b7de64c01292aeacaef230a7b834a1ee5708d735b0a26a', 'expert_location_dispatch.py': '33745a1922c3910cfe29bea3a37359b46ed17b98a446f7a2908eb0b183a829f1', 'fused_op.py': '14ec33323a214a1ac45aa87817a71e8e888174a02e0883be14a0fbfc25154815'}
_FAST_TAIL='def _actual_tail(moe,hidden_states,topk_ids,topk_weights,num_tokens):\n    hidden_size=moe.config.hidden_size\n    activation_clamp = moe.experts.moe_runner_config.swiglu_limit\n    if _is_hcu and activation_clamp is None:\n        activation_clamp = getattr(moe.config, "swiglu_limit", None)\n\n    return run_mega_routed_experts(\n        moe.experts,\n        hidden_states,\n        topk_ids,\n        topk_weights,\n        hidden_size=hidden_size,\n        intermediate_size=moe.config.moe_intermediate_size,\n        top_k=moe.config.num_experts_per_tok + moe.num_fused_shared_experts,\n        num_tokens=num_tokens,\n        activation_clamp=activation_clamp,\n        routed_scaling_factor=(\n            1.0\n            if getattr(\n                moe.topk, "topk_config", moe.topk\n            ).apply_routed_scaling_factor_on_output\n            else float(moe.routed_scaling_factor)\n        ),\n        num_shared_experts=(\n            0 if moe.mega_shared_l1_weights is None else moe.n_shared_experts\n        ),\n        shared_l1_weights=moe.mega_shared_l1_weights,\n        shared_l2_weights=moe.mega_shared_l2_weights,\n    )\n'
"""Use native SGLang post-processing, emitting only the two live route tensors."""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

from types import FunctionType as _FastFunctionType
_fast_binding_lock=Lock()
_fast_bound={}
_fast_owner=ContextVar("gm05_fast_native_post",default=None)
_fast_lock=Lock()


def _fast_code(code,qualname):
    for name in qualname.split("."):
        hits=[child for child in code.co_consts if getattr(child,"co_name",None)==name]
        if len(hits)!=1:return None
        code=hits[0]
    return code


def _fast_dependencies(module,top,moe):
    import sglang.kernels.fused_op as fused
    dispatch=top.expert_location_dispatch
    return (
        ("mega_moe.py",module["_run_mega_routed"]),
        ("topk.py",top._post_process_topk_ids),
        ("topk.py",top.TopK.forward_cuda),
        ("topk.py",top.select_experts),
        ("topk.py",top._fused_gate_emits_packed_ids),
        ("topk.py",top._fused_gate_masks_padded_rows),
        ("topk.py",top.biased_topk_lightop_impl),
        ("expert_location_dispatch.py",dispatch.transform_select_experts_inputs),
        ("expert_location_dispatch.py",module["ExpertLocationDispatchInfo"].init_new.__func__),
        ("fused_op.py",fused.BaseFusedOp.forward),
    )


_FAST_RETAINED_MOE_B85='c-rlK?Q+{llHh+n1)7cylU@>*XpL7RHz!VQ%WcO<wobA=)8Tf&5D8Kkg8&BrMYA1_*oU|$yeGN*s47$y3LquBXE!cpVz*@i^@Xg=to*9Xd*0J*xyj@Cb?NmceQ&fkdhET}%(K*cna;9&5tcFh`%N^tPO~JNZ=k(D@J`FA-?`_VWz%>TM^o==vty?L&ER*Sb2TwMdNhRp9C(+%oQCNfdWH*VaT-sew1DAP=`_l{@;dU4m*E8dh&Kc8U6dC%*T~=Vdf1>VUUmCVV1!M!@)qI7OS95j6%h;(7v3yRA}{(piI$}or`{x6ER#4)Cy}>~%WIlO41(YIs~94?Dnn=;Li;8Bn(6Jlu<YD}w)ns6vRocLe7Ih({g4*xXZieL!VQaur!SwLyt+IY!h)&G+cb%a!poz7uHu{_87^Txlkf^wnS^UE%e`=(NARx9aJ}n1F5`4Q@QQ3!uERWnQKoTG=JD04G=L>n2j8qW0C0t=*FC=UUS4*+pN}tJUJhW4zrB3(;`Q4%-rtTdE{<Qld3kc_y}t0CzJB%W<(rqUU%{{E-tntny}!PE^=#lp04kU!`n=3>{jkUw!59%<Tt<<x0Kf_QT`Z#sAj|~5E1j>xdF0Krn<!7=bG&7gFX93>vw-DIVU#3Z#3i9pQU55MX8c|M*Xee<XVE+yo@FPvVgT*bTZVuUupIo*C@+WWh%gpDdg&F{q1dr!QM4?g=#%$u^zhw*4+C{NvpidPK`>jDt2_z<1W%TiFc#n<e^f_2Dkf=E28(REN}>P;PQpzPrDYD7P<Y}&M>d|V(n*<RiRumXH3#^~pIN~(PqMU(K9@;+C1(~-7GVm2&j((*N)qvmyOf(HZiHz5=GXI+;OUE#r?B6@47}rXGw@z7ap7U2R#RsA<XU`dF~?o?Kf!)RN#SS9!e3;OKP_$!<d_QpFMMbe0Q>?#Nq{bN*LxRv=||~JoCA`IPVlp+w^=4vKJQ78WD^3Y8d3H<q4%fa^)vAnSyXL205Nb9KP*dtJT!)7hyJRJlR^#_7XdtjjX}c14*)ij1e0acP}60gMw4UAVV~joJjt%YBuH0_pv*o2HaCrd@KZ1=7JuH81NAz{YG6tDFqkb51Jx|N3F8FUIG{H9D&<DhAkUBk3_AU`8I8}L6KcY+qcFG%C$QRStuLT%lmyY|XtDx?@L|d{%Jl(Yp_6b)gn(_`0|3Yb83n+S7qAD$LV{^@1EdchQ|k^BmhmDA1U4Jcj*D;(yb}M73#|3E_xO6U8qnW(IbZ<q@9hP}YKaY^DPaE0B#k2iGYyOD59ZNgA;-JiEEYenX0s^oRIQo;CzuYv8PGI{0Z-*X&-u;IL@$jaX%M^_$*z(&y&C~v>vTH7*~u@*!P)DR;PThAv*72q&!3-M9KiuGDZR1x<!dMS+rjZ+@cP}!#p&^RaQWuq<oN8;XrM-T_DgW`>RoVret!D$<Qcqu9wtSkHF)v#ZSc2481DQ6TEDzJKYsJ{Mex7h!ufKfxXF9qEgzust1R8IF9Tnnk#`P$^FMlh_)r``jdt-Cj<hov=;Y))_~qp64BB?phIJcS;{*7OZIOO}5E@!uB4}u5woE%{X(VPFbiQ^hIQ)DJpZn?=LL1j28tSjQ4Ly$EzIlyZLcp-5Hm9f9B1xLwzj}Rfc1&$j6z*#6_&p30ym<{Bf;TTNPA*@(K6S3QvGLBM!iWcder&b=>!aY!@ypZT;^f)erzdh^c>4D8Bsji2)8E4BjHf2>sIfdgeP9r$^sE;IX$Z_D02Jy>qnSrM1bIH-RUoh+2n*odz-Zxkp00o^LBnvBl)b(;{0kv6vjva@o^fxMe@YM~!USG>ux1aI<>4Sh9)yLBs|eTt2u69hy!Hgw^qGC2bb`W39);6_Wm$1nF5sN;W=S~r*4HTA0w)A{Z#60DKraig08SKv1UT`oh#x(n0gI><EtsL;8k4XDz&t(o)M;8oNi^YO3}($TYC<yIG@1b4;kD9$a=jofpu_}XY)pc8?%jmRDuR`x5M7}BG>N7W$lSh!6Q5`^64eDcGYshzi(uGPHbG`CH-io*aR31He;BvZmUGCgkTQo45RqHC4Zj9ncdsjvq-9Bf5U>|V@-)V$fOja>_@M3_zxu_wU_{7X-$$u^34fDp4XD|d5Rl^_us|hnvn1_X!x*IScen*7d7kAx^@f1ovJ7vrDoVgf4{;Whp03ez*8Nh@vDkC3p#K$4URdH6vECo@uhjtjF}w}(gYbO16}d?o#gkeQm+EG0!WBr(NBW%d&_MCNW&g%oP)b|Ea;gMF!15AxN_%b)>uns=1Qpn6{zne$Aej~qc3eVN49xHo+H19=wK4fz6ibs|$Lu?R<&oSOl-HoVU1!OZR~e@zkHf?|)(HdA@fKWPVJZ&=jH6<T`WEaqVjXg7<#^<$Wsj!mZ-WhUeIG<AR5>jwc$vZ=@zndV82?xdyjhqeDDa}z{bSJ`7>#cM39}=u^G;(8EW)`X6yuo&yPv$he*;GYj_9HQB<Y7wK!YO*T`0KP2pz7+jj~+)K0>@Sxj(?(YGm#}jZJsui7#eT-973K$2@Q;#iG+J9j3%LZlbOtz$U%5*RLkNhv&U`g~xRPOG!V$ta%=TR!AHYwd}+r{!0q7_r?%tw6RdMIX!(?lWZno>b*OAj*MH_a|&2F$OF+7=P&bcHj5{|8tI#kW%2cmTzLyCGDTk&znB%bGeu2MA9&3Yd0!t8|1=%+lKnRiRei{go4xBdTWxzSbXh49Mk5!#k9RtajA1~rjdokA2{sUnzBH|K&^qAP8g`J`qFs~%VW<%ozBbEI(CvNm?hd@WeZdEiy!1Ip3d4_3B3OSrb91t^0csE?Uz6Nvd^b+1c1?{lZv5(MV@P2UbNEwjzHC|gH;>R5G>err6UcrZO#^%$F2k!hiOY>{)zMHEW$O0kCMo=L6{h95J6j%F=b-qUF>2Q48?^i(hb_hcOMjkctEFGWzXMyUw__tGx72>u8<yGflWK)O%qG|I6cjFM!2dK~!_G$eBAUja+XY%%$8+tlHMz<?@7;mF4=QaABu<CMv&&_ee?m+75)Kviz(n430~$7{qQb7g7GvKU%FrNF1$#JI$XOB<;^3q00-ZN4lZ`jI4%2zW9Mxt;z_(#pz`EO5Hrq*RdKXFHu#M*TZda|8{G@6A@=S*hnPvbL`T+hs*6GQX$1r<BFk?nZjv%t)*rWIF#M?zXY1Fk;g~@6f2Bg>ri}16c)BsSA5SPCa5zX<E*@Q4KI2cIBR5o}LaX!Fl7=Er`xXW2lp(82+HgBok?hiV~8DY%(m&T9TS&24nJ93wwzI}Eqj5)%`S6E84RKH)JzacXrS_!Mod-WE69RHog)yv@g<RZ8@e)U%rysyyjSkuUpC<LnbqJN##!W%xZNhjBbu+d|E7#<p4oPgM%lrz}F;q7G1y>$m^{p~0r?>4=*2!2hAtgE1O043-S%$7cVy*z9Xu#Bek82vNV3A595KnJctH1+m`{-9AVEb!TmdYo7<jy_}^;`#X@A7SzDp)~TXQsqT@Lb@Ir2}$3xP#3UJ9>EhpJ6JF|qmT^)OJ4)Q9M$zhSglK6+Z8acq_%NeSHYWn6?JaE@r?NB@eKjr9ag3|U9QT40nH~QwkjiFcjO=S-v9w+Ie#-A%t1VDe#ahW=X*Gh2c7D;w>fHMVPR|>??A4SgarQbX=Ive82#uYVaT3Cs1ToPAGpR#AANusVA*_?tqPZfZ#H+f?VF2o$YH!r6W^xgW*Lz%^Vz3=o3FD~8T^x9zdx!V`(a=SB$A^Sura{Ik<mXte>Cz6(2FA^D4~=CJ%(tDFNLXnz&3enG?asut1FOiyi?rp*Gq2={C3Hv@_33s;6{p4c_LUYe4#ZO%=x}r`oP=&!20=39Ia8YFQWWLj7OSxvO$VgP62B)UbmNo8<>nDA0{OSItUo}H2~7u7>GeJGvMgsB6`N^`ZoO|0%(eC6)gbtRk6;`$Xo{ShaoZE#(R1ON>#{H-)kR(dV(HJV704#j%-Sc=yxP#`hv2Z152uhMm@bP<72;X4kB1U<3QrQF_?TN2kdnI7c-DJg}p>i3z?FEn2?<n=+&2|ZcWsyChS=}#^NxVqo&R7?sT`H=LptKjtiGF+9x|;q4%~|2YU~!EiB6%Apl~#^BcMYT5(_3?rI}Bd7f)dpKK`_T$Bcl0b832p3`}NT1MR!D7^T>Z-2i4{&Dc|?C;MHJkVK(01ouvp^J^2_T;3#i9>W10Z+&a;RRIh*bVsc*)Qbdgt3C-r*AGldOg&<<YOE@z>uwveUuijv!WbQ3=tgl!ey5v9yyc#?|=Ot?<y;=y^nZoAae+q69lkh>hnI5V)qeAZMHn99y3o6pNQNg!-zVVau(+WN8bUcixt}VVsuwxxE_Yi<zz-Iff2IG&NzaQ7|_lj1C$ycQF5PFu)t$X@U)MWeefgN8bM_Rc9{uzNhpyLA`d=#7<87$Q|L`X95Ao~e!=Ky|6IqZ>6EO=re@efT?#edH+eC251?E2*SD4Zfk#`6qg@LbfC9Svl{Iv?DHY1xZcf!rpR^@bgv7B9hi=465xRj&w<Ie-nIK$DgIThf7Ky?%+oJ}jUyLqmaW>tIV9Vp8#1lH%V6fxG>!*t+e3rtgjPa=+U=9egpD;9rULc7fDu@B6F(3$e#zR)%fT1B1%-}bfve!UIkuY2o=ss7P{B?K}`J@4YzzC;U(NQP#i<jrX_pk{x74eg$KF|{!38pH@WuL9n%Hz)rweV~HOMo0wgXT5oa7AsWkI$YlQk?$!?DACY2=A^0w&GrkMHt{2(i4WJnhT@moM($aMh%H5N%HTb1mmri&@&1bM8p(g=Dm7{Tn}0wFp>MVKGscdfU$h0|8|ADpE$j=e0kk!wcKjJ?#@07l9tM|_&huKjQ`m>*!m!}$3nB-XPlyLV-_R$)?$uYzeixhIg3|Oegqgb&BIwqF~-xF1TPhfAuMS<Y7ua>*wrddrXYM|aLgO%V0~zPdH8wuSAm$IB1-)vUj-8kS?(>u&uEVv@Aqx&2tU)2SS$*rLlwjY<nf`x5f!ZG{p9WM?diyZa_QySpZ64UW8iRv5iG2KDpHc>LLjyz8qR@Xdy`~U0If$;ZM-Ce55TZ(IBU`<nxgm(5^s#*B^v;1K9>w#0~RTfax<<sMU2iZa;Nd3qawqQN~$jgt!$kQDL#)5ktAgD!(~3ZJQf4SAYy-peas_1(N=lH%UkBzBr1yG8WxA~+a62id|IOV=dH6<GNq7oSj*H`+8)df9FiqElyzuX0?05bZgmVI6F(V~IMnU?3*gUjAZCR#oIX(C45<Xupc)(vZ`%)ui<8Tfi+3l_g3B{;CJnqj!)%1(j0S4e!`fUVoSM<djAaU1nk*&vLG6KhA`T`EBT?gZW2*8CX^m?!37a@druJdYGSVss5xUgoX}}MG0GA~YGrKs$6vYephxlNS`mR<}q-yj<f&_=&ph*(O3&euUvx4m`!~)`y5rEl%zEyGB(>`TjFHo-I0+9#^YMmYtiYoGvL?h@W^`aY4FrU6TW*Tr#I~?0je)L8vrodX_*j~~uV6K2#Xh1cG?$-@*)qt}YI8ma#a*tSp7N3D66jTVrP79$!3fGtJ4H1vzd3l6~q$Ts;tAuryHPC3l%4?pjb(;Ym;j|a~kB3(qI62>(9eZIC&ndJ|42H%zI1N}Ye<&9U{NTDz+=PVpX$<g}-bP{oz+DT(vi-;21CO0eY@El11oQxK3f>}th_4}shj9?o!SRSUoEFA?9_Yh#49gGT2RHm-?CsGF5e<6A%UzA^v#x@tJUn_|<dVPk1qh|q4+j_l*0zwd%}#S`QA;+c8vy%4EByL|tmpP9+AQNQ{NpQNgKO;Z7yZ#!-?pN@MKuUc9TW(MLl|Nhj>4hzhVtbZ=@;^KNklWsS7=-5Z9U;%ft{)BhC(jToHX0rIMSo2J<`dd)8Ig~M&SE0#sUC`_PD_V{$o(nK#!TEC*F9s`094=)sZQ+2%GYtGM$pBB_|Y~T_Wu&px+jU3DZ<~=gv{6O{T6TY(5-}!KY~BZHqrtI2oejYopo4+Vpr!BGVj{@+*`erX(!Dr1^ElREg=}xq`A;N4Fo+0e2N8z~rQ+L$}%@vTnrawaw{$Ixo-;g!&GAY9*!#)*MXA&+t9kRVB?DY@UhAEf6IxB}D)l*G}gFg5h@HRw(8GxH0T*U~flJ{e!+49uC{8+C$AT)nLZ@u0X0}rau%ww-qHDVCa<c7-Do)RGYMdFoVZDxHQlW98L>lH&!^tv`2i~5fI`4hS{hcaE%cr?uZgs5Xsia5wn5h>GcWB6Ty6M$kj6HUz6RX(Ut|1ih-McBD6D)8_dk8y}*VT=3%l+7Y=Lir!|P71z&)&{9H9&WA=I9MMD<aOQrLz`$6|cTBB7Mfua!|K1a@&5;=O+fyS+V)?94OE0kMABgh|(t?OGy{pycxNNpkMMpL{#dHWc&5O)ktd&ez7HH=4sm(|DDWUQU2YiC++CdDRl+=(Pfh@X`44VhfV-C`ZjlU29g=)nVqyZNTy5DThN*L$EW+zS9)1HJIQ3sOfYq=<s7_Uaoi;u-KdWJ7S39&f`Z%8?Xe#y=J!K<~#wn#9IGPRZ4df4lAxMF1Q$&_Rj6C*czRFdos5LZZdE7U`h08eWY1Wz!L`6B4!KM;ngpj3>9k)!UvwmXzQJ@*aFJXrM?Lwgz~`>JMO(I^zYL0(6aS3=4MUFA%QFRzom5Q_0p^DvNN#9h+veILg)J2@uwM@^#VNq0Ga;?gg~>tw1NPf=!=j!xYzO6eM?u<^v&X1$!@OnM!OIcBPuhQyn;_eHMuB&wI5`Yrk5qAluPRy8C;3q<JX62>D@1f31I@x4-9qCKrwA)2J5q@FBFp<?Zi@opu2N{{P6l<2+~!!l~mzvzy5Z_1bbhpSznE^yU8?3rB~L_Sl+S7iH|NY3_x<u)e<Ev2fnL%-`$#f`F`VcHuZ(H*6#~1cyY7ThdB(FS7X}o+i@)x(7xVqGWA;gPL(T(b^ReU=9Z|mozwZ>T$jo{Hh_+*EopefE<!M^}<=n`BGqgo?tNWHy7l4<T#3EU3xYCVl458{Hrqfj<uVWzIPG9rc)Gg<QT0>R`^^jgqB4n=axIDUB{^}BylUHgN`|xm#u9})(7FC<g^YR+W_>g@-<esp+#7&xHvl1Vs49WUt^@N=xUUytjjCQ%t?!I5s|V6qsTo%F=ZJ7P3a~MIB$oa(1=?+0VY0=(g^QXQ|1_XHEu$wUg#?JYC)bX_!b$a<7CcSv_UP_#hEvxa%|LlNw4rOSAyL7H9B%?<GSLt+}+K1KC-62-}@l1iCb5oZx#G3Jl76!(zTMm;B>aPdKu=h)g@kTBb9}AA2CWsy)l&}SvVytm)c`(oEfm->Cm<3!gIOsuA)sQ+=D9EZYaX*U{(Ikc5j`tu$B9ZE0Wt2n~$Ca61FH@7@H%=zrcUKKC!LOJoTM|(5;a&1lU^SX%d+B5Liw;+Xz1gTLv5A&0U-K(->E7p8qrb9JMq~hdfXV7m+@M`)GO`valkPISKw;hM%H>LZc-Y0AY<K9N{{zi!RlcZAa|q7>{xJ;`rj^S#a`qfTs-bQDewU>Fvk0-Mp3Qx}{oUh<d^sYYs=8h<@yo+o%>YL6ixt%&kJYl|k(-t$5YJRgz6Uv8M*+c)ve79C+}b55`?KnLtMgMB<udO+?%+R@=zOqd5)qY&@p-fTE8v&{Obgt&=`{)rpW(fAuewOKo_eP%59@LLzPGV$M~UO$R1`2Q}!~QyOPt%kct;g~G*-qM=g`;ZqJn6ZpLh_Rx(>Vj7b^_%Je_)#KnnK{i@cSJU)d9F&JiFbR>4smr&UiOlv*0yAK#o6?$Fsf1H>Uk(-)eJ+W|G_e(!-Lm@$dAe~vsdd!EMeQz@fNdZ`#m2-1LJ)ZQfr_`P?S}5>N3F4j75rEiOhrSPH^rIi$~11dn!M*>KA0gnm$Y0NgTsF+P}aV(b!3q*3?&S4!l8lH3i4BQE;c3Emv~&;57_A{w86k)Yh6tn*)!GxCp}J%1gSrlXhD`d6N@z3{foC}4(&t`oTI+w5^n^3=E;V0+U17Fi=Hb$tLL!)+SNi%tmv~~Jnh|o{(N-5uaMRRm^d4Wt2B|h{)K3?7#%cI|97U?0KHLk4PzNiRtc#&ZB%^U+^+i$D&B>9D@w5-E@6v7c;ac#MVYV?-o5*M=TQDSj3pcBX_O`dcv^<;S0i#(*Q&SZrB7t(o#ucT#s?sGbu(QoCOVP>9tP;O9eQKqSHFgx*Kx_1Iq-~&2Lhc9EIra(r#gI0E@i>4i9s2lH~SdYlQym_FME_E*&xI1HMlS&a2%ctQzWRjkce%`5?uwZAkET%6?l1ES>B8zmme-JRI(6W|G+XNQrsu~TT->#Pbb=#SY!gbf+(|ddMI4kb;Nb`wG{H&C}zX}hkr2-;QM5PO%hJ&jGmmUh{=J3ucdD_SQ`z7;PmSWyGY)OoleTG4PoG_n?7~gw6;Qy(y#pb7W}kOLt<{LRL`dR&0?-j+9qc5dV?gJ$7M0rzo90M@5&4eST$kc4s^Y-p=hxPmGH>GGAAZ%d?3!CXS6g70~@?1Qmn2f*I|sLOcTir&EuLD)1V7(-I+0|WVP*~$9*l$t6GWjxQNuuJXoi$8TFc0KM;ny0>h~9fI2D!(20|Otm1n+jkn?AvKIPhB73WPtVekALCf(zzV@PWd>E3aVWu{wbjN*|O}_C|r<<BpBuQ5RuX|Jj<X6sPL{i>$SX?tJ)}l{nFvY#GB|d4npWVV+T(Ljq(K)Uk-KJzp7hoJ6t*hP@ui7H}8h68MZ~Ash0e2>FN}@b&&I9hpDR9FyTGzjhY$>oGV}z{yF=$)Fg9qCFx`L79EnqtG)aJ>{z=hdPYI2UY;+2&OiT&nuF({bqiwyEI_q&kZWn4~mIG8V(Ny-HcjFnh8Zk!gqnl^Q|KNMpNrE2#b|2D11(#0&{POdY%B5xS8%i3o<KGYPjI6cu~S#CH}9^V}OM~1m=<)wYT?sj^9`m@N>7bY?vo^SceC<S=0Plmf_Sz&LO%(EOma>4nBmR2N~q<NoK5@>kRplvyE+KHdW##s1R-JPmJh=NHHE|!81$*X6=eVazPh{yCf&M2VD4le&qZNM5&c1)=o`FI|*Q)x3PudkJHRzEQn1$1=i*5Ym&7^*@YC(P>I@lt^HZzF|~b$38J-JF*Tj46XpdV4K$C=lsny#Hu5+zdLkGoTo|q*Hqv#`c4%semtD6N%G#z>z-IakB64*->J0S8MD+V*LQq&n!O))ank@3zJ9t9M<eyMF6XH<kO%dXO?7PNjT-~swE{cfo1~K`p!Lhs5hJKs+d;VsHTWYZPwZ_<K`Lay++NwMrJQ5Y_?L4fk?N=hSMfBnt5^BT0R)q@?p~r73&?*PVL5vC8*jsuC0Zz#q<R^(dLNp3hz$&dpll@sqb$!NqrYv1!uexxaK%Cx>AIP*Zo3xjroo|vqw<<bJ=pXN-(uvwz$Gnt-iDVL`w+{bhRf*ln9&cQr$SyU-ID>$hYFe(r%S$ybMDJ#0jH4ZM({37`(qn*a81HEDCfMYYN6s<Hk@)PtO!ektd*!9qD}bOZD%shTmRK<aw8ckBw}jO<CZch#&-+58)=vJ>}8YM;H##R5PRin<0!eyefvG62L<bUS6-#PtkNJ0sw}54{w6T0-%Fr)9sjMi*E}C<KV+^6jF8(n2Pcg(Y0|*@KK5|2oyHqdA7<auL9n_<eRRTc^K3yZM-m{a5k@4CNalSu_B`qB(nq?PV%e(0#P-7D50mk5~Ypz?0hIPh_D#QSG@VoAtu9=WfsDM?Jn?7!rAKxn#CkGR`TK<qJzjkCM8Ovqh+~j4)@WI<vRo#)el##^if?+5@h9C^KSHI)0m_A_={usCaU``l=pq8?>kbU3G}VEt*rddx5*QFr$}<g{<K{}(28PgyM3u*Yus+FX2XL^6Reokt{38VyVqvihBXr#*a=!X+C``KtHAmJY)Y+CTy<VHXxOvy*1c3|iAlV&)u0_TAknZz>2ZkMZ8ys#@W%B^Y4XNM?XpJuhK+Z<?oi$Hu#|!>TG_iz`p@mdRtyBD3uLy|&~o_JV`uKR08U1aZ7hEv3XZeUpFlIe0r?Iy0mv(<+Cdm#3soS{bUYxM>#uuc{MNG2sm0Y}mv;0z*46oTwca#CI$o&Eo$d=*TXkqRzjG-V7{CsyMcoy-!E7)=Z;LW(cwIEg5Y^SJL%;?2Lk;kE<<O4w|2S23gSUC6zTvAAD{nE1k6TbdqQTgW4>~T4n-N2@B`0zKVvK9ZvBmbXlOd_$2pw-dR&Rlo{mz}RaW_n?e1FZ?)?2(ga?64^l_qqNe^aK#EFX>fPIH~sMa#6w-AH?v9ZgBVoY6GErqMbeBW<s@H(+B!e;^Xm?zo=Y4yabT^PMkOsnA|$D}UR8fZz+7NvHO*g&yue1h?d}Zfm9Usmlky8x^!;8$Nm99!ZFWxIda3F^?wkGU^_Az5Rg){|CGNRb{+tO6a3IGtO0xVGdrRls<(w&nPPnXThaMY$6gN^Rq0WGKA5Bq9!_4a$^`%MAL`K5_2BLDHm|w2PNfn1cGRsWb;*|U52UhEjTL$_x^Ca^FKQt1;woXRA%sPc;h??cHrwInlnc4KX#{47`yW+z|?`<rm?<fE`DuckaZ!%LZ|)5mZOsr8pz?H9bR6tS|s}c?>f9z?jW30y|6osnmUY{J50)I5w%Y0W!3R(l_18Tiz;)XP8HA34>;TBJfrJjoc%_-J>o=C%=SIeiQyXLqeR><I~kqr)BQ5Mc?T+f9HI#dEm;4EODhqgHUwodjTRVz@cjJn-}K_7mq(+W>BV(?3yqQQnPAN1o-W<AMpz$Nmwl~)%q%kExsmh6Z6?{JLeQ<M1X(HRa?B1`2%|scSB@yZK{&zt*{dbRZX(XH3BljhmZKK2lbz?DcSdA`%b*H&t0WOg?$Puqf;NC?iXxioxv~9*L>YuHXv}O%IbX9*G#5=W@Cci^d9TG-|9_)Hwp_H3nm~D+(Ge$vgIDwee7S&jTZwA7z#o&?#^%qOfOgM2W{jf5<XkC-GM;5?wA*heHFH>@AzdV%hGiHmOHneJg&Rdf<;`L^o5kK$oKn*BJo-ljA4u`G&<ACnNtR+ZX{=8`l6k-Z!99_^ccTJeS)NyG?m2K+7kM>E=yLxR3I4k9ATFdhLqarf7Dc|^EeET47TKxcO^nz$wPPh5w5ibQY<D)QsSS0%X^T7D?M!X(gzua}=a$OH4C`1dK;#(LMXCo6G@)(azCpV&N=E3hp)ID9p38IoFZ0+N2UT-{n`W=R!=P~|mwnSs%*MQdEyf2k9iV<Dh+NDqCqiXwkd)jvis86VjBQP%A)~q3PFlC%qs=@^=U0Cque#@*sNg%1?UqCEmSJATpuUh@ITea1XrhZ~fk_BuMO%`&Wma84z!0@`uBV~LMF94!!o(=HOZMx{fVm|)U0_FVV&whW@gOcwNLlKMQ6V6lPysKOdy^J{%9r1%qmiD9r-Hb~PPekst!&i5fg11XwX!y(2Uqx>d7g7rRX0v&U1tQ9iv!l~0w}K5W_$iOTib!H8F^>pB2a0~&?zcH3*25(ll$R)Pjag|0}ad!&!Wb*i+vCa*=yn)+quV19K<x(HL>tr3%=b#s&8h?cjv^cC<PR&W!z0qOR5dk?wsrkH=Vidt_Y3(7QU~o;}2#0;WBpFt-4mR;qFmuU1OIMgvuIsDl3r#GFlX}TE_b>H8E3qnwAB<u{;v=DplCkv7*Y>i-DQQ{T=-6k39k=tA&WGr>hl-Fe?ObNZrsL+3~IN4xt;T>K^4PuuF|tOVQQ8Q`B*jDE;6;wH>bGrBQ-zb1*w<KQ`Z@P+w1#%N`8sUqwo<e&cMXDx*O1hgBDeH{{G0J&ZMril&CF=1!}jYCP~MR0TAA9(b}6pKCE&%I}$l?f&`MRd>&9LzDSf_!m~y8}9ebE>!_Ockw+(YgK8lxyqiK^Yu)?S-v;L-rCrjOOka8vFHh+T2yepQi%trM9Vt-LHOS+BsNo|2p|@Aq(!(KH}C`c2%~jjUfgyHgj^S?Mw(V0p~6TCS{ZMNW~98WC=8AZF&f6a#LI~o#Tfz}Et4zXx`?L7L5s*q`>NUkfPf|@=a^jb32z6j0JHSd+$?Xey`X6AK<2{hban_Q+AZCwUH1_qLO@|@j?tz3)q)Rocdn!D&h3Z!&k+AxvK5ZyR2^r+Lj8&rhp6I)-ECPSI~EoRnI(Xw-U;6F!di{PA>Jqyj?bao<R|FCQSGR}vP!V!ST3avY}!#HN2k4JbD1(=S=`M|HWfUFLouEfN!r!ZxnkzKC})GH2#8)L;RH(uWpk>QC8P1FE?#-9syHr1IV~|*kz~M4yo(5_iNl-m5f#Z=f-uGl6Ic1Fw3NbioaIyLc|dPO8d8E=uh(7gKN5J0Ig!?qPjxlu@Do=g8xB*Q28HXUkvl1VXeV)IexIiPxlAZnw|_UXkskl?k^CM03AtH_2GcPSW#j$Rek+LB5o!QRJkr1=kMeJU7DLDd6+XN1OT7o){$n4sJjeIhrJfs3D^zvltLiJ2Xyw~q?iy_59Bfn{YvdS8GHszEZ(;3P{W00k={*#brQLIp?a4i5z1H26cF!NZLsur%Chk_}aFa02QX+G@vC0=5B=fL2z%;&zix`**Ua>eiKkPO*$M`I-g%LWg_{q<fyab&m@*6>NcrQ0c-eLVv8{*+ZuV+IAo*njEVk#S>!|3IfisWjk>MMCDpn!C4`9Qb{ZYth<Qc|LLEN|=9!o#Xr>GRA{tgpL=*?_a;hHn&LF~kzRx|0ylKvw2O9?zwJMI9d*pScJ(+CY3~*&_`QSoKu|YzDeS?C}b{0xuOr-p|kXAG7F6CR1khD5@H_orMq$T0$Z|U|@r;f8+p`eJ5FBKpxFwtZ66X+}lJ*H6O^!*eNY_u2V0VsU?o~G*PCdwH^~~7zFCYICYt;s)kGICWX5vQFx;{;V@D<SS@>{Wxd2a$Emz9c-VODkA3V~?8@mrWubq#T8fOfa7JUk(@K6XD2;7}^<pHPZ+Pg@9h2gTOqP81cZ`;?J7ZPBhuL(>od7+!S5?+h?nnxXaE`aNfNC_Q^EyoMRzr%o&Dc)?<Iw2+(ZD;x*B_KVsE<b-p%czK5dWnKc&q99A&r3zkM1-E*Ah=DLH%Q0RxVbwp(3eKSem5&9>0KAKk)XBjz%8_up0BX)?(jkLBBuPQND|@=8x|?KgL|Ub%n)TGKg`LPd!>E&J5Gj47-e5x9tW={3+^{eW6(MRQ)zYuTFUeT=g3;f3-}a_a^>3jPF(vIVOs2U5`YuyfAeaL)5D4k}>Pho%^?yc&l%DzxRQ0YK;HU1i4-N?>qV{xR&s&SY}3=<QYXAt;)${*(+v_st9$qp>Om8cA9A&hr(-0#Z04Aac2*nO(n$C!Ns{Mu^i<7=#abt9Ruwu;6Zm6k`4C<-T{WS8cV3oI$wP+7M^{iy>N|YeM!G=QmEl?F>@m@+Z=9bYWNrB_HADqUb5j9))MOW9xdN*YY+22nr1gJ4J?6fVX2l(TZpyUaZ^yG41~Bj4fuQ-IGV~sRF9>zZ#aDi!^ds!;(_|1-BGWU5ntJP@EKC%^3llIl64J$!;RL*XgaEoIdTm-Y8bJ81n={a7kt`>{;(8{y6KU8`9K`SZRK*upZ3jSx#M)74)H-fER$gtzzRlk1^5N)k-mVDTEK`Fpg|E2u5HLu;h6?`?N(q4>#Kf#!sTm7fFAjAj|1z?n}-a%u?9!|$~9S;R?*>NF95l_)K&O?wPm+l|H!@kk+J;IAHIB*=+Vli@ciZ9E6d#3$=U0RUpa4r9$Eb}@)1@{)M+<GkyMy${zDieP*HiJ6=)EzS=84Hjz;A=ic;^RMQb0uUJ6hJeFQnrFj`VPH>ZgDXxS9tME<A^*`w>@nERKy_*@)<asf}LG5gv<8IlF(-@bYJ^n9q!p(%gB6YEZdz6zPWvQUw)T5laJ3<}DQq!)!+$G`ucM8j~6z^MdpaXG`s8x{gwWN$396%edSjzD2d+TtVvs*<i$y9xEXk0z`6NO=}GzGVs+Iw=#aY%9WFTl+wgoBloH-Q+%H9e^R^IQ>DrIAPx=Z4z;CmTgi{eQkY<%yu6Nn`;MU1Mg?Xs?XTc!{XSYuesoQ_fd0iT;p!@Atr<+)4pA*vTY_;zipl;w=ItrJutSkzs*JEG~~&FM%Fl{3IxkphB2rFFdF{D;K?p2qi3NdV1SsU-{0kv#e_S2l2}pa4t4~}&u|^4zz^1O5%ETuc3t>`F&m<meG*<pNma<+tr1k#NenV^Y@MvdP`63bjF!cjQUEQQ?9PsQU3xEP%1$y_q#DXf%eK~&i2_U2hXu{5y#o;u-*)?~=xJ|i%kV)p=E9Yah(q&30subj=~pp44vyKkYg~z{Zrt;qt0?-NeB1Rqr)~>meJP{emeRJ49p-MfD07LfLzf#*!$$A<IY_GFrXekJYGfG_Hr@d&^#dW%7sAf3PgwAT)?e-qy!$>TUF;EJ^}luvHCXcqAKu<0yi*pU@1bNgm9zVwQ_9X&v`#t&neX8Kxa!xrD%Wv|tUOXhvM7{RD`eN?KG3zX9aO9>>Joqpl^mv;ACQ3I8$ju>9!Nb1_!&NwS_%AYbHmms02hMyLP*R8+<o-Sf@-&Ktco<vAEXh5sPHg|4i=AQsa$7ElRGWVHC1hm_9-yHlT45LtLcsb9je?!*9dJD54~7C6n+$Hc}8o@g)~yHd9FKsCaiA!{$wzEIe77b80C6|zh4Yqevscsr@A;Z8V=D;qo26J?`l2U?`o=;1YyNNp?TL<6u)6Xqiud*b2+2haz<TS@7tQnLnS^kGH%N){t->AKVZ}_Y^=bXAHBy1>Y1_m>dmd4nw7<=`B0(-89q!{o1=avBFkURhK~=Lm{s$=5!Sd~Dj}X@x-@@`UU(81WSq-mQ=XRWf$QiuDDwowtMy}fw;0{mA*yCxb?;u?b10*5ai6Q(O`}ETZ;cIW6S%F|YyHB)774lrU`?bZPrD{nSDyDer0aTt<&$GP7j+%cl26bI){k{fs_W1Sj6lk%7Dt>dOaJDP6@yij;XIlKxC5A+Xi-!}^g22T;OW=f^L{df>7T}cOH}g+U$+e9iaH;=N_TI|qoo;mZ%tKIEUcoYSFbP5j!!G1+V_2+S@IcI(IF0^60~nn)#y);x#E(}155%P9eTZ=#s_<Ue%x=OK$J;HWE?0%Nb2=^%v%x75W$GG0gCnQJmFGYpJWN*xvtvO^Dq%Z!&OV}MZFrh)^0Gi;Ve*(2>eeKn8lY_EX-Zie%94sTVrGcZw{CzgzWJb@|X4W&+dQiI!dzJ49~bxLc#(W-~vox5D0C=6INnVAn41gY+rh~uLEzicW{V%^q>2W4+q|(z5kSHO|;x)%c;sVsmk>TGP0&U+U445Eg1%F1CNCXF`RH!A^Hg=0~KT|*iKk10`8CO%}}EpAzy~{F>rue|Mhj3JF<W57marMpwYK{&lYAbzNDjP3;TwxUZwFYj;42l%>Sef{<iP<@84FretB>IuOL~_RsCPi-+JhZ^)itw*HBS>@7;mF55mm}2sfNT$<wQ4-1D-@WCgv$E1c-@Bkz~^=ZBPcQ-(E>Y5U<c4`-zca3hBK4pi64btKaOfHoS&DO$)$ej}sAGL!CZt(0`3vdW6$lkyIbFGe~CMvlcOs-o0v520GDl(!XSZ4~O(*Kxv2#Cb*NO#w0;hzn+rEV{U3tK^y$G}}NIeW&KoZ4?4!?7@+l`cZLXwyRF#NogIi!p@pvNwOG2MDc-tgJ&WlofcWAz_K+sRW+4HZyXbJb^j)g*1hU2A84JO;=aVc+M>P=zbWd=5lJBO4j2v*JEf@}*0MD&W_$e0hocrheY+^%QK4DEY6<6Y_7B+bY@O0S(e7%j+&3FqFI7K59H1A)1yX!$xy5>;2X;M-2SS)c&E{%TMqCG-0w?-<_Kqx%=Wz;xDWK?vsSF>>sxQK2sEWD+uMlCB;v%>#+%CgKcGPov`iJ|5dm^aDuyLT68U1u_+*821&1kAq-x)U4)D7=1giU^dZCKOb*6ws#B3<YrS^PVBHR<}}s*FLZ7GuYlRHcZtHM5<bd{4qmHSjP_i5KqIBzW??8!uf^7ieC01vNby9T~B<Vztp!p_9rH!*h6C3CGuhoydjK@)^BiHX!GIpThs(YaTwVik{c7Z)@xTg;y=3u+$Xa-T}w=4fPC3IHwU$;0Pzc0_;XW!Pba@psIqWib-axoa#2;cb4q?Efob{>@s%zqU}~cx42aWckXiA67IjHb(#<(wFY`|n>$8&Rh{*(+@*|r)wBOwTK(8k$=#gq4uuLG)9z5sUBL0%%enJF?t1Rk(!@m71Fh7v`OsO^*=%yhn(pQxjYZR1nl)B+H~ZYSth?E}u`)C_6Mwc;c2{KLC^lM6*IL_M+q~V1yPKH&t<~MD(Qa4XUDCjJDe$gXomt_%aczy8dWRbC7FHO^G_1jIQ{`P@ktEz&p?Cd-QR!VFl?DL2I^l0vQv0{tR(o&$)^98KetTMWS3Yc^@87J7@4wx?<h$4sjezc4^!+zc^&NJ=J=!<beXoYxsqnkW5O%KoZg%?)rQhq=inZSbrW)1XB~{c)K37BBrT}~spJ=N9Z?N4~?k$ZHS`B#fWj%97{e7)scD>1+%D|h$*tk%)W$auCzCI8IuJ2F@zUq00Qt*N)q6xHZ9HSV##HK%@9K439jRoN~q`h-R`1%;lCE;z3(_RyvTRV%wR|7e#!hf^KY?OsJM{B7I?+~<i<`ZqT;crLrTdKorD{HO~uff+<Af8{#Bp|<~_dEX&2WA@<'
_FAST_RETAINED_MOE_SHA='e850f84a2f065e3542254bf7e1c3c59c007353ae3fe7d6b321ea3d12a3f8fe07'


def _fast_plan(module,top,moe,warm):
    import sys
    deps=_fast_dependencies(module,top,moe)
    functions=tuple(f for _,f in deps)
    if not all(type(f) is _FastFunctionType for f in functions):return None
    orig=functions[0]
    if orig.__globals__ is not module or orig.__qualname__!="_run_mega_routed":return None
    defaults=orig.__kwdefaults__
    if (orig.__defaults__ is not None or type(defaults) is not dict or len(defaults)!=1
            or "router_logits" not in defaults or defaults["router_logits"] is not None):return None
    versions=_fast_bound.get(functions)
    if versions is not None:
        for saved,result in versions:
            if all(f.__code__ is c for f,c in zip(functions,saved)):return result
    if not warm:return None
    snapshot=tuple(f.__code__ for f in functions)
    code={}
    for (filename,f),c in zip(deps,snapshot):
        if f.__globals__.get("__file__") is None:return None
        if filename not in code:
            path=_GPath(f.__globals__["__file__"])
            data=path.read_bytes()
            if _gate_hash(data)!=_FAST_SOURCE[filename]:return None
            if filename=="mega_moe.py":
                if f is not orig:return None
                import base64,zlib
                data=zlib.decompress(base64.b85decode(_FAST_RETAINED_MOE_B85))
                if _gate_hash(data)!=_FAST_RETAINED_MOE_SHA:return None
            code[filename]=compile(data,c.co_filename,"exec",dont_inherit=True,optimize=sys.flags.optimize)
        if _fast_code(code[filename],f.__qualname__)!=c:return None
    local={}
    exec(compile(_FAST_TAIL,"<GM05 verified routed tail>","exec"),module,local)
    result=(orig,local["_actual_tail"])
    # Readers observe immutable tuples. Serialize publication by concurrent warm callers.
    with _fast_binding_lock:
        live=_fast_dependencies(module,top,moe)
        if len(live)!=len(deps) or any(now is not f or now.__code__ is not c
            for (_,now),f,c in zip(live,functions,snapshot)):return None
        versions=_fast_bound.get(functions,())
        for saved,existing in versions:
            if all(a is b for a,b in zip(snapshot,saved)):return existing
        _fast_bound[functions]=((snapshot,result),)+versions
    return result


def _fast_policy(moe,x,top):
    import sglang.kernels.fused_op as fused
    if not _gate_supported(moe,x):return False
    k=moe.topk;c=k.topk_config
    if (not top._is_hcu or not (top._is_hip or top._is_cuda) or top._is_xpu or top._is_cpu or top._use_aiter
            or not top.get_moe_a2a_backend().is_megamoe() or k.enable_waterfill or k.waterfill_balancer is not None
            or top.has_per_rank_fused_shared_slots(c.num_fused_shared_experts) or c.num_fused_shared_experts
            or top._simulated_expert_balance
            or "forward" in k.__dict__ or getattr(moe.gate,"_compiled_call_impl",None) is not None
            or getattr(k,"_compiled_call_impl",None) is not None or getattr(k.forward,"__func__",None) is not fused.BaseFusedOp.forward
            or getattr(k._forward_method,"__func__",None) is not top.TopK.forward_cuda
            or getattr(k._forward_method,"__self__",None) is not k
            or fused._trace_enabled or fused.get_fused_op_backend() is not None or getattr(k.forward,"_debug_kernel_wrapped",False)
            or k.layer_id!=moe.layer_id):
        return False
    if c.output_format is None:
        r=top.get_moe_runner_backend()
        if (r.is_triton_kernels() or r.is_experimental_sgl_trtllm() or r.is_flashinfer_trtllm()
                or (r.is_flashinfer_mxfp4() and not k.is_fp4_experts)):return False
    return True


def _fast_owner_stream(x,state):
    import torch
    device=x.device
    if (device.type!="cuda" or device.index is None or state.get("owner_device")!=device.index
            or torch.cuda.current_device()!=device.index or state["arena"].device!=device):
        return None
    # Query the current stream on the actual current device, after the outer
    # forward_mega_moe has selected any overlap stream. Stream zero alone is
    # not a device identifier.
    current=torch.cuda.current_stream()
    if current.device!=device or state.get("owner_stream")!=int(current.cuda_stream):
        return None
    return current


def _fast_prepare(moe,x,spec,state,stream):
    import torch
    cfg=spec["router_gate"];warm=bool(spec.get("allow_library_load",False))
    owner=_lut_scratch(x,stream,state["buf"].num_max_tokens_per_rank,cfg,warm)
    packed,asset=_pack34_weight(moe,moe.gate.weight,stream,cfg,warm)
    if warm:_pack34_record(spec,cfg,asset)
    return cfg,stream,owner,packed,asset


def _fast_select(moe,x,top,valid,info,assets):
    import torch
    cfg,stream,owner,packed,asset=assets
    c=moe.topk.topk_config
    # This is the allocation context around select_experts in TopK.forward_cuda.
    # Only the native-shaped route outputs and original post-process enter it.
    c.torch_native=False
    with top.use_symmetric_memory(top.get_parallel().tp_group,disabled=not top.is_allocation_symmetric()):
        current=torch.cuda.current_stream()
        if current.device!=x.device or int(current.cuda_stream)!=int(stream.cuda_stream):
            raise RuntimeError("Symmetric-memory scope changed the admitted Gate owner device/stream")
        ids=torch.empty((len(x),6),dtype=torch.int32,device=x.device)
        weights=torch.empty((len(x),6),dtype=torch.float32,device=x.device)
        status=owner["launch"](x.data_ptr(),packed.data_ptr(),c.correction_bias.data_ptr(),
            owner["scores"].data_ptr(),owner["counters"].data_ptr(),weights.data_ptr(),ids.data_ptr(),
            None,None,None,0,None,0,len(x),cfg["variant"],stream.cuda_stream,owner["table"].data_ptr())
        if status:raise RuntimeError(f"Packed Gate launch failed ({status})")
        ids,weights,recorder_ids=top._post_process_topk_ids(topk_ids=ids,topk_weights=weights,topk_config=c,
            router_logits=None,layer_id=moe.topk.layer_id,num_token_non_padded=valid,expert_location_dispatch_info=info,
            padded_rows_masked=top._fused_gate_masks_padded_rows(c.scoring_func),deepep_ids_finalized=False)
        if recorder_ids is not None:
            top.get_global_expert_distribution_recorder().on_select_experts(topk_ids=recorder_ids)
    return ids,weights


def _fast_record_native(moe,x,spec,buf,why):
    if not spec.get("record_visits",True):return
    def typename(obj):
        return type(obj).__module__+"."+type(obj).__qualname__
    details=dict(reason=why,model=typename(moe),gate=typename(moe.gate),
        is_v4=moe.is_deepseek_v4,is_hash=moe.is_hash,is_nextn=moe.is_nextn,
        num_hash_layers=getattr(moe.config,"num_hash_layers",0),
        tiny_limit=moe.gate.tiny_router_gemm_max_tokens,rows=len(x),
        capacity=None if buf is None else buf.num_max_tokens_per_rank)
    _gate_rows.append((int(moe.layer_id),len(x),"hash" if moe.is_hash else "native",None,details))


@contextmanager
def _fast_scope(module,moe,x,spec,state,direct_stripe=None):
    import sglang.srt.layers.moe.topk as top
    cfg=spec.get("router_gate")
    if not cfg:
        yield
        return
    buf=state.get("buf")
    plan=None
    why=None
    if buf is None or not 0<len(x)<=buf.num_max_tokens_per_rank:why="invalid_scope"
    elif cfg.get("backend")!="hip-lut" or cfg.get("variant")!=38:why="unsupported_backend"
    elif moe.is_hash:why="hash"
    elif moe.is_nextn:why="nextn"
    elif len(x)<=moe.gate.tiny_router_gemm_max_tokens:why="tiny"
    elif not _fast_policy(moe,x,top):why="unsupported"
    else:
        plan=_fast_plan(module,top,moe,bool(spec.get("allow_library_load",False)))
        if plan is None:why="unverified_dispatch"
        elif not _fast_lock.acquire(blocking=False):why="busy"
    if why is not None:
        _fast_record_native(moe,x,spec,buf,why)
        yield
        return
    original,tail=plan
    token=None;entered=False;ticket=object()
    def one(actual,hidden,forward_batch,input_ids_global,num_tokens,*,router_logits=None):
        nonlocal entered
        if _fast_owner.get() is not ticket or actual is not moe or hidden is not x:
            return original(actual,hidden,forward_batch,input_ids_global,num_tokens,router_logits=router_logits)
        if entered or num_tokens!=len(x):raise RuntimeError("Unexpected repeated or mismatched single routed call")
        entered=True
        # FF2 owns any previously computed logits. Route them through the
        # retained implementation. Preserve its observer when M1 capture is on.
        if router_logits is not None or module["_replay"].enabled("M1-capture"):
            why="native_precomputed_router" if router_logits is not None else "native_route_capture"
            _fast_record_native(moe,x,spec,buf,why)
            return original(actual,hidden,forward_batch,input_ids_global,num_tokens,router_logits=router_logits)
        # The precursor is static by admission; init_new can still return None
        # if no expert metadata was published, and the native path handles it.
        stream=_fast_owner_stream(x,state)
        if stream is None:
            _fast_record_native(moe,x,spec,buf,"unsupported_owner_device_stream")
            return original(actual,hidden,forward_batch,input_ids_global,num_tokens,router_logits=router_logits)
        info=module["ExpertLocationDispatchInfo"].init_new(layer_id=moe.layer_id)
        # Match select_experts at the point where the actual placement is known.
        # Keep the model preference live; it requests packing only on supported routes.
        c=moe.topk.topk_config
        routing_overridden=(top.envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
                            or top.envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
                            or top._simulated_expert_balance)
        if routing_overridden:
            _fast_record_native(moe,x,spec,buf,"native_routing_override")
            return original(actual,hidden,forward_batch,input_ids_global,num_tokens,router_logits=router_logits)
        if top._fused_gate_emits_packed_ids(c.scoring_func,c.num_fused_shared_experts,
                                            info,routing_overridden,c.fused_gate_packed_ids):
            _fast_record_native(moe,x,spec,buf,"native_packed_output")
            return original(actual,hidden,forward_batch,input_ids_global,num_tokens,router_logits=router_logits)
        if info is None or info.ep_dispatch_algorithm!="static":
            _fast_record_native(moe,x,spec,buf,"unverified_static_placement")
            return original(actual,hidden,forward_batch,input_ids_global,num_tokens,router_logits=router_logits)
        valid=forward_batch.moe_num_token_non_padded() if forward_batch is not None else None
        import torch
        with torch.cuda.device(x.device):
            assets=_fast_prepare(moe,x,spec,state,stream)
            direct=_direct41_try(state,moe,x,top,valid,info,assets,direct_stripe,spec)
            if direct is None:
                ids,weights=_fast_select(moe,x,top,valid,info,assets)
            else:
                ids,weights=direct
        # The installed C1 transform observes final physical IDs and weights
        # before the expert tail, including its own RID and capture policy.
        from module_scope_c1_entry import capture_experts
        capture_experts(moe,ids,weights,forward_batch)
        if spec.get("record_visits",True):
            _gate_rows.append((int(moe.layer_id),len(x),"gate",cfg["sha256"],
                (cfg["backend"],cfg["variant"],cfg["table_sha256"],cfg["hip_source_sha256"],
                 None,cfg["sha256"],assets[-1],"direct41-preP3-audit" if (state.get("_direct41") is not None and state["_direct41"].flight is not None) else "fast-native-post")))
        return tail(moe,x,ids,weights,num_tokens)
    try:
        if module["_run_mega_routed"] is not original:raise RuntimeError("Unexpected concurrent routed override")
        token=_fast_owner.set(ticket)
        module["_run_mega_routed"]=one
        yield
        if not entered:raise RuntimeError("Scoped route never reached the expected parent")
    finally:
        if token is not None:
            module["_run_mega_routed"]=original
            _fast_owner.reset(token)
        _fast_lock.release()


"""Service append: verified P3 generation to privately owned normal I32 tables."""
_D41_P3_SOURCE='6292b01ce6ed7c449f073c17d9d6b0eb51f346e6e6b2999b59a78704f5441bcd'
_D41_P3_POLICY='efef98cdedc5e4ce5af400fd1e8d2c9b5a1c14249f1ffd5685f6e1b0c264c4db'


def _d41_p3_signature(policy,layer,length,context,arm):
    k=str(int(layer));topology=tuple(policy['topology'][k]);mapping=tuple(policy['physical_mapping'][k])
    record=policy['by_layer'][k]
    targets=tuple(tuple(v) for v in record['source_bucket_targets'])
    if (len(topology)!=8 or len(mapping)!=384 or
        any(type(v)is not int or not 0<=v<384 for v in topology+mapping)):
        raise RuntimeError('Malformed P3 placement')
    return topology,mapping,targets,bool(record['enabled']),str(arm)


def _d41_p3_table(policy,layer,length,context,rank,arm):
    """Pure CPU transcription of pinned fullslot implementation L206-L226."""
    signature=_d41_p3_signature(policy,layer,length,context,arm)
    topology,mapping,targets,enabled,_=signature
    if not 0<=rank<8:raise RuntimeError('Malformed P3 rank')
    table=[e//48*49+e%48 for e in range(384)]*16
    if arm!='C' and (arm=='D' or enabled):
        for source,bucket,expert,target in targets:
            if not (all(type(v)is int for v in (source,bucket,expert,target)) and 0<=source<8 and 0<=bucket<16 and 0<=expert<384 and 0<=target<8):
                raise RuntimeError('Malformed P3 target')
            if source==rank:
                if topology[target]!=expert:raise RuntimeError('P3 replica target differs')
                table[bucket*384+expert]=target*49+48
    expanded=tuple(mapping[e] for r in range(8) for e in (*range(r*48,(r+1)*48),topology[r]))
    if any(expanded[v]!=mapping[i%384] for i,v in enumerate(table)):raise RuntimeError('P3 changes logical expert')
    return table,signature


def _d41_p3_nested_code(code,qualname):
    """Follow unique real CodeType children; <locals> is a qualname marker."""
    from types import CodeType
    if type(code) is not CodeType or not isinstance(qualname,str):return None
    parts=qualname.split('.')
    if not parts or any(not name for name in parts):return None
    for index,name in enumerate(parts):
        if name=='<locals>':
            if index==0 or index==len(parts)-1 or parts[index-1]=='<locals>':return None
            continue
        hits=[child for child in code.co_consts if type(child) is CodeType and child.co_name==name]
        if len(hits)!=1:return None
        code=hits[0]
    return code


class _Direct41P3:
    """No public external inference tensor is admitted solely by its address."""
    _names=('resident','policies','base','request_length','route_scope','release_once','implementation','install')

    def __init__(self,controller):
        self.controller=controller;self.modules={};self.bindings={};self.pool={};self.pool_bytes=0
        self.max_bytes=8*1024*1024 # hard bound; unique normal-I32 content only

    @staticmethod
    def _functions(owner):
        import contextlib,inspect
        result=[]
        for name in _Direct41P3._names:
            public=getattr(owner,name);fn=public
            if name in ('implementation','install'):
                fn=getattr(public,'__wrapped__',None)
                if fn is None or public.__code__ is not contextlib.contextmanager(lambda:None).__code__:
                    raise RuntimeError('Unrecognized P3 contextmanager wrapper')
                if inspect.getclosurevars(public).nonlocals.get('func') is not fn:raise RuntimeError('P3 wrapper closure differs')
            if type(fn)is not _FastFunctionType or fn.__globals__ is not vars(owner):raise RuntimeError('Unrecognized P3 function globals')
            result.append((name,public,public.__code__,fn,fn.__code__))
        return tuple(result)

    def _module(self,owner,warm):
        import sys
        record=self.modules.get(id(owner))
        if record is None:
            functions=self._functions(owner)
        if record is not None:
            # Recheck live objects and code every time. The immutable code tree
            # and wrapper identities were established by the original cold checks.
            import contextlib
            ns=vars(owner)
            if contextlib.contextmanager is not record[9] or contextlib.contextmanager.__code__ is not record[10]:
                raise RuntimeError('P3 contextmanager factory changed')
            identical=(len(record[1])==len(_Direct41P3._names))
            for key,old in zip(_Direct41P3._names,record[1]):
                name,public,code,fn,fcode=old
                if (key!=name or getattr(owner,key) is not public or public.__code__ is not code or
                    type(fn)is not _FastFunctionType or fn.__code__ is not fcode or fn.__globals__ is not ns):
                    identical=False
                    break
                if key in ('implementation','install'):
                    if (getattr(public,'__wrapped__',None) is not fn or
                        public.__closure__[code.co_freevars.index('func')].cell_contents is not fn):
                        raise RuntimeError('P3 wrapper binding changed')
            if (record[0] is not owner or not identical or owner._source_sha!=_D41_P3_SOURCE or
                owner._plans is not record[3] or owner._tables is not record[4] or owner._base is not record[5] or
                owner._base._cache is not record[6] or owner.ROOT!=record[7]):raise RuntimeError('P3 module/cache generation changed')
            return record
        if not warm:return None
        source=Path(owner.__file__).read_bytes()
        if _gate_hash(source)!=_D41_P3_SOURCE or owner._source_sha!=_D41_P3_SOURCE:raise RuntimeError('P3 source differs')
        code=compile(source,str(owner.__file__),'exec',dont_inherit=True,optimize=sys.flags.optimize)
        for _,_,_,fn,current in functions:
            if _fast_code(code,fn.__qualname__)!=current:raise RuntimeError('P3 live code differs from pinned source')
        # Current protocol recognition already instantiated the actual resident helper.
        if owner._base is None:raise RuntimeError('P3 resident helper not initialized')
        record=(owner,functions,code,owner._plans,owner._tables,owner._base,owner._base._cache,owner.ROOT)
        import contextlib
        record+=(_d41_p3_nested_code(code,'implementation.<locals>.run'),contextlib.contextmanager,contextlib.contextmanager.__code__)
        self.modules[id(owner)]=record
        if not getattr(self,'_confirmed_guard',False):
            import os
            self._confirmed_guard=True
            print('ASTRA_GUARD_V2',os.getpid(),flush=True)
        return record

    def _facts(self,moe,bundle,warm):
        import inspect
        stripe,owner,plan,replica,leaf,batch=bundle
        module=self._module(owner,warm)
        if module is None:return None
        if plan.get('policy_sha256')!=_D41_P3_POLICY:raise RuntimeError('Unrecognized P3 policy')
        policy=owner._plans.get(_D41_P3_POLICY)
        if policy is None or owner.policies(plan) is not policy:raise RuntimeError('P3 policy cache identity differs')
        if warm:
            blob=(owner.ROOT/plan['policy_file']).read_bytes()
            if _gate_hash(blob)!=_D41_P3_POLICY or json.loads(blob)!=policy:raise RuntimeError('P3 cached policy differs from hashed file')
        layer=int(moe.layer_id);length,context=owner.route_scope(policy,batch,layer);arm=plan['arm']
        topology=tuple(policy['topology'][str(layer)]);weights=moe.experts.mega_l1_weights[0]
        resident_key=(layer,topology,weights.data_ptr())
        route_key=(resident_key,_D41_P3_POLICY,length,context,'identity' if arm=='C' else arm)
        if (owner._base._cache.get(resident_key) is not replica or replica.experts is not moe.experts or
            owner._tables.get(route_key) is not stripe):raise RuntimeError('P3 resident or route-cache identity differs')
        if type(leaf)is not _FastFunctionType or leaf.__globals__ is not vars(owner):raise RuntimeError('Unrecognized P3 leaf')
        closure={name:cell.cell_contents for name,cell in zip(leaf.__code__.co_freevars,leaf.__closure__ or ())}
        if (leaf.__qualname__!='implementation.<locals>.run' or
            module[8]!=leaf.__code__ or
            closure.get('table') is not stripe or closure.get('replica') is not replica):raise RuntimeError('P3 leaf/code/closure differs')
        if warm:table,signature=_d41_p3_table(policy,layer,length,context,int(self.controller.state['arg'].rank),arm)
        else:table=None;signature=_d41_p3_signature(policy,layer,length,context,arm)
        generation=(id(owner),route_key,id(stripe))
        # Include CPU policy contents, live closure and expert tensor generation, not pointers alone.
        facts=(policy,signature,leaf.__code__,weights,weights.data_ptr(),self.controller.asset_version(weights),replica,
               stripe,stripe.data_ptr(),stripe.element_size(),self.controller.asset_version(stripe),tuple(stripe.shape),stripe.dtype,stripe.device)
        return generation,table,facts

    def get(self,moe,bundle,warm):
        import struct,torch
        stripe=bundle[0]
        if (stripe.dtype not in (torch.int32,torch.int64) or tuple(stripe.shape)!=(16,384) or
            not stripe.is_contiguous() or stripe.device!=self.controller.rawbuf.device):raise RuntimeError('P3 table ABI differs')
        facts=self._facts(moe,bundle,warm)
        if facts is None:return None
        key,expected,generation=facts;registered=self.bindings.get(key)
        if registered is not None:
            old,owned,version,ptr=registered
            if (any(old[i] is not generation[i] for i in (0,2,3,6,7)) or
                any(old[i]!=generation[i] for i in (1,4,5,8,9,10,11,12,13)) or
                self.controller.asset_version(owned)!=version or owned.data_ptr()!=ptr):raise RuntimeError('P3 bound generation changed')
            return owned
        if not warm:return None
        # CPU content check of the actual original table precedes owned-copy publication.
        if stripe.cpu().reshape(-1).tolist()!=expected:raise RuntimeError('Actual P3 table differs from reconstructed policy')
        digest=_gate_hash(struct.pack('<6144i',*expected));certificate=self.pool.get(digest)
        if certificate is not None:
            owned,version,ptr=certificate
            if self.controller.asset_version(owned)!=version or owned.data_ptr()!=ptr:
                raise RuntimeError('P3 pooled owned-copy creation certificate changed')
        else:
            if self.pool_bytes+24576>self.max_bytes:raise RuntimeError('P3 private-table memory cap')
            with torch.inference_mode(False):
                owned=torch.tensor(expected,dtype=torch.int32,device=stripe.device).reshape(16,384)
            if owned.is_inference() or self.controller.asset_version(owned) is None:raise RuntimeError('P3 private copy must be normal versioned tensor')
            version=self.controller.asset_version(owned);ptr=owned.data_ptr()
            self.pool[digest]=(owned,version,ptr);self.pool_bytes+=24576
        # Never grant a new source generation a fresh certificate for an existing copy.
        self.bindings[key]=(generation,owned,version,ptr)
        return owned


"""Appended service controller. Definition-only until explicit arm_direct41()."""

_D41_TASK_SCHEMA=dict(name='gm05-direct-tail-v1',words=2053,control_offset_words=2050,control_words=3)

def _d41_task_schema(spec,lib):
    if spec.get('task_state_schema')!=_D41_TASK_SCHEMA:raise RuntimeError('Explicit 2053-word direct TaskState schema required')
    for name,want in (('task_state_words',2053),('task_state_control_offset_words',2050),('task_state_control_words',3)):
        fn=getattr(lib,name);fn.argtypes=[];fn.restype=ct.c_int
        if fn()!=want:raise RuntimeError(('Incompatible direct TaskState schema',name,want))
    return 2053



class Direct41DrainRequired(RuntimeError):pass


class _D41DeviceEpoch(ct.Structure):
    _fields_=[(n,ct.c_void_p) for n in ('header','old_error','offsets','control')]+[(n,ct.c_int) for n in ('previous','current','max_rows','reserved')]


class _D41HostEpoch(ct.Structure):
    _fields_=[('d',_D41DeviceEpoch),('context',ct.c_void_p),('stream',ct.c_void_p),('device',ct.c_int),('reserved',ct.c_int)]


assert ct.sizeof(_D41DeviceEpoch)==48 and ct.sizeof(_D41HostEpoch)==72


def _d41_function(path,digest,source,source_digest,hsaco,name,argtypes):
    """Actual on-disk source/ELF/HSACO plus executable process mapping, warm only."""
    import os
    p=Path(path);s=Path(source)
    for value in (digest,source_digest,hsaco):_gate_digest(value)
    if _gate_hash(s.read_bytes())!=source_digest:raise RuntimeError('direct41 source identity differs')
    with p.open('rb') as f:
        st=os.fstat(f.fileno());image=f.read()
    if _gate_hash(image)!=digest or _pack34_hsaco(image)!=hsaco:raise RuntimeError('direct41 ELF/HSACO differs')
    lib=ct.CDLL(str(p));fn=getattr(lib,name);fn.argtypes=argtypes;fn.restype=ct.c_int
    addr=ct.cast(fn,ct.c_void_p).value;dev=f'{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}'
    maps=[l.split() for l in Path('/proc/self/maps').read_text().splitlines()]
    if not any(len(r)>=5 and r[3]==dev and r[4]==str(st.st_ino) and 'x' in r[1] and
               int(r[0].split('-')[0],16)<=addr<int(r[0].split('-')[1],16) for r in maps):
        raise RuntimeError('direct41 host entry absent from verified executable mapping')
    now=p.stat()
    if (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)!=(now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns):
        raise RuntimeError('direct41 artifact changed during load')
    return lib,fn


def _d41_callback():
    import sys
    import module_scope_c1_entry as m
    fn=m.capture_experts
    if type(fn) is not _FastFunctionType or fn.__globals__ is not vars(m):raise RuntimeError('Unrecognized live C1 callback')
    data=Path(m.__file__).read_bytes()
    code=compile(data,fn.__code__.co_filename,'exec',dont_inherit=True,optimize=sys.flags.optimize)
    if _fast_code(code,fn.__qualname__)!=fn.__code__:raise RuntimeError('C1 loaded code differs from actual source')
    return fn,_gate_hash(data)


class _Direct41Controller:
    def __init__(self,state,spec):
        import os,threading,torch
        d=spec['direct41'];cfg=spec['router_gate']
        if cfg['backend']!='hip-lut' or cfg['variant']!=38 or d.get('direct_variant')!=41:raise RuntimeError('direct entry41 requires explicit dedce baseline variant38')
        if d['consumer_source_sha256']!='ae0cbf7a0835a7f9269f2aee473364aaf69922318ec7cf7ba732f20ef09612e5':raise RuntimeError('Wrong checked GM05 source')
        if cfg['hip_source_sha256']!='a2d5e6076630ed32e0afe88ea585087dabdfe6df2c7b8878ac9fcc11d5a7f798':raise RuntimeError('Wrong direct41 Gate source')
        self.state=state;self.buf=state['buf'];self.arena=state['arena'];self.task=state['task_state']
        self.errors=state['errors'];self.offsets=state['buffers']['offsets'];self.rawbuf=self.buf.buffer;self.handle=self.buf.handle
        self.pid=os.getpid();self.thread=threading.get_ident();self.device=state['owner_device'];self.stream=state['owner_stream']
        self.lib=state['lib'];self.key=(state['library_path'],state['sha'])
        if self.key!=(str(Path(spec['file'])),spec['sha256']):raise RuntimeError('direct41 owner library not current')
        self.hip=ct.CDLL('libamdhip64.so');self.hip.hipCtxGetCurrent.argtypes=[ct.POINTER(ct.c_void_p)];self.hip.hipCtxGetCurrent.restype=ct.c_int
        self.context=self._context()
        P=ct.c_void_p;I=ct.c_int
        common=(spec['file'],spec['sha256'],d['consumer_source_file'],d['consumer_source_sha256'],d['consumer_hsaco_sha256'])
        self.moe_lib,self.bind=_d41_function(*common,'bind_direct41_epoch',[P,P,P,I,I,I,P,P,ct.POINTER(_D41HostEpoch)])
        _,self.consume=_d41_function(*common,'launch_moe_direct41_epoch',[ct.POINTER(Args),ct.POINTER(RawInput30),I,I,P,ct.POINTER(I),ct.c_uint64,ct.c_uint64])
        _,self.unbind=_d41_function(*common,'unbind_direct41_control',[P,P])
        self.gate_lib,self.gate=_d41_function(cfg['library_path'],cfg['sha256'],d['gate_source_file'],cfg['hip_source_sha256'],cfg['hsaco_sha256'],
            'launch_mega_gate_direct41_epoch_lut',[P]*10+[I,P,I,I,I,P,P,P,I,P,ct.POINTER(_D41HostEpoch)])
        self.callback,self.callback_sha256=_d41_callback()
        if spec['task_state_schema']['library_words']!=2053 or _d41_task_schema(spec,self.lib)!=2053 or self.task.dtype!=torch.int32 or self.task.numel()!=2053 or not self.task.is_contiguous():raise RuntimeError('Wrong direct TaskState allocation')
        self.control=self.task[2050:2053]
        if self.control.data_ptr()!=self.task.data_ptr()+2050*4 or self.control.numel()!=3:raise RuntimeError('Wrong TaskState tail alias')
        self.counters=torch.zeros((state['arg'].capacity+31)//32,dtype=torch.int32,device=self.rawbuf.device)
        self.p3=_Direct41P3(self);self.metadata_fallbacks=deque(maxlen=256)
        self.assets={};self.pending=[];self.flight=None;self.enabled=False;self.poisoned=False;self.needs_drain=False;self.receipts=[]
        self.gate_key=(cfg['library_path'],cfg['sha256'],cfg['hip_source_sha256'],cfg['hsaco_sha256'])
        self.signature=None;self.lifetime=_Direct41Lifetime(self,spec);self.check()

    def _context(self):
        value=ct.c_void_p()
        rc=self.hip.hipCtxGetCurrent(ct.byref(value))
        if rc:raise RuntimeError(('HIP context query failed',rc))
        # Actual DTK Doctor: API success can represent current context as NULL.
        # Keep that raw identity as numeric0, matching both C++ entry contracts.
        return 0 if value.value is None else int(value.value)

    def unknown(self,reason):
        self.needs_drain=True
        raise Direct41DrainRequired('Close EP8 admission, drain and disarm before '+reason)

    def check(self,check_stream=True):
        import os,threading,torch
        s=self.state;p=self.buf;a=s['arg']
        if self.poisoned or self.needs_drain:raise Direct41DrainRequired('direct41 faulted or unknown generation')
        if (os.getpid()!=self.pid or threading.get_ident()!=self.thread or
            (check_stream and (self._context()!=self.context or torch.cuda.current_device()!=self.device or int(torch.cuda.current_stream().cuda_stream)!=self.stream)) or
            (s['library_path'],s['sha'])!=self.key or s['lib'] is not self.lib or s['buf'] is not p or
            s['task_state'] is not self.task or s['errors'] is not self.errors or s['arena'] is not self.arena or
            s['buffers']['offsets'] is not self.offsets or p.buffer is not self.rawbuf or p.handle is not self.handle):
            self.unknown('owner/context/stream/library/allocation change')
        if self.task.numel()!=2053 or self.control.numel()!=3 or self.control.data_ptr()!=self.task.data_ptr()+2050*4:self.unknown('TaskState 2053-word tail allocation changed')
        base=self.rawbuf.data_ptr();size=self.rawbuf.numel()*self.rawbuf.element_size();spans=[]
        if not(0<=a.rank<8 and p.group.rank()==a.rank and len(p.handle.buffer_ptrs)==8 and int(p.handle.buffer_ptrs[a.rank])==base and a.capacity==p.num_max_tokens_per_rank):
            self.unknown('actual peer mapping mismatch')
        for name,v in zip(('xo','so','io','wo','co'),(p.x,p.x_sf,p.topk_idx,p.topk_weights,p.combine)):
            lo=getattr(a,name);hi=lo+v.numel()*v.element_size()
            if not(0<=lo<hi<=size and v.is_contiguous() and v.device==self.rawbuf.device and v.data_ptr()==base+lo):self.unknown('symmetric field alias')
            spans.append((lo,hi))
        z=sorted(spans)
        if any(b>c for (_,b),(c,_) in zip(z,z[1:])):self.unknown('overlapping symmetric fields')
        if p.topk_idx.dtype!=torch.int64 or p.topk_weights.dtype!=torch.float32 or tuple(p.topk_idx.shape)!=(a.capacity,6) or tuple(p.topk_weights.shape)!=(a.capacity,6):self.unknown('io/wo ABI mismatch')
        sig=(base,size,a.capacity,tuple(spans),self.task.data_ptr(),self.offsets.data_ptr(),self.errors.data_ptr())
        if self.signature is not None and self.signature!=sig:self.unknown('allocation generation mismatch')
        self.signature=sig
        if check_stream:
            # Only remove a reference after that exact event has reported
            # completion. If the first pending event is in flight, the rest
            # can be kept until a later sweep. Handle outstanding limit like
            # the native implementation. No query can cause early retirement.
            if self.pending:
                if len(self.pending)>=256 or self.pending[0][0].query():
                    self.pending=[(e,r) for e,r in self.pending if not e.query()]
            if len(self.pending)>=256:self.unknown('outstanding lifetime cap')
            self.lifetime.report_point('moe-check-after-opaque-sweep')
        return base,size

    def before_install(self,spec):
        self.check(check_stream=False) # outer forward may select its overlap stream later
        if self.flight is not None:self.poisoned=True;raise RuntimeError('Orphan or nested direct41 flight')
        if (spec['arm'] not in ('B','prepare_packed','drain_packed') or not spec.get('fused_input') or
            (str(Path(spec['file'])),spec['sha256'])!=self.key):self.unknown('unowned/native/shadow/library transition')
        self.lifetime.begin()

    def bind_next(self):
        self.check();s=self.state;a=s['arg'];previous=int(a.epoch);current=previous+1
        if not(0<previous<current<2**31 and a.error==self.errors.data_ptr()+4*(previous%self.errors.numel())):self.unknown('epoch/error-slot rollover or no owned predecessor')
        stamp=_D41HostEpoch()
        rc=self.bind(self.task.data_ptr(),a.error,self.offsets.data_ptr(),a.max_rows,previous,current,self.control.data_ptr(),self.stream,ct.byref(stamp))
        if rc:self.poisoned=True;raise RuntimeError(('direct41 TLS bind rejected',rc))
        return stamp

    @staticmethod
    def asset_version(value):
        try:return value._version
        except RuntimeError:return None

    @staticmethod
    def asset_key(layer,mapping,stripe,remap):
        return (int(layer),mapping.data_ptr(),mapping.element_size(),_Direct41Controller.asset_version(mapping),stripe.data_ptr(),stripe.element_size(),_Direct41Controller.asset_version(stripe),bool(remap))

    def prepare_maps(self,moe,top,info,stripe,owner,p3_bundle):
        import torch
        if self.flight is not None:raise RuntimeError('Warm during direct flight')
        remap=bool(top._eplb_remap_enabled());mapping=info.partial_logical_to_rank_dispatch_physical_map if remap else owner['identity']
        for v,shape in ((mapping,(384,)),(stripe,(16,384))):
            if v is None or v.dtype not in (torch.int32,torch.int64) or tuple(v.shape)!=shape or not v.is_contiguous() or v.device!=self.rawbuf.device:raise RuntimeError('direct41 static mapping ABI')
        if remap and self.asset_version(mapping) is None:raise RuntimeError('Versionless external EPLB map remains unsupported')
        stripe=self.p3.get(moe,p3_bundle,True)
        if stripe is None:raise RuntimeError('P3 generation not warm registered')
        m=mapping.cpu().tolist();t=stripe.cpu().reshape(-1).tolist()
        if any(type(e)is not int or not 0<=e<384 for e in m) or any(type(e)is not int or not 0<=e<392 for e in t):raise RuntimeError('direct41 static mapping range')
        key=self.asset_key(moe.layer_id,mapping,stripe,remap)
        self.assets[key]=(mapping,stripe,_gate_hash(json.dumps(m).encode()),_gate_hash(json.dumps(t).encode()))
        return mapping,key

    def try_gate(self,moe,x,top,valid,info,assets,stripe,warm,p3_bundle=None):
        import torch
        self.check()
        if self.flight is not None:raise RuntimeError('Nested direct41 producer')
        cfg,stream,owner,packed,weight_asset=assets
        if (cfg['library_path'],cfg['sha256'],cfg['hip_source_sha256'],cfg['hsaco_sha256'])!=self.gate_key:self.unknown('Gate artifact change')
        c=moe.topk.topk_config
        import module_scope_c1_entry as c1
        if c1.capture_experts is not self.callback:return None
        # This first implementation exactly mirrors only the ordinary HIP post.
        if not top._is_hip or top._is_cuda or top._use_aiter or top._skip_hip_pad_mask:return None
        if (c.allow_routed_experts_capture and top.get_global_experts_capturer() is not None):return None
        flags=('SGLANG_AITER_MEGA_EPLB_PREFILL_ONLY','SGLANG_AITER_MEGA_EPLB_FUSED_MAP_RECORD','SGLANG_AITER_MEGA_RANK_SYNC')
        if all(getattr(top.envs,n).get() for n in flags):return None
        if info is None or info.ep_dispatch_algorithm!='static':return None
        if valid is not None and (valid.dtype not in (torch.int32,torch.int64) or valid.device!=x.device or valid.numel()!=1 or not valid.is_contiguous()):return None
        remap=bool(top._eplb_remap_enabled());mapping=info.partial_logical_to_rank_dispatch_physical_map if remap else owner['identity']
        if mapping is None:return None
        _d41_map_doctor(self,moe,info,mapping,remap,p3_bundle)
        if remap and self.asset_version(mapping) is None:
            self.metadata_fallbacks.append(dict(layer=int(moe.layer_id),reason='versionless-external-EPLB-map',before_IPC=True))
            return None
        if p3_bundle is None:return None
        if warm:
            self.prepare_maps(moe,top,info,stripe,owner,p3_bundle);return None # warm registration, no IPC producer
        owned_stripe=self.p3.get(moe,p3_bundle,False)
        if owned_stripe is None:return None
        key=self.asset_key(moe.layer_id,mapping,owned_stripe,remap)
        registered=self.assets.get(key)
        if not self.enabled or registered is None:return None
        base,size=self.check();m=len(x);p=self.buf
        if not 0<=m<=self.state['arg'].capacity:return None
        weights=p.topk_weights[:m];ipc_ids=p.topk_idx[:m]
        with top.use_symmetric_memory(top.get_parallel().tp_group,disabled=not top.is_allocation_symmetric()):
            current=torch.cuda.current_stream()
            if current.device!=x.device or int(current.cuda_stream)!=self.stream:self.unknown('symmetric allocation changed owner stream')
            audit=torch.empty((m,6),dtype=torch.int32,device=x.device)
        # Never let callbacks or inputs overlap any byte of the symmetric allocation.
        for tensor in (x,packed,owner['scores'],self.counters,self.control,mapping,owned_stripe,audit,owner['table']):
            lo=tensor.data_ptr();hi=lo+tensor.numel()*tensor.element_size()
            if lo and not(hi<=base or base+size<=lo):self.unknown('direct input/private scratch aliases IPC')
        _direct41_register_lifetime(self.state,(x,valid,audit)) # before direct Gate writes IPC
        c.torch_native=False
        stamp=self.bind_next();refs=(x,packed,mapping,stripe,owned_stripe,valid,audit,weights,owner,assets)
        self.flight=dict(x=x,audit=audit,weights=weights,stripe=stripe,rows=m,epoch=stamp.d.current,stamp=stamp,refs=refs,layer=int(moe.layer_id),context=int(p3_bundle[-1].seq_lens_cpu[0]))
        try:
            rc=self.gate(x.data_ptr(),packed.data_ptr(),c.correction_bias.data_ptr(),owner['scores'].data_ptr(),self.counters.data_ptr(),
                weights.data_ptr(),ipc_ids.data_ptr(),None,None,mapping.data_ptr(),mapping.element_size(),
                None if valid is None else valid.data_ptr(),0 if valid is None else valid.element_size(),m,41,self.stream,owner['table'].data_ptr(),
                owned_stripe.data_ptr(),owned_stripe.element_size(),audit.data_ptr(),ct.byref(stamp))
            if rc:raise RuntimeError(('direct41 Gate enqueue failed',rc))
            # Mirrors native recorder's final physical IDs, without repeating EPLB/P3.
            top.get_global_expert_distribution_recorder().on_select_experts(topk_ids=audit)
            return audit,weights
        except BaseException:self.poisoned=True;raise

    def descriptor(self,hidden,ids,weights,stripe,buffer):
        f=self.flight;base,size=self.check();a=self.state['arg']
        if f is None or hidden is not f['x'] or ids is not f['audit'] or weights is not f['weights'] or stripe is not f['stripe'] or buffer is not self.buf:
            self.poisoned=True;raise RuntimeError('direct41 leaf did not consume exact producer outputs')
        return RawInput30(hidden.data_ptr(),base+a.io,base+a.wo,self.control.data_ptr(),8,4,1,3)

    def launch(self,state,raw):
        f=self.flight;base,size=self.check();a=state['arg']
        if f is None or state is not self.state or a.epoch!=f['epoch'] or a.tokens!=f['rows'] or raw.reserved!=3 or raw.ids!=base+a.io or raw.weights!=base+a.wo:
            self.poisoned=True;raise RuntimeError('direct41 downstream epoch or aliases differ')
        try:
            rc=self.consume(ct.byref(a),ct.byref(raw),3,320,self.stream,ct.byref(state['used']),base,size)
            if rc:raise RuntimeError(('direct41 consumer enqueue failed',rc))
            return rc
        except BaseException:self.poisoned=True;raise

    def note_owned(self,state,retained):
        import torch
        self.check();a=state['arg']
        if a.error!=self.errors.data_ptr()+4*(a.epoch%self.errors.numel()):self.unknown('ordinary GM05 error slot differs')
        self.lifetime.finish() # native storage uses allocator stream order; opaque gets a narrow event
        self.receipts.append(dict(sample=_D41_ACTIVE_SPEC['sample'],layer=self.flight.get('layer') if self.flight else None,context=self.flight.get('context') if self.flight else None,epoch=int(a.epoch),error_pointer=int(a.error),direct=self.flight is not None,
            entry='launch_moe_direct41_epoch' if self.flight is not None else 'launch_moe_raw',stream=self.stream))
        self.flight=None
        self.lifetime.report_point('owned-moe-return-before-next-attention')


def _d41_collective(cpu_group,transition,state,controller=None):
    """Explicit driver-controlled admission-closed boundary, never a per-call fallback."""
    from datetime import timedelta
    import torch,torch.distributed as dist
    if not transition or dist.get_backend(cpu_group)!='gloo' or dist.get_world_size(cpu_group)!=8:raise RuntimeError('Require named eight-owner Gloo transition')
    dist.monitored_barrier(group=cpu_group,timeout=timedelta(seconds=45),wait_all_ranks=True)
    error=None
    try:
        torch.cuda.synchronize(state['owner_device'])
        if state['errors'].count_nonzero().item():raise RuntimeError('GM05 device errors; retire generation')
        a=state['arg'];ep,phase=state['task_state'][:2].cpu().tolist();rows=int(state['buffers']['offsets'][49].item())
        if a.epoch<=0 or ep!=a.epoch or rows<0 or rows>a.max_rows or rows%64 or phase!=16+2*((rows//64+79)//80):raise RuntimeError('Last complete GM05 did not retire')
        if controller is not None and (controller.flight is not None or controller.control.cpu().tolist()[0] or controller.control.cpu().tolist()[2] or controller.counters.count_nonzero().item()):raise RuntimeError('Direct generation failed or incomplete')
    except Exception as exc:error=repr(exc)
    votes=[None]*8;dist.all_gather_object(votes,(transition,dist.get_rank(cpu_group),error),group=cpu_group)
    if sorted(x[1] for x in votes)!=list(range(8)) or any(x[0]!=transition or x[2] is not None for x in votes):raise RuntimeError(('EP8 drain failed',votes))


def arm_direct41(spec,cpu_group,transition):
    if not STATE or STATE.get('_direct41') is not None:raise RuntimeError('Warm exact candidate GM05 before arming')
    with _d41_owner_context(STATE):
        _d41_collective(cpu_group,transition,STATE)
        controller=_Direct41Controller(STATE,spec)
        # No GPU Gate launch: this host check also arms sticky for ordinary raw0.
        controller.bind_next()
    STATE['_direct41']=controller
    return dict(armed=True,enabled=False,owner=controller.key,c1_source_sha256=controller.callback_sha256)


def enable_direct41(cpu_group,transition,expected_layers):
    import torch.distributed as dist
    c=STATE['_direct41']
    with _d41_owner_context(STATE):
        c.check()
        _d41_collective(cpu_group,transition,STATE,c)
    got=sorted({k[0] for k in c.assets});want=sorted(set(expected_layers))
    values=[None]*8;dist.all_gather_object(values,(transition,dist.get_rank(cpu_group),got==want and bool(want)),group=cpu_group)
    if sorted(v[1] for v in values)!=list(range(8)) or any(v[0]!=transition or not v[2] for v in values):raise RuntimeError('Incomplete direct41 warm metadata')
    c.enabled=True
    return dict(enabled=True,layers=got)


def disarm_direct41(cpu_group,transition):
    c=STATE.get('_direct41')
    if c is None:return dict(armed=False)
    with _d41_owner_context(STATE):
        _d41_collective(cpu_group,transition,STATE,c)
        rc=c.unbind(c.control.data_ptr(),c.stream)
        if rc:raise RuntimeError(('direct41 unbind rejected',rc))
    _d41_cleanup_after_drained_unbind(STATE,c) # only after successful collective and unbind
    STATE.pop('_direct41')
    return dict(armed=False)


def _direct41_before_install(state,spec):
    c=state.get('_direct41')
    if c is not None:c.before_install(spec)


@contextmanager
def _d41_owner_context(state):
    # Explicit untimed control entry only; never redirect a hot call's stream.
    import torch
    device=state['owner_device']
    # Select the actual owner device/context before constructing its external stream,
    # synchronizing, or unbinding TLS. Restore the caller's device/stream on exit.
    with torch.cuda.device(device):
        stream=torch.cuda.ExternalStream(state['owner_stream'],device=device)
        with torch.cuda.stream(stream):yield


def _direct41_pre_launch(state):
    c=state.get('_direct41')
    if c is not None:c.check()


def _direct41_unknown(state,reason):
    c=state.get('_direct41')
    if c is not None:c.unknown(reason)


def _direct41_try(state,moe,x,top,valid,info,assets,bundle,spec):
    c=state.get('_direct41')
    if c is None or bundle is None:return None
    return c.try_gate(moe,x,top,valid,info,assets,bundle[0],bool(spec.get('allow_library_load',False)),p3_bundle=bundle)


def _direct41_no_orphan(state):
    import sys
    c=state.get('_direct41')
    if c is not None and sys.exc_info()[0] is not None:c.lifetime.fail()
    if c is not None and (c.flight is not None or c.lifetime.current or c.lifetime.guarded):
        c.poisoned=True
        if sys.exc_info()[0] is None:raise RuntimeError('Direct41 producer/lifetime transaction returned without its exact GM05 consumer')

"""Untimed controlled-full8 test support. No claim of production fallback."""
_D41_BACKING_SCHEMA=dict(name='gm05-prefix2050-backing2053-v1',allocation_words=2053,header_words=2050,control_offset_words=2050,control_words=3)
_D41_ACTIVE_SPEC=None
_D41_CONTROL_ACKS={}
_D41_DIAG_COUNTS={}
def _d41_count(kind):
    sample=_D41_ACTIVE_SPEC['sample'];row=_D41_DIAG_COUNTS.setdefault(sample,dict(hash=0,identity=0,map_io=0));row[kind]+=1
def _d41_diag_counts(sample):return dict(_D41_DIAG_COUNTS.get(sample,dict(hash=0,identity=0,map_io=0)))

def _d41_check_schema_spec(spec):
    schema=spec.get('task_state_schema')
    if type(schema)is not dict or schema.get('library_words') not in (2050,2053):raise RuntimeError('Explicit library/header schema required')
    if schema!={**_D41_BACKING_SCHEMA,'library_words':schema['library_words']}:raise RuntimeError('Mixed or implicit backing schema')
    return schema

def _d41_task_schema(spec,lib):
    schema=_d41_check_schema_spec(spec)
    fn=lib.task_state_words;fn.argtypes=[];fn.restype=ct.c_int
    actual=fn()
    if actual!=schema['library_words']:raise RuntimeError(('Actual library header differs',actual,schema))
    if actual==2053:
        for name,want in (('task_state_control_offset_words',2050),('task_state_control_words',3)):
            f=getattr(lib,name);f.argtypes=[];f.restype=ct.c_int
            if f()!=want:raise RuntimeError(('Actual direct tail schema differs',name))
    return 2053 # allocation only; never reports an old library as2053

def _d41_switch_guard(state,spec):
    if (state['library_path'],state['sha'])==(str(Path(spec['file'])),spec['sha256']):return
    if state.get('_direct41') is not None:raise RuntimeError('Explicit disarm before library transition')
    if not spec.get('direct_diagnostic',False) or not spec.get('allow_library_load',False):raise RuntimeError('Library transition must be explicit untimed control')
    from sglang.srt.runtime_context import get_parallel
    with _d41_owner_context(state):_d41_collective(get_parallel().moe_ep_group.cpu_group,'switch:'+spec['sample'],state)
    tail=state['task_state'][2050:2053].cpu().tolist()
    if tail[0] or tail[2]:raise RuntimeError('Stale failed/incomplete direct tail')

def _d41_diag_control(spec,rank):
    global _D41_ACTIVE_SPEC
    _D41_ACTIVE_SPEC=spec
    if STATE.get('_direct41_failed_generation') is not None:raise Direct41DrainRequired('Failed generation requires managed restart; no new forward/teardown')
    if spec.get('paired_timing',False) and any(spec.get(k,False) for k in ('record_boundary_hash','map_doctor','record_direct_identity','lifetime_diagnostics')):raise RuntimeError('Diagnostic I/O forbidden in paired timing')
    command=spec.get('direct_control')
    if command is None:return
    if not spec.get('direct_diagnostic',False) or spec.get('record_boundary_hash',False):raise RuntimeError('Control must be explicit and untimed')
    transition=command['transition'];op=command['op']
    signature=json.dumps(command,sort_keys=True)
    old=_D41_CONTROL_ACKS.get(transition)
    if old is not None:
        if old[0]!=signature:raise RuntimeError('Transition ID reused for another operation')
        return
    from sglang.srt.runtime_context import get_parallel
    group=get_parallel().moe_ep_group.cpu_group
    if op=='arm':
        if spec['task_state_schema']['library_words']!=2053:raise RuntimeError('Arm only actual2053 library')
        receipt=arm_direct41(spec,group,transition)
    elif op=='enable':receipt=enable_direct41(group,transition,command['expected_layers'])
    elif op=='disarm':
        c=STATE.get('_direct41')
        if c is not None:
            prior=STATE.setdefault('_direct_archived',[]);prior.extend(c.receipts)
            if len(prior)>8192:raise RuntimeError('Diagnostic receipt budget exceeded')
        receipt=disarm_direct41(group,transition)
    else:raise RuntimeError('Unknown direct control')
    _D41_CONTROL_ACKS[transition]=(signature,receipt)
    folder=Path(spec['direct_audit_dir'])/'control'/transition;folder.mkdir(parents=True,exist_ok=True)
    (folder/f'rank{rank}.json').write_text(json.dumps(dict(rank=rank,transition=transition,op=op,receipt=receipt)))

def _d41_receipts(state,label):
    c=state.get('_direct41')
    return [r for r in (*state.get('_direct_archived',[]),*(c.receipts if c is not None else [])) if r.get('sample')==label]

def _d41_tensor_hash(value):
    import torch
    shape=list(value.shape);stride=list(value.stride());dtype=str(value.dtype)
    # First transfer the live view to CPU on its actual owner stream; do not
    # create a new GPU layout or keep a view that a later call can overwrite.
    current=torch.cuda.current_stream()
    if STATE and (value.device!=STATE['buf'].buffer.device or int(current.cuda_stream)!=STATE['owner_stream'] or current.device.index!=STATE['owner_device']):
        return dict(status='unproved-owner-stream-dependency',shape=shape,stride=stride,dtype=dtype,nbytes=value.numel()*value.element_size(),device=str(value.device),observed_stream=int(current.cuda_stream),expected_owner_stream=STATE['owner_stream'],sha256=None)
    data=value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    _d41_count('hash')
    return dict(status='complete',shape=shape,stride=stride,dtype=dtype,nbytes=len(data),device=str(value.device),observed_stream=int(current.cuda_stream),sha256=hashlib.sha256(data).hexdigest())

def _d41_boundary(spec,rank,layer,context,input_hash,output,reference,batch,moe):
    if input_hash is None:return
    folder=Path(spec['direct_audit_dir'])/'boundary'/spec['sample'];folder.mkdir(parents=True,exist_ok=True)
    p=folder/f'rank{rank}.json';rows=json.loads(p.read_bytes()) if p.exists() else []
    valid=batch.moe_num_token_non_padded() if batch is not None else None
    valid=None if valid is None else int(valid.item() if hasattr(valid,'item') else valid)
    fixed=spec['boundary_frozen_identity']
    if not fixed or hashlib.sha256(json.dumps(fixed,sort_keys=True).encode()).hexdigest()!=spec['boundary_frozen_identity_sha256']:raise RuntimeError('Missing/changed frozen model/input/cache identity')
    def tensor_meta(v):
        if v is None:return dict(present=False)
        try:version=v._version
        except RuntimeError:version=None
        key=(id(v),v.data_ptr(),version,tuple(v.shape),tuple(v.stride()),str(v.dtype))
        if version is None or key not in _D41_MODEL_BYTE_HASHES:
            data=v.detach().cpu().contiguous().view(__import__('torch').uint8).numpy().tobytes()
            digest=hashlib.sha256(data).hexdigest()
            if version is not None:_D41_MODEL_BYTE_HASHES[key]=digest
        else:digest=_D41_MODEL_BYTE_HASHES[key]
        return dict(object_id=id(v),pointer=v.data_ptr(),shape=list(v.shape),stride=list(v.stride()),dtype=str(v.dtype),version=version,complete_byte_sha256=digest)
    metadata=dict(frozen=fixed,gate_type=type(moe.gate).__module__+'.'+type(moe.gate).__qualname__,gate_weight=tensor_meta(getattr(moe.gate,'weight',None)),gate_bias=tensor_meta(getattr(moe.topk.topk_config,'correction_bias',None)),
        owner_device=STATE['owner_device'],owner_stream=STATE['owner_stream'],backing_pointer=STATE['task_state'].data_ptr(),backing_words=STATE['task_state'].numel())
    rows.append(dict(layer=layer,context=context,rows=input_hash['shape'][0],valid=valid,input=input_hash,output=_d41_tensor_hash(output),reference_native=reference,
        immutable_metadata=metadata,hash_calls=2,actual_library_words=int(STATE['lib'].task_state_words())))
    p.write_text(json.dumps(rows))

def _d41_map_doctor(controller,moe,info,mapping,remap,p3_bundle):
    spec=_D41_ACTIVE_SPEC
    if not spec or not spec.get('map_doctor',False):return
    version=None;error=None
    try:version=mapping._version
    except Exception as exc:error=repr(exc)
    try:inference=bool(mapping.is_inference())
    except Exception as exc:inference={'error':repr(exc)}
    row=dict(layer=int(moe.layer_id),context=int(p3_bundle[-1].seq_lens_cpu[0]) if p3_bundle else None,
        source='actual init_new dispatch mapping before eligibility; not torch.load or owned copy',
        remap=bool(remap),info_type=type(info).__module__+'.'+type(info).__qualname__,info_id=id(info),mapping_id=id(mapping),
        pointer=mapping.data_ptr(),storage_pointer=mapping.untyped_storage().data_ptr(),version=version,version_error=error,is_inference=inference,
        shape=list(mapping.shape),stride=list(mapping.stride()),dtype=str(mapping.dtype),device=str(mapping.device),
        exact_info_attribute=(mapping is info.partial_logical_to_rank_dispatch_physical_map) if remap else False)
    _d41_count('map_io')
    folder=Path(spec['direct_audit_dir'])/'maps'/spec['sample'];folder.mkdir(parents=True,exist_ok=True)
    p=folder/f'rank{controller.state["arg"].rank}.json';rows=json.loads(p.read_bytes()) if p.exists() else [];rows.append(row);p.write_text(json.dumps(rows))

def _d41_identity(spec,rank):
    if not spec.get('direct_diagnostic',False) or not spec.get('record_direct_identity',False) or not STATE:return
    folder=Path(spec['direct_audit_dir'])/'identity'/spec['sample'];folder.mkdir(parents=True,exist_ok=True)
    if spec.get('map_doctor',False):
        c=STATE.get('_direct41');warm=Path(spec['direct_audit_dir'])/'warm-inventory'/spec['sample'];warm.mkdir(parents=True,exist_ok=True)
        (warm/f'rank{rank}.json').write_text(json.dumps(dict(rank=rank,armed=c is not None,enabled=c.enabled if c else False,
            layers=sorted({k[0] for k in c.assets}) if c else [],metadata_fallbacks=list(c.metadata_fallbacks) if c else [],pool_bytes=c.p3.pool_bytes if c else 0)))
        _d41_count('map_io')
    p=folder/f'rank{rank}.json'
    if p.exists():return
    lib=STATE['lib'];actual=int(lib.task_state_words());allocation=STATE['task_state'].numel()
    if allocation!=2053 or actual!=spec['task_state_schema']['library_words']:raise RuntimeError('Identity schema mismatch')
    path=Path(STATE['library_path']);blob=path.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=STATE['sha']:raise RuntimeError('Actual loaded ELF changed')
    address=ct.cast(lib.launch_moe_raw,ct.c_void_p).value
    maps=[line for line in Path('/proc/self/maps').read_text().splitlines() if str(path) in line]
    if not any('x' in r.split()[1] and int(r.split()[0].split('-')[0],16)<=address<int(r.split()[0].split('-')[1],16) for r in maps):raise RuntimeError('Loaded entry mapping absent')
    p.write_text(json.dumps(dict(rank=rank,pid=os.getpid(),library=str(path),library_sha256=STATE['sha'],maps=maps,
        library_words=actual,allocation_words=allocation,control_offset_words=2050,task_state_pointer=STATE['task_state'].data_ptr(),control_pointer=STATE['task_state'][2050:2053].data_ptr(),args_bytes=ct.sizeof(Args),raw_bytes=ct.sizeof(RawInput30),
        owner_device=STATE['owner_device'],owner_stream=STATE['owner_stream'],expected_service_fragment_sha256=spec['diagnostic_service_fragment_sha256'],actual_full_plugin_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
    _d41_count('identity')

_D41_MODEL_BYTE_HASHES={}

"""All-eight arm publication; partial construction is a failed generation."""
def arm_direct41(spec,cpu_group,transition):
    import torch.distributed as dist
    if not STATE or STATE.get('_direct41') is not None:raise RuntimeError('Warm exact candidate GM05 before arming')
    with _d41_owner_context(STATE):_d41_collective(cpu_group,transition,STATE)
    controller=None;error=None
    try:
        with _d41_owner_context(STATE):
            controller=_Direct41Controller(STATE,spec)
            controller.bind_next()
    except BaseException as exc:error=repr(exc)
    votes=[None]*8;dist.all_gather_object(votes,(transition,dist.get_rank(cpu_group),error),group=cpu_group)
    if sorted(v[1] for v in votes)!=list(range(8)) or any(v[0]!=transition or v[2] is not None for v in votes):
        # Keep any successfully bound controller alive. Do not silently undo a
        # partially known generation or let teardown free its pointed storage.
        STATE['_direct41_failed_generation']=dict(controller=controller,votes=votes,requires_managed_restart=True)
        raise Direct41DrainRequired(('Partial arm; isolate and managed-restart this generation',votes))
    STATE['_direct41']=controller
    return dict(armed=True,enabled=False,owner=controller.key,c1_source_sha256=controller.callback_sha256,all8_published=True)


"""Appended definitions; the generated candidate is CPU-only until real helper binding."""

_D41_LIFETIME_HELPER_MANIFEST_SHA256='3a0a3f0ac2b68ee8ac8407ca30695959ca7a56c31df9aa4ed4e6eee033053923'
_D41_LIFETIME_LOADED={}


def _d41_load_lifetime_classifier(spec):
    """Untimed actual source/extension binding; no generic Python classifier hook."""
    import importlib.util,sys,types
    pinned=_D41_LIFETIME_HELPER_MANIFEST_SHA256
    if pinned is None:raise RuntimeError('CPU-only v14: actual allocator helper not bound')
    import torch
    _gate_digest(pinned)
    cfg=spec['direct41']['lifetime_classifier'];manifest_path=Path(cfg['manifest_file'])
    blob=manifest_path.read_bytes()
    if cfg.get('manifest_sha256')!=pinned or _gate_hash(blob)!=pinned:raise RuntimeError('Lifetime helper manifest differs')
    manifest=json.loads(blob);name=manifest['module_name']
    if (not name.isidentifier() or manifest['acceptance_mask']!=(1<<13) or
        manifest['required_mask']!=(1<<13)-1):raise RuntimeError('Lifetime helper ABI differs')
    if (str(torch.__version__)!=manifest['torch_version'] or torch.version.hip!=manifest['hip_version'] or
        bool(torch._C._GLIBCXX_USE_CXX11_ABI)!=manifest['cxx11_abi']):raise RuntimeError('Lifetime helper actual Torch ABI differs')
    source_dir=Path(cfg['source_directory']);contract_blob=(source_dir/'contract.json').read_bytes()
    if _gate_hash(contract_blob)!=manifest['source_contract_sha256']:raise RuntimeError('Lifetime helper source contract differs')
    contract=json.loads(contract_blob);sources=manifest['source_sha256'];path=Path(manifest['library'])
    if (type(sources) is not dict or set(sources)!={'native_guard.cpp','policy.hpp'} or
        sources!=contract['source_sha256'] or manifest['binding_sha256']!=contract['binding_sha256'] or
        contract['ACCEPTED']!=(1<<13) or contract['REQUIRED']!=(1<<13)-1):
        raise RuntimeError('Lifetime helper requires the exact two-source contract')
    _gate_digest(manifest['library_sha256'])
    for source,digest in sources.items():
        _gate_digest(digest)
        if _gate_hash((source_dir/source).read_bytes())!=digest:raise RuntimeError('Lifetime helper source differs')
    with path.open('rb') as stream:
        stat=os.fstat(stream.fileno());image=stream.read()
    if _gate_hash(image)!=manifest['library_sha256']:raise RuntimeError('Lifetime helper ELF differs')
    module=sys.modules.get(name);certificate=_D41_LIFETIME_LOADED.get(pinned)
    if module is not None:
        if (certificate is None or certificate[0] is not module or
            certificate[1] is not getattr(module,'classify_storage',None) or
            str(Path(module.__file__).resolve())!=str(path.resolve())):raise RuntimeError('Lifetime helper module collision or changed loaded export')
    else:
        loader=importlib.util.spec_from_file_location(name,str(path))
        if loader is None or loader.loader is None:raise RuntimeError('Lifetime helper extension loader missing')
        module=importlib.util.module_from_spec(loader);sys.modules[name]=module
        try:loader.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name,None);raise
    fn=getattr(module,'classify_storage',None)
    if (type(fn) is not types.BuiltinFunctionType or getattr(fn,'__module__',None)!=name or
        getattr(fn,'__name__',None)!='classify_storage' or getattr(module,'ACCEPTED',None)!=(1<<13)):
        raise RuntimeError('Lifetime classifier is not the bound builtin ABI')
    handle=ct.CDLL(str(path));entry=ct.cast(getattr(handle,'PyInit_'+name),ct.c_void_p).value
    dev=f'{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}'
    maps=[line.split() for line in Path('/proc/self/maps').read_text().splitlines()]
    if not any(len(row)>=5 and row[3]==dev and row[4]==str(stat.st_ino) and 'x' in row[1] and
               int(row[0].split('-')[0],16)<=entry<int(row[0].split('-')[1],16) for row in maps):
        raise RuntimeError('Lifetime helper PyInit absent from verified executable mapping')
    now=path.stat()
    if (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)!=(now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns):
        raise RuntimeError('Lifetime helper changed while loading')
    _D41_LIFETIME_LOADED[pinned]=(module,fn,handle)
    return module,handle,fn,pinned


class _Direct41Lifetime:
    """Local dynamic-storage lifetime only; never peer retirement authority."""
    def __init__(self,controller,spec):
        self.controller=controller
        self.module,self.handle,self.classify,self.manifest_sha256=_d41_load_lifetime_classifier(spec)
        self.current={};self.guarded=[];self.diag={}

    @staticmethod
    def storage(tensor):
        storage=tensor.untyped_storage()
        # All aliases have one underlying lifetime. No private _cdata dependency.
        return (str(tensor.device),int(storage.data_ptr()),int(storage.nbytes()))

    def stream(self):
        import threading,torch
        c=self.controller;current=torch.cuda.current_stream()
        if (os.getpid()!=c.pid or threading.get_ident()!=c.thread or c._context()!=c.context or
            torch.cuda.current_device()!=c.device or current.device.index!=c.device or
            int(current.cuda_stream)!=c.stream):
            c.unknown('lifetime registration owner/context/stream differs')
        return current

    def begin(self):
        if self.current or self.guarded:
            self.controller.poisoned=True
            raise RuntimeError('Unconsumed lifetime transaction; keep failed owner references')

    def register(self,tensors):
        values=tuple(value for value in tensors if value is not None)
        # Preserve every input before classification or record_stream can fail.
        self.guarded.append(values)
        try:
            current=self.stream()
            for value in values:
                key=self.storage(value)
                if key in self.current:continue
                self.current[key]=(value,False) # uncertain storage stays owned
                mask=self.classify(value,self.controller.device)
                if type(mask) is not int:raise RuntimeError('Lifetime classifier returned a non-mask')
                native=bool(mask&(1<<13))
                if native:
                    value.record_stream(current)
                    self.current[key]=(value,True)
                self.count('native_registered' if native else 'opaque_registered')
        except BaseException:
            self.controller.poisoned=True
            raise

    def finish(self):
        try:
            opaque=tuple(value for value,native in self.current.values() if not native)
            if opaque:
                import torch
                current=self.stream();event=torch.cuda.Event();event.record(current)
                # Only unproven local storage is retained, no static asset graph.
                self.controller.pending.append((event,opaque))
                self.count('opaque_events')
            self.current={};self.guarded=[]
        except BaseException:
            # In particular, Event/record failure after consume is not a fallback.
            self.controller.poisoned=True
            raise

    def fail(self):
        # Never clear current/guarded/flight on an unknown enqueue outcome.
        self.controller.poisoned=True

    def _diagnostic(self):
        spec=_D41_ACTIVE_SPEC
        if not spec or not spec.get('lifetime_diagnostics',False):return None
        if spec.get('paired_timing',False):raise RuntimeError('Lifetime metadata instrumentation forbidden in paired timing')
        return self.diag.setdefault(spec['sample'],dict(native_registered=0,opaque_registered=0,
            opaque_events=0,points=[],max_pending_unique_storage_bytes=0))

    def count(self,key):
        row=self._diagnostic()
        if row is not None:row[key]+=1

    def report_point(self,point):
        row=self._diagnostic()
        if row is None:return
        unique={}
        for _,refs in self.controller.pending:
            for value in refs:
                key=self.storage(value);unique[key]=key[2]
        size=sum(unique.values())
        row['max_pending_unique_storage_bytes']=max(row['max_pending_unique_storage_bytes'],size)
        row['points'].append(dict(point=point,pending_events=len(self.controller.pending),
            unique_storage_count=len(unique),unique_storage_bytes=size,
            lifetime_only=True,peer_retirement_authority=False,
            native_refs_in_pending=0,controller_dynamic_current_storages=len(self.current)))


def _direct41_register_lifetime(state,tensors):
    controller=state.get('_direct41')
    if controller is not None:controller.lifetime.register(tensors)


def _d41_lifetime_report(state,sample):
    controller=state.get('_direct41')
    archived=state.get('_direct_lifetime_archived',{})
    if controller is None:return archived.get(sample)
    # No per-call metadata, Tensor inspection, device readback or I/O for timing.
    return controller.lifetime.diag.get(sample,archived.get(sample))


def _d41_cleanup_after_drained_unbind(state,controller):
    """Caller has completed the existing EP8 collective drain AND TLS unbind.

    Only private references are released; no device operation or static owner
    cache is changed. The call site must never move into an error/finally path.
    """
    lifetime=controller.lifetime;p3=controller.p3
    if lifetime.diag:state.setdefault('_direct_lifetime_archived',{}).update(lifetime.diag)
    controller.pending.clear();controller.assets.clear()
    p3.pool.clear();p3.bindings.clear();p3.modules.clear();p3.pool_bytes=0
    p3.controller=None;controller.p3=None
    lifetime.current.clear();lifetime.guarded.clear();lifetime.diag.clear()
    lifetime.controller=None;controller.lifetime=None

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
