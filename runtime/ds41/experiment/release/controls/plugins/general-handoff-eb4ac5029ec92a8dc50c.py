"""Candidate adapter, loaded in the existing eight prefill workers."""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as ct
import hashlib
import json
from pathlib import Path

CANDIDATE='FULL-MEGAMOE'
BUILD={'mhc': {'library': '/experiment/symhandoff-20261209/build-b3635fe7f8371343/mhc.so', 'sha256': '195ed86e9cedccabb3c294ab19d7d5516ccfd837b3f07fe5f288fbcc8a55af0b', 'hsaco': 'c87905acc95f73e21247043906832e9d1cd4a12cd73fd55dc4a37429d72269da', 'source': '/experiment/symhandoff-20261209/build-b3635fe7f8371343/mhc.hip', 'source_sha256': 'aeabf8c42257331bcc1507793d24cc306a85567f7f393111932c6fbc9302494b'}, 'gate': {'library': '/experiment/symhandoff-20261209/build-b3635fe7f8371343/gate.so', 'sha256': '31da79488241353957c8654c540eb7b9856ae389a11e28c9f11b349081b882d6', 'hsaco': '1d095a8db7185b83404577e3e895beb17968b1cd75bab6c8d8fb36085a079ddb', 'source': '/experiment/symhandoff-20261209/build-b3635fe7f8371343/mega_gate.hip', 'source_sha256': '23fd0c11c78cfbbbe0fd411fa5a91ef452ad2104861e8df9feda8069cbb5f158'}, 'moe': {'library': '/experiment/symhandoff-20261209/build-b3635fe7f8371343/mega.so', 'sha256': '3bcfcba3b85135ddc88f8918122a3d89d32e53b2321de719cd97c900711f9594', 'hsaco': '05c61a5f5388ccbfa2fcf8fdcf5aa3143b1dced8ffe45453e5bdbac687a66d16', 'source': '/experiment/symhandoff-20261209/build-b3635fe7f8371343/mega.hip', 'source_sha256': 'f7e6b8b71947e238623beed7af0be63ab3f9824c129676045b7d181a439d6b59'}}
PATCHES={'__init__': "def __init__(self,state,spec):\n        import os,threading,torch\n        d=spec['direct41'];cfg=spec['router_gate']\n        if cfg['backend']!='hip-lut' or cfg['variant']!=38 or d.get('direct_variant')!=41:raise RuntimeError('direct entry41 requires explicit dedce baseline variant38')\n        if d['consumer_source_sha256'] not in ('ae0cbf7a0835a7f9269f2aee473364aaf69922318ec7cf7ba732f20ef09612e5',_sym_adapter.BUILD['moe']['source_sha256']):raise RuntimeError('Wrong checked GM05 source')\n        if cfg['hip_source_sha256']!='a2d5e6076630ed32e0afe88ea585087dabdfe6df2c7b8878ac9fcc11d5a7f798':raise RuntimeError('Wrong direct41 Gate source')\n        self.state=state;self.buf=state['buf'];self.arena=state['arena'];self.task=state['task_state']\n        self.errors=state['errors'];self.offsets=state['buffers']['offsets'];self.rawbuf=self.buf.buffer;self.handle=self.buf.handle\n        self.pid=os.getpid();self.thread=threading.get_ident();self.device=state['owner_device'];self.stream=state['owner_stream']\n        self.lib=state['lib'];self.key=(state['library_path'],state['sha'])\n        if self.key!=(str(Path(spec['file'])),spec['sha256']):raise RuntimeError('direct41 owner library not current')\n        self.hip=ct.CDLL('libamdhip64.so');self.hip.hipCtxGetCurrent.argtypes=[ct.POINTER(ct.c_void_p)];self.hip.hipCtxGetCurrent.restype=ct.c_int\n        self.context=self._context()\n        P=ct.c_void_p;I=ct.c_int\n        common=(spec['file'],spec['sha256'],d['consumer_source_file'],d['consumer_source_sha256'],d['consumer_hsaco_sha256'])\n        self.moe_lib,self.bind=_d41_function(*common,'bind_direct41_epoch',[P,P,P,I,I,I,P,P,ct.POINTER(_D41HostEpoch)])\n        _,self.consume=_d41_function(*common,'launch_moe_direct41_epoch',[ct.POINTER(Args),ct.POINTER(RawInput30),I,I,P,ct.POINTER(I),ct.c_uint64,ct.c_uint64])\n        _,self.unbind=_d41_function(*common,'unbind_direct41_control',[P,P])\n        self.gate_lib,self.gate=_d41_function(cfg['library_path'],cfg['sha256'],d['gate_source_file'],cfg['hip_source_sha256'],cfg['hsaco_sha256'],\n            'launch_mega_gate_direct41_epoch_lut',[P]*10+[I,P,I,I,I,P,P,P,I,P,ct.POINTER(_D41HostEpoch)])\n        self.callback,self.callback_sha256=_d41_callback()\n        if spec['task_state_schema']['library_words']!=2053 or _d41_task_schema(spec,self.lib)!=2053 or self.task.dtype!=torch.int32 or self.task.numel()!=2053 or not self.task.is_contiguous():raise RuntimeError('Wrong direct TaskState allocation')\n        self.control=self.task[2050:2053]\n        if self.control.data_ptr()!=self.task.data_ptr()+2050*4 or self.control.numel()!=3:raise RuntimeError('Wrong TaskState tail alias')\n        self.counters=torch.zeros((state['arg'].capacity+31)//32,dtype=torch.int32,device=self.rawbuf.device)\n        self.p3=_Direct41P3(self);self.metadata_fallbacks=deque(maxlen=256)\n        self.assets={};self.pending=[];self.flight=None;self.enabled=False;self.poisoned=False;self.needs_drain=False;self.receipts=[]\n        self.gate_key=(cfg['library_path'],cfg['sha256'],cfg['hip_source_sha256'],cfg['hsaco_sha256'])\n        self.signature=None;self.lifetime=_Direct41Lifetime(self,spec);self.check()\n        _sym_adapter.bind_gate(self)\n", 'try_gate': "def try_gate(self,moe,x,top,valid,info,assets,stripe,warm,p3_bundle=None):\n        import torch\n        self.check()\n        if self.flight is not None:raise RuntimeError('Nested direct41 producer')\n        cfg,stream,owner,packed,weight_asset=assets\n        if (cfg['library_path'],cfg['sha256'],cfg['hip_source_sha256'],cfg['hsaco_sha256'])!=self.gate_key:self.unknown('Gate artifact change')\n        c=moe.topk.topk_config\n        import module_scope_c1_entry as c1\n        if c1.capture_experts is not self.callback:return None\n        # This first implementation exactly mirrors only the ordinary HIP post.\n        if not top._is_hip or top._is_cuda or top._use_aiter or top._skip_hip_pad_mask:return None\n        if (c.allow_routed_experts_capture and top.get_global_experts_capturer() is not None):return None\n        flags=('SGLANG_AITER_MEGA_EPLB_PREFILL_ONLY','SGLANG_AITER_MEGA_EPLB_FUSED_MAP_RECORD','SGLANG_AITER_MEGA_RANK_SYNC')\n        if all(getattr(top.envs,n).get() for n in flags):return None\n        if info is None or info.ep_dispatch_algorithm!='static':return None\n        if valid is not None and (valid.dtype not in (torch.int32,torch.int64) or valid.device!=x.device or valid.numel()!=1 or not valid.is_contiguous()):return None\n        remap=bool(top._eplb_remap_enabled());mapping=info.partial_logical_to_rank_dispatch_physical_map if remap else owner['identity']\n        if mapping is None:return None\n        _d41_map_doctor(self,moe,info,mapping,remap,p3_bundle)\n        if remap and self.asset_version(mapping) is None:\n            self.metadata_fallbacks.append(dict(layer=int(moe.layer_id),reason='versionless-external-EPLB-map',before_IPC=True))\n            return None\n        if p3_bundle is None:return None\n        if warm:\n            self.prepare_maps(moe,top,info,stripe,owner,p3_bundle);return None # warm registration, no IPC producer\n        owned_stripe=self.p3.get(moe,p3_bundle,False)\n        if owned_stripe is None:return None\n        key=self.asset_key(moe.layer_id,mapping,owned_stripe,remap)\n        registered=self.assets.get(key)\n        if not self.enabled or registered is None:return None\n        base,size=self.check();m=len(x);p=self.buf\n        if not 0<=m<=self.state['arg'].capacity:return None\n        weights=p.topk_weights[:m];ipc_ids=p.topk_idx[:m]\n        with top.use_symmetric_memory(top.get_parallel().tp_group,disabled=not top.is_allocation_symmetric()):\n            current=torch.cuda.current_stream()\n            if current.device!=x.device or int(current.cuda_stream)!=self.stream:self.unknown('symmetric allocation changed owner stream')\n            need_audit=(self.key[1]!=_sym_adapter.BUILD['moe']['sha256'] or _sym_adapter.audit_needed(self,top,moe,p3_bundle[-1],m))\n            audit=torch.empty((m,6),dtype=torch.int32,device=x.device) if need_audit else None\n        # Never let callbacks or inputs overlap any byte of the symmetric allocation.\n        for tensor in (x,packed,owner['scores'],self.counters,self.control,mapping,owned_stripe,audit,owner['table']):\n            if tensor is None:continue\n            lo=tensor.data_ptr();hi=lo+tensor.numel()*tensor.element_size()\n            if lo and not(hi<=base or base+size<=lo):self.unknown('direct input/private scratch aliases IPC')\n        _direct41_register_lifetime(self.state,(x,valid,audit)) # before direct Gate writes IPC\n        c.torch_native=False\n        stamp=_sym_adapter.claim(self,x) or self.bind_next();refs=(x,packed,mapping,stripe,owned_stripe,valid,audit,weights,owner,assets)\n        returned_ids=audit if need_audit else ipc_ids\n        self.flight=dict(x=x,audit=returned_ids,weights=weights,stripe=stripe,rows=m,epoch=stamp.d.current,stamp=stamp,refs=refs,layer=int(moe.layer_id),context=int(p3_bundle[-1].seq_lens_cpu[0]))\n        try:\n            rc=self.gate(x.data_ptr(),packed.data_ptr(),c.correction_bias.data_ptr(),owner['scores'].data_ptr(),self.counters.data_ptr(),\n                weights.data_ptr(),ipc_ids.data_ptr(),None,None,mapping.data_ptr(),mapping.element_size(),\n                None if valid is None else valid.data_ptr(),0 if valid is None else valid.element_size(),m,41,self.stream,owner['table'].data_ptr(),\n                owned_stripe.data_ptr(),owned_stripe.element_size(),audit.data_ptr() if need_audit else None,ct.byref(stamp))\n            if rc:raise RuntimeError(('direct41 Gate enqueue failed',rc))\n            # Mirrors native recorder's final physical IDs, without repeating EPLB/P3.\n            if need_audit:top.get_global_expert_distribution_recorder().on_select_experts(topk_ids=audit)\n            return returned_ids,weights\n        except BaseException:self.poisoned=True;raise", 'launch': "def launch(self,state,raw):\n        f=self.flight;base,size=self.check();a=state['arg']\n        if f is None or state is not self.state or a.epoch!=f['epoch'] or a.tokens!=f['rows'] or raw.reserved!=3 or raw.ids!=base+a.io or raw.weights!=base+a.wo:\n            self.poisoned=True;raise RuntimeError('direct41 downstream epoch or aliases differ')\n        try:\n            _sym_adapter.direct_mode(self,raw)\n            rc=self.consume(ct.byref(a),ct.byref(raw),3,320,self.stream,ct.byref(state['used']),base,size)\n            if rc:raise RuntimeError(('direct41 consumer enqueue failed',rc))\n            return rc\n        except BaseException:self.poisoned=True;raise", 'note_owned': "def note_owned(self, state, retained):\n    import torch\n    self.check()\n    a = state['arg']\n    if a.error != self.errors.data_ptr() + 4 * (a.epoch % self.errors.numel()):\n        self.unknown('ordinary GM05 error slot differs')\n    self.lifetime.finish()\n    _sym_adapter.clear_completed(self,state)\n    self.flight = None\n    self.lifetime.report_point('owned-moe-return-before-next-attention')\n"}
PARENT={'file': 'general-receipts-38a73cffb857b7511eb5.py', 'sha256': '38a73cffb857b7511eb5958bb74d0569d4b9d1129ae1e2acb8cacd1791ecac05'}
LAYER=ContextVar('ffn_handoff_layer',default=None)
ACTIVE=None
pending=None
producer=None
originals=[]
logit_capture=None

def audit_needed(controller,top,moe,batch,rows):
    from sglang.srt.eplb import expert_distribution as dist
    import module_scope_c1_entry as c1
    recorder=top.get_global_expert_distribution_recorder()
    if type(recorder) is dist._ExpertDistributionRecorderNoop:
        recording=False
    elif type(recorder) is dist._ExpertDistributionRecorderReal:
        import torch
        recording=(not recorder._disable_all and
                   (recorder._recording or torch.cuda.is_current_stream_capturing()))
    else:
        return True
    return recording or (batch is not None and rows==4096 and
        any(str(r).startswith(f'scnet-c1-{c1.AUDIT_NONCE}-') for r in (getattr(batch,'rids',None) or [])))

def claim(controller,hidden):
    if pending is None:return None
    if (pending['controller'] is not controller or pending['x'] is not hidden or
        pending['stamp'].d.previous!=controller.state['arg'].epoch):
        raise RuntimeError('MoE input or owner changed after FFN publication')
    return pending['stamp']

def prepared(controller,hidden):
    if pending is None:return False
    if pending['controller'] is not controller or pending['x'] is not hidden:
        raise RuntimeError('Prepared activation is not the actual expert activation')
    return True

def raw_descriptor(old,hidden,ids,weights,table):
    r=old(hidden,ids,weights,table)
    if pending is not None:
        c=ACTIVE.STATE['_direct41']
        if r is None or not prepared(c,hidden) or claim(c,hidden) is None:
            raise RuntimeError('Prepared input reached unsupported raw router')
        r.reserved=5
        pending['consumed']=5
    return r

def direct_mode(controller,raw):
    if pending is not None:
        if not prepared(controller,controller.flight['x']) or controller.flight['epoch']!=pending['stamp'].d.current:
            raise RuntimeError('Activation and routes belong to different epochs')
        raw.reserved=4
        pending['consumed']=4

def clear_completed(controller,state):
    global pending
    verify=ACTIVE._D41_ACTIVE_SPEC.get('handoff_verify') or ACTIVE._D41_ACTIVE_SPEC.get('general_witness')
    if verify:
        flight=controller.flight
        state['_symmetric_validation']=(pending['consumed'] if pending is not None else (3 if flight else 0),
            flight is not None and flight['audit'].dtype==__import__('torch').int64)
    if pending is not None:
        if not pending.get('consumed') or state['arg'].epoch!=pending['stamp'].d.current:
            raise RuntimeError('Unconsumed or stale FFN producer')
        pending=None

def load_functions(base):
    global producer
    b=BUILD['mhc']
    p=ct.c_void_p
    _,producer=base._d41_function(b['library'],b['sha256'],b['source'],b['source_sha256'],b['hsaco'],
        'dg_mhc_handoff',[ct.POINTER(p)]+[ct.c_int]*4+[ct.c_float]*3+[p,ct.POINTER(base._D41HostEpoch)])

def bind_gate(c):
    if c.key[1]!=BUILD['moe']['sha256']:return
    g=BUILD['gate']
    c.gate_lib,c.gate=ACTIVE._d41_function(g['library'],g['sha256'],g['source'],g['source_sha256'],g['hsaco'],
        'launch_mega_gate_direct41_epoch_lut',c.gate.argtypes)

def hooks(base):
    import subchain_runtime as rt
    from sglang.srt.models.deepseek_v4 import DeepseekV4DecoderLayer
    from sglang.kernels.ops.layernorm import mhc
    import torch
    old_layer=DeepseekV4DecoderLayer.forward_hc_pre_from_prev
    def layer_forward(layer,*args,**kw):
        batch=kw.get('forward_batch') if 'forward_batch' in kw else args[3]
        token=LAYER.set((layer,batch))
        try:return old_layer(layer,*args,**kw)
        finally:LAYER.reset(token)
    old_boundary=mhc.mhc_mega_boundary
    def boundary(*a,**kw):
        global pending
        scope=LAYER.get()
        if scope is None or rt.CONTROL[0]!=3:return old_boundary(*a,**kw)
        layer,batch=scope
        if layer.ffn_hc is None or a[5] is not layer.ffn_hc.fn:return old_boundary(*a,**kw)
        plan=rt.spec()
        c=base.STATE.get('_direct41')
        if ('cases' in plan or not plan.get('symhandoff') or c is None or not c.enabled or
            c.key[1]!=BUILD['moe']['sha256'] or not rt.eligible(layer.mlp,a[0],batch) or
            not rt.selected(rt.current(layer.mlp,a[0],batch),plan)):
            return old_boundary(*a,**kw)
        sp=plan['fused_expert']
        if sp.get('direct_control') or sp.get('allow_library_load') or sp['arm']!='B':return old_boundary(*a,**kw)
        m,h=a[0].shape
        if len(a)!=13 or set(kw)!={'fn_packed'} or h!=5120 or a[12]!=20:return old_boundary(*a,**kw)
        vals=(*a[:9],kw['fn_packed'])
        shapes=[(m,h),(m,4,h),(m,4),(m,4),(m,4,4),(24,4*h),(3,),(24,),(h,),(2*24*4*h,)]
        types=[torch.bfloat16]*2+[torch.float32]*6+[torch.bfloat16]*2
        if not all(torch.is_tensor(v) and v.device==a[0].device and v.dtype==d and v.is_contiguous() and tuple(v.shape)==s for v,s,d in zip(vals,shapes,types)):
            return old_boundary(*a,**kw)
        if m==0:
            return torch.empty_like(a[1]),torch.empty_like(a[0]),tuple(torch.empty_like(v) for v in a[2:5])
        if pending is not None or c.flight is not None:raise RuntimeError('Nested FFN buffer writer')
        current=torch.cuda.current_stream(a[0].device)
        other=int(current.cuda_stream)!=c.stream
        state=c.state
        p=c.buf
        shared=state['buffers']['shared_pack']
        if (p.x.dtype!=torch.int8 or p.x_sf.dtype!=torch.float32 or shared.dtype!=torch.int8 or
            p.x.numel()<m*h or p.x_sf.numel()<m or shared.numel()<((m+15)//16)*16*h or
            shared.data_ptr()!=state['arg'].shared_pack or p.x.data_ptr()!=p.buffer.data_ptr()+state['arg'].xo or
            p.x_sf.data_ptr()!=p.buffer.data_ptr()+state['arg'].so):raise RuntimeError('Wrong symmetric/packed output layout')
        owner=torch.cuda.ExternalStream(c.stream,device=a[0].device) if other else current
        if other:owner.wait_stream(current)
        with torch.cuda.stream(owner):
            stamp=c.bind_next()
            y=[torch.empty_like(a[i]) for i in (1,0,2,3,4)]
            tmp=a[4].new_empty((m,4,32))
            operands=(*vals,*y,tmp,p.x,p.x_sf,shared)
            ptr=(ct.c_void_p*len(operands))(*(v.data_ptr() for v in operands))
            if other:
                for v in vals:v.record_stream(owner)
                for v in y:v.record_stream(current)
            rc=producer(ptr,m,h,4,20,*a[9:12],c.stream,ct.byref(stamp))
            if rc:raise RuntimeError(('FFN producer launch',rc))
        if other:current.wait_stream(owner)
        pending=dict(controller=c,x=y[1],stamp=stamp,consumed=0)
        return y[0],y[1],tuple(y[2:])
    DeepseekV4DecoderLayer.forward_hc_pre_from_prev=layer_forward
    mhc.mhc_mega_boundary=boundary
    originals.extend([(DeepseekV4DecoderLayer,'forward_hc_pre_from_prev',old_layer,layer_forward),
                      (mhc,'mhc_mega_boundary',old_boundary,boundary)])
    from sglang.srt.layers.logits_processor import LogitsProcessor
    old_logits=LogitsProcessor.forward
    def logits(processor,*args,**kw):
        global logit_capture
        out=old_logits(processor,*args,**kw)
        if logit_capture is not None and out.next_token_logits is not None:
            folder,rank=logit_capture
            t=out.next_token_logits
            info=dict(shape=list(t.shape),dtype=str(t.dtype),digest=digest(t),rank=rank)
            with (Path(folder)/f'logits{rank}.jsonl').open('a') as f:f.write(json.dumps(info)+'\n')
            logit_capture=None
        return out
    LogitsProcessor.forward=logits
    originals.append((LogitsProcessor,'forward',old_logits,logits))

def get_base():
    global ACTIVE
    if ACTIVE is not None:return ACTIVE
    import subchain_runtime as rt
    previous=rt.plugin(CANDIDATE,{'plugins':{CANDIDATE:PARENT}})
    base=previous._base()
    if not base._CONSUMPTION_RECEIPT_RECORDING_DISABLED:raise RuntimeError('Unexpected parent')
    ACTIVE=base
    load_functions(base)
    namespace=vars(base)
    namespace['_sym_adapter']=__import__('sys').modules[__name__]
    cls=base._Direct41Controller
    for name,source in PATCHES.items():
        ns={}
        exec(compile(source,__file__,'exec'),namespace,ns)
        originals.append((cls,name,getattr(cls,name),ns[name]))
        setattr(cls,name,ns[name])
    original_raw=base.raw_descriptor30
    base.raw_descriptor30=lambda *a:raw_descriptor(original_raw,*a)
    originals.append((base,'raw_descriptor30',original_raw,base.raw_descriptor30))
    hooks(base)
    return base

def digest(v):
    import torch
    return hashlib.sha256(v.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()

@contextmanager
def install(module,moe,x,batch,plan):
    global logit_capture
    import subchain_runtime as rt
    base=get_base()
    sp=plan['fused_expert']
    if plan.get('handoff_uninstall'):
        if pending is not None:raise RuntimeError('Uninstall during active handoff')
        while originals:
            obj,name,old,new=originals.pop()
            if getattr(obj,name) is not new:raise RuntimeError('Unexpected competing hook: '+name)
            setattr(obj,name,old)
    verify=sp.get('handoff_verify')
    if verify and int(batch.seq_lens_cpu[0])==int(batch.orig_seq_lens_cpu[0]) and int(moe.layer_id)==20:
        logit_capture=(verify,base.STATE['arg'].rank)
    with base.install(module,moe,x,batch,plan):
        if not verify:
            yield
            return
        prior=rt.FORWARD_OVERRIDE
        def observed(*args):
            result=prior(*args)
            state=base.STATE
            mode,no_compat=state['_symmetric_validation']
            with base._d41_owner_context(state):
                b=state['buf'];m=len(x)
                r=dict(rank=state['arg'].rank,layer=int(moe.layer_id),ctx=int(batch.seq_lens_cpu[0]),rows=m,mode=mode,no_compat=no_compat,
                    x=digest(x),y=digest(result),ids=digest(b.topk_idx[:m]),weights=digest(b.topk_weights[:m]),
                    sf=digest(b.x_sf[:m]),ix=digest(b.x[:m]),packed=digest(state['buffers']['shared_pack'][:((m+15)//16)*16*5120]),
                    device_error=int(state['errors'].count_nonzero()))
            p=Path(verify)/('rank%d.jsonl'%r['rank'])
            p.parent.mkdir(exist_ok=True,parents=True)
            with p.open('a') as f:f.write(json.dumps(r)+'\n')
            from terminal_rows import audit as _live_rows
            _live_rows(moe,x,result,batch)
            return result
        rt.FORWARD_OVERRIDE=observed
        try:yield
        finally:rt.FORWARD_OVERRIDE=prior
