"""DSV4.1 Chat. Share only exact prefixes ending at a tokenizer hard boundary.
The existing one-process tokenization worker serves both Chat and text inputs.
No request strings or authentication data are persisted by this extension.
"""
import asyncio
import ast
import copy
import hashlib
import importlib.abc
import importlib.machinery
import inspect
import json
import os
import sys
import textwrap
import threading
import time
from array import array
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xp_mode import ROLE,cfg,log
from time import perf_counter as now

MODEL_CHAT='sglang.srt.entrypoints.openai.serving_chat'
FINGERPRINT='c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b'
MARK='<｜Assistant｜>'
LOCK=threading.RLock()
PRIVATE=os.urandom(32)
WINDOW=600
CAP=64*1024*1024
LIMIT=192
ACTIVE={}
BUDGET=threading.BoundedSemaphore(8)
POOL=None

def digest(x):
    return hashlib.blake2b(x.encode('utf-8'),key=PRIVATE,digest_size=32).digest()

def domain(q,http):
    h=getattr(http,'headers',{})
    auth=tuple(h.get(k,'') for k in ('authorization','x-api-key','x-tenant-id','x-user-id','x-session-id','x-project-id'))
    salt=getattr(q,'cache_salt',None)
    # Include every available tenant boundary. If the PD proxy does not
    # forward salt/auth, share at most within its own trusted network scope
    # and the same, exact, first user turn. This is a CPU BPE memo only, not
    # a KV key. No external unsigned request is eligible by default.
    anonymous=not salt and not any(auth)
    binding=[]
    if anonymous:
        client=getattr(getattr(http,'client',None),'host',None)
        import ipaddress
        if client is None:return None
        try:
            ip=ipaddress.ip_address(client)
            trusted=os.getenv('XP_TRUSTED_PROXY','').split(',')
            if not (ip.is_loopback or str(ip) in trusted):return None
        except ValueError:
            return None
        first=next((getattr(m,'content',None)for m in q.messages if getattr(m,'role',None)=='user'),None)
        if not isinstance(first,str) or not first:return None
        binding=[client,h.get("host"),h.get('x-forwarded-for'),h.get('x-real-ip'),digest(first).hex()]
    return digest(json.dumps([auth,salt,getattr(q,'user',None),q.model,getattr(q,'lora_path',None),getattr(q,'extra_key',None),FINGERPRINT,binding],default=str,ensure_ascii=False))


def plain(q):
    if (getattr(q,'input_ids',None) is not None or getattr(q,'task',None) or
        getattr(q,'tools',None) or getattr(q,'continue_final_message',False) or
        getattr(q,'documents',None) or not q.messages or getattr(q.messages[-1],'role',None)!='user'):
        return False
    for m in q.messages:
        if (m.role not in ('system','user','assistant') or not isinstance(m.content,str)
            or getattr(m,'tool_calls',None) or getattr(m,'tool_call_id',None)
            or getattr(m,'reasoning_content',None)):
            return False
    return True

class Prefix:
    def __init__(self):
        self.lru=OrderedDict()
        self.size=0
    def clear(self):
        with LOCK:
            self.lru.clear()
            self.size=0
    def get(self,key):
        with LOCK:
            j=self.lru.get(key)
            if j and j[0]>now():
                self.lru.move_to_end(key)
                return j[1]
        return None
    def put(self,key,ids):
        if not ids or len(ids)*4>CAP:return
        a=array('I',ids)
        with LOCK:
            old=self.lru.pop(key,None)
            if old:self.size-=len(old[1])*4
            self.lru[key]=(now()+WINDOW,a)
            self.size+=len(a)*4
            while len(self.lru)>LIMIT or self.size>CAP or (self.lru and next(iter(self.lru.values()))[0]<now()):
                self.size-=len(self.lru.popitem(last=False)[1][1])*4

class ChatEncoder:
    def __init__(self,manager):
        self.manager=manager
        self.cache=Prefix()
        self.ready=False
        self.mark_id=None
        self.fallback=0
        self.verification=threading.Lock()
        self.checked=False
        self.run=''
        self.worker=getattr(manager,'_general_text_pool',None)
        if self.worker is None or not getattr(manager.tokenizer,'is_fast',False):return
        path=Path('/models/ds41/tokenizer.json')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=FINGERPRINT:return
        # This tokenizer has an empty normalizer and no auto-added wrapping tokens.
        src=json.loads(path.read_bytes())
        marks=[i for i in src['added_tokens']if i['content']==MARK]
        if (len(marks)!=1 or any(marks[0].get(i) for i in ('lstrip','rstrip','single_word'))
            or src['normalizer']!={'type':'Sequence','normalizers':[]}
            or src['post_processor']['type']!='ByteLevel'
            or src['model'].get('dropout') or src['model']['type']!='BPE'):
            return
        aid=marks[0]['id']
        if manager.tokenizer.convert_tokens_to_ids(MARK)!=aid:return
        if any(t['content']!=MARK and MARK in t['content']for t in src['added_tokens']):return
        self.mark_id=aid
        self.ready=True

    def compute(self,text,scope,mode):
        from text_batch import encode as encode_parallel
        start=now()
        with LOCK:
            if self.run!=mode['run']:
                self.cache.clear()
                self.run=mode['run']
        end=text.rfind(MARK)
        prev=text.rfind(MARK,0,end) if end>=0 else -1
        candidate=None
        in_text=text
        for _ in range(4):
            if not scope or prev<0:break
            split=prev+len(MARK)
            candidate=self.cache.get((scope,split,digest(text[:split])))
            if candidate is not None:
                in_text=text[split:]
                break
            prev=text.rfind(MARK,0,prev)
        before=now()
        # The partitioner proves BPE independence at each cut. When a cut cannot
        # be certified, it keeps the run intact. No source-length whitelists.
        worker=getattr(self.manager,'_general_text_pool',None)
        if worker is None:raise RuntimeError('missing token helper')
        ids,parts,inner=worker.submit(encode_parallel,in_text,16).result(timeout=60)
        if candidate is not None:ids=candidate.tolist()+ids
        pos=now()
        if scope and end>=0:
            # No arbitrary string truncation. Only a fully recognized added
            # token can terminate a reusable prefix of these rendered messages.
            cut=end+len(MARK)
            stop=next((j+1 for j in range(len(ids)-1,-1,-1)if ids[j]==self.mark_id),None)
            if stop:
                self.cache.put((scope,cut,digest(text[:cut])),ids[:stop])
        return ids,dict(method='incr' if candidate is not None else 'full',reuse=len(candidate) if candidate is not None else 0,
                        parts=parts,chars=len(text),work=len(in_text),scoped=bool(scope),marker=end>=0,prior=prev>=0,inner=round(inner,3),pref=round(1000*(before-start),3),
                        helper=round(1000*(pos-before),3),cpu=round(1000*(now()-start),3))

    def verify(self,text,ids,mode):
        if self.checked and not mode.get('audit'):return True
        with self.verification:
            if self.checked and not mode.get('audit'):return True
            # This check always runs on the native offload thread.
            ok=self.manager.tokenizer.encode(text)==ids
            if not ok:
                self.ready=False
                self.cache.clear()
            self.checked=ok
            log('CHECK',role=ROLE,run=mode['run'],ok=ok,n=len(ids))
            return ok

def get_engine(manager):
    eng=getattr(manager,'_xp_encoder',None)
    if eng is not None:return eng
    with LOCK:
        eng=getattr(manager,'_xp_encoder',None)
        if eng is None:
            eng=ChatEncoder(manager)
            manager._xp_encoder=eng
            log('INIT',role=ROLE,ready=eng.ready,aid=eng.mark_id)
    return eng

def encode_chat(server,q,text,multimodal,assistant_prefix):
    man=server.tokenizer_manager
    c=ACTIVE.get(id(q))
    if (c is None or not c['enabled'] or assistant_prefix or multimodal and
        any(not isinstance(m.content,str) for m in q.messages)):
        return man.tokenizer.encode(text)
    c['entry']=now()
    try:
        eng=get_engine(man)
        if not eng.ready:raise RuntimeError('unsupported tokenizer')
        prepared=c.pop('prepared',None)
        if prepared is not None and text==prepared[0]:
            ids,stats=prepared[1]
            stats['overlap']=True
        else:
            ids,stats=eng.compute(text,c['scope'],c['mode'])
            stats['overlap']=False
        if not eng.verify(text,ids,c['mode']):raise ValueError('ID verification failed')
        c['detail']=stats
        return ids
    except Exception as err:
        c['detail']={'method':'native','error':type(err).__name__}
        return man.tokenizer.encode(text)
    finally:
        c['leave']=now()

def prepare(server,q,mod,eng,c):
    # Independent encoding has no access to the mutable HF wrapper. Always
    # compare with the original renderer before handing any result to SGLang.
    c['prep_start']=now()
    msgs=[m.model_dump() for m in q.messages]
    text=mod.encoding_dsv41.encode_messages(msgs,thinking_mode='chat',
             reasoning_effort=server._resolve_dsv41_reasoning_effort(q.reasoning_effort))
    out=eng.compute(text,c['scope'],c['mode'])
    c['prep_end']=now()
    return text,out

def patch(mod):
    klass=mod.OpenAIServingChat
    if getattr(klass,'_xp_installed',False):return
    orig=klass._apply_jinja_template
    s=textwrap.dedent(inspect.getsource(orig))
    start=s.index('real_input, media = encoding_dsv41.encode_messages(')
    pos=s.index('prompt_ids = self.tokenizer_manager.tokenizer.encode(real_input)',start)
    s=s[:pos]+s[pos:].replace('prompt_ids = self.tokenizer_manager.tokenizer.encode(real_input)',
            'prompt_ids = _xp_encode_chat(self, request, real_input, is_multimodal, assistant_prefix)',1)
    ns=dict(orig.__globals__);ns['_xp_encode_chat']=encode_chat
    exec(compile('from __future__ import annotations\n'+s,'<xp_dsv41_template>','exec'),ns)
    klass._apply_jinja_template=ns[orig.__name__]
    async_orig=klass._convert_to_internal_request_async
    sync_orig=klass._convert_to_internal_request
    def sync_part(self,request,raw_request=None):
        c=ACTIVE.get(id(request))
        if c is not None:c['worker_start']=now()
        return sync_orig(self,request,raw_request)
    async def convert(self,request,raw_request=None):
        global POOL
        mode=cfg()
        if self.chat_encoding_spec!='dsv41' or not mode['chat'] or not plain(request):
            return await async_orig(self,request,raw_request)
        start=now()
        c={'enabled':True,'mode':mode,'scope':domain(request,raw_request),'detail':{}}
        ACTIVE[id(request)]=c
        try:
            eng=getattr(self.tokenizer_manager,'_xp_encoder',None)
            if (mode.get('overlap') and eng is not None and eng.ready and eng.checked
                and not (request.chat_template_kwargs or {}).get('thinking',mod.envs.SGLANG_DEFAULT_THINKING.get())
                and BUDGET.acquire(blocking=False)):
                try:
                    if POOL is None:POOL=ThreadPoolExecutor(max_workers=2,thread_name_prefix='chat_cpu')
                    c['prepared']=await asyncio.get_running_loop().run_in_executor(POOL,prepare,self,request,mod,eng,c)
                except Exception as err:
                    log('FALLBACK',role=ROLE,run=mode['run'],error=type(err).__name__)
                finally:BUDGET.release()
            c['enq']=now()
            ret=await async_orig(self,request,raw_request)
            end=now()
            payload=ret[0] if isinstance(ret,tuple) else ret
            ids=getattr(payload,'input_ids',None)
            details=c['detail']
            meta=dict(role=ROLE,run=mode['run'],n=len(ids) if ids is not None else 0,
                      salted=bool(getattr(request,'cache_salt',None)),at=round(start,6),finish=round(end,6),wait=round((c.get('worker_start',end)-c['enq'])*1000,3),
                      wall=round(1000*(end-start),3),ahead=round(1000*(c['enq']-start),3),**details)
            if ids is not None and mode.get('digest'):
                meta['hash']=hashlib.sha256(array('I',ids)).hexdigest()
            if mode.get('record'):log('CHAT',**meta)
            return ret
        finally:
            ACTIVE.pop(id(request),None)
    klass._convert_to_internal_request_async=convert
    klass._convert_to_internal_request=sync_part
    klass._xp_installed=True

class Hook(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path,target=None):
        if fullname!=MODEL_CHAT:return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path,target)
        load=spec.loader.exec_module
        def load_chat(mod):
            load(mod)
            patch(mod)
        spec.loader.exec_module=load_chat
        return spec

def install_chat():
    if MODEL_CHAT in sys.modules:
        patch(sys.modules[MODEL_CHAT])
    else:
        sys.meta_path.insert(0,Hook())

