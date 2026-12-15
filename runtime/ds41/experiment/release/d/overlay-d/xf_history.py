"""Local, exact suffix matching for static linear greedy DSPARK.

Three dispatches per batch. Each request owns an immutable prompt tail,
a short suffix of already committed IDs, and a bounded, request-local
rolling history. The target model still verifies each proposed token.
"""
import importlib, importlib.abc, importlib.machinery, sys
import weakref
from array import array
import torch
import triton
import triton.language as tl
from xp_mode import cfg,policy
_TBL=weakref.WeakKeyDictionary()
_BLOCK=1024
_CAP=1024*1024//4
_N=12
_LAST=(None,None)
_diag=0

@triton.jit
def _lookup(Table,Anchor,Pos,Astride:tl.constexpr,Pstride:tl.constexpr,N:tl.constexpr,
            B:tl.constexpr,G:tl.constexpr,Cap:tl.constexpr):
    b=tl.program_id(1)
    page=tl.program_id(0)
    w=tl.load(Table+b*4+3).to(tl.int32)
    if w==0 or (page-1)*B>=w:return
    T=tl.load(Table+b*4+1).to(tl.pointer_type(tl.int32))
    P=tl.load(Table+b*4+2).to(tl.pointer_type(tl.int32))
    pos=tl.load(Pos+b*Pstride).to(tl.int32)
    if pos!=tl.load(T+N) or tl.load(T+N+1)<N-1:
        tl.store(P+page,0)
        return
    mark=tl.load(Anchor+b*Astride).to(tl.int32)
    v=tl.arange(0,B)+N
    if page==0:
        # Only accepted tokens, excluding this step's input anchor.
        count=tl.load(T+N+2)
        offset=pos-count+v-1
        ok=v+G<=count
        ok=ok & (tl.load(T+16+(offset&(B-1)),ok,-1)==mark)
        for j in tl.static_range(1,N):
            ok=ok & (tl.load(T+16+((offset-j)&(B-1)),ok,-1)==tl.load(T+N-1-j))
        best=tl.max(tl.where(ok,v+Cap,0),0)
    else:
        q=tl.load(Table+b*4).to(tl.pointer_type(tl.int32))
        i=v+(page-1)*B
        ok=i+G<=w
        ok=ok & (tl.load(q+i-1,ok,-1)==mark)
        for j in tl.static_range(1,N):
            ok=ok & (tl.load(q+i-1-j,ok,-1)==tl.load(T+N-1-j))
        best=tl.max(tl.where(ok,i,0),0)
    tl.store(P+page,best)

@triton.jit
def _offer(Table,Draft,vocab,N:tl.constexpr,B:tl.constexpr,
           G:tl.constexpr,Cap:tl.constexpr,M:tl.constexpr):
    b=tl.program_id(0)
    w=tl.load(Table+b*4+3).to(tl.int32)
    if w==0:return
    T=tl.load(Table+b*4+1).to(tl.pointer_type(tl.int32))
    P=tl.load(Table+b*4+2).to(tl.pointer_type(tl.int32))
    page=tl.arange(0,M)
    pages=tl.cdiv(w,B)+1
    best=tl.max(tl.load(P+page,page<pages,0),0)
    if best==0:return
    i=tl.arange(0,16)
    if best>Cap:
        base=tl.load(T+N)-tl.load(T+N+2)+best-Cap
        nxt=tl.load(T+16+((base+i)&(B-1)),i<G,0)
    else:
        q=tl.load(Table+b*4).to(tl.pointer_type(tl.int32))
        nxt=tl.load(q+best+i,i<G,0)
    good=(tl.min(nxt,0)>=0)&(tl.max(nxt,0)<vocab)
    tl.store(Draft+b*G+i,nxt,good & (i<G))

@triton.jit
def _keep(Table,Pos,Verified,Commit,S:tl.constexpr,V:tl.constexpr,C:tl.constexpr,
          N:tl.constexpr,B:tl.constexpr,G:tl.constexpr):
    b=tl.program_id(0)
    if tl.load(Table+b*4+3)==0:return
    T=tl.load(Table+b*4+1).to(tl.pointer_type(tl.int32))
    c=tl.load(Commit+b*C).to(tl.int32)
    pos=tl.load(Pos+b*S).to(tl.int32)
    i=tl.arange(0,16)
    fresh=tl.load(T+N)==pos
    valid=tl.where(fresh,tl.load(T+N+1),0)
    count=tl.where(fresh,tl.load(T+N+2),0)
    start=c+i-(N-1)
    newer=tl.load(Verified+b*V+start,(i<N-1)&(start>=0)&(start<=G),0).to(tl.int32)
    shifted=tl.load(T+c+i,(i<N-1)&(start<0),0)
    added=tl.load(Verified+b*V+i,i<c,0).to(tl.int32)
    tl.debug_barrier()
    tl.store(T+i,tl.where(start>=0,newer,shifted),i<N-1)
    tl.store(T+16+((pos+i)&(B-1)),added,i<c)
    tl.store(T+N,pos+c)
    tl.store(T+N+1,tl.minimum(N-1,valid+c))
    tl.store(T+N+2,tl.minimum(B,count+c))

def _layer(req,device):
    ids=req.origin_input_ids
    n=len(ids)
    if (n<_N+16 or req.is_retracted or getattr(req,'multimodal_inputs',None) is not None
            or isinstance(ids,(str,bytes))):return
    x=_TBL.get(req)
    if x is None or x[0] != n or x[1]!=id(ids) or x[2].device!=device:
        if isinstance(ids,array) and ids.itemsize==4 and ids.typecode in 'iI':
            v=torch.frombuffer(ids,dtype=torch.int32)
        else:v=torch.tensor(ids[-_CAP:],dtype=torch.int32)
        prompt=v[-_CAP:].to(device=device,dtype=torch.int32,non_blocking=True,copy=True)
        tail=torch.empty((_BLOCK+16,),dtype=torch.int32,device=device)
        tail[:_N-1].copy_(prompt[-(_N-1):])
        tail[_N:_N+3].copy_(torch.tensor((n,_N-1,0),dtype=torch.int32),non_blocking=True)
        pages=triton.cdiv(len(prompt),_BLOCK)+1
        partial=torch.empty((pages,),dtype=torch.int32,device=device)
        desc=(prompt.data_ptr(),tail.data_ptr(),partial.data_ptr(),len(prompt))
        x=(n,id(ids),prompt,tail,partial,pages,desc)
        _TBL[req]=x
    return x

def _batch(reqs,device):
    global _LAST
    rows=[_layer(q,device)for q in reqs]
    width=max(x[5]if x else 0 for x in rows)
    if not width:return
    key=tuple(x[6]if x else (0,0,0,0)for x in rows)
    if _LAST[0]!=key or _LAST[1].device!=device:
        v=torch.tensor(key,dtype=torch.int64,pin_memory=True)
        _LAST=(key,v.to(device=device,non_blocking=True))
    return rows,_LAST[1],width

def propose(worker,batch,draft,anchors,pos,sampling):
    if (not policy(5) or not batch.reqs or draft.ndim!=2 or len(batch.reqs)!=draft.shape[0]
            or not 0<draft.shape[1]<=15 or not draft.is_contiguous() or not draft.is_cuda
            or draft.dtype not in (torch.int32,torch.int64) or batch.has_grammar
            or batch.return_logprob or sampling is None or not sampling.is_all_greedy
            or getattr(worker,'_simulate_acc_greedy',False)
            or worker._verify_planner.mode_value!='static'
            or torch.cuda.is_current_stream_capturing()):return
    from sglang.srt.speculative.dspark_components.dspark_verify import verify_logits_adjustments_are_noop
    if not verify_logits_adjustments_are_noop(sampling):return
    return _predict(batch.reqs,draft,anchors,pos,worker.model_runner.model_config.vocab_size,cfg().get('record'))

def _predict(reqs,draft,anchors,pos,vocab,audit):
    info=_batch(reqs,draft.device)
    if not info:return
    rows,table,pages=info
    count,g=draft.shape
    if audit:old=draft.clone()
    _lookup[(pages,count)](table,anchors,pos,anchors.stride(0),pos.stride(0),
                           _N,_BLOCK,g,_CAP,num_warps=4)
    _offer[(count,)](table,draft,vocab,_N,_BLOCK,g,_CAP,512,num_warps=1)
    if audit:
        for b,x in enumerate(rows):
            if not x:continue
            n,_,prompt,tail,partial,_,_=x
            k=int(partial.max())
            changed=not torch.equal(old[b],draft[b])
            if k>_CAP:
                end=int(tail[_N])
                c=int(tail[_N+2])
                recent=tail[16:].tolist()
                truth=[recent[(end-c+t)%_BLOCK]for t in range(k-_CAP-_N,k-_CAP+g)]
                assert _N<=k-_CAP<=c-g
            elif k:truth=prompt[k-_N:k+g].tolist()
            else:assert not changed
            if k:
                assert truth[:_N]==tail[:_N-1].tolist()+[int(anchors[b])]
                assert truth[_N:]==draft[b].tolist()
            print("X449F_PROPOSAL",n,int(pos[b]),int(tail[_N]),int(k!=0),int(changed),int(k>_CAP),flush=True)
    return rows,table
def confirm(info,seq,verified,commit):
    if info:
        rows,table=info
        assert verified.stride(1)==1
        _keep[(len(rows),)](table,seq,verified,commit,seq.stride(0),verified.stride(0),commit.stride(0),
                            _N,_BLOCK,verified.shape[1]-1,num_warps=1)
def patch(text):
    a="        draft_tokens = draft_block.draft_tokens\n        if coordination_plan is not None:\n"
    assert text.count(a)==1
    text=text.replace(a,"        draft_tokens = draft_block.draft_tokens\n        import xf_history as _xf_h\n        _xf_rows=_xf_h.propose(self,batch,draft_tokens,draft_block_ids[:,0],prefix_lens,sampling_info)\n        if coordination_plan is not None:\n")
    b="        self.model_runner.ngram_embedding_manager.update_after_verify(\n"
    assert text.count(b)==1
    return text.replace(b,"        _xf_h.confirm(_xf_rows,prefix_lens,verify_ids_2d,accept.commit_lens)\n"+b)

_mod='sglang.srt.speculative.dspark_components.dspark_worker_v2'
class DHook(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path,target=None):
        if fullname!=_mod:return
        spec=importlib.machinery.PathFinder.find_spec(fullname,path,target)
        def prepare(mod):
            loader=spec.loader
            text=patch(loader.get_source(fullname))
            exec(compile(text,spec.origin,'exec'),mod.__dict__)
            print('X449F_HISTORY_READY',_N,_CAP,flush=True)
        spec.loader.exec_module=prepare
        return spec

def install():
    if _mod in sys.modules:raise RuntimeError('Load the X449F history module before the DSPARK worker')
    sys.meta_path.insert(0,DHook())
