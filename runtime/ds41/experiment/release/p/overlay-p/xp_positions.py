"""Emit draft positions directly from the selected target rows. Same integer formula as compute_position."""
from xp_mode import cfg,policy,log
def prepare(batch,device,indices,unified):
    import torch
    if not isinstance(batch.extend_lens,(tuple,list)) or len(batch.extend_lens)!=len(batch.prefix_lens):return None
    hist=batch.prefix_lens
    ext=batch.extend_lens
    n=sum(ext)
    if not ext or not all(isinstance(s,int) and s>=0 for s in (*ext,*hist)) or n<1:return None
    single=len(ext)==1
    if indices is not None:
        if indices.dtype not in (torch.int64,torch.int32) or indices.ndim!=1:return None
        ix=indices.to(dtype=torch.long)
    else:
        if not single:return None
        ix=torch.arange(n,device=device,dtype=torch.long)
    if single:
        pos=ix+hist[0] if hist[0] else ix
        if not unified:return pos,None,None
        slot=batch.req_pool_indices.to(device=device,dtype=torch.long).view(-1)[0].expand_as(ix).contiguous()
        final=torch.full_like(pos,hist[0]+n-1)
        return pos,slot,final
    # Multi-request sparse tails: only build an owner vector for retained rows.
    # Avoid five full-length auxiliary arrays when there are few consumers.
    if ix.numel()*2>=n:return None
    from itertools import accumulate
    ends=list(accumulate(ext))
    starts=[0]+ends[:-1]
    shifts=[a-b for a,b in zip(hist,starts)]
    rows=[ends,shifts]
    if unified:rows.append([a+b-1 for a,b in zip(hist,ext)])
    v=torch.tensor(rows,dtype=torch.long,pin_memory=True).to(device,non_blocking=True)
    owner=torch.bucketize(ix.contiguous(),v[0],right=True)
    pos=ix+v[1].index_select(0,owner)
    if not unified:return pos,None,None
    slot=batch.req_pool_indices.to(device=device,dtype=torch.long).view(-1).index_select(0,owner)
    return pos,slot,v[2].index_select(0,owner)
def adapt(src):
    from textwrap import indent
    a=src.index('    def _forward_prefill(')
    i=src.index('        pin_memory = is_pin_memory_available(device)',a)
    j=src.index('        target_hidden_is_projected = (',i)
    k=src.index('            positions = positions[token_indices]',j)
    b=src.index('\n        hcu_pp_context = (',k)
    c=src[i:j]
    m=src[j:k]
    e=src[k:b]
    left="""        from xp_positions import cfg as _cfgp,policy as _pickp,prepare as _preparep,log as _logp
        _xmode=_cfgp()
        _shadow=_xmode.get('run')=='init'
        _direct=None
        _use_pos=(_pickp(2) or _shadow) and self._is_pd_prefill and self.ps.pp_size==1 and logits_output is not None
        if _use_pos:
            _direct=_preparep(batch,device,logits_output.hidden_states_token_indices,is_unified_kv_triton())
        if _direct is None or _shadow:
"""
    right="""        if _direct is not None:
            if _shadow:
                import torch as _tx
                for _v1,_v2 in zip(_direct,(positions,state_slot,final_pos)):
                    assert (_v1 is None and _v2 is None) or (_v1 is not None and _v2 is not None and _v1.dtype==_v2.dtype and _tx.equal(_v1,_v2))
                _logp('POSCHECK',run=_xmode['run'],whole=sum(batch.extend_lens),kept=int(positions.shape[0]))
            else:
                positions,state_slot,final_pos=_direct
        if _p_measure is not None:
            _p_measure[0].update(pos_fast=_direct is not None,whole=sum(batch.extend_lens),kept=int(positions.shape[0]),
                indexed=token_indices is not None,hidden=list(target_hidden.shape) if target_hidden is not None else None)
"""
    return src[:i]+left+indent(c,'    ')+m+"            if _direct is None or _shadow:\n"+indent(e,'    ')+right+src[b:]

