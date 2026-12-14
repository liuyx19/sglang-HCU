"""Map packed SWA halos and valid CP rows without gathering BF16 K."""
from dataclasses import dataclass

@dataclass(frozen=True)
class WireLayout:
    extends: tuple
    halos: tuple
    page: int
    ranks: int

    @property
    def rows(self):
        return sum(self.extends)

    @property
    def current_pages(self):
        return (self.rows+self.ranks*self.page-1)//(self.ranks*self.page)

    @property
    def packet_pages(self):
        return self.current_pages+(sum(self.halos)+self.page-1)//self.page

    def parts(self):
        cur=old=flat=0
        for e,h in zip(self.extends,self.halos,strict=True):
            yield cur,old,flat,e,h
            cur+=e;old+=h;flat+=h+e

def layout(batch,window,page=256,ranks=8):
    c=batch.seq_lens_cpu;e=batch.extend_seq_lens_cpu
    if c is None or e is None or len(c)!=len(e) or len(e)==0:return None
    ext=tuple(map(int,e))
    hist=tuple(min(int(n)-k,window-1) for n,k in zip(c,ext))
    if min(ext)<=0 or min(hist)<0:return None
    return WireLayout(ext,hist,page,ranks)

def wire_map(plan,owner,physical):
    """Slot IDs are request-interleaved [halo_i,current_i], in the backend's order."""
    import torch
    data=physical.device
    cur=torch.arange(plan.rows,device=data,dtype=torch.int32)
    current=cur.remainder(plan.ranks)*(plan.packet_pages*plan.page)+cur//plan.ranks
    halo=torch.arange(sum(plan.halos),device=data,dtype=torch.int32)+plan.current_pages*plan.page
    pieces=[];old_reads=[]
    for cur,old,flat,e,h in plan.parts():
        if h:
            pieces.append(halo[old:old+h]+owner*plan.packet_pages*plan.page)
            old_reads.append(physical[flat:flat+h])
        pieces.append(current[cur:cur+e])
    indices=torch.cat(pieces).to(physical.dtype)
    indices.masked_fill_(physical<0,-1)
    return current,halo,indices,torch.cat(old_reads) if old_reads else physical[:0]

def launch(pool,state,query_indices,owner_buffer,staging,page,original):
    import torch
    from sglang.kernels.ops.attention.dsv4 import fused_k_norm_rope_flashmla
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.layers.utils import hcu_cp_utils as cp
    from sglang.srt.runtime_context import get_parallel
    from r14_attention_swa_halo import copy_paged_rows
    from r14_attention_m139_paged_live import Wire

    plan=layout(state.batch,pool.sliding_window,page,pool.cp_size)
    rank=pool.cp_rank
    v=state.values; kv=v['kv'];pos=v['positions'];slots=v['swa_loc']
    valid=max(0,(plan.rows+plan.ranks-1-rank)//plan.ranks)
    assert pos.numel()>=plan.rows and slots.numel()>=plan.rows and len(kv)>=valid
    assert original.numel()==plan.rows+sum(plan.halos)
    cache=getattr(state.batch,'_stack_ragged_swa',None)
    identity=(plan,state.owner,original.data_ptr(),pos.data_ptr(),slots.data_ptr())
    if cache is None or cache[0]!=identity:
        current,halo,wire,past=wire_map(plan,state.owner,original)
        locations=torch.arange(valid,device=kv.device,dtype=torch.int32)
        positions=pos[rank:plan.rows:plan.ranks].contiguous()
        cache=identity,current,halo,wire,past,locations,positions,original,pos,slots
        state.batch._stack_ragged_swa=cache
    _,current,halo,wire,past,locations,positions,*_=cache
    cards=get_parallel().attn_cp_group
    stride=staging.stride(0)
    with cp.use_symmetric_memory(cards,disabled=not cp.is_allocation_symmetric()):
        send=torch.empty((plan.packet_pages,stride),device=kv.device,dtype=torch.uint8)
        recv=torch.empty((plan.ranks*plan.packet_pages,stride),device=kv.device,dtype=torch.uint8)
    with pool._broadcast_slots.launch('swa',state.layer,query_indices.device):
        if valid:
            fused_k_norm_rope_flashmla(kv=kv[:valid],kv_weight=v['kv_weight'],eps=v['eps'],freqs_cis=v['freqs_cis'],
                positions=positions,out_loc=locations,kvcache=send,page_size=page,layout=KVLayout.V4)
        if owner_buffer is not None and len(past):copy_paged_rows(owner_buffer,past,send,halo,page,block=4)
        cp.attn_cp_all_gather_into_tensor(recv,send)
        if owner_buffer is not None:copy_paged_rows(recv,current,owner_buffer,slots[:plan.rows],page,block=8)
        stream=torch.cuda.current_stream(kv.device)
        for t in (send,recv,current,halo,wire,past,locations,positions,original,*v.values()):
            if isinstance(t,torch.Tensor):t.record_stream(stream)
    import stack_evidence as evidence
    if evidence.folder:evidence.hit("ragged-swa",state.layer,len(plan.extends),plan.rows,sum(plan.halos))
    pool._m139_wire=Wire(state.layer,state,recv,wire,original,owner_buffer,page)
