"""Enter the existing late-layer row layout after the last full KV producer."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps

ACTIVE=ContextVar('terminal_live_rows',default=None)

@dataclass
class Window:
    tail: object
    batch: object
    after: object=None
    restore: object=None

def settings():
    import subchain_runtime as runtime
    return runtime.spec() if runtime.CONTROL[0]==3 else {}

@contextmanager
def source(tail,batch):
    from sglang.srt.layers.dp_attention import get_local_dp_buffer_len,set_local_dp_buffer_len
    win=Window(tail,batch);key=ACTIVE.set(win)
    try:yield win
    finally:
        if win.restore is not None:
            batch.attn_cp_metadata,size=win.restore
            set_local_dp_buffer_len(size)
        ACTIVE.reset(key)

def wants(tail,batch):
    plan=settings()
    if not (plan.get('compact_terminal_rows') or plan.get('terminal_row_capture')):return False
    if tail is None or tail.cp_metadata is None or batch.attn_cp_metadata is None:return False
    if any(getattr(batch,k,False) for k in ('encoder_swa_replay','return_logprob','return_hidden_states','return_pooled_hidden_states')):return False
    if not batch.forward_mode.is_extend_without_speculative():return False
    a=batch.attn_cp_metadata.per_rank_actual_token;b=tail.cp_metadata.per_rank_actual_token
    return a is not None and b is not None and len(a)==len(b) and 0<max(b)<max(a)

def compact(y,residual,stats):
    import torch
    from sglang.srt.layers.dp_attention import get_local_dp_buffer_len,set_local_dp_buffer_len
    win=ACTIVE.get()
    if win is None or not settings().get('compact_terminal_rows') or not isinstance(y,torch.Tensor) or torch.cuda.is_current_stream_capturing():
        return y,residual,stats
    t,b=win.tail,win.batch
    # The attention output and every HC statistic is row-major. A different
    # representation must use its native handoff.
    items=() if stats is None else stats
    if not isinstance(items,(list,tuple)) or not all(torch.is_tensor(v) and v.ndim and v.shape[0]==len(y) for v in (residual,*items)):
        return y,residual,stats
    out=t.rows(y);res=t.rows(residual)
    selected=tuple(t.rows(v) for v in items) if stats is not None else None
    win.restore=b.attn_cp_metadata,get_local_dp_buffer_len()
    b.attn_cp_metadata=t.cp_metadata
    set_local_dp_buffer_len(sum(t.cp_metadata.per_rank_actual_token))
    win.after=t
    return out,res,selected

def audit(moe,x,result,batch):
    import hashlib,json,torch
    from pathlib import Path
    from sglang.srt.runtime_context import get_parallel
    win=ACTIVE.get()
    if win is None:return
    dest=settings().get('terminal_row_capture')
    if not dest:return
    def digest(v):
        return hashlib.sha256(v.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    def live(v):
        n=win.tail.token_indices.numel()
        return (win.tail.real_rows(v) if win.after is None else v[:n]).contiguous()
    rx,ry=live(x),live(result)
    rank=get_parallel().attn_cp_rank
    data=dict(layer=moe.layer_id,rank=rank,ends=list(map(int,batch.seq_lens_cpu)),full_or_compact_rows=len(x),live=len(rx),
              compacted=win.after is not None,x=digest(rx),y=digest(ry))
    f=Path(dest)/('live%d.jsonl'%rank)
    with f.open('a') as out:out.write(json.dumps(data)+'\n')

def transform(s):
    def replace(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    marker='                state = self.layers[i].forward_hc_pre_from_prev(\n'
    j=s.index(marker);k=s.index('                )\n',j)+len('                )\n')
    call=s[j:k]
    block="""                from terminal_rows import source as _source, wants as _wants
                if (tail is not None and i+1==self.late_layer_start
                        and self.layers[i].self_attn.attn_tp_size==1 and _wants(tail,forward_batch)):
                    with _source(tail,forward_batch) as _win:
CALL                        if _win.after is not None:
                            forward_batch._general_compact_state=state
                else:
PLAIN"""
    replace(call,block.replace('CALL',''.join('        '+line for line in call.splitlines(True))).replace('PLAIN',''.join('    '+line for line in call.splitlines(True))))
    replace('                state = state.take_rows(tail.rows)\n',"""                if getattr(forward_batch,'_general_compact_state',None) is state:
                    del forward_batch._general_compact_state
                else:
                    state=state.take_rows(tail.rows)
""")
    marker='                return mhc.run_attn_post(\n'
    replace(marker,"""                from terminal_rows import compact as _compact
                y,residual,attn_precomputed=_compact(y,residual,attn_precomputed)
"""+marker)
    marker='        return run_ffn_hc(run_attn_hc(state))\n'
    replace(marker,"""        state=run_attn_hc(state)
        from terminal_rows import ACTIVE as _terminal_scope
        _win=_terminal_scope.get()
        if _win is not None and _win.after is not None:
            if input_ids is not None:input_ids=_win.after.rows(input_ids)
            if input_ids_global is not None:input_ids_global=_win.after.rows(input_ids_global)
        return run_ffn_hc(state)
""")
    return s
