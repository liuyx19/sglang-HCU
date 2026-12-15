"""Schedule DG score shards for long CP8 contexts."""
import torch
import cp8_attention

# Balance a quarter-megabyte per 32-row score tile against useful Q shards.
def plan(m,kl):
    budget=1<<20
    split=min(32,max(8,1 << (max(1,budget//kl).bit_length()-1)))
    split=min(split,1 << (max(1,m//128).bit_length()-1))
    return split,int(m<=128*split)

def wrap(original, dg, spec):
    def dispatch(native,scratch,q,kv,weights,start,stop,width,**options):
        def parent():
            return original(native,scratch,q,kv,weights,start,stop,width,**options)
        qr = q[0]
        m,kl = len(qr),len(kv[0])
        sp=dg.policy()
        key=m,kl,width
        if (not cp8_attention.active() or not cp8_attention.on(8) or not sp or sp["arm"]!="B"
                or sp.get("only") or "score" not in sp["enabled"] or kl!=width
                or kl>1<<20 or m*kl>=1<<31 or
                m < 512 or kl < 8192 or options.get("candidate_blocks") is not None or
                qr.shape[1:]!=(32,128) or q[1] is not None or kv[0].shape!=(kl,64) or
                qr.dtype!=torch.bfloat16 or kv[0].dtype not in (torch.int8,torch.uint8)
                or kv[1].dtype!=torch.int32 or weights.dtype!=torch.float32 or start.dtype!=torch.int32
                or stop.dtype!=torch.int32 or weights.shape!=(m,32) or start.shape!=(m,)
                or stop.shape!=(m,) or kv[1].shape!=(kl,) or width%4 or
                not all(v.is_contiguous() and v.device==qr.device for v in (qr,*kv,weights,start,stop))
                or torch.cuda.is_current_stream_capturing()):
            return parent()
        if scratch is not None:
            import r14_attention_live_entry as entry
            import r14_attention_score_m4_live as m4
            if m4.ACTIVE.get() and (entry.SCORE_LAYER.get(),kl,m) in m4.selection():return parent()
            if sp.get("reuse_masked") and entry.CONFIG.get("a1_mode")=="masked":return parent()
        checking=cp8_attention.check("score-"+str(kl.bit_length()),m)
        spec=sp
        f = dg.function(spec["dir"]+"/score.so",spec["hash"]["score.so"],"dg_hist_score")
        stream = torch.cuda.current_stream(qr.device).cuda_stream
        ptr = [v.data_ptr() for v in (qr,*kv,weights,start,stop)]
        if scratch is not None and (not scratch.is_contiguous() or scratch.numel()<m*width
                                    or scratch.device!=qr.device or scratch.dtype!=torch.float32):
            return parent()
        if checking:ref = parent().view(torch.int32).cpu()
        out = (scratch.view(-1)[:m*width].view(m,width)
               if scratch is not None
               else torch.empty((m,width),device=qr.device,dtype=torch.float32))
        def run(splits,mode):
            rc = f(*ptr,out.data_ptr(),m,kl,width,splits,mode,stream)
            if rc:
                raise RuntimeError(("R5 score",rc))
            return out
        if checking:
            run(*plan(m,kl))
            if any(not torch.equal(x.cpu(),y) for x,y in zip(out.view(torch.int32).split(64),ref.split(64))):
                raise ValueError(("score mismatch",key))
        else:
            run(*plan(m,kl))
        return out
    return dispatch
