"""Use native full-width FlashMLA only for an unpadded C2 Reuse chunk."""

from pathlib import Path


def sparse_attention(native,backend,cache,core,batch,layer,ratio,**inputs):
    # Preserve the variable-width entrypoint for all other attention calls.
    if ratio!=2 or layer not in (3,4,5,6,7,9,10,11,12,13,15,16,17,18,19):
        return native(**inputs)
    from r14_attention_live_entry import MODE_FILE,audit_requested

    active = getattr(batch,'_r14_m16_enabled',None)
    if active is None:
        active = MODE_FILE is not None and 'm16' in Path(MODE_FILE).read_text().strip().split('+')
        batch._r14_m16_enabled = active
    if not active:
        return native(**inputs)

    import torch
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    hints = (batch.extend_prefix_lens_cpu,batch.extend_seq_lens_cpu,batch.seq_lens_cpu)
    indices,q,lengths = inputs['indices'],inputs['q'],inputs['topk_length']
    if (batch.forward_mode != ForwardMode.EXTEND or not backend.is_dsv41 or
            core.request_window_layout is not None or cache.swa_indices is not None or
            cache.swa_window_size!=128 or backend.forward_metadata.late_layer_tail is not None or
            any(hint is None or not len(hint) for hint in hints) or len({len(hint) for hint in hints})!=1 or lengths is None or
            indices.shape!=(q.shape[0],1,640) or lengths.shape!=(q.shape[0],) or
            q.shape[1:]!=(64,512) or not q.is_cuda or torch.cuda.is_current_stream_capturing()):
        return native(**inputs)
    if not all(int(p)>=1024 and int(n)>0 and int(n)%8==0 and int(p)+int(n)==int(t) for p,n,t in zip(*hints)):
        return native(**inputs)
    prefix,extent,total = (sum(map(int,hint)) for hint in hints)
    parallel = get_parallel()
    # Positional SWA is exactly 128 and the compressed prefix exactly 512.
    # A divisible CP8 chunk has no synthetic query rows.
    if (parallel.attn_cp_size!=8 or prefix<1024 or prefix+extent!=total or
            extent!=8*q.shape[0] or cache.num_qo_tokens!=q.shape[0]):
        return native(**inputs)

    diagnostic = audit_requested(batch)
    reference = None
    if diagnostic:
        if not bool((lengths==640).all()):
            print('R14_M16_INVALID_LENGTH',total,layer,parallel.attn_cp_rank,q.shape[0],flush=True)
            return native(**inputs)
        reference = native(**inputs)
    import stack_evidence as evidence
    if evidence.folder:evidence.hit("full-width",layer,len(hints[0]),extent)
    inputs['topk_length'] = None
    result = native(**inputs)
    if diagnostic:
        exact = [torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
                 for a,b in zip(reference,result,strict=True)]
        print('R14_M16_CHECK',total,layer,parallel.attn_cp_rank,q.shape[0],
              *map(int,exact),flush=True)
    return result


def transform(source):
    head,marker,tail = source.partition('    def _forward_prefill_sparse(\n')
    body,boundary,rest = tail.partition('\n    def ')
    anchor = '        o, _, _ = flash_mla_sparse_fwd(\n            q=q_flat,\n'
    if not marker or not boundary or body.count(anchor)!=1:
        raise RuntimeError('Could not locate the full-width attention consumer')
    insert = '''        from r14_attention_m16_live import sparse_attention as _r14_full_width

        o, _, _ = _r14_full_width(
            flash_mla_sparse_fwd, self, cache, core_attn_metadata, forward_batch,
            layer_id, compress_ratio, q=q_flat,
'''
    return head+marker+body.replace(anchor,insert,1)+boundary+rest
