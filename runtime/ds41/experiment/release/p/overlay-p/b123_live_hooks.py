"""Guarded native candidates for the A1+A2+A4 service."""
from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path

INDEX_SCOPE = ContextVar('b123_index_scope', default=(False,False))
QUERY_SCOPE = ContextVar('b123_query_scope', default=(False,False))
SELECTED = json.loads(Path(__file__).with_name('b123-selection.json').read_text())
STEPS = {(r['ratio'],r['width'],r['rows']):r['step'] for r in SELECTED['b1']}
MODEL = 'sglang.srt.models.deepseek_v4'
SEEN = set()


def available_step(q,width,previous,q_lens_cpu,candidate_blocks,layer):
    from general_index_geometry import enlarged_limit
    return enlarged_limit(q,width,previous,q_lens_cpu,candidate_blocks,layer)


def choose_step(q, width, previous, q_lens_cpu, candidate_blocks, layer):
    import torch
    active,_ = INDEX_SCOPE.get()
    if not active or q.dtype!=torch.bfloat16 or torch.cuda.is_current_stream_capturing():
        return previous
    selected=available_step(q,width,previous,q_lens_cpu,candidate_blocks,layer)
    if selected==previous:
        return previous
    free,_=torch.cuda.mem_get_info(q.device)
    if selected*width*4 > min(free//4,(1380<<20)):
        return previous
    shape=(layer,width,q.shape[0],previous,selected)
    if shape not in SEEN:
        print('B123_B1_HIT',*shape,flush=True)
        SEEN.add(shape)
    return selected


def equal_metadata(left,right):
    import torch
    if left is right:
        return True
    if left is None or right is None or type(left) is not type(right):
        return False
    for name in ('mask','request_block_ids','request_masks'):
        a,b = getattr(left,name,None),getattr(right,name,None)
        if a is None or b is None:
            if a is not b:
                return False
        elif isinstance(a,(list,tuple)):
            if len(a)!=len(b) or not all(torch.equal(x,y) for x,y in zip(a,b,strict=True)):
                return False
        elif not torch.equal(a,b):
            return False
    return True


def audit_indexer(function):
    @wraps(function)
    def check(backend,indexer,q,kv,weights,ks,ke,compress_lens,k_slots,lc_per_req,
              q_lens_cpu,page_indices,raw_indices,candidate_blocks,rows_per_chunk):
        import torch
        from r14_attention_live_entry import SCORE_AUDIT,SCORE_LAYER
        active,diagnostic = INDEX_SCOPE.get()
        layer=SCORE_LAYER.get()
        args=(backend,indexer,q,kv,weights,ks,ke,compress_lens,k_slots,lc_per_req,q_lens_cpu)
        width=(int(max(lc_per_req))+3)//4*4 if lc_per_req else 0
        if not active or not diagnostic or available_step(q,width,rows_per_chunk,q_lens_cpu,
                                                          candidate_blocks,layer)==rows_per_chunk:
            return function(*args,page_indices,raw_indices,candidate_blocks,rows_per_chunk)
        old_meta=getattr(backend.forward_metadata,'candidate_metadata',None)
        pages=page_indices.clone()
        raw=raw_indices.clone() if raw_indices is not None else None
        result=function(*args,page_indices,raw_indices,candidate_blocks,rows_per_chunk)
        candidate=getattr(backend.forward_metadata,'candidate_metadata',None)
        backend.forward_metadata.candidate_metadata=old_meta
        token=INDEX_SCOPE.set((False,False))
        score_audit=SCORE_AUDIT.set(False)
        try:
            function(*args,pages,raw,candidate_blocks,rows_per_chunk)
            reference=getattr(backend.forward_metadata,'candidate_metadata',None)
            flags=(torch.equal(pages,page_indices),raw is None or torch.equal(raw,raw_indices),
                   equal_metadata(reference,candidate))
            print('B123_B1_CHECK',layer,width,q.shape[0],q.device.index,*map(int,flags),flush=True)
        finally:
            backend.forward_metadata.candidate_metadata=candidate
            INDEX_SCOPE.reset(token)
            SCORE_AUDIT.reset(score_audit)
        return result
    return check


def query_prepare(module, x, positions, output, batch):
    from r14_attention_live_entry import current_arms,audit_requested
    active=SELECTED['b3'] and 'b3' in current_arms(batch)
    token=QUERY_SCOPE.set((active,active and audit_requested(batch)))
    try:
        return module._compute_q_b(x,positions,output)
    finally:
        QUERY_SCOPE.reset(token)


def project(module, x, positions=None, q_out=None):
    import torch
    layer=module.wq_b
    active,diagnostic=QUERY_SCOPE.get()
    if not active:
        return layer(x)
    from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput

    prequant = isinstance(x,Int8PerTokenInput)
    operand=x.x if prequant else x
    if (not isinstance(operand,torch.Tensor) or operand.dtype!=torch.bfloat16
            or operand.ndim != 2 or operand.shape[1] != 1280 or operand.shape[0] < 32
            or not operand.is_contiguous()):
        return layer(x)
    scheme=getattr(layer,'scheme',None)
    if (getattr(scheme,'w8a8_strategy',None)!=1
            or tuple(layer.weight.shape)!=(1280,32768) or layer.weight.dtype!=torch.int8
            or getattr(layer,'bias',None) is not None
            or not scheme.prequantized_input_eligible or torch.cuda.is_current_stream_capturing()):
        if diagnostic:
            print('B123_B3_PARENT_PATH',module.layer_id,operand.shape[0],operand.device.index,
                  getattr(scheme,'w8a8_strategy',-1),flush=True)
        return layer(x)
    from lightop.quant import per_token_quant_int8
    from sglang.srt.layers.quantization.compressed_tensors import quant_ops

    qint,scale=(x.q,x.scale) if prequant else per_token_quant_int8(x)
    w=layer.weight.t().contiguous()
    import cp8_query
    if (cp8_query.enabled(len(operand)) and not module.q_head_norm and q_out is None
            and module.n_local_heads == 64 and module.head_dim == 512 and module.qk_rope_head_dim == 64
            and positions is not None and positions.is_contiguous() and module.freqs_cis.is_contiguous()
            and qint.is_contiguous() and scale.is_contiguous() and layer.weight_scale.is_contiguous()):
        return cp8_query.fused(qint,w,scale,layer.weight_scale,positions,module.freqs_cis,quant_ops), True
    import stack_evidence as evidence
    if evidence.folder:evidence.hit("q-projection",len(operand))
    candidate=quant_ops.blaslt_scaled_mm(qint,w,scale_a=scale,scale_b=layer.weight_scale,
                                         out_dtype=operand.dtype,bias=None)
    if diagnostic:
        reference,bias=layer(x)
        matched=bias is None and reference.shape==candidate.shape and torch.equal(reference,candidate)
        print('B123_B3_CHECK',module.layer_id,operand.shape[0],operand.device.index,int(matched),flush=True)
    return candidate,None


def model_transform(source):
    if not SELECTED['b3']:
        return source

    def replace(text,old,new):
        if text.count(old)!=1:
            raise RuntimeError('The model source changed at the W8A8 Q boundary')
        return text.replace(old,new,1)
    top,key,rest=source.partition('    def _compute_q_b(')
    body,next_key,tail=rest.partition('    def _compute_kv_to_cache(')
    assert key and next_key
    body=replace(body,'        q, _ = self.wq_b(q)\n',
                       '        from b123_live_hooks import project as _b123_project\n'
                       '        q, _rotated = _b123_project(self,q,positions,q_out)\n'
                       '        if _rotated is True:\n'
                       '            return q.view(-1,64,512)\n')
    source=top+key+body+next_key+tail
    return replace(source,
                   '            q = self._compute_q_b(q_for_wqb, positions, q_out)\n\n        return q, kv\n',
                   '            from b123_live_hooks import query_prepare as _b123_prepare_q\n'
                   '            q = _b123_prepare_q(self,q_for_wqb,positions,q_out,forward_batch)\n'
                   '\n        return q, kv\n')
