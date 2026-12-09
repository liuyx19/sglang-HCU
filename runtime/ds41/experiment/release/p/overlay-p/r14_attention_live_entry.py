"""Extend the accepted R14 attention overlays with replay-qualified options."""

from contextvars import ContextVar
from functools import wraps
import importlib
import json
import os
from pathlib import Path

import module_scope_c2_pair_entry
import b123_live_hooks as b123
import module_entry
from r14_attention_native import ScoreWorkspace, exchange_pair


import r14_attention_score_m4_live as _m4_score


BACKEND = 'sglang.srt.layers.attention.deepseek_v4_backend'
CONFIG = json.loads(Path(__file__).with_name('r14-attention-selection.json').read_text())
SCORES_OBSERVED = set()
SCORE_LAYER = ContextVar('r14_attention_score_layer', default=None)
SCORE_AUDIT = ContextVar('r14_attention_score_audit', default=False)
SCORE_D3 = ContextVar('r14_attention_l20_scope', default=False)
SCORE_J1 = ContextVar('r14_attention_c2_scope', default=())
SCORE_E1 = ContextVar('r14_attention_score_width', default=None)
MODE_FILE = os.environ.get('SCNET_R14_ATTENTION_MODE_FILE')


def replace(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError('The R14 backend differs at an attention candidate boundary')
    return source.replace(old, new, 1)


def current_arms(batch):
    if MODE_FILE is None:
        return ('a1','a2','a4')
    cached = getattr(batch,'_r14_attention_arms',None)
    if cached is not None:
        return cached
    nonce = os.environ['SCNET_R14_ATTENTION_AUDIT']
    prefix = f'r14-attention-{nonce}-'
    rids = getattr(batch,'rids',None)
    explicit = {rid[len(prefix):].split('-',1)[0] for rid in (rids or ())
                if rid.startswith(prefix)}
    if len(explicit)==1 and rids and all(rid.startswith(prefix) for rid in rids):
        modes, = explicit
    else:
        try:
            modes = Path(MODE_FILE).read_text().strip()
        except FileNotFoundError:
            modes = 'none'
    arms = frozenset(modes.split('+')) if modes != 'none' else frozenset()
    batch._r14_attention_arms = arms
    return arms


def with_scoring_layer(function):
    @wraps(function)
    def forward(backend, layer, x, q_lora, pos, forward_batch, *args, **kwargs):
        arms = current_arms(forward_batch)
        layer_id = layer.layer_id if 'a1' in arms else None
        enabled_b1 = 'b1' in arms
        b1_token = b123.INDEX_SCOPE.set((enabled_b1,enabled_b1 and audit_requested(forward_batch)))
        m4_token = _m4_score.ACTIVE.set(layer_id is not None and _m4_score.enabled_in_batch(forward_batch,MODE_FILE))
        token = SCORE_LAYER.set(layer_id)
        arms = current_arms(forward_batch)
        d3 = SCORE_D3.set(layer_id == 20 and 'd3' in arms)
        c2 = SCORE_J1.set(tuple(a for a in ('j1','j2') if a in arms) if layer_id in (2,8,14) else ())
        width_scope = None
        if layer_id == 20 and 'e1' in arms:
            from attention_score_width import width_scope as _width_scope

            choices = {(row['context'],row['rows']) for row in CONFIG['e1']}
            lengths = kwargs.get('q_lens_cpu', args[-1] if args else [])
            width_scope = _width_scope(backend,layer,q_lora,forward_batch,lengths,choices)
        e1 = SCORE_E1.set(width_scope)
        audit = SCORE_AUDIT.set(layer_id is not None and audit_requested(forward_batch))
        try:
            return function(backend, layer, x, q_lora, pos, forward_batch, *args, **kwargs)
        finally:
            SCORE_AUDIT.reset(audit)
            _m4_score.ACTIVE.reset(m4_token)
            _m4_score.SAMPLE.set(None)
            SCORE_LAYER.reset(token)
            SCORE_D3.reset(d3)
            SCORE_J1.reset(c2)
            SCORE_E1.reset(e1)
            b123.INDEX_SCOPE.reset(b1_token)
    return forward


def create_score_scope(q, width, step, q_lens_cpu, blocks):
    import torch

    if (blocks is not None or len(q_lens_cpu) != 1 or q_lens_cpu[0] != q.shape[0]
            or q.dtype != torch.bfloat16 or q.shape[1:] != (32,128)
            or torch.cuda.is_current_stream_capturing()):
        return None
    matches = {(r['ratio'],r['context'],r['rows']) for r in CONFIG.get('a1', [])}
    if SCORE_D3.get():
        matches.update((r['ratio'],r['context'],r['rows']) for r in CONFIG['d3'])
    for arm in SCORE_J1.get():
        matches.update((r['ratio'],r['context'],r['rows']) for r in CONFIG[arm])
    layer = SCORE_LAYER.get()
    ratio = 1 if layer == 20 else 2 if layer in (2,8,14) else None
    if ratio is None or not any(r == ratio and (c//r+3)//4*4 == width and n == q.shape[0]
                                for r,c,n in matches):
        return None
    signature = (layer,width,q.shape[0])
    if signature not in SCORES_OBSERVED:
        SCORES_OBSERVED.add(signature)
        print('R14_ATTN_A1',*signature,flush=True)
    scratch = torch.empty((min(step,q.shape[0]),width),dtype=torch.float32,device=q.device)
    return scratch


def compute_score(native, scratch, q, kv, weights, start, stop, width, **options):
    import torch

    if scratch is None:
        return native(q,kv,weights,start,stop,width,**options)
    output = scratch.view(-1)[:q[0].shape[0]*width].view(q[0].shape[0],width)
    if _m4_score.ACTIVE.get():
        tuned = _m4_score.run(SCORE_LAYER.get(),SCORE_AUDIT.get(),native,output,
                              q,kv,weights,start,stop,width,options)
        if tuned is not None:
            return tuned
    elif SCORE_AUDIT.get() and (SCORE_LAYER.get(),width,q[0].shape[0]) in _m4_score.served_widths():
        print('R14_M4_MODE_DISABLED',SCORE_LAYER.get(),width,q[0].shape[0],q[0].device.index,flush=True)
    binding = ScoreWorkspace(output,CONFIG['a1_mode']=='masked')
    with binding:
        result = native(q,kv,weights,start,stop,width,**options)
    if binding.allocations != 1 or result.data_ptr() != output.data_ptr():
        raise RuntimeError('The installed scorer no longer uses the measured output allocation')
    if SCORE_AUDIT.get():
        from sglang.srt.runtime_context import get_parallel

        total = q[0].shape[0]
        rows = torch.tensor(sorted({0,total//2,total-1}),device=q[0].device,dtype=torch.int64)
        lo,hi = start.index_select(0,rows),stop.index_select(0,rows)
        reference = native((q[0].index_select(0,rows),None),kv,weights.index_select(0,rows),lo,hi,width,**options)
        sampled = result.index_select(0,rows)
        mask = torch.arange(width,device=result.device)[None,:] < (hi-lo)[:,None]
        exact = torch.equal(sampled[mask],reference[mask])
        print('R14_ATTN_A1_AUDIT',SCORE_LAYER.get(),get_parallel().attn_cp_rank,int(exact),flush=True)
        if SCORE_J1.get():
            print('J1_ATTN_C2_CHECK',width,SCORE_LAYER.get(),get_parallel().attn_cp_rank,int(exact),flush=True)
        if SCORE_D3.get():
            print('D3_ATTN_SCORE_AUDIT',width,total,get_parallel().attn_cp_rank,int(exact),flush=True)
    return result


def audit_requested(batch):
    nonce = os.environ.get('SCNET_R14_ATTENTION_AUDIT')
    rids = getattr(batch, 'rids', None)
    return bool(nonce and rids and rids[0].startswith(f'r14-attention-{nonce}-'))


def materialize_extra(native, backend, cache, pool, metadata, layer, ratio, batch,
                      packed, flat_ids, indices, lengths, output, topk, page, **options):
    import torch
    from sglang.srt.runtime_context import get_parallel

    choices = {(item['context'],item['rows']) for item in CONFIG.get('a2', [])}
    if 'c1' in current_arms(batch):
        choices.update((item['context'],item['rows']) for item in CONFIG['cycle_c1'])
    spans = getattr(batch,'seq_lens_cpu',None)
    source = pool.source_layer_of(layer) if hasattr(pool,'source_layer_of') else None
    # The packed page owner and its staging generation already have their own
    # read-reuse contract. The additional state owns only the materialized view.
    if ('a2' not in current_arms(batch) or ratio != 2 or source not in (2,8,14)
            or get_parallel().attn_cp_size != 8 or spans is None or len(spans) != 1
            or (int(spans[0]),indices.shape[0]) not in choices
            or getattr(pool,'_extra_full_read_key',None) != (ratio,source)
            or torch.cuda.is_current_stream_capturing()):
        backend._r14_materialized_extra = None
        return native(packed,flat_ids,indices,lengths,output,topk,page,**options)
    page_state = pool._batch_active_pages[pool._extra_family_name(ratio)]
    if page_state.selected_pages is None:
        backend._r14_materialized_extra = None
        return native(packed,flat_ids,indices,lengths,output,topk,page,**options)
    # Remapping the same logical IDs may allocate a new tensor on each layer.
    key = (id(cache),id(cache.compressed[ratio]),source,packed.data_ptr(),
           page_state.selected_pages.data_ptr(),flat_ids.numel(),
           metadata.sparse_raw_indices(ratio).data_ptr(),output.data_ptr(),tuple(output.shape),
           tuple(indices.shape),topk,page)
    previous = getattr(backend,'_r14_materialized_extra',None)
    audit = audit_requested(batch)
    if previous and previous[0] == key and previous[1] + 1 == layer:
        _,_,mapped,valid = previous
        if audit:
            copied = indices.clone()
            check = torch.empty_like(output)
            count = native(packed,flat_ids,copied,lengths,check,topk,page,**options)
        indices[:,:topk].copy_(mapped)
        if audit:
            columns = torch.arange(topk,device=indices.device)[None,:]
            usable = columns < lengths.reshape(-1,1)
            source_ids = copied[:,:topk]
            usable &= (source_ids >= 0) & (source_ids < output.shape[0])
            selected_rows = torch.zeros(output.shape[0],dtype=torch.bool,device=indices.device)
            selected_rows.scatter_(0,source_ids[usable].to(torch.int64),True)
            same = bool(torch.equal(copied,indices) and torch.equal(count,valid)
                        and int(selected_rows.sum()) == int(valid.item())
                        and torch.equal(output[selected_rows],check[selected_rows]))
            print('R14_ATTN_A2',int(spans[0]),layer,get_parallel().attn_cp_rank,int(same),flush=True)
        backend._r14_materialized_extra = (key,layer,mapped,valid)
        return valid
    result = native(packed,flat_ids,indices,lengths,output,topk,page,**options)
    backend._r14_materialized_extra = (key,layer,indices[:,:topk].clone(),result)
    return result


def tail_latent(backend, layer, x, batch, total, req, pos, gather, pool_pairs):
    import torch
    from sglang.srt.layers.attention.dsa.utils import is_dsa_prefill_cp_round_robin_split
    from sglang.srt.layers.cp.utils import enable_cp_v2
    from sglang.srt.runtime_context import get_parallel

    choices = {(item['context'],item['layer']) for item in CONFIG.get('a4', [])}
    prefix = batch.extend_prefix_lens_cpu
    meta = batch.attn_cp_metadata
    if ('a4' not in current_arms(batch) or total not in (31696,30624) or x.shape != (total//8,5120)
            or x.dtype != torch.bfloat16 or not x.is_cuda
            or torch.cuda.is_current_stream_capturing() or prefix is None
            or len(prefix) != 1 or int(prefix[0]) % 2
            or list(batch.extend_seq_lens_cpu) != [total]
            or (int(prefix[0])+total, layer.layer_id) not in choices
            or not batch.forward_mode.is_context_parallel_extend()
            or not is_dsa_prefill_cp_round_robin_split() or enable_cp_v2() or meta is None
            or getattr(meta, 'gather_index', None) is not None):
        return None
    parallel = get_parallel()
    if parallel.attn_cp_size != 8:
        return None
    compressor = layer.compressor
    rank = parallel.attn_cp_rank
    group = parallel.attn_cp_group.device_group
    stream = torch.cuda.current_stream()
    audit = audit_requested(batch)
    context = int(prefix[0])+total
    if layer.compress_ratio == 1:
        result = gather(compressor.finish(compressor.project(x.contiguous())[0]).contiguous(),batch,stream)[:total]
        if audit:
            expected = compressor.finish(compressor.project(gather(x.contiguous(),batch,stream)[:total])[0])
            print('R14_ATTN_A4',context,layer.layer_id,rank,int(torch.equal(expected,result)),1,flush=True)
        return result
    if layer.compress_ratio != 2 or pool_pairs is None or not compressor.use_fused_gate:
        return None
    if (os.environ.get('SGLANG_HCU_OPT_DSV41_CP_POOL_NORM','1')!='1'
            or os.environ.get('SGLANG_HCU_OPT_DSV41_PAIR_PARTNERS','1')!='1'):
        return None
    state = backend.token_to_kv_pool.get_attention_compress_states(layer.layer_id)
    if not 0 < state.ring_size <= 8:
        return None
    padding = backend.forward_metadata.core_metadata.raw_out_loc[:total] == 0

    def normalize(l, ls, r, rs):
        norm = compressor.norm
        return pool_pairs(l,r,ls,rs,norm.weight,norm.eps)

    if audit:
        ring = state.kv_score_buffer.kv_score
        ring_size = state.ring_size
        ring_rows = state.translate_from_req_position_to_state_loc(req[-ring_size:],pos[-ring_size:]).long()
        old_ring = ring.index_select(0,ring_rows)
        kv,gate = compressor.project_fused(gather(x.contiguous(),batch,stream)[:total]).split(512,dim=-1)
        left,left_gate = backend._low_ratio_pair_partners(layer_id=layer.layer_id,kv=kv,score=gate,
                                                         req=req,pos=pos,pad=padding)
        expected = normalize(left,left_gate,kv,gate)[1::2]
        expected_ring = ring.index_select(0,ring_rows)
        ring.index_copy_(0,ring_rows,old_ring)
    result, tail = exchange_pair(compressor.project_fused(x.contiguous()),rank,total,normalize,group)
    kv,gate = tail.split(512,dim=-1)
    backend._low_ratio_pair_partners(layer_id=layer.layer_id,kv=kv,score=gate,
                                    req=req[-8:],pos=pos[-8:],pad=padding[-8:])
    if audit:
        actual_ring = ring.index_select(0,ring_rows)
        exact = torch.equal(expected,result) and not bool(padding.any())
        print('R14_ATTN_A4',context,layer.layer_id,rank,int(exact),
              int(torch.equal(expected_ring,actual_ring)),flush=True)
    return result


def transform(source):
    if CONFIG.get('a1'):
        header, key, body = source.partition('    def _low_ratio_index_topk_chunked(\n')
        scope, end, rest = body.partition('\n    def ')
        assert key and end
        scope = replace(scope,'        for start in range(0, offset, step):\n','''        import r14_attention_live_entry as _attn_candidate
        step = _attn_candidate.b123.choose_step(q,width,step,q_lens_cpu,candidate_blocks,
                                               _attn_candidate.SCORE_LAYER.get())
        score_scratch = _attn_candidate.create_score_scope(q, width, step, q_lens_cpu, candidate_blocks)
        for start in range(0, offset, step):
''')
        scope = replace(scope,'            logits = _hcu_dense_fp4_mqa_logits(\n','''            logits = _attn_candidate.compute_score(
                _hcu_dense_fp4_mqa_logits, score_scratch,
''')
        decoration = "    from b123_live_hooks import audit_indexer as _b123_audit_indexer\n\n    @_b123_audit_indexer\n"
        source = header + decoration + key + scope + end + rest
        source = replace(source,'    def _low_ratio_index_topk_dense(\n','''    from r14_attention_live_entry import with_scoring_layer as _r14_scoring_layer

    @_r14_scoring_layer
    def _low_ratio_index_topk_dense(
''')
    if CONFIG.get('a2'):
        source = replace(source,'''        if selected_topk:
            from lightop.kvcache import dsv4_dequantize_sparse_topk_out

            compressed_valid_count = dsv4_dequantize_sparse_topk_out(
''','''        if not selected_topk:
            self._r14_materialized_extra = None
        if selected_topk:
            from lightop.kvcache import dsv4_dequantize_sparse_topk_out
            from r14_attention_live_entry import materialize_extra as _r14_materialize_extra

            compressed_valid_count = _r14_materialize_extra(
                dsv4_dequantize_sparse_topk_out, self, cache, token_to_kv_pool,
                core_attn_metadata, layer_id, compress_ratio, forward_batch,
''')
    if CONFIG.get('a4'):
        header, key, body = source.partition('    def _forward_low_ratio_sources_cp(\n')
        body, end, rest = body.partition('    def _low_ratio_hcu_query_lens(')
        assert key and end
        body = replace(body,'        num_local = sum(q_lens_cpu)\n','''        num_local = sum(q_lens_cpu)
        if run_compressor and layer.compressor is not None and tail is None and _is_hcu:
            from r14_attention_live_entry import tail_latent as _r14_tail_source

            latent = _r14_tail_source(
                self, layer, x, forward_batch, total, req_global, pos_global,
                cp_materialize_global_token_order, _get_cp_pool_pairs_norm(),
            )
            if latent is not None:
                core = self.forward_metadata.core_metadata
                slots = core.c1_out_loc[:total] if layer.compress_ratio == 1 else core.c2_out_loc[1:total:2].clamp_min(0).contiguous()
                self._low_ratio_write_group(
                    layer, None, slots, pos_global[:total:layer.compress_ratio].contiguous(),
                    fuse_index_store=x.is_cuda and _supports_index_k_rope_pack(),
                    fuse_rope_fq_store=True, normalized_latent=latent,
                )
                run_compressor = False
''')
        source = header + key + body + end + rest
    if CONFIG.get('j1') or CONFIG.get('j2'):
        from attention_c2_dense import transform as _c2_dense
        source = _c2_dense(source)
    if CONFIG.get('e1'):
        from attention_score_width import transform_width

        source = transform_width(source)
    return _m4_score.transform_backend(source)


if __name__ == '__mp_main__':
    importlib.import_module('r14_attention_live_entry')
elif __name__ == '__main__':
    importlib.import_module('r14_attention_live_entry')
    from sglang.cli.main import main
    raise SystemExit(main())
else:
    previous = module_entry.transforms[BACKEND]
    module_entry.transforms[BACKEND] = lambda source: transform(previous(source))

    if b123.SELECTED["b3"]:
        previous_model = module_entry.transforms[b123.MODEL]
        module_entry.transforms[b123.MODEL] = lambda source: b123.model_transform(previous_model(source))


if __name__ == 'r14_attention_live_entry':
    from attention_swa_owner import install as _install_swa_owner

    _install_swa_owner(module_entry,b123.MODEL)


if __name__ == 'r14_attention_live_entry':
    import r14_attention_m9_rope_live as _m9

    _m9_parent_model = module_entry.transforms[b123.MODEL]
    module_entry.transforms[b123.MODEL] = lambda source: _m9.transform(_m9_parent_model(source))
    b123.query_prepare = _m9.gate(b123.query_prepare, MODE_FILE, audit_requested)


if __name__ == 'r14_attention_live_entry':
    import r14_attention_m13_live as _m13

    _m13_parent_backend = module_entry.transforms[BACKEND]
    module_entry.transforms[BACKEND] = lambda source: _m13.transform(_m13_parent_backend(source))
    _m13_parent_scoring = with_scoring_layer

    def with_scoring_layer(function):
        return _m13.gate(_m13_parent_scoring(function), MODE_FILE, audit_requested)


if __name__ == 'r14_attention_live_entry':
    import r14_attention_m19_live as _m19
    import r14_attention_m16_live as _m16

    _m19_backend = module_entry.transforms[BACKEND]
    module_entry.transforms[BACKEND] = lambda source: _m16.transform(_m19.transform(_m19_backend(source)))
    _m19_scoring = with_scoring_layer

    def with_scoring_layer(function):
        return _m19.with_layer(_m19_scoring(function), MODE_FILE)


if __name__ == 'r14_attention_live_entry':
    import r14_attention_m67_live as _m67
    import r14_attention_m13_live as _m67_topk

    _m67_score_layer = with_scoring_layer
    def with_scoring_layer(function):
        return _m67.with_indexer(_m67_score_layer(function))

    create_score_scope = _m67.tail.with_scope(create_score_scope)
    compute_score = _m67.with_compute(compute_score)
    _m67_topk.select = _m67.with_select(_m67_topk.select)
    _m67_topk.audit = _m67.with_selection_audit(_m67_topk.audit)
    _m67_backend = module_entry.transforms[BACKEND]
    _m67_extra_enabled = bool(_m67.plans()['extra'])

    module_entry.transforms[BACKEND] = lambda source: _m67.transform(_m67_backend(source), _m67_extra_enabled)


if __name__ == 'r14_attention_live_entry':
    import r14_attention_m80_live as _m80

    _m80_model = module_entry.MODEL
    _m80_base_model = module_entry.transforms[_m80_model]
    module_entry.transforms[_m80_model] = lambda source: _m80.transform(_m80_base_model(source))
    if _m80.plans()['compressed']:
        _m80_base_backend = module_entry.transforms[BACKEND]
        module_entry.transforms[BACKEND] = lambda source: _m80.transform_backend(_m80_base_backend(source))


if __name__ == 'r14_attention_live_entry':
    from functools import cache as _m90_cache
    import r14_attention_m90_live as _m90
    import r14_attention_m19_live as _m90_m19

    _m90_base_model = module_entry.transforms[module_entry.MODEL]
    module_entry.transforms[module_entry.MODEL] = lambda source: _m90.transform(_m90_base_model(source))
    _m90_parent_mhc = module_entry.patches.get(module_entry.MHC)
    def _m90_install_mhc(module):
        if _m90_parent_mhc is not None:
            _m90_parent_mhc(module)
        module._mix_stats_impl = _m90.wrap_statistics(module._mix_stats_impl)
    module_entry.patches[module_entry.MHC] = _m90_install_mhc

    if _m90.plan()['capacity']:
        _m90_old_plans = _m90_m19.plans
        @_m90_cache
        def _m90_capacity_plans():
            return _m90.CapacityPlans(_m90_old_plans())
        _m90_m19.plans = _m90_capacity_plans
        _m90_old_layer = with_scoring_layer
        def with_scoring_layer(function):
            return _m90.capacity_context(_m90_old_layer(function))
        audit_requested = _m90.capacity_audit(audit_requested)


if __name__ == 'r14_attention_live_entry':
    from r14_attention_m133_live import install as _m133_install

    _m133_install(module_entry, b123.MODEL)


if __name__ == 'r14_attention_live_entry':
    from a6_live_gate import install as _a6_install

    _a6_install(module_entry)


if __name__ == 'r14_attention_live_entry':
    from a30_swa_gate import install as a30_install

    a30_install(module_entry, b123.MODEL)
