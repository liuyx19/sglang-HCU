"""Prune terminal computations whose rows are older than the eventual draft window."""

from hashlib import sha256
import json
import os
from pathlib import Path


ROOT = Path(os.environ['SCNET_FIVE_REQUESTS'])
CONTROL = Path(os.environ['SCNET_FIVE_MODEL_CONTROL'])


def qualify(layer, batch):
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_parallel

    backend = get_attn_backend()
    if (layer.layer_id != 20 or get_parallel().attn_cp_size != 8
            or not batch.forward_mode.is_extend_without_speculative()
            or not getattr(backend, 'skip_late_layers', False)
            or getattr(batch, 'encoder_swa_replay', False)
            or not getattr(batch,'rids',None)):
        return 0
    lengths = getattr(batch,'orig_seq_lens_cpu',None)
    ends = getattr(batch,'seq_lens_cpu',None)
    if lengths is None or ends is None or len(lengths)!=len(ends) or len(ends)!=len(batch.rids):
        return 0
    if any(int(total)-int(end)<128 for total,end in zip(lengths,ends)):
        return 0
    if getattr(batch,'return_logprob',False) or getattr(batch,'return_hidden_states',False) or getattr(batch,'return_pooled_hidden_states',False):
        return 0
    import stack_evidence as evidence
    if evidence.folder:evidence.hit("terminal-prune",len(ends),sum(map(int,batch.extend_seq_lens_cpu)))
    batch._five_prompt_length=tuple(map(int,lengths))
    return CONTROL.read_bytes()[0]


def mark(kind, batch):
    from sglang.srt.runtime_context import get_parallel

    print('FIVE_TERMINAL', kind, get_parallel().attn_cp_rank, int(batch.seq_lens_cpu[0]),
          batch._five_prompt_length, flush=True)


def kv_only(layer, x, x_quant, positions, batch):
    import torch
    from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool
    from sglang.srt.layers.cp.utils import cp_materialize_global_token_order
    from sglang.srt.mem_cache.cp_cache_layer_split.deepseek_v4_helpers import (
        maybe_prefetch_cp_kv_extra, maybe_prefetch_cp_kv_swa, maybe_wait_cp_kv_swa_prefetch)

    backend, pool = get_attn_backend(), get_token_to_kv_pool()
    linear = x_quant if x_quant is not None else x
    if layer.fuse_wqa_wkv:
        joint, _ = layer.wqkv_a(linear)
        kv = joint[..., layer.q_lora_rank:]
    else:
        kv, _ = layer.wkv(linear)
    kv = cp_materialize_global_token_order(kv.contiguous(), batch, torch.cuda.current_stream())
    pool.set_swa_key_buffer_radix_fused_norm_rope(
        layer_id=layer.layer_id, swa_loc=backend.get_swa_out_cache_loc(batch),
        kv=kv, kv_weight=layer.kv_norm.weight.data, eps=layer.eps,
        freqs_cis=layer.freqs_cis, positions=batch.positions[:kv.shape[0]])
    backend.forward_low_ratio_sources(layer=layer, x=x, q_lora=None, positions=positions,
                                      forward_batch=batch, run_indexer=False)
    maybe_prefetch_cp_kv_swa(pool, layer.layer_id, batch)
    maybe_prefetch_cp_kv_extra(pool, layer.layer_id, batch)
    maybe_wait_cp_kv_swa_prefetch(pool, layer.layer_id, batch)
    pool.wait_layer_transfer(layer.layer_id)
    mark('attention', batch)


def snapshot(layer):
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    pool = get_token_to_kv_pool()
    captures = []
    if pool._owns_swa_layer_id(layer.layer_id):
        captures.append(('swa', pool.get_swa_raw_buffer(layer.layer_id).detach().cpu()))
    if pool._owns_extra_key_layer_id(layer.layer_id):
        # A15 can make get_extra_key_buffer return a compact read staging layout.
        # Compare the persistent write store, independent of transient page order.
        item = pool._owner_compress_layer_item(layer.layer_id)
        persistent = item.compress_kv_pool.get_key_buffer(item.compress_layer_id)
        captures.append(('extra', persistent.detach().cpu()))
    if pool._owns_indexer_kv_layer_id(layer.layer_id):
        captures.append(('index', pool.get_index_k_with_scale_buffer(layer.layer_id).detach().cpu()))
    return captures


def audit(layer, x, x_quant, positions, batch):
    import torch
    from sglang.srt.runtime_context import get_parallel

    reference = snapshot(layer)
    kv_only(layer, x, x_quant, positions, batch)
    observed = snapshot(layer)
    assert [key for key, _ in reference] == [key for key, _ in observed]
    exact = [torch.equal(a.view(torch.uint8), b.view(torch.uint8))
             for (_, a), (_, b) in zip(reference, observed)]
    print('FIVE_KV_AUDIT', get_parallel().attn_cp_rank, int(batch.seq_lens_cpu[0]),
          json.dumps({'families':[key for key,_ in reference], 'exact':exact}), flush=True)
    # The coordinator rejects failed audits. Do not terminate all serving ranks
    # before they can finish their collectives and report the other candidates.
    return all(exact)


def transform(source):
    old = '        def run_ffn_hc(state: mhc.HcState) -> mhc.HcState:\n'
    assert source.count(old) == 1
    source = source.replace(old, old + '''            from terminal_candidate import qualify, mark
            if qualify(self, forward_batch) & 1:
                mark('ffn', forward_batch)
                return state
''', 1)
    anchor = '''                if m80_stats is not None:
                    attn_precomputed = m80_stats.finish(attn_precomputed)
'''
    # Guard before the producer/consumer chain, after the original mHC input combine.
    start = source.index('        def run_attn_hc(state: mhc.HcState)')
    stop = source.index('        def run_ffn_hc(state: mhc.HcState)', start)
    body = source[start:stop]
    body = body.replace('                state.release()\n',
                        '                terminal_pre = state.pre\n                state.release()\n', 1)
    line = '                world_size = self.self_attn.attn_tp_size\n'
    assert body.count(line) == 1 and 'with _m90.scope' in body
    body = body.replace(line, '''                from terminal_candidate import qualify, kv_only
                if qualify(self, forward_batch) & 2:
                    kv_only(self.self_attn, x, quantized[0] if quantized else None,
                            positions, forward_batch)
                    return mhc.HcState(residual, pre=terminal_pre)
''' + line, 1)
    assert body.count(anchor) == 1
    body = body.replace(anchor, '''                from terminal_candidate import audit
                if qualify(self, forward_batch) & 4:
                    audit(self.self_attn, x, quantized[0] if quantized else None, positions, forward_batch)
''' + anchor, 1)
    from terminal_rows import transform as row_transform
    return row_transform(source[:start] + body + source[stop:])
