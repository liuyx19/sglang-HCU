"""Exchange only adjacent CP projections before computing C2 cache rows."""

import importlib
import os
import textwrap


ATTENTION = 'sglang.srt.layers.attention.deepseek_v4_backend'
AUDIT = os.environ.get('SCNET_C2PAIR_AUDIT_NONCE')
ROWS, CP_SIZE, WIDTH = 32768, 8, 512
LOCAL = ROWS // CP_SIZE
HALF = LOCAL // 2
LATENT_WORDS = HALF * WIDTH
TAIL_WORDS = 4 * WIDTH
PACKET_WORDS = LATENT_WORDS + TAIL_WORDS


def compare_reference(backend, layer, projected, batch, req, pos, padding, state, pool_pairs, gather):
    import torch

    ring_count = state.ring_size
    ring = state.kv_score_buffer.kv_score
    ring_rows = state.translate_from_req_position_to_state_loc(req[-ring_count:], pos[-ring_count:]).long()
    original = ring.index_select(0, ring_rows)
    joined = gather(projected, batch, torch.cuda.current_stream())[:ROWS]
    kv, gate = joined.split(WIDTH, dim=-1)
    left, left_gate = backend._low_ratio_pair_partners(
        layer_id=layer.layer_id, kv=kv, score=gate, req=req, pos=pos, pad=padding,
    )
    norm = layer.compressor.norm
    expected = pool_pairs(left, kv, left_gate, gate, norm.weight, norm.eps)[1::2].contiguous()
    expected_ring = ring.index_select(0, ring_rows)
    ring.index_copy_(0, ring_rows, original)
    return expected, expected_ring, ring_rows


def prepare(backend, layer, x, batch, total, req, pos, pool_pairs, gather):
    import torch
    import torch.distributed as dist
    from sglang.srt.layers.attention.dsa.utils import is_dsa_prefill_cp_round_robin_split
    from sglang.srt.layers.cp.utils import enable_cp_v2
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    prefixes = batch.extend_prefix_lens_cpu
    if (layer.compress_ratio != 2 or layer.layer_id not in (2, 8, 14)
            or not layer.compressor.use_fused_gate or pool_pairs is None
            or parallel.attn_cp_size != CP_SIZE or total != ROWS or x.shape != (LOCAL, 5120)
            or x.dtype != torch.bfloat16 or not x.is_cuda or torch.cuda.is_current_stream_capturing()
            or not batch.forward_mode.is_context_parallel_extend()
            or batch.extend_seq_lens_cpu is None or list(batch.extend_seq_lens_cpu) != [ROWS]
            or prefixes is None or len(prefixes) != 1 or int(prefixes[0]) % 2
            or not is_dsa_prefill_cp_round_robin_split() or enable_cp_v2()
            or batch.attn_cp_metadata is None
            or getattr(batch.attn_cp_metadata, 'gather_index', None) is not None
            or os.environ.get('SGLANG_HCU_OPT_DSV41_CP_POOL_NORM', '1') != '1'
            or os.environ.get('SGLANG_HCU_OPT_DSV41_PAIR_PARTNERS', '1') != '1'):
        return None

    state = backend.token_to_kv_pool.get_attention_compress_states(layer.layer_id)
    if not 0 < state.ring_size <= CP_SIZE:
        return None

    rank = parallel.attn_cp_rank
    group = parallel.attn_cp_group.device_group
    core = backend.forward_metadata.core_metadata
    padding = core.raw_out_loc[:ROWS] == 0
    projected = layer.compressor.project_fused(x.contiguous())
    assert projected.shape == (LOCAL, 2 * WIDTH) and projected.dtype == torch.float32
    rids = getattr(batch, 'rids', None)
    context = int(batch.seq_lens_cpu[0]) if AUDIT and rids and rids[0].startswith(f'scnet-c2pair-{AUDIT}-') else None
    audit = context in (32768, 98304, 229376)
    if audit:
        expected, expected_ring, ring_rows = compare_reference(
            backend, layer, projected, batch, req, pos, padding, state, pool_pairs, gather,
        )

    peer = rank ^ 1
    side = rank % 2
    splits = [HALF if i == peer else 0 for i in range(CP_SIZE)]
    neighbor = torch.empty((HALF, 2 * WIDTH), dtype=projected.dtype, device=x.device)
    send = torch.empty(PACKET_WORDS, dtype=torch.bfloat16, device=x.device)
    received = torch.empty((CP_SIZE, PACKET_WORDS), dtype=send.dtype, device=x.device)
    halves = projected.chunk(2, dim=0)
    own, share = halves[side], halves[1 - side]
    dist.all_to_all_single(neighbor, share, splits, splits, group=group)
    left, right = (neighbor, own) if side else (own, neighbor)
    left_kv, left_gate = left.split(WIDTH, dim=-1)
    right_kv, right_gate = right.split(WIDTH, dim=-1)
    norm = layer.compressor.norm
    local_latent = pool_pairs(left_kv, right_kv, left_gate, right_gate, norm.weight, norm.eps)
    send[:LATENT_WORDS].copy_(local_latent.reshape(-1))
    send[-TAIL_WORDS:].copy_(projected[-1].view(torch.bfloat16))
    dist.all_gather_into_tensor(received.view(-1), send, group=group)

    latent = received[:, :LATENT_WORDS].view(CP_SIZE, HALF, WIDTH).reshape(CP_SIZE // 2, LOCAL, WIDTH)
    latent = latent.transpose(0, 1).reshape(ROWS // 2, WIDTH).contiguous()
    tail = received[:, -TAIL_WORDS:].contiguous().view(torch.float32)
    tail_kv, tail_gate = tail.split(WIDTH, dim=-1)
    backend._low_ratio_pair_partners(layer_id=layer.layer_id, kv=tail_kv, score=tail_gate,
                                    req=req[-CP_SIZE:], pos=pos[-CP_SIZE:], pad=padding[-CP_SIZE:])
    if audit:
        actual_ring = state.kv_score_buffer.kv_score.index_select(0, ring_rows)
        matched_latent = torch.equal(latent, expected) and not bool(padding.any())
        matched_ring = torch.equal(actual_ring, expected_ring)
        print('MODULE_SCOPE_C2PAIR_LIVE', layer.layer_id, rank, context,
              int(matched_latent), int(matched_ring), flush=True)
    return latent


def transform(source):
    header, start, rest = source.partition('    def _forward_low_ratio_sources_cp(\n')
    body, end, after = rest.partition('    def _low_ratio_hcu_query_lens(')
    condition = '        if run_compressor and layer.compressor is not None:\n'
    next_phase = '        if run_indexer and layer.indexer is not None:\n'
    if not start or not end or body.count(condition) != 1 or body.count(next_phase) != 1:
        raise RuntimeError('Expected a single C2 compressor source stage')
    intro, _, stages = body.partition(condition)
    compressor, _, indexer = stages.partition(next_phase)
    addition = '''            from module_scope_c2_pair_entry import prepare as prepare_c2_pairs

            paired = prepare_c2_pairs(
                self, layer, x, forward_batch, total, req_global, pos_global,
                _get_cp_pool_pairs_norm(), cp_materialize_global_token_order,
            ) if tail is None and _is_hcu and layer.compress_ratio == 2 else None
            if paired is None:
'''
    publish = '''            else:
                from scnet_module_replay_entry import hit

                hit('MODULE-SCOPE-C2-PAIRS', layer.layer_id, total)
                slots = self.forward_metadata.core_metadata.c2_out_loc[1:total:2].clamp_min(0).contiguous()
                self._low_ratio_write_group(
                    layer, None, slots, pos_global[:total:2].contiguous(),
                    fuse_index_store=x.is_cuda and _supports_index_k_rope_pack(),
                    fuse_rope_fq_store=True, normalized_latent=paired,
                )
'''
    return (header + start + intro + condition + addition + textwrap.indent(compressor, '    ')
            + publish + next_phase + indexer + end + after)


def install():
    parent = os.environ['SCNET_C2_PAIR_SCOPE_PARENT_MODULE']
    if parent != 'module_scope_c1_entry':
        raise RuntimeError('Expected the active C1/C2 Prefill overlay')
    importlib.import_module(parent)
    import module_entry

    inherited = module_entry.transforms[ATTENTION]
    module_entry.transforms[ATTENTION] = lambda source: transform(inherited(source))


if __name__ == 'module_scope_c2_pair_entry':
    install()
else:
    import module_scope_c2_pair_entry

if __name__ == '__main__':
    from sglang.cli.main import main

    raise SystemExit(main())
