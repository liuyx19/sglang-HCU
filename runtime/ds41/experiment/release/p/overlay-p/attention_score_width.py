"""Keep the stock Indexer kernels and bound their temporary score width by causality."""


def width_scope(backend, layer, q, batch, rows, choices):
    import torch
    from sglang.srt.layers.attention.dsa.utils import is_dsa_prefill_cp_round_robin_split
    from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
    from sglang.srt.layers.utils.hcu_cp_utils import ContextParallelMetadata
    from sglang.srt.runtime_context import get_parallel

    if layer.layer_id != 20 or layer.compress_ratio != 1 or len(rows) != 1:
        return None
    spans = batch.seq_lens_cpu
    ext = batch.extend_seq_lens_cpu
    context = int(spans[0]) if spans is not None and len(spans) == 1 else -1
    if ((context, rows[0]) not in choices or ext is None or len(ext) != 1 or int(ext[0]) != 8 * rows[0]
            or not batch.forward_mode.is_context_parallel_extend() or get_parallel().attn_cp_size != 8
            or backend.forward_metadata.late_layer_tail is not None or torch.cuda.is_current_stream_capturing()
            or not layer.indexer.is_candidate_source or q.shape[0] != rows[0]):
        return None
    metadata = batch.attn_cp_metadata
    if not isinstance(metadata, InterleaveContextParallelMetadata) and (
            not isinstance(metadata, ContextParallelMetadata) or not is_dsa_prefill_cp_round_robin_split()):
        return None
    return context - int(ext[0]), context


def audit_band(native, logits, q, kv, weights, start, stop, width,
               limits, physical, page_ids, raw_ids, published, published_start, block_count, block_size):
    import torch
    from lightop.attention import dsv41_ragged_topk_postprocess
    from lightop.fuse_topk_transform import topk_transform_ragged_v2
    from sglang.srt.layers.attention.dsv4.candidate_indexer import select_candidate_blocks
    from sglang.srt.runtime_context import get_parallel

    count = logits.shape[0]
    positions = {0, count // 2, count - 1}
    if published is not None:
        positions.add(published_start)
    pick = torch.tensor(sorted(positions), device=logits.device, dtype=torch.int64)
    lo, hi = start[pick], stop[pick]
    ref = native((q[pick], None), kv, weights[pick], lo, hi, width,
                 candidate_blocks=None, candidate_query_lens=None)
    visible = limits[pick]
    active = torch.arange(logits.shape[1], device=logits.device)[None, :] < visible[:, None]
    in_range = bool((visible <= logits.shape[1]).all())
    scores_equal = in_range and torch.equal(logits[pick][active], ref[:, :logits.shape[1]][active])
    logical = torch.empty_like(page_ids[pick]).contiguous()
    reference_pages = torch.empty_like(logical)
    reference_raw = torch.empty_like(logical) if raw_ids is not None else None
    topk_transform_ragged_v2(ref, visible, out_offsets=lo, out_indices=logical)
    dsv41_ragged_topk_postprocess(ref, logical, lo, physical, reference_pages, reference_raw, False)
    pages_equal = torch.equal(page_ids[pick], reference_pages)
    raw_equal = reference_raw is None or torch.equal(raw_ids[pick], reference_raw)
    publish_equal = True
    if published is not None:
        subset = pick >= published_start
        block_scores, block_visibility = ref[subset, :kv[0].shape[0]], visible[subset, None]
        cols = torch.arange(block_scores.shape[1], device=logits.device)
        block_scores.masked_fill_(cols[None, :] >= block_visibility, -torch.inf)
        _, reference_blocks = select_candidate_blocks(block_scores, block_visibility, block_count, block_size,
                                                     return_block_ids=True)
        publish_equal = torch.equal(published[pick[subset]-published_start], reference_blocks)
    print('E1_ATTN_SCORE_AUDIT', kv[0].shape[0], get_parallel().attn_cp_rank,
          int(scores_equal), int(pages_equal), int(raw_equal), int(publish_equal), flush=True)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('The Indexer chunked path differs at ' + old.strip()[:65])
    return text.replace(old, new, 1)


def transform_width(source):
    head, marker, tail = source.partition('    def _low_ratio_index_topk_chunked(\n')
    code, end, rest = tail.partition('\n    def ')
    assert marker and end
    line = '            logits = _attn_candidate.compute_score(\n'
    code = replace_once(code, line, '''            candidate_scope = _attn_candidate.SCORE_E1.get()
            prefix = candidate_scope[0] + end * 8 if candidate_scope and blocks is None and publish is not None else None
            band_width = min(width, (prefix + 63) // 64 * 64) if prefix is not None else width
            keys = (kv[0][:prefix], kv[1][:prefix]) if band_width < width else kv
''' + line)
    code = replace_once(code, '                kv,\n                weights[rows].contiguous(),',
                        '                keys,\n                weights[rows].contiguous(),')
    code = replace_once(code, '                width,\n                candidate_blocks=blocks,',
                        '                band_width,\n                candidate_blocks=blocks,')
    code = replace_once(code, '                        torch.arange(lc, device=q.device)[None, :] >= lens,',
                        '                        torch.arange(scores.shape[1], device=q.device)[None, :] >= lens,')
    point = '            # Release all logits views before allocating the next budget tile.\n'
    code = replace_once(code, point, '''            if band_width < width and _attn_candidate.SCORE_AUDIT.get():
                from attention_score_width import audit_band

                pub_base = 0 if publish_tail is None else q_lens_cpu[0] - publish_tail[0]
                pub_first = max(start, pub_base)
                emitted = publish[0][pub_first-pub_base:end-pub_base] if pub_first < end else None
                audit_band(
                    _hcu_dense_fp4_mqa_logits, logits, q[rows], kv, weights[rows], ks[rows], ke[rows],
                    width, compress_lens[rows], k_slots, page_indices[rows, :topk],
                    raw_indices[rows, :topk] if raw_indices is not None else None,
                    emitted, pub_first-start, indexer.candidate_topk_blocks, indexer.candidate_block_size,
                )
''' + point)
    return head + marker + code + end + rest
