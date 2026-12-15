"""Module candidates layered on top of the four retained Prefill optimizations."""

from pathlib import Path
from contextlib import contextmanager
import json
import os
import sys

import module_entry as parent


MODE = os.getenv("SCNET_MODULE_REPLAY", "")
MODE_FILE = os.getenv("SCNET_MODULE_REPLAY_FILE")
ENGRAM = "sglang.srt.layers.engram"
POOL = "sglang.srt.mem_cache.cp_cache_layer_split.deepseek_v4_pool"
W4A8 = "megamoe.w4a8"
INT8_GEMM = "sglang.kernels.ops.gemm.dsv41_int8"
LINEAR = "sglang.srt.layers.linear"
active = frozenset(MODE.split(","))


def enabled(name):
    return name in active


def begin_batch():
    global active
    if MODE_FILE:
        active = frozenset(Path(MODE_FILE).read_text().strip().split(","))


def replace(source, old, new, target):
    return parent.replace_once(source, old, new, target)


def replay_import(source):
    line = "import scnet_module_replay_entry as _replay\n"
    future = "from __future__ import annotations\n"
    if future in source:
        return source.replace(future, future + line, 1)
    return line + source


def select_tail_rows(backend, q_lens):
    tail_md = getattr(backend, "tail_forward_metadata", None)
    if not enabled("AP2") or tail_md is None or tail_md is backend.forward_metadata:
        return None
    tail = tail_md.late_layer_tail
    if tail is None or tail.cp_metadata is None:
        return None
    counts = tail.local_lens_cpu
    if len(counts) != len(q_lens) or not all(0 < t <= n for t, n in zip(counts, q_lens)):
        return None
    return counts


def stream_topk(score, choose, q, kv, weights, ks, compress_lens, k_slots,
                length, pages, raw, step, consumer=None):
    import torch

    topk = pages.shape[1]
    if topk not in (512, 1024, 2048) or length <= 16384:
        return False
    key_tile = 16384
    for lo in range(0, q.shape[0], step):
        rows = slice(lo, lo + step)
        query = q[rows].contiguous()
        head_weight = weights[rows].contiguous()
        available = compress_lens[rows]
        starts = ks[rows].contiguous()
        best_scores = best_pos = None
        for beg in range(0, length, key_tile):
            end = min(beg + key_tile, length)
            lens = (available - beg).clamp(0, end - beg).contiguous()
            logits = score((query, None), (kv[0][beg:end], kv[1][beg:end]), head_weight,
                           starts, lens, ((end - beg + 3) // 4) * 4)
            ids = torch.empty((query.shape[0], topk), dtype=torch.int32, device=q.device)
            choose(logits, lens, out_offsets=starts, out_indices=ids)
            valid = ids >= 0
            values = logits.gather(1, ids.clamp_min(0).long()).masked_fill_(~valid, -torch.inf)
            ids = torch.where(valid, ids + beg, length)
            if best_scores is None:
                best_scores, best_pos = values, ids
            else:
                positions = torch.cat((best_pos, ids), dim=1)
                best_scores, selected = torch.cat((best_scores, values), dim=1).topk(topk, dim=1)
                best_pos = positions.gather(1, selected)
            del logits
        positions = best_pos.masked_fill(best_scores == -torch.inf, length).sort(dim=1).values
        valid = positions < length
        pages[rows].copy_(torch.where(valid, k_slots[positions.clamp_max(length - 1).long()], -1))
        if raw is not None:
            raw[rows].copy_(positions.masked_fill(~valid, -1))
        if consumer is not None:
            consumer.consume(lo, min(lo + step, q.shape[0]), raw)
    return True


def candidate_transform(source):
    before, marker, source = source.partition("    def _low_ratio_index_topk_chunked(\n")
    function, end, after = source.partition("    def _publish_or_consume_candidates(\n")
    if not marker or not end:
        raise RuntimeError("Cannot find chunked candidate publication")
    function = replace(function, "        consume = (\n", """        publish_tail = _replay.select_tail_rows(self, q_lens_cpu) if publish is not None else None
        if publish_tail is not None:
            _replay.hit('AP2', q.shape[0], sum(publish_tail))
        consume = (
""", parent.ATTENTION)
    function = replace(function, "        topk = indexer.index_topk\n", """        topk = indexer.index_topk
        pipe = getattr(self, '_replay_sparse_pipe', None)
        if pipe is not None and (
            raw_indices is None or q.shape[0] <= rows_per_chunk or len(q_lens_cpu) != 1
            or q.shape[0] != pipe.rows or indexer.is_candidate_source or indexer.uses_candidates
        ):
            pipe = None
        if pipe is not None:
            pipe.start()
        replay_tiled = (
            _is_hcu and (_replay.enabled('AP1') or _replay.enabled('AP1-check'))
            and not indexer.is_candidate_source and not indexer.uses_candidates
            and len(q_lens_cpu) == 1 and lc_per_req[0] > 16384
            and page_indices.shape[1] >= topk
        )
        compare_tiled = replay_tiled and _replay.enabled('AP1-check')
        if replay_tiled and not compare_tiled and _replay.stream_topk(
            _hcu_dense_fp4_mqa_logits, topk_transform_ragged_v2, q, kv, weights, ks,
            compress_lens, k_slots, lc_per_req[0], page_indices[:q.shape[0], :topk],
            raw_indices[:q.shape[0], :topk] if raw_indices is not None else None, rows_per_chunk, pipe,
        ):
            _replay.hit('AP1', q.shape[0], lc_per_req[0])
            return
""", parent.ATTENTION)
    function = replace(function, """                if not lc:
                    continue
                local_rows = slice(lo - start, hi - start)
""", """                if not lc:
                    continue
                publish_base = base
                if publish_tail is not None:
                    publish_base += q_lens_cpu[request] - publish_tail[request]
                    lo = max(lo, publish_base)
                    if lo >= hi:
                        continue
                local_rows = slice(lo - start, hi - start)
""", parent.ATTENTION)
    function = replace(function, """                    if lo == base:
                        publish[request] = torch.empty(
                            (q_lens_cpu[request], ids.shape[1]),
                            dtype=torch.int32,
                            device=q.device,
                        )
                    publish[request][request_rows].copy_(ids)
""", """                    if lo == publish_base:
                        count = publish_tail[request] if publish_tail is not None else q_lens_cpu[request]
                        publish[request] = torch.empty(
                            (count, ids.shape[1]), dtype=torch.int32, device=q.device
                        )
                    publish[request][lo - publish_base : hi - publish_base].copy_(ids)
""", parent.ATTENTION)
    function = replace(function, "            # Release all logits views before allocating the next budget tile.\n",
                       """            if pipe is not None:
                pipe.consume(start, end, raw_indices)
            # Release all logits views before allocating the next budget tile.
""", parent.ATTENTION)
    function += """        if compare_tiled:
            ref_pages = page_indices[:q.shape[0], :topk]
            ref_raw = raw_indices[:q.shape[0], :topk] if raw_indices is not None else None
            test_pages = torch.empty_like(ref_pages)
            test_raw = torch.empty_like(ref_raw) if ref_raw is not None else None
            if _replay.stream_topk(
                _hcu_dense_fp4_mqa_logits, topk_transform_ragged_v2, q, kv, weights, ks,
                compress_lens, k_slots, lc_per_req[0], test_pages, test_raw, rows_per_chunk,
            ):
                wrong = (ref_pages != test_pages).any(dim=1).sum().item()
                if ref_raw is not None:
                    wrong_raw = (ref_raw != test_raw).any(dim=1).sum().item()
                else:
                    wrong_raw = 0
                print('MODULE_REPLAY_AP1_CHECK', q.device.index, q.shape[0], lc_per_req[0],
                      wrong, wrong_raw, flush=True)

"""
    source = before + marker + function + end + after
    return replay_import(split_sparse_probe(source))


def split_sparse_probe(source):
    anchor = """        kv = workspace

        o, _, _ = flash_mla_sparse_fwd(
            q=q_flat,
"""
    return replace(source, anchor, """        kv = workspace

        if _is_hcu and _replay.enabled('AC1-probe') and compress_ratio in (1, 2) and q_flat.shape[0] >= 2048:
            split = ((q_flat.shape[0] + 127) // 128) * 64
            results = []
            for rows in (slice(None, split), slice(split, None)):
                o, _, _ = flash_mla_sparse_fwd(
                    q=q_flat[rows], kv=kv, indices=combined_indices[rows].unsqueeze(1),
                    sm_scale=self.softmax_scale, d_v=self.head_dim_v, attn_sink=attn_sink,
                    topk_length=combined_lens[rows],
                )
                results.append(o)
            _replay.hit('AC1-probe', q_flat.shape[0], split)
            return torch.cat(results, dim=0)

        o, _, _ = flash_mla_sparse_fwd(
            q=q_flat,
""", parent.ATTENTION)


class SparsePrefillPipe:
    """One request, full causal KV, row-wise consumption on an auxiliary stream."""

    def __init__(self, backend, layer, forward_batch, q_for_wqb, positions):
        self.backend = backend
        self.layer = layer
        self.batch = forward_batch
        self.q_for_wqb = q_for_wqb
        self.positions = positions
        self.rows = positions.shape[0]
        self.q = None
        self.output = None
        self.ready_rows = 0

    def start(self):
        import torch
        from sglang.srt.mem_cache.cp_cache_layer_split.deepseek_v4_helpers import (
            maybe_prefetch_cp_kv_extra, maybe_prefetch_cp_kv_swa, maybe_wait_cp_kv_swa_prefetch,
        )

        backend, layer, batch = self.backend, self.layer, self.batch
        pool = backend.token_to_kv_pool
        layer_id, ratio = layer.layer_id, layer.compress_ratio
        metadata = backend.forward_metadata
        core = metadata.core_attn_metadata
        cache = metadata.sparse_prefill_cache
        if cache is None:
            cache = backend._build_sparse_prefill_chunk_cache(batch, core, num_qo_tokens=self.rows)
            metadata.sparse_prefill_cache = cache
        page_size = pool.get_extra_key_page_size(layer_id)
        gather = cache.ensure_compressed(ratio, core.page_table, page_size)
        self.gather, self.cache = gather, cache
        maybe_prefetch_cp_kv_swa(pool, layer_id, batch)
        maybe_prefetch_cp_kv_extra(pool, layer_id, batch)
        self.q = layer._compute_q_b(self.q_for_wqb, self.positions, None)
        self.sink = layer._local_attn_sink(self.q.shape[-2])
        self.output = self.q.new_empty((*self.q.shape[:-1], backend.head_dim_v))
        self.main = torch.cuda.current_stream(self.q.device)
        self.stream = side_stream(self.q.device, 'sparse-tile')
        self.stream.wait_stream(self.main)
        with torch.cuda.stream(self.stream):
            maybe_wait_cp_kv_swa_prefetch(pool, layer_id, batch)
            compressed = pool.get_extra_key_buffer(layer_id)
            swa = pool.get_swa_key_buffer_radix(layer_id)
            ids = pool.remap_flat_token_ids_for_read(layer_id, gather.flat_token_ids, family='extra')
            swa_ids = pool.remap_flat_token_ids_for_read(layer_id, cache.swa_token_ids, family='swa')
            n = ids.numel()
            self.kv = backend.sparse_prefill_workspace.get(
                n + swa_ids.numel(), release_before_grow=cache.compact_seq_lens_cpu is not None,
            )
            owner_module = sys.modules[parent.ATTENTION]
            compressed_layout = pool.get_extra_key_layout(layer_id)
            swa_layout = pool.get_swa_key_layout()
            if (owner_module.envs.SGLANG_LIGHTOP_DEQUANTIZE_K_CACHE_PAGED.get()
                    and compressed_layout is owner_module.KVLayout.V4 and swa_layout is owner_module.KVLayout.V4):
                from lightop.kvcache import dsv4_dequantize_k_cache_paged_out

                dsv4_dequantize_k_cache_paged_out(compressed.view(torch.uint8), ids, self.kv[:n], page_size)
                dsv4_dequantize_k_cache_paged_out(swa.view(torch.uint8), swa_ids, self.kv[n:], cache.swa_page_size)
            else:
                dequantize = owner_module.dequantize_k_cache_paged
                dequantize(compressed, ids, page_size=page_size, out=self.kv[:n], layout=compressed_layout)
                dequantize(swa, swa_ids, page_size=cache.swa_page_size, out=self.kv[n:], layout=swa_layout)

    def consume(self, start, stop, raw):
        import torch
        from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import combine_topk_swa_indices

        try:
            from flash_mla.flash_mla_interface import flash_mla_sparse_fwd
        except ImportError:
            from flash_mla import flash_mla_sparse_fwd

        expected = self.ready_rows
        if start != expected or stop > self.rows:
            raise RuntimeError('Indexer and sparse attention disagree on query ownership')
        self.stream.wait_stream(self.main)
        with torch.cuda.stream(self.stream):
            cache, gather = self.cache, self.gather
            lens = cache.query_start_loc.new_tensor((0, stop - start))
            selected = raw[start:stop]
            indices, lengths = combine_topk_swa_indices(
                topk_indices=selected, query_start_loc=lens, query_pos=cache.query_pos[start:stop],
                seq_lens=cache.seq_lens, gather_lens=cache.swa_gather_lens,
                compressed_base=gather.compressed_base, swa_base=gather.swa_base,
                window_size=cache.swa_window_size, compress_ratio=self.layer.compress_ratio,
                topk=selected.shape[1],
            )
            piece, _, _ = flash_mla_sparse_fwd(
                q=self.q[start:stop], kv=self.kv, indices=indices.unsqueeze(1),
                sm_scale=self.backend.softmax_scale, d_v=self.backend.head_dim_v,
                attn_sink=self.sink, topk_length=lengths,
            )
            self.output[start:stop].copy_(piece)
        self.ready_rows = stop

    def finish(self):
        if self.ready_rows != self.rows:
            raise RuntimeError('Sparse attention output has unfinished rows')
        self.main.wait_stream(self.stream)
        hit('AC1', self.layer.layer_id, self.rows)
        if enabled('AC1-check'):
            backend, layer = self.backend, self.layer
            reference = backend._forward_prefill_sparse(
                q=self.q, layer_id=layer.layer_id, compress_ratio=layer.compress_ratio,
                forward_batch=self.batch, token_to_kv_pool=backend.token_to_kv_pool,
                core_attn_metadata=backend.forward_metadata.core_attn_metadata, attn_sink=self.sink,
            )
            bad = (reference != self.output).flatten(1).any(dim=1).sum().item()
            print('MODULE_REPLAY_AC1_CHECK', self.output.device.index, layer.layer_id,
                  self.rows, bad, flush=True)
            return reference
        return self.output


def begin_sparse_pipe(backend, layer, batch, q_for_wqb, positions, q_out):
    if not ((enabled('AC1') or enabled('AC1-check')) and layer.layer_id in (2, 8, 14) and layer.compress_ratio in (1, 2)
            and batch.batch_size == 1 and q_out is None and positions.shape[0] >= 2048
            and backend.token_to_kv_pool.request_window is None
            and backend.forward_metadata.late_layer_tail is None):
        return None
    settings = sys.modules[parent.ATTENTION].envs
    if not settings.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.get():
        return None
    return SparsePrefillPipe(backend, layer, batch, q_for_wqb, positions)


def take_sparse_result(backend):
    result = getattr(backend, '_replay_sparse_result', None)
    if result is not None:
        backend._replay_sparse_result = None
    return result


_reported = set()


def hit(candidate, *shape):
    key = (candidate, *shape)
    if key not in _reported:
        print("MODULE_REPLAY_HIT", *key, flush=True)
        _reported.add(key)


_streams = {}
_ff1 = False


class FusedProjectionInput:
    def __init__(self, quantized, scales, dtype):
        self.quantized = quantized
        self.scales = scales
        self.dtype = dtype

    def __getitem__(self, rows):
        return FusedProjectionInput(self.quantized[rows], self.scales[rows], self.dtype)


@contextmanager
def projection_mode(layer):
    global _ff1
    original = _ff1
    projection = layer.wo_b
    quant = projection.quant_method
    _ff1 = False
    if (enabled('FF1') or enabled('FF1-check')) and projection.input_is_parallel:
        method = type(quant).__name__
        if method == 'W8A8Int8LinearMethod':
            _ff1 = quant.supports_prequantized_input
        elif (method == 'CompressedTensorsLinearMethod'
              and type(getattr(projection, 'scheme', None)).__name__ == 'CompressedTensorsW8A8Int8'):
            _ff1 = quant.supports_prequantized_input or quant.enable_prequantized_input(projection)
    try:
        yield
    finally:
        _ff1 = original


def fused_projection(raw, xs, ws, dtype):
    import torch
    from scnet_module_replay_kernels import requant_wo_a

    rows = raw.shape[0]
    q = torch.empty((rows, 8192), device=raw.device, dtype=torch.int8)
    scales = torch.empty((rows, 1), device=raw.device, dtype=torch.float32)
    requant_wo_a[(rows,)](raw, xs, ws, q, scales, num_warps=8, num_stages=1, enable_fp_fusion=False)
    return FusedProjectionInput(q, scales, dtype)


def maybe_fused_projection(x, raw, xs, ws, ref, group_major):
    import torch

    if not (_ff1 and x.shape[0] >= 1024 and tuple(raw.shape[1:]) == (8, 1024)
            and not group_major and ref.dtype == torch.bfloat16):
        return None
    fused = fused_projection(raw, xs, ws, ref.dtype)
    hit('FF1', x.shape[0], 'epilogue')
    return fused


def check_fused_projection(fused, ref):
    from lightop.quant import per_token_quant_int8

    q, s = per_token_quant_int8(ref.flatten(1))
    counts = (int((q != fused.quantized).sum()), int((s != fused.scales).sum()))
    hit('FF1-check', ref.shape[0], *counts)


def int8_gemm_transform(source):
    source=source.replace('    q, xs = quantize(x)\n    if group_major:\n',"    if groups == 8 and rank == 1024 and t >= 1024 and x.shape[2] == 4096 and not group_major and output_dtype == x.dtype == torch.bfloat16:\n        import cp8_fusion\n        if cp8_fusion.enabled(t) and _replay._ff1 and _replay.enabled('FF1'):\n            return cp8_fusion.project(x, w, s, quantize, _replay)\n    q, xs = quantize(x)\n    if group_major:\n")
    source = replace(source, "    ops.scale_out(raw, xs, s, y, groups, group_major)\n",
                     """    fused = _replay.maybe_fused_projection(x, raw, xs, s, y, group_major)
    if fused is not None and _replay.enabled('FF1'):
        return fused
    ops.scale_out(raw, xs, s, y, groups, group_major)
    if fused is not None:
        _replay.check_fused_projection(fused, y)
""", INT8_GEMM)
    source = replace(source, " ops.gemm(q,packed,raw,plan)\n if shard and dt!=torch.float32:\n",
                     """ ops.gemm(q,packed,raw,plan)
 fused = _replay.maybe_fused_projection(x, raw, xs, s, y, group_major)
 if fused is not None and _replay.enabled('FF1'):
  return fused
 if shard and dt!=torch.float32:
""", INT8_GEMM)
    source = replace(source, " else:ops.scale(raw,xs,s,y,g,batches,False,0)\n return y\n",
                     """ else:ops.scale(raw,xs,s,y,g,batches,False,0)
 if fused is not None:
  _replay.check_fused_projection(fused, y)
 return y
""", INT8_GEMM)
    return replay_import(source)


def linear_transform(source):
    head, marker, body = source.partition('class RowParallelLinear(LinearBase):\n')
    body = replace(body, "        output_tensor=None,\n", "        output_tensor=None,\n        prequantized_wo_a=None,\n", LINEAR)
    body = replace(body, "                        self, input_parallel, bias=bias_\n",
                   """                        self, input_parallel, bias=bias_,
                        **({'input_quant_args': prequantized_wo_a} if prequantized_wo_a is not None else {}),
""", LINEAR)
    return head + marker + body


def side_stream(device, name):
    import torch

    key = (device, name)
    if key not in _streams:
        _streams[key] = torch.cuda.Stream(device=device)
    return _streams[key]


def observe_routes(moe, topk_ids, batch):
    import torch
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.runtime_context import get_parallel

    metadata = get_global_expert_location_metadata()
    if metadata is None or metadata.num_physical_experts != 384 or metadata.ep_size != 8:
        raise RuntimeError('Route capture expects 384 experts in the eight-rank placement')
    sources = Path(MODE_FILE).parent
    rank = get_parallel().moe_ep_rank
    shape = metadata.num_physical_experts
    ids = topk_ids.reshape(-1).long()
    ids = torch.where((ids >= 0) & (ids < shape), ids, shape)
    loads = torch.bincount(ids, minlength=shape + 1)[:shape].cpu().tolist()
    layers = metadata.physical_to_logical_map_cpu
    sequence = batch.seq_lens_cpu.tolist()
    if rank == 0 and not (sources / 'route-map.json').exists():
        (sources / 'route-map.json').write_text(json.dumps(layers.tolist()) + '\n')
    capture = next(tag for tag in active if tag.startswith('route-'))
    with (sources / f'{capture}-rank-{rank}.jsonl').open('a') as stream:
        row = {'layer': moe.layer_id, 'contexts': sequence, 'physical_counts': loads}
        stream.write(json.dumps(row, separators=(',', ':')) + '\n')


def pool_transform(source):
    source = replace(source, "        self._batch_active_pages: dict[str, _BatchActivePages] = {\n",
                     "        self._replay_flat_ids = {}\n        self._batch_active_pages: dict[str, _BatchActivePages] = {\n", POOL)
    source = replace(source, """        for family, cache in self._batch_active_pages.items():
""", """        self._replay_flat_ids = {}
        for family, cache in self._batch_active_pages.items():
""", POOL)
    start = '    def remap_flat_token_ids_for_read('
    position = source.index(start)
    stop = source.index('\n    def ', position + len(start))
    body = replace(source[position:stop], """        return remap_indices_to_staging(
""", """        use_reuse = _replay.enabled('AC2') and not torch.cuda.is_current_stream_capturing()
        if use_reuse:
            # Exact tensor identity prevents reuse after a new page selection or query layout.
            # An extra staging buffer belongs to one KV source and compression ratio.
            family_key = ('swa',) if family == 'swa' else (family, ratio,
                self.source_layer_of(layer_id) if ratio in (1, 2) else layer_id)
            prior = self._replay_flat_ids.get(family_key)
            if prior is not None and prior[0] is indices and prior[1] is selected:
                _replay.hit('AC2', family, indices.numel())
                return prior[2]
        result = remap_indices_to_staging(
""", POOL)
    body += """        if use_reuse:
            self._replay_flat_ids[family_key] = (indices, selected, result)
        return result
\n"""
    return replay_import(source[:position] + body + source[stop:])


def engram_transform(source):
    return replace(source, """        if x.shape[0] == 0:
            # Nothing to gate, and the MXFP8 quantize behind wkv rejects an
""", """        return self.with_lookup(x, emb)

    def with_lookup(self, x, emb):
        if x.shape[0] == 0:
            # Nothing to gate, and the MXFP8 quantize behind wkv rejects an
""", ENGRAM)


def model_transform(source):
    source = parent.select_cross_layer_hcu_mhc(source)
    source = replace(source, """            hidden_states = hc_combine(
                pre_hc_head.float(), last_pre, self.hc_mult, hidden_states.dtype
            )
""", """            if (
                _is_hcu and _replay.enabled('LT3-head') and pre_hc_head.dtype == torch.bfloat16
                and forward_batch.forward_mode.is_extend_without_speculative()
            ):
                hc_head_input = pre_hc_head
                _replay.hit('LT3-head', pre_hc_head.shape[0])
            else:
                hc_head_input = pre_hc_head.float()
            hidden_states = hc_combine(
                hc_head_input, last_pre, self.hc_mult, hidden_states.dtype
            )
""", parent.MODEL)
    start = '    def _forward_prepare(\n'
    end = '    def forward(\n'
    head, sep, rest = source.partition(start)
    prepare, forward, after = rest.partition(end)
    if not sep or not forward:
        raise RuntimeError('Could not identify MQA forward preparation')
    prepare = replace(prepare, """        if self.compress_ratio in (1, 2) and (
            self.compressor is not None or self.indexer is not None
        ):
""", """        pipe = None
        if overlap_layer_split_prefetch:
            pipe = _replay.begin_sparse_pipe(attn_backend, self, forward_batch, q_for_wqb, positions, q_out)
        if self.compress_ratio in (1, 2) and (
            self.compressor is not None or self.indexer is not None
        ):
""", parent.MODEL)
    prepare = replace(prepare, """                attn_backend.forward_low_ratio_sources(
                    layer=self,
                    x=x,
                    q_lora=q_lora,
                    positions=positions,
                    forward_batch=forward_batch,
                )
""", """                attn_backend._replay_sparse_pipe = pipe
                try:
                    attn_backend.forward_low_ratio_sources(
                        layer=self, x=x, q_lora=q_lora, positions=positions,
                        forward_batch=forward_batch,
                    )
                finally:
                    attn_backend._replay_sparse_pipe = None
""", parent.MODEL)
    prepare = replace(prepare, """        if overlap_layer_split_prefetch:
            # Keep collective order unchanged. KV and indexer sources are ready;
""", """        if pipe is not None and pipe.q is not None:
            attn_backend._replay_sparse_result = pipe.finish()
            return pipe.q, kv
        if overlap_layer_split_prefetch:
            # Keep collective order unchanged. KV and indexer sources are ready;
""", parent.MODEL)
    after = replace(after, """        if unified:
            # only the HIP radix backend takes these; passing them always would
""", """        precomputed_attention = _replay.take_sparse_result(attn_backend)
        if precomputed_attention is not None:
            o = precomputed_attention[:, tp_slice, :]
        elif unified:
            # only the HIP radix backend takes these; passing them always would
""", parent.MODEL)
    source = head + sep + prepare + forward + after
    source = replace(source, """                o = channelwise_int8.grouped(
                    o, self.wo_a, self.n_local_groups, self.o_lora_rank
                )
""", """                if _is_hcu and not get_forward().sp_active and forward_batch.forward_mode.is_extend_without_speculative():
                    with _replay.projection_mode(self):
                        o = channelwise_int8.grouped(o, self.wo_a, self.n_local_groups, self.o_lora_rank)
                else:
                    o = channelwise_int8.grouped(o, self.wo_a, self.n_local_groups, self.o_lora_rank)
""", parent.MODEL)
    source = replace(source, "        o, _ = self.wo_b(\n            o.flatten(1) if isinstance(o, torch.Tensor) else o,\n",
                     """        if isinstance(o, _replay.FusedProjectionInput):
            placeholder = o.quantized.new_empty((1,), dtype=o.dtype).expand_as(o.quantized)
            prequantized = (o.quantized, o.scales)
            flat = placeholder
        else:
            prequantized = None
            flat = o.flatten(1) if isinstance(o, torch.Tensor) else o
        if _replay.enabled('FF1-check') and isinstance(o, torch.Tensor):
            _replay.hit('FF1', tuple(o.shape), o.stride(), flat.stride(),
                        o.data_ptr() == flat.data_ptr(), type(self.wo_b.quant_method).__name__)
        o, _ = self.wo_b(
            flat,
            **({'prequantized_wo_a': prequantized} if prequantized is not None else {}),
""", parent.MODEL)
    before, marker, body = source.partition("    def _forward_layers_hc_pre_from_prev(\n")
    if not marker:
        raise RuntimeError("Cannot find the model layer loop")
    body = replace(body, "        hash_ids = None\n", "        _replay.begin_batch()\n        hash_ids = None\n", parent.MODEL)
    body = replace(body, "        for i in range(self.start_layer, end_layer):\n", """        pending_engram = None
        for i in range(self.start_layer, end_layer):
            if (
                _is_hcu and _replay.enabled('LT2') and cp_extend and hash_ids is not None
                and i + 1 < end_layer and (tail is None or i + 1 < self.late_layer_start)
                and (future := self.layers[i + 1].engram) is not None and future.embed._shared
            ):
                hash_rows = hash_ids[:, future.layer_hash_index].contiguous()
                lookup_stream = _replay.side_stream(hash_rows.device, 'engram')
                lookup_stream.wait_stream(torch.cuda.current_stream(hash_rows.device))
                with torch.cuda.stream(lookup_stream):
                    hash_rows.record_stream(lookup_stream)
                    emb = future.embed(hash_rows, forward_batch, cp_all_tokens=True)
                pending_engram = (i + 1, lookup_stream, emb)
                _replay.hit('LT2', i + 1, hash_rows.shape[0])
""", parent.MODEL)
    body = replace(body, """                hidden_states = engram(
                    state.residual,
                    hash_ids[:, engram.layer_hash_index],
                    forward_batch,
                    cp_all_tokens=cp_extend,
                )
""", """                if pending_engram is not None and pending_engram[0] == i:
                    _, stream, emb = pending_engram
                    consumer = torch.cuda.current_stream(emb.device)
                    consumer.wait_stream(stream)
                    emb.record_stream(consumer)
                    hidden_states = engram.with_lookup(state.residual, emb)
                    pending_engram = None
                else:
                    hidden_states = engram(
                        state.residual,
                        hash_ids[:, engram.layer_hash_index],
                        forward_batch,
                        cp_all_tokens=cp_extend,
                    )
""", parent.MODEL)
    body = replace(body, "                    seam_open=tail is None,\n", """                    seam_open=tail is None or (
                        _is_hcu and _replay.enabled('LT1')
                        and i + 1 < self.late_layer_start
                        and not (capture_dspark and i + 1 in dspark_layers_to_capture)
                    ),
""", parent.MODEL)
    before = replace(before, "            fuse_all_reduce_mhc = self._can_fuse_ffn_mhc and can_fuse_all_reduce(\n",
                     """            if fuse_local_mhc and _replay.enabled('LT1'):
                _replay.hit('LT1', self.layer_id, x.shape[0])
            fuse_all_reduce_mhc = self._can_fuse_ffn_mhc and can_fuse_all_reduce(
""", parent.MODEL)
    return replay_import(before + marker + body)


def moe_transform(source):
    source = replace(source, "    if fork_mega_moe:\n        current_stream = torch.cuda.current_stream()\n", """    early_router = None
    early_stream = None
    if (
        _replay.enabled('FF2') and not fork_mega_moe and is_w4a8 and _is_hcu
        and num_tokens >= 1024 and hidden_states.is_cuda and forward_batch is not None
        and forward_batch.forward_mode.is_extend_without_speculative()
        and getattr(moe, 'shared_experts', None) is not None and not get_is_capture_mode()
    ):
        early_stream = _replay.side_stream(hidden_states.device, 'router')
        early_stream.wait_stream(torch.cuda.current_stream(hidden_states.device))
        with torch.cuda.stream(early_stream):
            hidden_states.record_stream(early_stream)
            early_router = moe.gate(hidden_states, forward_batch=forward_batch)
        _replay.hit('FF2', num_tokens)

    if fork_mega_moe:
        current_stream = torch.cuda.current_stream()
""", parent.MOE)
    source = replace(source, """    with mega_stream_ctx:
        y = _run_mega_routed(
            moe, hidden_states, forward_batch, input_ids_global, num_tokens
        )
""", """    if early_stream is not None:
        consumer = torch.cuda.current_stream(hidden_states.device)
        consumer.wait_stream(early_stream)
        early_router.record_stream(consumer)
    with mega_stream_ctx:
        y = _run_mega_routed(
            moe, hidden_states, forward_batch, input_ids_global, num_tokens,
            router_logits=early_router,
        )
""", parent.MOE)
    source = replace(source, """    num_tokens: int,
) -> torch.Tensor:
    hidden_size = moe.config.hidden_size
""", """    num_tokens: int,
    *,
    router_logits=None,
) -> torch.Tensor:
    hidden_size = moe.config.hidden_size
""", parent.MOE)
    source = replace(source, "        router_logits = moe.gate(hidden_states, forward_batch=forward_batch)\n",
                     "        if router_logits is None:\n            router_logits = moe.gate(hidden_states, forward_batch=forward_batch)\n", parent.MOE)
    source = replace(source, "        topk_ids = topk_output.topk_ids\n        topk_weights = topk_output.topk_weights\n",
                     """        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights
        if (_replay.enabled('M1-capture') and forward_batch is not None
                and forward_batch.forward_mode.is_extend_without_speculative() and num_tokens):
            _replay.observe_routes(moe, topk_ids, forward_batch)
""", parent.MOE)
    from f25_live_gate import rewrite_moe

    return replay_import(rewrite_moe(source))


def scatter_pipeline(ext, group_gemm, p, args, l1, l2, x, scale, gate_up, act,
                     act_scale, down, indices, routes, offsets, num_tokens,
                     clamp, gemm_config, alignment):
    import torch
    from lightop import fuse_silu_mul_clamp_quant_ep

    # The production route list is expert-aligned. An aligned cut can split one
    # expert across two groups while leaving every GEMM tile's expert unchanged.
    (block_m1, n_loop1), (block_m2, n_loop2) = gemm_config
    cut = (num_tokens * p.num_topk // 2 // alignment) * alignment
    if not 0 < cut < routes.numel() or x.shape[1] < act.shape[1]:
        return False
    scatter_stream = side_stream(down.device, 'w4a8-scatter')
    main = torch.cuda.current_stream(down.device)
    key = (cut, down.shape[1])
    cached = getattr(p, '_replay_scatter_workspace', None)
    if cached is None or cached[0] != key:
        cached = key, down.new_empty(key)
        p._replay_scatter_workspace = cached
    first_output = cached[1]
    aligned_rows = offsets[-1:]
    first_rows = aligned_rows.clamp(max=cut)
    second_rows = (aligned_rows - cut).clamp_min(0)
    vectorized = os.getenv('MEGAMOE_W4A8_VECTOR_SCATTER', '1') == '1'

    def project(group, active_rows, output):
        group_x, group_scale, group_indices = x[group], scale[group], indices[group]
        first = gate_up[group]
        group_gemm((group_x, group_scale), l1, first, group_indices, block_m=block_m1, n_loop=n_loop1)
        activation, activation_scale = act[group], act_scale[group]
        fuse_silu_mul_clamp_quant_ep(
            first.unsqueeze(0), float(clamp), active_rows,
            expect_m=min(group_indices.numel(), 4096), output=activation.unsqueeze(0),
            scales=activation_scale.unsqueeze(0),
        )
        group_gemm((activation, activation_scale), l2, output, group_indices,
                   block_m=block_m2, n_loop=n_loop2)

    left = slice(None, cut)
    right = slice(cut, None)
    project(left, first_rows, first_output)
    scatter_stream.wait_stream(main)
    with torch.cuda.stream(scatter_stream):
        first_output.record_stream(scatter_stream)
        routes.record_stream(scatter_stream)
        ext.scatter_routes(p.buffer, routes[left], first_output, *args, vectorized)
    project(right, second_rows, down[right])
    ext.scatter_routes(p.buffer, routes[right], down[right], *args, vectorized)
    main.wait_stream(scatter_stream)
    hit('M2', num_tokens, cut)
    return True


def w4a8_transform(source):
    anchor = '    if rows:\n        if not device_rows:\n'
    source = replace(source, anchor, """    pipelined = (
        _replay.enabled('M2') and tokens >= 2048 and device_rows
        and not rank_partials and combine_group_map is not None
        and _replay.scatter_pipeline(
            w4a8_ext, grouped_gemm, p, args, l1_weights, l2_weights, x, scale,
            gate_up, act, act_scale, down, indices, routes, offsets, tokens,
            activation_clamp, gemm_config, alignment,
        )
    )
    if rows and not pipelined:
        if not device_rows:
""", W4A8)
    from f1_live_gate import rewrite

    from f25_live_gate import rewrite_w4a8

    return replay_import(rewrite_w4a8(rewrite(source)))


def check_moe_pipeline(module):
    original = module.w4a8_mega_moe

    def verify(y, *args, **kwargs):
        global active
        if not enabled('M2-check') or not 2048 <= y.shape[0] <= 4096:
            return original(y, *args, **kwargs)
        import torch

        original(y, *args, **kwargs)
        replay = torch.empty_like(y)
        selection = active
        try:
            active = active | {'M2'}
            original(replay, *args, **kwargs)
        finally:
            active = selection
        mismatch = (y != replay).any(dim=1).sum().item()
        print('MODULE_REPLAY_M2_CHECK', y.device.index, y.shape[0], mismatch, flush=True)

    module.w4a8_mega_moe = verify


def check_candidate_publication(module):
    parent.skip_mid_chunk_publication(module)
    backend = module.DeepseekV4AttnBackend
    original = backend._low_ratio_index_topk_chunked

    def verify(self, indexer, q, kv, weights, ks, ke, compress_lens, k_slots,
               lc_per_req, q_lens_cpu, page_indices, raw_indices, candidate_blocks, rows_per_chunk):
        global active
        args = (self, indexer, q, kv, weights, ks, ke, compress_lens, k_slots,
                lc_per_req, q_lens_cpu, page_indices, raw_indices, candidate_blocks, rows_per_chunk)
        original(*args)
        if not enabled('AP2-check') or not indexer.is_candidate_source:
            return
        ref = self.forward_metadata.candidate_metadata
        input_selection = active
        active = active | {'AP2'}
        try:
            counts = select_tail_rows(self, q_lens_cpu)
            if counts is None:
                return
            ref_pages = page_indices.clone()
            ref_raw = raw_indices.clone() if raw_indices is not None else None
            original(*args)
            reduced = self.forward_metadata.candidate_metadata
            equal = all(a[-rows:].equal(b) for a, b, rows in zip(ref.request_block_ids, reduced.request_block_ids, counts))
            eq_pages = ref_pages.equal(page_indices)
            eq_raw = ref_raw is None or ref_raw.equal(raw_indices)
            print('MODULE_REPLAY_AP2_CHECK', q.device.index, q.shape[0],
                  equal, eq_pages, eq_raw, flush=True)
            self.forward_metadata.candidate_metadata = ref
            page_indices.copy_(ref_pages)
            if ref_raw is not None:
                raw_indices.copy_(ref_raw)
        finally:
            active = input_selection

    backend._low_ratio_index_topk_chunked = verify


if __name__ == "scnet_module_replay_entry":
    parent.transforms.update({parent.ATTENTION: candidate_transform,
                              parent.MODEL: model_transform,
                              parent.MOE: moe_transform,
                              ENGRAM: engram_transform,
                              POOL: pool_transform,
                              W4A8: w4a8_transform,
                              INT8_GEMM: int8_gemm_transform,
                              LINEAR: linear_transform})
    parent.patches[W4A8] = check_moe_pipeline
    parent.patches[parent.ATTENTION] = check_candidate_publication
else:
    # Also install the hook in scheduler processes started with multiprocessing spawn.
    import scnet_module_replay_entry

if __name__ == "__main__":
    from sglang.cli.main import main

    raise SystemExit(main())
