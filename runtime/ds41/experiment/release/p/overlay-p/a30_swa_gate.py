"""Use prepacked native SWA pages in validated L0/L1 CP8 windows."""

from functools import lru_cache
import json
import mmap
import os
from pathlib import Path
import struct

import torch


with open(os.environ['SCNET_A30_CONTROL'], 'r+b', buffering=0) as file:
    control = mmap.mmap(file.fileno(), 4096, access=mmap.ACCESS_WRITE)


@lru_cache(maxsize=1)
def scopes():
    records = json.loads(Path(__file__).with_name('a30-scopes.json').read_text())
    return {(row['layer'], row['context'], row['rows']): row['layout'] for row in records}


def tally(rank, field):
    offset = 64 + 64 * rank + 8 * field
    value, = struct.unpack_from('<Q', control, offset)
    struct.pack_into('<Q', control, offset, value + 1)


def eligible(layer, backend, pool, batch):
    if (layer.layer_id not in (0, 1) or layer.compress_ratio != 0 or layer.indexer is not None
            or layer.compressor is not None or getattr(pool, 'cp_size', 0) != 8
            or pool.request_window is not None or pool.get_swa_key_layout().name != 'V4'
            or not batch.rids or not batch.forward_mode.is_context_parallel_extend()
            or batch.seq_lens_cpu is None or batch.extend_seq_lens_cpu is None
            or len(batch.seq_lens_cpu) != len(batch.rids) or len(batch.extend_seq_lens_cpu) != len(batch.rids)
            or backend.forward_metadata.late_layer_tail is not None or batch.attn_cp_metadata is None
            or getattr(batch.attn_cp_metadata, 'gather_index', None) is not None
            or torch.cuda.is_current_stream_capturing()):
        return None
    from sglang.srt.layers.attention.dsa.utils import is_dsa_prefill_cp_round_robin_split
    from sglang.srt.layers.cp.utils import enable_cp_v2

    if enable_cp_v2() or not is_dsa_prefill_cp_round_robin_split():
        return None
    contexts, extents = tuple(map(int,batch.seq_lens_cpu)),tuple(map(int,batch.extend_seq_lens_cpu))
    if any(e<=0 or c<e for c,e in zip(contexts,extents)):
        return None

    context,extent = sum(contexts),sum(extents)
    if len(extents)>1 or extent%8:
        return 'paged-ragged',context,extent
    layout = 'paged-collective-overlap'
    return (layout, context, extent) if layout is not None else None


def enable(layer, backend, pool, batch):
    chosen = eligible(layer, backend, pool, batch)
    if not chosen:
        return False
    if control[0] == 0:
        tally(pool.cp_rank, 0)
        return False
    return True


def prepare(store, layer, backend, pool, batch, overlap):
    if not overlap or not control[0]:
        return None
    chosen = eligible(layer, backend, pool, batch)
    if chosen is None:
        return None
    layout, context, extent = chosen
    metadata = backend.forward_metadata
    if metadata.sparse_prefill_cache is None:
        metadata.sparse_prefill_cache = backend._build_sparse_prefill_chunk_cache(
            batch, metadata.core_attn_metadata, num_qo_tokens=getattr(batch,"_stack_local_kv_rows",(extent+7)//8))
    cache = metadata.sparse_prefill_cache
    history = sum(min(int(c)-int(e),pool.sliding_window-1) for c,e in zip(batch.seq_lens_cpu,batch.extend_seq_lens_cpu))
    if cache.num_reqs != len(batch.rids) or cache.swa_token_ids.numel() != history + extent:
        return None
    owner = pool._get_layer_owner_rank(layer.layer_id)
    tally(pool.cp_rank, 1)
    return store(batch, layer.layer_id, context, extent, owner, control[0] == 2, layout, {}), False


def record(pool, layer, result):
    if layer in (0, 1) and control[0] == 2 and result is not None:
        tally(pool.cp_rank, 2 if all(result) else 3)


def transform_model(source):
    anchor = '        overlap_layer_split_prefetch = (\n'
    assert source.count(anchor) == 1
    start = source.index(anchor)
    stop = source.index('\n\n        if enable_multi_stream:', start)
    condition = source[start:stop]
    ratio = '            and self.compress_ratio in (1, 2)\n'
    guard = '            and not is_in_breakable_cuda_graph()\n'
    assert condition.count(ratio) == condition.count(guard) == 1
    revised = condition.replace(ratio, '').replace(guard, guard + '''            and (self.compress_ratio in (1, 2)
                 or _allow_pure_swa(self, attn_backend, get_token_to_kv_pool(), forward_batch))
''')
    return (source[:start] + '        from a30_swa_gate import enable as _allow_pure_swa\n\n' +
            revised + source[stop:])


def install(entry, module):
    import sys

    assert module not in sys.modules
    previous = entry.transforms[module]
    entry.transforms[module] = lambda source: transform_model(previous(source))
