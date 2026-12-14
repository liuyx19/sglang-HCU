"""Insert the C1 compressor scheduling change after the active overlay."""

import hashlib
import importlib
import os
from pathlib import Path
import textwrap


ATTENTION = 'sglang.srt.layers.attention.deepseek_v4_backend'
MODE = os.environ.get('SCNET_C1_COMPRESSOR_PROJECTION')
AUDIT_NONCE = os.environ.get('SCNET_C1_AUDIT_NONCE')
ROUTE_DIR = os.environ.get('SCNET_C1_ROUTE_DIR')


def prepare_c1(layer,x,batch,total,gather):
    from general_compressor import c1
    return c1(layer,x,batch,total,gather)


def transform(source):
    prefix, start, rest = source.partition('    def _forward_low_ratio_sources_cp(\n')
    body, stop, suffix = rest.partition('    def _low_ratio_hcu_query_lens(')
    old = '        if run_compressor and layer.compressor is not None:\n'
    indexer = '        if run_indexer and layer.indexer is not None:\n'
    if not start or not stop or body.count(old) != 1 or body.count(indexer) != 1:
        raise RuntimeError('The live CP compressor source differs from the measured fixture')
    intro, _, compress_and_index = body.partition(old)
    compress, _, remainder = compress_and_index.partition(indexer)
    additional = '''            from module_scope_c1_entry import prepare_c1

            c1_latent = prepare_c1(
                layer, x, forward_batch, total, cp_materialize_global_token_order,
            ) if tail is None else None
            if c1_latent is None:
'''
    consumer = '''            else:
                from scnet_module_replay_entry import hit

                hit('MODULE-SCOPE-C1-COMPRESSOR', layer.layer_id, total)
                self._low_ratio_write_group(
                    layer, None, self.forward_metadata.core_metadata.c1_out_loc[:total],
                    pos_global, fuse_index_store=x.is_cuda and _supports_index_k_rope_pack(),
                    fuse_rope_fq_store=True, normalized_latent=c1_latent,
                )
'''
    new_body = intro + old + additional + textwrap.indent(compress, '    ') + consumer + indexer + remainder
    return prefix + start + new_body + stop + suffix


def capture_experts(moe, ids, weights, batch):
    if batch is None or ids.shape != (4096, 6) or not batch.forward_mode.is_extend_without_speculative():
        return
    rids = getattr(batch, 'rids', None)
    if not rids or not rids[0].startswith(f'scnet-c1-{AUDIT_NONCE}-'):
        return
    layer = moe.layer_id
    context = int(batch.seq_lens_cpu[0])
    if layer not in (1, 8, 14, 20):
        return

    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.runtime_context import get_parallel
    import torch

    parallel = get_parallel()
    metadata = get_global_expert_location_metadata()
    if metadata is None or len(metadata.physical_to_logical_map_cpu[layer]) != 384 or metadata.ep_size != 8:
        raise RuntimeError('The live expert placement changed during route capture')
    physical_ids = ids.to(device='cpu', dtype=torch.int64)
    mapping = metadata.physical_to_logical_map_cpu[layer]
    valid = (physical_ids >= 0) & (physical_ids < len(mapping))
    logical_ids = torch.full_like(physical_ids, -1)
    logical_ids[valid] = mapping[physical_ids[valid]].long()
    rank = parallel.moe_ep_rank
    request = hashlib.sha256(rids[0].encode()).hexdigest()[:20]
    dest = Path(ROUTE_DIR) / f'{request}-context{context}-layer{layer}-rank{rank}.pt'
    temporary = dest.with_suffix('.tmp')
    torch.save({'logical_ids': logical_ids, 'physical_ids': physical_ids,
                'weights': weights.detach().to(device='cpu', dtype=torch.float32),
                'physical_to_logical': mapping}, temporary)
    temporary.replace(dest)


def add_route_capture(source):
    anchor = '        topk_ids = topk_output.topk_ids\n        topk_weights = topk_output.topk_weights\n'
    if source.count(anchor) != 1:
        raise RuntimeError('Expected one native MegaMoE routing result')
    return source.replace(anchor, anchor + '''        from module_scope_c1_entry import capture_experts

        capture_experts(moe, topk_ids, topk_weights, forward_batch)
''')


def install():
    parent = os.environ['SCNET_C1_SCOPE_PARENT_MODULE']
    if parent not in ('scnet_module_replay_entry', 'module_scope_overlay', 'module_scope_cp_entry',
                      'module_scope_dspark_entry', 'module_scope_swa_entry'):
        raise RuntimeError('Expected the current Prefill overlay')
    importlib.import_module(parent)
    import module_entry

    current = module_entry.transforms[ATTENTION]
    module_entry.transforms[ATTENTION] = lambda source: transform(current(source))
    if ROUTE_DIR and AUDIT_NONCE:
        existing = module_entry.transforms[module_entry.MOE]
        module_entry.transforms[module_entry.MOE] = lambda source: add_route_capture(existing(source))


if __name__ == 'module_scope_c1_entry':
    install()
else:
    import module_scope_c1_entry

if __name__ == '__main__':
    from sglang.cli.main import main

    raise SystemExit(main())
