"""One resident expert slot per rank with a source-local route table."""
from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
import sys

CANDIDATE = 'MOE-SOURCE-AFFINITY'
OLD_HASH = '3d9cbb7c0fd35a5b68157e44f95143817f7bfc4c3e1ed9dc329d95aa76d15499'
OLD_ROOT = Path('/experiment/moe-seven-20261130')
_old = None
_cache = {}
_lookup = {}


def shadow_live_parent(patch, replica):
    import megamoe.w4a8 as native
    code = native.__subchain_source
    replacements = (
        ('        grouped_gemm((x, scale), l1_weights, gate_up, indices, block_m=block_m1, n_loop=n_loop1)\n',
         '        _seven.gate(grouped_gemm, p, (x, scale), l1_weights, gate_up, indices, routes, block_m1, n_loop1)\n'),
        ('    p._w4a8_active_rows = offsets[-1:]\n',
         '    rows = _seven.workspace_rows(rows, ranks, p.num_max_tokens_per_rank, local_experts, alignment, tokens)\n'
         '    p._w4a8_active_rows = offsets[-1:]\n'),
    )
    for old, new in replacements:
        assert code.count(old) == 1, old
        code = code.replace(old, new, 1)
    scope = dict(vars(native), _seven=replica, _reuse_parent_workspace=globals().get('_reuse_parent_workspace'))
    exec(compile(patch(code), __file__, 'exec'), scope)
    return scope['w4a8_mega_moe']


def original_replica():
    global _old
    if _old is None:
        source = OLD_ROOT / 'plugins' / ('e1-' + OLD_HASH[:16] + '.py')
        assert hashlib.sha256(source.read_bytes()).hexdigest() == OLD_HASH
        sys.path.insert(0, str(OLD_ROOT))
        spec = importlib.util.spec_from_file_location('moe_balance_frozen_e1_projection', source)
        _old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_old)
        _old.shadow = shadow_live_parent
    return _old


@contextmanager
def install(module, moe, x, batch, plan):
    import os
    import torch
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

    # The resident weights and native kernels are the same for all route tables.
    old = original_replica()
    rank = get_parallel().moe_ep_rank
    layer, context = int(moe.layer_id), int(batch.seq_lens_cpu[0])
    policy = plan['policy'][f'{layer}:{context}']
    placement = tuple(policy['hot_physical_by_rank'])
    key = layer, placement, moe.experts.mega_l1_weights[0].data_ptr()
    if key not in _cache:
        if 'SCNET_SEVEN_ROOT' not in os.environ:
            os.environ['SCNET_SEVEN_ROOT'] = str(OLD_ROOT)
        _cache[key] = old.Replica(moe, {'replica': {'hot_physical_by_rank': placement, 'targets_by_hot': {}}})
    replica = _cache[key]
    table_key = key, layer, context, plan['name']
    if table_key not in _lookup:
        if plan.get('reuse_workspace'):
            import torch.distributed as dist
            counts = [None] * 8
            dist.all_gather_object(counts, len(x), group=get_parallel().moe_ep_group.cpu_group)
            assert len(set(counts)) == 1 and len(x) in (3828, 3962), counts
        cpu = torch.arange(384, dtype=torch.int64)
        cpu = (cpu // 48 * 49 + cpu % 48)[None].expand(16, 384).clone()
        for src, bucket, expert, target in policy['source_bucket_targets']:
            if src == rank:
                assert placement[target] == expert
                cpu[bucket, expert] = target * 49 + 48
        source = get_global_expert_location_metadata().physical_to_logical_map_cpu[layer].reshape(-1)
        expanded = torch.stack([source[v] for r in range(8)
                               for v in (*range(r * 48, (r + 1) * 48), placement[r])])
        assert torch.equal(expanded[cpu], source[None].expand(16, 384))
        _lookup[table_key] = cpu.to(x.device)
        print('MOE_SOURCE_AFFINITY', layer, context, rank, len(policy['source_bucket_targets']), flush=True)
    lookup = _lookup[table_key]

    parent = module['_run_standalone_hcu_w4a8_mega_moe']

    def run(hidden, ids, weights, experts, buffer, **settings):
        assert buffer.num_experts == 384
        redirected = replica.remap(ids, lookup)
        buffer.num_experts = 392
        try:
            return parent(hidden, redirected, weights, replica.proxy_experts, buffer, **settings)
        finally:
            buffer.num_experts = 384

    module['_run_standalone_hcu_w4a8_mega_moe'] = run
    try:
        with old.install_native(replica.function):
            yield
    finally:
        module['_run_standalone_hcu_w4a8_mega_moe'] = parent
