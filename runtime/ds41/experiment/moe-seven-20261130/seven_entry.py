"""Attach opt-in candidate instrumentation after the complete retained parent."""
import os
import five_methods_entry
import module_entry

MOE='sglang.srt.layers.moe.mega_moe'
previous=module_entry.transforms[MOE]

def transform(source):
    source=previous(source)
    mark='def _run_mega_routed(\n'
    assert source.count(mark)==1
    wrapper='''_seven_parent_forward = forward_mega_moe

def forward_mega_moe(moe, hidden_states, forward_batch=None, input_ids_global=None):
    from seven_runtime import forward
    return forward(_seven_parent_forward, globals(), moe, hidden_states, forward_batch, input_ids_global)


'''
    source=source.replace(mark,wrapper+mark,1)
    mark='        topk_weights = topk_output.topk_weights\n'
    assert source.count(mark)==1
    source=source.replace(mark,mark+'''        from seven_runtime import observe
        observe(moe, forward_batch, hidden_states, topk_ids, topk_weights)
''',1)
    return source

module_entry.transforms[MOE]=transform

W4A8='megamoe.w4a8'
previous_w4a8=module_entry.transforms[W4A8]

def native_transform(source):
    source=previous_w4a8(source)
    old='        grouped_gemm((x, scale), l1_weights, gate_up, indices, block_m=block_m1, n_loop=n_loop1)\n'
    new='        _seven.gate(grouped_gemm, p, (x, scale), l1_weights, gate_up, indices, routes, block_m1, n_loop1)\n'
    assert source.count(old)==1
    source=source.replace(old,new,1)
    mark='    rank_barrier(p, rank_idx=rank, num_ranks=ranks, graph_max_tokens=tokens)\n'
    assert source.count(mark)==1
    source=source.replace(mark,'    _seven.before_barrier(p, tokens)\n'+mark,1)
    mark='    offsets = w4a8_ext.count_routes(p.buffer, *args, alignment)\n'
    assert source.count(mark)==1
    source=source.replace(mark,'    offsets = _seven.count_routes(w4a8_ext, p, args, alignment)\n',1)
    mark='    p._w4a8_active_rows = offsets[-1:]\n'
    assert source.count(mark)==1
    source=source.replace(mark,'    rows = _seven.workspace_rows(rows, ranks, p.num_max_tokens_per_rank, local_experts, alignment, tokens)\n'+mark,1)
    mark='''    w4a8_ext.gather_routes(p.buffer, offsets, routes, indices, x, scale, *args,
                           device_rows, inverse, route_weights)
'''
    assert source.count(mark)==1
    source=source.replace(mark,'''    _seven.gather_routes(w4a8_ext, p, offsets, routes, indices, x, scale, args,
                         device_rows, inverse, route_weights)
''',1)
    source='import seven_native as _seven\n'+source
    return source+'\n__seven_source = '+repr(source)+'\n'

module_entry.transforms[W4A8]=native_transform

if __name__=='__main__':
    from sglang.cli.main import main
    raise SystemExit(main())
