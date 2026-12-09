def shared_workspace_source(source):
    marker = '    key = (rows, hidden, intermediate)\n'
    replacement = '''    # Shared capacity, preserving native48 and replica49 invocation shapes.
    required_rows = rows
    shared_bound = ranks * p.num_max_tokens_per_rank * p.num_topk + max(49, local_experts) * (alignment - 1)
    rows = max(rows, ((shared_bound + alignment - 1) // alignment) * alignment)
    prior_arena = getattr(p, '_w4a8_workspace', None)
    if prior_arena is not None and prior_arena[0][1:] == (hidden, intermediate):
        rows = max(rows, prior_arena[0][0])
    key = (rows, hidden, intermediate)
'''
    assert source.count(marker) == 1
    source = source.replace(marker, replacement, 1)
    unpack = '    _, routes, indices, x, scale, gate_up, act, act_scale, down = cached\n'
    sliced = unpack + '''    rows = required_rows
    routes, indices, x, scale, gate_up, act, act_scale, down = (v[:rows] for v in (routes, indices, x, scale, gate_up, act, act_scale, down))
'''
    assert source.count(unpack) == 1
    return source.replace(unpack, sliced, 1)

"""All-disabled instrumentation over the byte-frozen A30 retained parent."""
import ast
import five_methods_entry
import module_entry

MOE='sglang.srt.layers.moe.mega_moe'
previous=module_entry.transforms[MOE]

def transform(source):
    source=previous(source)
    function=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='forward_mega_moe')
    forward_source='\n'.join(source.splitlines()[function.lineno-1:function.end_lineno])+'\n'
    mark='def _run_mega_routed(\n'
    assert source.count(mark)==1
    wrapper='''_subchain_parent_forward = forward_mega_moe

def forward_mega_moe(moe, hidden_states, forward_batch=None, input_ids_global=None):
    from subchain_runtime import forward
    return forward(_subchain_parent_forward, globals(), moe, hidden_states, forward_batch, input_ids_global)


'''
    return source.replace(mark,wrapper+mark,1)+'\n__subchain_forward_source = '+repr(forward_source)+'\n'

module_entry.transforms[MOE]=transform
W4A8='megamoe.w4a8'
previous_w4a8=module_entry.transforms[W4A8]

def native_transform(source):
    source=shared_workspace_source(previous_w4a8(source))
    return source+'\n__subchain_source = '+repr(source)+'\n'

module_entry.transforms[W4A8]=native_transform
import subchain_runtime  # CPU-only initialization before model startup

if __name__=='__main__':
    from sglang.cli.main import main
    raise SystemExit(main())
