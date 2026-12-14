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


# P side only. Register before importing the scheduler, on every process.
import sys as _astra_sys
def _admission_source(source):
    import hashlib
    if hashlib.sha256(source.encode()).hexdigest()!='94fccae899c7760c704dbffa6dfdbcd07afbcb7ef0a26a9dfc567232ea9f8a09':
        raise RuntimeError("Unexpected request receiver source")
    rows=source.splitlines(True)
    for begin,end,part in [(1246, 1247, ['        # In non-PP, non-DP prefill the input list and chunk lifecycle\n', '        # already agree across the worker group. A separate MIN vote on the\n', '        # same CPU communicator as the batch readiness poll prevents a\n', '        # rank-local backpressure signal from splitting the scheduling path.\n', '        defer=False\n', '        burst=(bool(self.waiting_queue) and self.chunked_req is None and\n', '               len(self.waiting_queue)+len(self.disagg_prefill_bootstrap_queue.queue)>1 and\n', '               get_parallel().attn_dp_size==1 and get_parallel().pp_size==1)\n', '        if burst:\n', '            defer=self._astra_wait_for_ready_peers(running_batch,last_batch)\n', '        else:\n', '            self._astra_collect_count=0\n', '        if burst and self.tp_size>1:\n', "            vote=torch.tensor([int(defer)],dtype=torch.int32,device='cpu')\n", '            torch.distributed.all_reduce(vote,op=torch.distributed.ReduceOp.MIN,\n', '                                         group=self.tp_cpu_group)\n', '            defer=bool(vote.item())\n', '            if not defer:self._astra_collect_count=12\n', '        if defer:\n', '            prefill_plan = NextBatchPlan(batch_to_run=None,running_batch=running_batch)\n', '        else:\n', '            prefill_plan = self.get_new_batch_prefill(running_batch)\n']), (1220, 1220, ['    def _astra_wait_for_ready_peers(self, running_batch, last_batch):\n', "        # The event loop's existing CP/TP poll already makes the admission\n", '        # decision collectively. Work only with those synchronized queue counts.\n', '        # The same loop runs intake, abort handling and transfer during a delay.\n', '        ready=len(self.waiting_queue)\n', '        if not ready:\n', '            self._astra_collect_count=0\n', '            return False\n', '        par=get_parallel()\n', '        if (last_batch is not None or self.chunked_req is not None or\n', '                not running_batch.is_empty() or self.disagg_prefill_inflight_queue or\n', '                par.attn_dp_size != 1 or par.pp_size != 1 or\n', '                self.enable_priority_preemption or ready>=self.max_running_requests):\n', '            self._astra_collect_count=0\n', '            return False\n', "        passes=getattr(self,'_astra_collect_count',0)\n", '        pending=len(self.disagg_prefill_bootstrap_queue.queue)\n', '        # A singleton is not subject to admission control. For a concurrent\n', '        # burst is visible, leave a bounded number of passes for bootstrap.\n', '        budget=0 if ready+pending<=1 else (12 if pending else 6)\n', '        if passes>=budget:\n', '            # Do not repeatedly re-delay a resource-starved set of requests.\n', '            self._astra_collect_count=12\n', '            return False\n', '        self._astra_collect_count=passes+1\n', '        return True\n', '\n'])]:
        rows[begin:end]=part
    code=''.join(rows)
    if hashlib.sha256(code.encode()).hexdigest()!='0aad69c81d8beecbc77cfb702ab20d12a9abde4ad7b2872a610ed80f11c9123b':
        raise RuntimeError("Incorrect admission transform")
    print('ASTRA_ADMISSION_READY','0aad69c81d8beecbc77cfb702ab20d12a9abde4ad7b2872a610ed80f11c9123b',flush=True)
    return code
_astra_receiver='sglang.srt.disaggregation.prefill'
if _astra_receiver in module_entry.transforms or _astra_receiver in _astra_sys.modules:
    raise RuntimeError("Preloaded or duplicate scheduler receiver")
from xp_schedpatch import adapt as _xp_adapt
module_entry.transforms[_astra_receiver]=lambda src:_xp_adapt(_admission_source(src))


_X449_scheduler='sglang.srt.managers.scheduler'
_X449_previous=module_entry.transforms.get(_X449_scheduler)
def _x449_inject(source):
    import hashlib
    if hashlib.sha256(source.encode()).hexdigest()!='26232bb7e7bbabb270f7608f00ae543824ddc9d77f6bea7b2671269d2fd2a5c6':
        raise RuntimeError('Unrecognized scheduler for P449 launch')
    text=source if _X449_previous is None else _X449_previous(source)
    anchor='def run_scheduler_process(\n'
    if text.count(anchor)!=1:raise RuntimeError('Ambiguous P449 scheduler entry')
    return text.replace(anchor,"    _place_submit_astra(gpu_id)\n\n\ndef _cpu_list_astra(raw):\n    cpus=set()\n    for atom in raw.strip().split(','):\n        lower,sep,upper=atom.partition('-')\n        lo=int(lower);hi=int(upper) if sep else lo\n        if lo<0 or hi<lo or hi>1048575:raise ValueError('Bad sysfs CPU description')\n        cpus.update(range(lo,hi+1))\n    return cpus\n\ndef _local_cpu_astra(bdf,old,base):\n    import re\n    if not re.fullmatch(r'[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\\.[0-7]',bdf):\n        raise ValueError('Invalid GPU bus id')\n    pci=base/'bus/pci/devices'/bdf.lower()\n    node=int((pci/'numa_node').read_text())\n    if node<0:return set(old)\n    allowed=_cpu_list_astra((pci/'local_cpulist').read_text())\n    local=_cpu_list_astra((base/'devices/system/node'/('node'+str(node))/'cpulist').read_text())\n    # Never broaden the Slurm task's current affinity.\n    return (set(old)&allowed&local) or set(old)\n\ndef _place_submit_astra(gpu_id):\n    import ctypes,os,threading\n    from pathlib import Path\n    old=set(os.sched_getaffinity(0))\n    api=ctypes.CDLL('libamdhip64.so')\n    query=api.hipDeviceGetPCIBusId\n    query.argtypes=[ctypes.POINTER(ctypes.c_char),ctypes.c_int,ctypes.c_int]\n    query.restype=ctypes.c_int\n    buf=ctypes.create_string_buffer(64)\n    if query(buf,len(buf),int(gpu_id)):return\n    bdf=buf.value.decode().lower()\n    try:mask=_local_cpu_astra(bdf,old,Path('/sys'))\n    except (OSError,ValueError):mask=old\n    assert mask and mask<=old\n    if mask!=old:os.sched_setaffinity(0,mask)\n    real=set(os.sched_getaffinity(0))\n    if real!=mask:raise RuntimeError('Unexpected driver affinity after placement')\n    _astra_submit_info=(bdf,os.getpid(),threading.get_native_id(),len(old),','.join(map(str,sorted(real))))\n    print('ASTRA_LOCAL_SUBMIT_V1',*_astra_submit_info,flush=True)\n\n\ndef run_scheduler_process(\n")
if _X449_scheduler in _astra_sys.modules:
    raise RuntimeError('Unexpected early scheduler import')
from xp_schedpatch import shape_cap as _xp_shape_cap
module_entry.transforms[_X449_scheduler]=lambda src:_xp_shape_cap(_x449_inject(src))

if __name__=='__main__':
    from sglang.cli.main import main
    raise SystemExit(main())
