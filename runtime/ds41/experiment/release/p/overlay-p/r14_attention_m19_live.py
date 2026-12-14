"""Use measured score-band geometry and exact TopK sampling per serving scope."""

from contextvars import ContextVar
import ctypes as ct
from functools import lru_cache,wraps
import json
from pathlib import Path


BASE = Path(__file__).parent
ACTIVE = ContextVar('r14_m19_active',default=False)
PLAN = ContextVar('r14_m19_plan',default=None)


@lru_cache(maxsize=1)
def plans():
    return {tuple(row['scope']):row for row in json.loads((BASE/'m19-plans.json').read_text())}


@lru_cache(maxsize=4)
def launcher(threads,samples):
    library = ct.CDLL(str(BASE/f'm19_topk_{threads}_{samples}.so'))
    kernel = library.m8_launch
    kernel.argtypes = [ct.c_void_p]*5 + [ct.c_int]*2 + [ct.c_size_t]
    kernel.restype = ct.c_int
    return kernel


def with_layer(function,path):
    @wraps(function)
    def apply(backend,layer,x,q_lora,pos,forward_batch,*args,**kwargs):
        active = getattr(forward_batch,'_r14_m19_enabled',None)
        if active is None:
            active = path is not None and 'm19' in Path(path).read_text().strip().split('+')
            forward_batch._r14_m19_enabled = active
        if not active:
            return function(backend,layer,x,q_lora,pos,forward_batch,*args,**kwargs)
        toggle = ACTIVE.set(True)
        plan = PLAN.set(None)
        try:
            return function(backend,layer,x,q_lora,pos,forward_batch,*args,**kwargs)
        finally:
            PLAN.reset(plan)
            ACTIVE.reset(toggle)
    return apply


def spans(q,width,offset,step,counts,blocks):
    from general_index_geometry import band_sizes
    if blocks is not None or not ACTIVE.get() or not offset or sum(counts)!=offset:
        return ((start,min(start+step,offset)) for start in range(0,offset,step))
    sizes=band_sizes(offset,step);start=0;ranges=[]
    for n in sizes:ranges.append((start,start+n));start+=n
    return ranges


def transform(source):
    head,marker,tail = source.partition('    def _low_ratio_index_topk_chunked(\n')
    body,boundary,rest = tail.partition('\n    def ')
    anchor = ('        for start in range(0, offset, step):\n'
              '            end = min(start + step, offset)\n')
    if not marker or not boundary or body.count(anchor)!=1:
        raise RuntimeError('Could not locate the measured score-band boundary')
    substitute = '''        from r14_attention_m19_live import spans as _r14_spans

        for start, end in _r14_spans(q, width, offset, step, q_lens_cpu, candidate_blocks):
'''
    return head+marker+body.replace(anchor,substitute,1)+boundary+rest
