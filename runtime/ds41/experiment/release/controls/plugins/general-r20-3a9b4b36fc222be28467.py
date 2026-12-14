"""Hot integration of the accepted R20 prefill ABI, preserving D+P3 MoE."""
from contextlib import contextmanager
from pathlib import Path
import ctypes
import hashlib
import json
import math
import os

CANDIDATE = 'FLASHMLA-R20'
INSTALLED = False
ORIGINAL = None
HOOK = None
LIBRARIES = {}
COUNTS = {}


def library(spec, device):
    key = spec['library'], spec['library_sha256']
    if key not in LIBRARIES:
        assert spec.get('allow_library_load', False), 'R20 library was not primed in this worker'
        path = Path(key[0])
        with path.open('rb') as source:
            before = os.fstat(source.fileno())
            assert hashlib.sha256(source.read()).hexdigest() == key[1]
        identity = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        assert identity(path.stat()) == identity(before)
        handle = ctypes.CDLL(str(path))
        call = handle.scnet_sparse_prefill
        call.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_size_t]
        call.restype = ctypes.c_int
        assert identity(path.stat()) == identity(before), 'Library changed during load'
        inode = str(before.st_ino)
        mapped_device = f'{os.major(before.st_dev):02x}:{os.minor(before.st_dev):02x}'
        maps = [s for s in Path('/proc/self/maps').read_text().splitlines()
                if len(s.split()) >= 5 and s.split()[3] == mapped_device and s.split()[4] == inode]
        entry = ctypes.cast(call, ctypes.c_void_p).value
        assert maps and any(int(s.split()[0].split('-')[0], 16) <= entry
                            < int(s.split()[0].split('-')[1], 16) and 'x' in s.split()[1]
                            for s in maps), 'R20 entry is not in the verified device/inode mapping'
        LIBRARIES[key] = handle, call, maps
        if spec.get('library_ack'):
            import torch
            from sglang.srt.runtime_context import get_parallel
            rank = int(get_parallel().attn_cp_rank)
            folder = Path(spec['library_ack']);folder.mkdir(parents=True, exist_ok=True)
            (folder / ('rank' + str(rank) + '.json')).write_text(json.dumps(dict(
                rank=rank, pid=os.getpid(), start_ticks=Path('/proc/self/stat').read_text().split()[21],
                library=str(path), library_sha256=key[1], maps=maps,
                entry_address=entry, mapped_inode=inode, mapped_device=mapped_device,
                source_revision=spec['source_revision'], device=str(device),
                current_device=torch.cuda.current_device())))
    return LIBRARIES[key]


def eligibility(values):
    import torch
    required = {'q', 'kv', 'indices', 'd_v', 'sm_scale'}
    allowed = required | {'attn_sink', 'topk_length'}
    if not required <= values.keys() or not values.keys() <= allowed:
        return 'unsupported_arguments'
    q, kv, ids = values['q'], values['kv'], values['indices']
    if not all(isinstance(v, torch.Tensor) for v in [q, kv, ids]):
        return 'non_tensor'
    if (q.ndim != 3 or tuple(q.shape[1:]) != (64, 512) or q.shape[0] < 1
            or kv.ndim != 3 or tuple(kv.shape[1:]) != (1, 512) or kv.shape[0] < 1
            or ids.ndim != 3 or tuple(ids.shape[:2]) != (q.shape[0], 1)
            or ids.shape[-1] not in (128, 640) or values['d_v'] != 512):
        return 'unsupported_shape'
    if q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16 or ids.dtype != torch.int32:
        return 'unsupported_dtype'
    for name, dtype, shape in [('attn_sink', torch.float32, (64,)),
                               ('topk_length', torch.int32, (q.shape[0],))]:
        value = values.get(name)
        if value is not None and (not isinstance(value, torch.Tensor)
                                 or value.dtype != dtype or tuple(value.shape) != shape):
            return 'unsupported_' + name
    if not q.is_cuda or not all(v.is_contiguous() and v.device == q.device
                               for v in values.values() if isinstance(v, torch.Tensor)):
        return 'unsupported_layout_or_device'
    scale = values['sm_scale']
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        return 'unsupported_scale'
    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            return 'graph_capture'
    return None


def invoke(spec, values):
    import torch
    q, kv, ids = values['q'], values['kv'], values['indices']
    out = (torch.empty_like(q), torch.empty(q.shape[:2], device=q.device, dtype=torch.float32),
           torch.empty(q.shape[:2], device=q.device, dtype=torch.float32))
    tensors = [q, kv, ids, values.get('attn_sink'), values.get('topk_length'), *out]
    pointers = [v.data_ptr() if v is not None else None for v in tensors]
    with torch.cuda.device(q.device):
        handle, call, maps = library(spec, q.device)
        status = call(*pointers, q.shape[0], kv.shape[0], ids.shape[-1], values['sm_scale'],
                      torch.cuda.current_stream(q.device).cuda_stream)
    if status:
        raise RuntimeError('R20 HIP launch status ' + str(status))
    return out


def record(spec, metadata, **result):
    if not spec.get('witness'):
        return
    from sglang.srt.runtime_context import get_parallel
    rank = int(get_parallel().attn_cp_rank)
    key = spec['witness'], rank
    ordinal = COUNTS.get(key, 0)
    COUNTS[key] = ordinal + 1
    folder = Path(spec['witness'])
    folder.mkdir(parents=True, exist_ok=True)
    item = dict(metadata, rank=rank, ordinal=ordinal, pid=os.getpid(),
                process_start_ticks=Path('/proc/self/stat').read_text().split()[21],
                mode=spec['mode'], library_sha256=spec['library_sha256'], **result)
    path = folder / ('rank' + str(rank) + '-call' + str(ordinal).zfill(4) + '.json')
    assert not path.exists(), 'Witness must use a fresh request label'
    path.write_text(json.dumps(item))


def core(native, spec, metadata, values):
    import torch
    reason = eligibility(values)
    if spec.get('witness'):
        metadata = dict(metadata, shapes={k: list(v.shape) for k, v in values.items()
                                         if isinstance(v, torch.Tensor)},
                        have_length=values.get('topk_length') is not None)
    if spec['mode'] == 'inventory':
        record(spec, metadata, eligible=reason is None, fallback=reason, exact=None, returned='wheel')
        return native(**values)
    if reason:
        record(spec, metadata, eligible=False, fallback=reason, exact=None, returned='wheel')
        return native(**values)
    if spec['mode'] == 'shadow':
        reference = native(**values)
        try:
            trial = invoke(spec, values)
            exact = [a.shape == b.shape and a.dtype == b.dtype
                     and bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))
                     for a, b in zip(reference, trial, strict=True)]
            record(spec, metadata, eligible=True, exact=exact, error=None, returned='wheel')
        except Exception as exc:
            record(spec, metadata, eligible=True, exact=None, fatal=True, error=repr(exc), returned=None)
            # Do not retry wheel after a candidate launch/GPU exception. The
            # owning driver restores the plan and performs controlled recovery.
            raise
        return reference
    assert spec['mode'] == 'r20'
    result = invoke(spec, values)
    import stack_evidence as evidence
    if evidence.folder:evidence.hit('r20',len(values['q']),values['indices'].shape[-1],values.get('topk_length') is not None)
    record(spec, metadata, eligible=True, exact=None, error=None, returned='r20')
    return result


def setup():
    global INSTALLED, ORIGINAL, HOOK
    if INSTALLED:
        return
    import r14_attention_m16_live as m16
    import subchain_runtime as runtime
    original = m16.sparse_attention

    def attention(native, backend, cache, metadata, batch, layer, ratio, **inputs):
        spec = runtime.spec().get('flashmla_r20') if runtime.CONTROL[0] == 3 else None
        if spec is None or spec['mode'] in ('install', 'teardown'):
            return original(native, backend, cache, metadata, batch, layer, ratio, **inputs)
        info = None
        if spec.get('witness'):
            info = dict(context=int(batch.seq_lens_cpu[0]), layer=int(layer), ratio=int(ratio),
                        encoder_swa_replay=bool(getattr(batch, 'encoder_swa_replay', False)))
        return original(lambda **values: core(native, spec, info, values),
                        backend, cache, metadata, batch, layer, ratio, **inputs)

    m16.sparse_attention = attention
    ORIGINAL, HOOK = original, attention
    INSTALLED = True


def teardown():
    global INSTALLED
    import r14_attention_m16_live as m16
    if INSTALLED:
        assert m16.sparse_attention is HOOK, 'Attention hook owner changed'
        m16.sparse_attention = ORIGINAL
        INSTALLED = False


def installation_ack(spec):
    if not spec.get('install_ack'):
        return
    import r14_attention_m16_live as m16
    from sglang.srt.runtime_context import get_parallel
    rank = int(get_parallel().attn_cp_rank)
    folder = Path(spec['install_ack']);folder.mkdir(parents=True, exist_ok=True)
    path = folder / ('rank' + str(rank) + '.json')
    if not path.exists():
        current = m16.sparse_attention
        if ORIGINAL is None:
            matches = (not INSTALLED and current.__module__ == m16.__name__
                       and current.__name__ == 'sparse_attention'
                       and Path(current.__code__.co_filename).resolve() == Path(m16.__file__).resolve())
        else:
            matches = current is (HOOK if INSTALLED else ORIGINAL)
        path.write_text(json.dumps(dict(rank=rank, pid=os.getpid(),
            start_ticks=Path('/proc/self/stat').read_text().split()[21],
            mode=spec['mode'], installed=INSTALLED,
            hook_matches=matches, never_installed=ORIGINAL is None,
            plugin_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))


@contextmanager
def install(module, moe, x, batch, plan):
    import subchain_runtime as runtime
    parent_plan = plan['flashmla_r20']['parent_plan']
    assert parent_plan['candidate'] == 'MOE-P14-PRODUCTION' and parent_plan['selected'] == 'P3'
    spec = plan['flashmla_r20']
    if spec['mode'] == 'teardown':
        teardown()
    else:
        setup()
    installation_ack(spec)
    parent = runtime.plugin(parent_plan['candidate'], parent_plan)
    with parent.install(module, moe, x, batch, parent_plan):
        yield

# ttft-a232ce99b6
