"""Use the proven packed HC weights only for scoped attention statistics."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache, wraps
import json
import os
from pathlib import Path

import r14_attention_m80_live as inherited


ROOT = Path(__file__).parent
NONCE = os.environ.get('SCNET_M90_NONCE', '')
DEFAULT = os.environ.get('SCNET_M90_DEFAULT') == '1'
TRIAL = f'scnet-m90-{NONCE}-'
AUDIT = f'r14-attention-{NONCE}-'
CONTEXT = ContextVar('scnet_m90_attention_stats', default=None)
CAPACITY = ContextVar('scnet_m90_indexer_capacity', default=None)
WEIGHTS = {}


@cache
def plan():
    return json.loads((ROOT / 'm90-plan.json').read_text())


def request(batch):
    ids = getattr(batch, 'rids', None)
    if not ids or len(ids) != 1:
        return '', False, False
    rid = ids[0]
    audit = bool(NONCE and rid.startswith(AUDIT) and '-m90-audit-' in rid)
    tagged = bool(NONCE and rid.startswith(TRIAL))
    enabled = audit or (rid.startswith(TRIAL + 'trial-') if tagged else DEFAULT)
    return rid, enabled, audit


def selection(layer, rows):
    if layer > 20:
        return None
    overrides = plan()['attention_mhc']
    return overrides.get(f'{layer}:{rows}', overrides.get(f'*:{rows}'))


@contextmanager
def scope(layer, batch, state):
    shape = state.residual.shape[0]
    schedule = selection(layer.layer_id, shape)
    rid, enabled, audit = request(batch)
    fits = (schedule is not None and state.stats is None and layer.attn_hc is not None
            and inherited.eligible(batch, state.residual))
    if fits and NONCE and rid.startswith(TRIAL):
        prefix, rank = inherited.identity(batch)
        witness_layer, witness_rows, first_chunk = plan()['witness']
        if (layer.layer_id == witness_layer and shape in witness_rows and rank == 0
                and (prefix == 0 if first_chunk else prefix > 0)):
            print('SCNET_M90_ROUTED', rid, int(enabled), flush=True)
    if not (enabled and fits):
        yield
        return
    active = CONTEXT.set((layer, state.residual, batch, schedule, audit))
    try:
        yield
    finally:
        CONTEXT.reset(active)


def packed_parts(parts, tf32):
    key = tuple(weight.data_ptr() for weight in parts)
    cached = WEIGHTS.get(key)
    if cached is None:
        lanes = 2 if tf32 else 4
        packed = tuple(weight.reshape(24, -1, lanes).transpose(0, 1).contiguous() for weight in parts)
        cached = parts, packed
        WEIGHTS[key] = cached
    return cached[1]


def wrap_statistics(parent):
    @wraps(parent)
    def compute(hc, residual):
        import torch
        from sglang.srt.environ import envs
        from r14_attention_m90_native import load, statistics

        active = CONTEXT.get()
        if active is None or hc is not active[0].attn_hc or residual is not active[1]:
            return parent(hc, residual)
        layer, _, batch, schedule, audit = active
        flat = residual.flatten(1)
        rows = flat.shape[0]
        tf32 = rows < max(4096, envs.SGLANG_DSV4_HC_BF16X3_MIN_ROWS.get())
        parts = hc.tf32_parts if tf32 else hc.bf16_parts
        if (parts is None or not flat.is_contiguous() or flat.shape[1] != 20480
                or hc.cfg.mult != 4 or getattr(hc.cfg, 'hidden', 5120) != 5120):
            return parent(hc, residual)
        old = parent(hc, residual) if audit else None
        cfg = hc.cfg
        new = statistics(load('packed-weights', 'm87-mhc-packed-weights'), flat,
                         packed_parts(parts, tf32), hc.scale, hc.base, cfg.sinkhorn_iters,
                         cfg.rms_eps, cfg.eps, tf32)
        if audit:
            comparison = all(a.view(torch.int32).equal(b.view(torch.int32))
                             for a, b in zip(old, new, strict=True))
            prefix, rank = inherited.identity(batch)
            print('SCNET_M90_STATS', prefix, layer.layer_id, rows, rank, int(comparison), flush=True)
        return new
    return compute


@contextmanager
def statistics_schedule(ops, layer, batch, residual, previous):
    active = CONTEXT.get()
    if active is not None and active[3] == 'serial':
        yield None
    else:
        with inherited.statistics(ops, layer, batch, residual, previous) as value:
            yield value


def capacity_context(parent):
    @wraps(parent)
    def launch(backend, layer, x, q_lora, pos, batch, *args, **kwargs):
        _, enabled, audit = request(batch)
        settings = plan()['capacity']
        if (not settings or not enabled or layer.layer_id != 20 or q_lora.shape[0] != 3828
                or not inherited.eligible(batch, q_lora)):
            return parent(backend, layer, x, q_lora, pos, batch, *args, **kwargs)
        prefix, rank = inherited.identity(batch)
        if prefix != 229376 or rank not in (1, 2):
            return parent(backend, layer, x, q_lora, pos, batch, *args, **kwargs)
        state = CAPACITY.set((batch, audit))
        try:
            return parent(backend, layer, x, q_lora, pos, batch, *args, **kwargs)
        finally:
            CAPACITY.reset(state)
    return launch


class CapacityPlans(dict):
    def get(self, key, default=None):
        known = super().get(key)
        active = CAPACITY.get()
        if active is None:
            return known if known is not None else default
        layer, width, rank, rows, available = key
        settings = plan()['capacity']
        applies = (layer == 20 and width == 260000 and rank in (1, 2) and rows == 3828
                   and settings['minimum'] <= available <= 832 and known is None)
        if active[1]:
            prefix, _ = inherited.identity(active[0])
            print('SCNET_M90_CAPACITY', prefix, rank, available, int(applies), flush=True)
        if applies:
            return {'bands': settings['bands'], 'splits': 2, 'threads': 1024, 'samples': 8192}
        return known if known is not None else default


def capacity_audit(parent):
    @wraps(parent)
    def selected(batch):
        scope = CAPACITY.get()
        return parent(batch) or (scope is not None and scope[1])
    return selected


def transform(source):
    marker = 'import r14_attention_m80_live as _m80\n'
    assert source.count(marker) == 1
    source = source.replace(marker, marker + 'import r14_attention_m90_live as _m90\n')
    marker = '            with _m80.statistics(mhc, self, forward_batch, residual, attn_precomputed) as m80_stats:\n'
    assert source.count(marker) == 1
    source = source.replace(marker, marker.replace('_m80.statistics', '_m90.statistics_schedule'))
    start = '        def run_attn_hc(state: mhc.HcState) -> mhc.HcState:\n'
    stop = '        def run_ffn_hc(state: mhc.HcState) -> mhc.HcState:\n'
    left, a, tail = source.partition(start)
    body, b, right = tail.partition(stop)
    assert a and b and 'return mhc.run_attn_post' in body
    wrapped = ('            with _m90.scope(self, forward_batch, state):\n' +
               ''.join('    ' + line if line.strip() else line for line in body.splitlines(keepends=True)))
    return left + a + wrapped + b + right
