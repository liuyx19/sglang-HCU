"""Select the masked score arena only for the verified L20 130K tail."""

from contextvars import ContextVar
from functools import wraps

from r14_attention_m37_live import AUDIT_TAG, DEFAULT, NONCE, TRIAL_TAG


ACTIVE = ContextVar('scnet_m46_active', default=False)
WIDTH = 130000
ROWS = 3962


def decorate(function):
    @wraps(function)
    def forward(backend, layer, x, q_lora, pos, batch, *args, **kwargs):
        requested = False
        if layer.layer_id == 20 and layer.compress_ratio == 1 and q_lora.shape[0] == ROWS:
            rid = batch.rids[0] if batch.rids and len(batch.rids) == 1 else ''
            audit = bool(NONCE and rid.startswith(AUDIT_TAG) and '-m44-audit-' in rid)
            tagged = bool(NONCE and rid.startswith(TRIAL_TAG))
            requested = audit or (rid.startswith(TRIAL_TAG + 'trial-') if tagged else DEFAULT)
        mark = ACTIVE.set(requested)
        try:
            return function(backend, layer, x, q_lora, pos, batch, *args, **kwargs)
        finally:
            ACTIVE.reset(mark)
    return forward


def active(q, width, q_lens, blocks):
    import torch

    return (ACTIVE.get() and width == WIDTH and blocks is None and list(q_lens) == [ROWS]
            and q.shape == (ROWS, 32, 128) and q.dtype == torch.bfloat16 and q.is_cuda
            and not torch.cuda.is_current_stream_capturing())


def with_scope(parent):
    def create(q, width, step, lengths, blocks):
        if not active(q, width, lengths, blocks):
            return parent(q, width, step, lengths, blocks)
        import torch

        return torch.empty((min(step, ROWS), width), device=q.device, dtype=torch.float32)
    return create


def with_score(parent):
    def compute(native, scratch, q, kv, weights, start, stop, width, **options):
        result = parent(native, scratch, q, kv, weights, start, stop, width, **options)
        if scratch is None or width != WIDTH or not ACTIVE.get():
            return result
        import torch
        from r14_attention_live_entry import SCORE_AUDIT
        from r14_attention_score_m4_live import SAMPLE

        if SCORE_AUDIT.get() and SAMPLE.get() is None:
            rows = torch.arange(max(0, q[0].shape[0] - 16), q[0].shape[0],
                                device=result.device, dtype=torch.int64)
            lo, hi = start.index_select(0, rows), stop.index_select(0, rows)
            baseline = native((q[0].index_select(0, rows), None), kv, weights.index_select(0, rows),
                              lo, hi, width, **options)
            actual = result.index_select(0, rows)
            valid = torch.arange(width, device=result.device)[None, :] < (hi - lo)[:, None]
            exact = torch.equal(actual.view(torch.int32)[valid], baseline.view(torch.int32)[valid])
            SAMPLE.set((result.data_ptr(), rows, baseline, exact))
        return result
    return compute
