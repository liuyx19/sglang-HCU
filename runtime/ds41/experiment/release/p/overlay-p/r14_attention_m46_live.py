"""Select the masked score arena only for the verified L20 130K tail."""

from contextvars import ContextVar
from functools import wraps

from r14_attention_m37_live import AUDIT_TAG, DEFAULT, NONCE, TRIAL_TAG


ACTIVE = ContextVar('scnet_m46_active', default=False)
def decorate(fn):return fn
def with_scope(fn):return fn
def with_score(fn):return fn
