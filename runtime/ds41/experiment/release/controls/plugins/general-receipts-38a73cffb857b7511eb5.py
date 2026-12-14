"""v15 adapter: omit pure CPU receipt append; preserve complete ownership protocol."""
CANDIDATE='FULL-MEGAMOE'
_BASE=None
BASE_DESCRIPTOR={'file': 'general-expert-74fda8ab2b16d14c83f3.py', 'sha256': '74fda8ab2b16d14c83f3ed879842ea57316bdcdffc6ac496a5ed7d60668800f8'}
ORIGINAL_METHOD="def note_owned(self, state, retained):\n    import torch\n    self.check()\n    a = state['arg']\n    if a.error != self.errors.data_ptr() + 4 * (a.epoch % self.errors.numel()):\n        self.unknown('ordinary GM05 error slot differs')\n    self.lifetime.finish()\n    self.receipts.append(dict(sample=_D41_ACTIVE_SPEC['sample'], layer=self.flight.get('layer') if self.flight else None, context=self.flight.get('context') if self.flight else None, epoch=int(a.epoch), error_pointer=int(a.error), direct=self.flight is not None, entry='launch_moe_direct41_epoch' if self.flight is not None else 'launch_moe_raw', stream=self.stream))\n    self.flight = None\n    self.lifetime.report_point('owned-moe-return-before-next-attention')\n"
PATCHED_METHOD="def note_owned(self, state, retained):\n    import torch\n    self.check()\n    a = state['arg']\n    if a.error != self.errors.data_ptr() + 4 * (a.epoch % self.errors.numel()):\n        self.unknown('ordinary GM05 error slot differs')\n    self.lifetime.finish()\n    self.flight = None\n    self.lifetime.report_point('owned-moe-return-before-next-attention')\n"

def _base():
    global _BASE
    if _BASE is None:
        import subchain_runtime as runtime
        base=runtime.plugin('FULL-MEGAMOE',{'plugins':{'FULL-MEGAMOE':BASE_DESCRIPTOR}})
        cls=base._Direct41Controller
        before={};exec(compile(ORIGINAL_METHOD,__file__,'exec'),vars(base),before)
        expected=before['note_owned'].__code__;actual=cls.note_owned.__code__
        assert (actual.co_code,actual.co_consts,actual.co_names,actual.co_varnames)==(expected.co_code,expected.co_consts,expected.co_names,expected.co_varnames)
        after={};exec(compile(PATCHED_METHOD,__file__,'exec'),vars(base),after)
        base._NO_RECEIPTS_ORIGINAL_NOTE_OWNED=cls.note_owned
        cls.note_owned=after['note_owned']
        base._CONSUMPTION_RECEIPT_RECORDING_DISABLED=True
        _BASE=base
    return _BASE

def install(*args,**kwargs):
    return _base().install(*args,**kwargs)

def __getattr__(name):
    return getattr(_base(),name)
