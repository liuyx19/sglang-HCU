"""Frozen native-function clones for opt-in module candidates."""
from contextlib import contextmanager

class Proxy:
    def __init__(self):
        import seven_native
        self.base=seven_native
    def __getattr__(self,name):return getattr(self.base,name)

def shadow(patch,proxy):
    import megamoe.w4a8 as native
    code=patch(native.__seven_source)
    scope=dict(vars(native))
    exec(compile(code,patch.__code__.co_filename,'exec'),scope)
    scope['_seven']=proxy
    return scope['w4a8_mega_moe']

@contextmanager
def install_native(function):
    import megamoe.w4a8 as native
    original=native.w4a8_mega_moe
    native.w4a8_mega_moe=function
    try:yield
    finally:native.w4a8_mega_moe=original
