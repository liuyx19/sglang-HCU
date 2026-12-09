"""Load the active SGLang overlay and append the qualified CP compressor change."""

import importlib
import os

import module_scope_cp_transform


ATTENTION = 'sglang.srt.layers.attention.deepseek_v4_backend'


def install():
    parent = os.environ['SCNET_SCOPE_PARENT_MODULE']
    if parent not in ('scnet_module_replay_entry', 'module_scope_overlay', 'module_scope_dspark_entry', 'module_scope_c1_entry'):
        raise RuntimeError('Expected the live module overlay')
    importlib.import_module(parent)
    import module_entry

    parent_transform = module_entry.transforms[ATTENTION]

    def transform(source):
        return module_scope_cp_transform.transform(parent_transform(source))

    module_entry.transforms[ATTENTION] = transform


# The serving scheduler starts in a fresh multiprocessing interpreter.
install()


if __name__ == '__main__':
    from sglang.cli.main import main

    raise SystemExit(main())
