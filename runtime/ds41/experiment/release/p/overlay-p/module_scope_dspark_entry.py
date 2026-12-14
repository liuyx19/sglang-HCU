"""Compose the DSpark scheduling change with the exact live parent overlays."""

import importlib
import os

import module_scope_dspark_cp as draft_scope


def compose(previous, transform):
    return (lambda source: transform(previous(source))) if previous else transform


def install():
    parent_name = os.environ['SCNET_DSPARK_SCOPE_PARENT_MODULE']
    if parent_name not in ('module_scope_cp_entry', 'module_scope_overlay', 'scnet_module_replay_entry'):
        raise RuntimeError('Expected the live Prefill overlay')
    importlib.import_module(parent_name)
    import module_entry

    for module, transform in ((draft_scope.MODEL, draft_scope.model_transform),
                              (draft_scope.DRAFT, draft_scope.draft_transform),
                              (draft_scope.WORKER, draft_scope.worker_transform),
                              (draft_scope.INJECTOR, draft_scope.injector_transform)):
        module_entry.transforms[module] = compose(module_entry.transforms.get(module), transform)


install()
from xp_prefill import install_track
install_track()


if __name__ == '__main__':
    from sglang.cli.main import main

    raise SystemExit(main())
