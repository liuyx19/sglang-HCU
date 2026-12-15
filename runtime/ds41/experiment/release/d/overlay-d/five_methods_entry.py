"""Attach the five module candidates after the retained serving overlays."""

import importlib
import os


if os.environ.get('SCNET_FIVE_PARENT'):
    importlib.import_module(os.environ['SCNET_FIVE_PARENT'])
    import module_entry
    from terminal_candidate import transform

    previous = module_entry.transforms[module_entry.MODEL]
    module_entry.transforms[module_entry.MODEL] = lambda source: transform(previous(source))

from tokenizer_candidate import install

install()
from xp_chat import install_chat
install_chat()
import xf_history
xf_history.install()

if __name__ == '__main__':
    from sglang.cli.main import main

    raise SystemExit(main())
