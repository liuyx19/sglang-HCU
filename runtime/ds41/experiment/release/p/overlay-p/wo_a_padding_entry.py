"""Prefill experiment entry point with a local row bucket for wo_a."""

import functools
import importlib.abc
from importlib.machinery import PathFinder
import sys


TARGET = "sglang.srt.layers.quantization.w8a8_int8"
R0_TAIL_ROWS = (3828, 3962)
FULL_ROWS = 4096


def install_row_bucket(module):
    original = module.grouped
    reported = set()

    @functools.wraps(original)
    def grouped(inputs, layer, groups, rank):
        rows = inputs.shape[0]
        if (rows not in R0_TAIL_ROWS or groups != 8 or rank != 1024
                or tuple(inputs.shape[1:]) != (8, 4096)):
            return original(inputs, layer, groups, rank)
        aligned = inputs.new_empty((FULL_ROWS, *inputs.shape[1:]))
        aligned[:rows].copy_(inputs)
        aligned[rows:].zero_()
        output = original(aligned, layer, groups, rank)[:rows]
        if rows not in reported:
            print(f"WO_A_ROW_BUCKET original={rows} kernel_rows={FULL_ROWS}", flush=True)
            reported.add(rows)
        return output

    module.grouped = grouped


class ProjectionModuleFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None:
            raise ImportError(f"Missing projection module {fullname}")
        load = spec.loader.exec_module

        def exec_module(module):
            load(module)
            install_row_bucket(module)

        spec.loader.exec_module = exec_module
        sys.meta_path.remove(self)
        return spec


sys.meta_path.insert(0, ProjectionModuleFinder())

if __name__ == "__main__":
    from sglang.cli.main import main

    raise SystemExit(main())
