#!/usr/bin/env python3
"""Check the offline payload. This command never starts workers or sends requests."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'runtime/ds41'
EXPERIMENT = RUNTIME / 'experiment'
CONTROLS = EXPERIMENT / 'release/controls'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def check(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise SystemExit(f'File missing or digest mismatch: {path}')


def experiment_path(container_path):
    path = Path(container_path.removeprefix('/experiment/'))
    if not container_path.startswith('/experiment/') or '..' in path.parts or path.is_absolute():
        raise SystemExit(f'Unexpected runtime path: {container_path}')
    return EXPERIMENT / path


def plugin_files(value):
    if isinstance(value, dict):
        if 'file' in value and 'sha256' in value and value['file'].endswith('.py'):
            name = value['file']
            if Path(name).name != name:
                raise SystemExit(f'Unexpected plugin name: {name}')
            yield CONTROLS / 'plugins' / name, value['sha256']
        for item in value.values():
            yield from plugin_files(item)
    elif isinstance(value, list):
        for item in value:
            yield from plugin_files(item)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--base-sif', type=Path)
    args = parser.parse_args()
    release = read(ROOT / 'release.json')
    if (ROOT / 'release.json').read_bytes() != (RUNTIME / 'release.json').read_bytes():
        raise SystemExit('The public and runtime release manifests differ')
    expected = read(RUNTIME / 'manifest.json')
    plan_file = CONTROLS / 'suite-plan.json'
    check(plan_file, release['packaged_plan_sha256'])
    plan = read(plan_file)
    if plan['candidate'] != 'FULL-MEGAMOE' or not plan['fused_expert']['fused_input'] or plan['fused_expert']['arm'] != 'B':
        raise SystemExit('The release does not select the full fused path')
    for relative, value in expected['files'].items():
        check(RUNTIME / relative, value)
    for target, value in set(plugin_files(plan)):
        check(target, value)
    check(experiment_path(plan['fused_expert']['file']), release['full_megamoe_sha256'])
    check(experiment_path(plan['flashmla_r20']['library']), release['flashmla_sha256'])
    dg = plan['three']
    for key, directory in (('score.so', 'dir'), (dg['mhc'], 'mhc_dir')):
        check(experiment_path(dg[directory]) / key, dg['hash'][key])
    for role, weights in (('p', 'prefill_static_load.pt'), ('d', 'decode_static_load.pt')):
        if not (EXPERIMENT / f'release/{role}' / weights).is_file():
            raise SystemExit(f'Missing local expert placement: {weights}')
    if args.base_sif:
        check(args.base_sif, release['parent_sif']['sha256'])
    print(f"{release['version']}: {len(expected['files'])} runtime files match; full-fusion, FlashMLA, and DeepGEMM dependencies verified")


if __name__ == '__main__':
    main()

