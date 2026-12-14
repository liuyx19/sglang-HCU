"""Explicit pure-C++ extension build, no GPU kernel/compiler/device operation.

Run only after independent review. Importing this file does not import Torch.
The root agent supplies actual HIP includes and a new private build directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()

def verify_headers(torch_root, contract):
    result = {}
    for relative, want in contract['actual_headers'].items():
        p = torch_root / relative
        if not p.is_file() or sha(p) != want:
            raise RuntimeError(('Actual installed header differs', str(p)))
        result[relative] = dict(path=str(p), sha256=want)
    return result

def build(args):
    contract = json.loads((HERE / 'contract.json').read_bytes())
    for name, expected in contract['source_sha256'].items():
        if sha(HERE / name) != expected:
            raise RuntimeError(('Frozen helper source differs', name))
    import torch
    if not torch.version.hip:
        raise RuntimeError('This helper binds the actual HIP Torch installation only')
    root = Path(torch.__file__).resolve().parent
    headers = verify_headers(root, contract)
    hip_include = [Path(p).resolve() for p in args.hip_include]
    if not hip_include or not all(p.is_dir() for p in hip_include):
        raise RuntimeError('Pass actual existing --hip-include directory/directories')
    if not any((p / 'hip/hip_runtime_api.h').is_file() for p in hip_include):
        raise RuntimeError('Actual HIP include roots do not contain hip/hip_runtime_api.h')
    libraries = {}
    for name in ('libc10.so', 'libc10_hip.so', 'libtorch_hip.so'):
        lib = root / 'lib' / name
        if not lib.is_file():
            raise RuntimeError(('Required actual HIP Torch library absent', str(lib)))
        st = lib.stat()
        libraries[name] = dict(path=str(lib.resolve()), sha256=sha(lib),
                               size=st.st_size, mtime_ns=st.st_mtime_ns)
    out = Path(args.build_directory).resolve()
    out.mkdir(parents=True, exist_ok=False)
    module_name = '_d41_native_allocator_guard_' + contract['binding_sha256'][:16]
    manifest = dict(status='building', source_contract_sha256=sha(HERE / 'contract.json'),
        source_sha256=contract['source_sha256'], binding_sha256=contract['binding_sha256'],
        module_name=module_name, actual_headers=headers, actual_libraries=libraries,
        torch_version=torch.__version__, hip_version=torch.version.hip,
        cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI),
        python_version=platform.python_version(), executable=sys.executable,
        with_cuda=False, with_hip_device_compiler=False,
        hip_include=[str(p) for p in hip_include], GPU_operations=False)
    destination = out / 'build.json'
    destination.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    try:
        from torch.utils.cpp_extension import load
        module = load(name=module_name, sources=[str(HERE / 'native_guard.cpp')],
            extra_cflags=['-O2', '-std=c++17', '-DUSE_ROCM=1'],
            extra_include_paths=[str(HERE)] + [str(p) for p in hip_include],
            extra_ldflags=['-L' + str(root / 'lib'),
                '-Wl,-rpath,' + str(root / 'lib'), '-lc10_hip', '-ltorch_hip'],
            with_cuda=False, build_directory=str(out), verbose=True)
        library = Path(module.__file__).resolve()
        if int(module.ACCEPTED) != 1 << 13 or int(module.REQUIRED) != (1 << 13) - 1:
            raise RuntimeError('Loaded classification ABI mismatch')
        # No tensor is allocated or inspected by the builder.
        manifest.update(status='built-not-device-validated', library=str(library),
            library_sha256=sha(library), classifier='classify_storage(tensor, owner_device)->uint64',
            acceptance_mask=int(module.ACCEPTED), required_mask=int(module.REQUIRED))
    except BaseException as exc:
        manifest.update(status='failed', error=repr(exc))
        destination.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
        raise
    for name, expected in contract['source_sha256'].items():
        if sha(HERE / name) != expected:
            raise RuntimeError(('Helper source changed during build', name))
    if verify_headers(root, contract) != headers:
        raise RuntimeError('Actual headers changed during build')
    destination.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    return manifest

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-directory', required=True)
    parser.add_argument('--hip-include', action='append', required=True)
    print(json.dumps(build(parser.parse_args())))
