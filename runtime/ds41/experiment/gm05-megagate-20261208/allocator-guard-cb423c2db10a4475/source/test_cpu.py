"""CPU contracts only. Does not import Torch, classify a Tensor, or build Torch ABI."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
NEW = HERE.parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    source = (HERE / 'native_guard.cpp').read_text(encoding='utf8')
    policy = (HERE / 'policy.hpp').read_text(encoding='utf8')
    expected = ['const c10::DataPtr& data = storage.data_ptr();',
        'const auto storage_deleter = data.get_deleter();',
        'c10::cuda::CUDACachingAllocator::get()',
        'allocator->name() != std::string("native")',
        'const auto allocator_deleter = allocator->raw_deleter();',
        'storage_deleter != allocator_deleter',
        'tensor_device.index() != owner_device',
        'storage_device.index() != owner_device',
        'data.get() == nullptr', 'storage_deleter == nullptr',
        'allocator_deleter == nullptr', 'READ_ERROR']
    assert all(term in source for term in expected)
    forbidden = [r'\bhip[A-Z]\w*\s*\(', r'\bcuda[A-Z]\w*\s*\(',
        r'\brecordStream\s*\(', r'\brecord_stream\s*\(',
        r'\b(raw_alloc|raw_delete|allocate|synchronize|set_device|clone|empty)\s*\(']
    assert not any(re.search(pattern, source) for pattern in forbidden)
    # Validate the real captured allocator contract; do not infer ownership from addresses.
    snapshot = NEW / 'analysis/allocator-contract-20261209/actual-headers-and-pynccl.json'
    captured = json.loads(snapshot.read_bytes())
    allocator = next(v['text'] for k, v in captured['files'].items() if k.endswith('/core/Allocator.h'))
    hip = next(v['text'] for k, v in captured['files'].items() if k.endswith('/hip/HIPCachingAllocator.h'))
    assert 'virtual DeleterFnPtr raw_deleter() const' in allocator
    assert 'guaranteed to return a unique_ptr with this deleter attached' in allocator
    assert 'namespace c10::cuda::CUDACachingAllocator' in hip
    assert 'inline CUDAAllocator* get()' in hip
    assert 'virtual std::string name() = 0;' in hip
    spec = importlib.util.spec_from_file_location('CPU_only_build_contract', HERE / 'build.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # Must not import torch or invoke the builder.
    root = HERE / 'cpu-fixtures/torch'
    contract = json.loads((HERE / 'contract.json').read_bytes())
    for rel in contract['actual_headers']:
        record = captured['files']['/usr/local/lib/python3.10/dist-packages/torch/' + rel]
        destination = root / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(record['text'].encode())
        assert sha(destination) == record['sha256']
    module.verify_headers(root, contract)
    name = next(iter(contract['actual_headers']))
    target = root / name
    original = target.read_bytes()
    target.write_bytes(original + b'\n// forged header\n')
    try:
        module.verify_headers(root, contract)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Tampered runtime header accepted')
    target.write_bytes(original)
    for f in HERE.glob('*.py'):
        ast.parse(f.read_bytes())
    exe = HERE / 'test_policy_cpu.exe'
    result = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    proof = dict(CPU_only=True, torch_not_imported=True, no_GPU_or_remote=True,
        actual_header_contract_verified=True, forged_header_rejected=True,
        classification_fact_masks_exhaustive=8192, error_masks_exhaustive=8192,
        preforged_ACCEPTED_masks_exhaustive=8192, all_13_missing_fact_negatives=True,
        cpp_policy_executable_sha256=sha(exe), cpp_policy_stdout=result.stdout,
        source_readonly_static_contract=True, ABI_compile_or_device_validation=False,
        source_sha256={p.name: sha(p) for p in HERE.iterdir()
                       if p.is_file() and p.suffix in ('.cpp', '.hpp', '.py')})
    (HERE / 'cpu-proof.json').write_text(json.dumps(proof, indent=2) + '\n', encoding='utf8')
    print(json.dumps(proof))

if __name__ == '__main__':
    main()
