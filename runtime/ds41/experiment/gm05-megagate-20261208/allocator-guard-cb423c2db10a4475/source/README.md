# Native Torch allocator provenance guard

CPU-only draft; actual DTK Torch ABI compilation and device diagnosis remain pending. No production or MoE files are changed. This module only classifies existing Tensor storage and never records a stream, allocates GPU memory, changes a device/context, synchronizes, or dereferences a device payload.

`classify_storage(tensor, owner_device: int) -> uint64` returns facts plus `ACCEPTED=8192` only when all 13 facts hold. They require a defined, strided CUDA Tensor on the supplied nonnegative logical owner device; non-null CUDA Storage DataPtr on that same device; non-null Storage deleter; non-null current caching allocator; allocator name exactly `native`; non-null allocator `raw_deleter()`; and exact function-pointer equality of the two deleters. Read exceptions produce `READ_ERROR` with no acceptance. Views use the underlying Storage, not a potentially offset Tensor pointer. Null/empty Storage, custom/wrapped deleters and unsupported layouts fail closed. Opaque is not a statement that memory is invalid or unused.

The actual captured `c10/core/Allocator.h` says non-null `raw_deleter()` guarantees `allocate()` returns that same deleter. The actual hipified `c10/hip/HIPCachingAllocator.h` preserves namespace `c10::cuda::CUDACachingAllocator`, returns `CUDAAllocator*` from `get()`, and provides virtual `name()`. No virtual layout/offset or symbol address is fabricated. This binds to the actual C++ interface and deliberately does not infer ownership from pointer ranges, `torch.empty` history, symmetric-memory configuration, or Python Tensor type alone. The captured symmetric-memory flags are metadata only.

Build **after independent review**, inside the actual DTK Torch installation:

```sh
python build.py --build-directory /your/new/private/build-directory \
  --hip-include /actual/dtk/include
```

Pass actual HIP include roots rather than assuming the example directory. The build is a regular C++ translation unit, `torch.utils.cpp_extension.load(with_cuda=False)` with explicit `libc10_hip` and `libtorch_hip` linkage; it invokes no HIP device compiler or GPU kernels. Torch supplies its C++ ABI setting. Three installed header SHA values must equal the captured actual headers, required libraries must exist, and a new build directory is required. `build.json` records exact Torch/HIP/Python/ABI, source/header/library SHA, import module name, actual extension ELF SHA and acceptance mask. `built-not-device-validated` is not a device admission. The runtime loader must bind exact module name, path, ELF SHA, binding SHA and source SHA before import; placeholders must never be admitted.

Service use, only after a bounded actual-device Doctor and independent review, is `bool(helper.classify_storage(tensor, actual_owner_device) & helper.ACCEPTED)`. The service retains its independent owner stream/device/readiness checks. If accepted it still calls Python `tensor.record_stream(actual_owner_stream)`; this helper implements no stream recording. Nonaccepted storage continues the separately reviewed event/reference path and cannot be released merely because classification returned false.

CPU proof uses a separately compiled ordinary C++ policy executable to exhaust all 8192 fact masks, all error masks and forged ACCEPTED cases, plus each missing predicate. It also verifies actual captured API text, hash-mismatch refusal and no forbidden operations in the helper. `test_cpu.py` does not import Torch. These tests do not compile the actual extension ABI or prove native/opaque classification on a GPU. Root owns actual compilation, a bounded device Doctor (native Tensor/view, supplied wrong device, CPU and genuinely opaque existing storage), and independent acceptance.
