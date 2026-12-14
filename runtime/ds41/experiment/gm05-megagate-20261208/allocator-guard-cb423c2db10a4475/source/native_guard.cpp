#include <torch/extension.h>
#include <ATen/core/Tensor.h>
#include <c10/core/Allocator.h>
#include <c10/hip/HIPCachingAllocator.h>
#include <exception>
#include <limits>
#include <string>
#include "policy.hpp"

namespace {
using namespace d41_native_guard;

// Read-only storage provenance, not a pointer-attribute or readiness query.
// The caller supplies the independently verified owner logical device index.
Mask classify_storage(const at::Tensor& tensor, std::int64_t owner_device) {
  Mask facts = 0;
  try {
    if (!tensor.defined()) return finish(facts);
    facts |= DEFINED;
    if (owner_device < 0 ||
        owner_device > std::numeric_limits<c10::DeviceIndex>::max())
      return finish(facts);
    facts |= OWNER_DEVICE_VALID;
    const auto tensor_device = tensor.device();
    if (!tensor_device.is_cuda()) return finish(facts);
    facts |= CUDA_TENSOR;
    if (tensor_device.index() != owner_device) return finish(facts);
    facts |= TENSOR_OWNER_MATCH;
    if (tensor.layout() != c10::kStrided) return finish(facts);
    facts |= STRIDED;

    // Retaining a Storage reference is CPU refcounting, not a new allocation.
    const c10::Storage storage = tensor.storage();
    const c10::DataPtr& data = storage.data_ptr();
    if (data.get() == nullptr) return finish(facts);
    facts |= STORAGE_DATA_NON_NULL;
    const auto storage_device = data.device();
    if (!storage_device.is_cuda()) return finish(facts);
    facts |= STORAGE_CUDA;
    if (storage_device.index() != owner_device) return finish(facts);
    facts |= STORAGE_OWNER_MATCH;
    const auto storage_deleter = data.get_deleter();
    if (storage_deleter == nullptr) return finish(facts);
    facts |= STORAGE_DELETER_NON_NULL;

    // Actual DTK hipified header preserves this c10::cuda namespace.
    auto* allocator = c10::cuda::CUDACachingAllocator::get();
    if (allocator == nullptr) return finish(facts);
    facts |= ALLOCATOR_NON_NULL;
    if (allocator->name() != std::string("native")) return finish(facts);
    facts |= NATIVE_NAME;
    const auto allocator_deleter = allocator->raw_deleter();
    if (allocator_deleter == nullptr) return finish(facts);
    facts |= RAW_DELETER_NON_NULL;
    if (storage_deleter != allocator_deleter) return finish(facts);
    facts |= DELETER_EQUAL;
    return finish(facts);
  } catch (const c10::Error&) {
    return finish(facts | READ_ERROR);
  } catch (const std::exception&) {
    return finish(facts | READ_ERROR);
  }
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("classify_storage", &classify_storage,
        "Conservative native Torch storage classification; no GPU operations");
  m.attr("ACCEPTED") = pybind11::int_(static_cast<std::uint64_t>(d41_native_guard::ACCEPTED));
  m.attr("REQUIRED") = pybind11::int_(static_cast<std::uint64_t>(d41_native_guard::REQUIRED));
  m.attr("READ_ERROR") = pybind11::int_(static_cast<std::uint64_t>(d41_native_guard::READ_ERROR));
}
