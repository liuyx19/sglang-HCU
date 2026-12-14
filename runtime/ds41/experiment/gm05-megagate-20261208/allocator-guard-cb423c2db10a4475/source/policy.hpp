#pragma once
#include <cstdint>

// Facts only. No allocation, deallocation, stream or device operation.
namespace d41_native_guard {
using Mask = std::uint64_t;
enum : Mask {
  DEFINED = Mask{1} << 0,
  OWNER_DEVICE_VALID = Mask{1} << 1,
  CUDA_TENSOR = Mask{1} << 2,
  TENSOR_OWNER_MATCH = Mask{1} << 3,
  STRIDED = Mask{1} << 4,
  STORAGE_DATA_NON_NULL = Mask{1} << 5,
  STORAGE_CUDA = Mask{1} << 6,
  STORAGE_OWNER_MATCH = Mask{1} << 7,
  STORAGE_DELETER_NON_NULL = Mask{1} << 8,
  ALLOCATOR_NON_NULL = Mask{1} << 9,
  NATIVE_NAME = Mask{1} << 10,
  RAW_DELETER_NON_NULL = Mask{1} << 11,
  DELETER_EQUAL = Mask{1} << 12,
  ACCEPTED = Mask{1} << 13,
  READ_ERROR = Mask{1} << 31
};
constexpr Mask REQUIRED = (Mask{1} << 13) - 1;
constexpr Mask finish(Mask facts) noexcept {
  return ((facts & REQUIRED) == REQUIRED && !(facts & READ_ERROR))
      ? (facts | ACCEPTED) : (facts & ~ACCEPTED);
}
}  // namespace d41_native_guard
