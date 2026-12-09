#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

extern "C" std::size_t m150_handle_size() {
  return sizeof(hipIpcMemHandle_t);
}

extern "C" int m150_export(void* data, char* serialized, std::size_t* offset) {
  hipDeviceptr_t base = nullptr;
  std::size_t allocation_bytes = 0;
  auto status = hipMemGetAddressRange(&base, &allocation_bytes, data);
  if (status != hipSuccess) return status;
  const auto displacement =
      reinterpret_cast<std::uintptr_t>(data) - reinterpret_cast<std::uintptr_t>(base);
  if (displacement >= allocation_bytes) return hipErrorInvalidValue;
  hipIpcMemHandle_t handle{};
  status = hipIpcGetMemHandle(&handle, base);
  if (status != hipSuccess) return status;
  std::memcpy(serialized, &handle, sizeof(handle));
  *offset = displacement;
  return hipSuccess;
}

extern "C" int m150_import(const char* serialized, void** mapped) {
  hipIpcMemHandle_t handle{};
  std::memcpy(&handle, serialized, sizeof(handle));
  return hipIpcOpenMemHandle(mapped, handle, hipIpcMemLazyEnablePeerAccess);
}

extern "C" int m150_close(void* mapped) {
  return hipIpcCloseMemHandle(mapped);
}
