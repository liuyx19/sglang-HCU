// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

constexpr int kWidth = 4096;
constexpr int kHead = 512;
constexpr int kRotary = 64;
constexpr int kValuesPerVector = 8;

union InputVector {
  uint4 packed;
  uint16_t values[kValuesPerVector];
};

__device__ __forceinline__ float expand(uint16_t bits) {
  return __uint_as_float(uint32_t(bits) << 16);
}

__device__ __forceinline__ float round_to_bf16(float value) {
  uint32_t bits = __float_as_uint(value);
  const uint32_t tie = (bits >> 16) & 1u;
  return __uint_as_float((bits + 0x7fff + tie) & 0xffff0000);
}

template <int Threads>
__global__ void fused_inverse_rope_quantize(
    const uint16_t* input, int8_t* output, float* scales,
    const int64_t* positions, const float* table, int pitch, int active_tokens) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  constexpr int kIterations = kWidth / (Threads * kValuesPerVector);
  if (row / 8 >= active_tokens) {
    auto* packed = reinterpret_cast<uint64_t*>(output + int64_t(row) * pitch);
#pragma unroll
    for (int i = 0; i < kIterations; ++i) {
      packed[i * Threads + lane] = 0;
    }
    if (lane == 0) {
      scales[row] = 1.e-10f / 127.f;
    }
    return;
  }
  const int64_t position = positions[row / 8];
  float values[kIterations][kValuesPerVector];
  float local_max = 1.e-10f;

#pragma unroll
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    const int vector = iteration * Threads + lane;
    const int column = vector * kValuesPerVector;
    const int offset = column % kHead;
    InputVector source;
    source.packed = reinterpret_cast<const uint4*>(input + int64_t(row) * kWidth)[vector];
#pragma unroll
    for (int element = 0; element < kValuesPerVector; ++element) {
      values[iteration][element] = expand(source.values[element]);
    }
    if (offset >= kHead - kRotary) {
#pragma clang fp contract(off)
      const float* phase = table + position * kRotary + offset - (kHead - kRotary);
#pragma unroll
      for (int element = 0; element < kValuesPerVector; element += 2) {
        const float a = values[iteration][element], b = values[iteration][element + 1];
        const float cs = phase[element], sn = phase[element + 1];
        values[iteration][element] = round_to_bf16(fmaf(a, cs, b * sn));
        values[iteration][element + 1] = round_to_bf16(fmaf(b, cs, -a * sn));
      }
    }
#pragma unroll
    for (int element = 0; element < kValuesPerVector; ++element) {
      local_max = fmaxf(local_max, fabsf(values[iteration][element]));
    }
  }

#pragma unroll
  for (int distance = 32; distance > 0; distance /= 2) {
    local_max = fmaxf(local_max, __shfl_xor(local_max, distance, 64));
  }
  const int wave = lane / 64;
  __shared__ float wave_peak[Threads / 64];
  if (lane % 64 == 0) {
    wave_peak[wave] = local_max;
  }
  __syncthreads();
  float peak = wave_peak[0];
#pragma unroll
  for (int wave_id = 1; wave_id < Threads / 64; ++wave_id) {
    peak = fmaxf(peak, wave_peak[wave_id]);
  }
  const float inverse = 127.f / peak;
  if (lane == 0) {
    scales[row] = peak / 127.f;
  }

#pragma unroll
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    uint64_t word = 0;
#pragma unroll
    for (int element = 0; element < kValuesPerVector; ++element) {
      int quant = static_cast<int>(roundf(values[iteration][element] * inverse));
      uint64_t byte = uint8_t(quant);
      word |= byte << (8 * element);
    }
    reinterpret_cast<uint64_t*>(output + int64_t(row) * pitch)[iteration * Threads + lane] = word;
  }
}

}  // namespace

extern "C" int scnet_inverse_rope_quantize_padded(
    const uint16_t* input, int8_t* output, float* scales, const int64_t* positions,
    const float* table, int rows, int active_tokens, int pitch, int threads, size_t stream) {
  const auto queue = reinterpret_cast<hipStream_t>(stream);
  if (threads == 128) {
    hipLaunchKernelGGL(fused_inverse_rope_quantize<128>, dim3(rows), dim3(128), 0, queue,
                       input, output, scales, positions, table, pitch, active_tokens);
  } else if (threads == 256) {
    hipLaunchKernelGGL(fused_inverse_rope_quantize<256>, dim3(rows), dim3(256), 0, queue,
                       input, output, scales, positions, table, pitch, active_tokens);
  } else {
    return int(hipErrorInvalidValue);
  }
  return int(hipGetLastError());
}

extern "C" int scnet_inverse_rope_quantize(
    const uint16_t* input, int8_t* output, float* scales, const int64_t* positions,
    const float* table, int rows, int pitch, int threads, size_t stream) {
  return scnet_inverse_rope_quantize_padded(input, output, scales, positions, table,
                                          rows, rows / 8, pitch, threads, stream);
}
