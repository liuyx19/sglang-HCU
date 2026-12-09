// Copyright 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/util/Float8_e4m3fnuz.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float fp4_round_trip(float value, float scale) {
  const float x = fminf(6.f, fmaxf(-6.f, value / scale));
  const float a = fabsf(x);
  const float step = a < 2.f ? .5f : (a < 4.f ? 1.f : 2.f);
  const float magnitude = nearbyintf(a / step) * step;
  // The live two-step path preserves the source zero sign in the BF16 tail.
  const float rounded = copysignf(magnitude, value);
  return static_cast<float>(c10::BFloat16(rounded * scale));
}

template <typename Index>
__global__ void dsv41_rope_fake_quant_store_kernel(
    const c10::BFloat16* __restrict__ input,
    const float* __restrict__ freqs,
    uint8_t* __restrict__ cache,
    const Index* __restrict__ indices,
    int64_t page_size,
    int64_t page_bytes,
    int scale_layout) {
  // Two adjacent values per thread; width-8 and width-32 reductions implement
  // the per-16 fake quant and per-64 physical cache quant, respectively.
  const int64_t row = blockIdx.x;
  const int column = threadIdx.x * 2;
  const int64_t loc = indices[row];
  if (loc < 0) return;
  float x = static_cast<float>(input[row * 512 + column]);
  float y = static_cast<float>(input[row * 512 + column + 1]);
  if (column >= 448) {
#pragma clang fp contract(off)
    const float real = freqs[row * 64 + column - 448];
    const float imag = freqs[row * 64 + column - 448 + 1];
    // The reference rounds the complex product to BF16 before quantizing.
    // Disable contraction to preserve the four FP32 complex multiplications.
    const float rx = x * real - y * imag;
    const float ry = fmaf(y, real, x * imag);
    x = static_cast<float>(c10::BFloat16(rx));
    y = static_cast<float>(c10::BFloat16(ry));
  }
  float amax = fmaxf(fabsf(x), fabsf(y));
#pragma unroll
  for (int delta = 4; delta; delta >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, delta, 8));
  }
  // Compressor FP4 scaling and the physical KV-cache FP8 packing
  // are separate conversions. Only the first follows this selector.
  const bool use_fnuz = scale_layout == 2 || (scale_layout == 1 && column >= 448);
  const float raw_scale = fminf(use_fnuz ? 240.f : 448.f, fmaxf(0x1p-9f, amax * (1.f / 6.f)));
  const float scale = use_fnuz ? float(c10::Float8_e4m3fnuz(raw_scale))
                               : float(c10::Float8_e4m3fn(raw_scale));
  x = fp4_round_trip(x, scale);
  y = fp4_round_trip(y, scale);

  const int64_t page = loc / page_size;
  const int64_t offset = loc % page_size;
  uint8_t* data = cache + page * page_bytes + offset * 576;
  if (column >= 448) {
    c10::BFloat16* rope = reinterpret_cast<c10::BFloat16*>(data + 448);
    rope[column - 448] = c10::BFloat16(x);
    rope[column - 448 + 1] = c10::BFloat16(y);
  } else {
    amax = fmaxf(fabsf(x), fabsf(y));
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
      amax = fmaxf(amax, __shfl_xor(amax, delta, 32));
    }
#if HIP_FP8_TYPE_FNUZ
    constexpr float fp8_max = 224.f;
#else
    constexpr float fp8_max = 448.f;
#endif
    const float raw = fmaxf(1.e-4f, amax) / fp8_max;
    const uint32_t bits = __float_as_uint(raw);
    const uint32_t exponent = ((bits >> 23) & 255) + ((bits & 0x7fffff) != 0);
    const float inv_scale = __uint_as_float((254 - exponent) << 23);
    const __hip_fp8_e4m3 qx(fmaxf(-fp8_max, fminf(fp8_max, x * inv_scale)));
    const __hip_fp8_e4m3 qy(fmaxf(-fp8_max, fminf(fp8_max, y * inv_scale)));
    data[column] = qx.__x;
    data[column + 1] = qy.__x;
    if (threadIdx.x % 32 == 0) {
      cache[page * page_bytes + page_size * 576 + offset * 8 + column / 64] = exponent;
    }
  }
}

}  // namespace

extern "C" int scnet_rope_store(
    const c10::BFloat16* input, const float* freqs, uint8_t* cache, const int64_t* slots,
    int rows, int64_t page_size, int64_t page_bytes, int scale_layout, size_t stream) {
  hipLaunchKernelGGL((dsv41_rope_fake_quant_store_kernel<int64_t>), dim3(rows), dim3(256), 0,
                     reinterpret_cast<hipStream_t>(stream), input, freqs, cache, slots,
                     page_size, page_bytes, scale_layout);
  return static_cast<int>(hipGetLastError());
}
