#include <hip/hip_runtime.h>
#include <cstdint>

namespace {
constexpr int kWidth = 2304;
constexpr int kWaveSize = 64;
constexpr int kRowsPerBlock = 4;
constexpr int kValuesPerVector = 4;
constexpr int kVectors = kWidth / (kWaveSize * kValuesPerVector);
static_assert(kVectors * kWaveSize * kValuesPerVector == kWidth);

using BF16x4 = uint16_t __attribute__((ext_vector_type(4)));
using I8x4 = int8_t __attribute__((ext_vector_type(4)));

__device__ float from_bf16(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

__device__ float round_bf16(float value) {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffff) > 0x7f800000) {
        return __uint_as_float(0x7fc00000);
    }
    return __uint_as_float((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
}

__device__ int8_t quantize(float value) {
    const float rounded = nearbyintf(value);
    return static_cast<int8_t>(rounded < -128.0f ? -128.0f :
                               rounded > 127.0f ? 127.0f : rounded);
}

template <bool RoundSilu>
__global__ __launch_bounds__(kRowsPerBlock * kWaveSize)
void wave_swiglu(const BF16x4* __restrict__ gate_up, I8x4* __restrict__ activation,
                 float* __restrict__ scales, const int32_t* __restrict__ rows,
                 int capacity, float limit) {
    const int lane = threadIdx.x % kWaveSize;
    const int wave = threadIdx.x / kWaveSize;
    const int count = min(capacity, rows[0]);
    constexpr int kRowVectors = kWidth / kValuesPerVector;

    for (int row = blockIdx.x * kRowsPerBlock + wave; row < count;
         row += gridDim.x * kRowsPerBlock) {
        const auto* gate = gate_up + row * (2 * kRowVectors);
        const auto* up = gate + kRowVectors;
        float values[kVectors][kValuesPerVector];
        float amax = 0.0f;

        #pragma unroll
        for (int vector = 0; vector < kVectors; ++vector) {
            const int column = vector * kWaveSize + lane;
            const BF16x4 gates = gate[column];
            const BF16x4 ups = up[column];
            #pragma unroll
            for (int i = 0; i < kValuesPerVector; ++i) {
                float g = from_bf16(gates[i]);
                float u = from_bf16(ups[i]);
                g = g > limit ? limit : g;
                u = u < -limit ? -limit : (u > limit ? limit : u);
                float si = g / (1.0f + __builtin_amdgcn_exp2f(-g * 1.44269504088896340736f));
                if constexpr (RoundSilu) {
                    si = round_bf16(si);
                }
                const float value = round_bf16(si * u);
                values[vector][i] = value;
                amax = fmaxf(amax, fabsf(value));
            }
        }

        #pragma unroll
        for (int offset = kWaveSize / 2; offset > 0; offset /= 2) {
            amax = fmaxf(amax, __shfl_xor(amax, offset, kWaveSize));
        }
        amax = fmaxf(amax, 1.0e-10f);
        if (lane == 0) {
            scales[row] = amax / 127.0f;
        }
        const float inverse = 127.0f / amax;
        auto* result = activation + row * kRowVectors;
        #pragma unroll
        for (int vector = 0; vector < kVectors; ++vector) {
            I8x4 pack;
            #pragma unroll
            for (int i = 0; i < kValuesPerVector; ++i) {
                pack[i] = quantize(values[vector][i] * inverse);
            }
            result[vector * kWaveSize + lane] = pack;
        }
    }
    return;
}
}  // namespace

extern "C" int launch_wave_swiglu(const void* input, void* output, float* scales,
                                   const int32_t* rows, int capacity, int expected,
                                   float limit, int round_silu, hipStream_t stream) {
    const int blocks = (expected + kRowsPerBlock - 1) / kRowsPerBlock;
    const auto* x = static_cast<const BF16x4*>(input);
    auto* y = static_cast<I8x4*>(output);
    if (round_silu) {
        wave_swiglu<true><<<blocks, kRowsPerBlock * kWaveSize, 0, stream>>>(
            x, y, scales, rows, capacity, limit);
    } else {
        wave_swiglu<false><<<blocks, kRowsPerBlock * kWaveSize, 0, stream>>>(
            x, y, scales, rows, capacity, limit);
    }
    return hipGetLastError();
}
