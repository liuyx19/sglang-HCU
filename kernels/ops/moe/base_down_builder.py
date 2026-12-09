"""Send native Down projection tiles directly to their canonical return slots."""

from pathlib import Path
import subprocess
import sys


def device_source(original):
    boundary = 'template<int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, '
    assert original.count(boundary) == 1
    code = original.split(boundary, 1)[0]
    for header in ('#include <torch/all.h>\n', '#include <ATen/hip/HIPContext.h>\n',
                   '#include <c10/cuda/CUDAGuard.h>\n'):
        code = code.replace(header, '', 1)
    return code


def patch(original, coalesced=False):
    code = device_source(original)
    old = '''  uint32_t stride_bsk,
  uint32_t num_experts
) {
  const int bidx = blockIdx.z;'''
    new = '''  uint32_t stride_bsk,
  uint32_t num_experts,
  const uint64_t* __restrict__ peers,
  const int32_t* __restrict__ routes,
  int token_capacity,
  uint64_t combine_offset
) {
  const int bidx = blockIdx.z;'''
    assert code.count(old) == 1
    code = code.replace(old, new, 1)
    old = '''      *reinterpret_cast<vec_element_8<scalar_t>*>(
          &output[static_cast<int64_t>(row) * size_n + n_index]) =
          packed_store_value;'''
    new = '''      const int task = routes[row];
      if (task < 0) return;
      const int slots_per_rank = token_capacity * 6;
      const int peer = task / slots_per_rank;
      const int slot = task % slots_per_rank;
      const int remote_row = (slot % 6) * token_capacity + slot / 6;
      auto* slot_base = reinterpret_cast<scalar_t*>(peers[peer] + combine_offset);
      *reinterpret_cast<vec_element_8<scalar_t>*>(
          &slot_base[static_cast<int64_t>(remote_row) * size_n + n_index]) = packed_store_value;'''
    assert code.count(old) == 1
    if coalesced:
        code = code.replace(old, '''      constexpr int tile_columns = 512;
      auto* scratch = reinterpret_cast<scalar_t*>(smem);
      *reinterpret_cast<vec_element_8<scalar_t>*>(
          scratch + row_id * tile_columns + n_index % tile_columns) = packed_store_value;''', 1)
        start = code.index('    if (full_contiguous_block) {\n', code.index('auto store_contiguous_row'))
        end = code.index('\n  }\n}', start)
        code = code[:start] + '''    static_assert(WARP_M == 64 && BLOCK_SIZE_M == 64 && WARP_NUM == 4);
    constexpr int tile_columns = 512;
    auto* scratch = reinterpret_cast<uint4*>(smem);
    __syncthreads();
    #pragma unroll
    for (int tile_m = 0; tile_m < 4; ++tile_m) {
      const int row_begin = block_m_base + tile_m * 16;
      const int compute_row = row_begin + row_id;
      if (full_contiguous_block || (compute_row < size_m && m_indices[compute_row] == expert_id)) {
        #pragma unroll
        for (int n_loop = 0; n_loop < n_loop_num; ++n_loop) {
          store_contiguous_row(n_loop, tile_m, compute_row);
        }
      }
      __syncthreads();
      for (int wave_row = warp_id; wave_row < 16; wave_row += WARP_NUM) {
        const int row = row_begin + wave_row;
        const int task = lane_id == 0 && row < size_m && m_indices[row] == expert_id ? routes[row] : -1;
        const int valid_task = __shfl(task, 0, 64);
        if (valid_task < 0) continue;
        const int slots_per_rank = token_capacity * 6;
        const int peer = valid_task / slots_per_rank;
        const int slot = valid_task % slots_per_rank;
        const int remote_row = (slot % 6) * token_capacity + slot / 6;
        auto* destination = reinterpret_cast<uint4*>(peers[peer] + combine_offset) +
            static_cast<int64_t>(remote_row) * (size_n / 8) + bidy * (tile_columns / 8);
        destination[lane_id] = scratch[wave_row * (tile_columns / 8) + lane_id];
      }
      __syncthreads();
    }''' + code[end:]
    else:
        code = code.replace(old, new, 1)
    shared_bytes = '16 * 512 * sizeof(bhalf_t)' if coalesced else '64 * 64 * 2'
    launch = r'''

extern "C" int launch_down_direct_return(const void* input, const void* weight,
                                         float* input_scale, float* weight_scale,
                                         const int32_t* indices, const int32_t* routes,
                                         const uint64_t* peers, int rows, int experts,
                                         int token_capacity, uint64_t combine_offset, hipStream_t stream) {
    constexpr unsigned hidden = 5120;
    constexpr unsigned intermediate = 2304;
    if (rows <= 0 || experts <= 0 || token_capacity <= 0 || combine_offset % 16) return hipErrorInvalidValue;
    dim3 grid(1, hidden / (128 * 4), DIVIDE(rows, 64));
    W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_CONTIGUOUS<
        bhalf_t, char, 4, 64, 128, 64, 64, 32, 64, 1, 1, 2, 4, true, false, false>
        <<<grid, 4 * 64, SHARED_BYTES, stream>>>(
            static_cast<const char*>(input), static_cast<const char*>(weight), nullptr, input_scale,
            weight_scale, indices, rows, hidden, intermediate, 1, hidden, 1, 1, experts,
            peers, routes, token_capacity, combine_offset);
    return hipGetLastError();
}
'''
    symbol = 'scnet_f25_down_coalesced_return' if coalesced else 'scnet_f24_down_direct_return'
    return (code + launch.replace('SHARED_BYTES', shared_bytes)).replace(
        'W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_CONTIGUOUS', symbol)
