#pragma once

#include "hytlass_ext.h"

#include "config.h"
#include "utils.h"
#include "softmax.h"
#include "../../helpers.h"

namespace gfx93::fwd {
#define CUDART_L2E_F            1.442695041F

using namespace hute;

template<int D_QK, bool HAVE_TOPK_LENGTH, bool IS_TOPK_2048, bool USE_ATTN_SINK, bool CACHE_INDICES_IN_LDS, bool SPLIT_KV, bool DECODE_C_LOAD, bool EARLY_V, bool PREFETCH_NEXT_K, bool STAGE_FIRST_V, bool SHARED_LAYOUT>
__device__ void KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, IS_TOPK_2048, USE_ATTN_SINK, CACHE_INDICES_IN_LDS, SPLIT_KV, DECODE_C_LOAD, EARLY_V, PREFETCH_NEXT_K, STAGE_FIRST_V, SHARED_LAYOUT>::devfunc(const SparseAttnFwdParams &params) {

    // Column-quarter K ring and row-group V ring overlap in the common layout.
    // Disable both old boundary seed schedules; keep the original 20KiB budget.
    static_assert(!SHARED_LAYOUT || (D_QK == 512 && CACHE_INDICES_IN_LDS
        && !IS_TOPK_2048 && !SPLIT_KV && !DECODE_C_LOAD
        && !EARLY_V && !PREFETCH_NEXT_K && !STAGE_FIRST_V));
    static constexpr bool NEXT_K = PREFETCH_NEXT_K;
    static constexpr bool STAGED_V = STAGE_FIRST_V;
    static constexpr bool REVERSE_K = NEXT_K || STAGED_V;
    static_assert(!STAGED_V || (D_QK == 512 && CACHE_INDICES_IN_LDS && !IS_TOPK_2048 && !SPLIT_KV && !DECODE_C_LOAD));
    static_assert(!NEXT_K || (D_QK == 512 && CACHE_INDICES_IN_LDS && !IS_TOPK_2048 && !SPLIT_KV && !DECODE_C_LOAD));
    const int tidx = threadIdx.x;
    static constexpr int kBlockM = B_H;
    static constexpr int kBlockN = B_TOPK;
    static constexpr int kHeadDim = D_QK;
    static constexpr int kHeadDimV = D_V;
    const int warp_idx = __builtin_amdgcn_readfirstlane(tidx / 64);
    const int s_q_idx = blockIdx.y;
    const int bidh = blockIdx.x;
    const int lane_idx = tidx % 64;
    const int split_batch_idx = blockIdx.z;
    const bool direct_decode = (!SPLIT_KV) && params.split_b > 0;
    const int batch_idx = SPLIT_KV ? split_batch_idx / params.split_num_splits : (direct_decode ? split_batch_idx : 0);
    const int split_idx = SPLIT_KV ? split_batch_idx - batch_idx * params.split_num_splits : 0;
    const int split_begin = SPLIT_KV ? split_idx * params.split_partition_size : 0;

    extern __shared__ Element smem[];
    Element* q_lds = (Element*)&(smem);   
    Element* k_lds = q_lds;
    Element* v_lds = q_lds;     
    int* sIndices = (int *)(q_lds + 8192); 
  
    const index_t row_offset_q = ((SPLIT_KV || direct_decode) ? batch_idx * static_cast<index_t>(params.split_stride_q_b) : 0) +
                                 s_q_idx * static_cast<index_t>(params.stride_q_s_q) +
                                 bidh * kBlockM * params.stride_q_h_q;
    Tensor gQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.q) + row_offset_q),
                                Shape<Int<kBlockM>, Int<kHeadDim>>{},
                                make_stride(params.stride_q_h_q, _1{}));


    const index_t row_offset_k = 0 * params.stride_kv_h_kv; 

    Tensor gK = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.kv) + row_offset_k),
                                Shape<Int<kBlockN>, Int<kHeadDim>>{},
                                make_stride(params.stride_kv_s_kv, _1{}));
    const index_t row_offset_topk = ((SPLIT_KV || direct_decode) ? batch_idx * static_cast<index_t>(params.split_stride_indices_b) : 0) +
                                    s_q_idx * static_cast<index_t>(params.stride_indices_s_q) +
                                    split_begin;
    int* gIndices = reinterpret_cast<int *>(params.indices) + row_offset_topk;
    typedef  __bf16  __fp16x8_t __attribute__((ext_vector_type(8)));
    typedef  __bf16  __fp16x4_t __attribute__((ext_vector_type(4)));
    typedef  __bf16  __fp16x2_t __attribute__((ext_vector_type(2)));

    union Bf16_storage {
        __fp16x8_t data_128;
        __fp16x4_t data_64[2];
        __fp16x2_t data_32[4];
        uint16_t data_array[8];
    };  
    union Bf16_storage_x4 {
        __fp16x4_t data_64;
        __fp16x2_t data_32[2];
        uint16_t data[4];
    };  


    const int topk_length_idx = (SPLIT_KV || direct_decode) ? batch_idx * params.s_q + s_q_idx : s_q_idx;
    const int global_topk_length = HAVE_TOPK_LENGTH ? __ldg(params.topk_length + topk_length_idx) : params.topk;
    int topk_length = SPLIT_KV ? max(0, min(global_topk_length, split_begin + params.split_partition_size) - split_begin) : global_topk_length;
    const int static_topk = SPLIT_KV ? max(0, min(params.topk, split_begin + params.split_partition_size) - split_begin) : params.topk;
    int num_topk_blocks = HAVE_TOPK_LENGTH ? ku::ceil_div(topk_length, (int)B_TOPK) :
                                (IS_TOPK_2048 ? 2048 / B_TOPK : ku::ceil_div(static_topk, (int)B_TOPK));
    const bool do_radix_b64 = (!IS_TOPK_2048 && CACHE_INDICES_IN_LDS && !SPLIT_KV && !DECODE_C_LOAD && D_QK == 512 &&
                               static_topk > 128 && static_topk <= 1024 && params.s_kv > 16384);
    // TiledMMA tiled_mma = TiledMma{}; 
    // auto thr_mma = tiled_mma.get_thread_slice(tidx);
    flash::Softmax<1> softmax; softmax.row_sum(0) = 0.0f; softmax.row_max(0) = -INFINITY; softmax.row_max_soft(0) = -INFINITY;
//  #if 1
//  #if defined(__gfx938__)
//  #else
    int virtual_row_ = lane_idx / 8;//0
    int virtual_col_ = lane_idx % 8;//0
    int swizzle_col_ = virtual_row_ ^ virtual_col_;
    int row_ = lane_idx / 4;//0
    // 8->9 9->8
    // row_ = (row_ >= 8 ) ^ row_;
    int col_ = swizzle_col_ % 4;
// #endif
    auto calc_row_and_col_k = [&](const int block_idx) -> std::tuple<int, int> {
        constexpr int elements_per_thread = 8;
        // int row = lane_idx % 16;
        // int col = lane_idx / 16;
        // int row_offset = row * 4 + warp_idx + block_idx * kBlockN;

    #if defined(__gfx938__)
        // int row = lane_idx / 4;
        // int col = lane_idx % 4;
        // col = (col + (4 - (row / 2) % 4)) % 4;   
        // int row_offset = row + warp_idx * 16 + block_idx * kBlockN;
        // int col_offset = col * 8;
        int row_offset = row_ + warp_idx * 16 + block_idx * kBlockN;
        int col_offset = col_ * 8;
    #else
        
        int row_offset = row_ * 4 + warp_idx + block_idx * kBlockN;
        int col_offset = col_ * 8;
    #endif
        // int row_offset = row + warp_idx * 16 + block_idx * kBlockN;
        
        if constexpr (SHARED_LAYOUT) {
            const int physical_row = lane_idx / 4 + warp_idx * 16;
            row_offset = (physical_row ^ ((physical_row >> 2) & 1)) + block_idx * kBlockN;
            col_offset = ((lane_idx % 4) ^ ((physical_row >> 3) & 3)) * 8;
        }
        const int shared_position = row_offset;
        if constexpr (IS_TOPK_2048 || CACHE_INDICES_IN_LDS) {
            row_offset = sIndices[row_offset % 1024];
        } else {
            row_offset = gIndices[row_offset];
        }
        if constexpr (SHARED_LAYOUT) {
            if constexpr (HAVE_TOPK_LENGTH) {
                if (shared_position >= topk_length) row_offset = params.s_kv;
            }
            row_offset = (row_offset < 0 || row_offset >= params.s_kv) ? params.s_kv : row_offset;
        }
        return {row_offset, col_offset};
    };

    auto calc_row_and_col_v = [&](const int block_idx, int i) -> int {
        int row = lane_idx / 4;
        // int col = lane_idx % 4;
        if constexpr (SHARED_LAYOUT) row ^= (row >> 2) & 1;
        int offs = row + i * 16 + block_idx * kBlockN;
        int row_offset = offs;
        // int col_offset = col * 8 + warp_idx * 32;
        if constexpr (IS_TOPK_2048 || CACHE_INDICES_IN_LDS) {
            row_offset = sIndices[row_offset % 1024];
        } else {
            row_offset = gIndices[row_offset];
        }
        if constexpr (HAVE_TOPK_LENGTH) {
            row_offset = offs < topk_length ? row_offset : params.s_kv;
        }
        row_offset = (row_offset < 0 || row_offset >= params.s_kv) ? params.s_kv : row_offset;
        return row_offset;
    };
    
    struct PtrWrapper {
        uint32_t former;
        uint32_t latter;
    };
    PtrWrapper glob_ptr_q;
    *(uint64_t*)&glob_ptr_q = reinterpret_cast<uint64_t>(gQ.data().get());
    glob_ptr_q.latter |= ((params.stride_q_h_q * 2) << 16); 
    glob_ptr_q.latter |= 0x40000000; 
    uint32x4_t global_addr_q = {0};
    global_addr_q[0] = (glob_ptr_q.former);
    global_addr_q[1] = (glob_ptr_q.latter);
    global_addr_q[2] = 64;
    global_addr_q[3] = 0x00020000;

    auto buffer_load_lds_indices = [&] (int n, int num_indices) {
        if constexpr (IS_TOPK_2048 || CACHE_INDICES_IN_LDS) {
            PtrWrapper glob_ptr_indices;
            *(uint64_t*)&glob_ptr_indices = reinterpret_cast<uint64_t>(gIndices);
            glob_ptr_indices.latter |= 0x40000000;
            uint32x4_t global_addr_indices = {0};
            global_addr_indices[0] = (glob_ptr_indices.former);
            global_addr_indices[1] = (glob_ptr_indices.latter);
            global_addr_indices[2] = 0x80000000;
            global_addr_indices[3] = 0x00020000;

            int ldsAddrPerWave = reinterpret_cast<size_t>(sIndices) + warp_idx * 64 * 4 * 4;
            ldsAddrPerWave = __builtin_amdgcn_readfirstlane(ldsAddrPerWave);
            const int offset_v = lane_idx * 4 * 4 + warp_idx * 64 * 4 * 4;
            const int offset_s = n * 1024 * 4;
            const int first_index = warp_idx * 256 + lane_idx * 4;
            if (first_index < num_indices) {
                __builtin_amdgcn_sched_barrier(0);
                asm volatile(
                    "s_mov_b32 m0, %1 \n\t"
                    "s_nop 0 \n\t"
                    "buffer_load_dwordx4 %0, %2, %3  offen  offset:0, lds \n" ::"v"(offset_v),
                    "s"(ldsAddrPerWave), "s"(global_addr_indices), "s"(offset_s)
                :);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    };
    if constexpr (IS_TOPK_2048 || CACHE_INDICES_IN_LDS) {
        if (!do_radix_b64) {
            buffer_load_lds_indices(0, IS_TOPK_2048 ? 1024 : static_topk);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");
            __builtin_amdgcn_sched_barrier(0);
        }
    }

    PtrWrapper glob_ptr_k;
    *(uint64_t*)&glob_ptr_k = reinterpret_cast<uint64_t>(gK.data().get());
    glob_ptr_k.latter |= ((params.stride_kv_s_kv * 2) << 16); 
    glob_ptr_k.latter |= 0x40000000; 
    uint32x4_t global_addr_k = {0};
    global_addr_k[0] = (glob_ptr_k.former);
    global_addr_k[1] = (glob_ptr_k.latter);
    global_addr_k[2] = params.s_kv;
    global_addr_k[3] = 0x00020000;
    
    auto buffer_load_lds_k = [&](int row_offset, int col, int k_idx) {
        constexpr int element_size = 2;
        // int k_idx = __builtin_amdgcn_readfirstlane(k_idx_);
        // struct PtrWrapper {
        //     uint32_t former;
        //     uint32_t latter;
        // };
        // PtrWrapper glob_ptr;
        // *(uint64_t*)&glob_ptr = reinterpret_cast<uint64_t>(gK.data().get());
        // glob_ptr.latter |= ((row_stride * 2) << 16); 
        // uint32x4_t global_addr = {0};
        // global_addr[0] = (glob_ptr.former);
        // global_addr[1] = (glob_ptr.latter);
        // global_addr[2] = max_MN;
        // global_addr[3] = 0x00020000;

        constexpr int elements_per_thread = 8;
        int col_offset = col;
        int offset_v = col_offset * 2;

        int ldsAddrPerWave = reinterpret_cast<size_t>(k_lds) + (SHARED_LAYOUT ?
            warp_idx * 4096 + (k_idx % 4) * 1024 :
            warp_idx * 16 * 32 * 2 + (REVERSE_K ? 3 - (k_idx % 4) : k_idx % 4) * 64 * 32 * 2);
        ldsAddrPerWave = __builtin_amdgcn_readfirstlane(ldsAddrPerWave);
        typedef uint32_t uint32x2_t __attribute__((ext_vector_type(2)));
        uint32x2_t index_offset = {0};
        index_offset[0] = row_offset;
        index_offset[1] = offset_v;
        const int offset_s = k_idx * 32 * 2;
        __builtin_amdgcn_sched_barrier(0);

        if constexpr (DECODE_C_LOAD) {
            using uint4_t = unsigned int __attribute__((ext_vector_type(4)));
            const uint4_t zero4 = {0u, 0u, 0u, 0u};
            const bool valid_row = row_offset >= 0 && row_offset < params.s_kv;
            const uint64_t src_elem = static_cast<uint64_t>(row_offset) * static_cast<uint64_t>(params.stride_kv_s_kv) +
                                      static_cast<uint64_t>(col_offset + k_idx * 32);
            const uint64_t lane_store_elem = static_cast<uint64_t>(lane_idx) * 16 / sizeof(Element);
            const uint64_t dst_elem = (static_cast<uint64_t>(ldsAddrPerWave) -
                                       static_cast<uint64_t>(reinterpret_cast<size_t>(k_lds))) / sizeof(Element) +
                                      lane_store_elem;
            *reinterpret_cast<uint4_t*>(k_lds + dst_elem) =
                valid_row ? *reinterpret_cast<const uint4_t*>(reinterpret_cast<Element*>(params.kv) + src_elem) : zero4;
        } else {
            asm volatile(
                "s_mov_b32 m0, %1 \n\t"
                "s_nop 0 \n\t"
                "buffer_load_dwordx4 %0, %2, %3 , idxen offen  offset:0, lds \n" ::"v"(index_offset),
                "s"(ldsAddrPerWave), "s"(global_addr_k), "s"(offset_s)
            :);
        }
        __builtin_amdgcn_sched_barrier(0);


    };

    auto buffer_load_lds_v = [&](int row_offset, int col, int k_idx, int n_idx) {
        constexpr int element_size = 2;
        // int k_idx = __builtin_amdgcn_readfirstlane(k_idx_);
        // struct PtrWrapper {
        //     uint32_t former;
        //     uint32_t latter;
        // };
        // PtrWrapper glob_ptr;
        // *(uint64_t*)&glob_ptr = reinterpret_cast<uint64_t>(gK.data().get());
        // glob_ptr.latter |= ((row_stride * 2) << 16); 
        // uint32x4_t global_addr = {0};
        // global_addr[0] = (glob_ptr.former);
        // global_addr[1] = (glob_ptr.latter);
        // global_addr[2] = max_MN;
        // global_addr[3] = 0x00020000;

        constexpr int elements_per_thread = 8;
        int col_offset = col;
        if constexpr (SHARED_LAYOUT) {
            const int physical_row = lane_idx / 4 + k_idx * 16;
            col_offset = ((lane_idx % 4) ^ ((physical_row >> 3) & 3)) * 8 + warp_idx * 32;
        }
        // int v_idx = row_offset;
        int offset_v = col_offset * 2;

        int ldsAddrPerWave = reinterpret_cast<size_t>(v_lds) + warp_idx * 16 * 32 * 2 + (k_idx) * 128 * 16 * 2;
        ldsAddrPerWave = __builtin_amdgcn_readfirstlane(ldsAddrPerWave);
        typedef uint32_t uint32x2_t __attribute__((ext_vector_type(2)));
        uint32x2_t index_offset = {0};
        index_offset[0] = row_offset;
        index_offset[1] = offset_v;
        const int offset_s = n_idx * 128 * 2;
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (DECODE_C_LOAD) {
            using uint4_t = unsigned int __attribute__((ext_vector_type(4)));
            const uint4_t zero4 = {0u, 0u, 0u, 0u};
            const bool valid_row = row_offset >= 0 && row_offset < params.s_kv;
            const uint64_t src_elem = static_cast<uint64_t>(row_offset) * static_cast<uint64_t>(params.stride_kv_s_kv) +
                                      static_cast<uint64_t>(col_offset + n_idx * 128);
            const uint64_t lane_store_elem = static_cast<uint64_t>(lane_idx) * 16 / sizeof(Element);
            const uint64_t dst_elem = (static_cast<uint64_t>(ldsAddrPerWave) -
                                       static_cast<uint64_t>(reinterpret_cast<size_t>(v_lds))) / sizeof(Element) +
                                      lane_store_elem;
            *reinterpret_cast<uint4_t*>(v_lds + dst_elem) =
                valid_row ? *reinterpret_cast<const uint4_t*>(reinterpret_cast<Element*>(params.kv) + src_elem) : zero4;
        } else {
            asm volatile(
                "s_mov_b32 m0, %1 \n\t"
                "s_nop 0 \n\t"
                "buffer_load_dwordx4 %0, %2, %3 , idxen offen  offset:0, lds \n" ::"v"(index_offset),
                "s"(ldsAddrPerWave), "s"(global_addr_k), "s"(offset_s)
            :);
        }
        __builtin_amdgcn_sched_barrier(0);

  
    };    

    const int v_lds_read_ptr = reinterpret_cast<size_t>(v_lds + lane_idx * 8);

    auto k_lds_read_offset = [&] () -> int {
        // #if defined(__gfx938__)
        // int row = lane_idx % 16;
        // int col = lane_idx / 16;
        // col = (col + (row / 2) % 4) % 4;

        // const auto lds_offset = row * 32 + col * 8;
        // #else
        int row = lane_idx % 16;
        int col = lane_idx / 16;
        col = (row / 2) ^ col;
        col = col % 4;
        // row = (row >= 8) ^ row;
        const auto lds_offset = row * 32 + col * 8;
        // #endif
        return lds_offset;
    };
    Element* q_lds_read_ptr = (q_lds + warp_idx * 16 * 32 + lane_idx * 8);
    Element* k_lds_read_ptr = (k_lds + k_lds_read_offset());
    Bf16_storage q_reg[18];
    static constexpr int kQkChunks = D_QK / 32;
    for (int i = 0; i < kQkChunks; i++)
    {
        constexpr int elements_per_thread = 8;
        int row = lane_idx % 16;
        int col = lane_idx / 16;
        int row_offset = row + warp_idx * 16;
        int col_offset = col * 8;
        int offset_v = col_offset * 2 + i * 32 * 2;
        q_reg[i].data_128 = __builtin_amdgcn_buffer_load_dwordx4(global_addr_q, row_offset, offset_v, false, false);
    }

    if constexpr (!IS_TOPK_2048 && CACHE_INDICES_IN_LDS && !SPLIT_KV && !DECODE_C_LOAD && D_QK == 512) {
        if (do_radix_b64) {
            // 3-barrier 64-bucket LDS coarse radix partition overlapped with Q HBM loads!
            // Uses q_lds [0..260B] as scratch histogram; scatters directly into sIndices[0..1023]!
            uint32_t* sHist = reinterpret_cast<uint32_t*>(q_lds);
            if (tidx < 64) sHist[tidx] = 0u;
            __syncthreads();

            const int eff_lim = HAVE_TOPK_LENGTH ? min(topk_length, static_topk) : static_topk;
            const int kv_bits = (params.s_kv > 1) ? (32 - __clz(params.s_kv - 1)) : 1;
            const int shift = (kv_bits > 6) ? (kv_bits - 6) : 0;

            int local_idx[4];
            int local_bkt[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int pos = tidx + (p << 8);
                int v = -1;
                int b = -1;
                if (pos < eff_lim) {
                    int raw = __ldg(gIndices + pos);
                    if (raw >= 0 && raw < params.s_kv) {
                        v = raw;
                        b = raw >> shift;
                        if (b > 63) b = 63;
                        atomicAdd(&sHist[b], 1u);
                    }
                }
                local_idx[p] = v;
                local_bkt[p] = b;
            }
            __syncthreads();

            if (warp_idx == 0) {
                uint32_t cnt = sHist[lane_idx];
                uint32_t sum = cnt;
                #pragma unroll
                for (int off = 1; off < 64; off <<= 1) {
                    uint32_t n = __shfl_up(sum, off);
                    if (lane_idx >= off) sum += n;
                }
                sHist[lane_idx] = sum - cnt;
                if (lane_idx == 63) sHist[64] = sum;
            }
            __syncthreads();

            const int valid_count = static_cast<int>(sHist[64]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int b = local_bkt[p];
                if (b >= 0) {
                    uint32_t dst = atomicAdd(&sHist[b], 1u);
                    sIndices[dst] = local_idx[p];
                }
                const int pos = tidx + (p << 8);
                if (pos >= valid_count && pos < static_topk) sIndices[pos] = -1;
            }
            topk_length = valid_count;
            num_topk_blocks = valid_count > 0 ? ku::ceil_div(valid_count, (int)B_TOPK) : 0;
            if (valid_count == 0) {
                softmax.row_sum(0) = 0.0f;
                softmax.row_max(0) = -INFINITY;
            }
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        }
    }

    __syncthreads();

    v4f acco_f32[32];
    for (int i = 0; i < 32; i++)
    {
        acco_f32[i].x = 0.0f;
        acco_f32[i].y = 0.0f;
        acco_f32[i].z = 0.0f;
        acco_f32[i].w = 0.0f;
    }
    int col_offset_v = (lane_idx % 4) * 8 + warp_idx * 32;
    struct IsFirstBlock {};
    struct IsOtherBlock {};

    auto float2bf16 = [] (float s) -> uint16_t {
        uint32_t x32 = reinterpret_cast<uint32_t const &>(s);
        #ifndef FLASH_MLA_BF16_TYPE
        #define FLASH_MLA_BF16_TYPE 0
        #endif
        #if FLASH_MLA_BF16_TYPE == 1
        x32 += 0x8000u;
        #endif
        return uint16_t(x32 >> 16);
    };
    int carried_k_row = 0;
    auto process_one_block = [&] (int block_idx, auto is_block_t) {
        static constexpr bool IS_FIRST_BLOCK = std::is_same_v<decltype(is_block_t), IsFirstBlock>;
        static constexpr bool IS_OTHER_BLOCK = std::is_same_v<decltype(is_block_t), IsOtherBlock>;
        v4f accs_f32[4];
        for (int i = 0; i < 4; i++)
        {
            accs_f32[i].x = 0.0f;
            accs_f32[i].y = 0.0f;
            accs_f32[i].z = 0.0f;
            accs_f32[i].w = 0.0f;
        } 
        auto qk_dispatch = [&]<int C>(const __fp16x8_t& q_data) {
            if constexpr (SHARED_LAYOUT) {
                // Compiler memory effect for the preceding inline-asm LDS
                // ring writes; hardware readiness is still the original wait/WG.
                asm volatile("" ::: "memory");
                const int t = lane_idx % 16, g = lane_idx / 16;
                const int base = (t >> 2) * 2048 + (t & 3) * 128 + ((g ^ (t >> 1)) & 3) * 8;
                Element* even = k_lds + base + (t & 1) * 32;
                Element* odd = k_lds + base + ((t & 1) ^ 1) * 32;
                Bf16_storage q, k[4]; q.data_128 = q_data;
                k[0].data_128 = *reinterpret_cast<__fp16x8_t*>(even + (C % 4) * 512);
                k[1].data_128 = *reinterpret_cast<__fp16x8_t*>(odd + (C % 4) * 512);
                k[2].data_128 = *reinterpret_cast<__fp16x8_t*>(even + (C % 4) * 512 + 64);
                k[3].data_128 = *reinterpret_cast<__fp16x8_t*>(odd + (C % 4) * 512 + 64);
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    accs_f32[n] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q.data_64[0], k[n].data_64[0], accs_f32[n]);
                    accs_f32[n] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q.data_64[1], k[n].data_64[1], accs_f32[n]);
                }
            } else {
                flash::qk_gemm<Element, (REVERSE_K ? 3 - (C % 4) : C)>(q_data, k_lds_read_ptr, accs_f32);
            }
        };
        int row_offset_v[4];
        int row_offset;
        int col = col_ * 8;
        if constexpr (NEXT_K && IS_OTHER_BLOCK) {
            // The previous tile already resolved this exact immutable index
            // for its K seed loads. Keep that value across the tile handoff.
            row_offset = carried_k_row;
        } else {
            auto [initial_row, initial_col] = calc_row_and_col_k(block_idx);
            row_offset = initial_row;
            col = initial_col;
        }
        // const int row_in_topk = row_ + warp_idx * 16 + block_idx * kBlockN;
        // if (HAVE_TOPK_LENGTH && row_in_topk >= topk_length) {
        //     row_offset = -1;
        // }

        row_offset = row_offset == -1 ? params.s_kv : row_offset;
        #if 1
        #define LOAD_K_AND_QK_GEMM(k)     \
        { \
            constexpr int k_val = (k);  \
            if constexpr (k_val < kQkChunks - 1) { \
                buffer_load_lds_k(row_offset, col, k_val - 3); \
                qk_dispatch.template operator()<k_val>(q_reg[k_val].data_128); \
                __builtin_amdgcn_sched_barrier(0);                          \
                asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");       \
                __builtin_amdgcn_sched_barrier(0);                  \
            } \
        }

        {
            constexpr int k_val = kQkChunks - 1;
            if constexpr (!NEXT_K || IS_FIRST_BLOCK) {
            buffer_load_lds_k(row_offset, col, k_val); 
            buffer_load_lds_k(row_offset, col, k_val - 1); 
            buffer_load_lds_k(row_offset, col, k_val - 2); 
            buffer_load_lds_k(row_offset, col, k_val - 3); 
            }
            __builtin_amdgcn_sched_barrier(0); 
            asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier\n\t");         
            __builtin_amdgcn_sched_barrier(0);  
            qk_dispatch.template operator()<k_val>(q_reg[k_val].data_128); 
            __builtin_amdgcn_sched_barrier(0); 
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");         
            __builtin_amdgcn_sched_barrier(0);  

            LOAD_K_AND_QK_GEMM(16);
            LOAD_K_AND_QK_GEMM(15);
            LOAD_K_AND_QK_GEMM(14);
            LOAD_K_AND_QK_GEMM(13);
            LOAD_K_AND_QK_GEMM(12);
            LOAD_K_AND_QK_GEMM(11);
            LOAD_K_AND_QK_GEMM(10);
            LOAD_K_AND_QK_GEMM(9);
            LOAD_K_AND_QK_GEMM(8);
            LOAD_K_AND_QK_GEMM(7);
            LOAD_K_AND_QK_GEMM(6);
            LOAD_K_AND_QK_GEMM(5);
            LOAD_K_AND_QK_GEMM(4);
            LOAD_K_AND_QK_GEMM(3);
            if constexpr (STAGED_V) {
                static_assert(NEXT_K);
                const int base = (lane_idx / 4) + block_idx * 64;
                const auto address = static_cast<unsigned>(reinterpret_cast<size_t>(sIndices + base));
                typedef uint32_t IndexPair __attribute__((ext_vector_type(2)));
                IndexPair first_pair, second_pair;
                asm volatile("ds_read2_b32 %0, %2 offset0:0 offset1:16\n\t"
                             "ds_read2_b32 %1, %2 offset0:32 offset1:48\n\t"
                             "s_waitcnt lgkmcnt(0)"
                             : "=&v"(first_pair), "=&v"(second_pair) : "v"(address) : "memory");
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = static_cast<int>(i < 2 ? first_pair[i] : second_pair[i - 2]);
                    const bool valid = row >= 0 && row < params.s_kv
                        && (!HAVE_TOPK_LENGTH || base + i * 16 < topk_length);
                    row_offset_v[i] = valid ? row : params.s_kv;
                }
                buffer_load_lds_v(row_offset_v[0], col_offset_v, 0, 0);
            }

            qk_dispatch.template operator()<2>(q_reg[2].data_128);
            __builtin_amdgcn_sched_barrier(0); 
            if constexpr (STAGED_V) {
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");         
            __builtin_amdgcn_sched_barrier(0);
            } else {
            asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier\n\t");         
            __builtin_amdgcn_sched_barrier(0);
            }
            if constexpr (STAGED_V) {
                buffer_load_lds_v(row_offset_v[1], col_offset_v, 1, 0);
            }  

            qk_dispatch.template operator()<1>(q_reg[1].data_128);
            __builtin_amdgcn_sched_barrier(0); 
            if constexpr (STAGED_V) {
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");         
            __builtin_amdgcn_sched_barrier(0);
            } else {
            asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");         
            __builtin_amdgcn_sched_barrier(0);
            }
            if constexpr (STAGED_V) {
                buffer_load_lds_v(row_offset_v[2], col_offset_v, 2, 0);
            }  

            qk_dispatch.template operator()<0>(q_reg[0].data_128);
            __builtin_amdgcn_sched_barrier(0); 
            asm volatile("s_barrier\n\t");         
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (STAGED_V) {
                buffer_load_lds_v(row_offset_v[3], col_offset_v, 3, 0);
            }  
        }
        #undef LOAD_K_AND_QK_GEMM
        #else
        #endif
        if constexpr (EARLY_V && !STAGED_V) {
            // Same native requests, moved across independent register-only work.
            for (int i = 0; i < 4; i++) {
                row_offset_v[i] = calc_row_and_col_v(block_idx, i);
            }
            if constexpr (!STAGED_V) {
            buffer_load_lds_v(row_offset_v[0], col_offset_v, 0, 0);
            buffer_load_lds_v(row_offset_v[1], col_offset_v, 1, 0);
            buffer_load_lds_v(row_offset_v[2], col_offset_v, 2, 0);
            buffer_load_lds_v(row_offset_v[3], col_offset_v, 3, 0);
            }
        }
        auto is_valid_token = [&](const int idx) -> bool {
            const int n_idx = (lane_idx / 16) * 4 + (idx % 4) + (idx / 4) * 16;
            int offs = n_idx + block_idx * kBlockN;
            int t;
            if constexpr (IS_TOPK_2048 || CACHE_INDICES_IN_LDS) {
                t = sIndices[offs % 1024];
            } else {
                t = gIndices[offs];
            }
            bool is_cur_token_valid = t >= 0 && t < params.s_kv;
            if constexpr (HAVE_TOPK_LENGTH) {
                is_cur_token_valid = is_cur_token_valid && (offs < topk_length);
            }
            return is_cur_token_valid;
        };

        // All heads share these 64 KV positions. Prove the tile valid once
        // before omitting the original per-score invalid-position masking.
        bool tile_all_valid = false;
        if constexpr (CACHE_INDICES_IN_LDS || IS_TOPK_2048) {
            const int position = block_idx * kBlockN + lane_idx;
            const int index = position < static_topk ? sIndices[position % 1024] : -1;
            bool valid = index >= 0 && index < params.s_kv;
            if constexpr (HAVE_TOPK_LENGTH) {
                valid = valid && position < topk_length;
            }
            tile_all_valid = __ballot(valid) == 0xffffffffffffffffULL;
        }
        if (!tile_all_valid) {
            for (int i = 0; i < 16; ++i) {
                #if defined(__gfx938__)
                if (!is_valid_token(i)) accs_f32[i/4][i%4] = -INFINITY;
                #else
                if (!is_valid_token(i)) accs_f32[i%4][i/4] = -INFINITY;
                #endif
            }
        }
        // Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{}); 
        // Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        
        Tensor scores = make_tensor<float>(Shape<_1, _16>{});

        for (int i = 0; i < 16; i++) {
            #if defined(__gfx938__)
            scores(0, i) = accs_f32[i/4][i%4];
            #else
            scores(0, i) = accs_f32[i%4][i/4];
            #endif
        }   

        float scale_for_pv = 1.0f;
        if constexpr (STAGED_V) {
        softmax.template softmax_rescale_o_prefill_4x1_pipeline</*Is_first=*/IS_FIRST_BLOCK, /*Check_inf=*//*Is_local=*/true>(scores, acco_f32, params.sm_scale_div_log2, scale_for_pv);
        } else {
        softmax.template softmax_rescale_o_prefill_4x1_delayed</*Is_first=*/IS_FIRST_BLOCK, /*Check_inf=*//*Is_local=*/true>(scores, acco_f32, params.sm_scale_div_log2, 6.0f * 1.4426950408889634f);
        }
        
        Bf16_storage_x4 p[4];
        for (int i = 0; i < 4; i++)
        {
            #if defined(__gfx938__)
            p[i].data_32[0] =  __builtin_hcu_cvt_pk_bf16_f32(0, scores(0, i * 4), 0, scores(0, i * 4 + 1), 0);
            p[i].data_32[1] =  __builtin_hcu_cvt_pk_bf16_f32(0, scores(0, i * 4 + 2), 0, scores(0, i * 4 + 3), 0);
            #else
            p[i].data[0] = float2bf16(scores(0, i * 4));
            p[i].data[1] = float2bf16(scores(0, i * 4 + 1));
            p[i].data[2] = float2bf16(scores(0, i * 4 + 2));
            p[i].data[3] = float2bf16(scores(0, i * 4 + 3));
            #endif
        }

        auto pv_dispatch = [&]<int KG, int CG>(const __fp16x4_t& prob) {
            if constexpr (STAGED_V && !IS_FIRST_BLOCK && KG == 0) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acco_f32[CG*2][i] *= scale_for_pv;
                    acco_f32[CG*2+1][i] *= scale_for_pv;
                }
            }
            if constexpr (SHARED_LAYOUT) {
                const int r = (lane_idx / 4) ^ ((lane_idx >> 4) & 1);
                const int g = (lane_idx % 4) ^ ((lane_idx >> 5) & 1) ^ ((KG & 1) << 1);
                const int ptr = static_cast<int>(reinterpret_cast<size_t>(v_lds + r * 32 + g * 8));
                Bf16_storage value;
                value.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(
                    reinterpret_cast<__attribute__((address_space(3))) __fp16*>(ptr), KG * 4096 + (CG % 4) * 1024);
                acco_f32[CG * 2] = __builtin_amdgcn_mmac_f32_16x16x16bf16(prob, value.data_64[0], acco_f32[CG * 2]);
                acco_f32[CG * 2 + 1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(prob, value.data_64[1], acco_f32[CG * 2 + 1]);
            } else {
                flash::pv_gemm<KG, CG>(prob, v_lds_read_ptr, acco_f32);
            }
        };
        if constexpr (!EARLY_V && !STAGED_V) {
            for (int i = 0; i < 4; i++) {
                row_offset_v[i] = calc_row_and_col_v(block_idx, i);
            }
        }
        __syncthreads();    
        #if 1
        {
            constexpr int k_val = (0);   
            // SHARED_LAYOUT retains K chunks0..3 as the complete first V panel.
            if constexpr (!SHARED_LAYOUT && !EARLY_V && !STAGED_V) {
            buffer_load_lds_v(row_offset_v[k_val], col_offset_v, k_val, 0); 
            buffer_load_lds_v(row_offset_v[k_val + 1], col_offset_v, k_val + 1, 0); 
            buffer_load_lds_v(row_offset_v[k_val + 2], col_offset_v, k_val + 2, 0); 
            buffer_load_lds_v(row_offset_v[k_val + 3], col_offset_v, k_val + 3, 0);   
            }
                            __builtin_amdgcn_sched_barrier(0); 
            asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier\n\t");  
                __builtin_amdgcn_sched_barrier(0); 
            pv_dispatch.template operator()<k_val, 0>( p[k_val + 0].data_64);  
            pv_dispatch.template operator()<k_val, 1>( p[k_val + 0].data_64);  
            pv_dispatch.template operator()<k_val, 2>( p[k_val + 0].data_64);  
            pv_dispatch.template operator()<k_val, 3>( p[k_val + 0].data_64);  
                            __builtin_amdgcn_sched_barrier(0); 
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  
                __builtin_amdgcn_sched_barrier(0); 
            buffer_load_lds_v(row_offset_v[k_val], col_offset_v, k_val, 1); 

            pv_dispatch.template operator()<k_val + 1, 0>( p[k_val + 1].data_64);  
            pv_dispatch.template operator()<k_val + 1, 1>( p[k_val + 1].data_64);  
            pv_dispatch.template operator()<k_val + 1, 2>( p[k_val + 1].data_64);  
            pv_dispatch.template operator()<k_val + 1, 3>( p[k_val + 1].data_64);  
                __builtin_amdgcn_sched_barrier(0); 
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  
                __builtin_amdgcn_sched_barrier(0); 
            buffer_load_lds_v(row_offset_v[k_val + 1], col_offset_v, k_val + 1, 1); 

            pv_dispatch.template operator()<k_val + 2, 0>( p[k_val + 2].data_64);  
            pv_dispatch.template operator()<k_val + 2, 1>( p[k_val + 2].data_64);  
            pv_dispatch.template operator()<k_val + 2, 2>( p[k_val + 2].data_64);  
            pv_dispatch.template operator()<k_val + 2, 3>( p[k_val + 2].data_64);  
                __builtin_amdgcn_sched_barrier(0); 
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  
                __builtin_amdgcn_sched_barrier(0); 
            buffer_load_lds_v(row_offset_v[k_val + 2], col_offset_v, k_val + 2, 1); 

            pv_dispatch.template operator()<k_val + 3, 0>( p[k_val + 3].data_64);  
            pv_dispatch.template operator()<k_val + 3, 1>( p[k_val + 3].data_64);  
            pv_dispatch.template operator()<k_val + 3, 2>( p[k_val + 3].data_64);  
            pv_dispatch.template operator()<k_val + 3, 3>( p[k_val + 3].data_64);  
                __builtin_amdgcn_sched_barrier(0); 
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  
                __builtin_amdgcn_sched_barrier(0); 
            buffer_load_lds_v(row_offset_v[k_val + 3], col_offset_v, k_val + 3, 1); 
            
        }
        #define LOAD_V_AND_PV_GEMM(n) \
        {                                   \
            constexpr int k_val = (0);   \
            constexpr int n_val = (n);   \
            pv_dispatch.template operator()<k_val, n_val * 4>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, n_val * 4 + 1>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, n_val * 4 + 2>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, n_val * 4 + 3>( p[k_val + 0].data_64);  \
                __builtin_amdgcn_sched_barrier(0); \
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  \
                __builtin_amdgcn_sched_barrier(0); \
            buffer_load_lds_v(row_offset_v[k_val], col_offset_v, k_val, n_val + 1); \
            pv_dispatch.template operator()<k_val + 1, n_val * 4>( p[k_val + 1].data_64);  \
            pv_dispatch.template operator()<k_val + 1, n_val * 4 + 1>( p[k_val + 1].data_64);  \
            pv_dispatch.template operator()<k_val + 1, n_val * 4 + 2>( p[k_val + 1].data_64);  \
            pv_dispatch.template operator()<k_val + 1, n_val * 4 + 3>( p[k_val + 1].data_64);  \
                __builtin_amdgcn_sched_barrier(0); \
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  \
                __builtin_amdgcn_sched_barrier(0); \
                buffer_load_lds_v(row_offset_v[k_val + 1], col_offset_v, k_val + 1, n_val + 1); \
            pv_dispatch.template operator()<k_val + 2, n_val * 4>( p[k_val + 2].data_64);  \
            pv_dispatch.template operator()<k_val + 2, n_val * 4 + 1>( p[k_val + 2].data_64);  \
            pv_dispatch.template operator()<k_val + 2, n_val * 4 + 2>( p[k_val + 2].data_64);  \
            pv_dispatch.template operator()<k_val + 2, n_val * 4 + 3>( p[k_val + 2].data_64);  \
                __builtin_amdgcn_sched_barrier(0); \
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  \
                __builtin_amdgcn_sched_barrier(0); \
                            buffer_load_lds_v(row_offset_v[k_val + 2], col_offset_v, k_val + 2, n_val + 1); \
            pv_dispatch.template operator()<k_val + 3, n_val * 4>( p[k_val + 3].data_64);  \
            pv_dispatch.template operator()<k_val + 3, n_val * 4 + 1>( p[k_val + 3].data_64);  \
            pv_dispatch.template operator()<k_val + 3, n_val * 4 + 2>( p[k_val + 3].data_64);  \
            pv_dispatch.template operator()<k_val + 3, n_val * 4 + 3>( p[k_val + 3].data_64);  \
                __builtin_amdgcn_sched_barrier(0); \
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  \
                __builtin_amdgcn_sched_barrier(0); \
            buffer_load_lds_v(row_offset_v[k_val + 3], col_offset_v, k_val + 3, n_val + 1); \
        }  
        LOAD_V_AND_PV_GEMM(1);
        LOAD_V_AND_PV_GEMM(2);
        // Only cached-index, non-split H64 prefill uses this cross-tile handoff.
        // num_topk_blocks is shared by all waves for this query.
        const bool has_next = NEXT_K && (block_idx + 1 < num_topk_blocks);
        int next_k_row = 0;
        if (has_next) {
            auto [next_row, unused_column] = calc_row_and_col_k(block_idx + 1);
            next_k_row = next_row == -1 ? params.s_kv : next_row;
            carried_k_row = next_k_row;
        }
        {
            constexpr int n_val = (3);  
            pv_dispatch.template operator()<0, 12>( p[0].data_64);  
            pv_dispatch.template operator()<0, 13>( p[0].data_64);  
            pv_dispatch.template operator()<0, 14>( p[0].data_64);  
            pv_dispatch.template operator()<0, 15>( p[0].data_64);  
                __builtin_amdgcn_sched_barrier(0); 
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  
                __builtin_amdgcn_sched_barrier(0);
            if (has_next) buffer_load_lds_k(next_k_row, col_ * 8, 15); 
    
            pv_dispatch.template operator()<1, 12>( p[1].data_64);  
            pv_dispatch.template operator()<1, 13>( p[1].data_64);  
            pv_dispatch.template operator()<1, 14>( p[1].data_64);  
            pv_dispatch.template operator()<1, 15>( p[1].data_64);  
                __builtin_amdgcn_sched_barrier(0); 
            if (has_next) {
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  
                __builtin_amdgcn_sched_barrier(0);
            } else {
            asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier\n\t");  
                __builtin_amdgcn_sched_barrier(0);
            }
            if (has_next) buffer_load_lds_k(next_k_row, col_ * 8, 14); 

            pv_dispatch.template operator()<2, 12>( p[2].data_64);  
            pv_dispatch.template operator()<2, 13>( p[2].data_64);  
            pv_dispatch.template operator()<2, 14>( p[2].data_64);  
            pv_dispatch.template operator()<2, 15>( p[2].data_64);  
                __builtin_amdgcn_sched_barrier(0); 
            if (has_next) {
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  
                __builtin_amdgcn_sched_barrier(0);
            } else {
            asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");  
                __builtin_amdgcn_sched_barrier(0);
            }
            if (has_next) buffer_load_lds_k(next_k_row, col_ * 8, 13); 

            pv_dispatch.template operator()<3, 12>( p[3].data_64);  
            pv_dispatch.template operator()<3, 13>( p[3].data_64);  
            pv_dispatch.template operator()<3, 14>( p[3].data_64);  
            pv_dispatch.template operator()<3, 15>( p[3].data_64);   
                __builtin_amdgcn_sched_barrier(0); 
            asm volatile("s_barrier\n\t");  
                __builtin_amdgcn_sched_barrier(0);
            if (has_next) buffer_load_lds_k(next_k_row, col_ * 8, 12); 
        }
       

        #else
        #define LOAD_V_AND_PV_GEMM(k) \
        {                                   \
            constexpr int k_val = (k);   \
            buffer_load_lds_v(row_offset_v[k_val], col_offset_v, k_val, 0); \
            buffer_load_lds_v(row_offset_v[k_val], col_offset_v, k_val, 1); \
            buffer_load_lds_v(row_offset_v[k_val], col_offset_v, k_val, 2); \
            buffer_load_lds_v(row_offset_v[k_val], col_offset_v, k_val, 3); \
                __builtin_amdgcn_sched_barrier(0); \
            asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier\n\t");  \
                __builtin_amdgcn_sched_barrier(0); \
            pv_dispatch.template operator()<k_val, 0>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, 1>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, 2>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, 3>( p[k_val + 0].data_64);  \
                __builtin_amdgcn_sched_barrier(0); \
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  \
                __builtin_amdgcn_sched_barrier(0); \
            pv_dispatch.template operator()<k_val, 4>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, 5>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, 6>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, 7>( p[k_val + 0].data_64);  \
                __builtin_amdgcn_sched_barrier(0); \
            asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier\n\t");  \
                __builtin_amdgcn_sched_barrier(0); \
            pv_dispatch.template operator()<k_val, 8>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, 9>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, 10>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, 11>( p[k_val + 0].data_64);  \
                __builtin_amdgcn_sched_barrier(0); \
            asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");  \
                __builtin_amdgcn_sched_barrier(0); \
            pv_dispatch.template operator()<k_val, 12>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, 13>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, 14>( p[k_val + 0].data_64);  \
            pv_dispatch.template operator()<k_val, 15>( p[k_val + 0].data_64);  \
                __builtin_amdgcn_sched_barrier(0); \
            asm volatile("s_barrier \n\t"); \
                __builtin_amdgcn_sched_barrier(0); \
        }  
        LOAD_V_AND_PV_GEMM(0);
        LOAD_V_AND_PV_GEMM(1);
        LOAD_V_AND_PV_GEMM(2);
        LOAD_V_AND_PV_GEMM(3);  
        #endif  
    };
    if constexpr (IS_TOPK_2048)
    {
        if (num_topk_blocks > 0)
            process_one_block(0, IsFirstBlock{});
        const int first_index_window_blocks = 1024 / B_TOPK;
        const int first_window_end = min(num_topk_blocks, first_index_window_blocks);
        for (int block_idx = 1; block_idx < first_window_end; block_idx ++)
        {
            process_one_block(block_idx, IsOtherBlock{});
        }
        if (num_topk_blocks > first_index_window_blocks)
        {
            buffer_load_lds_indices(1, 1024);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");
            __builtin_amdgcn_sched_barrier(0);
            for (int block_idx = first_index_window_blocks; block_idx < num_topk_blocks; block_idx ++)
            {
                process_one_block(block_idx, IsOtherBlock{});
            }
        }
    }
    else
    {
        if (num_topk_blocks > 0)
            process_one_block(0, IsFirstBlock{});
        for (int block_idx = 1; block_idx < num_topk_blocks; block_idx ++)
        {
            process_one_block(block_idx, IsOtherBlock{});
        }
    }



    Tensor lse = STAGED_V ? softmax.template normalize_softmax_lse_prefill_4x1<false>(acco_f32, params.sm_scale) : softmax.template normalize_softmax_lse_prefill_4x1_delayed<false>(acco_f32, params.sm_scale);

    //     if (block0())
    // {
    //     printf(" threadIdx.x %d %.3f %.3f %.3f %.3f \n", threadIdx.x, 
    //         acco_f32[0].x,
    //         acco_f32[0].y,
    //         acco_f32[0].z,
    //         acco_f32[0].w
    //     );
    // }
    const index_t row_offset_o = (direct_decode ? batch_idx * static_cast<index_t>(params.s_q * params.h_q * params.d_v) : 0) +
                                 s_q_idx * static_cast<index_t>(params.h_q * params.d_v) + bidh * kBlockM * params.d_v;
    Tensor gO = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.out) + row_offset_o),
                                Shape<Int<kBlockM>, Int<kHeadDimV>>{},
                                make_stride(params.d_v, _1{}));
    const index_t row_offset_lse = (direct_decode ? batch_idx * static_cast<index_t>(params.s_q * params.h_q) : 0) +
                                   s_q_idx * params.h_q + bidh * kBlockM;
    float* gLSE = reinterpret_cast<float *>(params.lse) + row_offset_lse;
    float* gLSEAccum = SPLIT_KV ? params.split_lse_accum + split_batch_idx * params.split_stride_lse_accum_split +
                                      s_q_idx * params.split_stride_lse_accum_s_q + bidh * kBlockM : nullptr;
    float* gOAccum = SPLIT_KV ? params.split_o_accum + split_batch_idx * params.split_stride_o_accum_split +
                                    s_q_idx * params.split_stride_o_accum_s_q + bidh * kBlockM * params.split_stride_o_accum_h_q : nullptr;
    // const index_t row_offset_lse = m_block * params.h_q;
    float* gMax_logits = reinterpret_cast<float *>(params.max_logits) + row_offset_lse;

    float attn_sink_o_scale = 1.0f;
    if constexpr (USE_ATTN_SINK && !SPLIT_KV) {
        float rAttn_sink = __ldg((float*)params.attn_sink + bidh * kBlockM + lane_idx % 16 + warp_idx * 16);
        if (flash::is_positive_infinity(rAttn_sink)) {
            attn_sink_o_scale = 0.0f;
        } else if (!flash::is_positive_infinity(lse(0))) {
            // Stable sigmoid(LSE - sink): never exponentiate a positive value.
            float sink_delta = (lse[0] - rAttn_sink) * CUDART_L2E_F;
            float sink_exp_neg_abs = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
            attn_sink_o_scale = (sink_delta >= 0.0f ? 1.0f : sink_exp_neg_abs)
                / (1.0f + sink_exp_neg_abs);
        }
    }
    auto maybe_apply_attn_sink = [&] (float value) -> float {
        if constexpr (USE_ATTN_SINK) {
            return value * attn_sink_o_scale;
        } else {
            return value;
        }
    };
    
    {
        // store O and gLSE
        // auto rO = flash::convert_type<Element>(acc_o);
        int row, col;
        // const int warpId = tidx / 64;
        // const int laneId = tidx % 64;
        for (int mi = 0; mi < 1; ++mi) {
            row = mi * kBlockM + lane_idx % 16 + warp_idx * 16;
            // if (row < params.h_q) 
            {
                if constexpr (!SPLIT_KV && !DECODE_C_LOAD && D_QK == 512) {
                    __syncthreads();
                    auto* tile = reinterpret_cast<uint32_t*>(q_lds) + 1024 * warp_idx;
                    for (int nbase = 0; nbase < 16; nbase += 4) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int ni = nbase + j;
                            #pragma unroll
                            for (int ei = 0; ei < 4; ++ei) {
                                uint32_t lo = float2bf16(maybe_apply_attn_sink(acco_f32[ni*2][ei]));
                                uint32_t hi = float2bf16(maybe_apply_attn_sink(acco_f32[ni*2+1][ei]));
                                int r = lane_idx % 16;
                                int c = j*16 + ei*4 + lane_idx/16;
                                tile[r*64 + (c ^ ((r & 7)*4))] = lo | (hi << 16);
                            }
                        }
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        #pragma unroll
                        for (int fragment = 0; fragment < 4; ++fragment) {
                            int v = fragment*64 + lane_idx;
                            int r = v/16, c = (v%16)*4;
                            auto data = *reinterpret_cast<__fp16x8_t*>(tile + r*64 + (c ^ ((r & 7)*4)));
                            *reinterpret_cast<__fp16x8_t*>(&gO(warp_idx*16+r, nbase*32+2*c)) = data;
                        }
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    }
                } else {
                for (int ni = 0; ni < 16; ++ni) {
                    if constexpr (SPLIT_KV) {
                        col = (lane_idx / 16) * 2 + ni * 32;
                        for (int ei = 0; ei < 4; ei++)
                        {
                            gOAccum[row * params.split_stride_o_accum_h_q + col] = topk_length == 0 ? 0.0f : acco_f32[ni * 2][ei];
                            gOAccum[row * params.split_stride_o_accum_h_q + col + 1] = topk_length == 0 ? 0.0f : acco_f32[ni * 2 + 1][ei];
                            col += 8;
                        }
                    } else {
                    #if defined(__gfx938__)
                    Bf16_storage res;
                    col = (lane_idx / 16) * 8 + ni * 32 ;
                    res.data_32[0] =  __builtin_hcu_cvt_pk_bf16_f32(0, maybe_apply_attn_sink(acco_f32[ni * 2][0]), 0, maybe_apply_attn_sink(acco_f32[ni * 2 + 1][0]), 0);

                    res.data_32[1] =  __builtin_hcu_cvt_pk_bf16_f32(0, maybe_apply_attn_sink(acco_f32[ni * 2][1]), 0, maybe_apply_attn_sink(acco_f32[ni * 2 + 1][1]), 0);

                    res.data_32[2] =  __builtin_hcu_cvt_pk_bf16_f32(0, maybe_apply_attn_sink(acco_f32[ni * 2][2]), 0, maybe_apply_attn_sink(acco_f32[ni * 2 + 1][2]), 0);

                    res.data_32[3] =  __builtin_hcu_cvt_pk_bf16_f32(0, maybe_apply_attn_sink(acco_f32[ni * 2][3]), 0, maybe_apply_attn_sink(acco_f32[ni * 2 + 1][3]), 0);
                    
                    *(__fp16x8_t*)(&gO(row, col)) = res.data_128;

                    #else
                    col = (lane_idx / 16) * 2 + ni * 32 ;
                    using result_type = hytlass::Array<Element, 2>;
                    for (int ei = 0; ei < 4; ei++)
                    {
                        result_type res;
                        Element e0, e1;
                        e0.storage = float2bf16(maybe_apply_attn_sink(acco_f32[ni * 2][ei]));
                        e1.storage = float2bf16(maybe_apply_attn_sink(acco_f32[ni * 2 + 1][ei]));
                        res[0] = e0;
                        res[1] = e1;
                        // gO(row, col) = res[0];
                        // gO(row, col + 1) = res[1];
                        *(result_type*)(&gO(row, col)) = res;
                        col += 8;
                    }
                    #endif
                    }
                }
                }
                if (lane_idx / 16 == 0)
                {
                    if constexpr (SPLIT_KV) {
                        gLSEAccum[row] = topk_length == 0 ? -INFINITY : lse(mi);
                    } else {
                        gLSE[row] = lse(mi);
                        if constexpr (HAVE_TOPK_LENGTH)
                        {
                            gMax_logits[row] = topk_length == 0 ? -INFINITY : softmax.row_max(mi) * params.sm_scale;
                        }
                        else
                        {
                            gMax_logits[row] = softmax.row_max(mi) * params.sm_scale;
                        }
                    }
                }
            }
        }
    }        
}


template<int D_QK, bool HAVE_TOPK_LENGTH>
__device__ void KernelTemplate<D_QK, HAVE_TOPK_LENGTH>::devfunc(const SparseAttnFwdParams &params) {
    extern __shared__ char smem_[];
    SharedMemoryPlan &plan = *reinterpret_cast<SharedMemoryPlan*>(smem_);

    const int tidx = threadIdx.x;
    static constexpr int kBlockM = B_H;
    static constexpr int kBlockN = B_TOPK;
    static constexpr int kHeadDim = D_QK;
    static constexpr int kHeadDimV = D_V;
    const int warp_idx = tidx / 64;
    const int s_q_idx = blockIdx.x;
    const int bidh = blockIdx.y;
    const int lane_idx = tidx % 64;
    const index_t row_offset_q = s_q_idx * static_cast<index_t>(params.stride_q_s_q) + bidh * kBlockM * params.stride_q_h_q;
    Tensor gQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.q) + row_offset_q),
                                Shape<Int<kBlockM>, Int<kHeadDim>>{},
                                make_stride(params.stride_q_h_q, _1{}));

    const index_t row_offset_k = 0 * params.stride_kv_h_kv; 

    Tensor gK = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.kv) + row_offset_k),
                                Shape<Int<kBlockN>, Int<kHeadDim>>{},
                                make_stride(params.stride_kv_s_kv, _1{}));
    const index_t row_offset_topk = s_q_idx * params.stride_indices_s_q;
    int* gIndices = reinterpret_cast<int *>(params.indices) + row_offset_topk;
    Tensor sQ = make_tensor(make_smem_ptr(plan.smem_q.data()), SmemLayoutQ{});    
    Tensor sV = make_tensor(make_smem_ptr(plan.smem_v.data()), SmemLayoutV{});
    Tensor sK = make_tensor(make_smem_ptr(plan.smem_v.data()), SmemLayoutK{}); 
    Tensor sP = make_tensor(make_smem_ptr(plan.smem_p.data()), SmemLayoutP{});    

    Tensor sVt = make_tensor(sV.data(), SmemLayoutVtransposed{});
    Tensor sVtNoSwizzle = make_tensor(sV.data(), SmemLayoutVtransposedNoSwizzle{});

    Tensor sRow_max_reduce_buffer = make_tensor(make_smem_ptr(plan.smem_row_max.data()), SmemLayoutRow{});  
    Tensor sRow_sum_reduce_buffer = make_tensor(make_smem_ptr(plan.smem_row_sum.data()), SmemLayoutRow{});    

    TiledMMA tiled_mma = TiledMma{}; 
    auto thr_mma = tiled_mma.get_thread_slice(tidx);
    TiledMMA tiled_mma_o = TiledMma_O{}; 
    auto thr_mma_o = tiled_mma_o.get_thread_slice(tidx);

    flash::lds_direct_copy<false, true, true>(gQ, sQ, 0, params.stride_q_h_q, params.h_q - bidh * kBlockM);                                                            
    flash::lds_direct_copy<false, true, true>(gQ, sQ, 1, params.stride_q_h_q, params.h_q - bidh * kBlockM);                                                            
    flash::lds_direct_copy<false, true, true>(gQ, sQ, 2, params.stride_q_h_q, params.h_q - bidh * kBlockM);                                                            
    flash::lds_direct_copy<false, true, true>(gQ, sQ, 3, params.stride_q_h_q, params.h_q - bidh * kBlockM); 
    if constexpr (D_QK == 576)
    {
        flash::lds_direct_copy<false, false, true>(gQ, sQ, 4, params.stride_q_h_q, params.h_q - bidh * kBlockM);                                                            
    }                                                           
    
    auto smem_tiled_copy_Q = make_tiled_copy_A(Copy_Atom<DefaultCopy, Element>{}, tiled_mma);                                                               
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
    Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);                                                               
    Tensor tSrQ = thr_mma.partition_fragment_A(sQ);
    Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);

    // asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");
    if constexpr (D_QK == 576)
    {
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(4) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 0), tSrQ_copy_view(_, _, 0));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 1), tSrQ_copy_view(_, _, 1));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 2), tSrQ_copy_view(_, _, 2));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 3), tSrQ_copy_view(_, _, 3));
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 4), tSrQ_copy_view(_, _, 4));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 5), tSrQ_copy_view(_, _, 5));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 6), tSrQ_copy_view(_, _, 6));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 7), tSrQ_copy_view(_, _, 7));
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 8), tSrQ_copy_view(_, _, 8));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 9), tSrQ_copy_view(_, _, 9));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 10), tSrQ_copy_view(_, _, 10));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 11), tSrQ_copy_view(_, _, 11));
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 12), tSrQ_copy_view(_, _, 12));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 13), tSrQ_copy_view(_, _, 13));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 14), tSrQ_copy_view(_, _, 14));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 15), tSrQ_copy_view(_, _, 15));
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 16), tSrQ_copy_view(_, _, 16));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 17), tSrQ_copy_view(_, _, 17));
    }
    else
    {
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 0), tSrQ_copy_view(_, _, 0));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 1), tSrQ_copy_view(_, _, 1));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 2), tSrQ_copy_view(_, _, 2));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 3), tSrQ_copy_view(_, _, 3));
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 4), tSrQ_copy_view(_, _, 4));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 5), tSrQ_copy_view(_, _, 5));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 6), tSrQ_copy_view(_, _, 6));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 7), tSrQ_copy_view(_, _, 7));
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 8), tSrQ_copy_view(_, _, 8));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 9), tSrQ_copy_view(_, _, 9));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 10), tSrQ_copy_view(_, _, 10));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 11), tSrQ_copy_view(_, _, 11));
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 12), tSrQ_copy_view(_, _, 12));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 13), tSrQ_copy_view(_, _, 13));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 14), tSrQ_copy_view(_, _, 14));
        hute::copy(smem_tiled_copy_Q, tSsQ(_, _, 15), tSrQ_copy_view(_, _, 15));
    }


    __syncthreads();

    const int topk_length = HAVE_TOPK_LENGTH ? __ldg(params.topk_length + s_q_idx) : params.topk;
    const int num_topk_blocks = HAVE_TOPK_LENGTH ? ku::ceil_div(topk_length, (int)B_TOPK) : (int)((unsigned int)params.topk/(unsigned int)B_TOPK);

    auto smem_tiled_copy_K = make_tiled_copy_B(Copy_Atom<DefaultCopy, Element>{}, tiled_mma);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    Tensor tSsK = smem_thr_copy_K.partition_S(sK);
    Tensor tSrK  = thr_mma.partition_fragment_B(sK); 
    Tensor tSrK_copy_view = smem_thr_copy_K.retile_D(tSrK);
    Tensor tSrK_smem  = thr_mma.partition_fragment_B(gK); 

    auto smem_tiled_copy_V = make_tiled_copy_B(Copy_Atom<flash_mla::hytlass_ext::GFX928_DS_READ_DS_M32x16_B16, Element>{}, tiled_mma_o);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);
    Tensor tOrVt  = thr_mma_o.partition_fragment_B(sVtNoSwizzle);  
    Tensor tOrVt_copy_view = smem_thr_copy_V.retile_D(tOrVt);


    Tensor acc_o = partition_fragment_C(tiled_mma_o, Shape<Int<kBlockM>, Int<kHeadDimV>>{});
    clear(acc_o);
    flash::Softmax<size<1>(acc_o)> softmax;
    auto calc_row_and_col = [&](const int block_idx) -> std::tuple<int, int> {
        // 计算swizzle后的全局显存访存地址
        int virtual_row = lane_idx / 8;
        int virtual_col = lane_idx % 8;
        int swizzle_col = virtual_row ^ virtual_col;
        int row = lane_idx / 4;
        row = (row >= 8 ) ^ row;
        int col = swizzle_col % 4;
        int warp_id = tidx / 64;
        int row_offset = block_idx * kBlockN + row +  (warp_idx * 16) ;
        // row_offset = row_offset < params.topk ? gIndices[row_offset] : -1;
        row_offset = gIndices[row_offset];
        return {row_offset, col};
    };

    for (int block_idx = 0; block_idx < num_topk_blocks; block_idx++)
    {
        Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{}); 
        clear(acc_s);
        auto [row_offset, col] = calc_row_and_col(block_idx);
        if constexpr (D_QK == 576)
        {
            for (int i = 16; i < 18; i++)
            {
                flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, i, params.stride_kv_s_kv, params.s_kv);
            }

            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(1) \n s_barrier"); 
            __builtin_amdgcn_sched_barrier(0);
            hute::copy(smem_tiled_copy_K, tSsK(_, _, 0), tSrK_copy_view(_, _, 0));
            hute::gemm(tiled_mma, tSrQ(_, _, 0 + 16), tSrK(_, _, 0), acc_s);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0) \n s_barrier"); 
            __builtin_amdgcn_sched_barrier(0);
            flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 0, params.stride_kv_s_kv, params.s_kv);
            hute::copy(smem_tiled_copy_K, tSsK(_, _, 1), tSrK_copy_view(_, _, 1));
            hute::gemm(tiled_mma, tSrQ(_, _, 1 + 16), tSrK(_, _, 1), acc_s);
        }
        else
        {
            flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 0, params.stride_kv_s_kv, params.s_kv);
        }


        for (int i = 1; i < 4; i++) {
            flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, i, params.stride_kv_s_kv, params.s_kv);
        }

        int k_idx = 0;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        
        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);

        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        
        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 0>(tOsVt, tOrVt_copy_view);
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);

        flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 4, params.stride_kv_s_kv, params.s_kv);
        flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 5, params.stride_kv_s_kv, params.s_kv);
        flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 6, params.stride_kv_s_kv, params.s_kv);
        flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 7, params.stride_kv_s_kv, params.s_kv);

        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        
        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);

        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        
        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 1>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 1>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 1>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 1>(tOsVt, tOrVt_copy_view);
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);

        flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 8, params.stride_kv_s_kv, params.s_kv);
        flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 9, params.stride_kv_s_kv, params.s_kv);
        flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 10, params.stride_kv_s_kv, params.s_kv);
        flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 11, params.stride_kv_s_kv, params.s_kv);

        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        
        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);

        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        
        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 2>(tOsVt, tOrVt_copy_view);
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);

        flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 12, params.stride_kv_s_kv, params.s_kv);
        flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 13, params.stride_kv_s_kv, params.s_kv);
        flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 14, params.stride_kv_s_kv, params.s_kv);
        flash::lds_direct_copy_for_prefill_sparse_mla<true, false, false>(gK, sK, row_offset, col, 15, params.stride_kv_s_kv, params.s_kv);

        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);

        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        
        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);

        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);

        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);

        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        
        k_idx++;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);

        hute::copy(smem_tiled_copy_K, tSsK(_, _, k_idx % 4), tSrK_copy_view(_, _, k_idx));
        hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);

        // if (block0())
        // {
        //     printf(" %.2f %.2f %.2f \n ", acc_s(0), acc_s(1), acc_s(2));
        // }
        Tensor cS = make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
        Tensor tScS = thr_mma.partition_C(cS);
        auto is_valid_token = [&](const int idx) -> bool {
            int offs = int(get<1>(tScS(idx))) + block_idx * kBlockN;
            int t = gIndices[offs];
            bool is_cur_token_valid = t >= 0 && t < params.s_kv;
            if constexpr (HAVE_TOPK_LENGTH) {
                is_cur_token_valid = is_cur_token_valid && (offs < topk_length);
            }
            return is_cur_token_valid;
        };

        {
            for (int i = 0; i < size(acc_s); ++i) {
                // idx = idx < params.topk ? gIndices[idx] : -1;
                if (!is_valid_token(i)) acc_s(i) = -INFINITY;
            }
        }

        block_idx == 0 ?
            softmax.template softmax_rescale_o_prefill</*Is_first=*/true, /*Check_inf=*//*Is_local=*/false>(acc_s, acc_o, sRow_max_reduce_buffer, params.sm_scale_div_log2):
            softmax.template softmax_rescale_o_prefill</*Is_first=*/false, /*Check_inf=*//*Is_local=*/false>(acc_s, acc_o, sRow_max_reduce_buffer, params.sm_scale_div_log2);
        // if (block0())
        // {
        //     printf(" %.2f %.2f %.2f %.2f %.2f %.2f \n ", acc_s(0), acc_s(1), acc_s(2), acc_s(3), softmax.row_max(0), params.sm_scale_div_log2);
        // }

        Tensor rP = flash::convert_type<Element>(acc_s);
        Tensor tOrP = flash::convert_layout_acc_Aregs(tiled_mma, tiled_mma_o, rP, sP);
        
        {

            flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 3>(tOsVt, tOrVt_copy_view);
            
            
            
            // __ds_read_m32x16_row_col<0, 0>(tOsVt, tOrVt_copy_view);
            // __ds_read_m32x16_row_col<1, 0>(tOsVt, tOrVt_copy_view);
            // __ds_read_m32x16_row_col<2, 0>(tOsVt, tOrVt_copy_view);

            // __ds_read_m32x16_row_col<0, 1>(tOsVt, tOrVt_copy_view);
            // __ds_read_m32x16_row_col<1, 1>(tOsVt, tOrVt_copy_view);
            // __ds_read_m32x16_row_col<2, 1>(tOsVt, tOrVt_copy_view);
            hute::gemm(tiled_mma_o, tOrP(_, _, 0), tOrVt(_, _, 0), acc_o);
            flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 3>(tOsVt, tOrVt_copy_view);
            hute::gemm(tiled_mma_o, tOrP(_, _, 1), tOrVt(_, _, 1), acc_o);
            // __ds_read_m32x16_row_col<0, 2>(tOsVt, tOrVt_copy_view);
            // __ds_read_m32x16_row_col<1, 2>(tOsVt, tOrVt_copy_view);
            // __ds_read_m32x16_row_col<2, 2>(tOsVt, tOrVt_copy_view);
            
            
            // __ds_read_m32x16_row_col<0, 3>(tOsVt, tOrVt_copy_view);
            // __ds_read_m32x16_row_col<1, 3>(tOsVt, tOrVt_copy_view);
            // __ds_read_m32x16_row_col<2, 3>(tOsVt, tOrVt_copy_view);
            
            flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 3>(tOsVt, tOrVt_copy_view);
            hute::gemm(tiled_mma_o, tOrP(_, _, 2), tOrVt(_, _, 2), acc_o);
            flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 3>(tOsVt, tOrVt_copy_view);
            hute::gemm(tiled_mma_o, tOrP(_, _, 3), tOrVt(_, _, 3), acc_o);

            // for (int i = 0; i < size(tOrP); i++)
            // {
            //     tOrP(i) = Element(1.0f);
            // }
            // cute::copy(smem_tiled_copy_V, tOsVt(_, 0, 0), tOrVt_copy_view(_, 0, 0));
            // for (int i = 0; i < 4; i++) {
            //     cute::copy(smem_tiled_copy_V, tOsVt(_, _, i), tOrVt_copy_view(_, _, i));
                
            //     // if (tOrVt(_, _, i) )

            //     cute::gemm(tiled_mma_o, tOrP(_, _, i), tOrVt(_, _, i), acc_o);
            // }

            // for (int i = 0; i < 8 * 2 * 16; i++)
            // {

            // }

            // asm volatile("s_barrier"); 
            
            // if (thread0()) {
            //     for (int i = 0; i < 64; i++) {
            //         for (int j = 0; j < 512; j++) {
            //             printf(" %.2f  ", float(sK(i, j)));
            //         }
            //         printf("\n");
            //     }
            // }

            //             if (block0())
            // {
            //     print("tidx %d acc_s %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f \n", 
            //         tidx,  acc_o(0), acc_o(1), acc_o(2), acc_o(3), 
            //         acc_o(4), acc_o(5), acc_o(6), acc_o(7),     
            //         acc_o(8), acc_o(9), acc_o(10), acc_o(11), 
            //         acc_o(12), acc_o(13), acc_o(14), acc_o(15)
            //     );
            // }
        }
        // asm volatile("s_barrier\n\t");
    }

    Tensor lse = softmax.template normalize_softmax_lse_prefill<false>(acc_o, sRow_sum_reduce_buffer, params.sm_scale);
    const index_t row_offset_o = s_q_idx * static_cast<index_t>(params.h_q * params.d_v) + bidh * kBlockM * params.d_v;
    Tensor gO = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.out) + row_offset_o),
                                Shape<Int<kBlockM>, Int<kHeadDimV>>{},
                                make_stride(params.d_v, _1{}));
    // lse = torch::empty({s_q, h_q}, opts.dtype(torch::kFloat));
    const index_t row_offset_lse = s_q_idx * params.h_q + bidh * kBlockM;
    float* gLSE = reinterpret_cast<float *>(params.lse) + row_offset_lse;
    // const index_t row_offset_lse = m_block * params.h_q;
    float* gMax_logits = reinterpret_cast<float *>(params.max_logits) + row_offset_lse;
    
    if (params.attn_sink != nullptr) {
        float rAttn_sink = __ldg((float*)params.attn_sink + bidh * kBlockM + lane_idx % 16); 
        if (flash::is_positive_infinity(rAttn_sink))
        {
            for (int i = 0; i < size(acc_o); i++)
            {
                acc_o(i) = 0.0f;
            } 
        }
        else
        {
            if (!flash::is_positive_infinity(lse(0)))
            {
                // Stable sigmoid(LSE - sink): never exponentiate a positive value.
                float sink_delta = (lse[0] - rAttn_sink) * CUDART_L2E_F;
                float sink_exp_neg_abs = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
                float o_scale = (sink_delta >= 0.0f ? 1.0f : sink_exp_neg_abs)
                    / (1.0f + sink_exp_neg_abs);
                for (int i = 0; i < size(acc_o); i++)
                {
                    acc_o(i) *= o_scale;
                }
            }
        }
    }
            //                 if (block0())
            // {
            //     print("tidx %d acc_s %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f \n", 
            //         tidx,  acc_o(0), acc_o(1), acc_o(2), acc_o(3), 
            //         acc_o(4), acc_o(5), acc_o(6), acc_o(7),     
            //         acc_o(8), acc_o(9), acc_o(10), acc_o(11), 
            //         acc_o(12), acc_o(13), acc_o(14), acc_o(15)
            //     );
            // }


    {
        // store O and gLSE
        // auto rO = flash::convert_type<Element>(acc_o);
        auto float2bf16 = [] (float s) -> uint16_t {
            uint32_t x32 = reinterpret_cast<uint32_t const &>(s);
            #ifndef FLASH_MLA_BF16_TYPE
            #define FLASH_MLA_BF16_TYPE 0
            #endif
            #if FLASH_MLA_BF16_TYPE == 1
            x32 += 0x8000u;
            #endif
            return uint16_t(x32 >> 16);
        };

        int row, col;
        const int warpId = tidx / 64;
        const int laneId = tidx % 64;
        for (int mi = 0; mi < size<1>(acc_o); ++mi) {
            row = mi * kBlockM + laneId % 16;
            if (row < params.h_q) {
                for (int ni = 0; ni < size<2>(acc_o); ++ni) {
                    col = (laneId / 16) * 2 + ni * 128 + warpId * 32 ;
                    
                    using result_type = hytlass::Array<Element, 2>;
                    for (int ei = 0; ei < 4; ei++)
                    {
                        #if defined(__gfx938__)
                        auto d =  __builtin_hcu_cvt_pk_bf16_f32(0, acc_o(ei, mi, ni), 0, acc_o(ei + 4, mi, ni), 0);
                        auto res = reinterpret_cast<result_type const &>(d);
                        #else
                        result_type res;
                        Element e0, e1;
                        e0.storage = float2bf16(acc_o(ei, mi, ni));
                        e1.storage = float2bf16(acc_o(ei + 4, mi, ni));
                        res[0] = e0;
                        res[1] = e1;
                        #endif
                        // gO(row, col) = res[0];
                        // gO(row, col + 1) = res[1];
                        *(result_type*)(&gO(row, col)) = res;
                        col += 8;
                    }

                    // gO(row, col) = rO(0, mi, ni);
                    // gO(row, col + 1) = rO(1, mi, ni);
                    // col += 8;
                    // gO(row, col) = rO(2, mi, ni);
                    // gO(row, col + 1) = rO(3, mi, ni);
                    // col += 8;
                    // gO(row, col) = rO(4, mi, ni);
                    // gO(row, col + 1) = rO(5, mi, ni);
                    // col += 8;
                    // gO(row, col) = rO(6, mi, ni);
                    // gO(row, col + 1) = rO(7, mi, ni);
                    // gO(row, col) = rO(0, mi, ni);
                    // gO(row, col + 1) = rO(4, mi, ni);
                    // col += 8;
                    // gO(row, col) = rO(1, mi, ni);
                    // gO(row, col + 1) = rO(5, mi, ni);
                    // col += 8;
                    // gO(row, col) = rO(2, mi, ni);
                    // gO(row, col + 1) = rO(6, mi, ni);
                    // col += 8;
                    // gO(row, col) = rO(3, mi, ni);
                    // gO(row, col + 1) = rO(7, mi, ni);
                    // for (int ei = 0; ei < size<0>(acc_o); ei += 2) {
                    //     gO(row, col) = rO(ei, mi, ni);
                    //     col += 4;
                    // }
                }
                if (tidx / 16 == 0)
                {
                    gLSE[row] = lse(mi);
                    gMax_logits[row] = topk_length == 0 ? -INFINITY : softmax.row_max(mi) * params.sm_scale;
                }
            }
        }
    }


}

template<typename Kernel>
__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1)
sparse_attn_fwd_kernel(const SparseAttnFwdParams params) {
#if defined(__gfx936__) || defined(__gfx938__)
    Kernel::devfunc(params);
#endif
}

template<int D_QK, bool HAVE_TOPK_LENGTH>
void KernelTemplate<D_QK, HAVE_TOPK_LENGTH>::run(const SparseAttnFwdParams &params) {
    KU_ASSERT(params.h_kv == 1);
    KU_ASSERT(params.topk % (2*B_TOPK) == 0);   // To save some boundry checkings
    KU_ASSERT(params.topk > 0);
    // KU_ASSERT(params.h_q % B_H == 0);
    auto kernel = &sparse_attn_fwd_kernel<KernelTemplate<D_QK, HAVE_TOPK_LENGTH>>;
    constexpr size_t smem_size = 16384 + 4096; // 做了lds复用
    dim3 grid(params.s_q, (params.h_q + B_H - 1) / B_H, 1);
    kernel<<<grid, NUM_THREADS, smem_size, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
}

template<int D_QK, bool HAVE_TOPK_LENGTH, bool IS_TOPK_2048, bool USE_ATTN_SINK, bool CACHE_INDICES_IN_LDS, bool SPLIT_KV, bool DECODE_C_LOAD, bool EARLY_V, bool PREFETCH_NEXT_K, bool STAGE_FIRST_V, bool SHARED_LAYOUT>
void KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, IS_TOPK_2048, USE_ATTN_SINK, CACHE_INDICES_IN_LDS, SPLIT_KV, DECODE_C_LOAD, EARLY_V, PREFETCH_NEXT_K, STAGE_FIRST_V, SHARED_LAYOUT>::run(const SparseAttnFwdParams &params) {
    KU_ASSERT(params.h_kv == 1);
    // KU_ASSERT(params.topk % (2*B_TOPK) == 0);   // To save some boundry checkings
    KU_ASSERT(params.topk > 0);
    // KU_ASSERT(params.h_q % B_H == 0);
    auto kernel = &sparse_attn_fwd_kernel<KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, IS_TOPK_2048, USE_ATTN_SINK, CACHE_INDICES_IN_LDS, SPLIT_KV, DECODE_C_LOAD, EARLY_V, PREFETCH_NEXT_K, STAGE_FIRST_V, SHARED_LAYOUT>>;
    constexpr size_t smem_size = 16384 + 4096; // 做了lds复用
    dim3 grid((params.h_q + B_H - 1) / B_H, params.s_q,
              SPLIT_KV ? params.split_b * params.split_num_splits : (params.split_b > 0 ? params.split_b : 1));
    kernel<<<grid, NUM_THREADS, smem_size, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
}


template<bool HAVE_TOPK_LENGTH, bool USE_ATTN_SINK, bool SORT_INDICES>
__device__ void KernelTemplate_KV32_SinglePass<HAVE_TOPK_LENGTH, USE_ATTN_SINK, SORT_INDICES>::devfunc(const SparseAttnFwdParams &params) {
    const int tidx = threadIdx.x;
    const int warp_idx = __builtin_amdgcn_readfirstlane(tidx / 64);
    const int lane_idx = tidx % 64;
    const int s_q_idx = blockIdx.y;
    const int bidh = blockIdx.x;

    extern __shared__ Element smem[];
    Element* kv_lds = smem; // 32768 bytes = 16384 bf16

    const index_t row_offset_q = s_q_idx * static_cast<index_t>(params.stride_q_s_q) + bidh * 64 * params.stride_q_h_q;
    Tensor gQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.q) + row_offset_q),
                            Shape<Int<64>, Int<512>>{}, make_stride(params.stride_q_h_q, _1{}));
    const int* gIndices = reinterpret_cast<const int *>(params.indices) + s_q_idx * static_cast<index_t>(params.stride_indices_s_q);

    typedef __bf16 __fp16x8_t __attribute__((ext_vector_type(8)));
    typedef __bf16 __fp16x4_t __attribute__((ext_vector_type(4)));
    typedef __bf16 __fp16x2_t __attribute__((ext_vector_type(2)));
    union Bf16_storage {
        __fp16x8_t data_128;
        __fp16x4_t data_64[2];
        __fp16x2_t data_32[4];
        uint16_t data_array[8];
    };
    union Bf16_storage_x4 {
        __fp16x4_t data_64;
        __fp16x2_t data_32[2];
        uint16_t data[4];
    };

    const int topk_length = HAVE_TOPK_LENGTH ? __ldg(params.topk_length + s_q_idx) : params.topk;
    const int eff_topk = topk_length < params.topk ? topk_length : params.topk;

    struct PtrWrapper { uint32_t former; uint32_t latter; };
    PtrWrapper glob_ptr_q;
    *(uint64_t*)&glob_ptr_q = reinterpret_cast<uint64_t>(gQ.data().get());
    glob_ptr_q.latter |= ((params.stride_q_h_q * 2) << 16);
    glob_ptr_q.latter |= 0x40000000;
    uint32x4_t global_addr_q = {glob_ptr_q.former, glob_ptr_q.latter, 64, 0x00020000};

    PtrWrapper glob_ptr_k;
    *(uint64_t*)&glob_ptr_k = reinterpret_cast<uint64_t>(params.kv);
    glob_ptr_k.latter |= ((params.stride_kv_s_kv * 2) << 16);
    glob_ptr_k.latter |= 0x40000000;
    uint32x4_t global_addr_k = {glob_ptr_k.former, glob_ptr_k.latter, static_cast<uint32_t>(params.s_kv), 0x00020000};

    // Issue Q[64, 512] register loads FIRST so they overlap with prologue / optional sort
    Bf16_storage q_reg[16];
    {
        const int q_row = (lane_idx % 16) + warp_idx * 16;
        const int q_col_bytes = (lane_idx / 16) * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            q_reg[i].data_128 = __builtin_amdgcn_buffer_load_dwordx4(global_addr_q, q_row, q_col_bytes + i * 64, false, false);
        }
    }

    // Producer coordinates: conflict-free swiz(phys_r) = ((phys_r >> 3) & 1) | (((phys_r >> 1) & 1) << 1)
    const int w_rg = warp_idx >> 1;
    const int w_half = warp_idx & 1;
    const int phys_r = lane_idx >> 2;
    const int logical_r_in_32 = (phys_r ^ ((phys_r >> 2) & 1)) + (w_rg << 4);
    const int prod_swiz = ((phys_r >> 3) & 1) | (((phys_r >> 1) & 1) << 1);
    const int k_col_offset_bytes = ((lane_idx & 3) ^ prod_swiz) << 4;
    const int lds_wave_base = static_cast<int>(reinterpret_cast<size_t>(kv_lds)) + (w_rg << 12) + (w_half << 10);

    // Consumer 1 (QK) coordinates: 0% LDS bank conflict!
    const int t = lane_idx & 15;
    const int g = lane_idx >> 4;
    const int rg = t >> 3;
    const int rq = t & 3;
    const int pair_hi = (t >> 2) & 1;
    const int swiz_col = (g ^ ((rq >> 1) | (pair_hi << 1))) << 3;
    const int qk_base = (rg << 11) + (rq << 7) + (pair_hi << 6) + swiz_col;
    Element* const qk_even = kv_lds + qk_base + ((rq & 1) << 5);
    Element* const qk_odd  = kv_lds + qk_base + (((rq & 1) ^ 1) << 5);

    // Consumer 2 (PV) coordinates: unified for KG=0 and KG=1, 0% LDS bank conflict!
    const int pv_r = (lane_idx >> 2) ^ ((lane_idx >> 4) & 1);
    const int pv_g = (lane_idx & 3) ^ ((lane_idx >> 5) & 1) ^ (((lane_idx >> 3) & 1) << 1);
    const int pv_ptr = static_cast<int>(reinterpret_cast<size_t>(kv_lds + (pv_r << 5) + (pv_g << 3)));

    int valid_count = eff_topk;
    int my_idx[5];
    if constexpr (SORT_INDICES) {
        // 3-barrier 64-bucket LDS coarse radix partition + invalid compaction (overlapped with Q loads!)
        uint32_t* sHist = reinterpret_cast<uint32_t*>(kv_lds);
        int* sIdx = reinterpret_cast<int*>(sHist + 128);
        if (tidx < 64) sHist[tidx] = 0u;
        __syncthreads();

        const int kv_bits = (params.s_kv > 1) ? (32 - __clz(params.s_kv - 1)) : 1;
        const int shift = (kv_bits > 6) ? (kv_bits - 6) : 0;

        int local_idx[3];
        int local_bkt[3];
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int pos = tidx + (p << 8);
            int v = -1;
            int b = -1;
            if (pos < eff_topk) {
                int raw = __ldg(gIndices + pos);
                if (raw >= 0 && raw < params.s_kv) {
                    v = raw;
                    b = raw >> shift;
                    if (b > 63) b = 63;
                    atomicAdd(&sHist[b], 1u);
                }
            }
            local_idx[p] = v;
            local_bkt[p] = b;
        }
        __syncthreads();

        if (warp_idx == 0) {
            uint32_t cnt = sHist[lane_idx];
            uint32_t sum = cnt;
            #pragma unroll
            for (int off = 1; off < 64; off <<= 1) {
                uint32_t n = __shfl_up(sum, off);
                if (lane_idx >= off) sum += n;
            }
            sHist[lane_idx] = sum - cnt;
            if (lane_idx == 63) sHist[64] = sum;
        }
        __syncthreads();

        valid_count = static_cast<int>(sHist[64]);
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int b = local_bkt[p];
            if (b >= 0) {
                uint32_t dst = atomicAdd(&sHist[b], 1u);
                sIdx[dst] = local_idx[p];
            }
        }
        __syncthreads();

        const int lane_q = lane_idx & 3;
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            int pos = ((m * 4 + lane_q) << 5) + logical_r_in_32;
            my_idx[m] = (pos < valid_count) ? sIdx[pos] : params.s_kv;
        }
        __syncthreads();
    }

    const int num_topk_blocks = valid_count > 0 ? ((valid_count + 31) >> 5) : 0;

    v4f acco_f32[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        acco_f32[i] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    auto resolve_kv_row = [&](int block_idx) -> int {
        if constexpr (SORT_INDICES) {
            int m = block_idx >> 2;
            int val = (m == 0) ? my_idx[0] : (m == 1) ? my_idx[1] : (m == 2) ? my_idx[2] : (m == 3) ? my_idx[3] : my_idx[4];
            int src_lane = (lane_idx & ~3) | (block_idx & 3);
            return __shfl(val, src_lane);
        } else {
            const int pos = (block_idx << 5) + logical_r_in_32;
            if (pos >= eff_topk) return params.s_kv;
            int idx = __ldg(gIndices + pos);
            return (idx >= 0 && idx < params.s_kv) ? idx : params.s_kv;
        }
    };

    auto load_kv32 = [&]<int STEP>(int row_offset) {
        constexpr int panel = STEP >> 1;
        constexpr int c_pair = STEP & 1;
        const int k_chunk = (STEP << 1) + w_half;
        const int ldsAddrPerWave = __builtin_amdgcn_readfirstlane(lds_wave_base + (panel << 13) + (c_pair << 11));
        typedef uint32_t uint32x2_t __attribute__((ext_vector_type(2)));
        uint32x2_t index_offset;
        index_offset[0] = static_cast<uint32_t>(row_offset);
        index_offset[1] = static_cast<uint32_t>(k_col_offset_bytes);
        const int offset_s = __builtin_amdgcn_readfirstlane(k_chunk << 6);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile(
            "s_mov_b32 m0, %1 \n\t"
            "s_nop 0 \n\t"
            "buffer_load_dwordx4 %0, %2, %3 , idxen offen offset:0, lds \n"
            :: "v"(index_offset), "s"(ldsAddrPerWave), "s"(global_addr_k), "s"(offset_s)
            : "memory"
        );
        __builtin_amdgcn_sched_barrier(0);
    };

    auto float2bf16 = [](float s) -> uint16_t {
        uint32_t x32 = reinterpret_cast<uint32_t const &>(s);
        #ifndef FLASH_MLA_BF16_TYPE
        #define FLASH_MLA_BF16_TYPE 0
        #endif
        #if FLASH_MLA_BF16_TYPE == 1
        x32 += 0x8000u;
        #endif
        return uint16_t(x32 >> 16);
    };

    flash::Softmax<1> softmax;
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    __syncthreads();

    int cur_kv_row = (num_topk_blocks > 0) ? resolve_kv_row(0) : params.s_kv;
    if (num_topk_blocks > 0) {
        if constexpr (!SORT_INDICES) {
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        }
        load_kv32.template operator()<0>(cur_kv_row);
        load_kv32.template operator()<1>(cur_kv_row);
        load_kv32.template operator()<2>(cur_kv_row);
        load_kv32.template operator()<3>(cur_kv_row);
    }

    auto process_block = [&]<bool IS_FIRST>(int block_idx) {
        v4f accs_f32[2];
        accs_f32[0] = {0.0f, 0.0f, 0.0f, 0.0f};
        accs_f32[1] = {0.0f, 0.0f, 0.0f, 0.0f};

        // Software-pipelined QK panel: overlap LDS ds_read_b128 of C+1 with MMAC of C!
        auto qk_panel = [&]<int PANEL>() {
            constexpr int C0 = PANEL * 4;
            constexpr int p_off = PANEL << 12;
            Bf16_storage k0_a, k1_a, k0_b, k1_b;
            k0_a.data_128 = *reinterpret_cast<__fp16x8_t*>(qk_even + p_off + 0);
            k1_a.data_128 = *reinterpret_cast<__fp16x8_t*>(qk_odd  + p_off + 0);

            k0_b.data_128 = *reinterpret_cast<__fp16x8_t*>(qk_even + p_off + 512);
            k1_b.data_128 = *reinterpret_cast<__fp16x8_t*>(qk_odd  + p_off + 512);
            accs_f32[0] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+0].data_64[0], k0_a.data_64[0], accs_f32[0]);
            accs_f32[1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+0].data_64[0], k1_a.data_64[0], accs_f32[1]);
            accs_f32[0] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+0].data_64[1], k0_a.data_64[1], accs_f32[0]);
            accs_f32[1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+0].data_64[1], k1_a.data_64[1], accs_f32[1]);

            k0_a.data_128 = *reinterpret_cast<__fp16x8_t*>(qk_even + p_off + 1024);
            k1_a.data_128 = *reinterpret_cast<__fp16x8_t*>(qk_odd  + p_off + 1024);
            accs_f32[0] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+1].data_64[0], k0_b.data_64[0], accs_f32[0]);
            accs_f32[1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+1].data_64[0], k1_b.data_64[0], accs_f32[1]);
            accs_f32[0] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+1].data_64[1], k0_b.data_64[1], accs_f32[0]);
            accs_f32[1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+1].data_64[1], k1_b.data_64[1], accs_f32[1]);

            k0_b.data_128 = *reinterpret_cast<__fp16x8_t*>(qk_even + p_off + 1536);
            k1_b.data_128 = *reinterpret_cast<__fp16x8_t*>(qk_odd  + p_off + 1536);
            accs_f32[0] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+2].data_64[0], k0_a.data_64[0], accs_f32[0]);
            accs_f32[1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+2].data_64[0], k1_a.data_64[0], accs_f32[1]);
            accs_f32[0] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+2].data_64[1], k0_a.data_64[1], accs_f32[0]);
            accs_f32[1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+2].data_64[1], k1_a.data_64[1], accs_f32[1]);

            accs_f32[0] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+3].data_64[0], k0_b.data_64[0], accs_f32[0]);
            accs_f32[1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+3].data_64[0], k1_b.data_64[0], accs_f32[1]);
            accs_f32[0] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+3].data_64[1], k0_b.data_64[1], accs_f32[0]);
            accs_f32[1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[C0+3].data_64[1], k1_b.data_64[1], accs_f32[1]);
        };

        // Barrier 1: panels 0,1 (steps 0..3) visible AND panels 2,3 free from prev PV!
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0) vmcnt(0)\n\t s_barrier\n\t" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        load_kv32.template operator()<4>(cur_kv_row);
        load_kv32.template operator()<5>(cur_kv_row);
        load_kv32.template operator()<6>(cur_kv_row);
        load_kv32.template operator()<7>(cur_kv_row);
        qk_panel.template operator()<0>();
        qk_panel.template operator()<1>();

        // Barrier 2: panels 2,3 (steps 4..7) visible!
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0)\n\t s_barrier\n\t" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        qk_panel.template operator()<2>();
        qk_panel.template operator()<3>();

        const bool has_next = (block_idx + 1 < num_topk_blocks);
        int next_kv_row = params.s_kv;
        if (has_next) {
            next_kv_row = resolve_kv_row(block_idx + 1);
        }

        Tensor scores = make_tensor<float>(Shape<_1, _8>{});
        if constexpr (SORT_INDICES) {
            const int rem = valid_count - (block_idx << 5);
            if (rem >= 32) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    scores(0, i) = accs_f32[i & 1][i >> 1];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok_in_tile = ((i >> 2) << 4) + (g << 2) + (i & 3);
                    scores(0, i) = (tok_in_tile < rem) ? accs_f32[i & 1][i >> 1] : -INFINITY;
                }
            }
        } else {
            const int tile_base = block_idx << 5;
            bool lane_tok_valid = true;
            if (lane_idx < 32) {
                const int pos = tile_base + lane_idx;
                if (pos >= eff_topk) {
                    lane_tok_valid = false;
                } else {
                    const int idx = __ldg(gIndices + pos);
                    lane_tok_valid = (idx >= 0 && idx < params.s_kv);
                }
            }
            const uint64_t valid_mask = __ballot(lane_tok_valid);
            if (valid_mask == 0xffffffffffffffffULL) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    scores(0, i) = accs_f32[i & 1][i >> 1];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok_in_tile = ((i >> 2) << 4) + (g << 2) + (i & 3);
                    const bool ok = ((valid_mask >> tok_in_tile) & 1ULL) != 0ULL;
                    scores(0, i) = ok ? accs_f32[i & 1][i >> 1] : -INFINITY;
                }
            }
        }

        constexpr float kRescaleThresLog2 = 6.0f * 1.4426950408889634f;
        softmax.template softmax_rescale_o_prefill_4x1_delayed<IS_FIRST, true>(scores, acco_f32, params.sm_scale_div_log2, kRescaleThresLog2);

        Bf16_storage_x4 p[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            p[i].data[0] = float2bf16(scores(0, i * 4 + 0));
            p[i].data[1] = float2bf16(scores(0, i * 4 + 1));
            p[i].data[2] = float2bf16(scores(0, i * 4 + 2));
            p[i].data[3] = float2bf16(scores(0, i * 4 + 3));
        }

        // Software-pipelined PV panel: issue 2 ds_read_m32x16f16_alt ahead of MMAC!
        auto pv_panel = [&]<int PANEL>() {
            constexpr int B0 = PANEL << 13;
            constexpr int B1 = B0 + 4096;
            constexpr int CG0 = PANEL << 2;
            auto* lds_p = reinterpret_cast<__attribute__((address_space(3))) __fp16*>(pv_ptr);
            Bf16_storage va, vb;

            va.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, B0 + 0);
            vb.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, B0 + 1024);
            acco_f32[(CG0+0)*2]   = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[0].data_64, va.data_64[0], acco_f32[(CG0+0)*2]);
            acco_f32[(CG0+0)*2+1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[0].data_64, va.data_64[1], acco_f32[(CG0+0)*2+1]);

            va.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, B0 + 2048);
            acco_f32[(CG0+1)*2]   = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[0].data_64, vb.data_64[0], acco_f32[(CG0+1)*2]);
            acco_f32[(CG0+1)*2+1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[0].data_64, vb.data_64[1], acco_f32[(CG0+1)*2+1]);

            vb.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, B0 + 3072);
            acco_f32[(CG0+2)*2]   = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[0].data_64, va.data_64[0], acco_f32[(CG0+2)*2]);
            acco_f32[(CG0+2)*2+1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[0].data_64, va.data_64[1], acco_f32[(CG0+2)*2+1]);

            va.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, B1 + 0);
            acco_f32[(CG0+3)*2]   = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[0].data_64, vb.data_64[0], acco_f32[(CG0+3)*2]);
            acco_f32[(CG0+3)*2+1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[0].data_64, vb.data_64[1], acco_f32[(CG0+3)*2+1]);

            vb.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, B1 + 1024);
            acco_f32[(CG0+0)*2]   = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[1].data_64, va.data_64[0], acco_f32[(CG0+0)*2]);
            acco_f32[(CG0+0)*2+1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[1].data_64, va.data_64[1], acco_f32[(CG0+0)*2+1]);

            va.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, B1 + 2048);
            acco_f32[(CG0+1)*2]   = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[1].data_64, vb.data_64[0], acco_f32[(CG0+1)*2]);
            acco_f32[(CG0+1)*2+1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[1].data_64, vb.data_64[1], acco_f32[(CG0+1)*2+1]);

            vb.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, B1 + 3072);
            acco_f32[(CG0+2)*2]   = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[1].data_64, va.data_64[0], acco_f32[(CG0+2)*2]);
            acco_f32[(CG0+2)*2+1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[1].data_64, va.data_64[1], acco_f32[(CG0+2)*2+1]);

            acco_f32[(CG0+3)*2]   = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[1].data_64, vb.data_64[0], acco_f32[(CG0+3)*2]);
            acco_f32[(CG0+3)*2+1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p[1].data_64, vb.data_64[1], acco_f32[(CG0+3)*2+1]);
        };

        if constexpr (!SORT_INDICES) {
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        }

        pv_panel.template operator()<0>();
        pv_panel.template operator()<1>();
        if (has_next) {
            // Barrier 3: panels 0,1 free to receive next block's steps 0..3 overlapped with PV panels 2,3!
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt lgkmcnt(0)\n\t s_barrier\n\t" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            load_kv32.template operator()<0>(next_kv_row);
            load_kv32.template operator()<1>(next_kv_row);
            load_kv32.template operator()<2>(next_kv_row);
            load_kv32.template operator()<3>(next_kv_row);
        }

        pv_panel.template operator()<2>();
        pv_panel.template operator()<3>();

        cur_kv_row = next_kv_row;
    };

    softmax.row_sum(0) = 0.0f; softmax.row_max(0) = -INFINITY; softmax.row_max_soft(0) = -INFINITY;
    if (num_topk_blocks > 0) {
        process_block.template operator()<true>(0);
        for (int block_idx = 1; block_idx < num_topk_blocks; ++block_idx) {
            process_block.template operator()<false>(block_idx);
        }
    }

    const index_t row_offset_o = s_q_idx * static_cast<index_t>(params.h_q * params.d_v) + bidh * 64 * params.d_v;
    Tensor gO = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.out) + row_offset_o),
                            Shape<Int<64>, Int<512>>{}, make_stride(params.d_v, _1{}));
    const index_t row_offset_lse = s_q_idx * params.h_q + bidh * 64;
    float* gLSE = reinterpret_cast<float *>(params.lse) + row_offset_lse;
    float* gMax_logits = reinterpret_cast<float *>(params.max_logits) + row_offset_lse;

    float sum = softmax.row_sum(0);
    sum += __shfl_xor(sum, 16);
    sum += __shfl_xor(sum, 32);
    const bool bad = (sum == 0.0f || sum != sum);
    const float inv_sum = bad ? 1.0f : (1.0f / sum);
    const float lse_val = bad ? INFINITY : (softmax.row_max_soft(0) * params.sm_scale + __logf(sum));
    float total_scale = inv_sum;
    const int row = (lane_idx % 16) + warp_idx * 16;
    if constexpr (USE_ATTN_SINK) {
        float rAttn_sink = __ldg((float*)params.attn_sink + bidh * 64 + row);
        float sink_scale = 1.0f;
        if (flash::is_positive_infinity(rAttn_sink)) {
            sink_scale = 0.0f;
        } else if (!flash::is_positive_infinity(lse_val)) {
            float sink_delta = (lse_val - rAttn_sink) * CUDART_L2E_F;
            float sink_exp_neg_abs = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
            sink_scale = (sink_delta >= 0.0f ? 1.0f : sink_exp_neg_abs) / (1.0f + sink_exp_neg_abs);
        }
        total_scale *= sink_scale;
    }

    {
        const v4f sv = {total_scale, total_scale, total_scale, total_scale};
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            acco_f32[i] *= sv;
        }
    }
    __syncthreads();
    auto* tile = reinterpret_cast<uint32_t*>(kv_lds) + 1024 * warp_idx;
    for (int nbase = 0; nbase < 16; nbase += 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ni = nbase + j;
            #pragma unroll
            for (int ei = 0; ei < 4; ++ei) {
                uint32_t lo = float2bf16(acco_f32[ni * 2][ei]);
                uint32_t hi = float2bf16(acco_f32[ni * 2 + 1][ei]);
                int r = lane_idx % 16;
                int c = j * 16 + ei * 4 + (lane_idx >> 4);
                tile[r * 64 + (c ^ ((r & 7) * 4))] = lo | (hi << 16);
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        #pragma unroll
        for (int fragment = 0; fragment < 4; ++fragment) {
            int v = fragment * 64 + lane_idx;
            int r = v >> 4, c = (v & 15) * 4;
            auto data = *reinterpret_cast<__fp16x8_t*>(tile + r * 64 + (c ^ ((r & 7) * 4)));
            *reinterpret_cast<__fp16x8_t*>(&gO(warp_idx * 16 + r, nbase * 32 + 2 * c)) = data;
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
    if ((lane_idx >> 4) == 0) {
        gLSE[row] = lse_val;
        if constexpr (HAVE_TOPK_LENGTH) {
            gMax_logits[row] = valid_count == 0 ? -INFINITY : softmax.row_max(0) * params.sm_scale;
        } else {
            gMax_logits[row] = valid_count == 0 ? -INFINITY : softmax.row_max(0) * params.sm_scale;
        }
    }
}

template<bool HAVE_TOPK_LENGTH, bool USE_ATTN_SINK, bool SORT_INDICES>
void KernelTemplate_KV32_SinglePass<HAVE_TOPK_LENGTH, USE_ATTN_SINK, SORT_INDICES>::run(const SparseAttnFwdParams &params) {
    KU_ASSERT(params.h_kv == 1);
    KU_ASSERT(params.topk > 0);
    auto kernel = &sparse_attn_fwd_kernel<KernelTemplate_KV32_SinglePass<HAVE_TOPK_LENGTH, USE_ATTN_SINK, SORT_INDICES>>;
    constexpr size_t smem_size = 32768;
    dim3 grid((params.h_q + B_H - 1) / B_H, params.s_q, 1);
    kernel<<<grid, NUM_THREADS, smem_size, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
}


template<bool HAVE_TOPK_LENGTH, bool USE_ATTN_SINK, bool SORT_INDICES>
__device__ void KernelTemplate_2x2_SinglePass<HAVE_TOPK_LENGTH, USE_ATTN_SINK, SORT_INDICES>::devfunc(const SparseAttnFwdParams &params) {
    const int tidx = threadIdx.x;
    const int warp_idx = __builtin_amdgcn_readfirstlane(tidx >> 6);
    const int lane_idx = tidx & 63;
    const int m_grp = __builtin_amdgcn_readfirstlane(warp_idx >> 1);
    const int d_grp = __builtin_amdgcn_readfirstlane(warp_idx & 1);
    const int s_q_idx = blockIdx.y;
    const int bidh = blockIdx.x;

    extern __shared__ Element smem[];
    Element* const kv_lds = smem; // 16384 B
    const int smem_base_u32 = __builtin_amdgcn_readfirstlane(static_cast<int>(reinterpret_cast<size_t>(smem)));
    const int my_red_u32    = __builtin_amdgcn_readfirstlane(smem_base_u32 + 16384 + (m_grp << 11));
    const int own_slot_u32  = __builtin_amdgcn_readfirstlane(my_red_u32 + (d_grp << 10));
    const int peer_slot_u32 = __builtin_amdgcn_readfirstlane(my_red_u32 + ((1 - d_grp) << 10));

    typedef __bf16 __fp16x8_t __attribute__((ext_vector_type(8)));
    typedef __bf16 __fp16x4_t __attribute__((ext_vector_type(4)));
    typedef __bf16 __fp16x2_t __attribute__((ext_vector_type(2)));
    typedef uint32_t u32x2_t __attribute__((ext_vector_type(2)));
    typedef uint64_t u64x2_t __attribute__((ext_vector_type(2)));
    union Bf16_storage {
        __fp16x8_t data_128;
        __fp16x4_t data_64[2];
        __fp16x2_t data_32[4];
        u64x2_t    data_u64x2;
        uint16_t data_array[8];
    };
    union Bf16_storage_x4 {
        __fp16x4_t data_64;
        __fp16x2_t data_32[2];
        uint32_t data_u32[2];
        uint64_t data_u64;
        uint16_t data[4];
    };

    const int topk_length = HAVE_TOPK_LENGTH ? __ldg(params.topk_length + s_q_idx) : params.topk;
    const int eff_topk = __builtin_amdgcn_readfirstlane(topk_length < params.topk ? topk_length : params.topk);
    const int* gIndices = reinterpret_cast<const int *>(params.indices) + s_q_idx * static_cast<index_t>(params.stride_indices_s_q);

    struct PtrWrapper { uint32_t former; uint32_t latter; };
    const index_t row_offset_q = s_q_idx * static_cast<index_t>(params.stride_q_s_q) + bidh * 64 * params.stride_q_h_q;
    PtrWrapper glob_ptr_q;
    *(uint64_t*)&glob_ptr_q = reinterpret_cast<uint64_t>(reinterpret_cast<Element*>(params.q) + row_offset_q);
    glob_ptr_q.latter |= ((params.stride_q_h_q * 2) << 16);
    glob_ptr_q.latter |= 0x40000000;
    uint32x4_t global_addr_q = {glob_ptr_q.former, glob_ptr_q.latter, 64, 0x00020000};

    PtrWrapper glob_ptr_k;
    *(uint64_t*)&glob_ptr_k = reinterpret_cast<uint64_t>(params.kv);
    glob_ptr_k.latter |= ((params.stride_kv_s_kv * 2) << 16);
    glob_ptr_k.latter |= 0x40000000;
    uint32x4_t global_addr_k = {glob_ptr_k.former, glob_ptr_k.latter, static_cast<uint32_t>(params.s_kv), 0x00020000};

    // Symmetry swap:
    //   mi=0 -> OWN  heads: m_grp*32 + d_grp*16 + (lane_idx & 15)
    //   mi=1 -> PEER heads: m_grp*32 + (1-d_grp)*16 + (lane_idx & 15)
    const int own_row_base  = __builtin_amdgcn_readfirstlane(m_grp * 32 + d_grp * 16);
    const int peer_row_base = __builtin_amdgcn_readfirstlane(m_grp * 32 + (1 - d_grp) * 16);

    int valid_count = eff_topk;
    constexpr int kIdxRegs = SORT_INDICES ? 6 : 2;
    int my_idx[kIdxRegs];
    Bf16_storage q_reg[2][8];

    auto issue_q_loads = [&]() {
        const int q_row_own  = (lane_idx & 15) + own_row_base;
        const int q_row_peer = (lane_idx & 15) + peer_row_base;
        const int q_col_base = (d_grp << 9) + ((lane_idx >> 4) << 4);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            q_reg[0][c].data_128 = __builtin_amdgcn_buffer_load_dwordx4(global_addr_q, q_row_own,  q_col_base + (c << 6), false, false);
            q_reg[1][c].data_128 = __builtin_amdgcn_buffer_load_dwordx4(global_addr_q, q_row_peer, q_col_base + (c << 6), false, false);
        }
    };

    if constexpr (SORT_INDICES) {
        uint32_t* sHist = reinterpret_cast<uint32_t*>(kv_lds);
        int* sIdx = reinterpret_cast<int*>(sHist + 128);
#ifdef CP8_REPLAY_ORDER
        // The audit supplies a compact, validated prefix in the captured order.
        for (int pos = tidx; pos < valid_count; pos += 256)
            sIdx[pos] = gIndices[pos];
        __syncthreads();
#else
        if (tidx < 64) sHist[tidx] = 0u;
        __syncthreads();

        const int kv_bits = (params.s_kv > 1) ? (32 - __clz(params.s_kv - 1)) : 1;
        const int shift = (kv_bits > 6) ? (kv_bits - 6) : 0;

        int local_idx[3];
        int local_bkt[3];
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int pos = tidx + (p << 8);
            int v = -1;
            int b = -1;
            if (pos < eff_topk) {
                int raw = __ldg(gIndices + pos);
                if (raw >= 0 && raw < params.s_kv) {
                    v = raw;
                    b = raw >> shift;
                    if (b > 63) b = 63;
                    atomicAdd(&sHist[b], 1u);
                }
            }
            local_idx[p] = v;
            local_bkt[p] = b;
        }
        __syncthreads();

        if (warp_idx == 0) {
            uint32_t cnt = sHist[lane_idx];
            uint32_t sum = cnt;
            #pragma unroll
            for (int off = 1; off < 64; off <<= 1) {
                uint32_t n = __shfl_up(sum, off);
                if (lane_idx >= off) sum += n;
            }
            sHist[lane_idx] = sum - cnt;
            if (lane_idx == 63) sHist[64] = sum;
        }
        __syncthreads();

        valid_count = __builtin_amdgcn_readfirstlane(static_cast<int>(sHist[64]));
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int b = local_bkt[p];
            if (b >= 0) {
                uint32_t dst_pos = atomicAdd(&sHist[b], 1u);
                sIdx[dst_pos] = local_idx[p];
#ifdef CP8_SAVE_ORDER
                if (params.saved_indices)
                    params.saved_indices[s_q_idx * 640 + dst_pos] = local_idx[p];
#endif
            }
        }
        __syncthreads();
#endif
        issue_q_loads();

        const int phys_r_init = lane_idx >> 2;
        const int logical_r_init = phys_r_init ^ ((phys_r_init >> 2) & 1);
        const int lane_q = lane_idx & 3;
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            int pos = ((m * 4 + lane_q) << 4) + logical_r_init;
            my_idx[m] = (pos < valid_count) ? sIdx[pos] : params.s_kv;
        }
        int* sIdx_hi = reinterpret_cast<int*>(smem + 10240);
        {
            int pos = 384 + tidx;
            sIdx_hi[tidx] = (pos < valid_count) ? sIdx[pos] : params.s_kv;
        }
    } else {
        const int phys_r_init = lane_idx >> 2;
        const int logical_r_init = phys_r_init ^ ((phys_r_init >> 2) & 1);
        const int lane_q = lane_idx & 3;
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            int pos = ((m * 4 + lane_q) << 4) + logical_r_init;
            if (pos < eff_topk) {
                int raw = __ldg(gIndices + pos);
                my_idx[m] = (raw >= 0 && raw < params.s_kv) ? raw : params.s_kv;
            } else {
                my_idx[m] = params.s_kv;
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        issue_q_loads();
        __builtin_amdgcn_sched_barrier(0);
    }

    const int num_topk_blocks = __builtin_amdgcn_readfirstlane(valid_count > 0 ? ((valid_count + 15) >> 4) : 0);

    // Compact SGPR-first coordinates
    const int ld_panel_h0 = __builtin_amdgcn_readfirstlane(d_grp << 1);
    const int ld_csub0    = __builtin_amdgcn_readfirstlane(m_grp << 1);
    const int lds_wr_sgpr = __builtin_amdgcn_readfirstlane(smem_base_u32 + (ld_panel_h0 << 12) + (ld_csub0 << 10));
    const int gcol_h0_c0  = __builtin_amdgcn_readfirstlane(((ld_panel_h0 << 2) + ld_csub0) << 6);
    const int gcol_h1_c0  = __builtin_amdgcn_readfirstlane((((ld_panel_h0 + 1) << 2) + ld_csub0) << 6);

    const int phys_r = lane_idx >> 2;
    const int prod_swiz = ((phys_r >> 3) & 1) | ((((phys_r >> 1) ^ (phys_r >> 2)) & 1) << 1);
    const int k_col_offset_bytes = ((lane_idx & 3) ^ prod_swiz) << 4;

    const int qk_t = lane_idx & 15;
    const int qk_tok = ((qk_t & 3) << 2) + (qk_t >> 2);
    const int qk_phys_r = qk_tok ^ ((qk_tok >> 2) & 1);
    const int qk_swiz = ((qk_phys_r >> 3) & 1) | ((((qk_phys_r >> 1) ^ (qk_phys_r >> 2)) & 1) << 1);
    const int qk_byte_p0 = smem_base_u32 + (d_grp << 13) + ((qk_phys_r << 6) + (((lane_idx >> 4) ^ qk_swiz) << 4));

    const int pv_r = (lane_idx >> 2) ^ ((lane_idx >> 4) & 1);
    const int pv_swiz = ((pv_r >> 3) & 1) | ((((pv_r >> 1) ^ (pv_r >> 2)) & 1) << 1);
    const int pv_g = (lane_idx & 3) ^ pv_swiz;
    const int pv_ptr_p0 = smem_base_u32 + (d_grp << 13) + ((pv_r << 6) + (pv_g << 4));

    __fp16x8_t reg_kv0, reg_kv1;

    // Single vaddr pair {row_offset, k_col_offset_bytes} + SGPR soffset + imm offset:0/64!
    auto issue_kv_reg = [&]<int HALF>(int row_offset) {
#ifndef FLASHMLA_2X2_NO_KV_MEM
        const int col0 = (HALF == 0 ? gcol_h0_c0 : gcol_h1_c0);
        u32x2_t vaddr = {static_cast<uint32_t>(row_offset), static_cast<uint32_t>(k_col_offset_bytes)};
        uint32x4_t rsrc = global_addr_k;
        __fp16x8_t r0, r1;
        asm volatile(
            "buffer_load_dwordx4 %0, %2, %3, %4 idxen offen offset:0\n\t"
            "buffer_load_dwordx4 %1, %2, %3, %4 idxen offen offset:64\n\t"
            : "=v"(r0), "=v"(r1)
            : "v"(vaddr), "s"(rsrc), "s"(col0)
        );
        reg_kv0 = r0;
        reg_kv1 = r1;
#endif
    };

    auto store_kv_lds = [&]<int HALF>() {
#ifndef FLASHMLA_2X2_NO_KV_MEM
        const int wr_ptr = lds_wr_sgpr + (lane_idx << 4);
        auto* dst_p = reinterpret_cast<__attribute__((address_space(3))) __fp16x8_t*>(wr_ptr);
        constexpr int base_vec = (HALF == 0) ? 0 : 256;
        asm volatile("s_waitcnt vmcnt(1)\n\t" ::: "memory");
        dst_p[base_vec]      = reg_kv0;
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        dst_p[base_vec + 64] = reg_kv1;
#endif
    };

    auto pack_bf16_pair = [](float a, float b) -> uint32_t {
        uint32_t ua = reinterpret_cast<uint32_t const &>(a);
        uint32_t ub = reinterpret_cast<uint32_t const &>(b);
        #if FLASH_MLA_BF16_TYPE == 1
        ua += 0x8000u;
        ub += 0x8000u;
        #endif
        return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
    };

    // Fast xor-16 via ds_swizzle_b32 (zero VGPR addr, 2x faster than ds_bpermute_b32!)
    auto shfl_xor16_f32 = [](float x) -> float {
        int xi = __float_as_int(x);
        int xo = __builtin_amdgcn_ds_swizzle(xi, (16 << 10) | 0x1f);
        return __int_as_float(xo);
    };

    // 4-cycle pure VALU quad broadcast via v_mov_b32_dpp (ZERO ds_bpermute_b32, ZERO LDS traffic!)
    auto quad_bcast_i32 = [](int src_val, int q_sel) -> int {
        if      (q_sel == 0) return __builtin_amdgcn_mov_dpp(src_val, 0x00, 0xf, 0xf, true);
        else if (q_sel == 1) return __builtin_amdgcn_mov_dpp(src_val, 0x55, 0xf, 0xf, true);
        else if (q_sel == 2) return __builtin_amdgcn_mov_dpp(src_val, 0xAA, 0xf, 0xf, true);
        else                 return __builtin_amdgcn_mov_dpp(src_val, 0xFF, 0xf, 0xf, true);
    };

    int cur_quad = my_idx[0];
    int cur_kv_row = (num_topk_blocks > 0) ? __builtin_amdgcn_mov_dpp(cur_quad, 0x00, 0xf, 0xf, true) : params.s_kv;
    if (num_topk_blocks > 0) {
        issue_kv_reg.template operator()<0>(cur_kv_row);
    }

    v4f acco_f32[2][16];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acco_f32[mi][i] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    if constexpr (SORT_INDICES) {
        __syncthreads();
    }

    if (num_topk_blocks > 0) {
        store_kv_lds.template operator()<0>();
        issue_kv_reg.template operator()<1>(cur_kv_row);
    }

    float row_max = -INFINITY;
    float row_max_soft = -INFINITY;
    float row_sum = 0.0f;
    const float kRescaleThresRaw = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(6.0f / params.sm_scale)));
    const float sl2 = params.sm_scale_div_log2;

    auto process_block = [&]<bool IS_FIRST, bool CHECK_REM>(int block_idx) {
        v4f accs0 = {0.0f, 0.0f, 0.0f, 0.0f}; // OWN  16 heads
        v4f accs1 = {0.0f, 0.0f, 0.0f, 0.0f}; // PEER 16 heads

        // Barrier 1: Half 0 visible in kv_lds AND Half 1 free from prev PV! (NO vmcnt(0)!)
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0)\n\t s_barrier\n\t" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);

        // QK Panel 0: 4 ds_read_b128 -> 16 MMACs!
        {
            auto* qp0 = reinterpret_cast<__attribute__((address_space(3))) __fp16x8_t*>(qk_byte_p0);
            Bf16_storage ka, kb;
            ka.data_128 = qp0[0];
            kb.data_128 = qp0[64];
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][0].data_64[0], ka.data_64[0], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][0].data_64[0], ka.data_64[0], accs1);
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][0].data_64[1], ka.data_64[1], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][0].data_64[1], ka.data_64[1], accs1);

            ka.data_128 = qp0[128];
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][1].data_64[0], kb.data_64[0], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][1].data_64[0], kb.data_64[0], accs1);
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][1].data_64[1], kb.data_64[1], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][1].data_64[1], kb.data_64[1], accs1);

            kb.data_128 = qp0[192];
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][2].data_64[0], ka.data_64[0], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][2].data_64[0], ka.data_64[0], accs1);
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][2].data_64[1], ka.data_64[1], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][2].data_64[1], ka.data_64[1], accs1);

            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][3].data_64[0], kb.data_64[0], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][3].data_64[0], kb.data_64[0], accs1);
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][3].data_64[1], kb.data_64[1], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][3].data_64[1], kb.data_64[1], accs1);
        }

        const bool has_next = (block_idx + 1 < num_topk_blocks);
        uint64_t cur_ok_ballot = 0xffffffffffffffffULL;
        if constexpr (!SORT_INDICES) {
            cur_ok_ballot = __ballot(cur_kv_row < params.s_kv);
        }
        if (has_next) {
            const int next_b = block_idx + 1;
            if constexpr (!SORT_INDICES) {
                const int q_next = next_b & 3;
                if (q_next == 0) cur_quad = my_idx[1];
                cur_kv_row = quad_bcast_i32(cur_quad, q_next);
            } else if (next_b < 24) {
                const int q_next = next_b & 3;
                if (q_next == 0) {
                    const int grp = next_b >> 2;
                    if      (grp == 1) cur_quad = my_idx[1];
                    else if (grp == 2) cur_quad = my_idx[2];
                    else if (grp == 3) cur_quad = my_idx[3];
                    else if (grp == 4) cur_quad = my_idx[4];
                    else               cur_quad = my_idx[5];
                }
                cur_kv_row = quad_bcast_i32(cur_quad, q_next);
            } else {
                const int pr_hi = lane_idx >> 2;
                const int lr_hi = pr_hi ^ ((pr_hi >> 2) & 1);
                auto* sIdx_hi = reinterpret_cast<__attribute__((address_space(3))) int*>(smem_base_u32 + 20480);
                cur_kv_row = sIdx_hi[((next_b - 24) << 4) + lr_hi];
            }
        }

        store_kv_lds.template operator()<1>();
        if (has_next) {
            issue_kv_reg.template operator()<0>(cur_kv_row);
        }

        // Barrier 2: Half 1 visible in kv_lds!
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0)\n\t s_barrier\n\t" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);

        // QK Panel 1: 4 ds_read_b128 -> 16 MMACs!
        {
            auto* qp0 = reinterpret_cast<__attribute__((address_space(3))) __fp16x8_t*>(qk_byte_p0);
            Bf16_storage ka, kb;
            ka.data_128 = qp0[256];
            kb.data_128 = qp0[320];
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][4].data_64[0], ka.data_64[0], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][4].data_64[0], ka.data_64[0], accs1);
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][4].data_64[1], ka.data_64[1], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][4].data_64[1], ka.data_64[1], accs1);

            ka.data_128 = qp0[384];
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][5].data_64[0], kb.data_64[0], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][5].data_64[0], kb.data_64[0], accs1);
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][5].data_64[1], kb.data_64[1], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][5].data_64[1], kb.data_64[1], accs1);

            kb.data_128 = qp0[448];
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][6].data_64[0], ka.data_64[0], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][6].data_64[0], ka.data_64[0], accs1);
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][6].data_64[1], ka.data_64[1], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][6].data_64[1], ka.data_64[1], accs1);

            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][7].data_64[0], kb.data_64[0], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][7].data_64[0], kb.data_64[0], accs1);
            accs0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[0][7].data_64[1], kb.data_64[1], accs0);
            accs1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[1][7].data_64[1], kb.data_64[1], accs1);
        }

        // SYMMETRIC single-peer S exchange
        auto* peer_v4 = reinterpret_cast<__attribute__((address_space(3))) v4f*>(peer_slot_u32);
        auto* own_v4  = reinterpret_cast<__attribute__((address_space(3))) v4f*>(own_slot_u32);
        peer_v4[lane_idx] = accs1;
        // Barrier 3: partial S visible in own_slot!
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0)\n\t s_barrier\n\t" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);

        v4f s_own = accs0 + own_v4[lane_idx];

        if constexpr (!SORT_INDICES) {
            if (cur_ok_ballot != 0xffffffffffffffffULL) {
                const int base_tok = (lane_idx >> 4) << 2;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int tok = base_tok + e;
                    const int pr = tok ^ ((tok >> 2) & 1);
                    if (((cur_ok_ballot >> (pr << 2)) & 1ULL) == 0ULL) s_own[e] = -INFINITY;
                }
            }
        } else if constexpr (CHECK_REM) {
            const int rem = valid_count - (block_idx << 4);
            if (rem < 16) {
                const int base_tok = (lane_idx >> 4) << 2;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (base_tok + e >= rem) s_own[e] = -INFINITY;
                }
            }
        }

        // Fast max reduction: ds_swizzle for xor 16 + 1 ds_bpermute for xor 32!
        float local_max = fmaxf(fmaxf(s_own[0], s_own[1]), fmaxf(s_own[2], s_own[3]));
        local_max = fmaxf(local_max, shfl_xor16_f32(local_max));
        local_max = fmaxf(local_max, __shfl_xor(local_max, 32));

        float my_scale = 1.0f;
        uint32_t do_rescale = 0u;
        if constexpr (IS_FIRST) {
            row_max = local_max;
            row_max_soft = local_max;
            row_sum = 0.0f;
        } else if constexpr (SORT_INDICES) {
            row_max = fmaxf(row_max, local_max);
            do_rescale = (__any((row_max - row_max_soft) > kRescaleThresRaw) != 0) ? 1u : 0u;
            if (__builtin_expect(do_rescale != 0u, 0)) {
                float delta = (row_max_soft - row_max) * sl2;
                asm volatile("" : "+v"(delta));
                my_scale = __builtin_amdgcn_exp2f(delta);
                row_max_soft = row_max;
                row_sum *= my_scale;
                const v4f sv0 = {my_scale, my_scale, my_scale, my_scale};
                #pragma unroll
                for (int i = 0; i < 16; ++i) acco_f32[0][i] *= sv0;
            }
        } else {
            row_max = fmaxf(row_max, local_max);
            bool prev_inf = (row_max_soft == -INFINITY);
            bool cur_val = (row_max != -INFINITY);
            do_rescale = (__any(cur_val && (prev_inf || (row_max - row_max_soft) > kRescaleThresRaw)) != 0) ? 1u : 0u;
            if (__builtin_expect(do_rescale != 0u, 0)) {
                float cur_safe = (row_max == -INFINITY) ? 0.0f : row_max;
                float delta = (row_max_soft - cur_safe) * sl2;
                asm volatile("" : "+v"(delta));
                my_scale = __builtin_amdgcn_exp2f(delta);
                row_max_soft = row_max;
                row_sum *= my_scale;
                const v4f sv0 = {my_scale, my_scale, my_scale, my_scale};
                #pragma unroll
                for (int i = 0; i < 16; ++i) acco_f32[0][i] *= sv0;
            }
        }

        const float max_scaled = SORT_INDICES ? (row_max_soft * sl2) : ((row_max_soft == -INFINITY) ? 0.0f : (row_max_soft * sl2));
        float p0 = __builtin_amdgcn_exp2f(s_own[0] * sl2 - max_scaled);
        float p1 = __builtin_amdgcn_exp2f(s_own[1] * sl2 - max_scaled);
        float p2 = __builtin_amdgcn_exp2f(s_own[2] * sl2 - max_scaled);
        float p3 = __builtin_amdgcn_exp2f(s_own[3] * sl2 - max_scaled);
        row_sum += (p0 + p1) + (p2 + p3);

        Bf16_storage_x4 p_own;
        p_own.data_u32[0] = pack_bf16_pair(p0, p1);
        p_own.data_u32[1] = pack_bf16_pair(p2, p3);

        // Zero-barrier own_slot reuse!
        auto* own_u64 = reinterpret_cast<__attribute__((address_space(3))) uint64_t*>(own_slot_u32);
        auto* own_f32 = reinterpret_cast<__attribute__((address_space(3))) float*>(own_slot_u32);
        auto* own_u32 = reinterpret_cast<__attribute__((address_space(3))) uint32_t*>(own_slot_u32);
        own_u64[lane_idx] = p_own.data_u64;
        if constexpr (!IS_FIRST) {
            if (lane_idx < 16) own_f32[128 + lane_idx] = my_scale;
            if (lane_idx == 0) own_u32[144] = do_rescale;
        }
        // Barrier 4: peer's P + scale visible in peer_slot!
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0)\n\t s_barrier\n\t" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);

        auto* peer_u64 = reinterpret_cast<__attribute__((address_space(3))) uint64_t*>(peer_slot_u32);
        Bf16_storage_x4 p_peer;
        p_peer.data_u64 = peer_u64[lane_idx];

        if constexpr (!IS_FIRST) {
            auto* peer_u32 = reinterpret_cast<__attribute__((address_space(3))) uint32_t*>(peer_slot_u32);
            if (__builtin_expect(__builtin_amdgcn_readfirstlane(peer_u32[144]) != 0u, 0)) {
                auto* peer_f32 = reinterpret_cast<__attribute__((address_space(3))) float*>(peer_slot_u32);
                float s1 = peer_f32[128 + (lane_idx & 15)];
                const v4f sv1 = {s1, s1, s1, s1};
                #pragma unroll
                for (int i = 0; i < 16; ++i) acco_f32[1][i] *= sv1;
            }
        }

        // PV Panel 0 (Half 0: 4 ds_read_m32x16f16_alt -> 16 MMACs!)
        {
            auto* lds_p = reinterpret_cast<__attribute__((address_space(3))) __fp16*>(pv_ptr_p0);
            Bf16_storage va, vb;
            va.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, 0);
            vb.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, 1024);
            acco_f32[0][0] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  va.data_64[0], acco_f32[0][0]);
            acco_f32[0][1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  va.data_64[1], acco_f32[0][1]);
            acco_f32[1][0] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, va.data_64[0], acco_f32[1][0]);
            acco_f32[1][1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, va.data_64[1], acco_f32[1][1]);

            va.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, 2048);
            acco_f32[0][2] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  vb.data_64[0], acco_f32[0][2]);
            acco_f32[0][3] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  vb.data_64[1], acco_f32[0][3]);
            acco_f32[1][2] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, vb.data_64[0], acco_f32[1][2]);
            acco_f32[1][3] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, vb.data_64[1], acco_f32[1][3]);

            vb.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, 3072);
            acco_f32[0][4] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  va.data_64[0], acco_f32[0][4]);
            acco_f32[0][5] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  va.data_64[1], acco_f32[0][5]);
            acco_f32[1][4] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, va.data_64[0], acco_f32[1][4]);
            acco_f32[1][5] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, va.data_64[1], acco_f32[1][5]);

            acco_f32[0][6] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  vb.data_64[0], acco_f32[0][6]);
            acco_f32[0][7] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  vb.data_64[1], acco_f32[0][7]);
            acco_f32[1][6] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, vb.data_64[0], acco_f32[1][6]);
            acco_f32[1][7] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, vb.data_64[1], acco_f32[1][7]);
        }

        // Barrier 5: Half 0 free -> store NEXT Half 0 & pre-issue NEXT Half 1!
        if (has_next) {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt lgkmcnt(0)\n\t s_barrier\n\t" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            store_kv_lds.template operator()<0>();
            issue_kv_reg.template operator()<1>(cur_kv_row);
        }

        // PV Panel 1 (Half 1: 4 ds_read_m32x16f16_alt -> 16 MMACs!)
        {
            auto* lds_p = reinterpret_cast<__attribute__((address_space(3))) __fp16*>(pv_ptr_p0);
            Bf16_storage va, vb;
            va.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, 4096);
            vb.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, 5120);
            acco_f32[0][8]  = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  va.data_64[0], acco_f32[0][8]);
            acco_f32[0][9]  = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  va.data_64[1], acco_f32[0][9]);
            acco_f32[1][8]  = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, va.data_64[0], acco_f32[1][8]);
            acco_f32[1][9]  = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, va.data_64[1], acco_f32[1][9]);

            va.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, 6144);
            acco_f32[0][10] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  vb.data_64[0], acco_f32[0][10]);
            acco_f32[0][11] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  vb.data_64[1], acco_f32[0][11]);
            acco_f32[1][10] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, vb.data_64[0], acco_f32[1][10]);
            acco_f32[1][11] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, vb.data_64[1], acco_f32[1][11]);

            vb.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(lds_p, 7168);
            acco_f32[0][12] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  va.data_64[0], acco_f32[0][12]);
            acco_f32[0][13] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  va.data_64[1], acco_f32[0][13]);
            acco_f32[1][12] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, va.data_64[0], acco_f32[1][12]);
            acco_f32[1][13] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, va.data_64[1], acco_f32[1][13]);

            acco_f32[0][14] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  vb.data_64[0], acco_f32[0][14]);
            acco_f32[0][15] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_own.data_64,  vb.data_64[1], acco_f32[0][15]);
            acco_f32[1][14] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, vb.data_64[0], acco_f32[1][14]);
            acco_f32[1][15] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p_peer.data_64, vb.data_64[1], acco_f32[1][15]);
        }
    };

    if (num_topk_blocks > 0) {
        process_block.template operator()<true, true>(0);
        if constexpr (SORT_INDICES) {
            const int full_end = valid_count >> 4;
            for (int block_idx = 1; block_idx < full_end; ++block_idx) {
                process_block.template operator()<false, false>(block_idx);
            }
            if (num_topk_blocks > full_end && full_end >= 1) {
                process_block.template operator()<false, true>(full_end);
            }
        } else {
            for (int block_idx = 1; block_idx < num_topk_blocks; ++block_idx) {
                process_block.template operator()<false, false>(block_idx);
            }
        }
    }

    // Fast Epilogue: address_space(3) LDS + buffer_store_dwordx4 (zero 64-bit addr math!)
    const index_t row_offset_o = s_q_idx * static_cast<index_t>(params.h_q * params.d_v) + bidh * 64 * params.d_v;
    PtrWrapper glob_ptr_o;
    *(uint64_t*)&glob_ptr_o = reinterpret_cast<uint64_t>(reinterpret_cast<Element*>(params.out) + row_offset_o);
    glob_ptr_o.latter |= ((params.d_v * 2) << 16);
    glob_ptr_o.latter |= 0x40000000;
    uint32x4_t global_addr_o = {glob_ptr_o.former, glob_ptr_o.latter, 64, 0x00020000};

    const index_t row_offset_lse = s_q_idx * params.h_q + bidh * 64;
    float* gLSE = reinterpret_cast<float *>(params.lse) + row_offset_lse;
    float* gMax_logits = reinterpret_cast<float *>(params.max_logits) + row_offset_lse;

    const int t_epi = lane_idx & 15;
    const int g_epi = lane_idx >> 4;
    float sum = row_sum;
    sum += shfl_xor16_f32(sum);
    sum += __shfl_xor(sum, 32);
    const bool bad = (sum == 0.0f || sum != sum);
    const float inv_sum = bad ? 1.0f : (1.0f / sum);
    const float lse_val = bad ? INFINITY : (row_max_soft * params.sm_scale + __logf(sum));
    float total_scale = inv_sum;
    const int own_row = own_row_base + t_epi;
    if constexpr (USE_ATTN_SINK) {
        float rAttn_sink = __ldg((float*)params.attn_sink + bidh * 64 + own_row);
        float sink_scale = 1.0f;
        if (flash::is_positive_infinity(rAttn_sink)) {
            sink_scale = 0.0f;
        } else if (!flash::is_positive_infinity(lse_val)) {
            float sink_delta = (lse_val - rAttn_sink) * CUDART_L2E_F;
            float sink_exp_neg_abs = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
            sink_scale = (sink_delta >= 0.0f ? 1.0f : sink_exp_neg_abs) / (1.0f + sink_exp_neg_abs);
        }
        total_scale *= sink_scale;
    }

    auto* own_f32 = reinterpret_cast<__attribute__((address_space(3))) float*>(own_slot_u32);
    if (g_epi == 0) {
        gLSE[own_row] = lse_val;
        gMax_logits[own_row] = (valid_count == 0 || row_max == -INFINITY) ? -INFINITY : (row_max * params.sm_scale);
        own_f32[128 + t_epi] = total_scale;
    }
    {
        const v4f sv0 = {total_scale, total_scale, total_scale, total_scale};
        #pragma unroll
        for (int i = 0; i < 16; ++i) acco_f32[0][i] *= sv0;
    }
    __syncthreads();

    auto* peer_f32 = reinterpret_cast<__attribute__((address_space(3))) float*>(peer_slot_u32);
    const float peer_scale = peer_f32[128 + t_epi];
    {
        const v4f sv1 = {peer_scale, peer_scale, peer_scale, peer_scale};
        #pragma unroll
        for (int i = 0; i < 16; ++i) acco_f32[1][i] *= sv1;
    }

    // Use address_space(3) + immediate +128B offsets for j=2,3!
    const int tile_base_u32 = __builtin_amdgcn_readfirstlane(smem_base_u32 + (warp_idx << 12));
#ifdef CP8_PACK_OUT
    #include "cp8_epilogue.cuh"
#else
    const int wr_row_u32 = tile_base_u32 + (t_epi << 8);
    const int swiz_t = (t_epi & 7) << 2;
    const int rd_r0 = lane_idx >> 4;
    const int rd_c  = (lane_idx & 15) << 2;
    const int g_col_voff = (lane_idx & 15) << 4; // 0..240 bytes within 256B half
    const int g_col_dgrp = __builtin_amdgcn_readfirstlane(d_grp << 9); // 0 or 512 bytes

    auto store_mi = [&]<int MI>(int row_base) {
        #pragma unroll
        for (int nbase = 0; nbase < 8; nbase += 4) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int ni0 = nbase + j;
                int ni2 = nbase + j + 2;
                #pragma unroll
                for (int ei = 0; ei < 4; ++ei) {
                    int c0 = ((j * 16 + ei * 4 + g_epi) ^ swiz_t) << 2;
                    auto* p = reinterpret_cast<__attribute__((address_space(3))) uint32_t*>(wr_row_u32 + c0);
                    p[0]  = pack_bf16_pair(acco_f32[MI][ni0 * 2][ei], acco_f32[MI][ni0 * 2 + 1][ei]);
                    p[32] = pack_bf16_pair(acco_f32[MI][ni2 * 2][ei], acco_f32[MI][ni2 * 2 + 1][ei]);
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            const int g_col_soff = __builtin_amdgcn_readfirstlane(g_col_dgrp + (nbase << 6));
            uint32x4_t rsrc_o = global_addr_o;
            #pragma unroll
            for (int fragment = 0; fragment < 4; ++fragment) {
                int r = (fragment << 2) + rd_r0;
                int rd_off = (r << 8) + ((rd_c ^ ((r & 7) << 2)) << 2);
                __fp16x8_t data = *reinterpret_cast<__attribute__((address_space(3))) __fp16x8_t*>(tile_base_u32 + rd_off);
                u32x2_t vaddr_o = {static_cast<uint32_t>(row_base + r), static_cast<uint32_t>(g_col_voff)};
                asm volatile(
                    "buffer_store_dwordx4 %0, %1, %2, %3 idxen offen\n\t"
                    :: "v"(data), "v"(vaddr_o), "s"(rsrc_o), "s"(g_col_soff)
                );
            }
        }
    };
    store_mi.template operator()<0>(own_row_base);
    store_mi.template operator()<1>(peer_row_base);
#endif
}

template<bool HAVE_TOPK_LENGTH, bool USE_ATTN_SINK, bool SORT_INDICES>
void KernelTemplate_2x2_SinglePass<HAVE_TOPK_LENGTH, USE_ATTN_SINK, SORT_INDICES>::run(const SparseAttnFwdParams &params) {
    KU_ASSERT(params.h_kv == 1);
    KU_ASSERT(params.topk > 0);
    auto kernel = &sparse_attn_fwd_kernel<KernelTemplate_2x2_SinglePass<HAVE_TOPK_LENGTH, USE_ATTN_SINK, SORT_INDICES>>;
    constexpr size_t smem_size = SORT_INDICES ? 21504 : 20480;
    dim3 grid((params.h_q + B_H - 1) / B_H, params.s_q, 1);
    kernel<<<grid, NUM_THREADS, smem_size, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
}

template<int D_QK, bool HAVE_TOPK_LENGTH, bool USE_ATTN_SINK>
static void run_h64_fast_path(const SparseAttnFwdParams& params) {
    if constexpr (D_QK == 512) {
        if (params.h_q == 64 && params.split_b == 0 && params.topk <= 640) {
            if (params.topk <= 128) {
                KernelTemplate_2x2_SinglePass<HAVE_TOPK_LENGTH, USE_ATTN_SINK, false>::run(params);
            } else {
                KernelTemplate_2x2_SinglePass<HAVE_TOPK_LENGTH, USE_ATTN_SINK, true>::run(params);
            }
            return;
        }
    }
    if constexpr (D_QK == 512 && USE_ATTN_SINK) {
        if (params.h_q == 64 && params.topk >= 256 && params.topk <= 1024
            && params.topk % 64 == 0 && params.s_kv > 65536 && params.s_kv <= 131072) {
            KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, false, USE_ATTN_SINK,
                true, false, false, false, false, false, true>::run(params);
            return;
        }
    }

    if constexpr (D_QK == 512 && USE_ATTN_SINK) {
        if (params.h_q == 64 && params.topk >= 256 && params.topk <= 1024 && params.topk % 64 == 0 && params.s_kv > 65536) {
            if (params.topk >= 256 && params.s_kv > 65536) {
                KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, false, USE_ATTN_SINK, true, false, false, true, true, true>::run(params);
            } else {
                KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, false, USE_ATTN_SINK, true, false, false, false, true, true>::run(params);
            }
            return;
        }
        // Preserve the retained EARLY_V selection outside the NEXT_K guard.
        if (params.h_q == 64 && params.topk >= 256 && params.topk <= 1024 && params.s_kv > 65536) {
            KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, false, USE_ATTN_SINK, true, false, false, true, false>::run(params);
            return;
        }
    }
    if (params.topk == 2048) {
        KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, true, USE_ATTN_SINK, false>::run(params);
    } else if (params.topk <= 1024) {
        KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, false, USE_ATTN_SINK, true>::run(params);
    } else {
        KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, false, USE_ATTN_SINK, false>::run(params);
    }
}

template<int D_QK, bool HAVE_TOPK_LENGTH, bool USE_ATTN_SINK>
static void run_h64_c_load_fast_path(const SparseAttnFwdParams& params) {
    if (params.topk == 2048) {
        KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, true, USE_ATTN_SINK, false, false, true>::run(params);
    } else if (params.topk <= 1024) {
        KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, false, USE_ATTN_SINK, true, false, true>::run(params);
    } else {
        KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, false, USE_ATTN_SINK, false, false, true>::run(params);
    }
}

template<int D_QK, bool HAVE_TOPK_LENGTH>
void run_fwd_phase1_kernel(const SparseAttnFwdParams& params) {
    if (params.h_q == 64 || params.h_q == 128) {
        if (params.attn_sink) {
            run_h64_fast_path<D_QK, HAVE_TOPK_LENGTH, true>(params);
        } else {
            run_h64_fast_path<D_QK, HAVE_TOPK_LENGTH, false>(params);
        }
        return;
    }
    KernelTemplate<D_QK, HAVE_TOPK_LENGTH>::run(params);
}

template<int D_QK, bool HAVE_TOPK_LENGTH>
void run_fwd_phase1_c_load_kernel(const SparseAttnFwdParams& params) {
    KU_ASSERT(params.h_q == 64 || params.h_q == 128);
    KU_ASSERT(params.h_kv == 1);
    KU_ASSERT(params.topk > 0);
    if (params.attn_sink) {
        run_h64_c_load_fast_path<D_QK, HAVE_TOPK_LENGTH, true>(params);
    } else {
        run_h64_c_load_fast_path<D_QK, HAVE_TOPK_LENGTH, false>(params);
    }
}

template<int D_QK, bool HAVE_TOPK_LENGTH>
void run_fwd_phase1_splitkv_kernel(const SparseAttnFwdParams& params) {
    KU_ASSERT(params.h_q == 64 || params.h_q == 128);
    KU_ASSERT(params.h_kv == 1);
    KU_ASSERT(params.topk > 0);
    KU_ASSERT(params.split_b > 0);
    KU_ASSERT(params.split_num_splits >= 1);
    KU_ASSERT(params.split_partition_size > 0);
    if (params.split_partition_size <= 1024) {
        if (params.split_decode_c_load) {
            KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, false, false, true, true, true>::run(params);
        } else {
            KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, false, false, true, true>::run(params);
        }
    } else {
        if (params.split_decode_c_load) {
            KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, false, false, false, true, true>::run(params);
        } else {
            KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, false, false, false, true>::run(params);
        }
    }
}

}
