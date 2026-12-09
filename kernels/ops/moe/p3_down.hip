// Adapted from deepgemm edf18625ad609e2be8f9b8a91076e422ec223204.
// See W4A8_ORIGIN.md for source provenance.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "hip/hip_bf16.h"
#include <hip/hip_hcc.h>
#include <vector>

#include "w4a8_intrinsics.h"
#define DEBUG 0

using half_t = __half;
using bhalf_t = __hip_bfloat16;

#define DIVIDE(x, size) (((x) + (size) - 1) / (size))

#define DG_HIP_CHECK(call)                                                   \
  do {                                                                       \
    hipError_t err = (call);                                                  \
    TORCH_CHECK(                                                              \
        err == hipSuccess, #call " failed: ", hipGetErrorString(err));       \
  } while (0)


template <typename T, typename T_hidden = bhalf_t>
struct GemmParams_w4a8_contiguous {
    GemmParams_w4a8_contiguous(
        const T* ptr_A,
        const T* ptr_B0,
        T_hidden* ptr_C,
        float* ptr_A_scale,
        float* ptr_B_scale,
        const int32_t* m_indices,
        uint32_t size_m,
        uint32_t size_n,
        uint32_t size_k,
        uint32_t stride_asm,
        uint32_t stride_bse,
        uint32_t stride_bsn,
        uint32_t stride_bsk,
        uint32_t num_experts)
        : ptr_A(ptr_A),
          ptr_B0(ptr_B0),
          ptr_C(ptr_C),
          ptr_A_scale(ptr_A_scale),
          ptr_B_scale(ptr_B_scale),
          m_indices(m_indices),
          size_m(size_m),
          size_n(size_n),
          size_k(size_k),
          stride_asm(stride_asm),
          stride_bse(stride_bse),
          stride_bsn(stride_bsn),
          stride_bsk(stride_bsk),
          num_experts(num_experts) {}

    const T* ptr_A;
    const T* ptr_B0;
    T_hidden* ptr_C;
    float* ptr_A_scale;
    float* ptr_B_scale;
    const int32_t* m_indices;
    uint32_t size_m;
    uint32_t size_n;
    uint32_t size_k;
    uint32_t stride_asm;
    uint32_t stride_bse;
    uint32_t stride_bsn;
    uint32_t stride_bsk;
    uint32_t num_experts;
};
template<bool Is_store_A, 
    int A_prefetch_level, 
    int B_prefetch_level, 
    int WARP_NUM,
    int BLOCK_M, 
    int BLOCK_N, 
    int BLOCK_K, 
    int WARP_M,  
    int WARP_N,  
    int WARP_K,  
    int STAGE,  
    int GROUP_N,
    int GROUP_K,
    int SIZE_K,
    typename Element, 
    typename ElementAccum = int32_t,
    int N_LOOP_NUM = 4,
    bool ABC_ORDER = false,
    bool LDS_SWIZZLE = false,
    bool VECTOR_A = false>
__forceinline__ __device__ void  gemm_nt_marlin_prefill_w4a8(
    const Element* input_ptr, 
    const Element* weight_ptr, 
    Element* A_lds,
    Element* B_lds,
    float* input_scale_ptr,
    float* weight_scale_ptr,
    int max_n_len_offset, 
    union_vec_opt<Element,WARP_K/4> A_reg[][STAGE],
    union_vec_opt<Element,WARP_K/4> B_reg[][2][STAGE],
    intx4 C_reg[][(WARP_M/16)*(WARP_N/16)],
    int warp_id, 
    int seqlen_A_stride,
    int seqlen_B_stride,
    int scale_A_stride_m,
    int scale_A_stride_k,
    int scale_B_stride_e,
    int scale_B_stride_n,
    int scale_B_stride_k,
    const int bidx

    ) {

        constexpr int n_loop_num = N_LOOP_NUM;
        
    const int size_k = (SIZE_K == 0) ? seqlen_A_stride : SIZE_K;
    const int k_loop_count = size_k / 128;

    int lane_id = threadIdx.x & 63;
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;
    constexpr int MFMA_M = 16;
    constexpr int MFMA_N = 16;
    constexpr int MFMA_K = 32;
    constexpr int READ_K = 64;
    constexpr int warp_k_num = BLOCK_K / WARP_K;
    constexpr int warp_n_num = BLOCK_N / WARP_N;
    int warp_k_id = warp_id % warp_k_num;
    int warp_n_id = (warp_id / warp_k_num) % warp_n_num;
    int warp_m_id = warp_id / (warp_k_num * warp_n_num);

    const int size_n = scale_B_stride_e;

    const int stage_offset = warp_k_num * WARP_K;
    const int stage_offset_b = warp_k_num * (WARP_K / 2 ) * size_n;
    const int lds_stage_offset = BLOCK_M * WARP_K;
    const int lds_m_offset = warp_m_id * WARP_M * WARP_K;

    constexpr int A_LOAD_GROUPS = 4 / warp_n_num;
    constexpr int VECTOR_A_GROUPS = BLOCK_M / (WARP_NUM * 16) > 0 ? BLOCK_M / (WARP_NUM * 16) : 1;
    constexpr int A_PREFETCH_COUNT = VECTOR_A ? 2 * VECTOR_A_GROUPS :
        2 * (WARP_M / MFMA_M) * (WARP_K / READ_K) * A_LOAD_GROUPS;
    static_assert(!VECTOR_A || BLOCK_M % (WARP_NUM * 16) == 0);
    constexpr bool FORCE_B_DESCRIPTOR = !(BLOCK_M == 64 && BLOCK_N == 128 && N_LOOP_NUM == 4);
    int g_row_A[WARP_M / MFMA_M][A_LOAD_GROUPS];
    int g_row_B[WARP_N / MFMA_N];
    int g_row_A_vector[VECTOR_A_GROUPS];

    auto g_input = tcp_cache_swizzle_func_b8<VECTOR_A ? 64 : 128, Element>(input_ptr);
    if constexpr (VECTOR_A) {
        #pragma unroll
        for (int group = 0; group < VECTOR_A_GROUPS; ++group) {
            const int tile = warp_id + group * WARP_NUM;
            const int row = std::min(bidx * BLOCK_M + tile * 16 + row_id, max_n_len_offset - 1);
            g_row_A_vector[group] = row * size_k + col_id * 16;
        }
    }

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        int s_index = (warp_n_id  * (WARP_N / 32)  + n_tile ) * 32 * 32;
        int index = s_index + row_id  * 2 * 8  + col_id * 32 * 8;

            g_row_B[n_tile ] = index ;

    }

    int A_index = warp_n_id;
    

    #pragma unroll
    for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){

           

        #pragma unroll
        for (int group = 0; group < A_LOAD_GROUPS; ++group) {
            const int producer = A_index + group * warp_n_num;
            int s_offset = bidx * BLOCK_M + warp_m_id * WARP_M + m_tile * MFMA_M + producer*4;
            int row = std::min(s_offset + col_id, max_n_len_offset - 1);
            const int column = LDS_SWIZZLE ? row_id ^ ((((producer * 4 + col_id) >> 1) & 3) << 2) : row_id;
            g_row_A[m_tile][group] = row * size_k + column * 4;
        }
            

    }

    int kloop = 0;
    int k_start = warp_k_id * (WARP_K ) + kloop * (128);
    
    int i =0;

    if constexpr (VECTOR_A) {
        #pragma unroll
        for (int group = 0; group < VECTOR_A_GROUPS; ++group)
            load_a_dwordx4_lds(A_lds, g_input, (warp_id + group * WARP_NUM) * 1024,
                              k_start, g_row_A_vector[group]);
    } else {
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
                #pragma unroll
                for (int group = 0; group < A_LOAD_GROUPS; ++group)
                    inline_buffer_load_dword_lds(A_lds, g_input, (lds_m_offset + m_tile * 16 * WARP_K + (A_index + group * warp_n_num) * 4 * WARP_K) / 4, (k_tile * READ_K + k_start) / 4, g_row_A[m_tile][group] / 4);
            }
        }
    }
    

    i = 1;

    
    k_start += stage_offset;

    if constexpr (VECTOR_A) {
        #pragma unroll
        for (int group = 0; group < VECTOR_A_GROUPS; ++group)
            load_a_dwordx4_lds(A_lds, g_input, lds_stage_offset + (warp_id + group * WARP_NUM) * 1024,
                              k_start, g_row_A_vector[group]);
    } else {
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
                #pragma unroll
                for (int group = 0; group < A_LOAD_GROUPS; ++group)
                    inline_buffer_load_dword_lds(A_lds, g_input, (lds_m_offset + m_tile * 16 * WARP_K + (A_index + group * warp_n_num) * 4 * WARP_K + lds_stage_offset) / 4, (k_tile * READ_K + k_start) / 4, g_row_A[m_tile][group] / 4);
            }
        }
    }

for(kloop  ;kloop < k_loop_count ;kloop++){

    __builtin_amdgcn_sched_barrier(0);
    vmcnt_wait(0);

    int k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (128 / 2) * size_n;
    

    
    

    
    

        

        

    

    

   

    

    
    union {
        vec<int, 4> v;
        uint32_t i[4];
    } weight_reg_tmp[ WARP_N / 32][2][STAGE];
    

if constexpr (STAGE == 2){

const Element* cur_weight_ptr = weight_ptr ;

int i =0;        
int stage_b_flag =0;
int n_loop =0;

__builtin_amdgcn_sched_barrier(0);
#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
            

        buffer_load_reg_dwordx4_w4a8<FORCE_B_DESCRIPTOR>(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b , g_row_B[n_tile ] );
        
        }

}

__builtin_amdgcn_sched_barrier(0);

i = 1;

k_start_b += stage_offset_b;

      
__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
            

        buffer_load_reg_dwordx4_w4a8<FORCE_B_DESCRIPTOR>(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b, g_row_B[n_tile ]   );
            
        }

}
__builtin_amdgcn_sched_barrier(0);

vmcnt_wait(2 *( WARP_N / 32 ) );

    #pragma unroll
    for(int i =0;i<2;i++){
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 
                int s_index = lds_m_offset + m_tile * 16 * WARP_K + i * lds_stage_offset;
                const int column = LDS_SWIZZLE ? col_id ^ ((row_id >> 1) & 3) : col_id;
                const int offset = VECTOR_A ? col_id * 256 + row_id * 16 : row_id * 64 + column * 16;
                A_reg[m_tile][i].int4_array[k_tile] = *( vec<Element, 16> *) (&A_lds[s_index + offset]);

            }
        } 
    }

// All waves must finish consuming A before the next K prefetch reuses LDS.
asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (WARP_K * 2 / 2) * size_n;

n_loop ++;

for(n_loop;n_loop < n_loop_num;n_loop++)
{

stage_b_flag ^= 1;
cur_weight_ptr  +=   BLOCK_N * 32;
int i =0;

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
            

        buffer_load_reg_dwordx4_w4a8<FORCE_B_DESCRIPTOR>(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b , g_row_B[n_tile ]);
        

        }

}
__builtin_amdgcn_sched_barrier(0);

i = 1;

k_start_b += stage_offset_b;
        
__builtin_amdgcn_sched_barrier(0);
#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
            

        buffer_load_reg_dwordx4_w4a8<FORCE_B_DESCRIPTOR>(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b , g_row_B[n_tile ] );
        
        }

}
__builtin_amdgcn_sched_barrier(0);

   

__builtin_amdgcn_sched_barrier(0);
vmcnt_only_wait( 3* ( WARP_N / 32 ));

    
n_loop--;
i = 0;
stage_b_flag ^= 1;

__builtin_amdgcn_sched_barrier(0);

__builtin_amdgcn_sched_barrier(0);

    

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){

                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;

            }  
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            } 
        }
    }

__builtin_amdgcn_sched_barrier(0);

#pragma unroll 
for(int m_tile = 0; m_tile <  WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                       
                if constexpr (ABC_ORDER) {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                } else {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                }
            }
        }
    }
}

__builtin_amdgcn_sched_barrier(0);

vmcnt_only_wait( 2* ( WARP_N / 32 ));

i = 1;

__builtin_amdgcn_sched_barrier(0);

    

            

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){

                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;

            }  
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            } 
        }
    }

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                
                if constexpr (ABC_ORDER) {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                } else {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                }
            }
        }
    }
}

    
__builtin_amdgcn_sched_barrier(0);
stage_b_flag ^= 1;
n_loop ++;

k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (WARP_K * 2 / 2) * size_n;
   
}

    n_loop--;   
    if(kloop <  k_loop_count - 1 ) {

        kloop++;
        k_start = warp_k_id * (WARP_K ) + kloop * (128);

        i =0;

        if constexpr (VECTOR_A) {
            #pragma unroll
            for (int group = 0; group < VECTOR_A_GROUPS; ++group)
                load_a_dwordx4_lds(A_lds, g_input, (warp_id + group * WARP_NUM) * 1024,
                                  k_start, g_row_A_vector[group]);
        } else {
            #pragma unroll
            for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
                #pragma unroll
                for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
                    #pragma unroll
                    for (int group = 0; group < A_LOAD_GROUPS; ++group)
                        inline_buffer_load_dword_lds(A_lds, g_input, (lds_m_offset + m_tile * 16 * WARP_K + (A_index + group * warp_n_num) * 4 * WARP_K) / 4, (k_tile * READ_K + k_start) / 4, g_row_A[m_tile][group] / 4);
                }
            }
        }
        

        i = 1;

        
        k_start += stage_offset;

        if constexpr (VECTOR_A) {
            #pragma unroll
            for (int group = 0; group < VECTOR_A_GROUPS; ++group)
                load_a_dwordx4_lds(A_lds, g_input, lds_stage_offset + (warp_id + group * WARP_NUM) * 1024,
                                  k_start, g_row_A_vector[group]);
        } else {
            #pragma unroll
            for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
                #pragma unroll
                for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
                    #pragma unroll
                    for (int group = 0; group < A_LOAD_GROUPS; ++group)
                        inline_buffer_load_dword_lds(A_lds, g_input, (lds_m_offset + m_tile * 16 * WARP_K + (A_index + group * warp_n_num) * 4 * WARP_K + lds_stage_offset) / 4, (k_tile * READ_K + k_start) / 4, g_row_A[m_tile][group] / 4);
                }
            }
        }
        kloop --;
    }
    
    

    vmcnt_only_wait((WARP_N / 32) + A_PREFETCH_COUNT);

if(kloop == k_loop_count - 1 ){
    vmcnt_wait(  ( WARP_N / 32 ) );
}

i = 0;

__builtin_amdgcn_sched_barrier(0);

    

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){

                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;

            }  
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            } 
            
        }
    }

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                if constexpr (ABC_ORDER) {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                } else {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                }
            }
        }
    }
}

__builtin_amdgcn_sched_barrier(0);

    vmcnt_wait(A_PREFETCH_COUNT);

    if(kloop == k_loop_count - 1 ){
        vmcnt_wait(  0 );
    }
    

i = 1;

__builtin_amdgcn_sched_barrier(0);

    

            
     
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){

                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;

            }  
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            } 
        }
    }

  

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                if constexpr (ABC_ORDER) {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                } else {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                }
            }
        }
    }
}
__builtin_amdgcn_sched_barrier(0);

__builtin_amdgcn_sched_barrier(0);

    }
else if constexpr (STAGE == 1){
;
}

}
    }

template<
  typename scalar_t,
  typename Element,
  int WARP_NUM,
  int BLOCK_SIZE_M,
  int BLOCK_SIZE_N,
  int BLOCK_SIZE_K,
  int WARP_M,
  int WARP_N,
  int WARP_K,
  int GROUP_N,
  int GROUP_K,
  int STAGES,
  int N_LOOP_NUM = 4,
  bool DIRECT_DWORDX4 = true,
  bool LDS_SWIZZLE = false,
  bool VECTOR_A = false>
__global__ void __launch_bounds__(WARP_NUM * 64,1) scnet_p3_down_scheduled(
  const Element* __restrict__ input,
  const Element* __restrict__ qweight,
  scalar_t* __restrict__ output,
  float* __restrict__ input_scale,
  float* __restrict__ weight_scale,
  const int32_t* __restrict__ m_indices,
  uint32_t size_m,
  uint32_t size_n,
  uint32_t size_k,
  uint32_t stride_asm,
  uint32_t stride_bse,
  uint32_t stride_bsn,
  uint32_t stride_bsk,
  const Element* __restrict__ replica_weight,
  float* __restrict__ replica_scale,
  const int32_t* __restrict__ tile_order,
  uint32_t num_experts,
  const uint64_t* __restrict__ peers,
  const int32_t* __restrict__ routes,
  int token_capacity,
  uint64_t combine_offset
) {
  const int bidx = tile_order[blockIdx.z];
  const int bidy = blockIdx.y;
  const int block_m_base = bidx * BLOCK_SIZE_M;
  if (block_m_base >= size_m) {
    return;
  }

  const int expert_id = __builtin_amdgcn_readfirstlane(m_indices[block_m_base]);
  if (expert_id < 0 || expert_id >= num_experts) {
    return;
  }
  const bool full_contiguous_block =
      block_m_base + BLOCK_SIZE_M <= size_m &&
      m_indices[block_m_base + BLOCK_SIZE_M - 1] == expert_id;

  constexpr int mfma_m = 16;
  constexpr int mfma_n = 16;
  constexpr int n_loop_num = N_LOOP_NUM;
  int warp_id_vec = threadIdx.x / 64;
  int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
  const int warp_n_id = warp_id % (BLOCK_SIZE_N / WARP_N);
  const int warp_m_id = warp_id / (BLOCK_SIZE_N / WARP_N);
  int lane_id = threadIdx.x & 63;
  int row_id = lane_id % 16;
  int col_id = lane_id / 16;

  extern __shared__ Element smem[];
  Element* input_lds = (Element*)&(smem);
  Element* qweight_lds = input_lds;

  union_vec_opt<Element, WARP_K / 4> A_reg[WARP_M / mfma_m][STAGES];
  union_vec_opt<Element, WARP_K / 4> B_reg[WARP_N / mfma_n][2][STAGES];
  intx4 C_reg[n_loop_num][(WARP_M/16)*(WARP_N/16)] = {0,0,0,0};

  const bool spare = expert_id == 48;
  const int slot = spare ? 0 : expert_id;
  const uint64_t expert_offset = static_cast<uint64_t>(size_n) * size_k / 2 * slot;
  const uint64_t qweight_offset = expert_offset + bidy * 32 * BLOCK_SIZE_N * n_loop_num;
  const uint64_t weight_scale_offset = stride_bse * slot + bidy * BLOCK_SIZE_N * n_loop_num;
  auto g_qweight = (spare ? replica_weight : qweight) + qweight_offset;
  auto* scales = spare ? replica_scale : weight_scale;
  auto g_weight_scale = scales + weight_scale_offset;

  float b_scale_dwordx4[n_loop_num][8];
  __builtin_amdgcn_sched_barrier(0);
  constexpr int SIZE_K = 0;
  gemm_nt_marlin_prefill_w4a8<
      false, 0, 0, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
      WARP_M, WARP_N, WARP_K, STAGES, GROUP_N, GROUP_K, SIZE_K, Element,
      scalar_t, N_LOOP_NUM, DIRECT_DWORDX4, LDS_SWIZZLE, VECTOR_A>(
      input, g_qweight, input_lds, qweight_lds, input_scale, g_weight_scale,
      size_m, A_reg, B_reg, C_reg, warp_id, size_k, size_k, stride_asm, 1,
      stride_bse, stride_bsn, stride_bsk, bidx);
  __builtin_amdgcn_sched_barrier(0);

  if constexpr (DIRECT_DWORDX4) {
    #pragma unroll
    for (int n_loop = 0; n_loop < n_loop_num; n_loop++) {
      const int scale_base = weight_scale_offset + BLOCK_SIZE_N * n_loop +
                             warp_n_id * WARP_N + col_id * 8;
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        b_scale_dwordx4[n_loop][i] = scales[scale_base + i];
      }
    }
    vmcnt_wait(0);

    auto store_contiguous_row = [&](int n_loop, int min_tile_m, int row) {
      const float a_scale_value = input_scale[row * stride_asm];
      vec_element_8<scalar_t> packed_store_value;
      const int tile_idx = min_tile_m * (WARP_N / mfma_n);
      #pragma unroll
      for (int reg_id = 0; reg_id < 4; reg_id++) {
        scalar_t store_pair[2];
        #pragma unroll
        for (int pair_id = 0; pair_id < 2; pair_id++) {
          const int acc = C_reg[n_loop][tile_idx + pair_id][reg_id] / 16;
          const float scaled =
              static_cast<float>(acc) * a_scale_value *
              b_scale_dwordx4[n_loop][reg_id * 2 + pair_id];
          store_pair[pair_id] = b32_to_b16<scalar_t>(scaled);
        }
        #pragma unroll
        for (int pair_id = 0; pair_id < 2; pair_id++) {
          packed_store_value.data[reg_id * 2 + pair_id] = store_pair[pair_id];
        }
      }
      const int n_index = bidy * BLOCK_SIZE_N * n_loop_num +
                          BLOCK_SIZE_N * n_loop +
                          warp_n_id * WARP_N + col_id * 8;
      constexpr int tile_columns = 512;
      auto* scratch = reinterpret_cast<scalar_t*>(smem);
      *reinterpret_cast<vec_element_8<scalar_t>*>(
          scratch + row_id * tile_columns + n_index % tile_columns) = packed_store_value;
    };

    static_assert(WARP_M == 64 && BLOCK_SIZE_M == 64 && WARP_NUM == 4);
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
    }
  }
}



extern "C" int launch_scheduled_down(const void* input, const void* weight,
                                         float* input_scale, float* weight_scale,
                                         const int32_t* indices, const int32_t* routes,
                                         const uint64_t* peers, const char* replica_weight, float* replica_scale,
                                         int rows, int experts,
                                         int token_capacity, uint64_t combine_offset, const int32_t* tile_order, hipStream_t stream) {
    constexpr unsigned hidden = 5120;
    constexpr unsigned intermediate = 2304;
    if (rows <= 0 || experts <= 0 || token_capacity <= 0 || combine_offset % 16) return hipErrorInvalidValue;
    dim3 grid(1, hidden / (128 * 4), DIVIDE(rows, 64));
    scnet_p3_down_scheduled<
        bhalf_t, char, 4, 64, 128, 64, 64, 32, 64, 1, 1, 2, 4, true, false, false>
        <<<grid, 4 * 64, 16 * 512 * sizeof(bhalf_t), stream>>>(
            static_cast<const char*>(input), static_cast<const char*>(weight), nullptr, input_scale,
            weight_scale, indices, rows, hidden, intermediate, 1, hidden, 1, 1, replica_weight, replica_scale, tile_order, experts,
            peers, routes, token_capacity, combine_offset);
    return hipGetLastError();
}

__global__ void make_peer_keys(const int32_t* routes,int64_t* keys,int32_t* counters,int rows,int capacity,int phase){
 const int tile=blockIdx.x*blockDim.x+threadIdx.x;
 const int tiles=(rows+63)/64;if(tile>=tiles)return;
 int count[8]={};int valid=0;
 for(int j=0;j<64&&tile*64+j<rows;j++){
  int task=routes[tile*64+j];if(task>=0){++count[task/(capacity*6)];++valid;}
 }
 if(!valid){keys[tile]=(int64_t(1)<<40)+tile;return;}
 int peer=0;for(int i=1;i<8;i++)if(count[i]>count[peer])peer=i;
 int ordinal=atomicAdd(counters+peer,1);
 keys[tile]=(int64_t(ordinal)*8+((peer+phase)&7))*128+(64-valid);
}
__global__ void convert_order(const int64_t* input,int32_t* output,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)output[i]=input[i];
}
extern "C" int p3_keys(const int32_t* routes,int64_t* keys,int32_t* counters,int rows,int capacity,int phase,hipStream_t stream){
 auto e=hipMemsetAsync(counters,0,8*sizeof(int32_t),stream);if(e!=hipSuccess)return e;
 int tiles=(rows+63)/64;
 make_peer_keys<<<(tiles+127)/128,128,0,stream>>>(routes,keys,counters,rows,capacity,phase);
 return hipGetLastError();
}
extern "C" int p3_order(const int64_t* input,int32_t* output,int n,hipStream_t stream){
 convert_order<<<(n+255)/256,256,0,stream>>>(input,output,n);return hipGetLastError();
}
