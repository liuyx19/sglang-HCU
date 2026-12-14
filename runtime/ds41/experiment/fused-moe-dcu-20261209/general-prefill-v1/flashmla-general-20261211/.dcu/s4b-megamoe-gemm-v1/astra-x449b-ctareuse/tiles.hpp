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
    // A tile and 4 packed B panels advance through a circular short-distance FIFO.
    static_assert(BLOCK_M==64 && BLOCK_N==128 && BLOCK_K==64 && WARP_NUM==4);
    static_assert(WARP_M==64 && WARP_N==32 && WARP_K==64 && STAGE==2 && N_LOOP_NUM==4);
    const int Kloc=SIZE_K?SIZE_K:seqlen_A_stride, groups=Kloc/128, N=scale_B_stride_e;
    if(groups<=0)return;
    const int lane=threadIdx.x&63;
    const int r=lane/4,c=lane%4;
    const int arow=std::min(bidx*BLOCK_M+warp_id*16+r, max_n_len_offset-1);
    const int av=arow*Kloc+c*16;
    const int bv=warp_id*1024+lane*16;
    const int put=warp_id*64+c*16+(r^(c<<1));
    const int get=(lane/16)*16+((lane%16)^((lane/16)<<1));
    intx4 ar[2],br[4][2];

    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(input_ptr,ar[0],(0)*128,av);
    buffer_load_reg_dwordx4_w4a8<false>(input_ptr,ar[1],(0)*128+64,av);
    __builtin_amdgcn_sched_barrier(0);

    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[0][0],(0)*64*N+(0)*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[0][1],(0)*64*N+(0)*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);

    vmcnt_only_wait(2);
    {
        intx4* next=reinterpret_cast<intx4*>(A_lds);
    next[put]=ar[0]; next[put+256]=ar[1];
    __builtin_amdgcn_sched_barrier(0);
    }

    int g=0;
    #pragma unroll 1
    for(;g+1<groups;++g){

    intx4* bank=reinterpret_cast<intx4*>(A_lds)+(g&1)*512;

    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);


    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[1][0],(g)*64*N+(128)*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[1][1],(g)*64*N+(128)*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);


    #pragma unroll
    for(int m=0;m<4;m++){
      #pragma unroll
      for(int h=0;h<2;h++){
        A_reg[m][h].int4_array[0]=__builtin_bit_cast(vec<Element,16>,bank[h*256+m*64+get]);
      }
    }
    __builtin_amdgcn_sched_barrier(0);

    vmcnt_only_wait(2);
    {
      constexpr int p=0;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }
    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(input_ptr,ar[0],(g+1)*128,av);
    buffer_load_reg_dwordx4_w4a8<false>(input_ptr,ar[1],(g+1)*128+64,av);
    __builtin_amdgcn_sched_barrier(0);
    vmcnt_only_wait(2);
    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[2][0],(g)*64*N+(256)*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[2][1],(g)*64*N+(256)*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);
    {
      constexpr int p=1;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }
    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[3][0],(g)*64*N+(384)*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[3][1],(g)*64*N+(384)*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);
    vmcnt_only_wait(4);
    intx4* next=reinterpret_cast<intx4*>(A_lds)+((g+1)&1)*512;
    next[put]=ar[0]; next[put+256]=ar[1];
    __builtin_amdgcn_sched_barrier(0);
    vmcnt_only_wait(2);
    {
      constexpr int p=2;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }
    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[0][0],(g+1)*64*N+(0)*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[0][1],(g+1)*64*N+(0)*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);
    vmcnt_only_wait(2);
    {
      constexpr int p=3;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }
    }
    {

    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[1][0],(g)*64*N+(128)*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[1][1],(g)*64*N+(128)*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);

    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[2][0],(g)*64*N+(256)*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[2][1],(g)*64*N+(256)*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);

    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[3][0],(g)*64*N+(384)*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[3][1],(g)*64*N+(384)*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);
    vmcnt_only_wait(0);

    intx4* bank=reinterpret_cast<intx4*>(A_lds)+(g&1)*512;

    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);

    #pragma unroll
    for(int m=0;m<4;m++){
      #pragma unroll
      for(int h=0;h<2;h++){
        A_reg[m][h].int4_array[0]=__builtin_bit_cast(vec<Element,16>,bank[h*256+m*64+get]);
      }
    }
    __builtin_amdgcn_sched_barrier(0);

    {
      constexpr int p=0;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }

    {
      constexpr int p=1;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }

    {
      constexpr int p=2;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }

    {
      constexpr int p=3;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }
    }

    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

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
__forceinline__ __device__ void  gemm_paired_w4a8(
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
    // A tile and 4 packed B panels advance through a circular short-distance FIFO.
    static_assert(BLOCK_M==64 && BLOCK_N==128 && BLOCK_K==64 && WARP_NUM==4);
    static_assert(WARP_M==64 && WARP_N==32 && WARP_K==64 && STAGE==2 && N_LOOP_NUM==4);
    const int Kloc=SIZE_K?SIZE_K:seqlen_A_stride, groups=Kloc/128, N=scale_B_stride_e;
    if(groups<=0)return;
    const int lane=threadIdx.x&63;
    const int r=lane/4,c=lane%4;
    const int arow=std::min(bidx*BLOCK_M+warp_id*16+r, max_n_len_offset-1);
    const int av=arow*Kloc+c*16;
    const int bv=warp_id*1024+lane*16;
    const int put=warp_id*64+c*16+(r^(c<<1));
    const int get=(lane/16)*16+((lane%16)^((lane/16)<<1));
    intx4 ar[2],br[4][2];

    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(input_ptr,ar[0],(0)*128,av);
    buffer_load_reg_dwordx4_w4a8<false>(input_ptr,ar[1],(0)*128+64,av);
    __builtin_amdgcn_sched_barrier(0);

    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[0][0],(0)*64*N+(0 + 0*(N/2))*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[0][1],(0)*64*N+(0 + 0*(N/2))*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);

    vmcnt_only_wait(2);
    {
        intx4* next=reinterpret_cast<intx4*>(A_lds);
    next[put]=ar[0]; next[put+256]=ar[1];
    __builtin_amdgcn_sched_barrier(0);
    }

    int g=0;
    #pragma unroll 1
    for(;g+1<groups;++g){

    intx4* bank=reinterpret_cast<intx4*>(A_lds)+(g&1)*512;

    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);


    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[1][0],(g)*64*N+(128 + 0*(N/2))*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[1][1],(g)*64*N+(128 + 0*(N/2))*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);


    #pragma unroll
    for(int m=0;m<4;m++){
      #pragma unroll
      for(int h=0;h<2;h++){
        A_reg[m][h].int4_array[0]=__builtin_bit_cast(vec<Element,16>,bank[h*256+m*64+get]);
      }
    }
    __builtin_amdgcn_sched_barrier(0);

    vmcnt_only_wait(2);
    {
      constexpr int p=0;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }
    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(input_ptr,ar[0],(g+1)*128,av);
    buffer_load_reg_dwordx4_w4a8<false>(input_ptr,ar[1],(g+1)*128+64,av);
    __builtin_amdgcn_sched_barrier(0);
    vmcnt_only_wait(2);
    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[2][0],(g)*64*N+(0 + 1*(N/2))*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[2][1],(g)*64*N+(0 + 1*(N/2))*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);
    {
      constexpr int p=1;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }
    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[3][0],(g)*64*N+(128 + 1*(N/2))*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[3][1],(g)*64*N+(128 + 1*(N/2))*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);
    vmcnt_only_wait(4);
    intx4* next=reinterpret_cast<intx4*>(A_lds)+((g+1)&1)*512;
    next[put]=ar[0]; next[put+256]=ar[1];
    __builtin_amdgcn_sched_barrier(0);
    vmcnt_only_wait(2);
    {
      constexpr int p=2;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }
    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[0][0],(g+1)*64*N+(0 + 0*(N/2))*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[0][1],(g+1)*64*N+(0 + 0*(N/2))*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);
    vmcnt_only_wait(2);
    {
      constexpr int p=3;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }
    }
    {

    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[1][0],(g)*64*N+(128 + 0*(N/2))*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[1][1],(g)*64*N+(128 + 0*(N/2))*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);

    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[2][0],(g)*64*N+(0 + 1*(N/2))*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[2][1],(g)*64*N+(0 + 1*(N/2))*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);

    __builtin_amdgcn_sched_barrier(0);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[3][0],(g)*64*N+(128 + 1*(N/2))*32,bv);
    buffer_load_reg_dwordx4_w4a8<false>(weight_ptr,br[3][1],(g)*64*N+(128 + 1*(N/2))*32+N*32,bv);
    __builtin_amdgcn_sched_barrier(0);
    vmcnt_only_wait(0);

    intx4* bank=reinterpret_cast<intx4*>(A_lds)+(g&1)*512;

    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);

    #pragma unroll
    for(int m=0;m<4;m++){
      #pragma unroll
      for(int h=0;h<2;h++){
        A_reg[m][h].int4_array[0]=__builtin_bit_cast(vec<Element,16>,bank[h*256+m*64+get]);
      }
    }
    __builtin_amdgcn_sched_barrier(0);

    {
      constexpr int p=0;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }

    {
      constexpr int p=1;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }

    {
      constexpr int p=2;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }

    {
      constexpr int p=3;
      #pragma unroll
      for(int h=0;h<2;h++){
        vec<Element,8> packed[2][2];
        #pragma unroll
        for(int it=0;it<2;it++){
          #pragma unroll
          for(int kt=0;kt<2;kt++){
            const uint32_t x=uint32_t(br[p][h][2*it+kt]);
            vec<uint32_t,2> pair={x&0xf0f0f0f0u,(x<<4)&0xf0f0f0f0u};
            packed[it][kt]=__builtin_bit_cast(vec<Element,8>,pair);
          }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
          #pragma unroll
          for(int it=0;it<2;it++){
            #pragma unroll
            for(int kt=0;kt<2;kt++){
              const auto a8=__builtin_bit_cast(vec<Element,8>,A_reg[m][h].int8t_array[kt]);
              if constexpr(ABC_ORDER)
                C_reg[p][2*m+it]=mmac<Element>(a8,packed[it][kt],C_reg[p][2*m+it]);
              else
                C_reg[p][2*m+it]=mmac<Element>(packed[it][kt],a8,C_reg[p][2*m+it]);
            }
          }
        }
      }
    }
    }

    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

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


__device__ uint16_t silu_bf16_values[65536];
__global__ void populate_silu_bf16(){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const float g=fminf(from_bf16(static_cast<uint16_t>(i)),10.f);
    const float s=g/(1.f+__builtin_amdgcn_exp2f(-g*1.44269504088896340736f));
    silu_bf16_values[i]=static_cast<uint16_t>(__float_as_uint(round_bf16(s))>>16);
}
__device__ __forceinline__ float read_silu_bf16(float g){
    const unsigned bits=__float_as_uint(g)>>16;
    return from_bf16(silu_bf16_values[bits]);
}
__device__ int8_t quantize(float value) {
    const float rounded = nearbyintf(value);
    return static_cast<int8_t>(rounded < -128.0f ? -128.0f :
                               rounded > 127.0f ? 127.0f : rounded);
}

template <bool RoundSilu>
__device__ __noinline__
void wave_swiglu(const BF16x4* __restrict__ gate_up, I8x4* __restrict__ activation,
                 float* __restrict__ scales, const int32_t* __restrict__ rows,
                 int first, int count, int step, float limit) {
    const int lane = threadIdx.x % kWaveSize;
    const int wave = threadIdx.x / kWaveSize;

    constexpr int kRowVectors = kWidth / kValuesPerVector;

    for (int row = first + wave; row < count;
         row += step) {
        const auto* gate = gate_up + row * kRowVectors;
        const auto* up = gate + kRowVectors;
        float values[kVectors][kValuesPerVector];
        float amax = 0.0f;

        #pragma unroll
        for (int vector = 0; vector < kVectors; ++vector) {
            const int column = vector * kWaveSize + lane;
            const BF16x4 gates = gate[column];
            #pragma unroll
            for (int i=0;i<kValuesPerVector;++i) {
                const float value=from_bf16(gates[i]);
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
__device__ __forceinline__ void W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_CONTIGUOUS_compact(
  int bidx, int bidy, const Element* __restrict__ input,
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
  uint32_t num_experts
) {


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
  const uint64_t qweight_offset = expert_offset + bidy * 32 * BLOCK_SIZE_N * 2;
  const uint64_t weight_scale_offset = stride_bse * slot + bidy * BLOCK_SIZE_N * 2;
  auto g_qweight = (spare ? replica_weight : qweight) + qweight_offset;
  auto* scales = spare ? replica_scale : weight_scale;
  auto g_weight_scale = scales + weight_scale_offset;

  float b_scale_dwordx4[n_loop_num][8];
  __builtin_amdgcn_sched_barrier(0);
  constexpr int SIZE_K = 0;
  gemm_paired_w4a8<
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
      const int scale_base = weight_scale_offset + BLOCK_SIZE_N * (n_loop % 2) + (n_loop / 2) * 2304 +
                             warp_n_id * WARP_N + col_id * 8;
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        b_scale_dwordx4[n_loop][i] = scales[scale_base + i];
      }
    }
    bool active_rows[4];float scale_in[4];
    #pragma unroll
    for(int m=0;m<4;m++){
        const int row=block_m_base+16*m+row_id;
        active_rows[m]=full_contiguous_block || (row<size_m && m_indices[row]==expert_id);
        scale_in[m]=active_rows[m]?input_scale[row*stride_asm]:0.f;
    }
    vmcnt_wait(0);

    auto store_contiguous_row = [&](int n_loop, int min_tile_m, int row) {
      if(n_loop>=2)return;
      const float a_scale_value = scale_in[min_tile_m];
      vec_element_8<scalar_t> packed_store_value;
      const int tile_idx = min_tile_m * (WARP_N / mfma_n);
      #pragma unroll
      for (int reg_id = 0; reg_id < 4; reg_id++) {
        scalar_t store_pair[2];
        #pragma unroll
        for (int pair_id = 0; pair_id < 2; pair_id++) {
          const int acc = C_reg[n_loop][tile_idx + pair_id][reg_id] >> 4;
          const float scaled =
              static_cast<float>(acc) * a_scale_value *
              b_scale_dwordx4[n_loop][reg_id * 2 + pair_id];
          float g=float(b32_to_b16<scalar_t>(scaled));
          int up_acc=C_reg[n_loop+2][tile_idx+pair_id][reg_id] >> 4;
          float u=float(b32_to_b16<scalar_t>(float(up_acc)*a_scale_value*b_scale_dwordx4[n_loop+2][reg_id*2+pair_id]));
          u=fmaxf(-10.f,fminf(u,10.f));
          float sr=read_silu_bf16(g);
          store_pair[pair_id]=b32_to_b16<scalar_t>(sr*u);
        }
        #pragma unroll
        for (int pair_id = 0; pair_id < 2; pair_id++) {
          packed_store_value.data[reg_id * 2 + pair_id] = store_pair[pair_id];
        }
      }
      const int n_index = bidy * BLOCK_SIZE_N * 2 +
                          BLOCK_SIZE_N * n_loop +
                          warp_n_id * WARP_N + col_id * 8;
      *reinterpret_cast<vec_element_8<scalar_t>*>(
          &output[static_cast<int64_t>(row) * 2304 + n_index]) =
          packed_store_value;
    };

    static_assert(WARP_M==BLOCK_SIZE_M && BLOCK_SIZE_M==64 && n_loop_num==4);
    #pragma unroll
    for(int m=0;m<4;m++){
        if(active_rows[m]){
            const int row=block_m_base+16*m+row_id;
            store_contiguous_row(0,m,row);
            store_contiguous_row(1,m,row);
        }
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
__device__ __forceinline__ void scnet_p3_down_scheduled(
  int bidx, int bidy, const Element* __restrict__ input,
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
  uint64_t combine_offset,
  const char* ready_rows
) {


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
          const int acc = C_reg[n_loop][tile_idx + pair_id][reg_id] >> 4;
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
      constexpr int tile_columns = BLOCK_SIZE_N * N_LOOP_NUM;
      auto* scratch = reinterpret_cast<scalar_t*>(smem);
      *reinterpret_cast<vec_element_8<scalar_t>*>(
          scratch + row_id * tile_columns + n_index % tile_columns) = packed_store_value;
    };

    static_assert(WARP_M == 64 && BLOCK_SIZE_M == 64 && WARP_NUM == 4);
    constexpr int tile_columns = BLOCK_SIZE_N * N_LOOP_NUM;
    auto* scratch = reinterpret_cast<vec<unsigned,4>*>(smem);
    using Out16=vec<unsigned,4>;
    using Global16=Out16 __attribute__((address_space(1)));
    static_assert(sizeof(Out16)==sizeof(uint4));
    constexpr int rows_per_wave=16;
    static_assert(BLOCK_SIZE_M==64 && WARP_NUM==4 && sizeof(uint64_t)==8);
    const auto* queue=reinterpret_cast<const uint64_t*>(ready_rows)+uint64_t(block_m_base)*(5120/8);
    const uint64_t base_out=lane_id<rows_per_wave?queue[warp_id*16+lane_id]:0;
    const uint64_t out_row=base_out?base_out+uint64_t(bidy)*(512*2):0;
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
      #pragma unroll
      for(int packet=0;packet<4;++packet){
        const int src=tile_m*4+packet;
        const uint32_t lo=__builtin_amdgcn_readlane(uint32_t(out_row),src);
        const uint32_t hi=__builtin_amdgcn_readlane(uint32_t(out_row>>32),src);
        const uint64_t ptr=uint64_t(lo)|(uint64_t(hi)<<32);
        if(ptr!=0){
          const int wave_row=warp_id+packet*4;
          ((Global16*)ptr)[lane_id]=scratch[wave_row*64+lane_id];
        }
      }
      __syncthreads();
    }
  }
}
