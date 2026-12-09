#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>
#include <mega_moe_dcu/layout.cuh>
#include <mega_moe_dcu/common.cuh>
using namespace deep_gemm::mega;
__device__ bool ready(const uint32_t* flag){return __hip_atomic_load(flag,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)>=10;}

__global__ void combine_ready(const uint8_t* sym,const uint32_t* flags,const int* group_map,
                             uint4* y,int tokens,int capacity,uint64_t ids_offset,
                             uint64_t weights_offset,uint64_t combine_offset,int* error){
 __shared__ int state;
 for(int token=blockIdx.x;token<tokens;token+=gridDim.x){
  auto ids=reinterpret_cast<const int64_t*>(sym+ids_offset)+token*6;
  auto weights=reinterpret_cast<const float*>(sym+weights_offset)+token*6;
  if(threadIdx.x==0){
   uint64_t start=clock64();state=0;
   while(!state){
    bool done=true;
    for(int slot=0;slot<6;slot++)if(ids[slot]>=0 && !ready(flags+token*6+slot))done=false;
    if(done)state=1;
    else if(clock64()-start>4000000000ull){atomicExch(error,1);state=-1;}
   }
  }
  __syncthreads();if(state<0)return;
  asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
  uint64_t owner_slots=0;
  for(int slot=0;slot<6;slot++)if(ids[slot]>=0){
   int owner=group_map?group_map[ids[slot]]:int(ids[slot])/48;
   owner_slots|=uint64_t(1)<<(owner*8+slot);
  }
  auto input=reinterpret_cast<const uint4*>(sym+combine_offset);
  for(int column=threadIdx.x;column<640;column+=blockDim.x){
   float total[8]={};
   for(int owner=0;owner<8;owner++){
    unsigned slots=unsigned(owner_slots>>(owner*8))&255u;if(!slots)continue;
    float partial[8]={};
    do{
     int slot=__builtin_ctz(slots);slots&=slots-1;
     union Pack{uint4 vector;uint16_t bits[8];}v;
     v.vector=input[(int64_t(slot)*capacity+token)*640+column];
     #pragma unroll
     for(int i=0;i<8;i++)partial[i]=fmaf(bf16_bits_to_float(v.bits[i]),weights[slot],partial[i]);
    }while(slots);
    #pragma unroll
    for(int i=0;i<8;i++)total[i]+=bf16_bits_to_float(float_to_bf16_bits(partial[i]));
   }
   union Pack{uint4 vector;uint16_t bits[8];}out;
   #pragma unroll
   for(int i=0;i<8;i++)out.bits[i]=float_to_bf16_bits(total[i]);
   y[int64_t(token)*640+column]=out.vector;
  }
  __syncthreads();
 }
}

__global__ void return_tiles(uint8_t* sym,const uint4* local,const int* routes,const int* indices,
                             const int* active,const uint32_t* flags,int capacity,
                             uint64_t combine_offset,int* error){
 int tiles=(*active+63)/64;
 __shared__ int state;
 for(int tile=blockIdx.x;tile<tiles;tile+=gridDim.x){
  if(indices[tile*64]<0)continue;
  if(threadIdx.x==0){
   uint64_t start=clock64();state=0;
   while(!state){
    if(ready(flags+tile))state=1;
    else if(clock64()-start>4000000000ull){atomicExch(error,1);state=-1;}
   }
  }
  __syncthreads();if(state<0)return;
  asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
  for(int v=threadIdx.x;v<64*640;v+=blockDim.x){
   int row=tile*64+v/640,task=routes[row];if(task<0)continue;
   int peer=task/(capacity*6),slot=task%(capacity*6);
   int remote_row=(slot%6)*capacity+slot/6;
   auto target=reinterpret_cast<uint4*>(dcu_peer_sym_buffer_ptrs(sym)[peer]+combine_offset);
   target[int64_t(remote_row)*640+v%640]=local[int64_t(row)*640+v%640];
  }
  __syncthreads();
 }
 __threadfence_system();
}
extern "C" int seven_ready_combine(const void* sym,const void* flags,const void* groups,void* out,
 int tokens,int capacity,uint64_t ids,uint64_t weights,uint64_t combine,int* error,hipStream_t stream){
 combine_ready<<<16,128,0,stream>>>((const uint8_t*)sym,(const uint32_t*)flags,(const int*)groups,
 (uint4*)out,tokens,capacity,ids,weights,combine,error);return hipGetLastError();
}
extern "C" int seven_return_tiles(void* sym,const void* local,const void* routes,const void* indices,
 const void* active,const void* flags,int capacity,uint64_t combine,int* error,hipStream_t stream){
 return_tiles<<<16,128,0,stream>>>((uint8_t*)sym,(const uint4*)local,(const int*)routes,(const int*)indices,
 (const int*)active,(const uint32_t*)flags,capacity,combine,error);return hipGetLastError();
}
