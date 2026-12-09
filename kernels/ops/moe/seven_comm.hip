#include <hip/hip_runtime.h>
#include <stdint.h>
#include <mega_moe_dcu/layout.cuh>
using namespace deep_gemm::mega;

struct Layout {
 int ranks,experts,capacity,topk,hidden,rank;
 __device__ int64_t input()const{return dcu_input_token_offset(ranks);}
 __device__ int64_t scales()const{return input()+int64_t(capacity)*hidden;}
 __device__ int64_t ids()const{return scales()+int64_t(capacity)*4;}
 __device__ int64_t weights()const{return ids()+int64_t(capacity)*topk*8;}
};

__global__ void build_tasks(uint8_t* sym,int* meta,Layout p,int tokens){
 int slot=blockIdx.x*blockDim.x+threadIdx.x;
 if(slot>=tokens*p.topk)return;
 int64_t e=reinterpret_cast<const int64_t*>(sym+p.ids())[slot];
 if(e<0 || e>=p.experts)return;
 int target=e/(p.experts/p.ranks);
 int i=atomicAdd(meta+target,1);
 meta[8+target*p.capacity*p.topk+i]=slot;
}

__global__ void task_prefix(const uint64_t* peers,int* prefix,int target){
 if(threadIdx.x)return;
 int total=0;prefix[0]=0;
 for(int s=0;s<8;s++){
  total+=reinterpret_cast<const int*>(peers[s])[target];prefix[s+1]=total;
 }
}

template<bool Fill>
__global__ void compact_tasks(uint8_t* sym,const uint64_t* peers,const int* prefix,
                              int* counts,const int* offsets,int* routes,int* indices,
                              int* inverse,float* route_weights,Layout p){
 int total=prefix[8];
 for(int task=blockIdx.x*blockDim.x+threadIdx.x;task<total;task+=gridDim.x*blockDim.x){
  int source=0;while(source<7 && task>=prefix[source+1])source++;
  auto meta=reinterpret_cast<const int*>(peers[source]);
  int slot=meta[8+p.rank*p.capacity*p.topk+task-prefix[source]];
  auto remote=dcu_peer_sym_buffer_ptrs(sym)[source];
  int local=int(reinterpret_cast<const int64_t*>(remote+p.ids())[slot])-p.rank*(p.experts/8);
  if(local<0 || local>=p.experts/8)continue;
  int pos=atomicAdd(counts+local,1);
  if constexpr(Fill){
   int row=offsets[local]+pos;
   int global=source*p.capacity*p.topk+slot;
   routes[row]=global;indices[row]=local;inverse[global]=row;
   route_weights[global]=reinterpret_cast<const float*>(remote+p.weights())[slot];
  }
 }
}

__global__ void expert_offsets(const int* counts,int* offsets,int experts){
 if(threadIdx.x)return;
 int total=0;
 for(int e=0;e<experts;e++){offsets[e]=total;total+=(counts[e]+63)/64*64;}
 offsets[experts]=total;
}

// Preserve the baseline's one remote read per (source token,target rank).
__global__ void gather_tokens(uint8_t* sym,const int* inverse,int4* x,float* scale,Layout p){
 int source=(blockIdx.x+p.rank)&7,token=blockIdx.x>>3;
 int base=(source*p.capacity+token)*6;
 unsigned slots=0;
 for(int j=0;j<6;j++)if(inverse[base+j]>=0)slots|=1u<<j;
 if(!slots)return;
 auto peer=dcu_peer_sym_buffer_ptrs(sym)[source];
 int columns=p.hidden/16;
 auto input=reinterpret_cast<const int4*>(peer+p.input())+int64_t(token)*columns;
 for(int column=threadIdx.x;column<columns;column+=blockDim.x){
  int4 v=input[column];
  for(unsigned remaining=slots;remaining;remaining&=remaining-1){
   int j=__builtin_ctz(remaining);x[int64_t(inverse[base+j])*columns+column]=v;
  }
 }
 if(threadIdx.x==0){
  float s=reinterpret_cast<const float*>(peer+p.scales())[token];
  for(unsigned remaining=slots;remaining;remaining&=remaining-1)scale[inverse[base+__builtin_ctz(remaining)]]=s;
 }
}

extern "C" int seven_build_tasks(void* sym,int* meta,int experts,int capacity,int tokens,int rank,hipStream_t stream){
 Layout p{8,experts,capacity,6,5120,rank};
 build_tasks<<<(tokens*6+255)/256,256,0,stream>>>((uint8_t*)sym,meta,p,tokens);
 return hipGetLastError();
}

extern "C" int seven_count_tasks(void* sym,const uint64_t* peers,int* prefix,int* counts,
                                 int* offsets,int experts,int capacity,int rank,hipStream_t stream){
 Layout p{8,experts,capacity,6,5120,rank};
 task_prefix<<<1,32,0,stream>>>(peers,prefix,rank);
 compact_tasks<false><<<512,256,0,stream>>>((uint8_t*)sym,peers,prefix,counts,nullptr,nullptr,nullptr,nullptr,nullptr,p);
 expert_offsets<<<1,32,0,stream>>>(counts,offsets,experts/8);
 return hipGetLastError();
}

extern "C" int seven_gather_tasks(void* sym,const uint64_t* peers,const int* prefix,int* counts,
                                  const int* offsets,int* routes,int* indices,int* inverse,float* weights,
                                  void* x,float* scale,int experts,int capacity,int rank,hipStream_t stream){
 Layout p{8,experts,capacity,6,5120,rank};
 compact_tasks<true><<<512,256,0,stream>>>((uint8_t*)sym,peers,prefix,counts,offsets,routes,indices,inverse,weights,p);
 gather_tokens<<<8*capacity,128,0,stream>>>((uint8_t*)sym,inverse,(int4*)x,scale,p);
 return hipGetLastError();
}

// D3 keeps every 64-row GEMM tile within one expert and one source rank, so
// native buffer-to-LDS A loads can use one wave-uniform remote descriptor.
template<bool Fill>
__global__ void source_group_tasks(uint8_t* sym,int* counts,const int* offsets,
                                  int* routes,int* indices,int* inverse,float* weights,
                                  float* scales,Layout p){
 int limit=8*p.capacity*6;
 for(int task=blockIdx.x*blockDim.x+threadIdx.x;task<limit;task+=gridDim.x*blockDim.x){
  int source=task/(p.capacity*6),slot=task%(p.capacity*6),token=slot/6;
  auto peer=dcu_peer_sym_buffer_ptrs(sym)[source];
  if(token>=*dcu_runtime_num_tokens_ptr(peer,8))continue;
  int e=int(reinterpret_cast<const int64_t*>(peer+p.ids())[slot]);
  int local=e-p.rank*(p.experts/8);
  if(local<0 || local>=p.experts/8)continue;
  int group=local*8+source;
  int pos=atomicAdd(counts+group,1);
  if constexpr(Fill){
   int row=offsets[group]+pos;
   routes[row]=task;indices[row]=local;inverse[task]=row;
   weights[task]=reinterpret_cast<const float*>(peer+p.weights())[slot];
   scales[row]=reinterpret_cast<const float*>(peer+p.scales())[token];
  }
 }
}

extern "C" int seven_source_count(void* sym,int* counts,int* offsets,int experts,
                                  int capacity,int rank,hipStream_t stream){
 Layout p{8,experts,capacity,6,5120,rank};
 source_group_tasks<false><<<1024,256,0,stream>>>((uint8_t*)sym,counts,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,p);
 expert_offsets<<<1,32,0,stream>>>(counts,offsets,experts);
 return hipGetLastError();
}

extern "C" int seven_source_layout(void* sym,int* counts,const int* offsets,int* routes,
                                   int* indices,int* inverse,float* weights,float* scales,
                                   int experts,int capacity,int rank,hipStream_t stream){
 Layout p{8,experts,capacity,6,5120,rank};
 source_group_tasks<true><<<1024,256,0,stream>>>((uint8_t*)sym,counts,offsets,routes,indices,inverse,weights,scales,p);
 return hipGetLastError();
}
