#include <hip/hip_runtime.h>
#include <stdint.h>
#include <mega_moe_dcu/layout.cuh>
using namespace deep_gemm::mega;
struct L {
 int experts,capacity,rank;
 __device__ int64_t input()const{return dcu_input_token_offset(8);}
 __device__ int64_t scale()const{return input()+int64_t(capacity)*5120;}
 __device__ int64_t ids()const{return scale()+int64_t(capacity)*4;}
 __device__ int64_t weights()const{return ids()+int64_t(capacity)*6*8;}
};
__global__ void count_peer(uint8_t* sym,int* counts,L p){
 int task=blockIdx.x*blockDim.x+threadIdx.x;
 if(task>=8*p.capacity*6)return;
 int source=task/(p.capacity*6),slot=task%(p.capacity*6);
 auto* peer=dcu_peer_sym_buffer_ptrs(sym)[source];
 if(slot/6>=*dcu_runtime_num_tokens_ptr(peer,8))return;
 int local=int(reinterpret_cast<const int64_t*>(peer+p.ids())[slot])-p.rank*(p.experts/8);
 if(local<0||local>=p.experts/8)return;
 atomicAdd(counts+local*8+source,1);
}
__global__ void offsets_peer(const int* counts,int* offsets,int* bases,int experts){
 if(threadIdx.x)return;
 int total=0;
 for(int e=0;e<experts;e++){
  offsets[e]=total;int running=0;
  for(int s=0;s<8;s++){bases[e*8+s]=total+running;running+=counts[e*8+s];}
  total+=(running+63)/64*64;
 }
 offsets[experts]=total;
}
__global__ void fill_peer(uint8_t* sym,int* counter,const int* bases,int* routes,int* indices,
                          int* inverse,float* weights,L p){
 int task=blockIdx.x*blockDim.x+threadIdx.x;
 if(task>=8*p.capacity*6)return;
 int source=task/(p.capacity*6),slot=task%(p.capacity*6);
 auto* peer=dcu_peer_sym_buffer_ptrs(sym)[source];
 if(slot/6>=*dcu_runtime_num_tokens_ptr(peer,8))return;
 int local=int(reinterpret_cast<const int64_t*>(peer+p.ids())[slot])-p.rank*(p.experts/8);
 if(local<0||local>=p.experts/8)return;
 int row=bases[local*8+source]+atomicAdd(counter+local*8+source,1);
 routes[row]=task;indices[row]=local;inverse[task]=row;
 weights[task]=reinterpret_cast<const float*>(peer+p.weights())[slot];
}
// The existing one-remote-read-per-source-token algorithm is retained.
__global__ void gather_once(uint8_t* sym,const int* inverse,int4* x,float* scale,L p){
 int source=(blockIdx.x+p.rank)&7,token=blockIdx.x>>3;
 int base=(source*p.capacity+token)*6;unsigned slots=0;
 for(int s=0;s<6;s++)if(inverse[base+s]>=0)slots|=1u<<s;
 if(!slots)return;
 auto* peer=dcu_peer_sym_buffer_ptrs(sym)[source];
 const int4* input=reinterpret_cast<const int4*>(peer+p.input())+int64_t(token)*320;
 for(int c=threadIdx.x;c<320;c+=blockDim.x){
  int4 v=input[c];unsigned rest=slots;
  do{int s=__builtin_ctz(rest);rest&=rest-1;x[int64_t(inverse[base+s])*320+c]=v;}while(rest);
 }
 if(threadIdx.x==0){float v=reinterpret_cast<const float*>(peer+p.scale())[token];
  do{int s=__builtin_ctz(slots);slots&=slots-1;scale[inverse[base+s]]=v;}while(slots);
 }
}
extern "C" int p2_count(uint8_t* sym,int* counts,int* offsets,int* bases,int experts,int capacity,int rank,hipStream_t stream){
 L p{experts,capacity,rank};
 hipError_t e=hipMemsetAsync(counts,0,(experts/8)*8*sizeof(int),stream);if(e!=hipSuccess)return e;
 count_peer<<<(8*capacity*6+255)/256,256,0,stream>>>(sym,counts,p);
 offsets_peer<<<1,64,0,stream>>>(counts,offsets,bases,experts/8);
 return hipGetLastError();
}
extern "C" int p2_gather(uint8_t* sym,int* counters,const int* bases,int* routes,int* indices,
                         int* inverse,float* weights,int4* x,float* scale,int experts,int capacity,int rank,hipStream_t stream){
 L p{experts,capacity,rank};
 hipError_t e=hipMemsetAsync(counters,0,(experts/8)*8*sizeof(int),stream);if(e!=hipSuccess)return e;
 fill_peer<<<(8*capacity*6+255)/256,256,0,stream>>>(sym,counters,bases,routes,indices,inverse,weights,p);
 gather_once<<<8*capacity,128,0,stream>>>(sym,inverse,x,scale,p);
 return hipGetLastError();
}
