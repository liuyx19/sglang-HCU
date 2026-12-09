#include <hip/hip_runtime.h>
#include <stdint.h>
__global__ void read_data(const uint64_t* peers,int* out){
 int r=threadIdx.x;if(r<8)out[r]=reinterpret_cast<const int*>(peers[r])[0];
}
__global__ void signal_peers(const uint64_t* peers){
 int r=threadIdx.x;if(r<8)__hip_atomic_fetch_add(reinterpret_cast<unsigned*>(peers[r]),1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void await_peers(const unsigned* flags,int* error){
 if(threadIdx.x)return;
 uint64_t start=clock64();
 while(__hip_atomic_load(flags,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)<8){
  if(clock64()-start>2000000000ull){*error=1;return;}
 }
}
extern "C" int probe_read(const void* peers,void* out,hipStream_t stream){
 read_data<<<1,32,0,stream>>>((const uint64_t*)peers,(int*)out);return hipGetLastError();
}
extern "C" int probe_signal(const void* peers,hipStream_t stream){
 signal_peers<<<1,32,0,stream>>>((const uint64_t*)peers);return hipGetLastError();
}
extern "C" int probe_wait(const void* flags,void* error,hipStream_t stream){
 await_peers<<<1,32,0,stream>>>((const unsigned*)flags,(int*)error);return hipGetLastError();
}
