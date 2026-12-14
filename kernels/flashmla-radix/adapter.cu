#include "api/launch.cu"
extern "C" int scnet_sparse_prefill(void* q,void* kv,int32_t* ids,float* sink,int32_t* len,void* out,float* max,float* lse,int nq,int nk,int k,float s,uintptr_t st){return flashmla_hcu_sparse_prefill(q,kv,ids,sink,len,out,max,lse,nq,nk,k,s,st);}
