// SPDX-License-Identifier: Apache-2.0
// Top-K arithmetic adapted from HYGON LightOp and the exact-order local gate.
// New design: sequential-K, M-reuse, column producers and last-producer Top-K.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
template<class T,int N> using vec=__attribute__((__vector_size__(sizeof(T)*N))) T;
using bhalf_t=__hip_bfloat16;using F4=vec<float,4>;using B4=vec<short,4>;
struct alignas(16) B8{B4 lo,hi;};
namespace gate_v1 {
// Four-way local sorting and cursor merge follows DeepGEMM MegaGate's
// algorithm; retain native serial TopK normalization and native tie policy.
__device__ __forceinline__ void gate_swap(float& a,int& ia,float& b,int& ib){
 if(b>a || (b==a && ib<ia)){float v=a;a=b;b=v;int i=ia;ia=ib;ib=i;}
}

template<int Control> __device__ __forceinline__ void dpp_best(float& best,int& expert){
 float v=__builtin_bit_cast(float,__builtin_amdgcn_mov_dpp(__builtin_bit_cast(int,best),Control,0xf,0xf,false));
 int e=__builtin_amdgcn_mov_dpp(expert,Control,0xf,0xf,false);
 if(v>best||(v==best&&e<expert)){best=v;expert=e;}
}
template<int BM,int BN>
__global__ __launch_bounds__(256) void gate(
 const bhalf_t* x,const bhalf_t* weight,const float* bias,float* score_buffer,
 int* counters,float* weights,int* ids,int* logical,float* logits,
 const void* physical_map,int map_bytes,const void* valid_rows,int count_bytes,int rows){
 constexpr int Experts=384,Hidden=5120,TopK=6,MT=BM/16,NT=BN/64;
 static_assert(BM%16==0 && BN%64==0 && Experts%BN==0);
 const int wave=threadIdx.x/64,lane=threadIdx.x%64,r=lane%16,cg=lane/16;
 const int token_base=blockIdx.y*BM;
 F4 acc[MT][NT];
 #pragma unroll
 for(int m=0;m<MT;++m)for(int n=0;n<NT;++n)acc[m][n]=F4{};
 for(int base=0;base<Hidden;base+=32){
  B8 av[MT];
  #pragma unroll
  for(int m=0;m<MT;++m){int row=token_base+m*16+r;av[m]=B8{};if(row<rows)av[m]=*reinterpret_cast<const B8*>(x+row*Hidden+base+cg*8);}
  #pragma unroll
  for(int n=0;n<NT;++n){
   int expert=blockIdx.x*BN+wave*(BN/4)+n*16+r;
   B8 bv=*reinterpret_cast<const B8*>(weight+expert*Hidden+base+cg*8);
   #pragma unroll
   for(int m=0;m<MT;++m){
    acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.lo,av[m].lo,acc[m][n]);
    acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.hi,av[m].hi,acc[m][n]);
   }
  }
 }
 #pragma unroll
 for(int m=0;m<MT;++m){
  #pragma unroll
  for(int n=0;n<NT;++n){
   int expert=blockIdx.x*BN+wave*(BN/4)+n*16+r;
   #pragma unroll
   for(int j=0;j<4;++j){
    int token=token_base+m*16+cg+j*4;
    if(token<rows){float z=float(bhalf_t(acc[m][n][j]));float s=sqrtf(z>20.f?z:log1pf(__expf(z)));
     score_buffer[token*Experts+expert]=s;if(logits)logits[token*Experts+expert]=z;}
   }
  }
 }
 // All writers release payload before the leader adds completion credit.
 __threadfence();__syncthreads();
 __shared__ int last;
 if(threadIdx.x==0){int prior=__hip_atomic_fetch_add(counters+blockIdx.y,1,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);last=(prior==Experts/BN-1);}
 __syncthreads();if(!last)return;
 (void)__hip_atomic_load(counters+blockIdx.y,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
 asm volatile("buffer_wbinvl1_vol" ::: "memory");
    for(int row=wave;row<BM;row+=4){
        int token=token_base+row;
        if(token>=rows)continue;
        float choices[8],routes[8];bool remaining[8];
        #pragma unroll
        for(int j=0;j<8;++j){
            int e=lane*8+j;float score=0.f;
            if(e<Experts)score=score_buffer[token*Experts+e];
            routes[j]=score;choices[j]=e<Experts?score+(bias?bias[e]:0.f):-__builtin_inff();
            if(choices[j]!=choices[j])choices[j]=__builtin_inff();
            remaining[j]=e<Experts;
        }
        float stored=0.f,sum=0.f;int selected=0;
        #pragma unroll
        for(int step=0;step<TopK;++step){
            float best=-__builtin_inff();int expert=Experts+1;
            #pragma unroll
            for(int j=0;j<8;++j){
                int e=lane*8+j;
                if(remaining[j] && (choices[j]>best || (choices[j]==best && e<expert))){best=choices[j];expert=e;}
            }
            #pragma unroll
            for(int delta=32;delta;delta/=2){
                float other=__shfl_xor(best,delta,64);int other_id=__shfl_xor(expert,delta,64);
                if(other>best || (other==best && other_id<expert)){best=other;expert=other_id;}
            }
            int owner=expert/8,offset=expert%8;float value=0.f;
            if(lane==owner){remaining[offset]=false;choices[offset]=-__builtin_inff();value=routes[offset];}
            float chosen=__shfl(value,owner,64);sum+=chosen;
            if(lane==step){stored=chosen;selected=expert;}
        }
        if(lane<TopK){
            int valid=rows;
            if(valid_rows)valid=count_bytes==8?int(*static_cast<const int64_t*>(valid_rows)):*static_cast<const int*>(valid_rows);
            bool active=token<valid;
            int physical=selected;
            if(physical_map)physical=map_bytes==8?int(static_cast<const int64_t*>(physical_map)[selected]):static_cast<const int*>(physical_map)[selected];
            int at=token*TopK+lane;
            // Match native topk_ids_postprocess: padding masks IDs only.
            weights[at]=stored/(sum>0.f?sum:1.f);
            ids[at]=active?physical:-1;
            if(logical)logical[at]=selected;
        }
    }
 __syncthreads();if(threadIdx.x==0)__hip_atomic_store(counters+blockIdx.y,0,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
}
template<int BM,int BN,bool Prefetch,int GW=64,bool Sorted=false,bool Lookup=false,bool Dpp=false>
__global__ __launch_bounds__(256,(BN==384?1:2)) void gate_lds(
 const bhalf_t* x,const bhalf_t* weight,const float* bias,float* score_buffer,
 int* counters,float* weights,int* ids,int* logical,float* logits,
 const void* physical_map,int map_bytes,const void* valid_rows,int count_bytes,int rows,const float* score_lut){
 constexpr int Experts=384,Hidden=5120,TopK=6,MT=BM/16,NT=BN/64,BK=64;
 constexpr int AC=BM*BK/8/256,BC=BN*BK/8/256;
 const int wave=threadIdx.x/64,lane=threadIdx.x%64,r=lane%16,cg=lane/16;
 const int token_base=blockIdx.y*BM;
 __shared__ union { B8 tiles[(BM+BN)*BK/8]; float local_scores[(BN==384?BM*384:1)]; } lds;
 B8* as=lds.tiles;B8* bs=lds.tiles+BM*BK/8;
 B8 pa[AC],pb[BC];
 auto load=[&](int k){
  #pragma unroll
  for(int v=0;v<AC;++v){int i=threadIdx.x+v*256,row=i/8,col=i%8;pa[v]=B8{};if(token_base+row<rows)pa[v]=*reinterpret_cast<const B8*>(x+(token_base+row)*Hidden+k+col*8);}
  #pragma unroll
  for(int v=0;v<BC;++v){int i=threadIdx.x+v*256,row=i/8,col=i%8;pb[v]=*reinterpret_cast<const B8*>(weight+(blockIdx.x*BN+row)*Hidden+k+col*8);}
 };
 auto store=[&](){
  #pragma unroll
  for(int v=0;v<AC;++v){int i=threadIdx.x+v*256,row=i/8,col=i%8;as[row*8+(col^(row&7))]=pa[v];}
  #pragma unroll
  for(int v=0;v<BC;++v){int i=threadIdx.x+v*256,row=i/8,col=i%8;bs[row*8+(col^(row&7))]=pb[v];}
 };
 F4 acc[MT][NT];
 #pragma unroll
 for(int m=0;m<MT;++m)for(int n=0;n<NT;++n)acc[m][n]=F4{};
 if constexpr(Prefetch){load(0);store();__syncthreads();}
 for(int base=0;base<Hidden;base+=BK){
  if constexpr(Prefetch){if(base+BK<Hidden)load(base+BK);}
  else {load(base);store();__syncthreads();}
  #pragma unroll
  for(int sub=0;sub<BK;sub+=32){
   B8 av[MT];
   #pragma unroll
   for(int m=0;m<MT;++m){int row=m*16+r;int col=sub/8+cg;av[m]=as[row*8+(col^(row&7))];}
   #pragma unroll
   for(int n=0;n<NT;++n){
    int erow=wave*(BN/4)+n*16+r,col=sub/8+cg;
    B8 bv=bs[erow*8+(col^(erow&7))];
    #pragma unroll
    for(int m=0;m<MT;++m){
     acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.lo,av[m].lo,acc[m][n]);
     acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.hi,av[m].hi,acc[m][n]);
    }
   }
  }
  __syncthreads();
  if constexpr(Prefetch){if(base+BK<Hidden){store();__syncthreads();}}
 }
 #pragma unroll
 for(int m=0;m<MT;++m){
  #pragma unroll
  for(int n=0;n<NT;++n){
   int expert=blockIdx.x*BN+wave*(BN/4)+n*16+r;
   #pragma unroll
   for(int j=0;j<4;++j){int token=token_base+m*16+cg+j*4;if(token<rows){bhalf_t zb=bhalf_t(acc[m][n][j]);float z=float(zb);float s;if constexpr(Lookup)s=score_lut[__builtin_bit_cast(uint16_t,zb)];else s=sqrtf(z>20.f?z:log1pf(__expf(z)));score_buffer[token*Experts+expert]=s;if constexpr(BN==384)lds.local_scores[(token-token_base)*Experts+expert]=s;if(logits)logits[token*Experts+expert]=z;}}
  }
 }
 if(!ids)return; // diagnostic only: same kernel resource image, omit routing tail
 // A full expert tile keeps its score exchange local to this CTA.
 if constexpr(BN==384){__syncthreads();}
 else {
 __threadfence();__syncthreads();
 __shared__ int last;
 if(threadIdx.x==0){int prior=__hip_atomic_fetch_add(counters+blockIdx.y,1,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);last=(prior==Experts/BN-1);}
 __syncthreads();if(!last)return;
 (void)__hip_atomic_load(counters+blockIdx.y,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
 asm volatile("buffer_wbinvl1_vol" ::: "memory");
 }

 if constexpr(GW==64){
    for(int row=wave;row<BM;row+=4){
        int token=token_base+row;
        if(token>=rows)continue;
        float choices[8],routes[8];bool remaining[8];
        #pragma unroll
        for(int j=0;j<8;++j){
            int e=lane*8+j;float score=0.f;
            if(e<Experts){if constexpr(BN==384)score=lds.local_scores[row*Experts+e];else score=score_buffer[token*Experts+e];}
            routes[j]=score;choices[j]=e<Experts?score+(bias?bias[e]:0.f):-__builtin_inff();
            if(choices[j]!=choices[j])choices[j]=__builtin_inff();
            remaining[j]=e<Experts;
        }
        float stored=0.f,sum=0.f;int selected=0;
        #pragma unroll
        for(int step=0;step<TopK;++step){
            float best=-__builtin_inff();int expert=Experts+1;
            #pragma unroll
            for(int j=0;j<8;++j){
                int e=lane*8+j;
                if(remaining[j] && (choices[j]>best || (choices[j]==best && e<expert))){best=choices[j];expert=e;}
            }
            #pragma unroll
            for(int delta=32;delta;delta/=2){
                float other=__shfl_xor(best,delta,64);int other_id=__shfl_xor(expert,delta,64);
                if(other>best || (other==best && other_id<expert)){best=other;expert=other_id;}
            }
            int owner=expert/8,offset=expert%8;float value=0.f;
            if(lane==owner){remaining[offset]=false;choices[offset]=-__builtin_inff();value=routes[offset];}
            float chosen=__shfl(value,owner,64);sum+=chosen;
            if(lane==step){stored=chosen;selected=expert;}
        }
        if(lane<TopK){
            int valid=rows;
            if(valid_rows)valid=count_bytes==8?int(*static_cast<const int64_t*>(valid_rows)):*static_cast<const int*>(valid_rows);
            bool active=token<valid;
            int physical=selected;
            if(physical_map)physical=map_bytes==8?int(static_cast<const int64_t*>(physical_map)[selected]):static_cast<const int*>(physical_map)[selected];
            int at=token*TopK+lane;
            // Match native topk_ids_postprocess: padding masks IDs only.
            weights[at]=stored/(sum>0.f?sum:1.f);
            ids[at]=active?physical:-1;
            if(logical)logical[at]=selected;
        }
    }

 }else{
 constexpr int R=384/GW;
 const int local=threadIdx.x%GW,row_group=threadIdx.x/GW;
 for(int row=row_group;row<BM;row+=256/GW){
  int token=token_base+row;if(token>=rows)continue;
  float choice[R];uint32_t available=(1u<<R)-1;
  #pragma unroll
  for(int j=0;j<R;++j){int e=local*R+j;float v;
   if constexpr(BN==384)v=lds.local_scores[row*Experts+e];else v=score_buffer[token*Experts+e];
   v+=bias?bias[e]:0.f;choice[j]=v==v?v:__builtin_inff();
  }
  unsigned perm[R/4];unsigned cursors=0;
  if constexpr(Sorted){
   #pragma unroll
   for(int g=0;g<R/4;++g){
    int a=0,b=1,c=2,d=3;float v0=choice[4*g],v1=choice[4*g+1],v2=choice[4*g+2],v3=choice[4*g+3];
    gate_swap(v0,a,v1,b);gate_swap(v2,c,v3,d);gate_swap(v0,a,v2,c);gate_swap(v1,b,v3,d);gate_swap(v1,b,v2,c);
    choice[4*g]=v0;choice[4*g+1]=v1;choice[4*g+2]=v2;choice[4*g+3]=v3;perm[g]=unsigned(a|(b<<2)|(c<<4)|(d<<6));
   }
  }
  float stored=0.f,sum=0.f;int selected=0;
  #pragma unroll
  for(int step=0;step<TopK;++step){
   float best=-__builtin_inff();int expert=Experts+1,best_group=0;
   if constexpr(Sorted){
    #pragma unroll
    for(int g=0;g<R/4;++g){unsigned cur=(cursors>>(3*g))&7u;float value=(cur&2)?((cur&1)?choice[4*g+3]:choice[4*g+2]):((cur&1)?choice[4*g+1]:choice[4*g]);
     int e=local*R+g*4+int((perm[g]>>(cur*2))&3u);
     if(cur<4&&(value>best||(value==best&&e<expert))){best=value;expert=e;best_group=g;}
    }
   }else{
    #pragma unroll
    for(int j=0;j<R;++j){int e=local*R+j;if((available&(1u<<j))&&(choice[j]>best||(choice[j]==best&&e<expert))){best=choice[j];expert=e;}}
   }
   if constexpr(Dpp){
    dpp_best<0xb1>(best,expert);dpp_best<0x4e>(best,expert);dpp_best<0x124>(best,expert);dpp_best<0x128>(best,expert);
    if constexpr(GW>=32){float v=__shfl_xor(best,16,GW);int e=__shfl_xor(expert,16,GW);if(v>best||(v==best&&e<expert)){best=v;expert=e;}}
   }else{
    #pragma unroll
    for(int delta=GW/2;delta;delta/=2){float v=__shfl_xor(best,delta,GW);int e=__shfl_xor(expert,delta,GW);if(v>best||(v==best&&e<expert)){best=v;expert=e;}}
   }
   int owner=expert/R,offset=expert%R;float value=0.f;
   if(local==owner){if constexpr(Sorted)cursors+=1u<<(3*best_group);else available&=~(1u<<offset);if constexpr(BN==384)value=lds.local_scores[row*Experts+expert];else value=score_buffer[token*Experts+expert];}
   float chosen=__shfl(value,owner,GW);sum+=chosen;
   if(local==step){stored=chosen;selected=expert;}
  }
  if(local<TopK){int valid=rows;if(valid_rows)valid=count_bytes==8?int(*static_cast<const int64_t*>(valid_rows)):*static_cast<const int*>(valid_rows);bool active=token<valid;
   int physical=selected;if(physical_map)physical=map_bytes==8?int(static_cast<const int64_t*>(physical_map)[selected]):static_cast<const int*>(physical_map)[selected];
   int at=token*TopK+local;weights[at]=stored/(sum>0.f?sum:1.f);ids[at]=active?physical:-1;if(logical)logical[at]=selected;
  }
 }
 }
 if constexpr(BN!=384){__syncthreads();if(threadIdx.x==0)__hip_atomic_store(counters+blockIdx.y,0,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);}
}

}
extern "C" int launch_mega_gate(const void* x,const void* w,const float* bias,float* scores,int* counters,
 float* weights,int* ids,int* logical,float* logits,const void* map,int map_bytes,const void* valid,int count_bytes,
 int rows,int variant,hipStream_t stream){
 if(rows<0 || (map&&map_bytes!=4&&map_bytes!=8) || (valid&&count_bytes!=4&&count_bytes!=8))return hipErrorInvalidValue;
 if(!rows)return hipSuccess;
 if(!x||!w||!scores||!counters||!weights||(!ids&&variant!=5))return hipErrorInvalidValue;
 #define RUN(M,N) hipLaunchKernelGGL((gate_v1::gate<M,N>),dim3(384/N,(rows+M-1)/M),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows)
 if(variant==0){RUN(64,128);}else if(variant==1){RUN(32,128);}else if(variant==2){RUN(64,64);}else if(variant==3){hipLaunchKernelGGL((gate_v1::gate_lds<64,128,false>),dim3(3,(rows+63)/64),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,nullptr);}else if(variant==4){hipLaunchKernelGGL((gate_v1::gate_lds<64,128,true>),dim3(3,(rows+63)/64),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,nullptr);}else if(variant==5){hipLaunchKernelGGL((gate_v1::gate_lds<64,128,false>),dim3(3,(rows+63)/64),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,nullptr,logical,logits,map,map_bytes,valid,count_bytes,rows,nullptr);}else if(variant==6){hipLaunchKernelGGL((gate_v1::gate_lds<32,384,false>),dim3(1,(rows+31)/32),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,nullptr);}else if(variant==7){hipLaunchKernelGGL((gate_v1::gate_lds<64,128,false,16>),dim3(3,(rows+63)/64),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,nullptr);}else if(variant==8){hipLaunchKernelGGL((gate_v1::gate_lds<64,128,false,32>),dim3(3,(rows+63)/64),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,nullptr);}else if(variant==9){hipLaunchKernelGGL((gate_v1::gate_lds<32,384,false,16>),dim3(1,(rows+31)/32),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,nullptr);}else if(variant==10){hipLaunchKernelGGL((gate_v1::gate_lds<64,128,false,16,true>),dim3(3,(rows+63)/64),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,nullptr);}else if(variant==11){hipLaunchKernelGGL((gate_v1::gate_lds<64,128,false,32,true>),dim3(3,(rows+63)/64),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,nullptr);}else return hipErrorInvalidValue;
 #undef RUN
 return hipGetLastError();
}

// BF16-output router scoring is a finite 16-bit domain. This table uses the
// same HIP function and retains FP32 outputs; no polynomial approximation.
__global__ void gate_table_init(float* table){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=65536)return;
 uint16_t code=uint16_t(i);bhalf_t b=__builtin_bit_cast(bhalf_t,code);float z=float(b);
 table[i]=sqrtf(z>20.f?z:log1pf(__expf(z)));
}
__global__ void gate_table_anchor(const float* table,float* out){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=65536)return;
 float s=table[i],a=table[0],sum=s;
 #pragma unroll
 for(int j=1;j<6;++j)sum+=a;
 #pragma unroll
 for(int j=0;j<6;++j)out[i*6+j]=(j==0?s:a)/(sum>0.f?sum:1.f);
}
extern "C" int initialize_gate_table(float* table,hipStream_t stream){
 if(!table)return hipErrorInvalidValue;hipLaunchKernelGGL(gate_table_init,dim3(256),dim3(256),0,stream,table);return hipGetLastError();
}
extern "C" int check_gate_table_anchor(const float* table,float* out,hipStream_t stream){
 if(!table||!out)return hipErrorInvalidValue;hipLaunchKernelGGL(gate_table_anchor,dim3(256),dim3(256),0,stream,table,out);return hipGetLastError();
}
namespace gate_partial {
using namespace gate_v1;
template<int BM,int GW,bool Packed=false>
__global__ __launch_bounds__(256,2) void gate(
 const bhalf_t* x,const bhalf_t* weight,const float* bias,float* score_buffer,
 int* counters,float* weights,int* ids,int* logical,float* logits,
 const void* physical_map,int map_bytes,const void* valid_rows,int count_bytes,int rows,const float* score_lut){
 constexpr int BN=128,Experts=384,Hidden=5120,TopK=6,MT=BM/16,NT=BN/64,BK=64;
 constexpr bool Prefetch=false;
 constexpr int AC=BM*BK/8/256,BC=BN*BK/8/256;
 const int wave=threadIdx.x/64,lane=threadIdx.x%64,r=lane%16,cg=lane/16;
 const int token_base=blockIdx.y*BM;
 __shared__ union { B8 tiles[(BM+BN)*BK/8]; float local_scores[BM*BN]; int completion_last; } lds;
 B8* as=lds.tiles;B8* bs=lds.tiles+BM*BK/8;
 B8 pa[AC],pb[BC];
 auto load=[&](int k){
  #pragma unroll
  for(int v=0;v<AC;++v){int i=threadIdx.x+v*256,row=i/8,col=i%8;pa[v]=B8{};if(token_base+row<rows)pa[v]=*reinterpret_cast<const B8*>(x+(token_base+row)*Hidden+k+col*8);}
  #pragma unroll
  for(int v=0;v<BC;++v){int i=threadIdx.x+v*256,row=i/8,col=i%8;if constexpr(Packed)pb[v]=reinterpret_cast<const B8*>(weight)[(blockIdx.x*(Hidden/BK)+k/BK)*(BN*BK/8)+i];else pb[v]=*reinterpret_cast<const B8*>(weight+(blockIdx.x*BN+row)*Hidden+k+col*8);}
 };
 auto store=[&](){
  #pragma unroll
  for(int v=0;v<AC;++v){int i=threadIdx.x+v*256,row=i/8,col=i%8;as[row*8+(col^(row&7))]=pa[v];}
  #pragma unroll
  for(int v=0;v<BC;++v){int i=threadIdx.x+v*256,row=i/8,col=i%8;bs[row*8+(col^(row&7))]=pb[v];}
 };
 F4 acc[MT][NT];
 #pragma unroll
 for(int m=0;m<MT;++m)for(int n=0;n<NT;++n)acc[m][n]=F4{};
 if constexpr(Prefetch){load(0);store();__syncthreads();}
 for(int base=0;base<Hidden;base+=BK){
  if constexpr(Prefetch){if(base+BK<Hidden)load(base+BK);}
  else {load(base);store();__syncthreads();}
  #pragma unroll
  for(int sub=0;sub<BK;sub+=32){
   B8 av[MT];
   #pragma unroll
   for(int m=0;m<MT;++m){int row=m*16+r;int col=sub/8+cg;av[m]=as[row*8+(col^(row&7))];}
   #pragma unroll
   for(int n=0;n<NT;++n){
    int erow=wave*(BN/4)+n*16+r,col=sub/8+cg;
    B8 bv=bs[erow*8+(col^(erow&7))];
    #pragma unroll
    for(int m=0;m<MT;++m){
     acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.lo,av[m].lo,acc[m][n]);
     acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.hi,av[m].hi,acc[m][n]);
    }
   }
  }
  __syncthreads();
  if constexpr(Prefetch){if(base+BK<Hidden){store();__syncthreads();}}
 }

 // Reuse the consumed GEMM LDS for this CTA's 128-expert score tile.
 // GEMM's final CTA barrier above protects the union lifetime transition.
 #pragma unroll
 for(int m=0;m<MT;++m){
  #pragma unroll
  for(int n=0;n<NT;++n){int expert=blockIdx.x*BN+wave*(BN/4)+n*16+r;
   #pragma unroll
   for(int j=0;j<4;++j){int row=m*16+cg+j*4,token=token_base+row;
    if(token<rows){bhalf_t zb=bhalf_t(acc[m][n][j]);float z=float(zb);
     lds.local_scores[row*BN+expert-blockIdx.x*BN]=score_lut[__builtin_bit_cast(uint16_t,zb)];
     if(logits)logits[token*Experts+expert]=z;
    }
   }
  }
 }
 __syncthreads();
 // Each expert partition supplies its exact local Top6. The global Top6
 // must be in their union, even with equal scores / all negative infinity.
 constexpr int R=BN/GW;
 int local=threadIdx.x%GW,row_group=threadIdx.x/GW;
 for(int row=row_group;row<BM;row+=256/GW){
  int token=token_base+row;if(token>=rows)continue;
  float choice[R],raw[R];unsigned active=(1u<<R)-1;
  #pragma unroll
  for(int j=0;j<R;++j){int pe=local*R+j,e=int(blockIdx.x)*BN+pe;
   raw[j]=lds.local_scores[row*BN+pe];float v=raw[j]+(bias?bias[e]:0.f);
   choice[j]=v==v?v:__builtin_inff();
  }
  #pragma unroll
  for(int step=0;step<TopK;++step){
   float best=-__builtin_inff();int expert=Experts+1;
   #pragma unroll
   for(int j=0;j<R;++j){int e=int(blockIdx.x)*BN+local*R+j;
    if((active&(1u<<j))&&(choice[j]>best||(choice[j]==best&&e<expert))){best=choice[j];expert=e;}
   }
   dpp_best<0xb1>(best,expert);dpp_best<0x4e>(best,expert);dpp_best<0x124>(best,expert);dpp_best<0x128>(best,expert);
   if constexpr(GW==32){float v=__shfl_xor(best,16,GW);int e=__shfl_xor(expert,16,GW);if(v>best||(v==best&&e<expert)){best=v;expert=e;}}
   int pe=expert-int(blockIdx.x)*BN,owner=pe/R,offset=pe%R;float value=0.f;
   if(local==owner){active&=~(1u<<offset);value=raw[offset];}
   float chosen=__shfl(value,owner,GW);
   if(local==0){int at=token*54+int(blockIdx.x)*18+step;
    score_buffer[at]=best;score_buffer[at+6]=chosen;score_buffer[at+12]=__builtin_bit_cast(float,expert);
   }
  }
 }
 // The release is AFTER all local candidates; last producer owns merging.
 __threadfence();__syncthreads();
 // All local score consumers have crossed the preceding CTA barrier;
 // reuse the dead union instead of an extra LDS allocation past 32KiB.
 if(threadIdx.x==0){int prior=__hip_atomic_fetch_add(counters+blockIdx.y,1,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);lds.completion_last=prior==2;}
 __syncthreads();if(!lds.completion_last)return;
 (void)__hip_atomic_load(counters+blockIdx.y,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
 asm volatile("buffer_wbinvl1_vol" ::: "memory");
 constexpr int MergeGW=32;
 int ml=threadIdx.x%MergeGW,mg=threadIdx.x/MergeGW;
 for(int row=mg;row<BM;row+=256/MergeGW){
  int token=token_base+row;if(token>=rows)continue;
  bool remaining=ml<18;int at=token*54+(ml/6)*18+ml%6;
  float choice=remaining?score_buffer[at]:-__builtin_inff();
  float raw=remaining?score_buffer[at+6]:0.f;
  int expert=remaining?__builtin_bit_cast(int,score_buffer[at+12]):Experts+1;
  float sum=0.f,stored=0.f;int selected=0;
  #pragma unroll
  for(int step=0;step<TopK;++step){
   float best=remaining?choice:-__builtin_inff();int winner=remaining?((expert<<5)|ml):((Experts+1)<<5);
   // A valid -inf candidate still beats a removed item using logical ID.
   dpp_best<0xb1>(best,winner);dpp_best<0x4e>(best,winner);dpp_best<0x124>(best,winner);dpp_best<0x128>(best,winner);
   float v=__shfl_xor(best,16,MergeGW);int e=__shfl_xor(winner,16,MergeGW);
   if(v>best||(v==best&&e<winner)){best=v;winner=e;}
   // Key orders primarily by logical ID; the low 5 bits carry the
   // candidate owner without a second cross-lane reduction.
   float chosen=__shfl(raw,winner&31,MergeGW);sum+=chosen;
   if(ml==step){stored=chosen;selected=winner>>5;}
   if(remaining&&ml==(winner&31))remaining=false;
  }
  if(ml<TopK){int valid=rows;if(valid_rows)valid=count_bytes==8?int(*static_cast<const int64_t*>(valid_rows)):*static_cast<const int*>(valid_rows);
   int physical=selected;if(physical_map)physical=map_bytes==8?int(static_cast<const int64_t*>(physical_map)[selected]):static_cast<const int*>(physical_map)[selected];
   int at=token*TopK+ml;weights[at]=stored/(sum>0.f?sum:1.f);ids[at]=token<valid?physical:-1;if(logical)logical[at]=selected;
  }
 }
 __syncthreads();if(threadIdx.x==0)__hip_atomic_store(counters+blockIdx.y,0,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
}
}


namespace gate_register {
using namespace gate_v1;
using I4=vec<int,4>;
// Prospective candidate: max(score), then min(eligible expert).
// The input scores are already NaN-sanitized by the unchanged local scan.
// Restore the winning lane's exact original score bits (including signed zero).
template<int Control> __device__ __forceinline__ float score_max_dpp(float score){
 float other=__builtin_bit_cast(float,__builtin_amdgcn_mov_dpp(__builtin_bit_cast(int,score),Control,0xf,0xf,false));
 return fmaxf(score,other);
}
template<int Control> __device__ __forceinline__ int expert_min_dpp(int expert){
 int other=__builtin_amdgcn_mov_dpp(expert,Control,0xf,0xf,false);
 return other<expert?other:expert;
}
template<int GW,int Experts,int BN> __device__ __forceinline__ void subgroup_best_two_pass(float& score,int& expert,int part_base){
 static_assert((GW==16||GW==32) && BN%GW==0);
 const float offered_score=score;const int offered_expert=expert;
 float best_score=score_max_dpp<0xb1>(score);
 best_score=score_max_dpp<0x4e>(best_score);
 best_score=score_max_dpp<0x124>(best_score);
 best_score=score_max_dpp<0x128>(best_score);
 if constexpr(GW==32)best_score=fmaxf(best_score,__shfl_xor(best_score,16,GW));
 int best_expert=offered_score==best_score?offered_expert:Experts+1;
 best_expert=expert_min_dpp<0xb1>(best_expert);
 best_expert=expert_min_dpp<0x4e>(best_expert);
 best_expert=expert_min_dpp<0x124>(best_expert);
 best_expert=expert_min_dpp<0x128>(best_expert);
 if constexpr(GW==32){int other=__shfl_xor(best_expert,16,GW);best_expert=other<best_expert?other:best_expert;}
 // At most six of 128 experts have been removed. At least one valid expert
 // remains, and its local owner is uniquely determined by the unchanged layout.
 const int owner=(best_expert-part_base)/(BN/GW);
 score=__shfl(offered_score,owner,GW);expert=best_expert;
}

template<int GW> __global__ __launch_bounds__(256,2) void gate(
 const bhalf_t* x,const bhalf_t* weight,const float* bias,float* score_buffer,
 int* counters,float* weights,int* ids,int* logical,float* logits,
 const void* physical_map,int map_bytes,const void* valid_rows,int count_bytes,int rows,const float* score_lut){
 constexpr int BM=32,BN=128,Experts=384,Hidden=5120,TopK=6,MT=2,NT=2,BK=64;
 const int wave=threadIdx.x/64,lane=threadIdx.x%64,r=lane%16,cg=lane/16;
 const int token_base=blockIdx.y*BM;
 __shared__ union {B8 tiles[(BM+BN)*BK/8];float local_scores[BM*BN];int completion_last;} lds;
 B8* as=lds.tiles;B8* bs=lds.tiles+BM*BK/8;
 F4 acc[MT][NT];
 #pragma unroll
 for(int m=0;m<MT;++m)for(int n=0;n<NT;++n)acc[m][n]=F4{};
 {
 I4 first_a=I4{};int first_row=token_base+int(threadIdx.x)/8;
 if(first_row<rows)first_a=*reinterpret_cast<const I4*>(x+first_row*Hidden+(0)+(threadIdx.x%8)*8);
 I4 first_b0=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(0)/64)*1024+threadIdx.x+0];
 I4 first_b1=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(0)/64)*1024+threadIdx.x+256];
 I4 first_b2=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(0)/64)*1024+threadIdx.x+512];
 I4 first_b3=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(0)/64)*1024+threadIdx.x+768];
 {int i=threadIdx.x,row=i/8,col=i%8;reinterpret_cast<I4*>(as)[row*8+(col^(row&7))]=first_a;}
 {int i=threadIdx.x+0,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=first_b0;}
 {int i=threadIdx.x+256,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=first_b1;}
 {int i=threadIdx.x+512,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=first_b2;}
 {int i=threadIdx.x+768,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=first_b3;}
 }
 __syncthreads();
 for(int next=BK;next<Hidden;next+=BK){
 I4 next_a=I4{};int next_row=token_base+int(threadIdx.x)/8;
 if(next_row<rows)next_a=*reinterpret_cast<const I4*>(x+next_row*Hidden+(next)+(threadIdx.x%8)*8);
 I4 next_b0=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(next)/64)*1024+threadIdx.x+0];
 I4 next_b1=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(next)/64)*1024+threadIdx.x+256];
 I4 next_b2=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(next)/64)*1024+threadIdx.x+512];
 I4 next_b3=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(next)/64)*1024+threadIdx.x+768];
  #pragma unroll
  for(int sub=0;sub<BK;sub+=32){
   B8 av[MT];
   #pragma unroll
   for(int m=0;m<MT;++m){int row=m*16+r;int col=sub/8+cg;av[m]=as[row*8+(col^(row&7))];}
   #pragma unroll
   for(int n=0;n<NT;++n){
    int erow=wave*(BN/4)+n*16+r,col=sub/8+cg;
    B8 bv=bs[erow*8+(col^(erow&7))];
    #pragma unroll
    for(int m=0;m<MT;++m){
     acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.lo,av[m].lo,acc[m][n]);
     acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.hi,av[m].hi,acc[m][n]);
    }
   }
  }
 __syncthreads();
 {int i=threadIdx.x,row=i/8,col=i%8;reinterpret_cast<I4*>(as)[row*8+(col^(row&7))]=next_a;}
 {int i=threadIdx.x+0,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=next_b0;}
 {int i=threadIdx.x+256,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=next_b1;}
 {int i=threadIdx.x+512,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=next_b2;}
 {int i=threadIdx.x+768,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=next_b3;}
 __syncthreads();
 }
  #pragma unroll
  for(int sub=0;sub<BK;sub+=32){
   B8 av[MT];
   #pragma unroll
   for(int m=0;m<MT;++m){int row=m*16+r;int col=sub/8+cg;av[m]=as[row*8+(col^(row&7))];}
   #pragma unroll
   for(int n=0;n<NT;++n){
    int erow=wave*(BN/4)+n*16+r,col=sub/8+cg;
    B8 bv=bs[erow*8+(col^(erow&7))];
    #pragma unroll
    for(int m=0;m<MT;++m){
     acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.lo,av[m].lo,acc[m][n]);
     acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.hi,av[m].hi,acc[m][n]);
    }
   }
  }
 __syncthreads();
 // Reuse the consumed GEMM LDS for this CTA's 128-expert score tile.
 // GEMM's final CTA barrier above protects the union lifetime transition.
 #pragma unroll
 for(int m=0;m<MT;++m){
  #pragma unroll
  for(int n=0;n<NT;++n){int expert=blockIdx.x*BN+wave*(BN/4)+n*16+r;
   #pragma unroll
   for(int j=0;j<4;++j){int row=m*16+cg+j*4,token=token_base+row;
    if(token<rows){bhalf_t zb=bhalf_t(acc[m][n][j]);float z=float(zb);
     lds.local_scores[row*BN+expert-blockIdx.x*BN]=score_lut[__builtin_bit_cast(uint16_t,zb)];
     if(logits)logits[token*Experts+expert]=z;
    }
   }
  }
 }
 __syncthreads();
 // Each expert partition supplies its exact local Top6. The global Top6
 // must be in their union, even with equal scores / all negative infinity.
 constexpr int R=BN/GW;
 int local=threadIdx.x%GW,row_group=threadIdx.x/GW;
 for(int row=row_group;row<BM;row+=256/GW){
  int token=token_base+row;if(token>=rows)continue;
  float choice[R],raw[R];unsigned active=(1u<<R)-1;
  #pragma unroll
  for(int j=0;j<R;++j){int pe=local*R+j,e=int(blockIdx.x)*BN+pe;
   raw[j]=lds.local_scores[row*BN+pe];float v=raw[j]+(bias?bias[e]:0.f);
   choice[j]=v==v?v:__builtin_inff();
  }
  #pragma unroll
  for(int step=0;step<TopK;++step){
   float best=-__builtin_inff();int expert=Experts+1;
   #pragma unroll
   for(int j=0;j<R;++j){int e=int(blockIdx.x)*BN+local*R+j;
    if((active&(1u<<j))&&(choice[j]>best||(choice[j]==best&&e<expert))){best=choice[j];expert=e;}
   }
   subgroup_best_two_pass<GW,Experts,BN>(best,expert,int(blockIdx.x)*BN);
   int pe=expert-int(blockIdx.x)*BN,owner=pe/R,offset=pe%R;float value=0.f;
   if(local==owner){active&=~(1u<<offset);value=raw[offset];}
   float chosen=__shfl(value,owner,GW);
   if(local==0){int at=token*54+int(blockIdx.x)*18+step;
    score_buffer[at]=best;score_buffer[at+6]=chosen;score_buffer[at+12]=__builtin_bit_cast(float,expert);
   }
  }
 }
 // The release is AFTER all local candidates; last producer owns merging.
 __threadfence();__syncthreads();
 // All local score consumers have crossed the preceding CTA barrier;
 // reuse the dead union instead of an extra LDS allocation past 32KiB.
 if(threadIdx.x==0){int prior=__hip_atomic_fetch_add(counters+blockIdx.y,1,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);lds.completion_last=prior==2;}
 __syncthreads();if(!lds.completion_last)return;
 (void)__hip_atomic_load(counters+blockIdx.y,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
 asm volatile("buffer_wbinvl1_vol" ::: "memory");
 constexpr int MergeGW=32;
 int ml=threadIdx.x%MergeGW,mg=threadIdx.x/MergeGW;
 for(int row=mg;row<BM;row+=256/MergeGW){
  int token=token_base+row;if(token>=rows)continue;
  bool remaining=ml<18;int at=token*54+(ml/6)*18+ml%6;
  float choice=remaining?score_buffer[at]:-__builtin_inff();
  float raw=remaining?score_buffer[at+6]:0.f;
  int expert=remaining?__builtin_bit_cast(int,score_buffer[at+12]):Experts+1;
  float sum=0.f,stored=0.f;int selected=0;
  #pragma unroll
  for(int step=0;step<TopK;++step){
   float best=remaining?choice:-__builtin_inff();int winner=remaining?((expert<<5)|ml):((Experts+1)<<5);
   // A valid -inf candidate still beats a removed item using logical ID.
   dpp_best<0xb1>(best,winner);dpp_best<0x4e>(best,winner);dpp_best<0x124>(best,winner);dpp_best<0x128>(best,winner);
   float v=__shfl_xor(best,16,MergeGW);int e=__shfl_xor(winner,16,MergeGW);
   if(v>best||(v==best&&e<winner)){best=v;winner=e;}
   // Key orders primarily by logical ID; the low 5 bits carry the
   // candidate owner without a second cross-lane reduction.
   float chosen=__shfl(raw,winner&31,MergeGW);sum+=chosen;
   if(ml==step){stored=chosen;selected=winner>>5;}
   if(remaining&&ml==(winner&31))remaining=false;
  }
  if(ml<TopK){int valid=rows;if(valid_rows)valid=count_bytes==8?int(*static_cast<const int64_t*>(valid_rows)):*static_cast<const int*>(valid_rows);
   int physical=selected;if(physical_map)physical=map_bytes==8?int(static_cast<const int64_t*>(physical_map)[selected]):static_cast<const int*>(physical_map)[selected];
   int at=token*TopK+ml;weights[at]=stored/(sum>0.f?sum:1.f);ids[at]=token<valid?physical:-1;if(logical)logical[at]=selected;
  }
 }
 __syncthreads();if(threadIdx.x==0)__hip_atomic_store(counters+blockIdx.y,0,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
}
}


// Layout [expert_part=3, Ktile=80, expert_in_part=128, hidden8=8].
// Exact BF16 bytes, no arithmetic and no extra per-request X transform.
__global__ void gate_pack_weight(const B8* input,B8* packed){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=384u*5120u/8u)return;
 unsigned col=i%8u,row=(i/8u)%128u,tile=(i/(8u*128u))%80u,part=i/(8u*128u*80u);
 packed[i]=input[((part*128u+row)*5120u+tile*64u)/8u+col];
}
extern "C" int pack_gate_weight(const void* weight,void* packed,hipStream_t stream){
 if(!weight||!packed||weight==packed||(reinterpret_cast<uint64_t>(weight)&15u)||(reinterpret_cast<uint64_t>(packed)&15u))return hipErrorInvalidValue;
 hipLaunchKernelGGL(gate_pack_weight,dim3((384*5120/8+255)/256),dim3(256),0,stream,static_cast<const B8*>(weight),static_cast<B8*>(packed));
 return hipGetLastError();
}
extern "C" int launch_mega_gate_lut(const void* x,const void* w,const float* bias,float* scores,int* counters,
 float* weights,int* ids,int* logical,float* logits,const void* map,int map_bytes,const void* valid,int count_bytes,
 int rows,int variant,hipStream_t stream,const float* table){
 if(rows<0 || !table || (map&&map_bytes!=4&&map_bytes!=8) || (valid&&count_bytes!=4&&count_bytes!=8))return hipErrorInvalidValue;
 if(!rows)return hipSuccess;
 if(!x||!w||!scores||!counters||!weights||!ids)return hipErrorInvalidValue;
 #define LUT(M,G) hipLaunchKernelGGL((gate_v1::gate_lds<M,128,false,G,true,true>),dim3(3,(rows+M-1)/M),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,table)
 if(variant==10){LUT(64,16);}else if(variant==11){LUT(64,32);}else if(variant==12){LUT(32,16);}else if(variant==13){LUT(32,32);}else if(variant==14){hipLaunchKernelGGL((gate_v1::gate_lds<64,128,false,16,true,true,true>),dim3(3,(rows+63)/64),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,table);}else if(variant==15){hipLaunchKernelGGL((gate_v1::gate_lds<32,128,false,16,true,true,true>),dim3(3,(rows+31)/32),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,table);}else if(variant==28){hipLaunchKernelGGL((gate_partial::gate<64,16>),dim3(3,(rows+63)/64),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,table);}else if(variant==29){hipLaunchKernelGGL((gate_partial::gate<64,32>),dim3(3,(rows+63)/64),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,table);}else if(variant==30){hipLaunchKernelGGL((gate_partial::gate<32,16>),dim3(3,(rows+31)/32),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,table);}else if(variant==31){hipLaunchKernelGGL((gate_partial::gate<32,32>),dim3(3,(rows+31)/32),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,table);}else if(variant==32){hipLaunchKernelGGL((gate_partial::gate<64,16,true>),dim3(3,(rows+63)/64),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,table);}else if(variant==33){hipLaunchKernelGGL((gate_partial::gate<64,32,true>),dim3(3,(rows+63)/64),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,table);}else if(variant==34){hipLaunchKernelGGL((gate_partial::gate<32,16,true>),dim3(3,(rows+31)/32),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,table);}else if(variant==35){hipLaunchKernelGGL((gate_partial::gate<32,32,true>),dim3(3,(rows+31)/32),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,table);}else if(variant==38){hipLaunchKernelGGL((gate_register::gate<16>),dim3(3,(rows+31)/32),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,table);}else if(variant==39){hipLaunchKernelGGL((gate_register::gate<32>),dim3(3,(rows+31)/32),dim3(256),0,stream,static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,map,map_bytes,valid,count_bytes,rows,table);}else return hipErrorInvalidValue;
 #undef LUT
 return hipGetLastError();
}


struct Direct41DeviceEpoch {
    const int *header, *old_error, *offsets;
    int *control; // distinct aligned allocation [sticky, permit_epoch, finished_tiles]
    int previous, current, max_rows, reserved;
};
struct Direct41HostEpoch {
    Direct41DeviceEpoch d;
    hipCtx_t context;
    hipStream_t stream;
    int device, reserved;
};
static_assert(sizeof(Direct41DeviceEpoch)==48 && sizeof(Direct41HostEpoch)==72);

namespace gate_direct41_epoch {
__device__ __forceinline__ int64_t read_signed(const void* base,int bytes,int index){
 return bytes==8?static_cast<const int64_t*>(base)[index]:static_cast<const int32_t*>(base)[index];
}

__device__ __forceinline__ bool admit_wave(Direct41DeviceEpoch d,const void* valid,int count_bytes,int rows){
    int ok=0;
    if((threadIdx.x&63)==0){
        ok=__hip_atomic_load(d.control,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT)==0;
        const int64_t count=valid?read_signed(valid,count_bytes,0):rows;
        ok=ok && count>=0 && count<=rows;
        if(ok && d.previous){
            const int ep=__hip_atomic_load(d.header,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
            const int ph=__hip_atomic_load(d.header+1,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
            const int er=__hip_atomic_load(d.old_error,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
            const int rows=d.offsets[49];
            ok=ep==d.previous && er==0 && rows>=0 && rows<=d.max_rows && (rows%64)==0;
            if(ok)ok=ph==16+2*((rows/64+79)/80);
        }
        if(!ok)__hip_atomic_store(d.control,38,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
    }
    return __shfl(ok,0,64)!=0;
}
__device__ __forceinline__ void finish_row_tile(Direct41DeviceEpoch d,int tiles){
    // Exactly one last-of-three CTA per row tile, after its writers' SYSTEM release + CTA barrier.
    int prior=__hip_atomic_fetch_add(d.control+2,1,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
    if(prior<0 || prior>=tiles)__hip_atomic_store(d.control,38,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
    else if(prior+1==tiles){
        __hip_atomic_store(d.control+2,0,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(d.control+1,d.current,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
    }
}
__global__ void empty_gate(Direct41DeviceEpoch d,const void* valid,int count_bytes){
    if(!admit_wave(d,valid,count_bytes,0))return;
    if(threadIdx.x==0)finish_row_tile(d,1);
}

using namespace gate_v1;
using I4=vec<int,4>;
// Prospective candidate: max(score), then min(eligible expert).
// The input scores are already NaN-sanitized by the unchanged local scan.
// Restore the winning lane's exact original score bits (including signed zero).
template<int Control> __device__ __forceinline__ float score_max_dpp(float score){
 float other=__builtin_bit_cast(float,__builtin_amdgcn_mov_dpp(__builtin_bit_cast(int,score),Control,0xf,0xf,false));
 return fmaxf(score,other);
}
template<int Control> __device__ __forceinline__ int expert_min_dpp(int expert){
 int other=__builtin_amdgcn_mov_dpp(expert,Control,0xf,0xf,false);
 return other<expert?other:expert;
}
template<int GW,int Experts,int BN> __device__ __forceinline__ void subgroup_best_two_pass(float& score,int& expert,int part_base){
 static_assert((GW==16||GW==32) && BN%GW==0);
 const float offered_score=score;const int offered_expert=expert;
 float best_score=score_max_dpp<0xb1>(score);
 best_score=score_max_dpp<0x4e>(best_score);
 best_score=score_max_dpp<0x124>(best_score);
 best_score=score_max_dpp<0x128>(best_score);
 if constexpr(GW==32)best_score=fmaxf(best_score,__shfl_xor(best_score,16,GW));
 int best_expert=offered_score==best_score?offered_expert:Experts+1;
 best_expert=expert_min_dpp<0xb1>(best_expert);
 best_expert=expert_min_dpp<0x4e>(best_expert);
 best_expert=expert_min_dpp<0x124>(best_expert);
 best_expert=expert_min_dpp<0x128>(best_expert);
 if constexpr(GW==32){int other=__shfl_xor(best_expert,16,GW);best_expert=other<best_expert?other:best_expert;}
 // At most six of 128 experts have been removed. At least one valid expert
 // remains, and its local owner is uniquely determined by the unchanged layout.
 const int owner=(best_expert-part_base)/(BN/GW);
 score=__shfl(offered_score,owner,GW);expert=best_expert;
}

template<int GW> __global__ __launch_bounds__(256,2) void gate(
 const bhalf_t* x,const bhalf_t* weight,const float* bias,float* score_buffer,
 int* counters,float* weights,int64_t* ids,int* logical,float* logits,
 const void* physical_map,int map_bytes,const void* valid_rows,int count_bytes,int rows,const float* score_lut,const void* stripe,int stripe_bytes,int* physical_audit,Direct41DeviceEpoch proof){
 if(!admit_wave(proof,valid_rows,count_bytes,rows))return;
 constexpr int BM=32,BN=128,Experts=384,Hidden=5120,TopK=6,MT=2,NT=2,BK=64;
 const int wave=threadIdx.x/64,lane=threadIdx.x%64,r=lane%16,cg=lane/16;
 const int token_base=blockIdx.y*BM;
 __shared__ union {B8 tiles[(BM+BN)*BK/8];float local_scores[BM*BN];int completion_last;} lds;
 B8* as=lds.tiles;B8* bs=lds.tiles+BM*BK/8;
 F4 acc[MT][NT];
 #pragma unroll
 for(int m=0;m<MT;++m)for(int n=0;n<NT;++n)acc[m][n]=F4{};
 {
 I4 first_a=I4{};int first_row=token_base+int(threadIdx.x)/8;
 if(first_row<rows)first_a=*reinterpret_cast<const I4*>(x+first_row*Hidden+(0)+(threadIdx.x%8)*8);
 I4 first_b0=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(0)/64)*1024+threadIdx.x+0];
 I4 first_b1=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(0)/64)*1024+threadIdx.x+256];
 I4 first_b2=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(0)/64)*1024+threadIdx.x+512];
 I4 first_b3=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(0)/64)*1024+threadIdx.x+768];
 {int i=threadIdx.x,row=i/8,col=i%8;reinterpret_cast<I4*>(as)[row*8+(col^(row&7))]=first_a;}
 {int i=threadIdx.x+0,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=first_b0;}
 {int i=threadIdx.x+256,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=first_b1;}
 {int i=threadIdx.x+512,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=first_b2;}
 {int i=threadIdx.x+768,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=first_b3;}
 }
 __syncthreads();
 for(int next=BK;next<Hidden;next+=BK){
 I4 next_a=I4{};int next_row=token_base+int(threadIdx.x)/8;
 if(next_row<rows)next_a=*reinterpret_cast<const I4*>(x+next_row*Hidden+(next)+(threadIdx.x%8)*8);
 I4 next_b0=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(next)/64)*1024+threadIdx.x+0];
 I4 next_b1=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(next)/64)*1024+threadIdx.x+256];
 I4 next_b2=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(next)/64)*1024+threadIdx.x+512];
 I4 next_b3=reinterpret_cast<const I4*>(weight)[(blockIdx.x*80+(next)/64)*1024+threadIdx.x+768];
  #pragma unroll
  for(int sub=0;sub<BK;sub+=32){
   B8 av[MT];
   #pragma unroll
   for(int m=0;m<MT;++m){int row=m*16+r;int col=sub/8+cg;av[m]=as[row*8+(col^(row&7))];}
   #pragma unroll
   for(int n=0;n<NT;++n){
    int erow=wave*(BN/4)+n*16+r,col=sub/8+cg;
    B8 bv=bs[erow*8+(col^(erow&7))];
    #pragma unroll
    for(int m=0;m<MT;++m){
     acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.lo,av[m].lo,acc[m][n]);
     acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.hi,av[m].hi,acc[m][n]);
    }
   }
  }
 __syncthreads();
 {int i=threadIdx.x,row=i/8,col=i%8;reinterpret_cast<I4*>(as)[row*8+(col^(row&7))]=next_a;}
 {int i=threadIdx.x+0,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=next_b0;}
 {int i=threadIdx.x+256,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=next_b1;}
 {int i=threadIdx.x+512,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=next_b2;}
 {int i=threadIdx.x+768,row=i/8,col=i%8;reinterpret_cast<I4*>(bs)[row*8+(col^(row&7))]=next_b3;}
 __syncthreads();
 }
  #pragma unroll
  for(int sub=0;sub<BK;sub+=32){
   B8 av[MT];
   #pragma unroll
   for(int m=0;m<MT;++m){int row=m*16+r;int col=sub/8+cg;av[m]=as[row*8+(col^(row&7))];}
   #pragma unroll
   for(int n=0;n<NT;++n){
    int erow=wave*(BN/4)+n*16+r,col=sub/8+cg;
    B8 bv=bs[erow*8+(col^(erow&7))];
    #pragma unroll
    for(int m=0;m<MT;++m){
     acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.lo,av[m].lo,acc[m][n]);
     acc[m][n]=__builtin_amdgcn_mmac_f32_16x16x16bf16(bv.hi,av[m].hi,acc[m][n]);
    }
   }
  }
 __syncthreads();
 // Reuse the consumed GEMM LDS for this CTA's 128-expert score tile.
 // GEMM's final CTA barrier above protects the union lifetime transition.
 #pragma unroll
 for(int m=0;m<MT;++m){
  #pragma unroll
  for(int n=0;n<NT;++n){int expert=blockIdx.x*BN+wave*(BN/4)+n*16+r;
   #pragma unroll
   for(int j=0;j<4;++j){int row=m*16+cg+j*4,token=token_base+row;
    if(token<rows){bhalf_t zb=bhalf_t(acc[m][n][j]);float z=float(zb);
     lds.local_scores[row*BN+expert-blockIdx.x*BN]=score_lut[__builtin_bit_cast(uint16_t,zb)];
     if(logits)logits[token*Experts+expert]=z;
    }
   }
  }
 }
 __syncthreads();
 // Each expert partition supplies its exact local Top6. The global Top6
 // must be in their union, even with equal scores / all negative infinity.
 constexpr int R=BN/GW;
 int local=threadIdx.x%GW,row_group=threadIdx.x/GW;
 for(int row=row_group;row<BM;row+=256/GW){
  int token=token_base+row;if(token>=rows)continue;
  float choice[R],raw[R];unsigned active=(1u<<R)-1;
  #pragma unroll
  for(int j=0;j<R;++j){int pe=local*R+j,e=int(blockIdx.x)*BN+pe;
   raw[j]=lds.local_scores[row*BN+pe];float v=raw[j]+(bias?bias[e]:0.f);
   choice[j]=v==v?v:__builtin_inff();
  }
  #pragma unroll
  for(int step=0;step<TopK;++step){
   float best=-__builtin_inff();int expert=Experts+1;
   #pragma unroll
   for(int j=0;j<R;++j){int e=int(blockIdx.x)*BN+local*R+j;
    if((active&(1u<<j))&&(choice[j]>best||(choice[j]==best&&e<expert))){best=choice[j];expert=e;}
   }
   subgroup_best_two_pass<GW,Experts,BN>(best,expert,int(blockIdx.x)*BN);
   int pe=expert-int(blockIdx.x)*BN,owner=pe/R,offset=pe%R;float value=0.f;
   if(local==owner){active&=~(1u<<offset);value=raw[offset];}
   float chosen=__shfl(value,owner,GW);
   if(local==0){int at=token*54+int(blockIdx.x)*18+step;
    score_buffer[at]=best;score_buffer[at+6]=chosen;score_buffer[at+12]=__builtin_bit_cast(float,expert);
   }
  }
 }
 // The release is AFTER all local candidates; last producer owns merging.
 __threadfence();__syncthreads();
 // All local score consumers have crossed the preceding CTA barrier;
 // reuse the dead union instead of an extra LDS allocation past 32KiB.
 if(threadIdx.x==0){int prior=__hip_atomic_fetch_add(counters+blockIdx.y,1,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);lds.completion_last=prior==2;}
 __syncthreads();if(!lds.completion_last)return;
 (void)__hip_atomic_load(counters+blockIdx.y,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
 asm volatile("buffer_wbinvl1_vol" ::: "memory");
 constexpr int MergeGW=32;
 int ml=threadIdx.x%MergeGW,mg=threadIdx.x/MergeGW;
 for(int row=mg;row<BM;row+=256/MergeGW){
  int token=token_base+row;if(token>=rows)continue;
  bool remaining=ml<18;int at=token*54+(ml/6)*18+ml%6;
  float choice=remaining?score_buffer[at]:-__builtin_inff();
  float raw=remaining?score_buffer[at+6]:0.f;
  int expert=remaining?__builtin_bit_cast(int,score_buffer[at+12]):Experts+1;
  float sum=0.f,stored=0.f;int selected=0;
  #pragma unroll
  for(int step=0;step<TopK;++step){
   float best=remaining?choice:-__builtin_inff();int winner=remaining?((expert<<5)|ml):((Experts+1)<<5);
   // A valid -inf candidate still beats a removed item using logical ID.
   dpp_best<0xb1>(best,winner);dpp_best<0x4e>(best,winner);dpp_best<0x124>(best,winner);dpp_best<0x128>(best,winner);
   float v=__shfl_xor(best,16,MergeGW);int e=__shfl_xor(winner,16,MergeGW);
   if(v>best||(v==best&&e<winner)){best=v;winner=e;}
   // Key orders primarily by logical ID; the low 5 bits carry the
   // candidate owner without a second cross-lane reduction.
   float chosen=__shfl(raw,winner&31,MergeGW);sum+=chosen;
   if(ml==step){stored=chosen;selected=winner>>5;}
   if(remaining&&ml==(winner&31))remaining=false;
  }
  if(ml<TopK){
   const int64_t valid=valid_rows?read_signed(valid_rows,count_bytes,0):rows;
   const bool padded=token>=valid;
   const int at=token*TopK+ml;
   // Match current HIP ordinary static TopK exactly: mask logical ID to zero,
   // then EPLB remap, then P3. Padded weights become positive FP32 zero.
   const int remap_input=padded?0:selected;
   const int64_t physical=read_signed(physical_map,map_bytes,remap_input);
   if(physical<0 || physical>=Experts)__builtin_trap();
   const unsigned bucket=((unsigned(token)*0x45d9f3bu)>>7)&15u;
   const int64_t final_id=read_signed(stripe,stripe_bytes,int(bucket)*Experts+int(physical));
   if(final_id<0 || final_id>=392)__builtin_trap();
   weights[at]=padded?0.f:stored/(sum>0.f?sum:1.f);
   ids[at]=final_id;
   physical_audit[at]=int(physical);
   if(logical)logical[at]=selected;
  }
 }
 // Every actual writer publishes its own IPC output stores.
 if(ml<TopK)__builtin_amdgcn_fence(__ATOMIC_RELEASE,"");
 __syncthreads();if(threadIdx.x==0){
  __hip_atomic_store(counters+blockIdx.y,0,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
  finish_row_tile(proof,int(gridDim.y));
 }
}
}


extern "C" int launch_mega_gate_direct41_epoch_lut(
 const void* x,const void* w,const float* bias,float* scores,int* counters,float* weights,int64_t* ids,
 int* logical,float* logits,const void* map,int map_bytes,const void* valid,int count_bytes,
 int rows,int variant,hipStream_t stream,const float* table,const void* stripe,int stripe_bytes,
 int* physical_audit,const Direct41HostEpoch* stamp){
 int device;hipCtx_t ctx;int rc=hipGetDevice(&device);if(rc)return rc;
 if((rc=hipCtxGetCurrent(&ctx)))return rc;
 if(variant!=41 || rows<0 || rows>419430 || !stamp || stamp->device!=device || stamp->context!=ctx ||
    stamp->stream!=stream || !stamp->d.header || !stamp->d.control ||
    stamp->d.previous<0 || stamp->d.current<=stamp->d.previous || stamp->d.max_rows<0 ||
    (stamp->d.previous && (!stamp->d.old_error || !stamp->d.offsets)))return hipErrorInvalidValue;
 if((map_bytes!=4 && map_bytes!=8) || (stripe_bytes!=4 && stripe_bytes!=8) ||
    (valid?(count_bytes!=4 && count_bytes!=8):count_bytes!=0))return hipErrorInvalidValue;
 if(rows==0){
  hipLaunchKernelGGL(gate_direct41_epoch::empty_gate,dim3(1),dim3(64),0,stream,stamp->d,valid,count_bytes);
  return hipGetLastError();
 }
 if(!x||!w||!scores||!counters||!weights||!ids||!table||!map||!stripe||!physical_audit)return hipErrorInvalidValue;
 auto aligned=[](const void* p,unsigned n){return !(reinterpret_cast<uintptr_t>(p)&(n-1));};
 if(!aligned(x,16)||!aligned(w,16)||!aligned(ids,8)||!aligned(weights,4)||!aligned(scores,4)||
    !aligned(counters,4)||!aligned(table,4)||!aligned(map,map_bytes)||!aligned(stripe,stripe_bytes)||
    !aligned(physical_audit,4)||(valid&&!aligned(valid,count_bytes))||
    (logical&&!aligned(logical,4))||(logits&&!aligned(logits,4))||(bias&&!aligned(bias,4)))return hipErrorInvalidValue;
 hipLaunchKernelGGL((gate_direct41_epoch::gate<16>),dim3(3,(rows+31)/32),dim3(256),0,stream,
  static_cast<const bhalf_t*>(x),static_cast<const bhalf_t*>(w),bias,scores,counters,weights,ids,logical,logits,
  map,map_bytes,valid,count_bytes,rows,table,stripe,stripe_bytes,physical_audit,stamp->d);
 return hipGetLastError();
}
