// gfx936 complete MoE: finite logical tasks on an ordinary HIP queue.
#include "tiles.hpp"
// Task IDs arrive via CTA shared state. Explicitly recover the scalar buffer
// descriptor; the old direct-grid kernel let the compiler infer it. No load
// address, datatype, accumulator or numerical operation changes.
template<> __device__ __forceinline__ void buffer_load_reg_dwordx4_w4a8<false,char>(
    const char* p,vec<int,4>& r,const int s,int v){
    buffer_load_reg_dwordx4_w4a8<true,char>(p,r,s,v);
}
using U64 = uint64_t;
struct Args {
    U64 *peers, *signals;
    int *counts, *offsets, *routes, *experts, *error;
    char *x, *act, *w1, *w2, *r1, *r2;
    float *scale, *act_scale, *s1, *s2, *rs1, *rs2;
    bhalf_t *gate, *out;
    const int *group;
    U64 xo, so, io, wo, co;
    int rank, tokens, capacity, max_rows, epoch;
    unsigned long long *ticks;
    int *inverse;
    const char *sw1,*sw2; const float *swscale1,*swscale2;
    bhalf_t *sg,*sd; char *sq;float *ss;int *recv_stats;char* shared_pack; bhalf_t* audit_shared_raw;
};
constexpr int K=6, H=5120, I=2304, E=49;
#ifndef MEGA_N_LOOPS
#define MEGA_N_LOOPS 4
#endif
#define TILE_ARGS bhalf_t,char,4,64,128,64,64,32,64,1,1,2,MEGA_N_LOOPS,true,false,false
constexpr int GatePanels=2*I/(128*MEGA_N_LOOPS),DownPanels=H/(128*MEGA_N_LOOPS);
constexpr int SharedBytes=16*128*MEGA_N_LOOPS*sizeof(bhalf_t);
#include "shared_expert.hpp"

// Separate parameter keeps the existing Args ABI intact for legacy callers.
struct RawInput30 {
    const void *x,*ids;
    const float *weights;
    const void *table;
    int id_bytes,table_bytes,enabled,reserved;
};
static_assert(sizeof(RawInput30)==48);
__device__ __forceinline__ void produce_raw30(const Args& a,const RawInput30& r,int task){
    const int lane=threadIdx.x&63;
    const int first=task*64+threadIdx.x/64;
    const int step=4;
    const int end=min(a.tokens,task*64+64);
    const U64 local=a.peers[a.rank];
    const uint4* input=reinterpret_cast<const uint4*>(r.x);
    using Q8=vec<char,8>;
    Q8* output=reinterpret_cast<Q8*>(local+a.xo);
    auto* scales=reinterpret_cast<float*>(local+a.so);
    auto* ids=reinterpret_cast<int64_t*>(local+a.io);
    auto* weights=reinterpret_cast<float*>(local+a.wo);
    union RawPack30{uint4 v;uint16_t b[8];};
    for(int row=first;row<end;row+=step){
        float values[H/512][8];float high=0.f;
        #pragma unroll
        for(int j=0;j<H/512;++j){
            RawPack30 p;p.v=input[row*(H/8)+j*64+lane];
            #pragma unroll
            for(int k=0;k<8;++k){
                const float v=from_bf16(p.b[k]);values[j][k]=v;
                high=fmaxf(high,fabsf(v));
            }
        }
        #pragma unroll
        for(int shift=32;shift;shift/=2)high=fmaxf(high,__shfl_xor(high,shift,64));
        high=fmaxf(high,1.e-10f);
        if(!lane)scales[row]=high/127.f;
        const float inverse=127.f/high;
        #pragma unroll
        for(int j=0;j<H/512;++j){
            Q8 q{};
            #pragma unroll
            for(int k=0;k<8;++k)q[k]=static_cast<char>(nearbyintf(values[j][k]*inverse));
            output[row*(H/8)+j*64+lane]=q;
        }
        if(lane<K){
            const int index=row*K+lane;
            const int64_t e=r.id_bytes==4?reinterpret_cast<const int32_t*>(r.ids)[index]:reinterpret_cast<const int64_t*>(r.ids)[index];
            const unsigned bucket=((unsigned(row)*0x45d9f3bu)>>7)&15u;
            int64_t physical=-1;
            if(e>=0){
                const int at=int(bucket)*384+int(e);
                physical=r.table_bytes==4?reinterpret_cast<const int32_t*>(r.table)[at]:reinterpret_cast<const int64_t*>(r.table)[at];
            }
            ids[index]=physical;weights[index]=r.weights[index];
        }
    }
}

__device__ void gate_tile(const Args&a,int m,int n,int rows) {
    W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_CONTIGUOUS_compact<TILE_ARGS>(
        m,n,a.x,a.w1,a.gate,a.scale,a.s1,a.experts,rows,2*I,H,1,2*I,1,1,a.r1,a.rs1,E);
}
__device__ void down_tile(const Args&a,int m,int n,int rows) {
    scnet_p3_down_scheduled<TILE_ARGS>(m,n,a.act,a.w2,nullptr,a.act_scale,a.s2,a.experts,
        rows,H,I,1,H,1,1,a.r2,a.rs2,nullptr,E,a.peers,a.routes,a.capacity,a.co);
}
__device__ void gather_row(const Args&a,int row) {
    int task=a.routes[row]; if(task<0)return;
    int token=task/K%a.capacity;
    U64 peer=a.peers[task/(a.capacity*K)];
    auto *src=reinterpret_cast<const int4*>(peer+a.xo)+token*(H/16);
    auto *dst=reinterpret_cast<int4*>(a.x)+row*(H/16);
    for(int c=threadIdx.x;c<H/16;c+=blockDim.x)dst[c]=src[c];
    if(threadIdx.x==0)a.scale[row]=reinterpret_cast<const float*>(peer+a.so)[token];
}
// A wave owns one source token. Fetch each 16-byte activation vector once,
// then replicate it locally to all routes on this GPU that use that token.
__device__ void gather_source_token(const Args&a,int task) {
    int lane=threadIdx.x%64,src=(task+a.rank)&7,token=task/8;
    if(a.tokens%4096!=0 && a.capacity%64==0){
        src=(task/64+a.rank)&7;
        token=task/(8*64)*64+task%64;
    }
    int row=(lane<K)?a.inverse[(src*a.capacity+token)*K+lane]:-1;
    unsigned mask=(unsigned)__ballot(row>=0);
    if(!mask)return;
    U64 peer=a.peers[src];const auto *input=reinterpret_cast<const int4*>(peer+a.xo)+token*(H/16);
    if(row>=0)a.scale[row]=reinterpret_cast<const float*>(peer+a.so)[token];
    for(int c=lane;c<H/16;c+=64){
        int4 value=input[c];unsigned bits=mask;
        while(bits){int s=__builtin_ctz(bits);bits&=bits-1;int dest=__shfl(row,s,64);
            reinterpret_cast<int4*>(a.x)[dest*(H/16)+c]=value;}
    }
}

__device__ __forceinline__ void gather_expert_wave(const Args& a,int row){
    const int lane=threadIdx.x%64;
    const int route=a.routes[row];
    if(route<0)return;
    const int origin=route/(a.capacity*K),token=route/K%a.capacity;
    const U64 peer=a.peers[origin];
    const int4* src=reinterpret_cast<const int4*>(peer+a.xo)+token*(H/16);
    // For a local token retain the existing direct copy.
    if(origin!=a.rank){
        const int first_slot=route-route%K;
        const int sibling=lane<K?a.inverse[first_slot+lane]:-1;
        const unsigned matched=(unsigned)__ballot(sibling>=0);
        if(matched&(matched-1)){
            // The smallest destination row is gathered in the earliest slab.
            // It populates all sibling rows before any dependent Gate can run.
            if(__ballot(sibling>=0 && sibling<row))return;
            float scale=lane==0?reinterpret_cast<const float*>(peer+a.so)[token]:0.f;
            scale=__shfl(scale,0,64);
            if(sibling>=0)a.scale[sibling]=scale;
            static_assert((H/16)%64==0,"Every lane must participate in the shuffle");
            for(int c=lane;c<H/16;c+=64){
                const int4 value=src[c];
                unsigned pending=matched;
                while(pending){
                    const int slot=__builtin_ctz(pending);
                    const int target=__shfl(sibling,slot,64);
                    reinterpret_cast<int4*>(a.x)[target*(H/16)+c]=value;
                    pending&=pending-1;
                }
            }
            return;
        }
    }
    if(!lane)a.scale[row]=reinterpret_cast<const float*>(peer+a.so)[token];
    int4* dst=reinterpret_cast<int4*>(a.x)+row*(H/16);
    for(int c=lane;c<H/16;c+=64)dst[c]=src[c];
}

__device__ void combine(const Args&a,int v) {
    int token=v/(H/8),col=v%(H/8);
    U64 local=a.peers[a.rank];
    const auto *ids=reinterpret_cast<const int64_t*>(local+a.io)+token*K;
    const auto *weights=reinterpret_cast<const float*>(local+a.wo)+token*K;
    const auto *buf=reinterpret_cast<const uint4*>(local+a.co);
    U64 mask=reinterpret_cast<const U64*>(a.offsets+50)[token];
    float total[8]={};
    union Pack{uint4 vec;uint16_t bits[8];};
    for(int g=0;g<8;g++){
        unsigned slots=(mask>>(g*8))&63;
        if(!slots)continue;
        float partial[8]={};
        while(slots){int s=__builtin_ctz(slots);slots&=slots-1;
            Pack p;p.vec=buf[(s*a.capacity+token)*(H/8)+col];
            for(int i=0;i<8;i++)partial[i]=fmaf(from_bf16(p.bits[i]),weights[s],partial[i]);}
        for(int i=0;i<8;i++) total[i]+=round_bf16(partial[i]);
    }
    const uint4 s=reinterpret_cast<const uint4*>(a.sd)[v];
    const bool right=bool(v&1);
    const uint32_t send0=right?s.x:s.y, send1=right?s.z:s.w;
    const uint32_t recv0=__shfl_xor(send0,1,64),recv1=__shfl_xor(send1,1,64);
    const uint32_t words[4]={right?recv0:s.x,right?recv1:s.z,right?s.y:recv0,right?s.w:recv1};
    Pack p;for(int i=0;i<8;i++)p.bits[i]=__float_as_uint(round_bf16(round_bf16(1.5f*round_bf16(total[i]))+from_bf16(uint16_t(words[i%4]>>(16*(i/4))))))>>16;
    reinterpret_cast<uint4*>(a.out)[v]=p.vec;
}
// Transpose each complete local M-group. The short final group uses
// row-major order. Each input task maps bijectively to a single output tile.
template<int Panels,int Group>
__device__ __forceinline__ void panel_coordinates(int task,int count,int &m,int &n){
    const int group=task/(Group*Panels);
    const int local=task-group*(Group*Panels);
    if((group+1)*(Group*Panels)<=count){
        m=group*Group+local%Group;n=local/Group;
    }else{
        m=task/Panels;n=task%Panels;
    }
}

// Independent counters per phase are never reset while a CTA can retain an
// earlier phase. One owner stream serializes invocations on this state.
constexpr int MaxTaskPhases=1024;
struct TaskState { int epoch,phase; int next[MaxTaskPhases],done[MaxTaskPhases]; };
// A control peek never authorizes access to a new phase's payload.
__device__ __forceinline__ int phase_peek(const int* p){
    return __hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ int phase_load(const int* p){
    return __hip_atomic_load(p,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void phase_store(int* p,int v){
    __hip_atomic_store(p,v,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void phase_advance(int* p,int from){
    int expected=from;
    __hip_atomic_compare_exchange_strong(p,&expected,from+1,__ATOMIC_ACQ_REL,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
}
// Any admitted CTA may initialize; progress never depends on block0 being
// resident. Stream ordering prevents overlapping invocations and epoch ABA.
__device__ void task_begin(TaskState* s,int epoch,const Args* a,int raw_enabled){
    if(threadIdx.x==0){
        int seen=phase_load(&s->epoch);
        if(seen!=epoch && seen>=0 && atomicCAS(&s->epoch,seen,-epoch)==seen){
            for(int p=0;p<MaxTaskPhases;++p)s->next[p]=s->done[p]=0;
            s->phase=0;
            if(a){
                for(int e=0;e<E;++e)a->counts[e]=0;
                *a->error=0;a->counts[E+1]=0;a->counts[E+2]=raw_enabled?1:0;
                if(a->ticks)a->ticks[0]=clock64();
            }
            phase_store(&s->epoch,epoch);
        }else{
            while(phase_load(&s->epoch)!=epoch)__builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
}
__device__ __forceinline__ void task_finish(TaskState* s,int phase,int count){
    // ALL writer waves fence before the leader's completion. A leader-only
    // fence would not order the remote stores issued by other waves.
    // Same empty SYSTEM scope as installed __threadfence_system, only
    // publication order. Acquire is performed when entering a new phase.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");__syncthreads();
    if(threadIdx.x==0){
        int prior=__hip_atomic_fetch_add(s->done+phase,1,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
        if(prior+1==count)phase_advance(&s->phase,phase);
    }
    __syncthreads();
}
__device__ void input_ready_task(const Args& a){
    if(threadIdx.x<8){
        int* remote=reinterpret_cast<int*>(a.signals[threadIdx.x]);
        remote[16+a.rank]=a.tokens;
        __hip_atomic_store(remote+a.rank,a.epoch,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
        int* local=reinterpret_cast<int*>(a.signals[a.rank])+threadIdx.x;
        auto start=clock64();
        while(__hip_atomic_load(local,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)<a.epoch){
            if(clock64()-start>60000000000ull){atomicExch(a.error,1);break;}
        }
    }
}
__device__ void shared_pack_task(const Args& a,int task){
    using V8=vec<char,8>;
    auto* input=reinterpret_cast<const V8*>(a.peers[a.rank]+a.xo);
    auto* output=reinterpret_cast<V8*>(a.shared_pack);
    int end=min(((a.tokens+15)/16)*16*(H/8),(task+1)*4096);
    for(int i=task*4096+threadIdx.x;i<end;i+=256){
        int r=i/(H/8),k=i%(H/8);V8 value={};if(r<a.tokens)value=input[i];
        int dest=((r/16*(H/32)+k/4)*4+k%4)*16+r%16;output[dest]=value;
    }
}
__device__ void histogram_task(const Args& a,int task){
    extern __shared__ int scratch[];
    int* local_count=scratch;int* base=scratch+E;
    if(threadIdx.x<E)local_count[threadIdx.x]=0;
    __syncthreads();
    auto* lens=reinterpret_cast<const int*>(a.signals[a.rank])+16;
    int end=min(8*a.capacity*K,(task+1)*1024);
    for(int t=task*1024+threadIdx.x;t<end;t+=256){
        int origin=t/(a.capacity*K),slot=t%(a.capacity*K),ticket=-1;
        if(slot/K<lens[origin]){
            int e=reinterpret_cast<const int64_t*>(a.peers[origin]+a.io)[slot]-a.rank*E;
            if(unsigned(e)<E)ticket=(atomicAdd(local_count+e,1)<<6)|e;
        }
        a.inverse[t]=ticket;
    }
    __syncthreads();
    if(threadIdx.x<E){int n=local_count[threadIdx.x];base[threadIdx.x]=n?atomicAdd(a.counts+threadIdx.x,n):0;}
    __syncthreads();
    for(int t=task*1024+threadIdx.x;t<end;t+=256){
        int ticket=a.inverse[t];if(ticket<0)continue;
        int e=ticket&63,global=base[e]+(ticket>>6);a.inverse[t]=(global<<6)|e;
    }
}
__device__ void return_ready_task(const Args& a){
    if(threadIdx.x<E)atomicAdd(a.recv_stats+threadIdx.x,a.counts[threadIdx.x]);
    __syncthreads();
    if(threadIdx.x<8){
        int* remote=reinterpret_cast<int*>(a.signals[threadIdx.x]);
        __hip_atomic_store(remote+8+a.rank,a.epoch,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
    }
}
__device__ void wait_return_task(const Args& a){
    if(threadIdx.x<8){
        int* local=reinterpret_cast<int*>(a.signals[a.rank])+8+threadIdx.x;
        auto start=clock64();
        while(__hip_atomic_load(local,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)<a.epoch){
            if(clock64()-start>60000000000ull){atomicExch(a.error,2);break;}
        }
    }
}
using SharedVec05=vec<uint16_t,8>;
__device__ __forceinline__ void combine_canonical05(const Args& a,int token,int col8,const SharedVec05 shared){
    const U64 local=a.peers[a.rank];
    const auto* weights=reinterpret_cast<const float*>(local+a.wo)+token*K;
    const auto* buf=reinterpret_cast<const uint4*>(local+a.co);
    const U64 mask=reinterpret_cast<const U64*>(a.offsets+50)[token];
    float total[8]={};
    union Pack05{uint4 vec;uint16_t bits[8];};
    for(int g=0;g<8;g++){
        unsigned slots=(mask>>(g*8))&63;
        if(!slots)continue;
        float partial[8]={};
        while(slots){int slot=__builtin_ctz(slots);slots&=slots-1;
            Pack05 v;v.vec=buf[(slot*a.capacity+token)*(H/8)+col8];
            for(int i=0;i<8;i++)partial[i]=fmaf(from_bf16(v.bits[i]),weights[slot],partial[i]);
        }
        for(int i=0;i<8;i++)total[i]+=round_bf16(partial[i]);
    }
    Pack05 result;
    for(int i=0;i<8;i++)result.bits[i]=__float_as_uint(round_bf16(round_bf16(1.5f*round_bf16(total[i]))+from_bf16(shared[i])))>>16;
    reinterpret_cast<uint4*>(a.out)[token*(H/8)+col8]=result.vec;
}

template<int D, int N, int MT, int NT>
__device__ __forceinline__ void shared_projection_consumer05(const Args& a,const char* x, const float* xs,
        const char* w,const float* ws,bhalf_t* y,int rows,bhalf_t* raw=nullptr,int logical_task=-1) {
    using V8=vec<char,8>; using V4=vec<int,4>;
    const int lane=threadIdx.x%64;
    const int wave=logical_task<0?(blockIdx.x*blockDim.x+threadIdx.x)/64:logical_task*4+threadIdx.x/64;
    const int stride=logical_task<0?gridDim.x*blockDim.x/64:4;
    const int nt=N/(NT*16);
    const int tile_end=logical_task<0?((rows+16*MT-1)/(16*MT))*nt:min(((rows+16*MT-1)/(16*MT))*nt,(logical_task+1)*4);
    for(int tile=wave;tile<tile_end;tile+=stride){
        const int m0=(tile/nt)*(MT*16),n0=(tile%nt)*NT;
        V4 sum[MT][NT]={};

        constexpr int StageK=8, Banks=1;
        static_assert((D/32)%StageK==0 && (N/(NT*16))%4==0);
        static_assert(MT*StageK*64*sizeof(V8)*Banks<=SharedBytes);
        extern __shared__ char smem[];
        auto* cache=reinterpret_cast<V8*>(smem);
        const int owner=threadIdx.x/64;
        const int row=min(m0+16*owner+lane%16,rows-1);
        const V8* input=reinterpret_cast<const V8*>(x)+((row/16*(D/32))*4+lane/16)*16+row%16;
        __syncthreads();
        #pragma unroll
        for(int s=0;s<StageK;s++)cache[(s*4+owner)*64+lane]=input[s*64];
        __syncthreads();
        for(int base=0;base<D/32;base+=StageK){
            const int current=(base/StageK)%Banks;
            const int next=(current+1)%Banks;
            V8 pending[StageK];
            if(base+StageK<D/32){
                #pragma unroll
                for(int s=0;s<StageK;s++)pending[s]=input[(base+StageK+s)*64];
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll 1
            for(int sk=0;sk<StageK;sk++){
                int k=base+sk;V8 a[MT],b[NT];
                #pragma unroll
                for(int m=0;m<MT;m++)a[m]=cache[((current*StageK+sk)*4+m)*64+lane];
            if constexpr(true){
                #pragma unroll
                for(int pair=0;pair<NT/2;pair++){
                    int pos=(((n0/NT)*(D/32)+k)*(NT/2)+pair)*64+lane;
                    using Wide=vec<uint32_t,4>;using Sixteen=vec<char,16>;
                    Wide word=reinterpret_cast<const Wide*>(w)[pos];
                    Sixteen v=__builtin_bit_cast(Sixteen,word);
                    b[2*pair]=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    b[2*pair+1]=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                }
            }else{
            #pragma unroll
            for(int n=0;n<NT;n++){
                b[n]=reinterpret_cast<const V8*>(w)[(((n0/NT)*(D/32)+k)*NT+n)*64+lane];
            }
            }
            #pragma unroll
            for(int m=0;m<MT;m++){
                #pragma unroll
                for(int n=0;n<NT;n++)sum[m][n]=mmac<char>(a[m],b[n],sum[m][n]);
            }
            }
            if(base+StageK<D/32){
                if constexpr(Banks==1)__syncthreads();
                #pragma unroll
                for(int s=0;s<StageK;s++)cache[((next*StageK+s)*4+owner)*64+lane]=pending[s];
                __syncthreads();
            }
        }
        static_assert(D==I && N==H && MT==4 && NT==8);
        using Four05=vec<uint16_t,4>;
        Four05 fragments[MT][NT]={};
        // Exact original Down scaling/rounding and SD physicalsideeffect.
        #pragma unroll
        for(int m=0;m<MT;m++){
            const int row=m0+m*16+lane%16;
            if(row>=rows)continue;
            #pragma unroll
            for(int n=0;n<NT;n++){
                const int part=lane/16,base=(n0+n)*16;
                #pragma unroll
                for(int j=0;j<4;j++){
                    const float scaled=float(sum[m][n][j])*(xs[row]*ws[base+part+4*j]);
                    fragments[m][n][j]=__builtin_bit_cast(uint16_t,b32_to_b16<bhalf_t>(scaled));
                }
                reinterpret_cast<Four05*>(y+row*N+base)[part]=fragments[m][n];
            }
        }
        // All original routed writers published before tail0. Each consumer
        // acquires after its matrix work, without any new global dependency.
        wait_return_task(a);
        __syncthreads();
        asm volatile("buffer_wbinvl1_vol" ::: "memory");
        __syncthreads();
        if(threadIdx.x==0)reinterpret_cast<int*>(smem)[0]=__hip_atomic_load(a.error,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        const int abort=reinterpret_cast<int*>(smem)[0];
        __syncthreads();
        if(abort)return;
        // Original fourwave task has commonM64 and adjacentN128 panels.
        const int panel_base=(logical_task%(nt/4))*512;
        auto* stage=reinterpret_cast<uint16_t*>(smem);
        #pragma unroll
        for(int m=0;m<MT;m++){
            const int r=lane%16,part=lane/16;
            #pragma unroll
            for(int n=0;n<NT;n++){
                #pragma unroll
                for(int j=0;j<4;j++){
                    const int col=owner*128+n*16+part+4*j;
                    stage[r*512+(col^(r<<2))]=fragments[m][n][j];
                }
            }
            __syncthreads();
            //1024vec8 perM16slice: fourrows perwave, allrows covered.
            for(int v=threadIdx.x;v<16*64;v+=256){
                const int row=v/64,col=(v%64)*8,token=m0+m*16+row;
                if(token<rows){
                    const Four05 lo=*reinterpret_cast<const Four05*>(stage+row*512+(col^(row<<2)));
                    const Four05 hi=*reinterpret_cast<const Four05*>(stage+row*512+((col+4)^(row<<2)));
                    SharedVec05 shared;
                    #pragma unroll
                    for(int j=0;j<4;j++){shared[j]=lo[j];shared[4+j]=hi[j];}
                    combine_canonical05(a,token,(panel_base+col)/8,shared);
                }
            }
            __syncthreads();
        }
    }
}

struct PipelineTasks { int first,passes,base,tiles; };
__device__ PipelineTasks pipeline_tasks(const Args& a){
    int tiles=a.offsets[E]/64;
    int first=tiles?(tiles-1)%80+1:0;
    int passes=tiles?1+(tiles-first+79)/80:0;
    return {first,passes,8+2*(passes+1),tiles};
}
struct SlabTasks { int next,prev,width,ng,nd,gather_first,gather_end; };
__device__ SlabTasks slab_tasks(const Args& a,PipelineTasks q,int pass){
    int width=pass?80:q.first,prev_width=pass<=1?q.first:80;
    int next=pass?q.first+(pass-1)*80:0,prev=pass>1?q.first+(pass-2)*80:0;
    int ng=pass<q.passes?min(q.tiles-next,width)*GatePanels:0;
    int nd=pass?min(q.tiles-prev,prev_width)*DownPanels:0;
    int begin=(next+width)*64,end=min(a.offsets[E],begin+80*64);
    // The final drain has no future gather. Negative/empty extents are zero.
    return {next,prev,width,ng,nd,begin,max(begin,end)};
}
__device__ int phase_tasks(const Args& a,RawInput30 raw,int p){
    if(p==0)return raw.enabled?(a.tokens+63)/64:0;
    if(p==1)return (a.tokens+255)/256;
    if(p==2)return 1+(((a.tokens+15)/16)*16*(H/8)+4095)/4096;
    if(p==3 || p==6)return (8*a.capacity*K+1023)/1024;
    if(p==4)return 1;
    if(p==5)return (a.offsets[E]+1023)/1024;
    PipelineTasks q=pipeline_tasks(a);
    if(p==7)return (q.first*64+15)/16;
    if(p<q.base){
        SlabTasks s=slab_tasks(a,q,(p-8)/2);
        if((p-8)%2==0)return s.ng+s.nd+(s.gather_end-s.gather_first+15)/16;
        return s.ng?(min(s.next+s.width,q.tiles)*64-s.next*64+15)/16:0;
    }
    int tail=p-q.base;
    if(tail==0)return 1;
    if(tail==4)return a.tokens==0?1:0;
    if(tail==5)return 0;
    if(tail==1)return ((a.tokens+63)/64)*(2*I/128)/4;
    if(tail==2)return (a.tokens+15)/16;
    if(tail==3)return ((a.tokens+63)/64)*(H/128)/4;
    return -1;
}
__device__ void execute_task(const Args& a,RawInput30 raw,int p,int task){
    int t=threadIdx.x;
    if(p==0){produce_raw30(a,raw,task);return;}
    if(p==1){
        int token=task*256+t;if(token<a.tokens){
            auto* ids=reinterpret_cast<const int64_t*>(a.peers[a.rank]+a.io)+token*K;
            U64 mask=0;for(int s=0;s<K;++s)if(ids[s]>=0 && ids[s]<E*8)mask|=U64(1)<<(a.group[ids[s]]*8+s);
            reinterpret_cast<U64*>(a.offsets+50)[token]=mask;
        }return;
    }
    if(p==2){if(task==0)input_ready_task(a);else shared_pack_task(a,task-1);return;}
    if(p==3){histogram_task(a,task);return;}
    if(p==4){
        if(t==0){int rows=0;for(int e=0;e<E;++e){a.offsets[e]=rows;rows=(rows+a.counts[e]+63)&~63;}
            a.offsets[E]=rows;if(rows>a.max_rows)atomicExch(a.error,3);}
        return;
    }
    if(p==5){
        for(int row=task*1024+t;row<min(a.offsets[E],(task+1)*1024);row+=256)a.experts[row]=a.routes[row]=-1;
        return;
    }
    if(p==6){
        for(int index=task*1024+t;index<min(8*a.capacity*K,(task+1)*1024);index+=256){
            int ticket=a.inverse[index];if(ticket<0)continue;
            int e=ticket&63,row=a.offsets[e]+(ticket>>6);
            a.routes[row]=index;a.experts[row]=e;a.inverse[index]=row;
        }return;
    }
    PipelineTasks q=pipeline_tasks(a);
    if(p==7){
        for(int row=task*16+t/64;row<min(q.first*64,(task+1)*16);row+=4)gather_expert_wave(a,row);
        return;
    }
    if(p<q.base){
        SlabTasks s=slab_tasks(a,q,(p-8)/2);
        if((p-8)%2){
            int begin=s.next*64+task*16,end=min(min(s.next+s.width,q.tiles)*64,begin+16);
            wave_swiglu<true>((BF16x4*)a.gate,(I8x4*)a.act,a.act_scale,nullptr,begin,end,4,10.f);
        }else{
            // Preserve early next-slab transfer alongside current compute:
            // one logical gather per seven math tasks, then drain remainder.
            const int math=s.ng+s.nd,gathers=(s.gather_end-s.gather_first+15)/16;
            const int interleave=min(math/7,gathers),mixed=interleave*8;
            int math_task=-1,gather_task=-1;
            if(task<mixed){if(task%8==0)gather_task=task/8;else math_task=task-task/8-1;}
            else{int at=task-mixed,left=math-interleave*7;if(at<left)math_task=interleave*7+at;else gather_task=interleave+at-left;}
            if(math_task>=0){
                if(math_task<s.ng)gate_tile(a,s.next+math_task/GatePanels,math_task%GatePanels,a.offsets[E]);
                else{int m,n;panel_coordinates<DownPanels,16>(math_task-s.ng,s.nd,m,n);down_tile(a,s.prev+m,n,a.offsets[E]);}
            }else{
                int begin=s.gather_first+gather_task*16;
                for(int row=begin+t/64;row<min(s.gather_end,begin+16);row+=4)gather_expert_wave(a,row);
            }
        }return;
    }
    switch(p-q.base){
      case 0:return_ready_task(a);break;
      case 1:shared_projection<H,2*I,4,8>(a.shared_pack,(const float*)(a.peers[a.rank]+a.so),a.sw1,a.swscale1,a.sg,a.tokens,a.audit_shared_raw,task);break;
      case 2:shared_activation(a,task);break;
      case 3:shared_projection_consumer05<I,H,4,8>(a,a.sq,a.ss,a.sw2,a.swscale2,a.sd,a.tokens,nullptr,task);break;
      case 4:wait_return_task(a);break;
      case 5:for(int v=task*1024+t;v<min(a.tokens*(H/8),(task+1)*1024);v+=256)combine(a,v);break;
    }
}
__global__ __launch_bounds__(256,1)
void routed_moe_tasks_sharedconsumer05(const Args launch_descriptor,RawInput30 raw,TaskState* state){
    // gfx936 HIP ABI: first explicit by-value argument starts at offset0.
    // Launch owns this immutable snapshot through completion. An explicit
    // kernarg view avoids this compiler's implicit per-thread object copy.
    static_assert(sizeof(Args)==344 && alignof(Args)==8 && sizeof(RawInput30)==48);
    const Args& a=*(const Args*)(__builtin_amdgcn_kernarg_segment_ptr());
    task_begin(state,a.epoch,&a,raw.enabled);
    __shared__ int phase,task,count;
    int last_phase=-1;
    for(;;){
        if(threadIdx.x==0){
            int seen=phase_peek(&state->phase);
            // Use the acquire's returned value: phase may advance again
            // between peek and acquire. Every newly entered phase acquires.
            phase=seen==last_phase?seen:phase_load(&state->phase);
        }
        __syncthreads();
        if(phase!=last_phase){asm volatile("buffer_wbinvl1_vol" ::: "memory");last_phase=phase;}
        if(threadIdx.x==0){
            int error=__hip_atomic_load(a.error,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
            if(error)phase_store(&state->phase,-1);
            count=(phase<0 || error)?-1:phase_tasks(a,raw,phase);
            task=count>0?atomicAdd(state->next+phase,1):-1;
        }
        __syncthreads();
        if(count<0)return;
        if(!count){if(threadIdx.x==0)phase_advance(&state->phase,phase);__syncthreads();continue;}
        if(task>=count){
            if(threadIdx.x==0)while(phase_peek(&state->phase)==phase)__builtin_amdgcn_s_sleep(1);
            __syncthreads();continue;
        }
        execute_task(a,raw,phase,task);__syncthreads();
        task_finish(state,phase,count);
    }
}
// Same progress helpers, oversubscription and epoch reuse, no inter-CTA wait
// on an unadmitted physical block and no host-assisted release.
__global__ void task_progress_probe_sharedconsumer05(TaskState* state,int* output,int tasks,int phases,int epoch){
    task_begin(state,epoch,nullptr,0);
    __shared__ int p,t;
    int last_phase=-1;
    for(;;){
        if(threadIdx.x==0){
            int seen=phase_peek(&state->phase);
            p=seen==last_phase?seen:phase_load(&state->phase);
        }
        __syncthreads();if(p<0 || p>=phases)return;
        if(p!=last_phase){asm volatile("buffer_wbinvl1_vol" ::: "memory");last_phase=p;}
        if(threadIdx.x==0)t=atomicAdd(state->next+p,1);
        __syncthreads();
        if(t>=tasks){
            if(threadIdx.x==0){
                auto started=clock64();
                while(phase_peek(&state->phase)==p){
                    if(clock64()-started>60000000000ull){phase_store(&state->phase,-1);break;}
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __syncthreads();continue;
        }
        if(threadIdx.x==0)output[p*tasks+t]=p?output[(p-1)*tasks+(t+1)%tasks]+t+epoch:t+epoch;
        __syncthreads();task_finish(state,p,tasks);
    }
}
struct Limits{int blocks,regs,local;};
extern "C" int prepare_moe(int pipeline,Limits* out){
    if(!out || pipeline<0 || pipeline>5)return hipErrorInvalidValue;
    int active,device;hipDeviceProp_t props{};hipFuncAttributes attrs{};
    auto rc=hipGetDevice(&device);if(rc)return rc;
    if((rc=hipGetDeviceProperties(&props,device)))return rc;
    if((rc=hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,routed_moe_tasks_sharedconsumer05,256,SharedBytes)))return rc;
    if((rc=hipFuncGetAttributes(&attrs,(const void*)routed_moe_tasks_sharedconsumer05)))return rc;
    *out={active*props.multiProcessorCount,attrs.numRegs,(int)attrs.localSizeBytes};return hipSuccess;
}
static thread_local TaskState* owner_state=nullptr;
static thread_local int owner_device=-1;
static thread_local hipCtx_t owner_context=nullptr;
static thread_local int last_epoch=0;
static thread_local hipStream_t owner_stream=nullptr;
static thread_local bool stream_bound=false;
static thread_local unsigned long long ordinary_submissions=0;
extern "C" int task_state_words(){return sizeof(TaskState)/sizeof(int);}
extern "C" int initialize_task_state(void* state){
    if(!state)return hipErrorInvalidValue;
    int device;int rc=hipGetDevice(&device);if(rc)return rc;
    if(owner_state && owner_state!=state)return hipErrorInvalidValue;
    hipCtx_t context;if((rc=hipCtxGetCurrent(&context)))return rc;
    owner_state=static_cast<TaskState*>(state);owner_device=device;owner_context=context;last_epoch=0;stream_bound=false;return hipSuccess;
}
extern "C" int release_task_state(){owner_state=nullptr;owner_device=-1;owner_context=nullptr;last_epoch=0;stream_bound=false;return hipSuccess;}
static int launch_raw_impl30(Args* a,const RawInput30* input,int pipeline,int desired,hipStream_t stream,int* used){
    if(!a || !used || !owner_state || pipeline<0 || pipeline>5 || desired<=0 || a->epoch<=0)return hipErrorInvalidValue;
    if(a->tokens<0 || a->tokens>a->capacity || !a->inverse || a->max_rows>0x01ffffff || (a->max_rows+5119)/5120*2+32>=MaxTaskPhases)return hipErrorInvalidValue;
    int device;int rc=hipGetDevice(&device);if(rc)return rc;
    hipCtx_t context;if((rc=hipCtxGetCurrent(&context)))return rc;
    if(device!=owner_device || context!=owner_context || a->epoch<=last_epoch || (stream_bound && owner_stream!=stream))return hipErrorInvalidValue;
    RawInput30 raw{};if(input)raw=*input;
    if(raw.enabled && ((raw.id_bytes!=4 && raw.id_bytes!=8) || (raw.table_bytes!=4 && raw.table_bytes!=8) || (a->tokens && (!raw.x || !raw.ids || !raw.weights || !raw.table || (reinterpret_cast<uintptr_t>(raw.x)&15)))))return hipErrorInvalidValue;
    Limits limits{};if((rc=prepare_moe(pipeline,&limits)))return rc;
    *used=std::min(desired,limits.blocks);if(*used<=0)return hipErrorInvalidConfiguration;
    owner_stream=stream;stream_bound=true;
    hipLaunchKernelGGL(routed_moe_tasks_sharedconsumer05,dim3(*used),dim3(256),SharedBytes,stream,*a,raw,owner_state);
    rc=hipGetLastError();if(rc==hipSuccess){++ordinary_submissions;last_epoch=a->epoch;}return rc;
}
extern "C" int uses_cooperative_module(){return 0;}
extern "C" unsigned long long cooperative_module_launch_count(){return 0;}
extern "C" int uses_finite_task_progress(){return 1;}
extern "C" unsigned long long ordinary_task_launch_count(){return ordinary_submissions;}
extern "C" int launch_moe(Args* a,int p,int d,hipStream_t s,int* used){return launch_raw_impl30(a,nullptr,p,d,s,used);}
extern "C" int launch_moe_raw(Args* a,const RawInput30* r,int p,int d,hipStream_t s,int* used){if(!r || !r->enabled)return hipErrorInvalidValue;return launch_raw_impl30(a,r,p,d,s,used);}
extern "C" int self_test_task_progress(void* state,int* output,int tasks,int phases,int epoch,int blocks,hipStream_t stream){
    if(!state || !output || tasks<=0 || phases<=0 || phases>=MaxTaskPhases || epoch<=0 || blocks<=0)return hipErrorInvalidValue;
    hipLaunchKernelGGL(task_progress_probe_sharedconsumer05,dim3(blocks),dim3(256),0,stream,static_cast<TaskState*>(state),output,tasks,phases,epoch);
    return hipGetLastError();
}
extern "C" int has_inline_raw_producer(){return 1;}


extern "C" int emits_packed_activation(){return 1;}

extern "C" int shared_weight_panel_8(){return 1;}

extern "C" int initialize_exact_bf16_silu(hipStream_t stream,void* host){
    hipLaunchKernelGGL(populate_silu_bf16,dim3(256),dim3(256),0,stream);
    auto status=hipGetLastError();
    if(status!=hipSuccess)return status;
    status=hipStreamSynchronize(stream);
    if(status!=hipSuccess)return status;
    return hipMemcpyFromSymbol(host,HIP_SYMBOL(silu_bf16_values),sizeof(silu_bf16_values),0,hipMemcpyDeviceToHost);
}

extern "C" int emits_shared_product(){return 1;}

extern "C" int pairs_shared_panels(){return 1;}

extern "C" int shared_wave_product_layout(){return 1;}

extern "C" int emits_shared_down_transposed_four(){return 1;}

extern "C" int pairs_w8_fragments_gate(){return 1;}

extern "C" int pairs_w8_fragments_down(){return 1;}
