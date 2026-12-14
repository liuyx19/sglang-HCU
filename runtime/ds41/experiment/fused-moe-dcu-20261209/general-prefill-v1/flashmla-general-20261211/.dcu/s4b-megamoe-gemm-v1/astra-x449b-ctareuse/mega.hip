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
        if(r.reserved==0 && lane<K){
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


// Called only on a fully Gate-retired tile, or a range of such tiles.
// First 512 B of each 64-row private X tile are now free. x is NOT xo.
// We reuse only the storage, not the original int8 value or the route map.
__device__ __forceinline__ void ready_destinations(const Args& a,int begin,int end){
    const int r=begin+threadIdx.x;
    if(r<end){
        const int ticket=a.routes[r];
        uint64_t p=0;
        if(ticket>=0){
            const int slot=ticket>>3;
            const int row=slot%K*a.capacity+slot/K;
            p=a.peers[ticket&7]+a.co+uint64_t(row)*(H*2);
        }
        const int wr=(r&3)*16+((r&63)>>2);
        reinterpret_cast<uint64_t*>(a.x)[uint64_t(r&~63)*(H/8)+wr]=p;
    }
}
__device__ void gate_tile(const Args&a,int m,int n,int rows) {
    W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_CONTIGUOUS_compact<TILE_ARGS>(
        m,n,a.x,a.w1,a.gate,a.scale,a.s1,a.experts,rows,2*I,H,1,2*I,1,1,a.r1,a.rs1,E);
}
__device__ void down_tile(const Args&a,int m,int n,int rows) {
    scnet_p3_down_scheduled<TILE_ARGS>(m,n,a.act,a.w2,nullptr,a.act_scale,a.s2,a.experts,
        rows,H,I,1,H,1,1,a.r2,a.rs2,nullptr,E,a.peers,a.routes,a.capacity,a.co,a.x);
}
__device__ __forceinline__ void gather_expert_wave(const Args& a,int row){
    const int lane=threadIdx.x%64;
    const int route=a.routes[row];
    if(route<0)return;
    const int origin=route&7,token=(route>>3)/K;
    const U64 peer=a.peers[origin];
    const int4* src=reinterpret_cast<const int4*>(peer+a.xo)+token*(H/16);
    // For a local token retain the existing direct copy.
    if(origin!=a.rank){
        const int first_slot=(origin*a.capacity+token)*K;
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
constexpr int TaskStateHeaderWords=2050,DirectControlWords=3;
constexpr int TaskStateAllocationWords=TaskStateHeaderWords+DirectControlWords;
static_assert(sizeof(TaskState)==TaskStateHeaderWords*sizeof(int));
__host__ __device__ __forceinline__ int* task_direct_control(TaskState* state){
    return reinterpret_cast<int*>(state)+TaskStateHeaderWords;
}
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
            // phase <= 8+2*(ceil(max_rows/(80*64))+1)+6. MaxTaskPhases
            // checked at launch. Clear both out-of-band steal counters too.
            const int used=a?min(MaxTaskPhases,32+2*((a->max_rows+5119)/5120)):MaxTaskPhases;
            for(int p=0;p<used;++p)s->next[p]=s->done[p]=0;
            if(a){
                // Issue slots 920-921 never overlap regular queue issue
                // counters (guarded at launch). The corresponding completion
                // slots can be reassigned by phase 5 after these phases retire.
                s->next[920]=s->next[921]=s->done[920]=s->done[921]=0;
                s->next[MaxTaskPhases-1]=s->next[MaxTaskPhases-2]=0;
                s->done[MaxTaskPhases-1]=s->done[MaxTaskPhases-2]=0;
            }
            if(a){
                for(int j=MaxTaskPhases-82;j<MaxTaskPhases-2;++j)s->done[j]=0;
            }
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
    // Activation output storage is not live until after dispatch and Gate.
    auto* origin_count=reinterpret_cast<int*>(a.act);
    for(int i=threadIdx.x;i<8*392;i+=256)origin_count[i]=0;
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
// Each source has a fixed physical stride, but only its announced rows are valid.
// The acquire of all eight epoch signals in phase 2 precedes every call below.
__device__ __forceinline__ int route_tiles(const Args& a){
    if(a.tokens>a.capacity/2)return (8*a.capacity*K+1023)/1024;
    const int* lens=reinterpret_cast<const int*>(a.signals[a.rank])+16;
    int tiles=0;
    for(int peer=0;peer<8;++peer)tiles+=(lens[peer]*K+1023)/1024;
    return tiles;
}
__device__ __forceinline__ void route_interval(const Args& a,int task,int& begin,int& end){
    begin=task*1024;end=min(begin+1024,8*a.capacity*K);
    if(a.tokens>a.capacity/2)return;
    const int* lens=reinterpret_cast<const int*>(a.signals[a.rank])+16;
    for(int peer=0;peer<8;++peer){
        int entries=lens[peer]*K, tiles=(entries+1023)/1024;
        if(task<tiles){
            begin=peer*a.capacity*K+task*1024;
            end=peer*a.capacity*K+min(entries,(task+1)*1024);
            return;
        }
        task-=tiles;
    }
    begin=end=0;
}
// Extra logical phases use separate issue counters from all pipeline phases.
// The owner of a route may change only among exact replicas. The original
// source grouping, slot, returned weight, and accumulation order never change.
struct BalanceMeta { int primary[8]; };
constexpr int PlanPhase=920, ApplyPhase=921, NPhys=8*E;
constexpr int Traffic=64, OriginalHistogram=Traffic+NPhys;
static_assert(OriginalHistogram+E<=512);
__device__ __forceinline__ void next_moe_phase(int *ptr,int from) {
    const int to=from==3?PlanPhase:from==PlanPhase?ApplyPhase:from==ApplyPhase?4:from+1;
    int wanted=from;
    __hip_atomic_compare_exchange_strong(ptr,&wanted,to,__ATOMIC_ACQ_REL,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void traffic_histogram(const Args& a,int task){
    extern __shared__ int scratch[];
    int* stat=scratch;
    const int t=threadIdx.x;
    const int* lens=reinterpret_cast<const int*>(a.signals[a.rank])+16;
    int first,last;route_interval(a,task,first,last);
    auto* origin_count=reinterpret_cast<int*>(a.act);
    // Handle an interval straddling peers without assuming aligned capacities.
    while(first<last) {
        const int source=first/(a.capacity*K);
        const int stop=min(last,(source+1)*(a.capacity*K));
        for(int i=t;i<NPhys;i+=256)stat[i]=0;
        __syncthreads();
        for(int i=first+t;i<stop;i+=256){
            const int idx=i-source*(a.capacity*K);
            int physical=-1;
            if(idx/K<lens[source]){
                const int64_t id=reinterpret_cast<const int64_t*>(a.peers[source]+a.io)[idx];
                if(uint64_t(id)<NPhys){
                    physical=int(id);atomicAdd(stat+physical,1);
                }
            }
            a.inverse[i]=physical;
        }
        __syncthreads();
        for(int i=t;i<NPhys;i+=256)if(stat[i])atomicAdd(origin_count+source*NPhys+i,stat[i]);
        first=stop;
        __syncthreads();
    }
}
__device__ __forceinline__ void plan_owners(const Args& a,const BalanceMeta& meta){
    extern __shared__ int scratch[];
    const int t=threadIdx.x, lane=t&63, wave=t/64;
    int* n=scratch;
    int* dst=n+NPhys;
    int* pressure=dst+NPhys;
    const int* origin_count=reinterpret_cast<const int*>(a.act);
    int* from=pressure+8;
    static_assert((3*NPhys+8)*sizeof(int)<=SharedBytes);
    for(int i=t;i<NPhys;i+=256){
        int total=0;
        #pragma unroll
        for(int r=0;r<8;++r)total+=origin_count[r*NPhys+i];
        n[i]=total;dst[i]=0;
        from[i]=origin_count[(i/E)*NPhys+i];
    }
    __syncthreads();
    if(t<E)a.counts[OriginalHistogram+t]=n[a.rank*E+t];
    #pragma unroll
    for(int i=0;i<2;++i){
        const int r=wave+4*i;
        const int rows=lane<E?n[r*E+lane]:0;
        int q=2*((rows+63)/64)+int(rows!=0);
        #pragma unroll
        for(int j=32;j;j>>=1)q+=__shfl_xor(q,j,64);
        if(lane==0)pressure[r]=q;
    }
    __syncthreads();
    // One edge per lane. Each edge connects two slots of the same expert.
    // The slot order is used only as a deterministic tie-break for equal gains.
    const int a0=meta.primary[lane&7], b0=(lane&7)*E+48;
    #pragma unroll 1
    for(int k=0;k<16;++k) {
        if(wave==0){
            const int ha=pressure[a0/E],hb=pressure[b0/E];
            const bool flip=ha<hb;
            const int src=flip?b0:a0, dest=flip?a0:b0;
            const int diff=flip?hb-ha:ha-hb;
            const int size=n[src];
            // dst encodes the current net quota until the final pass.
            // Quotas are backed exclusively by original owners, never
            // transitive dependencies on another rank's decisions.
            const unsigned old=dst[src],inv=dst[dest];
            const int pledged=old&131071u;
            const int undo=int(inv>>17)==src?int(inv&131071u):0;
            const int spare=(!pledged || int(old>>17)==dest)?size/64-pledged:0;
            const int delta=min((diff+1)/4,spare+undo);
            unsigned best=unsigned(delta)*unsigned(diff-2*delta);
            int index=lane&7;
            #pragma unroll
            for(int d=4;d;d>>=1){
                const auto alt=__shfl_xor(best,d,64);
                const int other=__shfl_xor(index,d,64);
                if(alt>best || (alt==best && other<index)){
                    best=alt;index=other;
                }
            }
            if(delta>0 && lane==index){
                const int repay=min(delta,undo);
                if(repay)dst[dest]=repay==undo?0:int(inv)-repay;
                if(delta>repay)dst[src]=(dest<<17)|(pledged+delta-repay);
                pressure[src/E]-=2*delta;
                pressure[dest/E]+=2*delta;
            }
        }
        __syncthreads();
    }
    for(int src=t;src<NPhys;src+=256) {
        const int cur=dst[src];
        if(cur){
            const int dest=cur>>17,delta=cur&131071,size=n[src];

                const int target_rows=delta*64;
                const int nearby=origin_count[(dest/E)*NPhys+src];
                const int original=from[src],remote=size-nearby-original;
                const int mode=target_rows<=nearby?1:target_rows<=nearby+remote?2:3;
                const int positions=mode==1?nearby:mode==2?remote:original;
                const int chosen=mode==1?target_rows:mode==2?target_rows-nearby:target_rows-nearby-remote;
                const unsigned threshold=(uint64_t(chosen)<<16)/unsigned(positions);
                dst[src]=(mode<<26)|(dest<<17)|int(threshold);

        }
        a.counts[Traffic+src]=dst[src];
    }

}
__device__ __forceinline__ int worker_for_route(int id,unsigned task,const int* map,int sender) {
    if(unsigned(id)>=NPhys)return -1;
    const unsigned command=map[id];
    const unsigned x=task*0x9e3779b9u;
    const unsigned y=(x^(x>>16))*0x85ebca6bu;
    const int dest=int((command>>17)&511u),mode=int(command>>26);
    const bool selected=(y>>16)<(command&131071u);
    const bool towards=sender==dest/E,already_local=sender==id/E;
    const bool use_copy=mode==1?(towards && selected):
                        mode==2?(towards || (!already_local && selected)):
                        mode==3?(!already_local || selected):false;
    return use_copy?dest:id;
}
__device__ __forceinline__ void remap_histogram(const Args& a,int task){
    extern __shared__ int scratch[];
    int* local_count=scratch;int* base=scratch+E;
    int* table=base+E;
    if(threadIdx.x<E)local_count[threadIdx.x]=0;
    for(int i=threadIdx.x;i<NPhys;i+=256)table[i]=a.counts[Traffic+i];
    __syncthreads();
    int begin,end;route_interval(a,task,begin,end);
    for(int t=begin+threadIdx.x;t<end;t+=256){
        int e=worker_for_route(a.inverse[t],unsigned(t),table,t/(a.capacity*K))-a.rank*E;
        int ticket=-1;
        if(unsigned(e)<E)ticket=(atomicAdd(local_count+e,1)<<6)|e;
        a.inverse[t]=ticket;
    }
    __syncthreads();
    if(threadIdx.x<E){int n=local_count[threadIdx.x];base[threadIdx.x]=n?atomicAdd(a.counts+threadIdx.x,n):0;}
    __syncthreads();
    for(int t=begin+threadIdx.x;t<end;t+=256){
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

template<int D, int N, int MT, int NT,bool SingleTask=false>
__device__ __forceinline__ void shared_projection_consumer05(const Args& a,const char* x, const float* xs,
        const char* w,const float* ws,bhalf_t* y,int rows,bhalf_t* raw=nullptr,int logical_task=-1) {
    using V8=vec<char,8>; using V4=vec<int,4>;
    const int lane=threadIdx.x%64;
    static_assert(!SingleTask || N%(NT*16*4)==0);
    const int wave=SingleTask?logical_task*4+threadIdx.x/64:logical_task<0?(blockIdx.x*blockDim.x+threadIdx.x)/64:logical_task*4+threadIdx.x/64;
    const int stride=SingleTask?1:logical_task<0?gridDim.x*blockDim.x/64:4;
    const int nt=N/(NT*16);
    const int tile_end=SingleTask?wave+1:logical_task<0?((rows+16*MT-1)/(16*MT))*nt:min(((rows+16*MT-1)/(16*MT))*nt,(logical_task+1)*4);
    for(int tile=wave;tile<tile_end;tile+=stride){
        // Each wave owns one task/panel. Broadcast its uniform coordinates.
        const int m0=__builtin_amdgcn_readfirstlane((tile/nt)*(MT*16));
        const int n0=__builtin_amdgcn_readfirstlane((tile%nt)*NT);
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

            static_assert(StageK==8 && NT==8 && MT==4 && uint64_t(D)*N<=0x7fffffffu);
            using Wide=vec<int,4>;using Sixteen=vec<char,16>;
            Wide ring[8];
            const int wp=__builtin_amdgcn_readfirstlane(((n0/NT)*(D/32)+base)*4*64*16);
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[0],wp+((0)*4+0)*64*16,lane*16);
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[1],wp+((0)*4+1)*64*16,lane*16);
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[2],wp+((0)*4+2)*64*16,lane*16);
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[3],wp+((0)*4+3)*64*16,lane*16);
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[4],wp+((1)*4+0)*64*16,lane*16);
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[5],wp+((1)*4+1)*64*16,lane*16);
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[6],wp+((1)*4+2)*64*16,lane*16);
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[7],wp+((1)*4+3)*64*16,lane*16);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll 1
            for(int unit=0;unit<StageK-2;unit+=2){

              {
                V8 a[MT];
                #pragma unroll
                for(int m=0;m<MT;m++)a[m]=cache[((current*StageK+unit+0)*4+m)*64+lane];
                __builtin_amdgcn_sched_barrier(0);

                {
                    constexpr int pair=0;
                    vmcnt_only_wait(7);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[0]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[0],wp+((unit+2)*4+0)*64*16,lane*16);

                {
                    constexpr int pair=1;
                    vmcnt_only_wait(7);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[1]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[1],wp+((unit+2)*4+1)*64*16,lane*16);

                {
                    constexpr int pair=2;
                    vmcnt_only_wait(7);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[2]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[2],wp+((unit+2)*4+2)*64*16,lane*16);

                {
                    constexpr int pair=3;
                    vmcnt_only_wait(7);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[3]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[3],wp+((unit+2)*4+3)*64*16,lane*16);
              }

              {
                V8 a[MT];
                #pragma unroll
                for(int m=0;m<MT;m++)a[m]=cache[((current*StageK+unit+1)*4+m)*64+lane];
                __builtin_amdgcn_sched_barrier(0);

                {
                    constexpr int pair=0;
                    vmcnt_only_wait(7);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[4]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[4],wp+((unit+3)*4+0)*64*16,lane*16);

                {
                    constexpr int pair=1;
                    vmcnt_only_wait(7);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[5]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[5],wp+((unit+3)*4+1)*64*16,lane*16);

                {
                    constexpr int pair=2;
                    vmcnt_only_wait(7);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[6]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[6],wp+((unit+3)*4+2)*64*16,lane*16);

                {
                    constexpr int pair=3;
                    vmcnt_only_wait(7);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[7]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            buffer_load_reg_dwordx4_w4a8<true,char>(w,ring[7],wp+((unit+3)*4+3)*64*16,lane*16);
              }
            }
            { constexpr int unit=StageK-2;

              {
                V8 a[MT];
                #pragma unroll
                for(int m=0;m<MT;m++)a[m]=cache[((current*StageK+unit+0)*4+m)*64+lane];
                __builtin_amdgcn_sched_barrier(0);

                {
                    constexpr int pair=0;
                    vmcnt_only_wait(7);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[0]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }

                {
                    constexpr int pair=1;
                    vmcnt_only_wait(6);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[1]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }

                {
                    constexpr int pair=2;
                    vmcnt_only_wait(5);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[2]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }

                {
                    constexpr int pair=3;
                    vmcnt_only_wait(4);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[3]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
              }

              {
                V8 a[MT];
                #pragma unroll
                for(int m=0;m<MT;m++)a[m]=cache[((current*StageK+unit+1)*4+m)*64+lane];
                __builtin_amdgcn_sched_barrier(0);

                {
                    constexpr int pair=0;
                    vmcnt_only_wait(3);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[4]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }

                {
                    constexpr int pair=1;
                    vmcnt_only_wait(2);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[5]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }

                {
                    constexpr int pair=2;
                    vmcnt_only_wait(1);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[6]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }

                {
                    constexpr int pair=3;
                    vmcnt_only_wait(0);
                    Sixteen v=__builtin_bit_cast(Sixteen,ring[7]);
                    V8 b0=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    V8 b1=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                    #pragma unroll
                    for(int m=0;m<MT;m++){
                        sum[m][2*pair]=mmac<char>(a[m],b0,sum[m][2*pair]);
                        sum[m][2*pair+1]=mmac<char>(a[m],b1,sum[m][2*pair+1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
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
                if(a.audit_shared_raw)reinterpret_cast<Four05*>(y+row*N+base)[part]=fragments[m][n];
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
                // Store all four source fragments together. The only change
                // is the physical ordering inside this 16-column LDS strip.
                const int col=owner*128+n*16+4*part;
                *reinterpret_cast<Four05*>(stage+r*512+(col^(r<<2)))=fragments[m][n];
            }
            __syncthreads();
            //1024vec8 perM16slice: fourrows perwave, allrows covered.
            for(int v=threadIdx.x;v<16*64;v+=256){
                const int row=v/64,col=(v%64)*8,token=m0+m*16+row;
                if(token<rows){
                    SharedVec05 shared;
                    const int begin=col&~15;
                    const int half=(col&8)>>2;
                    #pragma unroll
                    for(int g=0;g<4;g++){
                        const int addr=row*512+((begin+4*g+half)^(row<<2));
                        const auto bits=*reinterpret_cast<const vec<uint16_t,2>*>(stage+addr);
                        shared[g]=bits[0];shared[g+4]=bits[1];
                    }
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
    // With no inner steady-state slab, avoid paying drain on an entire
    // cohort after a first Gate wave incapable of filling the resident CTA set.
    if(passes==2 && first*GatePanels<int(gridDim.x))first=(first+81)/2;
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
__device__ __forceinline__ bool can_steal_shared(const Args& a,RawInput30 raw){
    return raw.reserved==4 && 2*((a.max_rows+5119)/5120)+32<MaxTaskPhases-2;
}
__device__ __forceinline__ int shared_gate_work(const Args& a){return ((a.tokens+63)/64)*(2*I/128)/4;}
// The two highest slots belong to sharing. The 80 completion counters
// are taken from untouched high DONE words only when every capacity-bounded
// regular phase ends strictly below them. No change to allocation or ABI.
__device__ __forceinline__ bool allow_inline_quant(const Args& a){
    return 2*((a.max_rows+5119)/5120)+32 < MaxTaskPhases-82;
}
__device__ __forceinline__ bool enough_background(const Args& a,SlabTasks s){
    const int background=s.nd+(s.gather_end-s.gather_first)/16;
    return allow_inline_quant(a) && background>=int(gridDim.x) && s.ng>=int(gridDim.x);
}
// Ticket sequence is topological in every resident group. Waiters can only
// depend on CTAs that already acquired a lower ticket, never a later CTA.
constexpr int FRead=3,FAct=4,FRotate=4,FBase=64;
static_assert(FRotate<=FAct+1);
static_assert(16+2*((MaxTaskPhases-FBase-2+79)/80)<FBase);
__device__ __forceinline__ bool can_flow(int tiles){
    return tiles>=(FRead+FAct)*16 && tiles<=MaxTaskPhases-FBase-2;
}
__device__ __forceinline__ void await_local(const int* p,int value){
    if(threadIdx.x==0){
        int observed=phase_load(p);
        while(observed<value){
            while(phase_peek(p)<value)__builtin_amdgcn_s_sleep(1);
            observed=phase_load(p);
        }
    }
    __syncthreads();
    asm volatile("buffer_wbinvl1_vol" ::: "memory");
}
__device__ __forceinline__ void raw_order(int ord,int tiles,int& g,int& d,int& r){
    constexpr int GP=16*GatePanels,DP=16*DownPanels,RP=16*4;
    const int complete=tiles/16;
    constexpr int head=(FRead+FAct)*RP;
    const int middle=complete-FRead-FAct;
    const int remainder=tiles-complete*16;
    constexpr int prologue=FRead*RP;
    if(ord<prologue){r=ord;return;}
    ord-=prologue;
    if(ord<FAct*(GP+RP)){
        const int cohort=ord/(GP+RP),local=ord%(GP+RP);
        const int prior=local*RP/(RP+GP);
        if((local+1)*RP/(RP+GP)!=prior)r=prologue+cohort*RP+prior;
        else g=cohort*GP+local-prior;
        return;
    }
    ord-=FAct*(GP+RP);
    if(ord<middle*(GP+DP+RP)){
        const int cohort=ord/(GP+DP+RP),local=ord%(GP+DP+RP);
        const int prior=local*RP/(RP+GP+DP);
        const int seq=local-prior;
        if((local+1)*RP/(RP+GP+DP)!=prior)r=head+cohort*RP+prior;
        else if(seq<GP)g=(cohort+FAct)*GP+seq;
        else d=cohort*DP+seq-GP;
        return;
    }
    ord-=middle*(GP+DP+RP);
    if(ord<remainder*4){r=complete*RP+ord;return;}
    ord-=remainder*4;
    if(ord<FRead*(GP+DP)){
        const int cohort=middle+ord/(GP+DP),local=ord%(GP+DP);
        if(local<GP)g=(cohort+FAct)*GP+local;
        else d=cohort*DP+local-GP;
        return;
    }
    ord-=FRead*(GP+DP);
    if(ord<remainder*GatePanels)g=complete*GP+ord;
    else d=(complete-FAct)*DP+ord-remainder*GatePanels;
}
__device__ __forceinline__ void flow_order(int ord,int tiles,int& g,int& d,int& r){
    raw_order(ord,tiles,g,d,r);
    constexpr int Fan=4,Cols=16*DownPanels*Fan;
    static_assert(FRotate%Fan==0 && Fan<=FAct);
    if (d>=0 && d<(tiles/(Fan*16))*Cols) {
        const int offset=d%Cols;
        const int line=offset%(16*Fan);
        const int panel=offset/(16*Fan);
        const int subgroup=line%Fan;
        const int row=(line/Fan)^((panel&1)?15:0);
        d=d-offset+subgroup*(16*DownPanels)+panel*16+row;
    }

    constexpr int rows=16*2,span=rows*GatePanels;
    // The first Down ticket in each aligned rotation can only target
    // one of its own Fan complete groups. FAct already covered all
    // Gate tickets of those groups before that first Down ticket.
    static_assert(FRead*16>=rows && FAct>=FRotate && Fan==FRotate && (16*Fan)%rows==0);
    if(g>=0){
        if(g<(tiles/rows)*span){
            const int at=g%span;
            // The preceding panel ends on the rows first used by the next.
            const int row=(at%rows)^((at/rows&1)?rows-1:0);
            g=g-at+row*GatePanels+at/rows;
        }else if(g<(tiles/16)*(16*GatePanels)){
            const int at=g%(16*GatePanels);
            g=g-at+(at%16)*GatePanels+at/16;
        }
    }
}
__device__ int phase_tasks(const Args& a,RawInput30 raw,int p){
    if(p==0)return raw.reserved==4?0:raw.enabled?(a.tokens+63)/64:0;
    if(p==1)return (a.tokens+255)/256;
    if(p==2 && can_steal_shared(a,raw))return 1+min(int(gridDim.x)-1,shared_gate_work(a));
    if(p==2)return (raw.reserved==4||raw.reserved==5)?1:1+(((a.tokens+15)/16)*16*(H/8)+4095)/4096;
    if(p==PlanPhase)return 1;
    if(p==3 || p==6 || p==ApplyPhase)return route_tiles(a);
    if(p==4)return 1;
    if(p==5)return (a.offsets[E]+1023)/1024;
    PipelineTasks q=pipeline_tasks(a);
    if(can_flow(q.tiles) && p<q.base)
        return p==7?q.tiles*(GatePanels+DownPanels+4):0;
    if(p==7)return (q.first*64+15)/16;
    if(p<q.base){
        SlabTasks s=slab_tasks(a,q,(p-8)/2);
        if((p-8)%2==0)return s.ng+s.nd+(s.gather_end-s.gather_first+15)/16;
        if(enough_background(a,s))return 0;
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
__device__ void execute_task(const Args& a,RawInput30 raw,const BalanceMeta& meta,int p,int task,TaskState* state){
    int t=threadIdx.x;
    if(p==0 && raw.reserved==5){
        const auto &r=raw;
        auto *ids=reinterpret_cast<int64_t*>(a.peers[a.rank]+a.io);
        auto *weights=reinterpret_cast<float*>(a.peers[a.rank]+a.wo);
        for(int j=t;j<64*K;j+=blockDim.x){
            const int row=task*64+j/K,lane=j%K;
            if(row>=a.tokens)break;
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
        return;
    }
    if(p==0){if(raw.reserved!=4)produce_raw30(a,raw,task);return;}
    if(p==1){
        int token=task*256+t;if(token<a.tokens){
            auto* ids=reinterpret_cast<const int64_t*>(a.peers[a.rank]+a.io)+token*K;
            U64 mask=0;for(int s=0;s<K;++s)if(ids[s]>=0 && ids[s]<E*8)mask|=U64(1)<<(a.group[ids[s]]*8+s);
            reinterpret_cast<U64*>(a.offsets+50)[token]=mask;
        }return;
    }
    if(p==2 && can_steal_shared(a,raw)){
        int* finished=state->next+MaxTaskPhases-2;
        int* stolen=state->next+MaxTaskPhases-1;
        if(task==0){
            input_ready_task(a);
            __syncthreads();
            if(t==0)phase_store(finished,1);
        }else{
            __shared__ int work;
            const int total=shared_gate_work(a);
            for(;;){
                if(t==0)work=phase_load(finished)?total:atomicAdd(stolen,1);
                __syncthreads();
                if(work>=total)break;
                shared_projection<H,2*I,4,8,true>(a.shared_pack,(const float*)(a.peers[a.rank]+a.so),a.sw1,a.swscale1,a.sg,a.tokens,a.audit_shared_raw,work);
                __syncthreads();
            }
        }
        return;
    }
    if(p==2){if(task==0)input_ready_task(a);else if(raw.reserved!=4 && raw.reserved!=5)shared_pack_task(a,task-1);return;}
    if(p==3){traffic_histogram(a,task);return;}
    if(p==PlanPhase){plan_owners(a,meta);return;}
    if(p==ApplyPhase){remap_histogram(a,task);return;}
    if(p==4){
        // All waves in this CTA retire before ticket scatter. The previous
        // planner no longer needs its per-origin histogram in this arena.
        // This table expires before any routed activation can be written.
        if(t<64){
            int tiles=t<E?(a.counts[t]+63)/64:0;
            unsigned long long dense=__ballot(tiles>=16);
            const int large_before=__popcll(dense&((1ull<<t)-1));
            const int bucket=int(tiles<16);
            const int first=bucket==0?tiles:0,second=bucket==1?tiles:0;
            int all=tiles,x=first,y=second;
            #pragma unroll
            for(int d=1;d<64;d*=2){
                int a0=__shfl_up(all,d,64),b0=__shfl_up(x,d,64),c0=__shfl_up(y,d,64);
                if(t>=d){all+=a0;x+=b0;y+=c0;}
            }
            int n0=__shfl(x,63,64),n1=__shfl(y,63,64);
            if(t<E){
                a.offsets[t]=(all-tiles)*64;
                int end=bucket==0?x:bucket==1?n0+y:n0+n1+all-x-y;
                reinterpret_cast<int*>(a.act)[t]=(end-tiles)*64;
            }
            if(t==63){
                a.offsets[E]=all*64;
                if(all*64>a.max_rows)atomicExch(a.error,3);
            }
        }
        return;
    }
    if(p==5){
        const int tiles=a.offsets[E]/64;
        if(can_flow(tiles)){
            if(t==0)state->next[FBase+task]=0;
            if(t<16 && task*16+t<tiles)state->done[FBase+task*16+t]=0;
        }
        for(int row=task*1024+t;row<min(a.offsets[E],(task+1)*1024);row+=256)a.experts[row]=a.routes[row]=-1;
        return;
    }
    if(p==6){
        int begin,end;route_interval(a,task,begin,end);
        for(int index=begin+t;index<end;index+=256){
            int ticket=a.inverse[index];if(ticket<0)continue;
            const int e=ticket&63,q=ticket>>6;
            const unsigned valid=a.counts[e]&~63u;
            unsigned slot=q;
            if(unsigned(q)<valid){
                constexpr unsigned groups=8;
                const unsigned stride=valid/groups;
                const unsigned group=unsigned(q)/stride;
                const unsigned pos=unsigned(q)-group*stride;
                slot=(pos*groups)+group;
            }
            const int row=reinterpret_cast<const int*>(a.act)[e]+slot;
            const int origin=index/(a.capacity*K);
            const int entry=index-origin*(a.capacity*K);
            const int key=entry;
            a.routes[row]=(key<<3)|origin;a.experts[row]=e;a.inverse[index]=row;
        }return;
    }
    PipelineTasks q=pipeline_tasks(a);
    const bool continuous=(p==7 && can_flow(q.tiles));
    if(p==7 && !continuous){
        for(int row=task*16+t/64;row<min(q.first*64,(task+1)*16);row+=4)gather_expert_wave(a,row);
        return;
    }
    if(p<q.base){
        SlabTasks s=continuous?SlabTasks{0,0,q.tiles,q.tiles*GatePanels,q.tiles*DownPanels,0,q.tiles*64}:slab_tasks(a,q,(p-8)/2);
        if(!continuous && (p-8)%2){
            int begin=s.next*64+task*16,end=min(min(s.next+s.width,q.tiles)*64,begin+16);
            ready_destinations(a,begin,end);wave_swiglu<true>((BF16x4*)a.gate,(I8x4*)a.act,a.act_scale,nullptr,begin,end,4,10.f);
        }else{
            int math_task=-1,gather_task=-1;
            if(continuous){
                int g=-1,d=-1;
                flow_order(task,q.tiles,g,d,gather_task);
                if(g>=0)math_task=g;
                else if(d>=0)math_task=s.ng+d;
            }else{
            // Preserve early next-slab transfer alongside current compute:
            // one logical gather per seven math tasks, then drain remainder.
            const int math=s.ng+s.nd,gathers=(s.gather_end-s.gather_first+15)/16;
            const int interleave=min(math/7,gathers),mixed=interleave*8;

            if(task<mixed){if(task%8==0)gather_task=task/8;else math_task=task-task/8-1;}
            else{int at=task-mixed,left=math-interleave*7;if(at<left)math_task=interleave*7+at;else gather_task=interleave+at-left;}
            if(math_task>=0){
                constexpr int gspan=16*GatePanels,dspan=16*DownPanels;
                const int pairs=min(s.ng/gspan,s.nd/dspan);
                int local=math_task%(gspan+dspan);
                const int batch=math_task/(gspan+dspan);
                if(batch<pairs){
                    math_task=local<gspan ? batch*gspan+local : s.ng+batch*dspan+(local-gspan);
                }else{
                    const int left=math_task-pairs*(gspan+dspan);
                    const int rem=s.ng-pairs*gspan;
                    math_task=left<rem ? pairs*gspan+left : s.ng+pairs*dspan+(left-rem);
                }
                }
            }
            if(math_task>=0){
                if(math_task<s.ng){
                    const int local=math_task/GatePanels;
                    const int row=s.next+local;
                    if(continuous)await_local(state->next+FBase+(row>>4),65);
                    gate_tile(a,row,math_task%GatePanels,a.offsets[E]);
                    if(continuous || enough_background(a,s)){
                        __shared__ int final_panel;
                        // All producing waves release before the leader publishes.
                        __threadfence();__syncthreads();
                        if(threadIdx.x==0){
                            int* complete=state->done+(continuous?FBase:MaxTaskPhases-82)+local;
                            const int prior=__hip_atomic_fetch_add(complete,1,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
                            final_panel=(prior+1==GatePanels);
                            if(final_panel && !continuous)phase_store(complete,0);
                        }
                        __syncthreads();
                        if(final_panel){
                            asm volatile("buffer_wbinvl1_vol" ::: "memory");
                            ready_destinations(a,row*64,row*64+64);wave_swiglu<true>((BF16x4*)a.gate,(I8x4*)a.act,a.act_scale,nullptr,row*64,row*64+64,4,10.f);
                            if(continuous){
                                __threadfence();__syncthreads();
                                if(t==0)phase_store(state->done+FBase+local,GatePanels+1);
                            }
                        }
                    }
                }
                else{int m,n;panel_coordinates<DownPanels,16>(math_task-s.ng,s.nd,m,n);
                    // Shift full 16-M groups across issue cohorts while keeping
                    // the same packet of columns and row coordinates per CTA.
                    const int full=s.nd/(DownPanels*16);
                    if(continuous){
                        const int first=((m>>4)/FRotate)*FRotate;
                        if(first+FRotate<=full){
                            int group=first+(((m>>4)-first+(n>>1))%FRotate);
                            m=group*16+(m&15);
                        }
                        await_local(state->done+FBase+m,GatePanels+1);
                    }else if(full>1 && (m>>4)<full){
                        const int src_group=m>>4;
                        int g=src_group+(n>>1);
                        if(g>=full)g-=full;
                        if(g>=full)g-=full;
                        m=(g<<4)+(m&15);
                    }
                    down_tile(a,s.prev+m,n,a.offsets[E]);}
            }else{
                int begin=s.gather_first+gather_task*16;
                for(int row=begin+t/64;row<min(s.gather_end,begin+16);row+=4)gather_expert_wave(a,row);
                if(continuous){
                    __threadfence();__syncthreads();
                    if(t==0){
                        const int group=gather_task/64;
                        int* word=state->next+FBase+group;
                        int need=min(64,4*q.tiles-64*group);
                        const int prior=__hip_atomic_fetch_add(word,1,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
                        if(prior+1==need){
                            // Earlier groups may populate duplicate rows in this group.
                            if(group)while(phase_load(word-1)<65)__builtin_amdgcn_s_sleep(1);
                            phase_store(word,65);
                        }
                    }
                }
            }
        }return;
    }
    switch(p-q.base){
      case 0:return_ready_task(a);break;
      case 1:if(can_steal_shared(a,raw)){
          task+=min(phase_load(state->next+MaxTaskPhases-1),shared_gate_work(a));
          if(task>=shared_gate_work(a))break;
      }
      shared_projection<H,2*I,4,8,true>(a.shared_pack,(const float*)(a.peers[a.rank]+a.so),a.sw1,a.swscale1,a.sg,a.tokens,a.audit_shared_raw,task);break;
      case 2:shared_activation(a,task);break;
      case 3:shared_projection_consumer05<I,H,4,8,true>(a,a.sq,a.ss,a.sw2,a.swscale2,a.sd,a.tokens,nullptr,task);break;
      case 4:wait_return_task(a);break;
      case 5:for(int v=task*1024+t;v<min(a.tokens*(H/8),(task+1)*1024);v+=256)combine(a,v);break;
    }
}
template<bool Prepared>
__global__ __launch_bounds__(256,1)
void routed_moe_tasks_sharedconsumer05(const Args launch_descriptor,RawInput30 raw,TaskState* state,const BalanceMeta meta){
    // gfx936 HIP ABI: first explicit by-value argument starts at offset0.
    // Launch owns this immutable snapshot through completion. An explicit
    // kernarg view avoids this compiler's implicit per-thread object copy.
    static_assert(sizeof(Args)==344 && alignof(Args)==8 && sizeof(RawInput30)==48);
    const Args& a=*(const Args*)(__builtin_amdgcn_kernarg_segment_ptr());
    // All owned paths, including hash/tiny raw0 fallback, share sticky failure.
    if(__hip_atomic_load(task_direct_control(state),__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT)){
        if(threadIdx.x==0)atomicExch(a.error,38);return;
    }
    if(raw.reserved==3 || raw.reserved==4){
        const int permit=__hip_atomic_load(task_direct_control(state)+1,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
        if(permit!=a.epoch){
            if(threadIdx.x==0){__hip_atomic_store(task_direct_control(state),38,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);atomicExch(a.error,38);}
            return;
        }
    }
    if constexpr(Prepared){
        // Host selected this entry only after validating a prepared activation and route handoff.
        raw.reserved=4;
    }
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
            if(error){
                __hip_atomic_store(task_direct_control(state),38,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
                phase_store(&state->phase,-1);
            }
            count=(phase<0 || error)?-1:phase_tasks(a,raw,phase);
            task=count>0?atomicAdd(state->next+phase,1):-1;
        }
        __syncthreads();
        if(count<0)return;
        if(!count){if(threadIdx.x==0)next_moe_phase(&state->phase,phase);__syncthreads();continue;}
        while(task<count){
            // During an issued task, the phase remains fixed until this CTA
            // releases all writes and contributes its completions. Its local
            // count is immutable. Re-entering any other phase always acquires.
            const int width=1;
            const int final_task=min(task+width,count);
            execute_task(a,raw,meta,phase,task,state);
            __syncthreads();
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");__syncthreads();
            if(threadIdx.x==0){
                const int committed=1;
                int prior=__hip_atomic_fetch_add(state->done+phase,committed,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
                if(__hip_atomic_load(a.error,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT)){
                    __hip_atomic_store(task_direct_control(state),38,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
                    phase_store(&state->phase,-1);
                    task=count;
                }else if(prior+committed==count){
                    next_moe_phase(&state->phase,phase);
                    task=count;
                }else task=atomicAdd(state->next+phase,1);
            }
            __syncthreads();
        }
        if(threadIdx.x==0)while(phase_peek(&state->phase)==phase)__builtin_amdgcn_s_sleep(1);
        __syncthreads();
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
__device__ __forceinline__ void down_inline_fanout(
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
  uint64_t combine_offset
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
    auto* scratch = reinterpret_cast<uint4*>(smem);
    // Each wave consumes 16 rows across this tile. Acquire their immutable
    // return tickets in one wave transaction before converting the accumulators.
    constexpr int rows_per_wave = BLOCK_SIZE_M / WARP_NUM;
    const int descriptor_row = block_m_base + lane_id * WARP_NUM + warp_id;
    // Each routed input carries its destination peer in the low bits.
    // Same bounded signed index space as routes; -1 remains the padding value.
    int return_ticket = -1;
    if (lane_id < rows_per_wave && descriptor_row < size_m &&
        (full_contiguous_block || m_indices[descriptor_row] == expert_id)) {
      const int key=routes[descriptor_row];
      if(key>=0){
          const int local=key>>3;
          const int row=(local%6)*token_capacity+local/6;
          return_ticket=(row<<3)|(key&7);
      }
    }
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
        const int owner_lane = tile_m * (16 / WARP_NUM) + wave_row / WARP_NUM;
        const int valid_task = __shfl(return_ticket, owner_lane, 64);
        if (valid_task < 0) continue;
        const int peer = valid_task & 7;
        const int remote_row = valid_task >> 3;
        auto* destination = reinterpret_cast<uint4*>(peers[peer] + combine_offset) +
            static_cast<int64_t>(remote_row) * (size_n / 8) + bidy * (tile_columns / 8);
        if (lane_id < tile_columns / 8) destination[lane_id] = scratch[wave_row * (tile_columns / 8) + lane_id];
      }
      __syncthreads();
    }
  }
}
__device__ void down_fit_tile(const Args&a,int m,int n,int rows) {
    down_inline_fanout<TILE_ARGS>(m,n,a.act,a.w2,nullptr,a.act_scale,a.s2,a.experts,
        rows,H,I,1,H,1,1,a.r2,a.rs2,nullptr,E,a.peers,a.routes,a.capacity,a.co);
}

__device__ __forceinline__ int head_shared_prefix_admitted(const Args& a){
    return min(shared_gate_work(a),int(gridDim.x)-1);
}
__device__ int phase_tasks_admitted(const Args& a,RawInput30 raw,int p){
    if(p==0)return raw.reserved==4?0:raw.enabled?(a.tokens+63)/64:0;
    if(p==1)return (a.tokens+255)/256;
    if(p==2 && can_steal_shared(a,raw))return 1+head_shared_prefix_admitted(a);
    if(p==2)return (raw.reserved==4||raw.reserved==5)?1:1+(((a.tokens+15)/16)*16*(H/8)+4095)/4096;
    if(p==PlanPhase)return 1;
    if(p==3 || p==6 || p==ApplyPhase)return route_tiles(a);
    if(p==4)return 1;
    if(p==5)return (a.offsets[E]+1023)/1024;
    PipelineTasks q=pipeline_tasks(a);
    if(p==7)return (q.first*64+15)/16;
    if(p<q.base){
        SlabTasks s=slab_tasks(a,q,(p-8)/2);
        if((p-8)%2==0)return s.ng+s.nd+(s.gather_end-s.gather_first+15)/16;
        if(enough_background(a,s))return 0;
        return s.ng?(min(s.next+s.width,q.tiles)*64-s.next*64+15)/16:0;
    }
    int tail=p-q.base;
    if(tail==0)return 1;
    if(tail==4)return a.tokens==0?1:0;
    if(tail==5)return 0;
    if(tail==1)return can_steal_shared(a,raw) ?
        shared_gate_work(a)-head_shared_prefix_admitted(a)+1 : shared_gate_work(a);
    if(tail==2)return (a.tokens+15)/16;
    if(tail==3)return ((a.tokens+63)/64)*(H/128)/4;
    return -1;
}
__device__ void execute_task_admitted(const Args& a,RawInput30 raw,const BalanceMeta& meta,int p,int task,TaskState* state,int* completion){
    int t=threadIdx.x;
    if(p==0 && raw.reserved==5){
        const auto &r=raw;
        auto *ids=reinterpret_cast<int64_t*>(a.peers[a.rank]+a.io);
        auto *weights=reinterpret_cast<float*>(a.peers[a.rank]+a.wo);
        for(int j=t;j<64*K;j+=blockDim.x){
            const int row=task*64+j/K,lane=j%K;
            if(row>=a.tokens)break;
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
        return;
    }
    if(p==0){if(raw.reserved!=4)produce_raw30(a,raw,task);return;}
    if(p==1){
        int token=task*256+t;if(token<a.tokens){
            auto* ids=reinterpret_cast<const int64_t*>(a.peers[a.rank]+a.io)+token*K;
            U64 mask=0;for(int s=0;s<K;++s)if(ids[s]>=0 && ids[s]<E*8)mask|=U64(1)<<(a.group[ids[s]]*8+s);
            reinterpret_cast<U64*>(a.offsets+50)[token]=mask;
        }return;
    }
    if(p==2 && can_steal_shared(a,raw)){
        if(task==0){input_ready_task(a);return;}
        // Prepared local input is immutable. Each prefix ticket is owned by an
        // admitted CTA. Histograms can run after ticket identities are sealed
        // and peer input epochs have been acquired, without waiting for GEMM.
        if(t==0){
            const int original=completion[1];
            completion[0]=MaxTaskPhases-1;
            completion[1]=shared_gate_work(a)+1;
            const int prior=__hip_atomic_fetch_add(state->done+p,1,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
            if(prior+1==original)next_moe_phase(&state->phase,p);
        }
        shared_projection<H,2*I,4,8,true>(a.shared_pack,(const float*)(a.peers[a.rank]+a.so),a.sw1,a.swscale1,a.sg,a.tokens,a.audit_shared_raw,task-1);
        return;
    }
    if(p==2){if(task==0)input_ready_task(a);else if(raw.reserved!=4 && raw.reserved!=5)shared_pack_task(a,task-1);return;}
    if(p==3){traffic_histogram(a,task);return;}
    if(p==PlanPhase){plan_owners(a,meta);return;}
    if(p==ApplyPhase){remap_histogram(a,task);return;}
    if(p==4){
        // All waves in this CTA retire before ticket scatter. The previous
        // planner no longer needs its per-origin histogram in this arena.
        // This table expires before any routed activation can be written.
        if(t<64){
            int tiles=t<E?(a.counts[t]+63)/64:0;
            unsigned long long dense=__ballot(tiles>=16);
            const int large_before=__popcll(dense&((1ull<<t)-1));
            const int bucket=int(tiles<16);
            const int first=bucket==0?tiles:0,second=bucket==1?tiles:0;
            int all=tiles,x=first,y=second;
            #pragma unroll
            for(int d=1;d<64;d*=2){
                int a0=__shfl_up(all,d,64),b0=__shfl_up(x,d,64),c0=__shfl_up(y,d,64);
                if(t>=d){all+=a0;x+=b0;y+=c0;}
            }
            int n0=__shfl(x,63,64),n1=__shfl(y,63,64);
            if(t<E){
                a.offsets[t]=(all-tiles)*64;
                int end=bucket==0?x:bucket==1?n0+y:n0+n1+all-x-y;
                reinterpret_cast<int*>(a.act)[t]=(end-tiles)*64;
            }
            if(t==63){
                a.offsets[E]=all*64;
                if(all*64>a.max_rows)atomicExch(a.error,3);
            }
        }
        return;
    }
    if(p==5){
        for(int row=task*1024+t;row<min(a.offsets[E],(task+1)*1024);row+=256)a.experts[row]=a.routes[row]=-1;
        return;
    }
    if(p==6){
        int begin,end;route_interval(a,task,begin,end);
        for(int index=begin+t;index<end;index+=256){
            int ticket=a.inverse[index];if(ticket<0)continue;
            int e=ticket&63,row=reinterpret_cast<const int*>(a.act)[e]+(ticket>>6);
            const int origin=index/(a.capacity*K);
            const int entry=index-origin*(a.capacity*K);
            const int key=entry;
            a.routes[row]=(key<<3)|origin;a.experts[row]=e;a.inverse[index]=row;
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
            const int math=s.ng+s.nd,gathers=(s.gather_end-s.gather_first+15)/16;
            // Cohort spans the transpose quantum already used by the Down panel iterator.
            constexpr int mathPer=16*(GatePanels+DownPanels),readsPer=16*(64/16);
            const int groups=min(min(s.ng/(16*GatePanels),s.nd/(16*DownPanels)),gathers/readsPer);
            int math_task=-1,gather_task=-1;
            if(task<groups*(mathPer+readsPer)){
                const int cohort=task/(mathPer+readsPer);
                const int intra=task-cohort*(mathPer+readsPer);
                const int mi=cohort*mathPer,gi=cohort*readsPer;
                const int prior=intra*readsPer/(mathPer+readsPer);
                    if((intra+1)*readsPer/(mathPer+readsPer)!=prior)gather_task=gi+prior;
                    else math_task=mi+intra-prior;
            }else{
                const int shift=task-groups*(mathPer+readsPer);
                const int rest=math-groups*mathPer,fetches=gathers-groups*readsPer;
                const int woven=min(rest/7,fetches);
                if(shift<woven*8){
                    if(shift%8==0)gather_task=groups*readsPer+shift/8;
                    else math_task=groups*mathPer+(shift-shift/8-1);
                }else{
                    if(shift<rest+woven)math_task=groups*mathPer+(shift-woven);
                    else gather_task=groups*readsPer+shift-rest;
                }
            }
            if(math_task>=0){
                constexpr int gspan=16*GatePanels,dspan=16*DownPanels;
                const int pairs=min(s.ng/gspan,s.nd/dspan);
                int local=math_task%(gspan+dspan);
                const int batch=math_task/(gspan+dspan);
                if(batch<pairs){
                    math_task=local<gspan ? batch*gspan+local : s.ng+batch*dspan+(local-gspan);
                }else{
                    const int left=math_task-pairs*(gspan+dspan);
                    const int rem=s.ng-pairs*gspan;
                    math_task=left<rem ? pairs*gspan+left : s.ng+pairs*dspan+(left-rem);
                }
                if(math_task<s.ng){
                    const int local=math_task/GatePanels;
                    const int row=s.next+local;
                    gate_tile(a,row,math_task%GatePanels,a.offsets[E]);
                    if(enough_background(a,s)){
                        __shared__ int final_panel;
                        // All producing waves release before the leader publishes.
                        __threadfence();__syncthreads();
                        if(threadIdx.x==0){
                            int* complete=state->done+(MaxTaskPhases-82)+local;
                            const int prior=__hip_atomic_fetch_add(complete,1,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
                            final_panel=(prior+1==GatePanels);
                            if(final_panel)phase_store(complete,0);
                        }
                        __syncthreads();
                        if(final_panel){
                            asm volatile("buffer_wbinvl1_vol" ::: "memory");
                            wave_swiglu<true>((BF16x4*)a.gate,(I8x4*)a.act,a.act_scale,nullptr,row*64,row*64+64,4,10.f);
                        }
                    }
                }
                else{int m,n;panel_coordinates<DownPanels,16>(math_task-s.ng,s.nd,m,n);
                    // Shift full 16-M groups across issue cohorts while keeping
                    // the same packet of columns and row coordinates per CTA.
                    const int full=s.nd/(DownPanels*16);
                    if(full>1 && (m>>4)<full){
                        const int src_group=m>>4;
                        int g=src_group+(n>>1);
                        if(g>=full)g-=full;
                        if(g>=full)g-=full;
                        m=(g<<4)+(m&15);
                    }
                    down_fit_tile(a,s.prev+m,n,a.offsets[E]);}
            }else{
                int begin=s.gather_first+gather_task*16;
                for(int row=begin+t/64;row<min(s.gather_end,begin+16);row+=4)gather_expert_wave(a,row);
            }
        }return;
    }
    switch(p-q.base){
      case 0:return_ready_task(a);break;
      case 1:if(can_steal_shared(a,raw)){
          // This phase contributes the remaining jobs plus one sentinel
          // to an isolated join counter. Activation cannot run earlier.
          if(t==0){
              completion[0]=MaxTaskPhases-1;
              completion[1]=shared_gate_work(a)+1;
          }
          if(task==0)break;
          task=task-1+head_shared_prefix_admitted(a);
      }
      shared_projection<H,2*I,4,8,true>(a.shared_pack,(const float*)(a.peers[a.rank]+a.so),a.sw1,a.swscale1,a.sg,a.tokens,a.audit_shared_raw,task);break;
      case 2:shared_activation(a,task);break;
      case 3:shared_projection_consumer05<I,H,4,8,true>(a,a.sq,a.ss,a.sw2,a.swscale2,a.sd,a.tokens,nullptr,task);break;
      case 4:wait_return_task(a);break;
      case 5:for(int v=task*1024+t;v<min(a.tokens*(H/8),(task+1)*1024);v+=256)combine(a,v);break;
    }
}
template<bool Prepared>
__global__ __launch_bounds__(256,1)
void routed_moe_tasks_sharedconsumer05_admitted(const Args launch_descriptor,RawInput30 raw,TaskState* state,const BalanceMeta meta){
    // gfx936 HIP ABI: first explicit by-value argument starts at offset0.
    // Launch owns this immutable snapshot through completion. An explicit
    // kernarg view avoids this compiler's implicit per-thread object copy.
    static_assert(sizeof(Args)==344 && alignof(Args)==8 && sizeof(RawInput30)==48);
    const Args& a=*(const Args*)(__builtin_amdgcn_kernarg_segment_ptr());
    // All owned paths, including hash/tiny raw0 fallback, share sticky failure.
    if(__hip_atomic_load(task_direct_control(state),__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT)){
        if(threadIdx.x==0)atomicExch(a.error,38);return;
    }
    if(raw.reserved==3 || raw.reserved==4){
        const int permit=__hip_atomic_load(task_direct_control(state)+1,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
        if(permit!=a.epoch){
            if(threadIdx.x==0){__hip_atomic_store(task_direct_control(state),38,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);atomicExch(a.error,38);}
            return;
        }
    }
    if constexpr(Prepared){
        // Host selected this entry only after validating a prepared activation and route handoff.
        raw.reserved=4;
    }
    task_begin(state,a.epoch,&a,raw.enabled);
    __shared__ int phase,task,count,completion[2];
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
            if(error){
                __hip_atomic_store(task_direct_control(state),38,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
                phase_store(&state->phase,-1);
            }
            count=(phase<0 || error)?-1:phase_tasks_admitted(a,raw,phase);
            task=count>0?atomicAdd(state->next+phase,1):-1;
        }
        __syncthreads();
        if(count<0)return;
        if(!count){if(threadIdx.x==0)next_moe_phase(&state->phase,phase);__syncthreads();continue;}
        while(task<count){
            // During an issued task, the phase remains fixed until this CTA
            // releases all writes and contributes its completions. Its local
            // count is immutable. Re-entering any other phase always acquires.
            const int width=1;
            const int final_task=min(task+width,count);
            if(threadIdx.x==0){completion[0]=phase;completion[1]=count;}
            execute_task_admitted(a,raw,meta,phase,task,state,completion);
            __syncthreads();
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");__syncthreads();
            if(threadIdx.x==0){
                const int committed=1;
                const int publish=completion[0],needed=completion[1];
                int prior=__hip_atomic_fetch_add(state->done+publish,committed,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
                if(__hip_atomic_load(a.error,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT)){
                    __hip_atomic_store(task_direct_control(state),38,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
                    phase_store(&state->phase,-1);
                    task=count;
                }else if(prior+committed==needed){
                    // A phase-2 worker can be the last writer only AFTER the
                    // unstealable final ticket has arrived in shared Gate.
                    // A terminal negative epoch is never advanced.
                    const int joined=(publish!=phase && phase==2)?phase_load(&state->phase):phase;
                    if(joined>=0)next_moe_phase(&state->phase,joined);
                    task=count;
                }else task=atomicAdd(state->next+phase,1);
            }
            __syncthreads();
        }
        if(threadIdx.x==0)while(phase_peek(&state->phase)==phase)__builtin_amdgcn_s_sleep(1);
        __syncthreads();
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
template<bool Prepared>
static int prepare_entry(int pipeline,Limits* out){
    if(!out || pipeline<0 || pipeline>5)return hipErrorInvalidValue;
    int active,device;hipDeviceProp_t props{};hipFuncAttributes attrs{};
    auto rc=hipGetDevice(&device);if(rc)return rc;
    if((rc=hipGetDeviceProperties(&props,device)))return rc;
    if((rc=hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,routed_moe_tasks_sharedconsumer05<Prepared>,256,SharedBytes)))return rc;
    if((rc=hipFuncGetAttributes(&attrs,(const void*)routed_moe_tasks_sharedconsumer05<Prepared>)))return rc;
    *out={active*props.multiProcessorCount,attrs.numRegs,(int)attrs.localSizeBytes};return hipSuccess;
}
template<bool Prepared>
static int prepare_admitted(int pipeline,Limits* out){
    if(!out || pipeline<0 || pipeline>5)return hipErrorInvalidValue;
    int active,device;hipDeviceProp_t props{};hipFuncAttributes attrs{};
    auto rc=hipGetDevice(&device);if(rc)return rc;
    if((rc=hipGetDeviceProperties(&props,device)))return rc;
    if((rc=hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,routed_moe_tasks_sharedconsumer05_admitted<Prepared>,256,SharedBytes)))return rc;
    if((rc=hipFuncGetAttributes(&attrs,(const void*)routed_moe_tasks_sharedconsumer05_admitted<Prepared>)))return rc;
    *out={active*props.multiProcessorCount,attrs.numRegs,(int)attrs.localSizeBytes};return hipSuccess;
}
extern "C" int prepare_moe(int pipeline,Limits* out){return prepare_entry<false>(pipeline,out);}
static thread_local Limits owner_limits[3]{};
static thread_local bool owner_limits_valid[3]{};
static thread_local TaskState* owner_state=nullptr;
static thread_local int owner_device=-1;
static thread_local hipCtx_t owner_context=nullptr;
static thread_local int last_epoch=0;
static thread_local hipStream_t owner_stream=nullptr;
static thread_local bool stream_bound=false;
static thread_local unsigned long long ordinary_submissions=0;
static thread_local int* owner_direct_control=nullptr;
extern "C" int task_state_words(){return TaskStateAllocationWords;}
extern "C" int task_state_control_offset_words(){return TaskStateHeaderWords;}
extern "C" int task_state_control_words(){return DirectControlWords;}
extern "C" int initialize_task_state(void* state){
    if(!state || owner_direct_control)return hipErrorInvalidValue;
    int device;int rc=hipGetDevice(&device);if(rc)return rc;
    if(owner_state && owner_state!=state)return hipErrorInvalidValue;
    hipCtx_t context;if((rc=hipCtxGetCurrent(&context)))return rc;
    owner_limits_valid[0]=false;owner_limits_valid[1]=false;owner_state=static_cast<TaskState*>(state);owner_device=device;owner_context=context;last_epoch=0;stream_bound=false;return hipSuccess;
}
// The bindings use host state private to the same launch thread as owner_state.
// A binding can be consumed once, only in its original epoch and for the same
// arguments. An unregistered caller cannot issue a kernel with missing topology.
static thread_local struct {
    BalanceMeta meta;
    const Args* owner;
    const int* groups;
    const TaskState* state;
    int epoch;
} next_binding={};
extern "C" int bind_next_placement(const Args* a,const int* logical){
    next_binding.epoch=0;
    if(!owner_state || !a || !logical || !a->group || a->epoch<=last_epoch)return hipErrorInvalidValue;
    for(int i=0;i<8;++i){
        int edge=logical[i];
        if(unsigned(edge)>=8*48)return hipErrorInvalidValue;
        next_binding.meta.primary[i]=(edge/48)*E+edge%48;
    }
    next_binding.owner=a;next_binding.groups=a->group;
    next_binding.state=owner_state;next_binding.epoch=a->epoch;
    return hipSuccess;
}


extern "C" int release_task_state(){if(owner_direct_control)return hipErrorInvalidValue;next_binding.epoch=0;owner_state=nullptr;owner_device=-1;owner_context=nullptr;last_epoch=0;stream_bound=false;return hipSuccess;}
static int launch_raw_impl30(Args* a,const RawInput30* input,int pipeline,int desired,hipStream_t stream,int* used,int direct_mode=0){
    if(!a || !used || !owner_state || pipeline<0 || pipeline>5 || desired<=0 || a->epoch<=0)return hipErrorInvalidValue;
    if(a->tokens<0 || a->tokens>a->capacity || !a->inverse || a->max_rows>0x01ffffff || (a->max_rows+5119)/5120*2+32>=MaxTaskPhases)return hipErrorInvalidValue;
    int device;int rc=hipGetDevice(&device);if(rc)return rc;
    hipCtx_t context;if((rc=hipCtxGetCurrent(&context)))return rc;
    if(device!=owner_device || context!=owner_context || a->epoch<=last_epoch || (stream_bound && owner_stream!=stream))return hipErrorInvalidValue;
    RawInput30 raw{};if(input)raw=*input;
    if(raw.reserved!=direct_mode || (direct_mode!=0 && direct_mode!=3 && direct_mode!=4 && direct_mode!=5))return hipErrorInvalidValue;
    if(owner_direct_control && !raw.enabled)return hipErrorInvalidValue;
    if((direct_mode==3||direct_mode==4) && (!owner_direct_control || raw.table!=owner_direct_control || raw.table_bytes!=4))return hipErrorInvalidValue;
    if(raw.enabled && ((raw.id_bytes!=4 && raw.id_bytes!=8) || (raw.table_bytes!=4 && raw.table_bytes!=8) || (a->tokens && (!raw.x || !raw.ids || !raw.weights || !raw.table || (reinterpret_cast<uintptr_t>(raw.x)&15)))))return hipErrorInvalidValue;
    // No dependency on input length. Verify the owner's arithmetic bounds,
    // queue space, immutable slot topology, and per-launch epoch identity.
    if(a->max_rows<64 || !a->act || (reinterpret_cast<uintptr_t>(a->act)&3) || a->capacity<=0 || 48ull*a->capacity>0x1ffffff ||
       (a->max_rows+5119)/5120*2+32>=PlanPhase ||
       next_binding.state!=owner_state || next_binding.owner!=a ||
       next_binding.epoch!=a->epoch || next_binding.groups!=a->group)return hipErrorInvalidValue;
    const BalanceMeta placement=next_binding.meta;
    next_binding.epoch=0;
    const int entry=(direct_mode==4);
    if(!owner_limits_valid[entry]){
        if((rc=(entry?prepare_entry<true>(pipeline,&owner_limits[entry]):prepare_entry<false>(pipeline,&owner_limits[entry]))))return rc;
        owner_limits_valid[entry]=true;
    }
    *used=std::min(desired,owner_limits[entry].blocks);if(*used<=0)return hipErrorInvalidConfiguration;
    owner_stream=stream;stream_bound=true;
    // Shared Gate uses one CTA per 64 rows x four 128-column panels.
    // A single input-handshake task has to be admitted as well.
    // This is a resource test, independent of request and context metadata.
    const long long gate_ctas=((static_cast<long long>(a->tokens)+63)/64)*(2*I/128)/4;
    bool admitted=false;
    if(direct_mode==4 && gate_ctas>0 && gate_ctas+1<=*used){
        if(!owner_limits_valid[2]){
            if((rc=prepare_admitted<true>(pipeline,&owner_limits[2])))return rc;
            owner_limits_valid[2]=true;
        }
        const int slots=std::min(desired,owner_limits[2].blocks);
        if(gate_ctas+1<=slots){admitted=true;*used=slots;}
    }
    if(admitted)hipLaunchKernelGGL(routed_moe_tasks_sharedconsumer05_admitted<true>,dim3(*used),dim3(256),SharedBytes,stream,*a,raw,owner_state,placement);
    else if(direct_mode==4)hipLaunchKernelGGL(routed_moe_tasks_sharedconsumer05<true>,dim3(*used),dim3(256),SharedBytes,stream,*a,raw,owner_state,placement);
    else hipLaunchKernelGGL(routed_moe_tasks_sharedconsumer05<false>,dim3(*used),dim3(256),SharedBytes,stream,*a,raw,owner_state,placement);
    rc=hipGetLastError();if(rc==hipSuccess){++ordinary_submissions;last_epoch=a->epoch;}return rc;
}
extern "C" int uses_cooperative_module(){return 0;}
extern "C" unsigned long long cooperative_module_launch_count(){return 0;}
extern "C" int uses_finite_task_progress(){return 1;}
extern "C" unsigned long long ordinary_task_launch_count(){return ordinary_submissions;}
extern "C" int launch_moe(Args* a,int p,int d,hipStream_t s,int* used){return launch_raw_impl30(a,nullptr,p,d,s,used);}
extern "C" int launch_moe_raw(Args* a,const RawInput30* r,int p,int d,hipStream_t s,int* used){if(!r || !r->enabled)return hipErrorInvalidValue;if(r->reserved==5 && !owner_direct_control)return hipErrorInvalidValue;return launch_raw_impl30(a,r,p,d,s,used,r->reserved==5?5:0);}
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

struct Direct41DeviceEpoch {
    const int *header, *old_error, *offsets;
    int *control; // same 2053-word allocation tail at word2050 [sticky, permit_epoch, finished_tiles]
    int previous, current, max_rows, reserved;
};
struct Direct41HostEpoch {
    Direct41DeviceEpoch d;
    hipCtx_t context;
    hipStream_t stream;
    int device, reserved;
};
static_assert(sizeof(Direct41DeviceEpoch)==48 && sizeof(Direct41HostEpoch)==72);

extern "C" int launch_moe_direct41_epoch(Args* a,const RawInput30* raw,int pipeline,int desired,
 hipStream_t stream,int* used,uint64_t local_base,uint64_t nbytes){
 if(!a||!raw||!local_base||nbytes>UINT64_MAX-local_base||a->rank<0||a->rank>=8||a->capacity<=0||
    a->tokens<0||a->tokens>a->capacity||raw->enabled!=1||(raw->reserved!=3&&raw->reserved!=4)||raw->id_bytes!=8||
    !owner_direct_control||raw->table!=owner_direct_control||raw->table_bytes!=4)return hipErrorInvalidValue;
 const uint64_t slots=uint64_t(a->capacity)*K,ib=slots*8,wb=slots*4;
 if(a->io>nbytes||ib>nbytes-a->io||a->wo>nbytes||wb>nbytes-a->wo||
    ((local_base+a->io)&7)||((local_base+a->wo)&3)||
    (a->io<a->wo+wb&&a->wo<a->io+ib)||
    reinterpret_cast<uintptr_t>(raw->ids)!=local_base+a->io||
    reinterpret_cast<uintptr_t>(raw->weights)!=local_base+a->wo)return hipErrorInvalidValue;
 return launch_raw_impl30(a,raw,pipeline,desired,stream,used,raw->reserved);
}
extern "C" int bind_direct41_epoch(const void* held_state,const int* old_error,const int* offsets,
 int max_rows,int previous,int current,int* control,hipStream_t stream,Direct41HostEpoch* out){
 int device;hipCtx_t ctx;int rc=hipGetDevice(&device);if(rc)return rc;
 if((rc=hipCtxGetCurrent(&ctx)))return rc;
 if(!out||!control||(reinterpret_cast<uintptr_t>(control)&3)||!owner_state||owner_state!=held_state||control!=task_direct_control(owner_state)||
    device!=owner_device||ctx!=owner_context||(stream_bound&&owner_stream!=stream)||
    (owner_direct_control&&owner_direct_control!=control)||previous<0||current<=previous||current<=last_epoch||max_rows<0||
    (previous&&(previous!=last_epoch||!old_error||!offsets)))return hipErrorInvalidValue;
 owner_direct_control=control;
 *out={{reinterpret_cast<const int*>(held_state),old_error,offsets,control,previous,current,max_rows,0},ctx,stream,device,0};
 return hipSuccess;
}
// ONLY after externally verified EP8 admission-closed successful drain.
// This is not a device completion check or an error recovery operation.
extern "C" int unbind_direct41_control(int* control,hipStream_t stream){
 int device;hipCtx_t ctx;int rc=hipGetDevice(&device);if(rc)return rc;
 if((rc=hipCtxGetCurrent(&ctx)))return rc;
 if(!control||!owner_state||control!=owner_direct_control||control!=task_direct_control(owner_state)||device!=owner_device||ctx!=owner_context||
    (stream_bound&&owner_stream!=stream))return hipErrorInvalidValue;
 owner_direct_control=nullptr;return hipSuccess;
}
// Integrated header tiles.hpp 487ce31fed4f72a99b38fb08f5c37deae26c79672c759df3b181c2726f096a0e
// Integrated header shared_expert.hpp 6d0dd5664228db53e9e8e488742256f03ddd6e7253af4d2433a0c8417ed05fa6
// Integrated header w4a8_intrinsics.h aa7d5df74b130becc87e5536778dd6a10e27ca3828d2a08f4565c957f615b481

// Validated header digests: tiles.hpp=adda039e37d4a3fae144b618ac59f7d369b9613e1af39a70b62a3a58659e1eb9 shared_expert.hpp=6d0dd5664228db53e9e8e488742256f03ddd6e7253af4d2433a0c8417ed05fa6 w4a8_intrinsics.h=aa7d5df74b130becc87e5536778dd6a10e27ca3828d2a08f4565c957f615b481
