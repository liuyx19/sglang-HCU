#include "mega_mhc.cuh"
using namespace deepgemm::mega_mhc;
extern "C" __attribute__((visibility("default")))
int dg_mhc_handoff(void** p,int rows,int hidden,int splits,int iters,float rms,float hc,float norm,void* stream,const Direct41HostEpoch* stamp){
    hipCtx_t ctx; int dev;
    if(!p || !stamp || hipCtxGetCurrent(&ctx) || hipGetDevice(&dev) ||
       ctx!=stamp->context || dev!=stamp->device || stream!=stamp->stream ||
       !stamp->d.header || !stamp->d.old_error || !stamp->d.offsets || !stamp->d.control ||
       stamp->d.previous<=0 || stamp->d.current!=stamp->d.previous+1 ||
       !p[16] || !p[17] || !p[18])return -3;
    if(hidden!=5120 || rows<=0 || splits<=0 || hidden%(32*splits)) return -1;
    if(DG_SHIFTED4 && (splits!=4 || iters!=20)) return -1;
    MegaMhcLaunchArgs a{};
    a.x=p[0]; a.residual=p[1]; a.prev_mix=p[2]; a.post_mix=p[3]; a.comb_mix=p[4];
    a.fn=p[5]; a.mix_scales=p[6]; a.mix_bases=p[7]; a.rmsnorm_weight=p[8];
    a.fn_packed=p[9]; a.new_residual=p[10]; a.u_io=p[11]; a.new_prev_mix=p[12];
    a.new_post_mix=p[13]; a.new_comb_mix=p[14]; a.partial=p[15]; a.fn_half=24*4*hidden;
    a.num_tokens=rows; a.hidden=hidden; a.num_slots=splits; a.num_splits=splits;
    a.num_sinkhorn_iters=iters; a.hc_norm_eps=rms; a.hc_pre_eps=hc; a.hc_post_scale=2.0f;
    a.sinkhorn_eps=hc; a.rmsnorm_eps=norm; a.rmsnorm_scale=1.0f; a.is_shifted=true;
    a.stream=stream;
    try {mega_mhc_launch_common(a,{(signed char*)p[16],(float*)p[17],(signed char*)p[18],stamp->d});} catch(...) {return -2;}
    return hipGetLastError();
}
