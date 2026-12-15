#include <cmath>
#include <hip/hip_runtime.h>

#include "flashmla_hcu.h"
#include "gfx93/prefill/sparse/phase1.cuh"

#ifdef CP8_SAVE_ORDER
extern "C" int cp8_csa_pack(int32_t* order, const int64_t* positions, const float* frequencies, float* scales,
#elif defined(CP8_PACK_OUT)
extern "C" int cp8_flash_pack(const int64_t* positions, const float* frequencies, float* scales,
#else
extern "C" int flashmla_hcu_sparse_prefill(
#endif
    void *q, void *kv, int32_t *indices, float *sink, int32_t *lengths,
    void *out, float *maximum, float *lse, int query_rows, int kv_rows,
    int topk, float scale, uintptr_t stream) {
    if (!q || !kv || !indices || !out || !maximum || !lse ||
        query_rows <= 0 || kv_rows <= 0 || (topk != 128 && topk != 640) ||
        !std::isfinite(scale) || scale <= 0.0f) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    SparseAttnFwdParams args{};
#ifdef CP8_SAVE_ORDER
    args.saved_indices = order;
#endif
#ifdef CP8_PACK_OUT
    if (!positions || !frequencies || !scales) return int(hipErrorInvalidValue);
    args.positions = positions;
    args.frequencies = frequencies;
    args.woa_scales = scales;
#endif
    args.s_q = query_rows;
    args.s_kv = kv_rows;
    args.h_q = 64;
    args.h_kv = 1;
    args.d_qk = 512;
    args.d_v = 512;
    args.topk = topk;
    args.sm_scale = scale;
    args.sm_scale_div_log2 = scale * 1.4426950408889634f;
    args.q = static_cast<hytlass::bfloat16_t *>(q);
    args.kv = static_cast<hytlass::bfloat16_t *>(kv);
    args.indices = indices;
    args.attn_sink = sink;
    args.topk_length = lengths;
    args.stride_q_s_q = 64 * 512;
    args.stride_q_h_q = 512;
    args.stride_kv_s_kv = 512;
    args.stride_kv_h_kv = 512;
    args.stride_indices_s_q = topk;
    args.stride_indices_h_kv = topk;
    args.out = static_cast<hytlass::bfloat16_t *>(out);
    args.max_logits = maximum;
    args.lse = lse;
    args.num_sm = 80;
    args.stream = reinterpret_cast<hipStream_t>(stream);
    if (lengths) {
        gfx93::fwd::run_fwd_phase1_kernel<512, true>(args);
    } else {
        gfx93::fwd::run_fwd_phase1_kernel<512, false>(args);
    }
    return static_cast<int>(hipGetLastError());
}

#ifndef CP8_PACK_OUT
// Compatibility entry used by the S4b attention replay loader.
extern "C" int scnet_sparse_prefill(
    void *q, void *kv, int32_t *indices, float *sink, int32_t *lengths,
    void *out, float *maximum, float *lse, int query_rows, int kv_rows,
    int topk, float scale, uintptr_t stream) {
    return flashmla_hcu_sparse_prefill(q, kv, indices, sink, lengths, out,
                                      maximum, lse, query_rows, kv_rows,
                                      topk, scale, stream);
}
#endif
