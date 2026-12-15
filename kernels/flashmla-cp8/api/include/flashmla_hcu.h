#ifndef FLASHMLA_HCU_H
#define FLASHMLA_HCU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Launch BF16 sparse prefill on the given HIP stream (0 for the default stream).
 *
 * All buffers are contiguous device allocations on the stream's device.
 * q/out: [query_rows, 64, 512] BF16. kv: [kv_rows, 1, 512] BF16.
 * indices: [query_rows, 1, topk] int32, with topk 128 (SWA) or 640 (CSA).
 * sink: optional [64] float32. lengths: optional [query_rows] int32 in [0, topk].
 * maximum/lse: [query_rows, 64] float32, both before the optional sink.
 *
 * The return value is a hipError_t represented as an int. Execution is async.
 * The caller owns every buffer and must keep it alive through completion.
 */
int flashmla_hcu_sparse_prefill(
    void *q, void *kv, int32_t *indices, float *sink, int32_t *lengths,
    void *out, float *maximum, float *lse, int query_rows, int kv_rows,
    int topk, float scale, uintptr_t stream);

#ifdef __cplusplus
}
#endif

#endif
