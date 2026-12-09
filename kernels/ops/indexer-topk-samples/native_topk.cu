
#include "adaptive_topk.h"

extern "C" int m8_launch(const float* scores, const int* lengths,
                         const int* offsets, int* picked, int* statistics,
                         int rows, int width, uintptr_t stream_arg) {
  if (rows < 1 || width < 1) return static_cast<int>(hipErrorInvalidValue);
  auto stream = reinterpret_cast<hipStream_t>(stream_arg);
  at::native::adaptive_topk_kernel<512><<<rows, SCNET_M8_THREADS, 0, stream>>>(
      scores,width,width,lengths,nullptr,nullptr,0,0,nullptr,rows,
      nullptr,picked,statistics,true,0,offsets);
  return static_cast<int>(hipGetLastError());
}
