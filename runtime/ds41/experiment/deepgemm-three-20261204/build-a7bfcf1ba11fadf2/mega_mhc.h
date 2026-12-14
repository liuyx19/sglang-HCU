#pragma once

#include <cstdint>

namespace deepgemm::mega_mhc {

// 一次 mega_mhc 调用的 host 侧描述。
// 这里只放裸指针和标量，目的是让本头文件也能被"持有 pybind 模块的非 HIP 编译单元"使用；
// 各架构的源文件再把它翻译成自己的 device 参数结构体。
struct MegaMhcLaunchArgs {
  const void* x;
  const void* residual;
  const void* prev_mix;        // 空指针 => normal 模式
  const void* post_mix;
  const void* comb_mix;
  const void* fn;
  const void* mix_scales;
  const void* mix_bases;
  const void* rmsnorm_weight;
  void* new_residual;
  void* u_io;                  // [T,H] bf16：y_bf16，或替代它的暂存区
  void* new_prev_mix;          // 空指针 => normal 模式
  void* new_post_mix;
  void* new_comb_mix;
  void* y_fp8;                 // 可为空
  void* y_gemm_sf;             // 可为空
  void* y_routed_sf;           // 可为空
  void* y_shared_sf;           // 可为空
  void* partial;               // [T, num_slots, 32] fp32
  void* arrive;                // [num_m_blocks] int32，已清零；split 模式下为空
  void* fn_packed;             // [2][24][4H] bf16，每个 k 组内 hi4/lo4 交错
  int pack_fn;                 // 1 = 启动 pack kernel；0 = fn_packed 已就绪
  int64_t fn_half;             // 每一半的元素个数
  bool fused;                  // true：单次 launch，用 last-arrival 做 epilogue
  int num_tokens;
  int hidden;
  int num_splits;
  int num_slots;
  int gemm_sf_stride1;
  int shared_sf_block_m;
  int shared_sf_stride1;
  int num_sinkhorn_iters;
  float hc_norm_eps;
  float hc_pre_eps;
  float hc_post_scale;
  float sinkhorn_eps;
  float rmsnorm_eps;
  float rmsnorm_scale;
  bool is_shifted;
  int flags;                   // bit0：请求输出 E4M3FN + SF
  void* stream;
};


}
