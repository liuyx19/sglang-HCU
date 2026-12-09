"""Keep native W4A8 arithmetic, resolve aligned source-row tiles at A loads."""
from pathlib import Path

def source(original):
    boundary='template<int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, '
    assert original.count(boundary)==1
    code=original.split(boundary,1)[0]
    for header in ('#include <torch/all.h>\n','#include <ATen/hip/HIPContext.h>\n','#include <c10/cuda/CUDAGuard.h>\n'):
        code=code.replace(header,'',1)
    old='    const int bidx\n\n    ) {'
    assert code.count(old)==1
    code=code.replace(old,'    const int bidx, const int32_t* routes, int token_capacity\n\n    ) {',1)
    old='            g_row_A[m_tile][group] = row * size_k + column * 4;'
    assert code.count(old)==1
    code=code.replace(old,'''            int task = routes[row];
            if (task < 0) task = routes[bidx * BLOCK_M];
            const int token = (task % (token_capacity * 6)) / 6;
            g_row_A[m_tile][group] = token * size_k + column * 4;''',1)
    old='  uint32_t num_experts\n) {\n  const int bidx = blockIdx.z;'
    assert code.count(old)==1
    code=code.replace(old,'''  uint32_t num_experts,
  const uint64_t* peers, const int32_t* routes, int token_capacity,
  uint64_t input_offset
) {
  const int bidx = blockIdx.z;''',1)
    old='  constexpr int SIZE_K = 0;\n'
    assert code.count(old)==1
    code=code.replace(old,'''  const int task = routes[block_m_base];
  const int source = task / (token_capacity * 6);
  const auto* remote_input = reinterpret_cast<const Element*>(peers[source] + input_offset);
  constexpr int SIZE_K = 0;
''',1)
    old='      input, g_qweight, input_lds, qweight_lds, input_scale, g_weight_scale,\n'
    assert code.count(old)==1
    code=code.replace(old,'      remote_input, g_qweight, input_lds, qweight_lds, input_scale, g_weight_scale,\n',1)
    old='      stride_bse, stride_bsn, stride_bsk, bidx);'
    assert code.count(old)==1
    code=code.replace(old,'      stride_bse, stride_bsn, stride_bsk, bidx, routes, token_capacity);',1)
    code=code.replace('gemm_nt_marlin_prefill_w4a8','seven_d3_mmac').replace('W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_CONTIGUOUS','seven_d3_gate')
    code+=r'''
extern "C" int seven_direct_gate(const void* packed, void* output, float* input_scale,
                                  float* weight_scale, const int32_t* indices,
                                  const int32_t* routes, const uint64_t* peers,
                                  int rows, int token_capacity, uint64_t input_offset,
                                  hipStream_t stream) {
  dim3 grid(1,4608/512,DIVIDE(rows,64));
  seven_d3_gate<bhalf_t,char,4,64,128,64,64,32,64,1,1,2,4,true,false,false>
    <<<grid,256,64*64*2,stream>>>(nullptr,static_cast<const char*>(packed),
      static_cast<bhalf_t*>(output),input_scale,weight_scale,indices,
      rows,4608,5120,1,4608,1,1,48,peers,routes,token_capacity,input_offset);
  return hipGetLastError();
}
'''
    return code
