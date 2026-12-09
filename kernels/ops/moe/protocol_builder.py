"""Preserve native Down math; publish row/tile completion after visible writes."""
from base_down_builder import patch

def source(original,kind):
    code=patch(original,coalesced=True)
    old='  uint64_t combine_offset\n) {';assert code.count(old)==1
    extra=('const uint64_t* flag_peers' if kind=='R1' else 'bhalf_t* local_out, uint32_t* tile_flags')
    code=code.replace(old,'  uint64_t combine_offset,\n  '+extra+'\n) {',1)
    if kind=='R2':
        old='''        auto* destination = reinterpret_cast<uint4*>(peers[peer] + combine_offset) +
            static_cast<int64_t>(remote_row) * (size_n / 8) + bidy * (tile_columns / 8);'''
        assert code.count(old)==1
        code=code.replace(old,'''        auto* destination = reinterpret_cast<uint4*>(local_out) +
            static_cast<int64_t>(row) * (size_n / 8) + bidy * (tile_columns / 8);''',1)
    boundary=code.rfind('\n}',0,code.index('\nextern "C"'))
    assert boundary>0
    if kind=='R1':
        signal='''
  __threadfence_system();
  __syncthreads();
  if(threadIdx.x < 64){
    int row=block_m_base+threadIdx.x;
    int task=row<size_m ? routes[row] : -1;
    if(task>=0){
      int source=task/(token_capacity*6),slot=task%(token_capacity*6);
      auto* flag=reinterpret_cast<uint32_t*>(flag_peers[source])+slot;
      __hip_atomic_fetch_add(flag,1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
    }
  }
'''
    else:
        signal='''
  __threadfence_system();
  __syncthreads();
  if(threadIdx.x==0)__hip_atomic_fetch_add(tile_flags+bidx,1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
'''
    code=code[:boundary]+signal+code[boundary:]
    old='int token_capacity, uint64_t combine_offset, hipStream_t stream)';assert code.count(old)==1
    code=code.replace(old,'int token_capacity, uint64_t combine_offset, '+extra+', hipStream_t stream)',1)
    old='peers, routes, token_capacity, combine_offset);';assert code.count(old)==1
    args='flag_peers' if kind=='R1' else 'local_out, tile_flags'
    return code.replace(old,'peers, routes, token_capacity, combine_offset, '+args+');',1)
