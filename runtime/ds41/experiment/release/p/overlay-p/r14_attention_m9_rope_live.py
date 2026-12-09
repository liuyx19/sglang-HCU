"""Select the tested main-query RoPE launch shape at the existing model boundary."""

from contextvars import ContextVar
from functools import wraps
from pathlib import Path


GEOMETRY = {4096:(32,2),3962:(16,2),3828:(64,2)}
ACTIVE = ContextVar('r14_main_q_rope_mode',default=(False,False))


def mode(batch,path):
    active = getattr(batch,'_r14_m9_active',None)
    if active is None:
        try:
            active = path is not None and 'm9' in Path(path).read_text().strip().split('+')
        except FileNotFoundError:
            active = False
        batch._r14_m9_active = active
    return active


def gate(prepare,mode_path,diagnostic):
    @wraps(prepare)
    def query(module,x,positions,output,batch):
        from sglang.srt.runtime_context import get_parallel

        active = (mode(batch,mode_path) and 2 <= module.layer_id <= 20
                  and get_parallel().attn_cp_size == 8)
        token = ACTIVE.set((active,active and diagnostic(batch)))
        try:
            return prepare(module,x,positions,output,batch)
        finally:
            ACTIVE.reset(token)
    return query


def apply(layer,rope,positions,q_out):
    enabled,audit = ACTIVE.get()
    if not enabled:
        return False

    import torch
    import triton
    from sglang.kernels.ops.attention.deepseek_v4_rope import apply_rotary_emb_flat_kernel

    geometry = GEOMETRY.get(rope.shape[0])
    if (geometry is None or q_out is not None or not rope.is_cuda
            or rope.dtype != torch.bfloat16 or rope.shape[1:] != (64,64)
            or tuple(rope.stride()) != (32768,512,1)
            or positions.shape != (rope.shape[0],) or positions.dtype not in (torch.int32,torch.int64)
            or not positions.is_contiguous() or torch.cuda.is_current_stream_capturing()):
        return False
    frequencies = layer.freqs_cis
    flat_frequencies = torch.view_as_real(frequencies).flatten(-2)
    if audit:
        from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
        from sglang.srt.runtime_context import get_parallel

        probes = torch.arange(16,device=rope.device)*(rope.shape[0]-1)//15
        reference = rope.index_select(0,probes)
        fused_rope_inplace(reference,None,frequencies,positions.index_select(0,probes))
    rows,warps = geometry
    apply_rotary_emb_flat_kernel[(triton.cdiv(rope.shape[0]*64,rows),)](
        rope,flat_frequencies,positions,rope.shape[0]*64,64,*rope.stride(),*flat_frequencies.stride(),
        USE_POS=True,IS_INVERSE=False,RD=64,RDH=32,BLOCK_ROWS=rows,num_warps=warps)
    if audit:
        exact = torch.equal(rope.index_select(0,probes).view(torch.int16),reference.view(torch.int16))
        print('R14_M9_CHECK',layer.layer_id,rope.shape[0],get_parallel().attn_cp_rank,int(exact),flush=True)
    return True


def transform(source):
    head,marker,tail = source.partition('    def _compute_q_b(')
    middle,separator,ending = tail.partition('    def _compute_kv_to_cache(')
    old = '''            fused_rope_inplace(
                q[..., -self.qk_rope_head_dim :],
                None,
                self.freqs_cis,
                positions=positions,
            )
'''
    new = '''            from r14_attention_m9_rope_live import apply as _r14_apply_main_rope

            rope = q[..., -self.qk_rope_head_dim :]
            if not _r14_apply_main_rope(self, rope, positions, q_out):
                fused_rope_inplace(rope, None, self.freqs_cis, positions=positions)
'''
    if not marker or not separator or middle.count(old) != 1:
        raise RuntimeError('Could not prove the main-query RoPE model boundary')
    return head+marker+middle.replace(old,new,1)+separator+ending
