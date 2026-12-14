"""Candidate to move C2's row-local projection ahead of CP materialization."""

import os
import textwrap


AUDIT_NONCE = os.getenv('SCNET_C2_AUDIT_NONCE')


def audit_projection(layer, x, batch, total, gather, projected):
    if not AUDIT_NONCE or not batch.rids or not batch.rids[0].startswith(f'scnet-c2-{AUDIT_NONCE}-'):
        return
    context = int(batch.seq_lens_cpu[0])

    import torch
    from sglang.srt.runtime_context import get_parallel

    original = layer.compressor.project(gather(x.contiguous(), batch, torch.cuda.current_stream())[:total])
    exact = [int(torch.equal(before, after)) for before, after in zip(original, projected, strict=True)]
    print('MODULE_SCOPE_C2_LIVE', layer.layer_id, get_parallel().attn_cp_rank, context, *exact, flush=True)


def project_before_gather(layer,x,batch,total,gather):
    from general_compressor import c2
    return c2(layer,x,batch,total,gather)


def transform(source):
    original = '''            x_global = cp_materialize_global_token_order(
                x.contiguous(), forward_batch, torch.cuda.current_stream()
            )[:total]
            self._low_ratio_compress_torch(
                layer,
                x_global,
                req_global,
                pos_global,
                fuse_index_store=(
                    x_global.is_cuda and _supports_index_k_rope_pack()
                ),
                fuse_rope_fq_store=True,
            )
'''
    candidate = '''            from module_scope_cp_transform import project_before_gather

            projected = project_before_gather(
                layer, x, forward_batch, total, cp_materialize_global_token_order
            ) if tail is None else None
            if projected is None:
                x_input = cp_materialize_global_token_order(
                    x.contiguous(), forward_batch, torch.cuda.current_stream()
                )[:total]
            else:
                from scnet_module_replay_entry import hit

                hit('MODULE-SCOPE-CP-COMPRESSOR', layer.layer_id, total)
                x_input = x
            self._low_ratio_compress_torch(
                layer,
                x_input,
                req_global,
                pos_global,
                projected=projected,
                fuse_index_store=x_input.is_cuda and _supports_index_k_rope_pack(),
                fuse_rope_fq_store=True,
            )
'''
    if source.count(original) == 1:
        return source.replace(original, candidate)
    nested = textwrap.indent(original, '    ')
    if source.count(nested) != 1:
        raise RuntimeError('Expected the verified low-ratio CP gather and compressor block')
    return source.replace(nested, textwrap.indent(candidate, '    '))
