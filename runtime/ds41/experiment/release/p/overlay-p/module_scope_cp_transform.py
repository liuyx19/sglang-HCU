"""Candidate to move C2's row-local projection ahead of CP materialization."""

import os
import textwrap


AUDIT_NONCE = os.getenv('SCNET_C2_AUDIT_NONCE')


def audit_projection(layer, x, batch, total, gather, projected):
    if not AUDIT_NONCE or not batch.rids or not batch.rids[0].startswith(f'scnet-c2-{AUDIT_NONCE}-'):
        return
    context = int(batch.seq_lens_cpu[0])
    if context not in (32768, 98304, 229376):
        return

    import torch
    from sglang.srt.runtime_context import get_parallel

    original = layer.compressor.project(gather(x.contiguous(), batch, torch.cuda.current_stream())[:total])
    exact = [int(torch.equal(before, after)) for before, after in zip(original, projected, strict=True)]
    print('MODULE_SCOPE_C2_LIVE', layer.layer_id, get_parallel().attn_cp_rank, context, *exact, flush=True)


def project_before_gather(layer, x, batch, total, gather):
    import torch
    from sglang.srt.runtime_context import get_parallel

    variant = os.environ.get('SCNET_CP_COMPRESSOR_PROJECTION')
    cp = get_parallel().attn_cp_size
    if (variant not in ('gather-together', 'gather-separately') or cp != 8
            or total != 32768 or x.shape != (total // cp, 5120)
            or x.dtype != torch.bfloat16 or not x.is_cuda
            or layer.compress_ratio != 2 or torch.cuda.is_current_stream_capturing()):
        return None

    stream = torch.cuda.current_stream()
    compressor = layer.compressor
    if variant == 'gather-together' and compressor.use_fused_gate:
        projected = compressor.project_fused(x.contiguous())
        output = gather(projected, batch, stream)[:total].split(512, dim=-1)
    else:
        kv, score = compressor.project(x.contiguous())
        if variant == 'gather-separately':
            output = tuple(gather(part.contiguous(), batch, stream)[:total] for part in (kv, score))
        else:
            gathered = gather(torch.cat((kv, score), dim=-1), batch, stream)[:total]
            output = tuple(part.contiguous() for part in gathered.split(512, dim=-1))
    audit_projection(layer, x, batch, total, gather, output)
    return output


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
