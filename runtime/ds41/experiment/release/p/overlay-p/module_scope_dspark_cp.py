"""Move row-local DSpark context work before the existing CP gather."""

import os


MODEL = 'sglang.srt.models.deepseek_v4'
DRAFT = 'sglang.srt.models.deepseek_v4_dspark'
WORKER = 'sglang.srt.speculative.dspark_components.dspark_worker_v2'
INJECTOR = 'sglang.srt.speculative.dspark_components.dspark_kv_inject'
MODE = os.environ.get('SCNET_DSPARK_CP_LAYOUT')


def replace(source, old, new, module):
    if source.count(old) != 1:
        raise RuntimeError(f'Unexpected source around {module}: {old.splitlines()[0]}')
    return source.replace(old, new)


def register(worker):
    if (MODE in ('gather-projected-context', 'gather-draft-kv') and worker._is_pd_prefill
            and worker._draft_is_moe and worker.ps.pp_size == 1):
        target = worker.target_worker.model_runner.model
        if getattr(target, 'model', None) is not None:
            target.model._scnet_dspark_cp_draft = worker.draft_model.project_target_hidden
            target.model._scnet_draft_context_kvs = tuple(stage.self_attn.wkv for stage in worker.draft_model.stages)


def project_local(model, value, batch, tail):
    import torch

    project = getattr(model, '_scnet_dspark_cp_draft', None)
    batch._scnet_dspark_prepared = None
    if (project is None or tail is not None or model.cp_size != 8
            or not batch.forward_mode.is_extend_without_speculative()
            or batch.encoder_swa_replay or getattr(batch, 'pd_hidden_capture_layer_ids', None) is not None
            or not isinstance(value, torch.Tensor) or value.shape[0] != 4096
            or value.numel() != 4096 * 15360 or value.dtype != torch.bfloat16
            or sum(batch.extend_seq_lens_cpu) != 32768
            or torch.cuda.is_current_stream_capturing()):
        return value
    data = project(value.reshape(4096, 15360).contiguous())
    if MODE == 'gather-draft-kv':
        from sglang.kernels.ops.speculative.dspark.dspark_draft_model import CommitKvProj

        data = torch.cat(CommitKvProj.execute(main_x=data, wkv_linears=model._scnet_draft_context_kvs), dim=-1)
    batch._scnet_dspark_prepared = MODE
    from scnet_module_replay_entry import hit

    hit('MODULE-SCOPE-DSPARK-CP', MODE, data.shape[1])
    return data


def model_transform(source):
    old = '''            if capture_dspark:
                pd_aux_hidden = (
'''
    new = '''            if capture_dspark:
                from module_scope_dspark_cp import project_local

                pd_aux_hidden = project_local(self, pd_aux_hidden, forward_batch, tail)
                pd_aux_hidden = (
'''
    source = replace(source, old, new, MODEL)
    old = '''            packed_pd_aux_hidden = pack_aux_hidden_states(pd_aux_hidden_states)
            output.hidden_states = (
'''
    new = '''            packed_pd_aux_hidden = pack_aux_hidden_states(pd_aux_hidden_states)
            output._scnet_dspark_prepared = getattr(forward_batch, '_scnet_dspark_prepared', None)
            output.hidden_states = (
'''
    return replace(source, old, new, MODEL)


def worker_transform(source):
    old = '''        if self._target_hidden_projection_enabled and get_parallel().tp_rank == 0:
'''
    new = '''        from module_scope_dspark_cp import register

        register(self)
        if self._target_hidden_projection_enabled and get_parallel().tp_rank == 0:
'''
    source = replace(source, old, new, WORKER)
    old = '''            self._kv_injector.inject_target_hidden(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
                state_slot=state_slot,
                final_pos=final_pos,
                target_hidden_is_projected=target_hidden_is_projected,
            )
        elif self._use_full_projection_prefill:
'''
    new = '''            prepared = getattr(logits_output, '_scnet_dspark_prepared', None)
            if prepared is None:
                self._kv_injector.inject_target_hidden(
                    target_hidden=target_hidden,
                    cache_loc=cache_loc,
                    positions=positions,
                    state_slot=state_slot,
                    final_pos=final_pos,
                    target_hidden_is_projected=target_hidden_is_projected,
                )
            else:
                self._kv_injector.inject_projected_context(
                    projected_context=target_hidden,
                    cache_loc=cache_loc,
                    positions=positions,
                    state_slot=state_slot,
                    final_pos=final_pos,
                    prepared=prepared,
                )
        elif self._use_full_projection_prefill:
'''
    return replace(source, old, new, WORKER)


def injector_transform(source):
    old = '''        final_pos: Optional[torch.Tensor] = None,
    ) -> None:
        if projected_context is None'''
    new = '''        final_pos: Optional[torch.Tensor] = None,
        prepared: Optional[str] = None,
    ) -> None:
        if projected_context is None'''
    source = replace(source, old, new, INJECTOR)
    old = '''            with torch.inference_mode():
                self.draft_model.write_projected_context_kv(
                    projected_context=projected_context,
                    swa_loc=swa_loc,
                    positions=positions,
                    pool=pool,
                )
'''
    new = '''            with torch.inference_mode():
                if prepared is None:
                    self.draft_model.write_projected_context_kv(
                        projected_context=projected_context,
                        swa_loc=swa_loc,
                        positions=positions,
                        pool=pool,
                    )
                elif prepared == 'gather-projected-context':
                    self.draft_model._write_context_hidden_kv(
                        main_x=projected_context, swa_loc=swa_loc, positions=positions, pool=pool,
                    )
                elif prepared == 'gather-draft-kv':
                    kvs = [part.contiguous() for part in projected_context.split(512, dim=-1)]
                    self.draft_model._write_context_kvs(kvs, swa_loc, positions, pool)
                else:
                    raise RuntimeError(f'Unknown prepared draft context {prepared!r}')
'''
    return replace(source, old, new, INJECTOR)


def draft_transform(source):
    old = '''        # Under unified_kv the swa_kv_pool is None; the caller passes a unified
'''
    new = '''        self._write_context_kvs(kvs, swa_loc, positions, pool)

    def _write_context_kvs(self, kvs, swa_loc, positions, pool):
        swa_loc = swa_loc.to(torch.int32)
        # Under unified_kv the swa_kv_pool is None; the caller passes a unified
'''
    return replace(source, old, new, DRAFT)
