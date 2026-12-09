"""Install experiment-only Prefill changes inside the candidate worker."""

import functools
import importlib.abc
from importlib.machinery import PathFinder
import os
import sys


ATTENTION = "sglang.srt.layers.attention.deepseek_v4_backend"
MOE = "sglang.srt.layers.moe.mega_moe"
MODEL = "sglang.srt.models.deepseek_v4"
MHC = "sglang.srt.models.deepseek_v4_mhc"
CHANGES = frozenset(filter(None, os.environ.get("SCNET_AB_CHANGES", "").split(",")))


def skip_mid_chunk_publication(module):
    backend = module.DeepseekV4AttnBackend
    original = backend._low_ratio_index_topk_extend
    reported = False

    @functools.wraps(original)
    def index_topk(self, layer, x, q_lora, pos, forward_batch, *, q_lens=None, q_lens_cpu=None):
        nonlocal reported
        indexer = layer.indexer
        if not (module._is_hcu and self.skip_late_layers and indexer.is_candidate_source
                and forward_batch.forward_mode == module.ForwardMode.EXTEND):
            return original(self, layer, x, q_lora, pos, forward_batch,
                            q_lens=q_lens, q_lens_cpu=q_lens_cpu)
        # The current layer still needs its own Top-K. Only the later-layer
        # candidate publication is suppressed on chunks with no later layers.
        indexer.is_candidate_source = False
        try:
            result = original(self, layer, x, q_lora, pos, forward_batch,
                              q_lens=q_lens, q_lens_cpu=q_lens_cpu)
            if not reported:
                print("DS41_AB_MID_CHUNK_CANDIDATE_PUBLISH_SKIPPED", flush=True)
                reported = True
            return result
        finally:
            indexer.is_candidate_source = True

    backend._low_ratio_index_topk_extend = index_topk


def enable_prefill_mhc_stats_stream(module):
    original = module.use_stats_stream
    original_mix_stats = module.mix_stats
    reported = False

    @functools.wraps(original)
    def use_stats_stream(cfg, forward_batch, x):
        eligible = (module._is_hcu and cfg.cp_prefill and cfg.pre_from_prev
                    and forward_batch.forward_mode.is_extend_without_speculative()
                    and x.shape[0] >= 1024)
        return eligible or original(cfg, forward_batch, x)

    @functools.wraps(original_mix_stats)
    def mix_stats(hc, x, stats_stream=None):
        nonlocal reported
        out = original_mix_stats(hc, x, stats_stream)
        if module._is_hcu and stats_stream is not None and x.shape[0] >= 1024 and not reported:
            print("DS41_AB_MHC_STATS_SIDE_STREAM", flush=True)
            reported = True
        return out

    module.use_stats_stream = use_stats_stream
    module.mix_stats = mix_stats


def replace_once(source, old, new, name):
    if source.count(old) != 1:
        raise RuntimeError(f"Cannot find the expected source in {name}")
    return source.replace(old, new)


def create_model_stats_stream(source):
    source = replace_once(
        source,
        """        self.hc_stats_stream = (
            device_module.Stream()
            if _is_cuda
            and (get_platform().is_blackwell or get_platform().is_sm90)
            and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            and config.hc_pre_from_prev_sublayer
            else None
        )""",
        """        self.hc_stats_stream = (
            device_module.Stream()
            if config.hc_pre_from_prev_sublayer and (
                _is_hcu or (
                    _is_cuda and (get_platform().is_blackwell or get_platform().is_sm90)
                    and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
                )
            )
            else None
        )""",
        MODEL,
    )
    start = "        def run_attn_hc(state: mhc.HcState) -> mhc.HcState:\n"
    end = "        def run_ffn_hc(state: mhc.HcState) -> mhc.HcState:\n"
    before, selected, after = source.partition(start)
    attention, stop, after = after.partition(end)
    if not selected or not stop:
        raise RuntimeError("Cannot isolate the Prefill FFN-side mHC scheduling change")
    attention = replace_once(attention, "mhc.fork_stats_stream(stats_stream)",
                             "mhc.fork_stats_stream(attn_stats_stream)", MODEL)
    attention = replace_once(attention, "stats_stream=stats_stream,", "stats_stream=attn_stats_stream,", MODEL)
    choose = """            attn_stats_stream = (
                None if _is_hcu and forward_batch.forward_mode.is_extend_without_speculative()
                else stats_stream
            )
"""
    return before + start + choose + attention + end + after


def observe_moe_overlap(source):
    return replace_once(
        source,
        """    if fork_mega_moe:
        current_stream = torch.cuda.current_stream()
        overlap_stream.wait_stream(current_stream)
""",
        """    if fork_mega_moe:
        if eager_w4a8_overlap and not getattr(forward_mega_moe, '_ab_shared_reported', False):
            print('DS41_AB_SHARED_OVERLAP_SELECTED', flush=True)
            forward_mega_moe._ab_shared_reported = True
        current_stream = torch.cuda.current_stream()
        overlap_stream.wait_stream(current_stream)
""",
        MOE,
    )


def select_cross_layer_hcu_mhc(source):
    source = replace_once(
        source,
        "                accepts_mxfp8=self._next_layer.self_attn.accepts_mxfp8_swizzled_input(),\n",
        """                accepts_mxfp8=self._next_layer.self_attn.accepts_mxfp8_swizzled_input(),
                hc=self._next_layer.attn_hc if _is_hcu else None,
""",
        MODEL,
    )
    source = replace_once(
        source,
        """            previous_packed = self.ffn_hc.fn_packed
            self._init_hyper_connections()
            if _is_hcu:
                packed = mhc.prepare_hcu_mega_weight(self.ffn_hc, previous_packed)
                self.ffn_hc = self.ffn_hc._replace(fn_packed=packed)
""",
        """            previous_packed = self.ffn_hc.fn_packed
            previous_attn = self.attn_hc.fn_packed
            self._init_hyper_connections()
            if _is_hcu:
                packed = mhc.prepare_hcu_mega_weight(self.ffn_hc, previous_packed)
                self.ffn_hc = self.ffn_hc._replace(fn_packed=packed)
                if 0 < self.layer_id < 20 and self.engram is None:
                    packed_attn = mhc.prepare_hcu_mega_weight(self.attn_hc, previous_attn)
                    self.attn_hc = self.attn_hc._replace(fn_packed=packed_attn)
""",
        MODEL,
    )
    before, start, after = source.partition("        def run_attn_hc(state: mhc.HcState) -> mhc.HcState:\n")
    body, stop, after = after.partition("        return run_ffn_hc(run_attn_hc(state))\n")
    if not start or not stop:
        raise RuntimeError("Cannot locate the V4.1 attention and MoE sublayer forward")
    body = replace_once(body, "            quantized = [] if", "            attn_precomputed = state.stats\n            quantized = [] if", MODEL)
    body = replace_once(body, "                mode=forward_batch.forward_mode,\n",
                        "                mode=forward_batch.forward_mode,\n                precomputed=attn_precomputed,\n", MODEL)
    body = replace_once(
        body,
        "            nxt = self.next_boundary if seam_open else None\n",
        """            nxt = self.next_boundary if seam_open else None
            mode = forward_batch.forward_mode
            fuse_local_mhc = (
                _is_hcu
                and self.hc_cfg.cp_prefill
                and mode.is_extend_without_speculative()
                and x.shape[0] >= 1024
                and self.layer_id < 19
                and nxt is not None
                and nxt.hc is not None
                and nxt.hc.fn_packed is not None
                and self._next_layer.engram is None
            )
""",
        MODEL,
    )
    body = replace_once(body, "                precomputed=precomputed,\n",
                        "                precomputed=precomputed,\n                mode=mode if fuse_local_mhc else None,\n", MODEL)
    return before + start + body + stop + after


def allow_prefill_moe_post_fusion(source):
    before, start, after = source.partition("def run_attn_post(\n")
    attn, stop, moe = after.partition("def run_moe_post(\n")
    if not start or not stop:
        raise RuntimeError("Cannot locate the existing mHC output stages")
    attn = replace_once(attn, "    mode: Optional[ForwardMode] = None,\n",
                        "    mode: Optional[ForwardMode] = None,\n    precomputed: Optional[HcTriplet] = None,\n", MHC)
    if attn.count("_compute_triplet(hc, residual, stats_stream)") != 2:
        raise RuntimeError("Unexpected attention mHC triplet consumers")
    attn = attn.replace("_compute_triplet(hc, residual, stats_stream)",
                        "_compute_triplet(hc, residual, stats_stream, precomputed)")
    moe = replace_once(moe, "    precomputed: Optional[HcTriplet] = None,\n",
                       "    precomputed: Optional[HcTriplet] = None,\n    mode: Optional[ForwardMode] = None,\n", MHC)
    moe = replace_once(
        moe,
        "    return _post_fusion(hc, out, residual, coefficients, next)\n",
        """    state = _post_fusion(hc, out, residual, coefficients, next, mode)
    if mode is not None and state.stats is not None and not getattr(run_moe_post, '_ab_reported', False):
        print('DS41_AB_CROSS_LAYER_MHC_FUSION', flush=True)
        run_moe_post._ab_reported = True
    return state
""",
        MHC,
    )
    return before + start + attn + stop + moe


class CandidateFinder(importlib.abc.MetaPathFinder):
    def __init__(self, transforms, patches):
        self.transforms = transforms
        self.patches = patches

    def find_spec(self, fullname, path, target=None):
        transform, patch = self.transforms.get(fullname), self.patches.get(fullname)
        if transform is None and patch is None:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None:
            raise ImportError(f"Could not locate {fullname} for candidate")
        loader = spec.loader
        load = loader.exec_module

        def exec_module(module):
            if transform is None:
                load(module)
            else:
                source = transform(loader.get_source(fullname))
                exec(compile(source, loader.get_filename(fullname), "exec"), module.__dict__)
            if patch is not None:
                patch(module)

        loader.exec_module = exec_module
        return spec


transforms = {}
patches = {}
if "candidate_publish" in CHANGES:
    patches[ATTENTION] = skip_mid_chunk_publication
if "shared_overlap" in CHANGES:
    transforms[MOE] = observe_moe_overlap
if "layer_tail_stats" in CHANGES:
    patches[MHC] = enable_prefill_mhc_stats_stream
    transforms[MODEL] = create_model_stats_stream
if "layer_tail_fusion" in CHANGES:
    transforms[MODEL] = select_cross_layer_hcu_mhc
    transforms[MHC] = allow_prefill_moe_post_fusion
if "projection_bucket" in CHANGES:
    import wo_a_padding_entry

sys.meta_path.insert(0, CandidateFinder(transforms, patches))


if __name__ == "__main__":
    from sglang.cli.main import main

    raise SystemExit(main())
