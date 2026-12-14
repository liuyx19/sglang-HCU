#!/usr/bin/env bash
set -euo pipefail
role=$1; host_ip=$2; interface=$3; hcas=$4
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./common.sh
export XP_TRUSTED_PROXY="${DS41_ROUTER_IP:?}" XP_ROLE=p XP_CONTROL=/experiment/release/live.json
export SGLANG_USE_W4A8_CONTIGUOUS_HIPC=1 LIGHTOP_PREFILL_SPARSE_PREP_FUSION=3
export SGLANG_DSV4_HC_BF16X3_MIN_ROWS=4096 SGLANG_HCU_MEGA_MOE_RUNTIME=megamoe
export SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=4096
export SGLANG_DSV41_PAGED_MQA_LOGITS_FREE_MEM_FRACTION=0.1 SGLANG_KVALLOC_KERNEL=0
export SGLANG_HCU_DSV41_BF16_MAIN_PROJ_PREPACK=1
export SCNET_FIVE_CONTROL=/experiment/moe-fullslot-20261201/alignment/parent-controls/SCNET_FIVE_CONTROL.bin
export SCNET_FIVE_TOKENIZER_CPUS="${DS41_TOKENIZER_CPUS:?}"
export SCNET_FIVE_REQUESTS=/experiment/moe-seven-20261130/requests
export SCNET_FIVE_PARENT=r14_attention_live_entry
export SCNET_SUBCHAIN_ROOT=/experiment/release/controls
export SCNET_FIVE_MODEL_CONTROL=/experiment/moe-fullslot-20261201/alignment/parent-controls/SCNET_FIVE_MODEL_CONTROL.bin
placement=()
if [[ -r prefill_static_load.pt ]]; then placement=(--init-expert-location ./prefill_static_load.pt); fi
args=("${common[@]}" "${placement[@]}" --port "$P_PORT" --disaggregation-mode prefill
    --enable-prefill-cp --attn-cp-size 8 --cp-strategy interleave --enable-cp-cache-layer-split
    --enable-decoder-swa-bounded-replay --cuda-graph-backend-prefill disabled
    --mem-fraction-static 0.85 --max-running-requests 32 --deepep-mode normal --moe-a2a-backend megamoe
    --chunked-prefill-size 32768 --max-prefill-tokens 32768)
printf '%q ' sglang serve "${args[@]}"; printf '\n'
export SCNET_AB_CHANGES=projection_bucket,candidate_publish,layer_tail_fusion
export SCNET_MODULE_REPLAY=AP2,FF1,LT3-head
export SCNET_DSPARK_SCOPE_PARENT_MODULE=scnet_module_replay_entry
# Native CP gather followed by native DSPARK injection, with bounded gather scratch.
unset SCNET_DSPARK_CP_LAYOUT
export SCNET_SCOPE_PARENT_MODULE=module_scope_dspark_entry
export SCNET_CP_COMPRESSOR_PROJECTION=gather-together
export SCNET_C2_AUDIT_NONCE="$(python3 -c 'import secrets;print(secrets.token_hex(16))')"
export SCNET_C1_SCOPE_PARENT_MODULE=module_scope_cp_entry
export SCNET_C1_COMPRESSOR_PROJECTION=gather-normalized
export SCNET_C1_AUDIT_NONCE="$(python3 -c 'import secrets;print(secrets.token_hex(16))')"
export SCNET_C1_ROUTE_DIR=/experiment/prefill-next-20261126-moditer07-merge/route-capture
export SCNET_C2_PAIR_SCOPE_PARENT_MODULE=module_scope_c1_entry
export SCNET_C2PAIR_AUDIT_NONCE="$(python3 -c 'import secrets;print(secrets.token_hex(16))')"
export SCNET_M67_DEFAULT=1
export SCNET_M80_DEFAULT=1
export SCNET_M90_DEFAULT=1
export SCNET_M148_DEFAULT=1
export SCNET_R14_ATTENTION_AUDIT="$(python3 -c 'import secrets;print(secrets.token_hex(10))')"
export SCNET_R14_ATTENTION_MODE_FILE=/experiment/moe-fullslot-20261201/alignment/parent-controls/SCNET_R14_ATTENTION_MODE_FILE.bin
export SCNET_SWA_ARM=m148
export SCNET_SWA_PARENT_ARM=m133
export SCNET_M148_NONCE="$(python3 -c 'import secrets;print(secrets.token_hex(10))')"
export SCNET_M90_NONCE="$(python3 -c 'import secrets;print(secrets.token_hex(10))')"
export SCNET_M80_NONCE="$(python3 -c 'import secrets;print(secrets.token_hex(10))')"
export SCNET_F1_CONTROL=/experiment/moe-fullslot-20261201/alignment/parent-controls/SCNET_F1_CONTROL.bin
export SCNET_A6_CONTROL=/experiment/moe-fullslot-20261201/alignment/parent-controls/SCNET_A6_CONTROL.bin
export SCNET_A8_C2=1
if [[ ${SCNET_A6_PREFLIGHT:-0} == 1 ]]; then
    export PYTHONPATH="$PWD/overlay-p${PYTHONPATH:+:$PYTHONPATH}"
    exec python3 - <<'PY'
import five_methods_entry
from a6_live_gate import BACKEND, HELPERS
from importlib import import_module
import inspect

backend = import_module(BACKEND)
helpers = import_module(HELPERS)
methods = (getattr(obj, '_low_ratio_index_topk_dense') for obj in vars(backend).values()
           if isinstance(obj, type) and '_low_ratio_index_topk_dense' in vars(obj))
assert any('_a6_launch' in inspect.unwrap(fn).__code__.co_varnames for fn in methods)
assert '_a6_finish' in helpers.maybe_prefetch_cp_kv_extra.__code__.co_varnames
print('A6_PREFLIGHT_OK', flush=True)
PY
fi
export SCNET_F25_CONTROL=/experiment/moe-fullslot-20261201/alignment/parent-controls/SCNET_F25_CONTROL.bin
export SCNET_A30_CONTROL=/experiment/moe-fullslot-20261201/alignment/parent-controls/SCNET_A30_CONTROL.bin
if [[ ${SCNET_F1_PREFLIGHT:-0} == 1 ]]; then
    export PYTHONPATH="$PWD/overlay-p${PYTHONPATH:+:$PYTHONPATH}"
    exec python3 - <<'PY'
import inspect
import five_methods_entry
import megamoe.w4a8 as w

fn = w.w4a8_mega_moe
inner = inspect.getclosurevars(fn).nonlocals.get('original', fn)
assert '_f1_apply' in inner.__code__.co_varnames
from f25_live_gate import launch

assert '_f25_fuse' in inner.__code__.co_varnames
assert launch() is not None
print('F25_PREFLIGHT_OK', flush=True)
from a30_swa_gate import eligible
from sglang.srt.models import deepseek_v4 as a30_model

assert callable(eligible)
assert any('_allow_pure_swa' in inspect.unwrap(cls.forward).__code__.co_varnames
           for cls in vars(a30_model).values() if inspect.isclass(cls) and cls.__module__ == a30_model.__name__
           and inspect.isfunction(getattr(cls, 'forward', None)))
print('A30_PREFLIGHT_OK', flush=True)
assert any('terminal_pre' in c.co_varnames for cls in vars(a30_model).values() if inspect.isclass(cls) and cls.__module__ == a30_model.__name__ for fn in vars(cls).values() if inspect.isfunction(fn) for c in fn.__code__.co_consts if inspect.iscode(c))
print('FIVE_PREFLIGHT_OK', flush=True)
PY
fi
exec python3 "$PWD/overlay-p/subchain_entry.py" serve "${args[@]}"
