#!/usr/bin/env bash
set -euo pipefail
role=$1; host_ip=$2; interface=$3; hcas=$4
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./common.sh
export XP_TRUSTED_PROXY="${DS41_ROUTER_IP:?}" XP_ROLE=d XP_CONTROL=/experiment/release/live.json
export SGLANG_DSV41_INT8_SERVICE_OPT=1 SGLANG_HCU_OPT_ENGRAM_GATE=1 SGLANG_USE_W4A8_MASKED_HIPC=1
export SGLANG_HEALTH_CHECK_TIMEOUT=10000 SGLANG_HCU_FUSED_MHC_BOUNDARY=1
export SCNET_FIVE_CONTROL=/experiment/moe-seven-20261130/parent-controls/d-SCNET_FIVE_CONTROL.bin
export SCNET_FIVE_TOKENIZER_CPUS="${DS41_TOKENIZER_CPUS:?}"
export SCNET_FIVE_REQUESTS=/experiment/moe-seven-20261130/requests
placement=()
if [[ -r decode_static_load.pt ]]; then placement=(--init-expert-location ./decode_static_load.pt); fi
args=("${common[@]}" "${placement[@]}" --port "$D_PORT" --disaggregation-mode decode --dp-size 8
    --enable-dp-attention --enable-dp-lm-head --enable-single-batch-overlap --mem-fraction-static 0.86
    --moe-runner-backend deep_gemm --moe-a2a-backend deepep --deepep-mode low_latency
    --disable-custom-all-reduce --max-running-requests 64 --cuda-graph-max-bs-decode 64)
printf '%q ' sglang serve "${args[@]}"; printf '\n'
if [[ ${SCNET_F1_PREFLIGHT:-0} == 1 ]]; then
    export PYTHONPATH="$PWD/overlay-d${PYTHONPATH:+:$PYTHONPATH}"
    exec python3 - <<'PY'
import five_methods_entry
from sglang.srt.managers.tokenizer_manager import TokenizerManager
assert TokenizerManager._tokenize_texts.__module__ == 'tokenizer_candidate'
print('FIVE_D_PREFLIGHT_OK', flush=True)
PY
fi
exec python3 "$PWD/overlay-d/five_methods_entry.py" serve "${args[@]}"
