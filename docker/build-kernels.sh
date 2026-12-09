#!/usr/bin/env bash
set -euo pipefail

src=$1
experiment=$2/experiment
hipcc=$3
aicc=$4
kernels=$src/kernels
plan=$experiment/release/controls/suite-plan.json
overlay=$experiment/release/p/overlay-p
route=$experiment/moe-p1-p4-20261201/build
moe=$experiment/moe-seven-20261130/kernels
flags=(-std=c++17 -O3 --offload-arch=gfx936 -fPIC -shared)

build() {
    local source=$1 output=$2
    shift 2
    mkdir -p "$(dirname "$output")"
    "$hipcc" -x hip "${flags[@]}" "$@" "$source" -o "$output"
}

mapfile -t paths < <(python3 - "$plan" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    plan = json.load(stream)
print(plan["fused_expert"]["file"])
print(plan["flashmla_r20"]["library"])
print(plan["three"]["dir"] + "/score.so")
print(plan["three"]["mhc_dir"] + "/" + plan["three"]["mhc"])
PY
)

build "$kernels/megamoe/mega.hip" "$experiment/${paths[0]#/experiment/}"

flash=$kernels/flashmla
mkdir -p "$(dirname "$experiment/${paths[1]#/experiment/}")" \
    "$(dirname "$experiment/${paths[3]#/experiment/}")"
"$aicc" -x hip -O3 -std=c++20 -DNDEBUG -DHIP_ENABLE_WARP_SYNC_BUILTINS \
    -ffast-math --offload-arch=gfx936 -mcode-object-version=5 \
    -mllvm=-support-768-vgprs=true -mllvm=-disable-machine-sink -mllvm=-disable-code-sink \
    -mllvm=-amdgpu-enable-rewrite-partial-reg-uses=false -mllvm=-allow-gvn-convergent-call=true \
    -mllvm=-disallow-uniform-vmed3-combine=true -mllvm=-hcu-pre-emit-load-store-opt=false \
    -mllvm=-amdgpu-early-inline-all=true -mllvm=-amdgpu-function-calls=false \
    -fno-finite-math-only --gpu-max-threads-per-block=256 -DFLASH_MLA_BF16_TYPE=1 \
    -shared -fPIC -I"$flash/include" -I"$flash/include/kerutils-parent" \
    -I"$src/vendor/FlashMLA-das/csrc/hytlass/include" \
    "$flash/prefill.cu" -o "$experiment/${paths[1]#/experiment/}"

readarray -t dependencies < <(python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

print(Path(find_spec("torch").origin).parent / "include")
print(Path(find_spec("megamoe").origin).parent / "dcu_megamoe_opt/include")
print(Path(find_spec("deepgemm").origin).with_name("_k_gfx936.cpython-310-x86_64-linux-gnu.so"))
PY
)
torch_include=${dependencies[0]}
megamoe_include=${dependencies[1]}
deepgemm_library=${dependencies[2]}

build "$kernels/deepgemm/score/score.hip" "$experiment/${paths[2]#/experiment/}" -fvisibility=hidden
"$hipcc" "${flags[@]}" -fvisibility=hidden -DDG_NEW_CONSUMER=1 -DDG_SHIFTED4=1 \
    -Ddeepgemm=dg_native_main_mhc_1 "-DDS41_DEEPGEMM_LIBRARY=\"$deepgemm_library\"" \
    "$kernels/deepgemm/mhc/mhc.hip" \
    -ldl -o "$experiment/${paths[3]#/experiment/}"

build "$kernels/ops/indexer-score/native_score.cu" "$overlay/m4_native_score.so"
cp "$overlay/m4_native_score.so" "$overlay/m67_l20_score.so"
for threads in 512 1024; do
    build "$kernels/ops/indexer-topk/native_topk.cu" "$overlay/m13_native_topk_$threads.so" \
        "-DSCNET_M8_THREADS=$threads"
done
for samples in 4096 8192; do
    build "$kernels/ops/indexer-topk-samples/native_topk.cu" "$overlay/m19_topk_1024_$samples.so" \
        -DSCNET_M8_THREADS=1024 "-DSCNET_M14_SAMPLES=$samples"
done
cp "$overlay/m19_topk_1024_4096.so" "$overlay/m67_l20_topk.so"
build "$kernels/ops/rope-store/rope_store.cu" "$overlay/m67_rope_store.so" -I"$torch_include"
build "$overlay/m80_extra.cu" "$overlay/m80_extra.so" -I"$torch_include"
build "$overlay/m77-rope-quant-bucket/quantize.cu" "$overlay/m77-rope-quant-bucket/quantize.so"
build "$overlay/m87-mhc-packed-weights/stats.cu" "$overlay/m87-mhc-packed-weights/packed-weights.so" -I"$torch_include"

ops=$kernels/ops/moe
megamoe_native=$(dirname "$megamoe_include")/csrc/kernels
python3 "$ops/generate.py" "$megamoe_native/w4a8_gemm.cu"
build "$ops/p2_routes.hip" "$route/p2_routes-a7001e915386eb13.so" -I"$megamoe_include"
build "$ops/p3_down.hip" "$route/p3_down-299ed77165da2920.so"
for kernel in gate down peer_probe seven_return direct_gate r1_down r2_down; do
    build "$ops/$kernel.hip" "$moe/$kernel.so" -I"$megamoe_include" -I"$megamoe_native"
done
{ cat "$ops/seven_comm.hip"; printf '\n'; cat "$ops/m150_ipc.cpp"; } > "$ops/communication.hip"
build "$ops/communication.hip" "$moe/seven_comm.so" -I"$megamoe_include"
build "$ops/wave_swiglu.hip" "$overlay/wave_swiglu.so"
build "$ops/down_return.hip" "$overlay/down_return.so" -I"$megamoe_native"
