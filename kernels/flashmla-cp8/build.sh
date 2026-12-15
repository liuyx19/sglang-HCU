#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
aicc="${AICC:-/opt/dtk/bin/aicc}"
hytlass="${HYTLASS_ROOT:-$root/third_party/hytlass}"
out="${1:-$root/build/libflashmla_hcu.so}"
extra=()
# For CP8_VARIANT=r5, build the default library and these three companions:
#   CP8_PACK_OUT=1 bash build.sh
#   CP8_ORDER=save bash build.sh
#   CP8_ORDER=replay bash build.sh
# Run with --warmup 1 or more to exclude first-pass numerical checks from timing.
if [[ ${CP8_ORDER:-} == replay ]]; then
    out="${1:-$root/build/libcp8_replay.so}"
    extra+=(-DCP8_REPLAY_ORDER)
elif [[ ${CP8_ORDER:-} == save ]]; then
    out="${1:-$root/build/libcp8_csa.so}"
    extra+=(-DCP8_PACK_OUT -DCP8_SAVE_ORDER)
elif [[ ${CP8_PACK_OUT:-0} == 1 ]]; then
    out="${1:-$root/build/libcp8_pack.so}"
    extra+=(-DCP8_PACK_OUT)
fi

if ! command -v "$aicc" >/dev/null; then
    echo "Set AICC to the Hygon DTK aicc compiler." >&2
    exit 1
fi
if [[ ! -f "$hytlass/include/hute/tensor.hpp" ]]; then
    echo "Set HYTLASS_ROOT to the pinned HYTLASS checkout (see README.md)." >&2
    exit 1
fi
mkdir -p -- "$(dirname -- "$out")"
tmp="$(mktemp "${out}.XXXXXX")"
trap 'rm -f -- "$tmp"' EXIT

"$aicc" "${extra[@]}" -x hip -O3 -std=c++20 -DNDEBUG -DHIP_ENABLE_WARP_SYNC_BUILTINS \
    -ffast-math --offload-arch=gfx936 -mcode-object-version=5 \
    -mllvm=-support-768-vgprs=true -mllvm=-disable-machine-sink \
    -mllvm=-disable-code-sink -mllvm=-amdgpu-enable-rewrite-partial-reg-uses=false \
    -mllvm=-allow-gvn-convergent-call=true -mllvm=-disallow-uniform-vmed3-combine=true \
    -mllvm=-hcu-pre-emit-load-store-opt=false -mllvm=-amdgpu-early-inline-all=true \
    -mllvm=-amdgpu-function-calls=false -fno-finite-math-only \
    --gpu-max-threads-per-block=256 -DFLASH_MLA_BF16_TYPE=1 -shared -fPIC \
    -I"$root/api/include" -I"$root/kernels" -I"$hytlass/include" \
    -I"$root/third_party/kerutils/include" "$root/api/launch.cu" -o "$tmp"

if [[ ${CP8_ORDER:-} == save ]]; then
    nm -D --defined-only "$tmp" | awk '$3 == "cp8_csa_pack" { found=1 } END {exit !found}'
elif [[ ${CP8_PACK_OUT:-0} == 1 ]]; then
    nm -D --defined-only "$tmp" | awk '$3 == "cp8_flash_pack" { found=1 } END {exit !found}'
elif ! nm -D --defined-only "$tmp" | awk '
    $3 == "flashmla_hcu_sparse_prefill" { public_api=1 }
    $3 == "scnet_sparse_prefill" { replay_api=1 }
    END { exit !(public_api && replay_api) }'; then
    echo "The compiler output lacks the FlashMLA public or replay C API symbol." >&2
    exit 1
fi
mv -- "$tmp" "$out"
printf '%s\n' "$out"
