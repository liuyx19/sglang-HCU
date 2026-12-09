#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "Usage: bash $0 OUTPUT.sif" >&2
    exit 2
fi

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
image=${HCU_DTK_IMAGE:-harbor.sourcefind.cn:5443/hcu/admin/base/sglang:0.5.18-ubuntu22.04-dtk26041-py3.10}
image=${image#docker://}
[[ $image =~ ^[[:alnum:]][[:alnum:]./_:@-]+$ ]] || { echo "Invalid HCU_DTK_IMAGE" >&2; exit 2; }
output=$(realpath -m -- "$1")
[[ ! -e $output && ! -e $output.sha256 ]] || { echo "Output already exists: $output" >&2; exit 2; }

if ! command -v apptainer >/dev/null && type module >/dev/null 2>&1; then
    module load apps/apptainer/1.3.4
fi
command -v apptainer >/dev/null || { echo "Apptainer is required" >&2; exit 2; }
git -C "$repo" submodule update --init --recursive

mkdir -p -- "$(dirname "$output")"
stage=$(mktemp -d "$(dirname "$output")/.ds41-builder.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT

mkdir -p "$stage/source" "$stage/vendor-wheel"
tar -C "$repo" --exclude=.git --exclude=__pycache__ -cf - \
    docker kernels python runtime scripts vendor release.json | tar -C "$stage/source" -xf -
for package in megamoe flash_mla; do
    if [[ $package == megamoe ]]; then
        wheel=${HCU_MEGAMOE_WHEEL:-}
    else
        wheel=${HCU_FLASHMLA_WHEEL:-}
    fi
    [[ -n $wheel ]] || continue
    name=$(basename -- "$wheel")
    [[ $name == "$package"-*.whl && -r $wheel ]] || {
        echo "Provide a readable $package wheel: $wheel" >&2
        exit 2
    }
    cp -- "$wheel" "$stage/vendor-wheel/"
done
sed "s|@DTK_IMAGE@|$image|" "$repo/docker/Apptainer.def.in" > "$stage/Apptainer.def"
(
    cd "$stage"
    build_args=()
    if (( EUID != 0 )); then
        build_args+=(--fakeroot)
    fi
    apptainer build "${build_args[@]}" "$stage/image.sif" Apptainer.def
)
mv -n -- "$stage/image.sif" "$output"
[[ ! -e "$stage/image.sif" ]] || { echo "Output was created concurrently" >&2; exit 2; }
(cd "$(dirname "$output")" && sha256sum "$(basename "$output")" > "$(basename "$output").sha256")

