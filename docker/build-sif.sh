#!/usr/bin/env bash
set -euo pipefail
if (( $# != 2 )); then
    echo "Usage: $0 PINNED_BASE.sif NEW_IMAGE.sif" >&2
    exit 2
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
base=$(realpath -e "$1")
output=$(realpath -m "$2")
[[ ! -e "$output" ]] || { echo "Output already exists at $output" >&2; exit 2; }
if ! command -v apptainer >/dev/null; then
    if type module >/dev/null 2>&1; then module load apps/apptainer/1.3.4; fi
fi
python3 "$repo/scripts/verify_release.py" --base-sif "$base"
mkdir -p "$(dirname "$output")"
stage=$(mktemp -d "$(dirname "$output")/.ds41-builder.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
cp -a "$repo/runtime/ds41" "$stage/ds41"
cp -a "$repo/python/sglang" "$stage/sglang"
ln -s "$base" "$stage/base.sif"
sed 's|@BASE_SIF@|base.sif|' "$repo/docker/Apptainer.def.in" > "$stage/Apptainer.def"
(
    cd "$stage"
    apptainer build "$stage/image.sif" Apptainer.def
)
mv -n -- "$stage/image.sif" "$output"
[[ ! -e "$stage/image.sif" ]] || { echo "Output was created concurrently" >&2; exit 2; }
(cd "$(dirname "$output")" && sha256sum "$(basename "$output")" > "$(basename "$output").sha256")

