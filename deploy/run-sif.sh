#!/usr/bin/env bash
set -euo pipefail
if (( $# < 3 )); then
    echo "Usage: $0 IMAGE {p|d|pdroute|verify|version} RUNTIME_DIR [arguments...]" >&2
    exit 2
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
image=$(readlink -f "$1")
role=$2
runtime=$3
shift 3
if ! command -v apptainer >/dev/null; then
    if type module >/dev/null 2>&1; then module load apps/apptainer/1.3.4; fi
fi
command -v apptainer >/dev/null || { echo 'Apptainer is required' >&2; exit 2; }
[[ -f "$image" || -d "$image" ]] || { echo "Image not found at $image" >&2; exit 2; }
mkdir -p "$runtime"/{experiment,home,cache,tmp}
runtime=$(readlink -f "$runtime")
binds=(--bind "$runtime:/run/ds41" --bind "$runtime/experiment:/experiment"
       --bind "$runtime/home:/pd-home" --bind "$runtime/cache:/pd-cache" --bind "$runtime/tmp:/pd-tmp")
if [[ ${DS41_EMBEDDED:-0} != 1 ]]; then
    binds+=(--bind "$repo/runtime/ds41:/opt/ds41:ro")
fi
if [[ $role == p || $role == d || ${DS41_VERIFY_MODEL:-0} == 1 || ( $role == pdroute && -n ${MODEL_DIR:-} ) ]]; then
    : "${MODEL_DIR:?Set MODEL_DIR to the matching existing checkpoint}"
    model=$(readlink -f "$MODEL_DIR")
    [[ -r "$model/config.json" ]] || { echo "Model config missing at $model" >&2; exit 2; }
    binds+=(--bind "$model:/models/ds41:ro")
fi
if [[ -d /opt/hyhal ]]; then
    host_hyhal=$(readlink -f /opt/hyhal)
    binds+=(--bind "$host_hyhal:/opt/hyhal:ro" --bind "$host_hyhal:/usr/local/hyhal:ro")
elif [[ -d /usr/local/hyhal ]]; then
    host_hyhal=$(readlink -f /usr/local/hyhal)
    binds+=(--bind "$host_hyhal:/opt/hyhal:ro" --bind "$host_hyhal:/usr/local/hyhal:ro")
fi
unset APPTAINER_BIND APPTAINER_BINDPATH SINGULARITY_BIND SINGULARITY_BINDPATH
cd "$runtime"
exec apptainer exec --pwd /run/ds41 --rocm --cleanenv --no-home --no-mount hostfs     --env "DS41_FUSION_PROOF=${DS41_FUSION_PROOF:-0}" "${binds[@]}" "$image"     python3 /opt/ds41/bin/entrypoint.py "$role" "$@"

