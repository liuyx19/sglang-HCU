#!/usr/bin/env bash
set -euo pipefail
umask 077
if (( $# < 3 )); then
    echo "Usage: $0 IMAGE {p|d|pdroute|verify|version} RUNTIME_DIR [arguments...]" >&2
    exit 2
fi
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
if [[ -n "${X449F_SOURCE:-}" ]]; then
    src=$(realpath -e "$X449F_SOURCE")
    [[ -f "$src/runtime/ds41/manifest.json" && -f "$src/python/sglang/__init__.py" ]] ||
        { echo "Incomplete X449F checkout" >&2; exit 2; }
    [[ -f "$src/python/sglang/srt/rust_extensions/_server.cpython-310-x86_64-linux-gnu.so" ]] ||
        { echo "Run deploy/fetch.py with --source to install the native files" >&2; exit 2; }
    binds+=(--bind "$src/runtime/ds41:/opt/ds41:ro"
            --bind "$src/python/sglang:/usr/local/lib/python3.10/dist-packages/sglang:ro")
fi
for dev in /dev/kfd /dev/dri /dev/infiniband /dev/shm /run/udev; do
    if [[ -e "$dev" ]]; then binds+=(--bind "$dev:$dev"); fi
done
if [[ "$role" == p || "$role" == d ]]; then
    devices=$(printenv HIP_VISIBLE_DEVICES || printenv ROCR_VISIBLE_DEVICES || printenv CUDA_VISIBLE_DEVICES || echo 0,1,2,3,4,5,6,7)
    export APPTAINERENV_HIP_VISIBLE_DEVICES="$devices" APPTAINERENV_CUDA_VISIBLE_DEVICES="$devices"
fi
cd "$runtime"
exec apptainer exec --pwd /run/ds41 --cleanenv --containall --no-mount hostfs,bind-paths \
    "${binds[@]}" "$image" python3 /opt/ds41/bin/entrypoint.py "$role" "$@"
