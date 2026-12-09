#!/usr/bin/env bash
# Submit inside your existing two-node allocation. Each role stays in the foreground.
set -euo pipefail
if (( $# != 3 )); then
    echo "Usage: $0 P_NODE D_NODE DEPLOY_ENV" >&2
    exit 2
fi
: "${SLURM_JOB_ID:?Join an existing allocation with two nodes and 8 DCUs each}"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
p=$1
d=$2
config=$(realpath -e "$3")
step=(srun --overlap --jobid="$SLURM_JOB_ID" -N1 -n1 --cpu-bind=none)
"${step[@]}" -w "$p" --gres=dcu:8 --cpus-per-task="${P_CPUS_PER_TASK:-128}" bash "$here/launch.sh" p "$config" &
prefill_pid=$!
"${step[@]}" -w "$d" --gres=dcu:8 --cpus-per-task="${D_CPUS_PER_TASK:-128}" bash "$here/launch.sh" d "$config" &
decode_pid=$!
"${step[@]}" -w "$p" --gres=none --cpus-per-task="${ROUTER_CPUS_PER_TASK:-2}" bash "$here/launch.sh" pdroute "$config" &
router_pid=$!
cleanup() { kill "$prefill_pid" "$decode_pid" "$router_pid" 2>/dev/null || true; }
trap cleanup EXIT
wait -n "$prefill_pid" "$decode_pid" "$router_pid"

