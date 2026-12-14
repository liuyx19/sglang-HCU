#!/usr/bin/env bash
set -euo pipefail
if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 {p|d|pdroute} [deploy.env]" >&2
    exit 2
fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
role=$1
config=${2:-"$here/deploy.env"}
[[ -r "$config" ]] || { echo "Missing $config" >&2; exit 2; }
set -a
source "$config"
set +a
image=${IMAGE:-"$here/sglang_0.5.18_X449E_pd.sif"}
: "${image:?Set IMAGE to the X449E runtime}" "${RUNTIME_BASE:?}" "${P_IP:?}" "${D_IP:?}"
router_ip=${ROUTER_IP:-$P_IP}
router_port=${ROUTER_PORT:-15888}
bootstrap=${BOOTSTRAP_PORT:-9998}
p_port=${P_PORT:-31000}
d_port=${D_PORT:-31000}
case "$role" in
    p)
        args=(--router-ip "$router_ip" --router-port "$router_port" --host-ip "$P_IP" --interface "${P_INTERFACE:-eno1}" --hcas "${P_HCAS:?}"
              --port "$p_port" --bootstrap-port "$bootstrap")
        if [[ -n ${P_TOKENIZER_CPUS:-} ]]; then args+=(--tokenizer-cpus "$P_TOKENIZER_CPUS"); fi ;;
    d)
        args=(--router-ip "$router_ip" --router-port "$router_port" --host-ip "$D_IP" --interface "${D_INTERFACE:-eno1}" --hcas "${D_HCAS:?}"
              --port "$d_port" --bootstrap-port "$bootstrap")
        if [[ -n ${D_TOKENIZER_CPUS:-} ]]; then args+=(--tokenizer-cpus "$D_TOKENIZER_CPUS"); fi ;;
    pdroute)
        args=(--prefill "http://$P_IP:$p_port" --decode "http://$D_IP:$d_port"
              --host "${ROUTER_HOST:-0.0.0.0}" --port "${ROUTER_PORT:-15888}" --bootstrap-port "$bootstrap"
              -- --policy round_robin --request-timeout-secs 7200 --prometheus-port "${METRICS_PORT:-9001}") ;;
    *) echo "Unknown role $role" >&2; exit 2 ;;
esac
if [[ ${DRY_RUN:-0} == 1 ]]; then args=(--dry-run "${args[@]}"); fi
exec bash "$here/run-sif.sh" "$image" "$role" "$RUNTIME_BASE/$role" "${args[@]}"

