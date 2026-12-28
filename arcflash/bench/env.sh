#!/usr/bin/env bash
# What the benchmark needs from the launcher's settings and from the second node.
#
#   env.sh plan [NAME=value...]   the resolved settings as JSON, contacts nothing
#   env.sh sample                 one line per node and second until stdin or stdout is closed, see bench/metrics.py. Reads only
#   env.sh capture FOLDER         both logs and the state of both nodes, through hang-capture.sh
set -uo pipefail
# shellcheck source=../config.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)/config.sh"
# shellcheck source=../lib/nodes.sh
source "$af_dir/lib/nodes.sh"

# Runs on each node. A node in trouble answers nvidia-smi slowly, so every call has a limit.
af_bench_sample() {
  local rank="$1" end=$((SECONDS + $2)) mem gpu n
  while [ "$SECONDS" -lt "$end" ]; do
    mem="$(awk '$1 == "MemAvailable:" {print $2; exit}' "${ARCFLASH_MEMINFO:-/proc/meminfo}")"
    gpu="$(timeout 5 nvidia-smi --query-gpu=temperature.gpu,clocks.current.graphics,utilization.gpu,power.draw,clocks_throttle_reasons.active \
             --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' | tr ',' ' ')"
    n="$(timeout 5 nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')"
    echo "$rank ${mem:-x} ${gpu:-x x x x 0x0} ${n:-x}" || return 0
    sleep 1
  done
}

case "${1:-}" in
  plan)
    shift
    af_load_config --no-pair "$@"
    python3 -I - "$af_plan" "$af_registry" "$af_engine_dir" "$af_engine_id" "$af_state" "$af_config_rc" <<'PY'
import json, sys
plan, registry, engine_dir, engine_id, state, rc = sys.argv[1:]
with open(plan, encoding="utf-8", errors="surrogateescape") as f:
    d = json.load(f)
json.dump({"registry": registry, "engine_dir": engine_dir, "engine_id": engine_id, "state": state, "ok": rc == "0", "errors": d.get("errors", []),
           "settings": {k: v["value"] for k, v in d["settings"].items()}, "knobs": {k: v["value"] for k, v in d["knobs"].items()}}, sys.stdout)
PY
    ;;
  sample)
    af_load_config --no-pair
    pair() { sed -n "s/^$1=//p" "$af_state/pair.txt" 2>/dev/null | tail -n 1; }
    v="$(pair worker)"; AF_WORKER="${v:-$AF_WORKER}"
    v="$(pair ssh_opts)"; AF_SSH_OPTS="${v:-$AF_SSH_OPTS}"
    AF_SSH_TIMEOUT=43200
    trap 'kill $(jobs -p) 2>/dev/null' EXIT
    trap 'exit 0' TERM INT
    af_call 0 af_bench_sample 0 43200 &
    af_call 1 af_bench_sample 1 43200 &
    wait
    ;;
  capture) exec "$af_dir/hang-capture.sh" "${2:?folder}" ;;
  *) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 2 ;;
esac
