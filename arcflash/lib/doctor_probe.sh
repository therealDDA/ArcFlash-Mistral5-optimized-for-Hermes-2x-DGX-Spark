#!/usr/bin/env bash
# Collects the facts for fleet-doctor.py from both nodes: "<rank> key=value" and "<rank> link|addr ..." lines. Reads only.
set -uo pipefail
# shellcheck source=../config.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)/config.sh"
# shellcheck source=nodes.sh
source "$af_dir/lib/nodes.sh"

af_doctor_node() {
  local q
  q="$(timeout 15 nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.current.graphics,clocks.max.graphics,clocks_throttle_reasons.active,persistence_mode --format=csv,noheader 2>/dev/null | head -n 1)"
  IFS=',' read -r t p c m r s <<< "$q"
  echo "gpu_temp=${t# }"; echo "gpu_power=${p# }"; echo "gpu_clock=${c# } of${m}"; echo "throttle=${r# }"; echo "persistence=${s# }"
  echo "os=$(sed -n 's/^PRETTY_NAME="\(.*\)"/\1/p' /etc/os-release 2>/dev/null)"
  echo "governor=$(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c | awk '{printf "%s%s x%s", (NR > 1 ? ", " : ""), $2, $1}')"
  echo "swap_gib=$(awk '$1 == "SwapTotal:" {printf "%.1f", $2 / 1048576}' /proc/meminfo)"
  echo "uptime_days=$(awk '{printf "%.1f", $1 / 86400}' /proc/uptime)"
  echo "oom_kills=$(awk '$1 == "oom_kill" {print $2}' /proc/vmstat)"
  echo "bash=$BASH_VERSION"
  echo "rsync=$(command -v rsync >/dev/null && echo yes || echo no)"
  echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"
}

af_load_config --no-pair >/dev/null
[[ -n "$AF_IMAGE" ]] || AF_IMAGE="$(bash "$af_dir/build.sh" --print-image)"
echo "0 want_engine=$(af_py "$af_dir/lib/af_dist.py" verify "$af_engine_dir" 2>/dev/null)"
for r in 0 1; do
  if [[ "$r" == 1 && -z "$AF_WORKER" ]]; then echo "1 error=AF_WORKER is not set"; continue; fi
  {
    af_call "$r" af_node_probe "$AF_IMAGE" "$AF_CONTAINER" "$af_engine_id" "$AF_PORT $AF_MASTER_PORT $AF_NCCL_PORT"
    af_call "$r" af_doctor_node
    af_call "$r" af_links_probe
    d="$AF_MODEL_DIR"; [[ "$r" == 0 ]] || d="$AF_WORKER_MODEL_DIR"
    if [[ -n "$d" ]]; then
      if [[ "$r" == 0 ]]; then python3 -I "$af_dir/lib/af_weights.py" fingerprint "$d"; else af_ssh -i python3 -I - fingerprint "$d" < "$af_dir/lib/af_weights.py"; fi \
        | sed 's/^/weights_/'
    fi
  } 2>"$af_tmp/err$r" | sed "s/^/$r /"
  [[ ! -s "$af_tmp/err$r" ]] || echo "$r error=$(tail -n 1 "$af_tmp/err$r")"
done
if [[ "${1:-}" == --container-test ]]; then
  for r in 0 1; do
    [[ "$r" == 0 || -n "$AF_WORKER" ]] || continue
    if af_on "$r" timeout 90 docker run --rm --gpus all --network none "$AF_IMAGE" nvidia-smi -L >/dev/null 2>&1; then echo "$r container_test=ok"; else echo "$r container_test=failed"; fi
  done
fi
