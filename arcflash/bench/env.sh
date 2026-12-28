#!/usr/bin/env bash
# What the benchmark needs from the launcher's settings and from the second node.
#
#   env.sh plan [NAME=value...]   the resolved settings as JSON, contacts nothing
#   env.sh sample                 one line per node and second until stdin or stdout is closed, see bench/metrics.py. Reads only
#   env.sh capture FOLDER         both logs and the state of both nodes, through hang-capture.sh
#   env.sh ended                  how each rank stands: rank, status, exit code and what the code says
#   env.sh kill                   kills both engines at once, for the stop check of ab.py
#   env.sh files WHAT DIR [N RANK BEFORE]   session files of the stop check, see af_bench_files below. DIR has to be called sessions-check
#   env.sh said                   what both engines said about session files since they started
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

# af_bench_files RANK WHAT DIR [N BEFORE]
#   list   "files RANK COUNT BYTES UNFINISHED"      cut   shortens the Nth largest data file from before that second by half, as after a crash
#   drop   removes the files                        flip  changes 64 bytes in the middle of it
af_bench_files() {
  local rank="$1" what="$2" dir="$3" f size
  case "$dir" in "~/"*) dir="$HOME/${dir#"~/"}" ;; esac
  [ "${dir##*/}" = sessions-check ] || { echo "refused $rank not a folder of the stop check: $dir"; return 2; }
  [ -d "$dir" ] || { echo "files $rank 0 0 0"; return 0; }
  case "$what" in
    list) find "$dir" -type f \( -name '*.afs' -o -name '*.afc' -o -path '*/tmp/*' \) -printf '%s %P\n' |
            awk -v r="$rank" '$2 ~ /(^|\/)tmp\// {left++; next} {n++; b += $1} END {printf "files %s %d %.0f %d\n", r, n, b, left}' ;;
    drop) find "$dir" -type f -delete; echo "files $rank 0 0 0" ;;
    cut|flip)
      f="$(find "$dir" -type f -path '*/seg/*' -name '*.afs' ${5:+-not -newermt "@$5"} -printf '%s %p\n' | sort -rn | sed -n "${4:-1}s/^[0-9]* //p")"
      [ -n "$f" ] || { echo "$what $rank none"; return 0; }
      size="$(stat -c %s "$f")"
      if [ "$what" = cut ]; then truncate -s $((size / 2)) "$f"
      else head -c 64 "$f" | tr '\000-\377' '\001-\377\000' | dd of="$f" bs=1 seek=$((size / 2)) conv=notrunc 2>/dev/null; fi
      echo "$what $rank ${f#"$dir"/} $size" ;;
  esac
}

# af_bench_kill NAME   kills our own container, never one without our label
af_bench_kill() {
  local label
  label="$(docker inspect -f '{{index .Config.Labels "arcflash.engine"}}' "$1" 2>/dev/null)"
  [ -n "$label" ] && [ "$label" != "<no value>" ] || { echo "$1 is not ours"; return 3; }
  docker kill "$1" > /dev/null 2>&1
}

# The record of the running pair wins over local.sh.
af_bench_pair() {
  local v
  pair() { sed -n "s/^$1=//p" "$af_state/pair.txt" 2>/dev/null | tail -n 1; }
  v="$(pair worker)"; AF_WORKER="${v:-$AF_WORKER}"
  v="$(pair ssh_opts)"; AF_SSH_OPTS="${v:-$AF_SSH_OPTS}"
  v="$(pair container)"; AF_CONTAINER="${v:-$AF_CONTAINER}"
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
    af_bench_pair
    AF_SSH_TIMEOUT=43200
    trap 'kill $(jobs -p) 2>/dev/null' EXIT
    trap 'exit 0' TERM INT
    af_call 0 af_bench_sample 0 43200 &
    af_call 1 af_bench_sample 1 43200 &
    wait
    ;;
  capture) exec "$af_dir/hang-capture.sh" "${2:?folder}" ;;
  ended)
    af_load_config --lenient --no-pair > /dev/null
    af_bench_pair
    for r in 0 1; do
      s="$(af_on "$r" docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' "$AF_CONTAINER" 2>/dev/null)" || s="unknown x"
      echo "$r $s$(af_exit_note "${s#* }")"
    done
    ;;
  kill)
    af_load_config --lenient --no-pair > /dev/null
    af_bench_pair
    af_call 1 af_bench_kill "$AF_CONTAINER" &
    af_call 0 af_bench_kill "$AF_CONTAINER"
    wait
    ;;
  files)
    af_load_config --lenient --no-pair > /dev/null
    af_bench_pair
    dir="${3:?folder}"
    [[ "$dir" != "$HOME"/* ]] || dir="~/${dir#"$HOME"/}"       # the home of the worker can be elsewhere
    for r in 0 1; do
      [[ -z "${5:-}" || "$5" == "$r" ]] || continue
      af_call "$r" af_bench_files "$r" "${2:?what}" "$dir" "${4:-1}" "${6:-}"
    done
    ;;
  said)
    af_load_config --lenient --no-pair > /dev/null
    af_bench_pair
    for r in 0 1; do af_on "$r" docker logs "$AF_CONTAINER" 2>&1 | grep -E '^\[session\]|^\[daemon\] Not stopped' | sed "s/^/$r /"; done
    ;;
  *) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 2 ;;
esac
