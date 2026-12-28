#!/usr/bin/env bash
# Collects everything needed to understand a stalled or crashed pair, from both nodes at the same time, into one folder.
# It reads only. The one thing it sends to the engine is SIGUSR2, and only when AF_OP_RING=1 is set for the running engine.
# Based on hang-capture.sh of ArcFlash-DSV41 and pico-dgx-ds4, see CREDITS.md.
#
# Usage: arcflash/hang-capture.sh [folder]
set -uo pipefail
# shellcheck source=config.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/config.sh"
# shellcheck source=lib/nodes.sh
source "$af_dir/lib/nodes.sh"
case "${1:-}" in -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;; esac

# Runs on each node. Every step has its own limit, because a node in trouble answers slowly. Sections start with "@@ name".
af_capture_node() {
  local name="$1" pid t a b d dir line rest
  sec() { echo; echo "@@ $1"; shift; timeout -k 2 10 "$@" 2>&1; }
  pid="$(timeout 5 docker inspect -f '{{.State.Pid}}' "$name" 2>/dev/null)"
  sec date date -u '+%Y-%m-%dT%H:%M:%SZ'
  sec containers docker ps -a --format '{{.Names}} | {{.Status}} | {{.Image}}'
  sec inspect docker inspect -f 'state={{json .State}} labels={{json .Config.Labels}} args={{json .Args}}' "$name"
  sec memory grep -E '^(MemTotal|MemFree|MemAvailable|Cached|Mlocked|SwapFree):' /proc/meminfo
  sec pressure cat /proc/pressure/memory /proc/pressure/cpu
  sec gpu nvidia-smi --query-gpu=name,driver_version,utilization.gpu,power.draw,temperature.gpu,clocks.current.graphics,clocks_throttle_reasons.active --format=csv
  sec gpu_full nvidia-smi -q
  if [ -n "$pid" ] && [ "$pid" -gt 0 ] 2>/dev/null; then
    # With --init the container's first process is tini, the engine is its child.
    t="$(cat "/proc/$pid/task/$pid/children" 2>/dev/null | awk '{print $1}')"
    [ -z "$t" ] || pid="$t"
    sec process cat "/proc/$pid/status"
    snap() {
      for t in /proc/"$pid"/task/*; do
        line="$(cat "$t/stat" 2>/dev/null)" || continue
        rest="${line#*) }"
        # shellcheck disable=SC2086
        set -- $rest
        echo "${t##*/} $(( ${12} + ${13} ))"
      done | sort
    }
    a="$(snap)"; sleep 2; b="$(snap)"
    echo; echo "@@ threads (CPU ticks in 2 s, name, wait channel, system call)"
    join <(echo "$a") <(echo "$b") | awk '{print $3 - $2, $1}' | sort -rn | head -n 12 | while read -r d t; do
      echo "$d $t $(cat "/proc/$pid/task/$t/comm" 2>/dev/null) $(cat "/proc/$pid/task/$t/wchan" 2>/dev/null) $(cut -d' ' -f1 "/proc/$pid/task/$t/syscall" 2>/dev/null)"
    done
  else
    echo; echo "@@ process"; echo "the container is not running"
  fi
  for t in 1 2; do
    echo; echo "@@ rdma_$t"
    for dir in /sys/class/infiniband/*/ports/1; do
      [ -d "$dir" ] || continue
      echo "$dir $(cat "$dir/state" 2>/dev/null) $(cat "$dir/rate" 2>/dev/null)"
      for d in "$dir"/counters/* "$dir"/hw_counters/*; do
        [ ! -f "$d" ] || echo "$dir ${d##*/} $(timeout 2 cat "$d" 2>/dev/null)"
      done
    done
    sleep 1
  done
  sec sockets ss -tnpi "( sport = :$2 or dport = :$2 or sport = :$3 or dport = :$3 )"
  sec kernel bash -c 'dmesg 2>/dev/null | tail -n 200 || journalctl -k --no-pager -n 200'
  sec guard bash -c 'tail -n 60 "$HOME/.cache/arcflash-m5/memguard.txt"'
  if [ "$4" = 1 ]; then docker kill -s USR2 "$name" >/dev/null 2>&1; sleep 1; fi    # prints the command ring into the log below
  echo; echo "@@ log"
  timeout 20 docker logs --tail 2000 "$name" 2>&1
}

af_load_config --lenient --no-pair >/dev/null
af_pair_file="$af_state/pair.txt"
pair() { sed -n "s/^$1=//p" "$af_pair_file" 2>/dev/null | tail -n 1; }
v="$(pair worker)"; AF_WORKER="${v:-$AF_WORKER}"
v="$(pair ssh_opts)"; AF_SSH_OPTS="${v:-$AF_SSH_OPTS}"
v="$(pair container)"; name="${v:-$AF_CONTAINER}"
v="$(pair run_dir)"; run="${v:-$AF_RUN_DIR}"
out="${1:-$af_archive/hang-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$out" || exit 1

ring=0
[[ $'\n'"$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$name" 2>/dev/null)"$'\n' != *$'\n'AF_OP_RING=1$'\n'* ]] || ring=1
af_call 0 af_capture_node "$name" "$AF_MASTER_PORT" "$AF_NCCL_PORT" "$ring" > "$out/rank0.txt" 2>&1 &
if [[ -n "$AF_WORKER" ]]; then
  af_call 1 af_capture_node "$name" "$AF_MASTER_PORT" "$AF_NCCL_PORT" "$ring" > "$out/rank1.txt" 2>&1 &
fi
af_py "$af_dir/lib/af_sock.py" health "$run/engine.sock" > "$out/health.txt" 2>&1 || echo "no health answer" > "$out/health.txt"
wait
tail -n 60 "$af_state/memguard.txt" > "$out/memguard0.txt" 2>/dev/null
tail -n 200 "$run/http.txt" > "$out/http.txt" 2>/dev/null
[[ ! -f "$af_state/boot.json" ]] || cp -f "$af_state/boot.json" "$out/boot.json"

{
  echo "captured $(af_now_iso)"
  for r in 0 1; do
    f="$out/rank$r.txt"
    [[ -s "$f" ]] || { echo "rank $r: nothing collected"; continue; }
    s="$(sed -n 's/^state=\({.*}\) labels=.*/\1/p' "$f" | grep -o '"Status":"[a-z]*"\|"ExitCode":[0-9]*' | paste -sd ' ' -)"
    echo "rank $r: $s$(af_exit_note "${s##*:}")"
    echo "rank $r busiest thread: $(awk '/^@@ threads/ {p = 1; next} /^@@/ {p = 0} p && NF {print; exit}' "$f")"
    echo "rank $r last engine line: $(grep -v '^\[af-ring\]' "$f" | tail -n 1 | cut -c1-200)"
  done
  [[ "$ring" != 1 ]] || { echo "commands between the ranks:"; af_py "$af_dir/lib/op_ring.py" "$out/rank0.txt" "$out/rank1.txt" 2>&1; }
} > "$out/summary.txt"
cat "$out/summary.txt"
echo "saved in $out"
