#!/usr/bin/env bash
# Watches the running pair until something ends. Three things count: rank 0 exits, rank 1 exits, or the engine stops making progress.
# Then it saves a capture, stops both ranks and exits 1. Rank 0 has to be stopped when rank 1 dies: GPU kernels that wait for an RDMA flag
# have no timeout. Exit 0 means the stop was requested with stop-arcflash.sh.
#
# A rank that lost its partner exits with code 0, so any exit we did not ask for is a failure, whatever its code.
set -uo pipefail
# shellcheck source=../config.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)/config.sh"
# shellcheck source=nodes.sh
source "$af_dir/lib/nodes.sh"

af_load_config --no-pair >/dev/null
pair() { sed -n "s/^$1=//p" "$af_state/pair.txt" 2>/dev/null | tail -n 1; }
[[ -f "$af_state/pair.txt" ]] || die "no started pair on record"
AF_WORKER="$(pair worker)"
AF_SSH_OPTS="$(pair ssh_opts)"
name="$(pair container)"
run="$(pair run_dir)"
id="$(pair started)"
stall="$(pair stall)"; legacy="$(pair stall_legacy)"
why_file="$af_tmp/why"
: > "$why_file"

stopped_on_purpose() { [[ -e "$af_state/stop-requested" || "$(pair started)" != "$id" ]]; }

wait_rank0() { echo "rank 0 ended with code $(docker wait "$name" 2>/dev/null || echo unknown)" >> "$why_file"; }
# A dropped ssh connection is not a failure of the pair: if rank 1 is really gone, the stall rule or rank 0 notices.
wait_rank1() {
  local code
  while :; do
    code="$(af_ssh -t 86400 docker wait "$name" 2>/dev/null)"
    [[ ! "$code" =~ ^[0-9]+$ ]] || break
    if af_ssh docker version >/dev/null 2>&1; then
      af_ssh docker container inspect "$name" >/dev/null 2>&1 || { code=gone; break; }
    else
      warn "rank 1 cannot be reached, trying again"
    fi
    sleep "${ARCFLASH_POLL:-15}"
  done
  echo "rank 1 ended with code $code" >> "$why_file"
}

wait_rank0 & p0=$!
wait_rank1 & p1=$!
{ af_py "$af_dir/lib/af_sock.py" watch "$run/engine.sock" --stall "${stall:-60}" --legacy "${legacy:-900}" --period "${ARCFLASH_POLL:-10}" >> "$why_file"; } & p2=$!
# The waiting docker and ssh processes sit below these three jobs and would outlive them.
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "$c"; done; kill "$1" 2>/dev/null; }
trap 'for p in $p0 $p1 $p2; do kill_tree $p; done; af_cleanup' EXIT
trap 'exit 0' TERM INT
log "watching $name on both nodes (stall limit ${stall:-60} s with progress reports, ${legacy:-900} s without)"
wait -n "$p0" "$p1" "$p2"
sleep 1
if stopped_on_purpose; then
  log "the stop was requested"
  exit 0
fi
warn "$(paste -sd ';' "$why_file")"
bash "$af_dir/hang-capture.sh" "$af_archive/hang-$(date -u +%Y%m%dT%H%M%SZ)" || true
stopped_on_purpose && exit 0
bash "$af_root/stop-arcflash.sh" --now || warn "the stop was not complete"
exit 1
