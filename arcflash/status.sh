#!/usr/bin/env bash
# Shows what is running: containers of both ranks with their labels, HTTP, engine counters, free memory, watchdog. Reads only.
set -uo pipefail
# shellcheck source=config.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/config.sh"
# shellcheck source=lib/nodes.sh
source "$af_dir/lib/nodes.sh"
case "${1:-}" in -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;; esac

af_load_config --lenient --no-pair >/dev/null
pair() { sed -n "s/^$1=//p" "$af_state/pair.txt" 2>/dev/null | tail -n 1; }
if [[ -f "$af_state/pair.txt" ]]; then
  AF_WORKER="$(pair worker)"; AF_SSH_OPTS="$(pair ssh_opts)"; AF_CONTAINER="$(pair container)"; AF_RUN_DIR="$(pair run_dir)"; AF_PORT="$(pair http_port)"
  echo "started   $(pair started), preset $(pair profile), engine $(pair engine), environment $(pair env | cut -c1-12)"
else
  echo "started   no pair on record"
fi
up=0 lost=0
fmt='{{.State.Status}} {{.State.ExitCode}}, engine {{index .Config.Labels "arcflash.engine"}}, environment {{index .Config.Labels "arcflash.env"}}'
for r in 0 1; do
  if [[ "$r" == 1 && -z "$AF_WORKER" ]]; then echo "rank 1    AF_WORKER is not set"; continue; fi
  s="$(af_on "$r" docker inspect -f "$fmt" "$AF_CONTAINER" 2>"$af_tmp/err")"
  [[ "$s" == running* ]] && up=$((up + 1))
  if [[ -z "$s" ]]; then
    if grep -qi 'no such' "$af_tmp/err"; then s="no container"; else s="$(tail -n 1 "$af_tmp/err")"; fi
  fi
  if [[ "$s" == running* ]]; then
    s="${s/ 0,/,}"
  elif [[ "$s" =~ ^([a-z]+)\ ([0-9]+)(,.*) ]]; then
    lost=1
    s="${BASH_REMATCH[1]} with code ${BASH_REMATCH[2]}$(af_exit_note "${BASH_REMATCH[2]}")${BASH_REMATCH[3]}"
  fi
  read -r free _ < <(af_call "$r" af_free_gib 2>/dev/null)
  echo "rank $r    $(sed -E 's/([0-9a-f]{12})[0-9a-f]{52}/\1/g' <<< "$s"), ${free:-?} GiB free"
done
if h="$(af_py "$af_dir/lib/af_sock.py" health "$AF_RUN_DIR/engine.sock")"; then
  echo "engine    $(tr -d '\n ' <<< "$h" | cut -c1-600)"
else
  echo "engine    no answer on its socket"
fi
host="$AF_HOST"; [[ "$host" != 0.0.0.0 && "$host" != "::" ]] || host=127.0.0.1
if curl -fsS --noproxy '*' --max-time 3 "http://$host:$AF_PORT/health" >/dev/null 2>&1; then echo "http      up on port $AF_PORT"; else echo "http      no answer on port $AF_PORT"; fi
if pgrep -f "$af_dir/lib/watch.sh" >/dev/null 2>&1; then echo "watchdog  running"; else echo "watchdog  not running"; fi
if [[ "$lost" == 1 || "$up" == 1 ]]; then echo "One rank cannot go on without the other. ./start-arcflash.sh starts both again, arcflash/hang-capture.sh first keeps what they said."; fi
[[ "$up" == 2 ]]
