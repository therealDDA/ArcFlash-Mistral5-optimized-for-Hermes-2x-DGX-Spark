#!/usr/bin/env bash
# Swaps the model behind the shared port: ArcFlash, or the other model that arcflash/local.sh describes (AF_OTHER_...).
#
#   arcflash/swap.sh mistral          the other model leaves, ArcFlash starts with the preset of local.sh
#   arcflash/swap.sh other            the way back. The name in AF_OTHER_NAME works too
#   arcflash/swap.sh status           what answers, what runs on both nodes, how the last swap ended
#
#   --dry-run         run all checks, show the steps, change nothing
#   --drain SECONDS   wait this long for requests in flight (60). If some are left then, nothing is touched
#   --force           cut them off instead. Also replaces a model that runs but does not answer
#   --ignore-busy     go on although AF_OTHER_BUSY or a running arcflash/bench/ab.py says that the model is needed. --force does not do that
#
# Everything is checked before the running model is touched. From its stop on, the swap runs on its own: a closed terminal or Ctrl-C only
# ends the display. When the new model does not start or does not answer, the old one is started again. Weights are never moved or deleted,
# and what starts at boot does not change.
#
# Exit codes: 0 the wanted model serves, 2 refused and nothing touched, 10 failed and the old model serves again, 20 failed and NO model
# serves (the commands to run by hand are printed, also by status). status: 0 a model serves, 1 none does.
set -uo pipefail
# shellcheck source=config.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/config.sh"
# shellcheck source=lib/nodes.sh
source "$af_dir/lib/nodes.sh"

sw_record="$af_state/swap.json"
sw_log="$af_state/swap.txt"
sw_from=none sw_to=""             # arc, other or none
sw_poll="${ARCFLASH_POLL:-5}"

refuse() { warn "$*"; log "refused, nothing was touched"; exit 2; }
sw_put() { af_py "$af_dir/lib/af_swap.py" put "$sw_record" "$@"; }
sw_get() { af_py "$af_dir/lib/af_swap.py" get "$sw_record" "$1"; }
sw_name() { case "$1" in arc) echo mistral ;; other) echo "$AF_OTHER_NAME" ;; *) echo nothing ;; esac; }
sw_id() { if [[ "$1" == arc ]]; then echo "$AF_MODEL_NAME"; else echo "$AF_OTHER_MODEL_ID"; fi; }
sw_health() { if [[ "$1" == arc ]]; then echo "$sw_url/health"; else echo "$AF_OTHER_HEALTH"; fi; }
sw_boxes() { if [[ "$1" == arc ]]; then echo "$AF_CONTAINER"; else echo "$AF_OTHER_CONTAINERS"; fi; }

# af_swap.py with the key of the API, which no other command gets to see.
sw_ask() {
  local k
  k="$(af_py "$af_dir/lib/af_config.py" peek --name API_KEY --cli "$af_tmp/cli" --env "$af_tmp/env" --local "$af_tmp/local")"
  [[ -n "$k" ]] || k="$(af_py "$af_dir/lib/af_config.py" peek --name NC_API_KEY --cli "$af_tmp/cli" --env "$af_tmp/env" --local "$af_tmp/local")"
  ( if [[ -n "$k" ]]; then export API_KEY="$k"; fi; af_py "$af_dir/lib/af_swap.py" "$@" )
}

# What the port says: who (arc, other, unknown or none), up, models, busy, served, health
sw_look() {
  local key val health
  for health in "$sw_url/health" "$AF_OTHER_HEALTH"; do
    up=0 models="" busy=unknown served="" health_text="" who=none
    while IFS='=' read -r key val; do
      case "$key" in up) up="$val" ;; models) models="$val" ;; busy) busy="$val" ;; served) served="$val" ;; health) health_text="$val" ;; esac
    done < <(sw_ask look "$sw_url" "$health")
    [[ -n "$models" ]] || return 0
    who=unknown
    if [[ " $models " == *" $AF_MODEL_NAME "* ]]; then who=arc; return 0; fi
    [[ -z "$AF_OTHER_MODEL_ID" || " $models " != *" $AF_OTHER_MODEL_ID "* ]] || who=other
    [[ "$who" == other && "$health" != "$AF_OTHER_HEALTH" ]] || return 0      # once more with its own health address
  done
}

# sw_running MODEL   its running containers, one line each. Status 2 when a node cannot be asked
sw_running() {
  local r c got rc=0
  for r in 0 1; do
    if ! got="$(af_on "$r" docker ps --format '{{.Names}}' 2>"$af_tmp/ps.err")"; then
      echo "$(af_node_name "$r") cannot be asked: $(tail -n 1 "$af_tmp/ps.err")"
      rc=2
      continue
    fi
    for c in $(sw_boxes "$1"); do
      if grep -qxF -- "$c" <<< "$got"; then echo "rank $r: $c"; fi
    done
  done
  return "$rc"
}

# Whether containers of a model run on both nodes
sw_whole() { [[ "$(sw_running "$1" 2>/dev/null | grep -o '^rank [01]:' | sort -u | wc -l)" == 2 ]]; }

# ----------------------------------------------------------------------------------------------------------------------
# Runs on a node
# ----------------------------------------------------------------------------------------------------------------------
# sw_spills size|clear   The prefix files of the other engines do not fit another build. Only these two folders of this user, only when they
# are plain folders in their own place, and never their dotfiles.
sw_spills() {
  local home d p mib
  home="$(cd -P -- "${HOME:-/nonexistent}" 2>/dev/null && pwd)" && [ -n "$home" ] && [ "$home" != / ] || { echo "no home folder"; return 1; }
  for d in tensorfold-spill dsv41-tensorfold-spill; do
    p="$home/.cache/$d"
    if [ ! -e "$p" ] && [ ! -L "$p" ]; then echo "$d: absent"; continue; fi
    if [ -L "$p" ] || [ ! -d "$p" ] || [ "$(readlink -f -- "$p")" != "$home/.cache/$d" ]; then echo "$d: left alone, it is not a plain folder in ~/.cache"; continue; fi
    mib="$(du -sm -- "$p" 2>/dev/null | cut -f1)"
    if [ "$1" != clear ]; then echo "$d: ${mib:-?} MiB"; continue; fi
    find "$home/.cache/$d" -mindepth 1 -maxdepth 1 ! -name '.*' -exec rm -rf --one-file-system -- {} + 2>/dev/null
    if [ -n "$(find "$home/.cache/$d" -mindepth 1 -maxdepth 1 ! -name '.*' 2>/dev/null | head -n 1)" ]; then
      echo "$d: NOT CLEARED, something in it belongs to another user"
    else
      echo "$d: cleared, it had ${mib:-?} MiB"
    fi
  done
}
sw_mem_percent() { awk '$1 == "MemTotal:" {t = $2} $1 == "MemAvailable:" {a = $2} END {if (t) printf "%d", 100 * a / t}' "${ARCFLASH_MEMINFO:-/proc/meminfo}"; }

sw_clear_spills() {
  local r line
  for r in 0 1; do
    while IFS= read -r line; do log "spill files, rank $r, $line"; done < <(af_call "$r" sw_spills clear 2>&1)
  done
}
sw_tell_spills() {
  log "the swap deletes the saved sessions in ~/.cache/tensorfold-spill and ~/.cache/dsv41-tensorfold-spill:" \
    "$(for r in 0 1; do echo "rank $r $(af_call "$r" sw_spills size 2>&1 | paste -sd ',' - | sed 's/,/, /g')"; done | paste -sd ';' - | sed 's/;/; /g')"
}

# ----------------------------------------------------------------------------------------------------------------------
# Checks. Nothing here changes anything
# ----------------------------------------------------------------------------------------------------------------------
sw_files() {      # RANK PATH[:PATH...]
  local kind text
  while IFS=$'\t' read -r kind text; do
    case "$kind" in
      ok) af_check PASS "rank $1" "$text" ;;
      *) af_check FAIL "rank $1" "${text:-$kind}" ;;
    esac
  done < <(if [[ "$1" == 0 ]]; then python3 -I "$af_dir/lib/af_weights.py" files --nvme "$2" 2>&1
           else af_ssh -i python3 -I - files --nvme "$2" < "$af_dir/lib/af_weights.py" 2>&1; fi)
}

sw_check_all() {
  local n v need why rc
  for n in AF_OTHER_NAME AF_OTHER_MODEL_ID AF_OTHER_START AF_OTHER_STOP AF_OTHER_CONTAINERS AF_OTHER_FILES AF_OTHER_WORKER_FILES; do
    [[ -n "${!n}" ]] || af_check FAIL settings "$n is not set, see arcflash/local.sh.example"
  done
  [[ -z "$AF_OTHER_NAME" || ( "$AF_OTHER_NAME" =~ ^[a-z0-9][a-z0-9._-]*$ && ! "$AF_OTHER_NAME" =~ ^(mistral|status|nothing)$ ) ]] ||
    af_check FAIL settings "AF_OTHER_NAME=$AF_OTHER_NAME cannot be used as a name here"
  for n in AF_OTHER_START AF_OTHER_STOP AF_OTHER_HOLD AF_OTHER_RELEASE AF_OTHER_BUSY AF_OTHER_CHECK; do
    why="$(bash -n -c "${!n}" 2>&1)" || af_check FAIL settings "$n is no valid command: $(tail -n 1 <<< "$why")"
  done
  if [[ ! "$AF_OTHER_HEALTH" =~ ^http://[^/]+:([0-9]+)/ || "${BASH_REMATCH[1]}" != "$AF_PORT" ]]; then
    af_check FAIL settings "AF_OTHER_HEALTH=$AF_OTHER_HEALTH is not on AF_PORT=$AF_PORT, but both models have to use the same port"
  fi
  [[ "$AF_HOST" != 127.0.0.1 && "$AF_HOST" != localhost ]] || af_check WARN settings "AF_HOST=$AF_HOST: clients on other machines will not reach ArcFlash"
  if why="$(af_gate)"; then
    if why="$(af_ssh true 2>&1)"; then af_check PASS ssh "rank 1 answers without the agent of this login"
    else af_check FAIL ssh "rank 1 does not answer without the agent of this login, and the swap must outlive it: $(tail -n 1 <<< "$why")"; fi
  else
    af_check FAIL ssh "$why"
  fi
  if [[ "$AF_OTHER_START $AF_OTHER_STOP $AF_OTHER_HOLD $AF_OTHER_RELEASE" =~ (^|[^[:alnum:]_./-])sudo[[:space:]] ]]; then
    if setsid -w sudo -n true < /dev/null > /dev/null 2>&1; then
      af_check PASS sudo "works without a password"
    else                                                # or only for some programs
      why="$(setsid -w sudo -n -l < /dev/null 2>/dev/null | grep 'NOPASSWD:')"
      for n in $(grep -oE 'sudo( +-[^ ]+)* +[^ ;|&)]+' <<< "$AF_OTHER_START;$AF_OTHER_STOP;$AF_OTHER_HOLD;$AF_OTHER_RELEASE" | awk '{print $NF}' | sort -u); do
        if grep -qE "[/ ]${n##*/}([ ,]|$)" <<< "$why"; then af_check PASS sudo "$n works without a password"
        else af_check FAIL sudo "$n asks for a password, and the swap runs without a terminal"; fi
      done
    fi
  fi
  [[ "$(timeout 5 busctl get-property org.freedesktop.login1 /org/freedesktop/login1 org.freedesktop.login1.Manager KillUserProcesses 2>/dev/null)" != "b true" ]] ||
    af_check FAIL session "systemd ends all processes at logout here (KillUserProcesses), a lost session would end the swap in the middle"
  for v in "--user" "--system"; do
    if [[ "$(timeout 5 systemctl "$v" is-enabled arcflash-m5 2>/dev/null)" == enabled || "$(timeout 5 systemctl "$v" is-active arcflash-m5 2>/dev/null)" == active ]]; then
      af_check FAIL boot "arcflash-m5.service is enabled or active, so both models would start at boot. First: systemctl $v disable --now arcflash-m5"
    fi
  done
  if pgrep -f 'python[^ ]*( -[^ ]+)* ([^ ]*/)?ab\.py (.* )?(run|solo|stop)( |$)' >/dev/null 2>&1; then af_check "$sw_busy_level" busy "arcflash/bench/ab.py is running"; fi
  if why="$(sw_leave)"; then af_check "$sw_busy_level" busy "$why"
  elif [[ "$sw_from" == other && -z "$AF_OTHER_BUSY" ]]; then
    af_check WARN busy "AF_OTHER_BUSY is not set, so a benchmark on $AF_OTHER_NAME is only noticed by its requests"
  fi
  for n in arc other; do
    if ! why="$(sw_running "$n")"; then af_check FAIL docker "$(paste -sd ';' - <<< "$why")"; break; fi
  done
  (( af_fails == 0 )) || return 0

  # The other model is needed in both directions: as the target, or to come back to
  sw_files 0 "$AF_OTHER_FILES"
  sw_files 1 "$AF_OTHER_WORKER_FILES"
  [[ -n "$AF_OTHER_IMAGES" ]] || af_check WARN images "AF_OTHER_IMAGES is not set, so nobody looks whether the images of $AF_OTHER_NAME are still there"
  for v in $AF_OTHER_IMAGES; do
    for n in 0 1; do
      if af_on "$n" docker image inspect -f '{{.Id}}' "$v" > /dev/null 2>&1; then af_check PASS "rank $n" "image $v"
      else af_check FAIL "rank $n" "has no image $v, which $AF_OTHER_NAME needs"; fi
    done
  done
  [[ "$sw_to" == arc ]] || return 0
  [[ -n "$AF_OTHER_HOLD" ]] || af_check WARN hold "AF_OTHER_HOLD is not set. If a unit or timer starts $AF_OTHER_NAME again, the swap fails and brings it back"
  sw_files 0 "$AF_MODEL_DIR"
  sw_files 1 "$AF_WORKER_MODEL_DIR"
  ARCFLASH_LOCK_HELD=1 ARCFLASH_SWAP_FROM="$(sw_boxes other)" bash "$af_root/start-arcflash.sh" --check AF_WORKER_WEIGHTS=local > "$af_tmp/check" 2>&1
  rc=$?
  need="$(grep -c 'the start sends it' "$af_tmp/check")"
  grep -E '^ +(FAIL|WARN) |expected free memory|needed at the peak|free now' "$af_tmp/check"
  if (( rc )); then af_check FAIL launcher "start-arcflash.sh --check found a problem: $(tail -n 1 "$af_tmp/check")"
  elif (( need )); then af_check FAIL launcher "rank 1 has no copy of the engine or the image yet. Send them first, with arcflash/ship.sh"
  else af_check PASS launcher "start-arcflash.sh --check has no objection"; fi
}

# 0 and the reason when AF_OTHER_BUSY says that the other model must be left alone. Like pgrep: 0 busy, 1 not, all else cannot tell
sw_leave() {
  local out rc
  [[ "$sw_from" == other && -n "$AF_OTHER_BUSY" ]] || return 1
  out="$(sw_hand 30 "$AF_OTHER_BUSY" 2>&1)"
  rc=$?
  case "$rc" in
    0) echo "AF_OTHER_BUSY says that $AF_OTHER_NAME is needed now: $(head -n 1 <<< "$out" | cut -c1-200)" ;;
    1) return 1 ;;
    *) echo "AF_OTHER_BUSY ended with code $rc instead of 0 (busy) or 1 (not busy): $(tail -n 1 <<< "$out" | cut -c1-200)" ;;
  esac
}

# One look is not enough: between two requests of a benchmark nothing is in flight either.
sw_drain() {
  local end=$((SECONDS + drain)) told="" n=0 since="" seen=""
  while :; do
    sw_look
    n="$busy"
    [[ "$who" == "$sw_from" ]] || { [[ "$force" == 1 ]] && return 0; refuse "$(sw_name "$sw_from") stopped answering"; }
    [[ "$n" != 0 || -z "$since" || "$served" == "$seen" ]] || n=1       # one came and went since the last look
    seen="$served"
    if [[ "$n" == 0 ]]; then
      if [[ "$dry" == 1 ]]; then log "no request is in flight. The swap starts when that holds for $AF_SWAP_QUIET s"; return 0; fi
      since="${since:-$SECONDS}"
      if (( SECONDS - since >= AF_SWAP_QUIET )); then log "no request was in flight for $AF_SWAP_QUIET s"; return 0; fi
      [[ "$told" == 0 ]] || log "no request is in flight, looking for $AF_SWAP_QUIET s whether that lasts"
      told=0
      sleep "${ARCFLASH_POLL:-1}"
      continue
    fi
    since=""
    [[ "$n" == "$told" ]] || log "requests in flight: $n"
    told="$n"
    if [[ "$dry" == 1 ]]; then return 0; fi
    [[ "$n" != unknown ]] && (( SECONDS < end )) || break
    sleep "$sw_poll"
  done
  [[ "$force" != 1 ]] || { warn "requests in flight are cut off: $n (--force)"; return 0; }
  [[ "$n" != unknown ]] || refuse "$(sw_name "$sw_from") does not say whether requests are in flight. --force stops it anyway"
  refuse "$n request(s) are still in flight after $drain s. Wait longer with --drain SECONDS, or cut them off with --force"
}

# ----------------------------------------------------------------------------------------------------------------------
# Steps. They only return a status: whatever fails, the caller goes on to a state with a model
# ----------------------------------------------------------------------------------------------------------------------
sw_why() { warn "$*"; sw_put "reason=$*"; return 1; }
# A command of local.sh, without our lock. It is in a file, so that a pgrep or pkill in it does not find its own text in a command line.
sw_hand() { printf '%s\n' "$2" > "$af_tmp/hand"; timeout -k 30 "$1" bash "$af_tmp/hand" 9>&- < /dev/null; }

sw_stop() {
  log "stopping $(sw_name "$1")"
  if [[ "$1" == arc ]]; then ARCFLASH_LOCK_HELD=1 timeout -k 30 900 bash "$af_root/stop-arcflash.sh" --now; else sw_hand 900 "$AF_OTHER_STOP"; fi
}

# Containers of a model gone on both nodes, port free, memory back.
sw_gone() {
  local left end=$((SECONDS + ${ARCFLASH_MEM_WAIT:-120})) a b
  while left="$(sw_running "$1")"; [[ -n "$left" ]]; do
    (( SECONDS < end )) || { sw_why "$(sw_name "$1") is not gone: $(paste -sd ';' - <<< "$left")"; return 1; }
    sleep "$sw_poll"
  done
  while sw_look; [[ "$who" == "$1" || "$who" == unknown ]]; do
    (( SECONDS < end )) || { sw_why "port $AF_PORT still answers with $models"; return 1; }
    sleep "$sw_poll"
  done
  while a="$(af_call 0 sw_mem_percent)"; b="$(af_call 1 sw_mem_percent)"; (( ${a:-0} < 85 || ${b:-0} < 85 )); do
    (( SECONDS < end )) || { warn "only ${a:-?}% and ${b:-?}% of the memory is available on the two nodes"; break; }
    sleep "$sw_poll"
  done
  log "$(sw_name "$1") is gone from both nodes, ${a:-?}% and ${b:-?}% of the memory is available"
}

# sw_start MODEL   1 when it did not start. ArcFlash with a failed smoke test (8) counts as started only when it is the model to come back to
sw_start() {
  local pid rc again
  log "starting $(sw_name "$1")"
  if [[ "$1" == other ]]; then
    sw_hand "$AF_OTHER_TIMEOUT" "$AF_OTHER_START" || { rc=$?; sw_why "the start command of $AF_OTHER_NAME ended with code $rc"; return 1; }
    return 0
  fi
  ARCFLASH_LOCK_HELD=1 timeout -k 120 $((AF_BOOT_TIMEOUT + 1200)) bash "$af_root/start-arcflash.sh" AF_WORKER_WEIGHTS=local < /dev/null &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if again="$(sw_running other)" && [[ -n "$again" ]]; then
      kill -TERM "$pid" 2>/dev/null
      wait "$pid"
      sw_why "something started $AF_OTHER_NAME during the swap ($(paste -sd ';' - <<< "$again")). Find the unit or timer and stop it in AF_OTHER_HOLD"
      return 1
    fi
    sleep "$sw_poll"
  done
  wait "$pid"
  rc=$?
  (( rc == 0 || ( rc == 8 && restoring ) )) || { sw_why "start-arcflash.sh ended with code $rc$( (( rc != 8 )) || echo ', the smoke test failed')"; return 1; }
}

sw_ready() {      # MODEL SECONDS
  local text try
  if text="$(sw_ask ready "$sw_url" "$(sw_health "$1")" "$(sw_id "$1")" "$2")"; then
    log "$text on port $AF_PORT"
    [[ "$1" == other && -n "$AF_OTHER_CHECK" ]] || return 0
    for try in 1 2 3; do
      if text="$(sw_hand 60 "$AF_OTHER_CHECK" 2>&1)"; then log "AF_OTHER_CHECK passed"; sw_put note=; return 0; fi
      sleep "$sw_poll"
    done
    text="$AF_OTHER_NAME answers, but AF_OTHER_CHECK failed: $(tail -n 1 <<< "${text:-no output}" | cut -c1-200)"
    warn "$text. It is left running"                    # a model that answers is not taken down for this
    sw_put "note=$text"
    return 0
  fi
  sw_why "$(sw_name "$1") does not work on port $AF_PORT: $text"
}

sw_go() {
  if [[ "$sw_to" == arc && -n "$AF_OTHER_HOLD" ]]; then
    log "holding $AF_OTHER_NAME: $AF_OTHER_HOLD"
    if ! sw_hand 120 "$AF_OTHER_HOLD"; then
      [[ -z "$AF_OTHER_RELEASE" ]] || sw_hand 120 "$AF_OTHER_RELEASE"
      sw_why "AF_OTHER_HOLD failed"
      sw_look
      [[ "$who" != other || "$up" != 1 ]] || return 2         # still serving: nothing happened
      return 1
    fi
  fi
  sw_put phase=stopping
  if [[ "$sw_from" != none ]]; then
    sw_stop "$sw_from" || warn "its stop command reported a problem"
    sw_gone "$sw_from" || return 1
  fi
  sw_clear_spills
  [[ "$sw_to" != other || -z "$AF_OTHER_RELEASE" ]] || sw_hand 120 "$AF_OTHER_RELEASE" || warn "AF_OTHER_RELEASE failed"
  sw_put phase=starting
  sw_start "$sw_to" || return 1
  sw_put phase=checking
  sw_ready "$sw_to" "$(if [[ "$sw_to" == arc ]]; then echo "${ARCFLASH_HTTP_WAIT:-120}"; else echo "$AF_OTHER_TIMEOUT"; fi)" || return 1
  if [[ "$sw_from" != none ]]; then
    local left
    left="$(sw_running "$sw_from")"
    [[ -z "$left" ]] || { sw_why "$(sw_name "$sw_from") runs again: $(paste -sd ';' - <<< "$left")"; return 1; }
  fi
  return 0
}

# Brings back the model that ran before, or the other model when none did.
sw_restore() {
  local back="$sw_from" try end
  [[ "$back" != none ]] || back=other
  restoring=1
  for try in 1 2; do
    log "bringing back $(sw_name "$back"), attempt $try"
    end=$((SECONDS + ${ARCFLASH_WORKER_WAIT:-300}))
    until af_ssh true 2>/dev/null || (( SECONDS >= end )); do sleep "$sw_poll"; done
    if [[ "$sw_to" != "$back" ]]; then
      sw_stop "$sw_to"
      sw_gone "$sw_to" || true
    fi
    [[ "$back" != other || -z "$AF_OTHER_RELEASE" ]] || sw_hand 120 "$AF_OTHER_RELEASE" || warn "AF_OTHER_RELEASE failed"
    # It may be there already: never stopped, or started by its own watchdog
    if sw_whole "$back" && sw_ready "$back" "$(if (( try == 1 )); then echo "$AF_OTHER_TIMEOUT"; else echo 1; fi)"; then return 0; fi
    sw_stop "$back"
    sw_gone "$back" || true
    if sw_start "$back" && sw_ready "$back" "$AF_OTHER_TIMEOUT"; then return 0; fi
  done
  return 1
}

sw_by_hand() {
  cat <<TXT
bash $(af_quote "$af_root/stop-arcflash.sh") --now
# docker ps must not show $AF_CONTAINER any more, here and on rank 1 ($AF_WORKER)
${AF_OTHER_RELEASE:+$AF_OTHER_RELEASE
}$AF_OTHER_STOP
$AF_OTHER_START
bash $(af_quote "$af_dir/swap.sh") status
TXT
}

# The part that runs on its own. Every step is in a subshell, so that a defect in one of them still ends in the restore.
sw_work() {
  local rc
  set +u
  restoring=0
  local on='log "asked to stop, but the pair must not stay without a model, so the swap goes on"'
  # shellcheck disable=SC2064
  trap "$on" INT TERM HUP                               # a subshell forgets traps, so each one sets it again
  # shellcheck disable=SC2064
  ( trap "$on" INT TERM HUP; sw_go )
  rc=$?
  case "$rc" in
    0) sw_put result=swapped phase=done "ended=$(af_now_iso)"; log "$(sw_name "$sw_to") serves now: $sw_url/v1, model $(sw_id "$sw_to")"; exit 0 ;;
    2) sw_put result=refused phase=done "ended=$(af_now_iso)"; warn "nothing was stopped, $(sw_name "$sw_from") still serves"; exit 2 ;;
  esac
  local first
  first="$(sw_get reason)"
  sw_put phase=restoring "failed=$first"
  # shellcheck disable=SC2064
  if ( trap "$on" INT TERM HUP; sw_restore ); then
    sw_put result=restored phase=done "ended=$(af_now_iso)"
    warn "the swap to $(sw_name "$sw_to") failed: $first"
    log "$(sw_name "$([[ "$sw_from" == none ]] && echo other || echo "$sw_from")") serves again"
    exit 10
  fi
  sw_put result=lost phase=done "ended=$(af_now_iso)" "commands=$(sw_by_hand)"
  warn "the swap to $(sw_name "$sw_to") failed: $first"
  warn "NO MODEL SERVES, bringing back the old one failed too: $(sw_get reason)"
  printf 'Run these by hand on this machine:\n\n%s\n\n' "$(sw_by_hand)"
  exit 20
}

sw_status() {
  local n left result
  sw_look
  if [[ "$who" == none ]]; then echo "port $AF_PORT   nothing answers ($health_text)"
  else echo "port $AF_PORT   $models, health: $health_text, requests in flight: $busy"; fi
  for n in arc other; do
    left="$(sw_running "$n")"
    printf '%-11s %s\n' "$(sw_name "$n")" "$(paste -sd ';' - <<< "${left:-not running}")"
  done
  result="$(sw_get result)"
  if [[ -n "$result" ]]; then
    mkdir -p "$af_state"
    if [[ "$result" == running ]] && ( exec 8>"$af_state/lifecycle.lock"; flock -n 8 ); then result="interrupted"; fi
    case "$up$result" in 1lost|1interrupted) result="did not reach its end, but a model serves now" ;; esac
    case "$result" in
      running) result="running, $(sw_get phase)" ;;
      restored) result="failed, the old model was brought back: $(sw_get failed)" ;;
      lost) result="FAILED, AND THE OLD MODEL DID NOT COME BACK: $(sw_get failed)" ;;
      interrupted) result="INTERRUPTED while $(sw_get phase)" ;;
    esac
    echo "last swap   $(sw_get from) to $(sw_get to), $(sw_get started): $result"
    [[ -z "$(sw_get note)" ]] || echo "WARN        $(sw_get note)"
    echo "log         $sw_log"
    if [[ "$up" != 1 && "$result" =~ ^(FAILED|INTERRUPTED) ]]; then
      printf '\nNO MODEL SERVES. Run these by hand on this machine:\n\n%s\n\n' "$(sw_by_hand)"
    fi
  fi
  [[ "$up" == 1 ]]
}

# ----------------------------------------------------------------------------------------------------------------------
target="" dry=0 force=0 drain=60 work="" sw_busy_level=FAIL
while (( $# )); do
  case "$1" in
    --dry-run) dry=1 ;;
    --force) force=1 ;;
    --ignore-busy) sw_busy_level=WARN ;;
    --drain) drain="${2:-}"; [[ "$drain" =~ ^[0-9]+$ ]] || die "--drain needs a number of seconds"; shift ;;
    --work) work="${2:-}"; shift ;;                     # internal, "FROM TO"
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    -*) die "unknown option $1, see --help" ;;
    *) [[ -z "$target" ]] || die "one model at a time, see --help"; target="$1" ;;
  esac
  shift
done
[[ -n "$target$work" ]] || die "which model? See --help"
unset SSH_AUTH_SOCK                                     # the agent of a login ends with it
af_load_config
sw_url="http://$(case "$AF_HOST" in 0.0.0.0|::) echo 127.0.0.1 ;; *) echo "$AF_HOST" ;; esac):$AF_PORT"
if [[ -n "$work" ]]; then
  read -r sw_from sw_to <<< "$work"
  sw_work
fi
if [[ "$target" == status ]]; then sw_status; exit; fi
af_config_report
(( af_config_rc == 0 )) || refuse "fix the settings first"
case "$target" in
  mistral) sw_to=arc ;;
  other) sw_to=other ;;
  *) [[ "$target" == "$AF_OTHER_NAME" ]] || refuse "unknown model $target. Known: mistral, ${AF_OTHER_NAME:-other}"; sw_to=other ;;
esac

mkdir -p "$af_state"
exec 9>"$af_state/lifecycle.lock"
flock -n 9 || refuse "another swap, start or stop is running (lock: $af_state/lifecycle.lock)"

sw_look
case "$who" in
  "$sw_to")
    [[ "$up" != 1 ]] || { log "$(sw_name "$sw_to") already serves on port $AF_PORT"; exit 0; }
    refuse "$(sw_name "$sw_to") runs, but health says: $health_text. Restart it with its own command" ;;
  unknown) refuse "port $AF_PORT serves $models, which is neither $AF_MODEL_NAME nor ${AF_OTHER_MODEL_ID:-the model of AF_OTHER_MODEL_ID}" ;;
  arc|other) sw_from="$who" ;;
  none)
    for n in other arc; do
      [[ -n "$(sw_running "$n" 2>/dev/null | grep '^rank [01]:')" ]] || continue
      [[ "$force" == 1 ]] || refuse "$(sw_name "$n") runs, but does not answer on port $AF_PORT. It may still be loading. --force replaces it"
      sw_from="$n"
    done ;;
esac
log "$(sw_name "$sw_from") serves now, $(sw_name "$sw_to") is wanted"
echo
sw_check_all
echo
(( af_fails == 0 )) || refuse "$af_fails check(s) failed"
[[ "$sw_from" == none ]] || sw_drain
sw_tell_spills

if [[ "$dry" == 1 ]]; then
  printf '\nThe swap would do this:\n'
  if [[ "$sw_to" == arc ]]; then
    printf '  %s\n' "hold      ${AF_OTHER_HOLD:-(nothing set)}" "stop      $AF_OTHER_STOP" "delete    the saved sessions above" "start     $af_root/start-arcflash.sh" \
      "check     health, /v1/models and one request on $sw_url" "if not    $af_root/stop-arcflash.sh --now; ${AF_OTHER_RELEASE:+$AF_OTHER_RELEASE; }$AF_OTHER_START"
  else
    printf '  %s\n' "stop      $af_root/stop-arcflash.sh --now" "delete    the saved sessions above" "release   ${AF_OTHER_RELEASE:-(nothing set)}" "start     $AF_OTHER_START" \
      "check     health, /v1/models and one request on $sw_url" "if not    try again with $(sw_name "$([[ "$sw_from" == none ]] && echo other || echo "$sw_from")")"
  fi
  log "nothing was changed"
  exit 0
fi

if [[ "$sw_busy_level" == FAIL ]] && why="$(sw_leave)"; then refuse "$why"; fi          # it may have started while we waited
sw_put "from=$(sw_name "$sw_from")" "to=$(sw_name "$sw_to")" "started=$(af_now_iso)" result=running phase=holding reason= failed= note= ended= commands=
: > "$sw_log"
setsid bash "$af_dir/swap.sh" --work "$sw_from $sw_to" >> "$sw_log" 2>&1 < /dev/null &
pid=$!
tail -n +1 -f --pid="$pid" "$sw_log" &
show=$!
trap 'kill "$show" 2>/dev/null; echo; log "the swap goes on without this terminal. arcflash/swap.sh status, log: $sw_log"; exit 130' INT TERM HUP
wait "$pid"
code=$?
wait "$show"
[[ "$code" != 2 || "$(sw_get result)" != running ]] || sw_put result=refused phase=done "ended=$(af_now_iso)"       # it did not get as far as a step
exit "$code"
