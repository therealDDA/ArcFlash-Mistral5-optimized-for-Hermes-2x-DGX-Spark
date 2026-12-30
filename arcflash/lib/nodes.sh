# shellcheck shell=bash
# Everything that reaches the second node goes through af_ssh and af_ssh_script in this file, and both pass af_gate first.
# Rank 0 is this machine. Sourced after config.sh.
[[ -z "${af_nodes_loaded:-}" ]] || return 0
af_nodes_loaded=1
# shellcheck source=../memavail.sh
source "$af_dir/memavail.sh"

af_offline="${af_offline:-0}"        # 1: no network, no Docker, inventory from AF_LINKS_FILE
af_worker_note=""                    # why the worker was not contacted or did not answer

# A DGX Spark or one of the GB10 machines of its partners.
af_is_spark() {
  [[ "$(uname -s)" == Linux && "$(uname -m)" == aarch64 ]] || return 1
  local f
  f="$(cat "${ARCFLASH_SYSFS:-/sys}/class/dmi/id/product_name" 2>/dev/null || true)"
  [[ "$f" =~ (DGX.?Spark|GX10|GB10|GN100|PGX|EdgeXpert|ZGX|AI.TOP.ATOM) ]] && return 0
  [[ "$(timeout 10 nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)" == *GB10* ]]
}

# The only place that decides whether a remote command may run. Prints the reason when it may not.
af_gate() {
  if [[ "$af_offline" == 1 ]]; then
    echo "offline mode, nothing is contacted"
    return 1
  fi
  [[ "${AF_ALLOW_REMOTE:-0}" == 1 ]] && return 0
  if [[ -z "${af_spark_known:-}" ]]; then
    if af_is_spark; then af_spark_known=1; else af_spark_known=0; fi
  fi
  [[ "$af_spark_known" == 1 ]] && return 0
  echo "this machine is not a DGX Spark, so ssh is refused. Set AF_ALLOW_REMOTE=1 if that is really what you want"
  return 1
}

# af_ssh [-i] [-t seconds] command args...   runs one command on rank 1 with every argument quoted. -i passes stdin through.
af_ssh() {
  local in=(-n) limit="$AF_SSH_TIMEOUT" why
  while [[ "${1:-}" == -[it] ]]; do
    if [[ "$1" == -i ]]; then in=(); shift; else limit="$2"; shift 2; fi
  done
  if ! why="$(af_gate)"; then
    echo "ssh refused: $why" >&2
    return 97
  fi
  local -a opts
  read -r -a opts <<< "$AF_SSH_OPTS"
  timeout -k 10 "$limit" ssh "${opts[@]}" -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "${in[@]}" -- "$AF_WORKER" "$(af_quote "$@")"
}

# af_ssh_script [-t seconds] 'bash code'
af_ssh_script() {
  local limit="$AF_SSH_TIMEOUT"
  if [[ "${1:-}" == -t ]]; then limit="$2"; shift 2; fi
  af_ssh -i -t "$limit" bash -s <<< "$1"
}

# af_on RANK command args...
af_on() {
  local r="$1"
  shift
  if [[ "$r" == 0 ]]; then "$@"; else af_ssh "$@"; fi
}

# af_call RANK function args...   runs a function of this file on the node. It may only use commands and its own arguments.
af_call() {
  local r="$1" f="$2"
  shift 2
  if [[ "$r" == 0 ]]; then
    bash -s <<< "$(declare -f "$f" mem_counting); $f $(af_quote "$@")"
  else
    af_ssh_script "$(declare -f "$f" mem_counting); $f $(af_quote "$@")"
  fi
}

# What the exit code of an engine says, to be put behind the number. 75 is AF_EXIT_PEER_LOST of include/af_peer.h.
af_exit_note() {
  case "$1" in
    75) echo " (it lost the other rank, start both again)" ;;
    134|139) echo " (it crashed)" ;;
    137) echo " (it was killed, for lack of memory, by docker kill or because its stop took too long)" ;;
    143) echo " (the stop signal ended it before it was done)" ;;
  esac
}

af_node_name() { if [[ "$1" == 0 ]]; then echo "rank 0 (this machine)"; else echo "rank 1 (${AF_WORKER:-worker})"; fi; }

# ----------------------------------------------------------------------------------------------------------------------
# Functions that run on a node. Self-contained, read only unless the name says otherwise.
# ----------------------------------------------------------------------------------------------------------------------

# Adapters and addresses, see lib/af_links.py for the line format.
af_links_probe() {
  local sys="${1:-${ARCFLASH_SYSFS:-/sys}}" n dev hca cidr want idx f mtu speed kind state
  for n in "$sys"/class/net/*; do
    [ -e "$n" ] || continue
    dev="${n##*/}"
    [ "$dev" != lo ] || continue
    speed="$(cat "$n/speed" 2>/dev/null || echo 0)"
    case "$speed" in ''|*[!0-9]*) speed=0 ;; esac
    if [ -d "$n/device/infiniband" ]; then
      hca="$(ls "$n/device/infiniband" | head -n 1)"
      state="$(cat "$n/operstate" 2>/dev/null)"
      mtu="$(cat "$n/mtu" 2>/dev/null || echo 0)"
      for cidr in $(ip -o -4 addr show dev "$dev" 2>/dev/null | awk '{print $4}'); do
        # shellcheck disable=SC2046
        want="$(printf '0000:0000:0000:0000:0000:ffff:%02x%02x:%02x%02x' $(echo "${cidr%/*}" | tr . ' '))"
        idx=-
        for f in "$sys/class/infiniband/$hca/ports/1/gids/"*; do
          [ "$(cat "$f" 2>/dev/null)" = "$want" ] || continue
          case "$(cat "$sys/class/infiniband/$hca/ports/1/gid_attrs/types/${f##*/}" 2>/dev/null)" in
            *v2*) idx="${f##*/}"; break ;;
          esac
        done
        echo "link $dev $hca $cidr $idx $mtu $speed ${state:-unknown}"
      done
    else
      kind=wired
      [ ! -d "$n/wireless" ] || kind=wireless
      for cidr in $(ip -o -4 addr show dev "$dev" 2>/dev/null | awk '{print $4}'); do
        echo "addr $dev $cidr $kind $speed"
      done
    fi
  done
}

# af_node_probe IMAGE CONTAINER ENGINE_ID "PORT PORT..."   key=value lines, one round trip per node
# A container that may use the GPU counts as foreign when it has a compute process or holds more than 8 GiB (a model that is loading).
# Anything smaller, for example a dashboard, is only named. When its memory cannot be read it counts as foreign.
af_node_probe() {
  local image="$1" name="$2" id="$3" ports="$4" c line cname running req rt label p dir pids used f
  echo "host=$(hostname 2>/dev/null)"
  echo "home=$HOME"
  echo "arch=$(uname -m)"
  echo "kernel=$(uname -r)"
  echo "time=$(date +%s)"
  echo "driver=$(timeout 15 nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1)"
  echo "gpu=$(timeout 15 nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)"
  echo "mem=$(mem_counting 2>/dev/null)"
  echo "mem_total=$(awk '$1 == "MemTotal:" {printf "%.1f", $2 / 1048576}' "${ARCFLASH_MEMINFO:-/proc/meminfo}" 2>/dev/null)"
  echo "disk_kb=$(df -Pk "$HOME" 2>/dev/null | awk 'NR == 2 {print $4}')"
  echo "verbs=$(ls "${ARCFLASH_DEV:-/dev}/infiniband" 2>/dev/null | grep -c uverbs)"
  if ! timeout 20 docker info >/dev/null 2>&1; then
    echo "docker=no"
  else
    echo "docker=$(timeout 20 docker version --format '{{.Server.Version}}' 2>/dev/null || echo yes)"
    case "$(timeout 20 docker info --format '{{json .Runtimes}}' 2>/dev/null)" in
      *'"nvidia"'*) echo "runtime=nvidia" ;;
      *) if [ -x /usr/bin/nvidia-container-runtime-hook ] || [ -x /usr/bin/nvidia-ctk ]; then echo "runtime=nvidia"; else echo "runtime=missing"; fi ;;
    esac
    if [ -n "$image" ]; then
      echo "image=$(docker image inspect -f '{{.Id}}' "$image" 2>/dev/null)"
      echo "layers=$(docker image inspect -f '{{json .RootFS.Layers}}' "$image" 2>/dev/null | sha256sum | cut -c1-64)"
    fi
    pids="$(timeout 10 nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -dc '0-9\n')"
    for c in $(docker ps -aq --no-trunc 2>/dev/null); do
      line="$(docker inspect -f '{{.Name}}|{{.State.Running}}|{{json .HostConfig.DeviceRequests}}|{{.HostConfig.Runtime}}|{{index .Config.Labels "arcflash.engine"}}' "$c" 2>/dev/null)" || continue
      IFS='|' read -r cname running req rt label <<< "$line"
      cname="${cname#/}"
      [ "$label" != "<no value>" ] || label=""
      if [ "$cname" = "$name" ]; then
        echo "ours=$running ${label:-unlabelled}"
      elif [ "$running" = true ] && { [ "$rt" = nvidia ] || { [ -n "$req" ] && [ "$req" != null ] && [ "$req" != "[]" ]; }; }; then
        used=""
        for f in "${ARCFLASH_SYSFS:-/sys}/fs/cgroup/system.slice/docker-$c.scope" "${ARCFLASH_SYSFS:-/sys}/fs/cgroup/docker/$c"; do
          [ -n "$used" ] || used="$(cat "$f/memory.current" 2>/dev/null)"
        done
        for p in $pids; do ! grep -qs "$c" "/proc/$p/cgroup" || used=""; done
        case "$used" in
          ''|*[!0-9]*) echo "foreign=$cname" ;;
          *) if [ "$used" -gt 8589934592 ]; then echo "foreign=$cname"; else echo "gpu_idle=$cname"; fi ;;
        esac
      fi
    done
  fi
  for p in $(timeout 10 nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    grep -qE 'docker|containerd' "/proc/$p/cgroup" 2>/dev/null || echo "gpu_process=$p $(cat "/proc/$p/comm" 2>/dev/null)"
  done
  dir="$HOME/.cache/arcflash-m5/engines/$id"
  if [ -n "$id" ] && [ -f "$dir/SHA256SUMS" ]; then
    if (cd "$dir" && sha256sum --quiet -c SHA256SUMS >/dev/null 2>&1); then
      echo "engine=$(awk '$2 == "nemochonk_engine" {print $1}' "$dir/SHA256SUMS")"
    else
      echo "engine=damaged"
    fi
  else
    echo "engine="
  fi
  for p in $ports; do
    ss -Hltn "sport = :$p" 2>/dev/null | grep -q . && echo "port=$p"
  done
  return 0
}

# af_rail_ping PEER BYTES   "ok" or the reason
af_rail_ping() {
  if ping -M "do" -s "$2" -c 3 -i 0.2 -W 2 -q "$1" >/dev/null 2>&1; then echo ok; else echo "ping with $2 bytes to $1 failed"; fi
}

# af_overlay_probe PATH   checks an optional weight overlay file or directory on a node
af_overlay_probe() {
  local p="$1" f count=0
  if [ ! -e "$p" ]; then
    echo "missing"
    return 0
  fi
  if [ ! -r "$p" ]; then
    echo "unreadable"
    return 0
  fi
  if [ -f "$p" ]; then
    if [ -s "$p" ]; then echo "file"; else echo "empty_file"; fi
    return 0
  fi
  if [ -d "$p" ]; then
    for f in "$p"/*.safetensors; do
      [ -f "$f" ] && [ -r "$f" ] && count=$((count + 1))
    done
    if [ "$count" -gt 0 ]; then echo "dir $count"; else echo "empty_dir"; fi
    return 0
  fi
  echo "invalid"
}

# af_recv_engine ID   reads a tar stream and installs it as an engine folder after checking every hash (writes)
af_recv_engine() {
  local base="$HOME/.cache/arcflash-m5/engines" tmp f
  mkdir -p "$base" && tmp="$(mktemp -d "$base/.new.XXXXXX")" || return 1
  if tar -xf - -C "$tmp" && (cd "$tmp" && sha256sum --quiet -c SHA256SUMS) && [ ! -e "$base/$1" ] && mv "$tmp" "$base/$1"; then
    echo installed
    return 0
  fi
  if [ -e "$base/$1" ] && [ -f "$tmp/SHA256SUMS" ] && (cd "$tmp" && sha256sum --quiet -c SHA256SUMS); then
    for f in "$tmp"/*; do mv -f "$f" "$base/$1/"; done        # repairs a damaged copy, file by file
    rmdir "$tmp"
    echo repaired
    return 0
  fi
  for f in "$tmp"/*; do [ ! -f "$f" ] || rm -f "$f"; done
  rmdir "$tmp" 2>/dev/null
  return 1
}

# af_free_gib   "<available> <parked>" in GiB
af_free_gib() { mem_counting | awk '{print $1, $2}'; }

# af_drop_caches   best-effort page cache reclaim before boot so FQ3P5 headroom stays deterministic (never prompts or fails)
af_drop_caches() {
  if [ -w /proc/sys/vm/drop_caches ]; then
    sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
  elif command -v sudo >/dev/null 2>&1; then
    sudo -n sh -c 'sync && echo 3 > /proc/sys/vm/drop_caches' >/dev/null 2>&1 || true
  fi
}

# af_drop_container NAME SECONDS [AGO]   stops and removes our own container, refuses one without our label (writes). The last line of the
# output is the result. Before it: "ended CODE after N s" and what the engine said about its stop since AGO seconds.
af_drop_container() {
  local label t0="$SECONDS"
  if ! docker container inspect "$1" >/dev/null 2>&1; then
    # Without an answer from Docker nobody knows whether the engine still runs
    docker version >/dev/null 2>&1 || { echo "Docker does not answer"; return 2; }
    echo absent
    return 0
  fi
  label="$(docker inspect -f '{{index .Config.Labels "arcflash.engine"}}' "$1" 2>/dev/null)"
  [ -n "$label" ] && [ "$label" != "<no value>" ] || { echo "not ours"; return 3; }
  docker stop -t "$2" "$1" >/dev/null 2>&1
  echo "ended $(docker inspect -f '{{.State.ExitCode}}' "$1" 2>/dev/null) after $((SECONDS - t0)) s"
  timeout 20 docker logs --since "$((SECONDS - t0 + ${3:-0} + 2))s" "$1" 2>&1 | grep -E '^\[session\]|^\[daemon\] Not stopped' | tail -n 20
  docker rm -f "$1" >/dev/null 2>&1
  if docker container inspect "$1" >/dev/null 2>&1; then echo "still there"; return 1; fi
  docker version >/dev/null 2>&1 || { echo "Docker does not answer"; return 2; }
  echo removed
}
