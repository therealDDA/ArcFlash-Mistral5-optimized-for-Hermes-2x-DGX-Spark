# shellcheck shell=bash
# Messages, check results, temporary files and the lifecycle lock. Sourced, no side effects.
# Internal variables are lower case and never exported: every exported AF_ name is treated as a setting.
[[ -z "${af_common_loaded:-}" ]] || return 0
af_common_loaded=1

if (( BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 4) )); then
  echo "arcflash: bash 4.4 or newer is needed, this is $BASH_VERSION" >&2
  exit 2
fi

af_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
af_root="$(dirname -- "$af_dir")"
af_state="$af_dir/state"
af_archive="$af_dir/archive"
af_dist="$af_dir/dist"
af_cache_rel=".cache/arcflash-m5"           # below $HOME on both nodes
export PYTHONDONTWRITEBYTECODE=1

af_color() { if [[ -t "$1" && -z "${NO_COLOR:-}" ]]; then printf '\033[%sm' "$2"; fi; }
log()  { printf '%s[arcflash]%s %s\n' "$(af_color 1 '1;36')" "$(af_color 1 0)" "$*"; }
warn() { printf '%s[arcflash] WARN:%s %s\n' "$(af_color 2 '1;33')" "$(af_color 2 0)" "$*" >&2; }
die()  { printf '%s[arcflash] ERROR:%s %s\n' "$(af_color 2 '1;31')" "$(af_color 2 0)" "$*" >&2; exit "${af_die_code:-2}"; }
die_with() { af_die_code="$1"; shift; die "$@"; }

# --- check results ----------------------------------------------------------------------------------------------------
declare -a af_checks=()
af_fails=0
af_foreign=0
# af_check PASS|WARN|FAIL|SKIP|INFO <what> <detail>
af_check() {
  af_checks+=("$1"$'\t'"$2"$'\t'"$3")
  [[ "$1" != FAIL ]] || af_fails=$((af_fails + 1))
  [[ -n "${af_quiet_checks:-}" ]] || printf '  %-4s  %-14s %s\n' "$1" "$2" "$3"
}

# --- temporary folder, removed file by file at exit -------------------------------------------------------------------
af_tmp=""
af_tmpdir() {
  [[ -z "$af_tmp" ]] || return 0
  af_tmp="$(mktemp -d "${TMPDIR:-/tmp}/arcflash.XXXXXX")"
  trap af_cleanup EXIT
}
af_cleanup() {
  [[ -n "$af_tmp" && -d "$af_tmp" ]] || return 0
  find "$af_tmp" -maxdepth 1 -type f -delete 2>/dev/null
  rmdir "$af_tmp" 2>/dev/null
  return 0
}

# --- lock -------------------------------------------------------------------------------------------------------------
# One start, stop or switch at a time. A caller that already holds the lock passes ARCFLASH_LOCK_HELD=1.
af_lock() {
  mkdir -p "$af_state"
  [[ "${ARCFLASH_LOCK_HELD:-0}" != 1 ]] || return 0
  exec 9>"$af_state/lifecycle.lock"
  flock -n 9 || die_with 3 "another start or stop is running (lock: $af_state/lifecycle.lock)"
}

# Reads NUL separated records from a command into an array: af_read_array NAME command args...
af_read_array() {
  local -n af_out="$1"
  shift
  "$@" > "$af_tmp/array"
  af_out=()
  mapfile -d '' -t af_out < "$af_tmp/array"
}

af_py() { python3 -I "$@"; }

af_quote() { local s; printf -v s '%q ' "$@"; printf '%s' "${s% }"; }

# af_ring_name SOCKET   name of the engine's picture buffer in /dev/shm, as nc_shm_ring_name_from_sock() of src/shm_ring.c makes it (FNV-1a)
af_ring_name() {
  local LC_ALL=C i c h=$((0xcbf29ce484222325))
  for (( i = 0; i < ${#1}; i++ )); do printf -v c '%d' "'${1:i:1}"; h=$(( (h ^ (c & 255)) * 1099511628211 )); done
  printf 'nc_imgring_%08x' $((h & 0xffffffff))
}

af_now_iso() { date -u +%Y-%m-%dT%H:%M:%SZ; }

af_systemd_user() {
  command -v systemd-run >/dev/null 2>&1 && [[ "$(systemctl --user is-system-running 2>/dev/null || true)" =~ ^(running|degraded)$ ]]
}
