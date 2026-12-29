#!/usr/bin/env bash
# Resolves the settings of the launcher. No ssh, no Docker, no changes outside a temporary folder.
#
# Sourced by the other scripts:  af_load_config NAME=value...   sets the AF_ launch settings as shell variables
# Run directly:                  arcflash/config.sh [preset] [NAME=value...]   prints every value with its source
#
# Precedence: command line > environment > arcflash/local.sh > preset > default. lib/af_config.py holds the rules.
af_config_self="${BASH_SOURCE[0]}"
# shellcheck source=lib/common.sh
source "$(cd -- "$(dirname -- "$af_config_self")" && pwd -P)/lib/common.sh"

af_plan=""            # JSON file with the resolved configuration
af_registry=""        # af_knobs.def of the selected engine
af_engine_dir=""      # dist folder of the selected engine, empty when there is none
af_engine_id=""
af_engine_sha=""

# Everything local.sh assigns, NUL separated. It runs in a subshell without the managed names, so a value that comes out was set there.
af_read_local() {
  local file="$1"
  [[ -f "$file" ]] || return 0
  bash -n "$file" || return 1
  (
    while IFS= read -r n; do
      [[ "$n" =~ ^(AF|NC|NCCL|CUDA)_ || "$n" == API_KEY ]] && unset -v "$n"
    done < <(compgen -v)
    set -a
    # The status of its last command says nothing (think of a trailing "[[ ... ]] && X=1"), syntax was checked above.
    # shellcheck source=/dev/null
    source "$file" >&2
    set +a
    env -0
  )
}

# af_load_config [--lenient] [--no-pair] [NAME=value...]
# --lenient: for commands that work on the recorded pair. A local.sh that somebody is editing must not keep them from stopping it, so
# a file that fails is left out and a value that cannot be used becomes its default.
af_load_config() {
  local pair=() kv n lenient=()
  if [[ "${1:-}" == --lenient ]]; then lenient=(--lenient); shift; fi
  if [[ "${1:-}" == --no-pair ]]; then pair=(--no-pair); shift; fi
  af_tmpdir
  env -0 > "$af_tmp/env"
  : > "$af_tmp/cli"
  for kv in "$@"; do
    [[ "$kv" =~ ^[A-Z][A-Z0-9_]*= ]] || die "expected NAME=value, got: $kv"
    printf '%s\0' "$kv" >> "$af_tmp/cli"
  done
  if [[ "${ARCFLASH_NO_LOCAL:-0}" == 1 ]]; then
    : > "$af_tmp/local"
  elif ! af_read_local "$af_dir/local.sh" > "$af_tmp/local"; then
    (( ${#lenient[@]} )) || die "arcflash/local.sh failed, see the message above"
    warn "arcflash/local.sh failed, see the message above. Going on without it"
    : > "$af_tmp/local"
  fi

  # The knob list comes from the engine that will run, so its folder is found first.
  local want
  want="$(af_py "$af_dir/lib/af_config.py" peek --name AF_ENGINE --cli "$af_tmp/cli" --env "$af_tmp/env" --local "$af_tmp/local")"
  af_engine_dir="$(af_py "$af_dir/lib/af_dist.py" --root "$af_root" pick --dist "$af_dist" --dist "$HOME/$af_cache_rel/engines" \
                   --want "$want" 2>"$af_tmp/pick.txt")" || af_engine_dir=""
  af_engine_note="$(cat "$af_tmp/pick.txt")"
  if [[ -n "$af_engine_dir" && -f "$af_engine_dir/af_knobs.def" ]]; then
    af_registry="$af_engine_dir/af_knobs.def"
    af_engine_id="$(basename "$af_engine_dir")"
  else
    af_engine_dir=""
    af_registry="$af_root/include/af_knobs.def"
  fi

  af_plan="$af_tmp/plan.json"
  local rc=0
  af_py "$af_dir/lib/af_config.py" resolve --registry "$af_registry" --presets "$af_dir/presets" --cli "$af_tmp/cli" \
    --env "$af_tmp/env" --local "$af_tmp/local" --env-names "$af_engine_dir/env_names.txt" --home "$HOME" --root "$af_root" \
    "${pair[@]}" "${lenient[@]}" --out "$af_plan" || rc=$?
  (( rc == 0 || rc == 2 )) && [[ -s "$af_plan" ]] || die "could not resolve the configuration"
  local -a vals=()
  af_read_array vals af_py "$af_dir/lib/af_config.py" assign --plan "$af_plan"
  for kv in "${vals[@]}"; do
    n="${kv%%=*}"
    printf -v "$n" '%s' "${kv#*=}"
  done
  af_config_rc=$rc
}

# Prints the errors, warnings and notes of the plan as check results.
af_config_report() {
  local kind text
  while IFS=$'\t' read -r kind text; do
    [[ -z "$kind" ]] || af_check "$kind" config "$text"
  done < <(af_py "$af_dir/lib/af_config.py" messages --plan "$af_plan")
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  set -euo pipefail
  args=()
  for a in "$@"; do
    case "$a" in
      -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
      --derisk) args+=(AF_DERISK=1) ;;
      *=*) args+=("$a") ;;
      *) args+=("AF_PROFILE=$a") ;;
    esac
  done
  af_load_config --no-pair "${args[@]}"
  af_py "$af_dir/lib/af_config.py" table --plan "$af_plan"
  echo
  af_py "$af_dir/lib/af_config.py" capacity --plan "$af_plan"
  echo
  af_config_report
  exit "$af_config_rc"
fi
