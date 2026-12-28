#!/usr/bin/env bash
# Runs the GPU tests of a build on this machine, each one alone in its own container: every suite of test_kernels, the ArcFlash programs of
# build/af that need one GPU, and bench_layers. Needs no model files and no second node. Stop the engine first.
#
#   arcflash/bench/gpu-tests.sh IMAGE [options]          IMAGE: runtime image, `arcflash/build.sh --print-image` prints its name
#
#   --build DIR      folder with test_kernels and af/ (default build)      --out DIR     folder for the logs (default arcflash/state/gpu-tests/<time>)
#   --parts LIST     kernels, af, bench (default all three, in this order) --only PATS   suites and programs to run, shell patterns with commas between
#   --need-gib N     refuse to start with less free memory (default 48)    --list        print what would run and leave
#   --limit SEC      limit for one suite or program (default 600)          --bench-limit SEC   limit for bench_layers (default 2400, with --quick 240)
#   --quick          bench_layers --quick                                  --bench-args "..."  more arguments for bench_layers
#   --tool "CMD"     docker or podman with options (default: docker if there is one)
#   --run-args "..." more arguments for the container, for example "-e NAME=value"       --no-gpu   leave out the GPU arguments (CPU emulator)
#
# Build the programs first, in the compiler image:
#   make TARGET=spark build/test_kernels $(cd tests/af && ls *.cu | sed 's#\(.*\)\.cu#build/af/\1#')
# One line per part: PASS, FAIL, or TIME when the limit ended it. Exit code 0 when everything passed, 1 otherwise, 2 when nothing was started.
# It starts and ends only containers of its own, named af-gputest-<pid>-<number>.
set -uo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(dirname "$(dirname "$here")")"
image="" build="$root/build" out="" parts=kernels,af,bench only="" need=48 limit=600 bench_limit="" quick="" list="" gpu=1
tool=() run_args=() bench_args=()

die() { echo "[gpu-tests] ERROR: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --build) build="${2:?--build needs a folder}"; shift ;;
    --out) out="${2:?--out needs a folder}"; shift ;;
    --parts) parts="${2:?--parts needs a list}"; shift ;;
    --only) only="${2:?--only needs patterns}"; shift ;;
    --need-gib) need="${2:?--need-gib needs a number}"; shift ;;
    --limit) limit="${2:?--limit needs seconds}"; shift ;;
    --bench-limit) bench_limit="${2:?--bench-limit needs seconds}"; shift ;;
    --bench-args) read -r -a bench_args <<< "${2?--bench-args needs a string}"; shift ;;
    --tool) read -r -a tool <<< "${2:?--tool needs a command}"; shift ;;
    --run-args) read -r -a run_args <<< "${2?--run-args needs a string}"; shift ;;
    --quick) quick=1 ;;
    --no-gpu) gpu="" ;;
    --list) list=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    -*) die "unknown option $1, see --help" ;;
    *) [ -z "$image" ] || die "one image only, got $image and $1"; image="$1" ;;
  esac
  shift
done
[ -n "$image" ] || die "which image? See --help"
for n in "$need" "$limit" "${bench_limit:-0}"; do case "$n" in ''|*[!0-9]*) die "$n is no whole number" ;; esac; done
for p in ${parts//,/ }; do case "$p" in kernels|af|bench) ;; *) die "no part is called $p" ;; esac; done
: "${bench_limit:=$([ -n "$quick" ] && echo 240 || echo 2400)}"
if [ ${#tool[@]} -eq 0 ]; then
  if command -v docker >/dev/null 2>&1; then tool=(docker); elif command -v podman >/dev/null 2>&1; then tool=(podman); else die "neither docker nor podman is here"; fi
fi
build="$(cd -- "$build" 2>/dev/null && pwd -P)" || die "the build folder does not exist"
"${tool[@]}" image inspect "$image" >/dev/null 2>&1 || die "the image $image is not on this machine (nothing is pulled)"

args=(--rm --entrypoint "" --network none -v "$build:/b:ro" -w /tmp)
if [ -n "$gpu" ]; then case "$(basename "${tool[0]}")" in podman) args+=(--device nvidia.com/gpu=all) ;; *) args+=(--gpus all) ;; esac; fi
args+=(${run_args[@]+"${run_args[@]}"})
number=0 name=""
# in_container SECONDS LOG command...   the limit works inside, --kill-after ends a program that ignores it
in_container() {
  local sec="$1" log="$2"; shift 2
  number=$((number + 1)); name="af-gputest-$$-$number"
  "${tool[@]}" run --name "$name" "${args[@]}" "$image" timeout --kill-after=20 "$sec" "$@" > "$log" 2>&1 < /dev/null &
  wait $!
  local rc=$?
  name=""
  return $rc
}
stop() { trap - INT TERM HUP; [ -z "$name" ] || "${tool[@]}" kill "$name" >/dev/null 2>&1; echo "[gpu-tests] stopped" >&2; exit 130; }
trap stop INT TERM HUP

# Free memory where the containers run: this machine, or the virtual machine of podman on macOS
if [ -r /proc/meminfo ]; then info="$(cat /proc/meminfo)"; else info="$("${tool[@]}" run --rm --entrypoint "" --network none "$image" cat /proc/meminfo 2>/dev/null)"; fi
free="$(awk '$1 == "MemAvailable:" { print int($2 / 1048576) }' <<< "$info")"
[ -n "$free" ] || die "cannot read the free memory"
if [ -z "$list" ] && [ "$free" -lt "$need" ]; then die "only $free GiB of memory are free, $need GiB needed (--need-gib). Stop the engine first"; fi

wanted() {   # name against --only
  [ -n "$only" ] || return 0
  local p pats; IFS=, read -r -a pats <<< "$only"
  # shellcheck disable=SC2053  # patterns on purpose
  for p in "${pats[@]}"; do [[ "$1" == $p ]] && return 0; done
  return 1
}
part() { case ",$parts," in *",$1,"*) return 0 ;; esac; return 1; }

# name, seconds, program, arguments
plan=()
add() { wanted "$1" && plan+=("$*"); return 0; }
tmp="$(mktemp -d "${TMPDIR:-/tmp}/gpu-tests.XXXXXX")" || die "no temporary folder"
trap 'find "$tmp" -maxdepth 1 -type f -delete; rmdir "$tmp"' EXIT
if part kernels; then
  [ -x "$build/test_kernels" ] || die "$build/test_kernels is missing, see --help"
  in_container 120 "$tmp/list" /b/test_kernels --list || { tail -5 "$tmp/list" >&2; die "test_kernels --list failed. Does a container see the GPU?"; }
  suites="$(grep -E '^[a-z0-9_]+$' "$tmp/list")"
  [ -n "$suites" ] || die "test_kernels --list printed no suites"
  for s in $suites; do add "$s" "$limit" test_kernels --no-bench --suites "$s"; done
fi
if part af; then
  add draft_samplers "$limit" af/draft_samplers
  add dsa_wide8      "$limit" af/dsa_wide8
  add fitq_ws_lazy   "$limit" af/fitq_ws lazy
  add fitq_ws_upstream "$limit" af/fitq_ws upstream
  add k4_rowfix      "$limit" af/k4_rowfix
  add mixed_lanes    "$limit" af/mixed_lanes
  add score          "$limit" af/score
  add trunk_gdp      "$limit" af/trunk gdp
  add vision_mem     "$limit" af/vision_mem
  add moe            "$limit" af/moe
  add moe_fences     "$limit" af/moe -r 50 chase streams mix        # memory ordering of AF_MOE_CHASE, which only hardware can disprove
fi
if part bench; then add bench_layers "$bench_limit" af/bench_layers --json @OUT@ ${quick:+--quick} ${bench_args[@]+"${bench_args[@]}"}; fi
[ ${#plan[@]} -gt 0 ] || die "nothing matches --only $only"
if [ -n "$list" ]; then printf '%s\n' "${plan[@]}" | awk '{ printf "%-36s %5s s ", $1, $2; for (i = 3; i <= NF; i++) printf " %s", $i; print "" }'; exit 0; fi

[ -n "$out" ] || out="$root/arcflash/state/gpu-tests/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out" && out="$(cd -- "$out" && pwd -P)" || die "cannot create $out"
say() { echo "$*" | tee -a "$out/summary.txt"; }
say "image $image, build $build, $free GiB free, ${#plan[@]} parts, logs in $out"
if [ -n "$gpu" ] && command -v nvidia-smi >/dev/null 2>&1; then
  busy="$(timeout 20 nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null)"
  [ -z "$busy" ] || say "WARNING: other programs use the GPU, times are not valid: $(tr '\n' ';' <<< "$busy")"
fi

pass=0 fail=0 late=0 bad="" t_all=$(date +%s)
for line in "${plan[@]}"; do
  read -r -a w <<< "$line"
  s="${w[0]}" sec="${w[1]}" prog="${w[2]}" log="$out/${w[0]}.log" t0=$(date +%s)
  if [ ! -x "$build/$prog" ]; then echo "not built" > "$log"; rc=127; else
    a=(); for x in "${w[@]:3}"; do [ "$x" != @OUT@ ] || x=-; a+=("$x"); done        # JSON lines go through the log, no folder of the host is writable
    in_container "$sec" "$log" "/b/$prog" ${a[@]+"${a[@]}"}; rc=$?
  fi
  dt=$(($(date +%s) - t0)) note=""
  case "$rc" in
    0) verdict=PASS pass=$((pass + 1)) ;;
    124) verdict=TIME late=$((late + 1)) note="limit of $sec s" ;;
    137) if [ "$dt" -ge "$sec" ]; then verdict=TIME late=$((late + 1)) note="limit of $sec s"; else verdict=FAIL fail=$((fail + 1)) note="killed, out of memory?"; fi ;;
    127) verdict=FAIL fail=$((fail + 1)) note="$prog is not built" ;;
    *) verdict=FAIL fail=$((fail + 1)) note="exit code $rc" ;;
  esac
  [ "$verdict" = PASS ] || bad="$bad $s"
  if [ "$prog" = af/bench_layers ]; then grep '^{"type"' "$log" > "$out/bench_layers.jsonl"; note="${note:+$note, }$(grep -c '^{"type":"case"' "$log") results in bench_layers.jsonl"; fi
  say "$(printf '%-4s %-36s %5d s  %3d checks passed, %d failed  %s' "$verdict" "$s" "$dt" "$(grep -c '\[PASS\]' "$log")" "$(grep -c '\[FAIL\]' "$log")" "$note")"
  if [ "$verdict" != PASS ]; then grep -E '\[FAIL\]|ERROR|[Ee]rror|WRONG' "$log" | cut -c1-240 | head -5 | sed 's/^/       /' | tee -a "$out/summary.txt"; fi
done
part af && say "SKIP multi_graph rdma_fault seq_collectives seq_trunk test_kv_split, trunk train and dsa: they need two ranks"
say "$pass passed, $fail failed, $late over the time limit, $(($(date +%s) - t_all)) s.${bad:+ Look at:$bad}"
[ $((fail + late)) -eq 0 ]
