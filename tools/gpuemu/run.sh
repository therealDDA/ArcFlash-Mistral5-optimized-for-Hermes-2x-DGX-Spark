#!/usr/bin/env bash
# Build a test program against the CPU emulator and run it inside the podman dev container.
#
#   tools/gpuemu/run.sh -s 'fitq2_round9*,gdp_rank3'     suites of tests/test_kernels.cu, one process each, side by side
#   tools/gpuemu/run.sh -t tools/gpuemu/selftest.cu      another program; everything after -- goes to it
#   tools/gpuemu/run.sh -t tests/my_test.cu -- --flag
#
#   -t FILE  test source (default tests/test_kernels.cu)      -b DIR  build and cache directory (default build/emu)
#   -s PATS  comma separated fnmatch patterns of suites       -p N    suites that run at the same time (default 3)
#   -T SEC   time limit per process (default 1800)            -j N    parallel compiler jobs (default 3)
#   -B       build only                                       -k      keep microbenchmarks (default: --no-bench)
#   -P       build, and translate the kernels that the last run of the same program or suite has used. Launches nothing
#
# EMU_*, NC_* and AF_* variables of the calling shell are passed on. See tools/gpuemu/README.md for the EMU_* options.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${1:-}" != --inside ]]; then
    DEV="${GPUEMU_DEV:-$HOME/arcflash-m5-work/dev.sh}"
    if [[ "$(uname -s)-$(uname -m)" == Linux-aarch64 ]] && command -v nvcc >/dev/null; then exec "$0" --inside "$@"; fi
    vars=(); while IFS= read -r v; do vars+=("$v=${!v}"); done < <(compgen -e | grep -E '^(EMU|NC|AF)_' || true)
    # The image prints a licence banner first; drop everything up to the marker.
    "$DEV" "$ROOT" env ${vars[@]+"${vars[@]}"} tools/gpuemu/run.sh --inside "$@" 2>&1 | awk 'on { print; fflush() } /^gpuemu:begin$/ { on = 1 }'
    exit "${PIPESTATUS[0]}"
fi
shift; echo gpuemu:begin
TEST=tests/test_kernels.cu B=build/emu SUITES='' P=3 J=3 LIMIT=1800 ONLY_BUILD='' PRE='' BENCH=--no-bench
while [[ $# -gt 0 ]]; do case "$1" in
    -t) TEST=$2; shift 2;; -b) B=$2; shift 2;; -s) SUITES=$2; shift 2;; -p) P=$2; shift 2;; -j) J=$2; shift 2;; -T) LIMIT=$2; shift 2;;
    -B) ONLY_BUILD=1; shift;; -P) PRE=1; shift;; -k) BENCH=''; shift;; --) shift; break;; -h|--help) sed -n '2,17p' "$0"; exit 0;; *) echo "unknown option $1" >&2; exit 2;; esac; done
cd "$ROOT"; mkdir -p "$B"
build() { make -j"$J" -f tools/gpuemu/emu.mk B="$B" TEST="$TEST" > "$B/make.log" 2>&1; }
build || { sleep 1; build; } || { grep -E 'error|\*\*\*' "$B/make.log" | head -40; echo "build failed, see $B/make.log"; exit 1; }   # second try: the shared folder can show stale entries for a moment
[[ -n $ONLY_BUILD ]] && exit 0
export EMU_HOME="$ROOT/tools/gpuemu" EMU_CACHE="${EMU_CACHE:-$ROOT/$B/cache}" EMU_JIT_JOBS="${EMU_JIT_JOBS:-2}"
BIN="$B/$(basename "${TEST%.*}")"; mkdir -p "$B/log" "$B/manifest"
translate() { [[ -s $1 ]] || { echo "$(basename "$1"): no list of kernels from an earlier run"; return 0; }; shift; EMU_TRANSLATE_ONLY=1 EMU_JIT_JOBS="$J" "$@" 2>&1 | grep '^\[gpuemu\] translated' || true; }
if [[ -z $SUITES ]]; then
    export EMU_MANIFEST="${EMU_MANIFEST:-$ROOT/$B/manifest/$(basename "$BIN")}"
    [[ -n $PRE ]] && { translate "$EMU_MANIFEST" "$BIN" "$@"; exit 0; }
    rc=0; timeout "$LIMIT" stdbuf -oL "$BIN" "$@" || rc=$?; [[ $rc -eq 124 ]] && echo "time limit of $LIMIT s"; exit "$rc"
fi
one() {
    local s=$1 log="$B/log/$1.txt" t0 rc=0; t0=$(date +%s); shift
    EMU_MANIFEST="$ROOT/$B/manifest/$s" timeout "$LIMIT" stdbuf -oL "$BIN" $BENCH --suites "$s" "$@" > "$log" 2>&1 || rc=$?
    local ok=PASS; [[ $rc -ne 0 ]] && ok=FAIL; [[ $rc -eq 124 ]] && ok=TIME
    printf '%-4s %-36s %4ds  pass %-3s fail %-3s checker errors %-3s warnings %s\n' "$ok" "$s" "$(($(date +%s) - t0))" "$(grep -c '\[PASS\]' "$log")" "$(grep -c '\[FAIL\]' "$log")" "$(grep -c '^\[gpuemu\] ERROR' "$log")" "$(grep -c '^\[gpuemu\] warning' "$log")"
    [[ $rc -eq 0 ]] || { grep -E -A2 '\[FAIL\]|^\[gpuemu\] (ERROR|fatal|signal)' "$log" | cut -c1-400 | head -12 | sed 's/^/     /'; return 1; }
}
export -f one; export B BIN ROOT LIMIT BENCH
mapfile -t LIST < <("$BIN" --list 2>/dev/null | grep -E '^[a-z0-9_]+$'); SEL=(); IFS=, read -ra PATS <<< "$SUITES"
for s in "${LIST[@]}"; do for p in "${PATS[@]}"; do [[ $s == ${p#test_} ]] && { SEL+=("$s"); break; }; done; done
[[ ${#SEL[@]} -gt 0 ]] || { echo "no suite matches $SUITES"; printf '  %s\n' "${LIST[@]}"; exit 2; }
[[ -n $PRE ]] && { for s in "${SEL[@]}"; do export EMU_MANIFEST="$ROOT/$B/manifest/$s"; translate "$EMU_MANIFEST" "$BIN" $BENCH --suites "$s"; done; exit 0; }
printf '%s\n' "${SEL[@]}" | xargs -P "$P" -I{} bash -c 'one "$@"' _ {} "$@" && echo "all ${#SEL[@]} suites passed" || { echo "some suites failed, logs in $B/log"; exit 1; }
