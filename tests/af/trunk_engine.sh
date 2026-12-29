#!/usr/bin/env bash
# Builds and runs tests/af/trunk_engine.cu: the prefill trunk of the real engine as two emulated ranks, every combination of the trunk
# knobs against the run with all of them off. The checkpoint is the synthetic one of tools/tinymodel.
#   tests/af/trunk_engine.sh [-b DIR] [-B] [-T SEC] [-- trunk_engine options]     EMU_*, NC_* and AF_* variables are passed on
#   tests/af/trunk_engine.sh -- --matrix full --chunks 2048,2300
#   tests/af/trunk_engine.sh -- --matrix dsa --history 65024 --chunks 1024          exchange of the DSA lists
#   tests/af/trunk_engine.sh -- --matrix index --history 65024 --chunks 1024        AF_DSA_PIPE and AF_SMQA_V3
#   EMU_ORDER=1 EMU_ORDER_TRACE=/src/build/emu/t tests/af/trunk_engine.sh -- --matrix quick; tools/gpuemu/order_diff.py build/emu/t     what every knob changed
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${1:-}" != --inside ]]; then
    B=build/emu ONLY='' LIMIT=5400
    while getopts b:BT: o; do case $o in b) B=$OPTARG;; B) ONLY=1;; T) LIMIT=$OPTARG;; *) sed -n '2,7p' "$0"; exit 2;; esac; done; shift $((OPTIND - 1))
    export CONTAINER_CONNECTION="${E2E_CONNECTION-ci-containers}"; mkdir -p "$ROOT/$B"
    vars=(); while IFS= read -r v; do vars+=(-e "$v=${!v}"); done < <(compgen -e | grep -E '^(EMU|NC|AF|TRUNK)_' || true)
    # The engine sizes its shadow copies from /proc/meminfo, so the container sees a constant machine of 119.7 GiB.
    printf 'MemTotal:       125513472 kB\nMemFree:        115343360 kB\nMemAvailable:   115343360 kB\nBuffers:               0 kB\nCached:                0 kB\nSwapTotal:             0 kB\nSwapFree:              0 kB\n' > "$ROOT/$B/meminfo"
    exec podman run --rm --entrypoint "" --memory "${EMU_MEM:-4g}" --shm-size 256m --oom-score-adj 500 -v "$ROOT:/src" -v arcflash-m5-ccache:/ccache -v "${E2E_VOLUME:-arcflash-e2e}:/e2e" -v "$ROOT/$B/meminfo:/proc/meminfo:ro" \
        -e CCACHE_DIR=/ccache -e CCACHE_MAXSIZE=6G -w /src ${vars[@]+"${vars[@]}"} "${E2E_IMAGE:-localhost/arcflash-m5-dev:py}" /src/tests/af/trunk_engine.sh --inside "$B" "$LIMIT" "$ONLY" "$@"
fi
shift; B=$1 LIMIT=$2 ONLY=$3; shift 3; [[ "${1:-}" == -- ]] && shift
mk() { make -j3 -f tools/gpuemu/emu.mk B="$B" TEST=tests/af/trunk_engine.cu > "$B/make.log" 2>&1; }
mk || { sleep 1; mk; } || { grep -E 'error|\*\*\*' "$B/make.log" | head -40; echo "build failed, see $B/make.log"; exit 1; }
[[ -n $ONLY ]] && exit 0
M=/e2e/models/small-$({ cat tools/tinymodel/make_tiny.py; echo ''; } | sha256sum | cut -c1-10); mkdir -p /e2e/models        # the directory run_e2e.sh uses
( flock 9; [[ -f $M/tiny.json ]] || { rm -rf "$M"; python3 tools/tinymodel/make_tiny.py --out "$M" --preset small; } ) 9> /e2e/models/lock
export EMU_HOME=/src/tools/gpuemu EMU_CACHE="${EMU_CACHE:-/e2e/jit}" EMU_JIT_JOBS="${EMU_JIT_JOBS:-2}" EMU_WORKERS="${EMU_WORKERS:-4}" TRUNK_LOG="${TRUNK_LOG:-/src/$B/trunk_engine}"
# Upstream's own results change in the last bits from run to run: float sums with atomicAdd in front of a 5-bit W2, and DSA lists that are
# filled in arrival order. Exact sums, and DSA kernels that run block by block, make two runs comparable. EMU_FADD=round shows the difference.
export EMU_FADD="${EMU_FADD-exact}" EMU_ONE_BY_ONE="${EMU_ONE_BY_ONE-dsa_prefill,af_dsa_}"
# Kernels of earlier runs are translated up front. EMU_TRANSLATE_ONLY=1 does only that and is build work.
export EMU_MANIFEST="${EMU_MANIFEST:-/e2e/jit/trunk_engine.txt}"
[[ -s $EMU_MANIFEST ]] || cat /e2e/jit/rank[01].txt 2>/dev/null | sort -u > "$EMU_MANIFEST" || true
rc=0; timeout "$LIMIT" stdbuf -oL "$B/trunk_engine" --model "$M" "$@" || rc=$?; [[ $rc -eq 124 ]] && echo "time limit of $LIMIT s"; [[ $rc -eq 137 ]] && echo "killed, most likely by the memory limit (EMU_MEM)"; exit "$rc"
