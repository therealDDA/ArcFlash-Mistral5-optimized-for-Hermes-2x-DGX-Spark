#!/usr/bin/env bash
# Image requests end to end on the CPU emulator, see vision_e2e.py. Needs tools/tinymodel.
#   tests/af/vision_e2e.sh [-n] [arguments of vision_e2e.py]       -n: do not build
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; B=build/e2e; BUILD=1
[[ "${1:-}" == -n ]] && { BUILD=''; shift; }
export CONTAINER_CONNECTION="${E2E_CONNECTION-ci-containers}"; SLOT="${E2E_SLOT:-$HOME/arcflash-m5-work/slot.sh}"
mkdir -p "$ROOT/$B/runs/vision"
printf 'MemTotal:       125513472 kB\nMemFree:        115343360 kB\nMemAvailable:   115343360 kB\nBuffers:               0 kB\nCached:                0 kB\nSwapTotal:             0 kB\nSwapFree:              0 kB\n' > "$ROOT/$B/meminfo.vision"
box() {   # slot, count, command...
    local s=$1 n=$2; shift 2
    "$SLOT" "$s" "$n" podman run --rm --entrypoint "" --memory ${EMU_MEM:-4g} --memory-swap ${EMU_MEM:-4g} --shm-size 256m --oom-score-adj 500 -v "$ROOT:/src" -v arcflash-m5-ccache:/ccache -v "${E2E_VOLUME:-arcflash-e2e}:/e2e" \
        -v "$ROOT/$B/meminfo.vision:/proc/meminfo:ro" -e CCACHE_DIR=/ccache -e CCACHE_MAXSIZE=6G -w /src "${E2E_IMAGE:-localhost/arcflash-m5-dev:py}" "$@"
}
[[ -z $BUILD ]] || box build 3 /src/tools/tinymodel/run_e2e.sh --inside build . "$B"
box emu 2 bash -c '
    export EMU_HOME=/src/tools/gpuemu EMU_CACHE=/e2e/jit EMU_WORKERS=4 EMU_JIT_JOBS=2; B=$1; shift
    A="--dense-hidden 5632"   # 22 tiles per rank, the narrowest FFN that takes the fused path (the arena refuses others)
    M=/e2e/models/small-$({ cat tools/tinymodel/make_tiny.py; echo "$A"; } | sha256sum | cut -c1-10); mkdir -p /e2e/models
    ( flock 9; [[ -f $M/tiny.json ]] || { rm -rf "$M"; python3 tools/tinymodel/make_tiny.py --out "$M" --preset small $A; } ) 9> /e2e/models/lock
    exec python3 tests/af/vision_e2e.py --bin "$B" --base "$M" --out "$B/runs/vision" "$@"' _ "$B" "$@"
