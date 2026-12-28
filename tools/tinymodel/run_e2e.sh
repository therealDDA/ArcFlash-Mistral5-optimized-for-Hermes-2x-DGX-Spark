#!/usr/bin/env bash
# End-to-end proof run: the real engine binary as two TP ranks on the CPU emulator, with a small synthetic Flash checkpoint,
# driven over the engine's own socket. See tools/tinymodel/README.md.
#
#   tools/tinymodel/run_e2e.sh run LABEL ['K=V K=V ...']             one server start, all scenarios, results in build/e2e/runs/LABEL
#   tools/tinymodel/run_e2e.sh compare LABEL_A LABEL_B [--strict]    tokens, hidden states, logits and checker reports of two runs
#   tools/tinymodel/run_e2e.sh ab LABEL 'KNOBS_A' 'KNOBS_B'          runs LABEL.a and LABEL.b, then compares them
#   tools/tinymodel/run_e2e.sh build ['EMU_RACE=1']                  build, and translate the kernels of earlier runs ("build" slot, no "emu" slot)
#   tools/tinymodel/run_e2e.sh baseline                              upstream behaviour in two other schedules, compared with the default one
#
#   -s LIST  scenarios (default: these seven): chat,sampled,prefix,streams,boundary,long,chunks, and on request cold,cold2,wide,copy,yield,mix8,nan
#   -m NAME  model preset: small (default), medium, wide           -M 'ARGS' more arguments for make_tiny.py (gives a separate model)
#   -e 'ARGS' more arguments for e2e.py run, for example '--scale 0.5 --slots 2'
#   -w N     emulator threads per rank (default 4)                 -g GIB   free memory the engine believes in (default 110)
#   -b DIR   build directory (default build/e2e)                   -n       do not build
#   -r REV   run the engine of another git revision (src and include) on the emulator of this tree, for example the original engine
#
# Knobs are AF_*, NC_* and EMU_* variables. AF_NEUTRAL=1 is upstream behaviour. The run takes one of the two "emu" slots.
# EMU_MEM=4g is the memory limit of the container. A run that needs more ends alone (exit -9) and not together with other jobs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; ME=tools/tinymodel/run_e2e.sh
if [[ "${1:-}" != --inside ]]; then
    B=build/e2e SCEN='' PRESET=small MARGS='' EARGS='' W=4 AVAIL=110 BUILD=1 REV=''
    while getopts s:m:M:e:w:g:b:r:nh o; do case $o in s) SCEN=$OPTARG;; m) PRESET=$OPTARG;; M) MARGS=$OPTARG;; e) EARGS=$OPTARG;; w) W=$OPTARG;; g) AVAIL=$OPTARG;; b) B=$OPTARG;; n) BUILD='';; r) REV=$OPTARG;; *) sed -n '2,21p' "$0"; exit 2;; esac; done
    shift $((OPTIND - 1)); [[ $# -ge 1 ]] || { sed -n '2,21p' "$0"; exit 2; }
    export CONTAINER_CONNECTION="${E2E_CONNECTION-ci-containers}"; IMG="${E2E_IMAGE:-localhost/arcflash-m5-dev:py}"; SLOT="${E2E_SLOT:-$HOME/arcflash-m5-work/slot.sh}"
    mkdir -p "$ROOT/$B/runs"; TREE=. TB=$B
    if [[ -n $REV ]]; then                                             # sources of the revision, emulator of this tree
        REV=$(git -C "$ROOT" rev-parse --short=9 "$REV^{commit}"); TREE=$B/tree-$REV TB=build
        [[ -d $ROOT/$TREE/src ]] || { mkdir -p "$ROOT/$TREE/tools"; git -C "$ROOT" archive "$REV" src include | tar -x -C "$ROOT/$TREE"; }
        rsync -a --delete "$ROOT/tools/gpuemu/" "$ROOT/$TREE/tools/gpuemu/"
    fi
    # The engine sizes its shadow copies from /proc/meminfo, so the container sees a constant machine of 119.7 GiB.
    printf 'MemTotal:       125513472 kB\nMemFree:        %d kB\nMemAvailable:   %d kB\nBuffers:               0 kB\nCached:                0 kB\nSwapTotal:             0 kB\nSwapFree:              0 kB\n' $((AVAIL << 20)) $((AVAIL << 20)) > "$ROOT/$B/meminfo.$AVAIL"
    box() {   # slot name, command...
        local slot=$1; shift; local run=("$SLOT" "$slot" "$([[ $slot == build ]] && echo 3 || echo 2)"); [[ -x $SLOT && $slot != none ]] || run=()
        local mem=(--memory "${EMU_MEM:-4g}"); [[ $slot != build ]] || mem=()
        ${run[@]+"${run[@]}"} podman run --rm --entrypoint "" ${mem[@]+"${mem[@]}"} --shm-size 256m --oom-score-adj 500 -v "$ROOT:/src" -v arcflash-m5-ccache:/ccache -v "${E2E_VOLUME:-arcflash-e2e}:/e2e" \
            -v "$ROOT/$B/meminfo.$AVAIL:/proc/meminfo:ro" -e CCACHE_DIR=/ccache -e CCACHE_MAXSIZE=6G -w /src "$IMG" "/src/$ME" --inside "$@"
    }
    [[ -z $BUILD || $1 == compare ]] || box build build "$TREE" "$TB"
    one() { echo "== $1: ${2:-default knobs}${REV:+, engine of $REV}"; box emu run "$B" "$TREE/$TB" "$W" "$PRESET" "$MARGS" "$1" "$SCEN" "$EARGS" "${2:-}"; }
    cmp() { echo "== $1 against $2"; box none compare "$B" "$PRESET" "$MARGS" "$1" "$2" "${3:-}"; }
    case $1 in
        build) box build run "$B" "$TREE/$TB" "$W" "$PRESET" "$MARGS" .translate chat '' "AF_NEUTRAL=1 EMU_TRANSLATE_ONLY=1 EMU_JIT_JOBS=3 ${2:-}";;
        run) one "$2" "${3:-}";;
        compare) cmp "$2" "$3" "${4:-}";;
        ab) rc=0; one "$2.a" "$3" || rc=$?; one "$2.b" "$4" || rc=$?; cmp "$2.a" "$2.b" || rc=$?; exit "$rc";;
        baseline)
            rc=0; all=${SCEN:-chat,sampled,prefix streams boundary,long,chunks}     # three groups, each takes the slot for itself
            for SCEN in $all; do g=base.${SCEN%%,*}; i=1; strict=--strict; one "$g.1" 'AF_NEUTRAL=1' || rc=$?
                case $SCEN in *streams*|*yield*|*mix8*) strict='';; esac           # concurrent requests: which rows share a batch depends on host time
                for k in 'EMU_CTA_ORDER=rand EMU_STREAMS=rand EMU_SEED=5' 'EMU_CTA_ORDER=rev EMU_STREAMS=async EMU_WIRE_US=200'; do        # thread order: see README
                    i=$((i + 1)); one "$g.$i" "AF_NEUTRAL=1 $k" || rc=$?; cmp "$g.1" "$g.$i" "$strict" || rc=$?; done; done; exit "$rc";;
        *) sed -n '2,21p' "$0"; exit 2;;
    esac
    exit
fi
shift; cmd=$1 B=$2; shift 2
model() {   # preset, arguments: one directory per combination and generator version
    M=/e2e/models/$1-$({ cat tools/tinymodel/make_tiny.py; echo "$2"; } | sha256sum | cut -c1-10); mkdir -p /e2e/models
    ( flock 9; [[ -f $M/tiny.json ]] || { rm -rf "$M"; python3 tools/tinymodel/make_tiny.py --out "$M" --preset "$1" $2; } ) 9> /e2e/models/lock
}
case $cmd in
build) cd "$B"; B=$1; mkdir -p "$B"; mk() { make -j3 -f tools/gpuemu/emu.mk B="$B" TEST=src/main.cpp CXX="ccache g++" > "$B/make.log" 2>&1; }
    mk || { sleep 1; mk; } || { grep -E 'error|\*\*\*' "$B/make.log" | head -40; echo "build failed, see $B/make.log in $PWD"; exit 1; };;
run) BIN=$1 W=$2; model "$3" "$4"; label=$5 scen=$6 eargs=$7 knobs=$8
    export EMU_HOME=/src/tools/gpuemu EMU_CACHE=/e2e/jit EMU_WORKERS=$W EMU_JIT_JOBS=2; set=(); for k in $knobs; do set+=(--set "$k"); done
    find /e2e/jit -name '*.so' -mtime +5 -delete 2>/dev/null || true
    python3 tools/tinymodel/e2e.py run --bin "$BIN" --model "$M" --out "$B/runs/$label" ${scen:+--scenarios "$scen"} ${set[@]+"${set[@]}"} $eargs;;
compare) model "$1" "$2"; python3 tools/tinymodel/e2e.py compare "$B/runs/$3" "$B/runs/$4" --model "$M" ${5:-};;
esac
