#!/usr/bin/env bash
# Builds the engine and the runtime image. Works on a DGX Spark and on any other arm64 machine with Docker or Podman, macOS included.
#
#   arcflash/build.sh                 engine and runtime image
#   arcflash/build.sh --engine        only the engine, result in arcflash/dist/<id>/
#   arcflash/build.sh --image         only the runtime image
#   arcflash/build.sh --from DIR      take an engine that is already built in DIR (nemochonk_engine and libnc_shm.so)
#   arcflash/build.sh --save FILE     also write the runtime image to FILE for arcflash/ship.sh --image FILE
#   arcflash/build.sh --list          show the engine builds
#   arcflash/build.sh --print-image   print the name of the runtime image and leave
#   arcflash/build.sh --tests         also build test_kernels, the engine's own check of every kernel, and show how to run it
#
# Environment: JOBS (default 6, or fewer cores), CONTAINER_TOOL (docker or podman), KEEP (engine builds to keep, default 5).
# The build runs next to a serving engine only if at least 10 GiB of memory are free (--force skips that check).
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(dirname "$here")"
dist="$here/dist"
engine=1 image=1 from="" save="" force=0 tests=""

sha12() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -c1-12; }
image_name() { echo "arcflash-m5-runtime:$(sha12 "$here/docker/Dockerfile.runtime")"; }
say() { echo "[build] $*"; }
die() { echo "[build] ERROR: $*" >&2; exit 1; }
af_dist() { PYTHONDONTWRITEBYTECODE=1 python3 -I "$here/lib/af_dist.py" --root "$root" "$@"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --engine) image=0 ;;
    --image) engine=0 ;;
    --from) from="${2:?--from needs a folder}"; image=0; shift ;;
    --save) save="${2:?--save needs a file name}"; shift ;;
    --force) force=1 ;;
    --tests) tests=1 ;;
    --list) af_dist list --dist "$dist"; exit 0 ;;
    --print-image) image_name; exit 0 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown option $1, see --help" ;;
  esac
  shift
done

if [ -n "$from" ]; then
  out="$(af_dist pack --build "$from" --dist "$dist" --toolkit "${TOOLKIT:-}")"
  say "engine: $out"
  [ -n "$save" ] || exit 0
fi

tool="${CONTAINER_TOOL:-}"
if [ -z "$tool" ]; then
  if command -v docker >/dev/null 2>&1; then tool=docker; elif command -v podman >/dev/null 2>&1; then tool=podman; else die "neither docker nor podman is installed"; fi
fi
arch="$("$tool" version --format '{{.Server.Arch}}' 2>/dev/null || true)"
[ -n "$arch" ] || arch="$("$tool" info --format '{{.Host.Arch}}' 2>/dev/null || true)"
case "$arch" in
  arm64|aarch64) ;;
  "") die "$tool does not answer" ;;
  *) die "$tool runs on $arch, the Sparks need an arm64 build" ;;
esac

if [ -r /proc/meminfo ] && [ "$force" = 0 ]; then
  free="$(awk '$1 == "MemAvailable:" {print int($2 / 1048576)}' /proc/meminfo)"
  [ "$free" -ge 10 ] || die "only $free GiB of memory are free. Stop the engine first, build on another machine, or use --force"
fi

if [ "$engine" = 1 ] && [ -z "$from" ]; then
  builder="arcflash-m5-build:$(sha12 "$here/docker/Dockerfile.build")"
  if ! "$tool" image inspect "$builder" >/dev/null 2>&1; then
    say "building the compiler image $builder"
    "$tool" build -f "$here/docker/Dockerfile.build" -t "$builder" "$here/docker"
  fi
  cores="$( (nproc || sysctl -n hw.ncpu) 2>/dev/null | head -n 1)"
  jobs="${JOBS:-6}"
  [ "$jobs" -le "${cores:-6}" ] || jobs="$cores"
  bdir=arcflash/state/build
  mkdir -p "$root/$bdir"
  user=""
  [ "$tool" != docker ] || user="--user $(id -u):$(id -g)"
  say "compiling with $jobs jobs"
  # shellcheck disable=SC2086  # $user is empty or two words
  "$tool" run --rm $user --entrypoint "" -v "$root:/src" -w /src "$builder" \
    make -j"$jobs" TARGET=spark BUILD_DIR="$bdir" "$bdir/nemochonk_engine" "$bdir/libnc_shm.so" ${tests:+"$bdir/test_kernels"}
  toolkit="$("$tool" run --rm --entrypoint "" "$builder" nvcc --version | sed -n 's/.*, V\([0-9.]*\)$/\1/p')"
  out="$(af_dist pack --build "$root/$bdir" --dist "$dist" --toolkit "$toolkit" --image "$builder")"
  af_dist prune --dist "$dist" --keep "${KEEP:-5}" --spare "$(basename "$out")"
  say "engine: $out"
fi

name="$(image_name)"
if [ "$image" = 1 ] || [ -n "$save" ]; then
  if "$tool" image inspect "$name" >/dev/null 2>&1; then
    say "runtime image $name exists"
  else
    say "building the runtime image $name (base image about 2 GB)"
    "$tool" build -f "$here/docker/Dockerfile.runtime" -t "$name" "$here/docker"
  fi
fi
if [ -n "$save" ]; then
  "$tool" save -o "$save" "$name"
  say "saved $name to $save"
fi
if [ -n "$tests" ] && [ "$engine" = 1 ] && [ -z "$from" ]; then
  say "run the kernel tests on each Spark alone, with no other GPU program:"
  say "  docker run --rm --gpus all --entrypoint '' -v $root/arcflash/state/build:/b:ro $name /b/test_kernels"
fi
