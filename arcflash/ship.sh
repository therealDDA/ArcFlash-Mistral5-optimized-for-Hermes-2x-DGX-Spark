#!/usr/bin/env bash
# Sends an engine build, and optionally the runtime image, from this machine to both Sparks. For builds made elsewhere, for example on an
# arm64 Mac. A start on rank 0 also sends what rank 1 is missing, so this is only needed when rank 0 did not build.
#
#   AF_ALLOW_REMOTE=1 arcflash/ship.sh [--engine ID] [--image FILE.tar] HOST [HOST]
#
# HOST is user@host or an alias from ~/.ssh/config. The engine goes to ~/.cache/arcflash-m5/engines/<id>/ and every hash is checked there.
# --dry-run prints the commands. Without AF_ALLOW_REMOTE=1 the script refuses to contact anything unless it runs on a DGX Spark.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
id="" image="" dry=0 hosts=""
die() { echo "[ship] ERROR: $*" >&2; exit 1; }
say() { echo "[ship] $*"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --engine) id="${2:?--engine needs an id}"; shift ;;
    --image) image="${2:?--image needs a file}"; shift ;;
    --dry-run) dry=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    -*) die "unknown option $1, see --help" ;;
    *[!A-Za-z0-9@._-]*) die "$1 is not user@host or an ssh alias" ;;
    *) hosts="$hosts $1" ;;
  esac
  shift
done
[ -n "$hosts" ] || die "name at least one host, see --help"
[ -z "$image" ] || [ -f "$image" ] || die "$image does not exist"

folder="$(PYTHONDONTWRITEBYTECODE=1 python3 -I "$here/lib/af_dist.py" pick --dist "$here/dist" --want "$id")"
sha="$(PYTHONDONTWRITEBYTECODE=1 python3 -I "$here/lib/af_dist.py" verify "$folder")"
id="$(basename "$folder")"
say "engine $id (sha256 $sha)"

on_spark() {
  [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = aarch64 ] && [ "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -c GB10)" != 0 ]
}
if [ "$dry" = 0 ] && [ "${AF_ALLOW_REMOTE:-0}" != 1 ] && ! on_spark; then
  die "this machine is not a DGX Spark, so nothing is contacted. Set AF_ALLOW_REMOTE=1 if the hosts are right:$hosts"
fi
run() { if [ "$dry" = 1 ]; then printf '+'; printf ' %q' "$@"; echo; else "$@"; fi; }

opts="-o BatchMode=yes -o ConnectTimeout=10"
rel=".cache/arcflash-m5/engines"
for h in $hosts; do
  say "$h: engine"
  # shellcheck disable=SC2086
  run ssh $opts "$h" "mkdir -p $rel/$id"
  run rsync -tp -e "ssh $opts" "$folder/nemochonk_engine" "$folder/libnc_shm.so" "$folder/af_knobs.def" \
    "$folder/env_names.txt" "$folder/manifest.json" "$folder/SHA256SUMS" "$h:$rel/$id/"
  # shellcheck disable=SC2086
  run ssh $opts "$h" "cd $rel/$id && sha256sum --quiet -c SHA256SUMS && echo verified"
  if [ -n "$image" ]; then
    say "$h: runtime image"
    # Podman stores local images as localhost/<name>, the launcher looks for the plain name.
    name="$(bash "$here/build.sh" --print-image)"
    load="docker load && { docker image inspect $name >/dev/null 2>&1 || docker tag localhost/$name $name; }"
    if [ "$dry" = 1 ]; then echo "+ ssh $h '$load' < $image"; else
      # shellcheck disable=SC2086
      ssh $opts "$h" "$load" < "$image"
    fi
  fi
done
say "done. On rank 0: AF_ENGINE=$id ./start-arcflash.sh --check"
