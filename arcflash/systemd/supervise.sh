#!/usr/bin/env bash
# Foreground process for systemd: starts the pair, then watches it. Exit 1 lets systemd restart both ranks, exit 0 means that
# stop-arcflash.sh was used. A start that fails on settings or checks (2), a busy lock (3) or a foreign GPU container (4) is not retried.
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
child=""
# A stop during the start has to reach boot.sh, which then stops the containers it already created.
trap '[[ -z "$child" ]] || kill -TERM "$child" 2>/dev/null' TERM INT
ARCFLASH_SUPERVISED=1 bash "$here/lib/boot.sh" start "$@" &
child=$!
wait "$child"
rc=$?
while kill -0 "$child" 2>/dev/null; do wait "$child"; rc=$?; done       # a signal ends wait early
trap - TERM INT
case "$rc" in
  0|8) ;;                       # 8: up, the smoke test complained
  *) exit "$rc" ;;
esac
exec bash "$here/lib/watch.sh"
