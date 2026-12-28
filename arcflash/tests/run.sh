#!/usr/bin/env bash
# Host tests of the launcher. No GPU, no network, nothing outside temporary folders.
#
#   arcflash/tests/run.sh [name...]     all tests, or only test_<name>.py
#
# The launcher tests need Linux with bash 5, flock and setsid. On a Mac run this script in a container that has python3. The tests that
# compare with git history (attribution, upstream drift) are skipped where git or the history is not available, so run them on the host too.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
export PYTHONDONTWRITEBYTECODE=1
files=(test_*.py)
if (( $# )); then files=(); for n in "$@"; do files+=("test_${n#test_}.py"); done; fi
fail=0
for f in "${files[@]}"; do
  f="${f%.py}"; f="${f%.py}.py"
  echo "== $f"
  if [[ "$f" == test_launcher.py || "$f" == test_swap.py ]] && python3 -c 'import pytest' 2>/dev/null; then
    # Slow because of many processes: split over four workers.
    names="$(python3 -m pytest -p no:cacheprovider --collect-only -q "$f" 2>/dev/null | grep '::')"
    if [[ -z "$names" ]]; then echo "no tests found in $f"; fail=1; continue; fi
    printf '%s\n' "$names" | xargs -P "${TEST_JOBS:-4}" -n 4 python3 -m pytest -p no:cacheprovider -q || fail=1
  else
    python3 -m unittest -q "${f%.py}" || fail=1
  fi
done
exit "$fail"
