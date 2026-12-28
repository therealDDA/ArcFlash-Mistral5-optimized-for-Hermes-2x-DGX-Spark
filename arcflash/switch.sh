#!/usr/bin/env bash
# Changes the preset in arcflash/local.sh, checks it on both nodes and restarts the pair with it.
#
#   arcflash/switch.sh                    show the presets and the active one
#   arcflash/switch.sh agents             switch and restart
#   arcflash/switch.sh agents --no-restart   only write local.sh
#
# Only the AF_PROFILE line changes. Lines in local.sh that override a value of the new preset keep doing so and are listed.
# When the check fails, local.sh gets its old content back and the running pair keeps serving.
set -uo pipefail
# shellcheck source=config.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/config.sh"

name="" restart=1
for a in "$@"; do
  case "$a" in
    --no-restart) restart=0 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    -*) die "unknown option $a, see --help" ;;
    *) name="$a" ;;
  esac
done

af_load_config --no-pair >/dev/null
if [[ -z "$name" ]]; then
  for f in "$af_dir"/presets/*.conf; do
    p="$(basename "$f" .conf)"
    printf '%s %-10s %s\n' "$([[ "$p" == "$AF_PROFILE" ]] && echo '*' || echo ' ')" "$p" "$(sed -n 's/^@about //p' "$f")"
  done
  exit 0
fi
[[ "$name" =~ ^[a-z0-9][a-z0-9_-]*$ && -f "$af_dir/presets/$name.conf" ]] || die "unknown preset $name. arcflash/switch.sh without arguments lists them"

# write_local FILE   replaces local.sh in one step
write_local() { sync "$1" 2>/dev/null; chmod --reference="$af_dir/local.sh" "$1" 2>/dev/null; mv -f "$1" "$af_dir/local.sh"; }

touch "$af_dir/local.sh"
cp -p "$af_dir/local.sh" "$af_tmp/before"
new="$(mktemp "$af_dir/.local.sh.XXXXXX")"
python3 -I - "$af_dir/local.sh" "$name" > "$new" <<'PY' || { rm -f "$new"; die "could not rewrite local.sh"; }
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
line, rx = f"AF_PROFILE={sys.argv[2]}", re.compile(r"^(\s*)(?:export\s+)?AF_PROFILE=.*$", re.M)
hits = list(rx.finditer(text))
if hits:                                       # the last assignment is the one that counts
    m = hits[-1]
    text = text[:m.start()] + m[1] + line + text[m.end():]
else:
    text += ("" if not text or text.endswith("\n") else "\n") + line + "\n"
sys.stdout.write(text)
PY
write_local "$new"

if grep -qz '^AF_PROFILE=' "$af_tmp/env"; then
  warn "AF_PROFILE is also set in the environment and wins over local.sh. Unset it"
fi
unset AF_PROFILE
af_py "$af_dir/lib/af_config.py" overrides --presets "$af_dir/presets" --name "$name" --local "$af_tmp/local" | while IFS= read -r l; do
  warn "local.sh keeps $l"
done
log "local.sh now has AF_PROFILE=$name"
[[ "$restart" == 1 ]] || exit 0

if ! env -u AF_PROFILE bash "$af_dir/lib/boot.sh" start --check; then
  back="$(mktemp "$af_dir/.local.sh.XXXXXX")"
  cat "$af_tmp/before" > "$back" && write_local "$back"
  die "the check failed. local.sh has its old content again and nothing was restarted"
fi
exec env -u AF_PROFILE bash "$af_dir/lib/boot.sh" start
