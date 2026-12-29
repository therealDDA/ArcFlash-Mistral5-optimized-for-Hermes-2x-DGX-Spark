#!/usr/bin/env bash
# Downloads a NemoChonk-Flash FITQ2 checkpoint, verifies fitq_manifest.json.sha256 when present,
# builds the nc_pca256.bin draft head via tools/af_pca.py when missing, and optionally mirrors
# the folder to rank 1.
#
#   arcflash/download.sh [options]
#
# Options:
#   --derisk           download Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw
#                      into $HOME/models/hf/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw
#   --dir PATH         target directory on rank 0
#   --revision REV     optional Hugging Face revision to pin
#   --skip-pca         do not build nc_pca256.bin when missing
#   --sync-worker      mirror the downloaded folder and nc_pca256.bin to rank 1 via rsync
#   --no-sync-worker   do not auto-sync even when AF_WORKER_WEIGHTS=local in arcflash/local.sh
#   --worker TARGET    rank 1 ssh target (overrides AF_WORKER)
#   --dry-run          print exact download, manifest check, PCA and sync commands, change nothing
#   -h, --help         show this help
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
repo_root="$(dirname -- "$here")"

PREVIEW_REPO="Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw"
PREVIEW_DIR="$HOME/models/hf/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw"
DERISK_REPO="Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw"
DERISK_DIR="$HOME/models/hf/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw"

derisk=0
target_dir=""
revision=""
skip_pca=0
sync_worker=""
worker_cli=""
dry_run=0

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
say() { printf '[download] %s\n' "$*"; }
warn() { printf '[download] WARN: %s\n' "$*" >&2; }
die() { printf '[download] ERROR: %s\n' "$*" >&2; exit 2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --derisk) derisk=1 ;;
    --dir)
      [ $# -ge 2 ] || die "--dir needs a path"
      target_dir="$2"
      shift
      ;;
    --dir=*) target_dir="${1#*=}" ;;
    --revision)
      [ $# -ge 2 ] || die "--revision needs a value"
      revision="$2"
      shift
      ;;
    --revision=*) revision="${1#*=}" ;;
    --skip-pca) skip_pca=1 ;;
    --sync-worker) sync_worker=1 ;;
    --no-sync-worker) sync_worker=0 ;;
    --worker)
      [ $# -ge 2 ] || die "--worker needs a target"
      worker_cli="$2"
      shift
      ;;
    --worker=*) worker_cli="${1#*=}" ;;
    --dry-run) dry_run=1 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option $1, see --help" ;;
  esac
  shift
done

# Read fallback settings from arcflash/local.sh without clobbering process environment.
local_file="${ARCFLASH_LOCAL_FILE:-$here/local.sh}"
local_worker=""
local_worker_weights=""
local_ssh_opts=""
local_container=""
local_python=""
if [ "${ARCFLASH_NO_LOCAL:-0}" != 1 ] && [ -f "$local_file" ]; then
  if bash -n "$local_file" 2>/dev/null; then
    local_vals="$(
      (
        unset AF_WORKER AF_WORKER_WEIGHTS AF_SSH_OPTS AF_CONTAINER AF_PYTHON
        # shellcheck source=/dev/null
        source "$local_file" >/dev/null 2>&1 || true
        printf 'AF_WORKER=%s\n' "${AF_WORKER:-}"
        printf 'AF_WORKER_WEIGHTS=%s\n' "${AF_WORKER_WEIGHTS:-}"
        printf 'AF_SSH_OPTS=%s\n' "${AF_SSH_OPTS:-}"
        printf 'AF_CONTAINER=%s\n' "${AF_CONTAINER:-}"
        printf 'AF_PYTHON=%s\n' "${AF_PYTHON:-}"
      )
    )"
    while IFS='=' read -r k v; do
      case "$k" in
        AF_WORKER) local_worker="$v" ;;
        AF_WORKER_WEIGHTS) local_worker_weights="$v" ;;
        AF_SSH_OPTS) local_ssh_opts="$v" ;;
        AF_CONTAINER) local_container="$v" ;;
        AF_PYTHON) local_python="$v" ;;
      esac
    done <<< "$local_vals"
  else
    warn "$local_file has a syntax error, ignoring it"
  fi
fi

worker="${worker_cli:-${AF_WORKER:-$local_worker}}"
worker_weights="${AF_WORKER_WEIGHTS:-${local_worker_weights:-auto}}"
ssh_opts_str="${AF_SSH_OPTS:-${local_ssh_opts:--o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new}}"
container="${AF_CONTAINER:-${local_container:-arcflash-m5}}"
pca_py="${AF_PYTHON:-$local_python}"
if [ -z "$pca_py" ]; then
  if [ -x "$repo_root/.venv/bin/python" ]; then
    pca_py="$repo_root/.venv/bin/python"
  else
    pca_py="python3"
  fi
fi

if [ "$derisk" = 1 ]; then
  repo_id="$DERISK_REPO"
  default_dir="$DERISK_DIR"
else
  repo_id="$PREVIEW_REPO"
  default_dir="$PREVIEW_DIR"
fi

if [ -z "$target_dir" ]; then
  target_dir="$default_dir"
fi
case "$target_dir" in
  "~") target_dir="$HOME" ;;
  "~"/*) target_dir="$HOME/${target_dir#~/}" ;;
esac

if [ -z "$sync_worker" ]; then
  if [ -n "$worker" ] && [ "$worker_weights" = "local" ]; then
    sync_worker=1
  else
    sync_worker=0
  fi
fi

if [ "$sync_worker" = 1 ]; then
  [ -n "$worker" ] || die "--sync-worker needs AF_WORKER (in arcflash/local.sh, env, or --worker TARGET)"
  case "$worker" in
    *[!A-Za-z0-9@._-]*|-*) die "invalid worker target: $worker" ;;
  esac
fi

on_spark() {
  [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = aarch64 ] || return 1
  local prod=""
  prod="$(cat "${ARCFLASH_SYSFS:-/sys}/class/dmi/id/product_name" 2>/dev/null || true)"
  case "$prod" in
    *DGX*Spark*|*GX10*|*GB10*|*GN100*|*PGX*|*EdgeXpert*|*ZGX*|*AI*TOP*ATOM*) return 0 ;;
  esac
  [ "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -c GB10 || true)" != 0 ]
}

container_running() {
  command -v docker >/dev/null 2>&1 || return 1
  [ "$(docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null || true)" = "true" ]
}

systemd_user_ok() {
  command -v systemd-run >/dev/null 2>&1 || return 1
  local st=""
  st="$(systemctl --user is-system-running 2>/dev/null || true)"
  [ "$st" = "running" ] || [ "$st" = "degraded" ]
}

run_cmd() {
  if [ "$dry_run" = 1 ]; then
    printf '+'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

# Resolve HF downloader: hf -> huggingface-cli -> python huggingface_hub
dl_tool=""
dl_cmd=()
if command -v hf >/dev/null 2>&1; then
  dl_tool="$(command -v hf)"
elif [ -x "$HOME/.local/bin/hf" ]; then
  dl_tool="$HOME/.local/bin/hf"
elif [ -x "$repo_root/.venv/bin/hf" ]; then
  dl_tool="$repo_root/.venv/bin/hf"
fi

if [ -n "$dl_tool" ]; then
  dl_cmd=("$dl_tool" download "$repo_id" --local-dir "$target_dir")
  if [ -n "$revision" ]; then
    dl_cmd+=(--revision "$revision")
  fi
else
  if command -v huggingface-cli >/dev/null 2>&1; then
    dl_tool="$(command -v huggingface-cli)"
  elif [ -x "$HOME/.local/bin/huggingface-cli" ]; then
    dl_tool="$HOME/.local/bin/huggingface-cli"
  elif [ -x "$repo_root/.venv/bin/huggingface-cli" ]; then
    dl_tool="$repo_root/.venv/bin/huggingface-cli"
  fi
  if [ -n "$dl_tool" ]; then
    dl_cmd=("$dl_tool" download "$repo_id" --local-dir "$target_dir")
    if [ -n "$revision" ]; then
      dl_cmd+=(--revision "$revision")
    fi
  elif "$pca_py" -c 'import huggingface_hub' >/dev/null 2>&1; then
    dl_cmd=("$pca_py" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], revision=sys.argv[3] or None)' "$repo_id" "$target_dir" "$revision")
  elif [ "$dry_run" = 1 ]; then
    say "note: hf/huggingface-cli not in PATH; showing default hf command"
    dl_cmd=(hf download "$repo_id" --local-dir "$target_dir")
    if [ -n "$revision" ]; then
      dl_cmd+=(--revision "$revision")
    fi
  else
    die "no Hugging Face downloader found (hf, huggingface-cli, or python huggingface_hub). Install with: pip install huggingface_hub"
  fi
fi

# Wrap download with MemoryMax=1500M if arcflash-m5 is currently serving on this host.
full_dl_cmd=(env HF_HUB_DISABLE_XET=1 "${dl_cmd[@]}")
if container_running; then
  if systemd_user_ok; then
    say "container $container is running; capping download memory with systemd-run (MemoryMax=1500M)"
    full_dl_cmd=(systemd-run --user --scope -p MemoryMax=1500M "${full_dl_cmd[@]}")
  else
    warn "container $container is running and systemd-run --user is unavailable; download will not be memory-capped (Spark guardrail: MemoryMax=1500M)"
  fi
fi

say "repo: $repo_id"
say "dir:  $target_dir"

# 1. Download checkpoint
if [ "$dry_run" = 0 ]; then
  mkdir -p "$target_dir"
fi
run_cmd "${full_dl_cmd[@]}"

# 2. Verify fitq_manifest.json.sha256 when present
sha_cmd=()
if command -v sha256sum >/dev/null 2>&1; then
  sha_cmd=(sha256sum -c fitq_manifest.json.sha256)
else
  sha_cmd=(shasum -a 256 -c fitq_manifest.json.sha256)
fi

if [ "$dry_run" = 1 ]; then
  say "manifest check (when fitq_manifest.json.sha256 is present):"
  printf '+ (cd %q &&' "$target_dir"
  printf ' %q' "${sha_cmd[@]}"
  printf ')\n'
elif [ -f "$target_dir/fitq_manifest.json.sha256" ]; then
  say "verifying fitq_manifest.json.sha256"
  (cd "$target_dir" && "${sha_cmd[@]}") || die "fitq_manifest.json.sha256 verification failed"
else
  say "no fitq_manifest.json.sha256 in $target_dir, skipping manifest check"
fi

# 3. Build nc_pca256.bin sidecar when missing
pca_out="$target_dir/nc_pca256.bin"
if [ "$skip_pca" = 1 ]; then
  say "skipping nc_pca256.bin generation (--skip-pca)"
elif [ -f "$pca_out" ]; then
  say "nc_pca256.bin already present in $target_dir"
else
  say "building nc_pca256.bin draft head via tools/af_pca.py"
  run_cmd "$pca_py" -IB "$repo_root/tools/af_pca.py" --model-dir "$target_dir" --out "$pca_out" --rank 256
fi

# 4. Optionally mirror to rank 1
if [ "$sync_worker" = 1 ]; then
  if [ "$dry_run" = 0 ] && [ "${AF_ALLOW_REMOTE:-0}" != 1 ] && ! on_spark; then
    die "this machine is not a DGX Spark, so worker sync is refused. Set AF_ALLOW_REMOTE=1 to override"
  fi
  if [[ "$target_dir" == "$HOME"/* ]]; then
    worker_dir="${target_dir#"$HOME"/}"
  else
    worker_dir="$target_dir"
  fi
  ssh_opts=()
  read -r -a ssh_opts <<< "$ssh_opts_str"
  say "syncing $target_dir to $worker:$worker_dir"
  run_cmd ssh ${ssh_opts[@]+"${ssh_opts[@]}"} -- "$worker" "mkdir -p $(printf '%q' "$worker_dir")"
  run_cmd rsync -a -e "ssh $ssh_opts_str" "$target_dir/" "$worker:$worker_dir/"
fi

say "done"
