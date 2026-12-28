# shellcheck shell=bash
# Adapter for scripts/tp4_cluster.sh. Upstream's NFS sidecar functions are used as they are, with our own container, image and volume
# names, so they never touch an upstream launch. Runs in a subshell: nothing upstream defines leaks into the launcher.
# tests/test_upstream_drift.py fails when a function or variable named here disappears upstream.
[[ -z "${af_upstream_loaded:-}" ]] || return 0
af_upstream_loaded=1

af_nfs_name=arcflash-m5-nfs
af_nfs_image=arcflash-m5-nfsd:local
af_nfs_volume=arcflash-m5-model

# shellcheck disable=SC2034  # read by the sourced file
af_upstream_env() {
  local head_ip="$1" worker_ip="$2"
  ROOT="$af_root"
  STATE_DIR="$af_state"
  RUN_DIR="$AF_RUN_DIR"
  TP=2
  DRY_RUN=0
  WORKER1="$AF_WORKER"
  SSH_OPTS="$AF_SSH_OPTS"
  REMOTE_TIMEOUT="$AF_SSH_TIMEOUT"
  MASTER_ADDR="$head_ip"
  LINK_HEAD_ADDR=([1]="$head_ip")
  LINK_WORKER_ADDR=([1]="$worker_ip")
  WORKER_WEIGHTS=nfs
  MODEL_DIR="$AF_MODEL_DIR"
  CONTAINER_NAME="$AF_CONTAINER"
  TP4_IMAGE="$AF_IMAGE"
  TP4_PIN_IMAGE=alpine:latest
  TP4_PIN_WEIGHTS=1
  NFS_DOCKER=1
  NFS_DOCKER_CONTAINER="$af_nfs_name"
  NFS_DOCKER_IMAGE="$af_nfs_image"
  NFS_SERVER="$head_ip"
  NFS_PORT="$AF_NFS_PORT"
  NFS_EXPORT_ID="$AF_NFS_EXPORT_ID"
  NFS_MODEL_PATH="$AF_MODEL_DIR"
  NFS_MODEL_VOLUME="$af_nfs_volume"
  NFS_OPTS="ro,nfsvers=4.2,port=${AF_NFS_PORT},rsize=1048576,wsize=1048576,hard,proto=tcp,nconnect=8,timeo=600,retrans=2"
  active_worker_ids() { echo 1; }
  # shellcheck source=../../scripts/tp4_cluster.sh
  source "$af_root/scripts/tp4_cluster.sh"
  # Upstream calls ssh directly. These two replacements keep every remote command behind af_gate.
  wssh_n() { shift; af_ssh "$@"; }
  wsh_n() { af_ssh_script "$2"; }
}

# Starts the read-only export on this machine and checks that the worker can read it.
af_nfs_prepare() {
  (
    af_upstream_env "$1" "$2"
    tp4_ensure_nfs_export && tp4_nfs_volume 1 "$af_nfs_volume" "$AF_MODEL_DIR" tekken.json
  )
}

# Removes what af_nfs_prepare created. Only our own names.
af_nfs_remove() {
  af_ssh docker rm -f "$af_nfs_volume-pin" >/dev/null 2>&1
  af_ssh docker volume rm "$af_nfs_volume" >/dev/null 2>&1
  docker rm -f "$af_nfs_name" >/dev/null 2>&1
  return 0
}
