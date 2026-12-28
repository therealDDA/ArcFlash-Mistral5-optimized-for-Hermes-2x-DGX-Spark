#!/usr/bin/env bash
# Starts the engine as two emulated ranks whose settings do not fit together. Every case must end with an error exit and a
# message on both ranks within the time limit, never with a hang.
#
# Needs the emulator build of the engine (build/e2e/main) and a tiny model, both made by tools/tinymodel/run_e2e.sh. Runs inside
# the dev container, in an emulator slot, because every start runs the RDMA self test and the last case loads the model:
#   slot.sh emu 2 podman run --rm --entrypoint "" --memory 4g --shm-size 256m -v "$PWD:/src" -v arcflash-e2e:/e2e -w /src IMAGE bash tests/af/seq_disagree.sh
B=${1:-build/e2e} M=${2:-$(ls -dt /e2e/models/small-* 2>/dev/null | head -1)}; OUT=$B/disagree; mkdir -p "$OUT"
export EMU_HOME=$PWD/tools/gpuemu EMU_CACHE=${EMU_CACHE:-/e2e/jit} EMU_WORKERS=${EMU_WORKERS:-3} EMU_JIT_JOBS=2 AF_TINY_MODEL=1 NC_RDMA_PROXY_CPU=-1 NC_KV_POOL_PAGES=160 NC_SPARK_MEM_RESERVE_GIB=5
port=29600 bad=0
t() { # name, settings of rank 0, settings of rank 1, MAX_BATCH of rank 0, of rank 1, text that both ranks must print
  local r rc=() p=() ok=PASS s=$SECONDS a; port=$((port + 7)); rm -f "$OUT"/[01].log
  a=(--model-dir "$M" --tp 2 --master 127.0.0.1 --master-port $port --max-seq-len 16384 --slots 2 --mtp 3)
  env $2 timeout 600 "$B/main" "${a[@]}" --max-batch "$4" --rank 0 --serve-socket /tmp/seq_disagree.sock > "$OUT/0.log" 2>&1 & p[0]=$!
  env $3 timeout 600 "$B/main" "${a[@]}" --max-batch "$5" --rank 1 > "$OUT/1.log" 2>&1 & p[1]=$!
  for r in 0 1; do wait "${p[$r]}"; rc[$r]=$?; [[ ${rc[$r]} -eq 1 ]] && grep -q "Refusing to start: .*$6" "$OUT/$r.log" || ok=FAIL; done
  [[ $ok == PASS ]] || bad=1
  echo "[$ok] $1: exit ${rc[0]} / ${rc[1]} after $((SECONDS - s)) s"
  for r in 0 1; do grep -h "seq-trunk" "$OUT/$r.log" | sed "s/^/  rank $r: /"; done
}
on=AF_TP2_SEQ_TRUNK=1
t "trunk on rank 0 only"          $on                               AF_TP2_SEQ_TRUNK=0 4096 4096 "AF_TP2_SEQ_TRUNK .* differs between the two ranks"
t "other stripe size"             "$on AF_TP2_SEQ_STRIPE_PAIRS=2"   $on                4096 4096 "AF_TP2_SEQ_STRIPE_PAIRS .* differs between the two ranks"
t "other MAX_BATCH, trunk off"    X=1                               X=1                4096 2048 "MAX_BATCH .* differs between the two ranks"
t "MAX_BATCH too large, trunk off" X=1                              X=1                40000 40000 "MAX_BATCH=40000 is above"
t "MAX_BATCH no multiple of 256"  $on                               $on                4100 4100 "multiple of 256"
t "no RDMA"                       "$on NC_RDMA_MESH=0"              "$on NC_RDMA_MESH=0" 4096 4096 "does not fit this model"
exit $bad
