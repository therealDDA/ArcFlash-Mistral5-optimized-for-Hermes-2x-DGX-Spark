# Cluster day

The commands for a day on two Sparks that normally serve another model. The day needs the owner's go-ahead. [FIRST_DAY.md](FIRST_DAY.md)
gives the reasons for the order. Every time below is an **estimate**, computed from upstream's published speeds, not a measurement.

Everything runs on rank 0 in the folder of this repository, inside `tmux`. Rank 1 is reached with the `AF_WORKER` of `arcflash/local.sh`.
A gate that says **no-go** ends the day at the last good state: go to [Back](#back).

## Values for this day

Paste this into every new shell. Adapt the first three lines.

```bash
W=user@spark-2                                    # rank 1, as in arcflash/local.sh
OLD_START="sudo spark-model deepseek"             # the command that starts the other model
OLD_URL=http://127.0.0.1:8888                     # where it answers
DAY=~/cluster-day; mkdir -p "$DAY"
AB="python3 arcflash/bench/ab.py"
both() { bash -c "$1"; ssh -n "$W" "$1"; }        # the same command on both nodes
models() { curl -s "$1/v1/models" | python3 -c 'import json, sys; print(*[m["id"] for m in json.load(sys.stdin)["data"]])'; }
free_gib() { both "awk '/MemAvailable/ {printf \"%.1f GiB available\n\", \$2 / 1048576}' /proc/meminfo"; }
```

## Before the day, while the other model serves

Allow half a day, mostly for copying. Read the operating notes of these machines first (`~/.agents/sparks.md` where it exists).

| # | Do | Go if |
|---|---|---|
| a | On the build machine: `make test-host` and `arcflash/tests/run.sh` for the exact commit | both pass |
| b | `$AB check` | every line says `ok`, and none says `not in this engine` |
| c | Build both engines, see below | two ids are written down |
| d | Weights and `nc_pca256.bin` on both nodes, about 185 GiB each: [INSTALL.md](INSTALL.md), section 2 | `df -h ~` leaves 40 GiB on both |
| e | `arcflash/local.sh` holds `AF_PORT=8890` | clients of the other model never meet this server |
| f | `./start-arcflash.sh --check` | the only `FAIL` lines are the other model's container and the memory it uses |
| g | Write down how the other model runs, see below | the files are in `$DAY` |

**c.** Build on another arm64 machine, because compiling next to a loaded model can exhaust the memory. Upstream's engine is the baseline.

```bash
arcflash/build.sh --tests --save runtime.tar
git worktree add --detach ../upstream-engine 8300e53
B="arcflash-m5-build:$(sha256sum arcflash/docker/Dockerfile.build | cut -c1-12)"            # on a Mac: shasum -a 256
docker run --rm --entrypoint "" -v "$(cd ../upstream-engine && pwd):/src" -w /src "$B" \
  make -j6 TARGET=spark BUILD_DIR=build build/nemochonk_engine build/libnc_shm.so
python3 -I arcflash/lib/af_dist.py --root ../upstream-engine pack --build ../upstream-engine/build --dist arcflash/dist
arcflash/build.sh --list                                                                     # both ids
AF_ALLOW_REMOTE=1 arcflash/ship.sh --engine ID --image runtime.tar user@spark-1 user@spark-2  # once for each id
```

Copy `arcflash/state/build/test_kernels` to `~/af-tests/` on both Sparks. If you build on rank 0 after all, do it after step 0 and run
`sudo systemctl restart docker` afterwards, while nothing serves. Never run `docker system prune -a` on these machines.

**d.** A download next to a serving engine needs a memory limit, or it can push the engine out:

```bash
systemd-run --user --scope -p MemoryMax=1500M -- env HF_HUB_DISABLE_XET=1 hf download REPOSITORY --revision REVISION --local-dir FOLDER --max-workers 4
```

**g.**

```bash
both 'hostname; docker ps --format "{{.Names}} {{.Image}} {{.Status}}"; systemctl list-units --type=service,timer --state=active --no-legend | grep -i -e spark -e deepseek -e watchdog; nvidia-smi --query-gpu=clocks.max.graphics,clocks.current.graphics --format=csv' | tee "$DAY/before.txt"
curl -s "$OLD_URL/health" | tee "$DAY/before-health.json"
models "$OLD_URL" | tee "$DAY/before-model.txt"
```

Also run that model's own short benchmark once and keep the output in `$DAY`. From `before.txt`, write down **the units to stop** (service and
watchdog timer), and whether the GPU clock is capped. A cap stays on during the day. It lowers every absolute number, but not the comparisons.

## The day

Set the two ids first: `U=...` (upstream) and `A=...` (this build), then `echo "AF_ENGINE=$A" >> arcflash/local.sh`.

| Step | What | Time | Sum |
|---|---|---:|---:|
| 0 | Stop the other model | 10 min | 0:10 |
| 1 | Kernel tests on each node | 15 min | 0:25 |
| 2 | Fabric and first start | 10 min | 0:35 |
| 3 | Upstream against this build with every knob off | 35 min | 1:10 |
| 4 | The corrections | 30 min | 1:40 |
| 5 | Split pool with 4,194,304 tokens | 75 min | 2:55 |
| 6 | Everything on | 30 min | 3:25 |
| 7 | One part off at a time | 3:00 h | 6:25 |
| 8 | Soak | 105 min | 8:10 |
| 9 | Break it | 30 min | 8:40 |
| 10 | Decide | | |

**Half a day**: steps 0 to 6, then [Back](#back). Add 10 minutes for that at the end of every plan.

### 0. Stop the other model

```bash
sudo systemctl stop UNIT.timer UNIT.service       # the names from before.txt, watchdog first
both 'docker ps; nvidia-smi --query-compute-apps=pid,name --format=csv'; free_gib
```

Clear that engine's spill folders as its notes say.
**Go** if no container and no compute process is left and both nodes have more than 110 GiB available.
**No-go**: find what holds the memory. Do not start anything next to it.

### 1. Kernel tests

```bash
IMG="$(arcflash/build.sh --print-image)"
T="docker run --rm --gpus all --entrypoint '' -v \$HOME/af-tests:/b:ro $IMG /b/test_kernels"
bash -c "$T" 2>&1 | tee "$DAY/kernels-0.txt" | tail -n 5; ssh -n "$W" "$T" 2>&1 | tee "$DAY/kernels-1.txt" | tail -n 5
```

**Go** if every suite passes on both nodes. **No-go** if one fails on either: the toolkit, driver or a kernel is wrong and later numbers
mean nothing.

### 2. Fabric and first start

```bash
./start-arcflash.sh AF_PROFILE=upstream AF_ENGINE=$U
arcflash/status.sh; free_gib
```

**Go** if the start ends with code 0 and reports two rails and RDMA active on both ranks. **No-go** with one rail or NCCL instead of
RDMA: [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

### 3. Baseline and neutrality

```bash
$AB run neutral --set AF_ENGINE=$U --set arcflash:AF_ENGINE=$A
```

**Go** if both hold:

1. `arcflash` is `SAME`, and `exact` says that all judged cases have the control's tokens.
2. The control reads `prefill/131072` at 2,790 tok/s or more (upstream published 2,877) and `decode/c1` at 47.7 tok/s or more (50.2).

**No-go** on 1: a hook changes something with its knob off. On 2, look for the reason first: a clock cap, heat, one rail, a missing sidecar. With a known
clock cap, write the control down as today's baseline and go on.

### 4. The corrections

```bash
$AB run full --arms sprint --suites quick checks
```

**Go** if `sprint` is not `FAILED` and no case is slower by more than 2%. Other tokens than upstream are possible here, because some corrections
change results that were wrong. Look at the first difference by hand if there is one.
**No-go** if it crashes: serve nothing from this build.

### 5. Split pool

```bash
$AB run kv --arms split,split-4m
```

**Go** if both arms find all codes, the score stays inside its limit, `prefill/131072` loses less than 1% and `decode/c1` less than 3%, and the
line `lowest free memory` stays at 3.0 GiB or more on both ranks.
**If not**: go on with `sprint` in place of `turbo` and leave out step 6 and 7. Run single matrices instead (`moe`, `trunk`, `decode`).

### 6. Everything on

```bash
$AB run full --arms max --suites quick checks
```

**Go** if `max` is not `FAILED`. The table says how much there is to gain in total. Compare with the goals in [RESULTS.md](RESULTS.md).
**If it fails**, skip step 7 and find the part with the matrix of each stream, in this order: `moe`, `trunk`, `seq`, `decode`, `sessions`, `mem`.

### 7. One part off at a time

```bash
RUNTIME=no-m128,no-train,no-early,no-pipe2,no-ag-pack,no-ag-stream,no-balanced,no-draft-cal,no-alloc-cal,no-nobcast,no-conf-cap,no-k0,no-mixed,no-canon,no-prewarm,no-epi,no-yield,no-order
$AB run ablation --arms $RUNTIME --budget 180
```

These switch without a restart. The parts that need restarts take about 6 hours more, so choose the ones that matter, about 25 minutes
each: `$AB run ablation --arms no-seq,no-b8,no-wide8,no-arena --budget 100`.

The result speaks about the part that was off: `NEEDED` earns its place, `NO EFFECT` can go, `DROP` makes things worse.
Then test the reduced set together, because gains do not add up:

```bash
$AB run full --arms max --suites quick checks --set max:AF_...=0        # one --set for every part that was dropped
```

**Go** if this is not slower than step 6.

Two rules for later days. A knob that wins by switching is confirmed once with `--restarts`, because a graph captured before the switch could hide
or fake a gain. Chunks above 16,384 rows (`AF_CHUNK`) are in no matrix: they cost memory on both ranks, so try them last and alone.

### 8. Soak

```bash
$AB solo max --suites "long 1000000" "mixed 131072x4" "sessions 8x3" "fanout 8x4" "late 131072x3"
./start-arcflash.sh AF_PROFILE=max
M="$(models http://127.0.0.1:8890 | cut -d' ' -f1)"
for i in $(seq 6); do python3 arcflash/lib/af_smoke.py --url http://127.0.0.1:8890 --model "$M" --salt "soak-$i"; free_gib; sleep 300; done 2>&1 | tee "$DAY/soak.txt"
```

The first command is a prompt of 1M tokens with codes in it, then eight prompts of 500,000 tokens at once, then mixed load. During the loop, let a real client
work on port 8890, with an image in the middle of a long prompt.

**Go** if all codes were found, no line says `FAIL`, `arcflash/state/memguard.txt` reports nothing, and free memory does not keep falling
from quarter to quarter of the first command or during the loop.
**No-go**: lower `AF_POOL_TOKENS` or `AF_PREFIX_ENTRIES` and repeat, or serve `sprint`.

### 9. Break it

```bash
bash arcflash/systemd/supervise.sh AF_PROFILE=max 2>&1 | tee "$DAY/drill.txt" &
ssh -n "$W" docker kill arcflash-m5               # during a long prompt from a client
```

**Go** if a capture appears in `arcflash/archive`, both ranks go down, and the supervisor ends with code 1 (systemd would start it again). The next start
answers correctly. **No-go** means: do not leave it running unattended.

### 10. Decide

The owner decides what serves tonight. To keep this build, set `AF_PROFILE`, `AF_ENGINE` and the accepted knobs in `arcflash/local.sh` and install the unit of
[INSTALL.md](INSTALL.md), section 7. Moving it to port 8888 is a separate decision. Otherwise go back.

## Back

About 10 minutes, possible at any time, also in the middle of a benchmark (Ctrl-C first):

```bash
./stop-arcflash.sh
both 'docker ps -a --format "{{.Names}} {{.Status}}" | grep arcflash-m5'          # has to print nothing
free_gib                                                                          # as in step 0
$OLD_START
until curl -sf "$OLD_URL/health"; do sleep 10; done
models "$OLD_URL" | diff - "$DAY/before-model.txt" && echo same model
both 'docker ps --format "{{.Names}} {{.Image}} {{.Status}}"'                     # compare with before.txt
```

1. If `./stop-arcflash.sh` fails: `both 'docker rm -f arcflash-m5'`.
2. If an image was built on rank 0 today: `sudo systemctl restart docker` before `$OLD_START`.
3. If `$OLD_START` bypasses the switch command of these machines, clear the spill folders on both nodes first and start the watchdog timer again.
4. Send one real request and run the short benchmark from the day before. Its numbers have to match.

Nothing of the other model is changed during the day: its files, images and units stay where they are. Results stay in `arcflash/results`.

## Reading the results

`$AB report FOLDER` prints the tables again, `--all` with every metric. `$AB plan MATRIX` shows what a run would do and how long it takes.
`$AB run --resume FOLDER` goes on after an interruption, a crash of the machine or a used up budget.

The order is control, arm, arm, control. Both controls around an arm show how far the machine drifted, and every arm visit is compared with the
control value at its own moment.

| Result | Meaning | Do |
|---|---|---|
| `KEEP` | faster by more than 1% and more than twice the difference between the controls, in both visits, nothing slower | candidate, test it with the others |
| `NO GAIN` | nothing that can be told from the machine | leave it off |
| `HURTS` | slower by the same rule | leave it off |
| `MIXED` | some cases faster, others slower | decide by what is served |
| `OPEN` | the controls differ by more than 2%, or it was not measured | run again with `--blocks 2`, after looking at temperature |
| `FAILED` | other tokens where none may change, a lost code, a worse score, or two crashes | off, and fix it |
| `SAME`, `MOVED` | only for arms that must not change anything | `MOVED` needs an explanation |
| `NEEDED`, `NO EFFECT`, `DROP` | only in `ablation`, about the part that was off | keep, simplify, remove |

In the tables:

- `controls differ` is the noise. A change is worth reading only if it is more than twice as large.
- `NOT SHOWN`: cases that this knob cannot touch moved just as much, so it was the machine.
- `exact`: tokens of greedy replies. Knobs of class `SAME_BITS` have to give all of them. `Not judged` means that the control did not repeat
  itself, which is normal with several clients.
- `score`: nats per token, positive is worse. The limit for knobs that may change rounding is 0.002, a first guess to be corrected after the first runs.
- `lowest free memory` per rank. Below 3 GiB a preset is not fit to serve.
- `NOTE, disturbed in every attempt`: heat, another process or another client. Do not use that row.
- `settings of all KEEP arms` is a candidate, not a result, until it ran as one arm.

Only a result with its folder goes into [RESULTS.md](RESULTS.md), and only its measured numbers are ever quoted.
