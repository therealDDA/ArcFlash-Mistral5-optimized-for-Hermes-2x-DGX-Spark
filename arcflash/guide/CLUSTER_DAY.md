# Cluster day

The commands for a day on two Sparks that normally serve another model. The day needs the owner's go-ahead. [FIRST_DAY.md](FIRST_DAY.md)
gives the reasons for the order. Every time below is an **estimate**, computed from upstream's published speeds,
unless the text says that it was measured.

Everything runs on rank 0 in the folder of this repository, inside `tmux`. Rank 1 is reached with the `AF_WORKER` of `arcflash/local.sh`.
A gate that says **no-go** ends the day at the last good state: go to [Back](#back).

## To confirm on the machine

Only read, and only after the people who use the running model have agreed to it. The answers complete the `AF_OTHER_` lines of `arcflash/local.sh`
(examples in `arcflash/local.sh.example`), and `arcflash/swap.sh` relies on them. Do nothing below this block while one answer is missing.

```bash
W=user@spark-2                                    # rank 1
both() { bash -c "$1"; ssh -n "$W" "$1"; }        # the same command on both nodes
```

| Question | Command | Goes to |
|---|---|---|
| Which recipe does the switch command start, the one that runs now or an older one? | `cat "$(command -v spark-model)"` and compare the folder in it with `docker inspect -f '{{.Name}} {{.Config.Image}} {{index .Config.Labels "com.docker.compose.project.working_dir"}} {{range .Mounts}}{{.Source}} {{end}}' $(docker ps -q)` | `AF_OTHER_START`, `AF_OTHER_FILES` |
| Which containers and images belong to it? | `both 'docker ps --format "{{.Names}} {{.Image}}"'` | `AF_OTHER_CONTAINERS`, `AF_OTHER_IMAGES` |
| What restarts it? | `both 'systemctl list-units --type=service,timer --state=active --no-legend; systemctl --user list-units --type=service,timer --state=active --no-legend; crontab -l; docker inspect -f "{{.Name}} restart={{.HostConfig.RestartPolicy.Name}}" $(docker ps -q)'` | `AF_OTHER_HOLD`, `AF_OTHER_RELEASE` |
| Which command stops it so that it stays down? | `systemctl cat UNIT` for each unit found above: `Restart=always` brings it back after a plain stop of the containers, `ExecStop=` shows the way that is meant | `AF_OTHER_STOP` |
| How does one see that a benchmark or another long job uses it? | `ps -eo etime,args \| grep -i bench` during one, on the machine that runs it | `AF_OTHER_BUSY` |
| Does `sudo` work without a password for these commands? | `sudo -n -l` | a password means: the swap cannot use them |
| What is free on the internal NVMe disk of both nodes? | `both 'lsblk -o NAME,TRAN,SIZE,MOUNTPOINT; df -h ~; du -sh ~/models/* 2>/dev/null'` | the next question |
| May both models stay on the internal disk? | the owner decides. ArcFlash needs about 170 GiB on each node, and 40 GiB have to stay free | without a yes: no copy, no day |
| What does the other server say to a wrong model name? | `curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{"model": "not-loaded", "max_tokens": 1, "messages": [{"role": "user", "content": "Hi"}]}'`, one short request to the running model | if it answers, clients with a wrong name do not notice a swap |

`arcflash/swap.sh status` and `arcflash/swap.sh mistral --dry-run` check most of this again without changing anything.

## Values for this day

Paste this into every new shell. Adapt the first three lines.

```bash
W=user@spark-2                                    # rank 1, as in arcflash/local.sh
OLD_START="cd ~/ArcFlash-v161 && ./start.sh"                       # the command that starts the other model, AF_OTHER_START of arcflash/local.sh
OLD_STOP="cd ~/ArcFlash-v161 && ./stop.sh"                         # and stops it, AF_OTHER_STOP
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
| b | `$AB check` | every line says `ok`, and none says `not in this engine`. If only `strict` misses `AF_STRICT_SUMS`, leave out step 7 |
| c | Build both engines, see below | two ids are written down |
| d | `both 'df -h ~'` first, on **both** nodes, then weights and `nc_pca256.bin`, about 170 GiB each: [INSTALL.md](INSTALL.md), section 2 | 210 GiB free on both before the copy, 40 GiB after it |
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

The order: wrong answers before speed, and what takes the least machine time first. Each step decides whether the next one is worth its time.

| Step | What it decides | Time | Sum |
|---|---|---:|---:|
| 0 | Stop the other model | 10 min | 0:10 |
| 1 | Kernel tests on each node: do the kernels compute the right numbers here? | 15 min | 0:25 |
| 2 | Fabric and first start: does the pair run at all? | 10 min | 0:35 |
| 3 | Mixed prompts: do requests get each other's text, in upstream's engine and in ours? | 25 min | 1:00 |
| 4 | Upstream against this build with every knob off: did we change anything by accident? | 35 min | 1:35 |
| 5 | The corrections: can `sprint` serve? | 30 min | 2:05 |
| 6 | Split pool with 4,194,304 tokens: can `turbo` serve? | 80 min | 3:25 |
| 7 | Bit by bit: which of the knobs that must not change a bit really do not? | 95 min or more | 5:00 |
| 8 | Everything on: how much is there to gain? | 70 min | 6:10 |
| 9 | One part off at a time: which knob is worth it? | 2:30 h | 8:40 |
| 10 | Soak | 105 min | 10:25 |
| 11 | Stop with session files | 45 min | 11:10 |
| 12 | Break it | 30 min | 11:40 |
| 13 | Decide | | |

Step 7 is the least certain time: it runs with float sums in a fixed order, and every knob that fails adds up to 45 minutes. On December 29, ten knobs with four starts took
25 minutes, which is less than the 0.6 hours that the plan printed, and none failed. `--budget 120` ends the step after two hours, and `--resume` goes on later.

**Half a day**: steps 0 to 7, then [Back](#back). **A long day**: steps 0 to 8, and 12. Add 10 minutes for the way back at the end of every plan.
Steps 9 and 10 need nobody in front of them and can run in a night. Step 11 is only needed before `AF_SESSION_DISK` serves.

### 0. Stop the other model

```bash
sudo systemctl stop UNIT.timer UNIT.service       # only if before.txt has any, watchdog first
bash -c "$OLD_STOP"
both 'docker ps; nvidia-smi --query-compute-apps=pid,name --format=csv'; free_gib
```

Clear that engine's spill folders as its notes say. Also stop dashboards that poll these two machines from elsewhere, and write down how to start them again.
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

### 3. Mixed prompts

```bash
$AB run full --arms sprint --suites crosstalk --set AF_ENGINE=$U --set sprint:AF_ENGINE=$A
```

Up to 24 short requests arrive at the same moment, each with a code word of its own that the answer has to repeat: with and without a common
beginning, with clients that leave halfway, with pictures, and behind a long prompt. Upstream's engine can give a request the text of another one that
arrives with it (its issue 38). The control is upstream's engine, so the table shows whether that happens here. The defect needs a prompt that is read in
more than one piece, so the cases that can show it are `crosstalk/8+prefix`, where the common beginning is already stored, and `crosstalk/8+queued`.

| The table says | Meaning |
|---|---|
| `PROMPTS MIXED` or a wrong code word | an answer to somebody else's text. In our engine this is a **no-go for the whole day** |
| `THE CONTROL MIXES PROMPTS` | the defect of upstream's engine, seen on these machines. `sprint` has the correction |
| `... show nothing, their prompt was stored` | the engine answered from memory and read nothing. If that is most of them, the case is no answer: `OPEN` |
| `... have other tokens than alone (not proven either way)` | the right word, with other tokens around it. Requests that run together round differently, so this is no proof of anything. It is counted apart |

**Go** if no reply of `sprint` has a wrong code word. If the control has none either, the defect did not show in these three bursts. That does not mean that
upstream's engine is free of it.

### 4. Baseline and neutrality

```bash
$AB run neutral --set AF_ENGINE=$U --set arcflash:AF_ENGINE=$A
```

Our side has every switch off except `AF_MULTI_K4_ROWFIX` ([PRESETS.md](PRESETS.md) says why). The control does not have that correction and can crash
when several sampled replies run together. That is its issue 49 and no fault of the test: start the command again.

**Go** if both hold:

1. `arcflash` is `SAME`, and `exact` says that all judged cases have the control's tokens.
2. The control reads `prefill/131072` at 2,790 tok/s or more (upstream published 2,877) and `decode/c1` at 47.7 tok/s or more (50.2).

On December 28 single runs of upstream's engine gave 3,002 to 3,066 tok/s for `prefill/131072` on two Sparks, and 40.1 to 49.5 tok/s for `decode/c1`. So the second
number varies too much for a hard gate: repeat it before you look for a fault. The matrix itself has not been run yet.

**No-go** on 1: a hook changes something with its knob off. On 2, look for the reason first: a clock cap, heat, one rail, a missing sidecar. With a known
clock cap, write the control down as today's baseline and go on.

### 5. The corrections

```bash
$AB run full --arms sprint --suites quick checks
```

**Go** if `sprint` is not `FAILED` and no case is slower by more than 2%. Other tokens than upstream are possible here, because some corrections
change results that were wrong. Look at the first difference by hand if there is one.
**No-go** if it crashes: serve nothing from this build.

### 6. Split pool

```bash
$AB run kv --arms split,split-4m
```

**Go** if both arms find all codes, the score stays inside its limit, `prefill/131072` loses less than 1% and `decode/c1` less than 3%, and the
line `lowest free memory` stays at 3.0 GiB or more on both ranks.
**If not**: go on with `sprint` in place of `turbo` and leave out steps 8 and 9. Run single matrices instead (`moe`, `trunk`, `decode`).

The `split-4m` arm uses `sprint` with resident vision, like the [old turbo](RESULTS.md#memory). Test the current `turbo` separately. If memory is the only thing
that misses the gate, go on with the day, steps 8 and 9 included, but do not serve with `turbo`. Serve with `sprint`, or with `max` if step 8 passes and `max`
stays at 3.0 GiB or more on both ranks.

### 7. Bit by bit

```bash
$AB run strict
```

Most knobs are of class `SAME_BITS`: they promise the same numbers, only sooner. Normally that cannot be checked bit by bit, because sums over parallel
blocks change their last digit from run to run. `AF_STRICT_SUMS=1` puts them into a fixed order. The control and every arm run with it, so every token id and every
likelihood has to be the same number. No speed is measured. `$AB plan strict` prints the time at full and at half speed.

First the control runs twice. **If these two differ, the run says so and stops**, after about 15 minutes, because then a difference says nothing about a knob. An
engine without `AF_STRICT_SUMS` is told apart before anything starts.

| Result | Meaning | Do |
|---|---|---|
| `PROVEN` | in the cases that ran, every likelihood that was read and every token that was written was equal, one request at a time | only its speed is left to decide |
| `DIFFERENT` | it changes a number although it must not. The first one is named | leave it off, also in step 8: `--set max:AF_...=0`, and fix it |
| `NOT COMPARED` | the engine lacks the knob, was lost, does not repeat itself after another start, or the knob acts only where requests run together | as before the run: judge it by its tokens |

Knobs that need a start share one, and it is taken apart only if it gives other bits. Before that, the control runs once more in a start of its own. Finding one
knob costs up to 45 minutes at full speed. Requests that run together may differ from run to run even here, so the bursts prove nothing in either direction. They are in
the run for one thing: a wrong code word is `DIFFERENT`. That is why the knobs that act only there (`prewarm`, `order`, `bypass`, `admit-out`, `prio`, `bound`,
`lmhead`, `shared8`) end as `NOT COMPARED` with the number of equal replies. While the engine writes, only its tokens are compared, so a last digit that changes no
token is not seen there.

### 8. Everything on

```bash
$AB run stack --arms max
```

The lines `paused/...` belong to `AF_PF_CURSOR_TP2`: a long prompt that is interrupted by short requests is compared with the same prompt read in one go. If they are
over the limit, go on with `--set max:AF_PF_CURSOR_TP2=0`.

**Go** if `max` is not `FAILED`. The table says how much there is to gain in total, and what it does to the answers. Compare with the numbers and goals in
[RESULTS.md](RESULTS.md).
**If it fails**, skip step 9 and find the part with the matrix of each stream, in this order: `moe`, `trunk`, `seq`, `decode`, `sessions`, `mem`.

A shorter way to the total: `$AB run h2h` compares `max` with upstream's settings as they are, with 4 slots. It took 28 minutes on December 29.

### 9. One part off at a time

```bash
RUNTIME=no-m128,no-train,no-wy3,no-index,no-smqa,no-tile,no-ag-pack,no-ag-stream,no-balanced,no-draft-cal,no-alloc-cal,no-nobcast,no-conf-cap,no-k0,no-mixed,no-canon,no-prewarm,no-order
$AB run ablation --arms $RUNTIME --budget 180
```

These switch without a restart. The parts that need restarts take about 6 hours more, so choose the ones that matter, about 25 minutes
each: `$AB run ablation --arms no-epi,no-seq,no-b8,no-wide8,no-arena --budget 125`.

The result speaks about the part that was off: `NEEDED` earns its place, `NO EFFECT` can go, `DROP` makes things worse.
Then test the reduced set together, because gains do not add up:

```bash
$AB run stack --arms max --set max:AF_...=0        # one --set for every part that was dropped, 70 minutes more
```

**Go** if this is not slower than step 8.

Two rules for later days. A knob that wins by switching is confirmed once with `--restarts`, because a graph captured before the switch could hide
or fake a gain. Chunks above 16,384 rows (`AF_CHUNK`) are in no matrix: they cost memory on both ranks, so try them last and alone.

### 10. Soak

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

### 11. Stop with session files

Only for an engine with `AF_SESSION_DISK`. The command says so if there is none.

```bash
$AB stop turbo                                    # 45 minutes, with sprint about 27
```

It fills the pool, stops while replies and files are being written, and starts again. Then it kills both ranks in the middle of writing, damages one file on each node, and
asks for every conversation once more. The files are in a folder of their own, `sessions-check`, which is emptied at the end. Look for 70 GiB of free disk space first.

**Go** if it says `PASSED`. Write down how long the stop with a full pool took: a restart needs that long.
`CUT OFF` means that a rank did not get to its end in time. Nothing is damaged then, but conversations are lost: raise `AF_SESSION_FLUSH_MS`, `AF_STOP_SEC` and
`AF_STOP_WAIT` together, each a few seconds longer than the one before it. `FAILED` means that a damaged file was used or a wrong answer came back:
`AF_SESSION_DISK` stays off.

### 12. Break it

```bash
bash arcflash/systemd/supervise.sh AF_PROFILE=max 2>&1 | tee "$DAY/drill.txt" &
ssh -n "$W" docker kill arcflash-m5               # during a long prompt from a client
```

**Go** if a capture appears in `arcflash/archive`, both ranks go down, and the supervisor ends with code 1 (systemd would start both again). `drill.txt` should
say that rank 1 ended with code 137, that rank 0 followed within seconds with code 75 (it lost the other rank), and that rank 1 failed first. The next start
answers correctly. **No-go** means: do not leave it running unattended.

One rank never goes on alone. Whatever ended the other one, both are started again, by systemd, by `./start-arcflash.sh`, and by the benchmark in the middle of a
run. The codes are in [TROUBLESHOOTING.md](TROUBLESHOOTING.md#exit-codes-of-the-engine).

### 13. Decide

The owner decides what serves tonight, and decides on **every knob on its own**. Steps 8 and 9 look at the whole set, so they do not replace that. One knob at
a time against `sprint` takes about 21 hours in all, which is two or three nights:

| Matrix | `kv` | `moe` | `trunk` | `seq` | `decode` | `sessions` | `mem` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hours | 3.2 | 2.3 | 2.0 | 2.4 | 6.5 | 2.1 | 2.4 |

```bash
$AB run moe                                                       # and so on, ended after N minutes with --budget N, continued with --resume FOLDER
$AB sheet arcflash/results/FOLDER...                              # the page for the decision, one row per knob
$AB sheet arcflash/results/FOLDER... --all --html "$DAY/sheet.html"     # the same for a browser, with the knobs that nobody has measured yet
```

The sheet takes all folders of the day, finished or not. Each row says in plain words what the knob does, whether it can change answers, what it gains in each case, how
the quality checks went, how much memory stays free, and what the numbers suggest:

| Suggestion | Meaning |
|---|---|
| `YOUR DECISION` | better, but it can change answers, or it is better in some cases and worse in others |
| `TURN ON` | faster, and the same answers. The row says whether step 7 has proven that bit by bit, for the same build of the engine |
| `KEEP ON` | a correction, or a part that step 9 found necessary |
| `MEASURE AGAIN` | this run cannot tell, or a quality check is missing |
| `LEAVE OFF` | nothing to gain, or slower |
| `DO NOT USE` | a check failed, or too little memory stays free |

Nothing is switched on by the sheet. Accepted knobs go into `arcflash/local.sh`, and every start prints those that can change tokens.

`AF_PREFILL_YIELD` and `AF_PF_CURSOR_TP2` let short requests in while a long prompt is being read. Neither goes into a preset for daily use before the suite `paused`
has passed with it. `AF_PF_CURSOR_TP2` passed it on December 28 as a part of `max`, `AF_PREFILL_YIELD` has not run. The suite is part of `sessions` and `decode`.
Alone it takes about 20 and 26 minutes:

```bash
$AB run sessions --arms yield4 --suites paused
$AB run decode --arms cursor --suites paused
```

To let this build take turns with the other model on port 8888, go [Back](#back) first, then set `AF_PORT=8888`, `AF_PROFILE` and `AF_ENGINE` in
`arcflash/local.sh` and use the [swap command](INSTALL.md#8-two-models-on-one-port). The other model stays the one that starts at boot. Do not install
the unit of INSTALL.md, section 7, in that case.

## Back

About 10 minutes, possible at any time, also in the middle of a benchmark (Ctrl-C first):

```bash
./stop-arcflash.sh
both 'docker ps -a --format "{{.Names}} {{.Status}}" | grep arcflash-m5'          # has to print nothing
free_gib                                                                          # as in step 0
bash -c "$OLD_START"
until curl -sf "$OLD_URL/health"; do sleep 10; done
models "$OLD_URL" | diff - "$DAY/before-model.txt" && echo same model
both 'docker ps --format "{{.Names}} {{.Image}} {{.Status}}"'                     # compare with before.txt
```

Once ArcFlash is on port 8888 and `arcflash/local.sh` has the confirmed `AF_OTHER_` lines, one command does all of this and checks it:
`arcflash/swap.sh other`. It ends with 0, or it says what to do. `arcflash/swap.sh status` shows what serves.

1. If `./stop-arcflash.sh` fails: `both 'docker rm -f arcflash-m5'`.
2. If an image was built or loaded today: `both 'sudo -n systemctl restart docker'` before `$OLD_START`, while nothing runs.
3. If `$OLD_START` bypasses the switch command of these machines, clear the spill folders on both nodes first and start the watchdog timer again.
4. Send one real request, run the command of `AF_OTHER_CHECK` from `arcflash/local.sh`, then the short benchmark from the day before. Its numbers have to match.

Nothing of the other model is changed during the day: its files, images and units stay where they are. Results stay in `arcflash/results`.

## Reading the results

`$AB report FOLDER` prints the tables again, `--all` with every metric. `$AB plan MATRIX` shows what a run would do and how long it takes.
`$AB run --resume FOLDER` goes on after an interruption, a crash of the machine or a used up budget.
It sends the cases the run was begun with, also when an update has changed what the names `defaults` and `full` stand for.

The order is control, arm, arm, control. Both controls around an arm show how far the machine drifted, and every arm visit is compared with the
control value at its own moment. Knobs that switch without a restart share one engine. Its first round is measured but not counted, because it is slower
than the later ones with any settings.

A change counts when it is larger than three things: 1%, the difference between the two controls, and three times the typical difference between
two equal visits of the whole run (less with more blocks). Without the last rule two controls that agree by luck would make a result out of
noise. With it, about one in a hundred cases without any effect still looks like one, and a night has some hundred cases. So a `KEEP` is a candidate until
it won again together with the others.

`decode` has two numbers. `tok_s` is the rate while all clients write at the same moment. `whole_tok_s` is all tokens divided by the time from the first request
to the last token, so reading the prompts and replies that start late count in it. With eight clients the first reply can end before the last one has begun.
Then there is no `tok_s`, and only `whole_tok_s` is judged. A number that is missing in one repetition, or that comes from a moment shorter than a
quarter of a reply, is not compared at all: the table shows it as `not judged` with the reason and with the side on which it was missing. If nothing
usable is left of a case that the arm can change, the result is `OPEN`.

| Case | What it sends |
|---|---|
| `decode/c8` | eight clients at once, 1,000 tokens of question each, answers of 512 tokens |
| `decode/c4+direct`, `decode/c8+direct` | the same as the HTTP server sends it for an answer without thinking, 256 tokens |
| `decode/c8+short` | the same with questions of 200 tokens, 128 tokens |
| `decode/c8+system` | a system prompt of about 600 tokens in front, behind which `AF_TURN_CKPT` cuts the prompt, 256 tokens |
| `decode/c1+program`, `decode/c4+program` | each client writes a small program, 512 tokens. Not in the default list, ask for it by name |
| `decode/c4+greedy`, `decode/c8+greedy` | the questions of `decode/c4` and `decode/c8` at temperature 0, 256 tokens. Only in the matrix `greedy`, which compares cures for replies that stop drafting, see `AF_ALLOC_RETRY` in `include/af_knobs.def` |
| `burst/5` | three replies are running, five short questions arrive together: the last first token (`last_ttft_ms`) and the longest pause of the running replies (`pause_ms`) |

| Result | Meaning | Do |
|---|---|---|
| `KEEP` | faster in a case that counts, in both visits, nothing slower | candidate, test it with the others |
| `NO GAIN` | no change. The reason names the smallest one that this run could have shown | leave it off |
| `HURTS` | slower by the same rule | leave it off |
| `MIXED` | some cases faster, others slower | decide by what is served |
| `OPEN` | this run cannot tell: the noise hides a change of 2% or the one that was measured, a visit was disturbed in every attempt, it was not measured, or its tokens or quality were not checked well enough. The reason is in the table | run again with `--blocks 2` or 3 after looking at temperature, or with the missing suite |
| `FAILED` | other tokens where none may change, a lost code, a worse score, or two crashes | off, and fix it |
| `SAME`, `MOVED` | only for arms that must not change anything | `MOVED` needs an explanation |
| `NEEDED`, `NO EFFECT`, `DROP` | only in `ablation`, about the part that was off | keep, simplify, remove |
| `PROVEN`, `DIFFERENT`, `NOT COMPARED` | only in `strict`, see step 7 | |
| `PASSED`, `CUT OFF` | only checks ran and found nothing. `CUT OFF` only in `stop`, see step 11 | |

In the tables:

- `controls differ` is the largest difference between two controls next to each other, `counts above` the limit from the three rules above. A change
  inside it is not shown, whatever its sign.
- `NOT SHOWN`: cases that this knob cannot touch moved just as much, so it was the machine.
- `exact`: tokens of greedy replies. Knobs of class `SAME_BITS` have to give all of them. `Not compared` counts the replies where the control does not repeat
  itself, which is normal with several clients. If that is more than half, the knob is `OPEN`: nothing was different, but too little was compared. Upstream's
  prefill can differ in the last bit from run to run where weights have 5 bits, so then `score` decides.
- `score`: nats per token of a fixed text, positive is worse. The limit for knobs that may change rounding is 0.002. Two runs of the
  control differed by 0.00002 to 0.00024 with 65,536 tokens and by 0.0006 to 0.0010 with `score/16384@3`, which is the same while other clients decode.
- `agree`: how many tokens of greedy replies are also the first choice of the prefill path, for the arm and in brackets for the control. It finds a decode path
  that drifts away from the model. The limit is one point or three standard deviations, whichever is larger.
- `sampled`: replies written at temperature 0.6, as the speed cases do, and read again by the prefill path. Greedy requests of several clients do not use the
  fused graphs of the engine unless `AF_MULTI_MIXED` has bit 4, so `agree` does not judge those. Knobs that act only there (`AF_MULTI_EVEN2`, `AF_MULTI_CONF_CAP`, `AF_MULTI_K0`,
  `AF_MULTI_B8_*`, `AF_MULTI_MIXED` without bit 4) need `sampled` with a number of clients that uses them, or the arm stays `OPEN`. Counted are tokens that sampling with this `min_p` can never give
  (more than one nat below the cut) and the likelihood of the replies. The replies are other ones in every run, so the second number is coarse.
  With `af_score_gap=1` in health, `score` gives the difference in nats from the first choice on the same row for every token. Older engines
  need a separate read per first choice, limited to the 80 least likely candidates. Both checks allow one nat for differences between decode and prefill.
- `crosstalk`: many requests at the same moment. Only a wrong code word is a failure, see step 3. The same with `alone` is every prompt sent on its own.
- `paused`: a cold prompt of 32K and 128K tokens that short requests interrupt, against the same prompt undisturbed. The likelihood of the text has the limit
  of `score`. A reply that differs is reported and proves nothing. Without a short request that was answered meanwhile, the arm stays `OPEN`.
- `visit N was lost`: the engine ended. The line has the exit codes of both ranks. The one with 75 only followed the other one.
- `lowest free memory` per rank. Below 3 GiB a preset is not fit to serve.
- `NOTE, disturbed in every attempt`: heat, another process, another client, or a different number of optional shadows. The arm is `OPEN` then.
  When the switch itself takes the memory of a shadow, `"allow_memory_change": true` in the matrix accepts that the arm has other ones than the control. Both
  visits of the arm still need the same ones, and the control needs all that its settings leave on, on both ranks. If a start does not have them, the engine is started
  again before anything is measured, twice at most, and then it is measured all the same and the arm is `OPEN`. A matrix whose control has no room for them says
  so in `"any_copies"`.
- `optional copies in memory`: BF16 matrices, INT8 matrices with their GiB, and the u8 table of the LM head, for the control and the arm. With room for all of
  them a rank has 2+47+1 (1.17 GiB).
- `settings of all KEEP arms` is a candidate, not a result, until it ran as one arm.

Only a result with its folder goes into [RESULTS.md](RESULTS.md), and only its measured numbers are ever quoted.
