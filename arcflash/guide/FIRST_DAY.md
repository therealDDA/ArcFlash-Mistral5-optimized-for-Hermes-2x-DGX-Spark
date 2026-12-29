# First day of a new build on hardware

An order that finds problems early. Each step has a rule for going on. When a step fails, stop there: later results would mean nothing.
Durations are estimates. [CLUSTER_DAY.md](CLUSTER_DAY.md) has the commands for a pair that serves another model at other times.

## Before

1. `arcflash/tests/run.sh` and `make test-host` pass for the exact sources. `arcflash/build.sh --tests` also builds `test_kernels` and
   prints the command to run it. Copy `arcflash/state/build/test_kernels` to the other node.
2. Weights and sidecar are on both nodes and `--verify-weights` was clean once.
3. The engine folder and the runtime image are on both nodes: `arcflash/build.sh`, or `arcflash/ship.sh` from elsewhere.
4. If another model serves on port 8888, use `AF_PORT=8890` until the end of the day, so that its clients never meet an untested server.
   Write down how to bring that model back.
5. `./start-arcflash.sh --dry-run` shows no `FAIL` except the other model's container.

## Steps

| # | Do | Go on if | Time |
|---|---|---|---|
| 0 | Stop the other model. Run `test_kernels` of this build in the runtime image, on each node alone | every suite passes on both | 15 min |
| 1 | `./start-arcflash.sh AF_PROFILE=upstream` | two rails, RDMA active, the smoke test passes | 10 min |
| 2 | Send many requests at once: `arcflash/bench/ab.py solo sprint --suites crosstalk` | every reply has the code word of its own prompt. A wrong one means mixed prompts: stop here | 10 min |
| 3 | Measure upstream's settings: `arcflash/bench/ab.py solo upstream --suites "prefill 131105x2" "decode c1x2 c4x2"` | reading is at 2,790 tok/s or more (upstream published 2,877), and writing is near the numbers below the table. If not, find out why first (clocks, temperature, sidecar, one rail) | 35 min |
| 4 | Fixes on, small pool: `./start-arcflash.sh sprint` | same tokens at temperature 0 as step 1 for a set of fixed prompts, no speed lost | 45 min |
| 5 | Split pool: `./start-arcflash.sh turbo` | correct answers at prompt lengths of 255, 256, 257, 511, 512 and 513 tokens and at 128K, lowest free memory above 3 GiB on both. `turbo` is known to miss the last one, see below the table | 60 min |
| 6 | Bit by bit: `arcflash/bench/ab.py run strict` | the two runs of the control are equal, and no switch is `DIFFERENT`. Leave out one that is | 95 min |
| 7 | Everything: `./start-arcflash.sh max` | it starts, passes the smoke test and answers correctly. Its speed says how much there is to gain | 30 min |
| 8 | One part at a time: the files in `arcflash/bench/matrix`, for example `arcflash/bench/ab.py run moe`. `RUNTIME` switches change without a restart | each one: `KEEP` | 3 to 5 h |
| 9 | The switches that won, together, in a preset | faster than each alone | 2 h |
| 10 | One hour of mixed load: a 1M prompt, eight sessions, an image in the middle of a long prompt | no error, no memory guard event, memory flat in the last half hour | 2 h |
| 11 | Break it: `docker kill` rank 1 during a prompt, then stop the HTTP process | a capture is written, rank 0 ends with code 75, both ranks are down, the supervisor starts both again, the next request is right | 30 min |

**Step 3, what we measured.** Upstream's settings on our build, two runs on December 29: 3,048 and 3,049 tok/s for a prompt of 131,072 tokens, 46.4 and 43.5
tok/s for one client, 102.4 and 103.5 for four. Upstream published 50.2 and 111.7 for writing, so ours was about 7 to 13% lower. Single repetitions with one
client gave 42.6 to 54.2 tok/s: repeat the test before you look for a fault.

**Step 5, free memory.** On December 28 `turbo` fell below 3 GiB on both machines, see [RESULTS.md](RESULTS.md#memory). If everything else in the step is right,
go on, but do not serve with `turbo`. Serve with `sprint`, or with `max` if step 7 passes and `max` stays above 3 GiB on both.

If step 7 fails and step 5 did not, the engine is usable with `turbo`, apart from the shortage above, and the search in step 8 decides the rest.

Half a day is enough for steps 0 to 6. Before session files are used (`AF_SESSION_DISK`), run `arcflash/bench/ab.py stop turbo` once.

## Back

`./stop-arcflash.sh`, check with `docker ps` on both nodes that no `arcflash-m5` container is left, check free memory with
`arcflash/fleet-doctor.py`, then start the other model.
