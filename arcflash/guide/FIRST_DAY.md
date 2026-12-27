# First day of a new build on hardware

An order that finds problems early. Each step has a rule for going on. When a step fails, stop there: later results would mean nothing.
Durations are estimates.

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
| 2 | Measure that: cold prefill at 128K, decode with one and four clients, twice | within a few percent of upstream's published numbers. If not, find out why first (clocks, temperature, sidecar, one rail) | 35 min |
| 3 | Fixes on, small pool: `./start-arcflash.sh sprint` | same tokens at temperature 0 as step 1 for a set of fixed prompts, no speed lost | 45 min |
| 4 | Split pool: `./start-arcflash.sh turbo` | correct answers at prompt lengths of 255, 256, 257, 511, 512 and 513 tokens and at 128K, lowest free memory above 3 GiB on both | 60 min |
| 5 | Everything: `./start-arcflash.sh max` | it starts, passes the smoke test and answers correctly. Its speed says how much there is to gain | 30 min |
| 6 | One switch at a time on top of `turbo`, `SAME_BITS` first. Every switch needs a restart | each one: same tokens (or the quality check for the other classes), and faster | 3 to 5 h |
| 7 | The switches that won, together, in a preset | faster than each alone | 2 h |
| 8 | One hour of mixed load: a 1M prompt, eight sessions, an image in the middle of a long prompt | no error, no memory guard event, memory flat in the last half hour | 2 h |
| 9 | Break it: `docker kill` rank 1 during a prompt, then stop the HTTP process | a capture is written, both ranks are down, the supervisor starts them again, the next request is right | 30 min |

If step 5 fails and step 4 did not, the engine is usable with `turbo` and the search in step 6 decides the rest.

Half a day is enough for steps 0 to 5.

## Back

`./stop-arcflash.sh`, check with `docker ps` on both nodes that no `arcflash-m5` container is left, check free memory with
`arcflash/fleet-doctor.py`, then start the other model.
