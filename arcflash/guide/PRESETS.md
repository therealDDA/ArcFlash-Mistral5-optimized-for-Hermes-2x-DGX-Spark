# Settings and presets

A value comes from the first place that has one: command line, environment, `arcflash/local.sh`, preset, default.
`arcflash/config.sh` prints the result with the source of every value.

```bash
./start-arcflash.sh agents                              # preset on the command line
./start-arcflash.sh AF_PROFILE=turbo AF_SLOTS=4         # and one value changed
arcflash/switch.sh agents                               # change local.sh and restart
```

## Kinds of settings

| Names | Meaning |
|---|---|
| `AF_POOL_TOKENS`, `AF_SLOTS`, `AF_PORT` and others | launcher settings, `arcflash/config.sh` lists them |
| `AF_...` in `include/af_knobs.def` | engine switches of ArcFlash |
| `NC_...`, `NCCL_...` | settings of the original engine. They are passed on unchanged. The launcher refuses those that it sets itself |

An unknown `AF_` name stops the start, with a suggestion, because a typing error would otherwise look like a setting without effect.

## Presets

| | upstream | sprint | turbo | agents | quality | max | hermes | hermes_exact |
|---|---|---|---|---|---|---|---|---|
| `AF_POOL_TOKENS` | 1,638,400 | 1,638,400 | 4,194,304 | 4,194,304 | 4,194,304 | 4,194,304 | 4,194,304 | 4,194,304 |
| `AF_KV_SPLIT` | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 |
| `AF_SLOTS` | 4 | 8 | 8 | 8 | 8 | 8 | 8 | 8 |
| `AF_PREFIX_ENTRIES` | 16 | 16 | 16 | 24 | 16 | 16 | 24 | 24 |
| `AF_RESERVE_GIB` | 5 | 5 | 4 | 4 | 4 | 5 | 5 | 4 |
| `AF_SESSION_DISK` | 0 | 0 | 0 | 0 | 0 | 0 | 0 (forced RAM-only) | 0 (forced RAM-only) |
| `AF_VISION_RESIDENCY` | resident | resident | stream | stream | stream | stream | stream | stream |
| Change of pool, slots and entries against upstream, per rank | 0 | +0.28 GiB | +3.95 GiB | +4.17 GiB | +3.95 GiB | +3.95 GiB | +4.17 GiB | +4.17 GiB |
| ArcFlash fixes | off, except `AF_MULTI_K4_ROWFIX` | on | on | on | on | on | on | on |
| `AF_TURN_CKPT_MIN=257`, `AF_TURN_TAIL=1` | off | off | on | on | on | on | on | on |
| ArcFlash speed switches | off | off | off | off | refused if they can change a token | on, all that stayed after the measurements | same as `max` | off (exact 5-bit) |

All presets use a context of 1,048,576 tokens and prefill chunks of 16,384 rows. All four split presets read the vision layers from disk for every
picture. This frees memory on rank 1 at the cost of a slower first token for images (see [Pictures](RESULTS.md#pictures)). The sizes are exact arithmetic from the allocation code. The memory
plan that a start prints adds the weights and work buffers, and one estimated row for what CUDA itself takes.

**Free memory.** The rule of this project is that 3 GiB have to stay free on both machines at the lowest moment. Rank 0 is the first Spark, rank 1 the second.

- **`max` keeps the rule, but only just, and only with `AF_VISION_RESIDENCY=stream`**, as the preset sets it. The lowest values of the final package were
  3.01 GiB on rank 0 and 4.07 GiB on rank 1, in its quality checks. In speed tests they were 3.69 and 4.33 GiB. With chunks of 32,768 rows an older build
  once fell to 2.79 GiB. An earlier `max` that held the picture layers in memory fell to 2.18 GiB on rank 1. So watch the free memory of rank 0.
- **Free memory did not shrink while the pool of `max` filled**, in a single run without all optional copies, see
  [RESULTS.md](RESULTS.md#more-than-half-of-the-pool-in-use). A full pool has not been tried.
- The old resident `turbo` fell below 3 GiB on both ranks in [hardware tests](RESULTS.md#memory). The new `turbo`, `agents` and `quality`
  share the scratch arena, vision buffers, lazy FITQ workspaces and image embedding window of `max`. They budget later allocations before
  choosing optional weight copies and use the smaller rank budget. They also set `AF_SHADOW_RECHECK=1` to repeat the exchange before
  Option C. The measured `max` keeps that extra exchange off. It has no effect in a static plan where free memory never changes.

**Estimated free memory during an image, GiB (rank 0 / rank 1).** The planner assumes 118.9 GiB idle per rank and 4.3 GiB of other use.
The last column raises other use to 7 GiB on both ranks. Fewer optional copies fit in that case.

| Preset | Old resident layout | New layout | New layout with 7 GiB of other use |
|---|---:|---:|---:|
| `turbo`, `quality` | 4.35 / 3.03 | 5.88 / 6.91 | 3.75 / 4.78 |
| `agents` | 4.13 / 3.03 | 5.66 / 6.69 | 3.75 / 4.78 |

Run the following from the repository root. The 3 GiB check applies only to the planner. Verify actual minima on both ranks before serving.
These estimates do not establish hardware parity or a measured memory floor.

```bash
python3 -I tools/memplan.py --presets arcflash/presets --matrix --set AF_MEMGUARD_GIB=3
python3 -I tools/memplan.py --presets arcflash/presets --matrix --set AF_MEMGUARD_GIB=3 --residual-gib 7
```

`upstream` keeps one correction on, `AF_MULTI_K4_ROWFIX=1`. When several replies are written together, upstream's step does not compute the fifth row of a
reply that drafted four tokens (its issue 49). Upstream's own engine crashes there, which we have seen on two Sparks within two runs of four sampled
requests. This engine survives damaged numbers, so without the correction a baseline could contain wrong text and not show it. `--neutral` with another
preset turns every correction off, this one too, and the start then warns: add `AF_MULTI_K4_ROWFIX=1` or use `AF_SLOTS=1`.

A preset is a text file in `arcflash/presets`. A speed switch moves from `max.conf` to the other presets only after it has a row in
[RESULTS.md](RESULTS.md) and the owner has said yes to it. Many switches of `max` have a row now, and none has moved yet: that decision is open.
`AF_TURN_CKPT_MIN` and `AF_TURN_TAIL` are in `turbo` because they take back what the fix `AF_TURN_CKPT` costs against upstream: it reads short direct
answers one by one instead of together, and lets the last tokens of a prompt wait behind other clients. Matrix `starts2` measured them only as a group with
three switches of `max`: short questions got their first word sooner, and running replies had a longer pause. Alone they have not been measured.

`AF_PREFILL_YIELD` and `AF_PF_CURSOR_TP2` let short requests in while a long prompt is being read, so they need the suite `paused` as well before they
move. It compares a prompt that was interrupted with the same prompt read in one go. `AF_PF_CURSOR_TP2` has passed it as a part of `max` on December 28 and 29.
`AF_PREFILL_YIELD` has not run and is in no preset.

A split pool is read by both ranks while tokens are written: each rank computes the attention over its own half of the rows, inside the CUDA graphs.
`AF_KV_SPLIT_DECODE=0` is the fallback for a doubt about that path. It gathers the whole history for every layer and writes without graphs, which is slower,
and the switches of `max` that act on graphs do nothing then. A start names them.

The engine refuses some combinations, such as `AF_VISION_ARENA_ALIAS=1` without `AF_SCRATCH_ARENA=1`. They stand beside the
switches in `include/af_knobs.def`. The launcher reads the same lines and stops before it touches a container.

### Can a switch change the output?

`include/af_knobs.def` sorts every switch into a class:

| Class | Meaning |
|---|---|
| `SAME_BITS` | the same numbers as before, only sooner. `ab.py run strict` checks that bit by bit, and [RESULTS.md](RESULTS.md#same-numbers-bit-by-bit) says what has been covered so far |
| `PREFILL_NUM` | rounding differs while a prompt is read |
| `DECODE_NUM` | rounding or draft choices differ while tokens are written |
| `FIX` | changes results only where they were wrong |

`quality` refuses `PREFILL_NUM` and `DECODE_NUM`, with two exceptions. The split pool is needed for 4,194,304 tokens, and it adds partial sums from two
ranks, which can change the last bits. For upstream's exact arithmetic use `AF_KV_SPLIT=0 AF_POOL_TOKENS=1638400`. `AF_TURN_CKPT_MIN` decides which short
prompts are read together with others, and with 257 it does so like upstream.

Every start ends with the line `knobs that can change tokens`, with the names and classes of those that are on, and `arcflash/config.sh` says where each one
comes from. In the presets they are:

| Preset | Switches that can change tokens |
|---|---|
| `upstream`, `sprint` | none |
| `turbo`, `agents`, `quality`, `hermes_exact` | while writing: `AF_KV_SPLIT`. While reading a prompt: `AF_TURN_CKPT_MIN` |
| `max`, `hermes` | while writing: `AF_KV_SPLIT`, `AF_ALLOC_TP2_CAL`, `AF_DECODE_FQ3P5_SHADOW`, `AF_DRAFT_CAL_ALL`, `AF_DSA_WIDE8`, `AF_FITQ_SK2`, `AF_MOE_WAVE_ACCUM`, `AF_MULTI_B8_TP2`, `AF_MULTI_B8_CLIFF_US`, `AF_MULTI_CONF_CAP`, `AF_MULTI_COPY6`, `AF_MULTI_K0`, `AF_MULTI_MIXED`. While reading a prompt: `AF_PF_BURST_HOLD_MS`, `AF_PF_CURSOR_TP2`, `AF_PF_PACK`, `AF_PF_QUANTUM_FRAC`, `AF_PF_SHORT_SHARE`, `AF_QP_SMQA`, `AF_TP2_SEQ_TRUNK`, `AF_TURN_CKPT_MIN` |

## Try one switch

```bash
./start-arcflash.sh AF_PROFILE=turbo AF_MOE_M128=1                 # one switch on top of turbo
./start-arcflash.sh AF_PROFILE=max AF_TP2_SEQ_TRUNK=0              # everything except one
./start-arcflash.sh AF_PROFILE=upstream AF_MOE_M128=1              # one switch on top of upstream's behaviour
```

A start says nothing about speed, because clocks and temperature move results by more than most switches do. `arcflash/bench/ab.py` compares two
settings in the order A, B, B, A, checks the tokens, and tells a gain from noise:

```bash
arcflash/bench/ab.py plan moe                    # what would run, and about how long
arcflash/bench/ab.py run moe --arms n256         # stops and starts the pair as needed
arcflash/bench/ab.py run ablation                # everything in max on, one part off at a time
arcflash/bench/ab.py run strict                  # which SAME_BITS switches really change no bit
arcflash/bench/ab.py sheet FOLDER...             # one row per switch: what it does, what it gains, what it risks
```

A comparison of your own is a small file like those in `arcflash/bench/matrix`. [CLUSTER_DAY.md](CLUSTER_DAY.md) explains the result table.

## The preset max

`max` adds the speed switches retained after the measurements of December 28 and 29, 2026, and keeps `AF_SHADOW_RECHECK=0`.

| Against upstream's settings, both on our build | Change |
|---|---:|
| reading a prompt of 32,768 / 131,072 tokens | +19.4% / +20.2% |
| writing for one client | no gain is shown: +11.0%, only more than 17.2% counts |
| writing for four clients, while all write | no gain is shown: +4.6%, only more than 12.8% counts |
| four clients, from the first request to the last token | +26.2% |
| eight clients, the same, upstream's settings raised from 4 to 8 slots, an older build | +45.1% |

The first four rows are the main comparison: the final package, engine `2bc2a5b75db3`, two visits on each side, all optional weight copies in memory on both
sides. Its gain for four clients is the shorter wait for the first word, 1.6 s instead of 9.0 s for the last client. The row with eight clients comes from
another run, with engine `12e4613f1ef4`. The benchmark marks that one as `OPEN`, because the control lacked four of its copies in one visit.
[RESULTS.md](RESULTS.md#preset-max-against-upstreams-settings) has the details, and an older run of the main comparison.

**What it costs.**

- Replies can differ from those of `turbo` and `upstream` in rounding, see the table above. The quality checks of the final package passed,
  with one visit of `max` against two of its control.
- Less memory stays free: 4.30 instead of 7.71 GiB on rank 0 and 4.97 instead of 5.53 GiB on rank 1 in the main comparison, and 3.01 GiB on rank 0 in the
  quality checks.
- When eight clients ask at once, all of them get their first word much sooner, and each single reply is then written more slowly: 18.8 instead of
  21.3 tok/s, with a system prompt 17.2 instead of 24.5.
- Five short questions at once stopped replies that already ran for up to 0.46 s, without these switches it was 0.38 s. Together these replies got 14.4
  instead of 24.8 tok/s in that moment. This was measured on `turbo` with an earlier build (engine `1518d8a21958`), before `AF_PF_PACK` was added.
- The first word after a small picture takes 1.6 s instead of 0.3 s, because the picture layers are read from disk. `AF_VISION_RESIDENCY=cached` keeps them in
  memory while pictures come, and needs about 3 GiB on rank 1 for that. It was measured with the optional copies off. With the copies of `max` it has not
  been tried and may leave less than 3 GiB free (estimate).

**What is not known.** Many switches of the set were only measured together, so some of them may do nothing. Most of its faster kernels have no proof on the
path of long prompts that their numbers are the same. Only `AF_OPTC_TILE` has one, with prompts of up to 16,385 tokens. No test has filled the pool,
see [the run that used the most of it](RESULTS.md#more-than-half-of-the-pool-in-use). An hour of mixed load has not been run. [RESULTS.md](RESULTS.md) has
every number with its conditions, and the open points.

A start of `max` warns that `AF_SCRATCH_ARENA` and `AF_TP2_SEQ_TRUNK` have never run together on hardware. That sentence is out of date. They ran together
in every measurement of `max`, and once with the guards that the warning asks for, without an alarm (engine `1518d8a21958`).

If `max` fails on your machines, halve the list: turn off one group of `max.conf` on the command line and start again. The groups are routed experts,
prefill trunk, decode, scheduler, and memory. A switch that the engine does not have is skipped and reported.
