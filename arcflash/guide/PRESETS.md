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

| | upstream | sprint | turbo | agents | quality | max |
|---|---|---|---|---|---|---|
| `AF_POOL_TOKENS` | 1,638,400 | 1,638,400 | 4,194,304 | 4,194,304 | 4,194,304 | 4,194,304 |
| `AF_KV_SPLIT` | 0 | 0 | 2 | 2 | 2 | 2 |
| `AF_SLOTS` | 4 | 8 | 8 | 8 | 8 | 8 |
| `AF_PREFIX_ENTRIES` | 16 | 16 | 16 | 24 | 16 | 16 |
| `AF_RESERVE_GIB` | 5 | 5 | 4 | 4 | 4 | 4 |
| `AF_VISION_RESIDENCY` | resident | resident | resident | resident | resident | stream |
| Change of pool, slots and entries against upstream, per rank | 0 | +0.28 GiB | +3.95 GiB | +4.17 GiB | +3.95 GiB | +3.95 GiB |
| ArcFlash fixes | off, except `AF_MULTI_K4_ROWFIX` | on | on | on | on | on |
| `AF_TURN_CKPT_MIN=257`, `AF_TURN_TAIL=1` | off | off | on | on | on | on |
| ArcFlash speed switches | off | off | off | off | refused if they can change a token | on, all that stayed after the measurements |

All presets use a context of 1,048,576 tokens and prefill chunks of 16,384 rows. `max` reads the layers of the vision tower from disk for every
picture and keeps optional copies of weights in that memory instead. The sizes are exact arithmetic from the allocation code. The memory
plan that a start prints adds the weights and work buffers, and one estimated row for what CUDA itself takes.

**Free memory.** The rule of this project is that 3 GiB have to stay free on both machines at the lowest moment. Rank 0 is the first Spark, rank 1 the second.

- **`max` keeps the rule, but only with `AF_VISION_RESIDENCY=stream`**, as the preset sets it. With chunks of 16,384 rows the lowest value was 3.34 GiB on
  rank 0, in the quality checks of an earlier build with a reserve of 5 GiB. With chunks of 32,768 rows it once was 2.79 GiB. The final package has run once: 3.69 GiB on rank 0 and 4.33 GiB on rank 1. An
  earlier `max` that held the picture layers in memory fell to 2.18 GiB on rank 1.
- **`turbo` does not keep it, on either machine.** As it is, it fell to 2.48 GiB on rank 0 and to 2.74 GiB on rank 1. With other settings for short prompts it
  went down to 2.02 and 2.16 GiB. On rank 1 it holds the picture layers, about 3 GiB, and `AF_VISION_RESIDENCY=stream` freed 2.25 GiB there on top of `max`.
  Rank 0 holds no picture layers, so that does not help it. The memory switches of `max` raised rank 0 from 3.32 to 5.06 GiB. Nobody has tried both
  together on `turbo` yet. Until that is solved, watch the free memory when you serve with `turbo`.
- `agents` and `quality` are built on `turbo` and have not been measured. Expect the same shortage.

The numbers are in [RESULTS.md](RESULTS.md#memory).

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
move. It compares a prompt that was interrupted with the same prompt read in one go. `AF_PF_CURSOR_TP2` has passed it as a part of `max` on December 28.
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
| `turbo`, `agents`, `quality` | while writing: `AF_KV_SPLIT`. While reading a prompt: `AF_TURN_CKPT_MIN` |
| `max` | while writing: `AF_KV_SPLIT`, `AF_ALLOC_TP2_CAL`, `AF_DRAFT_CAL_ALL`, `AF_DSA_WIDE8`, `AF_MULTI_B8_TP2`, `AF_MULTI_B8_CLIFF_US`, `AF_MULTI_CONF_CAP`, `AF_MULTI_K0`, `AF_MULTI_MIXED`. While reading a prompt: `AF_BALANCED_CHUNKS`, `AF_PF_BURST_HOLD_MS`, `AF_PF_CURSOR_TP2`, `AF_PF_PACK`, `AF_PF_SHORT_SHARE`, `AF_TP2_SEQ_TRUNK`, `AF_TURN_CKPT_MIN` |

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

`max` is `turbo` plus all speed and memory switches that stayed after the measurements of December 28 and 29, 2026.

| Against upstream's settings, both on our build | Change |
|---|---:|
| reading a prompt of 32,768 / 131,072 tokens | +17.7% / +18.4% |
| writing for one client | no difference that can be shown |
| writing for four clients, while all write | +5.1% |
| four clients, from the first request to the last token | +28.0% |
| eight clients, the same, upstream's settings raised from 4 to 8 slots | +45.1% |

The benchmark marks both runs behind this table as `OPEN`, because the number of optional weight copies was not the same in every start. The row with eight
clients comes from the second run. [RESULTS.md](RESULTS.md#preset-max-against-upstreams-settings) has the details.

**What it costs.**

- Replies can differ from those of `turbo` and `upstream` in rounding, see the table above. The quality checks of an earlier build passed, those of the final
  package have not ended yet.
- When eight clients ask at once, all of them get their first word much sooner, and each single reply is then written more slowly: 18.8 instead of
  21.3 tok/s, with a system prompt 17.2 instead of 24.5.
- Five short questions at once stopped replies that already ran for up to 0.46 s, without these switches it was 0.38 s. Together these replies got 14.4
  instead of 24.8 tok/s in that moment. This was measured on `turbo` with an earlier build (engine `1518d8a21958`), before `AF_PF_PACK` was added.
- The first word after a small picture takes 1.6 s instead of 0.3 s, because the picture layers are read from disk. `AF_VISION_RESIDENCY=cached` keeps them in
  memory while pictures come, and needs about 3 GiB on rank 1 for that. It was measured with the optional copies off. With the copies of `max` it has not
  been tried and may leave less than 3 GiB free (estimate).

**What is not known.** The set as it stands in the file has one speed run without a control. Many of its switches were only measured together, so some of
them may do nothing. An hour of mixed load has not been run. [RESULTS.md](RESULTS.md) has every number with its conditions, and the open points.

A start of `max` warns that `AF_SCRATCH_ARENA` and `AF_TP2_SEQ_TRUNK` have never run together on hardware. That sentence is out of date. They ran together
in every measurement of `max`, and once with the guards that the warning asks for, without an alarm (engine `1518d8a21958`).

If `max` fails on your machines, halve the list: turn off one group of `max.conf` on the command line and start again. The groups are routed experts,
prefill trunk, decode, scheduler, and memory. A switch that the engine does not have is skipped and reported.
