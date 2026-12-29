# Results

What was measured on two DGX Sparks on December 28 and 29, 2026. Every measured number on this page stands in a raw log or a result
file of the benchmark `arcflash/bench/ab.py`, or in the log of a test on the GPU. The logs and result folders are not part of this repository, so each table
names its folder or its engine.

## In short

- **Reading long prompts:** the preset `max` is 19.4% faster at 32,768 tokens and 20.2% faster at 131,072 tokens than the same engine with upstream's
  settings.
- **Writing for one client:** no gain is shown. `max` came out 11.0% higher, but the runs vary so much that only a change above 17.2% counts.
- **Writing for four clients:** no gain in the writing rate is shown either. It came out 4.6% higher, and only a change above 12.8% counts. The gain is the
  wait. The last of four clients gets its first word after 1.6 s instead of 9.0 s. So four clients together get 26.2% more tokens per second from the
  first request to the last token.
- **Conversation memory:** the pool of 4,194,304 tokens starts and serves. That is 2.56 times upstream's 1,638,400. No test has filled it.
  In a single run at least 57% of it was in use, see [More than half of the pool in use](#more-than-half-of-the-pool-in-use).
- **One very long prompt:** in 600,125 tokens `max` found all four hidden codes. This was tried once.
- **Price:** less free memory, and replies that can differ from upstream's in rounding. The quality checks of the final package passed. During these checks the
  first Spark had only 3.01 GiB of free memory left at the lowest moment, and 3 GiB is the limit of this project, see [Memory](#memory).
- **Not reached:** the goals for writing with one, four and eight clients.

## Words used here

| Word | Meaning |
|---|---|
| Token | a piece of text, often a short word or a part of one |
| Rank 0, rank 1 | the first and the second Spark |
| Preset, switch | a switch is one setting of the engine, most of their names begin with `AF_`. A preset is a named list of settings, a file in `arcflash/presets` |
| Prefill, decode | reading the prompt, and writing the answer |
| Chunk | the piece of a prompt that is read in one go, 16,384 tokens unless a line says something else |
| Pool | the conversation memory that all clients share, counted in tokens |
| Kernel | a program that runs on the GPU |
| Recurrent layers | the layers that carry a running summary through the text. The attention layers look back at single places in it instead |
| Draft | a guessed next token. The engine checks several guesses in one step, and every right one saves time |
| 32K, 128K | reading one prompt of 32,768 or 131,072 tokens while nothing else runs, in tokens per second (tok/s) |
| C1, C4, C8 | writing for one, four or eight clients that ask at the same moment, answers of 512 tokens, all clients together, in tok/s |
| Writing rate | the rate while all clients write at the same moment. Reading the prompts is not in it |
| Whole time | all tokens divided by the time from the first request to the last token. The wait for the first word is in it |
| Counts above | the smallest change that this run can tell from chance. Anything below it is no result |
| Control | the settings a change is compared with. The order is control, change, change, control |
| Single run | one run without a control. It shows what came out once and says nothing about a gain |
| Start, visit | a start loads the engine anew. A visit is one pass through the tests with one setting. Several visits can share a start |
| Engine | twelve characters that name one build exactly |
| Final package | the last build, engine `2bc2a5b75db3`. The build before it, `840f3ea47c2f`, differs only in a check inside `AF_STRICT_SUMS`, a switch for tests that no preset turns on. So its runs count for the final package too, and the text names the engine |
| Copies | the engine keeps some weights a second time in a form that is faster to read, as many as fit. All of them take about 2.0 GiB per machine. 47 of them are of one kind (1.17 GiB), and in some starts not all of these fitted |
| Reserve | the memory that the engine leaves free when it loads copies, `AF_RESERVE_GIB` |
| Step trace | a log of how long every step of writing takes |
| Matrix | a file in `arcflash/bench/matrix` that says which settings are compared and with which tests |
| Nats per token | the unit of the likelihood. A smaller number means that the model was less surprised by the text |
| Slots | how many conversations can be worked on at the same time |

`WIN`, `KEEP`, `OPEN` and the other verdicts are explained in [CLUSTER_DAY.md](CLUSTER_DAY.md#reading-the-results).

## Preset max against upstream's settings

In all runs of this part both sides used **our** build. The control is the preset `upstream`: a pool of 1,638,400 tokens and every engine switch of ours off,
except the correction `AF_MULTI_K4_ROWFIX`. `max` had its pool of 4,194,304 tokens and 8 slots. Both read prompts in chunks of 16,384 tokens.

### The main comparison

This is the final package, engine `2bc2a5b75db3`, with the preset `max` as it is in this repository. The control has 4 slots, which is the author's setting for
two Sparks. Each side had two visits, in the order upstream, `max`, `max`, upstream. Every visit had a new start and ran every test twice. All copies were in
memory on both machines in all four starts.

| Test | Upstream's settings | `max` | Change | Counts above | Verdict |
|---|---:|---:|---:|---:|---|
| 32K | 3,175.0 | 3,790.8 | +19.4% | 1.0% | `WIN` |
| 128K | 3,049.3 | 3,665.0 | +20.2% | 1.0% | `WIN` |
| C1, writing rate | 43.5 | 48.3 | +11.0% | 17.2% | `NOISY` |
| C1, whole time | 41.6 | 46.1 | +10.6% | 16.3% | `NOISY` |
| C4, writing rate | 103.5 | 108.2 | +4.6% | 12.8% | `NOISY` |
| C4, whole time | 77.1 | 97.3 | +26.2% | 16.7% | `WIN` |

The change is computed visit by visit against the control at that moment. It can differ a little from the two columns before it. `NOISY` means that the change
is smaller than what counts.

**What this run does not show:**

- **A gain for one client.** The four runs with upstream's settings gave 42.6 to 44.3 tok/s, and the four of `max` 46.1 to 51.7. That looks like a gain. But
  in the [older run](#an-older-run-of-the-same-comparison) upstream's settings gave 42.9 to 54.2 tok/s. So nothing is claimed here.
- **A gain in the writing rate of four clients.** It was 99.6 to 107.4 tok/s with upstream's settings and 104.9 to 114.3 with `max`. The two ranges overlap.
  What is shown for four clients is the shorter wait, which is part of the whole time.

The formal result is `MIXED`, because one thing got worse, the free memory. Its lowest value was 4.30 instead of 7.71 GiB on rank 0 and 4.97 instead of
5.53 GiB on rank 1. Nothing disturbed the run. It had speed tests only, the quality checks ran [on their own](#quality-of-the-whole-set).

Folder: `h2h-20261229-103054`.

### Eight clients

This comparison was made with an older build, engine `12e4613f1ef4`. Its `max` did not have `AF_OPTC_TILE=8` yet. Here the control has **8 slots, which is not
the author's setting**. With 4 slots, four of eight clients would only wait in line. The last column is the final package, engine `840f3ea47c2f`. It ran once
and had no control.

| Test | Upstream's settings, 8 slots | `max` | Change | Counts above | Verdict | Final package, single run |
|---|---:|---:|---:|---:|---|---:|
| C8, whole time | 93.4 | 135.6 | +45.1% | 4.1% | `WIN` | 136.7 |
| C8 with a system prompt of about 600 tokens, whole time | 56.2 | 105.9 | +88.4% | 5.8% | `WIN` | 105.6 |

The C8 writing rate has no comparison. With upstream's settings the first reply ends before the last one begins, so there is almost no moment in which all
eight write. `max` alone wrote 151.8 to 157.8 tok/s there, and 153.6 tok/s in the final package.

The formal result is `OPEN`: in one of its two visits the control had only 43 of the 47 copies on rank 1. The copies are there to save time, so that was a
disadvantage for the control. In its other visit it had all of them and was about as fast, 93.7 against 93.2 tok/s for C8.

Folders: `h2h8-20261229-081019`, `solo-max-20261229-090925`.

### An older run of the same comparison

The main comparison had run once before, with engine `12e4613f1ef4`. That `max` did not have `AF_OPTC_TILE=8`, and it kept 5 GiB of memory in reserve instead of
4 GiB.

| Test | Upstream's settings | `max` | Change | Counts above | Verdict |
|---|---:|---:|---:|---:|---|
| 32K | 3,173.8 | 3,737.0 | +17.7% | 1.4% | `WIN` |
| 128K | 3,048.4 | 3,611.8 | +18.4% | 1.0% | `WIN` |
| C1, writing rate | 46.4 | 46.8 | +1.9% | 22.3% | `NOISY` |
| C1, whole time | 44.3 | 44.7 | +1.9% | 21.0% | `NOISY` |
| C4, writing rate | 102.4 | 107.3 | +5.1% | 4.5% | `WIN` |
| C4, whole time | 75.2 | 96.2 | +28.0% | 1.7% | `WIN` |

The formal result is `OPEN`, because `max` did not have the same number of copies in its two visits: 6 of 47 on rank 1 in the first one, 35 of 47 on rank 0 in
the second one. That was a disadvantage for `max`. The writing rate of four clients counted as a gain in this run. The main comparison had almost the same
change and more noise, so it does not confirm it.

Folder: `h2h-20261229-074008`. A single run of the final package without a control (`solo-max-20261229-090925`, engine `840f3ea47c2f`) gave 3,789.3 tok/s for
32K, 3,660.6 for 128K, 47.2 for C1 and 106.3 for C4.

### How long a client waits for the first word

One to four clients are from the main comparison, eight clients from the run with eight clients. Typical is the client in the middle, last is the one that
waits longest.

| Test | Slots of the control | Upstream's settings | `max` |
|---|---:|---:|---:|
| 32K | 4 | 10.32 s | 8.65 s |
| 128K | 4 | 42.99 s | 35.77 s |
| C1 | 4 | 0.55 s | 0.54 s |
| C4, typical / last | 4 | 4.40 / 9.03 s | 1.54 / 1.55 s |
| C8, typical / last | 8 | 10.61 / 24.20 s | 1.79 / 2.81 s |
| C8 with a system prompt, typical / last | 8 | 19.49 / 27.37 s | 3.08 / 6.12 s |

**The other side of it:** with eight clients the replies start together, so they share the machines from the start, and each one is written more slowly. One of
eight clients gets 18.8 tok/s instead of 21.3, and 17.2 instead of 24.5 with a system prompt. With four clients it is about the same, 27.2 and 27.3.

### The author's own engine

The tables above compare settings, not engines. The author's engine without any change of ours (`c9baa146403b`) ran on the same two machines on December
28, with 8 slots, in single runs: 32K 3,108 to 3,191 tok/s, 128K 3,002 to 3,066, C1 40.1 to 49.5, C4 101.7 to 119.3. That is close to our build with
upstream's settings, but it is no comparison. The run that compares both, matrix `neutral`, has not been made. The author's engine crashed in one of the
two runs, with four clients. That is its issue 49, which `AF_MULTI_K4_ROWFIX` corrects.

## Every switch that was measured

How to read a cell:

- `+1.7%` is the change when the switch is turned **on**.
- `without: -2.5%` is the change when it is taken **out** of the full set. A minus means that the switch helps.
- `whole` is the whole time, otherwise the writing rate is meant for C1, C4 and C8.
- `(?)` is a change below the limit that counts, so it is no result.
- An empty cell was not measured, or the switch cannot act there.
- `proven on sprint` means: equal bit by bit with the preset `sprint`. Long prompts in `max` take another path. Only `AF_OPTC_TILE=8` has been proven on that
  path too, with prompts of up to 16,385 tokens, see [Same numbers, bit by bit](#same-numbers-bit-by-bit).

The last column refers to the list of runs below the table.

| Switch | What it does | 32K | 128K | C1 | C4 | C8 | Verdict | Can it change results? | Run |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| `AF_KV_SPLIT=2` with the pool of 4,194,304 tokens (preset `turbo`) | each machine stores one half of the conversation memory. `turbo` was an older one, see run A below | -0.7% (?) | -0.9% (?) | +4.5% (?) | +0.9% (?) | whole +1.9% | works, costs no speed that this run can show | yes, rounding while writing | A |
| `AF_TP2_SEQ_TRUNK=1` | long prompts: each machine computes some steps only for its own half of the rows | without: -4.0% | without: -4.2% | | | | `NEEDED` | yes, rounding while reading | B |
| `AF_MOE_M128=1` | the experts, the largest part of the model, are computed in larger pieces | without: -2.5% | without: -2.4% | | | | `NEEDED` | not by design, not proven on the model | B |
| `AF_AR_TRAIN=4` | works through a chunk in smaller stripes, so the next step can begin on the first ones | without: +0.5% (?) | without: -0.2% (?) | | | | `NO EFFECT`, still on | not by design, not proven on the model | B |
| `AF_BALANCED_CHUNKS=1` | cuts a prompt into equal chunks instead of full ones and a short last one | | without: +0.3% (?) at 131,105 tokens | | | | `NO EFFECT`, still on | yes, rounding while reading | B |
| Group: `AF_A8_SUM16`, `AF_GDP_SCAN_BF16`, `AF_DSA_LDSM`, `AF_NODE_PRIO_TP2=2`, `AF_PCA_B8_ONEPASS` | faster kernels for reading, and two small ones for writing | +3.2% | +3.8% | +2.8% (?) | -3.3% (?) | +0.5% (?) | `KEEP` as a group | yes, because of `AF_GDP_SCAN_BF16`, which `max` no longer has | C |
| `AF_GDP_WY3=3` with `AF_GDP_WY3_RING=4`, in place of `AF_GDP_SCAN_BF16` | the kernel of the recurrent layers prepares and uses its factors in one go | +1.7% | +1.6% | | | | `KEEP` | no, proven on `sprint` | D |
| `AF_GDP_WY3=3` alone | the same with automatic buffer size | +0.4% (?) | +0.8% (?) | | | | `NO GAIN`, so the buffer size is set by hand | not by design, proven on `sprint` in three other forms | D |
| `AF_SMQA_V3=2` with `AF_SMQA_SEG=16` | the attention layers read the places they need up front, in groups | +1.4% | +1.1% | | | | `OPEN`: faster, its replies could not be compared in this run | no, proven on `sprint` | E |
| The same with `AF_DSA_PIPE=3` and `AF_SMQA_SEG=-1` | in addition a faster search for the places that matter | +1.6% | +1.1% | | | | `OPEN`, same reason | no, proven on `sprint` with `AF_SMQA_SEG=16` | E |
| `AF_OPTC_TILE=8` (tested with `AF_WIN3_PIPE=12`) | layers with 5 bit weights finish two rows at once | +1.3% | +1.6% | | | | `OPEN`: faster, its replies were not compared in this run | no, proven on `sprint`, also with `AF_TP2_SEQ_TRUNK=1` | F |
| `AF_MULTI_B8_TP2=1` | one fixed work plan for five to eight clients, upstream has it for two to four | | | | | without: -9.9%, whole -8.3% | `NEEDED` | yes, rounding while writing | G |
| `AF_DRAFT_CAL_ALL=1` | better estimates for the guessed next tokens (drafts) | | | without: -3.0% (?) | without: +2.1% (?) | without: +1.3% (?) | `OPEN` | yes, other drafts | H |
| `AF_ALLOC_TP2_CAL=1` | measured costs decide how many tokens are guessed | | | without: -2.6% (?) | without: +0.1% (?) | without: -0.3% (?) | `OPEN` | yes, other drafts | H |
| `AF_MULTI_CONF_CAP=1` | trusts good guesses more when several clients write | | | | without: -0.7% (?) | without: -0.6% (?) | `OPEN` | yes, other drafts | H |
| `AF_MULTI_K0=1` | a client may skip guessing when it is unlikely to pay | | | | without: 0.0% (?) | without: -0.5% (?) | `OPEN` | yes, other drafts | H |
| `AF_MULTI_MIXED=3` | clients of different kinds stay in the same work plan | | | | without: 0.0% (?) | without: -1.0% (?) | `OPEN` | yes, other drafts | H |
| `AF_PF_BURST_HOLD_MS=4000` | short prompts that arrive together are all read before the first reply goes on | | | | whole +16.0% | whole +32.2% | `OPEN`: faster, but a case may be worse | yes, rounding while reading | I |
| `AF_PF_SHORT_SHARE=80` | a short prompt gets up to 80% of the time while others write | | | | whole +13.0% | whole +28.6% | `OPEN`: faster, but a case may be worse | yes, rounding while reading | I |
| Group: both, `AF_TURN_CKPT_MIN=257`, `AF_TURN_TAIL=1`, `AF_PREFILL_ORDER=1` | in addition the shortest prompt first, and no cut in prompts of up to 256 tokens | | | | whole +14.4% | whole +32.4% | `MIXED` | yes, rounding while reading | I |
| `AF_PF_PACK=4096` | reads several short prompts in one pass | | | | whole +2.9% (?) | whole +5.3% | `KEEP` | yes, rounding while reading | J |
| `AF_VISION_RESIDENCY=stream` | reads the picture layers from disk and uses the memory for copies | | +0.1% (?) | +3.3% | +0.5% (?) | -0.6% (?) | `OPEN`: 1 of 3 replies could be compared | not by design | K |
| Memory group on `turbo`: `AF_SCRATCH_ARENA`, `AF_VISION_ARENA_ALIAS`, `AF_VISION_COMPACT`, `AF_FITQ_WS_LAZY`, `AF_MEM_DEBT`, `AF_SHADOW_ORDER`, `AF_SHADOW_SYMMETRIC` | work buffers share memory, copies are loaded in a better order | 0.0% (?) | | +4.4% (?) | | whole +0.4% (?) | `OPEN`: 1.74 GiB more free memory on rank 0, 0.01 GiB on rank 1, which loaded more copies instead | not by design | L |

What the short table cells leave out:

- **Group I, a burst of short prompts.** With all five switches the last of eight clients gets its first word after 4.40 s instead of 24.07 s. Five short
  questions that arrive beside three running replies: the last first word comes after 1.14 s instead of 1.96 s, but the longest pause of the running
  replies grows from 377 to 461 ms. That is why the verdict is `MIXED`. The three running replies together also slow down in that moment, from 24.8 to
  14.4 tok/s. That is 42.5% less, and only 40.4% or more would count. The two time windows differ in length, so this shows the direction and not the exact
  size. `AF_TURN_CKPT_MIN` and `AF_TURN_TAIL` were only measured inside this group, not alone.
- **`AF_PF_PACK`.** The last of eight clients gets its first word after 3.06 s instead of 4.67 s. With four clients the typical one waits longer, 1.67 s
  instead of 1.43 s, and the last one shorter, 1.68 s instead of 2.28 s. Eight clients that ask for answers without thinking: +9.1% whole time, and the last
  one waits 3.14 s instead of 5.58 s, but the typical one waits longer, 3.08 s instead of 2.73 s. With a system prompt: +12.7% whole time.
- **The memory group on `turbo`.** On rank 1 the freed memory was used for more copies, 41 to 47 instead of 8 to 11. That is why the free memory did
  not grow there.
- **`AF_MULTI_B8_TP2`** needs memory: without it 0.63 GiB more stays free on rank 0 and 0.55 GiB more on rank 1.

| Run | Matrix, folder | Engine | Compared with | Copies |
|---|---|---|---|---|
| A | `full`, `full-20261228-163216` | `0a6e20002bee` | upstream's settings with 8 slots, a start for each visit. It was the `turbo` of that day, without `AF_TURN_CKPT_MIN` and `AF_TURN_TAIL`, which the preset has now | as many as fitted |
| B | `ablation`, `ablation-20261229-014206` | `1518d8a21958` | the whole set of that evening, one part off at a time, one start. `AF_TP2_SEQ_TRUNK` with a start for each visit | off |
| C | `wave2`, `wave2-20261229-055007` | `7284eb8095a7` | `max` without the group, a start for each visit | on, as many as fitted |
| D | `gdp`, `gdp-20261229-065219` | `12e4613f1ef4` | `max` with `AF_GDP_SCAN_BF16=1`, one start | off |
| E | `wave3`, `wave3-20261229-063456` | `36a574afc758` | `max` without these switches and with `AF_GDP_SCAN_BF16=1`, one start | off |
| F | `proj`, `proj-20261229-082802` | `1717793a237e` | `max` without these switches, one start | off |
| G | `ablation`, `ablation-20261228-215206` | `1518d8a21958` | the whole set of that evening, a start for each visit | off |
| H | `ablation`, `ablation-20261229-045156` | `1518d8a21958` | the same, one start | off |
| I | `starts2`, `starts2-20261228-231647` | `1518d8a21958` | `turbo` with `AF_TURN_CKPT_MIN=1` and `AF_TURN_TAIL=0`, one start. The run was ended by its time limit | on |
| J | `pack`, `pack-20261229-032754` | `438180208590` | `max` with `AF_PF_PACK=0`, a start for each visit | off |
| K | `shadows`, `shadows-20261229-040019` | `1518d8a21958` | `max` with the picture layers in memory, a start for each visit | on, they are what is measured |
| L | `mem`, `mem-20261229-025238` | `1518d8a21958` | `turbo`, a start for each visit | on |

All of them: two machines, chunks of 16,384 tokens, 8 slots, pool of 4,194,304 tokens. The control of run A has upstream's pool of 1,638,400 tokens. In run
F only the new kernel can have made the difference: `AF_WIN3_PIPE` is never reached by a long prompt while `AF_TP2_SEQ_TRUNK=1` is on. That was read in the
source and not measured, so `max` has only the kernel.

**Only measured as part of the whole set, never alone:** `AF_MOE_EPI_FAST`, `AF_MOE_CHUNK_BOUND`, `AF_LMHEAD_M32`, `AF_DSA_AG_STREAM`, `AF_DSA_AG_PACK`,
`AF_TP2_RECV_SPIN`, `AF_RDMA_CPU_FENCE`, `AF_MTP_CATCHUP_NOBCAST`, `AF_DSA_WIDE8`, `AF_DSA_SHARED8`, `AF_GRAPH_CANON`, `AF_GRAPH_PREWARM`,
`AF_PF_CURSOR_TP2`, `AF_PREFILL_ORDER`, `AF_GDP_SCAN_V32`, `AF_DSA_KHOIST`, `AF_MULTI_B8_CLIFF_US`, `AF_IMG_EMBED_WINDOW` and the memory switches one by one.
They are in `max`, and this page cannot say what each of them is worth. `AF_DSA_KHOIST` and `AF_GDP_SCAN_V32` were also timed in a small group, in a run that
[failed](#the-run-that-failed).

## Do the answers stay the same?

There are two questions. Does a switch that promises the same numbers keep the promise? And does the whole set, which does not promise that, still answer
well?

### Same numbers, bit by bit

`ab.py run strict` puts all sums into a fixed order, so that two runs of the same settings give the same bits. Then a switch is turned on and every
likelihood that is read and every token that is written has to be equal. It covers a few prompts, one request at a time.

**What these runs did not cover.** All of them used the preset `sprint`: a small pool of 1,638,400 tokens and no split pool. The switches of one row were on,
and the other speed switches of `max` were off. `AF_TP2_SEQ_TRUNK` was off too, with one exception. Long prompts in `max` take that path: `AF_TP2_SEQ_TRUNK=1`
works on every chunk of 2,048 tokens and more. The exception is `AF_OPTC_TILE=8`, which has a run of its own on that path, with prompts of up to 16,385
tokens. So `PROVEN` in this table means proven on `sprint`. For the other switches it is not proven for long prompts in `max`.

| Switches | Result | Engine |
|---|---|---|
| `AF_DSA_LDSM` | `PROVEN` | `12e4613f1ef4` |
| `AF_DSA_KHOIST` with `AF_DSA_PIPE=3` | `PROVEN` | `12e4613f1ef4` |
| `AF_SMQA_V3=2` with `AF_SMQA_SEG=16` and `AF_SMQA_PF=3`, which `max` does not set | `PROVEN` | `12e4613f1ef4` |
| All index and attention switches together, as in `max` | `PROVEN` | `12e4613f1ef4`, again with `2bc2a5b75db3` |
| `AF_GDP_WY3=3` with `AF_GDP_WY3_RING=4` | `PROVEN` | `12e4613f1ef4`, again with `2bc2a5b75db3` |
| `AF_GDP_WY3` in two other forms | `PROVEN` | `12e4613f1ef4` |
| `AF_A8_SUM16` | `PROVEN` | `12e4613f1ef4`, again with `2bc2a5b75db3` |
| `AF_OPTC_TILE=8` with `AF_WIN3_PIPE=12` | `PROVEN`, now with the corrected check, see below | `2bc2a5b75db3` |
| `AF_OPTC_TILE=8` with `AF_TP2_SEQ_TRUNK=1`, the path of long prompts in `max` | `PROVEN` | `2bc2a5b75db3` |
| `AF_PCA_B8_ONEPASS`, `AF_NODE_PRIO_TP2=2` | `NOT COMPARED`: they act only when several requests run together, and such runs do not repeat themselves. 97 of 99 replies were equal, 98 of 99 for the control against itself | `12e4613f1ef4` |

Folders: `strict-20261229-071443` for engine `12e4613f1ef4`, `strict-20261229-100604` for the final package `2bc2a5b75db3`. The run of the final package had
five parts and ended with 5 `PROVEN` and 0 `DIFFERENT`. In the part with `AF_TP2_SEQ_TRUNK=1` both sides had that switch and `AF_DSA_WIDE8=1` on. There the
new side also worked through one stripe per pass (`AF_TP2_SEQ_UNIT_STRIPES=1`), and `max` takes two. The longest prompt was 16,385 tokens in that part,
16,384 for `AF_A8_SUM16`, and 81,920 for the other three.

**The corrected check.** `AF_OPTC_TILE` has two parts: the products, and the sums of each row. In its first proof (engine `1717793a237e`) the fixed order
replaced the row sums of the new kernel in the feed forward layers with its own. A wrong row sum would not have been seen there. Now a sum that is further
off than rounding can explain stays as it is, and the engine writes a line about it into its log. With this check all numbers were equal again. The logs of
both machines have no such line in any of the five starts. Two limits: the engine does not print how many sums it checked, only wrong ones. And rank 1
reports only when another request begins, so its last requests of every start are not covered.

#### Tests on one GPU, without the model

- **`AF_OPTC_TILE`:** 513 comparisons with upstream's kernel, 0 failed. Twelve values of the switch are in it, also the 8 that `max` uses. An earlier version
  of this test ended with 9 of 318 comparisons different. All 9 were in one shape (515 rows, 384 x 128). There each row sum has three parts, and a GPU adds
  them in the order in which they arrive, so upstream's own kernel does not repeat itself either. The test now leaves out the shapes of that kind and says
  nothing about them.
- **`AF_GDP_WY3`:** its program has parts that wait for each other, so it could hang if other programs kept it from getting enough of the GPU. Beside other
  programs, with 16,384 and 32,768 rows, every launch ended and gave the same bits. Then the test blocked 38 of the 48 processor groups of the GPU for 15 s,
  so that one part too few could run. The launch ended after 10.8 s with an error and did not hang. That is what the limit of 10 s for every wait is for. This
  was not tried inside the engine with the real model.

#### The run that failed

An earlier run of `AF_A8_SUM16`, `AF_GDP_SCAN_V32`, `AF_DSA_KHOIST` and `AF_NODE_PRIO_TP2=2` together ended as `FAILED` (`kwin-20261229-043846`, engine
`a7e6d8b542c5`, preset `max` of that evening, copies off). One reply had other tokens than its control, from token 21 on. The run stopped there and the reason
was not found. Until then it had read 32K 0.6% and 128K 0.8% faster, with one visit on each side, so that is a hint and no result. Two of the four,
`AF_A8_SUM16` and `AF_DSA_KHOIST`, have been proven on `sprint` since. `AF_GDP_SCAN_V32`, which acts in `max` only for shapes that `AF_GDP_WY3` does not take,
and `AF_NODE_PRIO_TP2` have no such proof with the real model.

### Quality of the whole set

These checks compare `max` with `sprint`, which has upstream's arithmetic. `sprint` was measured twice and `max` once. This is the final package, engine
`840f3ea47c2f`, preset `max` as it is in this repository, with its pool of 4,194,304 tokens and all copies. Folder `checks-20261229-091654`.

| Check | What it asks | `max` | Control, two visits |
|---|---|---|---|
| Code words | are eight codes found that were hidden in long prompts? | 8 of 8 | 8 of 8 in both |
| Mixed prompts | does every client get the answer to its own prompt? | all 236 | all 236 in both |
| Likelihood, one text of 65,536 tokens | how well does the model predict a text? In nats per token, smaller is better | 0.608486 | 0.608798 and 0.608570 |
| Likelihood, one text of 16,384 tokens while three other replies are written | the same | 1.246395 | 1.247440 and 1.247143 |
| Interrupted reading, 32,768 tokens | is a prompt that others interrupt read as well as one in one go? The difference, in nats per token | +0.000973 | +0.000166 and -0.000293 |
| Interrupted reading, 131,072 tokens | the same | -0.000150 | +0.000141 and -0.000061 |
| Own first choice, one client and eight clients | how often is a written token also the first choice of the reading path? | 97.66 and 96.83% | 97.27 and 96.78% |
| Impossible tokens, one, four and eight clients | how many written tokens cannot come from the model's own distribution? | 0 of 1,024, 0 of 4,096 and 0 of 6,144 | 0 of 2,048, 0 of 8,192 and 0 of 12,288 |

The result is `PASSED`. The benchmark lets the likelihood be 0.002 nats per token worse and the first choice one point lower, or more where chance alone
moves it more. In the rows about the first choice and impossible tokens, the control is both of its visits together.

**How to read it.** In both likelihood rows `max` is a little better than both visits of the control, by 0.00008 to 0.0010 nats per token. In the earlier
checks below it was mostly a little worse. So this is chance and no gain. One row speaks against `max`: the interrupted prompt of 32,768 tokens lost more than
in both visits of the control. It is inside the limit, and a control in an earlier run lost 0.000724.

A comparison token by token says little here. Of nine prompts at temperature 0, two gave the same tokens as the control. In the other seven the two visits of
the control already differ from each other.

#### Earlier checks

Two earlier runs, on December 28 and 29, used engine `1518d8a21958`. The `max` that they checked was not the `max` of today:

- It did not have the later kernels: `AF_GDP_WY3`, `AF_GDP_SCAN_V32`, `AF_DSA_KHOIST`, `AF_DSA_LDSM`, `AF_DSA_PIPE`, `AF_SMQA_V3`, `AF_OPTC_TILE`,
  `AF_A8_SUM16`, `AF_PCA_B8_ONEPASS`, and `AF_NODE_PRIO_TP2` stood at 1 instead of 2.
- It did not have `AF_PF_PACK`, which reads several short prompts in one pass.
- It had `AF_GDP_PIPE2` and `AF_MOE_EARLY` on, which were dropped later, and upstream's value for `NC_FITQ2_OVERLAP_RED_SH`.
- It kept the picture layers in memory, and its free memory fell below 3 GiB, see [Memory](#memory).

The first run is `checks-20261228-221735`, the second one `checks-20261229-011134`. In each of them `sprint` was measured twice and `max` once.

| Check | Run | What it asks | `max` | Control |
|---|---|---|---|---|
| Code words | first | are eight codes found that were hidden in long prompts? | 8 of 8 | 8 of 8 in both visits |
| Mixed prompts | first | does every client get the answer to its own prompt? | all 236 | all 236 in both visits |
| Likelihood, one text of 65,536 tokens | first | how well does the model predict a text? In nats per token, smaller is better | 0.604669 | 0.604597 and 0.604613 |
| | second | the same | 0.605429 | 0.605213 and 0.605359 |
| Likelihood, one text of 16,384 tokens while three other replies are written | first | the same | 1.244293 | 1.245070 and 1.244226 |
| | second | the same | 1.245241 | 1.245169 and 1.244123 |
| Interrupted reading, 32,768 and 131,072 tokens | first | is a prompt that others interrupt read as well as one in one go? The difference, in nats per token | -0.000138 and -0.000143 | +0.000724 and -0.000183, second visit -0.000103 and -0.000013 |
| Own first choice, one client and eight clients | first | how often is a written token also the first choice of the reading path? | 96.48 and 96.58% | 97.27 and 97.19% |
| Own first choice, five, six, seven and eight clients | second | the same | 96.64, 97.14, 96.65, 97.07% | 95.51, 96.71, 97.38, 96.78% |
| Impossible tokens, one client and eight clients | second | how many written tokens cannot come from the model's own distribution? | 0 of 1,536 and 0 of 12,288 | 0 of 3,072 and 0 of 24,576 |

Both runs ended as `PASSED`, with the same limits as above.

**What spoke against `max` there:** in three of the four likelihood rows it is a little worse than both visits of the control, by 0.00006 to 0.0011 nats per
token. In the first run its first choice was also lower than the control's, with one client and with eight. In the second run that did not happen again with
eight clients. All of this is inside the limits, and with one visit of `max` in each run it cannot be told from chance.

The log of the first run prints -0.000777 for both likelihood checks. That was an error of the benchmark, which has been corrected: it stored two texts under
one name. The numbers above come from the field `mean_nll` of the result files.

`turbo` passed the same checks in the first run: likelihood 0.604867 and 1.244840, first choice 97.66 and 97.02%.

Two later runs also had quality checks, and each covers only a part of today's `max`:

- **Run C** (new kernels, with `AF_GDP_SCAN_BF16`, which `max` no longer has). Likelihood of 65,536 tokens: 0.000309 better, its two controls differ by
  0.000243. 16,384 tokens while three replies are written: 0.000383 worse, the controls differ by 0.000620. First choice with eight clients and prompts of
  4,096 tokens: 99.66% against 99.73%.
- **Run J** (`AF_PF_PACK=4096`, without the new kernels). Likelihood of 2,048 tokens while three replies are written: 0.002106 better, the controls differ by
  0.004389. First choice with eight clients: 96.68% against 97.09%, with prompts of 2,048 tokens 99.76% against 99.46%.

**One token in run J is unexplained.** With `AF_PF_PACK=4096`, 1 of 2,048 written tokens was impossible by the rule in the table. The two visits of its
control had 0 of 2,048 each. The token lay 1.10 nats below the point where the sampler cuts, and the check tolerates 1.0 because writing and reading round
differently. One token is too few to judge. `AF_PF_PACK` is on in the final package, which had 0 of 6,144 with eight clients and 0 of 11,264 in all. At one in
2,048, about three would be expected in 6,144. So it did not come back, but nobody has found its cause.

The code words and mixed prompts of the older run against upstream's settings were all right as well: 4 of 4 codes at 32K and at 128K, and 12 of 12 replies with
and 12 of 12 without pictures.

## More than half of the pool in use

This run put more into the conversation memory than any test before it. It is a single run of the final package, engine `2bc2a5b75db3`, with the preset `max`
and without a control. Command: `arcflash/bench/ab.py solo max --suites "long 600000"`. Folder: `solo-max-20261229-104918`.

| Step | Result |
|---|---|
| One prompt of 600,125 tokens with four hidden codes | the reply had 4 of 4 codes |
| Then eight clients at the same moment, each with its own prompt of 300,000 tokens | all eight replies came with all of their 64 tokens |
| Pool in use right after these eight replies, as the engine reports it | 2,408,448 tokens. The engine counts whole pages of 512 tokens |
| Lowest free memory of the whole run, rank 0 / rank 1 | 3.59 / 4.64 GiB, in the first quarter of its time |
| Lowest free memory in the last quarter, rank 0 / rank 1 | 3.85 / 4.77 GiB |

**What it shows.** At least 57% of the pool of 4,194,304 tokens was in use at once. That is 1.47 times upstream's whole pool of 1,638,400. The benchmark noted
no problem. Free memory did not shrink while the pool filled. Its lowest value came early, when the engine can have read only about 20% of what the pool holds
(estimate from its reading speed).

**Why "at least".** The benchmark asked for the use of the pool only twice: after the first prompt (601,600 tokens) and after the eight replies. While the eight
prompts were read, the first prompt was probably still stored as well. So for a while up to about 3.0 million tokens may have been in use, 72% of the pool. This
is an estimate from the engine's rules for dropping old prompts. It was not measured.

**What it does not show.**

- **A full pool.** All prompts of this run together have 3,000,125 tokens, fewer than the pool holds. So this run says nothing about what happens when the pool
  runs out of room.
- **Right answers from the eight clients.** Their prompts have no hidden code, so there was nothing to check. It is only known that all tokens came.
- **A gain in speed.** There was no control. The engine read all 3,000,125 prompt tokens in less than 881 s, so at least 3,405 tok/s on average. This is only a
  lower bound: the 881 s also hold the writing of 552 tokens and every wait, and not all copies were loaded. Do not compare it with the 32K and 128K rows,
  which time one shorter prompt at a time.
- **The memory with all copies.** This start loaded 43 of the 47 copies on rank 0. Rank 1 loaded 47, but smaller ones. That was 0.93 and 0.91 GiB instead of
  1.17 GiB. The likely reason is the test itself: it held its 3 million prompt tokens in the memory of rank 0 while the engine started, and both ranks go by the
  one with less room. With all copies about 0.25 GiB less would have stayed free on each machine (estimate).

## Memory

Lowest free memory during a run, rank 0 / rank 1. The rule of this project: **below 3 GiB a setting is not fit to serve.** Quality checks usually go lower than
speed tests, so the kind of test is named. All runs used chunks of 16,384 tokens.

| Preset | Run | Lowest free memory | Fits the rule |
|---|---|---|---|
| `max`, final package | quality checks, all copies, reserve of 4 GiB | 3.01 / 4.07 GiB | **yes, but with no room to spare** |
| `max`, final package | main comparison, C1 and C4, all copies, reserve of 4 GiB | 4.30 / 4.97 GiB | yes |
| `max`, final package | single run, C1, C4 and C8, all copies, reserve of 4 GiB | 3.69 / 4.33 GiB | yes |
| `max`, final package | single run, [2,408,448 tokens of the pool in use](#more-than-half-of-the-pool-in-use) at its end, 43 of 47 copies on rank 0, reserve of 4 GiB | 3.59 / 4.64 GiB in the first quarter of the run, 3.85 / 4.77 GiB in the last | yes |
| `max`, older build | older run of the comparison, C1 and C4, reserve of 5 GiB | 4.08 / 5.00 GiB | yes |
| `max`, older build | the same run, checks with pictures, 6 of 47 copies on rank 1 | 3.41 / 5.61 GiB | yes |
| `max`, older build | comparison for C8, all copies, reserve of 4 GiB | 4.23 / 4.92 GiB | yes |
| `max` without the group of run C | run C, quality checks, all copies, reserve of 5 GiB | 3.34 / 4.13 GiB | yes |
| `max` of December 28, pictures from disk | run K, checks with pictures, all copies, reserve of 4 GiB | 3.40 / 4.41 GiB | yes |
| `max` of December 28, picture layers in memory | first quality run, reserve of 4 GiB | 4.84 / 2.93 GiB | **no** |
| the same | second quality run | 3.60 / 2.18 GiB | **no** |
| `upstream`, 4 slots | main comparison, C1 and C4 | 7.71 / 5.53 GiB | yes |
| `upstream`, 4 slots | older run of the comparison, C1 and C4 | 7.39 / 5.33 GiB | yes |
| `sprint` | control of the quality checks of the final package | 6.62 / 4.53 GiB | yes |
| resident `turbo` at the time | first quality run, engine `1518d8a21958` | 2.48 / 2.87 GiB | **no** |
| resident `turbo` | run L, engine `1518d8a21958` | 3.32 / 2.74 GiB | **no** |
| `turbo` with the seven memory switches | run L | 5.06 / 2.75 GiB | **no** |
| `turbo` of that day, without `AF_TURN_CKPT_MIN` and `AF_TURN_TAIL` | run A, engine `0a6e20002bee` | 2.87 / 2.97 GiB | **no** |
| `turbo` without these two | control of run I, engine `1518d8a21958` | 2.48 / 2.16 GiB | **no** |
| the same with `AF_PF_BURST_HOLD_MS=4000` | run I | 2.02 / 2.28 GiB | **no** |

**`max`** fits the rule only because it reads the picture layers from disk (`AF_VISION_RESIDENCY=stream`), and only just. In the quality checks of the final
package rank 0 had 3.01 GiB left at its lowest moment. The log of that run does not print this number. It stands in the result file of the visit
(`checks-20261229-091654/visit-003.json`, field `mem_avail_min_gib`, 3.013). The benchmark looks about once per second, so a shorter dip can be missed. These
checks send pictures, up to 24 requests at once and prompts of 131,072 tokens that are interrupted. The file does not say which of them took the most. Watch
the free memory of rank 0 when you serve with `max`. In the other three runs of the final package more stayed free, on both machines. The two earlier runs with
the picture layers in memory broke the rule.

**A well filled pool** did not make the free memory shrink, in a single run that lacked a part of the copies,
[see above](#more-than-half-of-the-pool-in-use). Quality checks beside a well filled pool have not been tried, and neither has a full pool.

**The old `turbo`** fell below the floor on both ranks. On rank 1 it held the picture layers, about 3 GiB. Reading them from disk raised the lowest free
memory of rank 1 from 2.40 to 4.64 GiB in run K, on top of `max`. Rank 0 holds no picture layers, so that does not help there. What helped rank 0 are the
seven memory switches: 5.06 instead of 3.32 GiB in run L. The [current presets](PRESETS.md#presets) combine both changes. Their hardware minima are still unknown.

The pool itself takes 16.76 GiB on each rank. The start of the final package printed that number.

## Pictures

How long a client waits for the first word after a request with one picture. Matrix `vision`, folder `vision-20261229-084954`, engine `1717793a237e`,
preset `max` with `AF_OPTC_TILE=8`, copies off.

| `AF_VISION_RESIDENCY` | Where the picture layers are | Small picture, 336 pixels | Large picture, 1,540 pixels | Lowest free memory, rank 1 |
|---|---|---:|---:|---:|
| `resident` (all presets but `max`) | always in memory | 0.26 s | 2.34 s | 2.90 GiB |
| `stream` (`max`) | read from disk for every picture | 1.62 s | 2.60 s | 6.46 GiB |
| `cached` | read from disk once, then kept while pictures come | 0.26 s, the first one 1.73 to 1.81 s | 2.35 s | 3.30 GiB |

Every client got the answer to its own picture. The benchmark's own verdicts are `MIXED` for `stream`, because pictures wait longer, and `HURTS` for `cached`,
because rank 0 had 0.19 GiB less free memory than its control.

`stream` leaves room for all copies of weights. If you send many small pictures, `cached` answers sooner, but it needs about 3 GiB on rank 1 while pictures
come. **It was measured with the copies off. With the copies of `max` it has not been tried and may leave less than 3 GiB free** (estimate: in
the quality checks the final package had 4.07 GiB on rank 1). Look at the free memory before you serve with it.

## Tried and dropped

| What | Why it was dropped | Evidence |
|---|---|---|
| `AF_GDP_PIPE2=1` | reading is 2.2% faster at 32K and 2.1% faster at 128K without it | run B, `DROP` |
| `AF_MOE_EARLY=1` | +0.6% and +0.1% without it, no difference | run B, `NO EFFECT` |
| `AF_GDP_SCAN_BF16=1` | it rounds differently. `AF_GDP_WY3` is faster and gave the same bits as upstream's kernel on `sprint` | run D |
| `AF_GDP_WY3_FREE=8` | +0.9% and +0.9%, below the limit of 1.0% | run D, `NO GAIN` |
| `AF_WIN3_PIPE` | a long prompt never reaches it while `AF_TP2_SEQ_TRUNK=1` is on | read in the source |
| Chunks of 26,624 or 32,768 tokens (`AF_CHUNK`) | 128K: 3,559.0 against 3,524.6 tok/s for 26,624 (engine `36a574afc758`, copies off), so about 1%. Lowest free memory falls from 5.79 / 5.87 to 3.96 / 4.87 GiB, and other new prompts wait longer for their turn. With 32,768 tokens rank 0 fell to 2.79 GiB (engine `a7e6d8b542c5`, copies off) | one single run each, no control |
| A fixed number of guessed tokens, five for one client and three for several | C1 41.1 against 45.0 tok/s. C4 101.5 against 103.2, which shows nothing | one single run each, no control, engine `1518d8a21958`, both with the step trace on |
| Other sizes of the parts that go over the cable (`AF_TP2_SEQ_STRIPE_PAIRS` 2 and 8, `AF_TP2_SEQ_UNIT_STRIPES` 1 and 3) | 128K between 3,339.7 and 3,362.3 tok/s, the normal sizes 3,370.9 | single runs, no control, engine `1518d8a21958`, copies off |
| `AF_MOE_M128=2` | about half the gain of `AF_MOE_M128=1` | **kernel bench only** |
| `AF_MOE_CHASE` | slower in most shapes | **kernel bench only** |
| `AF_FFN_PIPE` | no gain | **kernel bench only** |
| Scale tables of the weights in another order | saves 0.31 to 0.36 ms per layer, 2.43 ms were needed to pay for the change | **kernel bench only** |
| Overlapping the first sum over the cable with the experts while writing | best case 0.05%, 2.3% and 0.3% for one, four and eight clients, and 3% was asked for | **estimate** from timings of two runs, never built |

A kernel bench runs one GPU program alone, on one machine, with made-up weights. Its numbers are **not** engine speed.

`NC_FITQ2_OVERLAP_RED_SH=32` in `max` is an upstream setting that was chosen from single runs at 128K: upstream's value 8 gave 3,308 tok/s, and 16 to 48 gave
3,355 to 3,371. There was no control, so this is a hint and not a proven gain, and it does not say which value between 16 and 48 is the best. Engine
`1518d8a21958`, copies off, `AF_GDP_PIPE2=0`, some of the runs with `AF_MOE_EARLY=0`.

## Limits of this evidence

- One pair of machines, two days. Other machines, clocks and room temperatures will give other numbers.
- The control is our build with upstream's settings, not the author's engine.
- The main comparison has two visits on each side. The comparison for eight clients and those of single switches were made with older builds. The speed of the
  final package with eight clients comes from a single run without a control.
- The comparison for eight clients is formally `OPEN`, because the control lacked four copies in one visit.
- The quality checks of the final package had one visit of `max` against two of the control.
- No gain in the writing rate is shown for one client or for four.
- The gains of single switches do not add up to the gain of the set.
- C1 varies too much to show anything below about 17% in the main comparison and 22% in the older run. Smaller claims for one client are not possible yet.
- Speed was measured with prompts of about 1,000 tokens for writing, and of 32,768 and 131,072 tokens for reading. The longest prompt had
  600,125 tokens. Its speed was not measured on its own. A prompt of 1,000,000 tokens has not been measured.
- There was no hour of mixed load, no test of session files (`AF_SESSION_DISK`) and no test that kills one rank under load in these logs.
- No test has filled the pool of 4,194,304 tokens, see [the run that used the most of it](#more-than-half-of-the-pool-in-use). The next largest test,
  `paused/131072`, read 528,110 tokens.
- In the quality checks `max` came down to 3.01 GiB of free memory on rank 0. Such a load beside a well filled pool may take more, and that has not been measured.
- The bit by bit proof ran on the preset `sprint`: small pool, no split pool. Long prompts in `max` take the path of `AF_TP2_SEQ_TRUNK=1`, and there only
  `AF_OPTC_TILE=8` is proven, with prompts of up to 16,385 tokens.
- The bit by bit proof covers a few prompts, one request at a time. While tokens are written it compares only the tokens, not the numbers behind them.
- There is no log of a start of the presets `agents` and `quality` on hardware. `quality` has the engine settings of `turbo`.
- One run with the guards for memory and network order on (`AF_SCRATCH_CANARY=1`, `AF_RDMA_ORDER=2`) ended without an alarm, engine `1518d8a21958`. The
  kernels that came later have not run with these guards.

## Goals

The goals were set before the first run. The measured values are the final package: the main comparison for the first four rows, and a single run without a
control for eight clients.

| Test | Upstream, published in its README | Goal | Measured | |
|---|---:|---:|---:|---|
| Shared KV pool | 1,638,400 tokens | 4,194,304 tokens | 4,194,304 tokens | starts and serves, [at least 57% of it was in use in a test](#more-than-half-of-the-pool-in-use), never full |
| Cold prefill, 131,105 tokens | 2,877.0 tok/s | 3,500 tok/s | 3,665.0 tok/s, with 131,072 tokens | reached |
| Decode, one client, prose | 50.2 tok/s | 58 tok/s | 48.3 tok/s | **not reached** |
| Decode, four clients, prose, total | 111.7 tok/s | 140 tok/s | 108.2 tok/s | **not reached** |
| Decode, eight clients, prose, total | not published | 160 tok/s | 153.6 tok/s | **not reached** |

Cold prefill means reading a prompt of which nothing is stored yet. Upstream's published numbers for writing are higher than what our runs of upstream's
settings gave on these machines (43.5 and 103.5 tok/s in the main comparison). The prompts are not the same, so the two do not compare directly.

## Rules

1. Measure upstream first, on the same two machines and the same day. All later numbers are compared with that run, not with the published one.
2. Change one thing at a time, alternate the order (A, B, B, A) and repeat. `arcflash/bench/ab.py` does this, and its folder is the receipt.
3. A `SAME_BITS` switch has to give the same tokens at temperature 0. If it does not, it is wrong, however fast it is.
4. A speed switch goes from `max.conf` into the other presets only when its row is in this file and the owner has said yes to it.
