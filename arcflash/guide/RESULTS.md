# Results

What was measured on two DGX Sparks on December 28 and 29, 2026. Every measured number on this page stands in a raw log of the benchmark
`arcflash/bench/ab.py` or of a test on the GPU. The logs and result folders are not part of this repository, so each table names its folder or its engine.

A line that begins with **PENDING** marks a run that has not ended yet. Its place is kept free and nothing is guessed.

## In short

- **Reading long prompts:** the preset `max` is 17.7% faster at 32,768 tokens and 18.4% faster at 131,072 tokens than the same engine with upstream's
  settings.
- **Writing for one client:** no difference that this measurement can show. `max` gave 44.6 to 51.0 tok/s with the same settings, so only a change above
  22% would count.
- **Writing for several clients:** the writing rate for four clients is 5.1% higher. The larger gain is the wait. With four clients the last one gets its
  first word after 1.6 s instead of 9.0 s.
- **Conversation memory:** the pool of 4,194,304 tokens works, 2.56 times upstream's 1,638,400.
- **Price:** less free memory, and replies that can differ from upstream's in rounding. The quality checks found nothing wrong so far.
- **Not reached:** the goals for writing with one, four and eight clients.

## Words used here

| Word | Meaning |
|---|---|
| Token | a piece of text, often a short word or a part of one |
| 32K, 128K | reading one prompt of 32,768 or 131,072 tokens while nothing else runs, in tokens per second (tok/s) |
| C1, C4, C8 | writing for one, four or eight clients that ask at the same moment, answers of 512 tokens, all clients together, in tok/s |
| Writing rate | the rate while all clients write at the same moment. Reading the prompts is not in it |
| Whole time | all tokens divided by the time from the first request to the last token. The wait for the first word is in it |
| Counts above | the smallest change that this run can tell from chance. Anything below it is no result |
| Control | the settings a change is compared with. The order is control, change, change, control |
| Single run | one run without a control. It shows what came out once and says nothing about a gain |
| Engine | twelve characters that name one build exactly |
| Copies | the engine keeps some weights a second time in a form that is faster to read, as many as fit. All of them are 1.17 GiB per machine |
| Slots | how many conversations can be worked on at the same time |

`WIN`, `KEEP`, `OPEN` and the other verdicts are explained in [CLUSTER_DAY.md](CLUSTER_DAY.md#reading-the-results).

## Preset max against upstream's settings

Both sides ran on **our** build, engine `12e4613f1ef4`. The control is the preset `upstream`: a pool of 1,638,400 tokens and every engine switch of ours
off, except the correction `AF_MULTI_K4_ROWFIX`. `max` had its pool of 4,194,304 tokens and 8 slots. Both read prompts in chunks of 16,384 tokens.

The control has 4 slots in the first six rows, which is the author's setting for two Sparks. It has **8 slots in the last two rows, which is not the
author's setting**. With 4 slots, four of eight clients would only wait in line.

| Test | Slots of the control | Upstream's settings | `max` | Change | Counts above | Verdict | Final package, single run |
|---|---:|---:|---:|---:|---:|---|---:|
| 32K | 4 | 3,173.8 | 3,737.0 | +17.7% | 1.4% | `WIN` | 3,789.3 |
| 128K | 4 | 3,048.4 | 3,611.8 | +18.4% | 1.0% | `WIN` | 3,660.6 |
| C1, writing rate | 4 | 46.4 | 46.8 | +1.9% | 22.3% | `NOISY` | 47.2 |
| C1, whole time | 4 | 44.3 | 44.7 | +1.9% | 21.0% | `NOISY` | 45.1 |
| C4, writing rate | 4 | 102.4 | 107.3 | +5.1% | 4.5% | `WIN` | 106.3 |
| C4, whole time | 4 | 75.2 | 96.2 | +28.0% | 1.7% | `WIN` | 94.5 |
| C8, whole time | 8 | 93.4 | 135.6 | +45.1% | 4.1% | `WIN` | 136.7 |
| C8 with a system prompt of about 600 tokens, whole time | 8 | 56.2 | 105.9 | +88.4% | 5.8% | `WIN` | 105.6 |

The change is computed visit by visit against the control at that moment. It can differ a little from the two columns before it.

The C8 writing rate has no comparison. With upstream's settings the first reply ends before the last one begins, so there is almost no moment in which all
eight write. `max` alone wrote 151.8 to 157.8 tok/s there, and 153.6 tok/s in the final package.

**The last column is another build.** It is the final package, engine `840f3ea47c2f`, preset `max` as it is in this repository, all copies in memory. It
ran once and had no control. Compared with the `max` of the other columns it has one more switch, `AF_OPTC_TILE=8`, and keeps 4 GiB of memory in reserve
instead of 5 GiB (the C8 rows of `max` were measured with 4 GiB already). A comparison of the final package with upstream's settings is still to come:

**PENDING: row h2h-f** (the final sources against upstream's settings, the same tests)

Both comparisons have the formal result `OPEN`, although their rows are clear. The number of copies was not the same in every start: 6 or 35 of one kind
instead of 47 on one machine for `max` in the first comparison, and 43 instead of 47 for the control in one visit of the second. The copies are there to
save time, so the side with fewer of them had the disadvantage.

Folders: `h2h-20261229-074008`, `h2h8-20261229-081019`, `solo-max-20261229-090925`.

### How long a client waits for the first word

From the same runs. Typical is the client in the middle, last is the one that waits longest.

| Test | Slots of the control | Upstream's settings | `max` | Final package, single run |
|---|---:|---:|---:|---:|
| 32K | 4 | 10.33 s | 8.77 s | 8.65 s |
| 128K | 4 | 43.01 s | 36.30 s | 35.81 s |
| C1 | 4 | 0.54 s | 0.54 s | 0.54 s |
| C4, typical / last | 4 | 4.36 / 8.98 s | 1.57 / 1.58 s | 1.59 / 1.60 s |
| C8, typical / last | 8 | 10.61 / 24.20 s | 1.79 / 2.81 s | 1.80 / 2.82 s |
| C8 with a system prompt, typical / last | 8 | 19.49 / 27.37 s | 3.08 / 6.12 s | 3.07 / 6.14 s |

**The other side of it:** the replies start together, so they share the machines from the start, and each one is written more slowly. One of eight clients
gets 18.8 tok/s instead of 21.3, and 17.2 instead of 24.5 with a system prompt. With four clients it is 26.9 instead of 27.4.

### The author's own engine

The table above compares settings, not engines. The author's engine without any change of ours (`c9baa146403b`) ran on the same two machines on December
28, with 8 slots, in single runs: 32K 3,108 to 3,191 tok/s, 128K 3,002 to 3,066, C1 40.3 to 49.5, C4 103.2 and 119.3. That is close to our build with
upstream's settings, but it is no comparison. The run that compares both, matrix `neutral`, has not been made. The author's engine crashed in one of the
two runs, with four clients. That is its issue 49, which `AF_MULTI_K4_ROWFIX` corrects.

## Every switch that was measured

How to read a cell:

- `+1.7%` is the change when the switch is turned **on**.
- `without: -2.5%` is the change when it is taken **out** of the full set. A minus means that the switch helps.
- `whole` is the whole time, otherwise the writing rate is meant for C1, C4 and C8.
- `(?)` is a change below the limit that counts, so it is no result.
- An empty cell was not measured, or the switch cannot act there.

The last column refers to the list of runs below the table.

| Switch | What it does | 32K | 128K | C1 | C4 | C8 | Verdict | Can it change results? | Run |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| `AF_KV_SPLIT=2` with the pool of 4,194,304 tokens (preset `turbo`) | each machine stores one half of the conversation memory | -0.7% (?) | -0.9% (?) | +4.5% (?) | +0.9% (?) | whole +1.9% | works, costs no speed that this run can show | yes, rounding while writing | A |
| `AF_TP2_SEQ_TRUNK=1` | long prompts: each machine computes some steps only for its own half of the rows | without: -4.0% | without: -4.2% | | | | `NEEDED` | yes, rounding while reading | B |
| `AF_MOE_M128=1` | the experts, the largest part of the model, are computed in larger pieces | without: -2.5% | without: -2.4% | | | | `NEEDED` | not by design, not proven on the model | B |
| `AF_AR_TRAIN=4` | works through a chunk in smaller stripes, so the next step can begin on the first ones | without: +0.5% (?) | without: -0.2% (?) | | | | `NO EFFECT`, still on | not by design, not proven on the model | B |
| `AF_BALANCED_CHUNKS=1` | cuts a prompt into equal chunks instead of full ones and a short last one | | without: +0.3% (?) at 131,105 tokens | | | | `NO EFFECT`, still on | yes, rounding while reading | B |
| Group: `AF_A8_SUM16`, `AF_GDP_SCAN_BF16`, `AF_DSA_LDSM`, `AF_NODE_PRIO_TP2=2`, `AF_PCA_B8_ONEPASS` | faster kernels (programs on the GPU) for reading, and two small ones for writing | +3.2% | +3.8% | +2.8% (?) | -3.3% (?) | +0.5% (?) | `KEEP` as a group | yes, because of `AF_GDP_SCAN_BF16`, which `max` no longer has | C |
| `AF_GDP_WY3=3` with `AF_GDP_WY3_RING=4`, in place of `AF_GDP_SCAN_BF16` | the kernel of the recurrent layers prepares and uses its factors in one go | +1.7% | +1.6% | | | | `KEEP` | no, proven | D |
| `AF_GDP_WY3=3` alone | the same with automatic buffer size | +0.4% (?) | +0.8% (?) | | | | `NO GAIN`, so the buffer size is set by hand | not by design, proven in three other forms | D |
| `AF_SMQA_V3=2` with `AF_SMQA_SEG=16` | the attention layers read the places they need up front, in groups | +1.4% | +1.1% | | | | `OPEN`: faster, its replies could not be compared in this run | no, proven | E |
| The same with `AF_DSA_PIPE=3` and `AF_SMQA_SEG=-1` | in addition a faster search for the places that matter | +1.6% | +1.1% | | | | `OPEN`, same reason | no, proven with `AF_SMQA_SEG=16` | E |
| `AF_OPTC_TILE=8` (tested with `AF_WIN3_PIPE=12`) | layers with 5 bit weights finish two rows at once | +1.3% | +1.6% | | | | `OPEN`: faster, its replies were not compared in this run | not by design, part of the proof is repeated, see below | F |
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
| Memory group on `turbo`: `AF_SCRATCH_ARENA`, `AF_VISION_ARENA_ALIAS`, `AF_VISION_COMPACT`, `AF_FITQ_WS_LAZY`, `AF_MEM_DEBT`, `AF_SHADOW_ORDER`, `AF_SHADOW_SYMMETRIC` | work buffers share memory, copies are loaded in a better order | 0.0% (?) | | +4.4% (?) | | whole +0.4% (?) | `OPEN`: 1.74 GiB more free memory on rank 0, 0.01 GiB on rank 1 | not by design | L |

What the short table cells leave out:

- **Group I, a burst of short prompts.** With all five switches the last of eight clients gets its first word after 4.40 s instead of 24.07 s. Five short
  questions that arrive beside three running replies: the last first word comes after 1.14 s instead of 1.96 s, but the longest pause of the running
  replies grows from 377 to 461 ms. That is why the verdict is `MIXED`. `AF_TURN_CKPT_MIN` and `AF_TURN_TAIL` were only measured inside this group, not
  alone.
- **`AF_PF_PACK`.** The last of eight clients gets its first word after 3.06 s instead of 4.67 s. With four clients the typical one waits longer, 1.67 s
  instead of 1.43 s, and the last one shorter, 1.68 s instead of 2.28 s. Answers without thinking: +9.1% for eight clients. With a system prompt: +12.7%.
  Both are whole time.
- **`AF_MULTI_B8_TP2`** needs memory: without it 0.63 GiB more stays free on rank 0 and 0.55 GiB more on rank 1.

| Run | Matrix, folder | Engine | Compared with | Copies |
|---|---|---|---|---|
| A | `full`, `full-20261228-163216` | `0a6e20002bee` | upstream's settings with 8 slots, a start for each visit | as many as fitted |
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
`AF_PF_CURSOR_TP2`, `AF_PREFILL_ORDER`, `AF_GDP_SCAN_V32` and the memory switches one by one. They are in `max`, and this page cannot say what each of them
is worth.

## Do the answers stay the same?

There are two questions. Does a switch that promises the same numbers keep the promise? And does the whole set, which does not promise that, still answer
well?

### Same numbers, bit by bit

`ab.py run strict` puts all sums into a fixed order, so that two runs of the same settings give the same bits. Then a switch is turned on and every
likelihood that is read and every token that is written has to be equal. It covers a few prompts, one request at a time.

| Switches | Result | Engine |
|---|---|---|
| `AF_DSA_LDSM` | `PROVEN` | `12e4613f1ef4` |
| `AF_DSA_KHOIST` with `AF_DSA_PIPE=3` | `PROVEN` | `12e4613f1ef4` |
| `AF_SMQA_V3=2` with `AF_SMQA_SEG=16`, alone and with the three above | `PROVEN` | `12e4613f1ef4` |
| `AF_GDP_WY3=3` with `AF_GDP_WY3_RING=4`, and two other forms of it | `PROVEN` | `12e4613f1ef4` |
| `AF_A8_SUM16` | `PROVEN` | `12e4613f1ef4` |
| `AF_PCA_B8_ONEPASS`, `AF_NODE_PRIO_TP2=2` | `NOT COMPARED`: they act only when several requests run together, and such runs do not repeat themselves. 97 of 99 replies were equal, 98 of 99 for the control against itself | `12e4613f1ef4` |
| `AF_OPTC_TILE=8` with `AF_WIN3_PIPE=12` | `PROVEN` with a gap, see below | `1717793a237e` |

**The gap.** `AF_OPTC_TILE` has two parts: the products, and the sums of each row. For one pair of matrices, those of the feed forward layers, the fixed
order replaced the row sums of the new kernel with its own. A wrong row sum would not have been seen there. So `AF_OPTC_TILE` counts as proven for that
pair only after a repeat with a corrected check:

**PENDING: row strict-f** (the proof again with the final sources: `AF_OPTC_TILE`, the index and attention switches, `AF_GDP_WY3`, `AF_A8_SUM16`)

A test of the same kernel on one GPU, without the model, ended with 9 of 318 comparisons different. All 9 are in one shape (515 rows, 384 x 128), with 1 to
3 of 65,920 values each. The value 8 that `max` uses is not among them. One of the 9 runs upstream's own kernel in that shape, so the likely reason is a
sum in order of arrival and not a wrong kernel. The repaired test has not run yet.

An earlier run of `AF_A8_SUM16`, `AF_GDP_SCAN_V32`, `AF_DSA_KHOIST` and `AF_NODE_PRIO_TP2=2` together gave other tokens than its control, from token 21 of
one reply on. The run stopped there and the reason was not found. Two of the four have been proven since. `AF_GDP_SCAN_V32`, which acts in `max` only for
shapes that `AF_GDP_WY3` does not take, and `AF_NODE_PRIO_TP2` have no such proof with the real model.

### Quality of the whole set

These checks compare `max` with `sprint`, which has upstream's arithmetic. They ran on December 28 and 29 with engine `1518d8a21958`, an **earlier** build
whose `max` did not have the kernels of runs C to F.

| Check | What it asks | `max` | Control |
|---|---|---|---|
| Code words | are eight codes found that were hidden in long prompts? | 8 of 8 | 8 of 8 |
| Mixed prompts | does every client get the answer to its own prompt? | all | all |
| Likelihood, 65,536 tokens of text | how well does the model predict a text? Smaller is better, in nats per token | +0.000216 against the control | two control runs differ by 0.000147 |
| Likelihood, three texts of 16,384 tokens | the same | +0.000072 against the control | two control runs differ by 0.001046 |
| Interrupted reading, 32,768 and 131,072 tokens | is a prompt that others interrupt read as well as one in one go? The difference, in nats per token | -0.000138 and -0.000143 | +0.000724 and -0.000183, in a second run -0.000103 and -0.000013 |
| Own first choice, five to eight clients | how often is a written token also the first choice of the reading path? | 96.64, 97.14, 96.65, 97.07% | 95.51, 96.71, 97.38, 96.78% |
| Impossible tokens | how many tokens cannot come from the model's own distribution? | 0 of 1,536 and 0 of 12,288 | |

Both runs ended as `PASSED`. The difference of 0.000216 is a little above what two control runs differ by, and it is very small. The two runs with the new
kernels that had quality checks (C and J) were inside the noise of their controls or close to it. The code words and mixed prompts of the comparison with
upstream's settings were all right as well: 4 of 4 codes at 32K and at 128K, and 12 of 12 replies with and 12 of 12 without pictures.

**PENDING: row checks-f** (the same quality checks for the final package)

## Memory

Lowest free memory during a run, rank 0 / rank 1. The rule of this project: **below 3 GiB a setting is not fit to serve.**

| Preset | Run | Lowest free memory | Fits the rule |
|---|---|---|---|
| `max`, final package | single run, all copies | 3.69 / 4.33 GiB | yes |
| `max` | C1 and C4, reserve of 5 GiB | 4.08 / 5.00 GiB | yes |
| `max` | the same run, checks with pictures | 3.41 on rank 0 | yes |
| `max` | C8, reserve of 4 GiB | 4.23 / 4.92 GiB | yes |
| `upstream`, 4 slots | C1 and C4 | 7.39 / 5.33 GiB | yes |
| `turbo`, the default preset | run A, engine `0a6e20002bee` | 2.87 / 2.97 GiB | **no** |
| `turbo` | run L, engine `1518d8a21958` | 3.32 / 2.74 GiB | **no** |
| `turbo` with the seven memory switches | run L | 5.06 / 2.75 GiB | **no** |

The lowest value seen with `turbo`'s settings was 2.16 GiB, on rank 1 in run I. `turbo` keeps the picture layers in memory (3 GiB on rank 1), and `max`
does not. The shortage in `turbo` is not solved. `AF_VISION_RESIDENCY=stream` raised the lowest free memory of rank 1 from 2.40 to 4.64 GiB in run K, on
top of `max`. It was not tried on `turbo`.

The pool itself takes 16.76 GiB on each rank. The start of the final package printed that number.

## Pictures

How long a client waits for the first word after a request with one picture. Matrix `vision`, folder `vision-20261229-084954`, engine `1717793a237e`,
preset `max` with `AF_OPTC_TILE=8`, copies off.

| `AF_VISION_RESIDENCY` | Where the picture layers are | Small picture, 336 pixels | Large picture, 1,540 pixels | Lowest free memory, rank 1 |
|---|---|---:|---:|---:|
| `resident` (all presets but `max`) | always in memory | 0.26 s | 2.34 s | 2.90 to 3.18 GiB |
| `stream` (`max`) | read from disk for every picture | 1.62 s | 2.60 s | 6.74 GiB |
| `cached` | read from disk once, then kept while pictures come | 0.26 s, the first one 1.73 to 1.81 s | 2.35 s | 3.66 GiB |

Every client got the answer to its own picture. `stream` leaves room for all copies of weights. If you send many small pictures, `cached` is the better
choice. It needs the 3 GiB while pictures come.

## Tried and dropped

| What | Why it was dropped | Evidence |
|---|---|---|
| `AF_GDP_PIPE2=1` | reading is 2.2% faster at 32K and 2.1% faster at 128K without it | run B, `DROP` |
| `AF_MOE_EARLY=1` | +0.6% and +0.1% without it, no difference | run B, `NO EFFECT` |
| `AF_GDP_SCAN_BF16=1` | it rounds differently. `AF_GDP_WY3` is faster and gives the same bits | run D |
| `AF_GDP_WY3_FREE=8` | +0.9% and +0.9%, below the limit of 1.0% | run D, `NO GAIN` |
| `AF_WIN3_PIPE` | a long prompt never reaches it while `AF_TP2_SEQ_TRUNK=1` is on | read in the source |
| Chunks of 26,624 or 32,768 tokens (`AF_CHUNK`) | 128K: 3,559.0 against 3,524.6 tok/s for 26,624 (engine `36a574afc758`, copies off), so about 1%. Lowest free memory falls from 5.79 / 5.87 to 3.96 / 4.87 GiB, and other new prompts wait longer for their turn | one single run each, no control |
| A fixed number of guessed tokens | C1 41.1 against 46.4 tok/s, C4 101.5 against 106.6 | one single run each, no control, with a step profile on |
| Other sizes of the parts that go over the cable (`AF_TP2_SEQ_STRIPE_PAIRS` 2 and 8, `AF_TP2_SEQ_UNIT_STRIPES` 1 and 3) | 128K between 3,339.7 and 3,362.3 tok/s, the normal sizes 3,364.2 to 3,370.9 | single runs, no control |
| `AF_MOE_M128=2` | about half the gain of `AF_MOE_M128=1` | **kernel bench only** |
| `AF_MOE_CHASE` | slower in most shapes | **kernel bench only** |
| `AF_FFN_PIPE` | no gain | **kernel bench only** |
| Scale tables of the weights in another order | saves 0.31 to 0.36 ms per layer, 2.43 ms were needed to pay for the change | **kernel bench only** |
| Overlapping the first sum over the cable with the experts while writing | best case far below a gain of 3% | **estimate** from timings of two runs, never built |

A kernel bench runs one GPU program alone, on one machine, with made-up weights. Its numbers are **not** engine speed.

`NC_FITQ2_OVERLAP_RED_SH=32` in `max` is an upstream setting that was chosen from single runs: 128K 3,308.0 tok/s with upstream's 8, 3,355.5 with 16,
3,355.1 with 24, 3,364.2 with 32 and 3,364.8 with 48 (the last one without `AF_MOE_EARLY`). The step from 8 to 16 is clear. The difference between 16 and
48 is not.

## Limits of this evidence

- One pair of machines, two days. Other machines, clocks and room temperatures will give other numbers.
- The control is our build with upstream's settings, not the author's engine.
- The final package has one speed run without a control. All comparisons were made with builds before it.
- The gains of single switches do not add up to the gain of the set.
- C1 varies too much to show anything below about 20% in the main comparison. Smaller claims for one client are not possible yet.
- Speed was measured with prompts of about 1,000 tokens for writing, and of 32,768 and 131,072 tokens for reading. A prompt of 1,000,000 tokens has not
  been measured.
- There was no hour of mixed load, no test of session files (`AF_SESSION_DISK`) and no test that kills one rank under load in these logs.
- The bit by bit proof covers a few prompts, one request at a time. While tokens are written it compares only the tokens, not the numbers behind them.
- There is no log of a start of the presets `agents` and `quality` on hardware. `quality` has the engine settings of `turbo`.
- One run with the guards for memory and network order on (`AF_SCRATCH_CANARY=1`, `AF_RDMA_ORDER=2`) ended without an alarm, engine `1518d8a21958`. The
  kernels that came later have not run with these guards.

## Goals

The goals were set before the first run. The last column is the final package, a single run without a control.

| Test | Upstream, published in its README | Goal | Measured | |
|---|---:|---:|---:|---|
| Shared KV pool | 1,638,400 tokens | 4,194,304 tokens | 4,194,304 tokens | reached |
| Cold prefill, 131,105 tokens | 2,877.0 tok/s | 3,500 tok/s | 3,660.6 tok/s, with 131,072 tokens | reached |
| Decode, one client, prose | 50.2 tok/s | 58 tok/s | 47.2 tok/s | **not reached** |
| Decode, four clients, prose, total | 111.7 tok/s | 140 tok/s | 106.3 tok/s | **not reached** |
| Decode, eight clients, prose, total | not published | 160 tok/s | 153.6 tok/s | **not reached** |

Cold prefill means reading a prompt of which nothing is stored yet, decode means writing. Upstream's published numbers for writing are higher than what our
runs of upstream's settings gave on these machines (46.4 and 102.4 tok/s). The prompts are not the same, so the two do not compare directly.

## Rules

1. Measure upstream first, on the same two machines and the same day. All later numbers are compared with that run, not with the published one.
2. Change one thing at a time, alternate the order (A, B, B, A) and repeat. `arcflash/bench/ab.py` does this, and its folder is the receipt.
3. A `SAME_BITS` switch has to give the same tokens at temperature 0. If it does not, it is wrong, however fast it is.
4. A speed switch goes from `max.conf` into the other presets only when its row is in this file and the owner has said yes to it.
