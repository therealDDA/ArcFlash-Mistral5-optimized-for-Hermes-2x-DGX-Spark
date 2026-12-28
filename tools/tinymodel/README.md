# tinymodel: the whole engine, two ranks, no GPU

Runs the real engine program (`src/main.cpp`, `src/engine.cu`, every kernel) as two tensor parallel ranks on the CPU emulator of
`tools/gpuemu`, with a small synthetic Flash checkpoint in FITQ2 format, and talks to it over its own Unix socket. It answers "does the
engine still produce the same tokens and hidden states with these knobs, and does any checker of the emulator complain". **It says nothing
about speed**: every time it prints is emulation time on the host.

## Quick start

From the repository root on the Mac:

```
tools/tinymodel/run_e2e.sh run mine 'AF_NEUTRAL=1'                       # one start of the engine, all scenarios
tools/tinymodel/run_e2e.sh -s chat,sampled ab spec 'AF_NEUTRAL=1' 'AF_NEUTRAL=1 AF_SOMETHING=1'
tools/tinymodel/run_e2e.sh compare mine spec.b                            # any two results
tools/tinymodel/run_e2e.sh baseline                                       # upstream behaviour against itself in other schedules
tools/tinymodel/run_e2e.sh build 'EMU_RACE=1'                             # build and translate ahead, without an emulator slot
tools/tinymodel/run_e2e.sh -r REV run original 'AF_NEUTRAL=1'             # the engine of another revision, on the emulator of this tree
```

Knobs are any `AF_*`, `NC_*` or `EMU_*` variables. A label is a directory under `build/e2e/runs` with `result.json`, `tap.bin` and the
output of both ranks. `run` returns 1 when a request did not end, a rank died or a checker reported an error. `compare` returns 0 for the
same tokens, 1 for different ones (with `--strict` also for different hidden states), 2 when a run is incomplete, has checker
errors, or the second one has more warnings.

The script builds with `tools/gpuemu/emu.mk`, needs the dev container image, keeps models and translated kernels in the podman volume
`arcflash-e2e`, and takes one of the two `emu` slots of `slot.sh`. Two ranks need 3.5 to 4 GB
of memory, and the container has a limit of 4 GB (`EMU_MEM`). The first run after a change of the
translator compiles about 200 kernels. The script holds the slot for one start of the engine at a time. When others wait, split a long list of
scenarios with `-s`.

## Scenarios

| Name | Requests | What it reaches |
|---|---|---|
| `chat` | 24 prompt tokens, greedy | MTP chain and trunk + verify graphs, argmax verification |
| `sampled` | 40 and 9 prompt tokens, temperature 0.8 and 0.3 | conditional graph with drafts, distributed sampling |
| `prefix` | 600 tokens, then extended, repeated, extended differently | prefix cache: publish, extend, exact hit, two continuations of one half filled page |
| `streams` | 4 at once (20 to 420 tokens), then 2 at once | packed prefill, prefill beside running streams, multi lane graphs, mixed greedy and sampled lanes |
| `boundary` | 2,040 prompt tokens, decode past 2,048 | cold prefill in two chunks, the switch from dense attention to DSA selection |
| `long` | the same prompt and 80 tokens more | prefill across the limit, DSA selection in decode |
| `chunks` | the same and 1,200 tokens more, greedy | two chunks entirely behind the DSA limit |
| `cold` * | 3,300 tokens that nothing has cached | four chunks in one request |
| `cold2` * | 4,400 tokens that nothing has cached | with `-g 8 -e '--max-batch 2304'` two chunks of 2,304 and 2,096 rows, the second with history: `AF_TP2_SEQ_TRUNK=1` takes both. The preset `small` then needs more than the 4 GB of the container, a shorter pattern such as `-M '--pattern M*EM-'` needs less |
| `wide` * | 260 tokens, then 2,048 more; needs `-e '--max-batch 2048' -g 8` | one chunk wide enough for `AF_TP2_SEQ_TRUNK` behind a cached prefix |
| `copy` * | repeated text, greedy and sampled | drafts copied from the prompt |
| `yield` * | 3,400 tokens, and 60 tokens a moment later | a short request arriving while a long prompt is read |
| `mix8` * | 8 at once, needs `-e '--slots 8'` | greedy, sampled, repeating and short lanes together, one of them past 2,048 tokens |
| `nan` * | 11 in seven waves, five of them read token 4019; meant for `-M '--nan-token 4019'` | damaged lanes in every kind of decode step and at the first token: they end with `numeric_fault`, their neighbours go on, nothing of them is stored |

Those with a star run only when named with `-s`. `-e '--gap 2'` changes the time between the requests of a wave, `-e '--serial'` sends them one
after the other, which is the reference for a concurrent run. `boundary`, `long` and `chunks` find the prefix of the one before in the cache.
Named alone they start cold and take correspondingly longer.

Prefill chunks have at most 1,024 rows. `-e '--max-batch 2048'` or more reaches wider chunks and needs more
memory: about 0.3 GB per rank for 2,048 rows, so it does not fit under the limit of 4 GB unless `-g 8` switches the shadow copies off. When the limit
is reached the kernel kills a rank, which shows as exit code -9 and is named in the result.
With `AF_SCRATCH_POISON` and `AF_SCRATCH_CANARY` it needs more again: 2,304 rows hit the limit with `-g 8` alone, 2,048 rows passed (peak
3,475 MB) with `-g 8`, `--slots 1 --max-seq-len 4096`, `NC_PREFILL_BF16_SHADOW=0 NC_FITQ2_OPTC_SHADOW=0 NC_FITQ2_PCA_U8_SHADOW=0`.

Prompts are runs of the model's own next token chain with random jumps, so drafts are accepted and rejected.

`--nan-token N` writes NaN into the embedding of token N and changes nothing else. The engine needs no hook for this. 4019 is the sixth token of
the reply that `nan` asks for, and no neighbour has it in its text. The healthy model gives the reference. There the same reply is limited to six
tokens, because a sampled neighbour gets other tokens in other batches:

```bash
tools/tinymodel/run_e2e.sh -s nan run nan.ref
tools/tinymodel/run_e2e.sh -s nan -M '--nan-token 4019' run nan.bad
tools/tinymodel/run_e2e.sh compare nan.ref nan.bad      # only the rows that read token 4019 may differ
```

## The checkpoint

`make_tiny.py` writes `model.safetensors`, `pca256.bin`, `config.json` and `tiny.json` from a seed. Everything kernels hard-code is real:
hidden size 5,632, latent 1,536, head counts, top-10 routing, DSA top-k 2,048, 7,168 wide MTP experts, FITQ2 tiles (3.5 bits for experts, 5 bits
for the trunk, 6 bits for the LM head and the indexer), rotations, signs and row scales. Cut down are the number of blocks, the number of
experts (16), the vocabulary (4,096) and the widths of the routed experts and the dense layers. Presets:

| Preset | Pattern | |
|---|---|---|
| `small` | `M-M*EMEM-` | dense, no FFN, sparse MQA with MoE, GDP with MoE, dense |
| `medium` | `M-M*EMEMEM*EMEM-` | more blocks, one expert layer at the full 7,168 width |
| `wide` | `M-M*EMEM-` | full widths everywhere |

The weights are random codes. All large tensors point into two shared random blobs at different offsets, so a model takes about 330 MB on
disk and is created in seconds. Scales are chosen so that every layer has unit variance. An embedding contains the direction of one LM head row,
so the model predicts "the next token" with a moderate probability and the MTP layer mostly agrees.

`AF_TINY_MODEL=1` (set by the runner) makes the loader accept any number of blocks as a Flash model. It is the only hook the model needs.

## How runs are compared

With `AF_E2E_TAP=FILE` (set by the runner) rank 0 writes the final hidden state of every row the scheduler commits, in prefill and decode, with a hash of
the token prefix that produced it. That is the input of the LM head and the last value all paths share. `compare` joins the rows of two runs
by prefix, so it still works when batching, chunking or speculation differ, and it computes the logits from the hidden states and the LM head. Its report:

- first divergence of every request, and changes in the number of cached tokens and accepted drafts
- how many rows are bit identical, separately for prefill and decode, and for the others the logits difference, KL and top token changes
- rows that one run computed more than once, for example in a cached prefix and again in another batch
- checker errors and warnings, and which of them only the second run has

A knob in the SAME_BITS class must give identical rows. For the other classes read the logits difference.

### What is reproducible

- `e2e.py` sets `EMU_FADD=exact`. Without it two runs of the same engine differ: some kernels add floats with `atomicAdd`, and the last bit depends on which
  block comes first. After a few layers of INT8 rounding that is about 1 percent of the final hidden state, with the same tokens in the runs compared so far. The
  GPU has the same freedom, so on hardware compare control with control before you judge a knob.
- `e2e.py` sets `EMU_THREAD_ORDER=rev`. Upstream's `pca_finalize_sparse_draft_kernel` has a race (`tools/gpuemu/README.md`, "Known failure") that warp 0 always wins in
  the emulator's default order. The draft probabilities are then wrong and sampled drafts practically never accepted (0 of 50 against 23 of 47). In the
  reversed order warp 0 comes last, which does no harm. `EMU_WARPS=fair` accepts the same number, but the emulation took about 1.6 times as long. With
  `AF_DRAFT_SYNC_FIX=1` the race is gone and any thread order may be used. With `AF_NEUTRAL=1` alone a random order can change the drafts.
- `AF_STRICT_SUMS=1` is the way to equal bits without that emulator option, and the only one on hardware: the engine then adds floats, orders DSA lists,
  picks draft candidates and shares time between prefill and decoding in a fixed way (`include/af_strict_sums.cuh`). Test it with `EMU_FADD=round`, because the exact sums hide what it is for.
  Both runs must print `Direct ConnectX-7 Full-Mesh RDMA ACTIVE`: when many kernels have to be translated first, the RDMA self test runs into its time limit
  and the engine falls back to NCCL, which adds in another order. Translate first (`build`) and give the test more time (`AF_RDMA_SELFTEST_MS=180000`).
- The same prefix in a chunk or batch of another shape gives other bits, in upstream too, because other kernels run. With INT8 activations and random weights the
  final hidden state then differs by 3 to 4 percent in the median and 14 percent at most (521 prefill rows of one run). A knob that changes shapes on
  purpose moves within that range. More than that is a reason to look closer.
- Which requests of `streams`, `yield` and `mix8` share a batch depends on host time. Compare tokens there, not bits, or use `--serial`.

## State of 2026-12-28

Host times of the emulator with a second job on the same machine. They differ by a factor of two between runs and say nothing about the GPU.

| Run | Start | `chat` | `sampled` | `prefix` | `streams` | Result |
|---|---|---|---|---|---|---|
| original engine, `AF_NEUTRAL=1` | 50 s | 58 s | 209 s | | | no checker report, 23 of 47 sampled drafts accepted |
| the same, blocks and streams in random order | 77 s | 95 s | 373 s | | | tokens and all 124 hidden states equal to the first run |
| merged tree `f0748614a`, `AF_NEUTRAL=1` | 152 s | 110 s | 427 s | | | tokens and all 124 hidden states equal to the first run |
| original engine before `EMU_FADD` and `EMU_THREAD_ORDER` were set | 43 s | 32 s | 324 s | 669 s | 741 s | no checker report, but no useful speculation in sampled lanes |

`-r REV` for the original engine is any commit of `wip/e2e` up to 71a5ac7: upstream sources, the two test hooks, and the stride of the PCA draft head for
small vocabularies. Not run with this version: `boundary`, `long`, `chunks`, the changed `prefix`, `cold`, `copy`, `yield`, the presets `medium` and `wide`, and
`EMU_RACE`, `EMU_ORDER` and `EMU_TRACK_INIT` over the whole engine.

A comparison of PTX needs care: nvcc 13.3 gives two different register numberings for `fitq_moe_w1_a8_imma_prefill64_kernel` when the same source is compiled
several times.

## Limits

- Only the kernels of the emulator's supported set and the paths of the scenarios above are covered. Vision, contexts beyond a few thousand
  tokens, disk swap of sessions and the shared memory image ring are not.
- cuBLAS is a plain f32 GEMM and `tanh`, `exp` and friends are more accurate than on hardware, see `tools/gpuemu/README.md`.
- The dense width must be at least 5,632. Below that TP=2 leaves the fused dense path, and the other path overflows a buffer of 1,024 rows
  with a full prefill chunk. The real width is 22,528.
- Random weights exercise the arithmetic, not the quality. A lossy knob needs a real model.
