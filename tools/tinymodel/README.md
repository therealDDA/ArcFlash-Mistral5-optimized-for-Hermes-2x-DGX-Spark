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
```

Knobs are any `AF_*`, `NC_*` or `EMU_*` variables. A label is a directory under `build/e2e/runs` with `result.json`, `tap.bin` and the
output of both ranks. `run` returns 1 when a request did not end, a rank died or a checker reported an error. `compare` returns 0 for the
same tokens, 1 for different ones (with `--strict` also for different hidden states), 2 when a run is incomplete or has checker errors.

The script builds with `tools/gpuemu/emu.mk`, needs the dev container image, keeps models and translated kernels in the podman volume
`arcflash-e2e`, and takes one of the two `emu` slots of `slot.sh`. Two ranks need about 3 GB of memory. The first run after a change of the
translator compiles about 100 kernels. The script holds the slot for one start of the engine at a time. When others wait, split a long list of
scenarios with `-s`.

## Scenarios

| Name | Requests | What it reaches |
|---|---|---|
| `chat` | 24 prompt tokens, greedy | MTP chain and trunk + verify graphs, argmax verification |
| `sampled` | 40 and 9 prompt tokens, temperature 0.8 and 0.3 | conditional graph with drafts, distributed sampling |
| `prefix` | 600 tokens, then extended, repeated, forked at 512 | prefix cache: publish, extend, exact hit, fork |
| `streams` | 4 at once (20 to 420 tokens), then 2 at once | packed prefill, prefill beside running streams, multi lane graphs, mixed greedy and sampled lanes |
| `boundary` | 2,040 prompt tokens, decode past 2,048 | cold prefill in two chunks, the switch from dense attention to DSA selection |
| `long` | the same prompt and 80 tokens more | prefill across the limit, DSA selection in decode |
| `chunks` | the same and 1,200 tokens more, greedy | two chunks entirely behind the DSA limit |
| `cold` * | 3,300 tokens that nothing has cached | four chunks in one request |
| `copy` * | repeated text, greedy and sampled | drafts copied from the prompt |
| `yield` * | 3,400 tokens, and 60 tokens a moment later | a short request arriving while a long prompt is read |
| `mix8` * | 8 at once, needs `-e '--slots 8'` | greedy, sampled, repeating and short lanes together, one of them past 2,048 tokens |

Those with a star run only when named with `-s`. `-e '--gap 2'` changes the time between the requests of a wave, `-e '--serial'` sends them one
after the other, which is the reference for a concurrent run. `boundary`, `long` and `chunks` find the prefix of the one before in the cache.
Named alone they start cold and take correspondingly longer.

Prefill chunks have at most 1,024 rows. `-e '--max-batch 2048'` or more reaches wider chunks and needs about 0.5 GB more per rank. Two such runs at
the same time do not fit into the 10 GB of the shared VM: the kernel then kills a rank, which shows as exit code -9.

Prompts are runs of the model's own next token chain with random jumps, so drafts are accepted and rejected.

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

## Limits

- Only the kernels of the emulator's supported set and the paths of the scenarios above are covered. Vision, contexts beyond a few thousand
  tokens, disk swap of sessions and the shared memory image ring are not.
- The interleaving of concurrent requests follows host time. In `streams` the batches can differ between two identical runs. Rows are
  still matched by prefix.
- cuBLAS is a plain f32 GEMM and `tanh`, `exp` and friends are more accurate than on hardware, see `tools/gpuemu/README.md`.
- The dense width must be at least 5,632. Below that TP=2 leaves the fused dense path, and the other path overflows a buffer of 1,024 rows
  with a full prefill chunk. The real width is 22,528.
- Random weights exercise the arithmetic, not the quality. A lossy knob needs a real model.
