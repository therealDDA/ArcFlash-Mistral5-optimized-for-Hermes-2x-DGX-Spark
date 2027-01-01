# Credits

ArcFlash is a set of changes on top of another project's engine. Most of what runs here was written by the people below.
`NOTICE` has the legal part. This file says where ideas came from and which switch turns each of them on.

## The engine

| Who | What |
|---|---|
| [MiaAI-Lab](https://github.com/MiaAI-Lab) | [NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine), Apache-2.0: the whole engine, its kernels, the RDMA collectives, the HTTP server and the launchers. All 14 commits up to the base revision `8300e53` are theirs. Also the FITQ2 checkpoint that this project serves |
| Ash Hart and the [TensorFold](https://github.com/ashhart/TensorFold) contributors | The roofline idea of the multi-stream draft-depth allocator, credited by upstream. `AF_ALLOC_TP2_CAL`, `AF_MULTI_B8_TP2` and `AF_MULTI_K0` tune and extend that allocator |
| [Mistral AI](https://mistral.ai/) | The model and `mistral_common` |
| [Morrowmake](https://github.com/Morrowmake/fitq) | FITQ, the 3.5 bit weight format. `AF_MOE_M128`, `AF_MOE_EPI_FAST`, `AF_MOE_CHASE`, `AF_LMHEAD_M32`, `AF_MOE_PF_TURBO`, `AF_FITQ_SK2`, and `AF_DECODE_FQ3P5_SHADOW` are new kernels and shadow layouts for that format |

## Ideas from other two-Spark projects

An idea is listed only when it is in the code. No source file of these projects is included.

| Project | Idea | Here |
|---|---|---|
| [PlusTen-AI/Mistral-5-Flash-TP2](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2) @ `49b57c5f`, Apache-2.0 | K/V rows split between the ranks by position, owner = bit 8 of the position, so that both ranks scan half of the index | `AF_KV_SPLIT=2` |
| same | both ranks compare a digest of their settings, and a watch for stalled steps | `AF_LOG_KNOBS`, `AF_STALL_SEC` |

## Fixes from pull requests and issues of NemoChonk-Engine

Ported from upstream PRs and issues (December 28-29, 2026).

| PR / Issue | By | Here |
|---|---|---|
| [#39](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/39) | DevRico003 | taken over (`fb6384b`, `c60f5e7`): return HTTP 200 plain text without `tool_calls` on malformed forced tool output in `/v1/chat/completions` (JSON and SSE) |
| [#42](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/42) | MiaDash Agent | taken over: earlier reasoning stays in the prompt, so that a follow-up finds its stored prefix. `NC_DROP_OLD_REASONING=1` drops it as upstream does |
| [#48](https://github.com/MiaAI-Lab/NemoChonk-Engine/issues/48) | ai-ag2026 (fixed by MiaAI-Lab) | taken over (`e56d157`): `/health` reports `engine.has_vision()` unconditionally so TP=2/TP=4 remote vision reports `true` |
| [#51](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/51) | Alexbob0 | taken over: router scores that are not numbers cannot name an expert outside the table. Its row count is not used, because `AF_MULTI_K0` allows lanes with a single row |
| [#52](https://github.com/MiaAI-Lab/NemoChonk-Engine/issues/52) | patrykorwat (implemented by MiaAI-Lab) | taken over (`0c27825`, `e56d157`): zero-copy `--weight-overlay` safetensors loader with metadata validation and stale `.qscale_weight` invalidation |
| [#53](https://github.com/MiaAI-Lab/NemoChonk-Engine/issues/53) | rami-dabain (fixed by MiaAI-Lab) | taken over (`75d4274`): close quietly on peer connection resets (`ConnectionResetError` / `BrokenPipeError` / `ConnectionAbortedError`) in `http_server.py` |
| [#55](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/55) | csillag | only its idea for the server: `/v1/completions` reports an error of the engine as an error. Ours also covers an engine that disappears. What the pull request changes in the engine is covered by `AF_KV_TXN` and `AF_ADMIT_PAGES` |
| [#56](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/56) | csillag | taken over: the body of a request with a wrong key is read away, so that the prompt is not taken for the next request and logged. Other refused requests close the connection here |
| [#57](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/57) | csillag | taken over: only PNG, JPEG, WEBP and GIF pictures are opened |
| [#60](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/60) | rolliejg | only its reach: the pull request scores up to 8 rows of a lane in one pass, so `AF_DSA_WIDE8` now takes 7 and not 6. Its kernel is not used, because ours also scores the half of the keys that a rank holds with `AF_KV_SPLIT` |
| [#61](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/61) | KaguyaGames | per-tensor page populate/evict during weight loading, gated behind `AF_TENSOR_PAGES=1` |
| [#62](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/62) | rolliejg | exact turn checkpointing (`cache_before_suffix` / `turn_checkpoint_pos`), gated behind `AF_TURN_EXACT=1`, plus `cf68085` balanced-tail `std::min(..., next_prefill_chunk_len(...))` guard |
| [#63](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/63) | hackenschere | offline FITQ 2.0 FQ6 PCA sidecar builder (`tools/af_pca.py`) and `decode_n128` split-K `sk=2` projections (`AF_FITQ_SK2=1`, promoted in `max`; default stays `sk=3` matching `cf68085`) |
| [#64](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/64) | hackenschere | copy-aware fused multi-lane verify and `K<=6` draft layout on TP=2 (`AF_MULTI_COPY6=1`, promoted in `max`) |
| [#67](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/67) | hackenschere | exact 16-warp FQ5 A8 sum reduction order (`AF_AR_A8_EXACT=1`), plus `cf68085` `nullptr` `out1_normed` at AR#1 A8-fused call sites to avoid dead BF16 writes |
| [#68](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/68) | hackenschere | opt-in no-atomic decode MoE W2 slot partials and deterministic ordered reduction (`AF_MOE_W2_NOATOMIC=1`; ordered reduction also reused by `AF_MOE_THIN`) |
| [#71](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/71) | Nipale-ai | draft finalize WAR race `__syncthreads()` fixes (`ba675a1`): adds `arena_counts` clamping barriers in `dense_draft_finalize_kernel` and `dist_draft_finalize_kernel` alongside `AF_DRAFT_SYNC_FIX` |
| [#79](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/79) | hackenschere | lock-free scheduler host wall-time accounting and graph-capture counters in `/health` and `/metrics` |
| [#82](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/82) | goinghaywire | recover valid tool calls emitted inside unclosed `[THINK]` blocks |
| [#83](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/83) | JimHouston | `AsyncIpcWriter` UNIX write-half-close (`EPOLLRDHUP`) spin fix, legacy `socket_closed()` poll, IPC event telemetry, and streaming `_chat_client_gone` cancellation alongside `AF_CANCEL_PROBE` |
| [#84](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/84) | JimHouston | opt-in lease-protected noswap tmpfs vision spool (`NC_PRIVATE_VISION_SPOOL=1`, `server/vision_spool.py`) |
| [#86](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/86) | hackenschere | hybrid M8/M16 decode MoE chunking for `T=9..16` reusing `d_chunks128`, gated behind `AF_MOE_HYBRID_M16` |
| [#90](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/90) / [#98](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/98) | florissmit10 | keep text after `[TOOL_CALLS]` that starts no call, preserve legacy JSON calls before later calls, and ignore unnamed JSON objects |
| [#99](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/99) | csillag | accept `x-api-key` auth header alongside `Authorization: Bearer` (and CORS preflight allow-list) |
| `7d65671` | MiaAI-Lab | structured output enforcement for `response_format` `json_object` and `json_schema` (`include/nc_json_constraint.h`) |
| [#109](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/109) | mrexodia | token-ID `[ARGS]` / `[CALL_ID]` splitting across `split_reply`, `_ToolCallStreamer`, and `_recover_reasoning_calls`; preserve literal `</s>` in streamed args; `legacy_tool_calls` JSON parser |
| `093a3cc` / `22ec509` | MiaAI-Lab | 0-ULP decode repairs: `NM>=3` `#pragma unroll 1` 3-CTA/SM occupancy in `fitq_a8_imma_decode_n128*`, 2D M-split in `gemv_bf16_tc_smalln_kernel`, `T<=16` fused `launch_linear_bf16_dual_kcoop`, and BF16 band-interleaved RDMA L2 prefetch |

`AF_MULTI_K4_ROWFIX`, `AF_STOP_CATCHUP` and `AF_ORDERED_UPLOAD` were written here before we saw the pull requests that correct the same faults: #46, #47 and #43.

## Launcher

| Source | Used for |
|---|---|
| [NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine) | `scripts/tp4_cluster.sh` is called for the NFS weight volume. Every engine setting of `start-flash-fitq-tp2.sh` is kept, and a test compares both launchers |
| [DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) by MiaAI-Lab, with a fix by krunkosaurus | memory guard and free memory count |
| [pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4), hang capture by @njs-io | `arcflash/hang-capture.sh` |
| [ArcFlash-DSV41-1214-4M-2x-Spark](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark) | presets, preset switch, systemd supervisor, fleet doctor table, `spark-attic` VMM memory-loan integration (`AF_KV_ATTIC=1`), and sibling Blackwell algorithmic transfers (PDL, thin-group MoE, compact split-KV ordinal lists) |
| [bertholomus/spark-attic](https://github.com/bertholomus/spark-attic) | optional host daemon providing the `+2,044 MiB/rank` GB10 display-carveout VMM loan consumed by `AF_KV_ATTIC=1` |

## Negative results that saved work

Published by others, so ArcFlash does not try them again without a new reason. Not repeated here on hardware.

| Finding | From |
|---|---|
| A fourth draft token with one client costs more than it brings | [ericlewis/spark-nemochonk](https://github.com/ericlewis/spark-nemochonk) @ `6c64ccfe`, `docs/GB10_OPTIMIZATION_GUIDE.md` (eight Sparks) |
| The compact GDP prefill form loses on small batches, below 1,024 rows on two ranks | same |
| Extra MXFP8 copies of the prefill weights do not fit on two Sparks | same |
| A larger cache for converted prefill weights (2 GiB instead of 1 GiB) helps short prompts a little and costs memory and throughput | [palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks) @ `4b3fd172`, `benchmarks/projection-cache` |

## ArcFlash

Robert Wojciechowski ([@wojo](https://github.com/wojo) / [@rwojo on X](https://x.com/rwojo)): [ArcFlash-Mistral5-4M-2x-Spark](https://github.com/wojo/ArcFlash-Mistral5-4M-2x-Spark), the 4,194,304 token configuration, the `AF_` switches with their kernels and
fixes, the launcher in `arcflash/`, and the tests.

## Hermes Derivative (`ArcFlash-Mistral5-optimized-for-Hermes-2x-DGX-Spark`)

- **[therealDDA](https://github.com/therealDDA):** multi-profile Hermes presets (`hermes`, `hermes_exact` with `AF_PREFIX_ENTRIES=24` and RAM-only `AF_SESSION_DISK=0`), `arcflash/local.sh.hermes.example`, SparkDash vLLM token-count Prometheus metrics patch in `server/http_server.py`, Hermes `config.yaml` and `SOUL.md` tool-discipline guide, and live 2x DGX Spark validation on [`Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw`](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw).
- **Nous Research (`Hermes Agent`):** multi-profile agent framework targeted by the Hermes presets and documentation.
