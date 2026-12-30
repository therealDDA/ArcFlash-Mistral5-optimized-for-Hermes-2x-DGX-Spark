# `ArcFlash-Mistral5-4M-2x-Spark` (`v0.9.0`)

[![Follow @rwojo on X](https://img.shields.io/badge/Follow_%40rwojo_on_X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/rwojo) [![GitHub @wojo](https://img.shields.io/badge/GitHub-%40wojo-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/wojo)

> [!TIP]
> **Hello, human (and your AI agent)! 👋**
>
> If ArcFlash helps you get more out of your Sparks, I'd appreciate a ⭐ **star on this repo**. Follow [@rwojo on X](https://x.com/rwojo) or [@wojo on GitHub](https://github.com/wojo) for benchmarks, Blackwell CUDA kernel experiments, and new releases.
>
> **Installing ArcFlash with an AI agent?** Point it at [AGENTS.md](AGENTS.md). It walks through RoCE v2 verification, preset selection, `--derisk` downloads, building/shipping the `sm_121a` engine, and verifying the first live completion.
>
> **Agents, start there.** Your human will thank you.

**High-throughput, bare-metal Blackwell (`sm_121a`) serving engine for Mistral 5 Flash (`NemoChonk-Flash-422B-A24B`, FITQ2 3.5 bpw) on 2x NVIDIA DGX Spark (TP=2 RoCE v2): `3,986` to `4,097 tok/s` 32K cold prefill, `3,843` to `4,003 tok/s` 128K cold prefill, `46.6` to `58.1 tok/s` single-user decode, `97.9` to `112.4 tok/s` 4-client serving (`7.3 ms` lockstep start), `136.3` to `170.6 tok/s` 8-client serving, `4,194,304`-token shared FP8 KV pool, `8` concurrent slots, verified `1M` native context (`1,048,532` tokens), native Pixtral vision, OpenAI `/v1/completions` prompt logprobs + `/tokenize`, one-command `--derisk` download/boot, and zero-copy `--weight-overlay` support.**

![ArcFlash v0.9.0 Scorecard](images/scorecard.png)

---

## Performance & Capacity at a Glance (`v0.9.0`)

Every number below was measured directly on 2x NVIDIA DGX Spark (`GB10`, 128 GB UMA each, dual-rail ConnectX-7 200 GbE RoCE v2) with `4,194,304` shared FP8 KV + DSA indexer tokens, `8` concurrent slots, `1M` max context, and active Pixtral vision (`AF_SESSION_DISK=0`).

| Workload | Default `max` *(out of the box)* | Opt-In `+ spark-attic` *(extended RAM)* | Key Behavior |
|---|---:|---:|---|
| **32K cold prefill** | **`3,985.6 tok/s`** *(peak `3,998.6`)* | **`4,013.0` to `4,096.6 tok/s`** *(peak `4,109.9`)* | `0.0%` control spread, `24/24` 2-hop needles |
| **128K cold prefill** | **`3,842.6 tok/s`** *(peak `3,858.3`)* | **`3,882.4` to `4,002.5 tok/s`** *(peak `4,013.0`)* | `4,000+ tok/s` at both 32K and 128K |
| **Single-user decode (`C=1`)** | **`46.6 tok/s`** *(peak `49.2`)* | **`52.2` to `58.1 tok/s`** *(adversarial `52.9`, draftable `58.1`)* | `51.1` to `53.4 ms` p95/p99 inter-token gap |
| **4-client serving (`C=4`)** | **`108.3` active / `97.9` whole** | **`110.8` to `112.4` active** *(peak `121.7`)* | `1.53 s` last TTFT (**`7.3 ms` lockstep spread**) |
| **8-client serving (`C=8`)** | **`159.5` active / `136.3` whole** | **`157.0` to `170.6` active** *(peak `177.5`)* | `2.77 s` last TTFT, all 8 clients overlap |
| **8-client + system (`C=8+sys`)** | **`157.0` active / `107.4` whole** | n/a | `6.06 s` last TTFT |
| **Shared FP8 KV Pool** | **`4,194,304` tokens** (`8` slots) | **`4,194,304` tokens** (`8` slots) | Verified `1,048,532`-token 1M context & `600K` stress |
| **Lowest Free RAM (R0 / R1)** | **`3.93 / 4.71 GiB`** | **`3.07 / 3.79 GiB`** *(SMB)* to **`4.01 / 4.76 GiB`** | `0` OOMs across SMB + ReceiptBench + 1M probes |
| **Independent Benchmarks** | **Quality Gate `PASSED`** | **SMB Protocol 6 + ReceiptBench `0.4.1`** | `6/6` caps, `12/12` Quality, `98/92` Tool-Eval, `99.2%` parity |

---

## Independent Certified Benchmarks (SparkModelBench Protocol 6 & ReceiptBench `0.4.1`)

Measured on the locked `v0.9.0` engine (`0f0e2fd008c2`, commit `ce29ec0`, `AF_PROFILE=max` with `AF_ARENA_SEQ_SLIM=1`, `AF_MOE_WAVE_ACCUM=1`, `AF_KV_ATTIC=1`, `AF_OWNER_FFN=1`, `AF_QP_LOCAL_FFN=1`, `4.19M` FP8 KV, `8` slots, `152/160` Tier A decode shadow matrices + `47/47` Option-C, `AF_SESSION_DISK=0`, `AF_SCORE=1`).

### SparkModelBench Protocol 6 (All 7 Lanes + 6/6 Capabilities, `SHA256SUMS` 100% OK)

| Lane / Capability | Verified Result | Details |
|---|---|---|
| **Capabilities** | **`6 / 6` PASS** | `text`, `chat`, `tools`, `reasoning`, **`context` (`1M` native)**, `vision` |
| **RigMark Quality** | **`12 / 12` (`100%`)** | All 12 agentic coding & safety tasks PASSED and FINISHED |
| **Enntity 2-Hop Needles** | **`24 / 24` (`100.0%`)** | `6/6` at 16K, 32K, 64K, and 128K (`165.92 s`) |
| **Enntity Prompt NLL** | **`0.91741` nats** (`ppl 2.50`) | `52,384` tokens (`0` non-finite, `32.36 s`); Long 32K doc `0.58858` nats (`ppl 1.80`) |
| **RigMark Cold Prefill** | **`3,954.4` (32K) / `3,852.9` (128K) / `3,760.6` (256K)** | `0` cached tokens reported; 8K `3,787.5`, 64K `3,911.4`; warm replay **`1.41M` to `7.38M tok/s`** (`0.01` to `0.04 s`) |
| **RigMark Decode (median)** | **Code `54.89` / Prose `49.90` / Structured `57.12 tok/s`** | `5/5` prose, `5/5` structured, `4/5` code gates |
| **RigMark Concurrency (median)** | **C1 `55.73` (`58.88`/s) / C2 `77.60` / C4 `112.35` / C8 `148.73`** | C8 round 1 `161.2 tok/s`; TTFT `0.26 s` (C1) to `0.76 s` (C8) |
| **SparkGLM Staggered C4** | **`50.62 s` median wall** | `0.08 s` max visible gap, `100%` full streams |

### ReceiptBench `0.4.1` (Local Certified Bundle, `44/45` Validate Pass, `0` Errors)

| Probe / Workload | Verified Result | Details |
|---|---|---|
| **SparkLab C1 Decode** | **`58.05 tok/s` draftable / `52.91 tok/s` adversarial** | `0` errors, `0` truncated streams, `0` malformed SSE, `<= 2.34%` repeat spread, `60-65 C` (no throttling) |
| **SparkLab C4 & C8 Decode** | **`112.12 tok/s` (C4) / `157.04 tok/s` (C8)** | TTFT p50 `243.0 ms` / p95 `633.8 ms`, ITL p99 C1 `53.4 ms`, staggered 4x16K max gap `84.2 ms` |
| **Tool-Eval Hard Mode** | **`98.0` (thinking ON) / `92.0` (thinking OFF)** | `0` ungraded scenarios across all 109 hard-mode scenarios |
| **Fidelity NLL** | **`1.554273` nats** | `252` tokens via `/v1/completions` GPU `af_score` |
| **32K Prefix Replay** | **`3,815.5 tok/s` cold -> `141.0 ms` warm (`52.29x`)** | `99.94%` prefix reuse, `replay_parity_match: true` |
| **C8-vs-C1 Batch Parity** | **`PASSED` (`99.22%` top-1)** | `253 / 255` greedy tokens matched across 8 prompts |
| **1M Native Context Boundary** | **`PASSED` (`1,048,532` tokens)** | Accepted HTTP `200`, over-limit rejected HTTP `400` |
| **Vision Sanity** | **`3 / 3` PASSED** | Streamed Pixtral vision on rank 1 |

*(ReceiptBench validate note: 44 of 45 checks passed; the single skipped check is upstream `receiptbench==0.4.1`'s client-side `tokenizers` recount, which crashes on Mistral Tekken checkpoints when `[hub]` extras are installed.)*

---

## Engineering Scale & Verification Ethos

ArcFlash is not a wrapper script or a handful of environment flags. Pushing a 422B-parameter hybrid Mamba/GDP + Sparse-MQA + 512-expert MoE model to `4,000+ tok/s` cold prefill and `4.19M` KV tokens inside two 128 GB unified-memory boxes required deep custom Blackwell kernel, memory-arena, RDMA, and verification engineering:

- **Code & Kernel Scale:** **`736` commits** including **`72` dedicated CUDA/C++ modules under `src/af/` (`19,455` lines)** of custom `sm_121a` kernels, memory-arena planning, query-parallel attention, split-KV collectives, and runtime supervision.
- **Total Controllability & Numerical Honesty:** Every single change is registered in [`include/af_knobs.def`](include/af_knobs.def) across **`187` `AF_*` knobs** explicitly tagged as `FIX`, `SAME_BITS`, `PREFILL_NUM`, or `DECODE_NUM`.
- **Key Custom Subsystems Built for `v0.9.0`:**
  - **Spill-free Blackwell `sm_121a` Prefill Kernels:** Query-parallel 32-head SMQA (`AF_QP_SMQA=1`, `AF_QP_DSA_BATCH=1`), L2-segmented 32-head flash attention (`AF_QP_SMQA_TURBO=1`, `0 B` spills), spill-free 40-layer GDP WY3 scan (`AF_WY3_PF_TURBO=1`, cutting `44 B` spills to `0 B` and `WARPSYNC` `48 -> 12`), custom 128-row MoE prefill (`AF_MOE_M128=1`, `AF_MOE_PF_TURBO=15`), FP32 MoE wave accumulation (`AF_MOE_WAVE_ACCUM=1`, `100-800x` lower MoE rounding error while replacing the grouped BF16 buffer), and dual-row OPTC projections (`AF_OPTC_TILE=8`).
  - **Sequence-Trunk & Owner-Local RDMA Collectives:** Striped TP=2 sequence-parallel prefill (`AF_TP2_SEQ_TRUNK=1`), plus opt-in owner-local FFN (`AF_OWNER_FFN=1` + `AF_QP_LOCAL_FFN=1`, removing `4.58 GB/rank` of dead A8 all-gather traffic at 128K).
  - **4.19M Split FP8 KV + Compacted Scratch Arena:** Position-bit-8 split KV (`AF_KV_SPLIT=2`), unified phase-aliased scratch arena (`AF_SCRATCH_ARENA=1`) with 4,096-row MoE chunk-wave slimming (`AF_ARENA_QB_SLIM=1`) plus sequence-trunk arena compaction (`AF_ARENA_SEQ_SLIM=1`, exact INT8 `normed_a`, owned-only `wide_streams`, 2-slot `shared_out` ring, split `QB`/`QD` phases) and `AF_MOE_WAVE_ACCUM=1`, cutting the 16K arena down to **`1,659 MiB`** (`-673 MiB/rank` below `QB_SLIM`) and the 26.6K arena to **`2,608 MiB`** (`-1,090 MiB/rank`), alongside streamed Pixtral vision (`AF_VISION_RESIDENCY=stream`), symmetric shadow negotiation (`AF_SHADOW_SYMMETRIC=1`, `AF_SHADOW_RECHECK=1`), and optional `spark-attic` VMM loans (`AF_KV_ATTIC=1`, `+1.67 GiB/rank` net early RAM).
  - **Budgeted 3.5-Bit WHT Decode Shadows & Multi-Client Scheduler:** Decode-only `FQ3P5` dense weight copies (`AF_DECODE_FQ3P5_SHADOW=1`, enabled only in `max`; exact 5-bit weights in `turbo`/`agents`/`quality`/`sprint`), split-K=2 FITQ decode (`AF_FITQ_SK2=1`), `K<=6` copy-aware multi-lane verify (`AF_MULTI_COPY6=1`), and lockstep burst-hold + 4K short-prompt packing (`AF_PF_BURST_HOLD_MS=4000`, `AF_PF_PACK=4096`).
  - **Full OpenAI/vLLM Serving & Exact 1M Native Context:** `/tokenize`, streaming & `list[int]` `/v1/completions`, GPU-accelerated prompt logprobs/NLL (`echo`+`logprobs` and `prompt_logprobs` via `af_score`), OpenAI/vLLM-standard `reasoning_content`, and exact `1,048,575 + 1 = 1,048,576` native 1M context support.
- **Verification Rigor:** **`123` automated test suites** (C++ host/ASan/UBSan tests, Python launcher/HTTP/matrix tests, and custom real-PTX `gpuemu` harnesses that test randomized CTA/stream scheduling, race detection, and exact bit parity) plus **`40` hardware benchmark matrices**.
- **Latest Upstream Hardening & Model Flexibility:** Synced through Dec 29, 2026 upstream fixes (MTP draft-finalize WAR race barriers, malformed forced tool-call HTTP 200 fallback, quiet peer-reset close, `/health` vision reporting, zero-copy `--weight-overlay` safetensors loader) plus one-command **`--derisk`** download/PCA-build/boot support.

---

## Built-In Profiles (`arcflash/switch.sh <profile>`)

ArcFlash ships **5 profiles** in [`arcflash/presets/`](arcflash/presets/). Full knob details live in [`arcflash/guide/PRESETS.md`](arcflash/guide/PRESETS.md).

| Profile | Shared FP8 KV Pool | Slots | Vision | Numerics | Best For |
|---|---:|---:|---|---|---|
| **`max`** *(flagship)* | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | Prefill FQ5, decode `FQ3P5` shadow | **Maximum speed & concurrency** (`3,986` 32K, `3,843` 128K, `97.9` C4 whole, `136.3` C8 whole, `AF_RESERVE_GIB=5`, `checks` PASSED). |
| **`turbo`** *(default)* | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | **Exact FQ5** | Conservative 4M-pool daily driver with the safe streamed-vision + arena layout and none of `max`'s aggressive speed/FQ3P5 switches. |
| **`agents`** | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | **Exact FQ5** | Multi-agent coding fleets sharing long prefixes (`24` RAM prefix checkpoints vs `16`). |
| **`quality`** | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | **Strict exact FQ5** | Enforces `@forbid PREFILL_NUM DECODE_NUM` and refuses to start if any token-changing knob beyond split KV is set. |
| **`sprint`** | `1,638,400` (replicated) | `8` | Resident | **Bit-exact baseline** | No cross-rank KV exchange; matches upstream arithmetic bit-for-bit (`AF_STRICT_SUMS=1` reference). |

### Composable Modifiers (work with any profile)
- **`--derisk` (`AF_DERISK=1`):** Downloads and boots [`Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw`](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw) (and `--derisk --download` automatically builds its missing `nc_pca256.bin` sidecar with `tools/af_pca.py` and syncs to the worker Spark).
- **`--weight-overlay <path>` (`AF_WEIGHT_OVERLAY`):** Mounts a zero-copy `.safetensors` weight overlay (file or directory) read-only on both ranks.
- **`AF_KV_ATTIC=1` (opt-in in `local.sh` on `spark-attic` hosts):** Adds `+1.67 GiB/rank` net early RAM. With `AF_ARENA_SEQ_SLIM=1` + `AF_MOE_WAVE_ACCUM=1` now on by default in `max`, adding `AF_KV_ATTIC=1 AF_OWNER_FFN=1 AF_QP_LOCAL_FFN=1 AF_PREFIX_ENTRIES=8 AF_RESERVE_GIB=4.5` (or `4`) fits **`4,013+ tok/s` 32K cold prefill** AND **`152-160/160` Tier A `FQ3P5` decode shadow matrices** (`58.1` C1 draftable / `52.9` adversarial / `112.4` C4 / `157-171` C8) AND the **full `4.19M` KV pool** simultaneously. (For peak `4,096.6 / 4,002.5` prefill, add `AF_CHUNK=26624 AF_ALLOW_BIG_CHUNK=1`.)

---

## Quick Start (2x DGX Spark)

Requires two NVIDIA DGX Sparks (GB10) linked over dual-port ConnectX-7 200 GbE RoCE v2, Docker with NVIDIA runtime on both, passwordless SSH from rank 0 to rank 1, and ~170 GiB for the FITQ2 3.5 bpw weights. Full guide: [`arcflash/guide/INSTALL.md`](arcflash/guide/INSTALL.md).

```bash
# On the head Spark (rank 0)
git clone https://github.com/wojo/ArcFlash-Mistral5-4M-2x-Spark.git
cd ArcFlash-Mistral5-4M-2x-Spark

cp arcflash/local.sh.example arcflash/local.sh   # set AF_WORKER and AF_MODEL_DIR
arcflash/download.sh                             # or: arcflash/download.sh --derisk --sync-worker
arcflash/build.sh                                # builds sm_121a engine + runtime image
arcflash/ship.sh                                 # syncs engine + image to rank 1
./start-arcflash.sh --check                      # read-only preflight on both ranks
./start-arcflash.sh max                          # starts TP=2 API on port 8888
```

Boot the Derisked checkpoint (downloading & building `nc_pca256.bin` automatically if needed):

```bash
./start-arcflash.sh --derisk --download max
```

Day-to-day operations:

```bash
arcflash/status.sh                               # ranks, free RAM, engine digest, HTTP health
arcflash/fleet-doctor.py                         # hardware, RoCE, and pair parity check
arcflash/switch.sh max                           # switch profile cleanly (lists the 5 profiles with no args)
arcflash/swap.sh status                          # share port 8888 with DeepSeek-V4.1 ArcFlash
./stop-arcflash.sh                               # cleanly stop both ranks
```

---

## Verification & Stability Details

### Quality Verification (`checks-20261229-222628`, engine `dafb8c31d291`)
![Quality Verification NLL and Agreement](images/quality_verification.png)

- **`checks --arms max`: `PASSED`** (`47/47` Option-C + `16` `FQ3P5` matrices, `0` OOMs, `0` retries).
- **Crosstalk:** **`236 / 236` (100%)** across all 8 suites (`41/41` alone, `8/8` alone+image, `24/24` C8, `72/72` C24, `24/24` C8+prefix, `16/16` C8+quit, **`24/24` C8+image**, `27/27` C8+queued).
- **Needles & Paused Prefill:** **`8/8`** needles (`32K`/`128K`); `paused/32768` `-0.000735` nats/tok and `paused/131072` `-0.000202` nats/tok (both returned the exact undisturbed reply while serving short requests during pauses).
- **Likelihood & Agreement:** `score/65536` `+0.000255` nats/tok (control `0.6072`, control noise `0.000226`), `score/16384@3` `-0.001629` nats/tok (lower loss than `sprint`), `agree/1` `97.66%` / `agree/8` `96.73%`.
- **Sampled Token Sanity:** `0/1,024` (C1), `0/4,096` (C4), `1/6,144` (C8), all within 3 sigma.
- **600K Long-Context Pool Proof (`fill-a`):** `long/600000` passed `4/4` codes (`600,125` prompt tokens, `2,408,448` active KV tokens across 8 clients, `3.59 / 4.64 GiB` lowest free RAM).
- **Honest `DECODE_NUM` note:** `AF_DECODE_FQ3P5_SHADOW=1` and `AF_QP_SMQA=1` are non-bit-exact (`exact: 1/2` vs `sprint` in `checks`; in attic `fq3p5-clean`, `exact/2049` differed at output token 22 and `score/16384@3` differed at `139/16,383` positions where both controls agreed). Use `quality` or `turbo` if you want exact FQ5 weights everywhere.

### Memory Capacity & Unified RAM Headroom
![Shared FP8 KV Pool and Free RAM Headroom](images/kv_memory_headroom.png)

---

## Comparisons & 2x DGX Spark Ecosystem Benchmarks

This section is the single place where ArcFlash `v0.9.0` is compared directly against upstream `MiaAI-Lab/NemoChonk-Engine` and published 2x DGX Spark community stacks.

- **Solid bars** below are **paired, same-hardware ABBA measurements** run on our exact 2x DGX Sparks (`h2h-20261229-231549` vs freshly compiled stock **`MiaAI-Lab/NemoChonk-Engine@0febf4b`** from Dec 29, 2026, including Mia's PR `#72` M=128 MoE prefill, `#60`, `#63`, `#52`, and `#77`, plus `h2h8-20261229-211650` at 8 slots).
- **Hatched bars** are **self-reported published 2x DGX Spark numbers** from sibling projects (different prompts, frameworks, and quant formats; explicitly noted so readers never confuse cross-harness numbers with paired runs).

![2x DGX Spark Ecosystem Comparison](images/competition_comparison.png)

### Paired Same-Hardware Summary (`Mia 0febf4b` vs `ArcFlash v0.9.0`)

| Metric | Stock Mia (Dec 29, 1.64M KV) | **ArcFlash Default `max`** *(4.19M KV)* | **ArcFlash `+ spark-attic`** *(extended RAM)* | Default vs Stock Mia |
|---|---:|---:|---:|---:|
| **32K cold prefill** | `3,263.0 tok/s` | **`3,985.6 tok/s`** | **`4,096.6 tok/s`** | **`+22.1% WIN`** (`0.0%` spread) |
| **128K cold prefill** | `3,137.6 tok/s` | **`3,842.6 tok/s`** | **`4,002.5 tok/s`** | **`+22.5% WIN`** (`0.0%` spread) |
| **1-client decode (`tok_s` / `whole`)** | `44.6` / `42.7` | `46.6` / `44.5` *(noisy)* | **`52.2` / `49.6`** *(peak `58.0`)* | `+5.1%` *(attic `+17.0%`)* |
| **4-client active `tok_s`** | `102.2 tok/s` | **`108.3 tok/s`** *(peak `112.5`)* | **`110.8 tok/s`** *(peak `121.7`)* | **`+5.9% WIN`** |
| **4-client end-to-end `tok_s`** | `76.7 tok/s` | **`97.9 tok/s`** *(peak `101.3`)* | **`98.7 tok/s`** | **`+27.4% WIN`** |
| **4-client last-client TTFT** | `9.09 s` *(4.71 s spread)* | **`1.53 s`** *(**`7.3 ms` lockstep!**)* | `~1.5 s` | **`5.9x` faster** |
| **8-client end-to-end `tok_s`** *(8 slots)* | `94.6 tok/s` *(0 overlaps)* | **`136.3 tok/s`** *(active `159.5`)* | **`138.5 tok/s`** *(active `170.6`)* | **`+44.0% WIN`** |
| **8-client last-client TTFT** | `23.94 s` | **`2.77 s`** | `~2.8 s` | **`8.7x` faster** |
| **8-client + system end-to-end `tok_s`** | `56.7 tok/s` *(0 overlaps)* | **`107.4 tok/s`** *(active `157.0`)* | n/a | **`+89.4% WIN`** |
| **Shared FP8 KV Pool** | `1.64M` tok (`4` slots) | **`4.19M` tok (`8` slots)** | **`4.19M` tok (`8` slots)** | **`2.56x` capacity** |
| **Lowest Free RAM (R0 / R1)** | `7.81 / 5.42 GiB` | **`3.93 / 4.71 GiB`** | `3.93 / 4.32` to `4.01 / 4.76 GiB` | `>= 3.93 GiB` free |

### Cold Prefill, Multi-Client Delivery, Smoothness & Roofline

![Cold Prefill Throughput and Prompt Time Saved](images/cold_prefill.png)

![Multi-Client Group Delivery and Last-Client TTFT](images/group_delivery_ttft.png)

![Smoothness, Lockstep Startup and Stability](images/smoothness_stability.png)

![Measured vs Opt-In Attic and Physical GB10 Roofline](images/decode_headroom.png)

---

## Standing on Giant Shoulders (Upstream & Credits)

ArcFlash is built directly on **[`MiaAI-Lab/NemoChonk-Engine`](https://github.com/MiaAI-Lab/NemoChonk-Engine)** (Apache-2.0) by **MiaAI-Lab**, which authored the bare-metal C++17 / C11 / CUDA 13 engine, FITQ2 3.5 bpw kernels, RoCE v2 collectives, Pixtral vision stack, and HTTP/Tekken server (`docs/UPSTREAM_README.md` preserves Mia's original README verbatim). Full attribution and license notices live in [`CREDITS.md`](CREDITS.md) and [`NOTICE`](NOTICE), including:

- **[`Mistral AI`](https://mistral.ai/):** `NemoChonk-Flash-422B-A24B` & `mistral_common`.
- **[`Morrowmake/fitq`](https://github.com/Morrowmake/fitq):** FITQ 3.5-bit trellis quantization format.
- **[`PlusTen-AI/Mistral-5-Flash-TP2`](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2):** Position-bit-8 split KV concept (`AF_KV_SPLIT=2`) and rank digest/stall checks.
- **[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold):** Roofline draft-depth allocation concepts.
- **Community PRs & sibling Spark work:** `DevRico003` (`#39`), `MiaDash Agent` (`#42`), `ai-ag2026` (`#48`), `Alexbob0` (`#51`), `patrykorwat` (`#52`), `rami-dabain` (`#53`), `csillag` (`#55`–`#57`), `rolliejg` (`#60`, `#62`), `KaguyaGames` (`#61`), `hackenschere` (`#63`, `#64`, `#67`, `#68`), `Nipale-ai` (`#71`), `ericlewis/spark-nemochonk`, `palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks`, `Picom-code/pico-dgx-ds4` (`@njs-io`), and [`wojo/ArcFlash-DSV41-1214-4M-2x-Spark`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark).

---

## Documentation Index

| Document | Scope |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Step-by-step AI agent setup, preflight, profile choice, and verification runbook |
| [`arcflash/guide/RESULTS.md`](arcflash/guide/RESULTS.md) | Complete benchmark tables, methodology, and open caveats |
| [`arcflash/guide/PRESETS.md`](arcflash/guide/PRESETS.md) | Every profile, knob override, and single-knob A/B recipe |
| [`arcflash/guide/INSTALL.md`](arcflash/guide/INSTALL.md) | Cabling, weights (`--derisk`, `--weight-overlay`), builds, systemd, model swapping |
| [`arcflash/guide/FIRST_DAY.md`](arcflash/guide/FIRST_DAY.md) | Hardware qualification sequence for a new engine build |
| [`arcflash/guide/CLUSTER_DAY.md`](arcflash/guide/CLUSTER_DAY.md) | Benchmarking on a shared Spark cluster, gates, and safe handback |
| [`arcflash/guide/TROUBLESHOOTING.md`](arcflash/guide/TROUBLESHOOTING.md) | Exit codes, common failures, and hang capture |
| [`TODO.md`](TODO.md) | Active roadmap, experimental knobs, and pruned dead ends |
| [`CHANGELOG.md`](CHANGELOG.md) | Release history (ArcFlash + preserved upstream MiaAI-Lab changelog) |
| [`CREDITS.md`](CREDITS.md), [`NOTICE`](NOTICE) | Upstream attribution and Apache-2.0 legal notices |
| [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) | MiaAI-Lab's original `NemoChonk-Engine` documentation (preserved verbatim) |

---

## License

Apache License 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Model weights are not part of this repository and are governed by the Mistral 5 Ecosystem Open-Weight License.
