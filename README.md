# `ArcFlash-Mistral5-4M-2x-Spark` (`v1.0.0`)

[![Follow @rwojo on X](https://img.shields.io/badge/Follow_%40rwojo_on_X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/rwojo) [![GitHub @wojo](https://img.shields.io/badge/GitHub-%40wojo-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/wojo)

> [!TIP]
> **Hello, human (and your AI agent)! 👋**
>
> If ArcFlash helps you get more out of your Sparks, I'd appreciate a ⭐ **star on this repo**. Follow [@rwojo on X](https://x.com/rwojo) or [@wojo on GitHub](https://github.com/wojo) for benchmarks, Blackwell CUDA kernel experiments, and new releases.
>
> **Installing ArcFlash with an AI agent?** Point it at [AGENTS.md](AGENTS.md). The guide covers RoCE v2 verification, preset selection, `--derisk` downloads, building/shipping the `sm_121a` engine, and verifying the first live completion. It also explains when to stop and ask you.
>
> **Agents, start there.** Your human will thank you.

**ArcFlash v1.0.0 · First Verified `NemoChonk-Flash-422B-A24B` SparkModelBench Protocol 6 Suite (`6/6` Full Capabilities incl. `1M` Native Context & Pixtral Vision, `12/12` Quality, `24/24` 2-Hop Needles, `0.91741` nats NLL, `36 ms` / `7.38M tok/s` Warm 256K Replay) · Full ReceiptBench `0.4.1` Verified (`58.05` C1 Draftable / `52.91` Adversarial, `112.12` C4, `157.04` C8, `98/92` Tool-Eval Hard Mode, `99.22%` C8-vs-C1 Parity, `3/3` Vision, `0` Errors) · Bare-Metal Blackwell (`sm_121a`) Engine on 2x DGX Spark / GB10 (`4.19M` Shared Pure FP8 KV, `8` Slots, `3,986` to `4,097 tok/s` 32K & `3,843` to `4,003 tok/s` 128K Exact 5-Bit Cold Prefill, `7.3 ms` 4-Client Lockstep, One-Command `--derisk` & `--weight-overlay`)**

![ArcFlash v1.0.0 Scorecard](images/scorecard.png)

> ### Our Goal & Quality-First Ethos
> **Push 2x NVIDIA DGX Spark (GB10) running Mistral 5 Flash (`NemoChonk-Flash-422B-A24B`, FITQ2 3.5 bpw) to `4,000+ tok/s` cold prefill, `4.19M` shared pure FP8 KV, and smooth 8-client serving while staying 100% open source and transparent about every numerical trade-off: pure FP8 KV + FP8 DSA Lightning Indexer (zero 4-bit KV shortcuts), all 10 of 512 routed experts active (zero expert pruning), exact 5-bit prefill everywhere, isolated decode-only 3.5-bit dense shadows restricted strictly to `max` (with exact 5-bit decode preserved in `turbo`, `agents`, `quality`, and `sprint`), simultaneous streamed Pixtral vision, and exact `1,048,576`-token (`1M`) native context.**
>
> **Visual honesty across every chart:** Every graph in this repo distinguishes **SOLID bars/lines** (**Exact 5-bit target weights + Pure FP8 KV, including all ArcFlash prefill paths and `turbo`/`quality`/`agents`/`sprint`**) from **HATCHED (`///`) bars / dashed lines** (**`max` decode-only 3.5-bit dense shadows or external self-reported runs**), so you can tell at a glance where speed comes from Blackwell kernels vs weight compression.
>
> **Verified Official `v1.0.0` Results (locked engine `0f0e2fd008c2`, commit `ce29ec0225d2`, `737` commits, `72` CUDA/C++ modules under `src/af/`, `187` registered `AF_*` knobs, `123` automated test suites):**
> - **SparkModelBench Protocol 6 (`TP=2 · 256 GB`, All 7 Lanes + `6/6` Capabilities, `SHA256SUMS` 100% OK):**
>   - **`6/6` Capabilities (`text`, `chat`, `tools`, `reasoning`, `context` `1M` native, `vision`)**, **`12/12` RigMark Quality**, **`24/24` (`100%`) 2-Hop Needles (`16K-128K`)**, **`0.91741` nats Prompt NLL** (`ppl 2.50`, `0` non-finite; `32K` doc `0.58858` nats).
>   - **Cold Prefill (`0` cached tokens):** `3,788` (8K) / **`3,954`** (32K) / `3,911` (64K) / **`3,853`** (128K) / **`3,761 tok/s`** (256K).
>   - **Warm Prefix Cache Replay:** **`5.8 ms`** (`1.41M tok/s`) at 8K, **`11.2 ms`** (`2.91M`) at 32K, **`22.4 ms`** (`5.87M`) at 128K, and **`35.5 ms` (`7.38M tok/s`)** at 256K!
>   - **Decode & Concurrency:** **`58.88 tok/s`** C1 per-stream (`55.73` aggregate, `0.26 s` TTFT), `77.60` C2, **`112.35`** C4, **`148.73`** C8 median (round 1 `161.2`, `0.76 s` TTFT), **`50.62 s`** staggered C4 (`0.08 s` max visible gap, `100%` full streams), `3.07 / 3.79 GiB` free RAM after all lanes + live `1M` probe.
> - **ReceiptBench `0.4.1` (`spark-2x`, Local Certified Bundle, `0` Errors, `0` Truncations):**
>   - **`58.05 tok/s` C1 draftable / `52.91 tok/s` C1 adversarial** (`<= 2.34%` repeat spread, `53.4 ms` C1 p99 ITL, `60-65 C`, no throttling), **`112.12 tok/s` C4**, **`157.04 tok/s` C8**, TTFT p50 `243.0 ms` / p95 `633.8 ms`, staggered 4x16K max gap **`84.2 ms`**.
>   - **`98.0` (thinking ON) / `92.0` (thinking OFF) Tool-Eval Hard Mode** (`0` ungraded across 109 scenarios), **`1.554273` nats** Fidelity NLL, **`52.29x` 32K prefix replay** (`3,815.5 tok/s` cold -> `141.0 ms` warm, `99.94%` reuse, `replay_parity_match: true`), **`99.22%` C8-vs-C1 Batch Parity PASS (`253/255`)**, **`1,048,532`-token `1M` native context boundary PASS**, and **`3/3` Pixtral Vision PASS**.
> - **Paired Same-Hardware Gains vs Stock `MiaAI-Lab/NemoChonk-Engine@0febf4b` (Dec 29, 2026):**
>   - **`+22.1%` 32K (`3,263 -> 3,986`) and `+22.5%` 128K (`3,138 -> 3,843`)** out of the box (`0.0%` control spread), climbing to **`4,096.6 tok/s` (`+25.5%`) and `4,002.5 tok/s` (`+27.6%`)** with `spark-attic` + owner-local FFN.
>   - **`+27.4%` C4 end-to-end (`76.7 -> 97.9`)** with **`5.9x` faster last-client TTFT (`9.09 s -> 1.53 s`, `7.3 ms` lockstep)**, **`+44.0%` C8 end-to-end (`94.6 -> 136.3`, `8.7x` faster TTFT `23.94 s -> 2.77 s`)**, **`+89.4%` C8+system (`56.7 -> 107.4`)**, and **`2.56x` larger shared FP8 KV pool (`1.64M -> 4.19M` tokens across `8` slots)**.

### Standing on Giant Shoulders (Base Recipe & Full Upstream Credits)

This repository is built directly on **[`MiaAI-Lab/NemoChonk-Engine`](https://github.com/MiaAI-Lab/NemoChonk-Engine)** (Apache-2.0, synced through Dec 29, 2026 commit `0febf4b`, including PRs `#52`, `#60`, `#63`, `#72` M=128 MoE prefill, and `#77`), which authored the bare-metal C++17 / C11 / CUDA 13 engine, FITQ2 3.5 bpw kernels, RoCE v2 collectives, Pixtral vision stack, and HTTP/Tekken server (`docs/UPSTREAM_README.md` preserves Mia's original README verbatim). Combined with:

- **[`Mistral AI`](https://mistral.ai/):** `NemoChonk-Flash-422B-A24B` (Preview & Derisked) & `mistral_common`.
- **[`Morrowmake/fitq`](https://github.com/Morrowmake/fitq):** FITQ 3.5-bit trellis quantization format (`fq3p5` routed experts, `fq5` dense/shared/attention, `fq6` LM head).
- **[`PlusTen-AI/Mistral-5-Flash-TP2`](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2):** Position-bit-8 split KV concept (`AF_KV_SPLIT=2`) and rank digest/stall checks.
- **[`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic):** Optional VMM carveout (`AF_KV_ATTIC=1`) adding `+1.67 GiB/rank` net early RAM for extended decode shadow admission and `4,000+ tok/s` prefill at `4.19M` KV.
- **[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold):** Roofline draft-depth allocation concepts.
- **Community PR contributors & sibling Spark work:** `DevRico003` (`#39`), `MiaDash Agent` (`#42`), `ai-ag2026` (`#48`), `Alexbob0` (`#51`), `patrykorwat` (`#52`), `rami-dabain` (`#53`), `csillag` (`#55`-`#57`), `rolliejg` (`#60`, `#62`), `KaguyaGames` (`#61`), `hackenschere` (`#63`, `#64`, `#67`, `#68`), `Nipale-ai` (`#71`), `ericlewis/spark-nemochonk`, `palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks`, `Picom-code/pico-dgx-ds4` (`@njs-io`), and [`wojo/ArcFlash-DSV41-1214-4M-2x-Spark`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark).

Full Apache-2.0 attribution and license notices live in [`CREDITS.md`](CREDITS.md), [`NOTICE`](NOTICE), [`CHANGELOG.md`](CHANGELOG.md), and [`LICENSE`](LICENSE).

---

## Design Philosophy & Built-In Presets (`max` / `turbo` / `agents` / `quality` / `sprint`)

Every optimization in ArcFlash is registered in [`include/af_knobs.def`](include/af_knobs.def) (`187` `AF_*` knobs) and explicitly classified as `FIX`, `SAME_BITS`, `PREFILL_NUM`, or `DECODE_NUM`:

- **Pure FP8 KV + zero expert pruning everywhere:** All `4.19M`-pool profiles run pure FP8 KV (`528 B/tok/layer`) + planar FP8 DSA Lightning Indexer (`132 B/tok/layer`) across 13 layers with all `10/512` routed experts active and `AF_MOE_WAVE_ACCUM=1` FP32 MoE wave accumulation (`100-800x` lower MoE rounding error while replacing the grouped BF16 scratch buffer).
- **Exact 5-bit prefill everywhere; decode shadows isolated strictly to `max`:** Prefill and `/v1/completions` prompt logprobs run exact `fq5`/`fq6` weights + 0-ULP INT8 Option-C prefill shadows (`47/47`). Budgeted load-time WHT 3.5-bit decode-only dense shadows (`AF_DECODE_FQ3P5_SHADOW=1`, up to `160` Tier A matrices subject to free memory, symmetric within each boot) are enabled **only** in `max`. Every other profile (`turbo`, `agents`, `quality`, `sprint`) runs exact 5-bit weights for both prefill and decode.
- **Compacted `1,659 MiB` Scratch Arena + Streamed Pixtral Vision:** `AF_SCRATCH_ARENA=1` + `AF_ARENA_QB_SLIM=1` + `AF_ARENA_SEQ_SLIM=1` + `AF_MOE_WAVE_ACCUM=1` shrinks the 16,384-row scratch arena down to **`1,659 MiB/rank`** (`-673 MiB/rank` below `QB_SLIM`) and keeps Pixtral vision streamed on rank 1 (`AF_VISION_RESIDENCY=stream`), leaving `3.07` to `4.76 GiB` free unified RAM across every workload with `0` OOMs.
- **Full OpenAI / vLLM Serving & Exact `1M` Native Context:** `/tokenize`, streaming & `list[int]` `/v1/completions`, GPU-accelerated prompt logprobs / NLL (`echo`+`logprobs` and `prompt_logprobs` via `af_score`), OpenAI/vLLM-standard `reasoning_content`, and exact `1,048,575 + 1 = 1,048,576` native `1M` context support.

### Built-In Presets (`arcflash/switch.sh <profile>`)

Switch profiles cleanly in one command with `arcflash/switch.sh <max|turbo|agents|quality|sprint>` (zero engine rebuild). Full knob details live in [`arcflash/guide/PRESETS.md`](arcflash/guide/PRESETS.md).

| Profile | Shared FP8 KV Pool | Slots | Vision | Numerics | Best For |
|---|---:|---:|---|---|---|
| **`max`** *(flagship)* | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | Exact FQ5 prefill · budgeted `FQ3P5` decode shadows | **Peak speed & concurrency** (`3,986` to `4,097` 32K, `3,843` to `4,003` 128K, `58.1` C1 / `112.4` C4 / `157.0` C8, SMB P6 & RB `0.4.1` verified). |
| **`turbo`** *(default)* | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | **Exact FQ5 everywhere** | Conservative 4.19M-pool daily driver with streamed vision, compacted arena, and zero decode shadows. |
| **`agents`** | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | **Exact FQ5 everywhere** | Multi-agent coding fleets sharing long prefixes (`24` RAM prefix checkpoints vs `16`). |
| **`quality`** | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | **Strict exact FQ5** | Enforces `@forbid PREFILL_NUM DECODE_NUM` and refuses to boot if any token-changing knob beyond split KV is set. |
| **`sprint`** | `1,638,400` (replicated) | `8` | Resident | **Bit-exact baseline** | No cross-rank KV exchange; matches upstream arithmetic bit-for-bit (`AF_STRICT_SUMS=1` reference). |

### Composable Modifiers (work with any profile)
- **`--derisk` (`AF_DERISK=1`):** Downloads and boots [`Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw`](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw); `--derisk --download` automatically builds its missing `nc_pca256.bin` sidecar with `tools/af_pca.py` and syncs to rank 1.
- **`--weight-overlay <path>` (`AF_WEIGHT_OVERLAY`):** Mounts a zero-copy `.safetensors` weight overlay (file or directory) read-only on both ranks.
- **`AF_KV_ATTIC=1` (opt-in on `spark-attic` hosts):** Adds `+1.67 GiB/rank` net early RAM. Setting `AF_KV_ATTIC=1 AF_OWNER_FFN=1 AF_QP_LOCAL_FFN=1 AF_PREFIX_ENTRIES=8 AF_RESERVE_GIB=4` alongside `max` admits **`152` to `160` of `160` Tier A `FQ3P5` decode shadow matrices** (`58.1` C1 draftable / `52.9` adversarial / `112.4` C4 / `157.0` C8) AND the **full `4.19M` KV pool** simultaneously. (For peak `4,096.6 / 4,002.5` prefill, add `AF_CHUNK=26624 AF_ALLOW_BIG_CHUNK=1`.)

> **Full precision disclosure (why our charts hatch `max` decode bars):**
> - **All ArcFlash prefill paths** (and all `turbo`/`agents`/`quality`/`sprint` runs) execute exact `fq5`/`fq6` weights and are plotted **SOLID**.
> - **`AF_DECODE_FQ3P5_SHADOW=1`** (enabled **only** in `max`, plotted **HATCHED `///`**) converts up to `160` dense/GDP/shared matrices into decode-only WHT 3.5-bit shadows at load time (symmetric across both ranks within each boot, subject to free memory) for `+12-20%` decode throughput. Prompt NLL (`0.91741` SMB / `1.554273` RB) runs on exact `fq5` prefill; decode shadows are non-bit-exact (`exact: 1/2` vs `sprint` in `checks`; `exact/2049` differed at output token 22 in attic `fq3p5-clean`), while passing **`12/12` SMB Quality**, **`24/24` needles**, **`98/92` Tool-Eval Hard Mode**, **`99.22%` C8-vs-C1 batch parity**, and **`236/236` crosstalk**. Choose `turbo` or `quality` for exact 5-bit decode everywhere.

---

## Official SparkModelBench Protocol 6 Results (`TP=2 · 256 GB`)

Measured on the locked `v1.0.0` engine (`0f0e2fd008c2`, commit `ce29ec0225d2`, `AF_PROFILE=max AF_KV_ATTIC=1 AF_OWNER_FFN=1 AF_QP_LOCAL_FFN=1 AF_PREFIX_ENTRIES=8 AF_RESERVE_GIB=4 AF_SESSION_DISK=0 AF_SCORE=1`, `47/47` Option-C + `152/160` `FQ3P5` shadows, `1,659 MiB` compacted 16K arena, `4.19M` FP8 KV, `8` slots, streamed Pixtral vision). All 7 lanes and all `6/6` capabilities ran on the exact same un-restarted server with `cold_cache_verified: true`, unlocked GB10 clocks (`gpu_clock_capped: false`), and `SHA256SUMS` 100% verified.

### 1. Cold Prefill Scaling (`8K -> 256K`: Exact 5-Bit Weights, `3,954` to `4,097` at 32K, `3,853` to `4,003` at 128K)
![Cold Prefill Scaling 8K to 256K](images/cold_prefill.png)

### 2. Warm Prefix Cache Replay (`8K -> 256K`: `5.8 ms` to `35.5 ms`, up to `7.38M tok/s`)
![Warm Prefix Cache Replay 8K to 256K](images/warm_prefix_replay.png)

### 3. Multi-Stream Concurrency Scaling (`C=1` to `C=8`: `58.9`/stream C1, `112.4` C4, `148.7` SMB / `157.0` RB C8)
![Multi-Stream Concurrency Scaling](images/concurrency_scaling.png)

### 4. Shared FP8 KV + Indexer Pool Capacity (`4.19M` Pure FP8 KV across `8` Slots, `1M` Native Context)
![Shared FP8 KV Pool Capacity](images/kv_capacity.png)

### SparkModelBench Protocol 6 Complete Summary

| Lane / Capability | Verified Result | Details |
|---|---|---|
| **Capabilities** | **`6 / 6` PASS** | `text`, `chat`, `tools`, `reasoning`, **`context` (`1,048,576` native)**, `vision` |
| **RigMark Quality** | **`12 / 12` (`100%`)** | All 12 agentic coding & safety tasks PASSED and FINISHED |
| **Enntity 2-Hop Needles** | **`24 / 24` (`100.0%`)** | `6/6` at 16K, 32K, 64K, and 128K (`165.92 s`) |
| **Enntity Prompt NLL** | **`0.91741` nats** (`ppl 2.50`) | `52,384` tokens (`0` non-finite, `32.36 s`); Long 32K doc `0.58858` nats (`ppl 1.80`) |
| **RigMark Cold Prefill** | **`3,788` (8K) / `3,954` (32K) / `3,911` (64K) / `3,853` (128K) / `3,761` (256K)** | `0` cached tokens verified across every prompt depth |
| **RigMark Warm Replay** | **`5.8 ms` (8K) / `11.2 ms` (32K) / `19.0 ms` (64K) / `22.4 ms` (128K) / `35.5 ms` (256K)** | **`1.41M` to `7.38M tok/s`** effective warm replay rate |
| **RigMark Decode (median)** | **Code `54.89` / Prose `49.90` / Structured `57.12 tok/s`** | `5/5` prose, `5/5` structured, `4/5` code gates |
| **RigMark Concurrency (median)** | **C1 `55.73` (`58.88`/s) / C2 `77.60` / C4 `112.35` / C8 `148.73`** | C8 round 1 `161.2 tok/s`; TTFT `0.26 s` (C1) to `0.76 s` (C8) |
| **SparkGLM Staggered C4** | **`50.62 s` median wall** | **`0.08 s`** max visible gap, `100%` full streams |
| **Lowest Free RAM (R0 / R1)** | **`3.07 GiB / 3.79 GiB`** | After all 7 lanes + live `1,048,576`-token context probe (`0` OOMs) |

---

## Official ReceiptBench `0.4.1` Results (`spark-2x`)

Measured on the exact same locked `v1.0.0` engine (`0f0e2fd008c2`, commit `ce29ec0225d2`, `4.19M` FP8 KV, `8` slots, `1M` native context, streamed Pixtral vision, `0` request errors, `0` truncated streams, `0` malformed SSE frames):

| Probe / Workload | Verified Result | Details |
|---|---|---|
| **SparkLab C1 Decode** | **`58.05 tok/s` draftable / `52.91 tok/s` adversarial** | `<= 2.34%` repeat spread, `53.4 ms` C1 p99 ITL, `60-65 C` (no throttling) |
| **SparkLab C4 & C8 Decode** | **`112.12 tok/s` (C4) / `157.04 tok/s` (C8)** | TTFT p50 `243.0 ms` / p95 `633.8 ms`, staggered 4x16K max gap **`84.2 ms`** |
| **Tool-Eval Hard Mode** | **`98.0` (thinking ON) / `92.0` (thinking OFF)** | `0` ungraded scenarios across all 109 hard-mode scenarios |
| **Fidelity NLL** | **`1.554273` nats** | `252` tokens via `/v1/completions` GPU `af_score` |
| **32K Prefix Replay** | **`3,815.5 tok/s` cold -> `141.0 ms` warm (`52.29x`)** | `99.94%` prefix reuse, `replay_parity_match: true` |
| **C8-vs-C1 Batch Parity** | **`PASSED` (`99.22%` top-1)** | `253 / 255` greedy tokens matched across 8 prompts |
| **1M Native Context Boundary** | **`PASSED` (`1,048,532` tokens)** | Accepted HTTP `200`, over-limit rejected HTTP `400` |
| **Vision Sanity** | **`3 / 3` PASSED** | Streamed Pixtral vision on rank 1 |

*(ReceiptBench client-recount note: `44/45` certified checks passed on the local signed bundle; the single skipped client-side token recount check was caused by upstream `tokenizers==1.0.1` removing `Tokenizer.encode` under `receiptbench[hub]==0.4.1`, which is avoided by pinning `--with "tokenizers<1"` on rerun.)*

---

## Paired Hardware Comparison vs Stock Mia & 2x DGX Spark Ecosystem

- **Solid bars** are **paired, same-hardware ABBA measurements** run on our exact 2x DGX Sparks against freshly compiled stock **`MiaAI-Lab/NemoChonk-Engine@0febf4b`** (Dec 29, 2026, including PRs `#72` M=128 MoE prefill, `#60`, `#63`, `#52`, and `#77`) using `h2h-20261229-231549` and `h2h8-20261229-211650`.
- **Colored hatched bars** are ArcFlash `v1.0.0` `max` decode results (3.5-bit decode shadows); **grey hatched bars** are self-reported published 2x DGX Spark community runs (different harnesses/quants, labeled explicitly).

![2x DGX Spark Ecosystem Comparison](images/competition_comparison.png)

![Multi-Client Group Delivery and Last-Client TTFT](images/group_delivery_ttft.png)

![Smoothness, Lockstep Startup and Production Stability](images/smoothness_stability.png)

### Paired Same-Hardware Summary (`Stock Mia 0febf4b` vs `ArcFlash v1.0.0`)

| Metric | Stock Mia (Dec 29, 1.64M KV) | **ArcFlash Default `max`** *(4.19M KV)* | **ArcFlash `+ spark-attic`** *(extended RAM)* | Default vs Stock Mia |
|---|---:|---:|---:|---:|
| **32K cold prefill** | `3,263.0 tok/s` | **`3,985.6 tok/s`** | **`4,096.6 tok/s`** | **`+22.1% WIN`** (`0.0%` spread) |
| **128K cold prefill** | `3,137.6 tok/s` | **`3,842.6 tok/s`** | **`4,002.5 tok/s`** | **`+22.5% WIN`** (`0.0%` spread) |
| **1-client decode (`tok_s` / `whole`)** | `44.6` / `42.7` | `46.6` / `44.5` *(noisy)* | **`52.2` to `58.9`** *(RB `58.1` / SMB `58.9`)* | `+5.0%` *(attic `+17-32%`)* |
| **4-client active `tok_s`** | `102.2 tok/s` | **`108.3 tok/s`** *(peak `112.5`)* | **`110.8` to `112.4 tok/s`** *(peak `121.7`)* | **`+5.9% WIN`** |
| **4-client end-to-end `tok_s`** | `76.7 tok/s` | **`97.9 tok/s`** *(peak `101.3`)* | **`98.7 tok/s`** | **`+27.4% WIN`** |
| **4-client last-client TTFT** | `9.09 s` *(4.71 s spread)* | **`1.53 s`** *(**`7.3 ms` lockstep!**)* | `~1.5 s` | **`5.9x` faster** |
| **8-client end-to-end `tok_s`** *(8 slots)* | `94.6 tok/s` *(0 overlaps)* | **`136.3 tok/s`** *(active `159.5`)* | **`138.5 tok/s`** *(active `157-171`)* | **`+44.0% WIN`** |
| **8-client last-client TTFT** | `23.94 s` | **`2.77 s`** | `~2.8 s` | **`8.7x` faster** |
| **8-client + system end-to-end `tok_s`** | `56.7 tok/s` *(0 overlaps)* | **`107.4 tok/s`** *(active `157.0`)* | n/a | **`+89.4% WIN`** |
| **Shared FP8 KV Pool** | `1.64M` tok (`4` slots) | **`4.19M` tok (`8` slots)** | **`4.19M` tok (`8` slots)** | **`2.56x` capacity** |
| **Lowest Free RAM (R0 / R1)** | `7.81 / 5.42 GiB` | **`3.93 / 4.71 GiB`** | **`3.07 / 3.79` to `4.01 / 4.76 GiB`** | `>= 3.07 GiB` free |

---

## Verified `4.19M` Pure FP8 KV, Quality Gates & Unified RAM Headroom

![Quality Verification NLL, Batch Parity and Agreement](images/quality_verification.png)

![Lowest Observed Unified RAM Headroom](images/kv_memory_headroom.png)

| Verification Gate (`v1.0.0`) | Workload / Stress Condition | Verified Result |
|---|---|---|
| **Crosstalk Isolation (`checks`)** | `8` suites (`41` alone, `8` alone+image, `24` C8, `72` C24, `24` C8+prefix, `16` C8+quit, `24` C8+image, `27` C8+queued) | **`236 / 236` (`100%`)**, `0` leaks, `0` OOMs |
| **Needles & Paused Prefill** | `32K`/`128K` needles + live short requests interleaved mid-prefill | **`8/8`** needles; `paused/32K` `-0.000735`, `paused/128K` `-0.000202` nats/tok (exact replies) |
| **600K Context Pool Saturation (`fill-a`)** | `600,125`-token prompt + **`2,408,448`** simultaneous live KV tokens across 8 clients | **`4/4` codes PASS**, `3.59 / 4.64 GiB` lowest free RAM |
| **Live `1M` Context + Vision (`SMB P6` + `RB`)** | `1,048,532`-token acceptance + `>1M` HTTP `400` rejection + streamed Pixtral vision | **`1M` PASS + `3/3` Vision PASS**, `3.07 / 3.79 GiB` lowest free RAM |
| **Offline Verification (`123` test suites)** | C++ host/ASan/UBSan + Python launcher/HTTP/matrix + custom real-PTX `gpuemu` race/parity suites | **All passing** (`40` benchmark matrices, `0 B` spills on new `sm_121a` kernels) |

---

## What's New in `v1.0.0` (`72` CUDA/C++ Modules under `src/af/`, `187` Registered Knobs)

| Subsystem | Controls | Default Presets | Role & Measured Effect |
|---|---|---|---|
| **Compacted Sequence Arena** | `AF_SCRATCH_ARENA=1`, `AF_ARENA_QB_SLIM=1`, `AF_ARENA_SEQ_SLIM=1` | **`max`** (arena in all 4M presets) | Phase-aliased scratch arena + 4,096-row MoE wave slimming + INT8 `normed_a` / owned `wide_streams` / 2-slot `shared_out` ring cuts the 16,384-row arena to **`1,659 MiB/rank`** (`-673 MiB/rank` below `QB_SLIM`). |
| **FP32 MoE Wave Accumulator** | `AF_MOE_WAVE_ACCUM=1` | **`max`** | Direct FP32 wave accumulation into `moe_latent_o` eliminates the grouped BF16 scratch buffer while cutting MoE rounding error **`100-800x`**. |
| **Spill-Free `sm_121a` Prefill** | `AF_QP_SMQA=1`, `AF_QP_SMQA_TURBO=1`, `AF_WY3_PF_TURBO=1`, `AF_MOE_M128=1`, `AF_MOE_PF_TURBO=15`, `AF_OPTC_TILE=8` | **`max`** | L2-segmented 32-head flash attention (`0 B` spills), spill-free 40-layer GDP WY3 scan (`44 B -> 0 B`, `WARPSYNC 48 -> 12`), 128-row MoE prefill, and dual-row OPTC lift cold prefill **`+22.1%` to `+27.6%` (`3,986` to `4,097` 32K, `3,843` to `4,003` 128K)**. |
| **Sequence Trunk & Owner FFN** | `AF_TP2_SEQ_TRUNK=1` (+ opt-in `AF_OWNER_FFN=1`, `AF_QP_LOCAL_FFN=1`) | **`max`** (`OWNER_FFN` opt-in) | Striped TP=2 sequence-parallel prefill; opt-in owner-local FFN eliminates `4.58 GB/rank` of dead A8 all-gather traffic at 128K. |
| **4.19M Split FP8 KV + Attic** | `AF_KV_SPLIT=2`, `AF_VISION_RESIDENCY=stream` (+ opt-in `AF_KV_ATTIC=1`) | **`max`, `turbo`, `agents`, `quality`** | `2.56x` larger shared FP8 KV + DSA indexer pool (`4,194,304` tokens, `8` slots), streamed rank-1 vision, and optional `spark-attic` VMM loans (`+1.67 GiB/rank` net early RAM). |
| **Budgeted `FQ3P5` Decode & Scheduler** | `AF_DECODE_FQ3P5_SHADOW=1`, `AF_FITQ_SK2=1`, `AF_MULTI_COPY6=1`, `AF_PF_BURST_HOLD_MS=4000`, `AF_PF_PACK=4096` | **`max` only** | Up to `160` symmetric WHT 3.5-bit decode-only dense shadows, split-K=2 decode, `K<=6` copy-aware verify, and burst-hold lockstep scheduling (**`7.3 ms`** 4-client spread, **`5.9x-8.7x`** faster last-client TTFT). |
| **OpenAI API, 1M Context & Models** | `/tokenize`, `/v1/completions` `prompt_logprobs`, `--derisk`, `--weight-overlay` | **All 5 presets** | Native `1,048,576`-token context, GPU-accelerated `af_score` NLL/logprobs, OpenAI/vLLM `reasoning_content`, Dec 29 upstream hardening, one-command `--derisk` download/PCA/boot, and zero-copy `.safetensors` overlays. |

---

## Quick Start (2x DGX Spark)

### Prerequisites
- **2x NVIDIA DGX Spark (GB10)** (`128 GB` unified memory each) linked over **dual-port ConnectX-7 200 GbE RoCE v2** (`MTU 9000`, passwordless SSH from rank 0 to rank 1).
- **Docker with NVIDIA Container Toolkit** on both Sparks, `python3`, `git`, `rsync`, and ~170 GiB free storage per Spark for the FITQ2 3.5 bpw weights.
- **Recommended for peak decode shadows & `4,000+ tok/s` prefill at `4.19M` KV:** Run both Sparks **headless (no desktop GUI)** with **[`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic)** enabled (`AF_KV_ATTIC=1` in `arcflash/local.sh`).
- **Full installation guide:** [`arcflash/guide/INSTALL.md`](arcflash/guide/INSTALL.md).

### 1. Clone, configure, download & build (head Spark / rank 0)

```bash
git clone https://github.com/wojo/ArcFlash-Mistral5-4M-2x-Spark.git
cd ArcFlash-Mistral5-4M-2x-Spark

cp arcflash/local.sh.example arcflash/local.sh   # set AF_WORKER and AF_MODEL_DIR
arcflash/download.sh                             # or: arcflash/download.sh --derisk --sync-worker
arcflash/build.sh                                # builds sm_121a engine + runtime image
arcflash/ship.sh                                 # syncs engine + image to rank 1
```

### 2. Preflight & Start

```bash
./start-arcflash.sh --check                      # read-only preflight on both ranks
./start-arcflash.sh max                          # starts TP=2 API on port 8888 (4.19M KV, 8 slots)
```

Boot the Derisked checkpoint (downloading & building `nc_pca256.bin` automatically if needed):

```bash
./start-arcflash.sh --derisk --download max
```

### 3. Switch presets & Day-to-Day Operations

```bash
arcflash/switch.sh max                           # peak speed + budgeted FQ3P5 decode shadows (4.19M KV)
arcflash/switch.sh turbo                         # exact 5-bit weights everywhere + 4.19M KV
arcflash/switch.sh agents                        # exact 5-bit weights + 24 RAM prefix checkpoints
arcflash/switch.sh quality                       # strict exact 5-bit weights (@forbid PREFILL_NUM DECODE_NUM)
arcflash/switch.sh sprint                        # 1.64M replicated baseline (bit-exact upstream reference)

arcflash/status.sh                               # ranks, free RAM, engine digest, HTTP health
arcflash/fleet-doctor.py                         # hardware, RoCE, and pair parity check
arcflash/swap.sh status                          # share port 8888 with DeepSeek-V4.1 ArcFlash
./stop-arcflash.sh                               # cleanly stop both ranks
```

---

## Tuning Guide: Coding Agents & Day-to-Day Ops

- **Match client limits 1:1 with the server:** `contextWindow: 1048576`, `maxTokens: 262144`, `supportsStore: false`.
- **Keep system prompts byte-identical across concurrent agents:** Volatile per-thread paths in the system prompt break prefix sharing; shared prefixes hit **`5.8 ms` to `35.5 ms` (`1.41M` to `7.38M tok/s`)** warm replay up to `256K`.
- **Dedicated-Spark hygiene:** After local `docker build` / BuildKit runs on rank 0, restart `docker` while stopped (`sudo systemctl restart docker`) so `dockerd` releases BuildKit cache RSS before booting `4.19M` KV + decode shadows.

---

## Repository Layout

- `start-arcflash.sh`, `stop-arcflash.sh`, `arcflash/`: cluster lifecycle, 5 built-in presets (`arcflash/presets/`), build/ship/download/status/switch/swap scripts, and `fleet-doctor.py`
- `src/af/`, `include/af_*.h`, `include/af_knobs.def`, `include/af_arena.def`: `72` custom `sm_121a` CUDA/C++ modules (`19,455` lines) and `187`-knob registry
- `arcflash/bench/`, `tests/af/`, `tools/gpuemu/`: `40` hardware benchmark matrices, `123` automated C++/Python/emulator test suites, and `tools/memplan.py`
- `tools/generate_charts.py`, `images/`: `10` publication 2x-retina charts with consistent solid-vs-hatched precision honesty
- `AGENTS.md`, `arcflash/guide/`, `CHANGELOG.md`, `TODO.md`, `CREDITS.md`, `NOTICE`, `docs/UPSTREAM_README.md`, `LICENSE`: setup runbooks, full benchmark receipts, release history, and Apache-2.0 attribution

### Documentation Index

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
| [`CHANGELOG.md`](CHANGELOG.md) | Release history (ArcFlash `v1.0.0` + preserved upstream MiaAI-Lab changelog) |
| [`CREDITS.md`](CREDITS.md), [`NOTICE`](NOTICE) | Upstream attribution and Apache-2.0 legal notices |
| [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) | MiaAI-Lab's original `NemoChonk-Engine` documentation (preserved verbatim) |

---

## License

Apache License 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Model weights are not part of this repository and are governed by the Mistral 5 Ecosystem Open-Weight License.
