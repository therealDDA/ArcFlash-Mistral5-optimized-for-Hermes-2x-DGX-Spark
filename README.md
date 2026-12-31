# `ArcFlash-Mistral5-4M-2x-Spark` (`v1.1`)

[![Follow @rwojo on X](https://img.shields.io/badge/Follow_%40rwojo_on_X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/rwojo) [![GitHub @wojo](https://img.shields.io/badge/GitHub-%40wojo-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/wojo)

> [!TIP]
> **Hello, human (and your AI agent)! 👋**
>
> If ArcFlash helps you get more out of your Sparks, I'd appreciate a ⭐ **star on this repo**. Follow [@rwojo on X](https://x.com/rwojo) or [@wojo on GitHub](https://github.com/wojo) for benchmarks, Blackwell CUDA kernel experiments, and new releases.
>
> **Installing ArcFlash with an AI agent?** Point it at [AGENTS.md](AGENTS.md). The guide covers RoCE v2 verification, preset selection, `--derisk` downloads, building/shipping the `sm_121a` engine, and verifying the first live completion. It also explains when to stop and ask you.
>
> **Agents, start there.** Your human will thank you.

**ArcFlash v1.1 · Unified `160/160` Deterministic `FQ3P5` + Hybrid M16 MoE (`+4.6%` C4 / `+5.5%` C8 ABBA) + Upstream `7d65671` (`response_format` `json_object`/`json_schema`, `#79` Wall-Time Counters, `#82`/`#83`/`#84`/`#90`+`#98`/`#99`) · ReceiptBench `0.4.1` Certified `46/46 PASS` (`level: valid`, `60.35` C1 Draftable / `52.64` Adversarial, `115.62` C4, `157.68` C8, `81.4 ms` Stagger, `98/89` Tool-Eval, `1.551557` NLL, `3/3` Vision, `0` Errors) · SparkModelBench Protocol 6 (`8e71d0ed66f4`, `29/29 SHA256SUMS OK`, `6/6` Capabilities incl. `1M` Native Context & Pixtral Vision, `12/12` Quality, `24/24` 2-Hop Needles, `15/15` Decode Gates, `8/8+8/8` Unified Generation, `0.91720` nats NLL, `49.50 s` Staggered C4) · Bare-Metal Blackwell (`sm_121a`) Engine on 2x DGX Spark / GB10 (`4.19M` Pure FP8 KV, `8` Slots, `3,986` to `4,097 tok/s` 32K & `3,843` to `4,003 tok/s` 128K Exact 5-Bit Cold Prefill, `7.3 ms` 4-Client Lockstep)**

![ArcFlash v1.1 Scorecard](images/scorecard.png)

> ### Our Goal & Quality-First Ethos
> **Push 2x NVIDIA DGX Spark (GB10) running Mistral 5 Flash (`NemoChonk-Flash-422B-A24B`, FITQ2 3.5 bpw) to `4,000+ tok/s` cold prefill, `4.19M` shared pure FP8 KV, and smooth 8-client serving while staying 100% open source and transparent about every numerical trade-off: pure FP8 KV + FP8 DSA Lightning Indexer (zero 4-bit KV shortcuts), all 10 of 512 routed experts active (zero expert pruning), exact 5-bit prefill everywhere, isolated decode-only 3.5-bit dense shadows restricted strictly to `max` (with exact 5-bit decode preserved in `turbo`, `agents`, `quality`, and `sprint`), simultaneous streamed Pixtral vision, and exact `1,048,576`-token (`1M`) native context.**
>
> **Visual honesty across every chart:** Every graph in this repo distinguishes **SOLID bars/lines** (**Exact 5-bit target weights + Pure FP8 KV, including all ArcFlash prefill paths and `turbo`/`quality`/`agents`/`sprint`**) from **HATCHED (`///`) bars / dashed lines** (**`max` decode-only 3.5-bit dense shadows or external self-reported runs**), so you can tell at a glance where speed comes from Blackwell kernels vs weight compression.
>
> **Verified Official `v1.1` Results (locked engine `ea850116ab53`, commit `783df658af72`, `740` commits, `72` CUDA/C++ modules under `src/af/`, `190` registered `AF_*` knobs, `41` benchmark matrices):**
> - **ReceiptBench `0.4.1` (`spark-2x`, Certified `46/46 PASS`, `level: valid`, `tokenizers==0.23.3`, `0` Errors, `0` Truncations):**
>   - **`60.35 tok/s` C1 draftable (`+4.0%` vs `v1.0.0`) / `52.64 tok/s` C1 adversarial** (`<= 2.93%` worst spread, `52.9 ms` C1 p99 ITL, `65 C` peak, zero throttling), **`115.62 tok/s` C4 (`+3.1%`)**, **`157.68 tok/s` C8**, TTFT p50 `242.0 ms` / p95 `658.0 ms`, staggered 4x16K max gap **`81.4 ms`** (`-3.4%`).
>   - **`98.0` (thinking ON) / `89.0` (thinking OFF) Tool-Eval Hard Mode** (`0` ungraded across 109 scenarios), **`1.551557` nats** Fidelity NLL, **`49.01x` 32K prefix replay** (`3,815.4 tok/s` cold -> `150.5 ms` warm, `99.94%` reuse, `replay_parity_match: true`), **`4/4` client retokenization match (`diff <= 2`)**, **`131,053`-token context probe**, and **`3/3` Pixtral Vision PASS**.
>   - **Batch parity transparency:** C8-vs-C1 greedy parity measured **`97.33%` (`255/262`: `7/8` prompts `100.0%`, prompt `#2` `29/36`)**, passing RB's bundle validity gate (`46/46 PASS`, `level: valid`) while sitting slightly under the `98%` strict threshold under `160/160` `FQ3P5` decode shadows + non-strict atomic MoE (choose `turbo` or `quality` for exact 5-bit decode).
> - **SparkModelBench Protocol 6 (`TP=2 · 256 GB`, suite `8e71d0ed66f4`, `29/29 SHA256SUMS OK`, unified single `160/160` boot):**
>   - **`6/6` Capabilities (`text`, `chat`, `tools`, `reasoning`, `context` `1M` native, `vision`)**, **`12/12` RigMark Quality**, **`24/24` (`100%`) 2-Hop Needles (`16K-128K`, `165.18 s`)**, **`0.91720` nats Prompt NLL** (`ppl 2.50`, `0` non-finite; `32K` doc `0.58847` nats), and **`8/8` serial + `8/8` four-client** unified Decode Fidelity pairs (zero supplement needed).
>   - **Cold Prefill (`0` cached tokens):** `3,743` (8K) / **`3,905`** (32K) / `3,860` (64K) / **`3,845`** (128K) / **`3,758 tok/s`** (256K).
>   - **Warm Prefix Cache Replay:** **`5.9 ms`** (`1.38M tok/s`) at 8K, **`11.4 ms`** (`2.88M`) at 32K, **`13.6 ms`** (`4.82M`) at 64K, **`30.1 ms`** (`4.36M`) at 128K, and **`47.5 ms` (`5.52M tok/s`)** at 256K.
>   - **Decode & Concurrency:** **`15/15` generation gates** (Code **`55.02`**, Prose **`50.26`**, Structured **`58.02 tok/s`**), C1 `49.11` agg (`51.50`/stream, `0.26 s` TTFT), C2 `75.35`, C4 **`111.87`**, C8 **`142.69`** median (round 1 peak **`157.0`**), **`49.50 s`** staggered C4 (`-1.12 s` vs `v1.0.0`, **`0.08 s`** max visible gap, `100%` full streams).
> - **Paired `v1.1` ABBA & Same-Hardware Gains:**
>   - **`AF_MOE_HYBRID_M16=1` (PR `#86`, `0 B` spills, `0` extra VRAM, `SAME_BITS`):** Paired GB10 ABBA lifts **C4 `+4.6%` (`115.43 -> 120.70 tok/s`)** and **C8 `+5.5%` (`158.90 -> 167.67 tok/s`)** with exact 2,338-token SHA parity.
>   - **Deterministic `160/160` `FQ3P5`:** `5/5` consecutive boots admitted exact `160/160` `FQ3P5` + `47/47` Option-C via `AF_FQ3P5_MIN=160 AF_FQ3P5_MAX=160 AF_RESERVE_GIB=3.5 AF_DROP_CACHES=1` (`5.20 / 5.40 GiB` ready, `3.58 / 4.30 GiB` post-C8, `2.46 / 3.21 GiB` lowest post-SMB+1M+Docker, `0` OOMs).
>   - **Vs Stock `MiaAI-Lab/NemoChonk-Engine@0febf4b` (paired same-hardware):** **`+22.1%` 32K (`3,263 -> 3,986`) and `+22.5%` 128K (`3,138 -> 3,843`)** out of the box (climbing to **`4,096.6` / `4,002.5 tok/s`** with `spark-attic` + owner-local FFN), **`+27.4%` C4 end-to-end (`5.9x` faster TTFT, `7.3 ms` lockstep)**, **`+44.0%` C8 (`8.7x` faster TTFT)**, **`+89.4%` C8+system**, and **`2.56x` larger FP8 KV pool (`1.64M -> 4.19M`)**.

### Standing on Giant Shoulders (Base Recipe & Full Upstream Credits)

This repository is built directly on **[`MiaAI-Lab/NemoChonk-Engine`](https://github.com/MiaAI-Lab/NemoChonk-Engine)** (Apache-2.0, synced through upstream `v1.1` + commit `7d65671`, including `response_format` `json_object`/`json_schema`, `#79` lock-free wall-time accounting, `#82`, `#84` private-IPC vision spool, `#90` tool-call text recovery, and our 6 merged stability PRs `#91`-`#96` deduplicated cleanly), which authored the bare-metal C++17 / C11 / CUDA 13 engine, FITQ2 3.5 bpw kernels, RoCE v2 collectives, Pixtral vision stack, and HTTP/Tekken server (`docs/UPSTREAM_README.md` preserves Mia's original README verbatim). Combined with:

- **[`Mistral AI`](https://mistral.ai/):** `NemoChonk-Flash-422B-A24B` (Preview & Derisked) & `mistral_common`.
- **[`Morrowmake/fitq`](https://github.com/Morrowmake/fitq):** FITQ 3.5-bit trellis quantization format (`fq3p5` routed experts, `fq5` dense/shared/attention, `fq6` LM head).
- **[`PlusTen-AI/Mistral-5-Flash-TP2`](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2):** Position-bit-8 split KV concept (`AF_KV_SPLIT=2`) and rank digest/stall checks.
- **[`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic):** Optional VMM carveout (`AF_KV_ATTIC=1`) adding `+1.67 GiB/rank` net early RAM for deterministic `160/160` decode shadow admission and `4,000+ tok/s` prefill at `4.19M` KV.
- **[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold):** Roofline draft-depth allocation concepts.
- **Community PR contributors & sibling Spark work:** `DevRico003` (`#39`), `MiaDash Agent` (`#42`), `ai-ag2026` (`#48`), `Alexbob0` (`#51`), `patrykorwat` (`#52`), `rami-dabain` (`#53`), `csillag` (`#55`-`#57`, `#99`), `rolliejg` (`#60`, `#62`), `KaguyaGames` (`#61`), `hackenschere` (`#63`, `#64`, `#67`, `#68`, `#86` hybrid M8/M16 MoE), `Nipale-ai` (`#71`), `JimHouston` (`#83` IPC disconnect reclamation), `florissmit10` (`#98` legacy tool-call recovery), `ericlewis/spark-nemochonk`, `palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks`, `Picom-code/pico-dgx-ds4` (`@njs-io`), and [`wojo/ArcFlash-DSV41-1214-4M-2x-Spark`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark).

Full Apache-2.0 attribution and license notices live in [`CREDITS.md`](CREDITS.md), [`NOTICE`](NOTICE), [`CHANGELOG.md`](CHANGELOG.md), and [`LICENSE`](LICENSE).

---

## Design Philosophy & Built-In Presets (`max` / `turbo` / `agents` / `quality` / `sprint`)

Every optimization in ArcFlash is registered in [`include/af_knobs.def`](include/af_knobs.def) (`190` `AF_*` knobs) and explicitly classified as `FIX`, `SAME_BITS`, `PREFILL_NUM`, or `DECODE_NUM`:

- **Pure FP8 KV + zero expert pruning everywhere:** All `4.19M`-pool profiles run pure FP8 KV (`528 B/tok/layer`) + planar FP8 DSA Lightning Indexer (`132 B/tok/layer`) across 13 layers with all `10/512` routed experts active and `AF_MOE_WAVE_ACCUM=1` FP32 MoE wave accumulation (`100-800x` lower MoE rounding error while replacing the grouped BF16 scratch buffer).
- **Exact 5-bit prefill everywhere; decode shadows isolated strictly to `max`:** Prefill and `/v1/completions` prompt logprobs run exact `fq5`/`fq6` weights + 0-ULP INT8 Option-C prefill shadows (`47/47`). Budgeted load-time WHT 3.5-bit decode-only dense shadows (`AF_DECODE_FQ3P5_SHADOW=1`, up to `160` Tier A matrices subject to free memory, symmetric within each boot, or pinned deterministically via `AF_FQ3P5_MIN` / `AF_FQ3P5_MAX`) are enabled **only** in `max`. Every other profile (`turbo`, `agents`, `quality`, `sprint`) runs exact 5-bit weights for both prefill and decode.
- **Compacted `1,659 MiB` Scratch Arena + Streamed Pixtral Vision:** `AF_SCRATCH_ARENA=1` + `AF_ARENA_QB_SLIM=1` + `AF_ARENA_SEQ_SLIM=1` + `AF_MOE_WAVE_ACCUM=1` shrinks the 16,384-row scratch arena down to **`1,659 MiB/rank`** (`-673 MiB/rank` below `QB_SLIM`) and keeps Pixtral vision streamed on rank 1 (`AF_VISION_RESIDENCY=stream`) via private-IPC noswap tmpfs spooling (`#84`).
- **Full OpenAI / Anthropic / vLLM Serving & Exact `1M` Native Context:** Structured outputs (`response_format` `json_object` and strict `json_schema` via `7d65671`), `x-api-key` + CORS preflight (`#99`), `/tokenize`, streaming & `list[int]` `/v1/completions`, GPU-accelerated prompt logprobs / NLL (`echo`+`logprobs` and `prompt_logprobs` via `af_score`), lock-free wall-time `/health` & `/metrics` counters (`#79`), OpenAI/vLLM `reasoning_content`, and exact `1,048,575 + 1 = 1,048,576` native `1M` context support.

### Built-In Presets (`arcflash/switch.sh <profile>`)

Switch profiles cleanly in one command with `arcflash/switch.sh <max|turbo|agents|quality|sprint>` (zero engine rebuild). Full knob details live in [`arcflash/guide/PRESETS.md`](arcflash/guide/PRESETS.md).

| Profile | Shared FP8 KV Pool | Slots | Vision | Numerics | Best For |
|---|---:|---:|---|---|---|
| **`max`** *(flagship)* | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | Exact FQ5 prefill · budgeted `FQ3P5` decode shadows | **Peak speed & concurrency** (`3,986` to `4,097` 32K, `3,843` to `4,003` 128K, `60.4` C1 / `115.6` C4 / `157.7` C8, Hybrid M16 MoE, SMB P6 & RB `0.4.1` `46/46` verified). |
| **`turbo`** *(default)* | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | **Exact FQ5 everywhere** | Conservative 4.19M-pool daily driver with streamed vision, compacted arena, and zero decode shadows. |
| **`agents`** | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | **Exact FQ5 everywhere** | Multi-agent coding fleets sharing long prefixes (`24` RAM prefix checkpoints vs `16`). |
| **`quality`** | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | **Strict exact FQ5** | Enforces `@forbid PREFILL_NUM DECODE_NUM` and refuses to boot if any token-changing knob beyond split KV is set. |
| **`sprint`** | `1,638,400` (replicated) | `8` | Resident | **Bit-exact baseline** | No cross-rank KV exchange; matches upstream arithmetic bit-for-bit (`AF_STRICT_SUMS=1` reference). |

### Composable Modifiers (work with any profile)
- **`--derisk` (`AF_DERISK=1`):** Downloads and boots [`Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw`](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw); `--derisk --download` automatically builds its missing `nc_pca256.bin` sidecar with `tools/af_pca.py` and syncs to rank 1.
- **`--weight-overlay <path>` (`AF_WEIGHT_OVERLAY`):** Mounts a zero-copy `.safetensors` weight overlay (file or directory) read-only on both ranks.
- **Deterministic `160/160` `FQ3P5` on `spark-attic` hosts (`AF_KV_ATTIC=1`):** `spark-attic` adds `+1.67 GiB/rank` net early RAM. Adding `AF_KV_ATTIC=1 AF_OWNER_FFN=1 AF_QP_LOCAL_FFN=1 AF_PREFIX_ENTRIES=8 AF_RESERVE_GIB=3.5 AF_FQ3P5_MIN=160 AF_FQ3P5_MAX=160 AF_DROP_CACHES=1` alongside `max` deterministically boots all **`160/160` Tier A `FQ3P5` decode shadows** (`5/5` consecutive boots verified, failing fast if headroom is insufficient so boots never drift silently between `140` and `160`) alongside the **full `4.19M` KV pool** (`5.20 / 5.40 GiB` ready, `3.58 / 4.30 GiB` post-C8). Use `AF_RESERVE_GIB=4` or `5` when co-hosting heavy local benchmark/Docker clients on rank 0. (For peak `4,096.6 / 4,002.5` prefill, add `AF_CHUNK=26624 AF_ALLOW_BIG_CHUNK=1`.)

> **Full precision disclosure (why our charts hatch `max` decode bars):**
> - **All ArcFlash prefill paths** (and all `turbo`/`agents`/`quality`/`sprint` runs) execute exact `fq5`/`fq6` weights and are plotted **SOLID**.
> - **`AF_DECODE_FQ3P5_SHADOW=1`** (enabled **only** in `max`, plotted **HATCHED `///`**) converts up to `160` dense/GDP/shared matrices into decode-only WHT 3.5-bit shadows at load time (symmetric across both ranks within each boot, or pinned via `AF_FQ3P5_MIN`/`AF_FQ3P5_MAX`) for `+12-20%` decode throughput. Prompt NLL (`0.91720` SMB / `1.551557` RB) runs on exact `fq5` prefill; decode shadows are non-bit-exact (`exact: 1/2` vs `sprint` in `checks`; `97.33%` C8-vs-C1 greedy parity in `v1.1` RB with `7/8` prompts `100.0%`), while passing **`12/12` SMB Quality**, **`24/24` needles**, **`98/89` Tool-Eval Hard Mode**, **`46/46` ReceiptBench `level: valid`**, and **`236/236` crosstalk**. Choose `turbo` or `quality` for exact 5-bit decode everywhere.

---

## Official SparkModelBench Protocol 6 Results (`TP=2 · 256 GB`)

Measured on the locked `v1.1` engine (`ea850116ab53`, commit `783df658af72`, suite `8e71d0ed66f4`, `AF_PROFILE=max AF_KV_ATTIC=1 AF_OWNER_FFN=1 AF_QP_LOCAL_FFN=1 AF_MOE_HYBRID_M16=1 AF_FQ3P5_MIN=160 AF_FQ3P5_MAX=160 AF_RESERVE_GIB=3.5 AF_DROP_CACHES=1 AF_SESSION_DISK=0 AF_SCORE=1`, `47/47` Option-C + `160/160` `FQ3P5` shadows, `1,659 MiB` compacted 16K arena, `4.19M` FP8 KV, `8` slots, streamed Pixtral vision). All 7 lanes, all `6/6` capabilities, and all `8/8 + 8/8` unified generation pairs ran on the exact same un-restarted `160/160` server with `cold_cache_verified: true`, unlocked GB10 clocks (`gpu_clock_capped: false`), and `29/29 SHA256SUMS` verified.

### 1. Cold Prefill Scaling (`8K -> 256K`: Exact 5-Bit Weights, `3,905` to `4,097` at 32K, `3,845` to `4,003` at 128K)
![Cold Prefill Scaling 8K to 256K](images/cold_prefill.png)

### 2. Warm Prefix Cache Replay (`8K -> 256K`: `5.9 ms` to `47.5 ms`, up to `5.52M tok/s`)
![Warm Prefix Cache Replay 8K to 256K](images/warm_prefix_replay.png)

### 3. Multi-Stream Concurrency Scaling (`C=1` to `C=8`: `60.4` C1 / `115.6` C4 / `157.7` C8 RB; `111.9` C4 / `142.7` C8 SMB)
![Multi-Stream Concurrency Scaling](images/concurrency_scaling.png)

### 4. Shared FP8 KV + Indexer Pool Capacity (`4.19M` Pure FP8 KV across `8` Slots, `1M` Native Context)
![Shared FP8 KV Pool Capacity](images/kv_capacity.png)

### SparkModelBench Protocol 6 Complete Summary (`v1.1`, suite `8e71d0ed66f4`)

| Lane / Capability | Verified Result | Details |
|---|---|---|
| **Capabilities** | **`6 / 6` PASS** | `text`, `chat`, `tools`, `reasoning`, **`context` (`1,048,576` native)**, `vision` |
| **Decode Fidelity (`generation.json`)** | **`8/8` serial + `8/8` 4-client** | Captured natively on the unified `160/160` boot (zero supplement needed) |
| **RigMark Quality** | **`12 / 12` (`100%`)** | All 12 agentic coding & safety tasks PASSED and FINISHED |
| **Enntity 2-Hop Needles** | **`24 / 24` (`100.0%`)** | `6/6` at 16K, 32K, 64K, and 128K (`165.18 s`) |
| **Enntity Prompt NLL** | **`0.91720` nats** (`ppl 2.50`) | `52,384` tokens (`0` non-finite, `32.26 s`); Long 32K doc `0.58847` nats (`ppl 1.80`) |
| **RigMark Cold Prefill** | **`3,743` (8K) / `3,905` (32K) / `3,860` (64K) / `3,845` (128K) / `3,758` (256K)** | `0` cached tokens verified across every prompt depth |
| **RigMark Warm Replay** | **`5.9 ms` (8K) / `11.4 ms` (32K) / `13.6 ms` (64K) / `30.1 ms` (128K) / `47.5 ms` (256K)** | **`1.38M` to `5.52M tok/s`** effective warm replay rate |
| **RigMark Decode (median)** | **Code `55.02` / Prose `50.26` / Structured `58.02 tok/s`** | **`15/15` gates PASSED** (`5/5` code, `5/5` prose, `5/5` structured) |
| **RigMark Concurrency (median)** | **C1 `49.11` (`51.50`/s) / C2 `75.35` / C4 `111.87` / C8 `142.69`** | C8 round 1 `157.0 tok/s`; TTFT `0.26 s` (C1) to `0.76 s` (C8) |
| **SparkGLM Staggered C4** | **`49.50 s` median wall** (`49.37 s` r3) | **`0.08 s`** max visible gap, `100%` full streams (`-1.12 s` vs `v1.0.0`) |
| **Observed RAM (R0 / R1)** | **`3.58 / 4.30 GiB` post-C8** (`2.46 / 3.21 GiB` post-SMB+1M+Docker) | `5.20 / 5.40 GiB` ready at `160/160` (`AF_RESERVE_GIB=3.5`), `0` OOMs |

---

## Official ReceiptBench `0.4.1` Results (`spark-2x`, `46/46 PASS`, `level: valid`)

Measured on the exact same locked `v1.1` engine (`ea850116ab53`, commit `783df658af72`, `160/160` `FQ3P5` + `AF_MOE_HYBRID_M16=1`, `4.19M` FP8 KV, `8` slots, streamed Pixtral vision, `tokenizers==0.23.3`, `0` request errors, `0` truncated streams, `0` malformed SSE frames):

| Probe / Workload | Verified Result | Details |
|---|---|---|
| **Bundle Validation** | **`46 / 46 PASS` (`level: valid`)** | All integrity, rank, CSV, retokenization, thermal, and probe checks passed |
| **SparkLab C1 Decode** | **`60.35 tok/s` draftable / `52.64 tok/s` adversarial** | `+4.0%` C1d vs `v1.0.0`, `<= 2.93%` worst spread, `52.9 ms` C1 p99 ITL, `65 C` peak (no throttling) |
| **SparkLab C4 & C8 Decode** | **`115.62 tok/s` (C4) / `157.68 tok/s` (C8)** | `+3.1%` C4 vs `v1.0.0`, TTFT p50 `242.0 ms` / p95 `658.0 ms`, staggered 4x16K max gap **`81.4 ms`** |
| **Tool-Eval Hard Mode** | **`98.0` (thinking ON) / `89.0` (thinking OFF)** | `0` ungraded scenarios across all 109 hard-mode scenarios |
| **Fidelity NLL** | **`1.551557` nats** | `252` tokens via `/v1/completions` GPU `af_score` |
| **32K Prefix Replay** | **`3,815.4 tok/s` cold -> `150.5 ms` warm (`49.01x`)** | `99.94%` prefix reuse, `replay_parity_match: true` |
| **Client Retokenization** | **`4 / 4` MATCHED** | `diff <= 2` tokens vs `tolerance: 4` (`tokenizers==0.23.3`) |
| **C8-vs-C1 Batch Parity** | **`97.33%` top-1 (`255 / 262`)** | `7/8` prompts `100.0%`, prompt `#2` `29/36`; valid for `46/46`, under `98%` strict bar (`turbo`/`quality` = exact 5-bit) |
| **Context & Vision** | **`131,053` probed ctx + `3 / 3` Vision PASS** | Declared `1,048,576` (`1M` native boundary verified in SMB P6); streamed Pixtral vision on rank 1 |

---

## Paired Hardware Comparison vs Stock Mia & 2x DGX Spark Ecosystem

- **Solid bars** are **paired, same-hardware ABBA measurements** run on our exact 2x DGX Sparks against freshly compiled stock **`MiaAI-Lab/NemoChonk-Engine@0febf4b`** (Dec 29, 2026, including PRs `#72` M=128 MoE prefill, `#60`, `#63`, `#52`, and `#77`) using `h2h-20261229-231549` and `h2h8-20261229-211650`.
- **Colored hatched bars** are ArcFlash `v1.1` `max` decode results (3.5-bit decode shadows); **grey hatched bars** are self-reported published 2x DGX Spark community runs (different harnesses/quants, labeled explicitly).

![2x DGX Spark Ecosystem Comparison](images/competition_comparison.png)

![Multi-Client Group Delivery and Last-Client TTFT](images/group_delivery_ttft.png)

![Smoothness, Lockstep Startup and Production Stability](images/smoothness_stability.png)

### Paired Same-Hardware Summary (`Stock Mia 0febf4b` vs `ArcFlash v1.1`)

| Metric | Stock Mia (Dec 29, 1.64M KV) | **ArcFlash Default `max`** *(4.19M KV)* | **ArcFlash `v1.1` `+ spark-attic`** *(160/160)* | Default vs Stock Mia |
|---|---:|---:|---:|---:|
| **32K cold prefill** | `3,263.0 tok/s` | **`3,985.6 tok/s`** | **`4,096.6 tok/s`** | **`+22.1% WIN`** (`0.0%` spread) |
| **128K cold prefill** | `3,137.6 tok/s` | **`3,842.6 tok/s`** | **`4,002.5 tok/s`** | **`+22.5% WIN`** (`0.0%` spread) |
| **1-client decode (`tok_s` / `whole`)** | `44.6` / `42.7` | `46.6` / `44.5` *(noisy)* | **`52.6` to `60.4`** *(RB `60.4` / SMB `58.0`)* | `+5.0%` *(attic `+18-35%`)* |
| **4-client active `tok_s`** | `102.2 tok/s` | **`108.3 tok/s`** *(peak `112.5`)* | **`115.6` RB / `120.7` ABBA `#86`** | **`+5.9% WIN`** (`#86` `+4.6%`) |
| **4-client end-to-end `tok_s`** | `76.7 tok/s` | **`97.9 tok/s`** *(peak `101.3`)* | **`111.9` SMB / `115.6` RB** | **`+27.4% WIN`** |
| **4-client last-client TTFT** | `9.09 s` *(4.71 s spread)* | **`1.53 s`** *(**`7.3 ms` lockstep!**)* | `~1.5 s` | **`5.9x` faster** |
| **8-client end-to-end `tok_s`** *(8 slots)* | `94.6 tok/s` *(0 overlaps)* | **`136.3 tok/s`** *(active `159.5`)* | **`157.7` RB / `167.7` ABBA `#86`** | **`+44.0% WIN`** (`#86` `+5.5%`) |
| **8-client last-client TTFT** | `23.94 s` | **`2.77 s`** | `~2.8 s` | **`8.7x` faster** |
| **8-client + system end-to-end `tok_s`** | `56.7 tok/s` *(0 overlaps)* | **`107.4 tok/s`** *(active `157.0`)* | n/a | **`+89.4% WIN`** |
| **Shared FP8 KV Pool** | `1.64M` tok (`4` slots) | **`4.19M` tok (`8` slots)** | **`4.19M` tok (`8` slots)** | **`2.56x` capacity** |
| **Observed Free RAM (R0 / R1)** | `7.81 / 5.42 GiB` | **`3.93 / 4.71 GiB`** | **`3.58 / 4.30 GiB` post-C8** (`2.46 / 3.21` post-SMB+1M) | `0` OOMs |

---

## Verified `4.19M` Pure FP8 KV, Quality Gates & Unified RAM Headroom

![Quality Verification NLL, Batch Parity and Agreement](images/quality_verification.png)

![Observed Unified RAM Headroom](images/kv_memory_headroom.png)

| Verification Gate (`v1.1`) | Workload / Stress Condition | Verified Result |
|---|---|---|
| **Deterministic `160/160` Gate** | `5` consecutive boots with `AF_FQ3P5_MIN=160 AF_FQ3P5_MAX=160 AF_DROP_CACHES=1` | **`5 / 5` exact `160/160` `FQ3P5` + `47/47` Option-C** (`5.20 / 5.40 GiB` ready) |
| **Hybrid M16 MoE ABBA (`#86`)** | Paired ABBA on GB10 (`AF_MOE_HYBRID_M16=1` vs `0`, `T=9..16`) | **C4 `+4.6%` (`115.4 -> 120.7`), C8 `+5.5%` (`158.9 -> 167.7`), exact 2,338-tok SHA match** |
| **Live `v1.1` Features Smoke** | `json_object`, strict `json_schema` (JSON + SSE w/ think), `/v1/messages`, `#79` `/health` & `/metrics`, `#83` disconnect cancel | **All PASSED** (`ipc_hup_events` / `ipc_dead_marked` verified live) |
| **Crosstalk Isolation (`checks`)** | `8` suites (`41` alone, `8` alone+image, `24` C8, `72` C24, `24` C8+prefix, `16` C8+quit, `24` C8+image, `27` C8+queued) | **`236 / 236` (`100%`)**, `0` leaks, `0` OOMs |
| **Needles & Paused Prefill** | `32K`/`128K` needles + live short requests interleaved mid-prefill | **`8/8`** needles; `paused/32K` `-0.000735`, `paused/128K` `-0.000202` nats/tok |
| **600K Context Pool Saturation (`fill-a`)** | `600,125`-token prompt + **`2,408,448`** simultaneous live KV tokens across 8 clients | **`4/4` codes PASS**, `3.59 / 4.64 GiB` lowest free RAM |
| **Live `1M` Context + Vision (`SMB P6` + `RB`)** | `1,048,576` native 1M probe + `3/3` streamed Pixtral vision + `46/46` ReceiptBench | **`1M` PASS + `3/3` Vision PASS + `46/46` RB `level: valid`** |
| **Offline Verification** | C++ host/JSON-constraint/IPC/time-accounting + Python launcher/HTTP/memplan/matrix (`ab.py check` 42/42, server 86/86) | **All passing** (`41` benchmark matrices, `0 B` spills on all new `sm_121a` kernels) |

---

## What's New in `v1.1` (`72` CUDA/C++ Modules under `src/af/`, `190` Registered Knobs)

| Subsystem | Controls | Default Presets | Role & Measured Effect |
|---|---|---|---|
| **Hybrid M8/M16 Decode MoE (`#86`)** | `AF_MOE_HYBRID_M16=1` | **`max`** | Hybrid M8/M16 decode MoE chunks for `T=9..16` reusing `ws.d_chunks128` (`40` regs, `0 B` spills, `0` extra VRAM, `SAME_BITS`): paired GB10 ABBA **`+4.6%` C4 / `+5.5%` C8**. |
| **Deterministic `160/160` `FQ3P5`** | `AF_FQ3P5_MIN`, `AF_FQ3P5_MAX`, `AF_DROP_CACHES=1` | Opt-in (`max` + `attic`) | Fail-fast minimum and exact cap (`0..160`) on Tier A decode shadows plus pre-boot cache hygiene so `160/160` boots never silently drift between runs (`5/5` verified). |
| **Structured Outputs (`7d65671`)** | `response_format` (`json_object`, `json_schema`) | **All 5 presets** | Native Tekken DFA/schema bitset masking (`include/nc_json_constraint.h` + `af_upload` pinned staging) for JSON and streaming completions (including with thinking enabled). |
| **Upstream `v1.1` Reliability & Observability** | `#79`, `#82`, `#83`, `#84`, `#90`+`#98`, `#99` | **All 5 presets** | Lock-free wall-time & graph-capture counters in `/health` and `/metrics` (`#79`), disconnect cancellation without IPC half-close spin (`#83`), private-IPC noswap vision spool (`#84`), unclosed-think & post-tool-call recovery (`#82`/`#90`/`#98`), `x-api-key` + CORS (`#99`), deduplicated merged stability PRs `#91`-`#96`. |
| **Compacted Sequence Arena & FP32 MoE Wave** | `AF_SCRATCH_ARENA=1`, `AF_ARENA_QB_SLIM=1`, `AF_ARENA_SEQ_SLIM=1`, `AF_MOE_WAVE_ACCUM=1` | **`max`** (arena in all 4M presets) | Shrinks the 16,384-row scratch arena to **`1,659 MiB/rank`** (`-673 MiB/rank` below `QB_SLIM`) while raising MoE accumulation to FP32 (`100-800x` lower rounding error). |
| **Spill-Free `sm_121a` Prefill & Sequence Trunk** | `AF_TP2_SEQ_TRUNK=1`, `AF_QP_SMQA_TURBO=1`, `AF_WY3_PF_TURBO=1`, `AF_MOE_M128=1`, `AF_MOE_PF_TURBO=15`, `AF_OPTC_TILE=8` | **`max`** (`OWNER_FFN` opt-in) | L2-segmented 32-head flash attention (`0 B` spills), spill-free 40-layer GDP WY3 scan, 128-row MoE prefill, and dual-row OPTC lift cold prefill **`+22.1%` to `+27.6%` (`3,986` to `4,097` 32K, `3,843` to `4,003` 128K)**. |
| **4.19M Split FP8 KV + Scheduler** | `AF_KV_SPLIT=2`, `AF_VISION_RESIDENCY=stream`, `AF_PF_BURST_HOLD_MS=4000`, `AF_PF_PACK=4096` | **`max`, `turbo`, `agents`, `quality`** | `2.56x` larger shared FP8 KV + DSA indexer pool (`4,194,304` tokens, `8` slots), streamed rank-1 vision, and burst-hold lockstep scheduling (**`7.3 ms`** 4-client spread, **`5.9x-8.7x`** faster last-client TTFT). |

---

## Quick Start (2x DGX Spark)

### Prerequisites
- **2x NVIDIA DGX Spark (GB10)** (`128 GB` unified memory each) linked over **dual-port ConnectX-7 200 GbE RoCE v2** (`MTU 9000`, passwordless SSH from rank 0 to rank 1).
- **Docker with NVIDIA Container Toolkit** on both Sparks, `python3`, `git`, `rsync`, and ~170 GiB free storage per Spark for the FITQ2 3.5 bpw weights.
- **Recommended for deterministic `160/160` decode shadows & `4,000+ tok/s` prefill at `4.19M` KV:** Run both Sparks **headless (no desktop GUI)** with **[`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic)** enabled (`AF_KV_ATTIC=1` in `arcflash/local.sh`).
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

Boot with deterministic `160/160` `FQ3P5` on `spark-attic` hosts:

```bash
AF_KV_ATTIC=1 AF_OWNER_FFN=1 AF_QP_LOCAL_FFN=1 AF_PREFIX_ENTRIES=8 \
AF_RESERVE_GIB=3.5 AF_FQ3P5_MIN=160 AF_FQ3P5_MAX=160 AF_DROP_CACHES=1 \
./start-arcflash.sh max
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
- **Keep system prompts byte-identical across concurrent agents:** Volatile per-thread paths in the system prompt break prefix sharing; shared prefixes hit **`5.9 ms` to `47.5 ms` (`1.38M` to `5.52M tok/s`)** warm replay up to `256K`.
- **Dedicated-Spark hygiene:** Enable `AF_DROP_CACHES=1` (when passwordless `drop_caches` is configured) or restart `docker` while stopped (`sudo systemctl restart docker`) after local BuildKit builds so `dockerd` releases cache RSS before booting `4.19M` KV + `160/160` decode shadows.

---

## Repository Layout

- `start-arcflash.sh`, `stop-arcflash.sh`, `arcflash/`: cluster lifecycle, 5 built-in presets (`arcflash/presets/`), build/ship/download/status/switch/swap scripts, and `fleet-doctor.py`
- `src/af/`, `include/af_*.h`, `include/af_knobs.def`, `include/af_arena.def`: `72` custom `sm_121a` CUDA/C++ modules (`25,404` lines with headers) and `190`-knob registry
- `arcflash/bench/`, `tests/`, `tools/gpuemu/`: `41` hardware benchmark matrices, automated C++/Python/emulator test suites, and `tools/memplan.py`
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
| [`CHANGELOG.md`](CHANGELOG.md) | Release history (ArcFlash `v1.1` / `v1.0.0` + preserved upstream MiaAI-Lab changelog) |
| [`CREDITS.md`](CREDITS.md), [`NOTICE`](NOTICE) | Upstream attribution and Apache-2.0 legal notices |
| [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) | MiaAI-Lab's original `NemoChonk-Engine` documentation (preserved verbatim) |

---

## License

Apache License 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Model weights are not part of this repository and are governed by the Mistral 5 Ecosystem Open-Weight License.
