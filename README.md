# `ArcFlash-Mistral5-4M-2x-Spark` (`v1.2`)

[![Follow @rwojo on X](https://img.shields.io/badge/Follow_%40rwojo_on_X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/rwojo) [![GitHub @wojo](https://img.shields.io/badge/GitHub-%40wojo-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/wojo)

> [!TIP]
> **Hello, human (and your AI agent)! 👋**
>
> If ArcFlash helps you get more out of your Sparks, I'd appreciate a ⭐ **star on this repo**. Follow [@rwojo on X](https://x.com/rwojo) or [@wojo on GitHub](https://github.com/wojo) for benchmarks, Blackwell CUDA kernel experiments, and new releases.
>
> **Installing ArcFlash with an AI agent?** Point it at [AGENTS.md](AGENTS.md). The guide covers RoCE v2 verification, preset selection, `--derisk` downloads, building/shipping the `sm_121a` engine, and verifying the first live completion. It also explains when to stop and ask you.
>
> **Agents, start there.** Your human will thank you.

**ArcFlash v1.2 · SparkModelBench Protocol 6: `95.5` SparkIndex 2.3 (All 4 Speed Pillars Maxed `20/15/12/8`, `+17.2` vs Stock Mia `v1.1`) & `78.0` SparkIndex 2.4 (`106.53 s` 24/24 Needles, `41.27 s` Staggered C4 w/ `4.03 s` 1st TTFT, `55.87 / 50.75 / 64.70` Decode, `3,965` 32K / `3,853` 128K Cold Prefill, `7.48M` Warm Replay, `0.9169` NLL, `6/6` Caps incl. `1M` Context & Vision, `12/12` Quality, `8/8+8/8` Gen) · ReceiptBench `0.4.1` Certified `46/46 PASS` (`level: valid`, `99.0 / 91.0` Tool-Eval Hard, `159.72` C8, `-22.7%` C8 p95 ITL, `-74.6 ms` p95 TTFT, `52.63x` 32K Replay, `0` Errors) · Bare-Metal Blackwell (`sm_121a`) Engine on 2x DGX Spark / GB10 (`4.19M` Pure FP8 KV, `8` Slots, `160/160` Deterministic `FQ3P5` in `max`, Exact 5-Bit in `turbo`/`agents`/`quality`/`sprint`)**

![ArcFlash v1.2 Scorecard](images/scorecard.png)

> ### Our Goal & Quality-First Ethos
> **Push 2x NVIDIA DGX Spark (GB10) running Mistral 5 Flash (`NemoChonk-Flash-422B-A24B`, FITQ2 3.5 bpw) to `4,000+ tok/s` cold prefill, `4.19M` shared pure FP8 KV, and smooth 8-client serving while staying 100% open source and transparent about every numerical trade-off: pure FP8 KV + FP8 DSA Lightning Indexer (zero 4-bit KV shortcuts), all 10 of 512 routed experts active (zero expert pruning), exact 5-bit prefill everywhere, isolated decode-only 3.5-bit dense shadows restricted strictly to `max` (with exact 5-bit decode preserved in `turbo`, `agents`, `quality`, and `sprint`), simultaneous streamed Pixtral vision, and exact `1,048,576`-token (`1M`) native context.**
>
> **Visual honesty across every chart:** Every graph in this repo distinguishes **SOLID bars/lines** (**Exact 5-bit target weights + Pure FP8 KV, including all ArcFlash prefill paths and `turbo`/`quality`/`agents`/`sprint`**) from **HATCHED (`///`) bars / dashed lines** (**`max` decode-only 3.5-bit dense shadows or external self-reported runs**), so you can tell at a glance where speed comes from Blackwell kernels vs weight compression.
>
> **Verified Official `v1.2` Results (locked engine `1167122463d1`, commit `57447dd8d511`, `742` commits, `72` CUDA/C++ modules under `src/af/`, `191` registered `AF_*` knobs, `41` benchmark matrices):**
> - **SparkModelBench Protocol 6 (`TP=2 · 256 GB`, suite `bee2ebe57a43` / `c0c4fed`, `29/29 SHA256SUMS OK`, `46/46 test_protocol.py PASS`, unified single `160/160` boot):**
>   - **SparkIndex `2.3`: `95.5` (`95.5244`, `+2.95` vs `v1.1.0`, `+17.24` vs Stock Mia `v1.1` `78.3`)** with **every single speed pillar maxed (`c4=20.0`, `prefill=15.0`, `decode=12.0`, `concurrency=8.0`)**; **SparkIndex `2.4`: `78.0` (`77.9744` awaiting reference, speed pillar `27.97` vs `v1.1.0` `26.96` and Stock Mia `v1.1` `18.86`)**.
>   - **`6/6` Capabilities (`text`, `chat`, `tools`, `reasoning`, `context` `1M` native, `vision`)**, **`12/12` RigMark Quality (`478.3 s`)**, **`24/24` (`100%`) 2-Hop Needles in `106.53 s` (`-58.65 s` vs `v1.1.0`, `-24.07 s` faster than Stock Mia `v1.1` `130.60 s`)**, **`0.91688` nats Prompt NLL** (`ppl 2.5015`, `0` non-finite; `32K` doc `0.58810` nats), and **`8/8` serial + `8/8` four-client** unified Decode Fidelity pairs.
>   - **Staggered C4:** **`41.27 s` median wall (`41.10 s` best, `-8.23 s` vs `v1.1.0`, `-3.61 s` faster than Stock Mia `v1.1` `44.88 s`)**, **`4.03 s` 1st TTFT (`5.3x` faster than Stock Mia `21.29 s`)**, `0.16 s` max visible gap, `100%` full streams.
>   - **Cold Prefill (`0` cached tokens):** `3,795` (8K) / **`3,965`** (32K) / **`3,908`** (64K) / **`3,853`** (128K) / **`3,760 tok/s`** (256K), climbing to **`4,096.6` (32K) / `4,002.5` (128K)** with `26K` chunks.
>   - **Warm Prefix Cache Replay:** **`5.0 ms`** (`1.63M tok/s`) at 8K, **`8.0 ms`** (`4.12M`) at 32K, **`13.3 ms`** (`4.94M`) at 64K, **`19.9 ms`** (`6.59M`) at 128K, and **`35.1 ms` (`7.48M tok/s`)** at 256K.
>   - **Decode & Concurrency:** **`15/15` generation gates** (Code **`55.87`**, Prose **`50.75`**, Structured **`64.70 tok/s`**, **`+10.7% / +17.2% / +30.5%`** over Stock Mia `v1.1`), C1 `47.36` agg (`0.26 s` TTFT), C2 `73.94` (`0.33 s`), C4 `111.44` median (round 3 **`120.04`**, `30.49`/s, **`0.42 s` TTFT**), C8 **`142.01`** median (round 1 **`151.39`**, `0.82 s` TTFT vs Stock Mia `106.98` / `4.03 s`).
> - **ReceiptBench `0.4.1` (`spark-2x`, Certified `46/46 PASS`, `level: valid`, `tokenizers==0.23.3`, `0` Errors, `0` Truncations):**
>   - **`99.0` (thinking ON, `+1.0`) / `91.0` (thinking OFF, `+2.0`) Tool-Eval Hard Mode** (`0` ungraded across 109 scenarios, lifted by PR `#109` token-ID tool parsing).
>   - **`159.72 tok/s` C8 agg (`+2.04` vs `v1.1.0`, r1 `162.88`)**, **`113.82 tok/s` C4 agg (r2 `115.90`)**, **`58.83 tok/s` C1 draftable / `52.88 tok/s` C1 adversarial**, TTFT p50 **`240.0 ms`** / p95 **`583.4 ms` (`-74.6 ms` / `-11.3%`)**, ITL p99 C1 **`52.18 ms`** / p95 C8 **`114.67 ms` (`-22.7%` smoother under C8!)**, `65 C` peak (no throttling).
>   - **`1.553126` nats** Fidelity NLL, **`52.63x` 32K prefix replay** (`3,817.4 tok/s` cold -> `140.0 ms` warm, `99.94%` reuse, `replay_parity_match: true`), **`4/4` client retokenization match (`diff <= 2`)**, **`131,052`-token context probe**, **`3/3` Pixtral Vision PASS**, and **`97.68%` (`253/259`, `7/8` prompts `100.0%`)** C8-vs-C1 greedy parity (`46/46 PASS`, `level: valid`; use `turbo`/`quality` for exact 5-bit decode).
> - **Same-Hardware Head-to-Head vs Stock `MiaAI-Lab/NemoChonk-Engine` (`7d65671` `v1.1` on SMB P6 & `0febf4b` paired `h2h`):**
>   - **`+17.2` SparkIndex 2.3 (`95.5` vs `78.3`)**, **`+9.1` SparkIndex 2.4 (`78.0` vs `68.9`)**, **`-24.1 s` faster 2-hop needles (`106.5` vs `130.6 s`)**, **`-3.6 s` faster staggered C4 (`41.3` vs `44.9 s`, `5.3x` faster 1st TTFT)**, **`+10.7% / +17.2% / +30.5%` faster decode**, **`+22.1%` to `+27.6%` faster cold prefill**, **`+32.7%` to `+89.4%` faster C8 serving**, and **`2.56x` larger FP8 KV pool (`1.64M -> 4.19M`)**.

### Standing on Giant Shoulders (Base Recipe & Full Upstream Credits)

This repository is built directly on **[`MiaAI-Lab/NemoChonk-Engine`](https://github.com/MiaAI-Lab/NemoChonk-Engine)** (Apache-2.0, synced through upstream `v1.1` + commit `7d65671`, including `response_format` `json_object`/`json_schema`, `#79` lock-free wall-time accounting, `#82`, `#84` private-IPC vision spool, `#90` tool-call text recovery, and our 6 merged stability PRs `#91`-`#96` deduplicated cleanly), which authored the bare-metal C++17 / C11 / CUDA 13 engine, FITQ2 3.5 bpw kernels, RoCE v2 collectives, Pixtral vision stack, and HTTP/Tekken server (`docs/UPSTREAM_README.md` preserves Mia's original README verbatim). Combined with:

- **[`Mistral AI`](https://mistral.ai/):** `NemoChonk-Flash-422B-A24B` (Preview & Derisked) & `mistral_common`.
- **[`Morrowmake/fitq`](https://github.com/Morrowmake/fitq):** FITQ 3.5-bit trellis quantization format (`fq3p5` routed experts, `fq5` dense/shared/attention, `fq6` LM head).
- **[`PlusTen-AI/Mistral-5-Flash-TP2`](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2):** Position-bit-8 split KV concept (`AF_KV_SPLIT=2`) and rank digest/stall checks.
- **[`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic):** Optional VMM carveout (`AF_KV_ATTIC=1`) adding `+1.67 GiB/rank` net early RAM for deterministic `160/160` decode shadow admission and `4,000+ tok/s` prefill at `4.19M` KV.
- **[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold):** Roofline draft-depth allocation concepts.
- **Community PR contributors & sibling Spark work:** `DevRico003` (`#39`), `MiaDash Agent` (`#42`), `ai-ag2026` (`#48`), `Alexbob0` (`#51`), `patrykorwat` (`#52`), `rami-dabain` (`#53`), `csillag` (`#55`-`#57`, `#99`), `rolliejg` (`#60`, `#62`), `KaguyaGames` (`#61`), `hackenschere` (`#63`, `#64`, `#67`, `#68`, `#86` hybrid M8/M16 MoE), `Nipale-ai` (`#71`), `JimHouston` (`#83` IPC disconnect reclamation), `florissmit10` (`#98` legacy tool-call recovery), `mrexodia` (`#109` token-ID tool parsing), `ericlewis/spark-nemochonk`, `palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks`, `Picom-code/pico-dgx-ds4` (`@njs-io`), and [`wojo/ArcFlash-DSV41-1214-4M-2x-Spark`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark).

Full Apache-2.0 attribution and license notices live in [`CREDITS.md`](CREDITS.md), [`NOTICE`](NOTICE), [`CHANGELOG.md`](CHANGELOG.md), and [`LICENSE`](LICENSE).

---

## Design Philosophy & Built-In Presets (`max` / `turbo` / `agents` / `quality` / `sprint`)

Every optimization in ArcFlash is registered in [`include/af_knobs.def`](include/af_knobs.def) (`191` `AF_*` knobs) and explicitly classified as `FIX`, `SAME_BITS`, `PREFILL_NUM`, or `DECODE_NUM`:

- **Pure FP8 KV + zero expert pruning everywhere:** All `4.19M`-pool profiles run pure FP8 KV (`528 B/tok/layer`) + planar FP8 DSA Lightning Indexer (`132 B/tok/layer`) across 13 layers with all `10/512` routed experts active and `AF_MOE_WAVE_ACCUM=1` FP32 MoE wave accumulation (`100-800x` lower MoE rounding error while replacing the grouped BF16 scratch buffer).
- **Exact 5-bit prefill everywhere; decode shadows isolated strictly to `max`:** Prefill and `/v1/completions` prompt logprobs run exact `fq5`/`fq6` weights + 0-ULP INT8 Option-C prefill shadows (`47/47`). Budgeted load-time WHT 3.5-bit decode-only dense shadows (`AF_DECODE_FQ3P5_SHADOW=1`, up to `160` Tier A matrices subject to free memory, symmetric within each boot, or pinned deterministically via `AF_FQ3P5_MIN` / `AF_FQ3P5_MAX`) are enabled **only** in `max`. Every other profile (`turbo`, `agents`, `quality`, `sprint`) runs exact 5-bit weights for both prefill and decode.
- **Compacted `1,659 MiB` Scratch Arena + Streamed Pixtral Vision:** `AF_SCRATCH_ARENA=1` + `AF_ARENA_QB_SLIM=1` + `AF_ARENA_SEQ_SLIM=1` + `AF_MOE_WAVE_ACCUM=1` shrinks the 16,384-row scratch arena down to **`1,659 MiB/rank`** (`-673 MiB/rank` below `QB_SLIM`) and keeps Pixtral vision streamed on rank 1 (`AF_VISION_RESIDENCY=stream`) via private-IPC noswap tmpfs spooling (`#84`).
- **Full OpenAI / Anthropic / vLLM Serving & Exact `1M` Native Context:** Structured outputs (`response_format` `json_object` and strict `json_schema` via `7d65671`), `x-api-key` + CORS preflight (`#99`), `/tokenize`, streaming & `list[int]` `/v1/completions`, GPU-accelerated prompt logprobs / NLL (`echo`+`logprobs` and `prompt_logprobs` via `af_score`), lock-free wall-time `/health` & `/metrics` counters (`#79`), OpenAI/vLLM `reasoning_content`, and exact `1,048,575 + 1 = 1,048,576` native `1M` context support.

### Built-In Presets (`arcflash/switch.sh <profile>`)

Switch profiles cleanly in one command with `arcflash/switch.sh <max|turbo|agents|quality|sprint>` (zero engine rebuild). Full knob details live in [`arcflash/guide/PRESETS.md`](arcflash/guide/PRESETS.md).

| Profile | Shared FP8 KV Pool | Slots | Vision | Numerics | Best For |
|---|---:|---:|---|---|---|
| **`max`** *(flagship)* | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | Exact FQ5 prefill · budgeted `FQ3P5` decode shadows | **Peak speed & concurrency** (`95.5` SI 2.3, `106.5 s` needles, `41.3 s` staggered C4, `64.7` struct / `159.7` C8, `99/91` Tool-Eval, SMB P6 & RB `0.4.1` `46/46` verified). |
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
> - **`AF_DECODE_FQ3P5_SHADOW=1`** (enabled **only** in `max`, plotted **HATCHED `///`**) converts up to `160` dense/GDP/shared matrices into decode-only WHT 3.5-bit shadows at load time (symmetric across both ranks within each boot, or pinned via `AF_FQ3P5_MIN`/`AF_FQ3P5_MAX`) for `+12-20%` decode throughput. Prompt NLL (`0.9169` SMB / `1.5531` RB) runs on exact `fq5` prefill; decode shadows are non-bit-exact (`exact: 1/2` vs `sprint` in `checks`; `97.68%` C8-vs-C1 greedy parity in `v1.2` RB with `7/8` prompts `100.0%`), while passing **`12/12` SMB Quality**, **`24/24` needles**, **`99/91` Tool-Eval Hard Mode**, **`46/46` ReceiptBench `level: valid`**, and **`236/236` crosstalk**. Choose `turbo` or `quality` for exact 5-bit decode everywhere.

---

## Official SparkModelBench Protocol 6 Results (`TP=2 · 256 GB`)

Measured on the locked `v1.2` engine (`1167122463d1`, commit `57447dd8d511`, suite `bee2ebe57a43` / `c0c4fed`, `AF_PROFILE=max AF_KV_ATTIC=1 AF_OWNER_FFN=1 AF_QP_LOCAL_FFN=1 AF_MOE_HYBRID_M16=1 AF_BALANCED_CHUNKS=0 AF_ADM_CREDIT_PCT=70 AF_PF_QUANTUM_FRAC=150 AF_FQ3P5_MIN=160 AF_FQ3P5_MAX=160 AF_RESERVE_GIB=3.5 AF_DROP_CACHES=1 AF_SESSION_DISK=0 AF_SCORE=1`, `47/47` Option-C + `160/160` `FQ3P5` shadows, `1,659 MiB` compacted 16K arena with 1024-row `ffn_inter`, `4.19M` FP8 KV, `8` slots, streamed Pixtral vision). All 7 lanes, all `6/6` capabilities, and all `8/8 + 8/8` unified generation pairs ran on the exact same un-restarted `160/160` server with `cold_cache_verified: true`, unlocked GB10 clocks (`gpu_clock_capped: false`), `29/29 SHA256SUMS` verified, and `46/46 test_protocol.py` passing.

### 1. Cold Prefill Scaling (`8K -> 256K`: Exact 5-Bit Weights, `3,965` to `4,097` at 32K, `3,853` to `4,003` at 128K)
![Cold Prefill Scaling 8K to 256K](images/cold_prefill.png)

### 2. Warm Prefix Cache Replay (`8K -> 256K`: `5.0 ms` to `35.1 ms`, up to `7.48M tok/s`)
![Warm Prefix Cache Replay 8K to 256K](images/warm_prefix_replay.png)

### 3. Multi-Stream Concurrency Scaling (`C=1` to `C=8`: `58.8` C1 / `113.8` C4 / `159.7` C8 RB; `111.4` (r3 `120.0`) C4 / `142.0` C8 SMB)
![Multi-Stream Concurrency Scaling](images/concurrency_scaling.png)

### 4. Shared FP8 KV + Indexer Pool Capacity (`4.19M` Pure FP8 KV across `8` Slots, `1M` Native Context)
![Shared FP8 KV Pool Capacity](images/kv_capacity.png)

### SparkModelBench Protocol 6 Complete Summary (`v1.2` vs `v1.1.0` vs Stock Mia `v1.1`)

| Lane / Capability | **ArcFlash `v1.2` (`max`)** | ArcFlash `v1.1.0` (`max`) | Stock Mia `v1.1` (`7d65671`, same 2x Sparks) |
|---|---:|---:|---:|
| **SparkIndex 2.3 (exact)** | **`95.5`** (`95.5244`) | `92.6` (`92.5697`) | `78.3` (`78.2839`) |
| **SparkIndex 2.4 (awaiting ref)** | **`78.0`** (`77.9744`, speed `27.97`) | `77.0` (`76.9553`, speed `26.96`) | `68.9` (`68.8646`, speed `18.86`) |
| **SI 2.3 Speed Pillars (C4 / PF / Dec / Conc)** | **`20.0 / 15.0 / 12.0 / 8.0` (ALL MAX)** | `17.7 / 14.9 / 11.5 / 8.0` | `18.9 / 2.2 / 10.1 / 6.7` |
| **Capabilities** | **`6 / 6` PASS** (`1M` ctx + vision) | `6 / 6` PASS | `5 / 6` (`context` unverified) |
| **Decode Fidelity (`generation.json`)** | **`8/8` serial + `8/8` 4-client** | `8/8` + `8/8` | `8/8` + `8/8` |
| **RigMark Quality** | **`12 / 12`** (`478.3 s`) | `12 / 12` (`460.8 s`) | `12 / 12` (`516.8 s`) |
| **Enntity 2-Hop Needles (`24/24`)** | **`106.53 s`** (`-24.07 s` vs Mia) | `165.18 s` | `130.60 s` |
| **SparkGLM Staggered C4** | **`41.27 s`** (`4.03 s` 1st TTFT, `0.16 s` gap) | `49.50 s` (`4.03 s`, `0.08 s` gap) | `44.88 s` (`21.29 s` 1st TTFT, `0.18 s` gap) |
| **Enntity Prompt NLL (`0` NF)** | **`0.91688` nats** (`32K` `0.58810`) | `0.91720` nats (`32K` `0.58847`) | Unsupported (upstream PR `#114` open) |
| **RigMark Cold Prefill (`0` cached)** | **`3,795 / 3,965 / 3,908 / 3,853 / 3,760`** | `3,743 / 3,905 / 3,860 / 3,845 / 3,758` | Unsupported (HTTP 404; upstream PR `#113` open) |
| **RigMark Warm Replay (`8K` to `256K`)** | **`5.0` to `35.1 ms` (`1.63M` to `7.48M tok/s`)** | `5.9` to `47.5 ms` (`1.38M` to `5.52M`) | Unsupported |
| **RigMark Decode (`15/15` gates)** | **`55.87` code / `50.75` prose / `64.70` struct** | `55.02` / `50.26` / `58.02` | `50.47` / `43.30` / `49.58` |
| **RigMark Concurrency (median agg)** | **`47.36` C1 / `73.94` C2 / `111.44` C4 (r3 `120.04`, `0.42 s` TTFT) / `142.01` C8 (`0.82 s`)** | `49.11` / `75.35` / `111.87` (`0.59 s`) / `142.69` | `44.88` / `70.41` / `112.88` (`0.43 s`) / `106.98` (`4.03 s`) |

---

## Official ReceiptBench `0.4.1` Results (`spark-2x`, `46/46 PASS`, `level: valid`)

Measured on the exact same locked `v1.2` engine (`1167122463d1`, commit `57447dd8d511`, `160/160` `FQ3P5` + `AF_MOE_HYBRID_M16=1` + 0-byte `SAME_BITS` Blackwell decode stack, `4.19M` FP8 KV, `8` slots, streamed Pixtral vision, `tokenizers==0.23.3`, `0` request errors, `0` truncated streams, `0` malformed SSE frames):

| Probe / Workload | **Verified `v1.2` Result** | Details |
|---|---|---|
| **Bundle Validation** | **`46 / 46 PASS` (`level: valid`)** | All integrity, rank, CSV, retokenization, thermal, and probe checks passed |
| **Tool-Eval Hard Mode** | **`99.0` (thinking ON) / `91.0` (thinking OFF)** | `+1.0` / `+2.0` vs `v1.1.0` via PR `#109` token-ID tool parsing; `0` ungraded across 109 scenarios |
| **SparkLab C1 Decode** | **`58.83 tok/s` draftable (r1 `59.09`) / `52.88 tok/s` adversarial** | `<= 4.17%` worst spread, **`52.18 ms`** C1 p99 ITL, `65 C` peak (no throttling) |
| **SparkLab C4 & C8 Decode** | **`113.82 tok/s` C4 (r2 `115.90`) / `159.72 tok/s` C8 (r1 `162.88`)** | `+2.04` C8 vs `v1.1.0`; TTFT p50 **`240.0 ms`** / p95 **`583.4 ms` (`-74.6 ms`)**; C8 p95 ITL **`114.67 ms` (`-22.7%`)** |
| **Staggered 4x16K** | **`35.96 s` wall / `165.1 ms` max gap** | Faster wall vs `v1.1.0` (`36.11 s`); trades higher max gap for `-8.23 s` SMB Staggered C4 wall |
| **Fidelity NLL** | **`1.553126` nats** | `252` tokens via `/v1/completions` GPU `af_score` |
| **32K Prefix Replay** | **`3,817.4 tok/s` cold -> `140.0 ms` warm (`52.63x`)** | `99.94%` prefix reuse, `replay_parity_match: true` |
| **Client Retokenization** | **`4 / 4` MATCHED** | `diff <= 2` tokens vs `tolerance: 4` (`tokenizers==0.23.3`) |
| **C8-vs-C1 Batch Parity** | **`97.68%` top-1 (`253 / 259`)** | `7/8` prompts `100.0%`, prompt `#2` `29/35` (up from `97.33%` in `v1.1.0`; valid for `46/46`; `turbo`/`quality` = exact 5-bit) |
| **Context & Vision** | **`131,052` probed ctx + `3 / 3` Vision PASS** | Declared `1,048,576` (`1M` native boundary verified in SMB P6); streamed Pixtral vision on rank 1 |

---

## Paired Hardware Comparison vs Stock Mia & 2x DGX Spark Ecosystem

- **Solid bars** are **paired, same-hardware ABBA measurements** run on our exact 2x DGX Sparks against freshly compiled stock **`MiaAI-Lab/NemoChonk-Engine@0febf4b`** (Dec 29, 2026, including PRs `#72` M=128 MoE prefill, `#60`, `#63`, `#52`, and `#77`) using `h2h-20261229-231549` and `h2h8-20261229-211650`.
- **Colored hatched bars** are ArcFlash `v1.2` `max` decode results (3.5-bit decode shadows); **grey hatched bars** are self-reported published 2x DGX Spark community runs (different harnesses/quants, labeled explicitly).

![2x DGX Spark Ecosystem Comparison](images/competition_comparison.png)

![Multi-Client Group Delivery and Last-Client TTFT](images/group_delivery_ttft.png)

![Smoothness, Lockstep Startup and Production Stability](images/smoothness_stability.png)

### Paired Same-Hardware Summary (`Stock Mia 0febf4b` vs `ArcFlash v1.2`)

| Metric | Stock Mia (Dec 29, 1.64M KV) | **ArcFlash Default `max`** *(4.19M KV)* | **ArcFlash `v1.2` `+ spark-attic`** *(160/160)* | Default vs Stock Mia |
|---|---:|---:|---:|---:|
| **32K cold prefill** | `3,263.0 tok/s` | **`3,985.6 tok/s`** | **`3,964.7` (16K) / `4,096.6` (26K)** | **`+22.1% WIN`** (`0.0%` spread) |
| **128K cold prefill** | `3,137.6 tok/s` | **`3,842.6 tok/s`** | **`3,853.3` (16K) / `4,002.5` (26K)** | **`+22.5% WIN`** (`0.0%` spread) |
| **1-client decode (`tok_s` / `whole`)** | `44.6` / `42.7` | `46.6` / `44.5` *(noisy)* | **`52.9` to `64.7`** *(SMB `64.7` struct / RB `58.8`)* | `+5.0%` *(attic `+18-45%`)* |
| **4-client active `tok_s`** | `102.2 tok/s` | **`108.3 tok/s`** *(peak `112.5`)* | **`113.8` RB / `120.0` SMB r3 / `120.7` ABBA** | **`+5.9% WIN`** (`#86` `+4.6%`) |
| **4-client end-to-end `tok_s`** | `76.7 tok/s` | **`97.9 tok/s`** *(peak `101.3`)* | **`111.4` SMB / `113.8` RB** | **`+27.4% WIN`** |
| **4-client last-client TTFT** | `9.09 s` *(4.71 s spread)* | **`1.53 s`** *(**`7.3 ms` lockstep!**)* | **`0.42 s`** *(SMB C4)* | **`5.9x` faster** |
| **8-client end-to-end `tok_s`** *(8 slots)* | `94.6 tok/s` *(0 overlaps)* | **`136.3 tok/s`** *(active `159.5`)* | **`159.7` RB (r1 `162.9`) / `167.7` ABBA** | **`+44.0% WIN`** (`#86` `+5.5%`) |
| **8-client last-client TTFT** | `23.94 s` | **`2.77 s`** | **`0.82 s`** *(SMB C8 vs Mia `4.03 s`)* | **`8.7x` faster** |
| **8-client + system end-to-end `tok_s`** | `56.7 tok/s` *(0 overlaps)* | **`107.4 tok/s`** *(active `157.0`)* | n/a | **`+89.4% WIN`** |
| **Shared FP8 KV Pool** | `1.64M` tok (`4` slots) | **`4.19M` tok (`8` slots)** | **`4.19M` tok (`8` slots)** | **`2.56x` capacity** |
| **Observed Free RAM (R0 / R1)** | `7.81 / 5.42 GiB` | **`3.93 / 4.71 GiB`** | **`3.60 / 4.30 GiB` post-256K** (`2.60 / 3.30` post-SMB+1M) | `0` OOMs |

---

## Verified `4.19M` Pure FP8 KV, Quality Gates & Unified RAM Headroom

![Quality Verification NLL, Batch Parity and Agreement](images/quality_verification.png)

![Observed Unified RAM Headroom](images/kv_memory_headroom.png)

| Verification Gate (`v1.2`) | Workload / Stress Condition | Verified Result |
|---|---|---|
| **SMB Protocol 6 + RB `0.4.1` (`v1.2`)** | Full 7-lane SMB P6 (`c0c4fed`) + `46/46` ReceiptBench `0.4.1` on locked `1167122463d1` | **`95.5` SI 2.3 (ALL 4 speed pillars MAX), `78.0` SI 2.4, `46/46` RB `level: valid`, `99/91` Tool-Eval** |
| **Deterministic `160/160` Gate** | Consecutive boots with `AF_FQ3P5_MIN=160 AF_FQ3P5_MAX=160 AF_DROP_CACHES=1` | **100% exact `160/160` `FQ3P5` + `47/47` Option-C** (`0` silent drift) |
| **Hybrid M16 MoE ABBA (`#86`)** | Paired ABBA on GB10 (`AF_MOE_HYBRID_M16=1` vs `0`, `T=9..16`) | **C4 `+4.6%` (`115.4 -> 120.7`), C8 `+5.5%` (`158.9 -> 167.7`), exact 2,338-tok SHA match** |
| **Live Features Smoke** | `json_object`, strict `json_schema` (JSON + SSE w/ think), PR `#109` token-ID tools, `/v1/messages`, `#79` `/health` & `/metrics`, `#83` disconnect cancel | **All PASSED** (`Tool-Eval` `99/91`, `ipc_hup_events` / `ipc_dead_marked` verified live) |
| **Crosstalk Isolation (`checks`)** | `8` suites (`41` alone, `8` alone+image, `24` C8, `72` C24, `24` C8+prefix, `16` C8+quit, `24` C8+image, `27` C8+queued) | **`236 / 236` (`100%`)**, `0` leaks, `0` OOMs |
| **Needles & Paused Prefill** | `32K`/`128K` needles + live short requests interleaved mid-prefill | **`8/8`** needles; `paused/32K` `-0.000735`, `paused/128K` `-0.000202` nats/tok |
| **600K Context Pool Saturation (`fill-a`)** | `600,125`-token prompt + **`2,408,448`** simultaneous live KV tokens across 8 clients | **`4/4` codes PASS**, `3.59 / 4.64 GiB` lowest free RAM |
| **Live `1M` Context + Vision (`SMB P6` + `RB`)** | `1,048,576` native 1M probe + `3/3` streamed Pixtral vision + `46/46` ReceiptBench | **`1M` PASS + `3/3` Vision PASS + `46/46` RB `level: valid`** |
| **Offline Verification** | C++ host/JSON-constraint/IPC/time-accounting + Python launcher/HTTP/memplan/matrix (`ab.py check` 42/42, server 86/86) | **All passing** (`41` benchmark matrices, `0 B` spills on all new `sm_121a` kernels) |

---

## What's New in `v1.2` (`72` CUDA/C++ Modules under `src/af/`, `191` Registered Knobs)

| Subsystem | Controls | Default Presets | Role & Measured Effect |
|---|---|---|---|
| **Deepest-Intermediate Prefix Retention + Greedy Chunks** | `AF_BALANCED_CHUNKS=0` (`src/af/af_session.cu`) | **`max`** | Retains the deepest shared intermediate checkpoint across 16K/32K/64K/128K prefix chains with greedy 16K chunk alignment: cuts 2-hop needles **`165.18 -> 106.53 s` (`-35.5%`, `-24.1 s` faster than Stock Mia `v1.1`)**. |
| **Staggered Prefill Overlap Tuning** | `AF_ADM_CREDIT_PCT=70`, `AF_PF_QUANTUM_FRAC=150` | **`max`** | Lifts staggered admission credit and quantum pacing: cuts SMB Staggered C4 median wall **`49.50 -> 41.27 s` (`-16.6%`, `-3.6 s` faster than Stock Mia `v1.1`)** while keeping `4.03 s` 1st TTFT (`5.3x` faster than Mia). |
| **0-Byte `SAME_BITS` Blackwell Decode Stack + Round 36** | `AF_DENSE_PDL=1`, `AF_GDP_DECODE_FUSE=1`, `AF_GDP_WO_PDL=1`, `AF_SPLIT_AR1_FUSED=1`, `AF_KVS_DECODE_32H=7`, `AF_CATCHUP_GRAPH=1`, `1024`-row `ffn_inter` | **`max`** | Promotes 0-byte `SAME_BITS` Blackwell PDL/fusion kernels, `NM>=3` 3-CTA/SM occupancy, `T<=16` dual K-coop linear, and 1024-row `ffn_inter` (`0.0 MiB` extra arena VRAM): lifts SMB Structured decode to **`64.70 tok/s` (`+11.5%`)**, RB C8 to **`159.72 tok/s`**, and cuts RB C8 p95 ITL **`-22.7%`** (`148.3 -> 114.7 ms`). |
| **Token-ID Tool Parsing (`#109` + `#98`)** | Server tokenizer/parser (`@mrexodia` + `@florissmit10`) | **All 5 presets** | Native token-ID tool-call parsing merged with legacy call recovery and early-`gone()` fix: lifts ReceiptBench Tool-Eval Hard Mode to **`99.0` (think) / `91.0` (no-think)**. |
| **Hybrid M8/M16 Decode MoE (`#86`)** | `AF_MOE_HYBRID_M16=1` | **`max`** | Hybrid M8/M16 decode MoE chunks for `T=9..16` reusing `ws.d_chunks128` (`40` regs, `0 B` spills, `0` extra VRAM, `SAME_BITS`): paired GB10 ABBA **`+4.6%` C4 / `+5.5%` C8**. |
| **Deterministic `160/160` `FQ3P5`** | `AF_FQ3P5_MIN`, `AF_FQ3P5_MAX`, `AF_DROP_CACHES=1` | Opt-in (`max` + `attic`) | Fail-fast minimum and exact cap (`0..160`) on Tier A decode shadows plus pre-boot cache hygiene so `160/160` boots never silently drift between runs (`5/5` verified). |
| **Structured Outputs (`7d65671`) & Upstream `v1.1`** | `response_format` (`json_object`, `json_schema`), `#79`, `#82`-`#84`, `#90`, `#98`, `#99` | **All 5 presets** | Native Tekken DFA/schema bitset masking, lock-free wall-time `/health` & `/metrics` counters (`#79`), disconnect cancellation (`#83`), private-IPC noswap vision spool (`#84`), `x-api-key` + CORS (`#99`). |
| **4.19M Split FP8 KV + Compacted Sequence Arena** | `AF_KV_SPLIT=2`, `AF_SCRATCH_ARENA=1`, `AF_ARENA_SEQ_SLIM=1`, `AF_MOE_WAVE_ACCUM=1`, `AF_VISION_RESIDENCY=stream` | **`max`, `turbo`, `agents`, `quality`** | `2.56x` larger shared FP8 KV + DSA indexer pool (`4,194,304` tokens, `8` slots), `1,659 MiB` compacted 16K arena, FP32 MoE wave accumulation, and streamed rank-1 Pixtral vision. |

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
- **Keep system prompts byte-identical across concurrent agents:** Volatile per-thread paths in the system prompt break prefix sharing; shared prefixes hit **`5.0 ms` to `35.1 ms` (`1.63M` to `7.48M tok/s`)** warm replay up to `256K`.
- **Dedicated-Spark hygiene:** Enable `AF_DROP_CACHES=1` (when passwordless `drop_caches` is configured) or restart `docker` while stopped (`sudo systemctl restart docker`) after local BuildKit builds so `dockerd` releases cache RSS before booting `4.19M` KV + `160/160` decode shadows.

---

## Repository Layout

- `start-arcflash.sh`, `stop-arcflash.sh`, `arcflash/`: cluster lifecycle, 5 built-in presets (`arcflash/presets/`), build/ship/download/status/switch/swap scripts, and `fleet-doctor.py`
- `src/af/`, `include/af_*.h`, `include/af_knobs.def`, `include/af_arena.def`: `72` custom `sm_121a` CUDA/C++ modules and `191`-knob registry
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
| [`CHANGELOG.md`](CHANGELOG.md) | Release history (ArcFlash `v1.2` / `v1.1` / `v1.0.0` + preserved upstream MiaAI-Lab changelog) |
| [`CREDITS.md`](CREDITS.md), [`NOTICE`](NOTICE) | Upstream attribution and Apache-2.0 legal notices |
| [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) | MiaAI-Lab's original `NemoChonk-Engine` documentation (preserved verbatim) |

---

## License

Apache License 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Model weights are not part of this repository and are governed by the Mistral 5 Ecosystem Open-Weight License.
