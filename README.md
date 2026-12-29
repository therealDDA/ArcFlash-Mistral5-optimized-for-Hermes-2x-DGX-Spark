# `ArcFlash-Mistral5-4M-2x-Spark` (`v0.9.0-beta`)

[![Follow @rwojo on X](https://img.shields.io/badge/Follow_%40rwojo_on_X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/rwojo) [![GitHub @wojo](https://img.shields.io/badge/GitHub-%40wojo-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/wojo)

> [!TIP]
> **Hello, human (and your AI agent)! 👋**
>
> If ArcFlash helps you get more out of your Sparks, I'd appreciate a ⭐ **star on this repo**. Follow [@rwojo on X](https://x.com/rwojo) or [@wojo on GitHub](https://github.com/wojo) for benchmarks, Blackwell CUDA kernel experiments, and new releases.
>
> **Installing ArcFlash with an AI agent?** Point it at [AGENTS.md](AGENTS.md). It walks through RoCE v2 verification, preset selection, `--derisk` downloads, building/shipping the `sm_121a` engine, and verifying the first live completion.
>
> **Agents, start there.** Your human will thank you.

**High-throughput, bare-metal Blackwell (`sm_121a`) serving engine for Mistral 5 Flash (`NemoChonk-Flash-422B-A24B`, FITQ2 3.5 bpw) on 2x NVIDIA DGX Spark (TP=2 RoCE v2): `3,986–4,097 tok/s` 32K cold prefill, `3,843–4,003 tok/s` 128K cold prefill, `46.6–52.2 tok/s` single-user decode (peak `58.0`), `97.9–110.8 tok/s` 4-client serving (`7.3 ms` lockstep start), `136.3–170.6 tok/s` 8-client serving, `4,194,304`-token shared FP8 KV pool, `8` concurrent slots, `1M` native context, native Pixtral vision, one-command `--derisk` download/boot, and zero-copy `--weight-overlay` support.**

![ArcFlash Mistral 5 Flash v0.9.0-beta Release Card](images/release_card_v090.png)

---

## Performance & Capacity at a Glance (`v0.9.0-beta`)

Every number below was measured directly on 2x NVIDIA DGX Spark (`GB10`, 128 GB UMA each, dual-rail ConnectX-7 200 GbE RoCE v2) with `4,194,304` shared FP8 KV + DSA indexer tokens, `8` concurrent slots, `1M` max context, and active Pixtral vision (`AF_SESSION_DISK=0`).

| Workload | Portable `max` *(out of the box)* | Opt-In `AF_KV_ATTIC=1` *(`spark-attic`)* | Key Behavior |
|---|---:|---:|---|
| **32K cold prefill** | **`3,985.6 tok/s`** *(peak `3,998.6`)* | **`4,096.6 tok/s`** *(26K + `OWNER`, peak `4,109.9`)* | `0.0%` control spread, `4/4` needles |
| **128K cold prefill** | **`3,842.6 tok/s`** *(peak `3,858.3`)* | **`4,002.5 tok/s`** *(26K + `OWNER`, peak `4,013.0`)* | Double-4K mean across both 32K & 128K |
| **Single-user decode (`C=1`)** | **`46.6 tok/s`** *(peak `49.2`)* | **`52.2 tok/s`** *(peak `54.6`–`58.0`)* | `51.1 ms` p95 inter-token gap |
| **4-client serving (`C=4`)** | **`108.3` active / `97.9` whole** | **`110.8` active** *(peak `121.7`)* / **`98.7` whole** | `1.53 s` last TTFT (**`7.3 ms` lockstep spread**) |
| **8-client serving (`C=8`)** | **`159.5` active / `136.3` whole** | **`170.6` active** *(peak `177.5`)* / **`138.5` whole** | `2.77 s` last TTFT, all 8 clients overlap |
| **8-client + system (`C=8+sys`)** | **`157.0` active / `107.4` whole** | — | `6.06 s` last TTFT |
| **Shared FP8 KV Pool** | **`4,194,304` tokens** (`8` slots) | **`4,194,304` tokens** (`8` slots) | Verified `600K` prompt / `2.41M` active KV |
| **Lowest Free RAM (R0 / R1)** | **`3.93 / 4.71 GiB`** (`h2h`, `AF_RESERVE_GIB=5`) | **`3.93 / 4.32 GiB`** (`FQ3P5`) / **`4.01 / 4.76 GiB`** (`26K`) | Safe headroom above `3.0 GiB` floor |
| **Full Quality Gate (`checks`)** | **`PASSED`** (`dafb8c31d291`) | — | **`236/236` crosstalk**, `8/8` needles, `0` OOMs |

![ArcFlash v0.9.0-beta Scorecard](images/scorecard.png)

---

## Engineering Scale & Verification Ethos

ArcFlash is not a wrapper script or a handful of environment flags. Pushing a 422B-parameter hybrid Mamba/GDP + Sparse-MQA + 512-expert MoE model to `4,000+ tok/s` cold prefill and `4.19M` KV tokens inside two 128 GB unified-memory boxes required deep custom Blackwell kernel, memory-arena, RDMA, and verification engineering:

- **Code & Kernel Scale:** **`710` commits** (`+97,177` / `-1,997` lines across `503` files) including **`72` dedicated CUDA/C++ modules under `src/af/` (`25,821` lines)** of custom `sm_121a` kernels, memory-arena planning, query-parallel attention, split-KV collectives, and runtime supervision.
- **Total Controllability & Numerical Honesty:** Every single change is registered in [`include/af_knobs.def`](include/af_knobs.def) across **`185` `AF_*` knobs** explicitly tagged as `FIX`, `SAME_BITS`, `PREFILL_NUM`, or `DECODE_NUM`. Running `./start-arcflash.sh --neutral` turns every ArcFlash switch off cleanly.
- **Key Custom Subsystems Built for `v0.9.0-beta`:**
  - **Spill-free Blackwell `sm_121a` Prefill Kernels:** Query-parallel 32-head SMQA (`AF_QP_SMQA=1`, `AF_QP_DSA_BATCH=1`), L2-segmented 32-head flash attention (`AF_QP_SMQA_TURBO=1`, `0 B` spills), spill-free 40-layer GDP WY3 scan (`AF_WY3_PF_TURBO=1`, cutting `44 B` spills to `0 B` and `WARPSYNC` `48 -> 12`), custom 128-row MoE prefill (`AF_MOE_M128=1`, `AF_MOE_PF_TURBO=15`), and dual-row OPTC projections (`AF_OPTC_TILE=8`).
  - **Sequence-Trunk & Owner-Local RDMA Collectives:** Striped TP=2 sequence-parallel prefill (`AF_TP2_SEQ_TRUNK=1`), plus opt-in owner-local FFN (`AF_OWNER_FFN=1` + `AF_QP_LOCAL_FFN=1`, removing `4.58 GB/rank` of dead A8 all-gather traffic at 128K).
  - **4.19M Split FP8 KV + Slimmed Scratch Arena:** Position-bit-8 split KV (`AF_KV_SPLIT=2`), unified phase-aliased scratch arena (`AF_SCRATCH_ARENA=1`) with 4,096-row chunk-wave MoE slimming (`AF_ARENA_QB_SLIM=1`, reclaiming `457/488 MiB` at 16K and `958 MiB/rank` at 26.6K), streamed Pixtral vision (`AF_VISION_RESIDENCY=stream`), symmetric shadow negotiation (`AF_SHADOW_SYMMETRIC=1`, `AF_SHADOW_RECHECK=1`), and optional `spark-attic` VMM loans (`AF_KV_ATTIC=1`, `+1.67 GiB/rank` net early RAM).
  - **Budgeted 3.5-Bit WHT Decode Shadows & Multi-Client Scheduler:** Decode-only `FQ3P5` dense weight copies (`AF_DECODE_FQ3P5_SHADOW=1`, prefill stays exact FQ5), split-K=2 FITQ decode (`AF_FITQ_SK2=1`), `K<=6` copy-aware multi-lane verify (`AF_MULTI_COPY6=1`), and lockstep burst-hold + 4K short-prompt packing (`AF_PF_BURST_HOLD_MS=4000`, `AF_PF_PACK=4096`).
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
| **`quality`** | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed | **Strict exact FQ5** | Enforces `@forbid PREFILL_NUM DECODE_NUM` — refuses to start if any token-changing knob beyond split KV is set. |
| **`sprint`** | `1,638,400` (replicated) | `8` | Resident | **Bit-exact baseline** | No cross-rank KV exchange; matches upstream arithmetic bit-for-bit (`AF_STRICT_SUMS=1` reference). |

### Composable Modifiers (work with any profile)
- **`--derisk` (`AF_DERISK=1`):** Downloads and boots [`Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw`](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw) (and `--derisk --download` automatically builds its missing `nc_pca256.bin` sidecar with `tools/af_pca.py` and syncs to the worker Spark).
- **`--weight-overlay <path>` (`AF_WEIGHT_OVERLAY`):** Mounts a zero-copy `.safetensors` weight overlay (file or directory) read-only on both ranks.
- **`AF_KV_ATTIC=1` (opt-in in `local.sh` on `spark-attic` hosts):** Adds `+1.67 GiB/rank` net early RAM to admit up to `160` Tier A `FQ3P5` decode matrices (subject to free memory; measured `52.2` C1 / `110.8` C4 / `170.6` C8), or pair with `AF_OWNER_FFN=1 AF_QP_LOCAL_FFN=1 AF_CHUNK=26624 AF_ALLOW_BIG_CHUNK=1 AF_RESERVE_GIB=4` for **`4,096.6` (32K) / `4,002.5` (128K)** cold prefill.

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
- **Sampled Token Sanity:** `0/1,024` (C1), `0/4,096` (C4), `1/6,144` (C8) — all within 3 sigma.
- **600K Long-Context Pool Proof (`fill-a`):** `long/600000` passed `4/4` codes (`600,125` prompt tokens, `2,408,448` active KV tokens across 8 clients, `3.59 / 4.64 GiB` lowest free RAM).
- **Honest `DECODE_NUM` note:** `AF_DECODE_FQ3P5_SHADOW=1` and `AF_QP_SMQA=1` are non-bit-exact (`exact: 1/2` vs `sprint` in `checks`; in attic `fq3p5-clean`, `exact/2049` differed at output token 22 and `score/16384@3` differed at `139/16,383` positions where both controls agreed). Use `quality` or `turbo` if you want exact FQ5 weights everywhere.

### Memory Capacity & Unified RAM Headroom
![Shared FP8 KV Pool and Free RAM Headroom](images/kv_memory_headroom.png)

---

## Comparisons & 2x DGX Spark Ecosystem Benchmarks

This section is the single place where ArcFlash `v0.9.0-beta` is compared directly against upstream `MiaAI-Lab/NemoChonk-Engine` and published 2x DGX Spark community stacks.

- **Solid bars** below are **paired, same-hardware ABBA measurements** run on our exact 2x DGX Sparks (`h2h-20261229-231549` vs freshly compiled stock **`MiaAI-Lab/NemoChonk-Engine@0febf4b`** from Dec 29, 2026 — including Mia's PR `#72` M=128 MoE prefill, `#60`, `#63`, `#52`, and `#77` — and `h2h8-20261229-211650` at 8 slots).
- **Hatched bars** are **self-reported published 2x DGX Spark numbers** from sibling projects (different prompts, frameworks, and quant formats; explicitly noted so readers never confuse cross-harness numbers with paired runs).

![2x DGX Spark Ecosystem Comparison](images/competition_comparison.png)

### Paired Same-Hardware Summary (`Mia 0febf4b` vs `ArcFlash v0.9.0-beta`)

| Metric | Stock Mia `0febf4b` *(Dec 29, 1.64M KV)* | **ArcFlash `max` Portable** *(4.19M KV, `ATTIC=0`)* | **ArcFlash + `spark-attic`** *(`AF_KV_ATTIC=1`)* | Portable vs Mia `0febf4b` |
|---|---:|---:|---:|---:|
| **32K cold prefill** (`h2h`) | `3,263.0 tok/s` | **`3,985.6 tok/s`** | **`4,096.6 tok/s`** *(26K + `OWNER`)* | **`+22.1% WIN`** (`0.0%` spread) |
| **128K cold prefill** (`h2h`) | `3,137.6 tok/s` | **`3,842.6 tok/s`** | **`4,002.5 tok/s`** *(26K + `OWNER`)* | **`+22.5% WIN`** (`0.0%` spread) |
| **C1 decode (`tok_s` / `whole`)** | `44.6` / `42.7` | `46.6` / `44.5` *(noisy)* | **`52.2` / `49.6`** *(peak `58.0`)* | `+5.1%` *(attic `+17.0%`)* |
| **C4 active `tok_s`** (`h2h`) | `102.2 tok/s` | **`108.3 tok/s`** *(peak `112.5`)* | **`110.8 tok/s`** *(peak `121.7`)* | **`+5.9% WIN`** |
| **C4 `whole_tok_s`** (`h2h`) | `76.7 tok/s` | **`97.9 tok/s`** *(peak `101.3`)* | **`98.7 tok/s`** | **`+27.4% WIN`** |
| **C4 last-client TTFT** (`h2h`) | `9.09 s` *(4.71 s spread)* | **`1.53 s`** *(**`7.3 ms` lockstep!**)* | `~1.5 s` | **`5.9x` faster** |
| **C8 `whole_tok_s`** (`h2h8`, 8 slots) | `94.6 tok/s` *(0 overlaps)* | **`136.3 tok/s`** *(active `159.5`)* | **`138.5 tok/s`** *(active `170.6`)* | **`+44.0% WIN`** |
| **C8 last-client TTFT** (`h2h8`) | `23.94 s` | **`2.77 s`** | `~2.8 s` | **`8.7x` faster** |
| **C8+system `whole_tok_s`** (`h2h8`) | `56.7 tok/s` *(0 overlaps)* | **`107.4 tok/s`** *(active `157.0`)* | — | **`+89.4% WIN`** |
| **Shared FP8 KV Pool** | `1.64M` tok (`4` slots) | **`4.19M` tok (`8` slots)** | **`4.19M` tok (`8` slots)** | **`2.56x` capacity** |
| **Lowest Free RAM (R0 / R1)** | `7.81 / 5.42 GiB` | **`3.93 / 4.71 GiB`** | `3.93 / 4.32`–`4.01 / 4.76 GiB` | `>= 3.93 GiB` free |

### Cold Prefill Progression, Multi-Client Delivery, Smoothness & Roofline

![Cold Prefill Throughput and 128K Climb](images/cold_prefill.png)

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
