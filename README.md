# `ArcFlash-Mistral5-4M-2x-Spark` (`v1.0.0-rc1`)

[![Follow @rwojo on X](https://img.shields.io/badge/Follow_%40rwojo_on_X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/rwojo) [![GitHub @wojo](https://img.shields.io/badge/GitHub-%40wojo-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/wojo)

> [!TIP]
> **Hello, human (and your AI agent)! 👋**
>
> If ArcFlash helps you get more out of your Sparks, I'd appreciate a ⭐ **star on this repo**. Follow [@rwojo on X](https://x.com/rwojo) or [@wojo on GitHub](https://github.com/wojo) for benchmarks, CUDA kernel experiments, and new releases.
>
> **Installing ArcFlash with an AI agent?** Point it at [AGENTS.md](AGENTS.md). The guide covers setup and verification on both Sparks, from checking ConnectX-7 RoCE and choosing a preset to building/shipping the engine and verifying the first reply. It also explains when to stop and ask you.
>
> **Agents, start there.** Your human will thank you.

**ArcFlash Edition of Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`, FITQ2 3.5 bpw) on 2x NVIDIA DGX Spark (GB10 `sm_121a`) · `4,194,304`-Token Shared FP8 KV Pool (`2.56x` Mia's 1.64M) · `8` Concurrent Slots · `1M` Native Context · Native Vision · OpenAI & Anthropic APIs · `+20.2%` Faster 128K Cold Prefill (`3,665 tok/s`, 100% PROVEN `SAME_BITS` Prefill Kernels) · `+26.2%` to `+88.4%` Multi-Client Group Delivery (`8.6x` Faster C8 Last-Client TTFT)**

![ArcFlash Mistral 5 Flash Scorecard](images/scorecard.png)

> ### Our Goal & Quality-First Ethos
> **Push 2x NVIDIA DGX Spark (GB10) running `NemoChonk-Flash-422B-A24B-Preview` as far past upstream as honest engineering allows while keeping every single change gated behind an `AF_*` knob (`./start-arcflash.sh --neutral` restores Mia's exact upstream behavior), keeping `4,194,304` tokens of pure FP8 KV + DSA index pool (`AF_KV_SPLIT=2`), keeping active vision, and never hiding quality or latency tradeoffs.**
>
> **Visual & numerical honesty across every chart and table:** Every kernel is classified in [`include/af_knobs.def`](include/af_knobs.def) as `FIX`, `SAME_BITS` (proven bit-exact under `AF_STRICT_SUMS=1`), `PREFILL_NUM`, or `DECODE_NUM`. Charts distinguish **solid bars** (verified ABBA wins) from **hatched bars** (noisy / below ABBA threshold, pre-fix warnings, or modeled headroom estimates).
>
> **Verified Dec 28 to 29, 2026 Results (`h2h-f` `2bc2a5b75db3`, `h2h8` `12e4613f1ef4`, `checks-f` `840f3ea47c2f`):**
> - **Clean Paired `h2h-f` (47/47 symmetric `1.17 GiB` copies on every visit, 0 disturbance, 16K chunk, 4.19M pool vs Mia 1.64M / 4 slots):**
>   - **32K cold prefill:** `3,175.0 -> 3,790.8 tok/s` (**`+19.4% WIN`**, `0.2%` control spread).
>   - **128K cold prefill:** `3,049.3 -> 3,665.0 tok/s` (**`+20.2% WIN`**, `0.3%` control spread; peak `3,690.0` in `fin`), with **100% PROVEN `SAME_BITS`** prefill kernels (`AF_GDP_WY3=3 AF_GDP_WY3_RING=4`, `AF_OPTC_TILE=8`, `AF_SMQA_V3=2 AF_SMQA_SEG=16`, `AF_DSA_KHOIST=1`, `AF_DSA_LDSM=1`, `AF_DSA_PIPE=3`, `AF_A8_SUM16=1`).
>   - **C4 end-to-end group delivery (`whole_tok_s`):** `77.1 -> 97.3 tok/s` (**`+26.2% WIN`**), cutting last-client TTFT **`5.8x`** (`9.03 -> 1.55 s`) and lifting 4-writer overlap from `35.2%` to `84.1%` of elapsed time.
>   - **C1 & C4 simultaneous decode:** `43.5 -> 48.3` (`+11.0%`) and `103.5 -> 108.2` (`+4.6%`), both inside ABBA noise bounds due to sampled speculative copy-hit variance (honestly reported as `NOISY`).
> - **Paired 8-Client `h2h8` (`12e4613f1ef4`, 8 slots both sides):**
>   - **C8 `whole_tok_s`:** `93.4 -> 135.6 tok/s` (**`+45.1% WIN`**, last-client TTFT `24.20 -> 2.81 s`, **`8.6x` faster**; simultaneous 8-writer decode `154.0 tok/s` vs `0` valid overlaps on Mia).
>   - **C8+system `whole_tok_s`:** `56.2 -> 105.9 tok/s` (**`+88.4% WIN`**, last-client TTFT `27.37 -> 6.12 s`, **`4.5x` faster**; simultaneous `152.1 tok/s`).
>   - *Caveats:* `h2h8` flagged `OPEN` because Mia's control visit 3 drifted `47/43` copies; median per-writer streaming speed is lower (`18.8` vs `21.3 tok/s`) because all 8 clients stream concurrently rather than finishing serially.
> - **Quality, Bit-Exactness & Long-Context Proof:**
>   - **`strict-k` / `strict-p` / `strict-f`:** 15/15 `SAME_BITS` prefill & trunk arms **PROVEN bit-exact (0 diffs)** under `AF_STRICT_SUMS=1`.
>   - **`checks-f` (`840f3ea47c2f`):** `8/8` needles (`32K`/`128K`), `score/65536` `-0.000312` nats/tok, `score/16384@3` `-0.001045` nats/tok (both lower loss than control), `agree/1` `97.66%` / `agree/8` `96.83%`, **`0/11,264` forbidden sampled tokens**, **`236/236` crosstalk**, `paused/131072` `-0.000150` nats/tok.
>   - **`fill-a` (`2bc2a5b75db3`):** `long/600000` passed `4/4` codes (`600,125` prompt tokens, `2,408,448` KV tokens across 8 clients, `3.59 / 4.64 GiB` lowest free RAM).

---

### Standing on Giant Shoulders (Upstream Engine & Credits)

This repository is built directly on **[`MiaAI-Lab/NemoChonk-Engine`](https://github.com/MiaAI-Lab/NemoChonk-Engine)** (`8300e537`, Apache-2.0) by **MiaAI-Lab**, which built the bare-metal C++17 / C11 / CUDA 13 engine, FITQ2 3.5 bpw kernels, RoCE v2 collectives, Pixtral vision stack, and HTTP/Tekken server from scratch (`98.7%` of Mia's original engine lines remain untouched behind `AF_*` knobs; Mia's original upstream README is preserved verbatim at [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md)).

Additional key foundations & community ideas (full attribution in [`CREDITS.md`](CREDITS.md) and [`NOTICE`](NOTICE)):
- **[`Mistral AI`](https://mistral.ai/):** `NemoChonk-Flash-422B-A24B-Preview` & `mistral_common`.
- **[`Morrowmake/fitq`](https://github.com/Morrowmake/fitq):** FITQ 3.5-bit weight format.
- **[`PlusTen-AI/Mistral-5-Flash-TP2`](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2):** Position-bit-8 split KV concept (`AF_KV_SPLIT=2`) and rank digest/stall checks.
- **[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold):** Roofline draft-depth allocation concepts.
- **Community PRs & sibling Spark work:** `MiaDash Agent` (`#42`), `Alexbob0` (`#51`), `csillag` (`#55`-`#57`), `rolliejg` (`#60`), `ericlewis/spark-nemochonk`, `palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks`, `Picom-code/pico-dgx-ds4` (`@njs-io` hang capture), and [`wojo/ArcFlash-DSV41-1214-4M-2x-Spark`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark) (presets, switch, fleet doctor, systemd supervisor).

---

## Built-In Presets (`arcflash/switch.sh <preset>`)

Every change is gated in [`include/af_knobs.def`](include/af_knobs.def), and `./start-arcflash.sh --neutral` disables every ArcFlash knob at once. Full details in [`arcflash/guide/PRESETS.md`](arcflash/guide/PRESETS.md).

| Preset | Shared FP8 KV Pool | Slots | Vision | Status & Best For |
|---|---:|---:|---|---|
| **`max`** | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Streamed (`stream`) | **Fastest measured preset** (`3,665` 128K, `97.3` C4 whole, `135.6` C8 whole, `>= 3.01 GiB` free across all runs). Includes `PREFILL_NUM`/`DECODE_NUM` scheduling & decode knobs; all prefill kernels are `PROVEN SAME_BITS`. |
| **`turbo`** *(default)* | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Resident | Large pool without `max` speed switches. **Known issue:** pre-fix `turbo` dipped to `2.0 GiB` free RAM (below our `3.0 GiB` floor) until `max` memory knobs (`AF_VISION_RESIDENCY=stream` + arena) are ported in. |
| **`agents`** | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Resident | Multi-agent workflows sharing long prefixes (more prefix checkpoints in memory). |
| **`quality`** | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | Resident | Refuses every switch that can alter a token beyond split KV. |
| **`sprint`** | `1,638,400` (replicated) | `4` | Resident | No split-KV exchange; used as the baseline for `AF_STRICT_SUMS=1` bit-exactness proofs. |
| **`upstream`** | `1,638,400` (replicated) | `4` | Resident | Mia's exact upstream settings for paired A/B comparisons. |

---

## Verified Benchmark Results (2x GX10 DGX Spark, TP=2)

### 1. Cold Prefill Throughput & Overnight 128K Climb (`+20.2%`, `3,049 -> 3,665 tok/s`)
![Cold Prefill Throughput and Overnight 128K Climb](images/cold_prefill.png)

### 2. Multi-Client Group Delivery (`+26.2%` to `+88.4%`) & Last-Client TTFT (`4.5x` to `8.6x` Faster)
![Multi-Client Group Delivery and Last-Client TTFT](images/group_delivery_ttft.png)

### 3. Shared FP8 KV Pool (`4.19M`, `2.56x`) & Unified Memory Headroom
![Shared FP8 KV Pool and Free RAM Headroom](images/kv_memory_headroom.png)

### 4. Quality, Likelihood & Bit-Exactness Verification (`checks-f` + `strict-k`/`p`/`f`)
![Quality Verification NLL and Agreement](images/quality_verification.png)

### 5. Head-to-Head Summary Table (`h2h-f` `2bc2a5b75db3` & `h2h8` `12e4613f1ef4`)

| Metric | Mia `upstream` | ArcFlash `max` | Change | Verdict / Notes |
|---|---:|---:|---:|---|
| **32K cold prefill** (`h2h-f`) | `3,175.0 tok/s` | **`3,790.8 tok/s`** | **`+19.4%`** | **WIN** (`0.2%` spread, `47/47` copies, `SAME_BITS`) |
| **128K cold prefill** (`h2h-f`) | `3,049.3 tok/s` | **`3,665.0 tok/s`** | **`+20.2%`** | **WIN** (`0.3%` spread, peak `3,690` in `fin`, `SAME_BITS`) |
| **C4 `whole_tok_s`** (`h2h-f`) | `77.1 tok/s` | **`97.3 tok/s`** | **`+26.2%`** | **WIN** (last TTFT `9.03 -> 1.55 s`, overlap `35.2% -> 84.1%`) |
| **C1 simultaneous / `whole`** (`h2h-f`) | `43.5` / `41.6` | `48.3` / `46.1` | `+11.0%` / `+10.6%` | `NOISY` (sampled copy-hit variance; floor `17.2%`) |
| **C4 simultaneous `tok_s`** (`h2h-f`) | `103.5 tok/s` | `108.2 tok/s` | `+4.6%` | `NOISY` (floor `12.8%`; p95 gap `114.8 -> 93.7 ms`) |
| **C8 `whole_tok_s`** (`h2h8`, 8 slots) | `93.4 tok/s` | **`135.6 tok/s`** | **`+45.1%`** | **WIN** (last TTFT `24.20 -> 2.81 s`; simult. `154.0` vs Mia n/a) |
| **C8+system `whole_tok_s`** (`h2h8`, 8 slots) | `56.2 tok/s` | **`105.9 tok/s`** | **`+88.4%`** | **WIN** (last TTFT `27.37 -> 6.12 s`; simult. `152.1` vs Mia n/a) |
| **Shared FP8 KV Pool** | `1.64M` tok (`4` slots) | **`4.19M` tok (`8` slots)** | **`2.56x`** | `16.76 GiB/rank` split; `fill-a` verified `2.41M` active KV (`57%`) |
| **Lowest Free RAM (R0 / R1)** | `7.71 / 5.53 GiB` | **`4.30 / 4.97 GiB`** (`h2h-f`) | `>= 3.01 GiB` | `3.59/4.64` in `fill-a` 600K; `3.01` min in `checks-f` |

### 6. Where We Can Push Next (`feat/v2-stage` & Roofline Headroom)
![Measured vs Staged and Frontier Roofline](images/decode_headroom.png)

Full per-visit tables, conditions, and open points live in [`arcflash/guide/RESULTS.md`](arcflash/guide/RESULTS.md) and [`TODO.md`](TODO.md).

---

## Quick Start (2x DGX Spark)

Requires two NVIDIA DGX Sparks (or GB10 hosts) cabled over dual-port ConnectX-7 200 GbE RoCE v2, Docker with NVIDIA runtime on both, passwordless SSH from rank 0 to rank 1, and the `Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2` weights (~170 GiB). See [`arcflash/guide/INSTALL.md`](arcflash/guide/INSTALL.md) for full details.

```bash
# On the head Spark (rank 0)
git clone https://github.com/wojo/ArcFlash-Mistral5-4M-2x-Spark.git
cd ArcFlash-Mistral5-4M-2x-Spark

cp arcflash/local.sh.example arcflash/local.sh   # fill in AF_WORKER and AF_MODEL_DIR
arcflash/build.sh                                # builds sm_121a engine + runtime image
arcflash/ship.sh                                 # syncs engine + image to rank 1
./start-arcflash.sh --check                      # read-only preflight on both ranks
./start-arcflash.sh AF_PROFILE=max               # starts TP=2 API on port 8888
```

Day-to-day operations:

```bash
arcflash/status.sh                               # ranks, free RAM, engine digest, HTTP health
arcflash/fleet-doctor.py                         # hardware, RoCE, and pair parity check
arcflash/switch.sh max                           # switch preset cleanly
arcflash/swap.sh status                          # share port 8888 with DeepSeek-V4.1 ArcFlash
./stop-arcflash.sh                               # cleanly stop both ranks
```

---

## Documentation Index

| Document | Scope |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Step-by-step AI agent setup, preflight, preset choice, and verification runbook |
| [`arcflash/guide/RESULTS.md`](arcflash/guide/RESULTS.md) | Complete overnight benchmark tables, methodology, and open caveats |
| [`arcflash/guide/PRESETS.md`](arcflash/guide/PRESETS.md) | Every preset, knob override, and single-knob A/B recipe |
| [`arcflash/guide/INSTALL.md`](arcflash/guide/INSTALL.md) | Cabling, weights (~170 GiB), local/remote builds, systemd, model swapping |
| [`arcflash/guide/FIRST_DAY.md`](arcflash/guide/FIRST_DAY.md) | Hardware qualification sequence for a new engine build |
| [`arcflash/guide/CLUSTER_DAY.md`](arcflash/guide/CLUSTER_DAY.md) | Benchmarking on a shared Spark cluster, gates, and safe handback |
| [`arcflash/guide/TROUBLESHOOTING.md`](arcflash/guide/TROUBLESHOOTING.md) | Exit codes, common failures, and hang capture |
| [`TODO.md`](TODO.md) | Staged `feat/v2-stage` candidates, upstream PR ports, DS 4.1 transfers, and pruned dead ends |
| [`CHANGELOG.md`](CHANGELOG.md) | Release history (ArcFlash + preserved upstream MiaAI-Lab changelog) |
| [`CREDITS.md`](CREDITS.md), [`NOTICE`](NOTICE) | Upstream attribution and Apache-2.0 legal notices |
| [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) | MiaAI-Lab's original `NemoChonk-Engine` documentation (preserved verbatim) |

---

## License

Apache License 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Model weights are not part of this repository and are governed by the Mistral 5 Ecosystem Open-Weight License.
