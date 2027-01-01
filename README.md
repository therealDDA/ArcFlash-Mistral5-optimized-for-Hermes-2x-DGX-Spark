# ArcFlash Mistral 5 Flash Optimized for Hermes (2x DGX Spark)

A **2x NVIDIA DGX Spark (GB10, `sm_121a`, TP=2 over 200G CX7 RoCE v2)** serving recipe for **Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw`)** tuned for multi-profile **Hermes** agent fleets: **`4,194,304`-token (`4.19M`) shared pure FP8 KV pool**, **`8` concurrent slots**, **`24` RAM-only prefix caches (`AF_SESSION_DISK=0`)**, streamed Pixtral vision, exact server-side `thinking_budget`, and SparkDash token-spec Prometheus metrics.

This repository is a Hermes-focused derivative of [wojo/ArcFlash-Mistral5-4M-2x-Spark](https://github.com/wojo/ArcFlash-Mistral5-4M-2x-Spark) (`v1.2`, commit `8ecebae4447c`, Apache License 2.0), which itself builds on [MiaAI-Lab/NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine) (Apache License 2.0). See [NOTICE](NOTICE), [CREDITS.md](CREDITS.md), [LICENSE](LICENSE), and the full upstream benchmark deep-dive preserved in [docs/UPSTREAM_ARCFLASH_README.md](docs/UPSTREAM_ARCFLASH_README.md).

**Companion single-Spark Nano repo (for auxiliary helpers, compression, and fast profiles):**
[therealDDA/NemoChonk-Nano-optimized-for-Hermes-1x-DGX-Spark](https://github.com/therealDDA/NemoChonk-Nano-optimized-for-Hermes-1x-DGX-Spark)

![ArcFlash v1.2 Scorecard](images/scorecard.png)

---

## What Changed for Hermes (vs Stock ArcFlash `v1.2`)

- **Two Hermes-tuned presets (`arcflash/presets/`):**
  - **`hermes` (Recommended flagship):** Inherits `max` (`4.19M` pure FP8 split KV, `8` slots, streamed Pixtral vision, exact 5-bit prefill, budgeted `FQ3P5` decode shadows) and raises RAM prefix checkpoints to **`AF_PREFIX_ENTRIES=24`**, pins **`AF_SESSION_DISK=0`** (strictly RAM-only prefix cache; zero conversation or tool text written to Spark NVMe), and holds **`AF_RESERVE_GIB=5`** headroom.
  - **`hermes_exact` (10-second exact 5-bit switch):** Inherits `agents` (exact 5-bit prefill and decode everywhere, zero `FQ3P5` decode shadows, `4.19M` FP8 KV, `8` slots, `24` prefix checkpoints) with **`AF_SESSION_DISK=0`**. Switch between `hermes` and `hermes_exact` in ~10 seconds with no rebuild via `arcflash/switch.sh hermes_exact`.
- **Ready-to-copy Hermes launcher template ([`arcflash/local.sh.hermes.example`](arcflash/local.sh.hermes.example)):** Preconfigured for `AF_DERISK=1`, stable Hermes model ID (`AF_MODEL_NAME="NemoChonk-Flash-422B-Derisked-FITQ2-3.5bpw"`), `AF_MODEL_CHECK=0`, `AF_DROP_CACHES=0` (safe when `sudo` prompts for a password), automatic local/NFS weight sharing on `:2053`, and commented one-line opt-in for `spark-attic` (`AF_KV_ATTIC=1`).
- **SparkDash Prometheus `/metrics` fix (`server/http_server.py`):** Updates `vllm:prefix_cache_hits_total` and `vllm:prefix_cache_queries_total` to export cached and queried prompt **token counts** (vLLM Prometheus specification) instead of request counts, so SparkDash and Grafana dashboards report true token-level prefix cache hit rates.
- **Hermes fleet guide & prompt discipline ([`hermes/SOUL_TOOL_DISCIPLINE.md`](hermes/SOUL_TOOL_DISCIPLINE.md)):** Tested `config.yaml` provider setup, per-profile `thinking_budget` tiers, and concise `SOUL.md` / `USER.md` rules that curb over-eager parallel tool fan-out.

---

## Choose Your Preset (Same Engine, Port `8888`, 10-Second Switch)

| Preset | Shared FP8 KV Pool | Slots | Prefix Cache | Vision | Numerics | Best For |
|---|---:|---:|---|---|---|---|
| **`hermes`** *(recommended)* | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | `24` RAM-only (`AF_SESSION_DISK=0`) | Streamed | Exact FQ5 prefill, budgeted `FQ3P5` decode shadows | Multi-profile Hermes fleets wanting peak speed, multi-turn prefix reuse, and zero NVMe session writes |
| **`hermes_exact`** | **`4,194,304`** (`AF_KV_SPLIT=2`) | `8` | `24` RAM-only (`AF_SESSION_DISK=0`) | Streamed | **Exact FQ5 everywhere** | Strict exact 5-bit decode everywhere with 24 RAM-only Hermes prefix caches |
| `max` | `4,194,304` (`AF_KV_SPLIT=2`) | `8` | `16` RAM | Streamed | Exact FQ5 prefill, budgeted `FQ3P5` decode shadows | Upstream flagship benchmark preset |
| `agents` | `4,194,304` (`AF_KV_SPLIT=2`) | `8` | `24` RAM | Streamed | **Exact FQ5 everywhere** | Upstream multi-agent preset |
| `turbo` | `4,194,304` (`AF_KV_SPLIT=2`) | `8` | `16` RAM | Streamed | **Exact FQ5 everywhere** | Upstream default daily driver |
| `quality` | `4,194,304` (`AF_KV_SPLIT=2`) | `8` | `16` RAM | Streamed | **Strict exact FQ5** | Refuses token-changing switches beyond split KV |
| `sprint` | `1,638,400` (`AF_KV_SPLIT=0`) | `8` | `16` RAM | Resident | **Bit-exact baseline** | No cross-rank KV exchange |

> **Precision transparency:** All prefill paths in every preset run exact 5-bit (`FQ5`) weights and pure FP8 KV (no 4-bit KV shortcuts, all 10 of 512 routed experts active). Only `hermes` and `max` enable `AF_DECODE_FQ3P5_SHADOW=1` (decode-only 3.5-bit WHT dense shadows admitted symmetrically within the memory budget for faster decode). Switch to `hermes_exact` anytime with `arcflash/switch.sh hermes_exact` for exact 5-bit decode everywhere. See [arcflash/guide/PRESETS.md](arcflash/guide/PRESETS.md) for the complete switch breakdown.

---

## Quick Start (2x DGX Spark, GB10 `sm_121a`)

Requirements:
- Two NVIDIA DGX Sparks (GB10, CUDA 13) connected by 200G CX7 RoCE v2 (dual rail recommended, single rail supported via `AF_RAILS=1`), passwordless SSH from Rank 0 to Rank 1, and Docker access on both nodes.
- About `175 GiB` free disk on Rank 0 for the Derisked FITQ2 3.5 bpw weights (Rank 1 can read the exact same folder read-only over CX7 NFS on `:2053` with zero duplication).
- Python 3 with `numpy`, `pillow`, and `mistral-common[opencv]` on Rank 0 (for `server/http_server.py`).
- Optional: [`spark-attic`](https://github.com/bertholomus/spark-attic) installed on both Sparks adds `+2,044 MiB/rank` of display carveout RAM (`AF_KV_ATTIC=1`).

### 1. Clone on Rank 0 (Head Spark)

```bash
git clone https://github.com/therealDDA/ArcFlash-Mistral5-optimized-for-Hermes-2x-DGX-Spark.git
cd ArcFlash-Mistral5-optimized-for-Hermes-2x-DGX-Spark
```

### 2. Download Derisked Weights & Generate `nc_pca256.bin` (Once)

```bash
# Downloads Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw (~170 GiB)
# and automatically builds the 35 MiB nc_pca256.bin MTP draft sidecar:
arcflash/download.sh --derisk
```

If you already have the Derisked weights on disk without `nc_pca256.bin`, generate the sidecar once:

```bash
python3 -IB tools/af_pca.py \
  --model-dir "$HOME/models/hf/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw" \
  --out "$HOME/models/hf/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw/nc_pca256.bin" \
  --rank 256
```

### 3. Configure `arcflash/local.sh`

```bash
cp arcflash/local.sh.hermes.example arcflash/local.sh
# Edit AF_WORKER (and uncomment AF_KV_ATTIC=1 if spark-attic is running on both Sparks)
arcflash/config.sh
```

### 4. Build the `sm_121a` Engine & Runtime Image (Once)

```bash
arcflash/build.sh
```

### 5. Preflight Check & Launch

```bash
# Verify dual-rail RoCE, weights/NFS, image, engine hash, memory plan, and tokenizer:
./start-arcflash.sh --check

# Ship to Rank 1, start NFS if needed, boot TP=2 with the hermes preset, and run smoke checks:
./start-arcflash.sh hermes
```

### 6. Day-2 Operations

```bash
# Check cluster status, free RAM, and rank digest parity:
arcflash/status.sh
python3 arcflash/fleet-doctor.py

# Switch to exact 5-bit decode everywhere (~10s, no rebuild):
arcflash/switch.sh hermes_exact

# Switch back to flagship hermes preset:
arcflash/switch.sh hermes

# Clean stop (both ranks):
./stop-arcflash.sh
```

### 7. Smoke Test (with `thinking_budget`)

```bash
curl -fsS http://127.0.0.1:8888/health
curl -fsS http://127.0.0.1:8888/v1/models
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "NemoChonk-Flash-422B-Derisked-FITQ2-3.5bpw",
    "messages": [{"role": "user", "content": "Reply with OK only."}],
    "thinking_budget": 64,
    "max_tokens": 128
  }'
```

---

## Verified 2x DGX Spark Measurements

Measured live on 2x NVIDIA DGX Spark (GB10, dual-rail 200G CX7 RoCE v2 MTU 9000, `spark-attic v0.1.9` active with `2,044 MiB` loan per rank, Derisked FITQ2 3.5 bpw weights streamed over CX7 NFS `:2053`, `hermes` preset parameters: `max` + `AF_PREFIX_ENTRIES=24` + `AF_SESSION_DISK=0` + `AF_RESERVE_GIB=5`):

| Check | Measured Result |
|---|---|
| Shared FP8 KV pool / slots / native context | `4,194,304` tokens (`4.19M`), `8` slots, `1,048,576` max seq len |
| Prefix cache LRU | `24` entries in RAM (`677.6 MiB`), `0` bytes written to NVMe (`AF_SESSION_DISK=0`) |
| Vision | Streamed Pixtral vision (`vision: true`), built-in image smoke test PASS |
| Free RAM at ready (Rank 0 / Rank 1) | **`4.7 GiB` / `5.0 - 5.2 GiB`** (well above the `3.0 GiB` floor, `0` OOM kills) |
| Built-in smoke checks | `text`, `needle` (4,323 tok), `cache` (4,323/4,323 reused), `chat`, `image` all **PASS** |
| Multi-turn Hermes chat probe (Turn 2) | **`97.6%` cross-turn prefix reuse** (`1,061/1,087` prompt tokens), **`71.4%` MTP acceptance** after cache resume (`+75/+105`), `~60.6 tok/s` end-to-end |
| Hard `thinking_budget: 32` probe | Closed `[/THINK]` at **exact `reasoning_tokens: 32`** (`256` tokens in `4.51 s`, `~56.8 tok/s` end-to-end) |
| SparkDash `/metrics` | `vllm:prefix_cache_hits_total` reports cached token count matching `nemochonk_prompt_tokens_cached_total` |

For full upstream `ArcFlash v1.2` benchmark matrices (SparkModelBench Protocol 6: `95.5` SparkIndex 2.3, `3,965 tok/s` 32K / `3,853 tok/s` 128K cold prefill, `7.48M tok/s` warm replay; ReceiptBench `0.4.1`: `46/46 PASS`, `99.0 / 91.0` Tool-Eval Hard, `159.7 tok/s` C8), see [docs/UPSTREAM_ARCFLASH_README.md](docs/UPSTREAM_ARCFLASH_README.md).

---

## Hermes Configuration Guide

### Provider Block (`~/.hermes/config.yaml`)

```yaml
model:
  default: NemoChonk-Flash-422B-Derisked-FITQ2-3.5bpw
  base_url: http://<spark-head-ip>:8888/v1
  provider: custom
  api_key: ''
  supports_vision: true
  context_length: 131072

custom_providers:
  - name: NemoChonk-Flash-422B-Derisked-FITQ2-3.5bpw (2x Spark ArcFlash)
    base_url: http://<spark-head-ip>:8888/v1
    model: NemoChonk-Flash-422B-Derisked-FITQ2-3.5bpw
    extra_body:
      thinking_budget: 4096
    models:
      NemoChonk-Flash-422B-Derisked-FITQ2-3.5bpw:
        context_length: 1048576
        supports_vision: true
        prompt_caching: false
        reasoning_efforts:
          - none
          - low
          - high
          - max
```

### Multi-Profile Hermes Best Practices

1. **Keep per-profile `context_length` caps realistic (`131072` - `262144`):** Even though the server supports `1M` native context and a `4.19M` KV pool, keeping per-profile context limits at `131K` (general profiles) and `262K` (deep coding/research) ensures all 8 concurrent slots can stay active simultaneously without crowding each other out.
2. **Set `extra_body.thinking_budget` per profile:** Use `4096` for interactive chat profiles, `6144` - `8192` for ops/domain profiles, and `12288` - `16384` for deep coding/architecture profiles. ArcFlash closes `[/THINK]` cleanly at the exact budget and emits the answer.
3. **Keep `prompt_caching: false` in Hermes config:** ArcFlash handles cross-turn prefix KV reuse transparently inside the engine (`24` RAM LRU checkpoints); Hermes does not need Anthropic-style `cache_control` headers on this OpenAI endpoint.
4. **Offload `auxiliary.*` helpers to a 3rd Spark running Nano (optional):** Pair this 2x Spark Flash server with [NemoChonk-Nano-optimized-for-Hermes-1x-DGX-Spark](https://github.com/therealDDA/NemoChonk-Nano-optimized-for-Hermes-1x-DGX-Spark) for fast `auxiliary.compression`, `auxiliary.vision`, `auxiliary.approval`, and `fallback_providers`, keeping all 8 Flash slots free for primary agent turns.
5. **Add concise tool-discipline rules in `SOUL.md`:** See [hermes/SOUL_TOOL_DISCIPLINE.md](hermes/SOUL_TOOL_DISCIPLINE.md) for copy-pasteable `SOUL.md` and `USER.md` snippets that keep Mistral 5 Flash crisp on short questions.
6. **Keep `AF_SESSION_DISK=0` for sensitive workloads:** Both `hermes` and `hermes_exact` keep prefix caches strictly in RAM so private conversations, emails, and tool outputs are never written unencrypted to Spark NVMe.

---

## Upstream Guides & Testing

- Full upstream ArcFlash `v1.2` README & benchmark scorecards: [docs/UPSTREAM_ARCFLASH_README.md](docs/UPSTREAM_ARCFLASH_README.md)
- AI-agent installation checklist: [AGENTS.md](AGENTS.md)
- Preset internals & memory planning: [arcflash/guide/PRESETS.md](arcflash/guide/PRESETS.md)
- Operations, `spark-attic`, and swap guide: [arcflash/guide/CLUSTER_DAY.md](arcflash/guide/CLUSTER_DAY.md)

Run the configuration, preset, guide, attribution, and privacy test suite:

```bash
python3 -m unittest discover -s arcflash/tests -p 'test_config.py' -v
python3 -m unittest discover -s arcflash/tests -p 'test_guide.py' -v
```

---

## Credits, Attribution & License

This repository builds directly on an extraordinary amount of open-source Blackwell and DGX Spark engineering. Full credit belongs to the upstream authors:

| Contributor / Project | Contribution |
|---|---|
| **Robert Wojciechowski ([@wojo](https://github.com/wojo) / [@rwojo on X](https://x.com/rwojo))** | Upstream [`wojo/ArcFlash-Mistral5-4M-2x-Spark`](https://github.com/wojo/ArcFlash-Mistral5-4M-2x-Spark) (`v1.2`, commit `8ecebae4447c`) and [`wojo/ArcFlash-DSV41-1214-4M-2x-Spark`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark): the `4.19M` FP8 split-KV engine, Blackwell `sm_121a` CUDA kernels and switches, launcher/preset/watchdog framework, and official SparkModelBench & ReceiptBench verification |
| **[MiaAI-Lab](https://github.com/MiaAI-Lab)** | [`MiaAI-Lab/NemoChonk-Engine`](https://github.com/MiaAI-Lab/NemoChonk-Engine) (base engine, CUDA kernels, RDMA collectives, HTTP server, launchers), [`NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw`](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw) & Preview FITQ2 checkpoints, and [`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (`memguard`, `memavail`, `fleet-doctor`, with locale fix by `krunkosaurus`) |
| **[Morrowmake](https://github.com/Morrowmake/fitq)** | FITQ 3.5-bit trellis quantization format, codebooks, and encoder/decoder design |
| **[bertholomus](https://github.com/bertholomus/spark-attic)** | [`spark-attic`](https://github.com/bertholomus/spark-attic) GB10 display-carveout VMM memory loan (`+2,044 MiB/rank` with `AF_KV_ATTIC=1`) |
| **[Mistral AI](https://mistral.ai/)** | Mistral 5 Flash (`NemoChonk-Flash-422B-A24B`), Tekken v15 tokenizer, and `mistral-common` |
| **Ash Hart & [TensorFold](https://github.com/ashhart/TensorFold) contributors** | Roofline multi-stream draft-depth allocator design |
| **[PlusTen-AI](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2)** | Rank-split KV ownership by position bit (`AF_KV_SPLIT=2`), knob digest, and stall watch concepts |
| **Andy Shu ([Picom-code](https://github.com/Picom-code/pico-dgx-ds4)) & `@njs-io`** | `hang-capture.sh` (MIT License, see [licenses/LICENSE.pico-dgx-ds4](licenses/LICENSE.pico-dgx-ds4)) |
| **`NemoChonk-Engine` community contributors** | PRs, fixes, and GB10 research from `DevRico003`, `MiaDash Agent`, `ai-ag2026`, `Alexbob0`, `patrykorwat`, `rami-dabain`, `csillag`, `rolliejg`, `KaguyaGames`, `hackenschere`, `Nipale-ai`, `goinghaywire`, `JimHouston`, `florissmit10`, `mrexodia`, `ericlewis` (`spark-nemochonk`), and `palmsnipe` (full per-PR attribution in [CREDITS.md](CREDITS.md)) |
| **Nous Research (`Hermes Agent`)** | Multi-profile Hermes agent framework targeted by this derivative |
| **[therealDDA](https://github.com/therealDDA)** | Multi-profile Hermes presets (`hermes`, `hermes_exact`), [`arcflash/local.sh.hermes.example`](arcflash/local.sh.hermes.example), SparkDash token-count `/metrics` patch, Hermes `config.yaml` & `SOUL.md` tool-discipline guide, and live 2x DGX Spark Derisked validation |

If you find ArcFlash useful, please star the upstream repositories too: [wojo/ArcFlash-Mistral5-4M-2x-Spark](https://github.com/wojo/ArcFlash-Mistral5-4M-2x-Spark) and [MiaAI-Lab/NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine).

### License

- **Engine, launcher, presets, and documentation:** Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE), [CREDITS.md](CREDITS.md), and [licenses/](licenses)).
- **Model weights:** Not included; downloaded separately under the Mistral 5 Ecosystem Open-Weight License.
- **Third-party runtime tools (`spark-attic`, NVIDIA CUDA base images):** Installed separately under their own licenses.
