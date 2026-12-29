# Changelog

All notable changes to **`ArcFlash-Mistral5-4M-2x-Spark`** (and upstream **NemoChonk-Engine**) are documented in this file.

## 2026-12-29 (`ArcFlash v0.9.0-beta`)

Major Blackwell (`sm_121a`) prefill, decode, memory-arena, and launcher release for **`NemoChonk-Flash-422B-A24B` (FITQ2 3.5 bpw)** on **2x NVIDIA DGX Spark (TP=2 RoCE v2)** (`710` commits, `+97,177 / -1,997` lines across `503` files, `72` custom `src/af/` CUDA/C++ modules, `185` registered `AF_*` knobs, `123` automated test suites, `40` benchmark matrices).

### Verified Hardware Results (`dafb8c31d291`, `5dc57182b22c`, `4a390f7844a8`)
- **Paired `h2h` vs Stock Latest `MiaAI-Lab/NemoChonk-Engine@0febf4b` (Dec 29, 2026, `h2h-20261229-231549`, 0.0% prefill control spread, 47/47 copies both sides):**
  - **32K cold prefill:** `3,263.0 -> 3,985.6 tok/s` (**`+22.1% WIN`**, peak `3,998.6`).
  - **128K cold prefill:** `3,137.6 -> 3,842.6 tok/s` (**`+22.5% WIN`**, peak `3,858.3`).
  - **C4 active decode:** `102.2 -> 108.3 tok/s` (**`+5.9% WIN`**, peak `112.5`).
  - **C4 `whole_tok_s`:** `76.7 -> 97.9 tok/s` (**`+27.4% WIN`**, last-client TTFT `9.09 -> 1.53 s`, **`7.3 ms` lockstep spread**).
  - **Lowest Free RAM (portable `max`, `AF_RESERVE_GIB=5`):** **`3.93 / 4.71 GiB`**.
- **Paired 8-Client `h2h8` (`h2h8-20261229-211650`, 8 slots both sides):**
  - **C8 `whole_tok_s`:** `94.6 -> 136.3 tok/s` (**`+44.0% WIN`**, last TTFT `23.94 -> 2.77 s`, active `159.5 tok/s`).
  - **C8+system `whole_tok_s`:** `56.7 -> 107.4 tok/s` (**`+89.4% WIN`**, last TTFT `27.05 -> 6.06 s`, active `157.0 tok/s`).
- **Opt-In `spark-attic` (`AF_KV_ATTIC=1`, `+1.67 GiB/rank` early RAM):**
  - **Double-4K Cold Prefill (`pf4k-owner`, `AF_OWNER_FFN=1 AF_QP_LOCAL_FFN=1 AF_CHUNK=26624`):** **`4,096.6 tok/s` (32K, peak `4,109.9`) / `4,002.5 tok/s` (128K, peak `4,013.0`)**, `4.01 / 4.76 GiB` free, `99.46%` agree.
  - **`FQ3P5` Decode (`v2-wave2` `fq3p5-clean`):** **`52.2 tok/s` C1 (`+9.7% WIN`, peak `54.6`–`58.0`)**, **`110.8` C4** (peak `115.0`–`121.7`), **`170.6` C8** (peak `177.5`, `138.5` whole), `3.93 / 4.32 GiB` free.
- **Full Quality Gate (`checks-20261229-222628`, `dafb8c31d291`):** **`PASSED`** — `236/236` crosstalk (including `24/24` `8+image`), `8/8` needles, `score/65536 +0.000255`, `score/16384@3 -0.001629`, `agree/1 97.66%` / `agree/8 96.73%`, `0/1024` C1 / `0/4096` C4 / `1/6144` C8 sampled tokens, `paused/32768 -0.000735` / `paused/131072 -0.000202`, `0` OOMs.

### Added & Changed
- **Prefill Kernels & Collectives:** `AF_QP_SMQA=1`, `AF_QP_DSA_BATCH=1`, `AF_QP_SMQA_TURBO=1` (L2-segmented 32-head flash prefill, `0 B` spills), `AF_MOE_PF_TURBO=15`, `AF_WY3_PF_TURBO=1` (spill-free 40L GDP WY3 scan), and opt-in `AF_OWNER_FFN=1` + `AF_QP_LOCAL_FFN=1`.
- **Decode & Memory:** `AF_ARENA_QB_SLIM=1` (4,096-row MoE chunk-wave slimmed QB arena), `AF_DECODE_FQ3P5_SHADOW=1` (budgeted 3.5-bit WHT dense decode-only shadows), `AF_FITQ_SK2=1`, `AF_MULTI_COPY6=1`, `AF_KV_ATTIC=1` (`spark-attic` v0.1.9 VMM loan), `AF_SHADOW_RECHECK=1`, `AF_RESERVE_GIB=5` in `max.conf`, and streamed-vision memory layout shared across `turbo`/`agents`/`quality`.
- **Upstream Dec 29 Sync & Model Support:** Ported upstream PR/issue fixes `#39` (malformed forced tool-call HTTP 200), `#48` (`/health` vision), `#52` (zero-copy `--weight-overlay` safetensors loader), `#53` (quiet peer-reset close), `#61`–`#64`, `#67`–`#68`, `#71` (MTP draft-finalize WAR race barriers), and `cf68085` `#62`/`#67` fixups.
- **Launcher & Profiles:** Added one-command `arcflash/download.sh [--derisk] [--sync-worker]` (auto-builds missing `nc_pca256.bin` with `tools/af_pca.py`), `./start-arcflash.sh --derisk [--download]` (`AF_DERISK=1`), `--weight-overlay` (`AF_WEIGHT_OVERLAY`), and cleaned user profiles to the 5 ArcFlash profiles (`max`, `turbo`, `agents`, `quality`, `sprint`).
- **Release Visuals & Docs:** Standalone `README.md` with dedicated comparison section, 8 publication charts (`smoothness_stability.png`, `competition_comparison.png`), and `release_card_v090.png`.

---

## 2026-12-29 (`ArcFlash v1.0.0-rc1`)

First hardware-verified ArcFlash release for **`NemoChonk-Flash-422B-A24B-Preview` (FITQ2 3.5 bpw)** on **2x NVIDIA DGX Spark (GB10 `sm_121a`, TP=2)**, forked from `MiaAI-Lab/NemoChonk-Engine@8300e537` (`+77,842 / -1,000` lines across 611+ commits, with `98.7%` of upstream engine lines preserved untouched behind `AF_*` knobs).

### Verified Head-to-Head Results vs Mia `upstream` (`2bc2a5b75db3` & `12e4613f1ef4`)
- **Cold Prefill (`h2h-f`, clean paired ABBA, 47/47 symmetric `1.17 GiB` copies, 16K chunk, 4.19M pool):**
  - **32K:** `3,175.0 -> 3,790.8 tok/s` (**`+19.4% WIN`**, `0.2%` spread).
  - **128K:** `3,049.3 -> 3,665.0 tok/s` (**`+20.2% WIN`**, `0.3%` spread; peak `3,690.0` in `fin`).
- **Multi-Client Group Delivery & Tail Wait (`h2h-f` & `h2h8`):**
  - **C4 `whole_tok_s`:** `77.1 -> 97.3 tok/s` (**`+26.2% WIN`**), last-client TTFT `9.03 -> 1.55 s` (`5.8x` faster), 4-writer overlap `35.2% -> 84.1%`.
  - **C8 `whole_tok_s` (`h2h8`, 8 slots):** `93.4 -> 135.6 tok/s` (**`+45.1% WIN`**), last-client TTFT `24.20 -> 2.81 s` (`8.6x` faster), simultaneous `154.0 tok/s`.
  - **C8+system `whole_tok_s` (`h2h8`, 8 slots):** `56.2 -> 105.9 tok/s` (**`+88.4% WIN`**), last-client TTFT `27.37 -> 6.12 s` (`4.5x` faster), simultaneous `152.1 tok/s`.
- **Quality, Bit-Exactness & Capacity:**
  - `strict-k` / `strict-p` / `strict-f`: 15/15 `SAME_BITS` prefill/trunk arms **PROVEN bit-exact (0 diffs)** under `AF_STRICT_SUMS=1`.
  - `checks-f` (`840f3ea47c2f`): `8/8` needles, `score/65536` `-0.000312` nats/tok, `score/16384@3` `-0.001045` nats/tok, `agree/1` `97.66%` / `agree/8` `96.83%`, `0/11,264` forbidden sampled tokens, `236/236` crosstalk, `paused/131072` `-0.000150` nats/tok.
  - `fill-a` (`2bc2a5b75db3`): `long/600000` passed `4/4` codes (`2.41M` active KV tokens across 8 clients, `3.59 / 4.64 GiB` lowest free RAM).

### Added
- **4.19M Split FP8 KV Pool & Memory Architecture:** `AF_KV_SPLIT=2` (`4,194,304` tokens, `2.56x` upstream's `1.64M`, `8` slots), `AF_SCRATCH_ARENA=1`, `AF_VISION_ARENA_ALIAS=1`, `AF_VISION_RESIDENCY=stream` (`+2.25 GiB` freed on rank 1), `AF_MEM_DEBT=1`, and `tools/memplan.py`.
- **PROVEN `SAME_BITS` Prefill Kernel Stack:** 2-rank sequence-parallel trunk (`AF_TP2_SEQ_TRUNK=1`), `AF_GDP_WY3=3 AF_GDP_WY3_RING=4` (replaces `AF_GDP_SCAN_BF16` with faster exact-bit GDP conv+scan), `AF_OPTC_TILE=8` (5-bit prefill projection epilogue), `AF_SMQA_V3=2 AF_SMQA_SEG=16`, `AF_DSA_KHOIST=1`, `AF_DSA_LDSM=1`, `AF_DSA_PIPE=3`, and `AF_A8_SUM16=1`.
- **Decode & Burst Scheduler:** `AF_NODE_PRIO_TP2=2`, `AF_PCA_B8_ONEPASS=1`, `AF_DSA_WIDE8=1`, `AF_DSA_SHARED8=1`, `AF_MULTI_*` depth allocator, `AF_PF_BURST_HOLD_MS=4000`, `AF_PF_SHORT_SHARE=80`, `AF_PF_PACK=4096`, `AF_PREFILL_ORDER=1`, and `AF_TURN_CKPT_MIN=257`.
- **Knob Registry, Tooling & Benchmark Suite:** `include/af_knobs.def` (every change off by default, `--neutral` restores upstream), 14-bit `af_mode_tag`, `tools/gpuemu/` PTX emulator, `tools/tinymodel/`, `tools/generate_charts.py`, and `arcflash/` launcher, presets, `ab.py` ABBA harness, `fleet-doctor.py`, and `swap.sh`.
- **Documentation & Charts:** ArcFlash-standard `README.md`, `AGENTS.md`, `TODO.md`, 6 2x-retina PNG charts in `images/`, and preserved upstream docs in `docs/UPSTREAM_README.md`.

---

## Upstream `NemoChonk-Engine` History

## v1.04 — 2026-12-26

### Added
- **Anthropic-compatible `/v1/messages` endpoint (#15):** supports `system` (string or text blocks), `messages` (`text`, `image`, `thinking`, `tool_use`, `tool_result` incl. images), `tools` (`input_schema`), `tool_choice` (`auto`/`any`/`none`/`tool` + `disable_parallel_tool_use`), `thinking` (`enabled` with `budget_tokens` or `disabled`), `stop_sequences`, and both JSON and Anthropic SSE streaming (`message_start`, `content_block_start`, `content_block_delta` with `thinking_delta`/`text_delta`/`input_json_delta`, `content_block_stop`, `message_delta`, `message_stop`, `ping`, `error`). Reports `stop_reason` (`end_turn`, `tool_use`, `max_tokens`, `stop_sequence`) and `usage` (`input_tokens`, `output_tokens`, `cache_read_input_tokens`). Host tests in `tests/test_anthropic_messages.py`.
- **Direct answers & prefix caching (#16, #32, #33, #35):** requests with `reasoning_effort: "none"`, `chat_template_kwargs.enable_thinking: false`, `chat_template_kwargs.thinking: false`, `chat_template_kwargs.thinking_mode` (`"off"`/`"none"`/`"disabled"`/`"chat"`), top-level `enable_thinking: false` / `thinking: false`, or `thinking: {"type": "disabled"}` encode Tekken `low` and prefill `[THINK][/THINK]` (`[34, 35]`). Paged KV snapshots the exact hybrid state right before those transient markers (`cache_before_suffix=2`, `NC_DIRECT_PREFIX_CACHE=1` default) so follow-up turns reuse the chat prefix, reconciled cleanly with `[INST]` turn-boundary checkpoints (#29).
- **OpenAI `stop` sequences & HTTP compatibility (#18, #28, #35):** supports string/list `stop` on `/v1/chat/completions` (JSON and streaming SSE with partial-prefix tail buffer across token boundaries and keepalives), `--max-output-tokens` CLI flag & `NC_MAX_OUTPUT_TOKENS` alias, `NC_DEFAULT_REASONING_EFFORT`, `NC_IPC_TIMEOUT` forwarding in `scripts/start.sh`, strict `max_tokens`/`max_completion_tokens` validation (rejecting booleans/0/negative/floats/overflow), non-empty `messages` check, and `code: "context_length_exceeded"` on over-long prompts (chat and `/v1/completions`).
- **Dual MXFP8 prefill + MXFP4 decode trunk weights (#17):** `TRUNK_QUANT=mxfp4` now retains MXFP8 main weights for Track B prefill while building optional MXFP4 decode copies for `M<=32` rows (opt-in; default stays `TRUNK_QUANT=mxfp8`).
- **Longer copy drafts (#22):** with one decoding session, a 12-token suffix match following a fully accepted copy now drafts 7 tokens instead of 3 (`NC_LONG_COPY=7`; `0` restores 3). Recurrent rollback buffers grow to 8 speculative rows (~26 MiB/slot). Long-context DSA scorer runs per 4 rows of a lane so 8-row steps stay on Tensor Cores. Includes `tests/test_copy_draft.cpp` and GPU parity tests.
- **Thinking budget (#19, #24):** a request's `thinking_budget` (or `NC_THINKING_BUDGET`) caps reasoning inside `[THINK]...[/THINK]`. At the cap the engine inserts `[/THINK]` directly in a single request (`include/nc_think_budget.h`, `src/engine.cu`), eliminating double-prefill of reasoning and removing `cached_tokens` clamping to prompt length. Usage reports `completion_tokens_details.reasoning_tokens`.
- **Continuing an assistant reply (#23):** `continue_final_message: true` (or `add_generation_prompt: false`) continues a final assistant message without an end-of-turn marker, preserving leading `<think>` reasoning (closed or open).
- **Host test target (`Makefile`, #29):** added `make test-host` running `test_tool_choice`, `test_prefill_chunk`, `test_copy_draft`, and `test_think_budget` without a GPU; `make test` runs `test-host` before `test_kernels`.

### Changed
- **Fused small-batch MoE router, dedup & W2 conversion (#13):** fuses warp-per-token top-10 sigmoid+bias selection with block dedup (`T=2..8`, `E<=512`), replaces serial 512-expert dedup scan with a 2-level parallel prefix scan, and fuses final `f32 -> bf16` conversion into `moe_w2_kmajor_sparse_dedup_kernel`. Bitwise identical (`bit_diffs=0`, `max_err=0`).
- **Batched column loads in wide-residual norm kernel (#27):** `wide_write_dual_read_rmsnorm_kernel` issues 6-column loads together for `num_streams == 3`. Output bits are unchanged.

### Fixed
- **Prefix cache checkpoints at Tekken `[INST]` boundaries (#29):** single-slot paged prefill now checkpoints right after the last `[INST]` (token ID `3`) while preserving penultimate page-aligned checkpoints and bounding LRU entries per prompt (`include/nc_prefill_chunk.h`).
- **MTP cache catch-up before generation checkpoints (#21):** includes stopped lanes in batched MTP KV catch-up before `finish_session` saves the checkpoint, preventing GPU drafting from disabling on restored follow-ups and retries (`tests/mtp_restore.py`).
- **GB10 cold-load `mmap` stall (#34):** calls `madvise(..., MADV_POPULATE_READ)` (guarded with `#ifdef MADV_POPULATE_READ`) in `SafetensorsArchive::open_dir()` to prevent slow first-touch DMA faults during weight loading.
- **FD reuse hang in `AsyncIpcWriter` (#24, #26):** erases the fd map entry before `close()` (only if it still references the same connection) and ignores stale epoll events on closed connections.
- **Unreadable image silently dropped (#24):** engine now replies with an error event instead of shifting subsequent image embeddings; HTTP server surfaces it as HTTP 500 or SSE `error` event + `[DONE]`.
- **Full-window default output & `finish_reason: "length"` (#14, #18, #19, #20, #31, #35):** requests omitting `max_tokens` now default to the remaining context window (capped by `NC_DEFAULT_MAX_TOKENS` / `NC_MAX_OUTPUT_TOKENS` / `--max-output-tokens` when set), fixing truncation of uncapped reasoning and context-compression summaries. Cutoffs report `"length"` across chat JSON, chat SSE (including partial tool calls), and `/v1/completions`; natural EOS on the final allowed token stays `"stop"`.
- **Abandoned non-streamed requests kept generating (#19):** server polls client socket health and cancels the engine request on disconnect, removing the 600 s idle limit on queued non-streamed requests.
- **Over-long prompts rejected early (#19, #28, #35):** prompts meeting or exceeding `max_seq_len` return HTTP 400 (`context_length_exceeded`) before enqueue.
- **Agent conversation & tool fixes (#20, #23, #25, #30):**
  - Late `system` messages after assistant/tool turns become marked user turns (`[System instruction]`) instead of HTTP 500.
  - Tool results as content parts join text and pass images to vision; user messages accept `input_text` and `null`.
  - Unanswered tool calls receive placeholder results and `tool` messages without `tool_call_id` pair automatically.
  - Tools missing `parameters` get an empty object schema; unknown function fields (e.g. BFCL `response`) are stripped.
  - `reasoning_effort` reads `chat_template_kwargs.reasoning_effort` and `reasoning.effort` after top-level.
  - Replies split on control-token IDs (`split_reply`), preventing phantom tool calls from literal `[TOOL_CALLS]` text or tokens inside `[THINK]`.
  - Failed streams end with an OpenAI-style `error` event and `[DONE]`; early non-streamed disconnects return HTTP 500.
  - Unique `call_<24 hex>` tool call IDs across replies; `content: null` beside tool calls; `parallel_tool_calls: false` keeps the first call; `tool_choice: "none"` keeps tools in prompt and stops at `[TOOL_CALLS]`.
  - Unknown `POST` paths return 404 before body parsing; `null` sampling fields use defaults; random unseeded seeds masked to 32 bits; fallback tokenizer errors when tools are present.
  - Tool-loop reasoning (`reasoning_content` / `reasoning`) is kept after the last user turn (including user reminders after tool results) and dropped from earlier turns.

### Notes
- **Issue #10** (DGX Spark GB10 tuning notes) was already merged (`#7`) and documented in `v1.03` (`771f331`).

## v1.03 — 2026-12-23

### Added
- **Required and named `tool_choice` enforcement (#12):** enforces `"tool_choice": "required"` and named `{"type": "function", "function": {"name": "..."}}` directly in the CUDA sampler (`include/nc_tool_choice.h`, `src/engine.cu`, `src/main.cpp`), pausing speculative decoding and bypassing the fused sampling graph during the constrained `[TOOL_CALLS]... [ARGS]` header. Named requests expose only the selected tool definition to Tekken v15, and the HTTP server validates complete JSON object arguments before returning JSON or buffered SSE (HTTP 502 on invalid/truncated output; HTTP 400 on unsupported options). Includes standalone host tests (`tests/test_tool_choice.cpp`, `tests/test_chat_options.py`).
- **vLLM-style `--served-model-name` alias (#9):** `server/http_server.py` now accepts `--served-model-name` as an alias for `--model-name` and defaults from the `MODEL_NAME` environment variable.
- **Short-context TC split-K decode attention (#8):** enabled `short_ctx_splitk` for the engine's trunk-verify and MTP-draft decode attention paths (`max_valid_pos <= dsa_topk`), reusing the Tensor-Core split-K kernel with an added short-context parity check in `tests/test_kernels.cu` (`rmse = 5.53e-07`).
- **Dual-weight `GDP_QUANT=mxfp4` mode (#11):** keeps MXFP8 GDP main weights for Track B prefill while loading optional MXFP4 decode copies (`wqkv_gate_mx4`, `wo_mx4`) for decode batches up to `R=32` rows via templated `gemv_mxfp4_tc_kernel<M_TILES, ...>` (`M_TILES=1/2`). Default remains `GDP_QUANT=mxfp8`.
- **Track B prefill default on DGX/RTX Spark (#7):** `scripts/start.sh` defaults to `NC_DENSE_PREFILL_MX8=15` and `NC_MOE_PREFILL_QMMA=1` on compute capability `12.1` (engine/CLI defaults stay strict Track A).

### Fixed
- **Forward `MODEL_NAME` to HTTP server (#9):** `scripts/start.sh` now passes `--model-name "${MODEL_NAME}"` in `HTTP_ARGS` so custom model names apply to `/v1/models`, responses, and `/metrics`.
- **Reject unsupported `tool_choice` / `response_format` (#6):** returns HTTP 400 for `tool_choice: "none"` and unsupported `response_format` types instead of silently ignoring them.
- **Skip empty assistant messages in Tekken history (#4):** prevents HTTP 500 from `mistral_common` validation when a prior assistant message has empty content and no `tool_calls`.
- **Docker wrapper & security hardening (#3, #5):** added `docker/` wrapper (runs non-root by default with isolated `/dev/shm` and `mistral-common[opencv]`).

### Documentation
- Documented `MODEL_NAME` / `--served-model-name` (#9), `GDP_QUANT=mxfp4` dual-weight behavior (#11), forced tool-choice usage & host tests (#12), and community DGX Spark GB10 tuning notes (`NC_DRAFT_TEMP_SCALE=0.80` option and `~79–83s` cold restart with `NC_KV_POOL_PAGES=8192`) (#10).

## v1.02 — 2026-12-22

### Fixed
- **Multimodal OpenCV dependency (#2):** updated `scripts/setup_wsl.sh` to install `mistral-common[opencv]` (and `opencv-python-headless`) and verify `import cv2`, preventing `500 ImportError: opencv is not installed` on image requests through the official Tekken v15 tokenizer path. Added a startup warning in `scripts/start.sh` if `mistral_common` is present without `cv2`.
- **`python3-numpy` / Quick Start docs (#1):** documented `./scripts/setup_wsl.sh` (works on DGX Spark Linux as well as WSL2), `python3-numpy` requirement, `.venv/bin/python`, and `--rank 256` for `scripts/build_pca_head.py` in `README.md`.

## v1.01 — 2026-12-22

### Fixed
- **Incremental OpenAI SSE `delta.tool_calls` streaming** (`server/http_server.py`): added `_ToolCallStreamer` to stream Mistral Tekken v15 `[TOOL_CALLS]<name>([CALL_ID]<id>)?[ARGS]<json>` chunks in real time instead of buffering entire multi-file tool-call batches until `done`. Prevents client idle-stream timeouts (e.g., 120s `StreamIdle`) during long tool calls and flushes preceding content text immediately on `[TOOL_CALLS]`.
- Handles split `[ARGS]`, `[CALL_ID]`, and `</s>` tokens across token boundaries, falls back cleanly to legacy JSON parsing when `[ARGS]` is absent, and exits cleanly on client disconnects.
- **Launcher & security polish:** kept keyless `0.0.0.0:8888` as default with opt-in `API_KEY` Bearer auth on `/v1/*` and opt-in `NC_ALLOW_LOCAL_IMAGES=1`; added request-body/image size caps, `dict` validation, monotonic smoke-test timing, `LD_LIBRARY_PATH` trailing-colon fix, `SKIP_PCA=1` handling, `NC_DSA_DENSE_BQ4`/`NC_STREAM_PRIO` forwarding, strict PID validation in `scripts/stop.sh`, and `.gitattributes` (CRLF for `*.bat`, LF for `*.sh`/source).

## v1.00 — 2026-12-22

- Initial release of **NemoChonk Nano for DGX & RTX Spark** (`nemochonk-engine`, SM120/SM121 C++17/C11/CUDA 13 engine by MiaAI-Lab).
- Added Linux launcher stack (`start.sh`, `scripts/config.sh`, `scripts/banner.sh`, `DRY_RUN=1`, `flock` lock, log archiving, `/metrics` status summary, startup smoke test, 5s animated truecolor chonk-cat banner).
- Added Windows **RTX Spark** end-to-end launcher (`start.bat` + `scripts/setup_wsl.sh`) targeting WSL2 (Ubuntu).
- Added **Apache License 2.0** (`LICENSE`), credits, hero GIF, and verified sparkDash decode/prefill benchmarks (`512k` context × `8` concurrent slots, `17m 10s` measured restart, `86.79 GiB` resident).
