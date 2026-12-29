# Optimization & Feature Backlog

Prioritized roadmap for `ArcFlash-Mistral5-4M-2x-Spark`. Clean verified defaults stay on `main`; all incoming candidates merge **off by default behind `AF_*` knobs** on `feat/v2-stage` for paired ABBA hardware testing and pruning in the next Spark window.

---

## Tier 1: Built, P0 Fixes & High-ROI Candidates (`feat/v2-stage`)

- [x] **Overnight v1.0.0-rc1 Stack (`main` @ `7d40a0d`, engine `2bc2a5b75db3`):** Shipped 2-rank sequence-parallel prefill trunk (`AF_TP2_SEQ_TRUNK=1`), 4.19M split FP8 KV pool (`AF_KV_SPLIT=2`), streamed vision + scratch arena, and 100% PROVEN `SAME_BITS` prefill kernels (`AF_GDP_WY3=3 AF_GDP_WY3_RING=4`, `AF_OPTC_TILE=8`, `AF_SMQA_V3=2 AF_SMQA_SEG=16`, `AF_DSA_KHOIST=1`, `AF_DSA_LDSM=1`, `AF_DSA_PIPE=3`, `AF_A8_SUM16=1`), hitting **`3,790.8` 32K (`+19.4%`) / `3,665.0` 128K (`+20.2%`)**, **`+26.2%` C4 / `+45.1%` C8 / `+88.4%` C8+system whole delivery**, `100%` `checks-f` pass, and `600K` `4/4` in `fill-a`.
- [ ] **Hardware ABBA `AF_QP_SMQA=1` (`feat/v2-stage` `583cf6e`, `+330.5 MiB/rank`, `PREFILL_NUM`):** Zero-shuffle TP2 32-head SMQA on owned rows (`lab/qp` `09d65ce`, passed standalone `h32_gate` `36.04%` cut, full 2-rank PTX emulation, and 6.78M-position DSA oracle). Ready to run `qp.json` at `26,624` chunk (`~3,680 to 3,760+` 128K est.).
- [ ] **Hardware ABBA `AF_MULTI_EVEN2=1` (`main` & `feat/v2-stage`, `DECODE_NUM`):** Even-trunk C4 speculative wave gating (`lab/even2` `0e48087`, TV=0 compiled exact-law checks). Ready to run `even2.json` (`+1.6% to +3.5%` C4 est.).
- [ ] **P0 Bug Fix (`AF_SHADOW_RECHECK=1`, Option-C Symmetric Re-Exchange):** Fix `src/af/mem_report.cu:102-134` + `src/engine.cu:1584-1607` so Option-C re-exchanges min free RAM across both ranks rather than rereading local memory, locking symmetric `47/47 @ 1.17 GiB` every boot.
- [ ] **P0 Bug Audit (Upstream PR `#67`, `rdma_fused_ar_wide_v2_kernel`):** SMEM overlap verified **UNREACHABLE** on `7d40a0d`; isolate opt-in exact 16-warp FQ5 decode sum order variant.
- [ ] **Port Upstream PR `#68` (`hackenschere`):** Opt-in no-atomic decode MoE W2 slot partial + deterministic reduce (eliminates `552,960 * T` FP32 `atomicAdd`s across 36 MoE layers).
- [ ] **Port Upstream PR `#64` (`hackenschere`):** Copy-aware fused multi-lane verify + `K<=6` inside `v7_fused_multi` (stops copy-drafting lanes from falling back to the unfused decode path).
- [ ] **Port Upstream PR `#63` (`hackenschere`):** `decode_n128` split-K `sk=2` + FITQ 2.0 FQ6 PCA builder.
- [ ] **Port Upstream PRs `#58`, `#61`, `#62`:** Clean exit on peer link loss (`#58`), per-tensor page populate/evict for Spark boot/OOM safety (`#61`), concurrent `cache_before_suffix` + `turn_checkpoint_pos` (`#62`).
- [ ] **Port `spark-attic` KV Integration (`palmsnipe/NemoChonk-Engine`):** Reclaim `+2.0 GiB/rank` display carveout (`cuMemImportFromShareableHandle`) so `26K`/`32K` chunk + `47/47` shadows + `AF_QP_SMQA` fit comfortably above `4 GiB` free.
- [ ] **Port `ArcFlash-DSV41 v1.6.1` Transfers:** Blackwell PDL (`DENSE_PDL`, patch `0275`) for `R1..8` decode early weight loads (`SAME_BITS`), thin-batch MoE decode specialization (`X3LD_MIX8`-style `R9..64`), and shared+routed W2 combine (`SHARED16_COMBINE`).
- [x] [Warm prefix audit](arcflash/guide/WARM_PREFIX.md) found no matching selected-row exchange for DSV41 `0264`. NCF already skips terminal replay on an exact hit (`0274`).
- [ ] **Verify the new [split preset memory layout](arcflash/guide/PRESETS.md#presets)** under load on both ranks. Confirm at least 3 GiB free, symmetric optional copies and unchanged tokens for `turbo`, `agents` and `quality`.

---

## Tier 2: Operations, Stability & Verification

- [ ] **NVMe Session Tier Qualification (`AF_SESSION_DISK`):** Keep **OFF** until the two test-rig defects in `tests/test_af_session_tier.cpp` are fixed and sanitizer + stress replay prove production disk safety.
- [ ] **Live Swap Qualification (`arcflash/swap.sh`):** Verify clean round-trip swap between `ArcFlash-DSV41` and `ArcFlash-Mistral5` on port `8888`.
- [ ] **Multi-Hour Soak Test:** Run extended mixed-concurrency + image + 4M-pool stress under load.

---

## Tier 3: Frontier Decode & Pruned Dead Ends

### Frontier Research (To Break the `239.7 GB/s` Decode Wall Toward C1 `58+` / C4 `140`)
- [ ] **Offline KL-Trained MTP Head Adapter (`train_mtp_adapter.cu`):** Rank-R head corrector to raise accepted tokens/cycle (`+15% to +30%` decode ceiling) without reading more trunk bytes.
- [ ] **Lower-Bit Decode-Only Weight Shadows (2.5 to 3.0 bpw / MXFP4):** Funded by `spark-attic` RAM (`+2.0 GiB/rank`), cutting bytes read per decode step by ~15% to 20% (`DECODE_NUM`).
- [ ] **Selective / Rolling `OWNER_FFN` Prefill (with `spark-attic`):** Modeled `+613 to +927 ms/128K` (`+1.7% to +2.6%`) toward `~3,850 to 3,950 tok/s`.

### Pruned / Closed Dead Ends (Do Not Reopen Without New Evidence)
- `AF_GDP_SCAN_BF16=1` (`PREFILL_NUM`): superseded by faster, `SAME_BITS` `AF_GDP_WY3=3 AF_GDP_WY3_RING=4`.
- `AF_GDP_PIPE2=1`, `AF_MOE_EARLY=1`, `AF_MOE_M128=2` (M128N256), `AF_MOE_CHASE`: lost or flat on GB10.
- Dense `192x256` tile: exceeds `101,376 B` SMEM (`116,224 B` required).
- Standalone `AR#2 DO_A8_OUT` fusion (`< 0.35%` bound), short-KV mirror (`0.36 to 0.64 ms` comm bound), terminal-null C1/C4 gate (`+0.18%` C1 / `+1.68%` C4 offline), and unused copy-offer tweaks (`<= 0.74%` ceiling).
