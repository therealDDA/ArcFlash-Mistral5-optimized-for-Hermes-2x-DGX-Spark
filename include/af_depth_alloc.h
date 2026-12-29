#pragma once
// Modified for ArcFlash (2026), see NOTICE.
// Draft depths of the lanes of one decode step, chosen on the host: upstream's allocator V3 as it stood in src/engine.cu, moved here so
// that tests/test_af_depth_alloc.cpp compiles the same text. Only rank 0 calls it. Rank 1 gets the depths as row counts inside the
// commands of the step. The fused graphs do not use the result, they pick depths on the GPU (include/af_multi_decide.h).

#include "af_knobs.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace nc {

struct LaneDepthInput {
    float p_ema       = 0.55f;
    float sw_ema[4]   = {0.54f, 0.30f, 0.17f, 0.10f}; // Round 4: exact Rao-Blackwellized per-depth survival s_w[1..4]
    int copy_k        = 0;     // >0 if CPU copy-draft matched (zero GPU draft cost!)
    int copy_match_len = 0;    // Match length (3..12) from hierarchical suffix copy
    int kv_headroom   = 3;     // max drafts that fit before max_seq_len
    bool mtp_synced   = true;
    int probe_counter = 0;     // periodic probe when depth dropped to 0 so p_ema stays fresh
    bool is_greedy    = false;
    bool af_retry     = false; // [AF:AF_ALLOC_RETRY] DepthRetry::due() [/AF]
};

// [AF:AF_ALLOC_RETRY] A lane without a draft measures nothing. Its survival average stays as it is, and with it the decision, for the rest of
// the reply unless another lane changes. This counts the steps of one lane and says when it takes one draft token anyway.
//   n steps without a draft, then a try. A hit keeps that distance. From the second miss in a row on, every miss doubles it, up to 16 times.
//   One miss alone says little: on the pair 36 % of the first drafts missed (prose, 8 clients), whether the one before had hit or not.
//   Lanes that stopped drafting together try in the same steps, also at different distances, because n + 1 is what doubles. The allocator's
//   prices make 8 more rows in one step cheaper than one more row in each of 8 steps.
struct DepthRetry {
    static constexpr int MAX_DOUBLINGS = 4;
    int idle   = 0;  // steps since the last draft of the MTP head
    int misses = 0;  // tries in a row that missed

    int  wait(int n) const { return ((n + 1) << std::min(std::max(misses - 1, 0), MAX_DOUBLINGS)) - 1; }
    bool due(int n) const { return n > 0 && idle >= wait(n); }
    // After every step in which the lane did not copy its draft: `drafts` tokens of the MTP head were verified, `accepted` of them kept.
    void note(int n, int drafts, int accepted) {
        if (drafts <= 0) { ++idle; return; }
        if (accepted > 0) misses = 0;
        else if (due(n))  misses = std::min(misses + 1, MAX_DOUBLINGS + 1);
        idle = 0;
    }
};
// [/AF]

// Round 3 Bet 3.3: Wave-Balanced Empirical-Survival Allocator (Option A, Zero Extra Syncs!)
// Uses exact Rao-Blackwellized per-depth s_w[1..3], within-stream MoE locality (R_eff = B + 0.72*(R-B)),
// and wave-balance constraints (k>=1 for synced GPU lanes, max_gpu_k - min_gpu_k <= 1) to eliminate C=2..4 stragglers!
inline void allocate_multi_stream_depths_v3(
    const std::vector<LaneDepthInput>& in,
    int max_k,
    bool is_spark,
    bool can_use_pca,
    bool has_mxfp4_draft,
    int pca_max_b,
    int pca_rank,
    int pca_k,
    bool cache_only_mtp,
    std::vector<int>& out_k,
    bool is_flash_tp = false,
    bool is_fitq2_tp4 = false,
    bool af_tp2_cal = false)
{
    const int B = static_cast<int>(in.size());
    out_k.assign(B, 0);
    if (B <= 0 || max_k <= 0) return;

    static const int max_packed_rows = []() {
        const char* e = std::getenv("NC_MAX_VERIFY_ROWS");
        int v = e ? std::atoi(e) : 32;
        return std::max(16, std::min(32, v));
    }();
    static const bool env_partial_buckets = []() {
        const char* e = std::getenv("NC_PARTIAL_SPEC_BUCKETS");
        return e ? (std::atoi(e) != 0) : true;
    }();
    static const bool env_v5_shape_alloc = []() {
        const char* e = std::getenv("NC_FLASH_V5_SHAPE_ALLOC");
        return e ? (std::atoi(e) != 0) : true;
    }();
    static const bool env_v5_pre_k4 = []() {
        const char* e = std::getenv("NC_FLASH_V5_PRE_K4");
        return e ? (std::atoi(e) != 0) : true;
    }();
    // Round 5: Separate adaptive B=1 ceiling (4) from nominal MTP_STEPS=3 with ZERO mid-chain sync tax!
    // Exact R=4->5 cliff (+2.4 ms dense/MoE step on top of e_uniq + 4th MTP step = ~5.2 ms total) ensures
    // K=4 fires ONLY on genuinely high-survival stretches (sw_ema[3] > 0.36, e.g. greedy/structured code).
    const int k_hi = is_flash_tp
        ? ((B == 1) ? std::min(4, env_v5_pre_k4 ? std::max(max_k, 4) : max_k) : std::min(3, max_k))
        : std::min(3, max_k);
    const bool use_v5_shape = is_flash_tp && env_v5_shape_alloc && (B >= 1 && B <= 4);
    static const bool env_allow_k0 = []() {
        const char* e = std::getenv("NC_ALLOW_K0");
        return e ? (std::atoi(e) != 0) : true;
    }();
    static const bool env_force_k0 = []() {
        const char* e = std::getenv("NC_FORCE_K0");
        return e ? (std::atoi(e) != 0) : false;
    }();
    static const int env_partial_spec_max_b = []() {
        const char* e = std::getenv("NC_PARTIAL_SPEC_MAX_B");
        return e ? std::max(1, std::min(32, std::atoi(e))) : 28;
    }();
    // Round 9 W1A: Mandatory-row-first scheduling for C = 17..32 within R <= 32!
    // Preserves C=1..16 exact Round 8 policy while running C > env_partial_spec_max_b at K=0.
    if (env_force_k0 || B >= max_packed_rows || B > env_partial_spec_max_b) {
        return;
    }

    int cap[32] = {};
    int lo[32]  = {};
    for (int b = 0; b < B && b < 32; ++b) {
        if (in[b].copy_k > 0) {
            const int copy_hi = is_flash_tp ? 6 : k_hi;
            cap[b] = std::min({in[b].copy_k, copy_hi, in[b].kv_headroom});
            // Round 5 P3: Relax mandatory full-length copy floor on Flash C=2..4 so copy lanes can trim
            // 1..2 rows instead of crossing the R=8->9 or R=16->17 hardware cliffs!
            lo[b]  = (use_v5_shape && B >= 2) ? std::min(cap[b], 2) : ((B <= 4) ? cap[b] : 0);
        } else if (in[b].mtp_synced) {
            cap[b] = std::min(k_hi, in[b].kv_headroom);
            // Keep k >= 1 for C=1..4 (preserving exact R6); allow k=0 for B >= 5 when NC_ALLOW_K0=1!
            lo[b]  = (B <= 4 && cap[b] >= 1) ? 1 : ((!env_allow_k0 && B <= 8 && cap[b] >= 1) ? 1 : 0);
        } else {
            cap[b] = 0;
            lo[b]  = 0;
        }
    }

    // B <= 4 retains exact Round 6 calibrated roofline on Nano; Flash TP=4 uses live-measured sharded-MTP/head + 36L K-major costs!
    // Round 18 D4 (FITQ2 TP=4 B >= 5): fitted to live R=16 (50.93 ms) & R=22.63 (63.38 ms) measurements (c_dense=21.5+0.25B, c_exp=0.265, +4.5ms R>16 cliff).
    static const bool env_b8_cal = []() {
        const char* e = std::getenv("NC_FLASH_V7_MULTI_B8");
        return e ? (std::atoi(e) != 0) : true;
    }();
    const bool use_fitq2_b58_cal = is_fitq2_tp4 && env_b8_cal && (B >= 5);
    double c_dense   = use_fitq2_b58_cal
        ? (21.5 + 0.25 * static_cast<double>(B))
        : (is_flash_tp
            ? ((B >= 5) ? (29.5 + 0.25 * static_cast<double>(B)) : 24.0)
            : (is_spark ? ((B >= 5) ? (26.0 + 0.25 * static_cast<double>(B)) : 21.0) : 4.8));
    double c_exp     = use_fitq2_b58_cal ? 0.265 : (is_flash_tp ? 0.28 : (is_spark ? ((B >= 5) ? 0.44 : 0.39) : 0.085));
    // [AF:AF_ALLOC_TP2_CAL]
    if (af_tp2_cal) {
        c_dense = 1e-3 * static_cast<double>(af(AF_ALLOC_DENSE_US));
        c_exp   = 1e-3 * static_cast<double>(af(AF_ALLOC_EXP_US));
    }
    // [/AF]
    const double c_verify  = is_spark ? 0.015 : 0.008;
    const double c_catchup = is_flash_tp
        ? (cache_only_mtp ? 0.14 : 0.60)
        : (is_spark ? (cache_only_mtp ? 0.11 : 0.55) : (cache_only_mtp ? 0.05 : 0.22));

    auto draft_depth_ms = [&](int B_d) -> double {
        if (B_d <= 0) return 0.0;
        bool pca_d = can_use_pca && (B_d <= pca_max_b || !has_mxfp4_draft);
        if (is_flash_tp) {
            // Flash TP=4: sharded mtp_linear + 4-rank graphed MTP (~0.36 ms) + sharded PCA-256 (~0.14 ms) or MXFP4 (~0.78 ms)!
            double mtp_ms  = 0.36 + 0.04 * static_cast<double>(B_d);
            double head_ms = pca_d
                ? (0.14 + 0.03 * static_cast<double>(B_d))
                : (0.78 + 0.05 * static_cast<double>(B_d));
            return mtp_ms + head_ms;
        }
        if (is_spark) {
            double mtp_ms = 0.42 + 0.07 * static_cast<double>(B_d);
            double head_ms = 0.0;
            if (pca_d) {
                int chunks = (B_d + 3) / 4;
                double base = (pca_rank >= 128) ? 0.16 : 0.10;
                double rerank = (pca_k <= 2048) ? 0.065 : 0.125;
                head_ms = static_cast<double>(chunks) * base + rerank * (0.75 + 0.25 * static_cast<double>(B_d));
            } else {
                head_ms = 1.56 + 0.12 * static_cast<double>(B_d);
            }
            return mtp_ms + head_ms;
        } else {
            double mtp_ms = 0.16 + 0.02 * static_cast<double>(B_d);
            double head_ms = pca_d ? (0.09 + 0.015 * B_d) : (0.28 + 0.03 * B_d);
            return mtp_ms + head_ms;
        }
    };

    auto lane_expected_commits = [&](int b, int k, double& p_all_acc_out) -> double {
        if (k <= 0) {
            p_all_acc_out = 1.0;
            return 1.0;
        }
        if (in[b].copy_k > 0) {
            double p_copy = (in[b].copy_match_len >= 6) ? 0.84 :
                            ((in[b].copy_match_len >= 4) ? 0.76 : (in[b].is_greedy ? 0.74 : 0.62));
            double e = 1.0, surv = 1.0;
            for (int d = 0; d < k; ++d) {
                surv *= p_copy;
                e += surv;
            }
            p_all_acc_out = surv;
            return e;
        }
        // Monotone empirical per-depth survival from exact Rao-Blackwellized s_w[1..3]!
        double e = 1.0;
        double prev_s = 1.0;
        for (int d = 0; d < k; ++d) {
            double sd = std::max(0.03, std::min(prev_s, static_cast<double>(in[b].sw_ema[d])));
            e += sd;
            prev_s = sd;
        }
        p_all_acc_out = prev_s;
        return e;
    };

    double best_score = -1.0;
    int best_ks[32] = {};
    int cur_ks[32] = {};

    auto eval_and_update = [&]() {
        int R = 0;
        int bd[4] = {0, 0, 0, 0};
        int min_gpu_k = 99, max_gpu_k = -1;
        double etok = 0.0;
        double min_e = 1e9;
        double p_no_catchup = 1.0;

        for (int b = 0; b < B; ++b) {
            int k = cur_ks[b];
            R += (k + 1);
            if (R > max_packed_rows) return;
            if (in[b].copy_k == 0 && cap[b] > 0) {
                if (k < min_gpu_k) min_gpu_k = k;
                if (k > max_gpu_k) max_gpu_k = k;
                for (int d = 0; d < k && d < 4; ++d) bd[d]++;
            }
            double p_all = 0.0;
            double eb = lane_expected_commits(b, k, p_all);
            etok += eb;
            if (eb < min_e) min_e = eb;
            if (in[b].mtp_synced) {
                double p_cu = (in[b].copy_k > 0 || k == 0) ? 1.0 : p_all;
                p_no_catchup *= (1.0 - p_cu);
            }
        }
        // Wave-balance constraint for B <= 8; relaxed for B >= 9 mixed K=0/K=1!
        if (B <= 8 && max_gpu_k >= 0 && (max_gpu_k - min_gpu_k) > 1) return;

        // Locality-calibrated MoE unique experts (calibrated against Round 4/7/8 GPU uniq28L telemetry!)
        static const double env_r_base = []() {
            const char* e = std::getenv("NC_ALLOC_R_BASE");
            return e ? std::atof(e) : -1.0;
        }();
        static const double env_r_extra = []() {
            const char* e = std::getenv("NC_ALLOC_R_EXTRA");
            return e ? std::atof(e) : -1.0;
        }();
        const double rb = (env_r_base  > 0.0) ? env_r_base  : ((B >= 5) ? 0.78 : 0.85);
        const double re = (env_r_extra > 0.0) ? env_r_extra : ((B >= 5) ? 0.58 : 0.60);
        double r_eff = rb * static_cast<double>(B) + re * static_cast<double>(R - B);
        double e_uniq = 512.0 * (1.0 - std::pow(502.0 / 512.0, r_eff));
        // Account for M_TILES=2 (+1.2 ms measured W1B dense step at R > 16) + Flash R5 GB10 hardware cliffs!
        double extra_dense_r32 = use_fitq2_b58_cal
            ? (((R > 16) ? 4.5 : 0.0) + ((R > 24) ? 2.5 : 0.0))
            : ((is_spark && R > 16) ? 1.2 : 0.0);
        if (use_v5_shape) {
            // Exact GB10 Flash kernel cliffs:
            //   - B=1 R=4->5: MAX_M 4->8 + MXFP4 M_CAP 4->8 (+2.40 ms on top of e_uniq + 4th MTP = ~5.2 ms total)
            //   - B>=2 R=4->5 (+0.70 ms), R=8->9 (kcoop 8w->4w & MoE M_CAP 8->16, +1.40 ms), R=16->17 (M_TILES=2, +2.00 ms)
            double cliff_ms = 0.0;
            if (B == 1) {
                if (R > 4) cliff_ms += 2.40;
            } else {
                if (R > 4)  cliff_ms += 0.70;
                if (R > 8)  cliff_ms += 1.40;
                if (R > 16) cliff_ms += 2.00;
            }
            extra_dense_r32 = cliff_ms;
        }
        double t_ms = c_dense + extra_dense_r32 + c_exp * e_uniq + c_verify * static_cast<double>(R)
                    + draft_depth_ms(bd[0]) + draft_depth_ms(bd[1]) + draft_depth_ms(bd[2]) + draft_depth_ms(bd[3])
                    + c_catchup * (1.0 - p_no_catchup);

        // Blend total throughput with wave-completion makespan (C=2..8 keeps wave lockstep; C>=9 aggregate throughput!)
        double eff_tok = (B > 1 && B <= 8) ? (0.65 * etok + 0.35 * (static_cast<double>(B) * min_e)) : etok;
        double score = eff_tok / t_ms;
        // Require a modest +2% margin over K=0 before activating R>16 speculation at B>=12 (hysteresis/stability)
        if (B >= 12 && R > B) score *= 0.98;
        if (score > best_score) {
            best_score = score;
            for (int b = 0; b < B; ++b) best_ks[b] = cur_ks[b];
        }
    };

    if (B <= 4) {
        int l0 = lo[0], c0 = cap[0];
        int l1 = (B > 1) ? lo[1] : 0, c1 = (B > 1) ? cap[1] : 0;
        int l2 = (B > 2) ? lo[2] : 0, c2 = (B > 2) ? cap[2] : 0;
        int l3 = (B > 3) ? lo[3] : 0, c3 = (B > 3) ? cap[3] : 0;
        for (int k0 = l0; k0 <= c0; ++k0) {
            cur_ks[0] = k0;
            for (int k1 = l1; k1 <= c1; ++k1) {
                cur_ks[1] = k1;
                for (int k2 = l2; k2 <= c2; ++k2) {
                    cur_ks[2] = k2;
                    for (int k3 = l3; k3 <= c3; ++k3) {
                        cur_ks[3] = k3;
                        eval_and_update();
                    }
                }
            }
        }
    } else {
        // Round 8 W2A: Bounded multi-candidate allocator for B = 5..16 inside R <= max_packed_rows (32)!
        // For B >= 9 with env_partial_buckets=1, step extra rows by 4 (aligned with 4-lane PCA-256 chunks
        // and keeping CUDA Graph count tiny: e.g. R in {16, 20, 24, 28, 32} at C=16!).
        const int budget = max_packed_rows - B;
        for (int k = (env_allow_k0 ? 0 : 1); k <= k_hi; ++k) {
            int r_sum = 0;
            for (int b = 0; b < B; ++b) {
                cur_ks[b] = std::min(k, cap[b]);
                r_sum += cur_ks[b] + 1;
            }
            if (r_sum <= max_packed_rows) eval_and_update();
        }
        std::vector<int> order(B);
        for (int b = 0; b < B; ++b) order[b] = b;
        auto lane_rank_d0 = [&](int b) -> double {
            if (cap[b] <= 0) return -1.0;
            if (in[b].copy_k > 0) return 2.0 + 0.05 * static_cast<double>(in[b].copy_match_len);
            double boost = (in[b].probe_counter >= 16) ? 0.15 : 0.0;
            return static_cast<double>(in[b].sw_ema[0]) + boost;
        };
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return lane_rank_d0(a) > lane_rank_d0(b);
        });
        const int step = (B >= 9 && env_partial_buckets) ? 4 : 1;
        for (int extra = 0; extra <= budget; extra += step) {
            for (int b = 0; b < B; ++b) cur_ks[b] = 0;
            int rem = extra;
            for (int idx = 0; idx < B && rem > 0; ++idx) {
                int b = order[idx];
                if (cap[b] >= 1) {
                    cur_ks[b] = 1;
                    rem--;
                }
            }
            for (int idx = 0; idx < B && rem > 0; ++idx) {
                int b = order[idx];
                if (cap[b] >= 2) {
                    cur_ks[b] = 2;
                    rem--;
                }
            }
            eval_and_update();
        }
    }

    if (best_score < 0.0) {
        int rem = max_packed_rows - B;
        for (int b = 0; b < B; ++b) {
            int k = std::min(cap[b], rem);
            out_k[b] = k;
            rem -= k;
        }
        return;
    }
    for (int b = 0; b < B; ++b) out_k[b] = best_ks[b];
    // [AF:AF_ALLOC_RETRY] One token is enough: whether a lane drafts at all hangs on its first average, and the deeper ones follow that one.
    // Every number of rows needs graphs of its own. From 9 lanes on the choices above have a multiple of 4 draft tokens or the same number for each
    // lane, and the tries keep to that: lanes that are due wait until there are enough of them, or until every lane has a token.
    auto af_try = [&](int b) { return in[b].af_retry && out_k[b] == 0 && in[b].copy_k == 0 && cap[b] >= 1; };
    int af_have = 0, af_each = 0, af_give = 0;
    for (int b = 0; b < B; ++b) { af_have += out_k[b]; af_each += cap[b] >= 1; af_give += af_try(b); }
    af_give = std::min(af_give, max_packed_rows - B - af_have);
    if (B >= 9 && env_partial_buckets) {
        while (af_give > 0 && (af_have + af_give) % 4 != 0 && af_have + af_give != af_each) --af_give;
    }
    for (int b = 0; b < B && af_give > 0; ++b) {
        if (af_try(b)) { out_k[b] = 1; --af_give; }
    }
    // [/AF]
}

} // namespace nc
