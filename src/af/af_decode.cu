// Decode side members of NemoChonkEngine that belong to the AF_ knobs of the "decode" block.

#include "af_knobs.h"
#include "af_multi_decide.h"
#include "nc_engine.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>

namespace nc {

namespace {

int env_int(const char* name, int def) {
    const char* e = std::getenv(name);
    return e ? std::atoi(e) : def;
}

} // namespace

int32_t NemoChonkEngine::af_multi_graph_flags() const {
    if (weights_.lm_head.mode != WeightQuantMode::FITQ2 || tp_.world() != 2) return 0;
    int32_t f = 0;
    if (af(AF_MULTI_CONF_CAP)) f |= afm::F_CONF_CAP | afm::F_ACTIVE;
    if (af(AF_MULTI_K0))       f |= afm::F_K0 | afm::F_ACTIVE;
    if (af(AF_MULTI_MIXED))    f |= afm::F_ACTIVE;
    if (af(AF_GRAPH_CANON))    f |= afm::F_CANON | afm::F_ACTIVE; // F_ACTIVE: its kernels fill the unused verify lanes
    if (af(AF_MULTI_B8_TP2))   f |= afm::F_B8;
    return f;
}

// AF_GRAPH_PREWARM: captures the next missing multi lane graph on both ranks and launches nothing. Called by the scheduler
// with no active session, one graph per call so that a new request waits for one capture at most. Returns false when there
// is nothing left to do (or nothing can be done yet).
bool NemoChonkEngine::af_prewarm_step() {
    if (!af(AF_GRAPH_PREWARM) || !tp_.active() || !tp_.is_master() || !tp_.rdma_active() || !tp4_graph_dedup_warmed_ ||
        weights_.lm_head.mode != WeightQuantMode::FITQ2 || tp_.world() != 2) {
        return false;
    }
    const int32_t fl = af_multi_graph_flags();
    if (fl != af_prewarm_flags_) {
        af_prewarm_flags_ = fl;
        af_prewarm_next_  = 0;
    }
    if (af_prewarm_next_ == INT_MAX) return false;

    const int  max_b = std::min(static_cast<int>(slots_.size()), (fl & afm::F_B8) ? 8 : 4);
    const bool canon = (fl & afm::F_CANON) != 0;
    int idx = 0, want_b = 0, want_rows = 0;
    bool want_long = false;
    for (int lc = 0; lc < 2 && want_b == 0; ++lc) {
        for (int B = 2; B <= max_b && want_b == 0; ++B) {
            // rows = 0 captures the draft part. Shared trunk graphs are requested once, by the smallest B that reaches them.
            const int r_lo = (canon && B > 2) ? (4 * (B - 1) + 1) : afm::first_trunk_rows(B, fl);
            for (int R = r_lo - 1; R <= 4 * B; ++R) {
                if (idx++ == af_prewarm_next_) {
                    want_b    = B;
                    want_rows = (R < r_lo) ? 0 : R;
                    want_long = (lc == 1);
                    break;
                }
            }
        }
    }
    if (want_b == 0) {
        if (af_prewarm_next_ > 0) std::printf("[graph] AF_GRAPH_PREWARM: all %d steps done\n", af_prewarm_next_);
        std::fflush(stdout);
        af_prewarm_next_ = INT_MAX;
        return false;
    }

    FusedMultiSpecCfg c{};
    c.B               = want_b;
    c.r_cap           = 4 * want_b;
    c.is_master       = 1;
    c.af_flags        = fl | afm::F_PREWARM;
    c.af_lanes        = std::min(static_cast<int>(slots_.size()), afm::MAX_LANES);
    c.af_prewarm_rows = want_rows;
    int32_t sids[8] = {}, pos[8] = {}, toks[8] = {};
    for (int b = 0; b < want_b; ++b) sids[b] = b;
    // Same shortlist size as compute_pca_loc_k() in the scheduler: it is part of the graph key.
    const int kloc = (want_b <= 2 && env_int("NC_PCA_K", 4096) > 2048 && env_int("NC_FITQ2_PCA_KLOC", 1024) >= 2048) ? 2048 : 1024;
    if (!run_fused_multi_spec_flash_graph(want_b, sids, pos, toks, want_long, weights_.lm_head_draft.data != nullptr, kloc, c)) {
        af_prewarm_next_ = INT_MAX; // this configuration never uses the graph
        return false;
    }
    ++af_prewarm_next_;
    return true;
}

} // namespace nc
