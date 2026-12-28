#pragma once
// Scheduler decisions as pure functions: admission against the page pool, prefill order and the choice of the reply that gives
// way when the pool is exhausted. Host only, tested by tests/test_af_sched_policy.cpp.

#include <cstdint>
#include <string>
#include <vector>

namespace nc {

struct AdmitLimits {
    int page_tokens     = 256;
    int capacity_pages  = 0;
    int max_seq_len     = 0;
    int out_reserve     = 8192;  // AF_ADMIT_OUT
    int slot_max_tokens = 0;     // AF_SLOT_MAX_TOKENS, 0 = no limit
};

struct AdmitState {
    int active_sessions = 0;
    int free_pages      = 0;
    int reclaimable     = 0;  // without the matched prefix
    int owed_pages      = 0;  // sum over sessions of reserved minus held pages
};

struct AdmitAsk {
    int prompt_len = 0;
    int max_tokens = 0;
    int cached_len = 0;  // tokens of the matched prefix, whose full pages are shared
};

enum class Admit { YES, WAIT, REJECT };

// Pages reserved for a request over its life: prompt, bounded reply, speculation margin and one page for the copy of a shared
// tail page.
int  admit_need_pages(const AdmitAsk& ask, const AdmitLimits& lim);
Admit admit_request(const AdmitAsk& ask, const AdmitState& st, const AdmitLimits& lim, std::string* why = nullptr);

struct PrefillCand {
    int     slot      = -1;
    int64_t remaining = 0;
    double  waited_s  = 0.0;
};

// Fewest remaining tokens first, less 1500 per second of waiting, so that a long prompt is not starved. -1 when empty.
int pick_prefill(const std::vector<PrefillCand>& cands);

struct StallCand {
    int      slot      = -1;
    uint64_t admit_seq = 0;
    bool     may_park  = false;
};

struct StallChoice {
    int  slot = -1;
    bool park = false;  // false: end it with an error
};

// Which session gives way when no session can progress for lack of pages: the most recently admitted one that may park, else
// the most recently admitted one. A lone session ends.
StallChoice pick_stalled(const std::vector<StallCand>& cands, int active_sessions);

// Rows per lane that the attention grids of the fused 2 to 4 lane trunk graph must launch. A lane that drafts four tokens
// verifies five rows. Upstream captures four rows in every case.
constexpr int multi_trunk_rows(bool row_fix, bool lane_may_draft_4) { return row_fix && lane_may_draft_4 ? 5 : 4; }

} // namespace nc
