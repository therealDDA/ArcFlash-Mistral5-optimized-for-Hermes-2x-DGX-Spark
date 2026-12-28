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

// How a prompt chunk of an idle engine runs. The sequence trunk (AF_TP2_SEQ_TRUNK) wins over AF_PREFILL_YIELD: it only runs whole chunks,
// and it is the larger gain for the prompt, while nobody has measured what a pause costs. A short request then waits for the end of the
// chunk, as without AF_PREFILL_YIELD. Chunks beside running replies go through the prefill cursor on the ordinary trunk instead.
enum class IdleChunk { WHOLE, SEQ, SPLIT };
inline IdleChunk idle_chunk_path(int rows, int cursor_rows, bool seq_takes_it, int64_t yield_blocks) {
    if (seq_takes_it) return IdleChunk::SEQ;
    return yield_blocks > 0 && rows > cursor_rows ? IdleChunk::SPLIT : IdleChunk::WHOLE;
}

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

// Rows per lane that the attention grids of a fused trunk graph for 2 to 8 lanes must launch. A lane that drafts four tokens verifies
// five rows. Upstream captures four rows in every case, and the fifth row then keeps what an earlier step left there (issue 49).
//
// lanes and rows: what the graph is captured for (rows of all lanes together, 0 = not known yet). plain_lanes: AF_MULTI_K0, a lane may
// verify one row without a draft. canon: AF_GRAPH_CANON, one graph for each row count serves every mix of at most `lanes` lanes.
// The answer does not depend on these four, and that is the point. The bound in upstream pull request 51, min(5, max(2, rows -
// 2 * (lanes - 1))), counts two rows for every other lane and is too small as soon as one of the flags is set: lanes with 1 and 5 rows
// are 6 rows together, which gives 4, and a graph captured for 8 lanes and 8 rows gives 2, while two active lanes can have 3 and 5. The
// fixed bound costs no work, rows that a lane does not have return at once. tests/test_af_sched_policy.cpp tries every mix of lanes.
constexpr int multi_trunk_rows(bool row_fix, bool lane_may_draft_4, int /*lanes*/, int /*rows*/, bool /*plain_lanes*/, bool /*canon*/) {
    return row_fix && lane_may_draft_4 ? 5 : 4;
}

} // namespace nc
