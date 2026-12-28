#pragma once
// Page arithmetic, prefix eviction order and growth plans of the paged KV pool. Pure logic: no CUDA and no engine types, so
// that tests/test_af_page_plan.cpp can run it against a model of the pool. Page sizes are parameters, because one physical
// page holds 256 tokens, or 512 with split KV.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace nc {

// Why a prefix was stored. Used by the eviction order only.
enum class PrefixKind : uint8_t {
    PLAIN = 0,         // stored with the session fixes off
    INTERMEDIATE = 1,  // last page aligned chunk end before the end of a prompt
    FORCED = 2,        // longest common prefix with another stored prompt
    TURN = 3,          // right after the last [INST], or before a transient direct answer suffix
    PROMPT_END = 4,
    GEN_END = 5,
};

struct PoolView {
    const uint32_t* refcount = nullptr;
    int capacity   = 0;
    int free_pages = 0;
};

struct PrefixView {
    int             len        = 0;  // 0: empty entry
    uint64_t        lru        = 0;
    bool            pinned     = false;
    bool            superseded = false;  // an INTERMEDIATE prefix that a longer stored prefix extends
    const uint32_t* pages      = nullptr;
    int             n_pages    = 0;
};

inline int pages_for_tokens(int64_t tokens, int page_tokens) {
    return tokens <= 0 ? 0 : static_cast<int>((tokens + page_tokens - 1) / page_tokens);
}

// Draft tokens a lane can still write when it holds `held_pages`. A step at `pos` with k drafts writes k + 1 rows and the
// engine reserves one more.
inline int held_page_headroom(int held_pages, int page_tokens, int pos) {
    int64_t room = static_cast<int64_t>(held_pages) * page_tokens - pos - 2;
    return static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(room, 1 << 20)));
}

// Pages that evicting every unpinned prefix (except `exclude`) would free: those referenced by such prefixes only.
int reclaimable_pages(const PoolView& pool, const std::vector<PrefixView>& entries, int exclude = -1);

enum class EvictFor { PAGES, ENTRY };

// Index of the prefix to evict next, or -1. `ordered` prefers superseded intermediate prefixes, otherwise the order is
// upstream's: the oldest prefix that frees a page (PAGES), else the oldest one.
int pick_prefix_victim(const PoolView& pool, const std::vector<PrefixView>& entries, EvictFor why, bool ordered);

struct GrowthPlan {
    bool ok = false;         // false: evicting everything allowed would still not free enough, so evict nothing
    std::vector<int> evict;  // in eviction order
};

// Which prefixes to evict so that at least `want` pages are free.
GrowthPlan plan_page_growth(const PoolView& pool, const std::vector<PrefixView>& entries, int want, bool ordered);

} // namespace nc
