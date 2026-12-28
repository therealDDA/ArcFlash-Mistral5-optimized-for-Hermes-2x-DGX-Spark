#include "af_page_plan.h"

namespace nc {
namespace {

// Pages of `e` that only `e` references under `rc`.
int sole_pages(const std::vector<uint32_t>& rc, const PrefixView& e) {
    int n = 0;
    for (int i = 0; i < e.n_pages; ++i) {
        if (e.pages[i] < rc.size() && rc[e.pages[i]] == 1u) ++n;
    }
    return n;
}

int pick(const std::vector<uint32_t>& rc, const std::vector<PrefixView>& entries, const std::vector<char>& gone,
         EvictFor why, bool ordered) {
    // best[class]: 0 = superseded and frees a page, 1 = frees a page, 2 = superseded, 3 = any
    int best[4] = {-1, -1, -1, -1};
    for (int i = 0; i < static_cast<int>(entries.size()); ++i) {
        const PrefixView& e = entries[i];
        if (e.len <= 0 || e.pinned || gone[i]) continue;
        auto offer = [&](int cls) {
            if (best[cls] < 0 || e.lru < entries[best[cls]].lru) best[cls] = i;
        };
        const bool sup = ordered && e.superseded;
        if (why == EvictFor::PAGES && sole_pages(rc, e) > 0) {
            offer(1);
            if (sup) offer(0);
        }
        if (sup) offer(2);
        offer(3);
    }
    for (int b : best) {
        if (b >= 0) return b;
    }
    return -1;
}

std::vector<uint32_t> copy_refs(const PoolView& pool) {
    return std::vector<uint32_t>(pool.refcount, pool.refcount + pool.capacity);
}

int drop(std::vector<uint32_t>& rc, const PrefixView& e) {
    int freed = 0;
    for (int i = 0; i < e.n_pages; ++i) {
        uint32_t p = e.pages[i];
        if (p < rc.size() && rc[p] > 0u && --rc[p] == 0u) ++freed;
    }
    return freed;
}

} // namespace

int reclaimable_pages(const PoolView& pool, const std::vector<PrefixView>& entries, int exclude) {
    if (pool.capacity <= 0) return 0;
    std::vector<uint32_t> rc = copy_refs(pool);
    int freed = 0;
    for (int i = 0; i < static_cast<int>(entries.size()); ++i) {
        if (i != exclude && entries[i].len > 0 && !entries[i].pinned) freed += drop(rc, entries[i]);
    }
    return freed;
}

int pick_prefix_victim(const PoolView& pool, const std::vector<PrefixView>& entries, EvictFor why, bool ordered) {
    return pick(copy_refs(pool), entries, std::vector<char>(entries.size(), 0), why, ordered);
}

GrowthPlan plan_page_growth(const PoolView& pool, const std::vector<PrefixView>& entries, int want, bool ordered) {
    GrowthPlan plan;
    if (pool.free_pages >= want) {
        plan.ok = true;
        return plan;
    }
    if (pool.free_pages + reclaimable_pages(pool, entries) < want) return plan;

    std::vector<uint32_t> rc = copy_refs(pool);
    std::vector<char> gone(entries.size(), 0);
    int free_now = pool.free_pages;
    while (free_now < want) {
        int v = pick(rc, entries, gone, EvictFor::PAGES, ordered);
        if (v < 0) return plan;
        gone[v] = 1;
        free_now += drop(rc, entries[v]);
        plan.evict.push_back(v);
    }
    // A later victim may have freed enough on its own. Keep every earlier one that is then not needed, newest first.
    for (int k = static_cast<int>(plan.evict.size()) - 2; k >= 0; --k) {
        std::vector<uint32_t> rc2 = copy_refs(pool);
        int got = pool.free_pages;
        for (int j = 0; j < static_cast<int>(plan.evict.size()); ++j) {
            if (j != k) got += drop(rc2, entries[plan.evict[j]]);
        }
        if (got >= want) plan.evict.erase(plan.evict.begin() + k);
    }
    plan.ok = true;
    return plan;
}

} // namespace nc
