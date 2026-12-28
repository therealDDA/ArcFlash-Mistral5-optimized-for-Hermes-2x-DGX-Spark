// Host test for the page pool plans. A small model of KvPagePool and of the prefix table is driven with the engine's own growth
// loop and with the planned one. The model of the upstream loop has to show the two defects, so the test fails if the scenario
// stops reproducing them.
#include "af_page_plan.h"

#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

struct Entry {
    int len = 0;
    uint64_t lru = 0;
    PrefixKind kind = PrefixKind::PLAIN;
    bool pinned = false, superseded = false;
    std::vector<uint32_t> pages;
};

struct Model {
    std::vector<uint32_t> rc, free_list;
    std::vector<std::vector<uint32_t>> slots;
    std::vector<std::vector<uint32_t>> table;  // what the device page table holds
    std::vector<Entry> entries;

    Model(int pages, int n_slots, int n_entries) : rc(pages, 0), slots(n_slots), table(n_slots), entries(n_entries) {
        for (int i = pages - 1; i >= 0; --i) free_list.push_back(static_cast<uint32_t>(i));
    }
    PoolView pool() const { return {rc.data(), static_cast<int>(rc.size()), static_cast<int>(free_list.size())}; }
    std::vector<PrefixView> views() const {
        std::vector<PrefixView> v;
        for (const auto& e : entries) {
            v.push_back({e.len, e.lru, e.pinned, e.superseded, e.pages.data(), static_cast<int>(e.pages.size())});
        }
        return v;
    }
    uint32_t alloc() {
        if (free_list.empty()) return UINT32_MAX;
        uint32_t p = free_list.back();
        free_list.pop_back();
        rc[p] = 1;
        return p;
    }
    void dec(uint32_t p) { if (rc[p] > 0 && --rc[p] == 0) free_list.push_back(p); }
    void clear(int i) {
        for (uint32_t p : entries[i].pages) dec(p);
        entries[i] = Entry{};
    }
    void release(int s) {
        for (uint32_t p : slots[s]) dec(p);
        slots[s].clear();
    }
    void sync(int s, int from) {
        table[s].resize(std::max(table[s].size(), slots[s].size()), 0xDEADu);
        for (size_t i = from; i < slots[s].size(); ++i) table[s][i] = slots[s][i];
    }
    void publish(int i, int s, int n, int len, uint64_t lru, PrefixKind k) {
        clear(i);
        entries[i].len = len; entries[i].lru = lru; entries[i].kind = k;
        entries[i].pages.assign(slots[s].begin(), slots[s].begin() + n);
        for (uint32_t p : entries[i].pages) rc[p]++;
    }
    // engine.cu ensure_slot_kv_pages as upstream wrote it
    bool grow_upstream(int s, int want) {
        int old = static_cast<int>(slots[s].size());
        while (static_cast<int>(slots[s].size()) < want) {
            while (free_list.empty()) {
                int v = pick_prefix_victim(pool(), views(), EvictFor::PAGES, false);
                if (v < 0) return false;
                clear(v);
            }
            slots[s].push_back(alloc());
        }
        sync(s, old);
        return true;
    }
    bool grow_planned(int s, int want, bool ordered = true) {
        int old = static_cast<int>(slots[s].size());
        if (want <= old) return true;
        GrowthPlan plan = plan_page_growth(pool(), views(), want - old, ordered);
        if (!plan.ok) return false;
        for (int v : plan.evict) clear(v);
        while (static_cast<int>(slots[s].size()) < want) slots[s].push_back(alloc());
        sync(s, old);
        return true;
    }
    bool table_ok(int s) const {
        for (size_t i = 0; i < slots[s].size(); ++i) {
            if (i >= table[s].size() || table[s][i] != slots[s][i]) return false;
        }
        return true;
    }
    bool consistent() const {
        std::vector<uint32_t> want(rc.size(), 0);
        for (const auto& s : slots) for (uint32_t p : s) want[p]++;
        for (const auto& e : entries) for (uint32_t p : e.pages) want[p]++;
        size_t used = 0;
        for (size_t i = 0; i < rc.size(); ++i) { if (rc[i] != want[i]) return false; used += rc[i] > 0; }
        return used + free_list.size() == rc.size();
    }
};

// C2: growth that fails half way keeps the pages it took but never tells the device. The next successful growth starts after
// them, so the table keeps stale rows.
static void failed_growth_leaves_stale_rows() {
    for (int planned = 0; planned < 2; ++planned) {
        Model m(32, 2, 4);
        CHECK(m.grow_planned(0, 16));
        CHECK(m.grow_planned(1, 8));
        bool ok = planned ? m.grow_planned(1, 20) : m.grow_upstream(1, 20);  // needs 12, 8 are free
        CHECK(!ok);
        m.release(0);
        ok = planned ? m.grow_planned(1, 20) : m.grow_upstream(1, 20);
        CHECK(ok);
        CHECK(m.consistent());
        CHECK(m.table_ok(1) == (planned == 1));
    }
}

// Failed growth also threw away every stored prefix on the way.
static void failed_growth_keeps_prefixes() {
    for (int planned = 0; planned < 2; ++planned) {
        Model m(32, 3, 4);
        CHECK(m.grow_planned(0, 6));
        m.publish(0, 0, 6, 1500, 1, PrefixKind::PROMPT_END);
        m.release(0);
        CHECK(m.grow_planned(1, 20));
        bool ok = planned ? m.grow_planned(2, 14) : m.grow_upstream(2, 14);
        CHECK(!ok);
        CHECK((m.entries[0].len > 0) == (planned == 1));
        CHECK(m.consistent());
    }
}

static void victims() {
    Model m(40, 2, 5);
    CHECK(m.grow_planned(0, 12));
    m.publish(0, 0, 4, 1000, 10, PrefixKind::PROMPT_END);
    m.publish(1, 0, 8, 2048, 20, PrefixKind::INTERMEDIATE);
    m.publish(2, 0, 12, 3000, 30, PrefixKind::PROMPT_END);
    m.entries[1].superseded = true;
    // Upstream drops the oldest entry, the new order drops the superseded one
    CHECK(pick_prefix_victim(m.pool(), m.views(), EvictFor::ENTRY, false) == 0);
    CHECK(pick_prefix_victim(m.pool(), m.views(), EvictFor::ENTRY, true) == 1);
    m.release(0);
    // Pages 8..11 belong to entry 2 only, so it is the only one that frees pages at once
    CHECK(pick_prefix_victim(m.pool(), m.views(), EvictFor::PAGES, false) == 2);
    m.entries[2].pinned = true;
    CHECK(reclaimable_pages(m.pool(), m.views()) == 0);
    CHECK(pick_prefix_victim(m.pool(), m.views(), EvictFor::PAGES, false) == 0);
    m.entries[2].pinned = false;
    CHECK(reclaimable_pages(m.pool(), m.views()) == 12);
    CHECK(reclaimable_pages(m.pool(), m.views(), 2) == 0);
    CHECK(reclaimable_pages(m.pool(), m.views(), 0) == 8);
    GrowthPlan p = plan_page_growth(m.pool(), m.views(), 28 + 12, true);
    CHECK(p.ok && p.evict.size() == 3);
    p = plan_page_growth(m.pool(), m.views(), 28 + 4, true);
    CHECK(p.ok && p.evict.size() == 1 && p.evict[0] == 2);
    CHECK(!plan_page_growth(m.pool(), m.views(), 41, true).ok);
}

// A small old prefix is not sacrificed when the next victim frees enough alone.
static void no_needless_eviction() {
    Model m(32, 2, 4);
    CHECK(m.grow_planned(0, 1));
    m.publish(0, 0, 1, 200, 1, PrefixKind::PROMPT_END);
    m.release(0);
    CHECK(m.grow_planned(0, 20));
    m.publish(1, 0, 20, 5000, 2, PrefixKind::PROMPT_END);
    m.release(0);
    GrowthPlan p = plan_page_growth(m.pool(), m.views(), 25, true);  // 11 free
    CHECK(p.ok && p.evict.size() == 1 && p.evict[0] == 1);
}

static void random_run() {
    std::mt19937 rng(7);
    int stale_upstream = 0, refused = 0, grown = 0;
    for (int planned = 0; planned < 2; ++planned) {
        for (int round = 0; round < 300; ++round) {
            Model m(24 + rng() % 40, 4, 6);
            uint64_t clock = 1;
            for (int step = 0; step < 200; ++step) {
                int s = rng() % 4;
                switch (rng() % 8) {
                    case 0: m.release(s); break;
                    case 1:
                        if (!m.slots[s].empty()) {
                            int n = 1 + rng() % m.slots[s].size();
                            int v = pick_prefix_victim(m.pool(), m.views(), EvictFor::ENTRY, planned == 1);
                            for (int i = 0; i < 6; ++i) if (m.entries[i].len == 0) v = i;
                            m.publish(v, s, n, n * 256, clock++, static_cast<PrefixKind>(1 + rng() % 5));
                            m.entries[v].superseded = m.entries[v].kind == PrefixKind::INTERMEDIATE && rng() % 2;
                        }
                        break;
                    default: {
                        int want = static_cast<int>(m.slots[s].size()) + 1 + rng() % 12;
                        PoolView pv = m.pool();
                        int avail = pv.free_pages + reclaimable_pages(pv, m.views());
                        int need = want - static_cast<int>(m.slots[s].size());
                        std::vector<Entry> before = m.entries;
                        bool ok = planned ? m.grow_planned(s, want, rng() % 2) : m.grow_upstream(s, want);
                        CHECK(ok == (avail >= need));
                        if (ok) ++grown; else ++refused;
                        if (planned && !ok) {
                            for (int i = 0; i < 6; ++i) CHECK(before[i].len == m.entries[i].len);
                        }
                    }
                }
                CHECK(m.consistent());
                for (int k = 0; k < 4; ++k) {
                    if (!m.table_ok(k)) { if (planned) CHECK(!"stale page table"); else ++stale_upstream; }
                }
                if (fails) return;
            }
        }
    }
    CHECK(stale_upstream > 0);
    CHECK(refused > 100 && grown > 1000);
}

int main() {
    CHECK(pages_for_tokens(0, 256) == 0 && pages_for_tokens(1, 256) == 1 && pages_for_tokens(256, 256) == 1);
    CHECK(pages_for_tokens(257, 256) == 2 && pages_for_tokens(1025, 512) == 3);
    CHECK(held_page_headroom(4, 256, 1019) == 3 && held_page_headroom(4, 256, 1022) == 0 && held_page_headroom(4, 256, 1100) == 0);
    CHECK(held_page_headroom(2, 512, 1000) == 22);
    failed_growth_leaves_stale_rows();
    failed_growth_keeps_prefixes();
    victims();
    no_needless_eviction();
    random_run();
    std::printf("%s test_af_page_plan\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
