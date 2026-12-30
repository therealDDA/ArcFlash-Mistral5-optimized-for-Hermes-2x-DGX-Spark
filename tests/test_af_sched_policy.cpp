// Host test for admission, prefill order and the choice of a stalled session, including a simulation of the pool deadlock that
// upstream's 16 page admission check allows.
#include "af_page_plan.h"
#include "af_sched_policy.h"

#include <algorithm>
#include <cstdio>
#include <deque>
#include <random>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

struct Req { int plen, out; };
struct Sess { int plen, out, pos = 0, gen = 0, held = 0, reserve = 0; };

struct SimResult { int finished = 0, rejected = 0; bool deadlock = false; int peak = 0; };

// Every session grows page by page as it prefills (4,096 token chunks) and decodes. No prefix is stored, so no page can be
// reclaimed: the worst case.
static SimResult simulate(std::deque<Req> q, int pages, int P, int slots, bool planned) {
    SimResult r;
    std::vector<Sess> act;
    int free_pages = pages;
    AdmitLimits lim;
    lim.page_tokens = P; lim.capacity_pages = pages; lim.max_seq_len = 1 << 20; lim.out_reserve = 8192;
    int idle_rounds = 0;
    while (!q.empty() || !act.empty()) {
        while (!q.empty() && static_cast<int>(act.size()) < slots) {
            Req f = q.front();
            if (planned) {
                AdmitState st;
                st.active_sessions = static_cast<int>(act.size());
                st.free_pages = free_pages;
                for (const auto& s : act) st.owed_pages += std::max(0, s.reserve - s.held);
                AdmitAsk ask{f.plen, f.out, 0};
                Admit a = admit_request(ask, st, lim);
                if (a == Admit::REJECT) { ++r.rejected; q.pop_front(); continue; }
                if (a == Admit::WAIT) break;
                act.push_back({f.plen, f.out, 0, 0, 0, admit_need_pages(ask, lim)});
            } else {
                int min_pages = std::min(16, (f.plen + P - 1) / P + 2);
                if (!act.empty() && free_pages < min_pages) break;
                act.push_back({f.plen, f.out});
            }
            q.pop_front();
        }
        r.peak = std::max(r.peak, static_cast<int>(act.size()));
        bool progress = false;
        for (size_t i = 0; i < act.size();) {
            Sess& s = act[i];
            int step = s.pos < s.plen ? std::min(4096, s.plen - s.pos) : 1;
            int need = pages_for_tokens(s.pos + step + 2, P) - s.held;
            if (need <= free_pages) {
                if (need > 0) { free_pages -= need; s.held += need; }
                s.pos += step;
                if (s.pos > s.plen) ++s.gen;
                progress = true;
            }
            if (s.pos >= s.plen && s.gen >= s.out) {
                free_pages += s.held;
                ++r.finished;
                act.erase(act.begin() + static_cast<long>(i));
            } else {
                ++i;
            }
        }
        idle_rounds = progress ? 0 : idle_rounds + 1;
        if (idle_rounds > 2) { r.deadlock = true; return r; }
    }
    return r;
}

static void admission() {
    // Eight 128K prompts against a pool of 600K tokens
    std::deque<Req> q(8, Req{131072, 256});
    SimResult up = simulate(q, 600 * 1024 / 256, 256, 8, false);
    CHECK(up.deadlock && up.finished == 0);  // upstream: all are admitted and none can finish
    SimResult af = simulate(q, 600 * 1024 / 256, 256, 8, true);
    CHECK(!af.deadlock && af.finished == 8 && af.peak == 4);
    af = simulate(q, 600 * 1024 / 512, 512, 8, true);
    CHECK(!af.deadlock && af.finished == 8);

    std::mt19937 rng(3);
    for (int i = 0; i < 200; ++i) {
        std::deque<Req> r;
        int n = 4 + rng() % 20;
        for (int k = 0; k < n; ++k) r.push_back({1 + static_cast<int>(rng() % 200000), 1 + static_cast<int>(rng() % 300)});
        SimResult s = simulate(r, 200 + rng() % 1500, 256, 8, true);
        CHECK(!s.deadlock && s.finished + s.rejected == n);
    }
}

static void limits() {
    AdmitLimits lim;
    lim.page_tokens = 256; lim.capacity_pages = 100; lim.max_seq_len = 20000;
    AdmitState idle;
    idle.free_pages = 100;
    std::string why;
    CHECK(admit_request({19999, 1, 0}, idle, lim, &why) == Admit::YES);
    CHECK(admit_request({20000, 1, 0}, idle, lim, &why) == Admit::REJECT && why.find("context_length_exceeded") == 0);
    lim.capacity_pages = 40;
    CHECK(admit_request({10232, 1, 0}, idle, lim, &why) == Admit::YES);
    CHECK(admit_request({10233, 1, 0}, idle, lim, &why) == Admit::REJECT && why.find("context_exceeds_pool") == 0);
    lim.slot_max_tokens = 5000;
    CHECK(admit_request({5000, 1 << 20, 0}, idle, lim, &why) == Admit::YES);
    CHECK(admit_request({5001, 1, 0}, idle, lim, &why) == Admit::REJECT && why.find("5000") != std::string::npos);
    lim.slot_max_tokens = 0;
    lim.capacity_pages = 1000;
    lim.max_seq_len = 1 << 20;
    CHECK(admit_need_pages({1000, 100, 0}, lim) == 6);
    CHECK(admit_need_pages({1000, 1 << 20, 0}, lim) == (1000 + 8192 + 8 + 255) / 256 + 1);
    // Shared full pages are not charged, and pages promised to running sessions are not given away
    AdmitState busy;
    busy.active_sessions = 1; busy.free_pages = 10; busy.reclaimable = 0; busy.owed_pages = 4;
    CHECK(admit_request({1000, 100, 0}, busy, lim) == Admit::YES);
    busy.owed_pages = 5;
    CHECK(admit_request({1000, 100, 0}, busy, lim) == Admit::WAIT);
    CHECK(admit_request({1000, 100, 300}, busy, lim) == Admit::YES);
    busy.active_sessions = 0;
    CHECK(admit_request({1000, 100, 0}, busy, lim) == Admit::YES);
}

static void order() {
    CHECK(pick_prefill({}) == -1);
    CHECK(pick_prefill({{0, 128000, 0.0}, {1, 900, 0.0}, {2, 5000, 0.0}}) == 1);
    CHECK(pick_prefill({{0, 128000, 90.0}, {1, 900, 0.0}}) == 0);
    CHECK(pick_prefill({{3, 100, 0.0}, {1, 100, 0.0}}) == 3);
    // Eight equal prompts at 3,500 tokens per second: shortest remaining first finishes them one after another
    auto mean_finish = [](bool srpt) {
        std::vector<PrefillCand> c;
        for (int i = 0; i < 8; ++i) c.push_back({i, 131072, 0.0});
        double t = 0.0, sum = 0.0;
        int rr = 0, left = 8;
        while (left > 0) {
            std::vector<PrefillCand> live;
            for (auto& x : c) if (x.remaining > 0) { x.waited_s = t; live.push_back(x); }
            int s = srpt ? pick_prefill(live) : -1;
            for (int k = 0; !srpt && k < 8; ++k) {
                int j = (rr + k) % 8;
                if (c[j].remaining > 0) { s = j; rr = j + 1; break; }
            }
            int64_t n = std::min<int64_t>(16384, c[s].remaining);
            c[s].remaining -= n;
            t += static_cast<double>(n) / 3500.0;
            if (c[s].remaining == 0) { sum += t; --left; }
        }
        return sum / 8.0;
    };
    double rr = mean_finish(false), sr = mean_finish(true);
    std::printf("mean finish of 8 x 128K at 3,500 tok/s: round robin %.0f s, AF_PREFILL_ORDER %.0f s (arithmetic)\n", rr, sr);
    CHECK(sr < 0.65 * rr);
}

static void stalled() {
    CHECK(pick_stalled({}, 3).slot == -1);
    StallChoice c = pick_stalled({{0, 5, true}, {1, 9, false}, {2, 7, true}}, 3);
    CHECK(c.slot == 2 && c.park);
    c = pick_stalled({{0, 5, false}, {1, 9, false}}, 3);
    CHECK(c.slot == 1 && !c.park);
    c = pick_stalled({{0, 5, true}}, 1);
    CHECK(c.slot == 0 && !c.park);
}

static void rows() {
    // Upstream's four without the fix, or when no lane may draft four tokens
    CHECK(multi_trunk_rows(false, true, 2, 7, false, false) == 4);
    CHECK(multi_trunk_rows(true, false, 2, 6, false, false) == 4);
    // The mixes where a bound that counts two rows for every other lane is too small
    CHECK(multi_trunk_rows(true, true, 2, 1 + 5, true, false) == 5);
    CHECK(multi_trunk_rows(true, true, 2, 5 + 1, true, false) == 5);
    CHECK(multi_trunk_rows(true, true, 8, 3 + 5, false, true) == 5);   // captured for 8 lanes, 2 of them are active
    CHECK(multi_trunk_rows(true, true, 2, 0, false, false) == 5);      // row count not known yet

    // Every mix the scheduler can run: 2 to 8 active lanes, one of them may draft four tokens, the graph may be captured for more lanes
    long mixes = 0;
    for (int active = 2; active <= 8; ++active)
        for (int longest = 1; longest <= 5; ++longest)
            for (int plain = 0; plain <= 1; ++plain) {
                const int least = plain ? 1 : 2, most = std::min(longest, 4);
                if (longest < least) continue;
                for (int R = longest + (active - 1) * least; R <= longest + (active - 1) * most; ++R)
                    for (int lanes = active; lanes <= 8; ++lanes, ++mixes)
                        CHECK(multi_trunk_rows(true, true, lanes, R, plain != 0, lanes > active) >= longest);
            }
    CHECK(mixes > 1000);
}

static void idle_chunk() {
    CHECK(idle_chunk_path(16384, 2048, false, 0) == IdleChunk::WHOLE);
    CHECK(idle_chunk_path(16384, 2048, false, 4) == IdleChunk::SPLIT);
    CHECK(idle_chunk_path(2048, 2048, false, 4) == IdleChunk::WHOLE);     // fits a cursor slice, a pause gains nothing
    CHECK(idle_chunk_path(16384, 2048, true, 4) == IdleChunk::SEQ);       // the sequence trunk is not split
    CHECK(idle_chunk_path(16384, 2048, true, 0) == IdleChunk::SEQ);
}

int main() {
    rows();
    idle_chunk();
    admission();
    limits();
    order();
    stalled();
    std::printf("%s test_af_sched_policy\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
