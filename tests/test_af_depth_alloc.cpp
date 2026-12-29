// Host tests of include/af_depth_alloc.h, the draft depths that rank 0 picks outside the fused graphs, and of AF_ALLOC_RETRY.
//   1. Parity: with the knob at 0 the decisions are those of the allocator as it stood in engine.cu before it moved.
//   2. The trap: eight greedy lanes with 12 hits in 24 first drafts never draft again.
//   3. The way out with the knob, what consistently hard text pays, which row counts it needs, and where the retry stays away.
// The text is synthetic: every first draft hits with a fixed probability. Milliseconds are the allocator's own prices. Neither says how
// fast the machine is.
#include "af_depth_alloc.h"
#include "af_multi_decide.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { if (++fails <= 20) { std::printf("FAIL line %d: %s ", __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

// As the scheduler calls it for Flash on two Sparks. cal: AF_ALLOC_TP2_CAL
static std::vector<int> choose(const std::vector<LaneDepthInput>& in, bool cal = true) {
    std::vector<int> k;
    allocate_multi_stream_depths_v3(in, 3, true, true, true, 16, 256, 2048, true, k, true, false, cal);
    return k;
}

// ---- 1. parity ----------------------------------------------------------------------------------------------------------------------------
// FNV-1a over the depths of 20,000 random cohorts. PARENT is the value of the function text of commit 98389d5, compiled with this generator
// at -O0 and -O3, with and without fused multiply-add. Only raw mt19937 values are used, so it does not depend on the C++ library.
template <class Input, class Alloc>
static uint64_t decisions(Alloc alloc, long* changed = nullptr) {
    std::mt19937 g(98389);
    auto U = [&](float lo, float hi) { return lo + (hi - lo) * static_cast<float>(g() >> 8) / 16777216.0f; };
    auto I = [&](int lo, int hi) { return lo + static_cast<int>(g() % static_cast<uint32_t>(hi - lo + 1)); };
    uint64_t h = 1469598103934665603ull;
    for (int it = 0; it < 20000; ++it) {
        std::vector<Input> in(it % 3 == 0 ? 8 : I(1, 16));
        const float mid = U(0.1f, 0.95f);                       // lanes of one cohort are alike, that is where the choice is close
        for (auto& x : in) {
            x.sw_ema[0] = std::min(0.99f, std::max(0.01f, mid + U(-0.25f, 0.25f)));
            for (int d = 1; d < 4; ++d) x.sw_ema[d] = x.sw_ema[d - 1] * U(0.4f, 0.95f);
            x.p_ema         = x.sw_ema[0];
            x.is_greedy     = I(0, 1) != 0;
            x.probe_counter = I(0, 3) == 0 ? I(0, 40) : 0;
            x.mtp_synced    = I(0, 19) != 0;
            x.kv_headroom   = I(0, 9) == 0 ? I(0, 2) : 3;
            if (I(0, 7) == 0) { x.copy_k = I(1, 3); x.copy_match_len = I(3, 12); }
        }
        std::vector<int> k;
        alloc(in, 3, true, true, true, 16, 256, 2048, true, k, true, false, it % 2 == 0);
        for (int x : k) h = (h ^ static_cast<uint64_t>(x + 1)) * 1099511628211ull;
        if (changed) for (int x : k) changed[x > 3 ? 3 : x]++;
    }
    return h;
}

#ifndef AF_DEPTH_ALLOC_PARENT                                   // set by a program that includes this file to run another allocator through decisions()
constexpr uint64_t PARENT = 0x4306d8233857575dull;

static void test_parity() {
    long seen[4] = {};
    const uint64_t h = decisions<LaneDepthInput>(allocate_multi_stream_depths_v3, seen);
    CHECK(h == PARENT, "%016llx", static_cast<unsigned long long>(h));
    CHECK(seen[0] > 3000 && seen[1] > 3000 && seen[2] > 3000 && seen[3] > 3000, "%ld %ld %ld %ld", seen[0], seen[1], seen[2], seen[3]);
    DepthRetry r;
    for (r.idle = 0; r.idle < 1000; ++r.idle) CHECK(!r.due(0), "the knob at 0 asks for a draft after %d steps", r.idle);
    std::printf("parity: 20000 cohorts as before the move, lanes with 0/1/2/3 drafts: %ld %ld %ld %ld\n", seen[0], seen[1], seen[2], seen[3]);
}

// ---- lanes over time ----------------------------------------------------------------------------------------------------------------------
struct Lane {
    float sw[4] = {0.63f, 0.41f, 0.26f, 0.18f};                 // a greedy reply starts with these
    int zero = 0;                                               // plain_probe_count of the scheduler
    DepthRetry retry;
};
// The averages after a step without a copied draft, as the scheduler updates them (engine.cu, "Update per-depth Rao-Blackwellized survival")
static void learn(float* sw, int k, int hits) {
    for (int d = 0; d < 4; ++d) {
        if (d < k) {
            sw[d] = 0.80f * sw[d] + 0.20f * (d < hits ? 1.0f : 0.0f);
        } else if (d > 0) {
            const float ratio = d == 1 ? 0.64f : (d == 2 ? 0.68f : 0.70f);
            sw[d] = 0.85f * sw[d] + 0.15f * (sw[d - 1] * ratio);
        }
    }
}
static std::vector<LaneDepthInput> inputs(const std::vector<Lane>& lanes, int n) {
    std::vector<LaneDepthInput> in(lanes.size());
    for (size_t b = 0; b < lanes.size(); ++b) {
        std::memcpy(in[b].sw_ema, lanes[b].sw, sizeof in[b].sw_ema);
        in[b].is_greedy     = true;
        in[b].probe_counter = lanes[b].zero;
        in[b].af_retry      = lanes[b].retry.due(n);
    }
    return in;
}
// One decode step with AF_ALLOC_RETRY=n. hit(b): does the next draft token of lane b hit?
template <class Hit>
static std::vector<int> step(std::vector<Lane>& lanes, int n, Hit hit, bool cal = true) {
    const std::vector<int> k = choose(inputs(lanes, n), cal);
    for (size_t b = 0; b < lanes.size(); ++b) {
        Lane& l = lanes[b];
        int hits = 0;
        while (hits < k[b] && hit(static_cast<int>(b))) ++hits;
        l.zero = k[b] ? 0 : l.zero + 1;
        if (n > 0) l.retry.note(n, k[b], hits);
        if (k[b]) learn(l.sw, k[b], hits);
    }
    return k;
}
static int sum(const std::vector<int>& k) { int s = 0; for (int x : k) s += x; return s; }

// Eight greedy lanes after three steps. The first drafts of the lanes hit as in lab/notes/greedy-absorb.log: 000 010 100 and five times 110.
static std::vector<Lane> trapped(int n, bool cal = true) {
    static const char* history[8] = {"000", "010", "100", "110", "110", "110", "110", "110"};
    std::vector<Lane> lanes(8);
    for (int t = 0; t < 3; ++t) {
        const std::vector<int> k = step(lanes, n, [&](int b) { return history[b][t] == '1'; }, cal);
        if (cal) for (int b = 0; b < 8; ++b) CHECK(k[b] == 1, "step %d lane %d has %d drafts", t, b, k[b]);
    }
    return lanes;
}

static void test_trap() {
    std::vector<Lane> lanes = trapped(0);
    static const float want[8] = {0.32256f, 0.48256f, 0.45056f, 0.61056f, 0.61056f, 0.61056f, 0.61056f, 0.61056f};
    for (int b = 0; b < 8; ++b) CHECK(std::fabs(lanes[b].sw[0] - want[b]) < 1e-5f, "lane %d %.6f", b, lanes[b].sw[0]);
    CHECK(sum(choose(inputs(lanes, 0), false)) == 24, "with upstream's prices the same lanes draft three tokens each");
    for (int t = 0; t < 5000; ++t) {
        const int d = sum(step(lanes, 0, [](int) { return true; }));    // every draft would hit
        CHECK(d == 0, "step %d has %d drafts", t, d);
    }
    // Eight lanes that miss twice are enough, too
    std::vector<Lane> twice(8);
    for (int t = 0; t < 2; ++t) step(twice, 0, [](int) { return false; });
    CHECK(std::fabs(twice[0].sw[0] - 0.4032f) < 1e-5f && sum(choose(inputs(twice, 0))) == 0, "%.6f", twice[0].sw[0]);
    // Up to four lanes the allocator always gives one token, so there is nothing to retry
    for (int B = 1; B <= 4; ++B) {
        std::vector<Lane> few(static_cast<size_t>(B));
        for (int t = 0; t < 200; ++t) for (int k : step(few, 0, [](int) { return false; })) CHECK(k >= 1, "%d lanes", B);
    }
    std::printf("trap: 12 of 24 first drafts hit, then 0 drafts in 5000 steps although every one of them would hit\n");
}

static void test_way_out() {
    for (int n : {1, 3, 7, 15}) {
        std::vector<Lane> lanes = trapped(n);
        int tries = 0, t = 0;
        for (; t < 400; ++t) {
            const bool own = sum(choose(inputs(lanes, 0))) > 0;         // without the retry
            const std::vector<int> k = step(lanes, n, [](int) { return true; });
            if (own) break;
            if (sum(k) == 0) continue;
            ++tries;
            CHECK((t + 1) % (n + 1) == 0, "n=%d: a try after step %d", n, t);
            for (int b = 0; b < 8; ++b) CHECK(k[b] == 1, "n=%d: lanes that stopped together try together, lane %d has %d", n, b, k[b]);
        }
        CHECK(tries >= 1 && tries <= 2, "n=%d: %d tries", n, tries);
        for (int i = 0; i < 100; ++i) CHECK(sum(step(lanes, n, [](int) { return true; })) >= 8, "n=%d: drafting stops again", n);
        std::printf("way out, every draft hits, AF_ALLOC_RETRY=%d: the allocator drafts by itself again after %d steps and %d tries\n", n, t, tries);
    }
}

// Lanes that all start in the trap, 60 replies of `steps` steps. A first draft hits with probability p, a second and third with the same.
struct Seen { double drafts, idle; };
static Seen reply(int n, double p, int steps) {
    long drafts = 0, idle = 0;
    for (int r = 0; r < 60; ++r) {
        std::mt19937 g(1000 + r);
        std::vector<Lane> lanes = trapped(n);
        for (int t = 0; t < steps; ++t) {
            const std::vector<int> k = step(lanes, n, [&](int) { return g() < p * 4294967296.0; });
            for (int x : k) { drafts += x; idle += x == 0; }
        }
    }
    const double all = 60.0 * steps * 8;
    return {drafts / all, idle / all};
}

static void test_text() {
    // 0.64 is what the pair measured for first drafts of sampled prose with 8 clients
    const Seen off = reply(0, 0.64, 200), on = reply(7, 0.64, 200), easy = reply(7, 0.8, 200);
    CHECK(off.drafts == 0 && off.idle == 1, "%.4f", off.drafts);
    CHECK(on.drafts > 0.25 && easy.drafts > 0.8, "%.3f %.3f", on.drafts, easy.drafts);
    std::printf("200 steps from the trap, drafts per lane and step with 0 and 7: %.2f and %.2f at a hit rate of 0.64, %.2f and %.2f at 0.8\n",
                off.drafts, on.drafts, 0.0, easy.drafts);
    double last = 1;
    for (double p : {0.3, 0.2, 0.1, 0.0}) {
        const Seen s = reply(7, p, 1000);
        CHECK(s.drafts < last && s.drafts < 0.05, "hit rate %.1f: %.4f drafts per lane and step", p, s.drafts);
        last = s.drafts;
        std::printf("hard text, hit rate %.1f, 1000 steps: a draft in one of %.0f steps of a lane, one of 8 without the back-off\n", p, 1 / s.drafts);
    }
}

static void test_back_off() {
    // Nothing hits: the distances of the tries, and all lanes stay in step
    std::vector<Lane> lanes = trapped(7);
    std::vector<int> at;
    for (int t = 1; t <= 1000; ++t) {
        const std::vector<int> k = step(lanes, 7, [](int) { return false; });
        if (sum(k)) { at.push_back(t); CHECK(sum(k) == 8, "step %d: %d drafts", t, sum(k)); }
    }
    const std::vector<int> want = {8, 16, 32, 64, 128, 256, 384, 512, 640, 768, 896};
    CHECK(at == want, "%zu tries", at.size());
    // The text turns easy: the next try is at most 16 distances away, and one hit brings back the shortest one
    int wait = 0;
    while (sum(step(lanes, 7, [](int) { return true; })) == 0 && wait < 1000) ++wait;
    CHECK(wait < 128, "%d", wait);
    CHECK(lanes[0].retry.wait(7) == 7, "%d", lanes[0].retry.wait(7));
    // Lanes with different distances share steps: every try falls on a multiple of n + 1
    lanes = trapped(7);
    for (int t = 1; t <= 400; ++t) {
        const std::vector<int> k = step(lanes, 7, [](int b) { return b == 7; });
        if (sum(choose(inputs(lanes, 0)))) break;
        CHECK(sum(k) == 0 || t % 8 == 0, "step %d: %d drafts", t, sum(k));
    }
    // One miss does not lengthen the distance, the allocator's own misses do not count, a hit forgets all of them
    DepthRetry r;
    r.note(7, 1, 0); r.note(7, 1, 0);                         CHECK(r.misses == 0 && r.wait(7) == 7, "%d", r.misses);
    for (int i = 0; i < 7; ++i) { CHECK(!r.due(7), "%d", i); r.note(7, 0, 0); }
    CHECK(r.due(7), "after 7 steps"); r.note(7, 1, 0);        CHECK(r.misses == 1 && r.wait(7) == 7 && !r.due(7), "%d", r.wait(7));
    for (int i = 0; i < 7; ++i) r.note(7, 0, 0);
    r.note(7, 1, 0);                                          CHECK(r.wait(7) == 15, "%d", r.wait(7));
    r.note(7, 3, 1);                                          CHECK(r.wait(7) == 7 && r.idle == 0, "%d", r.wait(7));
    r = DepthRetry{};
    for (int i = 0; i < 100000; ++i) r.note(1000, r.due(1000), 0);
    CHECK(r.misses == DepthRetry::MAX_DOUBLINGS + 1 && r.wait(1000) == 16015, "%d %d", r.misses, r.wait(1000));
    std::printf("back-off, nothing hits, AF_ALLOC_RETRY=7: tries at steps 8 16 32 64 128 256 384 ..., %zu in 1000 steps\n", at.size());
}

// Each number of rows is a graph of its own, captured inside the first step that needs it. From 9 lanes on the allocator therefore has few of them.
static void test_row_counts() {
    for (int B : {8, 9, 10, 12, 16, 28}) {
        bool seen[2][33] = {};
        double share[2] = {};
        int longest = 0;                                        // steps of one lane without a draft, with the retry
        for (int n : {0, 7}) {
            long drafts = 0;
            for (int r = 0; r < 50; ++r) {
                std::mt19937 g(2000 + r);
                std::vector<Lane> lanes(static_cast<size_t>(B));
                for (int t = 0; t < 256; ++t) {
                    const int d = sum(step(lanes, n, [&](int) { return g() < 0.64 * 4294967296.0; }));
                    drafts += d;
                    seen[n > 0][B + d] = true;
                    if (B >= 9) CHECK(d % 4 == 0 || d == B, "%d lanes, AF_ALLOC_RETRY=%d: %d drafts", B, n, d);
                    if (n) for (const Lane& l : lanes) longest = std::max(longest, l.zero);
                }
            }
            share[n > 0] = static_cast<double>(drafts) / (50.0 * 256 * B);
        }
        int count[2] = {};
        for (int n : {0, 1}) for (bool x : seen[n]) count[n] += x;
        if (B >= 9) CHECK(count[1] <= (32 - B) / 4 + 2, "%d lanes: %d row counts", B, count[1]);
        CHECK(share[1] > share[0], "%d lanes: %.3f and %.3f", B, share[0], share[1]);
        CHECK(longest <= 2 * 127, "%d lanes: a lane had no draft for %d steps", B, longest);
        std::printf("%d lanes, hit rate 0.64, 0 and 7: %d and %d row counts, %.2f and %.2f drafts per lane and step, at most %d steps without one\n",
                    B, count[0], count[1], share[0], share[1], longest);
    }
    // One lane of nine that stands still beside eight that draft does not have to wait for three others: a draft for every lane is a choice, too
    int alone = 0;
    for (int w = 5; w < 60; ++w) {
        std::vector<LaneDepthInput> in(9);
        for (size_t b = 0; b < 9; ++b) for (int d = 0; d < 4; ++d) in[b].sw_ema[d] = (b == 4 ? 0.01f * static_cast<float>(w) : 0.62f) / static_cast<float>(1 << d);
        if (sum(choose(in)) != 8) continue;
        ++alone;
        in[4].af_retry = true;
        const std::vector<int> k = choose(in);
        CHECK(k[4] == 1 && sum(k) == 9, "%d drafts", sum(k));
    }
    CHECK(alone > 10, "%d", alone);
}

static void test_stays_away() {
    // The retry only turns a zero into a one, and not where the allocator could not have done so
    std::mt19937 g(4);
    auto I = [&](int lo, int hi) { return lo + static_cast<int>(g() % static_cast<uint32_t>(hi - lo + 1)); };
    long given = 0;
    for (int it = 0; it < 5000; ++it) {
        std::vector<LaneDepthInput> in(static_cast<size_t>(I(1, 32)));
        for (auto& x : in) {
            x.sw_ema[0] = 0.01f * static_cast<float>(I(5, 90));
            for (int d = 1; d < 4; ++d) x.sw_ema[d] = 0.65f * x.sw_ema[d - 1];
            x.mtp_synced  = I(0, 5) != 0;
            x.kv_headroom = I(0, 4) == 0 ? 0 : 3;
            if (I(0, 5) == 0) { x.copy_k = I(1, 3); x.copy_match_len = I(3, 12); }
        }
        const std::vector<int> a = choose(in);
        for (auto& x : in) x.af_retry = I(0, 1) != 0;
        const std::vector<int> b = choose(in);
        const bool groups = in.size() >= 9;
        int rows = static_cast<int>(in.size()) + sum(b), left = 0, each = 0;
        for (size_t i = 0; i < in.size(); ++i) {
            const bool may = in[i].af_retry && in[i].copy_k == 0 && in[i].mtp_synced && in[i].kv_headroom >= 1;
            CHECK(b[i] == a[i] || (a[i] == 0 && b[i] == 1 && may), "%d lanes, lane %zu: %d and %d", static_cast<int>(in.size()), i, a[i], b[i]);
            given += b[i] != a[i];
            left  += may && b[i] == 0;
            each  += in[i].kv_headroom >= 1 && (in[i].copy_k > 0 || in[i].mtp_synced);
        }
        CHECK(rows <= 32, "%d rows", rows);
        CHECK(left == 0 || rows == 32 || (groups && left < 4) || in.size() > 28 || (groups && rows + 4 > 32), "%d lanes, %d rows, %d due lanes got nothing",
              static_cast<int>(in.size()), rows, left);
        CHECK(!groups || a == b || sum(b) % 4 == 0 || sum(b) == each, "%d lanes: %d drafts with the retry, %d without", static_cast<int>(in.size()), sum(b), sum(a));
        if (in.size() > 28) CHECK(sum(b) == 0, "%d lanes run without drafts by rule", static_cast<int>(in.size()));
    }
    CHECK(given > 1500, "%ld", given);
    // The fused graph has a way out of its own: the average drifts back after every step without a draft (AF_MULTI_K0)
    FusedMultiSpecCfg c{};
    c.B = 8; c.af_flags = afm::F_ACTIVE | afm::F_K0 | afm::F_B8; c.af_kind[0] = afm::KIND_GREEDY; c.k_min[0] = 1; c.k_max[0] = 3;
    c.rho = 0.147f; c.af_cost_k1_ms = 2.0f;                     // the defaults of AF_MULTI_B8_RHO8 and AF_MULTI_K0_C1_US
    const struct { float p_max, top12_gap, entropy; } st[4] = {};  // a greedy lane does not look at them
    int t = 0;
    for (c.sw_ema[0][0] = 0.0f; t < 1000 && afm::wants_k0(c, st, 0); ++t) c.sw_ema[0][0] = afm::ema_after_k0(c.sw_ema[0][0]);
    CHECK(t > 0 && t <= 40, "%d", t);
    std::printf("stays away from copies, a full context, lanes without a drafter and more than 32 rows. A greedy lane of the fused graph is back after %d steps at most\n", t);
}

int main() {
    // the allocator reads these once
    for (const char* n : {"NC_MAX_VERIFY_ROWS", "NC_PARTIAL_SPEC_BUCKETS", "NC_FLASH_V5_SHAPE_ALLOC", "NC_FLASH_V5_PRE_K4", "NC_ALLOW_K0", "NC_FORCE_K0",
                          "NC_PARTIAL_SPEC_MAX_B", "NC_FLASH_V7_MULTI_B8", "NC_ALLOC_R_BASE", "NC_ALLOC_R_EXTRA", "AF_ALLOC_DENSE_US", "AF_ALLOC_EXP_US"}) unsetenv(n);
    test_parity();
    test_trap();
    test_way_out();
    test_text();
    test_back_off();
    test_row_counts();
    test_stays_away();
    std::printf(fails ? "af depth alloc: %d failures\n" : "af depth alloc: ok\n", fails);
    return fails ? 1 : 0;
}
#endif
