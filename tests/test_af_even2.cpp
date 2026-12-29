#include "af_even2.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

using namespace nc;
namespace {
using namespace nc::afm;
using Config = FusedMultiSpecCfg;
using State = FusedMultiSpecState;
using Words = std::array<int32_t, MAX_LANES>;
using Four = std::array<int32_t, EVEN2_B>;
struct Row { float p_max, top12_gap, entropy; };
using Rows = std::array<Row, PROP * MAX_LANES>;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "EVEN2 line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

Config config(Four limits = {3, 3, 3, 3}) {
    Config c{};
    c.is_master = 1;
    c.B = EVEN2_B;
    c.r_cap = 16;
    c.af_flags = F_ACTIVE | F_CONF_CAP | F_CANON;
    c.cost_k2_ms = 2.30f;
    c.cost_k3_ms = 2.10f;
    c.cost_k4_ms = 3.00f;
    c.af_cost_k1_ms = 2.00f;
    c.q_k4_thresh = 0.60f;
    for (int b = 0; b < MAX_LANES; ++b) {
        c.k_min[b] = 1;
        c.k_max[b] = b < c.B ? limits[b] : 3;
        c.target_temp[b] = 0.8f;
        for (int i = 0; i < PROP; ++i) {
            c.sw_ema[b][i] = 0.9f - 0.1f * i;
            c.draft_temp[b][i] = 0.8f;
        }
    }
    return c;
}

// Simulate the two ordered broadcasts. Neither descriptor writer can read stats
// and the worker never sees the master's survival estimates.
Four plan(Config c, const Rows& stats, int* paid = nullptr) {
    enable_even2(c, true, true, false, 0);
    CHECK(c.af_flags & F_EVEN2);
    Config peer = c;
    peer.is_master = 0;
    State s{}, t{};
    Words k{}, w{};
    const Row* none = nullptr;
    plan_even2_d1(c, stats.data(), s, k.data());
    const int mask = k[EVEN2_B];
    if (paid) *paid = mask;
    const State parent = s;
    std::copy_n(k.begin(), EVEN2_WORDS, w.begin());
    const int n = graph_d1(c, none, s, k.data());
    CHECK(n == parent.m1 && graph_d1(peer, none, t, w.data()) == n);
    for (int j = 0; j < n; ++j) {
        CHECK(s.active_d1[j] == parent.active_d1[j] && t.active_d1[j] == s.active_d1[j]);
        CHECK(mask & (1 << s.active_d1[j]));
    }
    if (n) {
        plan_even2_d2(c, stats.data(), s, k.data());
        CHECK(k[EVEN2_B] == mask && s.m1 == n);
        std::copy_n(k.begin(), EVEN2_WORDS, w.begin());
        const int m = graph_d2(c, none, s, k.data());
        CHECK(graph_d2(peer, none, t, w.data()) == m && m <= n);
        for (int j = 0; j < n; ++j) CHECK(s.active_d1[j] == t.active_d1[j]);
        for (int j = 0; j < m; ++j) {
            CHECK(s.active_d2[j] == t.active_d2[j] && k[s.active_d2[j]] == 3);
            CHECK(!j || s.active_d2[j - 1] < s.active_d2[j]);
        }
    }
    CHECK(k == w);
    int rows = 0, thirds = 0;
    Four out{};
    for (int b = 0; b < EVEN2_B; ++b) {
        CHECK(0 <= k[b] && k[b] <= c.k_max[b]);
        CHECK(k[b] < 2 || (mask & (1 << b)));
        CHECK(even2_cache_rows(b, k.data()) == ((mask & (1 << b)) ? std::max(2, k[b]) : 1));
        out[b] = k[b];
        rows += 1 + k[b];
        thirds += k[b] == 3;
    }
    CHECK(rows <= c.r_cap && thirds == s.m2 && thirds == t.m2);
    return out;
}

void scope() {
    for (int i = 0; i < 14; ++i) {
        Config c = config();
        if (i == 4) c.B = 3;
        if (i == 5) c.B = 5;
        if (i == 6) c.af_kind[0] = KIND_COPY;
        if (i == 7) c.af_kind[1] = KIND_PLAIN;
        if (i == 8) c.af_kind[2] = KIND_GREEDY;
        if (i == 9) c.target_temp[3] = 0;
        if (i == 10) c.r_cap = 15;
        if (i == 11) c.k_max[2] = 4;
        if (i == 12) c.k_min[1] = 2;
        if (i == 13) c.is_master = 0;
        const int flags = c.af_flags;
        enable_even2(c, i != 0, i != 1, i == 2, i == 3 ? 2 : 0);
        CHECK(c.af_flags == flags);
    }
}

// With the knob off compare all chosen depths, active lists and estimates with
// the parent policy, including K0, greedy, copy, fixed depths and other widths.
void parity() {
    std::mt19937 rng(17503);
    auto p = [&]() { return (rng() % 1000 + 1) * 0.001f; };
    for (int i = 0; i < 10000; ++i) {
        Config c = config();
        c.B = 2 + rng() % 7;
        c.r_cap = 4 * c.B;
        c.af_flags = rng() % 32;
        c.rho = p() * 0.20f;
        c.cliff_16_ms = c.B > 4 ? 6.5f : 0.0f;
        Rows stats{};
        for (int b = 0; b < c.B; ++b) {
            int kind = rng() % 5;
            c.af_kind[b] = kind == 1 ? KIND_COPY : kind == 2 ? KIND_GREEDY : (kind == 3 && (c.af_flags & F_K0)) ? KIND_PLAIN : KIND_MTP;
            c.af_copy_k[b] = 1 + rng() % 3;
            c.k_max[b] = 1 + rng() % 4;
            c.k_min[b] = rng() % 4 ? 1 : std::min(3, c.k_max[b]);
            for (int j = 0; j < PROP; ++j) {
                c.sw_ema[b][j] = p();
                const float pm = p();
                stats[b * PROP + j] = {pm, pm * p(), p() * 5};
            }
        }
        const int flags = c.af_flags;
        enable_even2(c, false, true, false, 0);
        CHECK(c.af_flags == flags);
        State s{}, t{};
        Words k{}, w{};
        CHECK(decide_d1(c, stats.data(), s, k.data()) == graph_d1(c, stats.data(), t, w.data()));
        CHECK(k == w && !std::memcmp(&s, &t, sizeof(s)));
        if (s.m1) {
            CHECK(decide_d2(c, stats.data(), s, k.data()) == graph_d2(c, stats.data(), t, w.data()));
            CHECK(k == w && !std::memcmp(&s, &t, sizeof(s)));
            if (s.m2 && s.m2 < c.B) {
                CHECK(decide_d3(c, stats.data(), s, k.data()) == decide_d3(c, stats.data(), t, w.data()));
                CHECK(k == w && !std::memcmp(&s, &t, sizeof(s)));
            }
        }
    }
}

void screen() {
    Rows st{};
    st.fill({0.6f, 0.5f, 0.0f});
    CHECK((plan(config(), st) == Four{2, 2, 1, 1}));  // ties, ten-row floor
    CHECK((plan(config({3, 1, 1, 1}), st) == Four{3, 1, 1, 1}));  // below floor, retain parent's third
    for (int b = 0; b < 3; ++b) st[b * PROP + 1].p_max = 0.90f;
    CHECK((plan(config(), st) == Four{2, 2, 1, 1}));  // reject weak odd row
    st.fill({1.0f, 1.0f, 0.0f});
    CHECK((plan(config({3, 3, 3, 1}), st) == Four{3, 3, 3, 1}));  // keep strong odd row
    st[1].top12_gap = st[5].top12_gap = st[9].top12_gap = 0.998f;
    CHECK((plan(config(), st) == Four{2, 2, 2, 2}));  // one third is too few
    st[9].top12_gap = 0.999f;
    CHECK((plan(config(), st) == Four{2, 2, 3, 3}));

    // Realize every parent depth vector in [0,3]^4. Move the second and third
    // draws while fixing q1 and p_max2, including on lanes losing their second.
    for (int i = 0; i < 256; ++i) {
        Config c = config();
        c.af_flags |= F_K0;
        c.rho = 0.095f;
        Rows a{}, x{};
        int expected = 0;
        for (int b = 0; b < EVEN2_B; ++b) {
            const int d = (i >> (b * 2)) & 3;
            c.k_max[b] = std::max(d, 1);
            if (!d) c.sw_ema[b][0] = 0.01f;
            if (d >= 2) expected |= 1 << b;
            a[b * PROP] = x[b * PROP] = {1, 1, 0};
            const float pm = b < 2 ? 1.0f : 0.35f;
            a[b * PROP + 1] = {pm, 0.01f, 0};
            x[b * PROP + 1] = {pm, pm, 4};
            x[b * PROP + 2] = {1, 1, 0};
        }
        int paid_a = -1, paid_x = -1;
        auto ka = plan(c, a, &paid_a), kx = plan(c, x, &paid_x);
        CHECK(paid_a == expected && paid_x == expected);
        for (int b = 0; b < EVEN2_B; ++b) {
            CHECK((ka[b] >= 2) == (kx[b] >= 2));
            CHECK((ka[b] == 0) == (((i >> (b * 2)) & 3) == 0));
            if (ka[b] < 2) x[b * PROP + 1] = a[b * PROP + 1];
            x[b * PROP + 2] = a[b * PROP + 2];
        }
        CHECK(plan(c, x) == kx);
    }
}

// Batch interface for the exact finite-vocabulary oracle in test_af_even2_law.py.
int law() {
    int d;
    while (std::scanf("%d", &d) == 1) {
        Four limits{};
        Rows st{};
        for (int b = 0; b < EVEN2_B; ++b) {
            if (b && std::scanf("%d", &d) != 1) return 2;
            limits[b] = d;
            Row& a = st[b * PROP];
            Row& z = st[b * PROP + 1];
            if (std::scanf("%f %f %f %f", &a.p_max, &a.top12_gap, &z.p_max, &z.top12_gap) != 4) return 2;
        }
        // Recreate the given parent prefix. Zero marks a draftless lane.
        // Its low prior alone vetoes it, regardless of the sampled token.
        Config c = config(limits);
        c.af_flags |= F_K0;
        c.rho = 0.05f;
        c.cost_k2_ms = c.cost_k3_ms = 0;
        for (int b = 0; b < EVEN2_B; ++b) {
            if (!limits[b]) {
                c.k_max[b] = 1;
                c.sw_ema[b][0] = 0.01f;
            }
        }
        auto k = plan(c, st);
        std::printf("%d %d %d %d\n", k[0], k[1], k[2], k[3]);
    }
    return std::feof(stdin) ? 0 : 2;
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--law")) return law();
    scope();
    parity();
    screen();
    std::puts("AF_MULTI_EVEN2 passed scope, 10000 parent decisions and 256 two-rank depth patterns");
}
