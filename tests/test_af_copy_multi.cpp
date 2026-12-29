// Host coverage of the layout used by both ranks in AF_MULTI_COPY6.
#include "af_copy_multi.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>

using namespace nc;
using namespace nc::afm;
#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (0)

namespace {
struct Stats {
    float p_max, top12_gap, entropy;
};

void limits() {
    REQUIRE(copy_row_cap(2, 0, 32, false) == 14);
    REQUIRE(copy_row_cap(3, 0, 32, false) == 21);
    REQUIRE(copy_row_cap(4, 0, 32, false) == 20);
    REQUIRE(copy_row_cap(4, 0, 32, true) == 28);
    REQUIRE(copy_row_cap(5, 0, 32, false) == 25);
    REQUIRE(copy_row_cap(6, 99, 21, true) == 21);
    REQUIRE(copy_row_cap(7, 5, 32, false) == 14);
    REQUIRE(copy_row_cap(8, 0, 32, true) == 32);
    REQUIRE(copy_row_cap(8, 23, 0, true) == 16);
    CopyLane plan[] = {{1, 6, 8}, {2, 6, 12}, {2, 6, 5}, {0, 6, 15}, {1, 4, 6}, {3, 0, 0}};
    REQUIRE(promote_copies(plan, 6, 22) == 22);
    REQUIRE(plan[0].k == 4 && plan[1].k == 6 && plan[2].k == 2);
    REQUIRE(plan[3].k == 0 && plan[4].k == 1 && plan[5].k == 3);
    REQUIRE(promote_copies(plan, 6, 32) == 27);
    REQUIRE(plan[0].k == 6 && plan[4].k == 4 && plan[3].k == 0);
    REQUIRE(promote_copies(plan, 6, 18) == 27); // no silent demotion

    FusedMultiSpecCfg c{};
    c.B = 2;
    c.r_cap = 9;
    c.af_flags = F_ACTIVE | F_COPY6;
    c.af_kind[0] = KIND_COPY;
    c.k_max[0] = c.af_copy_k[0] = COPY_MAX;
    c.k_max[1] = PROP;
    c.k_min[1] = 1;
    REQUIRE(copy_wave(c).valid);
    int32_t pair[] = {6, 1};
    REQUIRE(valid_copy_result(c, pair, 9));
    REQUIRE(!valid_copy_result(c, pair, 8));
    pair[0] = 5;
    REQUIRE(!valid_copy_result(c, pair, 8));
    pair[0] = 6;
    pair[1] = 2;
    REQUIRE(!valid_copy_result(c, pair, 10));
    c.k_min[1] = 2;
    REQUIRE(!copy_wave(c).valid);
    c.k_min[1] = 1;
    c.af_flags |= F_EVEN2;
    REQUIRE(!copy_wave(c).valid);
    c.af_flags = F_ACTIVE | F_COPY6 | F_PREWARM;
    REQUIRE(!copy_wave(c).valid);
    c.af_flags = F_ACTIVE | F_COPY6;
    c.af_copy_k[0] = c.k_max[0] = 7;
    c.r_cap = 32;
    REQUIRE(!copy_wave(c).valid);
    c.k_max[0] = 5;
    REQUIRE(!copy_wave(c).valid);
    c.af_copy_k[0] = 5;
    c.af_kind[1] = KIND_PLAIN;
    c.k_max[1] = 0;
    REQUIRE(!copy_wave(c).valid);
    c.af_flags |= F_K0;
    REQUIRE(copy_wave(c).valid && copy_wave(c).count == 0);
    c.B = 9;
    REQUIRE(!copy_wave(c).valid);
    c.B = 1;
    REQUIRE(!copy_wave(c).valid);
    for (int a = 0; a <= MAX_LANES; ++a) {
        REQUIRE((copy_key(a) & 0xffffffffULL) == 0 && copy_key(a) < (1ULL << 44));
        for (int b = 0; b < a; ++b) REQUIRE(copy_key(a) != copy_key(b));
    }
}

void decisions() {
    int configs = 0, rejected = 0, all_copy = 0, chosen4 = 0, plain = 0, empty_mtp = 0;
    bool widths[MAX_LANES + 1]{};
    Stats stats[MAX_LANES * PROP];
    for (auto& st : stats) st = {0.95f, 0.91f, 0.1f};
    for (int B = 2; B <= MAX_LANES; ++B) {
        for (int mask = 1; mask < (1 << B); ++mask) {
            for (int mode = 0; mode < 12; ++mode) {
                for (int limit = 1; limit <= COPY_MAX; ++limit) {
                    FusedMultiSpecCfg c{};
                    c.B = B;
                    c.af_flags = F_ACTIVE | F_COPY6 | (mode % 3 ? F_K0 : 0);
                    c.rho = 0.1f;
                    c.af_cost_k1_ms = mode % 3 == 2 ? 12.0f : 0.0f;
                    c.q_k4_thresh = 0.5f;
                    c.cliff_16_ms = mode % 2 ? 6.5f : 0.0f;
                    int min_rows = B, gpu_count = 0;
                    for (int b = 0; b < B; ++b) {
                        int g = ((b + mode) % 4 == 0) ? KIND_GREEDY : 0;
                        if (mask & (1 << b)) {
                            c.af_kind[b] = KIND_COPY | g;
                            c.k_max[b] = c.af_copy_k[b] = limit;
                            min_rows += limit;
                        } else if ((c.af_flags & F_K0) && (b + mode) % 5 == 0) {
                            c.af_kind[b] = KIND_PLAIN | g;
                        } else {
                            c.af_kind[b] = KIND_MTP | g;
                            c.k_max[b] = mode >= 9 ? 2 : PROP;
                            c.k_min[b] = mode >= 9 ? 2 : 1;
                            for (float& e : c.sw_ema[b]) e = 0.83f;
                            min_rows += c.k_min[b];
                            ++gpu_count;
                        }
                    }
                    FusedMultiSpecCfg old = c;
                    old.af_flags &= ~F_COPY6;
                    CopyWave original = copy_wave(old);
                    REQUIRE(original.valid && original.count == B && original.mask == (1 << B) - 1);
                    for (int b = 0; b < B; ++b) REQUIRE(original.row[b] == b && original.lane[b] == b);
                    for (int cap : {min_rows - 1, min_rows, std::min(ROW_LIMIT, min_rows + 2), ROW_LIMIT}) {
                        c.r_cap = cap;
                        CopyWave w = copy_wave(c);
                        REQUIRE(w.minimum == min_rows);
                        if (cap < min_rows || cap > ROW_LIMIT) {
                            REQUIRE(!w.valid);
                            ++rejected;
                            continue;
                        }
                        REQUIRE(w.valid && w.count == gpu_count);
                        ++configs;
                        widths[w.count] = true;
                        if (mask + 1 == (1 << B)) ++all_copy;
                        FusedMultiSpecState s{};
                        int32_t k[MAX_LANES]{};
                        const int m1 = decide_d1(c, stats, s, k);
                        REQUIRE(m1 >= 0 && m1 <= w.count);
                        int m2 = 0;
                        if (m1) m2 = decide_d2(c, stats, s, k);
                        REQUIRE(m2 >= 0 && m2 <= m1);
                        if (m2 && decide_d3(c, stats, s, k) >= 0) ++chosen4;
                        int rows = B, sparse = 0, ai = 0;
                        for (int b = 0; b < B; ++b) {
                            const int kind = kind_of(c, b);
                            rows += k[b];
                            REQUIRE(k[b] >= 0 && k[b] <= c.k_max[b]);
                            REQUIRE(bool(w.mask & (1 << b)) == (kind == KIND_MTP));
                            if (kind == KIND_MTP) {
                                REQUIRE(w.row[b] == ai && w.lane[ai] == b);
                                ++ai;
                                if (!greedy_of(c, b)) sparse += k[b];
                                if (!k[b]) ++empty_mtp;
                                REQUIRE(cache_rows(c.af_flags, c.af_kind[b], k[b]) == std::max(1, k[b]));
                            } else {
                                REQUIRE(w.row[b] == -1 && k[b] == c.k_max[b]);
                                if (kind == KIND_PLAIN) ++plain;
                                REQUIRE(cache_rows(c.af_flags, c.af_kind[b], k[b]) == 0);
                                REQUIRE(cache_rows(old.af_flags, old.af_kind[b], k[b]) == 1);
                            }
                        }
                        REQUIRE(ai == w.count && sparse <= w.sparse && rows <= cap);
                        REQUIRE(valid_copy_result(c, k, rows));
                    }
                }
            }
        }
    }
    REQUIRE(all_copy && chosen4 && plain && empty_mtp && rejected);
    for (int n = 0; n < MAX_LANES; ++n) REQUIRE(widths[n]);
    std::printf("copy6: %d valid plans, %d rejected, %d all-copy, %d GPU K4, %d plain and %d MTP K0 lanes\n",
                configs, rejected, all_copy, chosen4, plain, empty_mtp);
}
} // namespace

int main() {
    limits();
    decisions();
}
