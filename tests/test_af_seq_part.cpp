// Row ownership of the sequence-parallel prefill (include/af_seq_part.h): every chunk length from 1 to 32768 on 2, 3 and
// 4 ranks, and the four-rank case against the formulas upstream had hard coded.
#include "af_seq_part.h"

#include <algorithm>
#include <cstdio>
#include <vector>

using namespace nc;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { if (g_fail++ < 20) { std::printf("  FAIL %s:%d %s ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

// Verbatim copy of the upstream helper and of the geometry its launchers computed.
static int upstream_global_row(int oi, int rank, int n_full_macros, int q_tail) {
    const int full_owned = n_full_macros << 7;
    if (oi < full_owned) {
        const int m = oi >> 7;
        const int j = oi & 127;
        return (m << 9) + (rank << 7) + j;
    } else {
        const int j = oi - full_owned;
        return (n_full_macros << 9) + rank * q_tail + j;
    }
}

static void check_partition(int T, int W, std::vector<int>& seen, int stamp) {
    const SeqPart p(T, W);
    CHECK(p.macro == 128 * W, "T=%d W=%d", T, W);
    CHECK(p.n_owned * W >= T && (p.n_owned - 1) * W < T + W * W, "T=%d W=%d owned=%d", T, W, p.n_owned);
    CHECK(p.q_tail >= 0 && p.q_tail <= 128, "T=%d W=%d q_tail=%d", T, W, p.q_tail);
    int covered = 0;
    for (int r = 0; r < W; ++r) {
        int prev = -1, valid = 0;
        for (int oi = 0; oi < p.n_owned; ++oi) {
            const int g = p.global_row(oi, r);
            CHECK(g > prev, "T=%d W=%d r=%d oi=%d", T, W, r, oi);                  // ascending, so compact rows keep order
            prev = g;
            if (g >= T) continue;
            CHECK(valid == oi, "T=%d W=%d r=%d oi=%d: padding before a real row", T, W, r, oi);
            CHECK(seen[g] != stamp, "T=%d W=%d row %d owned twice", T, W, g);
            seen[g] = stamp;
            valid++; covered++;
        }
        CHECK(valid == p.n_valid(r), "T=%d W=%d r=%d valid=%d n_valid=%d", T, W, r, valid, p.n_valid(r));
        CHECK(p.global_row(p.n_owned - 1, r) < T + W * W, "T=%d W=%d r=%d", T, W, r);
    }
    CHECK(covered == T, "T=%d W=%d covered=%d", T, W, covered);
    // The macro view used by the launchers addresses the same rows.
    int own = 0;
    for (int m = 0; m < p.n_macros(); ++m) {
        CHECK(p.own_base(m) == own, "T=%d W=%d m=%d", T, W, m);
        for (int r = 0; r < W; ++r) {
            CHECK(p.global_row(own, r) == p.row_base(m) + r * p.q_rows(m), "T=%d W=%d m=%d r=%d", T, W, m, r);
            CHECK(p.global_row(own + p.q_rows(m) - 1, r) == p.row_base(m) + r * p.q_rows(m) + p.q_rows(m) - 1, "T=%d W=%d m=%d r=%d", T, W, m, r);
        }
        own += p.q_rows(m);
    }
    CHECK(own == p.n_owned, "T=%d W=%d", T, W);
}

int main() {
    constexpr int T_MAX = 32768;
    std::vector<int> seen(T_MAX + 64, 0);
    int stamp = 0;
    for (int W : {2, 3, 4}) for (int T = 1; T <= T_MAX; ++T) {
        // Every row for short chunks and around macro boundaries, a stride through the rest (ownership of full macros does
        // not depend on T).
        const int rem = T % (128 * W);
        if (T <= 3072 || rem <= 5 || rem >= 128 * W - 5 || T % 37 == 0) check_partition(T, W, seen, ++stamp);
        const SeqPart p(T, W);
        CHECK(W * p.n_owned <= T + W * W - 1 + W, "T=%d W=%d", T, W);
        CHECK(p.n_owned <= (T_MAX + W - 1) / W, "T=%d W=%d: owned rows exceed MAX_BATCH / world", T, W);
    }
    for (int T = 1; T <= T_MAX; ++T) {                      // four ranks: identical to upstream
        const SeqPart p(T, 4);
        const int n_full = T / 512, rem = T % 512, q_tail = rem > 0 ? (rem + 3) / 4 : 0;
        CHECK(p.n_full == n_full && p.q_tail == q_tail && p.n_owned == n_full * 128 + q_tail, "T=%d", T);
        CHECK(p.n_macros() == n_full + (q_tail > 0 ? 1 : 0), "T=%d", T);
        const int step = T % 101 == 0 ? 1 : 97;
        for (int r = 0; r < 4; ++r) for (int oi = 0; oi < p.n_owned; oi += step)
            CHECK(p.global_row(oi, r) == upstream_global_row(oi, r, n_full, q_tail), "T=%d r=%d oi=%d", T, r, oi);
    }
    // Splitting at a multiple of the macro (the 4096-row units of the trunk) leaves ownership unchanged.
    for (int W : {2, 4}) for (int T = 1; T <= T_MAX; T += (T < 9000 ? 1 : 53)) for (int U : {1024, 2048, 4096}) {
        const SeqPart p(T, W);
        int own = 0;
        for (int u0 = 0; u0 < T; u0 += U) {
            const SeqPart q(std::min(U, T - u0), W);
            for (int r = 0; r < W; ++r) for (int oi : {0, q.n_owned / 2, q.n_owned - 1})
                CHECK(u0 + q.global_row(oi, r) == p.global_row(own + oi, r), "T=%d W=%d U=%d u0=%d r=%d oi=%d", T, W, U, u0, r, oi);
            CHECK(own == u0 / W, "T=%d W=%d U=%d u0=%d", T, W, U, u0);
            own += q.n_owned;
        }
        CHECK(own == p.n_owned, "T=%d W=%d U=%d", T, W, U);
    }
    // Message lists: contiguous, no empty message, none above the limit. 16 entries were the upstream table size.
    int most = 0;
    for (int rows = 0; rows <= T_MAX; ++rows) for (int step : {1, 127, 128, 512, 1024, 13107}) {
        const SeqChunks c(rows, step);
        if (rows > 2000 && step < 100) continue;
        int off = 0;
        for (int i = 0; i < c.count(); ++i) { CHECK(c.base(i) == off && c.rows(i) > 0 && c.rows(i) <= step, "rows=%d step=%d i=%d", rows, step, i); off += c.rows(i); }
        CHECK(off == rows, "rows=%d step=%d", rows, step);
        if (step == 512) most = std::max(most, SeqChunks(SeqPart::owned_rows(rows, 2), step).count());
    }
    CHECK(most == 32, "shortcut messages at 32768 rows on two ranks: %d", most);
    CHECK(SeqPart(0, 2).n_owned == 0 && SeqPart(0, 2).n_macros() == 0 && SeqPart(-5, 2).n_owned == 0, "empty chunk");
    std::printf("test_af_seq_part: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
