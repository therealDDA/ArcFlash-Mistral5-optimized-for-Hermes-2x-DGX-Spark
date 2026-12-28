// Host test for the planning behind AF_AR_TRAIN, AF_DSA_AG_PACK and AF_BALANCED_CHUNKS (include/af_trunk_plan.h).
#include "af_trunk_plan.h"

#include <cstdio>
#include <utility>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { if (fails++ < 20) { std::printf("FAIL %s:%d %s  ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

// Rows per pass of the FITQ prefill GEMM, copy of choose_fitq_prefill_m_chunk (src/kernels/fitq_kernels.cu)
static int fitq_pass(int M, int K) {
    const size_t cap = (size_t(512) * 22528 * 2 / K) / 64 * 64;
    if (size_t(M) <= cap) return M;
    const size_t n = (M + cap - 1) / cap;
    return int(std::min(cap, ((M + n - 1) / n + 255) / 256 * 256));
}

using Tiles = std::vector<std::pair<int, int>>;     // first row, rows of every aux GEMM
static void add_tiles(Tiles& t, int r0, int rows, int K, int max_tile) {   // the loops of emit_wide_a8_and_mixer
    const int m_big = fitq_pass(rows, K), tile = std::min(max_tile, m_big);
    for (int m0 = 0; m0 < rows; m0 += m_big) {
        const int mb = std::min(m_big, rows - m0);
        for (int k0 = 0; k0 < mb; k0 += tile) t.push_back({r0 + m0 + k0, std::min(tile, mb - k0)});
    }
}

static void check_events(const AfTrainPlan& p, int T, int rpp) {
    const size_t pairs = T / rpp;
    CHECK(p.n >= 1 && p.n <= AF_TRAIN_MAX && p.row_end[p.n - 1] == T, "T %d n %d", T, p.n);
    for (int s = 0; s < p.n; ++s) {
        CHECK(p.row_end[s] > p.row_begin(s), "T %d stripe %d", T, s);
        CHECK(s == 0 || p.after_pairs[s] >= p.after_pairs[s - 1], "T %d stripe %d", T, s);
        // the rows are complete after that many pairs, or the event waits for the end of the all-reduce
        CHECK(p.after_pairs[s] == pairs + 1 || (p.after_pairs[s] <= pairs && p.after_pairs[s] * rpp >= size_t(p.row_end[s])), "T %d stripe %d", T, s);
        CHECK(p.after_pairs[s] <= pairs || size_t(p.row_end[s]) > pairs * rpp, "T %d stripe %d waits too long", T, s);
        CHECK(p.after_pairs[s] == 0 || (p.after_pairs[s] - 1) * rpp < size_t(p.row_end[s]), "T %d stripe %d waits too long", T, s);
    }
}

static void test_train() {
    const int rpp = 512;
    int stripes_16k = 0;
    for (int K : {5632, 2560, 6144}) for (int max_tile : {1024, 512, 2048}) for (int T = 1025; T <= 16384; T += (T < 4096 || T > 16000) ? 1 : 7) {
        const int win3 = T >= 15360 ? 12 : T >= 11264 ? 10 : T >= 6656 ? 6 : T >= 4608 ? 5 : T >= 3072 ? 3 : 1;
        const int other = T >= 3072 ? 2 : 1;
        for (int split_pairs : {win3, other}) {
            const int split = split_pairs * rpp;
            if (T - split <= 16) continue;
            Tiles up;
            add_tiles(up, 0, split, K, std::min(max_tile, split));
            add_tiles(up, split, T - split, K, max_tile);
            for (int knob = 1; knob <= 16; ++knob) {
                const AfTrainPlan p = af_train_plan_tiles(T, split, fitq_pass(split, K), std::min(max_tile, split),
                                                          fitq_pass(T - split, K), max_tile, knob * rpp, rpp);
                if (p.n < 2) continue;                       // the engine keeps the upstream split
                check_events(p, T, rpp);
                Tiles mine;
                for (int s = 0; s < p.n; ++s) add_tiles(mine, p.row_begin(s), p.row_end[s] - p.row_begin(s), K, max_tile);
                CHECK(mine == up, "K %d tile %d T %d split %d knob %d", K, max_tile, T, split, knob);
                if (K == 5632 && max_tile == 1024 && T == 16384 && split_pairs == 12 && knob == 4) stripes_16k = p.n;
            }
        }
        for (int knob = 1; knob <= 16; ++knob) check_events(af_train_plan_rows(T, knob * rpp, rpp), T, rpp);
    }
    CHECK(stripes_16k >= 6, "stripes %d", stripes_16k);
    std::printf("train: T 16384, 4 pairs: %d stripes\n", stripes_16k);
    CHECK(af_train_plan_tiles(16384, 0, 1024, 1024, 1024, 1024, 2048, rpp).n == 0, "no split");
    CHECK(af_train_plan_rows(0, 2048, rpp).n == 0, "no rows");
}

static void test_dsa() {
    CHECK(af_dsa_high_bits(65535) == 0 && af_dsa_high_bits(65536) == 0 && af_dsa_high_bits(65537) == 1, "bits");
    CHECK(af_dsa_high_bits(131072) == 1 && af_dsa_high_bits(131073) == 2 && af_dsa_high_bits(262144) == 2, "bits");
    CHECK(af_dsa_high_bits(262145) == 4 && af_dsa_high_bits(1048576) == 4 && af_dsa_high_bits(1048577) == 8, "bits");
    CHECK(af_dsa_high_bits(4194304) == 8 && af_dsa_high_bits(1 << 24) == 8 && af_dsa_high_bits((1 << 24) + 1) == -1, "bits");
    CHECK(af_dsa_has_sentinel(65535, 0) && !af_dsa_has_sentinel(65536, 0) && af_dsa_has_sentinel(65537, 1), "sentinel");
    const size_t cap = 2u << 20;
    for (int b : {0, 1, 2, 4, 8}) {
        const size_t rb = af_dsa_row_bytes(2048, b);
        CHECK(rb == 4096 + 256u * b, "row bytes");
        for (int rows = 1; rows <= 512; ++rows) {
            const int m = af_dsa_msg_rows(rows, rb, cap), n = (rows + m - 1) / m;
            CHECK(m >= 1 && m * rb <= cap && n * m >= rows && (n - 1) * m < rows, "b %d rows %d", b, rows);
            CHECK(size_t(n) == (rows * rb + cap / rb * rb - 1) / (cap / rb * rb), "b %d rows %d messages %d", b, rows, n);
        }
    }
    CHECK(af_dsa_msg_rows(512, 4096 + 256, cap) == 256, "two halves");
}

static void test_balanced() {
    // Walks a prompt the way the scheduler does. Returns the chunk count.
    auto walk = [](int pos, int len, int chunk, int ckpt, bool balanced, int& smallest) {
        int n = 0;
        smallest = chunk;
        while (pos < len && n < 1000) {
            int cur = std::min(chunk, len - pos);
            if (balanced && len - pos > chunk) cur = af_balanced_chunk_len(pos, len, chunk, ckpt);
            CHECK(cur >= 1 && cur <= chunk && pos + cur <= len, "pos %d len %d cur %d", pos, len, cur);
            if (balanced && ckpt > pos && ckpt < len) CHECK(pos + cur <= ckpt || cur == std::min(chunk, len - pos), "crosses the checkpoint");
            if (ckpt > pos && pos + cur > ckpt) cur = ckpt - pos;
            pos += cur;
            smallest = std::min(smallest, cur);
            ++n;
        }
        CHECK(pos == len, "end %d of %d", pos, len);
        return n;
    };
    int small0, small1;
    for (int chunk : {16384, 8192}) for (int pos : {0, 100, 256, 4096, 5000}) for (int len = pos + 1; len < 140000; len += (len % 16384 < 300 ? 1 : 173))
        for (int ckpt : {-1, 0, len - 40, len / 512 * 256}) {
            const int a = walk(pos, len, chunk, ckpt, false, small0), b = walk(pos, len, chunk, ckpt, true, small1);
            CHECK(b <= a, "pos %d len %d ckpt %d: %d chunks instead of %d", pos, len, ckpt, b, a);
            CHECK(small1 >= small0 || small1 >= 256 || ckpt > 0, "pos %d len %d ckpt %d: smallest %d, was %d", pos, len, ckpt, small1, small0);
        }
    walk(0, 131072, 16384, -1, true, small1);
    CHECK(small1 == 16384, "a multiple of the chunk size does not change");
    CHECK(walk(0, 131105, 16384, -1, true, small1) == 9 && small1 > 14000, "smallest %d", small1);
    CHECK(af_balanced_chunk_len(0, 131105, 16384, -1) == 14592, "%d", af_balanced_chunk_len(0, 131105, 16384, -1));
    CHECK(af_first_stop(0, 100, {0, -1, 0}) == -1 && af_first_stop(0, 100, {100, 120}) == -1, "unset or behind the prompt");
    CHECK(af_first_stop(10, 100, {10, 60, 40}) == 40 && af_first_stop(40, 100, {10, 60, 40}) == 60 && af_first_stop(60, 100, {10, 60, 40}) == -1, "the next one");
}

int main() {
    test_train();
    test_dsa();
    test_balanced();
    std::printf("%s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails != 0;
}
