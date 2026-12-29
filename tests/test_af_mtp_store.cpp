// Reference selection for MTP-only cache stores. No CUDA headers required.
#include "af_mtp_store.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace nc;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

namespace {
constexpr int limit = 4194304;
struct Batch {
    static constexpr int MAX_LANES = 32;
    int num_lanes, max_rows, total_rows;
    int row0[MAX_LANES], rows[MAX_LANES], start_pos[MAX_LANES];
    int kv_cache[MAX_LANES], idx_cache[MAX_LANES], page_table[MAX_LANES];
};

void pages(int start, int rows) {
    int count[2]{};
    for (int r = 0; r < 2; ++r) {
        int prev = -1;
        af_mtp_owned_pages(r, start, rows, [&](int i, int n) {
            CHECK(i > prev && n > 0 && i + n <= rows);
            CHECK((start + i) / 256 == (start + i + n - 1) / 256);
            CHECK(((start + i) / 256) % 2 == r);
            count[r] += n;
            prev = i + n - 1;
        });
    }
    CHECK(count[0] + count[1] == rows);
}

void lanes(const Batch& in) {
    std::vector<int> seen(in.total_rows);
    for (int r = 0; r < 2; ++r) {
        af_mtp_owned_lanes(r, in, [&](const Batch& out) {
            CHECK(out.num_lanes > 0 && out.num_lanes <= Batch::MAX_LANES);
            int max_rows = 0, sum = 0;
            for (int b = 0; b < out.num_lanes; ++b) {
                int l = out.page_table[b] - 101;
                CHECK(l >= 0 && l < in.num_lanes);
                CHECK(out.kv_cache[b] == in.kv_cache[l] && out.idx_cache[b] == in.idx_cache[l]);
                int i = out.row0[b] - in.row0[l];
                CHECK(i >= 0 && out.rows[b] > 0 && i + out.rows[b] <= in.rows[l]);
                CHECK(out.start_pos[b] == in.start_pos[l] + i);
                for (int j = 0; j < out.rows[b]; ++j) {
                    CHECK(((out.start_pos[b] + j) / 256) % 2 == r);
                    CHECK(++seen[out.row0[b] + j] == 1);
                }
                max_rows = std::max(max_rows, out.rows[b]);
                sum += out.rows[b];
            }
            CHECK(out.total_rows == sum && out.max_rows == max_rows);
        });
    }
    for (int c : seen) CHECK(c == 1);
}
} // namespace

int main() {
    for (int p = 0; p < 512; ++p)
        for (int t = 0; t <= 2048; ++t) pages(p, t);
    for (int t = 1; t <= 4097; ++t) pages(limit - t, t);
    pages(0, limit);
    std::mt19937 rng(297);
    for (int trial = 0; trial < 5000; ++trial) {
        Batch b{};
        b.num_lanes = trial % 33;
        // Include an empty batch, all lanes on a single rank and more
        // than MAX_LANES owned spans, in addition to typical catch-up rows.
        for (int l = 0; l < b.num_lanes; ++l) {
            b.rows[l] = 1 + rng() % (trial % 10 == 0 ? 2048 : 4);
            b.start_pos[l] = trial % 10 == 1 ? 256 : rng() % (limit - b.rows[l] + 1);
            b.row0[l] = b.total_rows;
            b.total_rows += b.rows[l];
            b.max_rows = std::max(b.max_rows, b.rows[l]);
            b.kv_cache[l] = 2 * l + 5; b.idx_cache[l] = 3 * l + 1; b.page_table[l] = l + 101;
        }
        lanes(b);
    }
    std::puts("MTP owner pages and packed lanes passed");
}
