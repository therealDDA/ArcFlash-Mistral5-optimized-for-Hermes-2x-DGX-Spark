#include "af_moe_census.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>

using nc::af_moe_counts;

static void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "moe census failed at %d\n", line);
        std::exit(1);
    }
}
#define CHECK(v) check((v), __LINE__)

int main() {
    std::array<int32_t, 512> h{};
    for (const int e : {16, 512}) {
        for (const int rows : {33, 63, 64, 65, 127, 128, 129, 512, 983, 1000, 2048, 8192, 16384}) {
            for (const int stride : {0, 3, 10, 77}) {
                h.fill(0);
                for (int r = 0; r < rows; ++r)
                    for (int j = 0; j < 10; ++j) ++h[(stride * r + j) % e];
                int c64 = 0, c128 = 0, active = 0;
                for (int n : h) {
                    if (n) ++active;
                    for (int j = 0; j < n; j += 64) ++c64;
                    for (int j = 0; j < n; j += 128) ++c128;
                }
                for (int tile : {64, 128}) {
                    const int observed = tile == 64 ? c64 : c128;
                    auto z = af_moe_counts(h.data(), rows, e, tile, observed);
                    CHECK(z.valid && z.active == active && z.c64 == c64 && z.c128 == c128);
                    CHECK(z.slots == 10LL * rows && z.peak == *std::max_element(h.begin(), h.end()));
                    CHECK(!af_moe_counts(h.data(), rows, e, tile, observed + 1).valid);
                }
            }
        }
    }
    h.fill(0);
    std::fill_n(h.begin(), 10, 1000);
    CHECK(!af_moe_counts(nullptr, 1000, 512, 128, 80).valid);
    CHECK(!af_moe_counts(h.data(), 1000, 513, 128, 80).valid);
    CHECK(!af_moe_counts(h.data(), 1000, 9, 128, 80).valid);
    CHECK(!af_moe_counts(h.data(), 1000, 512, 32, 80).valid);
    CHECK(!af_moe_counts(h.data(), 0, 512, 128, 80).valid);
    h[1] = 999;
    CHECK(!af_moe_counts(h.data(), 1000, 512, 128, 80).valid);
    h[20] = 1;
    CHECK(!af_moe_counts(h.data(), 1000, 16, 128, 81).valid);
    h[20] = -1;
    h[1] = 1001;
    CHECK(!af_moe_counts(h.data(), 1000, 512, 128, 80).valid);
    std::puts("moe census: validated 208 histograms and malformed controls");
}
