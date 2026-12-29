#include "af_moe_thin.h"
#include <algorithm>
#include <cstdio>
#include <limits>
#include <vector>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    using namespace nc;
    constexpr size_t room = 512 * 22528 * 2;
    int cases = 0, bounds = 0;
    for (int mode = -1; mode <= 3; ++mode)
        for (bool decode : {false, true})
            for (bool strict : {false, true})
                for (int t = -1; t <= 66; ++t)
                    for (int e : {-1, 0, 1, 9, 10, 64, 511, 512, 513})
                        for (int h : {0, 127, 128, 1792, 3584, 4096, 22528, 22656})
                            for (int l : {0, 128, 1535, 1536, 2048, 22528, 22656}) {
                                const bool enable = decode && !strict && (mode == 1 || mode == 2) &&
                                    t > 8 && t < 65 && e >= 10 && e <= 512 &&
                                    h > 0 && h <= 22528 && h % 128 == 0 && l > 0 && l <= 22528 && l % 128 == 0 &&
                                    static_cast<long long>(t) * 40 * l <= static_cast<long long>(room);
                                const int want = enable ? 16 / mode : 0;
                                REQUIRE(af_moe_thin_width(mode, decode, strict, t, e, h, l, room) == want);
                                ++cases;
                            }
    constexpr size_t limit = 64 * 10 * 1536 * sizeof(float);
    REQUIRE(af_moe_thin_width(1, true, false, 64, 512, 3584, 1536, limit - 1) == 0);
    REQUIRE(af_moe_thin_width(1, true, false, 64, 512, 3584, 1536, limit) == 16);
    REQUIRE(af_moe_thin_width(2, true, false, 9, 512, 1792, std::numeric_limits<int>::max(), room) == 0);

    // Independent DP over every partition of <=640 routes into <=512
    // experts, including empty slots. One more route can introduce a new
    // expert or extend the last group. A new group in an existing expert
    // always has one full group before it.
    for (int width : {8, 16}) {
        std::vector<int> best(641, 0);
        for (int e = 1; e <= 512; ++e) {
            std::vector<int> next(best);
            for (int n = 1; n <= 640; ++n) {
                next[n] = std::max(next[n], best[n - 1] + 1);
                if (n > width) next[n] = std::max(next[n], next[n - width] + 1);
                REQUIRE(next[n] == af_moe_thin_bound(n, e, width));
                ++bounds;
            }
            best.swap(next);
        }
    }
    std::printf("thin expert dispatch %d cases and %d group bounds passed\n", cases, bounds);
}
