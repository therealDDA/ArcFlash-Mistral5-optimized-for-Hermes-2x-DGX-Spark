#include "af_decode_split.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

using nc::af_decode_n128_splits;
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

// Reference table from the original N128 host launcher. Keep it independent
// of the switch so that either arm drifting outside the experiment fails.
static int original(int n, int k, int m) {
    int nb = n >> 7, kb = k >> 7;
    if (nb < 1 || nb > 512 || kb < 4) return 1;
    int sk;
    if (m <= 8)
        sk = nb <= 8 ? 4 : nb <= 16 ? 2 : nb >= 64 && nb <= 96 ? 2 : 1;
    else
        sk = nb <= 8 ? 6 : nb <= 16 ? 4 : nb <= 32 ? 3 : nb <= 48 ? 2 : 1;
    return std::min(sk, std::max(kb / 2, 1));
}

int main() {
    unsigned long long total = 0, changed = 0;
    for (int m : {0, 1, 7, 8, 9, 12, 16, 17, 20, 24, 32, 33, 64})
        for (int nb = 0; nb <= 514; ++nb)
            for (int kb = 0; kb <= 96; ++kb)
                for (int pad : {-1, 0, 1, 127}) {
                    const int n = nb * 128 + pad, k = kb * 128 + pad;
                    const int before = original(n, k, m);
                    const int after = af_decode_n128_splits(n, k, m, true);
                    REQUIRE(af_decode_n128_splits(n, k, m, false) == before);
                    const bool eligible = m > 8 && n >= 2176 && n < 4224 && k >= 768;
                    REQUIRE((before != after) == eligible);
                    if (eligible) {
                        REQUIRE(before == 3 && after == 2);
                        ++changed;
                    }
                    ++total;
                }
    REQUIRE(changed && changed < total);
    for (int n : {2176, 2816, 3584, 4096}) {
        REQUIRE(af_decode_n128_splits(n, 5632, 8, true) == 1);
        REQUIRE(af_decode_n128_splits(n, 5632, 9, true) == 2);
        REQUIRE(af_decode_n128_splits(n, 5632, 9, false) == 3);
        REQUIRE(af_decode_n128_splits(n, 640, 9, false) == 2);
        REQUIRE(af_decode_n128_splits(n, 384, 9, true) == 1);
    }
    std::printf("split-K: %llu selections, %llu changed from 3 to 2\n", total, changed);
}
