#include "af_kv_split.h"

#include <algorithm>
#include <cstdio>
#include <vector>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    using namespace nc;
    REQUIRE(KvsWire{}.version != KVS_BULK_VERSION);
    for (int rails : {1, 2}) {
        REQUIRE(kvs_bulk_agree(0, 0, rails) && kvs_bulk_agree(32768, 32768, rails));
        REQUIRE(!kvs_bulk_agree(0, 32768, rails) && !kvs_bulk_agree(32768, 0, rails));
        REQUIRE(kvs_bulk_agree(32768, 65536, rails) == (rails == 1));
        REQUIRE(kvs_bulk_agree(65536, 32768, rails) == (rails == 1));
    }
    // Count every row on its actual owner independently of kvs_n_local.
    int owner[2]{};
    constexpr int max_length = 4194304;
    for (int n = 0; n <= max_length; ++n) {
        if (n) ++owner[((n - 1)/256) % 2];
        const int live = n <= 2048 ? 0 : std::min(2048, std::max(owner[0], owner[1]));
        const int slots = kvs_bulk_units(n)*16;
        REQUIRE(live <= slots && slots < live + 16 && slots <= 2048);
        if (n <= 2048) REQUIRE(slots == 0);
    }
    REQUIRE(kvs_bulk_units(2049) == 65 && kvs_bulk_units(3840) == 128);
    REQUIRE(!kvs_bulk_eligible(0, true, 1, 32768) && !kvs_bulk_eligible(33, true, 1, 32768));
    int cases = 0;
    for (int rows = 1; rows <= 32; ++rows) {
        const int q = 64 + 8192*rows, full = q + rows*8192;
        for (int rails : {1, 2}) {
            for (int cut : {4096, 32768, q-1, q, q+1, (q+full)/2, full-1, full, full+1}) {
                REQUIRE(!kvs_bulk_eligible(rows, false, rails, cut));
                const bool active = kvs_bulk_eligible(rows, true, rails, cut);
                REQUIRE(active == (rails == 1 || ((full >= cut) == (q >= cut))));
                for (int u = 0; u <= 128*rows; ++u) {
                    const int bytes = int(kvs_bulk_bytes(rows, u));
                    REQUIRE(q <= bytes && bytes <= full && bytes == q + 64*u);
                    if (active && rails == 2) REQUIRE((bytes >= cut) == (full >= cut));
                    ++cases;
                }
            }
        }
    }
    // Reuse the same dirty message for a full, a mixed and an empty list.
    // The two ranks have different live prefixes. Both must restore the
    // identical fixed-stride zero-padded lists of the original selector.
    for (int rank : {0, 1}) {
        std::vector<int> slot(32*2048, -7);
        for (int rep = 0; rep < 3; ++rep) {
            int end = 0;
            for (int r = 0; r < 32; ++r) {
                const int v = rep == 0 ? 8192 : rep == 2 ? 23 : 1777 + 97*r;
                const int count = v <= 2048 ? 0 : std::min(2048, kvs_n_local(v, rank));
                const int width = 16*kvs_bulk_units(v);
                for (int i = 0; i < width; ++i) slot[end+i] = i < count ? r*2048+i+1 : 0;
                for (int i = 0; i < 2048; ++i)
                    REQUIRE((i < width ? slot[end+i] : 0) == (i < count ? r*2048+i+1 : 0));
                end += width;
            }
            REQUIRE(end <= 32*2048);
        }
    }
    std::printf("bulk ordinal lists checked %d lengths and %d payload/rail cases\n", max_length + 1, cases);
}
