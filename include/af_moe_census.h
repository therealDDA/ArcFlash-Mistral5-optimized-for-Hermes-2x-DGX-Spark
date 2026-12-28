#pragma once
// Host check of the native ten-way K128 routing histogram. No expert or token identifiers leave this routine.
#include <cstdint>

namespace nc {

struct AfMoeCounts {
    int active = 0, peak = 0;
    int64_t slots = 0, c64 = 0, c128 = 0;
    bool valid = false;
};

inline AfMoeCounts af_moe_counts(const int32_t* counts, int rows, int experts, int tile, int observed) {
    AfMoeCounts out;
    if (!counts || rows <= 0 || experts < 10 || experts > 512 || (tile != 64 && tile != 128)) return out;
    for (int i = 0; i < 512; ++i) {
        const int n = counts[i];
        if (n < 0 || n > rows || (i >= experts && n != 0)) return out;
        if (!n) continue;
        ++out.active;
        if (n > out.peak) out.peak = n;
        out.slots += n;
        out.c64 += 1 + (n - 1) / 64;
        out.c128 += 1 + (n - 1) / 128;
    }
    out.valid = out.slots == 10LL * rows && (tile == 64 ? out.c64 : out.c128) == observed;
    return out;
}

} // namespace nc
