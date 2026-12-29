#pragma once
// Host side of AF_MULTI_COPY6. Based on the copy-lane design in
// hackenschere's NemoChonk-Engine #64, adapted to ArcFlash's mixed verifier.
#include "af_multi_decide.h"

#include <algorithm>
#include <cstdint>

namespace nc {
namespace afm {

// Only copied tokens can occupy entries 5 and 6. They have Dirac probability
// one and never index the four GPU proposal slots. Entry 7 remains the sink.
constexpr int F_COPY6 = 128;
constexpr int COPY_MAX = 6;
constexpr int ROW_LIMIT = 32;
static_assert(COPY_MAX < WIN_UNUSED && WIN_UNUSED < WIN && PROP == 4);
static_assert(SequenceState::GDP_SPEC_MAX >= COPY_MAX && SequenceState::GDP_RING_SLOTS >= COPY_MAX + 1);

inline int copy_row_cap(int lanes, int override_rows, int packed, bool only_copies) {
    const int ceiling = std::clamp(packed, 16, ROW_LIMIT);
    const int normal = (only_copies || lanes <= 3) ? (COPY_MAX + 1) * lanes : 5 * lanes;
    return std::min(ceiling, override_rows > 0 ? std::max(2 * lanes, override_rows) : normal);
}

struct CopyLane {
    int k = 0;       // planned depth, including non-copy lanes
    int copied = 0;  // matched tokens, bounded by the actual KV room
    int match = 0;   // length of the matching suffix
};

// Keep every row that the allocator already granted. Promote long matches
// before sampling, never consuming a reserved next step of another lane.
inline int promote_copies(CopyLane* lanes, int n, int cap) {
    int rows = n;
    bool done[MAX_LANES]{};
    for (int b = 0; b < n; ++b) rows += lanes[b].k;
    while (rows < cap) {
        int best = -1;
        for (int b = 0; b < n; ++b) {
            const auto& v = lanes[b];
            if (done[b] || v.k <= 0 || v.match < 6 || v.copied < 4 || v.k >= std::min(COPY_MAX, v.copied)) continue;
            if (best < 0 || v.match > lanes[best].match) best = b;
        }
        if (best < 0) break;
        auto& v = lanes[best];
        const int added = std::min(cap - rows, std::min(COPY_MAX, v.copied) - v.k);
        rows += added;
        v.k += added;
        done[best] = true;
    }
    return rows;
}

struct CopyWave {
    int count = 0;
    int mask = 0;
    int lane[MAX_LANES]{}; // compact MTP row -> logical lane
    int row[MAX_LANES]{};  // logical lane -> MTP row, or -1
    int minimum = 0;
    int sparse = 0;
    bool valid = false;
};

// Both ranks compute the same map. The order of logical lanes is data, never
// part of the graph key. The number of active rows does select code shape.
inline CopyWave copy_wave(const FusedMultiSpecCfg& c) {
    CopyWave w;
    const bool compact = (c.af_flags & F_COPY6) != 0;
    if (c.B < 2 || c.B > MAX_LANES) return w;
    int copies = 0;
    bool has_four = false;
    for (int b = 0; b < c.B; ++b) {
        const int kind = kind_of(c, b);
        w.row[b] = -1;
        ++w.minimum;
        if (compact && kind == KIND_COPY) {
            if (c.af_copy_k[b] < 1 || c.af_copy_k[b] > COPY_MAX || c.k_max[b] != c.af_copy_k[b]) return w;
            ++copies;
            w.minimum += c.af_copy_k[b];
        } else if (compact && kind == KIND_PLAIN) {
            if (!(c.af_flags & F_K0) || c.k_max[b] != 0) return w;
        } else {
            if (compact) {
                if (kind != KIND_MTP || c.k_max[b] < 1 || c.k_max[b] > PROP ||
                    c.k_min[b] < 1 || c.k_min[b] > std::min(c.k_max[b], 3)) return w;
                w.minimum += c.k_min[b];
                if (!greedy_of(c, b)) {
                    w.sparse += std::min(3, c.k_max[b]);
                    has_four |= c.k_max[b] == PROP;
                }
            }
            w.mask |= 1 << b;
            w.row[b] = w.count;
            w.lane[w.count++] = b;
        }
    }
    w.sparse += has_four; // the fourth GPU proposal has one winner at most
    w.valid = !compact || (copies && (c.af_flags & F_ACTIVE) && !(c.af_flags & (F_PREWARM | F_EVEN2)) &&
                           w.minimum <= c.r_cap && c.r_cap <= ROW_LIMIT);
    return w;
}

inline bool valid_copy_result(const FusedMultiSpecCfg& c, const int32_t* depths, int rows) {
    if (rows < first_trunk_rows(c.B, c.af_flags) || rows > c.r_cap || rows > ROW_LIMIT) return false;
    int total = c.B;
    for (int b = 0; b < c.B; ++b) {
        int k = depths[b];
        if (k < 0 || k > c.k_max[b]) return false;
        if (kind_of(c, b) == KIND_MTP) {
            if (k < c.k_min[b] && !(k == 0 && (c.af_flags & F_K0) && c.k_min[b] <= 1)) return false;
        } else if (k != c.k_max[b]) return false;
        total += k;
    }
    return total == rows;
}

inline uint64_t copy_key(int count) { return uint64_t(count + 1) << 32; }

inline int cache_rows(int flags, int kind, int chosen) {
    if ((kind & KIND_MASK) != KIND_MTP) return (flags & F_COPY6) ? 0 : 1;
    return std::max(1, chosen);
}

} // namespace afm
} // namespace nc
