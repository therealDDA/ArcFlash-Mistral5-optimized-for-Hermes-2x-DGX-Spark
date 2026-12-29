#pragma once
// AF_MULTI_EVEN2. The graph carries four chosen depths and a mask of lanes that
// already wrote their second MTP cache row. Only rank 0 reads proposal stats.
#include "af_multi_decide.h"

namespace nc {
namespace afm {

constexpr int EVEN2_B = 4;
constexpr int EVEN2_WORDS = EVEN2_B + 1;

inline void enable_even2(FusedMultiSpecCfg& c, bool enabled, bool fitq2_tp2, bool long_ctx, int fixed_k) {
    if (!enabled || !fitq2_tp2 || long_ctx || fixed_k != 0 || !c.is_master || c.B != EVEN2_B || c.r_cap < 16) return;
    for (int b = 0; b < EVEN2_B; ++b) {
        if (c.af_kind[b] != KIND_MTP || !(c.target_temp[b] > 1e-6f) ||
            c.k_min[b] != 1 || c.k_max[b] < 1 || c.k_max[b] > 3) return;
    }
    c.af_flags |= F_EVEN2 | F_ACTIVE;
}

template <class Stats>
AF_HD void plan_even2_d1(const FusedMultiSpecCfg& c, const Stats* st, FusedMultiSpecState& s, int32_t* k) {
    decide_d1(c, st, s, k);
    int mask = 0;
    for (int i = 0; i < s.m1; ++i) mask |= 1 << s.active_d1[i];
    k[EVEN2_B] = mask;
}

// q1 is the first draw's probability. pm2 is the second distribution's
// maximum, known before sampling. Never inspect the second draw in this step.
template <class Stats>
AF_HD int even2_keep(const Stats* st, const int32_t* k, int& rows) {
    int order[EVEN2_B];
    float score[EVEN2_B];
    int paid = 0, strong = 0;
    rows = EVEN2_B;
    for (int b = 0; b < EVEN2_B; ++b) {
        rows += k[b];
        if (!(k[EVEN2_B] & (1 << b))) continue;
        const float q1 = st[b * PROP].top12_gap;
        const float pm2 = st[b * PROP + 1].p_max;
        const bool sure = q1 >= 0.999f;
        if (pm2 >= (sure ? 0.50f : 0.85f)) ++strong;
        const float x = pm2 + (sure ? 0.35f : 0.0f) + (pm2 >= 0.999f ? 0.40f : 0.0f) - (q1 < 0.55f ? 0.12f : 0.0f);
        int i = paid++;
        while (i > 0 && score[i - 1] < x) {  // ties keep logical lane order
            score[i] = score[i - 1];
            order[i] = order[i - 1];
            --i;
        }
        order[i] = b;
        score[i] = x;
    }
    const int owed = 10 - rows;  // at most eight rows after first proposals
    int n = strong > owed ? strong : owed;
    if (n > paid) n = paid;
    if (n > owed && ((rows + n) & 1) && score[n - 1] < 1.15f) --n;
    int keep = 0;
    for (int i = 0; i < n; ++i) keep |= 1 << order[i];
    rows += n;
    return keep;
}

template <class Stats>
AF_HD void plan_even2_d2(const FusedMultiSpecCfg& c, const Stats* st, FusedMultiSpecState& s, int32_t* k) {
    int rows = 0;
    const int keep = even2_keep(st, k, rows);
    // Only retained second draws enter the parent third-wave decision.
    s.m1 = 0;
    for (int b = 0; b < EVEN2_B; ++b) if (keep & (1 << b)) s.active_d1[s.m1++] = b;
    decide_d2(c, st, s, k);
    s.m1 = 0;
    for (int b = 0; b < EVEN2_B; ++b) if (k[EVEN2_B] & (1 << b)) s.active_d1[s.m1++] = b;
    if (rows < 10) return;
    int count = 0;
    for (int i = 0; i < s.m2; ++i) {
        const int b = s.active_d2[i];
        if (st[b * PROP].top12_gap * st[b * PROP + 1].top12_gap >= 0.999f) ++count;
        else k[b] = 2;
    }
    if (count < 2) {
        for (int b = 0; b < EVEN2_B; ++b) if (k[b] == 3) k[b] = 2;
    }
}

// The original path makes its decisions locally. With EVEN2 both ranks just
// unpack rank 0's words. In particular, rank 1 needs neither estimates nor stats.
template <class Stats>
AF_HD int graph_d1(const FusedMultiSpecCfg& c, const Stats* st, FusedMultiSpecState& s, int32_t* k) {
    if (!(c.af_flags & F_EVEN2)) return decide_d1(c, st, s, k);
    s.m1 = s.m2 = 0;
    for (int b = 0; b < EVEN2_B; ++b) if (k[EVEN2_B] & (1 << b)) s.active_d1[s.m1++] = b;
    return s.m1;
}

template <class Stats>
AF_HD int graph_d2(const FusedMultiSpecCfg& c, const Stats* st, FusedMultiSpecState& s, int32_t* k) {
    if (!(c.af_flags & F_EVEN2)) return decide_d2(c, st, s, k);
    s.m2 = 0;
    for (int b = 0; b < EVEN2_B; ++b) if (k[b] == 3) s.active_d2[s.m2++] = b;
    return s.m2;
}

inline int even2_cache_rows(int b, const int32_t* k) {
    if (k[b] >= 2) return k[b];
    return (k[EVEN2_B] & (1 << b)) ? 2 : 1;
}

} // namespace afm
} // namespace nc
