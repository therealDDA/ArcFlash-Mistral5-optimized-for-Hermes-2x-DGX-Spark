// Host test of the decide kernels in src/af/af_multi_decide.cu: the descriptors that the next graph nodes read. The kernels are one thread
// each and use no GPU instruction besides cudaGraphSetConditional(), so the file is compiled here as C++ with a stand-in for that call.
// The expected values are written down from the rules of the consumers, not copied from the kernels.
#include <cstdio>
#if !__has_include(<cuda_runtime.h>)
int main() { std::printf("af multi descriptors: skipped, no CUDA headers\n"); return 0; }
#else
#include <cuda_runtime.h>

#include <map>
static std::map<cudaGraphConditionalHandle, unsigned> g_cond;
static void host_set_conditional(cudaGraphConditionalHandle h, unsigned v) { g_cond[h] = v; }
#define cudaGraphSetConditional host_set_conditional
#include "../src/af/af_multi_decide.cu"
#undef cudaGraphSetConditional

#include <algorithm>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c) && ++fails <= 20) std::printf("FAIL line %d: %s\n", __LINE__, #c); } while (0)

static bool same(const DraftLaneDesc& a, const DraftLaneDesc& b) {
    return a.prop_slot == b.prop_slot && a.out_win_idx == b.out_win_idx && a.logical_lane == b.logical_lane && a.draft_depth == b.draft_depth &&
           a.temperature == b.temperature && a.min_p == b.min_p && a.greedy == b.greedy && a.rng_key == b.rng_key && a.rng_step == b.rng_step;
}
static bool same(const ParallelVerifyRowDesc& a, const ParallelVerifyRowDesc& b) {
    return a.lane_idx == b.lane_idx && a.row_pos == b.row_pos && a.prop_slot == b.prop_slot && a.prop_mode == b.prop_mode && a.draft_win_idx == b.draft_win_idx &&
           a.temperature == b.temperature && a.min_p == b.min_p && a.greedy == b.greedy && a.rng_key == b.rng_key && a.rng_step == b.rng_step;
}

struct Buf {     // everything the kernels write, filled with junk first
    FusedMultiSpecState st; int32_t ck[8], map[3][16], pack[32]; DraftLaneDesc dd[3][8]; SmqaLaneBatch sm[3], ts; GdpRingLaneBatch gb;
    ParallelVerifyRowDesc rows[32]; ParallelVerifyLaneDesc lanes[8];
};

static void even2_descriptors() {
    // All four lanes computed a second token. Only lanes 0 and 2 retain
    // it and draft a third. No discarded token may enter the trunk.
    FusedMultiSpecCfg root{};
    root.B = root.af_lanes = 4;
    root.r_cap = 16;
    root.is_master = 1;
    root.af_flags = afm::F_ACTIVE | afm::F_EVEN2;
    root.rho = 0.0f;
    DraftRowStats stats[32]{};
    for (int b = 0; b < 4; ++b) {
        root.k_min[b] = 1;
        root.k_max[b] = 3;
        root.target_temp[b] = 0.8f;
        stats[b * 4].p_max = stats[b * 4].top12_gap = 1.0f;
        stats[b * 4 + 1].p_max = stats[b * 4 + 1].top12_gap = (b & 1) ? 0.25f : 1.0f;
    }
    FusedMultiSpecCfg peer = root;
    peer.is_master = 0;
    Buf a{}, w{};
    g_cond.clear();
    even2_plan_kernel<0>(stats, &root, &a.st, a.ck);
    CHECK(a.ck[4] == 15);
    std::copy_n(a.ck, afm::EVEN2_WORDS, w.ck);
    for (auto* p : {&a, &w}) {
        auto* c = p == &a ? &root : &peer;
        g_cond.clear();
        af_multi_decide_d1_kernel(1, 2, 4, nullptr, c, &p->st, p->ck, p->map[0], p->dd[0], &p->sm[0],
                                  p->pack, &p->gb, &p->ts, p->rows, p->lanes);
        CHECK(g_cond.at(1) == 4 && p->sm[0].total_rows == 4);
        for (int b = 0; b < 4; ++b) CHECK(p->map[0][b] == b * 8 + 1);
    }
    even2_plan_kernel<1>(stats, &root, &a.st, a.ck);
    std::copy_n(a.ck, afm::EVEN2_WORDS, w.ck);
    for (auto* p : {&a, &w}) {
        auto* c = p == &a ? &root : &peer;
        g_cond.clear();
        af_multi_decide_d2_kernel(2, 4, nullptr, c, &p->st, p->ck, p->map[1], p->dd[1], &p->sm[1],
                                  p->pack, &p->gb, &p->ts, p->rows, p->lanes);
        CHECK(g_cond.at(2) == 2 && g_cond.at(4) == 4);
        CHECK(p->sm[1].total_rows == 2 && p->ts.total_rows == 12 && p->ck[4] == 15);
        CHECK(p->map[1][0] == 2 && p->map[1][1] == 18);
        int r = 0;
        for (int b = 0; b < 4; ++b) {
            int n = (b & 1) ? 1 : 3;
            CHECK(p->ck[b] == n && p->gb.rows[b] == n + 1 && p->ts.rows[b] == n + 1);
            CHECK(afm::even2_cache_rows(b, p->ck) == std::max(2, n));
            if (c->is_master) CHECK(p->lanes[b].k == n && p->lanes[b].k_sparse == n);
            for (int j = 0; j <= n; ++j, ++r) {
                CHECK(p->pack[r] == b * 8 + j);
                CHECK(p->rows[r].prop_slot == (j < n ? b * 4 + j : -1));
            }
        }
    }
}

int main() {
    even2_descriptors();
    std::mt19937 g(17);
    auto U = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(g); };
    auto I = [&](int a, int b) { return static_cast<int>(a + g() % (b - a + 1)); };
    long waves[4] = {}, full = 0, plain = 0, padded = 0;
    auto k = std::make_unique<Buf>(), junk = std::make_unique<Buf>();
    for (int it = 0; it < 200000; ++it) {
        FusedMultiSpecCfg c{};
        const int B = c.B = I(2, 8);
        c.af_flags = afm::F_ACTIVE | (I(0, 1) ? afm::F_K0 : 0) | (I(0, 1) ? afm::F_CONF_CAP : 0) | (B > 4 ? afm::F_B8 : 0) | (I(0, 1) ? afm::F_CANON : 0);
        c.af_lanes = (c.af_flags & afm::F_CANON) ? I(B, 8) : 0;
        c.r_cap = 4 * B; c.is_master = I(0, 1); c.rho = I(0, 3) ? U(0.02f, 0.2f) : 0.0f;
        c.cost_k2_ms = U(0.5f, 4); c.cost_k3_ms = U(0.5f, 4); c.cost_k4_ms = U(0.2f, 3); c.q_k4_thresh = 0.4f; c.cliff_16_ms = B > 4 ? U(0, 3) : 0; c.af_cost_k1_ms = U(0.5f, 4);
        c.mtp_score_stride = I(1, 1 << 20) * 16; c.kv_layer_stride_rows = I(1, 1 << 12) * 256;
        DraftRowStats st[32] = {};
        for (int b = 0; b < B; ++b) {
            const int kind = I(0, 2) == 0 ? I(0, (c.af_flags & afm::F_K0) ? 2 : 1) : afm::KIND_MTP;
            c.af_kind[b] = kind | (I(0, 3) == 0 ? afm::KIND_GREEDY : 0);
            c.k_min[b] = 1; c.k_max[b] = kind == afm::KIND_MTP ? I(1, 4) : 0;
            if (kind == afm::KIND_COPY) c.af_copy_k[b] = c.k_max[b] = I(1, 3);
            float e = U(0.2f, 0.95f);
            for (int d = 0; d < 4; ++d) {
                c.sw_ema[b][d] = e; e *= U(0.7f, 1); c.draft_temp[b][d] = U(0.1f, 2); c.draft_minp[b][d] = U(0, 0.1f);
                st[b * 4 + d] = {U(0.05f, 1), U(0.01f, 1), U(0, 4), 0.0f, I(1, 4096)};
            }
            c.target_temp[b] = U(0, 2); c.target_minp[b] = U(0, 0.2f); c.rng_key[b] = g() * 0x100000001ull; c.rng_step[b] = g() * 0x100000001ull; c.mtp_base_pos[b] = I(0, 1 << 20);
            c.kv_cache[b] = reinterpret_cast<uint8_t*>(uintptr_t(g()) << 8 | 1); c.idx_cache[b] = reinterpret_cast<uint8_t*>(uintptr_t(g()) << 8 | 2);
            c.page_table[b] = reinterpret_cast<const uint32_t*>(uintptr_t(g()) << 8 | 4);
        }
        std::memset(static_cast<void*>(junk.get()), 0x5a, sizeof(Buf)); std::memcpy(static_cast<void*>(k.get()), junk.get(), sizeof(Buf)); g_cond.clear();
        const cudaGraphConditionalHandle h1 = 1, h2 = 2, h3 = 3, ht = I(0, 1) ? 4 : 0;    // 0: the trunk graphs are launched by the host

        // The conditional graph: D1, then the wave of m1 lanes with D2, then the wave of m2 lanes with D3 (not when all lanes are in it)
        af_multi_decide_d1_kernel(h1, h2, ht, st, &c, &k->st, k->ck, k->map[0], k->dd[0], &k->sm[0], k->pack, &k->gb, &k->ts, k->rows, k->lanes);
        int m[4] = {B, static_cast<int>(g_cond.at(h1)), 0, 0};
        if (m[1] == 0) CHECK(g_cond.at(h2) == 0);
        if (m[1] > 0) {
            af_multi_decide_d2_kernel(h2, ht, st, &c, &k->st, k->ck, k->map[1], k->dd[1], &k->sm[1], k->pack, &k->gb, &k->ts, k->rows, k->lanes);
            m[2] = static_cast<int>(g_cond.at(h2));
            if (m[2] > 0 && m[2] < B) {
                af_multi_decide_d3_kernel(h3, ht, st, &c, &k->st, k->ck, k->map[2], k->dd[2], &k->sm[2], k->pack, &k->gb, &k->ts, k->rows, k->lanes);
                m[3] = static_cast<int>(g_cond.at(h3));
            }
        }

        // A draft wave of depth d holds exactly the lanes that end deeper than d, each once, in lane order
        for (int d = 1; d < 4; ++d) {
            std::vector<int> want;
            for (int b = 0; b < B; ++b) if ((c.af_kind[b] & afm::KIND_MASK) == afm::KIND_MTP && k->ck[b] > d) want.push_back(b);
            CHECK(static_cast<int>(want.size()) == m[d]);
            if (static_cast<int>(want.size()) != m[d] || want.empty()) continue;
            ++waves[d];
            const SmqaLaneBatch& q = k->sm[d - 1];
            CHECK(q.num_lanes == m[d] && q.max_rows == 1 && q.total_rows == m[d] && q.score_stride == c.mtp_score_stride && q.kv_layer_stride_rows == c.kv_layer_stride_rows);
            for (int a = 0; a < m[d]; ++a) {
                const int b = want[a]; const bool gr = c.af_kind[b] & afm::KIND_GREEDY;
                CHECK(k->map[d - 1][a] == b * 8 + d);                                      // input: the token drafted one step before
                DraftLaneDesc w{}; w.prop_slot = gr ? -1 : b * 4 + d; w.out_win_idx = b * 8 + d + 1; w.logical_lane = b; w.draft_depth = d;
                w.temperature = c.draft_temp[b][d]; w.min_p = c.draft_minp[b][d]; w.greedy = gr; w.rng_key = c.rng_key[b]; w.rng_step = c.rng_step[b];
                CHECK(same(k->dd[d - 1][a], w));
                CHECK(q.row0[a] == a && q.rows[a] == 1 && q.start_pos[a] == c.mtp_base_pos[b] + d && q.kv_cache[a] == c.kv_cache[b] && q.idx_cache[a] == c.idx_cache[b] && q.page_table[a] == c.page_table[b]);
            }
        }
        // The trunk: rows of all lanes one after the other
        int R = 0, mx = 1;
        for (int b = 0; b < B; ++b) {
            const int kind = c.af_kind[b] & afm::KIND_MASK, n = k->ck[b]; const bool gr = c.af_kind[b] & afm::KIND_GREEDY;
            CHECK(n >= (kind == afm::KIND_MTP && !(c.af_flags & afm::F_K0) ? 1 : 0) && n <= std::max(kind == afm::KIND_MTP ? 1 : 0, c.k_max[b]));
            if (kind == afm::KIND_COPY) CHECK(n == c.af_copy_k[b]);
            if (n < 0 || n > 4 || R + n + 1 > 32) { CHECK(false); break; }
            const int mode = gr ? 0 : (kind == afm::KIND_COPY ? 1 : 2);                    // a sampled lane has q in the arena or a point mass
            CHECK(k->gb.row0[b] == R && k->gb.rows[b] == n + 1 && k->ts.row0[b] == R && k->ts.rows[b] == n + 1);
            for (int i = 0; i <= n; ++i) {
                CHECK(k->pack[R + i] == b * 8 + i);
                ParallelVerifyRowDesc w{}; w.lane_idx = b; w.row_pos = i; w.prop_mode = i < n ? mode : 0; w.prop_slot = (i < n && mode == 2) ? b * 4 + i : -1;
                w.draft_win_idx = i < n ? b * 8 + i + 1 : -1; w.temperature = c.target_temp[b]; w.min_p = c.target_minp[b]; w.greedy = gr; w.rng_key = c.rng_key[b]; w.rng_step = c.rng_step[b];
                CHECK(same(k->rows[R + i], w));
            }
            if (c.is_master) {
                const ParallelVerifyLaneDesc& l = k->lanes[b];
                CHECK(l.row0 == R && l.k == n && l.prop_base == b * 4 && l.win_base == b * 8 && l.temperature == c.target_temp[b] && l.min_p == c.target_minp[b] &&
                      l.greedy == gr && l.rng_key == c.rng_key[b] && l.rng_step == c.rng_step[b]);
                CHECK(n == 0 || l.prop_mode == mode);
                CHECK(l.k_sparse == (n > 0 && mode == 2 ? n : 0));
            }
            R += n + 1; mx = std::max(mx, n + 1); plain += n == 0;
        }
        CHECK(R <= c.r_cap && k->ts.total_rows == R && k->ts.max_rows == mx);
        full += R == 32;
        CHECK(ht == 0 ? g_cond.count(0) == 0 : g_cond.at(ht) == static_cast<unsigned>(R - ((c.af_flags & afm::F_K0) ? B : 2 * B)));
        // A graph for more lanes than the batch has: a row that exists and no draft. The worker's lane descriptors stay untouched
        for (int b = c.is_master ? B : 0; b < 8; ++b) {
            const ParallelVerifyLaneDesc& l = k->lanes[b];
            if (c.is_master && b < c.af_lanes) { ++padded; CHECK(l.row0 == 0 && l.k == 0 && l.k_sparse == 0 && l.temperature > 0); }
            else CHECK(std::memcmp(&l, &junk->lanes[b], sizeof l) == 0);
        }
        if (R < 32) CHECK(std::memcmp(&k->rows[R], &junk->rows[R], sizeof k->rows[0]) == 0 && k->pack[R] == junk->pack[R]);
    }
    for (int d = 1; d < 4; ++d) CHECK(waves[d] > 1000);
    CHECK(full > 20 && plain > 1000 && padded > 1000);
    std::printf("af multi descriptors: %s (waves %ld %ld %ld, %ld batches with 32 rows, %ld lanes without draft, %ld spare lanes)\n", fails ? "FAILED" : "ok", waves[1], waves[2], waves[3], full, plain, padded);
    return fails ? 1 : 0;
}
#endif
