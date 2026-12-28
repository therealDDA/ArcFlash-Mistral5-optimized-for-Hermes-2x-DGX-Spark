// The multi lane speculation graph with a toy language model, on two ranks with the real collectives.
//   1. Decide kernels, draft sampler, pack map, distributed block verifier: the graph has the node structure of
//      run_fused_multi_spec_flash_graph(). Lanes are sampled, greedy, copied and draftless, 2 to 8 per batch. The first three output
//      tokens of every lane must follow the target distribution (chi square, thresholds fixed below), greedy lanes the argmax chain.
//      Both ranks must choose the same depths, and the depths must equal those of the host build of af_multi_decide.h.
//   2. AF_PAIR_CAP_FIX: gather of 16384, 16386 and 32768 target logits.
// Runs on the CPU emulator: tools/gpuemu/run.sh -t tests/af/multi_graph.cu [-- trials [case]]
#include "af_multi_decide.cuh"
#include "af_multi_decide.h"
#include "fake_mesh.h"
#include "nc_kernels.cuh"
#include "nc_rdma.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <vector>

using namespace nc;

#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

static std::mutex g_mu;
static int fails = 0;
static void check(bool ok, const char* what, double v = 0.0) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!ok) ++fails;
    std::printf("[%s] %s (%.4g)\n", ok ? "PASS" : "FAIL", what, v);
    std::fflush(stdout);
}
template <class T> static T* dev(size_t n) { T* p = nullptr; CU(cudaMalloc(&p, n * sizeof(T))); CU(cudaMemset(p, 0, n * sizeof(T))); CU(cudaStreamSynchronize(nullptr)); return p; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

constexpr int V = 8, VL = 4, B_MAX = 8, R_MAX = 32;   // vocabulary, columns per rank

// The next token depends on the previous one. P holds target logits, Q draft logits.
struct Tables { float P[V][V], Q[V][V]; };

__global__ void toy_draft(const DraftLaneDesc* dd, int m, const int32_t* tokens, const Tables* t, int32_t* ids, double* probs, int32_t* counts) {
    for (int a = 0; a < m; ++a) {
        const DraftLaneDesc d = dd[a];
        const bool stoch = d.greedy == 0 && d.temperature > 1e-6f && d.prop_slot >= 0;
        const int slot = stoch ? d.prop_slot : d.logical_lane * 4 + d.draft_depth;
        for (int v = 0; v < V; ++v) { ids[slot * SPARSE_DRAFT_MAX_K + v] = v; probs[slot * SPARSE_DRAFT_MAX_K + v] = t->Q[tokens[a]][v]; }
        counts[slot] = V;
    }
}
__global__ void toy_target(const int32_t* tokens, int R, int col0, const Tables* t, float* logits) {
    for (int r = 0; r < R; ++r) for (int c = 0; c < VL; ++c) logits[r * VL + c] = t->P[tokens[r]][col0 + c];
}

struct Rank {
    int rank, world; RdmaMesh& mesh; cudaStream_t s;
    Tables* tab = dev<Tables>(1);
    int32_t *win = dev<int32_t>(B_MAX * 8), *tokens = dev<int32_t>(R_MAX), *idx_map = dev<int32_t>(4 * 16), *pack = dev<int32_t>(R_MAX), *ck = dev<int32_t>(B_MAX);
    DraftLaneDesc* dd = dev<DraftLaneDesc>(4 * B_MAX);
    DraftRowStats* stats = dev<DraftRowStats>(B_MAX * 4);
    FusedMultiSpecCfg* cfg = dev<FusedMultiSpecCfg>(1);
    FusedMultiSpecState* state = dev<FusedMultiSpecState>(1);
    SmqaLaneBatch* smqa = dev<SmqaLaneBatch>(5);
    GdpRingLaneBatch* gdp = dev<GdpRingLaneBatch>(1);
    ParallelVerifyRowDesc* rows = dev<ParallelVerifyRowDesc>(R_MAX);
    ParallelVerifyLaneDesc* lanes = dev<ParallelVerifyLaneDesc>(B_MAX);
    SparseDraftArena arena; ParallelVerifyScratch pv;
    float *logits, *single, *target, *sw;
    RdmaVerifySummary* sums = dev<RdmaVerifySummary>(R_MAX); RdmaSparsePair* pairs; int32_t *pcnt = dev<int32_t>(1), *owner = dev<int32_t>(R_MAX);
    int32_t *acc = dev<int32_t>(B_MAX), *nxt = dev<int32_t>(B_MAX);
    std::map<int, cudaGraphExec_t> draft_graphs, trunk_graphs;

    Rank(int r, int w, RdmaMesh& m, cudaStream_t st, int cols, int pair_room) : rank(r), world(w), mesh(m), s(st) {
        const size_t slots = B_MAX * 4;
        arena.max_proposals = slots;
        arena.ids = dev<int32_t>(slots * SPARSE_DRAFT_MAX_K); arena.probs = dev<double>(slots * SPARSE_DRAFT_MAX_K);
        arena.counts = dev<int32_t>(slots); arena.sampled_q = dev<double>(slots); arena.bitsets = dev<uint32_t>(slots * SPARSE_BITSET_U32);
        const size_t t = R_MAX * PARALLEL_VERIFY_TILES;
        pv.max_rows = R_MAX; pv.tile_max = dev<float>(t); pv.tile_argmax = dev<int32_t>(t); pv.tile_z_in = dev<double>(t);
        pv.tile_z_out = dev<double>(t); pv.tile_best_key = dev<double>(t); pv.tile_best_id = dev<int32_t>(t);
        logits = dev<float>(static_cast<size_t>(R_MAX) * cols); single = dev<float>(R_MAX); target = dev<float>(slots * SPARSE_DRAFT_MAX_K);
        sw = dev<float>(B_MAX * 4); pairs = dev<RdmaSparsePair>(pair_room);
    }

    cudaGraph_t capture_wave(int d, int m) {
        cudaGraph_t g; CU(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        if (d > 0) launch_gather_draft_tokens(win, idx_map + d * 16, tokens, m, s);
        toy_draft<<<1, 1, 0, s>>>(dd + d * B_MAX, m, tokens, tab, arena.ids, arena.probs, arena.counts);
        launch_dist_pca_draft_finalize(dd + d * B_MAX, m, arena, win, s, stats);
        CU(cudaStreamEndCapture(s, &g)); return g;
    }
    cudaGraph_t capture_trunk(int R, int B, int cap) {
        cudaGraph_t g; CU(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        launch_pack_verify_tokens(win, pack, tokens, R, s);
        toy_target<<<1, 1, 0, s>>>(tokens, R, rank * VL, tab, logits);
        verify(R, B, VL, cap);
        CU(cudaStreamEndCapture(s, &g)); return g;
    }
    void verify(int R, int B, int cols, int cap) {
        launch_rdma_dist_global_max_f32(mesh.dev(), logits, R, cols, pv.tile_max, pv.tile_argmax, PARALLEL_VERIFY_TILES, s);
        launch_dist_pv_k2_local(logits, R, cols, rank * cols, cap, rows, arena, win, pv, sums, pairs, pcnt, owner, s);
        const bool m = rank == 0;
        launch_rdma_dist_verify_gather(mesh.dev(), sums, pairs, pcnt, owner, R, PARALLEL_VERIFY_TILES, SPARSE_DRAFT_MAX_K,
                                       m ? pv.tile_z_in : nullptr, m ? pv.tile_z_out : nullptr, m ? pv.tile_best_key : nullptr,
                                       m ? pv.tile_best_id : nullptr, m ? single : nullptr, m ? target : nullptr, s, cap);
        if (m && B > 0) launch_dist_pv_k3_verify(B, world, lanes, arena, win, pv, single, target, acc, nxt, true, s, sw, nullptr, 4);
    }
    static cudaGraphNode_t add(cudaGraph_t g, const cudaGraphNode_t* dep, cudaGraphNodeParams& p) {
        cudaGraphNode_t n; CU(cudaGraphAddNode(&n, g, dep, nullptr, dep ? 1 : 0, &p)); return n;
    }
    static cudaGraphNode_t child(cudaGraph_t g, cudaGraph_t c) { cudaGraphNode_t n; CU(cudaGraphAddChildGraphNode(&n, g, nullptr, 0, c)); CU(cudaGraphDestroy(c)); return n; }
    static cudaGraphNodeParams kernel(void* f, void** args) {
        cudaGraphNodeParams p{}; p.type = cudaGraphNodeTypeKernel; p.kernel.func = f; p.kernel.gridDim = dim3(1); p.kernel.blockDim = dim3(1); p.kernel.kernelParams = args; return p;
    }
    static cudaGraphNodeParams cond(cudaGraphConditionalHandle h, cudaGraphConditionalNodeType t, int n) {
        cudaGraphNodeParams p{}; p.type = cudaGraphNodeTypeConditional; p.conditional.handle = h; p.conditional.type = t; p.conditional.size = n; return p;
    }
    cudaGraphExec_t draft_graph(int B) {
        auto it = draft_graphs.find(B); if (it != draft_graphs.end()) return it->second;
        cudaGraph_t root; CU(cudaGraphCreate(&root, 0));
        cudaGraphConditionalHandle h1, h2, h3, ht = 0;
        for (auto* h : {&h1, &h2, &h3}) CU(cudaGraphConditionalHandleCreate(h, root, 0, cudaGraphCondAssignDefault));
        int32_t *m1 = idx_map + 16, *m2 = idx_map + 32, *m3 = idx_map + 48;
        DraftLaneDesc *d1 = dd + B_MAX, *d2 = dd + 2 * B_MAX, *d3 = dd + 3 * B_MAX;
        SmqaLaneBatch *b1 = smqa + 1, *b2 = smqa + 2, *b3 = smqa + 3, *bt = smqa + 4;
        cudaGraphNode_t n0 = child(root, capture_wave(0, B));
        void* a1[] = {&h1, &h2, &ht, &stats, &cfg, &state, &ck, &m1, &d1, &b1, &pack, &gdp, &bt, &rows, &lanes};
        auto pk = kernel(af_multi_decide_d1_func(), a1); cudaGraphNode_t nd = add(root, &n0, pk);
        auto p1 = cond(h1, cudaGraphCondTypeSwitch, B + 1); cudaGraphNode_t s1 = add(root, &nd, p1);
        for (int m = 1; m <= B; ++m) {
            cudaGraphNode_t c = child(p1.conditional.phGraph_out[m], capture_wave(1, m));
            void* a2[] = {&h2, &ht, &stats, &cfg, &state, &ck, &m2, &d2, &b2, &pack, &gdp, &bt, &rows, &lanes};
            auto k2 = kernel(af_multi_decide_d2_func(), a2); add(p1.conditional.phGraph_out[m], &c, k2);
        }
        auto p2 = cond(h2, cudaGraphCondTypeSwitch, B + 1); cudaGraphNode_t s2 = add(root, &s1, p2);
        for (int m = 1; m <= B; ++m) {
            cudaGraphNode_t c = child(p2.conditional.phGraph_out[m], capture_wave(2, m));
            if (m == B) continue;
            void* a3[] = {&h3, &ht, &stats, &cfg, &state, &ck, &m3, &d3, &b3, &pack, &gdp, &bt, &rows, &lanes};
            auto k3 = kernel(af_multi_decide_d3_func(), a3); add(p2.conditional.phGraph_out[m], &c, k3);
        }
        auto p3 = cond(h3, cudaGraphCondTypeIf, 1); add(root, &s2, p3);
        child(p3.conditional.phGraph_out[0], capture_wave(3, 1));
        cudaGraphExec_t e; CU(cudaGraphInstantiate(&e, root, nullptr, nullptr, 0)); CU(cudaGraphDestroy(root));
        return draft_graphs[B] = e;
    }
    cudaGraphExec_t trunk_graph(int R, int B, int cap) {
        const int key = R * 100 + B; auto it = trunk_graphs.find(key); if (it != trunk_graphs.end()) return it->second;
        cudaGraph_t g = capture_trunk(R, B, cap); cudaGraphExec_t e; CU(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0)); CU(cudaGraphDestroy(g));
        return trunk_graphs[key] = e;
    }
};

static Tables make_tables() {
    Tables t; std::mt19937 g(99); std::normal_distribution<float> n(0.0f, 1.0f);
    for (int a = 0; a < V; ++a) for (int b = 0; b < V; ++b) { t.P[a][b] = 1.6f * n(g); t.Q[a][b] = 0.8f * t.P[a][b] + 0.6f * n(g); }
    return t;
}
struct LaneSpec { int kind; float temp, minp; };
struct Case { const char* name; std::vector<LaneSpec> lanes; int32_t flags; int captured; float rho = 0.1f; };    // rho 0: every lane drafts as deep as the rows allow

static std::vector<double> probs(const float* z, float T, float mp) {
    double g = -1e300; for (int v = 0; v < V; ++v) g = std::max(g, static_cast<double>(z[v]));
    std::vector<double> p(V); double s = 0;
    for (int v = 0; v < V; ++v) { p[v] = (mp > 0 && z[v] < g + T * std::log(static_cast<double>(mp))) ? 0.0 : std::exp((z[v] - g) / T); s += p[v]; }
    for (auto& x : p) x /= s;
    return p;
}
static int amax(const float* z) { int m = 0; for (int v = 1; v < V; ++v) if (z[v] > z[m]) m = v; return m; }
// Upper tail probability of the chi square distribution (Wilson and Hilferty)
static double tail(double x, int df) { const double c = 2.0 / (9.0 * df); return 0.5 * std::erfc((std::cbrt(x / df) - (1 - c)) / std::sqrt(2 * c)); }

static void run_case(const Case& c, int trials) {
    const int B = static_cast<int>(c.lanes.size());
    const Tables t = make_tables();
    std::vector<int32_t> depth[2];
    std::vector<std::vector<std::array<int, 3>>> out(B);
    long bad_host = 0, bad_desc = 0, bad_greedy = 0, zero = 0, deep = 0, copies = 0, full = 0;
    run_ranks(2, [&](int rank, int world, RdmaMesh& mesh, cudaStream_t s) {
        Rank k(rank, world, mesh, s, VL, 4096);
        CU(cudaMemcpy(k.tab, &t, sizeof t, cudaMemcpyHostToDevice));
        std::mt19937 g(5), ext(6);      // g: same settings on both ranks
        auto U = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(g); };
        for (int tr = 0; tr < trials; ++tr) {
            FusedMultiSpecCfg f{};
            f.B = B; f.r_cap = 4 * B; f.is_master = rank == 0; f.rho = c.rho;
            f.cost_k2_ms = U(1.0f, 4.0f); f.cost_k3_ms = U(1.0f, 3.0f); f.cost_k4_ms = U(0.2f, 2.0f); f.q_k4_thresh = 0.35f;
            f.cliff_16_ms = B >= 5 ? U(0.0f, 4.0f) : 0.0f; f.af_cost_k1_ms = U(1.0f, 5.0f);
            f.af_flags = c.flags; f.af_lanes = c.captured;
            std::vector<int32_t> w(B * 8, 0); std::vector<DraftLaneDesc> d0(B); std::vector<int32_t> tok(B);
            for (int b = 0; b < B; ++b) {
                const int kind = c.lanes[b].kind, kk = kind & afm::KIND_MASK;
                f.af_kind[b] = kind; f.k_min[b] = 1; f.k_max[b] = kk == afm::KIND_MTP ? 4 : 0;
                float e = U(0.3f, 0.95f); for (int d = 0; d < 4; ++d) { f.sw_ema[b][d] = e; e *= U(0.7f, 1.0f); f.draft_temp[b][d] = c.lanes[b].temp * U(0.8f, 1.2f); f.draft_minp[b][d] = 0.02f; }
                f.target_temp[b] = c.lanes[b].temp; f.target_minp[b] = c.lanes[b].minp;
                f.rng_key[b] = 1000003ull * (b + 1); f.rng_step[b] = tr;
                f.mtp_base_pos[b] = 1000 * b + tr; f.kv_cache[b] = reinterpret_cast<uint8_t*>(0x1000ull * (b + 1));    // only copied, never read
                f.idx_cache[b] = f.kv_cache[b] + 1; f.page_table[b] = reinterpret_cast<uint32_t*>(0x100000ull * (b + 1));
                w[b * 8] = tok[b] = b % V;
                if (kk == afm::KIND_COPY) {     // the host copies tokens without looking at this step's randomness
                    f.af_copy_k[b] = f.k_max[b] = 1 + (tr + b) % 3;
                    int p = tok[b]; for (int i = 0; i < f.af_copy_k[b]; ++i) { p = (i + tr / 3) % 2 ? static_cast<int>(g() % V) : amax(t.P[p]); f.af_copy_tok[b][i] = w[b * 8 + 1 + i] = p; }
                }
                DraftLaneDesc dd{}; const bool gr = (kind & afm::KIND_GREEDY) != 0, mtp = kk == afm::KIND_MTP;
                dd.prop_slot = (mtp && !gr) ? b * 4 : -1; dd.greedy = !(mtp && !gr); dd.out_win_idx = b * 8 + (mtp ? 1 : afm::WIN_UNUSED);
                dd.logical_lane = b; dd.temperature = f.draft_temp[b][0]; dd.min_p = f.draft_minp[b][0]; dd.rng_key = f.rng_key[b]; dd.rng_step = tr;
                d0[b] = dd;
            }
            CU(cudaMemcpy(k.cfg, &f, sizeof f, cudaMemcpyHostToDevice)); CU(cudaMemcpy(k.win, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(k.dd, d0.data(), B * sizeof(DraftLaneDesc), cudaMemcpyHostToDevice)); CU(cudaMemcpy(k.tokens, tok.data(), B * 4, cudaMemcpyHostToDevice));
            CU(cudaMemsetAsync(k.arena.bitsets, 0, static_cast<size_t>(B) * 4 * SPARSE_BITSET_U32 * 4, s)); CU(cudaMemsetAsync(k.arena.counts, 0, B * 16, s));
            CU(cudaGraphLaunch(k.draft_graph(B), s)); CU(cudaStreamSynchronize(s));
            const auto kk = down(k.ck, B);
            depth[rank].insert(depth[rank].end(), kk.begin(), kk.end());
            int R = 0; for (int x : kk) R += x + 1;
            CU(cudaGraphLaunch(k.trunk_graph(R, (c.flags & afm::F_CANON) ? c.captured : B, 4096), s)); CU(cudaStreamSynchronize(s));

            // The host build of the policy reaches the same depths from the statistics that the kernels saw
            const auto st = down(k.stats, B * 4);
            FusedMultiSpecState hs{}; int32_t hk[8] = {};
            if (afm::decide_d1(f, st.data(), hs, hk) > 0 && afm::decide_d2(f, st.data(), hs, hk) > 0 && hs.m2 < B) afm::decide_d3(f, st.data(), hs, hk);
            // Descriptors of the trunk
            const auto sb = down(k.smqa + 4, 1); const auto gb = down(k.gdp, 1); const auto pm = down(k.pack, R);
            std::lock_guard<std::mutex> lk(g_mu);
            bad_host += std::memcmp(hk, kk.data(), B * 4) != 0;
            int r0 = 0, mx = 0;
            for (int b = 0; b < B; ++b) {
                bad_desc += sb[0].row0[b] != r0 || sb[0].rows[b] != kk[b] + 1 || gb[0].row0[b] != r0 || gb[0].rows[b] != kk[b] + 1;
                for (int i = 0; i <= kk[b]; ++i) bad_desc += pm[r0 + i] != b * 8 + i;
                r0 += kk[b] + 1; mx = std::max(mx, kk[b] + 1);
            }
            bad_desc += sb[0].total_rows != R || sb[0].max_rows != mx;
            // Attention descriptors of the draft waves that ran: one row per active lane, at its own position in its own cache
            const auto ws = down(k.smqa, 4); const auto hst = down(k.state, 1);
            const int nw[4] = {0, hst[0].m1, hst[0].m1 > 0 ? hst[0].m2 : 0, (hst[0].m1 > 0 && hst[0].m2 > 0 && hst[0].m2 < B) ? hst[0].m3 : 0};
            const int32_t* act[4] = {nullptr, hst[0].active_d1, hst[0].active_d2, hst[0].active_d3};
            for (int d = 1; d < 4; ++d) for (int a = 0; a < nw[d]; ++a) {
                const SmqaLaneBatch& q = ws[d]; const int b = act[d][a];
                bad_desc += q.num_lanes != nw[d] || q.total_rows != nw[d] || q.max_rows != 1 || q.row0[a] != a || q.rows[a] != 1 || kk[b] < d + 1 ||
                            q.start_pos[a] != f.mtp_base_pos[b] + d || q.kv_cache[a] != f.kv_cache[b] || q.idx_cache[a] != f.idx_cache[b] || q.page_table[a] != f.page_table[b];
            }
            if (rank != 0) continue;
            full += R == 4 * B;
            const auto acc = down(k.acc, B), nxt = down(k.nxt, B), wn = down(k.win, B * 8);
            for (int b = 0; b < B; ++b) {
                const LaneSpec& L = c.lanes[b];
                if ((L.kind & afm::KIND_MASK) == afm::KIND_MTP) { zero += kk[b] == 0; deep += kk[b] >= 3; }
                if ((L.kind & afm::KIND_MASK) == afm::KIND_COPY) copies += acc[b];
                std::vector<int> o(wn.begin() + b * 8 + 1, wn.begin() + b * 8 + 1 + acc[b]); o.push_back(nxt[b]);
                if (L.kind & afm::KIND_GREEDY) { int p = b % V; for (int x : o) { bad_greedy += x != amax(t.P[p]); p = x; } bad_greedy += acc[b] > kk[b]; continue; }
                while (o.size() < 3) { const auto p = probs(t.P[o.back()], L.temp, L.minp); o.push_back(std::discrete_distribution<int>(p.begin(), p.end())(ext)); }
                out[b].push_back({o[0], o[1], o[2]});
            }
        }
    });
    char name[160]; auto nm = [&](const char* x) { std::snprintf(name, sizeof name, "%s: %s", c.name, x); return name; };
    check(depth[0] == depth[1], nm("both ranks choose the same depths"));
    check(bad_host == 0, nm("depths equal the host build of the policy"), static_cast<double>(bad_host));
    check(bad_desc == 0, nm("trunk descriptors"), static_cast<double>(bad_desc));
    check(bad_greedy == 0, nm("greedy lanes follow the argmax"), static_cast<double>(bad_greedy));
    const bool all_mtp = std::all_of(c.lanes.begin(), c.lanes.end(), [](const LaneSpec& l) { return l.kind == afm::KIND_MTP; });
    if (c.rho == 0.0f && all_mtp) check(full == trials, nm("every step fills the row cap"), static_cast<double>(full));
    double pmin = 1.0; int tests = 0;
    for (int b = 0; b < B; ++b) {
        if (out[b].empty()) continue;
        const LaneSpec& L = c.lanes[b];
        std::vector<std::vector<double>> P; for (int a = 0; a < V; ++a) P.push_back(probs(t.P[a], L.temp, L.minp));
        std::vector<double> e12(V * V, 0.0), e23(V * V, 0.0), o12(V * V, 0.0), o23(V * V, 0.0);
        for (int x = 0; x < V; ++x) for (int y = 0; y < V; ++y) { const double p = P[b % V][x] * P[x][y]; e12[x * V + y] += p; for (int z = 0; z < V; ++z) e23[y * V + z] += p * P[y][z]; }
        for (const auto& o : out[b]) { o12[o[0] * V + o[1]] += 1; o23[o[1] * V + o[2]] += 1; }
        for (const auto& [e, o] : {std::pair{&e12, &o12}, std::pair{&e23, &o23}}) {
            double x2 = 0, er = 0, orr = 0; int df = -1; const double n = static_cast<double>(out[b].size());
            for (int i = 0; i < V * V; ++i) {
                if ((*e)[i] == 0) { if ((*o)[i] > 0) x2 = 1e9; continue; }
                if ((*e)[i] * n < 5) { er += (*e)[i] * n; orr += (*o)[i]; continue; }     // rare cells are pooled
                x2 += ((*o)[i] - (*e)[i] * n) * ((*o)[i] - (*e)[i] * n) / ((*e)[i] * n); ++df;
            }
            if (er > 0) { x2 += (orr - er) * (orr - er) / er; ++df; }
            pmin = std::min(pmin, tail(x2, df)); ++tests;
        }
    }
    check(pmin > 1e-4 / std::max(1, tests), nm("output distribution, smallest p value"), pmin);
    std::printf("       %d trials, %d tests, sampled lanes without draft %ld, with 3 or more %ld, accepted copies %ld\n", trials, tests, zero, deep, copies);
}

// Target logits of `n_slots` proposals with 4096 candidates each, half of them on every rank.
static void test_pairs(int n_slots, int extra, int cap, bool expect_complete) {
    const int cols = 4096; long missing = 0, wrong = 0; int sent = 0;
    run_ranks(2, [&](int rank, int world, RdmaMesh& mesh, cudaStream_t s) {
        Rank k(rank, world, mesh, s, cols, 65536);
        const int R = n_slots + (extra > 0);
        std::vector<float> lg(static_cast<size_t>(R) * cols); std::vector<int32_t> ids(static_cast<size_t>(R) * SPARSE_DRAFT_MAX_K), cnt(R);
        auto val = [&](int r, int v) { return static_cast<float>((r * 7919 + v * 31) % 10007) * 1e-3f; };
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < cols; ++c) lg[static_cast<size_t>(r) * cols + c] = val(r, rank * cols + c);
            cnt[r] = r < n_slots ? 4096 : extra;
            for (int m = 0; m < cnt[r]; ++m) ids[static_cast<size_t>(r) * SPARSE_DRAFT_MAX_K + m] = (m & 1) * cols + (m >> 1) * 2 + (r & 1);
        }
        std::vector<ParallelVerifyRowDesc> rd(R);
        for (int r = 0; r < R; ++r) { rd[r] = {}; rd[r].lane_idx = r / 4; rd[r].row_pos = r % 4; rd[r].prop_slot = r; rd[r].prop_mode = 2; rd[r].draft_win_idx = 0; rd[r].temperature = 1.0f; rd[r].rng_key = 1; }
        CU(cudaMemcpy(k.logits, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice)); CU(cudaMemcpy(k.arena.ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(k.arena.counts, cnt.data(), R * 4, cudaMemcpyHostToDevice)); CU(cudaMemcpy(k.rows, rd.data(), R * sizeof(ParallelVerifyRowDesc), cudaMemcpyHostToDevice));
        CU(cudaMemsetAsync(k.target, 0xff, static_cast<size_t>(R) * SPARSE_DRAFT_MAX_K * 4, s));      // NaN = never written
        k.verify(R, 0, cols, cap); CU(cudaStreamSynchronize(s));
        if (rank != 0) return;
        sent = down(k.pcnt, 1)[0];
        const auto t = down(k.target, static_cast<size_t>(R) * SPARSE_DRAFT_MAX_K);
        for (int r = 0; r < R; ++r) for (int m = 0; m < cnt[r]; ++m) {
            const float x = t[static_cast<size_t>(r) * SPARSE_DRAFT_MAX_K + m];
            if (std::isnan(x)) ++missing; else wrong += x != val(r, ids[static_cast<size_t>(r) * SPARSE_DRAFT_MAX_K + m]);
        }
    });
    char name[160]; std::snprintf(name, sizeof name, "gather of %d logits per rank with room for %d: %s", sent, cap, expect_complete ? "complete" : "drops some (the defect)");
    check(wrong == 0 && (missing == 0) == expect_complete, name, static_cast<double>(missing));
}

int main(int argc, char** argv) {
    const int trials = argc > 1 ? std::atoi(argv[1]) : 1200, only = argc > 2 ? std::atoi(argv[2]) : -1;    // only: number of one case
    using namespace afm;
    const LaneSpec S{KIND_MTP, 1.0f, 0.005f}, C{KIND_COPY, 0.8f, 0.0f}, N{KIND_PLAIN, 1.0f, 0.02f}, G{KIND_MTP | KIND_GREEDY, 0.0f, 0.0f}, GC{KIND_COPY | KIND_GREEDY, 0.0f, 0.0f}, GN{KIND_PLAIN | KIND_GREEDY, 0.0f, 0.0f};
    const Case cases[] = {
        {"2 sampled lanes", {S, S}, F_ACTIVE, 0},
        {"4 lanes, K0 and high confidence cap", {S, S, S, S}, F_ACTIVE | F_K0 | F_CONF_CAP, 0},
        {"3 lanes in a graph for 8, copy and greedy", {S, C, G}, F_ACTIVE | F_CANON, 8},
        {"8 lanes of all kinds, K0", {S, C, G, N, S, GC, GN, S}, F_ACTIVE | F_K0 | F_CONF_CAP | F_B8, 0},
        {"5 sampled lanes, cliff gate", {S, S, S, S, S}, F_ACTIVE | F_B8, 0},
        {"8 sampled lanes, 32 rows", {S, S, S, S, S, S, S, S}, F_ACTIVE | F_B8, 0, 0.0f},
        {"7 lanes, 28 rows, shared graph for 8", {S, S, GC, S, C, S, S}, F_ACTIVE | F_B8 | F_K0 | F_CANON, 8, 0.0f},
    };
    if (only < 0) {
        test_pairs(8, 0, 16384, true);
        test_pairs(8, 2, 16384, false);
        test_pairs(8, 2, 32768, true);
        test_pairs(16, 0, 32768, true);
    }
    for (int i = 0; i < static_cast<int>(std::size(cases)); ++i) if (only < 0 || only == i) run_case(cases[i], trials);
    std::printf("multi_graph: %d failed\n", fails);
    return fails ? 1 : 0;
}
