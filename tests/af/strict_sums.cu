// AF_STRICT_SUMS: the same launches give the same bytes in whatever order the blocks finish. Runs on the emulator and on a GPU.
//
//   tools/gpuemu/run.sh -t tests/af/strict_sums.cu
//   make TARGET=spark build/af/strict_sums && build/af/strict_sums
//
//   (no option)   starts itself with --run once per order of the blocks, with the switch on and off, and compares. Then --check
//   --run         every case once, one line "case hash" each. AF_STRICT_SUMS and EMU_* come from the environment
//   --check       within one process: the strict results against the normal ones, a sum and a top-k that the host computes, a broken list
//
// Blocks are not the only source: some selection kernels append to a list from all warps of one block, so the threads change places too.
// The emulator reads EMU_CTA_ORDER once per process, hence the processes. They use EMU_FADD=round: the other mode makes float sums exact and
// would hide what is tested here. With the switch off every family of cases must differ between two orders, or the test proves nothing.
// A GPU has its own order, so there the runs with the switch off are only reported.

#include "af_knobs.h"
#include "af_strict_sums.cuh"
#include "nc_kernels.cuh"
#include "nc_rdma.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace nc;

namespace {

int g_fail = 0, g_checks = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    g_fail += !ok;
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
}

template <class T> T* dev(size_t n) {
    void* p = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    NC_CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return static_cast<T*>(p);
}
template <class T> T* dev(const std::vector<T>& v) {
    T* p = dev<T>(v.size());
    NC_CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> std::vector<T> host(const T* p, size_t n) {
    std::vector<T> v(n);
    NC_CUDA_CHECK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

std::mt19937 rng(20261228);
std::vector<uint32_t> words(size_t n) { std::vector<uint32_t> v(n); for (auto& x : v) x = rng(); return v; }
std::vector<float> floats(size_t n, float lo, float hi) { std::uniform_real_distribution<float> u(lo, hi); std::vector<float> v(n); for (auto& x : v) x = u(rng); return v; }
std::vector<__nv_bfloat16> normal(size_t n, float s) { std::normal_distribution<float> d(0.0f, s); std::vector<__nv_bfloat16> v(n); for (auto& x : v) x = __float2bfloat16(d(rng)); return v; }

cudaStream_t g_s = nullptr;
void sync() { NC_CUDA_CHECK(cudaStreamSynchronize(g_s)); }
void strict(bool on) { if (!af_set(AfKnob::AF_STRICT_SUMS, on ? 1 : 0)) { std::printf("AF_STRICT_SUMS cannot be set\n"); std::exit(2); } }

// What a case leaves behind. `num` goes into the comparison of strict against normal, `list` is compared with the host's selection.
struct Out {
    std::vector<float>   num;
    std::vector<int32_t> list;
    uint64_t hash() const {
        uint64_t h = 1469598103934665603ull;
        const auto add = [&](const void* p, size_t n) { for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ull; };
        add(num.data(), num.size() * 4);
        add(list.data(), list.size() * 4);
        return h;
    }
};
void put(Out& o, const float* p, size_t n) { const auto v = host(p, n); o.num.insert(o.num.end(), v.begin(), v.end()); }
void put(Out& o, const __nv_bfloat16* p, size_t n) { for (const auto& x : host(p, n)) o.num.push_back(__bfloat162float(x)); }

struct Case {
    std::string name;                    // family, a blank, details. Lists come from the DSA and from the draft candidates
    bool        orderly;                 // upstream repeats itself here: must be equal with the switch off too
    bool        graph;                   // the engine captures this one
    std::function<void()> prepare;
    std::function<void()> launch;        // launches only, so that it can be captured
    std::function<Out()>  collect;
    std::function<std::vector<int32_t>()> want;   // top-k lists: positions in ascending order, ties go to the lowest
    Out run() const { if (prepare) prepare(); launch(); sync(); return collect(); }
};
std::vector<Case> g_cases;

// ---------------------------------------------------------------------------------------------------------------------
// Feed forward pair: W1 adds sc * bsum of its blocks into one sum per row, W2 with 5 bit weights uses it
// ---------------------------------------------------------------------------------------------------------------------
LinearWeight fitq_weight(FitqCode code, int N, int K) {
    LinearWeight w{};
    w.N = N; w.K = K; w.mode = WeightQuantMode::FITQ2; w.fitq_code = code; w.fitq_rot_out = 128;
    w.data          = dev(words(w.data_bytes() / 4));
    w.fitq_s_row    = dev(floats(N, 0.002f, 0.01f));
    w.fitq_sign_in  = dev(words(K / 32));
    w.fitq_sign_out = dev(words(N / 32));
    return w;
}

void ffn_cases() {
    constexpr int D = 512, H = 2816, D2 = 2048, MAX_M = 48;     // 22 blocks per row sum, as in the dense layers of the small test model
    auto* x  = dev(normal(static_cast<size_t>(MAX_M) * D, 0.5f));
    auto* y  = dev<__nv_bfloat16>(static_cast<size_t>(MAX_M) * D2);
    auto* w1 = new LinearWeight(fitq_weight(FitqCode::FQ5, H, D));
    auto* w2 = new LinearWeight(fitq_weight(FitqCode::FQ5, D2, H));
    auto* w6 = new LinearWeight(fitq_weight(FitqCode::FQ6, D2, H));
    auto* o1 = new LinearWeight(*w1);                            // the same weights as expanded INT8, what long prefill uses
    auto* o2 = new LinearWeight(*w2);
    o1->fitq_optc_shadow = dev<uint4>(static_cast<size_t>(H) * D / sizeof(uint4));
    o2->fitq_optc_shadow = dev<uint4>(static_cast<size_t>(D2) * H / sizeof(uint4));
    launch_fitq_expand_optc_s8(*w1, o1->fitq_optc_shadow, g_s);
    launch_fitq_expand_optc_s8(*w2, o2->fitq_optc_shadow, g_s);
    const auto collect = [=](int M) { return [=] { Out o; put(o, y, static_cast<size_t>(M) * D2); return o; }; };
    const auto pair = [=](const std::string& name, const LinearWeight* a, const LinearWeight* b, int M, int mode256 = -1) {
        g_cases.push_back({name, b->fitq_code != FitqCode::FQ5, M <= 32, {}, [=] {
            set_fitq_optc_256x128_override(mode256);
            launch_fitq_ffn_pair(x, *a, *b, y, M, 16.0f, g_s);
            set_fitq_optc_256x128_override(-1);
        }, collect(M), {}});
    };
    for (int M : {5, 12, 20, 32}) pair("ffn decode M=" + std::to_string(M), w1, w2, M);
    pair("ffn prefill", w1, w2, MAX_M);
    pair("ffn prefill int8 128x128", o1, o2, MAX_M, 0);
    pair("ffn prefill int8 256x128", o1, o2, MAX_M, 1);
    pair("ffn6 decode, 6 bit W2 has no row sum", w1, w6, 12);
    pair("ffn6 prefill, 6 bit W2 has no row sum", w1, w6, MAX_M);
    // The decode graphs quantise the rows in the kernel before, which also clears the sum that W1 adds to. Here the pair in front leaves the rows
    // where W1 expects them, and the sum is cleared by hand: the strict launcher keeps one that has more in it, and counts it.
    g_cases.push_back({"ffn decode M=12, rows quantised before", false, true, {}, [=] {
        launch_fitq_ffn_pair(x, *w1, *w2, y, 12, 16.0f, g_s);
        uint32_t* q; float *sc, *sum, *sum2;
        get_fitq_a8_buffers(g_s, q, sc, sum, sum2);
        NC_CUDA_CHECK(cudaMemsetAsync(sum2, 0, 12 * sizeof(float), g_s));
        launch_fitq_ffn_pair_prequant(*w1, *w2, y, 12, 16.0f, g_s);
    }, collect(12), {}});

    constexpr int S = 3;                                         // streams of the wide residual
    auto* wide0 = dev(normal(static_cast<size_t>(MAX_M) * S * D, 0.5f));
    auto* wide  = dev<__nv_bfloat16>(static_cast<size_t>(MAX_M) * S * D);
    auto* logit = dev(normal(S, 1.0f));
    auto* norm  = dev(normal(D, 1.0f));
    g_cases.push_back({"ffn prefill with residual streams", false, false, [=] {
        NC_CUDA_CHECK(cudaMemcpy(wide, wide0, static_cast<size_t>(MAX_M) * S * D * 2, cudaMemcpyDeviceToDevice));
    }, [=] {
        launch_fitq_wide_write_read_rmsnorm_ffn_pair(wide, x, logit, logit, 0.25f, logit, norm, S, 1e-5f, *w1, *w2, y, MAX_M, 16.0f, g_s);
    }, collect(MAX_M), {}});
}

// ---------------------------------------------------------------------------------------------------------------------
// Routed experts: ten experts of a token are added into one row
// ---------------------------------------------------------------------------------------------------------------------
std::vector<int32_t> routes(int T, int E) {                      // ten different experts per row, some of them shared by many rows
    std::vector<int32_t> v;
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> e(E);
        for (int i = 0; i < E; ++i) e[i] = i;
        std::shuffle(e.begin() + 2, e.end(), rng);
        v.insert(v.end(), e.begin(), e.begin() + 10);
        std::shuffle(v.end() - 10, v.end(), rng);
    }
    return v;
}

void moe_case(const std::string& name, const MoeRoutedWeights& w, int T, bool orderly) {
    const int L = w.latent_dim, H = w.hidden_dim, S = T * 10;
    auto* x = dev(normal(static_cast<size_t>(T) * L, 0.5f));
    auto* ids = dev(routes(T, w.num_experts));
    auto* wts = dev(floats(S, 0.01f, 0.3f));
    auto* inter = dev<__nv_bfloat16>(static_cast<size_t>(S) * H);
    auto* out = dev<__nv_bfloat16>(static_cast<size_t>(T) * L);
    auto* acc = dev<float>(static_cast<size_t>(T) * L);
    auto* xg = reinterpret_cast<__nv_bfloat16*>(dev<int32_t>(S));
    auto* og = dev<__nv_bfloat16>(static_cast<size_t>(S) * L);
    auto* gidx = dev<int32_t>(S);
    auto* gwt = dev<float>(S);
    g_cases.push_back({name + " T=" + std::to_string(T), orderly, T <= 20, {}, [=] {
        if (w.is_fitq2) launch_moe_fitq2_latent(x, ids, wts, w, inter, acc, out, T, 16.0f, g_s, xg, og, gidx, gwt);
        else            launch_moe_mxfp4_latent(x, ids, wts, w, inter, acc, out, T, 16.0f, g_s);
    }, [=] {
        Out o; put(o, out, static_cast<size_t>(T) * L);
        if (!w.is_fitq2 || T <= 16) put(o, acc, static_cast<size_t>(T) * L);
        return o;
    }, {}});
}

void moe_cases() {
    constexpr int E = 24;
    const auto fitq = [](int H, int L) {
        MoeRoutedWeights w{};
        const size_t tiles = static_cast<size_t>(E) * (H / 16) * (L / 16) * 28;
        w.is_fitq2 = true; w.num_experts = E; w.hidden_dim = H; w.latent_dim = L;
        w.fitq_w1_streams  = dev(words(tiles));            w.fitq_w2_streams  = dev(words(tiles));
        w.fitq_w1_srow     = dev(floats(E * H, 0.004f, 0.016f)); w.fitq_w2_srow = dev(floats(E * L, 0.004f, 0.016f));
        w.fitq_w1_sign_in  = dev(words(L / 32));           w.fitq_w1_sign_out = dev(words(E * (H / 32)));
        w.fitq_w2_sign_in  = dev(words(E * (H / 32)));     w.fitq_w2_sign_out = dev(words(E * (L / 32)));
        return w;
    };
    set_fitq_moe_m64(true);                                      // what the engine sets for this model
    set_fitq_moe_og10(true);
    const MoeRoutedWeights a = fitq(2048, 512), b = fitq(1024, 512);
    moe_case("experts, two halves of K", a, 2, false);
    moe_case("experts, two halves of K", a, 6, false);
    moe_case("experts", b, 16, false);
    moe_case("experts10 of prefill, reduced through a slot table", b, 40, true);

    const auto fp4 = [](int H, int L) {                          // the MTP layer: MXFP4, W2 in stripes along K
        MoeRoutedWeights w{};
        w.num_experts = E; w.hidden_dim = H; w.latent_dim = L;
        const auto codes = [](size_t n) { std::vector<uint8_t> v(n); for (auto& x : v) x = static_cast<uint8_t>(rng()); return v; };
        const std::vector<uint8_t> s1(static_cast<size_t>(E) * H * (L / 32), 125), s2(static_cast<size_t>(E) * L * (H / 32), 125);
        const std::vector<uint8_t> d1 = codes(static_cast<size_t>(E) * H * (L / 2)), d2 = codes(static_cast<size_t>(E) * L * (H / 2));
        const size_t stripes = static_cast<size_t>(H / 32) * (L / 256);
        std::vector<W2StripeK32> km(E * stripes);
        for (int e = 0; e < E; ++e)
            repack_w2_to_kmajor_host(d2.data() + static_cast<size_t>(e) * L * (H / 2), s2.data() + static_cast<size_t>(e) * L * (H / 32), km.data() + e * stripes, H, L);
        w.w1_data = dev(d1); w.w1_scale = dev(s1); w.w2_kmajor = dev(km);
        return w;
    };
    const MoeRoutedWeights c = fp4(512, 1536), d = fp4(512, 512);
    moe_case("mtp experts", c, 1, false);
    moe_case("mtp experts", c, 4, false);
    moe_case("mtp experts", c, 16, false);
    moe_case("mtp experts", d, 20, false);
}

// ---------------------------------------------------------------------------------------------------------------------
// DSA lists. Keys are copies of a few patterns, so that many positions have the same score and some lie at the edge of the list
// ---------------------------------------------------------------------------------------------------------------------
constexpr int TOPK = 2048, PAGES = 52, MAX_POS = PAGES * 256, MAX_T = 40, STRIDE = MAX_POS;

struct Keys {
    int heads, patterns;
    std::vector<uint8_t> q;                 // [MAX_T, heads, 128]
    std::vector<float>   w;                 // [MAX_T, heads]
    std::vector<uint8_t> k;                 // [patterns, 128]
    std::vector<float>   norm;              // [patterns]
    std::vector<int>     of;                // position to pattern
    uint8_t *d_q, *d_k; float* d_w; uint32_t* d_table;

    Keys(int heads_, int patterns_) : heads(heads_), patterns(patterns_) {
        const auto fp8 = [](size_t n) { std::vector<uint8_t> v(n); for (auto& b : v) b = static_cast<uint8_t>(((rng() & 1u) << 7) | ((3 + rng() % 6) << 3) | (rng() & 7u)); return v; };
        q = fp8(static_cast<size_t>(MAX_T) * heads * 128); w = floats(static_cast<size_t>(MAX_T) * heads, -0.5f, 1.5f);
        k = fp8(static_cast<size_t>(patterns) * 128);      norm = floats(patterns, 0.2f, 2.0f);
        // Of two patterns the first one is rare: too few keys for a list, and more ties behind them than a list has places
        for (int j = 0; j < MAX_POS; ++j) of.push_back(patterns == MAX_POS ? j : patterns == 2 ? rng() % 16 != 0 : static_cast<int>(rng() % patterns));
        std::vector<uint32_t> table(PAGES);
        for (int i = 0; i < PAGES; ++i) table[i] = i;
        std::shuffle(table.begin(), table.end(), rng);
        std::vector<uint8_t> pages(static_cast<size_t>(PAGES) * INDEXER_PAGE_BYTES);
        for (int j = 0; j < MAX_POS; ++j) {
            uint8_t* page = pages.data() + static_cast<size_t>(table[j >> 8]) * INDEXER_PAGE_BYTES;
            std::memcpy(page + (j & 255) * 128, &k[static_cast<size_t>(of[j]) * 128], 128);
            std::memcpy(page + INDEXER_PAGE_K_BYTES + (j & 255) * 4, &norm[of[j]], 4);
        }
        d_q = dev(q); d_w = dev(w); d_k = dev(pages); d_table = dev(table);
    }
    static std::vector<float> value(const uint8_t* b, size_t n) { std::vector<float> f(n); for (size_t i = 0; i < n; ++i) { __nv_fp8_e4m3 v; v.__x = b[i]; f[i] = static_cast<float>(v); } return f; }
    // The correct list of query row t over the first n positions
    void select(int t, int n, std::vector<int32_t>& to) const {
        if (n <= TOPK) { for (int i = 0; i < TOPK; ++i) to.push_back(i < n ? i : -1); return; }
        const std::vector<float> fq = value(&q[static_cast<size_t>(t) * heads * 128], static_cast<size_t>(heads) * 128), fk = value(k.data(), k.size());
        std::vector<double> s(patterns);
        for (int p = 0; p < patterns; ++p) {
            for (int h = 0; h < heads; ++h) {
                double dot = 0;
                for (int c = 0; c < 128; ++c) dot += static_cast<double>(fq[h * 128 + c]) * fk[static_cast<size_t>(p) * 128 + c];
                s[p] += w[static_cast<size_t>(t) * heads + h] * std::max(0.0, dot);
            }
            s[p] *= norm[p];
        }
        std::vector<int32_t> pos(n);
        for (int i = 0; i < n; ++i) pos[i] = i;
        std::nth_element(pos.begin(), pos.begin() + TOPK - 1, pos.end(), [&](int a, int b) { return s[of[a]] != s[of[b]] ? s[of[a]] > s[of[b]] : a < b; });
        std::sort(pos.begin(), pos.begin() + TOPK);
        to.insert(to.end(), pos.begin(), pos.begin() + TOPK);
    }
};

float* g_scores = nullptr;
int32_t* g_list = nullptr;

std::function<void()> clear_list = [] { NC_CUDA_CHECK(cudaMemset(g_list, 0x5A, static_cast<size_t>(MAX_T) * TOPK * 4)); };
std::function<Out()> read_list(int rows) { return [rows] { Out o; o.list = host(g_list, static_cast<size_t>(rows) * TOPK); return o; }; }

void dsa_case(const std::string& name, const Keys* k, int start, int T, std::function<void()> launch) {
    g_cases.push_back({"dsa " + name + ", " + std::to_string(k->heads) + " heads, " + std::to_string(k->patterns) + " patterns", false, false,
        clear_list, launch, read_list(T), [=] { std::vector<int32_t> v; for (int t = 0; t < T; ++t) k->select(t, start + t + 1, v); return v; }});
}

void dsa_cases() {
    g_scores = dev<float>(static_cast<size_t>(MAX_T) * STRIDE + (8u << 20));
    g_list   = dev<int32_t>(static_cast<size_t>(MAX_T) * TOPK);
    set_smqa_fitq2_r13_opt(true);                                // what the engine sets for this model
    const Keys* two = new Keys(8, 2);
    const Keys* two4 = new Keys(4, 2);
    const Keys* few = new Keys(8, 3);
    const Keys* some = new Keys(8, 40);
    const Keys* all = new Keys(8, MAX_POS);
    const Keys* four = new Keys(4, 40);
    for (const Keys* k : {some, four}) dsa_case("one lane", k, 2100, 3, [=] {
        launch_dsa_indexer_score_topk(k->d_q, k->d_w, k->d_k, g_scores, g_list, 3, 2100, TOPK, STRIDE, g_s, k->d_table, k->heads);
    });
    for (const Keys* k : {some, all}) dsa_case("prefill across 2048", k, 2040, 40, [=] {
        launch_dsa_indexer_score_topk_prefill(k->d_q, k->d_w, k->d_k, g_scores, 8 << 20, g_list, 40, 2040, TOPK, g_s, true, 0, k->d_table, k->heads);
    });
    for (const Keys* k : {two, two4, few, some, all, four}) dsa_case("prefill beyond 12288", k, 12290, 6, [=] {
        launch_dsa_indexer_score_topk_prefill(k->d_q, k->d_w, k->d_k, g_scores, 8 << 20, g_list, 6, 12290, TOPK, g_s, true, 0, k->d_table, k->heads);
    });
    // Two lanes of a decode batch, the first one crosses 2048 positions
    for (const Keys* k : {some, all, four}) for (int wide = 0; wide < (k->heads == 8 ? 2 : 1); ++wide) for (int host_batch = 0; host_batch < 2 - wide; ++host_batch) {
        SmqaLaneBatch b{};
        b.num_lanes = 2; b.max_rows = 4; b.total_rows = 6; b.score_stride = STRIDE; b.kv_layer_stride_rows = MAX_POS;
        const int start[2] = {2046, 2600}, rows[2] = {4, 2};
        for (int l = 0, r = 0; l < 2; r += rows[l++]) { b.row0[l] = r; b.rows[l] = rows[l]; b.start_pos[l] = start[l]; b.idx_cache[l] = k->d_k; b.page_table[l] = k->d_table; }
        auto* d_b = dev(std::vector<SmqaLaneBatch>{b});
        g_cases.push_back({"dsa two lanes" + std::string(host_batch ? ", batch by value" : wide ? ", AF_DSA_WIDE8" : "") + ", " + std::to_string(k->heads) + " heads, " + std::to_string(k->patterns) + " patterns", false, host_batch == 0, clear_list, [=] {
            af_set(AfKnob::AF_DSA_WIDE8, wide);
            if (host_batch) launch_dsa_indexer_score_topk_lanes(k->d_q, k->d_w, b, g_scores, static_cast<int64_t>(MAX_T) * STRIDE, g_list, TOPK, g_s, k->heads);
            else            launch_dsa_indexer_score_topk_lanes_dev(k->d_q, k->d_w, d_b, 2, 4, 0, true, g_scores, g_list, TOPK, g_s, 6, nullptr, k->heads);
            af_set(AfKnob::AF_DSA_WIDE8, 0);
        }, read_list(6), [=] {
            std::vector<int32_t> v;
            for (int l = 0; l < 2; ++l) for (int t = 0; t < rows[l]; ++t) k->select(b.row0[l] + t, start[l] + t + 1, v);
            return v;
        }});
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Draft candidates of one rank without the PCA head: every column that passes min_p, or the first ones when there are too many
// ---------------------------------------------------------------------------------------------------------------------
void draft_cases() {
    constexpr int B = 4, COLS = 9001, COL0 = 9001;               // the last 256 columns are not complete
    auto h = floats(static_cast<size_t>(B) * COLS, -8.0f, 8.0f);
    std::vector<float> top(static_cast<size_t>(B) * PARALLEL_VERIFY_TILES, -1e9f);
    std::vector<DraftLaneDesc> desc(B);
    for (int b = 0; b < B; ++b) {
        top[static_cast<size_t>(b) * PARALLEL_VERIFY_TILES] = *std::max_element(h.begin() + b * COLS, h.begin() + (b + 1) * COLS);
        desc[b].prop_slot = 4 * b; desc[b].temperature = 0.8f; desc[b].min_p = b == 1 ? 0.0f : 0.02f; desc[b].greedy = b == 2;
    }
    auto* logits = dev(h);
    auto* d_top = dev(top);
    auto* d_desc = dev(desc);
    for (int cap : {64, 4096}) {
        auto* pairs = dev<RdmaSparsePair>(static_cast<size_t>(B) * cap);
        auto* cnt = dev<int32_t>(B);
        auto* slot = dev<int32_t>(B);
        g_cases.push_back({"draft candidates, " + std::to_string(cap) + " places", false, true, [=] {
            NC_CUDA_CHECK(cudaMemset(pairs, 0, static_cast<size_t>(B) * cap * sizeof(RdmaSparsePair)));
            NC_CUDA_CHECK(cudaMemset(cnt, 0x5A, B * 4));
        }, [=] {
            launch_dist_draft_local_compact(logits, B, COLS, COL0, cap, d_desc, d_top, pairs, cnt, slot, g_s);
        }, [=] {
            Out o;
            o.list = host(cnt, B);
            for (int32_t s : host(slot, B)) o.list.push_back(s);
            for (const RdmaSparsePair& p : host(pairs, static_cast<size_t>(B) * cap)) { int32_t v[2]; std::memcpy(v, &p, 8); o.list.insert(o.list.end(), v, v + 2); }
            return o;
        }, [=] {
            std::vector<int32_t> n(B, 0), v(static_cast<size_t>(B) * cap * 2, 0), slots;
            for (int b = 0; b < B; ++b) {
                slots.push_back(desc[b].greedy ? -1 : desc[b].prop_slot);
                const double cut = desc[b].min_p > 0 ? top[static_cast<size_t>(b) * PARALLEL_VERIFY_TILES] + static_cast<double>(desc[b].temperature) * std::log(static_cast<double>(desc[b].min_p)) : -1e300;
                for (int c = 0; c < COLS && !desc[b].greedy; ++c) {
                    const float x = h[static_cast<size_t>(b) * COLS + c];
                    if (x < cut) continue;
                    const RdmaSparsePair p{COL0 + c, x};
                    if (n[b] < cap) std::memcpy(&v[(static_cast<size_t>(b) * cap + n[b]) * 2], &p, 8);
                    ++n[b];
                }
            }
            n.insert(n.end(), slots.begin(), slots.end());
            n.insert(n.end(), v.begin(), v.end());
            return n;
        }});
    }
}

void setup() {
    NC_CUDA_CHECK(cudaStreamCreate(&g_s));
    warmup_fitq_workspace();
    warmup_sparse_mqa_kernels();
    ffn_cases();
    moe_cases();
    dsa_cases();
    draft_cases();
    sync();
}

// ---------------------------------------------------------------------------------------------------------------------
// --check
// ---------------------------------------------------------------------------------------------------------------------
void check_row_sums() {
    constexpr int M = 7, N = 11264;                              // the feed forward width of one rank of Flash
    const auto q = words(static_cast<size_t>(M) * N / 4);
    const auto sc = floats(static_cast<size_t>(M) * (N / 128), 1e-4f, 0.3f);
    const auto sum_of = [&](int m, bool backwards) {
        volatile float sum = 0.0f;
        for (int k = 0; k < N / 128; ++k) {
            const int b = backwards ? N / 128 - 1 - k : k;
            int v = 0;
            for (int i = 0; i < 128; ++i) v += reinterpret_cast<const int8_t*>(q.data())[(static_cast<size_t>(m) * N) + b * 128 + i];
            volatile float add = sc[static_cast<size_t>(m) * (N / 128) + b] * static_cast<float>(v);
            sum = sum + add;
        }
        return static_cast<float>(sum);
    };
    std::vector<float> before(M);                                // what the normal kernel wrote, in another order
    for (int m = 0; m < M; ++m) before[m] = sum_of(m, true);
    before[2] += *std::max_element(sc.begin() + 2 * (N / 128), sc.begin() + 3 * (N / 128));     // one INT8 value of one block is off by one
    before[5] = std::nanf("");
    const uint32_t wrong = af_strict_stats().sums;
    auto* d_sum = dev(before);
    af_strict_row_sums(dev(q), dev(sc), d_sum, M, N, g_s);
    sync();
    const auto got = host(d_sum, M);
    int bad = 0, kept = 0;
    for (int m = 0; m < M; ++m) {
        const float sum = sum_of(m, false);
        if (m == 2 || m == 5) kept += std::memcmp(&before[m], &got[m], 4) == 0;
        else bad += std::memcmp(&sum, &got[m], 4) != 0;
    }
    check(bad == 0, "row sums equal the sum of the host over blocks 0, 1, 2, ...");
    check(kept == 2 && af_strict_stats().sums - wrong == 2, "a row sum that no order gives stays as it is and is counted");
}

void check_cases() {
    std::map<std::string, uint64_t> hash;
    for (const Case& c : g_cases) {
        strict(false); const Out a = c.run();
        strict(true);  const Out b = c.run();
        hash[c.name] = b.hash();
        if (c.want) {
            const auto want = c.want();
            size_t wrong = 0;
            for (size_t i = 0; i < want.size(); ++i) wrong += want[i] != b.list[i];
            check(want.size() == b.list.size() && wrong == 0, c.name + ": list equals the selection of the host, " + std::to_string(wrong) + " entries differ");
            continue;
        }
        double err = 0, big = 0;
        for (size_t i = 0; i < a.num.size(); ++i) { err = std::max(err, std::fabs(static_cast<double>(a.num[i]) - b.num[i])); big = std::max(big, std::fabs(static_cast<double>(a.num[i]))); }
        char s[160];
        std::snprintf(s, sizeof s, ": close to the normal result, largest difference %.2g of %.3g", err, big);
        // One step of BF16 at the largest value is 2^-8 of it. FP32 sums agree far better, but the same limit serves both
        check(big > 0 && err <= big / 250.0 && std::isfinite(err), c.name + s);
    }
    check(hash.at("ffn decode M=12") == hash.at("ffn decode M=12, rows quantised before"), "both launchers of the pair give the same bytes");
}

// Decode runs from captured graphs, and the kernels behind the upstream ones are captured with them. The graphs use a stream of their
// own, on which nothing has run, because memory cannot be allocated during a capture.
void check_graphs() {
    strict(true);
    std::vector<uint64_t> want;
    for (const Case& c : g_cases) want.push_back(c.graph ? c.run().hash() : 0);
    NC_CUDA_CHECK(cudaStreamCreate(&g_s));
    bind_fitq_workspace(g_s);
    af_strict_prepare(g_s, 1536);
    for (size_t n = 0; n < g_cases.size(); ++n) {
        const Case& c = g_cases[n];
        if (!c.graph) continue;
        cudaGraph_t g = nullptr;
        cudaGraphExec_t x = nullptr;
        NC_CUDA_CHECK(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeThreadLocal));
        c.launch();
        NC_CUDA_CHECK(cudaStreamEndCapture(g_s, &g));
        NC_CUDA_CHECK(cudaGraphInstantiate(&x, g, 0));
        int bad = 0;
        for (int i = 0; i < 2; ++i) {
            if (c.prepare) c.prepare();
            NC_CUDA_CHECK(cudaGraphLaunch(x, g_s));
            sync();
            bad += c.collect().hash() != want[n];
        }
        check(bad == 0, c.name + ": the same from a graph");
        NC_CUDA_CHECK(cudaGraphExecDestroy(x));
        NC_CUDA_CHECK(cudaGraphDestroy(g));
    }
}

void check_broken_list() {
    const Keys k(8, MAX_POS);
    const int n = 3000;
    auto h = floats(STRIDE, 0.0f, 1.0f);
    auto* sc = dev(h);
    std::vector<int32_t> good(n), list;
    for (int i = 0; i < n; ++i) good[i] = i;
    std::sort(good.begin(), good.end(), [&](int a, int b) { return h[a] > h[b]; });
    const auto run = [&](std::vector<int32_t> v) {
        auto* d = dev(v);
        const AfStrictStats s0 = af_strict_stats();
        af_strict_topk_dense(sc, STRIDE, d, 1, n - 1, TOPK, g_s);
        sync();
        list = host(d, TOPK);
        return af_strict_stats().wrong - s0.wrong;
    };
    std::vector<int32_t> v(good.begin(), good.begin() + TOPK), sorted = v;
    std::sort(sorted.begin(), sorted.end());
    check(run(v) == 0 && list == sorted, "a correct list is put in ascending order");
    auto w = v; w[100] = good[TOPK];                             // the best position that does not belong in it, for one that does
    check(run(w) == 1 && list == w, "a list with a wrong position stays as it is and is counted");
    w = v; w[7] = w[8];
    check(run(w) == 1 && list == w, "a list with the same position twice stays as it is and is counted");
}

// Where upstream has only a kernel that adds into the rows of the tokens, the strict launcher says so instead of going on
void check_refusals() {
    constexpr int E = 24, H = 512, L = 512, MAX = 33;
    MoeRoutedWeights w{};
    w.num_experts = E; w.hidden_dim = H; w.latent_dim = L;
    w.w1_data = dev<uint8_t>(static_cast<size_t>(E) * H * (L / 2)); w.w1_scale = dev<uint8_t>(static_cast<size_t>(E) * H * (L / 32));
    w.w2_data = dev<uint8_t>(static_cast<size_t>(E) * L * (H / 2)); w.w2_scale = dev<uint8_t>(static_cast<size_t>(E) * L * (H / 32));
    auto* x = dev(normal(static_cast<size_t>(MAX) * L, 0.5f));
    auto* ids = dev(routes(MAX, E));
    auto* wts = dev(floats(MAX * 10, 0.01f, 0.3f));
    auto* inter = dev<__nv_bfloat16>(static_cast<size_t>(MAX) * 10 * H);
    auto* out = dev<__nv_bfloat16>(static_cast<size_t>(MAX) * L);
    auto* acc = dev<float>(static_cast<size_t>(MAX) * L);
    for (int T : {1, 4, MAX}) {
        const auto refused = [&](bool on) {
            strict(on);
            bool r = false;
            try { launch_moe_mxfp4_latent(x, ids, wts, w, inter, acc, out, T, 16.0f, g_s); }
            catch (const std::runtime_error& e) { r = std::strstr(e.what(), "AF_STRICT_SUMS") != nullptr; }
            sync();
            return r;
        };
        const bool off = refused(false), on = refused(true);
        check(!off && on, "mtp experts without the K-major W2, T=" + std::to_string(T) + ": they run with the switch off and are refused with it on");
    }
}

int run_checks() {
    setup();
    strict(true);
    check_row_sums();
    const AfStrictStats s0 = af_strict_stats();
    check_cases();
    const AfStrictStats s1 = af_strict_stats();
    check(s1.wrong == s0.wrong && s1.sums == s0.sums, "no list and no row sum of an upstream kernel was wrong");
    check(s1.lists > s0.lists && s1.ties > s0.ties && s1.rescans > s0.rescans, "there were lists with ties at the edge (" + std::to_string(s1.ties - s0.ties) + " of " +
          std::to_string(s1.lists - s0.lists) + ") and rows that were scored again (" + std::to_string(s1.rescans - s0.rescans) + ")");
    check_broken_list();
    check_refusals();
    check_graphs();
    std::printf("strict_sums --check: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// The comparison between processes
// ---------------------------------------------------------------------------------------------------------------------
using Hashes = std::map<std::string, std::string>;
Hashes child(const std::string& env) {
    char self[4096];
    const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
    self[n > 0 ? n : 0] = 0;
    Hashes h;
    std::FILE* f = popen((env + " '" + self + "' --run").c_str(), "r");
    char line[1024];
    while (f != nullptr && std::fgets(line, sizeof line, f) != nullptr) {
        char* tab = std::strchr(line, '\t');
        if (tab == nullptr) { std::fputs(line, stdout); continue; }
        *tab = 0;
        h[line] = std::string(tab + 1, 16);
    }
    const int rc = f != nullptr ? pclose(f) : -1;
    check(rc == 0 && !h.empty(), "[" + env + "] ran " + std::to_string(h.size()) + " cases, status " + std::to_string(rc));
    return h;
}

int compare_orders() {
    const bool emu = std::getenv("EMU_HOME") != nullptr;
    const char* orders[4] = {"EMU_CTA_ORDER=fwd", "EMU_CTA_ORDER=rev EMU_THREAD_ORDER=rev", "EMU_CTA_ORDER=rand EMU_SEED=11",
                             "EMU_CTA_ORDER=rand EMU_THREAD_ORDER=rand EMU_WARPS=fair EMU_SEED=12"};
    for (int on = 1; on >= 0; --on) {
        std::vector<Hashes> h;
        for (const char* o : orders) h.push_back(child(std::string("EMU_FADD=round AF_STRICT_SUMS=") + (on ? "1 " : "0 ") + o));
        std::map<std::string, std::pair<int, int>> family;       // cases that differ, cases
        for (const auto& [name, first] : h[0]) {
            const bool orderly = name[0] == '=';
            int diff = 0;
            for (const Hashes& x : h) diff += x.count(name) == 0 || x.at(name) != first;
            if (on || orderly) check(diff == 0, std::string(on ? "on:  " : "off: ") + name.substr(orderly) + " is the same in all four orders");
            else std::printf("       off: %s %s\n", name.c_str(), diff ? "differs" : "is the same");
            auto& f = family[name.substr(0, name.find(' '))];
            f.first += diff != 0; ++f.second;
        }
        if (on) continue;
        for (const auto& [name, f] : family) {
            if (name[0] == '=') continue;
            const std::string s = "off: " + name + " differs between orders in " + std::to_string(f.first) + " of " + std::to_string(f.second) + " cases";
            if (emu) check(f.first > 0, s); else std::printf("       %s\n", s.c_str());
        }
    }
    return g_fail;
}

} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    try {
        if (mode == "--check") return run_checks();
        if (mode == "--run") {
            setup();
            for (const Case& c : g_cases) std::printf("%s%s\t%016llx\n", c.orderly ? "=" : "", c.name.c_str(), static_cast<unsigned long long>(c.run().hash()));
            if (af_strict() && af_strict_stats().wrong != 0) { std::printf("%u wrong lists\n", af_strict_stats().wrong); return 1; }
            return 0;
        }
    } catch (const std::exception& e) { std::printf("exception: %s\n", e.what()); return 2; }
    compare_orders();                                            // before the first CUDA call of this process
    const int rc = g_fail;
    std::printf("strict_sums: %d checks, %d failed\n", g_checks, g_fail);
    std::fflush(stdout);
    g_checks = g_fail = 0;
    return run_checks() || rc != 0;
}
