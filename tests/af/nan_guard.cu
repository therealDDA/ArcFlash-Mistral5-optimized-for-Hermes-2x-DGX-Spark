// A NaN in the model state (upstream issue 49, pull request 51).
//  - Router: scores that are not a number must not become expert numbers outside the table. Without the guard a row of NaN leaves the
//    start value 0x7FFFFFFF as the best expert, and the kernel reads and writes its own shared memory with it, the expert kernels weights
//    far outside their buffers (Xid 31 on both ranks). Rows with fewer than ten scores name every expert once. For healthy rows the ids and
//    weights have the same bits as those of upstream's kernel, of which a copy is below.
//  - Draft finalizers: a row without a best token drafts token 0, a proposal with probability 1 and no other candidates, never the start
//    value, because the next kernel reads the embedding of that token.
//  - Row guard: finds the rows no token can be read from, and reports no other row.
//   tools/gpuemu/run.sh -t tests/af/nan_guard.cu
#include "af_row_guard.h"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace nc;

namespace {
constexpr int E = 512, K = 10, T = 48;
constexpr float SCALE = 2.5f;
const float NAN_F = std::numeric_limits<float>::quiet_NaN();
int g_fail = 0;
void check(bool ok, const char* what) { std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what); g_fail += !ok; }

template <class V> V* up(const std::vector<V>& h) {
    V* p = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&p, h.size() * sizeof(V)));
    NC_CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice));
    return p;
}
template <class V> std::vector<V> down(const V* p, size_t n) {
    std::vector<V> h(n);
    NC_CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(V), cudaMemcpyDeviceToHost));
    return h;
}

// ---------------------------------------------------------------------------------------------------------------------
// router
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float sigmoidf_fast(float x) { return 1.0f / (1.0f + expf(-x)); }

// sigmoid_bias_topk_kernel of upstream 8300e537, unchanged. Only for rows with at least ten scores.
__global__ void upstream_topk_kernel(
    const float* __restrict__ logits,      // [T, 512]
    const float* __restrict__ router_bias, // [512]
    int32_t* __restrict__ topk_ids,        // [T, 10]
    float* __restrict__ topk_weights,      // [T, 10]
    int T, int num_experts, int top_k, float routed_scale,
    bool bias_in_logit_space)
{
    int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_scores[512];
    __shared__ float s_keys[512];
    __shared__ int32_t s_ids[16];
    __shared__ float s_wts[16];

    const float* row = logits + static_cast<int64_t>(t) * num_experts;
    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
        float lg = row[e];
        float sc = sigmoidf_fast(lg);
        s_scores[e] = sc;
        s_keys[e]   = (bias_in_logit_space ? lg : sc) + router_bias[e];
    }
    __syncthreads();

    // 1 block of 128 threads -> iterative max-reduction over 512 experts for top_k=10 (ultra-fast in SMEM!)
    __shared__ float s_best_val[4];
    __shared__ int32_t s_best_idx[4];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0x7FFFFFFF;
        for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
            float kv = s_keys[e];
            if (kv > best_v || (kv == best_v && e < best_i)) {
                best_v = kv;
                best_i = e;
            }
        }
        // Warp-level argmax reduction
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_best_val[warp] = best_v;
            s_best_idx[warp] = best_i;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            float bv = s_best_val[0];
            int32_t bi = s_best_idx[0];
            for (int w = 1; w < 4; ++w) {
                if (s_best_val[w] > bv || (s_best_val[w] == bv && s_best_idx[w] < bi)) {
                    bv = s_best_val[w];
                    bi = s_best_idx[w];
                }
            }
            s_ids[k] = bi;
            s_wts[k] = s_scores[bi];
            s_keys[bi] = -FLT_MAX; // Mask out for next iteration
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float sum_w = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_w += s_wts[k];
        float inv_sum = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            topk_ids[t * top_k + k]     = s_ids[k];
            topk_weights[t * top_k + k] = s_wts[k] * inv_sum;
        }
    }
}

// how many scores of a row are numbers: rows 8 to 17 have 0 to 9 of 512, the others are healthy
int numbers(int t) { return t >= 8 && t < 18 ? t - 8 : E; }

void router(bool logit_space, bool infinite, cudaStream_t s) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> lg(size_t(T) * E), bias(E);
    for (auto& v : bias) v = 0.1f * nd(rng);
    for (int e = 0; e < 40; e += 2) bias[e] = 0.125f;
    std::vector<std::vector<int>> good(T);
    for (int t = 0; t < T; ++t) {
        std::vector<int> p(E);
        std::iota(p.begin(), p.end(), 0);
        std::shuffle(p.begin(), p.end(), rng);
        for (int e = 0; e < E; ++e) lg[size_t(t) * E + e] = nd(rng);
        if (t % 5 == 4) for (int e = 0; e < 40; e += 2) lg[size_t(t) * E + e] = 9.0f;  // more equal keys than places
        for (int i = numbers(t); i < E; ++i) lg[size_t(t) * E + p[i]] = infinite ? -std::numeric_limits<float>::infinity() : NAN_F;
        good[t].assign(p.begin(), p.begin() + numbers(t));
    }
    float *d_lg = up(lg), *d_b = up(bias), *d_w = up(std::vector<float>(size_t(T) * K, -7.0f)), *d_w0 = up(std::vector<float>(size_t(T) * K, -7.0f));
    int32_t *d_i = up(std::vector<int32_t>(size_t(T) * K, -7)), *d_i0 = up(std::vector<int32_t>(size_t(T) * K, -7));
    launch_sigmoid_bias_topk(d_lg, d_b, d_i, d_w, T, E, K, SCALE, s, logit_space);
    for (int t = 0; t < T; ++t) {
        if (numbers(t) < K) continue;
        upstream_topk_kernel<<<1, 128, 0, s>>>(d_lg + size_t(t) * E, d_b, d_i0 + t * K, d_w0 + t * K, 1, E, K, SCALE, logit_space);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(s));
    const auto ids = down(d_i, size_t(T) * K), ids0 = down(d_i0, size_t(T) * K);
    const auto wts = down(d_w, size_t(T) * K), wts0 = down(d_w0, size_t(T) * K);
    bool same = true, range = true, once = true, picked = true, finite = true, zero = true, sums = true;
    for (int t = 0; t < T; ++t) {
        const int32_t* id = &ids[size_t(t) * K];
        const float* w = &wts[size_t(t) * K];
        if (numbers(t) >= K) same &= !std::memcmp(id, &ids0[size_t(t) * K], K * 4) && !std::memcmp(w, &wts0[size_t(t) * K], K * 4);
        auto key = [&](int e) { const float v = lg[size_t(t) * E + e]; return (logit_space ? v : 1.0f / (1.0f + std::exp(-v))) + bias[e]; };
        auto& g = good[t];
        std::sort(g.begin(), g.end(), [&](int a, int b) { return key(a) > key(b) || (key(a) == key(b) && a < b); });
        float sum = 0;
        for (int k = 0; k < K; ++k) {
            range  &= id[k] >= 0 && id[k] < E;
            finite &= std::isfinite(w[k]) && w[k] >= 0;
            if (k < int(g.size())) picked &= id[k] == g[k] || std::fabs(key(id[k]) - key(g[k])) < 1e-5f;
            else zero &= w[k] == 0;
            sum += w[k];
        }
        once &= std::set<int32_t>(id, id + K).size() == size_t(K);
        sums &= std::fabs(sum - (numbers(t) ? SCALE : 0.0f)) < 1e-4f;
    }
    std::printf("router, bias in %s space, %s\n", logit_space ? "logit" : "score", infinite ? "-Inf" : "NaN");
    check(same, "healthy rows: ids and weights have upstream's bits");
    check(range, "every expert number is inside the table");
    check(once, "no row names an expert twice");
    check(picked, "the experts with a score are the host's, in its order");
    check(finite, "every weight is a number");
    check(zero, "fillers have no weight");
    check(sums, "weights add up to the scale, or to 0 in a row without a score");
    for (float* p : {d_lg, d_b, d_w, d_w0}) cudaFree(p);
    cudaFree(d_i); cudaFree(d_i0);
}

// ---------------------------------------------------------------------------------------------------------------------
// draft finalizers
// ---------------------------------------------------------------------------------------------------------------------
constexpr int LANES = 6, V = 4096, WIN = 8, CAND = 600, TILES = PARALLEL_VERIFY_TILES;
enum class Fin { PCA, SHARDED, DENSE };
struct Drafts { std::vector<int32_t> win, cnt, ids; std::vector<double> q, probs; std::vector<uint32_t> bits; std::vector<DraftRowStats> st; };

bool greedy_lane(int b) { return b == 4 || b == 5; }

// `nan`: which lanes draft from a NaN row. prefilter: the candidates of such a lane were dropped before they reached the finalizer, as
// pca_dist_pack_pairs_kernel does when the draft min_p is above 0. The sampled probabilities start with 0.25, left by an earlier step.
Drafts drafts(Fin fin, float min_p, bool prefilter, const std::set<int>& nan, cudaStream_t s) {
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<DraftLaneDesc> d(LANES);
    std::vector<float> h(size_t(LANES) * V), mx(size_t(LANES) * TILES, -FLT_MAX);
    std::vector<int32_t> ids(size_t(LANES) * SPARSE_DRAFT_MAX_K), cnt(LANES), am(size_t(LANES) * TILES, 0x7fffffff);
    std::vector<double> pr(size_t(LANES) * SPARSE_DRAFT_MAX_K);
    for (int b = 0; b < LANES; ++b) {
        d[b] = {};
        d[b].prop_slot = b; d[b].out_win_idx = b * WIN + 1; d[b].logical_lane = b; d[b].temperature = greedy_lane(b) ? 0.0f : 0.8f;
        d[b].min_p = min_p; d[b].greedy = greedy_lane(b); d[b].rng_key = 77 + b; d[b].rng_step = 3;
        float* z = &h[size_t(b) * V];
        for (int v = 0; v < V; ++v) z[v] = nd(rng);
        const int a = static_cast<int>(std::max_element(z, z + V) - z);
        const bool bad = nan.count(b) != 0;
        if (bad) std::fill(z, z + V, NAN_F);
        else { mx[size_t(b) * TILES] = z[a]; am[size_t(b) * TILES] = a; }
        if (fin == Fin::DENSE) continue;
        // PCA: eff_slot of a greedy lane is lane * 4 + depth, which the kernel only reads. Here only lanes 0 to 3 have an arena slot.
        if (greedy_lane(b)) continue;
        const double cut = min_p > 0 ? static_cast<double>(z[a]) + 0.8 * std::log(static_cast<double>(min_p)) : -1e300;
        for (int i = 0; i < CAND; ++i) {
            const int v = (i * 7 + b) % V;
            const bool in = bad ? !prefilter : (fin == Fin::PCA || z[v] >= cut);
            if (!in) continue;
            ids[size_t(b) * SPARSE_DRAFT_MAX_K + cnt[b]] = v;
            pr[size_t(b) * SPARSE_DRAFT_MAX_K + cnt[b]++] = z[v];
        }
    }
    const int lanes = fin == Fin::PCA ? 4 : LANES;
    SparseDraftArena ar;
    ar.max_proposals = LANES;
    ar.ids = up(ids); ar.probs = up(pr); ar.counts = up(cnt); ar.sampled_q = up(std::vector<double>(LANES, 0.25));
    ar.bitsets = up(std::vector<uint32_t>(size_t(LANES) * SPARSE_BITSET_U32));
    ParallelVerifyScratch pv;
    pv.max_rows = LANES; pv.tile_max = up(mx); pv.tile_argmax = up(am);
    DraftLaneDesc* dd = up(d);
    float* lg = up(h);
    int32_t* win = up(std::vector<int32_t>(size_t(LANES) * WIN, -5));
    DraftRowStats* st = up(std::vector<DraftRowStats>(LANES, DraftRowStats{0.5f, 0.5f, 0.5f, 0.5f, 5}));
    if (fin == Fin::PCA) launch_dist_pca_draft_finalize(dd, lanes, ar, win, s, st);
    else if (fin == Fin::SHARDED) launch_dist_draft_finalize(dd, lanes, pv.tile_max, pv.tile_argmax, ar, win, s);
    else launch_dense_logits_to_sparse_draft(lg, lanes, V, dd, pv, ar, win, s);
    NC_CUDA_CHECK(cudaStreamSynchronize(s));
    Drafts r{down(win, size_t(LANES) * WIN), down(ar.counts, LANES), down(ar.ids, size_t(LANES) * SPARSE_DRAFT_MAX_K), down(ar.sampled_q, LANES), down(ar.probs, size_t(LANES) * SPARSE_DRAFT_MAX_K),
             down(ar.bitsets, size_t(LANES) * SPARSE_BITSET_U32), down(st, LANES)};
    for (void* p : std::initializer_list<void*>{ar.ids, ar.probs, ar.counts, ar.sampled_q, ar.bitsets, pv.tile_max, pv.tile_argmax, dd, lg, win, st}) cudaFree(p);
    return r;
}

// The same candidates with the same probabilities. The dense head collects them with an atomic counter, so their order, and with it the last
// bits of the sum they are divided by, follows the order in which the blocks run.
bool same_lane(const Drafts& a, const Drafts& b, int l, bool ordered) {
    auto list = [&](const Drafts& x) {
        std::vector<std::pair<int32_t, double>> v;
        for (int i = 0; i < x.cnt[l]; ++i) v.emplace_back(x.ids[size_t(l) * SPARSE_DRAFT_MAX_K + i], x.probs[size_t(l) * SPARSE_DRAFT_MAX_K + i]);
        if (!ordered) std::sort(v.begin(), v.end());
        return v;
    };
    auto close = [&](double x, double y) { return ordered ? !std::memcmp(&x, &y, 8) : std::fabs(x - y) <= 1e-12 * std::fabs(x); };
    if (a.cnt[l] != b.cnt[l] || a.win[size_t(l) * WIN + 1] != b.win[size_t(l) * WIN + 1] || !close(a.q[l], b.q[l])) return false;
    const auto u = list(a), v = list(b);
    for (size_t i = 0; i < u.size(); ++i) if (u[i].first != v[i].first || !close(u[i].second, v[i].second)) return false;
    return !std::memcmp(&a.bits[size_t(l) * SPARSE_BITSET_U32], &b.bits[size_t(l) * SPARSE_BITSET_U32], SPARSE_BITSET_U32 * 4) &&
           !std::memcmp(&a.st[l], &b.st[l], sizeof(DraftRowStats));
}

void finalizer(const char* name, Fin fin, float min_p, bool prefilter, cudaStream_t s) {
    const std::set<int> bad = {0, 2, 5};
    const Drafts a = drafts(fin, min_p, prefilter, {}, s), b = drafts(fin, min_p, prefilter, bad, s);
    bool token = true, fixed = true, stats = true, same = true, sane = true;
    for (int l = 0; l < (fin == Fin::PCA ? 4 : LANES); ++l) {
        const int32_t t = b.win[size_t(l) * WIN + 1];
        const uint32_t* bb = &b.bits[size_t(l) * SPARSE_BITSET_U32];
        if (bad.count(l)) {
            token &= t == 0;
            if (greedy_lane(l)) continue;
            fixed &= b.cnt[l] == 0 && b.q[l] == 1.0 && std::all_of(bb, bb + SPARSE_BITSET_U32, [](uint32_t w) { return w == 0; });
            if (fin == Fin::PCA) stats &= b.st[l].p_max == 0 && b.st[l].entropy == 0 && b.st[l].support_cnt == 0;
            continue;
        }
        same &= same_lane(a, b, l, fin != Fin::DENSE);
        sane &= t >= 0 && t < V && (greedy_lane(l) || (a.cnt[l] > 0 && a.q[l] > 0.0 && a.q[l] <= 1.0));
    }
    std::printf("draft finalizer %s, min_p %g\n", name, min_p);
    check(token, "a NaN row drafts token 0");
    check(fixed, "it is a fixed proposal: probability 1, no candidates");
    if (fin == Fin::PCA) check(stats, "its statistics are 0");
    check(same, "the lanes beside it are as without the NaN");
    check(sane, "and drafted something");
}

// ---------------------------------------------------------------------------------------------------------------------
// row guard
// ---------------------------------------------------------------------------------------------------------------------
void rows(cudaStream_t s) {
    constexpr int D = 5632, R = 40;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h(size_t(R) * D);
    std::vector<int32_t> want(R, ROW_OK);
    auto at = [&](int r, int i) -> uint16_t& { return h[size_t(r) * D + i]; };
    for (int r = 0; r < R; ++r) for (int i = 0; i < D; ++i) { const __nv_bfloat16 v = __float2bfloat16(nd(rng)); std::memcpy(&at(r, i), &v, 2); }
    auto zero = [&](int r, uint16_t v) { for (int i = 0; i < D; ++i) at(r, i) = i % 3 ? 0 : v; };
    // One value in a row is enough, at both halves of a word, at the ends and in the middle, with both signs and every kind of NaN
    const uint16_t kinds[] = {0x7fc0, 0xffc0, 0x7f81, 0x7f80, 0xff80, 0x7fff};
    const int places[] = {0, 1, D - 1, D - 2, 2816, 777};
    for (int k = 0; k < 6; ++k) { at(2 + k, places[k]) = kinds[k]; want[2 + k] = ROW_NOT_FINITE; }
    for (int i = 0; i < D; ++i) at(10, i) = 0x7fc0;
    want[10] = ROW_NOT_FINITE;
    zero(12, 0);      want[12] = ROW_ALL_ZERO;
    zero(13, 0x8000); want[13] = ROW_ALL_ZERO;     // -0
    // Healthy rows that look odd: a single small number, the largest numbers, both
    zero(20, 0); at(20, D - 1) = 0x0080;
    zero(21, 0); at(21, 0) = 0x8001;
    for (int i = 0; i < D; ++i) at(22, i) = i % 2 ? 0x7f7f : 0xff7f;
    int32_t* bad = nullptr;
    NC_CUDA_CHECK(cudaHostAlloc(&bad, (R + 2) * 4, cudaHostAllocDefault));
    std::fill_n(bad, R + 2, 0);
    bad[R] = bad[R + 1] = -9;
    uint16_t* d = up(h);
    af_launch_row_guard(reinterpret_cast<const __nv_bfloat16*>(d), D, R, bad, s);
    NC_CUDA_CHECK(cudaStreamSynchronize(s));
    std::printf("row guard\n");
    bool ok = true;
    for (int r = 0; r < R; ++r) if (bad[r] != want[r]) { ok = false; std::printf("  row %d: %d, expected %d\n", r, bad[r], want[r]); }
    check(ok, "every row with NaN, Inf or only zeros, and no other row");
    check(bad[R] == -9 && bad[R + 1] == -9, "nothing is written behind the last row");
    cudaFree(d);
    cudaFreeHost(bad);
}
}  // namespace

int main() {
    cudaStream_t s;
    NC_CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    router(true, false, s);
    router(false, false, s);
    router(true, true, s);
    finalizer("dist_pca, prefiltered", Fin::PCA, 0.002f, true, s);
    finalizer("dist_pca", Fin::PCA, 0.002f, false, s);
    finalizer("dist_pca", Fin::PCA, 0.0f, false, s);
    finalizer("dist", Fin::SHARDED, 0.002f, true, s);
    finalizer("dist", Fin::SHARDED, 0.0f, true, s);
    finalizer("dense", Fin::DENSE, 0.002f, true, s);
    finalizer("dense", Fin::DENSE, 0.0f, true, s);
    rows(s);
    std::printf("nan_guard: %s\n", g_fail ? "FAILED" : "all passed");
    return g_fail != 0;
}
