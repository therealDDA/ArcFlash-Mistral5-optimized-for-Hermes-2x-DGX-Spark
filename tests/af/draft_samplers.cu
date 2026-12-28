// The draft samplers dense_draft_finalize_kernel and dist_draft_finalize_kernel against a host reference: candidate set, probabilities,
// bitset, sampled token (Philox exponential race) and its probability. pca_finalize_sparse_draft_kernel is covered by round5_kernels,
// dist_pca_draft_finalize_kernel by tests/af/multi_graph.cu.
// AF_DRAFT_SYNC_FIX is a matter of timing between warps: EMU_RACE=2 tools/gpuemu/run.sh -t tests/af/draft_samplers.cu must be clean,
// and with AF_DRAFT_SYNC_FIX=0 it must stop in both kernels.
#include "af_knobs.h"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <vector>

using namespace nc;

#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

constexpr int B = 6, V = 4096, T = PARALLEL_VERIFY_TILES, WIN = 8;
static int fails = 0;
static void check(bool ok, const char* what, double v) { fails += !ok; std::printf("[%s] %s (%.3g)\n", ok ? "PASS" : "FAIL", what, v); }
template <class X> static X* dev(size_t n) { X* p = nullptr; CU(cudaMalloc(&p, n * sizeof(X))); CU(cudaMemset(p, 0, n * sizeof(X))); return p; }
template <class X> static void up(X* d, const std::vector<X>& h) { CU(cudaMemcpy(d, h.data(), h.size() * sizeof(X), cudaMemcpyHostToDevice)); }
template <class X> static std::vector<X> down(const X* d, size_t n) { std::vector<X> h(n); CU(cudaMemcpy(h.data(), d, n * sizeof(X), cudaMemcpyDeviceToHost)); return h; }

// philox_u64() of lm_head_mtp.cu
static double philox(uint64_t key, uint64_t step, uint32_t lane, uint32_t row, uint32_t purpose, uint32_t id) {
    uint32_t k0 = static_cast<uint32_t>(key), k1 = static_cast<uint32_t>(key >> 32), c0 = static_cast<uint32_t>(step), c1 = static_cast<uint32_t>(step >> 32);
    uint32_t c2 = ((lane & 0xFFFFu) << 16) | ((row & 0xFFu) << 8) | (purpose & 0xFFu), c3 = id;
    for (int r = 0; r < 10; ++r) {
        const uint64_t a = 0xD2511F53ull * c0, b = 0xCD9E8D57ull * c2;
        c0 = static_cast<uint32_t>(b >> 32) ^ c1 ^ k0; c1 = static_cast<uint32_t>(b);
        c2 = static_cast<uint32_t>(a >> 32) ^ c3 ^ k1; c3 = static_cast<uint32_t>(a);
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    const uint64_t bits = (static_cast<uint64_t>(c0) << 20) | (c1 >> 12);
    return (static_cast<double>(bits) + 0.5) * (1.0 / 4503599627370496.0);
}

int main() {
    std::mt19937 g(12);
    std::normal_distribution<float> n(0.0f, 2.0f);
    cudaStream_t s; CU(cudaStreamCreate(&s));
    float* lg = dev<float>(B * V); DraftLaneDesc* dd = dev<DraftLaneDesc>(B); int32_t* win = dev<int32_t>(B * WIN);
    SparseDraftArena ar; ar.max_proposals = B;
    ar.ids = dev<int32_t>(B * SPARSE_DRAFT_MAX_K); ar.probs = dev<double>(B * SPARSE_DRAFT_MAX_K); ar.counts = dev<int32_t>(B);
    ar.sampled_q = dev<double>(B); ar.bitsets = dev<uint32_t>(B * SPARSE_BITSET_U32);
    ParallelVerifyScratch pv; pv.max_rows = B; pv.tile_max = dev<float>(B * T); pv.tile_argmax = dev<int32_t>(B * T);

    long bad_set = 0, bad_tok = 0, bad_bits = 0, sampled = 0; double err = 0;
    for (int it = 0; it < 6; ++it) for (int kind = 0; kind < 2; ++kind) {
        std::vector<float> h(B * V); for (auto& x : h) x = n(g);
        std::vector<DraftLaneDesc> d(B);
        for (int b = 0; b < B; ++b) {
            d[b] = {}; d[b].prop_slot = (b * 5 + 1) % B; d[b].out_win_idx = b * WIN + 1; d[b].logical_lane = b; d[b].draft_depth = it % 3;
            d[b].temperature = b == 2 ? 0.0f : 0.6f + 0.2f * b; d[b].min_p = b == 1 ? 0.0f : 0.03f; d[b].greedy = b == 2; d[b].rng_key = 77 + b; d[b].rng_step = it * 1000 + kind;
        }
        up(lg, h); up(dd, d); up(win, std::vector<int32_t>(B * WIN, -5));
        CU(cudaMemset(ar.counts, 0, B * 4)); CU(cudaMemset(ar.bitsets, 0, static_cast<size_t>(B) * SPARSE_BITSET_U32 * 4));
        if (kind == 0) {
            launch_dense_logits_to_sparse_draft(lg, B, V, dd, pv, ar, win, s);
        } else {        // what the gather of dist_draft leaves in the arena: ids and logits of all candidates
            std::vector<int32_t> ids(B * SPARSE_DRAFT_MAX_K), cnt(B), am(B * T); std::vector<double> pr(B * SPARSE_DRAFT_MAX_K); std::vector<float> mx(B * T);
            for (int b = 0; b < B; ++b) {
                const float* z = &h[b * V]; const int a = static_cast<int>(std::max_element(z, z + V) - z); mx[b * T] = z[a]; am[b * T] = a;
                if (d[b].greedy) continue;
                const double cut = d[b].min_p > 0 ? static_cast<double>(z[a]) + static_cast<double>(d[b].temperature) * std::log(static_cast<double>(d[b].min_p)) : -1e300;
                const int p = d[b].prop_slot;
                for (int v = V - 1; v >= 0; --v) if (z[v] >= cut) { ids[p * SPARSE_DRAFT_MAX_K + cnt[p]] = v; pr[p * SPARSE_DRAFT_MAX_K + cnt[p]++] = z[v]; }
            }
            up(ar.ids, ids); up(ar.probs, pr); up(ar.counts, cnt); up(pv.tile_max, mx); up(pv.tile_argmax, am);
            launch_dist_draft_finalize(dd, B, pv.tile_max, pv.tile_argmax, ar, win, s);
        }
        CU(cudaStreamSynchronize(s));
        const auto ids = down(ar.ids, B * SPARSE_DRAFT_MAX_K), cnt = down(ar.counts, B), w = down(win, B * WIN);
        const auto pr = down(ar.probs, B * SPARSE_DRAFT_MAX_K), sq = down(ar.sampled_q, B); const auto bits = down(ar.bitsets, static_cast<size_t>(B) * SPARSE_BITSET_U32);
        for (int b = 0; b < B; ++b) {
            const float* z = &h[b * V]; const int a = static_cast<int>(std::max_element(z, z + V) - z), p = d[b].prop_slot;
            if (d[b].greedy) { bad_tok += w[b * WIN + 1] != a; bad_set += cnt[p] != 0; continue; }
            const double cut = d[b].min_p > 0 ? static_cast<double>(z[a]) + static_cast<double>(d[b].temperature) * std::log(static_cast<double>(d[b].min_p)) : -1e300;
            std::map<int, double> q; double sum = 0;
            for (int v = 0; v < V; ++v) if (z[v] >= cut) { const double e = std::exp((static_cast<double>(z[v]) - z[a]) / static_cast<double>(d[b].temperature)); q[v] = e; sum += e; }
            int tok = -1; double best = 1e300;
            for (auto& [v, e] : q) { e /= sum; const double k = -std::log(philox(d[b].rng_key, d[b].rng_step, b, d[b].draft_depth, 1, v)) / e; if (k < best) { best = k; tok = v; } }
            bad_set += cnt[p] != static_cast<int>(q.size());
            std::vector<uint32_t> want(SPARSE_BITSET_U32, 0);
            for (int m = 0; m < std::min(cnt[p], SPARSE_DRAFT_MAX_K); ++m) {
                const int v = ids[p * SPARSE_DRAFT_MAX_K + m]; const auto f = q.find(v);
                if (f == q.end()) { ++bad_set; continue; }
                err = std::max(err, std::fabs(pr[p * SPARSE_DRAFT_MAX_K + m] / f->second - 1.0)); want[v >> 5] |= 1u << (v & 31);
            }
            bad_bits += std::memcmp(want.data(), &bits[static_cast<size_t>(p) * SPARSE_BITSET_U32], SPARSE_BITSET_U32 * 4) != 0;
            bad_tok += w[b * WIN + 1] != tok; err = std::max(err, std::fabs(sq[p] / q[tok] - 1.0)); ++sampled;
        }
    }
    check(bad_set == 0, "candidate sets", static_cast<double>(bad_set));
    check(bad_bits == 0, "bitsets", static_cast<double>(bad_bits));
    check(bad_tok == 0 && sampled == 60, "sampled and greedy tokens", static_cast<double>(bad_tok));
    check(err < 1e-9, "probabilities, relative error", err);
    std::printf("draft_samplers: %d failed\n", fails);
    return fails ? 1 : 0;
}
