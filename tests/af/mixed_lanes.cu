// AF_MULTI_MIXED bit 1: one attention block of the long context graph with lanes on both sides of 2,048 tokens.
// Every row must match a host computed attention, the short context kernels, and the same lane among long neighbours.
#include "af_knobs.h"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace nc;

#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

constexpr int H = 8, HD = 256, QKV = H * HD + 2 * HD, OUT = H * HD, TOPK = 2048, PAGES = 220, CTX = 40, LANES = 8, ROWS = 32;
constexpr int STRIDE = 9216 + 16, KD = 128;

static int fails = 0;
static void check(bool ok, const char* what, double v) { fails += !ok; std::printf("[%s] %s (%.3g)\n", ok ? "PASS" : "FAIL", what, v); }

static std::mt19937 rng(99);
static uint8_t rnd_fp8() { return static_cast<uint8_t>(((rng() & 1u) << 7) | ((3 + rng() % 6) << 3) | (rng() & 7u)); }
static float fp8(uint8_t b) { __nv_fp8_e4m3 f; f.__x = b; return static_cast<float>(f); }
template <class T> static T* dev(size_t n) { T* p = nullptr; CU(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> static void up(T* d, const std::vector<T>& h) { CU(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

struct Step { std::vector<__nv_bfloat16> out; std::vector<int32_t> topk; std::vector<uint8_t> kv, idx; };

struct Bench {
    cudaStream_t s = nullptr;
    uint8_t *kv = dev<uint8_t>(PAGES * KV_PAGE_BYTES), *idx = dev<uint8_t>(PAGES * INDEXER_PAGE_BYTES), *q8 = dev<uint8_t>(ROWS * H * KD);
    float *w = dev<float>(ROWS * H), *sc = dev<float>(static_cast<size_t>(ROWS) * STRIDE);
    int32_t* tk = dev<int32_t>(ROWS * TOPK);
    uint32_t* tab = dev<uint32_t>(LANES * CTX);
    SmqaLaneBatch* batch = dev<SmqaLaneBatch>(1);
    __nv_bfloat16 *qkv = dev<__nv_bfloat16>(ROWS * QKV), *iq = dev<__nv_bfloat16>(ROWS * H * KD), *ik = dev<__nv_bfloat16>(ROWS * KD),
                  *iw = dev<__nv_bfloat16>(ROWS * (KD + H)), *out = dev<__nv_bfloat16>(ROWS * OUT);
    std::vector<uint8_t> h_kv = std::vector<uint8_t>(PAGES * KV_PAGE_BYTES), h_idx = std::vector<uint8_t>(PAGES * INDEXER_PAGE_BYTES);
    std::vector<uint32_t> h_tab = std::vector<uint32_t>(LANES * CTX);
    std::vector<__nv_bfloat16> h_qkv;

    Bench() {
        CU(cudaStreamCreate(&s));
        std::uniform_real_distribution<float> scale(0.02f, 0.06f);
        for (auto& b : h_kv) b = rnd_fp8();
        for (size_t r = 0; r < static_cast<size_t>(PAGES) * 256; ++r) {
            float* f = reinterpret_cast<float*>(&h_kv[r * SPARSE_MQA_FP8_ROW_BYTES + 512]);
            for (int i = 0; i < 4; ++i) f[i] = scale(rng);
        }
        for (auto& b : h_idx) b = rnd_fp8();
        for (int p = 0; p < PAGES; ++p) {
            float* f = reinterpret_cast<float*>(&h_idx[p * INDEXER_PAGE_BYTES + INDEXER_PAGE_K_BYTES]);
            for (int i = 0; i < 256; ++i) f[i] = std::uniform_real_distribution<float>(0.2f, 2.0f)(rng);
        }
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto fill = [&](__nv_bfloat16* d, size_t n) { std::vector<__nv_bfloat16> h(n); for (auto& x : h) x = __float2bfloat16(nd(rng)); up(d, h); return h; };
        h_qkv = fill(qkv, ROWS * QKV);
        // Heads 4 to 7 attend to few tokens, heads 0 to 3 to all of them about equally, so a single lost token shows. The new keys
        // and values get the size of the cached ones: the long context kernel holds q in FP16, which limits very large scores.
        for (int r = 0; r < ROWS; ++r) for (int i = 4 * HD; i < QKV; ++i) {
            __nv_bfloat16& x = h_qkv[static_cast<size_t>(r) * QKV + i];
            x = __float2bfloat16((i < H * HD ? 40.0f : 0.05f) * __bfloat162float(x));
        }
        up(qkv, h_qkv);
        fill(iq, ROWS * H * KD); fill(ik, ROWS * KD); fill(iw, ROWS * (KD + H));
        // Lane l has the pages 27 l .. 27 l + 26 in random order for its first tokens, and shares the tail of the pool.
        for (int l = 0; l < LANES; ++l) {
            std::vector<uint32_t> p(27);
            for (int i = 0; i < 27; ++i) p[i] = static_cast<uint32_t>(27 * l + i);
            std::shuffle(p.begin(), p.end(), rng);
            for (int i = 0; i < CTX; ++i) h_tab[l * CTX + i] = p[i % 27];
        }
    }

    SmqaLaneBatch make(const std::vector<int>& start, const std::vector<int>& rows) {
        SmqaLaneBatch b{};
        b.num_lanes = static_cast<int>(start.size());
        b.score_stride = STRIDE;
        b.kv_layer_stride_rows = PAGES * 256;
        for (int l = 0; l < b.num_lanes; ++l) {
            b.row0[l] = b.total_rows; b.rows[l] = rows[l]; b.start_pos[l] = start[l];
            b.total_rows += rows[l]; b.max_rows = std::max(b.max_rows, rows[l]);
            b.kv_cache[l] = kv; b.idx_cache[l] = idx; b.page_table[l] = tab + l * CTX;
        }
        return b;
    }

    // The attention block of emit_trunk_dev_kernels_flash_tp between its linear layers
    Step run(const SmqaLaneBatch& b, bool long_ctx, bool wide) {
        af_set(AfKnob::AF_DSA_WIDE8, wide);
        up(kv, h_kv); up(idx, h_idx); up(tab, h_tab);
        up(tk, std::vector<int32_t>(ROWS * TOPK, -9));
        CU(cudaMemcpy(batch, &b, sizeof b, cudaMemcpyHostToDevice));
        if (long_ctx) {
            launch_dsa_indexer_prep_and_cache_lanes_dev(iq, ik, iw + KD, KD + H, q8, w, batch, b.num_lanes, 4, 0, s, H);
            launch_dsa_indexer_score_topk_lanes_dev(q8, w, batch, b.num_lanes, 4, 0, true, sc, tk, TOPK, s, b.total_rows, nullptr, H);
        } else {
            launch_dsa_indexer_cache_k_only_lanes_dev(ik, batch, b.num_lanes, 4, 0, s);
        }
        launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(qkv, QKV, H * HD, batch, b.num_lanes, 4, 0, s);
        launch_sparse_mqa_fp8_attn_lanes_dev(qkv, batch, b.num_lanes, 4, 0, tk, out, TOPK, s, long_ctx, b.total_rows, H);
        CU(cudaStreamSynchronize(s));
        return {down(out, ROWS * OUT), down(tk, ROWS * TOPK), down(kv, h_kv.size()), down(idx, h_idx.size())};
    }

    // Host attention of one row over its first n tokens, or over the selected ones past 2,048. Largest error over the row / largest value.
    double row_error(const SmqaLaneBatch& b, const Step& r, int l, int t, long& bad_sel) {
        const int g = b.row0[l] + t, n = b.start_pos[l] + t + 1;
        std::vector<int> sel;
        if (n <= TOPK) for (int i = 0; i < n; ++i) sel.push_back(i);
        else {
            sel.assign(r.topk.begin() + g * TOPK, r.topk.begin() + (g + 1) * TOPK);
            std::sort(sel.begin(), sel.end());
            for (size_t i = 0; i < sel.size(); ++i) bad_sel += sel[i] < 0 || sel[i] >= n || (i && sel[i] == sel[i - 1]);
            if (bad_sel) return 1e9;
        }
        double err = 0.0;
        for (int h = 0; h < H; ++h) {
            float q[HD];
            for (int i = 0; i < HD; ++i) q[i] = __bfloat162float(h_qkv[static_cast<size_t>(g) * QKV + h * HD + i]) / 16.0f;
            std::vector<double> o(HD, 0.0), sco(sel.size());
            double mx = -1e30, z = 0.0, big = 0.0;
            for (size_t i = 0; i < sel.size(); ++i) {
                const uint8_t* row = &r.kv[(static_cast<size_t>(h_tab[l * CTX + sel[i] / 256]) * 256 + sel[i] % 256) * SPARSE_MQA_FP8_ROW_BYTES];
                const float* f = reinterpret_cast<const float*>(row + 512);
                double a = 0.0;
                for (int j = 0; j < HD; ++j) a += static_cast<double>(q[j]) * fp8(row[j]) * f[j < 128 ? 0 : 1];
                sco[i] = a; mx = std::max(mx, a);
            }
            for (size_t i = 0; i < sel.size(); ++i) {
                const double p = std::exp(sco[i] - mx);
                if (p < 1e-12) continue;
                z += p;
                const uint8_t* row = &r.kv[(static_cast<size_t>(h_tab[l * CTX + sel[i] / 256]) * 256 + sel[i] % 256) * SPARSE_MQA_FP8_ROW_BYTES];
                const float* f = reinterpret_cast<const float*>(row + 512);
                for (int j = 0; j < HD; ++j) o[j] += p * fp8(row[256 + j]) * f[j < 128 ? 2 : 3];
            }
            for (int j = 0; j < HD; ++j) big = std::max(big, std::fabs(o[j] / z));
            for (int j = 0; j < HD; ++j) err = std::max(err, std::fabs(o[j] / z - __bfloat162float(r.out[static_cast<size_t>(g) * OUT + h * HD + j])) / big);
        }
        return err;
    }
};

int main() {
    Bench B;
    const std::vector<std::vector<int>> starts = {{100, 2045, 2047, 2049, 6900}, {2044, 6900}, {2046, 2048, 0, 5000, 2043, 1000, 6899, 2047}};
    const std::vector<std::vector<int>> rows   = {{4, 4, 3, 2, 4},              {4, 4},       {4, 1, 2, 4, 4, 3, 2, 2}};
    for (int wide = 0; wide < 2; ++wide) {
        double err = 0.0, err_short = 0.0;
        long neighbours = 0, n_rows = 0, caches = 0, bad_sel = 0, n_short = 0;
        for (size_t c = 0; c < starts.size(); ++c) {
            const SmqaLaneBatch b = B.make(starts[c], rows[c]);
            const Step mixed = B.run(b, true, wide);
            for (int l = 0; l < b.num_lanes; ++l) for (int t = 0; t < b.rows[l]; ++t) err = std::max(err, B.row_error(b, mixed, l, t, bad_sel));

            // Every lane again, with all other lanes far in the long range: the same bits
            for (int l = 0; l < b.num_lanes; ++l) {
                std::vector<int> st(b.num_lanes, 5500);
                st[l] = starts[c][l];
                const Step far = B.run(B.make(st, rows[c]), true, wide);
                for (int t = 0; t < b.rows[l]; ++t) {
                    if (st[l] + t >= TOPK) continue;    // the order of the selected tokens, and with it the rounding, is not fixed
                    const size_t o = static_cast<size_t>(b.row0[l] + t) * OUT;
                    ++n_rows;
                    neighbours += std::memcmp(&far.out[o], &mixed.out[o], OUT * 2) != 0;
                }
            }
            // Lanes that stay inside 2,048 tokens against the short context kernels
            std::vector<int> st = starts[c];
            std::vector<bool> is_short(b.num_lanes);
            for (int l = 0; l < b.num_lanes; ++l) { is_short[l] = st[l] + rows[c][l] <= TOPK; if (!is_short[l]) st[l] = 10; }
            const SmqaLaneBatch bs = B.make(st, rows[c]);
            const Step sh = B.run(bs, false, wide);
            for (int l = 0; l < b.num_lanes; ++l) {
                if (!is_short[l]) continue;
                ++n_short;
                for (int t = 0; t < b.rows[l]; ++t) {
                    const size_t o = static_cast<size_t>(b.row0[l] + t) * OUT;
                    float big = 0.0f, d = 0.0f;
                    for (int j = 0; j < OUT; ++j) {
                        big = std::max(big, std::fabs(__bfloat162float(sh.out[o + j])));
                        d   = std::max(d, std::fabs(__bfloat162float(sh.out[o + j]) - __bfloat162float(mixed.out[o + j])));
                    }
                    err_short = std::max(err_short, static_cast<double>(d / big));
                }
                // Both paths write the same cache rows
                for (int p = 0; p < 27; ++p) {
                    const size_t pg = 27 * static_cast<size_t>(l) + p;
                    caches += std::memcmp(&sh.kv[pg * KV_PAGE_BYTES], &mixed.kv[pg * KV_PAGE_BYTES], KV_PAGE_BYTES) != 0;
                    caches += std::memcmp(&sh.idx[pg * INDEXER_PAGE_BYTES], &mixed.idx[pg * INDEXER_PAGE_BYTES], INDEXER_PAGE_BYTES) != 0;
                }
            }
        }
        std::printf("AF_DSA_WIDE8=%d\n", wide);     // half a unit of BF16 is 0.0039
        check(bad_sel == 0, "selected tokens are distinct and inside the context", static_cast<double>(bad_sel));
        check(err < 6e-3, "every row against the host attention, relative error", err);
        check(n_short >= 5 && err_short < 8.5e-3, "short lanes against the short context kernels, relative error", err_short);
        check(caches == 0, "short and long path write the same cache pages", static_cast<double>(caches));
        check(n_rows > 20 && neighbours == 0, "a row inside 2,048 tokens does not depend on its neighbours, bit for bit", static_cast<double>(neighbours));
    }
    std::printf("%s\n", fails ? "FAILED" : "all mixed lane tests passed");
    return fails ? 1 : 0;
}
