// AF_DSA_WIDE8 / AF_DSA_SHARED8 against the scalar 8 head scorer: scores, top-2048 sets, shared prefixes, split key ranges.
// Runs on the CPU emulator (tools/gpuemu/run.sh -t tests/af/dsa_wide8.cu) and on a GPU.
#include "af_dsa_wide8.cuh"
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

static int fails = 0, checks = 0;
static void check(bool ok, const char* what, double v = 0.0) {
    ++checks;
    if (!ok) ++fails;
    if (!ok || std::strncmp(what, "  ", 2) != 0) std::printf("[%s] %s (%.3g)\n", ok ? "PASS" : "FAIL", what, v);
}

constexpr int H = 8, D = 128, TOPK = 2048, LAYERS = 2, PAGES = 200, STRIDE = 9216 + 16, MAXR = 32, CTX_PAGES = 48;
constexpr float UNSET = -777.0f;

static std::mt19937 rng(4711);
static uint8_t rnd_fp8() { return static_cast<uint8_t>(((rng() & 1u) << 7) | ((3 + rng() % 6) << 3) | (rng() & 7u)); }

template <class T> static T* dev(size_t n) { T* p = nullptr; CU(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> static void up(T* d, const std::vector<T>& h) { CU(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

struct Bench {
    cudaStream_t s = nullptr;
    uint8_t *idx, *q; float *w, *sc; int32_t* tk; SmqaLaneBatch* batch; uint32_t* tables;
    std::vector<uint32_t> h_tab = std::vector<uint32_t>(MAXR * CTX_PAGES);

    Bench() {
        CU(cudaStreamCreate(&s));
        idx = dev<uint8_t>(static_cast<size_t>(LAYERS) * PAGES * INDEXER_PAGE_BYTES);
        q   = dev<uint8_t>(MAXR * H * D); w = dev<float>(MAXR * H);
        sc  = dev<float>(static_cast<size_t>(MAXR) * STRIDE); tk = dev<int32_t>(MAXR * TOPK);
        batch = dev<SmqaLaneBatch>(1); tables = dev<uint32_t>(MAXR * CTX_PAGES);
        std::vector<uint8_t> h(static_cast<size_t>(LAYERS) * PAGES * INDEXER_PAGE_BYTES);
        for (auto& b : h) b = rnd_fp8();
        for (int p = 0; p < LAYERS * PAGES; ++p) {
            float* k = reinterpret_cast<float*>(h.data() + static_cast<size_t>(p) * INDEXER_PAGE_BYTES + INDEXER_PAGE_K_BYTES);
            for (int i = 0; i < 256; ++i) k[i] = std::uniform_real_distribution<float>(0.2f, 2.0f)(rng);
        }
        up(idx, h);
        std::vector<uint8_t> hq(MAXR * H * D); for (auto& b : hq) b = rnd_fp8();
        std::vector<float> hw(MAXR * H); for (auto& x : hw) x = std::uniform_real_distribution<float>(-0.5f, 1.5f)(rng);
        up(q, hq); up(w, hw);
    }
    void put(const SmqaLaneBatch& b) { up(tables, h_tab); CU(cudaMemcpy(batch, &b, sizeof b, cudaMemcpyHostToDevice)); }
    // The selected tokens of every row in ascending order. The kernels write them in the order of their atomics.
    std::vector<int32_t> selected() {
        auto t = down(tk, MAXR * TOPK);
        for (int r = 0; r < MAXR; ++r) std::sort(t.begin() + r * TOPK, t.begin() + (r + 1) * TOPK);
        return t;
    }
    std::vector<float> scores(const SmqaLaneBatch& b) { return down(sc, static_cast<size_t>(b.total_rows) * STRIDE); }
    void clear() { std::vector<float> h(static_cast<size_t>(MAXR) * STRIDE, UNSET); up(sc, h); std::vector<int32_t> t(MAXR * TOPK, -9); up(tk, t); }

    // The production launcher: scorer plus top-k
    void run(const SmqaLaneBatch& b, int captured_lanes, bool wide, bool shared, int max_rows = AF_DSA_WIDE8_MAX_ROWS) {
        af_set(AfKnob::AF_DSA_WIDE8, wide); af_set(AfKnob::AF_DSA_SHARED8, shared);
        clear(); put(b);
        launch_dsa_indexer_score_topk_lanes_dev(q, w, batch, captured_lanes, max_rows, 1, true, sc, tk, TOPK, s, b.total_rows, nullptr, H);
        CU(cudaStreamSynchronize(s));
    }
};

static SmqaLaneBatch make_batch(Bench& B, const std::vector<int>& start, const std::vector<int>& rows) {
    SmqaLaneBatch b{};
    b.num_lanes = static_cast<int>(start.size());
    b.score_stride = STRIDE;
    b.kv_layer_stride_rows = PAGES * 256;
    std::vector<uint32_t> perm(PAGES); for (int i = 0; i < PAGES; ++i) perm[i] = i;
    for (int l = 0; l < b.num_lanes; ++l) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int p = 0; p < CTX_PAGES; ++p) B.h_tab[l * CTX_PAGES + p] = perm[p];
        b.row0[l] = b.total_rows; b.rows[l] = rows[l]; b.start_pos[l] = start[l];
        b.total_rows += rows[l]; b.max_rows = std::max(b.max_rows, rows[l]);
        b.idx_cache[l] = B.idx; b.page_table[l] = B.tables + l * CTX_PAGES;
    }
    return b;
}

// Scores agree to 1e-5 (relative to the row's largest score, sums of 128 signed products cancel), nothing else is written,
// and the selected sets differ only among keys at the threshold.
static void compare(const SmqaLaneBatch& b, const std::vector<float>& ref, const std::vector<float>& got,
                    const std::vector<int32_t>& tr, const std::vector<int32_t>& tg, double& err, long& stray, long& swaps, long& bad) {
    for (int l = 0; l < b.num_lanes; ++l) for (int t = 0; t < b.rows[l]; ++t) {
        const int g = b.row0[l] + t, n = b.start_pos[l] + t + 1;
        const float *a = &ref[static_cast<size_t>(g) * STRIDE], *c = &got[static_cast<size_t>(g) * STRIDE];
        std::vector<int32_t> x(tr.begin() + g * TOPK, tr.begin() + (g + 1) * TOPK), y(tg.begin() + g * TOPK, tg.begin() + (g + 1) * TOPK);
        if (n <= TOPK) {
            for (int j = 0; j < STRIDE; ++j) stray += c[j] != UNSET;
            bad += x != y;
            continue;
        }
        float mx = 0; for (int j = 0; j < n; ++j) mx = std::max(mx, std::fabs(a[j]));
        for (int j = 0; j < n; ++j) err = std::max(err, static_cast<double>(std::fabs(a[j] - c[j]) / mx));
        for (int j = n; j < STRIDE; ++j) stray += c[j] != UNSET;
        std::vector<float> srt(a, a + n); std::nth_element(srt.begin(), srt.begin() + TOPK - 1, srt.end(), std::greater<float>());
        const float thr = srt[TOPK - 1];
        std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end());
        std::vector<int32_t> d; std::set_symmetric_difference(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(d));
        for (int j : d) { ++swaps; if (j < 0 || j >= n || std::fabs(a[j] - thr) > 1e-5f * mx) ++bad; }
        for (size_t i = 1; i < y.size(); ++i) bad += y[i] == y[i - 1];
    }
}

static void test_against_scalar(Bench& B) {
    const std::vector<std::pair<std::vector<int>, std::vector<int>>> cases = {
        {{2047}, {1}}, {{2046}, {4}}, {{2048}, {6}}, {{2049}, {5}}, {{9000}, {3}}, {{9200}, {2}},
        {{2303, 2304}, {1, 2}}, {{2302, 9001}, {5, 4}},
        {{100, 2045, 2047, 2049}, {4, 4, 3, 2}}, {{9000, 100, 3000, 2048}, {1, 5, 1, 3}},
        {{100, 2045, 2047, 2049, 9000, 2560, 2559, 4097}, {4, 4, 4, 4, 4, 4, 4, 4}},
        {{2815, 2816, 2817, 511, 512, 5000, 2300, 8191}, {1, 1, 1, 1, 1, 1, 1, 1}},
        // 7 rows, an odd last row: alone, with the first rows at or below 2048 keys, across a page, next to shorter lanes, several times
        {{9000}, {7}}, {{2043}, {7}}, {{2557}, {7}}, {{8000, 2500}, {7, 2}}, {{2044, 9001}, {7, 7}}, {{100, 2300, 5119, 2047}, {7, 7, 7, 1}},
    };
    double err = 0; long stray = 0, swaps = 0, bad = 0;
    for (const auto& c : cases) {
        const SmqaLaneBatch b = make_batch(B, c.first, c.second);
        B.run(b, b.num_lanes, false, false);
        const auto r = B.scores(b); const auto tr = B.selected();
        B.run(b, b.num_lanes, true, false);
        const auto g = B.scores(b); const auto tg = B.selected();
        compare(b, r, g, tr, tg, err, stray, swaps, bad);
        // Same batch in a graph that was captured for 8 lanes (AF_GRAPH_CANON)
        if (b.total_rows <= 32) {
            B.run(b, 8, true, false);
            const auto g8 = B.scores(b); const auto t8 = B.selected();
            double e8 = 0; long bad8 = 0;                    // equal keys at the threshold may be taken in another order
            compare(b, g, g8, tg, t8, e8, stray, swaps, bad8);
            check(g8 == g && bad8 == 0, "  captured for 8 lanes", static_cast<double>(bad8));
        }
    }
    check(err < 1e-5, "wide scorer: score error against the scalar kernel", err);
    check(stray == 0, "wide scorer: writes only the keys of scored rows", static_cast<double>(stray));
    check(bad == 0, "wide scorer: top-2048 sets equal up to ties at the threshold", static_cast<double>(swaps));
}

// Which kernel ran shows in the last bits, because the two add in another order
static void test_row_limit(Bench& B) {
    for (const auto& c : std::vector<std::pair<std::vector<int>, std::vector<int>>>{{{8999}, {7}}, {{4000, 3001}, {4, 7}}, {{8999}, {8}}}) {
        const SmqaLaneBatch b = make_batch(B, c.first, c.second);
        B.run(b, b.num_lanes, false, false, b.max_rows); const auto r = B.scores(b); const auto tr = B.selected();
        B.run(b, b.num_lanes, true, false, b.max_rows);  const auto g = B.scores(b);
        double err = 0; long stray = 0, swaps = 0, bad = 0;
        compare(b, r, g, tr, B.selected(), err, stray, swaps, bad);
        const bool wide = g != r;
        if (b.max_rows <= 7) check(wide && err < 1e-5 && stray == 0 && bad == 0, "row limit: the wide scorer takes a lane of 7 rows", err);
        else                 check(!wide && bad == 0, "row limit: the scalar kernel takes a lane of 8 rows");
    }
}

static void test_shared(Bench& B) {
    int differ = 0, groups = 0;
    for (int it = 0; it < 12; ++it) {
        const int L = 2 + static_cast<int>(rng() % 7);
        std::vector<int> st, rw;
        for (int l = 0; l < L; ++l) { st.push_back(1900 + static_cast<int>(rng() % 7000)); rw.push_back(1 + static_cast<int>(rng() % 4)); }
        SmqaLaneBatch b = make_batch(B, st, rw);
        for (int l = 1; l < L; ++l) if (rng() % 3) {      // share a prefix with an earlier lane
            const int o = static_cast<int>(rng() % l), n = 1 + static_cast<int>(rng() % 30);
            std::copy_n(B.h_tab.begin() + o * CTX_PAGES, n, B.h_tab.begin() + l * CTX_PAGES);
            ++groups;
        }
        B.run(b, L, true, false);
        const auto r = B.scores(b); const auto tr = B.selected();
        B.run(b, 8, true, true);
        const auto g = B.scores(b);
        double e = 0; long stray = 0, swaps = 0, bad = 0;
        compare(b, r, g, tr, B.selected(), e, stray, swaps, bad);
        differ += (g != r) + (bad != 0);
    }
    check(differ == 0 && groups > 10, "shared prefixes: bit identical to separate passes", differ);

    // One physical prefix, four lanes. Poison the page that only the longest lane maps, scores of the others must not move.
    SmqaLaneBatch b = make_batch(B, {5000, 5000, 5000, 5000}, {2, 2, 2, 2});
    for (int l = 1; l < 4; ++l) std::copy_n(B.h_tab.begin(), 19, B.h_tab.begin() + l * CTX_PAGES);
    B.run(b, 4, true, false); const auto r = B.scores(b);
    B.run(b, 4, true, true);
    check(B.scores(b) == r, "shared prefixes: 8 rows in one group");
    // 7 rows are padded to 8, but only an eighth row of another lane fits. Two lanes of 7 rows each read the prefix on their own
    for (const std::vector<int>& rw : {std::vector<int>{7, 1}, {1, 7}, {7, 7}, {7, 7, 1, 1}}) {
        SmqaLaneBatch o = make_batch(B, std::vector<int>(rw.size(), 4990), rw);
        for (size_t l = 1; l < rw.size(); ++l) std::copy_n(B.h_tab.begin(), 19, B.h_tab.begin() + l * CTX_PAGES);
        B.run(o, o.num_lanes, true, false); const auto r7 = B.scores(o);
        B.run(o, o.num_lanes, true, true);
        check(B.scores(o) == r7, "shared prefixes: lanes of 7 rows", static_cast<double>(o.total_rows));
    }
    // Flat caches have no page table
    SmqaLaneBatch f = make_batch(B, {5000, 3000}, {2, 1});
    f.page_table[0] = f.page_table[1] = nullptr;
    B.run(f, 2, true, false); const auto r2 = B.scores(f);
    B.run(f, 2, true, true);
    check(B.scores(f) == r2, "shared prefixes: flat cache falls back");
}

// Both halves of an interleaved cache, scored through local page tables that sit behind the global ones.
static void test_split(Bench& B) {
    int wrong = 0; long n = 0;
    const std::vector<std::pair<std::vector<int>, std::vector<int>>> cases = {
        {{2047, 2048, 2303, 2304}, {2, 4, 3, 1}}, {{2559, 2560, 2561, 9000}, {2, 4, 3, 1}}, {{2815, 3071, 3072, 100}, {2, 4, 3, 1}},
        {{2043, 2557, 8999, 3066}, {7, 7, 7, 1}}};
    for (const auto& [st, rw] : cases) {
        SmqaLaneBatch b = make_batch(B, st, rw);
        B.run(b, 4, true, false);
        const auto full = B.scores(b);
        for (int l = 0; l < 4; ++l) std::copy_n(B.h_tab.begin() + l * CTX_PAGES, CTX_PAGES, B.h_tab.begin() + (l + 16) * CTX_PAGES);
        for (int rank = 0; rank < 2; ++rank) for (int shared = 0; shared < 2; ++shared) {
            for (int l = 0; l < 4; ++l) for (int p = 0; p < CTX_PAGES / 2; ++p) {
                B.h_tab[(l + 8) * CTX_PAGES + p] = B.h_tab[(l + 16) * CTX_PAGES + 2 * p + rank];
                B.h_tab[l * CTX_PAGES + p] = 0;           // the scorer must not read the global table
            }
            B.clear(); B.put(b);
            launch_af_dsa_wide8(B.q, B.w, B.batch, 4, 1, B.sc, TOPK, 48, shared != 0, B.s, AfDsaKeys{rank, 8 * CTX_PAGES});
            CU(cudaStreamSynchronize(B.s));
            const auto got = B.scores(b);
            for (int l = 0; l < 4; ++l) for (int t = 0; t < rw[l]; ++t) {
                const size_t g = static_cast<size_t>(b.row0[l] + t) * STRIDE; const int v = st[l] + t + 1;
                std::vector<float> want(STRIDE, UNSET);
                for (int p = 0; p < v && v > TOPK; ++p) if (((p >> 8) & 1) == rank) { want[((p >> 9) << 8) | (p & 255)] = full[g + p]; ++n; }
                wrong += std::memcmp(want.data(), &got[g], STRIDE * sizeof(float)) != 0;
            }
        }
    }
    check(wrong == 0 && n > 100000, "split cache: local scores equal the full scores of the owned keys", wrong);
}

int main() {
    warmup_sparse_mqa_kernels();
    Bench B;
    test_against_scalar(B);
    test_row_limit(B);
    test_shared(B);
    test_split(B);
    std::printf("dsa_wide8: %d checks, %d failed\n", checks, fails);
    return fails ? 1 : 0;
}
