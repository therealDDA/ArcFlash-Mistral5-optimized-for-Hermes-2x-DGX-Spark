// AF_SMQA_V3 with AF_SMQA_SEG and AF_SMQA_PF against sparse_mqa_fp8_attn_tc_v2_kernel, bit by bit, and AF_DSA_PIPE against the scores of all
// positions: every row must hold a set of the highest 2048 (the scorer appends in the order of its atomics). With AF_STRICT_SUMS=1 the lists
// must be equal, order included.
//   tools/gpuemu/run.sh -t tests/af/smqa_prefill.cu [-- attn|dsa]
#include "af_knobs.h"
#include "af_smqa_prefill.cuh"
#include "af_strict_sums.cuh"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace nc;

#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

static int checks = 0, fails = 0;
static void check(bool ok, const std::string& what) { ++checks; if (!ok) ++fails; std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str()); std::fflush(stdout); }
template <class T> static T* dev(size_t n) { T* p = nullptr; CU(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> static T* up(const std::vector<T>& h) { T* p = dev<T>(h.size()); CU(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

static std::mt19937 rng(20261228);
static uint8_t rnd_fp8() { return static_cast<uint8_t>(((rng() & 1u) << 7) | ((3 + rng() % 7) << 3) | (rng() & 7u)); }
static float rnd(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
static uint16_t rnd_bf16() { const float f = std::normal_distribution<float>(0.0f, 1.0f)(rng); uint32_t u; std::memcpy(&u, &f, 4); return static_cast<uint16_t>(u >> 16); }

constexpr int TOPK = 2048;
static std::vector<uint32_t> table(int pages) { std::vector<uint32_t> t(pages); for (int i = 0; i < pages; ++i) t[i] = i; std::shuffle(t.begin(), t.end(), rng); return t; }
static void set(AfKnob k, int64_t v) { if (!af_set(k, v)) { std::printf("%s=%lld out of range\n", af_info(k).name, static_cast<long long>(v)); std::exit(1); } }

// What AF_SMQA_SEG=-1 chooses: whole rows while the history fits into the L2, then four segments and never more
static void choice() {
    constexpr int K = 1024;
    struct Want { int start, T, tiles; };
    int bad = 0;
    for (const Want w : {Want{0, 16 * K, 64}, Want{0, 26 * K, 64}, Want{0, 32 * K, 64}, Want{16 * K, 16 * K, 64}, Want{0, 37878, 64}, Want{0, 37879, 16},
                         Want{26 * K, 26 * K, 16}, Want{32 * K, 32 * K, 16}, Want{64 * K, 16 * K, 16}, Want{128 * K, 16 * K, 16}, Want{128 * K, 26 * K, 16},
                         Want{256 * K, 16 * K, 16}, Want{1024 * K - 32 * K, 32 * K, 16}, Want{4096 * K - 16 * K, 16 * K, 16}}) {
        const int got = af_smqa_auto_tiles(w.start, w.T);
        if (got != w.tiles) { ++bad; std::printf("start %d, %d rows: %d tiles per segment, not %d\n", w.start, w.T, got, w.tiles); }
    }
    check(bad == 0, "AF_SMQA_SEG=-1: " + std::to_string(bad) + " histories get another cut than whole rows up to 20 MB and four segments past that");
}

static void attention(cudaStream_t s) {
    constexpr int W = 16 * 256 + 512, PAGES = 150;
    std::vector<uint8_t> kv(static_cast<size_t>(PAGES) * KV_PAGE_BYTES);
    for (auto& b : kv) b = rnd_fp8();
    for (int i = 0; i < PAGES * 256; ++i) {
        float* f = reinterpret_cast<float*>(&kv[static_cast<size_t>(i) * SPARSE_MQA_FP8_ROW_BYTES + 512]);
        for (int j = 0; j < 4; ++j) f[j] = rnd(0.002f, 0.02f);
    }
    const uint8_t* d_kv = up(kv);
    const std::vector<uint32_t> tab = table(PAGES);
    const uint32_t* d_tab = up(tab);
    // The same pages under the highest numbers that AF_SMQA_V3 can hold, counted from a base far below the pool as with AF_KV_SPLIT
    constexpr uint32_t UP = AF_SMQA_MAX_PAGES - PAGES;
    std::vector<uint32_t> high = tab;
    for (auto& p : high) p += UP;
    const uint32_t* d_high = up(high);
    const uint8_t* kv_low = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(d_kv) - static_cast<uintptr_t>(UP) * KV_PAGE_BYTES);
    struct Shape { int start, T; const char* what; };
    for (const Shape c : {Shape{2043, 263, "five rows below 2048 positions, 263 rows"}, Shape{4000, 300, "300 rows, invalid entries"},
                          Shape{38000, 257, "257 rows, history past the L2"}}) {
        std::vector<uint16_t> q(static_cast<size_t>(c.T) * W);
        for (auto& x : q) x = rnd_bf16();
        std::vector<int32_t> sel(static_cast<size_t>(c.T) * TOPK, -1);
        for (int t = 0; t < c.T; ++t) {
            const int len = c.start + t + 1;
            std::vector<int32_t> p(len);
            for (int i = 0; i < len; ++i) p[i] = i;
            if (len > TOPK) std::shuffle(p.begin(), p.end(), rng);
            for (int i = 0; i < std::min(len, TOPK); ++i) sel[static_cast<size_t>(t) * TOPK + i] = p[i];
            if (c.start == 4000) for (int i = 0; i < 40; ++i) sel[static_cast<size_t>(t) * TOPK + rng() % TOPK] = i & 1 ? -1 : len + 3;   // behind the row
        }
        const auto* d_q = reinterpret_cast<const __nv_bfloat16*>(up(q));
        const int32_t* d_sel = up(sel);
        const size_t n = static_cast<size_t>(c.T) * 16 * 256;
        auto* out = dev<__nv_bfloat16>(n);
        auto run = [&](std::vector<std::pair<AfKnob, int64_t>> on) {
            for (AfKnob k : {AfKnob::AF_SMQA_V3, AfKnob::AF_SMQA_SEG, AfKnob::AF_SMQA_PF}) set(k, 0);
            set(AfKnob::AF_SMQA_SEG_ROWS, 128);
            for (auto& o : on) set(o.first, o.second);
            CU(cudaMemsetAsync(out, 0x5A, n * 2, s));
            launch_sparse_mqa_fp8_attn(d_q, d_kv, d_sel, out, c.T, c.start, TOPK, s, d_tab, 16);
            CU(cudaStreamSynchronize(s));
            return down(reinterpret_cast<uint16_t*>(out), n);
        };
        const auto ref = run({});
        auto compare = [&](const std::vector<uint16_t>& got, const std::string& name) {
            size_t bad = 0, first = 0;
            for (size_t i = 0; i < n; ++i) if (got[i] != ref[i] && bad++ == 0) first = i;
            check(bad == 0, name + ", " + c.what + ": " + std::to_string(bad) + " of " + std::to_string(n) + " values differ" + (bad ? ", first in row " + std::to_string(first / 4096) + " at " + std::to_string(first % 4096) : ""));
        };
        size_t odd = 0;
        for (uint16_t x : ref) odd += (x & 0x7F80u) == 0x7F80u || x == 0x5A5Au;
        check(odd == 0, std::string("reference is finite and complete: ") + c.what);
        using K = AfKnob;
        const std::vector<std::pair<std::string, std::vector<std::pair<AfKnob, int64_t>>>> arms = {
            {"V3=1", {{K::AF_SMQA_V3, 1}}}, {"V3=2 PF=3", {{K::AF_SMQA_V3, 2}, {K::AF_SMQA_PF, 3}}},
            {"V3=1 SEG=16", {{K::AF_SMQA_V3, 1}, {K::AF_SMQA_SEG, 16}}}, {"V3=2 SEG=7", {{K::AF_SMQA_V3, 2}, {K::AF_SMQA_SEG, 7}}}, {"V3=2 SEG=-1", {{K::AF_SMQA_V3, 2}, {K::AF_SMQA_SEG, -1}}}};
        const bool far = c.start == 38000;
        if (!far) for (const auto& a : arms) compare(run(a.second), a.first);
        // Straight to the launcher, with a scratch buffer that tells how many segments a row had: slot 1 serves row 1 only (128 + 128 slots)
        const size_t bytes = af_smqa_seg_bytes(128), done = bytes - 256 - 256 * 4;
        uint8_t* scratch = dev<uint8_t>(bytes);
        auto direct = [&](const uint8_t* pool, const uint32_t* pages, int seg) {
            set(K::AF_SMQA_V3, 2); set(K::AF_SMQA_SEG, seg); set(K::AF_SMQA_PF, 0);
            CU(cudaMemsetAsync(out, 0x5A, n * 2, s)); CU(cudaMemsetAsync(scratch, 0x5A, bytes, s));
            check(launch_af_smqa_prefill(d_q, pool, d_sel, out, c.T, c.start, TOPK, pages, scratch, bytes, s), "the launcher takes " + std::string(c.what));
            CU(cudaStreamSynchronize(s));
            return down(reinterpret_cast<uint16_t*>(out), n);
        };
        compare(direct(d_kv, d_tab, -1), "V3=2 SEG=-1 direct");
        const uint32_t segs = down(reinterpret_cast<uint32_t*>(scratch + done), 2)[1], want = far ? 4u : 0x5A5A5A5Au;
        check(segs == want, "SEG=-1 cuts a row into " + (segs == 0x5A5A5A5Au ? std::string("no") : std::to_string(segs)) + " segments, " + c.what);
        if (c.start == 4000) compare(direct(kv_low, d_high, 16), "V3=2 SEG=16, highest page numbers");
        CU(cudaFree(scratch));
        CU(cudaFree(out));
    }
}

static void index(cudaStream_t s) {
    constexpr int H = 8, PAGES = 60, MAXR = 80;
    std::vector<uint8_t> k(static_cast<size_t>(PAGES) * INDEXER_PAGE_BYTES);
    for (auto& b : k) b = rnd_fp8();
    for (int p = 0; p < PAGES; ++p) {
        float* f = reinterpret_cast<float*>(&k[static_cast<size_t>(p) * INDEXER_PAGE_BYTES + INDEXER_PAGE_K_BYTES]);
        for (int i = 0; i < 256; ++i) f[i] = rnd(0.2f, 2.0f);
    }
    std::vector<uint8_t> q(MAXR * H * 128);
    for (auto& b : q) b = rnd_fp8();
    std::vector<float> w(MAXR * H);
    for (auto& x : w) x = rnd(-0.3f, 1.0f);
    // 6000 keys a second time, 6000 positions later: equal scores, some of them around the last place of a list
    const std::vector<uint32_t> tab = table(PAGES);
    auto at = [&](int p) { return static_cast<size_t>(tab[p >> 8]) * INDEXER_PAGE_BYTES; };
    for (int p = 0; p < 6000; ++p) {
        const int c = p + 6000;
        std::memcpy(&k[at(c) + (c & 255) * 128], &k[at(p) + (p & 255) * 128], 128);
        std::memcpy(&k[at(c) + INDEXER_PAGE_K_BYTES + (c & 255) * 4], &k[at(p) + INDEXER_PAGE_K_BYTES + (p & 255) * 4], 4);
    }
    const uint8_t *d_k = up(k), *d_q = up(q);
    const float* d_w = up(w);
    const uint32_t* d_tab = up(tab);
    const int64_t cap = 4 << 20;
    float* sc = dev<float>(cap);
    int32_t* sel = dev<int32_t>(static_cast<size_t>(MAXR) * TOPK);
    struct Shape { int start, T; const char* what; };
    for (const Shape c : {Shape{2030, 71, "71 rows around 2048 positions, no sample"}, Shape{12250, 77, "77 rows around 12288 positions"}, Shape{14100, 33, "33 rows behind 14100 positions, sampled threshold"}}) {
        auto run = [&](int pipe, bool strict = false) {
            set(AfKnob::AF_DSA_KHOIST, 1); set(AfKnob::AF_DSA_PIPE, pipe); set(AfKnob::AF_STRICT_SUMS, strict);
            CU(cudaMemsetAsync(sel, 0x5A, static_cast<size_t>(MAXR) * TOPK * 4, s));
            launch_dsa_indexer_score_topk_prefill(d_q, d_w, d_k, sc, cap, sel, c.T, c.start, TOPK, s, true, 0, d_tab, H);
            CU(cudaStreamSynchronize(s));
            set(AfKnob::AF_STRICT_SUMS, 0);
            auto h = down(sel, static_cast<size_t>(MAXR) * TOPK);
            for (int r = 0; r < c.T && !strict; ++r) std::sort(h.begin() + r * TOPK, h.begin() + (r + 1) * TOPK);
            return h;
        };
        const auto ref = run(0);
        // Scores of all positions from the plain scorer. Among equal scores at the last place any choice is right, and the unchanged kernels
        // choose by the order of their atomics too
        const int stride = (c.start + c.T + 63) & ~63;
        launch_dsa_indexer_score_topk(d_q, d_w, d_k, sc, sel, c.T, c.start, TOPK, stride, s, d_tab, H);
        CU(cudaStreamSynchronize(s));
        const auto all = down(sc, static_cast<size_t>(c.T) * stride);
        auto wrong = [&](const std::vector<int32_t>& h, int r) {
            const int len = c.start + r + 1;
            const int32_t* p = h.data() + r * TOPK;
            if (r >= c.T) return !std::all_of(p, p + TOPK, [](int32_t x) { return x == 0x5A5A5A5A; });
            if (len <= TOPK) { for (int i = 0; i < TOPK; ++i) if (p[i] != (i < TOPK - len ? -1 : i - (TOPK - len))) return true; return false; }
            for (int i = 0; i < TOPK; ++i) if (p[i] < 0 || p[i] >= len || (i > 0 && p[i] == p[i - 1])) return true;
            std::vector<float> want(all.begin() + static_cast<size_t>(r) * stride, all.begin() + static_cast<size_t>(r) * stride + len), have(TOPK);
            for (int i = 0; i < TOPK; ++i) have[i] = want[p[i]];
            std::sort(want.begin(), want.end(), std::greater<float>());
            std::sort(have.begin(), have.end(), std::greater<float>());
            return !std::equal(have.begin(), have.end(), want.begin());
        };
        auto report = [&](const std::string& name, const std::vector<int32_t>& h) {
            int bad = 0, tie = 0;
            for (int r = 0; r < MAXR; ++r) {
                const bool same = std::equal(ref.begin() + r * TOPK, ref.begin() + (r + 1) * TOPK, h.begin() + r * TOPK);
                if (wrong(h, r)) ++bad; else if (!same) ++tie;
            }
            check(bad == 0, name + ", " + c.what + ": " + std::to_string(bad) + " rows are not a top-k, " + std::to_string(tie) + " differ from the unchanged kernels in equal scores only");
        };
        report("unchanged", ref);
        report("unchanged, second run", run(0));
        for (int pipe = 1; pipe <= 3; ++pipe) report("AF_DSA_PIPE=" + std::to_string(pipe), run(pipe));
        // The bits of SAME_BITS: one order of the lists, the order that the attention sums in
        const uint32_t before = af_strict_stats().wrong;
        const auto fixed = run(0, true);
        for (int pipe : {0, 1, 2, 3}) {
            const auto h = run(pipe, true);
            int bad = 0;
            for (int r = 0; r < MAXR; ++r) bad += !std::equal(h.begin() + r * TOPK, h.begin() + (r + 1) * TOPK, fixed.begin() + r * TOPK);
            check(bad == 0, "AF_STRICT_SUMS=1 AF_DSA_PIPE=" + std::to_string(pipe) + ", " + c.what + ": " + std::to_string(bad) + " lists differ from the unchanged kernels");
        }
        check(af_strict_stats().wrong == before, std::string("AF_STRICT_SUMS=1 counts no list that is not a top-k, ") + c.what);
    }
}

// The selection alone, with lists that share 0 to 31 leading bits, hold many equal scores, or are as short or as long as they may be
static void selection(cudaStream_t s) {
    struct C { float score; uint32_t key; };
    constexpr int CAP = 12288, T = 48, START = 1 << 20;
    std::vector<C> cand(static_cast<size_t>(T) * CAP);
    std::vector<uint32_t> eq(static_cast<size_t>(T) * TOPK), gt(T), eqn(T, 0u);
    std::vector<float> tau(T, 0.0f);
    for (int r = 0; r < T; ++r) {
        const int kind = r % 6, n[8] = {2048, 2049, 5000, 12288, 12287, 2303, 7777, 1500};
        gt[r] = n[(r / 6) % 8];
        eqn[r] = r == 47 ? 12u : gt[r] < TOPK ? 900u : 0u;                       // row 47 can not be certified
        for (uint32_t i = 0; i < gt[r]; ++i) {
            const uint32_t base = 0x40490fdbu, any = rng();
            uint32_t u = 0;
            switch (kind) {
                case 0: u = (base & ~0x1ffffu) | (any & 0x1ffffu); break;         // 17 open bits
                case 1: u = (base & ~0x3ffu) | (any & 0x3ffu); break;             // 10 open bits, many equal
                case 2: u = (base & ~0xfu) | (any & 0xfu); break;                 // 4 open bits
                case 3: u = base; break;                                          // all equal
                case 4: { const float f = rnd(-1.0f, 1.0f); std::memcpy(&u, &f, 4); break; }
                default: { const float f = rnd(3.0f, 9.0f); std::memcpy(&u, &f, 4); break; }
            }
            C& c = cand[static_cast<size_t>(r) * CAP + i];
            std::memcpy(&c.score, &u, 4);
            c.key = i * 7 + r;
        }
        for (int i = 0; i < TOPK; ++i) eq[static_cast<size_t>(r) * TOPK + i] = 500000u + i;
    }
    AfDsaCands d{up(tau), up(cand), up(eq), up(gt), up(eqn), CAP};
    int32_t* dst = dev<int32_t>(static_cast<size_t>(T) * TOPK);
    int32_t* ids = dev<int32_t>(T);
    uint32_t* cnt = dev<uint32_t>(1);
    CU(cudaMemsetAsync(dst, 0x5A, static_cast<size_t>(T) * TOPK * 4, s));
    CU(cudaMemsetAsync(cnt, 0, 4, s));
    launch_af_dsa_certify(d, dst, ids, cnt, T, START, TOPK, s);
    CU(cudaStreamSynchronize(s));
    const auto got = down(dst, static_cast<size_t>(T) * TOPK);
    check(down(cnt, 1)[0] == 1 && down(ids, 1)[0] == 47, "selection: the row with too few candidates goes to the repair, no other");
    int bad = 0;
    for (int r = 0; r < 47; ++r) {
        std::vector<int32_t> p(got.begin() + r * TOPK, got.begin() + (r + 1) * TOPK);
        std::sort(p.begin(), p.end());
        bool ok = std::adjacent_find(p.begin(), p.end()) == p.end();
        std::vector<float> have, want;
        int ties = 0;
        for (int32_t k : p) {
            if (k >= 500000 && k < 500000 + TOPK) { ++ties; ok = ok && k - 500000 < TOPK - static_cast<int>(gt[r]); continue; }
            const uint32_t i = static_cast<uint32_t>(k - r) / 7;
            if (k < r || (k - r) % 7 || i >= gt[r]) { ok = false; break; }
            have.push_back(cand[static_cast<size_t>(r) * CAP + i].score);
        }
        for (uint32_t i = 0; i < gt[r]; ++i) want.push_back(cand[static_cast<size_t>(r) * CAP + i].score);
        std::sort(want.begin(), want.end(), std::greater<float>());
        std::sort(have.begin(), have.end(), std::greater<float>());
        const size_t n = std::min<size_t>(gt[r], TOPK);
        ok = ok && ties == std::max(0, TOPK - static_cast<int>(gt[r])) && have.size() == n && std::equal(have.begin(), have.end(), want.begin());
        if (!ok) { ++bad; std::printf("row %d, %u candidates, kind %d\n", r, gt[r], r % 6); }
    }
    check(bad == 0, "selection alone: " + std::to_string(bad) + " of 47 rows are not a top-k");
}

int main(int argc, char** argv) {
    setenv("NC_DSA_DENSE_FAST", "0", 1);     // the scorer with candidates for short histories too
    const std::string only = argc > 1 ? argv[1] : "";
    set_smqa_fitq2_r13_opt(true);
    cudaStream_t s = nullptr;
    CU(cudaStreamCreate(&s));
    if (only != "dsa") { choice(); attention(s); }
    if (only != "attn") { selection(s); index(s); }
    std::printf("smqa_prefill: %d checks, %d failed\n", checks, fails);
    return fails ? 1 : 0;
}
