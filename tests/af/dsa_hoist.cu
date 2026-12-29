// AF_DSA_KHOIST and AF_DSA_LDSM: the scorers of the sparse attention index that load a key tile once for all eight heads (KHOIST), and that with
// ldmatrix for keys and queries (LDSM), against the one that loads it once per head.
//   dense     raw scores of dsa_prefill_dense_score_kernel, byte by byte, with the unwritten rest of every row
//   pilot     raw scores of dsa_prefill_pilot_score_kernel, byte by byte
//   compact   dsa_prefill_persist_compact_kernel: the same counts and per row the same set of (score, position) pairs. Their order depends on the
//             order of the blocks in all kernels
//   launcher  launch_dsa_indexer_score_topk_prefill with both knobs off, KHOIST, off, KHOIST, LDSM, both, LDSM with AF_DSA_PIPE=3 and all three
//             in one process, on its dense and its compact path. The chosen positions of a row may differ between two runs of the same kernel when
//             scores tie, so this compares the scores of the chosen positions, which have to be the 2048 largest ones. The knobs have to change the
//             launches for 8 heads with FP8 and for nothing else, and with both on the LDSM kernels run
//   sites     the three places in the launcher that start a scorer, one by one: the names in a captured graph, and what the pilot leaves behind
//   tools/gpuemu/run.sh -t tests/af/dsa_hoist.cu [-- all|dense|pilot|compact|launcher|sites]
//   With EMU_LOCKSTEP=off run dense, pilot and compact only: the upstream selection behind the dense scores needs lockstep (tools/gpuemu/README.md)
//   make TARGET=spark build/af/dsa_hoist && build/af/dsa_hoist
// The kernels have no external name, so this program compiles its own copy of the source file. tests/af/kern_mutants.py puts mistakes into that copy.
#include "nc_kernels.cuh"
#include "af_dsa_wide8.cuh"
#include "af_kvs_decode.cuh"
#include "af_knobs.h"
#include "af_strict_sums.cuh"
#include "af_smqa_prefill.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#ifndef AF_SMQA_SOURCE
#define AF_SMQA_SOURCE "../../src/kernels/sparse_mqa_kernels.cu"
#endif
namespace nc_copy { using namespace ::nc; }
#define nc nc_copy
#include AF_SMQA_SOURCE
#undef nc

extern "C" __attribute__((weak)) unsigned long long gpuemu_schedule();

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(3); } } while (0)

namespace {
int g_checks = 0, g_fail = 0;
void check(const std::string& n, size_t bad) {
    g_checks++; if (bad) g_fail++;
    std::printf("  [%s] %s (%zu)\n", bad ? "FAIL" : "PASS", n.c_str(), bad);
}
cudaStream_t g_s;
void sync() { CK(cudaGetLastError()); CK(cudaStreamSynchronize(g_s)); }
template <class T> T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
// cudaMemset and the end of a small cudaMemcpy run on the default stream after the call has returned, and nothing orders that stream against the
// non-blocking g_s. So clears go into g_s, and a copy to the GPU is waited for. Before, a kernel could meet its own clear (seen on GB10)
template <class T> void put(T* p, const std::vector<T>& v) { CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); CK(cudaStreamSynchronize(nullptr)); }
void clear(void* p, int byte, size_t bytes) { CK(cudaMemsetAsync(p, byte, bytes, g_s)); }
template <class T> T* up(const std::vector<T>& v) { T* p = dev<T>(v.size()); put(p, v); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
template <class T> size_t differ(const std::vector<T>& a, const std::vector<T>& b) {
    size_t n = a.size() != b.size();
    for (size_t i = 0; i < a.size() && i < b.size(); i++) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}

constexpr int TOPK = 2048, MACRO = 512, CAP = 12288, PAGES = 56, MAX_POS = PAGES * 256, MAX_T = 560;

// Queries, weights and an index in shuffled pages. With few patterns many positions have the same score
struct Keys {
    int heads, patterns;
    uint8_t *q, *k; float* w; uint32_t* table;
    Keys(int heads_, int patterns_, int seed) : heads(heads_), patterns(patterns_) {
        std::mt19937 rng(seed);
        const auto fp8 = [&](size_t n) { std::vector<uint8_t> v(n); for (auto& b : v) b = uint8_t(((rng() & 1u) << 7) | ((3 + rng() % 6) << 3) | (rng() & 7u)); return v; };
        const auto floats = [&](size_t n, float lo, float hi) { std::uniform_real_distribution<float> u(lo, hi); std::vector<float> v(n); for (auto& x : v) x = u(rng); return v; };
        const auto pat = fp8(size_t(patterns) * 128); const auto norm = floats(patterns, 0.2f, 2.0f);
        std::vector<uint32_t> t(PAGES); for (int i = 0; i < PAGES; ++i) t[i] = i;
        std::shuffle(t.begin(), t.end(), rng);
        std::vector<uint8_t> pages(size_t(PAGES) * nc::INDEXER_PAGE_BYTES);
        for (int j = 0; j < MAX_POS; ++j) {
            const int p = patterns == MAX_POS ? j : int(rng() % patterns);
            uint8_t* page = pages.data() + size_t(t[j >> 8]) * nc::INDEXER_PAGE_BYTES;
            std::memcpy(page + (j & 255) * 128, &pat[size_t(p) * 128], 128);
            std::memcpy(page + nc::INDEXER_PAGE_K_BYTES + (j & 255) * 4, &norm[p], 4);
        }
        q = up(fp8(size_t(MAX_T) * heads * 128)); w = up(floats(size_t(MAX_T) * heads, -0.5f, 1.5f)); k = up(pages); table = up(t);
    }
};
std::string label(const Keys& K, int start, int T) { return " start=" + std::to_string(start) + " T=" + std::to_string(T) + " patterns=" + std::to_string(K.patterns); }

// The grid of the launcher for GB10
int parts(int tiles, int qtiles) { return std::max(1, std::min(tiles, (96 + qtiles - 1) / qtiles)); }

float* g_dense = nullptr;                                         // [MAX_T, stride]
std::vector<float> dense(const Keys& K, int start, int T, int kind, int k_parts, int stride) {   // kind: 0 upstream, 1 KHOIST, 2 LDSM
    using namespace nc_copy;
    const size_t n = size_t(T + 1) * stride;                      // one row more, nobody may write it
    clear(g_dense, 0x5A, n * 4);
    const dim3 grid((T + 31) / 32, k_parts);
    if (kind == 2)      dsa_prefill_dense_score_kernel<true, 8, true, true><<<grid, 256, DSA_PERSIST_SMEM_B, g_s>>>(K.q, K.w, K.k, g_dense, stride, T, start, TOPK, k_parts, K.table);
    else if (kind == 1) dsa_prefill_dense_score_kernel<true, 8, true><<<grid, 256, DSA_PERSIST_SMEM_B, g_s>>>(K.q, K.w, K.k, g_dense, stride, T, start, TOPK, k_parts, K.table);
    else                dsa_prefill_dense_score_kernel<true, 8><<<grid, 256, DSA_PERSIST_SMEM_B, g_s>>>(K.q, K.w, K.k, g_dense, stride, T, start, TOPK, k_parts, K.table);
    sync();
    return down(g_dense, n);
}
std::vector<float> dense(const Keys& K, int start, int T) { return dense(K, start, T, 0, parts((start + T + 63) / 64, (T + 31) / 32), (start + T + 31) & ~31); }

bool blank(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u == 0x5A5A5A5Au; }

void dense_cases(const Keys& K) {
    struct C { int start, T, parts; };
    // first list row in the middle of a block, tile and page edges, one row, cut blocks of 16 and 32 rows, whole blocks, more keys than one part has
    for (C c : std::vector<C>{{2040, 20, 0}, {2047, 1, 0}, {2048, 16, 0}, {2100, 17, 0}, {2303, 33, 0}, {4090, 6, 0}, {4095, 32, 0}, {5000, 63, 3}, {8191, 47, 1}, {12224, 64, 0}, {13000, 95, 0}}) {
        const int stride = (c.start + c.T + 31) & ~31, p = c.parts ? c.parts : parts((c.start + c.T + 63) / 64, (c.T + 31) / 32);
        const auto a = dense(K, c.start, c.T, 0, p, stride), b = dense(K, c.start, c.T, 1, p, stride), e = dense(K, c.start, c.T, 2, p, stride);
        size_t odd = 0; double sum = 0;                           // the reference writes exactly the valid positions of rows that need a list
        for (int t = 0; t <= c.T; t++) for (int j = 0; j < stride; j++) {
            const float x = a[size_t(t) * stride + j]; const bool want = t < c.T && c.start + t + 1 > TOPK && j <= c.start + t;
            odd += blank(x) == want || (want && !std::isfinite(x)); if (want) sum += std::fabs(x);
        }
        const std::string n = "dense" + label(K, c.start, c.T) + " parts=" + std::to_string(p);
        check(n + " reference", odd + ((sum > 0) != (c.start + c.T > TOPK)));
        check(n, differ(a, b)); check(n + " ldsm", differ(a, e));
    }
}

float* g_scratch = nullptr; constexpr int64_t SCRATCH = 8 << 20;
void pilot_cases(const Keys& K) {
    using namespace nc_copy;
    struct C { int start, T, S, tiles; };
    for (C c : std::vector<C>{{12288, 1, 256, 1}, {12288, 32, 256, 4}, {12500, 47, 320, 2}, {13001, 81, 512, 3}}) {
        std::vector<float> o[3];
        const size_t n = size_t(c.T + 1) * c.S;
        const dim3 grid((c.T + 31) / 32, (c.S / 64 + c.tiles - 1) / c.tiles);
        for (int h = 0; h < 3; h++) {
            clear(g_scratch, 0x5A, n * 4);
            if (h == 2)      dsa_prefill_pilot_score_kernel<true, 8, true, true><<<grid, 256, DSA_PERSIST_SMEM_B, g_s>>>(K.q, K.w, K.k, g_scratch, c.T, c.start, c.S, c.S, c.tiles, K.table);
            else if (h == 1) dsa_prefill_pilot_score_kernel<true, 8, true><<<grid, 256, DSA_PERSIST_SMEM_B, g_s>>>(K.q, K.w, K.k, g_scratch, c.T, c.start, c.S, c.S, c.tiles, K.table);
            else             dsa_prefill_pilot_score_kernel<true, 8><<<grid, 256, DSA_PERSIST_SMEM_B, g_s>>>(K.q, K.w, K.k, g_scratch, c.T, c.start, c.S, c.S, c.tiles, K.table);
            sync(); o[h] = down(g_scratch, n);
        }
        size_t odd = 0; for (size_t i = 0; i < n; i++) odd += blank(o[0][i]) == (i < size_t(c.T) * c.S);
        const std::string s = "pilot" + label(K, c.start, c.T) + " samples=" + std::to_string(c.S);
        check(s + " reference", odd); check(s, differ(o[0], o[1])); check(s + " ldsm", differ(o[0], o[2]));
    }
}

using Pair = std::pair<uint32_t, uint32_t>;                       // score bits, position
void compact_cases(const Keys& K) {
    using namespace nc_copy;
    struct C { int start, T; };
    for (C c : std::vector<C>{{2045, 9}, {4000, 33}, {12288, 1}, {12300, 47}, {13000, 65}}) {
        const int stride = (c.start + c.T + 31) & ~31, p = parts((c.start + c.T + 63) / 64, (c.T + 31) / 32);
        const auto all = dense(K, c.start, c.T);
        std::vector<float> tau(c.T, 0.0f);                        // the score at some place behind the list, so that at least one position is equal to it
        for (int t = 0; t < c.T; t++) if (const int n = c.start + t + 1; n > TOPK) {
            std::vector<float> v(all.begin() + size_t(t) * stride, all.begin() + size_t(t) * stride + n);
            const int at = std::min(n - 1, TOPK - 200 + 400 * (t % 8));
            std::nth_element(v.begin(), v.begin() + at, v.end(), [](float a, float b) { return a > b; }); tau[t] = v[at];
        }
        std::vector<uint32_t> gt[3], eq[3]; std::vector<std::vector<Pair>> set[3]; std::vector<std::vector<uint32_t>> ties[3];
        size_t odd = 0;
        for (int h = 0; h < 3; h++) {
            const dim3 grid((c.T + 31) / 32, p);
            put(g_dsa_pf.tau, tau); clear(g_dsa_pf.gt_cnt, 0, MACRO * 4); clear(g_dsa_pf.eq_cnt, 0, MACRO * 4);
            clear(g_dsa_pf.cand_buf, 0x5A, size_t(c.T) * CAP * 8); clear(g_dsa_pf.eq_keys, 0x5A, size_t(c.T) * TOPK * 4);
            if (h == 2)      dsa_prefill_persist_compact_kernel<true, 8, true, true><<<grid, 256, DSA_PERSIST_SMEM_B, g_s>>>(K.q, K.w, K.k, g_dsa_pf.tau, g_dsa_pf.cand_buf, g_dsa_pf.eq_keys, g_dsa_pf.gt_cnt, g_dsa_pf.eq_cnt, c.T, c.start, TOPK, p, K.table);
            else if (h == 1) dsa_prefill_persist_compact_kernel<true, 8, true><<<grid, 256, DSA_PERSIST_SMEM_B, g_s>>>(K.q, K.w, K.k, g_dsa_pf.tau, g_dsa_pf.cand_buf, g_dsa_pf.eq_keys, g_dsa_pf.gt_cnt, g_dsa_pf.eq_cnt, c.T, c.start, TOPK, p, K.table);
            else             dsa_prefill_persist_compact_kernel<true, 8><<<grid, 256, DSA_PERSIST_SMEM_B, g_s>>>(K.q, K.w, K.k, g_dsa_pf.tau, g_dsa_pf.cand_buf, g_dsa_pf.eq_keys, g_dsa_pf.gt_cnt, g_dsa_pf.eq_cnt, c.T, c.start, TOPK, p, K.table);
            sync();
            gt[h] = down(g_dsa_pf.gt_cnt, c.T); eq[h] = down(g_dsa_pf.eq_cnt, c.T);
            const auto cand = down(reinterpret_cast<const uint32_t*>(g_dsa_pf.cand_buf), size_t(c.T) * CAP * 2); const auto keys = down(g_dsa_pf.eq_keys, size_t(c.T) * TOPK);
            for (int t = 0; t < c.T; t++) {
                std::vector<Pair> v; for (uint32_t i = 0; i < std::min<uint32_t>(gt[h][t], CAP); i++) v.push_back({cand[(size_t(t) * CAP + i) * 2], cand[(size_t(t) * CAP + i) * 2 + 1]});
                std::sort(v.begin(), v.end());
                std::vector<uint32_t> e(keys.begin() + size_t(t) * TOPK, keys.begin() + size_t(t) * TOPK + std::min<uint32_t>(eq[h][t], TOPK)); std::sort(e.begin(), e.end());
                // every kernel against the dense scores: the set is every valid position above the threshold, the ties are equal to it
                const int n = c.start + t + 1; std::vector<Pair> want; uint32_t equal = 0;
                if (n > TOPK) for (int j = 0; j < n; j++) { const float x = all[size_t(t) * stride + j]; uint32_t u; std::memcpy(&u, &x, 4); if (x > tau[t]) want.push_back({u, uint32_t(j)}); equal += x == tau[t]; }
                std::sort(want.begin(), want.end());
                odd += v != want; odd += std::min<uint32_t>(equal, TOPK) != std::min<uint32_t>(eq[h][t], TOPK);
                for (size_t i = 0; i < e.size(); i++) odd += e[i] >= uint32_t(n) || all[size_t(t) * stride + e[i]] != tau[t] || (i && e[i] == e[i - 1]);
                if (e.size() == TOPK) e.clear();                  // more ties than places: which ones get in depends on the order of the blocks
                eq[h][t] = std::min<uint32_t>(eq[h][t], TOPK);    // and the counter stops somewhere behind the last place
                set[h].push_back(std::move(v)); ties[h].push_back(std::move(e));
            }
        }
        const std::string s = "compact" + label(K, c.start, c.T);
        check(s + " against the dense scores", odd);
        for (int h = 1; h < 3; h++) {
            size_t bad = 0; for (int t = 0; t < c.T; t++) bad += (gt[0][t] != gt[h][t]) + (eq[0][t] != eq[h][t]) + (set[0][t] != set[h][t]) + (ties[0][t] != ties[h][t]);
            check(s + (h == 2 ? " ldsm" : ""), bad);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
int32_t* g_list = nullptr;
// Rows whose list is not made of different valid positions with the 2048 largest scores
size_t wrong_rows(const std::vector<int32_t>& list, const std::vector<float>& all, int start, int T, int stride) {
    size_t bad = 0;
    for (int t = 0; t < T; t++) {
        const int n = start + t + 1; const int32_t* l = &list[size_t(t) * TOPK];
        if (n <= TOPK) { for (int i = 0; i < TOPK; i++) if (l[i] != (i < n ? i : -1)) { bad++; break; } continue; }
        const float* row = &all[size_t(t) * stride];
        std::vector<char> seen(n, 0); std::vector<float> got, best(row, row + n); bool ok = true;
        for (int i = 0; i < TOPK && ok; i++) { ok = l[i] >= 0 && l[i] < n && !seen[l[i]]; if (ok) { seen[l[i]] = 1; got.push_back(row[l[i]]); } }
        std::partial_sort(best.begin(), best.begin() + TOPK, best.end(), std::greater<float>()); best.resize(TOPK);
        std::sort(got.begin(), got.end(), std::greater<float>());
        bad += !ok || got != best;
    }
    return bad;
}
struct Arm { int khoist, ldsm, pipe; const char* name; };
constexpr Arm ARMS[] = {{0, 0, 0, "off"}, {1, 0, 0, "khoist"}, {0, 0, 0, "off again"}, {1, 0, 0, "khoist again"}, {0, 1, 0, "ldsm"}, {1, 1, 0, "khoist ldsm"}, {0, 1, 3, "ldsm pipe"}, {1, 1, 3, "khoist ldsm pipe"}};
constexpr int N_ARMS = int(sizeof(ARMS) / sizeof(ARMS[0]));
void knobs(const Arm& a) {
    using K = nc::AfKnob;
    if (!nc::af_set(K::AF_DSA_KHOIST, a.khoist) || !nc::af_set(K::AF_DSA_LDSM, a.ldsm) || !nc::af_set(K::AF_DSA_PIPE, a.pipe)) { std::printf("a knob was refused\n"); std::exit(3); }
}
void launcher_case(const Keys& K, int start, int T, bool native, bool dense_path) {
    nc_copy::set_smqa_fitq2_r13_opt(dense_path);
    std::vector<int32_t> l[N_ARMS]; unsigned long long sched[N_ARMS] = {};
    for (int i = 0; i < N_ARMS; i++) {
        knobs(ARMS[i]);
        clear(g_list, 0x5A, size_t(T) * TOPK * 4);
        if (gpuemu_schedule) gpuemu_schedule();
        nc_copy::launch_dsa_indexer_score_topk_prefill(K.q, K.w, K.k, g_scratch, SCRATCH, g_list, T, start, TOPK, g_s, native, 0, K.table, K.heads);
        if (gpuemu_schedule) sched[i] = gpuemu_schedule();
        sync(); l[i] = down(g_list, size_t(T) * TOPK);
    }
    knobs(ARMS[0]);
    const bool uses = K.heads == 8 && native, compact = !dense_path || start + T > CAP;       // AF_DSA_PIPE replaces the compact kernel only
    const std::string n = "launcher" + label(K, start, T) + (dense_path ? "" : " compact") + " heads=" + std::to_string(K.heads) + (native ? "" : " fp16");
    if (uses) {
        const auto all = dense(K, start, T);
        for (int i = 0; i < N_ARMS; i++) check(n + " " + ARMS[i].name, wrong_rows(l[i], all, start, T, (start + T + 31) & ~31));
    }
    if (!gpuemu_schedule) return;
    const auto other = [&](int a, int b, bool want) { return size_t((sched[a] != sched[b]) != want); };
    check(n + (uses ? " knobs pick the kernels" : " knobs change nothing"), other(0, 2, false) + other(1, 3, false) + other(0, 1, uses) + other(0, 4, uses) + other(1, 4, uses) + other(4, 5, false));
    check(n + (uses && compact ? " AF_DSA_PIPE next to AF_DSA_LDSM" : " AF_DSA_PIPE changes nothing"), other(4, 6, uses && compact) + other(6, 7, false));
}

// Name and grid of every kernel in a graph, sorted
std::vector<std::string> kernels(cudaGraph_t g) {
    size_t n = 0; CK(cudaGraphGetNodes(g, nullptr, &n)); std::vector<cudaGraphNode_t> nodes(n); CK(cudaGraphGetNodes(g, nodes.data(), &n));
    std::vector<std::string> out;
    for (auto nd : nodes) {
        cudaGraphNodeType t{}; CK(cudaGraphNodeGetType(nd, &t)); if (t != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams p{}; CK(cudaGraphKernelNodeGetParams(nd, &p));
        const char* name = nullptr; CK(cudaFuncGetName(&name, p.func));
        out.push_back(std::string(name) + " " + std::to_string(p.gridDim.x) + "x" + std::to_string(p.gridDim.y));
    }
    std::sort(out.begin(), out.end());
    return out;
}
// The lists of launcher_case do not show a wrong pilot: it only sets the threshold of a row, and a row with a bad one is scored again. So compare the
// thresholds and the number of rows that were scored again. All inputs have 8 heads and FP8
void sites_case(const Keys& K, int start, int T, bool dense_path) {
    using namespace nc_copy;
    nc_copy::set_smqa_fitq2_r13_opt(dense_path);
    const auto launch = [&] { nc_copy::launch_dsa_indexer_score_topk_prefill(K.q, K.w, K.k, g_scratch, SCRATCH, g_list, T, start, TOPK, g_s, true, 0, K.table, K.heads); CK(cudaGetLastError()); };
    std::vector<std::string> names[2]; std::vector<float> tau[2]; std::vector<uint32_t> again[2];
    for (int h = 0; h < 2; h++) {
        nc::af_set(nc::AfKnob::AF_DSA_KHOIST, h);
        cudaGraph_t g; CK(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeGlobal)); launch(); CK(cudaStreamEndCapture(g_s, &g));
        names[h] = kernels(g); CK(cudaGraphDestroy(g));
        clear(g_scratch, 0x5A, size_t(MACRO) * 1024 * 4); clear(g_dsa_pf.tau, 0x5A, MACRO * 4); clear(g_dsa_pf.repair_cnt, 0x5A, 4);      // or the pilot of the run before would do
        launch(); sync();
        tau[h] = down(g_dsa_pf.tau, MACRO); again[h] = down(g_dsa_pf.repair_cnt, 1);
    }
    nc::af_set(nc::AfKnob::AF_DSA_KHOIST, 0);
    const std::string n = "sites" + label(K, start, T) + (dense_path ? "" : " compact");
    const int t0 = (T - 1) / MACRO * MACRO; const bool pilot = start + T > CAP, compact = pilot || !dense_path;       // of the last macro
    const std::string off = "ILb1ELi8ELb0E", on = "ILb1ELi8ELb1E";                                                    // FP8, 8 heads, one load for all heads
    struct Site { std::string kernel; int launches; };
    size_t bad = 0;
    for (const Site& c : std::vector<Site>{{"dsa_prefill_dense_score_kernel", dense_path ? t0 / MACRO + !pilot : 0}, {"dsa_prefill_pilot_score_kernel", pilot}, {"dsa_prefill_persist_compact_kernel", compact}})
        for (int h = 0; h < 2; h++) {
            int found = 0; for (const auto& s : names[h]) found += s.find(c.kernel + (h ? on : off)) != std::string::npos;
            bad += found != c.launches;
        }
    for (auto& s : names[1]) if (const size_t at = s.find(on); at != std::string::npos) s.replace(at, on.size(), off);
    std::sort(names[1].begin(), names[1].end());
    check(n + " every scorer and nothing else", bad + (names[0] != names[1]));
    size_t odd = 0;                                                // rows up to 12288 positions keep every score, the others get a threshold from the pilot
    for (int t = 0; t < MACRO; t++) { const float x = tau[0][t]; odd += t0 + t >= T || !compact ? !blank(x) : start + t0 + t + 1 > CAP ? !std::isfinite(x) || blank(x) : x != -INFINITY; }
    check(n + " thresholds reference", odd);
    check(n + " thresholds", differ(tau[0], tau[1]) + differ(again[0], again[1]));
}
}  // namespace

int main(int argc, char** argv) {
    const std::string w = argc > 1 ? argv[1] : "all";
    const auto on = [&](const char* s) { return w == "all" || w == s; };
    if (w != "all" && w != "dense" && w != "pilot" && w != "compact" && w != "launcher" && w != "sites") { std::printf("unknown section %s\n", w.c_str()); return 2; }
    CK(cudaStreamCreateWithFlags(&g_s, cudaStreamNonBlocking));
    nc_copy::ensure_dsa_prefill_arena();
    g_dense = dev<float>(size_t(MAX_T + 1) * MAX_POS); g_scratch = dev<float>(SCRATCH); g_list = dev<int32_t>(size_t(MAX_T) * TOPK);
    const Keys all(8, MAX_POS, 1), some(8, 64, 2), two(8, 2, 3);
    if (on("dense")) dense_cases(all);
    if (on("pilot")) pilot_cases(all);
    if (on("compact")) { compact_cases(all); compact_cases(some); compact_cases(two); }
    if (on("launcher")) {
        for (const Keys* k : {&all, &some}) {
            launcher_case(*k, 2040, 40, true, true); launcher_case(*k, 4096, 33, true, true); launcher_case(*k, 12200, 88, true, true);   // dense path
            launcher_case(*k, 12288, 16, true, true); launcher_case(*k, 13000, 47, true, true);                                          // past 12288: pilot and compact
            launcher_case(*k, 6000, 40, true, false);                                                                                    // compact without a pilot
        }
        launcher_case(all, 11760, MACRO + 40, true, true);                                                                               // two macros, dense and then compact
        const Keys four(4, 64, 4);
        launcher_case(some, 4096, 20, false, true); launcher_case(some, 12290, 20, false, true);
        launcher_case(four, 4096, 20, true, true); launcher_case(four, 12290, 20, true, true);
    }
    if (on("sites")) {
        sites_case(all, 4096, 33, true); sites_case(all, 6000, 40, false); sites_case(all, 11760, MACRO + 40, true);                       // dense, compact, one after the other
        for (const Keys* k : {&all, &some}) { sites_case(*k, 12280, 33, true); sites_case(*k, 13000, 47, true); }                        // pilot for some rows, for all rows
    }
    std::printf("dsa_hoist: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
