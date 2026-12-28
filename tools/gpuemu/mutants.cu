// Test program behind mutate.py: runs one group of engine kernels on fixed inputs and prints a hash of everything they computed.
// mutate.py links it against copies of the kernel sources with one deliberate mistake each and looks at what the emulator says.
//   mutants moe | dsa | dsafar | kv | smqa | rdma | events | events-nowait | events-early
#include "fake_mesh.h"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <string>

using namespace nc;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(3); } } while (0)

static uint64_t g_hash = 1469598103934665603ull;
static void hash(const void* p, size_t n) { const uint8_t* b = (const uint8_t*)p; for (size_t i = 0; i < n; i++) { g_hash ^= b[i]; g_hash *= 1099511628211ull; } }
template <class T> T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> T* up(const std::vector<T>& v) { T* p = dev<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
static std::vector<__nv_bfloat16> normal16(size_t n, int seed, float s) { std::mt19937 g(seed); std::normal_distribution<float> d(0, s); std::vector<__nv_bfloat16> v(n); for (auto& x : v) x = __float2bfloat16(d(g)); return v; }
template <class T> std::vector<T> bits(size_t n, std::mt19937& g) { std::vector<T> v(n); for (auto& x : v) x = (T)g(); return v; }
static std::vector<float> scales(size_t n, std::mt19937& g, float a, float b) { std::vector<float> v(n); for (auto& x : v) x = a + b * (g() & 7); return v; }

// The whole FITQ2 MoE prefill path of TP=2: quantise, histogram, prefix and chunks, scatter, W1 and W2 (M64, 1x8 LDSM), OG10 reduce.
static void moe(cudaStream_t s) {
    const int E = 32, L = 768, H = 512, T = 65, SL = T * 10; std::mt19937 g(26);
    MoeRoutedWeights m{}; m.is_fitq2 = true; m.num_experts = E; m.hidden_dim = H; m.latent_dim = L;
    m.fitq_w1_streams = up(bits<uint32_t>((size_t)E * (H / 16) * (L / 16) * 28, g)); m.fitq_w2_streams = up(bits<uint32_t>((size_t)E * (L / 16) * (H / 16) * 28, g));
    m.fitq_w1_sign_in = up(bits<uint32_t>(L / 32, g)); m.fitq_w1_sign_out = up(bits<uint32_t>((size_t)E * H / 32, g));
    m.fitq_w2_sign_in = up(bits<uint32_t>((size_t)E * H / 32, g)); m.fitq_w2_sign_out = up(bits<uint32_t>((size_t)E * L / 32, g));
    m.fitq_w1_srow = up(scales((size_t)E * H, g, 0.008f, 0.004f)); m.fitq_w2_srow = up(scales((size_t)E * L, g, 0.008f, 0.004f));
    std::vector<int32_t> ids(SL); std::vector<float> w(SL);
    for (int t = 0; t < T; t++) for (int k = 0; k < 10; k++) { ids[t * 10 + k] = k == 0 ? E - 2 : k < 4 ? k + t % 3 : (t * 7 + k * 5) % (E - 2);       // expert 30 gets every token: a full chunk of 64 and one row more
        w[t * 10 + k] = 0.05f + 0.02f * k; }
    auto* x = up(normal16((size_t)T * L, 1, 0.45f)); auto* di = up(ids); auto* dw = up(w);
    auto* inter = dev<__nv_bfloat16>((size_t)SL * H); auto* acc = dev<float>((size_t)T * L); auto* xg = dev<__nv_bfloat16>((size_t)SL * L); auto* og = dev<__nv_bfloat16>((size_t)SL * L);
    auto* gi = dev<int32_t>(SL); auto* gw = dev<float>(SL); auto* out = dev<__nv_bfloat16>((size_t)T * L);
    set_fitq_moe_m64(true); set_fitq_moe_m64_l2_mode(1); set_fitq_moe_og10(true); set_fitq_moe_m64_ldsm_override(1, 1);
    launch_moe_fitq2_latent(x, di, dw, m, inter, acc, out, T, 16.0f, s, xg, og, gi, gw);
    CK(cudaStreamSynchronize(s)); auto o = down(out, (size_t)T * L); hash(o.data(), o.size() * 2);
}

// Physical pages in a shuffled order inside a larger pool, so that a wrong page index reads somebody else's page or one nobody wrote.
static std::vector<uint32_t> shuffled_pages(int n, int pool) { std::vector<uint32_t> p(pool); for (int i = 0; i < pool; i++) p[i] = i; std::mt19937 g(5); std::shuffle(p.begin(), p.end(), g); p.resize(n); return p; }

static void dsa(cudaStream_t s, int start, int T) {
    const int HD = 8, K = 2048, N = start + T, np = (N + 255) / 256, pool = np + 7; std::mt19937 g(38); std::uniform_real_distribution<float> d(-1.8f, 1.8f);
    auto pt = shuffled_pages(np, pool); auto* idx = dev<uint8_t>((size_t)pool * INDEXER_PAGE_BYTES);
    for (int p = 0; p < np; p++) {
        const int rows = 256; std::vector<uint8_t> k((size_t)rows * 128); for (auto& v : k) v = __nv_fp8_e4m3(d(g)).__x; std::vector<float> sc(rows); for (auto& v : sc) v = 0.05f + 0.01f * (g() & 15);
        uint8_t* pg = idx + (size_t)pt[p] * INDEXER_PAGE_BYTES; CK(cudaMemcpy(pg, k.data(), k.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(pg + INDEXER_PAGE_K_BYTES, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
    }
    std::vector<uint8_t> q((size_t)T * HD * 128); for (auto& v : q) v = __nv_fp8_e4m3(d(g)).__x; std::vector<float> w((size_t)T * HD); for (auto& v : w) v = 0.1f + 0.3f * std::fabs(d(g));
    size_t cap = (size_t)T * ((N + 63) & ~63); auto* scr = dev<float>(cap); auto* tk = dev<int32_t>((size_t)T * K); set_smqa_fitq2_r13_opt(true);
    launch_dsa_indexer_score_topk_prefill(up(q), up(w), idx, scr, (int64_t)cap, tk, T, start, K, s, true, 0, up(pt), HD);
    CK(cudaStreamSynchronize(s)); auto o = down(tk, (size_t)T * K);
    for (int t = 0; t < T; t++) std::sort(o.begin() + (size_t)t * K, o.begin() + (size_t)(t + 1) * K); hash(o.data(), o.size() * 4);   // the order of the selected rows is free
}

static const int KV_POOL = 6;
static void hash_rows(const uint8_t* kv, const std::vector<uint32_t>& pt, int a, int b) { for (int r = a; r < b; r++) { auto o = down(kv + pt[r >> 8] * KV_PAGE_BYTES + (size_t)(r & 255) * SPARSE_MQA_FP8_ROW_BYTES, SPARSE_MQA_FP8_ROW_BYTES); hash(o.data(), o.size()); } }
static void kv(cudaStream_t s) {
    const int T = 130, start = 200; auto pt = shuffled_pages(2, KV_POOL); auto* kvc = dev<uint8_t>(KV_POOL * KV_PAGE_BYTES);
    launch_sparse_mqa_write_fp8_kv_strided(up(normal16((size_t)T * 512, 3, 0.7f)), 512, 0, kvc, T, start, s, up(pt)); CK(cudaStreamSynchronize(s)); hash_rows(kvc, pt, start, start + T);
}

// Sparse MQA of TP=2: 16 query heads, dense rows (every key) and sparse rows (selected keys) in one call, paged cache.
struct Smqa { static constexpr int T = 28, start = 496, K = 512, N = start + T; uint8_t* kvc; uint32_t* pt; __nv_bfloat16 *q, *kvsrc, *out; int32_t* tk; };
static Smqa smqa_setup() {
    Smqa a; a.kvc = dev<uint8_t>(KV_POOL * KV_PAGE_BYTES); a.pt = up(shuffled_pages((a.N + 255) / 256, KV_POOL)); a.q = up(normal16((size_t)a.T * 4608, 4, 0.8f)); a.kvsrc = up(normal16((size_t)a.N * 512, 6, 0.7f)); a.out = dev<__nv_bfloat16>((size_t)a.T * 4096);
    std::vector<int32_t> tk((size_t)a.T * a.K, -1); for (int t = 0; t < a.T; t++) { int n = 0; for (int p = 0; p <= a.start + t && n < a.K - 5; p++) if ((p * 7 + t) % 23) tk[(size_t)t * a.K + n++] = p; } a.tk = up(tk); set_smqa_fitq2_r13_opt(true); return a;
}
static void smqa(cudaStream_t s) {
    Smqa a = smqa_setup(); launch_sparse_mqa_write_fp8_kv_strided(a.kvsrc, 512, 0, a.kvc, a.N, 0, s, a.pt);
    launch_sparse_mqa_fp8_attn(a.q, a.kvc, a.tk, a.out, a.T, a.start, a.K, s, a.pt, 16); CK(cudaStreamSynchronize(s)); auto o = down(a.out, (size_t)a.T * 4096); hash(o.data(), o.size() * 2);
}
// One stream writes the new cache rows, another one reads them. The wait between the two can be left out or recorded too early.
static void events(cudaStream_t s, int mode) {
    Smqa a = smqa_setup(); cudaStream_t s2; CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking)); cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    launch_sparse_mqa_write_fp8_kv_strided(a.kvsrc, 512, 0, a.kvc, a.start, 0, s, a.pt); CK(cudaStreamSynchronize(s));
    if (mode == 2) CK(cudaEventRecord(e, s2));
    launch_sparse_mqa_write_fp8_kv_strided(a.kvsrc + (size_t)a.start * 512, 512, 0, a.kvc, a.T, a.start, s2, a.pt);
    if (mode == 0) CK(cudaEventRecord(e, s2));
    if (mode != 1) CK(cudaStreamWaitEvent(s, e, 0));
    launch_sparse_mqa_fp8_attn(a.q, a.kvc, a.tk, a.out, a.T, a.start, a.K, s, a.pt, 16); CK(cudaStreamSynchronize(s)); CK(cudaStreamSynchronize(s2)); auto o = down(a.out, (size_t)a.T * 4096); hash(o.data(), o.size() * 2);
}

// AllReduce between two ranks: one block and many blocks, one rail and two, new data every time so that a stale slot shows.
static void rdma() {
    std::mutex mu; std::map<int, std::vector<uint8_t>> all;
    run_ranks(2, [&](int rank, int world, RdmaMesh& mesh, cudaStream_t s) {
        (void)world; std::vector<uint8_t> got;
        for (size_t n : {size_t(5632), size_t(60001)}) { auto* in = dev<__nv_bfloat16>(n); auto* out = dev<__nv_bfloat16>(n);
            for (int rep = 0; rep < 6; rep++) { auto v = normal16(n, 100 * rep + rank, 1.0f); CK(cudaMemcpyAsync(in, v.data(), n * 2, cudaMemcpyHostToDevice, s)); launch_rdma_allreduce_bf16(mesh.dev(), in, out, n, s);
                std::vector<uint8_t> o(n * 2); CK(cudaMemcpyAsync(o.data(), out, n * 2, cudaMemcpyDeviceToHost, s)); CK(cudaStreamSynchronize(s)); got.insert(got.end(), o.begin(), o.end()); } }
        std::lock_guard<std::mutex> l(mu); all[rank] = got; });
    for (auto& [r, v] : all) hash(v.data(), v.size());
    if (all[0] != all[1]) std::printf("the ranks disagree\n");
}

int main(int argc, char** argv) {
    std::string c = argc > 1 ? argv[1] : ""; cudaStream_t s = nullptr; if (c != "rdma") CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    if (c == "moe") moe(s); else if (c == "dsa") dsa(s, 2100, 256); else if (c == "dsafar") dsa(s, 12300, 32); else if (c == "kv") kv(s); else if (c == "smqa") smqa(s); else if (c == "rdma") rdma();
    else if (c == "events") events(s, 0); else if (c == "events-nowait") events(s, 1); else if (c == "events-early") events(s, 2); else { std::printf("unknown case %s\n", c.c_str()); return 2; }
    std::printf("RESULT %016llx\n", (unsigned long long)g_hash); return 0;
}
