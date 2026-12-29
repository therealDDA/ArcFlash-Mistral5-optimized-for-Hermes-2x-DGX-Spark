// AF_PCA_B8_ONEPASS: the draft shortlist of 5 to 8 lanes in one pass over the PCA head against upstream's passes of four lanes, byte by byte.
// launch_pca_draft_dist_local with the knob off, on and off for 1 to 9, 13 and 16 lanes: projected rows, ids, logits, pairs, counts and slots, with one
// lane of guard bytes behind every buffer. The best 4 and 8 per tile, both tile sizes and both tile layouts, all four forms of the LM head,
// vocabularies of distinct, few, one and some rows (ties), equal lanes in both halves, a lane of zeros and one with a NaN. The knob has to change the
// launches for 5 to 8 lanes on tiles of 512 rows and nowhere else. A graph captured with the knob on gives the same bytes for other input.
//   tools/gpuemu/run.sh -t tests/af/pca_onepass.cu [-- distinct|few|one|some]     one vocabulary, to run them side by side
//   make TARGET=spark build/af/pca_onepass && build/af/pca_onepass
// tests/af/kern_mutants.py puts mistakes into a copy of the kernels.
#include "af_knobs.h"
#include "nc_kernels.cuh"
#include "nc_rdma.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

using namespace nc;
extern "C" __attribute__((weak)) unsigned long long gpuemu_schedule();

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(3); } } while (0)

namespace {
using bf16 = __nv_bfloat16;
using Bytes = std::vector<uint8_t>;
int g_checks = 0, g_fail = 0;
std::string g_wrong;                                              // what failed in this case
void check(const std::string& what, size_t bad) { g_checks++; if (bad) { g_fail++; g_wrong += (g_wrong.empty() ? "" : ", ") + what; } }
void done(const std::string& name) { std::printf("  [%s] %s%s\n", g_wrong.empty() ? "PASS" : "FAIL", name.c_str(), g_wrong.empty() ? "" : (": " + g_wrong).c_str()); g_wrong.clear(); }
template <class T> void put(T* p, const std::vector<T>& v) { CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); CK(cudaStreamSynchronize(nullptr)); }
template <class T> T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); put(p, v); return p; }
void knob(int on) { if (!af_set(AfKnob::AF_PCA_B8_ONEPASS, on)) { std::printf("the knob was refused\n"); std::exit(3); } }

constexpr int D = 1152, R = 256, LANES = 17, OUTS = 6;            // at most 16 lanes and one of guard bytes
const char* const OUT[OUTS] = {"projection", "ids", "logits", "pairs", "counts", "slots"};
const char* const VOCAB[4] = {"distinct", "few", "one", "some"};
const char* const HEAD[4] = {"bf16", "mxfp8", "fq6", "fq6 with u8 rows"};

void cases(int tiles, int vocab, cudaStream_t s) {
    const int V = tiles * 512;
    std::mt19937 rng(100 * tiles + vocab); std::normal_distribution<float> nd(0, 1);
    const auto random = [&](size_t n, float sd) { std::vector<bf16> v(n); for (auto& x : v) x = __float2bfloat16(nd(rng) * sd); return v; };
    // The PCA head: rows of the vocabulary in FP8 with one factor each, some of them 0 in the last vocabulary
    const int kinds = vocab == 0 ? V : vocab == 1 ? 7 : vocab == 2 ? 1 : 300;
    Bytes pat(size_t(kinds) * R), u(size_t(V) * R); std::vector<float> ps(kinds), us(V);
    for (auto& b : pat) b = uint8_t((rng() & 0x3F) | ((rng() & 1) << 7));
    for (auto& x : ps) x = vocab == 3 && rng() % 3 == 0 ? 0.0f : 0.01f + float(rng() % 17) * 0.002f;
    for (int r = 0; r < V; ++r) { const int k = kinds == V ? r : int(rng() % kinds); std::memcpy(&u[size_t(r) * R], &pat[size_t(k) * R], R); us[r] = ps[k]; }
    PcaDraftHead pca{}; pca.enabled = true; pca.vocab_size = 2 * V; pca.vocab_local = V; pca.vocab_row0 = V; pca.dim = D; pca.rank = R;
    pca.V_r = up(random(size_t(R) * D, 0.05f)); pca.U_r_fp8 = up(u); pca.U_r_scale = up(us);
    // Lanes 2 and 6 are equal and land in different passes of four
    auto h = random(size_t(LANES) * D, 1.0f); const auto h2 = random(size_t(LANES) * D, 1.0f);
    for (int d = 0; d < D; ++d) h[size_t(2) * D + d] = h[size_t(6) * D + d];
    if (vocab == 3) { for (int d = 0; d < D; ++d) h[size_t(5) * D + d] = __float2bfloat16(0.0f); h[size_t(1) * D + 3] = __float2bfloat16(NAN); }
    bf16* dh = up(h);
    LinearWeight w[4];
    for (int m = 0; m < 4; ++m) {
        LinearWeight& W = w[m]; W.N = V; W.K = D;
        if (m == 0) { W.mode = WeightQuantMode::BF16; W.data = up(random(size_t(V) * D, 0.03f)); }
        else if (m == 1) {
            Bytes b(size_t(V) * D), sc(size_t(V) * D / 32); for (auto& x : b) x = uint8_t((rng() % 0x70) | ((rng() & 1) << 7)); for (auto& x : sc) x = uint8_t(118 + rng() % 5);
            W.mode = WeightQuantMode::MXFP8; W.data = up(b); W.scale = up(sc);
        } else if (m == 2) {
            W.mode = WeightQuantMode::FITQ2; W.fitq_code = FitqCode::FQ6; W.fitq_rot_out = 1;
            std::vector<uint32_t> st(W.data_bytes() / 4), si(D / 32); for (auto& x : st) x = rng(); for (auto& x : si) x = rng();
            std::vector<float> sr(V); for (auto& x : sr) x = 0.001f * float(1 + rng() % 9);
            W.data = up(st); W.fitq_sign_in = up(si); W.fitq_s_row = up(sr);
        } else { W = w[2]; W.fitq_u8_shadow = up(Bytes(size_t(V) * D, 0)); launch_fitq_build_fq6_u8_shadow(W, W.fitq_u8_shadow, s); }
    }
    std::vector<DraftLaneDesc> desc(LANES);                       // greedy and sampled lanes, with and without min_p
    for (int i = 0; i < LANES; ++i) desc[i] = i % 4 == 1 ? DraftLaneDesc{-1, i, i, 0, 0.0f, 0.0f, 1, 5ULL + i, 7ULL} : DraftLaneDesc{i, i, i, 0, 0.7f, i % 4 == 2 ? 0.0f : 0.02f, 0, 5ULL + i, 7ULL};
    const DraftLaneDesc* dd = up(desc);

    const int most = tiles * 8;                                   // ids per lane
    const size_t size[OUTS] = {size_t(LANES) * R * 4, size_t(LANES) * most * 4, size_t(LANES) * most * 4, size_t(LANES) * most * sizeof(RdmaSparsePair), size_t(LANES) * 4, size_t(LANES) * 4};
    uint8_t* o[OUTS]; for (int i = 0; i < OUTS; ++i) CK(cudaMalloc(&o[i], size[i]));
    const auto body = [&](int B, int K, const LinearWeight& W) {
        launch_pca_draft_dist_local(dh, B, pca, W, dd, K, reinterpret_cast<float*>(o[0]), reinterpret_cast<int32_t*>(o[1]), reinterpret_cast<float*>(o[2]), reinterpret_cast<RdmaSparsePair*>(o[3]),
                                    reinterpret_cast<int32_t*>(o[4]), reinterpret_cast<int32_t*>(o[5]), s);
        CK(cudaGetLastError());
    };
    const auto wipe = [&] { for (int i = 0; i < OUTS; ++i) CK(cudaMemsetAsync(o[i], 0x5A, size[i], s)); };
    const auto take = [&] { CK(cudaStreamSynchronize(s)); std::vector<Bytes> r; for (int i = 0; i < OUTS; ++i) { r.emplace_back(size[i]); CK(cudaMemcpy(r.back().data(), o[i], size[i], cudaMemcpyDeviceToHost)); } return r; };

    for (int strided = 0; strided < 2; ++strided) for (int rows : {512, 1024}) for (int top : {4, 8}) for (int B : {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16}) {
        if (rows == 1024 && ((tiles & 1) || (B != 5 && B != 8))) continue;      // upstream's larger tiles do not know the knob
        pca.strided_tiles = strided; pca.tile_rows = rows;
        const int K = tiles * top, m = vocab == 0 ? (B + top / 4 + strided) % 4 : int(rng() % 4);
        const bool uses = rows == 512 && B >= 5 && B <= 8;
        std::vector<Bytes> r[3]; unsigned long long launches[3] = {};
        for (int i = 0; i < 3; ++i) {                             // off, on, off
            knob(i & 1); wipe(); if (gpuemu_schedule) gpuemu_schedule();
            body(B, K, w[m]); if (gpuemu_schedule) launches[i] = gpuemu_schedule();
            r[i] = take();
        }
        for (int i = 0; i < OUTS; ++i) { check(OUT[i], r[0][i] != r[1][i]); check(std::string("off again: ") + OUT[i], r[0][i] != r[2][i]); }
        if (gpuemu_schedule) check(uses ? "the knob changes nothing" : "the knob acts where it should not", ((launches[0] != launches[1]) != uses) + (launches[0] != launches[2]));
        // The result itself: every lane has its ids, all of them rows of this half, and nobody writes behind the last lane
        const int n = rows == 512 ? K : V / 1024 * (K >= V / 1024 * 16 ? 16 : 8);
        size_t bad = 0, stray = 0; std::vector<int32_t> id(size_t(B) * n); std::memcpy(id.data(), r[1][1].data(), id.size() * 4);
        for (int32_t x : id) bad += x < 0 || x >= V;
        for (size_t i = size_t(B) * n * 4; i < size[1]; ++i) stray += r[1][1][i] != 0x5A;
        for (size_t i = size_t(B) * R * 4; i < size[0]; ++i) stray += r[1][0][i] != 0x5A;
        check("ids out of range", bad); check("written behind the last lane", stray);
        if (uses && top == 4) {                                   // captured with the knob on, launched twice with the knob off and other input
            knob(1); cudaGraph_t g; cudaGraphExec_t x;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)); body(B, K, w[m]); CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&x, g, 0));
            knob(0); put(dh, h2); wipe(); body(B, K, w[m]); const auto want = take();
            for (int rep = 0; rep < 2; ++rep) { wipe(); CK(cudaGraphLaunch(x, s)); const auto got = take(); for (int i = 0; i < OUTS; ++i) check(std::string("graph: ") + OUT[i], got[i] != want[i]); }
            put(dh, h); CK(cudaGraphExecDestroy(x)); CK(cudaGraphDestroy(g));
        }
        knob(0);
        done("tiles=" + std::to_string(tiles) + " vocabulary=" + VOCAB[vocab] + " strided=" + std::to_string(strided) + " rows=" + std::to_string(rows) + " top=" + std::to_string(top) + " lanes=" + std::to_string(B) + " " + HEAD[m]);
    }
    for (int i = 0; i < OUTS; ++i) CK(cudaFree(o[i]));
}
}  // namespace

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "all"; bool known = only == "all";
    for (const char* v : VOCAB) known |= only == v;
    if (!known) { std::printf("unknown vocabulary %s\n", only.c_str()); return 2; }
    cudaStream_t s; CK(cudaStreamCreate(&s));
    warmup_fitq_workspace();
    for (int tiles : {5, 8}) for (int v = 0; v < 4; ++v) if (only == "all" || only == VOCAB[v]) cases(tiles, v, s);
    std::printf("pca_onepass: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
