// AF_OPTC_TILE, AF_WIN3_PIPE and AF_FFN_PIPE against upstream, bit by bit, on small shapes with tails. For the CPU emulator:
//   EMU_FADD=exact tools/gpuemu/run.sh -t tests/af/optc_tiles.cu -- [tile] [pair] [pipe] [ffnpipe] [small]
// small leaves out the windows with 5,632 columns.
// EMU_FADD=exact because upstream adds the row sums of the second matrix with atomicAdd over the column tiles, in the order of arrival.
// The program sets EMU_GEMM=shape itself: a cuBLAS GEMM may give a row other bits when it gets another number of rows, on hardware it does.
// Order of the streams: EMU_ORDER=1 EMU_FADD=exact tools/gpuemu/run.sh -t tests/af/optc_tiles.cu -- pipe ffnpipe small
#include "af_knobs.h"
#include "af_win3.cuh"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace nc;
namespace nc { void set_fitq_optc_256x128_override(int mode); }
extern "C" __attribute__((weak)) unsigned long long gpuemu_schedule();

namespace {
using bf16 = __nv_bfloat16;
cudaStream_t g_s;
int g_fail = 0, g_done = 0;
bool g_small = false;
std::mt19937 g_rng(7);
std::vector<void*> g_mem;

template <class T> T* dev(size_t n) { T* p = nullptr; NC_CUDA_CHECK(cudaMalloc(&p, n * sizeof(T))); g_mem.push_back(p); return p; }
template <class T> T* up(const std::vector<T>& h) { T* p = dev<T>(h.size()); NC_CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); NC_CUDA_CHECK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
void release() { NC_CUDA_CHECK(cudaStreamSynchronize(g_s)); for (void* p : g_mem) cudaFree(p); g_mem.clear(); }

uint32_t* words(size_t n) { std::vector<uint32_t> h(n); for (auto& v : h) v = g_rng(); return up(h); }
float* floats(size_t n, float a, float b) { std::uniform_real_distribution<float> u(a, b); std::vector<float> h(n); for (auto& v : h) v = u(g_rng); return up(h); }
std::vector<bf16> noise(size_t n, float sd) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<bf16> h(n);
    float table[1021];                                                  // enough different values, and much faster
    for (float& t : table) t = nd(g_rng);
    size_t i = 0;
    for (auto& v : h) { v = __float2bfloat16(table[(i * 7 + (i >> 9) * 13 + (i >> 15)) % 1021]); ++i; }
    return h;
}
LinearWeight fitq(int N, int K, bool shadow) {
    LinearWeight w{};
    w.N = N; w.K = K; w.mode = WeightQuantMode::FITQ2; w.fitq_code = FitqCode::FQ5; w.fitq_rot_out = 128;
    w.data = words(w.data_bytes() / 4);
    const float s = 0.033f / std::sqrt(static_cast<float>(K));
    w.fitq_s_row = floats(N, 0.8f * s, 1.2f * s);
    w.fitq_sign_in = words(K / 32); w.fitq_sign_out = words(N / 32);
    if (shadow) { w.fitq_optc_shadow = dev<uint4>(static_cast<size_t>(N) * K / 16); launch_fitq_expand_optc_s8(w, w.fitq_optc_shadow, g_s); }
    return w;
}
unsigned long long schedule() { return gpuemu_schedule ? gpuemu_schedule() : 0; }

template <class T> void check(const std::string& what, const std::vector<T>& a, const std::vector<T>& b, bool other_kernels) {
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < a.size(); ++i) if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0 && bad++ == 0) first = i;
    const bool ok = bad == 0 && other_kernels;
    ++g_done; g_fail += !ok;
    if (!ok) std::printf("  [FAIL] %s: %zu of %zu values differ, first at %zu%s\n", what.c_str(), bad, a.size(), first, other_kernels ? "" : ", and the wrong kernels ran");
}

// The four scales per load need a depth of a multiple of four blocks, else the launcher leaves that part out: 4 alone is upstream then
bool changes(int mask, int K, unsigned long long before, unsigned long long after) { return !gpuemu_schedule || (before != after) == (mask != 4 || K % 512 == 0); }

const int kMasks[] = {1, 2, 3, 4, 8, 11, 15, 18, 26, 30, 32 + 11, 32 + 26};

void part_tile() {
    const int shapes[][3] = {{256, 128, 128}, {97, 128, 256}, {512, 256, 512}, {643, 256, 384}, {1100, 128, 640}, {1281, 384, 256}, {2100, 128, 1024}};
    for (const auto& sh : shapes) {
        const int M = sh[0], N = sh[1], K = sh[2];
        const LinearWeight W = fitq(N, K, true);
        const uint32_t* aq = words(static_cast<size_t>(M) * K / 4);
        const float *asc = floats(static_cast<size_t>(M) * (K / 128), 0.01f, 0.02f), *asum = floats(M, -3.0f, 3.0f);
        const std::vector<bf16> y0 = noise(static_cast<size_t>(M + 1) * N, 0.4f);
        bf16* y = dev<bf16>(y0.size());
        for (int accum = 0; accum < 2; ++accum) {
            auto run = [&](int mask, unsigned long long& order) {
                NC_CUDA_CHECK(cudaMemcpy(y, y0.data(), y0.size() * 2, cudaMemcpyHostToDevice));
                af_set(AfKnob::AF_OPTC_TILE, mask);
                schedule();
                launch_fitq_linear_prequant(aq, asc, asum, W, nullptr, y, M, accum != 0, g_s);
                NC_CUDA_CHECK(cudaStreamSynchronize(g_s));
                order = schedule();
                return down(reinterpret_cast<uint16_t*>(y), y0.size());
            };
            unsigned long long o0 = 0, o1 = 0;
            const auto ref = run(0, o0);
            const int fail = g_fail;
            for (int mask : kMasks) {
                const auto got = run(mask, o1);
                char t[128]; std::snprintf(t, sizeof t, "projection %d x %d x %d%s, mask %d", M, N, K, accum ? ", adds" : "", mask);
                check(t, ref, got, changes(mask, K, o0, o1));
            }
            if (fail == g_fail) std::printf("  [PASS] projection, %d rows, %d x %d%s\n", M, N, K, accum ? ", adds to the output" : "");
        }
        release();
    }
}

void part_pair() {
    const int shapes[][3] = {{256, 128, 256}, {515, 384, 128}, {643, 256, 512}, {1100, 256, 384}, {2100, 128, 256}};
    for (const auto& sh : shapes) {
        const int M = sh[0], H = sh[1], D = sh[2];
        const LinearWeight W1 = fitq(H, D, true), W2 = fitq(D, H, true);
        const uint32_t* aq = words(static_cast<size_t>(M) * D / 4);
        const float *asc = floats(static_cast<size_t>(M) * (D / 128), 0.02f, 0.05f), *asum = floats(M, -3.0f, 3.0f);
        bf16* y = dev<bf16>(static_cast<size_t>(M) * D);
        auto run = [&](int mask, unsigned long long& order) {
            NC_CUDA_CHECK(cudaMemset(y, 0x5A, static_cast<size_t>(M) * D * 2));
            af_set(AfKnob::AF_OPTC_TILE, mask);
            schedule();
            launch_fitq_ffn_pair_a8_prefill(aq, asc, asum, W1, W2, y, M, 16.0f, g_s);
            NC_CUDA_CHECK(cudaStreamSynchronize(g_s));
            order = schedule();
            return down(reinterpret_cast<uint16_t*>(y), static_cast<size_t>(M) * D);
        };
        unsigned long long o0 = 0, o1 = 0;
        const auto ref = run(0, o0);
        size_t zeros = 0;
        for (uint16_t v : ref) zeros += (v & 0x7fff) == 0;
        if (zeros > ref.size() / 2) { std::printf("  [FAIL] the pair gives mostly zeros, the test proves nothing\n"); ++g_fail; }
        const int fail = g_fail;
        for (int mask : kMasks) {
            const auto got = run(mask, o1);
            char t[128]; std::snprintf(t, sizeof t, "pair %d rows, %d x %d, mask %d", M, H, D, mask);
            check(t, ref, got, !gpuemu_schedule || o0 != o1 || (mask == 4 && D % 512 != 0));
        }
        if (fail == g_fail) std::printf("  [PASS] FFN pair, %d rows, %d x %d\n", M, H, D);
        release();
    }
}

void part_pipe() {
    struct Shape { int rows, D, N, tile, unit, blocks; bool u1, ext, read2, keep; };
    std::vector<Shape> shapes;
    for (int i = 0; i < 16; ++i) shapes.push_back({i & 1 ? 777 : 1300, 256, 128, i & 2 ? 256 : 1024, 512, i & 1 ? 7 : 16, (i & 1) != 0, (i & 2) != 0, (i & 4) != 0, (i & 8) != 0});
    shapes.push_back({4429, 5632, 128, 1024, 1024, 16, true, true, true, false});      // more steps than slots
    shapes.push_back({4429, 5632, 128, 1024, 2048, 24, false, false, true, true});
    shapes.push_back({2700, 256, 128, 2048, 512, 5, true, true, false, false});        // a tile of the BF16 projection over four steps
    shapes.push_back({4700, 256, 128, 1024, 512, 6, false, true, true, false});        // ten steps in eight slots
    cublasLtHandle_t lt = nullptr;
    cublasLtCreate(&lt);
    {   // The proof needs a GEMM that notices how its rows are cut
        const int M = 1024, K = 5632, N = 80;
        LinearWeight w{};
        w.N = N; w.K = K; w.mode = WeightQuantMode::BF16; w.data = up(noise(static_cast<size_t>(N) * K, 0.02f));
        const bf16* x = up(noise(static_cast<size_t>(M) * K, 1.0f));
        bf16 *whole = dev<bf16>(M * N), *halves = dev<bf16>(M * N);
        launch_linear(lt, x, w, whole, nullptr, 0, M, false, g_s);
        for (int m : {0, M / 2}) launch_linear(lt, x + static_cast<size_t>(m) * K, w, halves + m * N, nullptr, 0, M / 2, false, g_s);
        NC_CUDA_CHECK(cudaStreamSynchronize(g_s));
        const auto a = down(reinterpret_cast<uint16_t*>(whole), M * N), b = down(reinterpret_cast<uint16_t*>(halves), M * N);
        size_t bad = 0;
        for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
        std::printf("  a GEMM of %d rows against two of %d: %zu of %zu values differ\n", M, M / 2, bad, a.size());
        if (gpuemu_schedule && bad == 0) { std::printf("  [FAIL] EMU_GEMM=shape has no effect, the test proves nothing about the cuts\n"); ++g_fail; }
        release();
    }
    for (const auto& c : shapes) {
        if (g_small && c.D > 1024) continue;
        const int D = c.D, S = 3, Naux = 80;
        const size_t n = static_cast<size_t>(c.rows) * D;
        const LinearWeight W = fitq(c.N, D, true);
        LinearWeight aux{};
        aux.N = Naux; aux.K = D; aux.mode = WeightQuantMode::BF16; aux.data = up(noise(static_cast<size_t>(Naux) * D, 0.02f));
        const std::vector<bf16> wide0 = noise(n * S, 1.0f);
        const bf16 *u1 = c.u1 ? up(noise(n, 0.5f)) : nullptr, *u2 = up(noise(n, 0.4f)), *ext = c.ext ? up(noise(n, 0.3f)) : nullptr;
        const bf16 *l[6]; for (auto& p : l) p = up(noise(4, 0.7f));
        const bf16 *n1 = up(noise(D, 1.0f)), *n2 = up(noise(D, 1.0f));
        bf16 *wide = dev<bf16>(n * S), *o2 = c.read2 ? dev<bf16>(n) : nullptr, *tile = dev<bf16>(n), *y = dev<bf16>(static_cast<size_t>(c.rows) * c.N), *ya = dev<bf16>(static_cast<size_t>(c.rows) * Naux);
        const AfWin3 a{wide, u1, l[0], l[1], u2, ext, l[2], l[3], 0.1f, l[4], n1, c.read2 ? l[5] : nullptr, c.read2 ? n2 : nullptr, o2, &W, nullptr, y, &aux, ya, tile, c.keep, S, 1e-5f};
        auto run = [&](bool pipe) {
            NC_CUDA_CHECK(cudaMemcpy(wide, wide0.data(), n * S * 2, cudaMemcpyHostToDevice));
            for (bf16* p : {tile, o2}) if (p) NC_CUDA_CHECK(cudaMemset(p, 0x11, n * 2));
            NC_CUDA_CHECK(cudaMemset(y, 0x11, static_cast<size_t>(c.rows) * c.N * 2)); NC_CUDA_CHECK(cudaMemset(ya, 0x11, static_cast<size_t>(c.rows) * Naux * 2));
            af_set(AfKnob::AF_WIN3_PIPE, pipe ? c.blocks : 0);
            af_set(AfKnob::AF_WIN3_ROWS, c.unit);
            const bool took = af_win3_pipe(a, c.rows, c.tile, lt, g_s);
            if (took != pipe) { std::printf("  [FAIL] af_win3_pipe %s\n", took ? "ran although it is off" : "refused"); ++g_fail; }
            if (!took) {                                                // emit_wide_a8_and_mixer() of src/engine.cu
                uint32_t* aq; float *asc, *asum; int big = 0;
                launch_fitq_get_pf_a8_ptrs(g_s, D, c.rows, aq, asc, asum, big);
                const int piece = std::min(c.tile, big);
                for (int m0 = 0; m0 < c.rows; m0 += big) {
                    const int mb = std::min(big, c.rows - m0);
                    for (int k0 = 0; k0 < mb; k0 += piece) {
                        const int kb = std::min(piece, mb - k0);
                        const size_t gr = m0 + k0, gd = gr * D;
                        bf16* o1 = c.keep ? tile + gd : tile;
                        launch_fitq_wide_write_dual_read_rmsnorm_a8(wide + gd * S, u1 ? u1 + gd : nullptr, l[0], l[1], u2 + gd, ext ? ext + gd : nullptr, l[2], l[3], 0.1f, l[4], n1, W.fitq_sign_in,
                            aq + static_cast<size_t>(k0) * (D >> 2), asc + static_cast<size_t>(k0) * (D >> 7), asum + k0, o1, a.rd2, a.n2, o2 ? o2 + gd : nullptr, kb, D, S, 1e-5f, g_s);
                        launch_linear(lt, o1, aux, ya + gr * Naux, nullptr, 0, kb, false, g_s);
                    }
                    launch_fitq_linear_prequant(aq, asc, asum, W, nullptr, y + static_cast<size_t>(m0) * c.N, mb, false, g_s);
                }
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(g_s));                  // the caller's stream alone has to cover everything
            std::vector<std::vector<uint16_t>> r;
            auto add = [&](const bf16* p, size_t m) { r.push_back(down(reinterpret_cast<const uint16_t*>(p), m)); };
            add(wide, n * S); add(y, static_cast<size_t>(c.rows) * c.N); add(ya, static_cast<size_t>(c.rows) * Naux);
            if (o2) add(o2, n);
            if (c.keep) add(tile, n);
            return r;
        };
        const auto ref = run(false), got = run(true);
        const int fail = g_fail;
        const char* names[] = {"wide residual", "projection", "aux", "second read", "tile"};
        char t[160]; std::snprintf(t, sizeof t, "window %d rows, D %d, %d per step, %d blocks, u1 %d ext %d read2 %d keep %d", c.rows, D, c.unit, c.blocks, c.u1, c.ext, c.read2, c.keep);
        for (size_t i = 0; i < ref.size(); ++i) check(std::string(t) + ": " + (i == 3 && !o2 ? "tile" : names[i]), ref[i], got[i], true);
        if (fail == g_fail) std::printf("  [PASS] %s\n", t);
        std::fflush(stdout);
        release();
    }
}
void part_ffnpipe() {
    struct Shape { int rows, D, H, unit, blocks; bool write, shadow; };
    const Shape shapes[] = {{777, 256, 128, 512, 7, true, true}, {1300, 256, 384, 512, 16, false, true}, {1700, 256, 256, 512, 24, true, false}, {1700, 384, 128, 1024, 9, false, false},
                            {4429, 5632, 128, 2048, 16, false, false}};
    for (const auto& c : shapes) {
        if (g_small && c.D > 1024) continue;
        const int D = c.D, S = 3;
        const size_t n = static_cast<size_t>(c.rows) * D, room = 2ULL * D * c.H + 512;
        const LinearWeight W1 = fitq(c.H, D, c.shadow), W2 = fitq(D, c.H, c.shadow);
        const std::vector<bf16> wide0 = noise(n * S, 1.0f);
        const bf16 *u = up(noise(n, 0.5f)), *norm = up(noise(D, 1.0f)), *l[3];
        for (auto& p : l) p = up(noise(4, 0.7f));
        bf16 *wide = dev<bf16>(n * S), *y = dev<bf16>(n);
        uint8_t* scratch = c.shadow ? nullptr : dev<uint8_t>(room);
        auto run = [&](bool pipe, unsigned long long& order) {
            NC_CUDA_CHECK(cudaMemcpy(wide, wide0.data(), n * S * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemset(y, 0x11, n * 2));
            af_set(AfKnob::AF_FFN_PIPE, pipe ? c.blocks : 0);
            af_set(AfKnob::AF_WIN3_ROWS, c.unit);
            schedule();
            launch_fitq_wide_write_read_rmsnorm_ffn_pair(wide, u, l[0], l[1], 0.1f, l[2], norm, S, 1e-5f, W1, W2, y, c.rows, 16.0f, g_s, scratch, c.shadow ? 0 : room, c.write);
            NC_CUDA_CHECK(cudaStreamSynchronize(g_s));
            order = schedule();
            return std::vector<std::vector<uint16_t>>{down(reinterpret_cast<uint16_t*>(wide), n * S), down(reinterpret_cast<uint16_t*>(y), n)};
        };
        unsigned long long o0 = 0, o1 = 0;
        const auto ref = run(false, o0), got = run(true, o1);
        const int fail = g_fail;
        char t[160]; std::snprintf(t, sizeof t, "FFN window %d rows, %d x %d, %d per step, %d blocks, write %d, resident %d", c.rows, c.H, D, c.unit, c.blocks, c.write, c.shadow);
        check(std::string(t) + ": wide residual", ref[0], got[0], !gpuemu_schedule || o0 != o1);
        check(std::string(t) + ": output", ref[1], got[1], true);
        if (fail == g_fail) std::printf("  [PASS] %s\n", t);
        std::fflush(stdout);
        release();
    }
    af_set(AfKnob::AF_FFN_PIPE, 0);
}
} // namespace

int main(int argc, char** argv) {
    setenv("EMU_GEMM", "shape", 1);
    NC_CUDA_CHECK(cudaStreamCreate(&g_s));
    set_fitq_optc_256x128_override(1);
    auto given = [&](const char* p) { for (int i = 1; i < argc; ++i) if (!std::strcmp(argv[i], p)) return true; return false; };
    g_small = given("small");
    auto wanted = [&](const char* p) { return argc < 2 + g_small || given(p); };
    if (wanted("tile")) part_tile();
    if (wanted("pair")) part_pair();
    if (wanted("pipe")) part_pipe();
    if (wanted("ffnpipe")) part_ffnpipe();
    std::printf("%s: %d comparisons, %d failures\n", g_fail || !g_done ? "FAILED" : "all passed", g_done, g_fail);
    return g_fail || !g_done ? 1 : 0;
}
