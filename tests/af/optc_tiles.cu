// AF_OPTC_TILE, AF_WIN3_PIPE and AF_FFN_PIPE against upstream, bit by bit, on small shapes with tails. For the CPU emulator:
//   EMU_FADD=exact tools/gpuemu/run.sh -t tests/af/optc_tiles.cu -- [dense] [tile] [pair] [odd] [pipe] [ffnpipe] [engine] [small]
// dense long also runs one or two output tiles at production chunk lengths with normal dispatch.
// small leaves out the windows with 5,632 columns. odd: few rows, NaN, infinity, no signs. engine: window 3 on two calling streams, where the
// engine itself chooses between the 256x128 and the 128x128 kernel. dense checks full tiles and fallbacks, including one
// production dispatch without an override. The other projection tests force the 256x128 kernel.
// EMU_FADD=exact because upstream adds the row sums of the second matrix with atomicAdd over the column tiles, in the order of arrival.
// The program sets EMU_GEMM=shape itself: a cuBLAS GEMM may give a row other bits when it gets another number of rows, on hardware it does.
// With AF_STRICT_SUMS=1 part pair counts the row sums that no order of the additions gives, as matrix strict does on hardware.
// Order of the streams: EMU_ORDER=1 EMU_FADD=exact tools/gpuemu/run.sh -t tests/af/optc_tiles.cu -- pipe ffnpipe engine small
#include "af_knobs.h"
#include "af_strict_sums.cuh"
#include "af_win3.cuh"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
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
LinearWeight fitq(int N, int K, bool shadow, bool sign_in = true, bool sign_out = true) {
    LinearWeight w{};
    w.N = N; w.K = K; w.mode = WeightQuantMode::FITQ2; w.fitq_code = FitqCode::FQ5; w.fitq_rot_out = 128;
    w.data = words(w.data_bytes() / 4);
    const float s = 0.033f / std::sqrt(static_cast<float>(K));
    w.fitq_s_row = floats(N, 0.8f * s, 1.2f * s);
    w.fitq_sign_in = sign_in ? words(K / 32) : nullptr; w.fitq_sign_out = sign_out ? words(N / 32) : nullptr;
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
    af_set(AfKnob::AF_OPTC_TILE, 0);
}

// AF_DENSE_PF_TURBO vs the original projection. Check the kernel selection too, so a
// passing comparison cannot silently exercise the fallback on both sides in gpuemu.
void part_dense(bool large) {
    struct Case { int M, N, K, tile; bool add, offset, turbo; };
    const Case cases[] = {
        {256, 128, 5632, 0, false, false, true},     // standalone
        {512, 256, 5632, 8, false, false, true},     // D, multiple tiles in both dimensions
        {256, 128, 3584, 8, true, false, true},      // shared width, residual
        {256, 128, 1536, 8, false, false, false},    // latent width
        {257, 128, 3584, 8, false, false, false},    // last stripe
        {511, 128, 5632, 0, true, false, false},
        {256, 128, 768, 8, true, false, false},      // half latent, two scales left
        {256, 128, 5632, 8, false, true, false},     // unaligned scale table
        {512, 5632, 3584, 8, false, false, true},    // production dispatcher and output width
        {26624, 256, 3584, 8, false, false, true},
        {32768, 128, 5632, 8, false, false, true},
        {32767, 128, 5632, 8, false, false, false},
    };
    for (const auto& c : cases) {
        if ((g_small && c.N == 5632) || (!large && c.M > 512)) continue;
        const auto w = fitq(c.N, c.K, true);
        const auto* aq = words(size_t(c.M) * c.K / 4);
        const auto* asc = floats(size_t(c.M) * (c.K / 128) + c.offset, 0.01f, 0.02f) + c.offset;
        const auto* sum = floats(c.M, -3.0f, 3.0f);
        const auto initial = noise(size_t(c.M + 1) * c.N, 0.4f);   // guard row
        auto* y = dev<bf16>(initial.size());
        set_fitq_optc_256x128_override(c.N == 5632 || c.M > 512 ? -1 : 1);
        af_set(AfKnob::AF_OPTC_TILE, c.tile);
        auto run = [&](int on, unsigned long long& order) {
            NC_CUDA_CHECK(cudaMemcpy(y, initial.data(), initial.size() * sizeof(bf16), cudaMemcpyHostToDevice));
            af_set(AfKnob::AF_DENSE_PF_TURBO, on);
            schedule();
            launch_fitq_linear_prequant(aq, asc, sum, w, nullptr, y, c.M, c.add, g_s);
            NC_CUDA_CHECK(cudaStreamSynchronize(g_s));
            order = schedule();
            return down(reinterpret_cast<uint16_t*>(y), initial.size());
        };
        unsigned long long o0, o1;
        const auto ref = run(0, o0);
        const auto got = run(1, o1);
        char label[128];
        std::snprintf(label, sizeof label, "dense %dx%dx%d%s, tile %d, %s", c.M, c.N, c.K, c.add ? " add" : "", c.tile, c.turbo ? "full" : "fallback");
        const int fail = g_fail;
        check(label, ref, got, !gpuemu_schedule || (o0 != o1) == c.turbo);
        if (fail == g_fail) std::printf("  [PASS] %s\n", label);
        release();
    }
    set_fitq_optc_256x128_override(1);
    af_set(AfKnob::AF_DENSE_PF_TURBO, 0);
    af_set(AfKnob::AF_OPTC_TILE, 0);
}

void part_pair() {
    const int shapes[][3] = {{256, 128, 256}, {515, 384, 128}, {643, 256, 512}, {1100, 256, 384}, {2100, 128, 256}};
    for (const auto& sh : shapes) {
        const int M = sh[0], H = sh[1], D = sh[2];
        if (!gpuemu_schedule && H > 256) continue;  // a row sum of three blocks: a GPU adds them in the order of arrival, so upstream differs from itself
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
    af_set(AfKnob::AF_OPTC_TILE, 0);
}

// Few rows, and values that no product should meet: zeros of both signs, denormals, huge numbers, NaN, infinity. The launcher leaves a projection that
// adds to its output without output signs to upstream, so there the schedules are not compared.
void part_odd() {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const float strange[] = {0.0f, -0.0f, 1e-39f, 1e-37f, 3e38f, inf, -inf, nan};
    const auto spoil = [&](float* p, size_t n) {
        std::vector<float> h = down(p, n);
        for (size_t i = 0; i < n / 97 + 3; ++i) h[g_rng() % n] = strange[g_rng() % 8];
        NC_CUDA_CHECK(cudaMemcpy(p, h.data(), n * 4, cudaMemcpyHostToDevice));
    };
    const int fail = g_fail;
    size_t special = 0;
    for (int M : {1, 9, 129, 257}) for (int sign = 0; sign < 2; ++sign) {
        const int H = 256, D = 384;
        const LinearWeight W1 = fitq(H, D, true, sign, sign), W2 = fitq(D, H, true, sign, true);
        const uint32_t* aq = words(static_cast<size_t>(M) * D / 4);
        float *asc = floats(static_cast<size_t>(M) * (D / 128), 0.02f, 0.05f), *asum = floats(M, -3.0f, 3.0f);
        spoil(asc, static_cast<size_t>(M) * (D / 128)); if (M > 9) spoil(asum, M);
        const size_t n = static_cast<size_t>(M) * D;
        bf16* y = dev<bf16>(n);
        for (int kind = 0; kind < 3; ++kind) {                              // projection, projection that adds, FFN pair
            const auto run = [&](int mask) {
                NC_CUDA_CHECK(cudaMemset(y, 0x3C, n * 2));
                af_set(AfKnob::AF_OPTC_TILE, mask);
                if (kind == 2) launch_fitq_ffn_pair_a8_prefill(aq, asc, asum, W1, W2, y, M, 16.0f, g_s);
                else           launch_fitq_linear_prequant(aq, asc, asum, W1, nullptr, y, M, kind == 1, g_s);
                NC_CUDA_CHECK(cudaStreamSynchronize(g_s));
                return down(reinterpret_cast<uint16_t*>(y), n);
            };
            const auto ref = run(0);
            for (uint16_t v : ref) special += (v & 0x7f80) == 0x7f80;
            for (int mask : {8, 11, 26}) {
                char t[128]; std::snprintf(t, sizeof t, "strange values, %d rows, %s, signs %d, mask %d", M, kind == 2 ? "pair" : kind ? "adds" : "projection", sign, mask);
                check(t, ref, run(mask), true);
            }
        }
        release();
    }
    if (special == 0) { std::printf("  [FAIL] no output is NaN or infinite, the test proves nothing about them\n"); ++g_fail; }
    if (fail == g_fail) std::printf("  [PASS] 1 to 257 rows with strange values, %zu outputs are NaN or infinite\n", special);
    af_set(AfKnob::AF_OPTC_TILE, 0);
}

// emit_wide_a8_and_mixer() of src/engine.cu without the hook
void upstream_window(const AfWin3& a, int rows, int max_tile, cublasLtHandle_t lt, cudaStream_t st) {
    const LinearWeight& W = *a.main;
    const int D = W.K;
    uint32_t* aq; float *asc, *asum; int big = 0;
    launch_fitq_get_pf_a8_ptrs(st, D, rows, aq, asc, asum, big);
    const int piece = std::min(max_tile, big);
    for (int m0 = 0; m0 < rows; m0 += big) {
        const int mb = std::min(big, rows - m0);
        for (int k0 = 0; k0 < mb; k0 += piece) {
            const int kb = std::min(piece, mb - k0);
            const size_t gr = m0 + k0, gd = gr * D;
            bf16* o1 = a.keep_rows ? a.tile + gd : a.tile;
            launch_fitq_wide_write_dual_read_rmsnorm_a8(a.wide + gd * a.streams, a.u1 ? a.u1 + gd : nullptr, a.w1, a.ret1, a.u2 + gd, a.ext ? a.ext + gd : nullptr, a.w2, a.ret2, a.forget,
                a.rd1, a.n1, W.fitq_sign_in, aq + static_cast<size_t>(k0) * (D >> 2), asc + static_cast<size_t>(k0) * (D >> 7), asum + k0, o1, a.rd2, a.n2, a.o2 ? a.o2 + gd : nullptr,
                kb, D, a.streams, a.eps, st);
            launch_linear(lt, o1, *a.aux, a.y_aux + gr * a.aux->N, nullptr, 0, kb, false, st);
        }
        launch_fitq_linear_prequant(aq, asc, asum, W, nullptr, a.y_main + static_cast<size_t>(m0) * W.N, mb, false, st);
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
        auto run = [&](bool pipe, int mask) {
            af_set(AfKnob::AF_OPTC_TILE, mask);
            NC_CUDA_CHECK(cudaMemcpy(wide, wide0.data(), n * S * 2, cudaMemcpyHostToDevice));
            for (bf16* p : {tile, o2}) if (p) NC_CUDA_CHECK(cudaMemset(p, 0x11, n * 2));
            NC_CUDA_CHECK(cudaMemset(y, 0x11, static_cast<size_t>(c.rows) * c.N * 2)); NC_CUDA_CHECK(cudaMemset(ya, 0x11, static_cast<size_t>(c.rows) * Naux * 2));
            af_set(AfKnob::AF_WIN3_PIPE, pipe ? c.blocks : 0);
            af_set(AfKnob::AF_WIN3_ROWS, c.unit);
            const bool took = af_win3_pipe(a, c.rows, c.tile, lt, g_s);
            if (took != pipe) { std::printf("  [FAIL] af_win3_pipe %s\n", took ? "ran although it is off" : "refused"); ++g_fail; }
            if (!took) upstream_window(a, c.rows, c.tile, lt, g_s);
            NC_CUDA_CHECK(cudaStreamSynchronize(g_s));                  // the caller's stream alone has to cover everything
            std::vector<std::vector<uint16_t>> r;
            auto add = [&](const bf16* p, size_t m) { r.push_back(down(reinterpret_cast<const uint16_t*>(p), m)); };
            add(wide, n * S); add(y, static_cast<size_t>(c.rows) * c.N); add(ya, static_cast<size_t>(c.rows) * Naux);
            if (o2) add(o2, n);
            if (c.keep) add(tile, n);
            return r;
        };
        const auto ref = run(false, 0);
        const int fail = g_fail;
        const char* names[] = {"wide residual", "projection", "aux", "second read", "tile"};
        char t[160]; std::snprintf(t, sizeof t, "window %d rows, D %d, %d per step, %d blocks, u1 %d ext %d read2 %d keep %d", c.rows, D, c.unit, c.blocks, c.u1, c.ext, c.read2, c.keep);
        for (int mask : {0, 8}) {                                           // 8 is the value of preset max
            if (mask == 0 && D > 1024) continue;
            const auto got = run(true, mask);
            for (size_t i = 0; i < ref.size(); ++i) check(std::string(t) + ", tile " + std::to_string(mask) + ": " + (i == 3 && !o2 ? "tile" : names[i]), ref[i], got[i], true);
        }
        if (fail == g_fail) std::printf("  [PASS] %s\n", t);
        std::fflush(stdout);
        release();
    }
    af_set(AfKnob::AF_WIN3_PIPE, 0); af_set(AfKnob::AF_OPTC_TILE, 0);
}
void part_ffnpipe() {
    struct Shape { int rows, D, H, unit, blocks; bool write, shadow; };
    const Shape shapes[] = {{777, 256, 128, 512, 7, true, true}, {1300, 256, 384, 512, 16, false, true}, {1700, 256, 256, 512, 24, true, false}, {1700, 384, 128, 1024, 9, false, false},
                            {4429, 5632, 128, 2048, 16, false, false}};
    for (const auto& c : shapes) {
        if (g_small && c.D > 1024) continue;
        if (!gpuemu_schedule && c.H > 256) continue;  // see part_pair
        const int D = c.D, S = 3;
        const size_t n = static_cast<size_t>(c.rows) * D, room = 2ULL * D * c.H + 512;
        const LinearWeight W1 = fitq(c.H, D, c.shadow), W2 = fitq(D, c.H, c.shadow);
        const std::vector<bf16> wide0 = noise(n * S, 1.0f);
        const bf16 *u = up(noise(n, 0.5f)), *norm = up(noise(D, 1.0f)), *l[3];
        for (auto& p : l) p = up(noise(4, 0.7f));
        bf16 *wide = dev<bf16>(n * S), *y = dev<bf16>(n);
        uint8_t* scratch = c.shadow ? nullptr : dev<uint8_t>(room);
        auto run = [&](bool pipe, int mask, unsigned long long& order) {
            af_set(AfKnob::AF_OPTC_TILE, mask);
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
        const auto ref = run(false, 0, o0);
        const int fail = g_fail;
        char t[160]; std::snprintf(t, sizeof t, "FFN window %d rows, %d x %d, %d per step, %d blocks, write %d, resident %d", c.rows, c.H, D, c.unit, c.blocks, c.write, c.shadow);
        for (int mask : {0, 8}) {
            if (mask == 0 && D > 1024) continue;
            const auto got = run(true, mask, o1);
            check(std::string(t) + ", tile " + std::to_string(mask) + ": wide residual", ref[0], got[0], !gpuemu_schedule || o0 != o1);
            check(std::string(t) + ", tile " + std::to_string(mask) + ": output", ref[1], got[1], true);
        }
        if (fail == g_fail) std::printf("  [PASS] %s\n", t);
        std::fflush(stdout);
        release();
    }
    af_set(AfKnob::AF_FFN_PIPE, 0); af_set(AfKnob::AF_OPTC_TILE, 0);
}

// Window 3 as the engine runs it. rdma brings the rows in stripes. moe takes all of them (AF_AR_TRAIN), or the first one and main the rest. Two chunks
// run one after the other through the same buffers, and at the end main reads what the next mixer reads and overwrites what is free by then. The
// engine chooses the kernel by rows and columns: a stretch that upstream multiplies with the 256x128 kernel can fall into steps for the 128x128 kernel.
void part_engine() {
    struct Shape { int rows, N, unit, blocks; bool gdp; std::vector<int> ends; bool rest_on_main; const char* note; };
    const std::vector<Shape> shapes = {
        {1537, 3840, 512, 6, true, {512, 1537}, true, "moe leaves its 512 rows alone, main has three steps"},
        {4097, 3840, 512, 8, true, {2048, 4097}, true, "256x128 in one piece, 128x128 in steps, on both streams"},
        {3073, 4608, 1024, 12, false, {3073}, false, "256x128 in steps of 1,024, the last one has one row"},
        {1536, 4608, 1024, 12, false, {1536}, false, "256x128 in one piece, 128x128 in two steps of 768"},
        {5121, 3840, 1024, 12, true, {2048, 4096, 5121}, false, "stripes of the train"},
    };
    cudaStream_t rdma, moe, mn;
    for (auto* s : {&rdma, &moe, &mn}) NC_CUDA_CHECK(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
    cudaEvent_t ready, done, came[4];
    for (auto* e : {&ready, &done, &came[0], &came[1], &came[2], &came[3]}) NC_CUDA_CHECK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    cublasLtHandle_t lt = nullptr;
    cublasLtCreate(&lt);
    set_fitq_optc_256x128_override(-1);
    for (const auto& c : shapes) {
        const int D = 256, S = 3, Naux = 80;
        const size_t n = static_cast<size_t>(c.rows) * D, out = static_cast<size_t>(c.rows) * c.N;
        const LinearWeight W = fitq(c.N, D, true);
        LinearWeight aux{};
        aux.N = Naux; aux.K = D; aux.mode = WeightQuantMode::BF16; aux.data = up(noise(static_cast<size_t>(Naux) * D, 0.02f));
        const std::vector<bf16> wide0 = noise(n * S, 1.0f);
        const bf16 *u1 = up(noise(n, 0.5f)), *sent = up(noise(n, 0.4f)), *ext = up(noise(n, 0.3f)), *n1 = up(noise(D, 1.0f)), *n2 = up(noise(D, 1.0f)), *l[6];
        for (auto& p : l) p = up(noise(4, 0.7f));
        bf16 *wide = dev<bf16>(n * S), *o2 = dev<bf16>(n), *tile = dev<bf16>(n), *u2 = dev<bf16>(n), *y = dev<bf16>(out), *ya = dev<bf16>(static_cast<size_t>(c.rows) * Naux), *mixer = dev<bf16>(out);
        const auto run = [&](bool pipe, int mask, unsigned long long& order) {
            NC_CUDA_CHECK(cudaMemcpy(wide, wide0.data(), n * S * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemset(u2, 0x11, n * 2)); NC_CUDA_CHECK(cudaMemset(y, 0x11, out * 2));
            af_set(AfKnob::AF_OPTC_TILE, mask); af_set(AfKnob::AF_WIN3_PIPE, pipe ? c.blocks : 0); af_set(AfKnob::AF_WIN3_ROWS, c.unit);
            schedule();
            int took = 0, longer = 0;
            for (int chunk = 0; chunk < 2; ++chunk) {
                NC_CUDA_CHECK(cudaEventRecord(ready, mn));
                for (cudaStream_t s : {rdma, moe}) NC_CUDA_CHECK(cudaStreamWaitEvent(s, ready, 0));
                for (size_t k = 0, r0 = 0; k < c.ends.size(); r0 = c.ends[k++]) {
                    NC_CUDA_CHECK(cudaMemcpyAsync(u2 + r0 * D, sent + r0 * D, (c.ends[k] - r0) * D * 2, cudaMemcpyDeviceToDevice, rdma));
                    NC_CUDA_CHECK(cudaEventRecord(came[k], rdma));
                }
                for (size_t k = 0, r0 = 0; k < c.ends.size(); r0 = c.ends[k++]) {
                    const bool on_main = c.rest_on_main && k == 1;
                    const cudaStream_t st = on_main ? mn : moe;
                    const size_t o = r0 * D;
                    const int rows = c.ends[k] - static_cast<int>(r0);
                    NC_CUDA_CHECK(cudaStreamWaitEvent(st, came[k], 0));
                    if (on_main) { NC_CUDA_CHECK(cudaEventRecord(done, moe)); NC_CUDA_CHECK(cudaStreamWaitEvent(mn, done, 0)); }
                    const AfWin3 a{wide + o * S, u1 + o, l[0], l[1], u2 + o, ext + o, l[2], l[3], 0.1f, l[4], n1, l[5], n2, o2 + o, &W, nullptr, y + r0 * c.N, &aux, ya + r0 * Naux,
                                   c.gdp && !on_main ? tile : tile + o, !c.gdp, S, 1e-5f};
                    longer += rows > c.unit;
                    if (af_win3_pipe(a, rows, 1024, lt, st)) ++took; else upstream_window(a, rows, 1024, lt, st);
                }
                if (!c.rest_on_main) { NC_CUDA_CHECK(cudaEventRecord(done, moe)); NC_CUDA_CHECK(cudaStreamWaitEvent(mn, done, 0)); }
                NC_CUDA_CHECK(cudaMemcpyAsync(mixer, y, out * 2, cudaMemcpyDeviceToDevice, mn));
                NC_CUDA_CHECK(cudaMemsetAsync(tile, chunk, n * 2, mn));
                if (chunk == 0) NC_CUDA_CHECK(cudaMemsetAsync(u2, 0x22, n * 2, mn));
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(mn));                       // main alone has to cover everything
            order = schedule();
            if (took != (pipe ? longer : 0)) { std::printf("  [FAIL] the pipeline ran %d times of %d\n", took, pipe ? longer : 0); ++g_fail; }
            std::vector<std::vector<uint16_t>> r;
            const std::pair<const bf16*, size_t> results[] = {{wide, n * S}, {mixer, out}, {ya, static_cast<size_t>(c.rows) * Naux}, {o2, n}};
            for (const auto& [p, m] : results) r.push_back(down(reinterpret_cast<const uint16_t*>(p), m));
            return r;
        };
        unsigned long long o0 = 0, o1 = 0;
        const auto ref = run(false, 0, o0);
        const int fail = g_fail;
        const char* names[] = {"wide residual", "projection", "aux", "second read"};
        const std::pair<bool, int> arms[] = {{false, 8}, {true, 0}, {true, 8}};
        for (const auto& [pipe, mask] : arms) {
            const auto got = run(pipe, mask, o1);
            for (size_t i = 0; i < ref.size(); ++i)
                check("engine, " + std::to_string(c.rows) + " rows, N " + std::to_string(c.N) + ", pipe " + std::to_string(pipe) + ", tile " + std::to_string(mask) + ": " + names[i],
                      ref[i], got[i], !gpuemu_schedule || o0 != o1 || !pipe);
        }
        if (fail == g_fail) std::printf("  [PASS] engine, %d rows, N %d, %d per step: %s\n", c.rows, c.N, c.unit, c.note);
        std::fflush(stdout);
        for (cudaStream_t s : {rdma, moe}) NC_CUDA_CHECK(cudaStreamSynchronize(s));
        release();
    }
    set_fitq_optc_256x128_override(1);
    af_set(AfKnob::AF_WIN3_PIPE, 0); af_set(AfKnob::AF_OPTC_TILE, 0);
}
} // namespace

int main(int argc, char** argv) {
    setenv("EMU_GEMM", "shape", 1);
    NC_CUDA_CHECK(cudaStreamCreate(&g_s));
    set_fitq_optc_256x128_override(1);
    auto given = [&](const char* p) { for (int i = 1; i < argc; ++i) if (!std::strcmp(argv[i], p)) return true; return false; };
    g_small = given("small");
    auto wanted = [&](const char* p) { return argc < 2 + g_small || given(p); };
    if (wanted("dense")) part_dense(given("long"));
    if (wanted("tile")) part_tile();
    if (wanted("pair")) part_pair();
    if (wanted("odd")) part_odd();
    if (wanted("pipe")) part_pipe();
    if (wanted("ffnpipe")) part_ffnpipe();
    if (wanted("engine")) part_engine();
    if (af_strict() && af_strict_stats().sums != 0) { std::printf("  [FAIL] AF_STRICT_SUMS=1 found %u row sums that no order of the additions gives\n", af_strict_stats().sums); ++g_fail; }
    std::printf("%s: %d comparisons, %d failures\n", g_fail || !g_done ? "FAILED" : "all passed", g_done, g_fail);
    return g_fail || !g_done ? 1 : 0;
}
