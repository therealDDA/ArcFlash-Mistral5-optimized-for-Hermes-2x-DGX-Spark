// AF_GDP_SCAN_V32: the GDP scan with 32 value columns per block against the kernel with 16, byte by byte.
//   kernel    both kernels on the same random slab: 10, 20 and 24 heads, all three layouts of U_bar, whole and cut chunks. Output rows, state and
//             the bytes around them. The engine only launches layout 1
//   launcher  launch_gdp_fused_conv_wy with the knob off, on, off and on in one process: prompts around chunk and macro edges, macro sizes,
//             persistent L2, AF_GDP_PIPE2, two calls that hand over the state. The knob has to change the launches and nothing else.
//             Runs first: the section kernel raises the shared memory limit of the new kernels itself and would hide a launcher that forgets it
//   tools/gpuemu/run.sh -t tests/af/gdp_scan.cu [-- all|kernel|launcher [quick]]     quick: 10 heads for the kernels and one case per launch site
//   make TARGET=spark build/af/gdp_scan && build/af/gdp_scan
// The kernels have no external name, so this program compiles its own copy of the source file. tests/af/kern_mutants.py puts mistakes into that copy.
#include "nc_kernels.cuh"
#include "af_gdp_wy3.cuh"
#include "af_knobs.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#ifndef AF_GDP_SOURCE
#define AF_GDP_SOURCE "../../src/kernels/gdp_kernels.cu"
#endif
namespace nc_copy { using namespace ::nc; }
#define nc nc_copy
#include AF_GDP_SOURCE
#undef nc

extern "C" __attribute__((weak)) unsigned long long gpuemu_schedule();

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(3); } } while (0)

namespace {
using bf16 = __nv_bfloat16;
int g_checks = 0, g_fail = 0;
void check(const std::string& n, size_t bad) {
    g_checks++; if (bad) g_fail++;
    std::printf("  [%s] %s (%zu)\n", bad ? "FAIL" : "PASS", n.c_str(), bad);
}
template <class T> T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
// The end of a copy from pageable memory may still be on its way when cudaMemcpy returns, and nothing orders the default stream against the non-blocking
// stream of the kernels. So wait for it, and clear in the stream of the kernels
template <class T> void put(T* p, const std::vector<T>& v) { CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); CK(cudaStreamSynchronize(nullptr)); }
template <class T> T* up(const std::vector<T>& v) { T* p = dev<T>(v.size()); put(p, v); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
template <class T> size_t differ(const std::vector<T>& a, const std::vector<T>& b) {
    size_t n = a.size() != b.size();
    for (size_t i = 0; i < a.size() && i < b.size(); i++) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}
std::vector<float> rnd(size_t n, int seed, float sd) { std::mt19937 g(seed); std::normal_distribution<float> d(0, sd); std::vector<float> v(n); for (auto& x : v) x = d(g); return v; }
std::vector<bf16> rnd16(size_t n, int seed, float sd) { std::mt19937 g(seed); std::normal_distribution<float> d(0, sd); std::vector<bf16> v(n); for (auto& x : v) x = __float2bfloat16(d(g)); return v; }
constexpr int V = 64, K = 128, M = 48, B = 16, PAD = 2;      // PAD: rows in front of and behind the output that nobody may touch

// ---------------------------------------------------------------------------------------------------------------------
template <int MODE, int H> void kernel_case(cudaStream_t s) {
    using namespace nc_copy;
    constexpr int NC = 8, ROW = H * V;
    const size_t c = size_t(H) * NC;
    auto *W = up(rnd(c * M * K, 1, 0.2f)), *Ke = up(rnd(c * K * M, 2, 0.2f)), *U = up(rnd(c * V * M, 3, 0.5f)), *Q = up(rnd(c * B * K, 4, 0.3f)), *A = up(rnd(c * B * M, 5, 0.3f));
    auto hg = rnd(c, 6, 0.05f); for (auto& x : hg) x = 0.85f + x;
    auto* g = up(hg);
    const auto st0 = rnd(size_t(H + 2) * V * K, 7, 0.5f);     // one head in front and one behind
    auto* st = dev<float>(st0.size());
    CK(cudaFuncSetAttribute(gdp_wy_scan_chunk16_v32_8w_kernel<MODE, H>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(GdpScanV32Smem))));
    struct C { int nc, T; };
    for (C k : std::vector<C>{{1, 1}, {1, 15}, {1, 16}, {2, 17}, {3, 40}, {4, 63}, {4, 64}, {8, 121}}) {
        const size_t n = size_t(k.nc * B + 2 * PAD) * ROW;
        auto* out = dev<bf16>(n);
        std::vector<bf16> o[2]; std::vector<float> z[2];
        for (int v32 = 0; v32 < 2; v32++) {
            CK(cudaMemsetAsync(out, 0x5A, n * 2, s)); put(st, st0);
            float* state = st + size_t(V) * K; bf16* rows = out + size_t(PAD) * ROW;
            if (v32) gdp_wy_scan_chunk16_v32_8w_kernel<MODE, H><<<dim3(H, 2), 256, sizeof(GdpScanV32Smem), s>>>(W, Ke, U, Q, A, g, state, rows, k.T, k.nc);
            else     gdp_wy_scan_chunk16_8w_kernel<MODE, H><<<dim3(H, 4), 256, 0, s>>>(W, Ke, U, Q, A, g, state, rows, k.T, k.nc);
            CK(cudaGetLastError()); CK(cudaStreamSynchronize(s));
            o[v32] = down(out, n); z[v32] = down(st, st0.size());
        }
        // The reference itself: T rows written, the rest untouched, every number of the state new and finite
        size_t lazy = 0;
        for (size_t i = 0; i < n; i++) { uint16_t u; std::memcpy(&u, &o[0][i], 2); const int r = int(i / ROW) - PAD; lazy += (r >= 0 && r < k.T) ? !std::isfinite(__bfloat162float(o[0][i])) : u != 0x5A5A; }
        for (size_t i = 0; i < st0.size(); i++) { const size_t h = i / (V * K); lazy += (h >= 1 && h <= size_t(H)) ? !std::isfinite(z[0][i]) || z[0][i] == st0[i] : z[0][i] != st0[i]; }
        const std::string n0 = "kernel heads=" + std::to_string(H) + " layout=" + std::to_string(MODE) + " chunks=" + std::to_string(k.nc) + " T=" + std::to_string(k.T);
        check(n0 + " reference", lazy > size_t(H) * V * K / 1000 ? lazy : 0);      // a state number may stay the same by chance
        check(n0 + " output", differ(o[0], o[1])); check(n0 + " state", differ(z[0], z[1]));
        CK(cudaFree(out));
    }
    for (auto* p : {W, Ke, U, Q, A, g, st}) CK(cudaFree(p));
}

// ---------------------------------------------------------------------------------------------------------------------
void launcher(cudaStream_t s, bool quick) {
    struct C { int heads, T, macro, persist, pipe2; };
    std::vector<C> cases = {
        {20, 32, 0, 0, 0}, {20, 33, 0, 0, 0}, {20, 63, 0, 0, 0}, {20, 64, 0, 0, 0}, {20, 65, 0, 0, 0}, {20, 200, 0, 0, 0}, {20, 257, 0, 0, 0},      // this model on two ranks, macro of 64 rows
        {20, 47, 1, 0, 0}, {20, 100, 3, 0, 0}, {20, 300, 9, 0, 0},                                                                                  // 9 is the most that 20 heads can have
        {20, 300, 4, 1, 0}, {20, 300, 0, 1, 0},                                                                                                     // persistent L2, macro chosen by hand and by the launcher
        {20, 256, 0, 0, 1}, {20, 385, 0, 0, 1},                                                                                                     // two banks, even and odd number of macros
        {10, 33, 0, 0, 0}, {10, 128, 0, 0, 0}, {10, 200, 0, 0, 0}, {10, 100, 3, 0, 0}, {10, 300, 0, 1, 0},
        {24, 33, 0, 0, 0}, {24, 130, 0, 0, 0}, {24, 100, 3, 0, 0}, {24, 300, 0, 1, 0},
    };
    if (quick) cases = {{20, 65, 0, 0, 0}, {20, 256, 0, 0, 1}, {10, 33, 0, 0, 0}, {24, 33, 0, 0, 0}};
    for (auto& c : cases) {
        const int CD = c.heads * 704, STRIDE = CD + 64, ROW = c.heads * V;
        auto *cw = up(rnd16(size_t(CD) * 4, 2, 0.3f)), *A = up(rnd16(c.heads, 5, 0.3f)), *dt = up(rnd16(c.heads, 6, 0.2f));
        const auto cs0 = rnd16(size_t(CD) * 3, 3, 0.3f); const auto st0 = rnd(size_t(c.heads) * V * K, 7, 0.1f);
        auto* cs = dev<bf16>(cs0.size()); auto* st = dev<float>(st0.size());
        // 8 rows more: the prep kernel loads the three rows before the second half of its last chunk even when T ends earlier
        auto *q = up(rnd16(size_t(c.T + 8) * STRIDE, c.T, 0.5f)), *db = up(rnd16(size_t(c.T + 8) * c.heads * 4, c.T + 1, 0.5f));
        const size_t n = size_t(c.T + 2 * PAD) * ROW;
        auto* out = dev<bf16>(n);
        std::vector<bf16> o[4], w[4]; std::vector<float> z[4]; unsigned long long sched[4] = {};
        nc::af_set(nc::AfKnob::AF_GDP_PIPE2, c.pipe2);
        for (int i = 0; i < 4; i++) {
            nc::af_set(nc::AfKnob::AF_GDP_SCAN_V32, i & 1);
            CK(cudaMemsetAsync(out, 0x5A, n * 2, s)); put(cs, cs0); put(st, st0);
            if (gpuemu_schedule) gpuemu_schedule();
            for (int rep = 0; rep < 2; rep++)                        // the state carries over, the slab is used again at once
                nc_copy::launch_gdp_fused_conv_wy(q, STRIDE, cw, cs, db, A, dt, st, out + size_t(PAD) * ROW, c.T, s, c.macro, c.persist, c.heads, -10.0f);
            CK(cudaGetLastError());
            if (gpuemu_schedule) sched[i] = gpuemu_schedule();
            CK(cudaStreamSynchronize(s));
            o[i] = down(out, n); w[i] = down(cs, cs0.size()); z[i] = down(st, st0.size());
        }
        const std::string n0 = "launcher heads=" + std::to_string(c.heads) + " T=" + std::to_string(c.T) + " macro=" + std::to_string(c.macro) + (c.persist ? " persist" : "") + (c.pipe2 ? " pipe2" : "");
        size_t lazy = 0; for (auto x : o[0]) lazy += !std::isfinite(__bfloat162float(x)); for (auto x : z[0]) lazy += !std::isfinite(x);
        check(n0 + " finite", lazy);
        check(n0 + " output", differ(o[0], o[1]) + differ(o[0], o[2]) + differ(o[0], o[3]));
        check(n0 + " states", differ(z[0], z[1]) + differ(z[0], z[2]) + differ(z[0], z[3]) + differ(w[0], w[1]) + differ(w[0], w[2]) + differ(w[0], w[3]));
        if (gpuemu_schedule) check(n0 + " knob picks the kernel", (sched[0] != sched[2]) + (sched[1] != sched[3]) + (sched[0] == sched[1]));
        nc::af_set(nc::AfKnob::AF_GDP_SCAN_V32, 0); nc::af_set(nc::AfKnob::AF_GDP_PIPE2, 0);
        for (void* p : {(void*)cw, (void*)A, (void*)dt, (void*)cs, (void*)st, (void*)q, (void*)db, (void*)out}) CK(cudaFree(p));
    }
}
}  // namespace

int main(int argc, char** argv) {
    const std::string w = argc > 1 ? argv[1] : "all"; const bool quick = argc > 2 && std::string(argv[2]) == "quick";
    if (w != "all" && w != "kernel" && w != "launcher") { std::printf("unknown section %s\n", w.c_str()); return 2; }
    // The limit of the GPU for one block. The emulator accepts more, so look at the number itself: 99 KiB on GB10 (compute capability 12.1)
    check("shared memory of a block, " + std::to_string(sizeof(nc_copy::GdpScanV32Smem)) + " B", sizeof(nc_copy::GdpScanV32Smem) > 99 * 1024);
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    if (w != "kernel") launcher(s, quick);
    if (w != "launcher") {
        kernel_case<1, 10>(s); kernel_case<0, 10>(s); kernel_case<2, 10>(s);
        if (!quick) {
            kernel_case<1, 20>(s); kernel_case<1, 24>(s);
            kernel_case<0, 20>(s); kernel_case<0, 24>(s);
            kernel_case<2, 20>(s); kernel_case<2, 24>(s);
        }
    }
    std::printf("gdp_scan: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
