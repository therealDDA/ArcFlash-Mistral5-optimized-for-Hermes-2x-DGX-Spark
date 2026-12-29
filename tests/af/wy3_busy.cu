// AF_GDP_WY3 beside other streams: does the launch with waiting blocks (mode 3) always end, are the bits right, and what does it cost the others?
// `make TARGET=spark build/af/wy3_busy`, then with the engine off: build/af/wy3_busy [--rows 16384] [--reps 5] [--limit 20]
// Neighbours, each on a stream of its own:
//   before  blocks that fill 40 SMs for 4 ms are running when GDP starts, so at most 16 of its 96 blocks fit at first (needed: 21)
//   after   GDP has just been submitted when 8 launches that fill all 48 SMs (0.5 ms) follow on a stream of the same priority
//   gang    behind 48 SM owners, a launch of 64 blocks that wait for each other (32 SMs needed) competes with GDP. They give up after 500 ms,
//           so two half resident launches that block each other show up as a time above 500 ms and not as a dead GPU
//   chain   16 x (64 blocks of 20 us, one warp that waits 10 us, 64 blocks of 20 us), one after the other: the shape of the shortcut all-gather.
//           The column "neighbour ms" says how long it takes beside GDP
// --starve 1 does only this: 38 of 48 SMs are taken for 15 s, so 20 blocks of a mode 3 launch fit and it needs 21. It has to stop with a CUDA error
//           after 10 s. Leaves a line about the trap in the kernel log of the machine.
// Exit code 0: all ended with the bits of the parent. 1: other bits, or a CUDA error, which a mode 3 launch raises after 10 s without progress.
// 3: a launch did not end within --limit seconds.
#include "af_knobs.h"
#include "nc_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace nc;
using bf16 = __nv_bfloat16;
namespace {
constexpr int H = 20, CONV = H * 704, QKVG = CONV + H * 64, OUT = H * 64, DB = H * 4;
// Two blocks with 48 KB each fill an SM of a GB10. Not one block with 99 KB: on a GB10 a GDP launch beside such holders ended only after them and never
// ran into the limit of its waits, so it seems to start when they are gone and is not starved.
constexpr int HALF_SM = 48 * 1024;

__device__ __forceinline__ uint64_t now_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void hold_kernel(uint64_t ns) { const uint64_t t0 = now_ns(); while (now_ns() - t0 < ns) asm volatile("nanosleep.u32 100;"); }
__global__ void gang_kernel(uint32_t* arrived, uint32_t* gave_up) {
    if (threadIdx.x == 0) {
        atomicAdd(arrived, 1u);
        const uint64_t t0 = now_ns(); uint32_t v;
        for (;;) {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(arrived) : "memory");
            if (v >= gridDim.x) break;
            if (now_ns() - t0 > 500000000ull) { atomicAdd(gave_up, 1u); break; }
        }
    }
    __syncthreads();
}
bf16* normal(std::mt19937& g, size_t n, float sd, float mean = 0.0f) {
    std::normal_distribution<float> d(mean, sd);
    std::vector<bf16> base(65521), h(n);
    for (auto& x : base) x = __float2bfloat16(d(g));
    for (size_t i = 0; i < n; ++i) h[i] = base[(i * 7919 + i / 65521) % base.size()];
    bf16* p = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&p, n * 2)); NC_CUDA_CHECK(cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice));
    return p;
}
double g_limit = 20.0;
void wait_or_die(cudaEvent_t e, const std::string& what) {
    const auto t0 = std::chrono::steady_clock::now();
    while (cudaEventQuery(e) == cudaErrorNotReady) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > g_limit) {
            std::printf("HANG  %s did not end within %.0f s\n", what.c_str(), g_limit); std::fflush(stdout); _exit(3);
        }
        usleep(20);
    }
    NC_CUDA_CHECK(cudaEventQuery(e));
}
}

int main(int argc, char** argv) {
    int T = 16384, reps = 5, starve = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--rows") T = std::atoi(argv[i + 1]); else if (a == "--reps") reps = std::atoi(argv[i + 1]); else if (a == "--limit") g_limit = std::atof(argv[i + 1]); else if (a == "--starve") starve = std::atoi(argv[i + 1]); else return 2;
    }
    int least = 0, greatest = 0; NC_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    cudaStream_t s, n; NC_CUDA_CHECK(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, greatest)); NC_CUDA_CHECK(cudaStreamCreateWithPriority(&n, cudaStreamNonBlocking, greatest));
    cudaEvent_t go, gdp, nb, held; for (cudaEvent_t* e : {&go, &gdp, &nb, &held}) NC_CUDA_CHECK(cudaEventCreate(e));
    NC_CUDA_CHECK(cudaFuncSetAttribute(hold_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, HALF_SM));
    NC_CUDA_CHECK(cudaFuncSetAttribute(gang_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, HALF_SM));

    std::mt19937 g(5);
    const bf16 *conv = normal(g, CONV * 4, 0.5f), *A = normal(g, H, 0.8f, -2.0f), *dt = normal(g, H, 0.8f, -1.0f), *conv0 = normal(g, CONV * 3, 0.3f);
    const bf16 *q = normal(g, static_cast<size_t>(T + 8) * QKVG, 0.5f), *db = normal(g, static_cast<size_t>(T) * DB, 1.0f);
    const size_t ssm_n = static_cast<size_t>(H) * 64 * 128, out_b = static_cast<size_t>(T) * OUT * 2;
    bf16 *out, *cst; float* ssm; uint32_t* cnt;
    NC_CUDA_CHECK(cudaMalloc(&out, out_b)); NC_CUDA_CHECK(cudaMalloc(&cst, CONV * 6)); NC_CUDA_CHECK(cudaMalloc(&ssm, ssm_n * 4)); NC_CUDA_CHECK(cudaMalloc(&cnt, 8));
    std::vector<char> ref;
    auto gdp_run = [&] { launch_gdp_fused_conv_wy(q, QKVG, conv, cst, db, A, dt, ssm, out, T, s, 0, 0, H, -20.0f); };
    auto reset = [&] {
        NC_CUDA_CHECK(cudaMemsetAsync(ssm, 0, ssm_n * 4, s)); NC_CUDA_CHECK(cudaMemcpyAsync(cst, conv0, CONV * 6, cudaMemcpyDeviceToDevice, s));
        NC_CUDA_CHECK(cudaMemsetAsync(out, 0x5A, out_b, s)); NC_CUDA_CHECK(cudaMemsetAsync(cnt, 0, 8, s)); NC_CUDA_CHECK(cudaStreamSynchronize(s));
    };
    auto bits = [&] {
        std::vector<char> h(out_b + ssm_n * 4);
        NC_CUDA_CHECK(cudaMemcpy(h.data(), out, out_b, cudaMemcpyDeviceToHost)); NC_CUDA_CHECK(cudaMemcpy(h.data() + out_b, ssm, ssm_n * 4, cudaMemcpyDeviceToHost));
        return h;
    };
    auto hold = [&](int sms, uint64_t ns) { hold_kernel<<<2 * sms, 256, HALF_SM, n>>>(ns); };

    if (starve) {
        af_set(AfKnob::AF_GDP_WY3, 3); af_set(AfKnob::AF_GDP_WY3_RING, 4);
        reset();
        // Once without neighbour: loading a kernel and allocating its memory can wait for everything on the GPU, so the first launch would start after the holder
        hold(38, 1u); NC_CUDA_CHECK(cudaStreamSynchronize(n)); gdp_run(); NC_CUDA_CHECK(cudaStreamSynchronize(s)); reset();
        const auto t0 = std::chrono::steady_clock::now();
        hold(38, 15000000000ull);                                       // one launch: between two GDP would get its SMs
        usleep(20000);
        gdp_run();
        NC_CUDA_CHECK(cudaEventRecord(gdp, s));
        cudaError_t e;
        while ((e = cudaEventQuery(gdp)) == cudaErrorNotReady) usleep(1000);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const bool ok = e != cudaSuccess && sec > 9.0 && sec < 14.0;
        std::printf("[%s] a starved launch ended after %.1f s with: %s\n", ok ? "PASS" : "FAIL", sec, cudaGetErrorString(e)); std::fflush(stdout);
        _exit(ok ? 0 : 1);
    }

    struct Arm { const char* name; int mode, v32, ring, seg, spare; };
    const Arm arms[] = {{"parent", 0, 0, 0, 0, 0}, {"WY3=1 V32", 1, 1, 0, 0, 0}, {"WY3=2", 2, 0, 0, 0, 0}, {"WY3=3", 3, 0, 0, 0, 0}, {"WY3=3 RING=4", 3, 0, 4, 0, 0},
                        {"WY3=3 V32 RING=4", 3, 1, 4, 0, 0}, {"WY3=3 RING=4 FREE=8", 3, 0, 4, 0, 8}, {"WY3=3 RING=4 FREE=16", 3, 0, 4, 0, 16}, {"WY3=3 RING=4 SEG=2048", 3, 0, 4, 2048, 0}};
    int bad = 0;
    std::printf("%-24s %-8s %10s %14s  %s\n", "setting", "beside", "GDP ms", "neighbour ms", "bits");
    for (const std::string& who : {std::string("nothing"), std::string("before"), std::string("after"), std::string("gang"), std::string("chain")}) for (const Arm& a : arms) {
        af_set(AfKnob::AF_GDP_WY3, a.mode); af_set(AfKnob::AF_GDP_WY3_V32, a.v32); af_set(AfKnob::AF_GDP_WY3_RING, a.ring); af_set(AfKnob::AF_GDP_WY3_SEG, a.seg); af_set(AfKnob::AF_GDP_WY3_FREE, a.spare);
        std::vector<float> tg, tn; bool same = true; uint32_t gave_up = 0;
        for (int r = 0; r < reps + 1; ++r) {
            reset();
            NC_CUDA_CHECK(cudaEventRecord(go, s)); NC_CUDA_CHECK(cudaStreamWaitEvent(n, go, 0));
            if (who == "before") hold(40, 4000000u);
            if (who == "gang") { hold(48, 2000000u); gang_kernel<<<64, 256, HALF_SM, n>>>(cnt, cnt + 1); }
            if (who == "before" || who == "gang") usleep(500);          // the holders are resident now
            if (who == "chain") for (int c = 0; c < 16; ++c) { hold_kernel<<<64, 256, 0, n>>>(20000u); hold_kernel<<<1, 32, 0, n>>>(10000u); hold_kernel<<<64, 256, 0, n>>>(20000u); }
            gdp_run();
            NC_CUDA_CHECK(cudaEventRecord(gdp, s));
            if (who == "after") for (int c = 0; c < 8; ++c) hold(48, 500000u);
            NC_CUDA_CHECK(cudaEventRecord(nb, n));
            const std::string what = std::string(a.name) + " beside " + who;
            wait_or_die(gdp, what); wait_or_die(nb, what + " (neighbour)");
            float x = 0, y = 0; NC_CUDA_CHECK(cudaEventElapsedTime(&x, go, gdp)); NC_CUDA_CHECK(cudaEventElapsedTime(&y, go, nb));
            if (r > 0) { tg.push_back(x); tn.push_back(y); }
            uint32_t c[2]; NC_CUDA_CHECK(cudaMemcpy(c, cnt, 8, cudaMemcpyDeviceToHost)); gave_up += c[1];
            const auto h = bits();
            if (ref.empty()) ref = h; else same = same && h == ref;
        }
        std::sort(tg.begin(), tg.end()); std::sort(tn.begin(), tn.end());
        bad += !same || gave_up != 0;
        std::printf("%-24s %-8s %10.3f %14.3f  %s%s\n", a.name, who.c_str(), tg[tg.size() / 2], tn[tn.size() / 2], same ? "same" : "DIFFERENT", gave_up ? "  GANG GAVE UP: both launches were stuck half resident" : "");
        std::fflush(stdout);
    }
    std::printf(bad ? "%d rows failed\n" : "all ended, all bits the same\n", bad);
    return bad ? 1 : 0;
}
