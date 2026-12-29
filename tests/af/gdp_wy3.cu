// AF_GDP_WY3 against the kernels of the parent, bit for bit: outputs, state of the scan, history of the convolution. Several calls in a row
// carry the state on, lengths leave every kind of tail, both forms of the decay bound are used. Runs on the CPU emulator:
//   tools/gpuemu/run.sh -t tests/af/gdp_wy3.cu [-- --modes 1,2,3 --rows 33,640 --v32 0,1 --ring 0 --seg 0 --rounds 2 --sms 48]
// `--sms 48` launches the shapes of the GB10 and needs EMU_RESIDENCY=96, because the emulator has 20 SMs.
#include "af_gdp_wy3.cuh"
#include "af_knobs.h"
#include "nc_kernels.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace nc;
using bf16 = __nv_bfloat16;

namespace {
constexpr int H = 20, CONV = H * 704, QKVG = CONV + H * 64, OUT = H * 64, DB = H * 4;
bf16* normal(std::mt19937& g, size_t n, float sd, float mean = 0.0f) {
    std::normal_distribution<float> d(mean, sd);
    std::vector<bf16> h(n);
    // One random block repeated with a stride that is prime to every dimension: large arrays stay cheap to make
    std::vector<bf16> base(65521);
    for (auto& x : base) x = __float2bfloat16(d(g));
    for (size_t i = 0; i < n; ++i) h[i] = base[(i * 7919 + i / 65521) % base.size()];
    bf16* p = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&p, n * 2)); NC_CUDA_CHECK(cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice));
    return p;
}
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> h(n); NC_CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
std::vector<int> ints(const char* s) { std::vector<int> v; for (const char* p = s; *p;) { v.push_back(std::atoi(p)); p = std::strchr(p, ','); if (!p) break; ++p; } return v; }
}

int main(int argc, char** argv) {
    std::vector<int> modes = {1, 2, 3}, rows = {32, 47, 129, 336}, v32 = {0, 1}, rings = {0}, segs = {0};
    int rounds = 2, spare = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--modes") modes = ints(argv[i + 1]); else if (a == "--rows") rows = ints(argv[i + 1]); else if (a == "--v32") v32 = ints(argv[i + 1]);
        else if (a == "--ring") rings = ints(argv[i + 1]); else if (a == "--seg") segs = ints(argv[i + 1]); else if (a == "--rounds") rounds = std::atoi(argv[i + 1]);
        else if (a == "--free") spare = std::atoi(argv[i + 1]); else if (a == "--sms") set_gdp_wy3_sms_for_test(std::atoi(argv[i + 1])); else { std::printf("unknown option %s\n", a.c_str()); return 2; }
    }
    cudaStream_t s; NC_CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::mt19937 g(5);
    int T_max = 0; for (int t : rows) T_max = std::max(T_max, t);
    const bf16 *conv = normal(g, CONV * 4, 0.5f), *A = normal(g, H, 0.8f, -2.0f), *dt = normal(g, H, 0.8f, -1.0f);
    const bf16 *q = normal(g, static_cast<size_t>(rounds) * (T_max + 8) * QKVG, 0.5f), *db = normal(g, static_cast<size_t>(rounds) * T_max * DB, 1.0f), *conv0 = normal(g, CONV * 3, 0.3f);
    const size_t ssm_n = static_cast<size_t>(H) * 64 * 128;
    bf16 *out, *cst; float *ssm;
    NC_CUDA_CHECK(cudaMalloc(&out, static_cast<size_t>(T_max) * OUT * 2)); NC_CUDA_CHECK(cudaMalloc(&cst, CONV * 3 * 2)); NC_CUDA_CHECK(cudaMalloc(&ssm, ssm_n * 4));
    struct Result { std::vector<bf16> out, conv; std::vector<float> ssm; };
    auto run = [&](int T, float dlb) {
        std::vector<Result> r;
        std::vector<float> s0(ssm_n); std::mt19937 gs(9); std::uniform_real_distribution<float> u(-0.1f, 0.1f); for (auto& x : s0) x = u(gs);
        NC_CUDA_CHECK(cudaMemcpy(ssm, s0.data(), ssm_n * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(cst, conv0, CONV * 6, cudaMemcpyDeviceToDevice));
        for (int k = 0; k < rounds; ++k) {
            NC_CUDA_CHECK(cudaMemsetAsync(out, 0x5A, static_cast<size_t>(T_max) * OUT * 2, s));
            launch_gdp_fused_conv_wy(q + static_cast<size_t>(k) * (T_max + 8) * QKVG, QKVG, conv, cst, db + static_cast<size_t>(k) * T_max * DB, A, dt, ssm, out, T, s, 0, 0, H, dlb);
            NC_CUDA_CHECK(cudaStreamSynchronize(s));
            r.push_back({down(out, static_cast<size_t>(T_max) * OUT), down(cst, CONV * 3), down(ssm, ssm_n)});
        }
        return r;
    };
    auto diff = [](const void* a, const void* b, size_t n, size_t w) { size_t d = 0; for (size_t i = 0; i < n; ++i) d += std::memcmp(static_cast<const char*>(a) + i * w, static_cast<const char*>(b) + i * w, w) != 0; return d; };
    int bad = 0, cases = 0;
    for (int T : rows) for (float dlb : {-20.0f, -1e9f}) {
        af_set(AfKnob::AF_GDP_WY3, 0);
        const auto ref = run(T, dlb);
        double big = 0; for (float x : ref.back().ssm) big = std::max(big, static_cast<double>(std::fabs(x)));
        for (int m : modes) for (int v : v32) for (int ring : rings) for (int seg : segs) {
            if (m != 3 && seg != segs[0]) continue;
            af_set(AfKnob::AF_GDP_WY3, m); af_set(AfKnob::AF_GDP_WY3_V32, v); af_set(AfKnob::AF_GDP_WY3_RING, ring); af_set(AfKnob::AF_GDP_WY3_SEG, seg); af_set(AfKnob::AF_GDP_WY3_FREE, spare);
            const auto got = run(T, dlb);
            size_t o = 0, c = 0, z = 0;
            for (int k = 0; k < rounds; ++k) {
                o += diff(ref[k].out.data(), got[k].out.data(), ref[k].out.size(), 2); c += diff(ref[k].conv.data(), got[k].conv.data(), ref[k].conv.size(), 2);
                z += diff(ref[k].ssm.data(), got[k].ssm.data(), ref[k].ssm.size(), 4);
            }
            ++cases; bad += (o | c | z) != 0;
            std::printf("[%s] T=%d bound=%.0f mode=%d v32=%d ring=%d seg=%d: %zu out, %zu conv, %zu state words differ (largest state %.3g)\n", (o | c | z) ? "FAIL" : "PASS", T, dlb, m, v, ring, seg, o, c, z, big);
            std::fflush(stdout);
        }
    }
    std::printf("gdp_wy3: %d cases, %d failed\n", cases, bad);
    return bad || !cases ? 1 : 0;
}
