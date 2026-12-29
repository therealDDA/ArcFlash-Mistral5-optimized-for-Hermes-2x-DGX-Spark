// AF_GDP_WY3 against the kernels of the parent, bit for bit: outputs, state of the scan, history of the convolution. Several calls in a row
// carry the state on, lengths leave every kind of tail, both forms of the decay bound are used. Runs on the CPU emulator and on a GPU:
//   tools/gpuemu/run.sh -t tests/af/gdp_wy3.cu [-- --modes 1,2,3 --rows 33,640 --v32 0,1 --ring 0 --seg 0 --free 0 --rounds 2 --sms 48 --bound -20]
//   --empty 0,1   start from a random state, from zeros         --seq 1   one run of launches that have the lengths of --rows in turn
//   --data        normal | decay: up to the clamp, factors become subnormal and zero | big: large values, -0, whole rows of -300 and -0
//                 | nan, inf: one bad key channel in row --bad. The parent may then have a NaN where we have a number, see gdp_wy3.cu
//   --turbo 1    compare AF_WY3_PF_TURBO to the same WY3 mode, check dispatch in gpuemu. Use --modes 3 --ring 4 --v32 0 --bf16 0.
//   --bf16 0,1    AF_GDP_SCAN_BF16 in both arms: it rounds differently, so AF_GDP_WY3 has to step back
// `--sms 48` launches the shapes of the GB10 and needs EMU_RESIDENCY=96, because the emulator has 20 SMs. With EMU_RESIDENCY=20 mode 3 can never
// finish (it needs 21 blocks at once): the run has to end after 10 s with "trap" and not with a hang.
// Differences are sorted by kind: sign of a zero, subnormal on both sides, NaN on one side, NaN with other bits, real.
#include "af_gdp_wy3.cuh"
#include "af_knobs.h"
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
extern "C" __attribute__((weak)) unsigned long long gpuemu_schedule();
using bf16 = __nv_bfloat16;

namespace {
constexpr int H = 20, CONV = H * 704, QKVG = CONV + H * 64, OUT = H * 64, DB = H * 4;
float f(bf16 x) { return __bfloat162float(x); }
float f(float x) { return x; }
template <class T> T* up(const std::vector<T>& h) { T* p = nullptr; NC_CUDA_CHECK(cudaMalloc(&p, h.size() * sizeof(T))); NC_CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
std::vector<bf16> normal(std::mt19937& g, size_t n, float sd, float mean = 0.0f) {
    std::normal_distribution<float> d(mean, sd);
    std::vector<bf16> h(n), base(65521);
    for (auto& x : base) x = __float2bfloat16(d(g));
    for (size_t i = 0; i < n; ++i) h[i] = base[(i * 7919 + i / 65521) % base.size()];
    return h;
}
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> h(n); NC_CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
std::vector<int> ints(const char* s) { std::vector<int> v; for (const char* p = s; *p;) { v.push_back(std::atoi(p)); p = std::strchr(p, ','); if (!p) break; ++p; } return v; }
struct Kinds {
    size_t n = 0, zero = 0, sub = 0, ref_nan = 0, our_nan = 0, both_nan = 0, real = 0, sub_ref = 0; long first = -1, last = -1; double worst = 0;
    template <class T> void add(const std::vector<T>& a, const std::vector<T>& b, size_t row) {
        for (size_t i = 0; i < a.size(); ++i) {
            const float x = f(a[i]), y = f(b[i]);
            sub_ref += std::fpclassify(x) == FP_SUBNORMAL;
            if (std::memcmp(&a[i], &b[i], sizeof(T)) == 0) continue;
            ++n; if (first < 0) first = static_cast<long>(i / row); last = std::max(last, static_cast<long>(i / row));
            const bool nx = std::isnan(x), ny = std::isnan(y);
            if (nx && ny) ++both_nan; else if (nx) ++ref_nan; else if (ny) ++our_nan;
            else if (x == y) ++zero;
            else if (std::fabs(x) < 1.2e-38f && std::fabs(y) < 1.2e-38f) ++sub;
            else { ++real; worst = std::max(worst, std::fabs(static_cast<double>(x) - y)); }
        }
    }
    void print(const char* what) const {
        std::printf("  %s: %zu differ", what, n);
        if (n) std::printf(" (sign of zero %zu, subnormal %zu, NaN only in parent %zu, NaN only here %zu, both NaN %zu, real %zu, worst %.3g, rows %ld..%ld)", zero, sub, ref_nan, our_nan, both_nan, real, worst, first, last);
        if (sub_ref) std::printf(" [%zu subnormal words in the parent's result]", sub_ref);
    }
};
}

int main(int argc, char** argv) {
    std::vector<int> modes = {1, 2, 3}, rows = {32, 47, 129, 336}, v32 = {0, 1}, rings = {0}, segs = {0}, empties = {0}, seqs = {0}, bf16s = {0, 1};
    std::vector<float> bounds = {-20.0f, -1e9f};
    std::string data = "normal";
    int rounds = 2, spare = 0, bad_row = 5, turbo = 0, sms = 0;
    for (int i = 1; i + 1 < argc; i += 2)
        if (std::strcmp(argv[i], "--turbo") == 0) turbo = std::atoi(argv[i + 1]);
    if (turbo) { modes = {3}; rings = {4}; v32 = {0}; bf16s = {0}; }
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i]; const char* v = argv[i + 1];
        if (a == "--modes") modes = ints(v); else if (a == "--rows") rows = ints(v); else if (a == "--v32") v32 = ints(v);
        else if (a == "--ring") rings = ints(v); else if (a == "--seg") segs = ints(v); else if (a == "--rounds") rounds = std::atoi(v);
        else if (a == "--free") spare = std::atoi(v); else if (a == "--sms") { sms = std::atoi(v); set_gdp_wy3_sms_for_test(sms); }
        else if (a == "--turbo") continue;
        else if (a == "--empty") empties = ints(v); else if (a == "--seq") seqs = ints(v); else if (a == "--data") data = v; else if (a == "--bad") bad_row = std::atoi(v);
        else if (a == "--bf16") bf16s = ints(v);
        else if (a == "--bound") { bounds.clear(); bounds.push_back(static_cast<float>(std::atof(v))); }
        else { std::printf("unknown option %s\n", a.c_str()); return 2; }
    }
    // The fused convolution epilogue copies T-3 through T-1. The engine
    // uses the recurrent path for short prompts, this test calls WY directly.
    if (rows.empty() || *std::min_element(rows.begin(), rows.end()) < 3) {
        std::fprintf(stderr, "--rows needs at least three rows per launch for convolution history\n");
        return 2;
    }
    cudaStream_t s; NC_CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::mt19937 g(5);
    const int T_max = *std::max_element(rows.begin(), rows.end());
    const bool decay = data == "decay", big = data == "big", bad_input = data == "nan" || data == "inf";
    // decay: heads from almost no decay to the clamp of -20 per row, so that sums over a chunk pass -87 (subnormal) and -104 (zero)
    std::vector<bf16> hA = normal(g, H, 0.8f, -2.0f), hdt = normal(g, H, 0.8f, -1.0f);
    if (decay) for (int h = 0; h < H; ++h) { hA[h] = __float2bfloat16(-3.0f + 6.5f * h / (H - 1)); hdt[h] = __float2bfloat16(1.0f + 0.1f * (h % 5)); }
    std::vector<bf16> hq = normal(g, static_cast<size_t>(rounds) * (T_max + 8) * QKVG, big ? 40.0f : 0.5f);
    std::vector<bf16> hdb = normal(g, static_cast<size_t>(rounds) * T_max * DB, decay || big ? 4.0f : 1.0f);
    if (big) for (size_t i = 0; i < hq.size(); i += 13) hq[i] = __float2bfloat16((i & 1) ? -0.0f : 0.0f);
    if (big) for (int k = 0; k < rounds; ++k) for (int t = 3; t < T_max; t += 11) for (int c = 0; c < QKVG; ++c) hq[(static_cast<size_t>(k) * (T_max + 8) + t) * QKVG + c] = __float2bfloat16((c & 1) ? -300.0f : -0.0f);
    if (bad_input)      // one key channel of head 3, step 1, first launch
        hq[static_cast<size_t>(bad_row) * QKVG + H * 128 + (3 * 3 + 1) * 128 + 17] = __float2bfloat16(data == "nan" ? NAN : INFINITY);
    const bf16 *conv = up(normal(g, CONV * 4, big ? 2.0f : 0.5f)), *A = up(hA), *dt = up(hdt), *q = up(hq), *db = up(hdb);
    const std::vector<bf16> conv_rand = normal(g, CONV * 3, big ? 40.0f : 0.3f), conv_zero(CONV * 3, __float2bfloat16(0.0f));
    hq.clear(); hq.shrink_to_fit();
    const size_t ssm_n = static_cast<size_t>(H) * 64 * 128;
    bf16 *out, *cst; float *ssm;
    NC_CUDA_CHECK(cudaMalloc(&out, static_cast<size_t>(T_max) * OUT * 2)); NC_CUDA_CHECK(cudaMalloc(&cst, CONV * 3 * 2)); NC_CUDA_CHECK(cudaMalloc(&ssm, ssm_n * 4));
    struct Result { std::vector<bf16> out, conv; std::vector<float> ssm; };
    auto run = [&](int T, float dlb, int empty, int seq) {
        std::vector<Result> r;
        std::vector<float> s0(ssm_n, 0.0f); std::mt19937 gs(9); std::uniform_real_distribution<float> u(-0.1f, 0.1f); if (!empty) for (auto& x : s0) x = u(gs);
        NC_CUDA_CHECK(cudaMemcpy(ssm, s0.data(), ssm_n * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(cst, (empty ? conv_zero : conv_rand).data(), CONV * 6, cudaMemcpyHostToDevice));
        for (int k = 0; k < rounds; ++k) {
            const int Tk = seq ? rows[k % rows.size()] : T;
            NC_CUDA_CHECK(cudaMemsetAsync(out, 0x5A, static_cast<size_t>(T_max) * OUT * 2, s));
            launch_gdp_fused_conv_wy(q + static_cast<size_t>(k) * (T_max + 8) * QKVG, QKVG, conv, cst, db + static_cast<size_t>(k) * T_max * DB, A, dt, ssm, out, Tk, s, 0, 0, H, dlb);
            NC_CUDA_CHECK(cudaStreamSynchronize(s));
            r.push_back({down(out, static_cast<size_t>(T_max) * OUT), down(cst, CONV * 3), down(ssm, ssm_n)});
        }
        return r;
    };
    // Initializing the control slab submits an extra memset. Exclude it from
    // the schedule comparison even when the first test exercises a fallback.
    if (turbo && gpuemu_schedule && T_max >= 16) {
        af_set(AfKnob::AF_GDP_WY3, 1);
        af_set(AfKnob::AF_GDP_SCAN_BF16, 0);
        run(16, -20.0f, 1, 0);
    }
    int bad = 0, cases = 0;
    for (int seq : seqs) for (int T : rows) for (float dlb : bounds) for (int empty : empties) for (int b16 : bf16s) {
        if (seq && T != rows[0]) continue;
        af_set(AfKnob::AF_GDP_WY3, 0); af_set(AfKnob::AF_GDP_SCAN_BF16, b16);
        auto ref = turbo ? std::vector<Result>{} : run(T, dlb, empty, seq);
        for (int m : modes) for (int v : v32) for (int ring : rings) for (int seg : segs) {
            if (m != 3 && seg != segs[0]) continue;
            if (b16 && (v != v32[0] || ring != rings[0] || seg != segs[0])) continue;
            af_set(AfKnob::AF_GDP_WY3, m); af_set(AfKnob::AF_GDP_WY3_V32, v); af_set(AfKnob::AF_GDP_WY3_RING, ring); af_set(AfKnob::AF_GDP_WY3_SEG, seg); af_set(AfKnob::AF_GDP_WY3_FREE, spare);
            unsigned long long trace = 0;
            if (turbo) {
                af_set(AfKnob::AF_WY3_PF_TURBO, 0);
                if (gpuemu_schedule) gpuemu_schedule();
                ref = run(T, dlb, empty, seq);
                if (gpuemu_schedule) trace = gpuemu_schedule();
                af_set(AfKnob::AF_WY3_PF_TURBO, 1);
            }
            double top = 0; for (float x : ref.back().ssm) top = std::max(top, static_cast<double>(std::fabs(x)));
            const auto got = run(T, dlb, empty, seq);
            bool wrong = false;
            if (turbo && gpuemu_schedule) {
                const bool changed = trace != gpuemu_schedule();
                bool scan = false;
                for (int k = 0; k < rounds; ++k) scan |= (seq ? rows[k % rows.size()] : T) >= 16;
                wrong = changed != (scan && !b16 && m == 3 && !v && ring == 4 && (!sms || sms >= 14));
                if (wrong) std::printf("unexpected turbo dispatch (changed=%d) ", changed);
            }
            Kinds o, c, z;
            for (int k = 0; k < rounds; ++k) { o.add(ref[k].out, got[k].out, OUT); c.add(ref[k].conv, got[k].conv, 1); z.add(ref[k].ssm, got[k].ssm, 64 * 128); }
            const bool fail = wrong || c.n != 0 || z.n != 0 || o.n != (!turbo && bad_input ? o.ref_nan : 0);
            ++cases; bad += fail;
            std::printf("[%s] %s T=%d%s bound=%.0f empty=%d mode=%d v32=%d ring=%d seg=%d bf16=%d largest state %.3g", fail ? "FAIL" : "PASS", data.c_str(), T, seq ? ".." : "", dlb, empty, m, v, ring, seg, b16, top);
            if (fail || o.n || o.sub_ref || z.sub_ref) { o.print("out"); c.print("conv"); z.print("state"); }
            std::printf("\n"); std::fflush(stdout);
        }
    }
    std::printf("gdp_wy3: %d cases, %d failed\n", cases, bad);
    return bad || !cases ? 1 : 0;
}
