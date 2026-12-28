// Router scores that are not a number must not become expert numbers outside the table (upstream issue 49, pull request 51).
// Without the guard a row of NaN leaves the start value 0x7FFFFFFF as the best expert: the kernel then reads and writes its own
// shared memory with it, and the expert kernels read weights far outside their buffers (Xid 31 on both ranks).
// Rows with ordinary scores are checked against a plain host version, so the guard cannot change a healthy result unnoticed.
//   tools/gpuemu/run.sh -t tests/af/nan_guard.cu
#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace nc;

namespace {
constexpr int E = 512, K = 10, T = 24;
constexpr float SCALE = 2.5f;
int g_fail = 0;
void check(bool ok, const char* what) { std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what); g_fail += !ok; }

template <class V> V* up(const std::vector<V>& h) {
    V* p = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&p, h.size() * sizeof(V)));
    NC_CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice));
    return p;
}

// how many scores of a row are numbers: the first rows are healthy, then 0, 1, 4 and 9 of 512, then healthy rows again
int numbers(int t) { return t == 8 ? 0 : t == 9 ? 1 : t == 10 ? 4 : t == 11 ? 9 : E; }

bool run(bool logit_space, cudaStream_t s) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> lg(size_t(T) * E), bias(E);
    for (auto& v : bias) v = 0.1f * nd(rng);
    std::vector<std::vector<int>> good(T);
    for (int t = 0; t < T; ++t) {
        std::vector<int> p(E);
        std::iota(p.begin(), p.end(), 0);
        std::shuffle(p.begin(), p.end(), rng);
        for (int e = 0; e < E; ++e) lg[size_t(t) * E + e] = nd(rng);
        for (int i = numbers(t); i < E; ++i) lg[size_t(t) * E + p[i]] = std::numeric_limits<float>::quiet_NaN();
        good[t].assign(p.begin(), p.begin() + numbers(t));
    }
    std::vector<int32_t> ids(size_t(T) * K, -7);
    std::vector<float> wts(size_t(T) * K, -7.0f);
    float *d_lg = up(lg), *d_b = up(bias), *d_w = up(wts);
    int32_t* d_i = up(ids);
    launch_sigmoid_bias_topk(d_lg, d_b, d_i, d_w, T, E, K, SCALE, s, logit_space);
    NC_CUDA_CHECK(cudaStreamSynchronize(s));
    NC_CUDA_CHECK(cudaMemcpy(ids.data(), d_i, ids.size() * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(wts.data(), d_w, wts.size() * 4, cudaMemcpyDeviceToHost));
    bool range = true, picked = true, finite = true, zero = true, sums = true;
    for (int t = 0; t < T; ++t) {
        auto key = [&](int e) { const float v = lg[size_t(t) * E + e]; return (logit_space ? v : 1.0f / (1.0f + std::exp(-v))) + bias[e]; };
        auto& g = good[t];
        std::sort(g.begin(), g.end(), [&](int a, int b) { return key(a) > key(b); });
        float sum = 0;
        for (int k = 0; k < K; ++k) {
            const int32_t id = ids[size_t(t) * K + k];
            const float w = wts[size_t(t) * K + k];
            range  &= id >= 0 && id < E;
            finite &= std::isfinite(w) && w >= 0;
            if (k < int(g.size())) picked &= id == g[k] || std::fabs(key(id) - key(g[k])) < 1e-5f;
            else if (!numbers(t)) zero &= w == 0;   // with a few scores, one of those experts may be named twice
            sum += w;
        }
        sums &= std::fabs(sum - (numbers(t) ? SCALE : 0.0f)) < 1e-4f;
    }
    std::printf("bias in %s space\n", logit_space ? "logit" : "score");
    check(range, "every expert number is inside the table");
    check(picked, "the experts with a score are the host's, in its order");
    check(finite, "every weight is a number");
    check(zero, "a row without a score gives no expert any weight");
    check(sums, "weights add up to the scale, or to 0 in a row without a score");
    return !g_fail;
}
}  // namespace

int main() {
    cudaStream_t s;
    NC_CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    run(true, s);
    run(false, s);
    std::printf("nan_guard: %s\n", g_fail ? "FAILED" : "all passed");
    return g_fail != 0;
}
