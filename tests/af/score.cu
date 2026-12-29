// The kernel of the score command against a reference on the host: values, ties, extreme logits, repeatability.
#include "af_score.h"

#include "nc_kernels.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace nc;

static int g_fail = 0;
static void check(const char* name, bool ok, double detail) {
    std::printf("  [%s] %s  %.3g\n", ok ? "PASS" : "FAIL", name, detail);
    g_fail += ok ? 0 : 1;
}

static void run(const std::vector<float>& x, int vocab, const std::vector<int32_t>& target, std::vector<float>& nll,
                std::vector<int32_t>& top, std::vector<float>* gap = nullptr) {
    const int rows = static_cast<int>(target.size());
    float *d_x = nullptr, *d_nll = nullptr, *d_gap = nullptr;
    int32_t *d_t = nullptr, *d_top = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_x, x.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_nll, target.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_t, target.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_top, target.size() * 4));
    if (gap) NC_CUDA_CHECK(cudaMalloc(&d_gap, target.size() * 4));
    NC_CUDA_CHECK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_t, target.data(), target.size() * 4, cudaMemcpyHostToDevice));
    af_launch_score(d_x, vocab, rows, d_t, d_nll, d_top, nullptr, d_gap);
    NC_CUDA_CHECK(cudaDeviceSynchronize());
    nll.resize(target.size());
    top.resize(target.size());
    NC_CUDA_CHECK(cudaMemcpy(nll.data(), d_nll, nll.size() * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(top.data(), d_top, top.size() * 4, cudaMemcpyDeviceToHost));
    if (gap) {
        gap->resize(target.size());
        NC_CUDA_CHECK(cudaMemcpy(gap->data(), d_gap, gap->size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaFree(d_gap));
    }
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_nll), static_cast<void*>(d_t), static_cast<void*>(d_top)}) NC_CUDA_CHECK(cudaFree(p));
}

int main() {
    std::mt19937 g(5);
    for (int vocab : {256, 4096, 4099, 131072}) {
        const int rows = vocab > 100000 ? 32 : 7;
        std::vector<float> x(static_cast<size_t>(rows) * vocab);
        std::vector<int32_t> target(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            const float spread = r % 3 == 0 ? 0.0f : (r % 3 == 1 ? 3.0f : 60.0f);       // all equal, ordinary, far apart
            std::uniform_real_distribution<float> u(-spread, spread);
            for (int i = 0; i < vocab; ++i) x[static_cast<size_t>(r) * vocab + i] = u(g) + 20.0f;
            target[r] = static_cast<int32_t>(g() % vocab);
            if (r % 3 == 1) x[static_cast<size_t>(r) * vocab + vocab - 1] = x[static_cast<size_t>(r) * vocab + 131] = 30.0f;    // tie: the first wins
            if (r == 4) target[r] = vocab - 1;                                          // the second of the tie: another token than top, yet no gap
        }
        std::vector<float> nll, again, gap;
        std::vector<int32_t> top, top2;
        run(x, vocab, target, nll, top);
        run(x, vocab, target, again, top2, &gap);
        double worst = 0;
        bool tops = true, gaps = true;
        for (int r = 0; r < rows; ++r) {
            const float* p = &x[static_cast<size_t>(r) * vocab];
            int best = 0;
            for (int i = 1; i < vocab; ++i) if (p[i] > p[best]) best = i;
            long double sum = 0;
            for (int i = 0; i < vocab; ++i) sum += expl(static_cast<long double>(p[i]) - p[best]);
            worst = std::max(worst, std::fabs(static_cast<double>(logl(sum) + p[best] - p[target[r]]) - static_cast<double>(nll[r])));
            tops = tops && top[r] == best;
            gaps = gaps && gap[r] == p[best] - p[target[r]];
        }
        std::printf("vocabulary %d\n", vocab);
        check("largest error of the negative log likelihood", worst < 1e-5, worst);
        check("first index of the largest logit", tops, 0);
        check("exact logit difference from the largest", gaps, 0);
        check("same bits twice", std::memcmp(nll.data(), again.data(), nll.size() * 4) == 0 && top == top2, 0);
    }
    std::printf(g_fail ? "FAILED\n" : "ALL PASSED\n");
    return g_fail ? 1 : 0;
}
