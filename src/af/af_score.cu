#include "af_score.h"

#include "nc_kernels.cuh"

namespace nc {
namespace {

// One block per row: -log softmax(logits)[target] and the first index of the largest logit. The sum runs in a fixed order over fixed
// parts, so equal logits give equal bits.
__global__ void af_score_kernel(const float* __restrict__ logits, int vocab, const int32_t* __restrict__ target, float* __restrict__ nll,
                                int32_t* __restrict__ top, float* __restrict__ gap)
{
    __shared__ float  s_max[256];
    __shared__ int    s_arg[256];
    __shared__ double s_sum[256];
    const int row = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const float* x = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab);
    float m = x[t];
    int   a = t;
    for (int i = t + 256; i < vocab; i += 256) if (x[i] > m) { m = x[i]; a = i; }
    s_max[t] = m;
    s_arg[t] = a;
    __syncthreads();
    for (int half = 128; half > 0; half >>= 1) {
        if (t < half) {
            const float o = s_max[t + half];
            const int   b = s_arg[t + half];
            if (o > s_max[t] || (o == s_max[t] && b < s_arg[t])) { s_max[t] = o; s_arg[t] = b; }
        }
        __syncthreads();
    }
    const float best = s_max[0];
    double sum = 0.0;
    for (int i = t; i < vocab; i += 256) sum += static_cast<double>(expf(x[i] - best));
    s_sum[t] = sum;
    __syncthreads();
    for (int half = 128; half > 0; half >>= 1) {
        if (t < half) s_sum[t] += s_sum[t + half];
        __syncthreads();
    }
    if (t == 0) {
        nll[row] = static_cast<float>(log(s_sum[0]) + static_cast<double>(best) - static_cast<double>(x[target[row]]));
        top[row] = s_arg[0];
        if (gap) gap[row] = best - x[target[row]];
    }
}

} // namespace

void af_launch_score(const float* logits, int vocab, int rows, const int32_t* target, float* nll, int32_t* top,
                     cudaStream_t stream, float* gap) {
    if (rows <= 0) return;
    af_score_kernel<<<rows, 256, 0, stream>>>(logits, vocab, target, nll, top, gap);
    NC_CUDA_CHECK(cudaGetLastError());
}

} // namespace nc
