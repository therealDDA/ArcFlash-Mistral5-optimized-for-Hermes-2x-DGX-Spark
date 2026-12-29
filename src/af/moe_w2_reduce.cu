// Routed W2 partials in original top-10 order. Adapted from hackenschere,
// MiaAI-Lab/NemoChonk-Engine #68 (feaede3245b3), for the ArcFlash FITQ workspace.
#include "af_moe.cuh"

namespace nc {
namespace {

// A warp writes 128 columns of one token. The inverse permutation is
// independent of the order in which the histogram cursors were incremented.
template<int SPLITS>
__global__ void af_reduce_w2_slots(const float4* __restrict__ partial, const int32_t* __restrict__ slot,
                                   float4* __restrict__ output, int width4) {
    const int t = blockIdx.y, lane = threadIdx.x;
    const int col = blockIdx.x * 32 + lane;
    const int stride = gridDim.y * 10 * width4;
    const int my_slot = lane < 10 ? slot[t * 10 + lane] : -1;
    float4 acc{};
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        const int index = __shfl_sync(0xffffffffu, my_slot, k);
        if (index < 0) continue;
        #pragma unroll
        for (int split = 0; split < SPLITS; ++split) {
            const float4 v = partial[split * stride + index * width4 + col];
            acc.x = __fadd_rn(acc.x, v.x);
            acc.y = __fadd_rn(acc.y, v.y);
            acc.z = __fadd_rn(acc.z, v.z);
            acc.w = __fadd_rn(acc.w, v.w);
        }
    }
    output[t * width4 + col] = acc;
}

} // namespace

void af_moe_w2_reduce(const float* partial, const int32_t* slot, float* out, int rows, int latent, int splits, cudaStream_t stream) {
    const dim3 grid(latent / 128, rows);
    const auto* src = reinterpret_cast<const float4*>(partial);
    auto* dst = reinterpret_cast<float4*>(out);
    if (splits == 2) af_reduce_w2_slots<2><<<grid, 32, 0, stream>>>(src, slot, dst, latent / 4);
    else af_reduce_w2_slots<1><<<grid, 32, 0, stream>>>(src, slot, dst, latent / 4);
}

} // namespace nc
