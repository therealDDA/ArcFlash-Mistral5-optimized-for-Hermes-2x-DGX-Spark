#pragma once
#include "nc_kernels.cuh"

namespace nc {

// AF_GDP_DECODE_FUSE. One launch for the recurrent part of a GDP mixer in the TP=2 decode graphs: causal convolution + SiLU,
// rank-3 Householder recurrence, gated RMSNorm, rotation and int8 rows for the output projection.
struct AfGdpFuse {
    const __nv_bfloat16* qkvg;      // [rows, stride] output of wqkv_gate: q, k, v before the convolution, then the gate
    const __nv_bfloat16* conv_w;    // [conv_dim, 4]
    const __nv_bfloat16* beta;      // [rows, heads * 4] decay, then three betas per head
    const __nv_bfloat16* A_log;     // [heads]
    const __nv_bfloat16* dt_bias;   // [heads]
    const __nv_bfloat16* norm_w;    // [heads * 64]
    const uint32_t*      sign_in;   // [heads * 2] or null
    const GdpRingLaneBatch* batch;
    __nv_bfloat16* out;             // [rows, heads * 64] output of the recurrence, read again by the last block of a head pair
    uint32_t* aq;                   // [rows, heads * 16]
    float*    asc;                  // [rows, heads / 2]
    float*    asum;                 // [rows], null unless the weights need the zero point
    float*    part;                 // [rows, heads / 2] summands of asum
    int32_t*  arrive;               // [lanes, heads / 2 + 1] zero before and after every launch
    int stride, heads, layer;
    float eps;                      // of the gated norm
};

constexpr int AF_GDP_FUSE_COUNTERS = 512;   // FitqStreamWorkspace::d_sk_arrive

// Shapes the kernel covers. The caller keeps the separate launches for every other one.
inline bool af_gdp_fuse_fits(int lanes, int rows, int max_rows, int heads, int conv_dim) {
    return lanes >= 1 && lanes <= GdpRingLaneBatch::MAX_LANES && rows >= 1 && rows <= max_rows && heads >= 2 && heads <= 32 &&
           heads % 2 == 0 && conv_dim == heads * 704 && lanes * (heads / 2 + 1) <= AF_GDP_FUSE_COUNTERS;
}

void af_gdp_fuse_launch(const AfGdpFuse& a, int lanes, cudaStream_t stream, bool early_wo);

// Everything between the two input projections and mixer_out: the fused launch and the output projection. False if the knob is off or the
// shape is not covered. Then nothing was launched.
bool launch_fitq_gdp_decode_fused(
    const __nv_bfloat16* qkvg, int stride, const __nv_bfloat16* conv_w, const __nv_bfloat16* beta,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* norm_w, float eps,
    const GdpRingLaneBatch* batch, int lanes, int layer, int heads, int conv_dim,
    __nv_bfloat16* attn_out, const LinearWeight& wo, __nv_bfloat16* out, int rows, cudaStream_t stream);

} // namespace nc
