// ArcFlash: launchers of the AF_OPTC_TILE kernels. The kernels and the reasons are in optc_tiles.cuh.

#include "af_optc.cuh"
#include "af_knobs.h"
#include "optc_tiles.cuh"

#include <mutex>

namespace nc {
namespace {

using namespace afo;

constexpr int GROUP8 = 32;                  // not a kernel of its own: groups of eight row tiles share the weights in L2 instead of four

struct Args {
    const uint32_t* aq; const float *asc, *asum; const uint4* w; const float* s_row; const uint32_t *sign_out, *sign_in2;
    void* out; float *out_scale, *out_sum;
    int M, N, K; float clamp; int group; bool accum;
    cudaStream_t stream;
};

template <int F>
void launch(const Args& a) {
    static std::once_flag once;
    std::call_once(once, [] {
        NC_CUDA_CHECK(cudaFuncSetAttribute(af_optc_bf16_kernel<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Smem))));
        NC_CUDA_CHECK(cudaFuncSetAttribute(af_optc_relu2_kernel<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Smem))));
    });
    const int grid = ((a.M + 255) >> 8) * (a.N >> 7);
    if (a.out_scale == nullptr)
        af_optc_bf16_kernel<F><<<grid, 256, sizeof(Smem), a.stream>>>(a.aq, a.asc, a.asum, a.w, a.s_row, a.sign_out, static_cast<__nv_bfloat16*>(a.out),
                                                                     a.M, a.N, a.K, a.group, a.accum);
    else
        af_optc_relu2_kernel<F><<<grid, 256, sizeof(Smem), a.stream>>>(a.aq, a.asc, a.asum, a.w, a.s_row, a.sign_out, a.sign_in2, static_cast<uint32_t*>(a.out),
                                                                      a.out_scale, a.out_sum, a.M, a.N, a.K, a.clamp, a.group);
}

bool dispatch(Args a, const LinearWeight& W) {
    const int knob = static_cast<int>(af(AF_OPTC_TILE));
    if (knob == 0 || static_cast<int>(W.fitq_code) != 2 || a.asum == nullptr || (W.N & 127) != 0 || (W.K & 127) != 0) return false;
    if (a.accum && W.fitq_sign_out == nullptr) return false;       // upstream's compiler may fuse the last product and the sum there
    a.w = a.w ? a.w : W.fitq_optc_shadow; a.s_row = W.fitq_s_row; a.sign_out = W.fitq_sign_out; a.N = W.N; a.K = W.K;
    a.group = (knob & GROUP8) ? 8 : 4;
    int f = knob & (GROUP8 - 1);
    // four scales per load: rows of the scale table have to start on 16 bytes
    if (((W.K >> 7) & 3) != 0 || (reinterpret_cast<uintptr_t>(a.asc) & 15) != 0) f &= ~SCREG;
    switch (f) {
        #define AF_OPTC_CASE(F) case F: launch<F>(a); return true;
        AF_OPTC_CASE(STAGGER)
        AF_OPTC_CASE(SPREAD)
        AF_OPTC_CASE(SCREG)
        AF_OPTC_CASE(EPI2)
        AF_OPTC_CASE(STAGGER | SPREAD)
        AF_OPTC_CASE(STAGGER | SPREAD | EPI2)
        AF_OPTC_CASE(STAGGER | SPREAD | SCREG | EPI2)
        AF_OPTC_CASE(PIPE | SPREAD)
        AF_OPTC_CASE(PIPE | SPREAD | EPI2)
        AF_OPTC_CASE(PIPE | SPREAD | SCREG | EPI2)
        #undef AF_OPTC_CASE
        default: return false;
    }
}

} // namespace

bool af_optc_bf16(const uint32_t* aq, const float* asc, const float* asum, const LinearWeight& W, const uint4* w_optc,
                  __nv_bfloat16* Y, int M, bool accumulate_y, cudaStream_t stream) {
    return dispatch(Args{aq, asc, asum, w_optc, nullptr, nullptr, nullptr, Y, nullptr, nullptr, M, 0, 0, 0.0f, 4, accumulate_y, stream}, W);
}

bool af_optc_relu2(const uint32_t* aq, const float* asc, const float* asum, const LinearWeight& W1, const uint4* w_optc, const uint32_t* w2_sign_in,
                   uint32_t* out_q, float* out_scale, float* out_sum, int M, float clamp, cudaStream_t stream) {
    return dispatch(Args{aq, asc, asum, w_optc, nullptr, nullptr, w2_sign_in, out_q, out_scale, out_sum, M, 0, 0, clamp, 4, false, stream}, W1);
}

} // namespace nc
