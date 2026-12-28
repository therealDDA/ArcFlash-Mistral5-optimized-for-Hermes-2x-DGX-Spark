// See af_row_guard.h.
#include "af_row_guard.h"

#include "nc_engine.h"

namespace nc {
namespace {

// One block per row. Compares bits, not numbers, so --use_fast_math has no say in it. `bad` is host memory: a healthy row writes nothing.
__global__ void af_row_guard_kernel(const uint32_t* __restrict__ hidden, int words, int32_t* __restrict__ bad)
{
    __shared__ uint32_t s_inf[8], s_any[8];
    const uint32_t* row = hidden + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(words);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    bool inf = false;
    uint32_t any = 0;
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
        const uint32_t w = row[i];  // two BF16
        inf |= (w & 0x7f800000u) == 0x7f800000u || (w & 0x7f80u) == 0x7f80u;
        any |= w & 0x7fff7fffu;
    }
    const uint32_t m_inf = __ballot_sync(0xffffffffu, inf), m_any = __ballot_sync(0xffffffffu, any != 0);
    if ((threadIdx.x & 31) == 0) { s_inf[warp] = m_inf; s_any[warp] = m_any; }
    __syncthreads();
    if (threadIdx.x != 0) return;
    uint32_t all_inf = 0, all_any = 0;
    for (int w = 0; w < 8; ++w) { all_inf |= s_inf[w]; all_any |= s_any[w]; }
    if (all_inf) bad[blockIdx.x] = ROW_NOT_FINITE;
    else if (!all_any) bad[blockIdx.x] = ROW_ALL_ZERO;
}

} // namespace

void af_launch_row_guard(const __nv_bfloat16* hidden, int dim, int rows, int32_t* bad, cudaStream_t stream) {
    if (rows <= 0) return;
    af_row_guard_kernel<<<rows, 256, 0, stream>>>(reinterpret_cast<const uint32_t*>(hidden), dim / 2, bad);
    NC_CUDA_CHECK(cudaGetLastError());
}

void NemoChonkEngine::af_row_guard(const __nv_bfloat16* hidden, int rows, int32_t* bad) {
    if (!tp_.active() || tp_.is_master()) af_launch_row_guard(hidden, weights_.cfg.dim, rows, bad, main_stream_);
}

} // namespace nc
