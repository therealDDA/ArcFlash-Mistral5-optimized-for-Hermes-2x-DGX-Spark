#pragma once
// AF_OPTC_TILE: faster schedules of the 256 x 128 prefill tile for FITQ2 matrices with int8 weights, see src/af/optc_tiles.cuh.

#include <cstdint>
#include <cuda_runtime.h>
#include "nc_types.h"

namespace nc {

// Both return false without launching anything when the knob is off or the matrix does not qualify. The caller then takes upstream's kernel.
// sum: row sums for the zero point of the 5 bit code. The output is bit identical to upstream's.
bool af_optc_bf16(const uint32_t* aq, const float* asc, const float* asum, const LinearWeight& W, const uint4* w_optc,
                  __nv_bfloat16* Y, int M, bool accumulate_y, cudaStream_t stream);
bool af_optc_relu2(const uint32_t* aq, const float* asc, const float* asum, const LinearWeight& W1, const uint4* w_optc, const uint32_t* w2_sign_in,
                   uint32_t* out_q, float* out_scale, float* out_sum, int M, float clamp, cudaStream_t stream);

} // namespace nc
