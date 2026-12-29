#pragma once
#include "nc_types.h"

namespace nc {

// For the TP2 sequence trunk. The all-reduced expert output must pass
// through RMSNorm and the rank's K slice before joining the shared branch.
struct AfShared16 {
    const __nv_bfloat16* latent;
    const __nv_bfloat16* norm;
    float eps;
    const LinearWeight& up;
    const uint4* expanded;
    int offset, slice;
    cudaEvent_t ready;
};

// Declines without launching anything. Otherwise replaces one shared
// FFN unit and its accumulating routed-up projection, including the wait.
bool af_shared16_prefill(const uint32_t* aq, const float* asc, const float* asum,
                         const LinearWeight& w1, const LinearWeight& w2, __nv_bfloat16* out,
                         int rows, float clamp, cudaStream_t stream, const AfShared16& routed);

// INT8 operands in the layout of the expanded FITQ2 prefill kernels.
// A null sum selects FQ6. Only FQ5 has a zero-point correction.
struct AfShared16Operand {
    const uint32_t* q;
    const float *scales, *sum;
    const uint4* weight;
    const float* row;
    const uint32_t* sign;
    int k;
};

void af_shared16_launch(AfShared16Operand shared, AfShared16Operand routed,
                        __nv_bfloat16* out, int m, int n, cudaStream_t stream);

} // namespace nc
