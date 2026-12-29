#pragma once

#include "af_qp_smqa.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace nc {

// inputs [n,4608] (local Q and KV), [n,4096] (other Q), where n=ceil(T/2).
// output [2,n,4096] in logical head order, independent of physical rank.
void launch_qp_smqa_h32(const __nv_bfloat16* inputs, const uint8_t* kv_cache, const int32_t* topk_indices,
                        __nv_bfloat16* output, int T, int start, int topk, int rank, cudaStream_t stream,
                        const uint32_t* kv_pages);

} // namespace nc
