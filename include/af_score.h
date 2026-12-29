#pragma once
// Judges rows of logits for the score command, see include/af_admin.h.

#include <cstdint>
#include <cuda_runtime.h>

namespace nc {

// For each of the rows: nll = -log softmax(logits)[target], top = first index of the largest logit. Equal logits give equal bits.
// If supplied, gap is max(logits) - logits[target] on that same row, in nats before any temperature scaling.
void af_launch_score(const float* logits, int vocab, int rows, const int32_t* target, float* nll, int32_t* top,
                     cudaStream_t stream, float* gap = nullptr);

} // namespace nc
