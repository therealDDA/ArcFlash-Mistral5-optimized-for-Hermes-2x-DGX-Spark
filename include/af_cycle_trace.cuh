#pragma once

#include "af_cycle_trace.h"
#include <cuda_runtime.h>

namespace nc {
struct DraftLaneDesc;
struct DraftRowStats;

namespace afcycle {
void mark(uint64_t* dst, cudaStream_t stream);
void routes(Frame* dst, int block, bool split, const int32_t* ids, int rows, cudaStream_t stream);
void wave_start(Frame* frame, int depth, int width, cudaStream_t stream);
void wave_end(Frame* frame, int depth, int width, const DraftLaneDesc* desc, const DraftRowStats* stats, cudaStream_t stream);
} // namespace afcycle
} // namespace nc
