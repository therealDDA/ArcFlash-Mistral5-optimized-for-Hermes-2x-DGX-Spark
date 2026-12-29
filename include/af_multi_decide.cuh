#pragma once
// Host stubs of the decide kernels in src/af/af_multi_decide.cu, for cudaGraphAddNode. The argument lists are the ones of
// fused_multi_decide_d1/d2/d3_kernel in engine.cu.

#include <cuda_runtime_api.h>
#include <cstdint>

namespace nc {

struct DraftRowStats;
struct FusedMultiSpecCfg;
struct FusedMultiSpecState;

// Rank 0 only, after the captured wave and before its depth broadcast.
void launch_af_even2_plan(int depth, const DraftRowStats* stats, const FusedMultiSpecCfg* cfg,
                          FusedMultiSpecState* state, int32_t* chosen_k, cudaStream_t stream);

void* af_multi_decide_d1_func();
void* af_multi_decide_d2_func();
void* af_multi_decide_d3_func();

} // namespace nc
