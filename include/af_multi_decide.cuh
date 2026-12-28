#pragma once
// Host stubs of the decide kernels in src/af/af_multi_decide.cu, for cudaGraphAddNode. The argument lists are the ones of
// fused_multi_decide_d1/d2/d3_kernel in engine.cu.

namespace nc {

void* af_multi_decide_d1_func();
void* af_multi_decide_d2_func();
void* af_multi_decide_d3_func();

} // namespace nc
