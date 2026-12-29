#pragma once
// [AF:AF_GDP_WY3] Second generation of the GDP preparation and scan kernels for prefill (20 local heads). Same results as
// launch_gdp_fused_conv_wy() bit for bit, see src/af/gdp_wy3.cu.
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace nc {

// Runs preparation and scan of T rows in `slab` when AF_GDP_WY3 is on and the shape is supported. Returns false when the caller has to use
// its own kernels, nothing has been launched then. The caller updates conv_state afterwards.
// There is one slab and one set of counters per process, so two calls must not overlap: use one stream, or order the streams with events. The
// parent has the same limit because of the slab.
bool af_gdp_wy3(const __nv_bfloat16* qkv_in, int in_row_stride, const __nv_bfloat16* conv_w, const __nv_bfloat16* conv_state,
                const __nv_bfloat16* decay_beta, const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, float* ssm_state,
                __nv_bfloat16* out, int T, cudaStream_t stream, int n_heads, float decay_lower_bound, void* slab, size_t slab_bytes);

// For tests/af/bench_layers.cu: 1 launches only the preparation, 2 only the scan, 0 both. Applies to AF_GDP_WY3=1 and to the parent's kernels.
void set_gdp_wy_part_for_bench(int part);
int  gdp_wy_part_for_bench();
// Launch shapes for a GPU with this many SMs, 0: ask the driver. The emulator reports 20
void set_gdp_wy3_sms_for_test(int sms);

} // namespace nc
