#pragma once
// Kernels of the MTP hidden adapter, src/af/mtp_adapter.cu. All launches may be captured into a graph.
#include "nc_kernels.cuh"

namespace nc {

// h_hat[i] = adapter(h[i], anchor[desc[i].logical_lane], desc[i].draft_depth) for rows 0 <= i < rows. h, h_hat [rows, dim], anchor [lanes, dim],
// z [rows, 256] scratch. Depths past the last one of the adapter use the last one.
void af_launch_mtp_adapter(const __nv_bfloat16* h, const __nv_bfloat16* anchor, int lanes, const MtpAdapterWeights& w, const DraftLaneDesc* desc, int rows,
                           float* z, __nv_bfloat16* h_hat, cudaStream_t stream);

// Copies row i of h [rows, dim] to out[desc[i].draft_depth][desc[i].logical_lane] of [depths, lanes, dim]. depths = 1 ignores the depth of the row.
void af_launch_mtp_scatter(const __nv_bfloat16* h, const DraftLaneDesc* desc, int rows, __nv_bfloat16* out, int dim, int lanes, int depths, cudaStream_t stream);

} // namespace nc
