#pragma once
// DSA index scorer for 8 heads that reads every key once for all query rows (AF_DSA_WIDE8, AF_DSA_SHARED8). The kernels are in
// src/af/af_dsa_wide8.cu.

#include "nc_kernels.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace nc {

// Which keys the scorer walks. The default is the full sequence through batch.page_table.
// With a split KV cache (AF_KV_SPLIT) a rank scores the keys it owns: split_rank is that rank, page_table[l] + table_delta must be
// its local page -> physical page table, and the score of the global position p lands in column ((p >> 9) << 8) | (p & 255).
// A row is scored when its global length exceeds topk, so both ranks agree on it.
struct AfDsaKeys {
    int split_rank  = -1;
    int table_delta = 0;
};

// Query rows per lane, more go to the scalar kernel. 7 is a decode step with 6 copied tokens. The kernel holds 8 rows, but above 7 the
// replicated path takes another top-k selector (launch_dsa_indexer_score_topk_lanes_dev).
constexpr int AF_DSA_WIDE8_MAX_ROWS = 7;

// Same outputs as dsa_indexer_score_lanes_dev_kernel<8> up to the order of the float additions. Graph safe: the grid depends on
// sm_count only, rows and lengths come from the batch. `shared` scores prefix pages that several lanes map to the same physical
// page once for all of them.
void launch_af_dsa_wide8(
    const uint8_t* q_fp8,               // [rows, 8, 128]
    const float* weights,               // [rows, 8]
    const SmqaLaneBatch* d_batch,
    int num_lanes, int cache_layer_idx,
    float* scores,                      // [rows, batch.score_stride]
    int topk, int sm_count, bool shared,
    cudaStream_t stream,
    AfDsaKeys keys = {});

} // namespace nc
