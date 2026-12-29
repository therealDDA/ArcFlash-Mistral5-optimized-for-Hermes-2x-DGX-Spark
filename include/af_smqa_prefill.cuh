#pragma once
// Faster prefill kernels of the sparse attention with 16 local heads (AF_SMQA_V3) and of its index with 8 heads (AF_DSA_PIPE).
// The kernels are in src/af/af_smqa_prefill.cu.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace nc {

// Pages that a page table of AF_SMQA_V3 can tell apart: the kernel keeps page * 256 + row in 32 bits, and the highest value means "no row"
constexpr uint32_t AF_SMQA_MAX_PAGES = UINT32_MAX >> 8;

// Scratch that AF_SMQA_SEG needs for `rows` rows per group
size_t af_smqa_seg_bytes(int rows);
// AF_SMQA_SEG=-1 for T rows behind start_pos: tiles of 32 selected keys per segment, 64 = whole rows
int af_smqa_auto_tiles(int start_pos, int T);

// Same arguments, tiles, operand order and sums as sparse_mqa_fp8_attn_tc_v2_kernel<16, true>. `scratch` holds the partial sums between
// the segments of a row and may be any buffer that no other stream touches meanwhile. False: this call is not covered, nothing was launched.
bool launch_af_smqa_prefill(
    const __nv_bfloat16* qkv,       // [T, 16 * 256 + 512]
    const uint8_t* kv_cache,        // pages of 256 rows of 528 bytes
    const int32_t* topk_indices,    // [T, topk]
    __nv_bfloat16* out,             // [T, 16, 256]
    int T, int start_pos, int topk,
    const uint32_t* page_table, void* scratch, size_t scratch_bytes, cudaStream_t stream);

// Buffers of the certified top-k, one macro of up to 512 rows
struct AfDsaCands {
    const float* tau;
    void*        cand;              // [rows, cap] of {float score, uint32_t key}
    uint32_t    *eq_keys, *gt_cnt, *eq_cnt;
    int          cap;
};

// dsa_prefill_persist_compact_kernel<true, 8>: every position above the threshold of its row, in the order of the atomics
void launch_af_dsa_pipe(
    const uint8_t* q_fp8, const float* weights, const uint8_t* idx_k_cache, const AfDsaCands& c,
    int T_macro, int start_pos, int topk, int q_tiles, int k_parts, const uint32_t* page_table, cudaStream_t stream, int row_gap = 0);

// dsa_prefill_certify_topk_kernel with the scores in registers instead of four reads of the list
void launch_af_dsa_certify(
    const AfDsaCands& c, int32_t* topk_indices, int32_t* repair_ids, uint32_t* repair_cnt,
    int T_macro, int start_pos, int topk, cudaStream_t stream, int row_gap = 0);

} // namespace nc
