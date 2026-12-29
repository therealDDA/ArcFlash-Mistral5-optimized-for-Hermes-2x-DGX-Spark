#pragma once
// AF_STRICT_SUMS: a debug switch that makes two runs of the same request on the same engine give the same bits.
//
// Upstream leaves four things to the order in which blocks happen to finish: float atomicAdd into the row sums of the feed forward
// layers, float atomicAdd of ten experts into one token row, the order and the ties of the DSA top-k lists that attention sums over, and,
// without the PCA draft head, which draft candidates are kept when a rank has more of them than places.
// Nothing here changes an upstream kernel. The launchers run the same kernels as always, and the ones declared below run behind them
// and put the result into one fixed order. The kernels are in src/af/strict_sums.cu, the calls are marked [AF:AF_STRICT_SUMS].

#include "nc_kernels.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace nc {

bool af_strict();   // the switch, read when a launch is made (or captured)
// Allocates what the launchers below need on this stream. Not possible while a graph is being captured, so the engine calls it at the start.
void af_strict_prepare(cudaStream_t stream, int latent_dim);

// a8_sum[m] = sum over the 128 wide blocks b = 0, 1, ... of a8_scale[m][b] * (sum of the INT8 values of the block), which is what the
// feed forward kernels add up in arrival order. This is their own result for one possible order. The sum of the normal kernel goes in and is checked:
// if no order of these additions can give it, it stays as it is and is counted, so that this switch never hides a wrong sum.
void af_strict_row_sums(const uint32_t* a8_q, const float* a8_scale, float* a8_sum, int M, int N, cudaStream_t stream);

// One output row per expert slot instead of one per token. The W2 kernels get `id` (0, 1, 2, ...) as their list of target rows and
// `out` as their output, so at most two halves of the same product meet in one cell, and two addends have no order.
struct AfStrictSlots {
    int32_t* id  = nullptr;   // [AF_STRICT_MAX_SLOTS]
    float*   out = nullptr;   // [AF_STRICT_MAX_SLOTS, L], zero
    int      L   = 0;
};
constexpr int AF_STRICT_MAX_SLOTS = 320;                                       // 32 rows, 10 experts each
AfStrictSlots af_strict_slots(int total_slots, int L, cudaStream_t stream);    // launches the kernel that clears `out`
// out_accum[t] = sum over the slots p = 0, 1, ... with gather_tok[p] == t. Without a list slot p belongs to row p / top_k. Upstream groups
// slots by expert, so a row adds its experts in the order of their numbers, however the slots of one expert are arranged.
void af_strict_reduce_slots(const AfStrictSlots& slots, const int32_t* gather_tok, int total_slots, int top_k, float* out_accum, int T, int L,
                            cudaStream_t stream);

// DSA top-k lists: positions in ascending order, ties at the edge go to the lowest positions. The list of the normal kernels goes in and is
// checked: if it is not one of the correct answers it stays as it is and is counted, so that this switch never hides a wrong selection.
// Rows with no more than topk positions keep their upstream list 0, 1, 2, ...
void af_strict_topk_dense(const float* scores, int stride, int32_t* topk_indices, int T, int start_pos, int topk, cudaStream_t stream, int row_gap = 0);
void af_strict_topk_lanes(const float* scores, const SmqaLaneBatch* d_batch, int num_lanes, int max_rows, int32_t* topk_indices, int topk,
                          cudaStream_t stream);
struct AfStrictCands {        // what the long prefill path keeps per row (DsaPrefillArena)
    const void*     cand;     // [rows, cand_cap] pairs of score and position, all scores above tau
    const uint32_t* eq_keys;  // [rows, topk] positions with score tau
    const uint32_t* gt_cnt;
    const uint32_t* eq_cnt;
    int             cand_cap;
};
// Rows whose candidates do not hold every tie are scored and selected again, with the formula of the upstream repair kernel.
void af_strict_topk_cands(const AfStrictCands& c, const uint8_t* q_fp8, const float* weights, const uint8_t* idx_k_cache,
                          const uint32_t* page_table, int n_heads, int32_t* topk_indices, int T, int start_pos, int topk, cudaStream_t stream, int row_gap = 0);

// Draft candidates of this rank, instead of dist_draft_local_compact_kernel: the columns that pass min_p, in ascending order. Of more than
// max_k the lowest ones stay. The count goes on beyond max_k, as upstream's does.
struct RdmaSparsePair;
void af_strict_draft_pairs(const float* logits, int B, int cols, int col0, int max_k, const DraftLaneDesc* descs, const float* tile_max,
                           RdmaSparsePair* pairs, int32_t* cnts, int32_t* prop_slots, cudaStream_t stream);

struct AfStrictStats {
    uint32_t lists, ties, rescans, wrong;   // rows put in order, of these with ties at the edge, scored again, not a correct top-k
    uint32_t sums;                          // row sums of the feed forward layers that no order gives
};
AfStrictStats af_strict_stats();
void          af_strict_report(int rank);   // one line on stderr when the numbers have changed

// Durations that decide how prefill and decoding share time. With the switch on the scheduler sees `nominal` instead of the clock.
double af_strict_ms(double measured, double nominal);

} // namespace nc
