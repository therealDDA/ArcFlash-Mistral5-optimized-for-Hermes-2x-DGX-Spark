#pragma once
// ArcFlash routed expert kernels (src/af/moe_*.cu), called from launch_moe_fitq2_latent in src/kernels/fitq_kernels.cu.

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace nc {

// [AF:AF_MOE_CENSUS]
void af_moe_census(const int32_t* counts, const int32_t* chunks, int rows, int experts,
                   int hidden, int latent, int tile, cudaStream_t stream);
// [/AF]

// Same layout as FitqChunkMeta: rows start .. start + count - 1 of one expert. pad bit 0: last chunk of the expert, bit 1: only chunk.
struct AfMoeChunk {
    int32_t expert_id;
    int32_t start;
    int32_t count;
    int32_t pad;
};

// Buffers of one expert pass. H is the expert hidden width of this rank, L the latent width, both multiples of 128.
struct AfMoeArgs {
    const uint32_t*   x_q;           // [T, L/4] rotated int8 rows
    const float*      x_sc;          // [T, L/128]
    const int32_t*    gather_tok;    // [slots] row of x_q for every slot, grouped by expert
    const float*      gather_wt;     // [slots]
    const AfMoeChunk* chunks;
    const int32_t*    num_chunks;    // [1]
    const uint32_t*   w1_streams;    // [E, H/16, L/16, 28]
    const float*      w1_srow;       // [E, H]
    const uint32_t*   w1_sign_out;   // [E, H/32]
    const uint32_t*   w2_sign_in;    // [E, H/32]
    const uint32_t*   w2_streams;    // [E, L/16, H/16, 28]
    const float*      w2_srow;       // [E, L]
    uint32_t*         inter_q;       // [slots, H/4]
    float*            inter_sc;      // [slots, H/128]
    uint8_t*          og10;          // [slots, og10 slot bytes]
    int   H, L;
    float clamp_scale;
    int   l2_mode;                   // NC_FITQ2_MOE_M64_L2MODE semantics
    int   grid_chunks;               // upper bound of *num_chunks
};

// AF_MOE_M128: 128 row tiles, two N16 stripes per warp. The chunk list must be built with 128 row chunks.
//   1 = 4w2t: N128 per CTA, 4 warps, 2 CTAs per SM      2 = 8w2t: N256 per CTA, 8 warps, 1 CTA per SM
struct AfMoeM128Plan {
    int w1 = 0, w2 = 0;              // tile mode per kernel, 0 = upstream M64 kernels for both
    explicit operator bool() const { return w1 != 0; }
};
// Reads the AF_MOE_M128 knobs. Both modes are set or none, because W1 and W2 share one chunk list.
AfMoeM128Plan af_moe_m128_plan(int T, int H, int L);
void af_launch_moe_w1_m128(const AfMoeArgs& a, int mode, cudaStream_t stream);
void af_launch_moe_w2_og10_m128(const AfMoeArgs& a, int mode, cudaStream_t stream);

// AF_MOE_EPI_FAST: W1 on upstream's 64 row chunk list with the cheaper decoder and epilogue.
void af_launch_moe_w1_m64(const AfMoeArgs& a, cudaStream_t stream);

// AF_MOE_CHASE: W1 and W2 in one launch with a ring of chunk slots between them, see src/af/moe_chase.cu. The ring uses the first
// ring x 128 slots of inter_q and inter_sc, their final content is undefined.
struct AfMoeChase {
    int mode = 0;                    // tile mode as in AfMoeM128Plan, 0 = off
    int lag = 0, ring = 0;           // chunks, 0 <= lag < ring
    int quota = 0;                   // tiles per block
    uint32_t* state = nullptr;       // device scratch, cleared by the launch
    explicit operator bool() const { return mode != 0; }
};
AfMoeChase af_moe_chase_plan(const AfMoeM128Plan& tiles, int total_slots, int max_chunks, void* state, size_t state_bytes);
void af_launch_moe_chase(const AfMoeArgs& a, const AfMoeChase& c, cudaStream_t stream);

// Prints one line on stderr for every expert path that is taken for the first time, and one when a knob is set but cannot act, so
// that an A/B run can prove what it measured. Silent with all knobs at off and with AF_LOG_KNOBS=0. `og10_m64` tells whether
// the launch is on upstream's M64 path with og10 output, the only one that has 128 row tiles.
void af_moe_note_path(int T, const AfMoeM128Plan& tiles, const AfMoeChase& chase, bool epi_fast, bool og10_m64);

// AF_MOE_W2_NOATOMIC: one inverse permutation per top-10 routing and
// one weighted [slot, latent] row per split. Uses stream-private FITQ buffers.
void af_moe_w2_reduce(const float* partial, const int32_t* slot, float* out, int rows, int latent, int splits, cudaStream_t stream);

// AF_MOE_COMBINE: decode only, at most 16 rows, see src/af/moe_combine.cu. All buffers belong to the FITQ workspace of the stream or to the
// caller of launch_moe_fitq2_latent. Same bits as AF_MOE_W2_NOATOMIC.
constexpr int    AF_MOE_COMBINE_COUNTERS      = 512;         // entries of the workspace's self-resetting arrival counters
constexpr size_t AF_MOE_COMBINE_PARTIAL_BYTES = 1U << 20;    // the front of xrot_bf16, as in AF_MOE_W2_NOATOMIC
struct AfMoeCombine {
    const __nv_bfloat16* x;          // [T, L]
    const uint32_t* w1_sign_in;      // [L/32]
    const int32_t*  topk_ids;        // [T, 10]
    const float*    topk_weights;    // [T, 10]
    uint32_t*   x_q;                 // [T, L/4], prep writes it and W1 reads it
    float*      x_sc;                // [T, L/128]
    int32_t*    gather_tok;          // [T * 10]
    float*      gather_wt;           // [T * 10]
    AfMoeChunk* chunks;              // [T * 10]
    int32_t*    num_chunks;          // [1]
    int32_t*    slot;                // [T, 10] row of every route in the grouped order, -1 = invalid route
    const uint32_t* inter_q;         // [T * 10, H/4]
    const float*    inter_sc;        // [T * 10, H/128]
    const uint32_t* w2_streams;      // [E, L/16, H/16, 28]
    const float*    w2_srow;         // [E, L]
    const uint32_t* w2_sign_out;     // [E, L/32]
    float*          partial;         // [splits, T * 10, L]
    int32_t*        arrive;          // [L/128], zero before and after every launch
    float*          out_f32;         // [T, L]
    __nv_bfloat16*  out_bf16;        // [T, L], null: write out_f32, else out_f32 is left alone
    int T, H, L, num_experts;
};
bool af_moe_combine_fits(int T, int H, int L, int num_experts, int splits);
void af_launch_moe_prep_combine(const AfMoeCombine& a, cudaStream_t stream);
void af_launch_moe_w2_combine(const AfMoeCombine& a, int grid_chunks, int splits, cudaStream_t stream);

// For tests: the K128 scales of the last W1 output on this stream, [slots, H/128], unless AF_MOE_CHASE ran.
const float* af_moe_inter_scale(cudaStream_t stream);

// AF_MOE_PF_TURBO: bitmask of SAME_BITS prefill MoE optimizations (T >= 256).
//   1 = M128N128 K-loop, 2 = M128N128 dual-row epilogue, 4 = pipelined reduce_og10, 8 = setup + LPT chunk order
void af_launch_moe_w1_m128_turbo(const AfMoeArgs& a, int flags, cudaStream_t stream);
void af_launch_moe_w2_og10_m128_turbo(const AfMoeArgs& a, int flags, cudaStream_t stream);
void af_launch_moe_reduce_og10_turbo(const uint8_t* og10_buf, const int32_t* tok_to_slot, const int32_t* topk_ids,
                                     const uint32_t* w2_sign_out, void* out_bf16, int T, int L, int persist_grid, cudaStream_t stream);
void af_launch_moe_rot_quant_a8_turbo(const void* x_bf16, const uint32_t* sign_in, uint32_t* a_q, float* a_sc, int T, int L, cudaStream_t stream);
void af_launch_moe_hist_turbo(const int32_t* topk_ids, int32_t* exp_counts, int total_slots, cudaStream_t stream);
void af_launch_moe_prefix_chunks_lpt(const int32_t* exp_counts, int32_t* exp_offsets, int32_t* exp_cursor,
                                     AfMoeChunk* chunks, int32_t* num_chunks_out, int num_experts, int chunk_shift, int max_chunks, cudaStream_t stream);
void af_launch_moe_scatter_inv_turbo(const int32_t* topk_ids, const float* topk_weights, int32_t* exp_cursor,
                                     int32_t* gather_tok, float* gather_wt, int32_t* tok_to_slot, int total_slots, int top_k, cudaStream_t stream);

// AF_ARENA_QB_SLIM: chunk-wave W1 -> W2 execution over max_wave_slots (src/af/moe_inter_wave.cu, moe_pf_turbo.cu).
void af_launch_moe_w1_m128_turbo_wave(const AfMoeArgs& a, int ch0, int flags, cudaStream_t stream);
void af_launch_moe_w2_og10_m128_turbo_wave(const AfMoeArgs& a, int ch0, int flags, cudaStream_t stream);
void af_launch_moe_inter_wave(const AfMoeArgs& a, const AfMoeM128Plan& af128, int pf_turbo, int max_wave_slots, cudaStream_t stream);

// AF_MOE_WAVE_ACCUM: chunk-wave W1 -> W2 accumulating directly in FP32 into accum_f32, then f32 -> bf16 into out_latent.
void af_launch_moe_w2_f32accum_m128_turbo_wave(const AfMoeArgs& a, int ch0, int flags,
                                               const uint32_t* w2_sign_out, float* accum_f32, cudaStream_t stream);
void af_launch_moe_inter_wave_accum(const AfMoeArgs& a, const AfMoeM128Plan& af128, int pf_turbo, int max_wave_slots,
                                    const uint32_t* w2_sign_out, float* accum_f32, __nv_bfloat16* out_latent,
                                    int T, cudaStream_t stream);

} // namespace nc
