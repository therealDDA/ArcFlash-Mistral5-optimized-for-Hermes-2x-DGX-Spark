// Decide kernels of the multi lane fused graph with copy, greedy and draftless lanes (AF_MULTI_*). The policy lives in
// include/af_multi_decide.h, this file writes its result into the descriptors that the next graph nodes read. Every kernel
// is one thread. AF_MULTI_EVEN2 sends rank 0's choices to both descriptor writers.

#include "af_multi_decide.cuh"
#include "af_even2.h"
#include "nc_kernels.cuh"

#include <cuda_runtime.h>

namespace nc {

namespace {

template <int Depth>
__global__ void even2_plan_kernel(const DraftRowStats* stats, const FusedMultiSpecCfg* cfg,
                                 FusedMultiSpecState* state, int32_t* chosen_k) {
    if constexpr (Depth == 0) afm::plan_even2_d1(*cfg, stats, *state, chosen_k);
    else                      afm::plan_even2_d2(*cfg, stats, *state, chosen_k);
}

__device__ void write_wave(
    const FusedMultiSpecCfg& cfg, int depth, int m, const int32_t* active,
    int32_t* d_idx_map, DraftLaneDesc* d_descs, SmqaLaneBatch* d_smqa)
{
    for (int ai = 0; ai < m; ++ai) {
        const int  b      = active[ai];
        const bool greedy = afm::greedy_of(cfg, b);
        d_idx_map[ai] = b * afm::WIN + depth;

        DraftLaneDesc dd{};
        dd.prop_slot    = greedy ? -1 : (b * afm::PROP + depth);
        dd.out_win_idx  = b * afm::WIN + depth + 1;
        dd.logical_lane = b;
        dd.draft_depth  = depth;
        dd.temperature  = cfg.draft_temp[b][depth];
        dd.min_p        = cfg.draft_minp[b][depth];
        dd.greedy       = greedy ? 1 : 0;
        dd.rng_key      = cfg.rng_key[b];
        dd.rng_step     = cfg.rng_step[b];
        d_descs[ai]     = dd;

        d_smqa->row0[ai]       = ai;
        d_smqa->rows[ai]       = 1;
        d_smqa->start_pos[ai]  = cfg.mtp_base_pos[b] + depth;
        d_smqa->kv_cache[ai]   = cfg.kv_cache[b];
        d_smqa->idx_cache[ai]  = cfg.idx_cache[b];
        d_smqa->page_table[ai] = cfg.page_table[b];
    }
    d_smqa->num_lanes            = m;
    d_smqa->max_rows             = 1;
    d_smqa->total_rows           = m;
    d_smqa->score_stride         = cfg.mtp_score_stride;
    d_smqa->kv_layer_stride_rows = cfg.kv_layer_stride_rows;
}

__device__ void write_trunk(
    const FusedMultiSpecCfg& cfg,
    const int32_t* d_chosen_k,
    cudaGraphConditionalHandle h_sw_trunk,
    int32_t* d_pack_map,
    GdpRingLaneBatch* d_gdp_batch,
    SmqaLaneBatch* d_smqa_trunk,
    ParallelVerifyRowDesc* d_pv_rows,
    ParallelVerifyLaneDesc* d_pv_lanes)
{
    const int B = cfg.B;
    int r0 = 0, max_rows = 1;
    for (int b = 0; b < B; ++b) {
        const int  k      = d_chosen_k[b];
        const int  w      = k + 1;
        const bool greedy = afm::greedy_of(cfg, b);
        const bool copy   = afm::kind_of(cfg, b) == afm::KIND_COPY;
        const int  mode   = (greedy || k == 0) ? 0 : (copy ? 1 : 2);   // proposal kind of rows 0..k-1
        if (w > max_rows) max_rows = w;
        d_gdp_batch->row0[b]  = r0;
        d_gdp_batch->rows[b]  = w;
        d_smqa_trunk->row0[b] = r0;
        d_smqa_trunk->rows[b] = w;

        if (cfg.is_master != 0) {
            ParallelVerifyLaneDesc ld{};
            ld.row0        = r0;
            ld.k           = k;
            ld.prop_mode   = mode;
            ld.prop_base   = b * afm::PROP;
            ld.win_base    = b * afm::WIN;
            ld.temperature = cfg.target_temp[b];
            ld.min_p       = cfg.target_minp[b];
            ld.greedy      = greedy ? 1 : 0;
            ld.rng_key     = cfg.rng_key[b];
            ld.rng_step    = cfg.rng_step[b];
            ld.k_sparse    = (mode == 2) ? k : 0;
            d_pv_lanes[b]  = ld;
        }
        for (int i = 0; i < w; ++i) {
            d_pack_map[r0 + i] = b * afm::WIN + i;
            ParallelVerifyRowDesc rd{};
            rd.lane_idx      = b;
            rd.row_pos       = i;
            rd.prop_mode     = (i < k) ? mode : 0;
            rd.prop_slot     = (i < k && mode == 2) ? (b * afm::PROP + i) : -1;
            rd.draft_win_idx = (i < k) ? (b * afm::WIN + i + 1) : -1;
            rd.temperature   = cfg.target_temp[b];
            rd.min_p         = cfg.target_minp[b];
            rd.greedy        = greedy ? 1 : 0;
            rd.rng_key       = cfg.rng_key[b];
            rd.rng_step      = cfg.rng_step[b];
            d_pv_rows[r0 + i] = rd;
        }
        r0 += w;
    }
    // A shared trunk graph verifies af_lanes lanes. Give the missing ones a valid row 0 without draft: the verifier then
    // writes accepted = 0 for them and nobody reads it. All other lane kernels stop at num_lanes.
    if (cfg.is_master != 0) {
        for (int b = B; b < cfg.af_lanes; ++b) {
            ParallelVerifyLaneDesc ld{};
            ld.temperature = 1.0f;
            ld.k_sparse    = 0;
            d_pv_lanes[b]  = ld;
        }
    }
    d_smqa_trunk->max_rows   = max_rows;
    d_smqa_trunk->total_rows = r0;
    if (h_sw_trunk != 0) {
        cudaGraphSetConditional(h_sw_trunk, static_cast<unsigned int>(r0 - afm::first_trunk_rows(B, cfg.af_flags)));
    }
}

__global__ void af_multi_decide_d1_kernel(
    cudaGraphConditionalHandle h_sw_d1,
    cudaGraphConditionalHandle h_sw_d2,
    cudaGraphConditionalHandle h_sw_trunk,
    const DraftRowStats* __restrict__ d_stats,
    const FusedMultiSpecCfg* __restrict__ d_cfg,
    FusedMultiSpecState* __restrict__ d_state,
    int32_t* __restrict__ d_chosen_k,
    int32_t* __restrict__ d_idx_map_d1,
    DraftLaneDesc* __restrict__ d_descs_d1,
    SmqaLaneBatch* __restrict__ d_smqa_d1,
    int32_t* __restrict__ d_pack_map,
    GdpRingLaneBatch* __restrict__ d_gdp_batch,
    SmqaLaneBatch* __restrict__ d_smqa_trunk,
    ParallelVerifyRowDesc* __restrict__ d_pv_rows,
    ParallelVerifyLaneDesc* __restrict__ d_pv_lanes)
{
    const int m1 = afm::graph_d1(*d_cfg, d_stats, *d_state, d_chosen_k);
    write_wave(*d_cfg, 1, m1, d_state->active_d1, d_idx_map_d1, d_descs_d1, d_smqa_d1);
    cudaGraphSetConditional(h_sw_d1, static_cast<unsigned int>(m1));
    if (m1 == 0) {
        cudaGraphSetConditional(h_sw_d2, 0u);
        write_trunk(*d_cfg, d_chosen_k, h_sw_trunk, d_pack_map, d_gdp_batch, d_smqa_trunk, d_pv_rows, d_pv_lanes);
    }
}

__global__ void af_multi_decide_d2_kernel(
    cudaGraphConditionalHandle h_sw_d2,
    cudaGraphConditionalHandle h_sw_trunk,
    const DraftRowStats* __restrict__ d_stats,
    const FusedMultiSpecCfg* __restrict__ d_cfg,
    FusedMultiSpecState* __restrict__ d_state,
    int32_t* __restrict__ d_chosen_k,
    int32_t* __restrict__ d_idx_map_d2,
    DraftLaneDesc* __restrict__ d_descs_d2,
    SmqaLaneBatch* __restrict__ d_smqa_d2,
    int32_t* __restrict__ d_pack_map,
    GdpRingLaneBatch* __restrict__ d_gdp_batch,
    SmqaLaneBatch* __restrict__ d_smqa_trunk,
    ParallelVerifyRowDesc* __restrict__ d_pv_rows,
    ParallelVerifyLaneDesc* __restrict__ d_pv_lanes)
{
    const int m2 = afm::graph_d2(*d_cfg, d_stats, *d_state, d_chosen_k);
    write_wave(*d_cfg, 2, m2, d_state->active_d2, d_idx_map_d2, d_descs_d2, d_smqa_d2);
    cudaGraphSetConditional(h_sw_d2, static_cast<unsigned int>(m2));
    write_trunk(*d_cfg, d_chosen_k, h_sw_trunk, d_pack_map, d_gdp_batch, d_smqa_trunk, d_pv_rows, d_pv_lanes);
}

__global__ void af_multi_decide_d3_kernel(
    cudaGraphConditionalHandle h_if_d3,
    cudaGraphConditionalHandle h_sw_trunk,
    const DraftRowStats* __restrict__ d_stats,
    const FusedMultiSpecCfg* __restrict__ d_cfg,
    FusedMultiSpecState* __restrict__ d_state,
    int32_t* __restrict__ d_chosen_k,
    int32_t* __restrict__ d_idx_map_d3,
    DraftLaneDesc* __restrict__ d_descs_d3,
    SmqaLaneBatch* __restrict__ d_smqa_d3,
    int32_t* __restrict__ d_pack_map,
    GdpRingLaneBatch* __restrict__ d_gdp_batch,
    SmqaLaneBatch* __restrict__ d_smqa_trunk,
    ParallelVerifyRowDesc* __restrict__ d_pv_rows,
    ParallelVerifyLaneDesc* __restrict__ d_pv_lanes)
{
    const int best_b = afm::decide_d3(*d_cfg, d_stats, *d_state, d_chosen_k);
    if (best_b >= 0) {
        write_wave(*d_cfg, 3, 1, d_state->active_d3, d_idx_map_d3, d_descs_d3, d_smqa_d3);
        cudaGraphSetConditional(h_if_d3, 1u);
        write_trunk(*d_cfg, d_chosen_k, h_sw_trunk, d_pack_map, d_gdp_batch, d_smqa_trunk, d_pv_rows, d_pv_lanes);
    } else {
        cudaGraphSetConditional(h_if_d3, 0u);
    }
}

} // namespace

// The descriptor host test includes this file as C++ and calls the kernel bodies directly.
#ifdef __CUDACC__
void launch_af_even2_plan(int depth, const DraftRowStats* stats, const FusedMultiSpecCfg* cfg,
                          FusedMultiSpecState* state, int32_t* chosen_k, cudaStream_t stream) {
    if (depth == 0) even2_plan_kernel<0><<<1, 1, 0, stream>>>(stats, cfg, state, chosen_k);
    else            even2_plan_kernel<1><<<1, 1, 0, stream>>>(stats, cfg, state, chosen_k);
}
#endif

void* af_multi_decide_d1_func() { return reinterpret_cast<void*>(af_multi_decide_d1_kernel); }
void* af_multi_decide_d2_func() { return reinterpret_cast<void*>(af_multi_decide_d2_kernel); }
void* af_multi_decide_d3_func() { return reinterpret_cast<void*>(af_multi_decide_d3_kernel); }

} // namespace nc
