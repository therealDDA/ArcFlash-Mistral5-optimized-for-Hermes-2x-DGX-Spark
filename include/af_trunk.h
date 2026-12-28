#pragma once
// Launchers of the prefill trunk knobs that live in src/af.

#include <cstdint>

#include <cuda_runtime.h>

#include "af_trunk_plan.h"
#include "nc_rdma.h"

namespace nc {

// [AF:DSA_AG_PACK] One round of the DSA top-k all-gather for two ranks with positions sent as 16 low bits plus
// af_dsa_high_bits(end_pos) high bits. end_pos is larger than every position in the round and must be the same on both ranks.
// The round goes out in equal messages that fit a slot, at most two of them in flight, and is closed at the end.
void launch_af_dsa_topk_allgather_packed(
    const RdmaDevChannel& ch,
    int32_t* idx_topk_long,     // [T_long, topk], owned rows filled, rows of the peer are written
    int topk,
    const DsaSpRound& round,
    int64_t end_pos,
    cudaStream_t stream);

} // namespace nc
