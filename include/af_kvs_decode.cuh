#pragma once
// AF_KV_SPLIT_DECODE=1, device side: attention of decode rows over a history that is split between two ranks. The protocol and its
// sizes are in af_kv_split.h, the kernels in src/af/af_kvs_decode.cu. Engine code uses the kvs_qp_* members of NemoChonkEngine.

#include "af_kv_split.cuh"
#include "nc_kernels.cuh"

namespace nc {

static_assert(SmqaLaneBatch::MAX_LANES == KVS_QP_ROWS, "one lane per query row must fit a lane batch");

// AF_KVS_DECODE_32H bitmask flags (SAME_BITS, GRAPH)
constexpr int KVS_DEC32H_ATTN  = 1;   // single-pass 32-head split-KV attention (2 CTAs/SM)
constexpr int KVS_DEC32H_WO_A8 = 2;   // fused af_kvs_merge -> FITQ2 smqa.wo A8 rotation + quantization
constexpr int KVS_DEC32H_L2PF  = 4;   // RdmaPfPlan L2 prefetch of smqa.wo during split-KV RDMA waits

// The query rows of a graph or layer call in the coordinates of this rank. Built on the GPU from the lane batch, because the fused
// graphs write lengths and row counts of their batches while they run.
struct KvsRows {
    // Every query row longer than KVS_TOPK is a lane of one row that ends at its last own row. The scorer and the top-K selection of
    // the replicated path then work on own rows without a change. Shorter rows have rows[g] = 0.
    SmqaLaneBatch local;
    int32_t       len[KVS_QP_ROWS];       // global length V, 0 = row not in use
    int32_t       n_local[KVS_QP_ROWS];   // own rows below V
    uint32_t      hash;                   // of len[], equal on both ranks
    uint16_t      ordinal_end[KVS_QP_ROWS]; // AF_KV_BULK_PREFIX, inclusive scan in 64-byte units
};
static_assert(KVS_QP_ROWS * KVS_TOPK / KVS_BULK_UNIT <= 65535);
static_assert(sizeof(KvsRows) <= 1536, "use the existing 256-byte rounded row scratch");

// ---- Parts of the replicated decode path, defined in src/kernels/sparse_mqa_kernels.cu ----
constexpr int KVS_QP_MAX_SPLITS = 12;
struct DsaDecodeParts {
    float* o;          // [KVS_QP_ROWS, KVS_QP_MAX_SPLITS, 16, 256] unnormalized outputs of the split-K attention
    float* m;          // [KVS_QP_ROWS, KVS_QP_MAX_SPLITS, 16] largest score of a part, in nats
    float* l;          // [KVS_QP_ROWS, KVS_QP_MAX_SPLITS, 16] sum of exp(score - m)
    int    sm_count;
};
DsaDecodeParts dsa_decode_parts();        // allocates the buffers on the first call, never call it during a graph capture
void launch_dsa_decode_score8(const uint8_t* q_fp8, const float* weights, const SmqaLaneBatch* d_batch, int num_lanes, int max_rows,
                              int cache_layer_idx, float* scores, int skip_len, cudaStream_t stream);   // rows of at most skip_len keys are left out
void launch_dsa_decode_select(const float* scores, const SmqaLaneBatch* d_batch, int num_lanes, int max_rows, int32_t* topk_indices,
                              int topk, cudaStream_t stream);

} // namespace nc
