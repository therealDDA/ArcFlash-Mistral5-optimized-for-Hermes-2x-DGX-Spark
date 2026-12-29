// Query-parallel SMQA for the TP2 sequence trunk. See af_qp_smqa.h for
// the compact row layout. The ordinary TP2 projections remain in use for
// decode, packed prompts and every chunk outside this trunk.
#include "af_qp_smqa.cuh"
#include "nc_engine.h"

namespace nc {

void NemoChonkEngine::run_sparse_mqa_layer_qp_tp2(const SparseMqaLayerWeights& smqa, int layer, const __nv_bfloat16* owned,
                                                  int T, int start, __nv_bfloat16* partials, int slot) {
    const auto& c = weights_.cfg;
    const auto& st = slots_[slot];
    const SeqPart sp(T, SEQ_TRUNK_WORLD);
    const int n = sp.n_owned, rank = tp_.rank();

    // Consume the matching history once, before any write to a partially
    // filled page. Both maps may be different when KV is split.
    KvsLayer cache;
    if (kvs_.on) {
        cache = kvs_layer(layer, slot, start, T);
    } else {
        cache = {st.smqa_kv_cache + size_t(layer) * st.kv_layer_stride_rows * SPARSE_MQA_FP8_ROW_BYTES,
                 st.smqa_idx_cache + size_t(layer) * idx_cache_bytes_for_rows(st.kv_layer_stride_rows),
                 st.smqa_page_table, st.smqa_page_table};
    }

    launch_layernorm(scratch_.idx_kw_raw, smqa.idx_k_norm_w, smqa.idx_k_norm_b, scratch_.idx_k_norm,
                     n, c.dsa_head_dim, c.dsa_norm_eps, main_stream_, c.dsa_kw_dim());
    NC_CUDA_CHECK(cudaEventRecord(dsa_local_ready_ev_, main_stream_));
    NC_CUDA_CHECK(cudaStreamWaitEvent(rdma_stream_, dsa_local_ready_ev_, 0));
    launch_rdma_smqa_kv_idx_allgather(tp_.rdma_dev(), scratch_.smqa_qkv, QpSmqa::qkv, QpSmqa::q, scratch_.idx_k_norm,
                                     cache.kv, cache.idx, cache.pt_kv, cache.pt_idx, T, start, rdma_stream_);
    // The shortcut all-gather will come next on RDMA. DSA only needs this one.
    NC_CUDA_CHECK(cudaEventRecord(dsa_ag_done_ev_, rdma_stream_));

    auto expansion = [&](const LinearWeight& w, uint4* image) -> const uint4* {
        if (w.fitq_optc_shadow) return w.fitq_optc_shadow;
        launch_fitq_expand_optc_s8(w, image, main_stream_);
        return image;
    };
    auto* mixer = reinterpret_cast<uint4*>(scratch_.w_dequant);
    const bool sparse = start + T > QpSmqa::topk;
    if (sparse) {
        launch_layernorm(owned, smqa.idx_q_norm_w, smqa.idx_q_norm_b, scratch_.idx_q_norm,
                         n, c.dim, c.dsa_norm_eps, main_stream_);
        const uint4* idx_q = expansion(smqa.idx_wq_b, mixer);
        launch_fitq_linear_preexpanded(scratch_.idx_q_norm, smqa.idx_wq_b, idx_q, scratch_.idx_q_raw, n, false, main_stream_);
        launch_dsa_indexer_prep_q_only(scratch_.idx_q_raw, scratch_.idx_kw_raw + c.dsa_head_dim, c.dsa_kw_dim(),
                                      scratch_.idx_q_fp8, scratch_.idx_weights, n, main_stream_, c.dsa_n_heads);
    }
    // The router's down projection occupies its own slot throughout.
    const uint4* other_wo = expansion(smqa.qp_wo, seq_trunk_.qp_other_wo(c.dim));
    NC_CUDA_CHECK(cudaStreamWaitEvent(main_stream_, dsa_ag_done_ev_, 0));
    if (sparse) {
        static const bool native = nc_env_on("NC_DSA_NATIVE_FP8", true);
        const int64_t capacity = int64_t(scratch_.max_score_rows) * st.max_seq_len;
        const int max_macros = af(AF_QP_DSA_BATCH) ? QpSmqa::dsa_batch_macros : 1; // [AF:AF_QP_DSA_BATCH] [/AF]
        for (int m = 0; m < sp.n_macros(); ) {
            const auto batch = QpSmqa::sparse_batch(sp, rank, m, start, max_macros);
            m += batch.macros;
            if (!batch.rows) continue;
            const size_t row = batch.owned;
            launch_dsa_indexer_score_topk_prefill(
                scratch_.idx_q_fp8 + row * c.dsa_q_dim(), scratch_.idx_weights + row * c.dsa_n_heads,
                cache.idx, scratch_.idx_scores, capacity, scratch_.idx_topk + row * QpSmqa::topk,
                batch.rows, batch.pos, QpSmqa::topk, main_stream_, native, 0, cache.pt_idx, c.dsa_n_heads,
                batch.gap); // [AF:AF_QP_DSA_BATCH] [/AF]
        }
    }
    if (af_dbg_ != 0) af_phase_attention(T);
    launch_qp_smqa_h32(scratch_.smqa_qkv, cache.kv, scratch_.idx_topk, scratch_.smqa_attn_out,
                       T, start, QpSmqa::topk, rank, main_stream_, cache.pt_kv);

    // Reuse index Q's image only after its GEMM. Both WO calls keep the
    // original 4096-column quantization domain and write in logical rank order.
    const uint4* local_wo = expansion(smqa.wo, mixer);
    auto project = [&](int half, const LinearWeight& w, const uint4* image) {
        launch_fitq_linear_preexpanded(scratch_.smqa_attn_out + QpSmqa::output(n, half), w, image,
                                       partials + QpSmqa::partial(n, half, c.dim), n, false, main_stream_);
    };
    project(rank, smqa.wo, local_wo);
    project(1 - rank, smqa.qp_wo, other_wo);
}

} // namespace nc
