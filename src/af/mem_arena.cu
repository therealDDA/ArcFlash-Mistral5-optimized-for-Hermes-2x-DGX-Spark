// Engine side of the scratch arena (AF_SCRATCH_ARENA) and of its debug modes (AF_SCRATCH_POISON, AF_SCRATCH_CANARY).
// The table is include/af_arena.def, the planner and its checker are src/af/af_scratch_arena.cpp.
#include "af_mem.h"
#include "nc_engine.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace nc {
namespace {

constexpr int DBG_POISON = 1, DBG_CANARY = 2, DBG_WATCH = 4;
constexpr int POISON_BYTE = 0xFF;  // NaN as BF16 and f32, -1 as an index
constexpr int GUARD_BYTE  = 0xA5;

// Bytes per row of a buffer for this model at TP=2, 0 for buffers whose size does not depend on MAX_BATCH.
size_t row_bytes(AfBuf b, const ModelConfig& c, int tp) {
    const size_t D2 = static_cast<size_t>(c.dim) * 2, L2 = static_cast<size_t>(c.moe_latent_dim) * 2, k = static_cast<size_t>(c.moe_top_k);
    const int ffn = std::max({c.local_dense_hidden(tp), c.local_moe_shared_hidden(tp), c.dim});
    const auto bf16 = [](int elems) { return static_cast<size_t>(elems) * 2; };
    switch (b) {
        case AfBuf::wide_streams:      return 3 * D2;
        case AfBuf::normed_a: case AfBuf::normed_b: case AfBuf::normed_ffn: case AfBuf::mixer_out: case AfBuf::routed_out:
        case AfBuf::shared_out: case AfBuf::final_hidden: case AfBuf::idx_q_norm: case AfBuf::mtp_embed: case AfBuf::mtp_res: return D2;
        case AfBuf::mtp_concat:        return 2 * D2;
        case AfBuf::gdp_qkv_gate:      return bf16(std::max(c.local_gdp_qkv_gate_dim(tp), ffn));
        case AfBuf::gdp_qkv_conv:      return bf16(c.local_gdp_conv_dim(tp));
        case AfBuf::gdp_dec_beta:      return bf16(c.local_gdp_dec_beta_dim(tp));
        case AfBuf::gdp_attn_out: case AfBuf::gdp_norm_out: return bf16(c.local_gdp_out_dim(tp));
        case AfBuf::smqa_qkv:          return bf16(c.local_smqa_qkv_dim(tp));
        case AfBuf::smqa_attn_out:     return bf16(c.local_attn_q_dim(tp));
        case AfBuf::idx_q_raw:         return bf16(c.dsa_q_dim());
        case AfBuf::idx_kw_raw:        return bf16(c.dsa_kw_dim());
        case AfBuf::idx_k_norm:        return bf16(c.dsa_head_dim);
        case AfBuf::idx_q_fp8:         return static_cast<size_t>(c.dsa_q_dim());
        case AfBuf::idx_topk:          return static_cast<size_t>(c.dsa_topk) * sizeof(int32_t);
        case AfBuf::idx_weights:       return static_cast<size_t>(c.dsa_n_heads) * sizeof(float);
        case AfBuf::moe_router_logits: return static_cast<size_t>(c.moe_num_experts) * sizeof(float);
        case AfBuf::moe_topk_ids: case AfBuf::moe_topk_weights: case AfBuf::moe_x_grouped: case AfBuf::moe_gather_idx:
        case AfBuf::moe_gather_wt:     return k * 4;
        case AfBuf::moe_latent_in: case AfBuf::moe_latent_o: case AfBuf::moe_latent_n: return L2;
        case AfBuf::moe_inter:         return k * static_cast<size_t>(c.local_moe_expert_hidden(tp));
        case AfBuf::moe_accum_f32:     return 2 * L2;
        case AfBuf::moe_o_grouped:     return k * ((static_cast<size_t>(c.moe_latent_dim >> 7) * 164 + 31) & ~size_t(31));
        case AfBuf::ffn_inter:         return bf16(ffn);
        case AfBuf::idx_scores: case AfBuf::kvs_hist: case AfBuf::vision_work: case AfBuf::COUNT_: break;
    }
    return 0;
}

[[noreturn]] void arena_fatal(const std::string& why) { throw std::runtime_error("[af-arena] " + why); }

} // namespace

// Why the phase table does not describe this configuration, or an empty string. The table follows the TP=2 FITQ2 prefill path of
// forward_trunk_range, so everything that would send chunks of 1024 rows and more down another path is listed here.
std::string NemoChonkEngine::af_arena_refusal() const {
    const auto& c = weights_.cfg;
    const int   B = weights_.rt.max_batch_tokens;
    if (tp_.world() != 2 || !tp_.rdma_active()) return "it needs two ranks over RDMA";
    if (weights_.lm_head.mode != WeightQuantMode::FITQ2 || c.dim != 5632 || c.num_residual_streams != 3) return "the model is not Flash FITQ2";
    if (!af_arena_rows_ok(B)) return "MAX_BATCH must be a multiple of 256 from 2048 to 32768";
    if (const std::string n = af_slow_prefill_switch(); !n.empty()) return n + " changes the prefill path";
    const auto rotated = [](const LinearWeight& w) { return w.mode == WeightQuantMode::FITQ2 && w.fitq_rot_out > 1 && (w.N >> 7) >= 22; };
    const bool seq = af_opt("AF_TP2_SEQ_TRUNK", 0) != 0;
    const bool slim = af(AF_ARENA_QB_SLIM) != 0;
    const bool seq_slim = af(AF_ARENA_SEQ_SLIM) != 0;
    if (seq_slim) {
        if (!seq || af(AF_QP_SMQA) == 0) return "AF_ARENA_SEQ_SLIM requires AF_TP2_SEQ_TRUNK=1 and AF_QP_SMQA=1";
        if (weights_.blocks.empty() || weights_.blocks[0].spec.mixer != MixerType::GDP || weights_.blocks[0].spec.ffn != FfnType::DENSE)
            return "AF_ARENA_SEQ_SLIM requires block 0 to be a dense GDP block";
        const int min_cap = std::min(std::max(B / 2, std::min(B, 2048)), std::min(B, AF_ARENA_SHARED_ROWS));
        if (af(AF_PF_PACK) > 0 && std::min<int>(static_cast<int>(af(AF_PF_PACK)), B) > min_cap)
            return "AF_ARENA_SEQ_SLIM requires AF_PF_PACK <= " + std::to_string(min_cap);
        const int slot_rows = seq_shared_slot_rows(B, static_cast<int>(af(AF_TP2_SEQ_STRIPE_PAIRS)), static_cast<int>(af(AF_TP2_SEQ_UNIT_STRIPES)));
        const int ahead = static_cast<int>(af(AF_SEQ_FFN_AHEAD));
        if (B > AF_ARENA_SHARED_ROWS && (ahead + 1) * slot_rows > AF_ARENA_SHARED_ROWS)
            return "AF_ARENA_SEQ_SLIM shared_out ring (" + std::to_string(AF_ARENA_SHARED_ROWS) + " rows) is too small for stripe/unit/ahead settings";
    }
    for (size_t i = 0; i < weights_.blocks.size(); ++i) {
        const auto& k  = weights_.blocks[i];
        const std::string at = " (block " + std::to_string(i) + ")";
        if (slim && k.spec.mixer == MixerType::GDP) {
            if (k.gdp.wo.mode != WeightQuantMode::FITQ2 || c.gdp_v_head_dim != 64 || k.gdp.wo.K != c.local_gdp_heads(2) * 64)
                return "AF_ARENA_QB_SLIM requires fused FITQ2 GDP wo" + at;
        }
        if (k.spec.ffn == FfnType::MOE) {
            if (!k.moe.experts.is_fitq2 || k.moe.routed_up_proj.mode != WeightQuantMode::FITQ2) return "experts are not FITQ2" + at;
            if (slim && ((k.moe.experts.hidden_dim & 127) != 0 || (k.moe.experts.latent_dim & 127) != 0))
                return "AF_ARENA_QB_SLIM requires 128-aligned expert widths" + at;
            if (!rotated(k.moe.shared_w1) || !rotated(k.moe.shared_w2)) return "the shared expert does not use the fused FFN" + at;
        } else if (k.spec.ffn == FfnType::DENSE) {
            if (!rotated(k.dense_ffn.w1) || !rotated(k.dense_ffn.w2)) return "the dense FFN does not use the fused FFN" + at;
        }
        if (i == 0) continue;
        const bool after_none = weights_.blocks[i - 1].spec.ffn == FfnType::NONE;
        if (k.spec.mixer == MixerType::SPARSE_MQA && !after_none && (seq || weights_.blocks[i - 1].spec.ffn == FfnType::DENSE))
            return "an attention block does not follow a block without FFN" + at;
        if (seq && k.spec.mixer == MixerType::GDP && after_none) return "a GDP block follows a block without FFN" + at;
    }
    return "";
}

bool NemoChonkEngine::af_arena_wanted() const { return af(AF_SCRATCH_ARENA) != 0 && af_arena_refusal().empty(); }

bool NemoChonkEngine::af_arena_begin() {
    const int  mode   = static_cast<int>(af(AF_SCRATCH_ARENA));
    const bool poison = af(AF_SCRATCH_POISON) != 0, canary = af(AF_SCRATCH_CANARY) != 0;
    if (mode == 0 && !poison && !canary) { set_fitq_moe_inter_slim(false); set_fitq_moe_wave_accum(false); return false; }
    const std::string why = af_arena_refusal();
    if (!why.empty()) {
        set_fitq_moe_inter_slim(false);
        set_fitq_moe_wave_accum(false);
        std::printf("[af-arena] Off on rank %d, separate scratch buffers as upstream: %s.\n", tp_.rank(), why.c_str());
        return false;
    }
    af_dbg_ = (poison ? DBG_POISON : 0) | (canary && mode != 0 ? DBG_CANARY : 0) | (af(AF_SCRATCH_POISON) == 2 ? DBG_WATCH : 0);
    if (canary && mode == 0) std::printf("[af-arena] AF_SCRATCH_CANARY needs AF_SCRATCH_ARENA, ignored.\n");
    af_sa_on_ = mode != 0;
    const bool     slim     = mode != 0 && af(AF_ARENA_QB_SLIM) != 0;
    const bool     seq_slim = mode != 0 && af(AF_ARENA_SEQ_SLIM) != 0 && af_opt("AF_TP2_SEQ_TRUNK", 0) != 0 && af(AF_QP_SMQA) != 0;
    const bool     wacc     = slim && af(AF_MOE_WAVE_ACCUM) != 0;
    set_fitq_moe_inter_slim(slim);
    set_fitq_moe_wave_accum(wacc);
    const bool     vision = af(AF_VISION_ARENA_ALIAS) != 0 && af_vision_work_bytes() != 0;
    // Poison without the arena: the phases of every feature, but no buffer that exists only inside the arena
    // [AF:AF_KV_ATTIC] When attic maps kv_pool via VMM, kvs gather scratch stays at the pool tail (KVS_SCRATCH_OWN), not in the cudaMalloc arena.
    const int      kvs_ar = (mode == 0 || af(AF_KV_ATTIC) != 0) ? 0 : af_opt("AF_KV_SPLIT", 0);
    const uint32_t feat   = af_arena_features(mode == 0 ? 2 : mode, kvs_ar, af_opt("AF_MOE_EARLY", 0) != 0,
                                              af_opt("AF_TP2_SEQ_TRUNK", 0) != 0, af_opt("AF_PREFILL_YIELD", 0) != 0, mode != 0 && vision, slim, seq_slim, wacc);
    af_sa_.configure(weights_.rt.max_batch_tokens, feat, (af_dbg_ & DBG_CANARY) ? AF_ARENA_GUARD : 0);
    return af_sa_on_;
}

// Registers a buffer that upstream would allocate with `bytes`.
void NemoChonkEngine::af_arena_add(AfBuf b, size_t bytes) {
    const AfArenaBufDef& def = af_arena_buf(static_cast<int>(b));
    const size_t row = row_bytes(b, weights_.cfg, weights_.rt.tp_world), B = static_cast<size_t>(weights_.rt.max_batch_tokens);
    // The row size above and the size computed by allocate_scratchpads() have to agree, for all rows or for the row limit of the table
    if (row != 0 && bytes != row * B && bytes != row * std::min(B, static_cast<size_t>(def.rows)) && bytes != def.fixed_bytes)
        arena_fatal(std::string(def.name) + " has " + std::to_string(bytes) + " bytes, which is no multiple of its row size " + std::to_string(row));
    std::string err;
    if (!af_sa_.add(b, nullptr, row, bytes, err)) arena_fatal(err);
}

// End of allocate_scratchpads(): one allocation, then every pointer of the table. `alloc` is the allocator of that function.
void NemoChonkEngine::af_arena_commit(const std::function<void*(size_t)>& alloc) {
    if (!af_sa_on_ && af_dbg_ == 0) return;
    std::string err;
    if (af_sa_on_) {
        if (af_sa_.features() & AF_AR_KVS) {
            const int64_t ut = af_opt("AF_KV_SPLIT_UNION_TOKENS", 0);
            af_arena_add(AfBuf::kvs_hist, af_hist_bytes(ut > 0 ? ut : weights_.rt.max_seq_len));
        }
        if (af_sa_.features() & AF_AR_VIS) af_arena_add(AfBuf::vision_work, af_vision_work_bytes());
        if (!af_sa_.plan(err)) arena_fatal(err);
        if ((af_sa_.features() & AF_AR_PAUSE) && !af_sa_.clear_of_held(scratch_.cursor_max_t, err)) arena_fatal(err);
        af_sa_.bind(alloc(af_sa_.total()));
#define AF_ABUF(name, row_bytes, rows, fixed_bytes, feature, flags, help) \
        if (af_sa_.active(AfBuf::name)) scratch_.name = static_cast<decltype(scratch_.name)>(af_sa_.ptr(AfBuf::name));
#include "af_arena.def"
        const int fs = af_sa_.result().floor_stage;
        std::string at = "none";
        for (int i = 0; i < AF_PHASE_COUNT; ++i) if (af_sa_.stage_of(static_cast<AfPhase>(i)) == fs) at = af_arena_phase(i).name;
        std::printf("[af-arena] rank %d: %.1f MiB for %d rows (features 0x%x, lower bound %.1f MiB in phase %s)%s%s%s%s\n", tp_.rank(),
                    af_sa_.total() / 1048576.0, weights_.rt.max_batch_tokens, af_sa_.features(), af_sa_.result().floor / 1048576.0, at.c_str(),
                    (af_dbg_ & DBG_POISON) ? ", poison on" : "", (af_dbg_ & DBG_CANARY) ? ", canary on" : "",
                    af_sa_.size_notes().empty() ? "" : ", rows differ from the table: ", af_sa_.size_notes().c_str());
    } else {
        // Poison with upstream's own buffers: the same table, over whatever memory they have
        const size_t B = static_cast<size_t>(weights_.rt.max_batch_tokens);
        void* p = nullptr;
#define AF_ABUF(name, row_bytes_, rows_, fixed_bytes_, feature_, flags_, help_)                                                  \
        p = static_cast<void*>(scratch_.name);                                                                                   \
        if (p != nullptr && (feature_) == 0) {                                                                                   \
            const size_t row = row_bytes(AfBuf::name, weights_.cfg, 2), n = (rows_) ? std::min<size_t>(B, rows_) : B;            \
            af_sa_.track(AfBuf::name, p, row ? std::max<size_t>(row * n, fixed_bytes_)                                           \
                                             : static_cast<size_t>(scratch_.max_score_rows) * weights_.rt.max_seq_len * 4);      \
        }
        constexpr int BASE = 0, KVS = AF_AR_KVS, VIS = AF_AR_VIS;
#include "af_arena.def"
        if (!af_sa_.analyse(err)) arena_fatal(err);
        std::printf("[af-arena] rank %d: poison on for the separate scratch buffers of upstream\n", tp_.rank());
    }
    std::fflush(stdout);
}

AfPhase NemoChonkEngine::af_mixer_phase(bool gdp, bool precomputed, bool before_attention, bool moe_block) const {
    const bool kvs = (af_sa_.features() & AF_AR_KVS) != 0, early = (af_sa_.features() & AF_AR_EARLY) != 0;
    if (!gdp) return precomputed ? AfPhase::SAP : AfPhase::SAN;
    if (before_attention && kvs) return precomputed ? AfPhase::MHP : AfPhase::MHN;
    if (moe_block && early) return precomputed ? AfPhase::MEP : AfPhase::MEN;
    return precomputed ? AfPhase::MGP : AfPhase::MGN;
}

// Debug modes only. All work of the phase before has been launched when this runs. Waits for it on every stream, checks the guards of
// that phase, checks that the table allows the step, and destroys everything the table calls dead.
void NemoChonkEngine::af_phase_enter(AfPhase ph, int rows) {
    const int prev = af_dbg_phase_;
    // Other chunks run beside a held one and are not checked. Its streams must live until it goes on
    if (prev == static_cast<int>(AfPhase::HOLD) && ph != AfPhase::RES && ph != AfPhase::QR && ph != AfPhase::VISP) return;
    if (rows < AF_ARENA_SMALL_ROWS) { af_dbg_phase_ = -1; return; }  // short chunks run their streams in other orders
    // Phases that continue work which was started ahead of time
    const auto after = [&](AfPhase a, AfPhase b) { return prev == static_cast<int>(a) || prev == static_cast<int>(b); };
    if (ph == AfPhase::W1 && after(AfPhase::MEN, AfPhase::MEP)) ph = AfPhase::W1E;
    if (ph == AfPhase::NS && after(AfPhase::MHN, AfPhase::MHP)) ph = AfPhase::NSH;
    if (ph == AfPhase::SAP && after(AfPhase::NSH, AfPhase::NSH)) ph = AfPhase::SAH;
    const char* name = af_arena_phase(static_cast<int>(ph)).name;
    if (af_sa_.stage_of(ph) < 0) arena_fatal(std::string("phase ") + name + " was entered but its feature is off");
    for (cudaStream_t s : {main_stream_, moe_stream_, rdma_stream_, proj_stream_}) if (s != nullptr) NC_CUDA_CHECK(cudaStreamSynchronize(s));

    if (prev >= 0) {
        const char* from = af_arena_phase(prev).name;
        if (!af_sa_.follows(static_cast<AfPhase>(prev), ph)) arena_fatal(std::string("phase ") + name + " came after " + from + ", which the table does not know");
        if (af_dbg_ & DBG_CANARY) {
            std::vector<uint8_t> seen(static_cast<size_t>(af_sa_.guard()));
            for (const AfRange& g : af_sa_.guards(static_cast<AfPhase>(prev))) {
                NC_CUDA_CHECK(cudaMemcpy(seen.data(), g.p, g.n, cudaMemcpyDeviceToHost));
                const auto bad = std::find_if(seen.begin(), seen.end(), [](uint8_t v) { return v != GUARD_BYTE; });
                if (bad != seen.end()) {
                    arena_fatal(std::string("write past the end of ") + af_arena_buf(g.item).name + " in phase " + from + ", " +
                                std::to_string(bad - seen.begin()) + " bytes behind it (chunk of " + std::to_string(rows) + " rows)");
                }
            }
        }
        // The poison of the phase before must still lie in every buffer that it does not use according to the table
        if ((af_dbg_ & DBG_WATCH) && !af_sa_.boundary(static_cast<AfPhase>(prev))) {
            std::vector<uint8_t> seen(4u << 20);
            for (const AfRange& g : af_sa_.idle_ranges(static_cast<AfPhase>(prev))) {
                for (uint64_t at = 0; at < g.n; at += seen.size()) {
                    const size_t n = static_cast<size_t>(std::min<uint64_t>(seen.size(), g.n - at));
                    NC_CUDA_CHECK(cudaMemcpy(seen.data(), g.p + at, n, cudaMemcpyDeviceToHost));
                    if (seen[0] == POISON_BYTE && std::memcmp(seen.data(), seen.data() + 1, n - 1) == 0) continue;
                    const uint8_t* x = g.p + at + (std::find_if(seen.begin(), seen.end(), [](uint8_t v) { return v != POISON_BYTE; }) - seen.begin());
                    std::string who;
                    for (int i = 0; i < AF_BUF_COUNT; ++i) {
                        const uint8_t* p = static_cast<const uint8_t*>(af_sa_.ptr(static_cast<AfBuf>(i)));
                        if (p != nullptr && x >= p && x < p + af_sa_.bytes(static_cast<AfBuf>(i))) who += std::string(" ") + af_arena_buf(i).name + "+" + std::to_string(x - p);
                    }
                    arena_fatal(std::string("phase ") + from + " wrote to a buffer that the table does not list there (chunk of " + std::to_string(rows) + " rows):" + who);
                }
            }
        }
    }
    if (af_dbg_ & DBG_POISON) {
        for (const AfRange& r : af_sa_.dead_ranges(ph)) NC_CUDA_CHECK(cudaMemsetAsync(r.p, POISON_BYTE, r.n, main_stream_));
    }
    if (af_dbg_ & DBG_CANARY) {
        for (const AfRange& g : af_sa_.guards(ph)) NC_CUDA_CHECK(cudaMemsetAsync(g.p, GUARD_BYTE, g.n, main_stream_));
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
    af_dbg_phase_ = static_cast<int>(ph);
    ++af_dbg_steps_[static_cast<int>(ph)];
}

// Second half of an attention layer, called from inside run_sparse_mqa_layer
void NemoChonkEngine::af_phase_attention(int rows) {
    const AfPhase at = static_cast<AfPhase>(af_dbg_phase_);
    if (at == AfPhase::SAN) af_phase_enter(AfPhase::SBN, rows);
    else if (at == AfPhase::SAP || at == AfPhase::SAH) af_phase_enter(AfPhase::SBP, rows);
    else if (at == AfPhase::QSA || at == AfPhase::QSH) af_phase_enter(AfPhase::QSB, rows);
}

void NemoChonkEngine::af_phase_seq(int block, int step, int rows, bool hist_early) {
    if (af_dbg_ == 0) return;
    const auto& s = weights_.blocks[static_cast<size_t>(block)].spec;
    const AfBlockFfn ffn = s.ffn == FfnType::MOE ? AfBlockFfn::MOE : s.ffn == FfnType::DENSE ? AfBlockFfn::DENSE : AfBlockFfn::NONE;
    const bool seq_slim = (af_sa_.features() & (AF_AR_SEQ | AF_AR_SEQSLIM)) == (AF_AR_SEQ | AF_AR_SEQSLIM);
    af_phase_enter(af_arena_seq_phase(s.mixer == MixerType::GDP, ffn, block == 0, static_cast<size_t>(block) + 1 == weights_.blocks.size(), step, hist_early, seq_slim), rows);
}

std::string NemoChonkEngine::af_phase_counts() const {
    std::string s;
    for (int i = 0; i < AF_PHASE_COUNT; ++i) if (af_dbg_steps_[i] != 0) s += std::string(s.empty() ? "" : " ") + af_arena_phase(i).name + "=" + std::to_string(af_dbg_steps_[i]);
    return s;
}

} // namespace nc
