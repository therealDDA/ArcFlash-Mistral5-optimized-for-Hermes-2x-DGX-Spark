#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nc {

// Explicit model architecture profile detected from params.json so Nano-95B (TP=1)
// and Flash-422B (TP=4) each load ONLY their dedicated optimizations with zero cross-regressions.
enum class ModelProfile : uint8_t {
    NANO_95B   = 0,  // dim=3072, 40 blocks (32 GDP + 8 SMQA), TP=1 SM120/SM121 tuned
    FLASH_422B = 1,  // dim=5632, 52 blocks (40 GDP + 12 SMQA), TP=4 bare-metal CX7 tuned
    GENERIC    = 2
};

// Exact architectural specification for mistralai/NemoChonk-{Nano-95B,Flash-422B}-Preview
// Verified directly against params.json, safetensors headers, and Mistral5 vLLM fork.
struct ModelConfig {
    ModelProfile profile        = ModelProfile::NANO_95B;

    // Core dimensions
    int dim                     = 3072;
    int n_sublayers             = 72;      // len(hybrid_layer_pattern)
    int n_blocks                = 40;      // 32 GDP ('M') + 8 Sparse MQA ('*')
    int vocab_size              = 262144;
    int max_position_embeddings = 1048576; // 1M context
    float norm_eps              = 1e-5f;
    bool unemb_logits_in_fp32   = true;

    // Dense FFN ('-', 4 layers)
    int dense_hidden_dim        = 12288;
    float clamp_scale           = 16.0f;   // (scale * tanh(max(0, x)/scale))^2

    // Wide residual stream
    int num_residual_streams    = 3;
    float wide_max_forget       = 0.1f;

    // Sparse MQA ('*', 8 layers) + DSA Lightning Indexer
    int attn_n_heads            = 16;
    int attn_n_kv_heads         = 1;
    int attn_head_dim           = 256;     // NoPE (no RoPE)
    int dsa_topk                = 2048;
    int dsa_n_heads             = 4;
    int dsa_head_dim            = 128;
    float dsa_norm_eps          = 1e-6f;
    bool dsa_fp8_kv_cache       = true;    // 528 B/tok
    bool dsa_fp8_indexer        = true;    // 132 B/tok

    // Gated DeltaProduct (GDP, 'M', 32 layers)
    int gdp_n_qk_heads          = 24;
    int gdp_n_v_heads           = 24;
    int gdp_qk_head_dim         = 128;     // q_dim = 3072, k_dim = 3072 * 3 = 9216
    int gdp_v_head_dim          = 64;      // out_dim = 1536, v_dim = 1536 * 3 = 4608
    int gdp_conv_kernel         = 4;
    int gdp_num_householder     = 3;
    float gdp_decay_lower_bound = -1e9f;   // Flash sets -20.0f in gdp.decay.lower_bound

    // Latent Shortcut MoE ('E', 28 layers + 1 MTP layer)
    int moe_num_experts         = 512;
    int moe_top_k               = 10;
    int moe_latent_dim          = 768;
    int moe_expert_hidden_dim   = 4096;
    int moe_shared_hidden_dim   = 4096;
    float moe_routed_scale      = 3.16f;
    bool moe_shortcut_pos1      = true;
    bool moe_router_bias_logit  = false;   // false="score" (Nano), true="logit" (Flash)

    // Multi-Token Prediction (MTP)
    int mtp_n_layers            = 1;
    int mtp_depth               = 3;       // 3 draft tokens -> 4-token verify window
    bool mtp_fp8_kv_cache       = false;   // checkpoint sets false, engine can optionally use fp8

    // Hybrid layer pattern (72 chars -> 40 blocks for Nano; 92 chars -> 52 blocks for Flash)
    std::string hybrid_layer_pattern =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

    // Derived counts & per-TP-rank local dimensions
    int count_char(char c) const {
        int n = 0;
        for (char ch : hybrid_layer_pattern) if (ch == c) ++n;
        return n;
    }
    int n_gdp_layers() const { return count_char('M'); }
    int n_smqa_layers() const { return count_char('*'); }
    int n_smqa_total_layers() const { return n_smqa_layers() + mtp_n_layers; }
    int n_moe_layers() const { return count_char('E'); }
    int n_dense_layers() const { return count_char('-'); }

    int local_gdp_heads(int tp) const { return gdp_n_v_heads / tp; }
    int local_gdp_q_dim(int tp) const { return local_gdp_heads(tp) * gdp_qk_head_dim; }
    int local_gdp_k_dim(int tp) const { return local_gdp_q_dim(tp) * gdp_num_householder; }
    int local_gdp_v_dim(int tp) const { return local_gdp_heads(tp) * gdp_v_head_dim * gdp_num_householder; }
    int local_gdp_out_dim(int tp) const { return local_gdp_heads(tp) * gdp_v_head_dim; }
    int local_gdp_conv_dim(int tp) const { return local_gdp_q_dim(tp) + local_gdp_k_dim(tp) + local_gdp_v_dim(tp); }
    int local_gdp_qkv_gate_dim(int tp) const { return local_gdp_conv_dim(tp) + local_gdp_out_dim(tp); }
    int local_gdp_dec_beta_dim(int tp) const { return local_gdp_heads(tp) * (1 + gdp_num_householder); }

    int local_attn_heads(int tp) const { return attn_n_heads / tp; }
    int local_attn_q_dim(int tp) const { return local_attn_heads(tp) * attn_head_dim; }
    int local_smqa_qkv_dim(int tp) const { return local_attn_q_dim(tp) + 2 * attn_n_kv_heads * attn_head_dim; }
    int dsa_q_dim() const { return dsa_n_heads * dsa_head_dim; }
    int dsa_kw_dim() const { return dsa_head_dim + dsa_n_heads; }

    int local_dense_hidden(int tp) const { return dense_hidden_dim / tp; }
    int local_moe_expert_hidden(int tp) const { return moe_expert_hidden_dim / tp; }
    int local_moe_shared_hidden(int tp) const { return moe_shared_hidden_dim / tp; }

    bool is_flash() const { return profile == ModelProfile::FLASH_422B; }
    bool is_nano()  const { return profile == ModelProfile::NANO_95B; }
    const char* profile_name() const {
        switch (profile) {
            case ModelProfile::NANO_95B:   return "NemoChonk-Nano-95B";
            case ModelProfile::FLASH_422B: return "NemoChonk-Flash-422B";
            default:                       return "NemoChonk-Generic";
        }
    }
};

enum class MixerType : uint8_t {
    GDP = 0,        // 'M': Gated DeltaProduct linear attention
    SPARSE_MQA = 1  // '*': DSA Indexer + Top-2048 Sparse MQA
};

enum class FfnType : uint8_t {
    NONE = 0,       // Mixer followed immediately by another mixer
    DENSE = 1,      // '-': ClampedReLU2FeedForward (hidden=12288)
    MOE = 2         // 'E': Latent Shortcut MoE (512 experts, top-10, latent=768)
};

struct BlockSpec {
    int block_idx          = 0;
    int mixer_sublayer_idx = -1; // Index in layers.N.* for the mixer
    int ffn_sublayer_idx   = -1; // Index in layers.N.* for the FFN/MoE (or -1)
    int gdp_idx            = -1; // 0..31 if GDP
    int smqa_idx           = -1; // 0..7 if Sparse MQA
    int moe_idx            = -1; // 0..27 if MoE
    int dense_idx          = -1; // 0..3 if Dense FFN
    MixerType mixer        = MixerType::GDP;
    FfnType ffn            = FfnType::NONE;
};

// Runtime precision & optimization options (the core knobs that unlock 2.5-3x speedup!)
enum class WeightQuantMode : uint8_t {
    BF16     = 0,  // Unquantized BF16 (highest memory traffic)
    MXFP8    = 1,  // Block-32 FP8 E4M3 + UE8M0 scale (2x bandwidth reduction, STRICT DEFAULT!)
    MXFP4    = 2,  // Block-32 FP4 E2M1 + UE8M0 scale (4x bandwidth reduction)
    INT4_G32 = 3,  // Opt-In E32-class MSE-clipped asymmetric INT4 (group=32, BF16 scale+bias)
    INT4_G16 = 4,  // Opt-In MSE-clipped asymmetric INT4 (group=16, BF16 scale+bias)
    FITQ2    = 5   // Native FITQ 2.0 packed trellis streams (fq3p5 / fq5 / fq6 + WHT-128)
};

enum class FitqCode : uint8_t {
    NONE  = 0,
    FQ3P5 = 1,  // 3.5 bpw: Q2 coarse (L=24, kS_c=6, W_c=12) + f2 fine (W_f=16), W=28, r=c+4*f, centre=21.0
    FQ5   = 2,  // 5.0 bpw: Q3 coarse (L=32, kS_c=8, W_c=16) + f3 fine (W_f=24), W=40, r=4*c+7*f, centre=114.5
    FQ6   = 3   // 6.0 bpw: Q4 coarse (L=32, kS_c=8, W_c=16) + f4 fine (W_f=32), W=48, r=3*c+4*f, centre=120.0
};

inline int fitq_tile_words(FitqCode c) {
    switch (c) {
        case FitqCode::FQ3P5: return 28;
        case FitqCode::FQ5:   return 40;
        case FitqCode::FQ6:   return 48;
        default:              return 0;
    }
}

inline float fitq_centre(FitqCode c) {
    switch (c) {
        case FitqCode::FQ3P5: return 21.0f;
        case FitqCode::FQ5:   return 114.5f;
        case FitqCode::FQ6:   return 120.0f;
        default:              return 0.0f;
    }
}

inline bool is_int4_quant(WeightQuantMode m) {
    return m == WeightQuantMode::INT4_G32 || m == WeightQuantMode::INT4_G16;
}

inline int int4_group_size(WeightQuantMode m) {
    return (m == WeightQuantMode::INT4_G16) ? 16 : 32;
}

struct RuntimeConfig {
    std::string model_dir;
    std::string weight_overlay_path;  // Optional .safetensors overlay (or dir with overlay.safetensors)
    std::string pca_sidecar_path;     // Optional PCA-64 draft LM head sidecar
    std::string prepared_cache_path;  // Optional pre-packed binary weight cache

    // Key performance knobs:
    WeightQuantMode gdp_quant      = WeightQuantMode::MXFP8; // Cuts 3.95 GB -> 2.04 GB (or 1.05 GB MXFP4)
    WeightQuantMode lm_head_quant  = WeightQuantMode::MXFP8; // Cuts 1.61 GB -> 0.83 GB
    WeightQuantMode trunk_quant    = WeightQuantMode::MXFP8; // Shared experts, dense FFN, Sparse MQA
    WeightQuantMode latent_quant   = WeightQuantMode::BF16;  // MoE 3072<->768 latent projs (small, sensitive)

    int max_seq_len                = 131072; // Configurable up to 1,048,576
    int max_batch_tokens           = 4096;   // Prefill macro-chunk size
    int max_slots                  = 4;      // Concurrent sequence slots (continuous batching)
    int mtp_steps                  = 3;      // 0 disables MTP, 1..3 enables speculative decoding
    int pca_rank                   = 64;     // PCA rank for fast MTP draft head
    int pca_shortlist_k            = 2048;   // Top-K vocab candidates evaluated exactly per draft step

    bool enable_shortcut_overlap   = true;   // Overlap routed MoE on secondary CUDA stream
    bool enable_cuda_graphs        = true;   // Capture decode/verify graphs (huge win on RTX PRO 6000)
    bool mtp_kv_fp8                = true;   // Store MTP KV cache in FP8 (saves 0.5 GiB at 1M ctx)
    bool evict_page_cache          = true;   // POSIX_FADV_DONTNEED after load (critical on DGX Spark!)

    // Tensor Parallelism (TP=1 single GPU, TP=2/4 multi-Spark over ConnectX-7 RoCE v2 + NCCL/RDMA)
    int tp_world                   = 1;
    int tp_rank                    = 0;
    std::string tp_master          = "127.0.0.1";
    int tp_master_port             = 29591;

    // Flash-422B TP=4 bare-metal optimizations (auto-enabled ONLY for FLASH_422B + TP>1; Nano stays untouched)
    bool enable_rdma_mesh          = true;  // Direct ConnectX-7 ibverbs full-mesh AllReduce (NC_RDMA_MESH)
    bool enable_coalesced_moe_ar   = true;  // Coalesced [mixer_out | moe_latent_o] AllReduce (NC_COALESCE_MOE_AR)
    bool enable_fused_ar_wide      = true;  // Fused RDMA AllReduce + wide_write_dual_read_rmsnorm (NC_FUSED_AR_WIDE)
    bool enable_flash_tc_prefill   = true;  // Flash-geometry SM121 TC prefill kernels (NC_FLASH_TC_PREFILL)
    bool enable_sharded_lm_head    = true;  // TP-sharded LM head (65536 rows/rank on TP=4, NC_SHARD_LM_HEAD)
};

// Hardware profile detected at runtime
struct DeviceProfile {
    int device_id   = 0;
    int sm_major    = 12;
    int sm_minor    = 1;
    int sm_count    = 0;
    size_t total_mem_bytes = 0;
    std::string name;
    bool is_spark   = false; // SM 12.1 (GB10 unified memory, 273 GB/s -> maximize bandwidth efficiency)
    bool is_pro6000 = false; // SM 12.0 (RTX PRO 6000, 1792 GB/s -> minimize kernel launch latency)
};

inline std::vector<BlockSpec> parse_layer_pattern(const std::string& pattern) {
    std::vector<BlockSpec> blocks;
    int gdp_i = 0, smqa_i = 0, moe_i = 0, dense_i = 0;
    for (size_t i = 0; i < pattern.size(); ++i) {
        char c = pattern[i];
        if (c == 'M' || c == '*') {
            BlockSpec b;
            b.block_idx = static_cast<int>(blocks.size());
            b.mixer_sublayer_idx = static_cast<int>(i);
            if (c == 'M') {
                b.mixer = MixerType::GDP;
                b.gdp_idx = gdp_i++;
            } else {
                b.mixer = MixerType::SPARSE_MQA;
                b.smqa_idx = smqa_i++;
            }
            b.ffn = FfnType::NONE;
            blocks.push_back(b);
        } else if ((c == '-' || c == 'E') && !blocks.empty() && blocks.back().ffn == FfnType::NONE) {
            blocks.back().ffn_sublayer_idx = static_cast<int>(i);
            if (c == '-') {
                blocks.back().ffn = FfnType::DENSE;
                blocks.back().dense_idx = dense_i++;
            } else {
                blocks.back().ffn = FfnType::MOE;
                blocks.back().moe_idx = moe_i++;
            }
        }
    }
    return blocks;
}

} // namespace nc
