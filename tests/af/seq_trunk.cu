// SeqTrunk::run (src/af/seq_trunk.cu) on two emulated ranks, each in its own process with three streams, against serial
// full-row implementations of the same model.
//
//   tools/gpuemu/run.sh -t tests/af/seq_trunk.cu -- [--T 2048,2049,...] [--D 512] [--B 4096] [--sweep] [--quick] [--stripes PAIRS_PER_STRIPE,STRIPES_PER_UNIT] [--variants 0:0,2:0,0:1]
//   EMU_WORKERS=1 tools/gpuemu/run.sh -t tests/af/seq_trunk.cu -- --w2-fq5 --quick --T 2303
//   --a8-ab: keep the vec4 trunk on both sides. Compare AF_A8_SUM16=0 and 1 byte for byte on both ranks.
//   --quick: only A and the trunk, --sweep: more stripe and unit sizes
//   --gather: the SMQA mixer starts with a collective on the main stream, as the history gather of AF_KV_SPLIT=2 does from the second
//             chunk on, while the shortcut all-gather of its block may still be open on the RDMA stream. AF_RDMA_ORDER=0 shows the fault
//   --variants LIST: pairs AF_RDMA_PRIO:AF_SEQ_FFN_AHEAD to run, 0 or 2 (1 changes no launch, only the level of a stream) and 0 to 2. Each has
//             to give the bits of A and a schedule that none before it had: a variant that changes nothing was not tested. AF_SEQ_FFN_AHEAD=2
//             differs from 1 only with three units or more, for example --stripes 1,2 --T 4096
//   --owner: the trunk with AF_OWNER_FFN, against the same serial model. --vec4: also with the vec4 kernels, off against on byte for byte
//   AF_FITQ_WS_LAZY=1 also checks that no variant needs a FITQ2 workspace for a third stream
//
// Model: six blocks that contain every transition of the hybrid pattern (GDP+dense, GDP without FFN, SMQA+MoE, GDP+MoE twice,
// GDP+dense) with random FITQ2 weights, tensor-parallel shards as in the engine. The mixers are stand-ins that consume
// everything the trunk has to deliver: the two projections of the next mixer, and the BF16 rows for an SMQA mixer.
//
//   A  serial, same arithmetic as the trunk (routed_up on half of the latent columns, added before the reduction)
//      expected: identical bits in every output on every row, for every stripe and unit size
//   B  serial, arithmetic of upstream (reduced latents, routed_up on all columns as a second update of the wide stream)
//      expected: BF16 rounding differences, printed next to two controls: upstream with its own vec4 kernels (another order
//      of the RMSNorm sum), and upstream with every input value moved by one BF16 step
//
// The second projection of an FFN is FQ6 here, because upstream is not reproducible with FQ5 there: the hidden blocks of a row
// add their part of the A8 row sum with a float atomicAdd in arrival order (fitq_a8_imma_prefill_*_relu2_a8_kernel), and one bit
// in that sum moves about one row in a thousand by a BF16 step. With one emulator worker the order is fixed, see --w2-fq5.
#include "af_knobs.h"
#include "af_mem.h"
#include "af_seq_trunk.h"
#include "seq_test_util.h"

#include <sys/wait.h>

using namespace nc;
using namespace seqtest;

extern "C" __attribute__((weak)) unsigned long long gpuemu_schedule();
extern "C" __attribute__((weak)) void gpuemu_mark(const char* text);

static int g_rank = 0, g_ctl = -1;
static bool g_a8_ab = false, g_owner = false, g_vec4 = false, g_ring = false;
static FitqCode g_w2 = FitqCode::FQ6; static bool g_quick = false, g_gather = false;

static std::string swap_str(uint64_t mine, uint64_t& peer) {   // both sides write, then read: 8 bytes always fit
    if (write(g_ctl, &mine, 8) != 8 || read(g_ctl, &peer, 8) != 8) { std::printf("rank %d lost its peer\n", g_rank); std::exit(5); }
    return "";
}
static void same_as_peer(const std::string& what, uint64_t h) { uint64_t p = 0; swap_str(h, p); check(g_rank, what + " on both ranks", h != p, true); }

// ---------------------------------------------------------------------------------------------------------------- weights
struct Arena {
    std::vector<void*> all;
    void* raw(size_t bytes) { void* p = nullptr; CK(cudaMalloc(&p, std::max<size_t>(bytes, 256))); all.push_back(p); return p; }
    template <class T> T* put(const std::vector<T>& v) { T* p = static_cast<T*>(raw(v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
    ~Arena() { for (void* p : all) cudaFree(p); }
};
static std::vector<float> rndf(size_t n, uint32_t seed, float lo, float hi) { std::mt19937 g(seed); std::uniform_real_distribution<float> d(lo, hi); std::vector<float> v(n); for (auto& x : v) x = d(g); return v; }

// `seed` drives the shard, `shared` what both ranks hold in common (input signs, because A8 rows travel between the ranks).
static LinearWeight fitq(Arena& a, FitqCode code, int N, int K, uint32_t seed, uint32_t shared, float out_rms) {
    LinearWeight W; W.N = N; W.K = K; W.mode = WeightQuantMode::FITQ2; W.fitq_code = code; W.fitq_rot_out = 128;
    const float sd = code == FitqCode::FQ3P5 ? 12.0f : 65.0f, s = out_rms / (sd * std::sqrt(float(K)));
    W.data = a.put(rnd32(W.data_bytes() / 4, seed)); W.fitq_s_row = a.put(rndf(N, seed + 1, 0.7f * s, 1.3f * s));
    W.fitq_sign_in = a.put(rnd32(K / 32, shared)); W.fitq_sign_out = a.put(rnd32(N / 32, seed + 2));
    return W;
}
static LinearWeight dense(Arena& a, int N, int K, uint32_t seed, float out_rms) {
    LinearWeight W; W.N = N; W.K = K; W.mode = WeightQuantMode::BF16; W.data = a.put(rnd16(size_t(N) * K, seed, out_rms / std::sqrt(float(K)))); return W;
}
static WideResidualParams wide_params(Arena& a, uint32_t seed) {
    WideResidualParams p; p.read_logit = a.put(rnd16(3, seed, 0.7f)); p.write_logit = a.put(rnd16(3, seed + 1, 0.7f)); p.retention_logit = a.put(rnd16(3, seed + 2, 0.7f)); return p;
}

struct Model {
    Arena a; ModelWeights w;
    std::vector<LinearWeight> mix_db;      // decay/beta or idx_kw -> D
    std::vector<LinearWeight> mix_wq;      // rows of idx_wq_b -> D, SMQA only
    Model(int D, int rank, cudaStream_t s) {
        auto& c = w.cfg; const int W = 2;
        c.dim = D; c.moe_latent_dim = 512; c.moe_num_experts = 32; c.moe_top_k = 10; c.moe_expert_hidden_dim = 512; c.moe_shared_hidden_dim = 1024; c.dense_hidden_dim = 1536;
        c.gdp_n_v_heads = 16; c.gdp_n_qk_heads = 16; c.gdp_v_head_dim = 64; c.gdp_num_householder = 3; c.moe_router_bias_logit = true; c.moe_routed_scale = 2.0f; c.wide_max_forget = 0.1f;
        const int L = c.moe_latent_dim, E = c.moe_num_experts, H = c.moe_expert_hidden_dim / W, qkv = c.local_gdp_heads(W) * 64, db = c.local_gdp_dec_beta_dim(W);
        w.wide_readout_logit = a.put(rnd16(3, 11, 0.7f)); w.final_norm = a.put(rnd16(D, 12, 0.2f, 0.9f));
        const FfnType ffn[6] = {FfnType::DENSE, FfnType::NONE, FfnType::MOE, FfnType::MOE, FfnType::MOE, FfnType::DENSE};
        for (int i = 0; i < 6; ++i) {
            DecoderBlockWeights b; const uint32_t c0 = 1000u * (i + 1), r0 = c0 + 1000000u * (rank + 1);
            b.spec.block_idx = i; b.spec.ffn = ffn[i]; b.spec.mixer = i == 2 ? MixerType::SPARSE_MQA : MixerType::GDP;
            b.attn_norm = a.put(rnd16(D, c0, 0.2f, 0.9f)); b.attn_res = wide_params(a, c0 + 1); b.ffn_norm = a.put(rnd16(D, c0 + 5, 0.2f, 0.9f)); b.ffn_res = wide_params(a, c0 + 6);
            if (i == 2) {
                b.smqa.wqkv = fitq(a, FitqCode::FQ5, qkv, D, r0 + 10, c0 + 10, 1.0f); b.smqa.wo = fitq(a, FitqCode::FQ5, D, qkv, r0 + 20, r0 + 23, 0.5f);
                b.smqa.idx_wq_b = fitq(a, FitqCode::FQ5, 128, D, c0 + 30, c0 + 33, 1.0f); b.smqa.idx_wk_wproj = dense(a, 32, D, c0 + 40, 1.0f);
                mix_db.push_back(dense(a, D, 32, r0 + 41, 0.4f)); mix_wq.push_back(dense(a, D, 128, r0 + 42, 0.4f));
            } else {
                b.gdp.wqkv_gate = fitq(a, FitqCode::FQ5, qkv, D, r0 + 10, c0 + 10, 1.0f); b.gdp.wo = fitq(a, FitqCode::FQ5, D, qkv, r0 + 20, r0 + 23, 0.5f);
                b.gdp.w_decay_beta_full = dense(a, W * db, D, c0 + 30, 1.0f); b.gdp.w_decay_beta = b.gdp.w_decay_beta_full; b.gdp.w_decay_beta.N = db;
                b.gdp.w_decay_beta.data = static_cast<bf16*>(b.gdp.w_decay_beta_full.data) + size_t(rank) * db * D;
                mix_db.push_back(dense(a, D, db, r0 + 41, 0.4f)); mix_wq.push_back(LinearWeight{});
            }
            if (ffn[i] == FfnType::DENSE) {
                const int h = c.local_dense_hidden(W);
                b.dense_ffn.w1 = fitq(a, FitqCode::FQ5, h, D, r0 + 50, c0 + 50, 1.0f); b.dense_ffn.w2 = fitq(a, g_w2, D, h, r0 + 60, r0 + 63, 0.5f);
            } else if (ffn[i] == FfnType::MOE) {
                auto& m = b.moe; const int h = c.local_moe_shared_hidden(W);
                m.shortcut_read_logit = a.put(rnd16(3, c0 + 70, 0.7f)); m.shortcut_norm = a.put(rnd16(D, c0 + 71, 0.2f, 0.9f));
                m.gate_weight = a.put(rnd16(size_t(E) * D, c0 + 72, 1.0f / std::sqrt(float(D)))); m.router_biases = a.put(rndf(E, c0 + 73, -0.2f, 0.2f));
                m.routed_down_proj = fitq(a, FitqCode::FQ5, L, D, c0 + 80, c0 + 83, 1.0f); m.routed_norm = a.put(rnd16(L, c0 + 84, 0.2f, 0.9f));
                m.routed_up_proj = fitq(a, i == 4 ? FitqCode::FQ6 : FitqCode::FQ5, D, L, c0 + 85, c0 + 88, 0.5f);
                m.shared_w1 = fitq(a, FitqCode::FQ5, h, D, r0 + 50, c0 + 50, 1.0f); m.shared_w2 = fitq(a, g_w2, D, h, r0 + 60, r0 + 63, 0.5f);
                if (g_owner || g_vec4) {   // what the other rank has just built
                    const uint32_t p0 = c0 + 1000000u * (2 - rank);
                    m.peer_w1 = fitq(a, FitqCode::FQ5, h, D, p0 + 50, c0 + 50, 1.0f); m.peer_w2 = fitq(a, g_w2, D, h, p0 + 60, p0 + 63, 0.5f);
                }
                auto& x = m.experts; x.is_fitq2 = true; x.num_experts = E; x.hidden_dim = H; x.latent_dim = L; const float se = 1.0f / (12.0f * std::sqrt(float(L)));
                x.fitq_w1_streams = a.put(rnd32(size_t(E) * (H / 16) * (L / 16) * 28, r0 + 90)); x.fitq_w2_streams = a.put(rnd32(size_t(E) * (L / 16) * (H / 16) * 28, r0 + 91));
                x.fitq_w1_srow = a.put(rndf(size_t(E) * H, r0 + 92, 0.7f * se, 1.3f * se)); x.fitq_w2_srow = a.put(rndf(size_t(E) * L, r0 + 93, 0.7f * se, 1.3f * se));
                x.fitq_w1_sign_in = a.put(rnd32(L / 32, c0 + 94)); x.fitq_w1_sign_out = a.put(rnd32(size_t(E) * H / 32, r0 + 95));
                x.fitq_w2_sign_in = a.put(rnd32(size_t(E) * H / 32, r0 + 96)); x.fitq_w2_sign_out = a.put(rnd32(size_t(E) * L / 32, r0 + 97));
                if (i == 3) {   // one block with resident expansions, the others expand on the fly
                    for (LinearWeight* W1 : {&m.shared_w1, &m.routed_down_proj}) { W1->fitq_optc_shadow = static_cast<uint4*>(a.raw(size_t(W1->N) * W1->K)); launch_fitq_expand_optc_s8(*W1, W1->fitq_optc_shadow, s); }
                }
            }
            w.blocks.push_back(b);
        }
        CK(cudaStreamSynchronize(s));
    }
};

// ---------------------------------------------------------------------------------------------------------------- scratch
struct Scratch {
    int B, D, L, qkv, db, E, H;
    Buf<bf16> normed_a, normed_b, mixer_out, shared_out, gate, dec, norm_out, kw, latent_in, latent_o, latent_n, inter, xg, og, dq, routed, normed_ffn;
    Buf<float> logits, wts, accum, gwt; Buf<int32_t> ids, gidx; size_t final_off;
    Scratch(const ModelWeights& w, int B_)
        : B(B_), D(w.cfg.dim), L(w.cfg.moe_latent_dim), qkv(w.cfg.local_gdp_heads(2) * 64), db(w.cfg.local_gdp_dec_beta_dim(2)), E(w.cfg.moe_num_experts), H(w.cfg.local_moe_expert_hidden(2)),
          normed_a(size_t(B) * D), normed_b(size_t(B) * D), mixer_out(size_t(B) * D), shared_out(size_t(B) * D), gate(size_t(B) * qkv), dec(size_t(B) * db), norm_out(size_t(B) * qkv), kw(size_t(B) * 32),
          latent_in(size_t(B) * L), latent_o(size_t(B) * L), latent_n(size_t(B) * L), inter(size_t(B) * 10 * H / 2 + size_t(B) * D), xg(size_t(B) * 10 * 2), og(size_t(B) * 10 * L), dq(size_t(16) << 20), routed(size_t(B) * D), normed_ffn(size_t(B) * D),
          logits(size_t(B) * E), wts(size_t(B) * 10), accum(size_t(B) * L), gwt(size_t(B) * 10), ids(size_t(B) * 10), gidx(size_t(B) * 10), final_off(0) {}
    bf16* final_hidden() { return inter.p + final_off / 2; }                 // inside moe_inter, as in the engine
    SeqTrunkBufs bufs() const {
        SeqTrunkBufs b; b.max_batch = B; b.normed_a = normed_a; b.normed_b = normed_b; b.mixer_out = mixer_out; b.shared_out = shared_out; b.gdp_qkv_gate = gate; b.gdp_dec_beta = dec;
        b.gdp_norm_out = norm_out; b.gdp_norm_out_bytes = norm_out.n * 2; b.smqa_qkv = gate; b.idx_kw_raw = kw; b.router_logits = logits; b.topk_ids = ids; b.topk_weights = wts;
        b.latent_in = latent_in; b.latent_o = latent_o; b.latent_n = latent_n; b.moe_inter = inter; b.moe_inter_bytes = size_t(B) * 10 * H; b.moe_accum_f32 = accum; b.moe_x_grouped = xg;
        b.moe_o_grouped = og; b.moe_gather_idx = gidx; b.moe_gather_wt = gwt; b.w_dequant = dq; b.w_dequant_bytes = dq.n * 2; return b;
    }
    size_t guards() const { return normed_a.guard() + normed_b.guard() + mixer_out.guard() + shared_out.guard() + gate.guard() + dec.guard() + norm_out.guard() + kw.guard() + latent_in.guard() + latent_o.guard() + latent_n.guard() + inter.guard() + xg.guard() + og.guard() + dq.guard() + logits.guard() + wts.guard() + accum.guard() + gwt.guard() + ids.guard() + gidx.guard(); }
};

// What each mixer saw, copied on its stream: projections (all rows), and the routing of the MoE blocks.
struct Tap {
    static constexpr size_t G = 200000;                                        // values of the gather
    std::vector<Buf<bf16>> qkv, aux; std::vector<Buf<int32_t>> ids; Buf<bf16> wide, fin, g_in, g_out;
    size_t gather_bad() const {
        const auto v = g_out.get(); const auto a = rnd16(G, 900, 1.0f), b = rnd16(G, 901, 1.0f); size_t bad = 0;
        for (size_t i = 0; i < G; ++i) bad += bits(v[i]) != bits(__float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i])));
        return bad;
    }
    Tap(const ModelWeights& w, int B) : wide(size_t(B) * 3 * w.cfg.dim), fin(size_t(B) * w.cfg.dim), g_in(rnd16(G, 900u + g_rank, 1.0f)), g_out(G) {
        for (size_t i = 0; i < w.blocks.size(); ++i) { qkv.emplace_back(size_t(B) * 512); aux.emplace_back(size_t(B) * 32); ids.emplace_back(size_t(B) * 10); }
    }
};

struct Rig {
    const Model& m; Scratch& sc; cublasLtHandle_t lt; cudaStream_t main, moe, rdma; const RdmaDevChannel& ch; Tap* tap = nullptr;
    void allreduce(bf16* b, size_t n, cudaStream_t s) const { if (n * 2 >= 524288) launch_rdma_allreduce_bf16_rs_ag(ch, b, b, n, s); else launch_rdma_allreduce_bf16(ch, b, b, n, s); }
    void mixer(int bi, const bf16* normed, int T, bf16* out, bool pre) const {
        const auto& b = m.w.blocks[bi]; const size_t dqb = sc.dq.n * 2;
        if (b.spec.mixer == MixerType::GDP) {
            if (!pre) { launch_linear(lt, normed, b.gdp.wqkv_gate, sc.gate, sc.dq, dqb, T, false, main); launch_linear(lt, normed, b.gdp.w_decay_beta, sc.dec, nullptr, 0, T, false, main); }
            if (tap) { CK(cudaMemcpyAsync(tap->qkv[bi], sc.gate, size_t(T) * sc.qkv * 2, cudaMemcpyDeviceToDevice, main)); CK(cudaMemcpyAsync(tap->aux[bi], sc.dec, size_t(T) * sc.db * 2, cudaMemcpyDeviceToDevice, main)); }
            launch_linear(lt, sc.gate, b.gdp.wo, out, sc.dq, dqb, T, false, main);
            launch_linear(lt, sc.dec, m.mix_db[bi], out, nullptr, 0, T, true, main);
        } else {
            if (g_gather && tap) launch_rdma_allreduce_bf16(ch, tap->g_in, tap->g_out, Tap::G, main);
            if (!pre) { launch_linear(lt, normed, b.smqa.wqkv, sc.gate, sc.dq, dqb, T, false, main); launch_linear(lt, normed, b.smqa.idx_wk_wproj, sc.kw, nullptr, 0, T, false, main); }
            if (tap) { CK(cudaMemcpyAsync(tap->qkv[bi], sc.gate, size_t(T) * sc.qkv * 2, cudaMemcpyDeviceToDevice, main)); CK(cudaMemcpyAsync(tap->aux[bi], sc.kw, size_t(T) * 32 * 2, cudaMemcpyDeviceToDevice, main)); }
            bf16* tmp = sc.inter.p;                                          // the SMQA scratch of the engine lies in moe_inter
            launch_linear(lt, normed, b.smqa.idx_wq_b, tmp, sc.dq, dqb, T, false, main);
            launch_linear(lt, sc.gate, b.smqa.wo, out, sc.dq, dqb, T, false, main);
            launch_linear(lt, sc.kw, m.mix_db[bi], out, nullptr, 0, T, true, main);
            launch_linear(lt, tmp, m.mix_wq[bi], out, nullptr, 0, T, true, main);
        }
    }
};

// Serial full-row model on the main stream. split_up: arithmetic of the trunk (A), else that of upstream (B).
static void serial(const Rig& r, int T, bf16* wide, bf16* fin, bool split_up) {
    const auto& w = r.m.w; const auto& c = w.cfg; auto& sc = r.sc; const int D = c.dim, S = 3, L = c.moe_latent_dim; cudaStream_t s = r.main; const float eps = c.norm_eps, f = c.wide_max_forget;
    launch_wide_read_rmsnorm(wide, w.blocks[0].attn_res.read_logit, w.blocks[0].attn_norm, sc.normed_a, T, D, S, eps, s);
    for (size_t i = 0; i < w.blocks.size(); ++i) {
        const auto& b = w.blocks[i]; const auto* nb = i + 1 < w.blocks.size() ? &w.blocks[i + 1] : nullptr; const bool moe = b.spec.ffn == FfnType::MOE;
        const bf16 *r1 = nb ? nb->attn_res.read_logit : w.wide_readout_logit, *n1 = nb ? nb->attn_norm : w.final_norm; bf16* o1 = nb ? sc.normed_a.p : fin;
        const bool two = nb && nb->spec.ffn == FfnType::MOE; const bf16 *r2 = two ? nb->moe.shortcut_read_logit : nullptr, *n2 = two ? nb->moe.shortcut_norm : nullptr; bf16* o2 = two ? sc.normed_b.p : nullptr;
        if (moe) {   // before the mixer, which may use moe_inter
            LinearWeight g; g.data = b.moe.gate_weight; g.N = c.moe_num_experts; g.K = D; g.mode = WeightQuantMode::BF16;
            launch_linear_f32_out(sc.normed_b, g, sc.logits, T, s);
            launch_sigmoid_bias_topk(sc.logits, b.moe.router_biases, sc.ids, sc.wts, T, c.moe_num_experts, 10, c.moe_routed_scale, s, c.moe_router_bias_logit);
            launch_linear(r.lt, sc.normed_b, b.moe.routed_down_proj, sc.latent_in, sc.dq, sc.dq.n * 2, T, false, s);
            if (r.tap) CK(cudaMemcpyAsync(r.tap->ids[i], sc.ids, size_t(T) * 40, cudaMemcpyDeviceToDevice, s));
            launch_moe_mxfp4_latent(sc.latent_in, sc.ids, sc.wts, b.moe.experts, sc.inter, sc.accum, sc.latent_o, T, c.clamp_scale, s, sc.dq, sc.dq.n * 2, sc.xg, sc.og, sc.gidx, sc.gwt);
            r.allreduce(sc.latent_o, size_t(T) * L, s);
        }
        r.mixer(int(i), sc.normed_a, T, sc.mixer_out, false);
        r.allreduce(sc.mixer_out, size_t(T) * D, s);
        if (b.spec.ffn == FfnType::NONE) { launch_wide_write_dual_read_rmsnorm(wide, sc.mixer_out, nullptr, b.attn_res.write_logit, b.attn_res.retention_logit, f, r1, n1, o1, r2, n2, o2, T, D, S, eps, s); continue; }
        launch_wide_write_dual_read_rmsnorm(wide, sc.mixer_out, nullptr, b.attn_res.write_logit, b.attn_res.retention_logit, f, b.ffn_res.read_logit, b.ffn_norm, sc.normed_ffn, nullptr, nullptr, nullptr, T, D, S, eps, s);
        launch_fitq_ffn_pair(sc.normed_ffn, moe ? b.moe.shared_w1 : b.dense_ffn.w1, moe ? b.moe.shared_w2 : b.dense_ffn.w2, sc.shared_out, T, c.clamp_scale, s, sc.dq.p, sc.dq.n * 2);
        const bf16* extra = nullptr;
        if (moe && split_up) {
            launch_fitq_expand_optc_s8_kslice(b.moe.routed_up_proj, reinterpret_cast<uint4*>(sc.dq.p), g_rank * (L / 2), L / 2, s);
            launch_fitq_rmsnorm_linear_kslice_accum(sc.latent_o, b.moe.routed_norm, eps, b.moe.routed_up_proj, reinterpret_cast<uint4*>(sc.dq.p), sc.shared_out, T, g_rank * (L / 2), L / 2, s, true);
        } else if (moe) {
            launch_fitq_rmsnorm_linear(sc.latent_o, b.moe.routed_norm, eps, b.moe.routed_up_proj, sc.routed, T, s, sc.dq, sc.dq.n * 2); extra = sc.routed;
        }
        r.allreduce(sc.shared_out, size_t(T) * D, s);
        launch_wide_write_dual_read_rmsnorm(wide, sc.shared_out, extra, b.ffn_res.write_logit, b.ffn_res.retention_logit, f, r1, n1, o1, r2, n2, o2, T, D, S, eps, s);
    }
    CK(cudaStreamSynchronize(s));
}

struct Shot { std::vector<bf16> wide, fin; std::vector<std::vector<bf16>> qkv, aux; std::vector<std::vector<int32_t>> ids; };
static Shot shoot(const Tap& t, int T, int D, const ModelWeights& w) {
    Shot s; s.wide = t.wide.get(size_t(T) * 3 * D); s.fin = t.fin.get(size_t(T) * D);
    for (size_t i = 0; i < w.blocks.size(); ++i) { s.qkv.push_back(t.qkv[i].get(size_t(T) * 512)); s.aux.push_back(t.aux[i].get(size_t(T) * 32)); s.ids.push_back(t.ids[i].get(size_t(T) * 10)); }
    return s;
}
struct Diff { Err wide, fin, fin_same, qkv, aux; std::vector<Err> block; size_t route = 0, routes = 0; };   // fin_same: rows that went to the same experts in every block
static Diff compare(const Shot& a, const Shot& b, int T, int D, const ModelWeights& w) {
    Diff d; const SeqPart sp(T, 2);
    for (int oi = 0; oi < sp.n_owned; ++oi) { const int t = sp.global_row(oi, g_rank); if (t >= T) continue; for (size_t i = size_t(t) * 3 * D; i < size_t(t + 1) * 3 * D; ++i) add_err(d.wide, a.wide[i], b.wide[i]); }
    std::vector<char> moved(T, 0);
    for (size_t k = 0; k < w.blocks.size(); ++k) {
        Err e; for (size_t i = 0; i < a.qkv[k].size(); ++i) { add_err(d.qkv, a.qkv[k][i], b.qkv[k][i]); add_err(e, a.qkv[k][i], b.qkv[k][i]); }
        d.block.push_back(e);
        for (size_t i = 0; i < a.aux[k].size(); ++i) add_err(d.aux, a.aux[k][i], b.aux[k][i]);
        if (w.blocks[k].spec.ffn == FfnType::MOE) for (int t = 0; t < T; ++t) {
            std::vector<int32_t> x(a.ids[k].begin() + t * 10, a.ids[k].begin() + t * 10 + 10), y(b.ids[k].begin() + t * 10, b.ids[k].begin() + t * 10 + 10);
            std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end()); d.routes++; d.route += x != y; moved[t] |= x != y;
        }
    }
    for (int t = 0; t < T; ++t) for (size_t i = size_t(t) * D; i < size_t(t + 1) * D; ++i) { add_err(d.fin, a.fin[i], b.fin[i]); if (!moved[t]) add_err(d.fin_same, a.fin[i], b.fin[i]); }
    return d;
}
static void where(const Shot& a, const Shot& b, int T, int D) {   // first differing rows of every input of every mixer
    std::lock_guard<std::mutex> l(g_print);
    auto one = [&](const std::string& what, const std::vector<bf16>& x, const std::vector<bf16>& y) {
        const size_t w = x.size() / T; size_t n = 0, rows = 0; Err e; std::string at;
        for (int t = 0; t < T; ++t) {
            size_t r = 0; for (size_t i = t * w; i < (t + 1) * w; ++i) { add_err(e, x[i], y[i]); r += bits(x[i]) != bits(y[i]); }
            if (r && rows++ < 6) at += " " + std::to_string(t) + ":" + std::to_string(r);
            n += r;
        }
        if (n) std::printf("    rank %d %s: %zu values in %zu rows, max %.3g, rms %.2e, row:count%s\n", g_rank, what.c_str(), n, rows, e.max_abs, e.rel_rms(), at.c_str());
    };
    for (size_t k = 0; k < a.qkv.size(); ++k) { one("block " + std::to_string(k) + " projection", a.qkv[k], b.qkv[k]); one("block " + std::to_string(k) + " second projection", a.aux[k], b.aux[k]); }
    one("final hidden", a.fin, b.fin);
}
static void show(const std::string& what, const Diff& d) {
    if (g_rank) return;
    auto e = [](const char* n, const Err& x) { char b[160]; std::snprintf(b, sizeof b, " %s: %.3f%% of values, rms %.2e of the signal, max %.3g;", n, 100 * x.frac(), x.rel_rms(), x.max_abs); return std::string(b); };
    std::printf("  %s\n   %s%s\n   %s%s\n   %s expert sets differ in %zu of %zu rows\n", what.c_str(), e("wide stream", d.wide).c_str(), e("final hidden", d.fin).c_str(), e("mixer projections", d.qkv).c_str(),
                e("decay/beta and index keys", d.aux).c_str(), e("final hidden of rows with the same experts", d.fin_same).c_str(), d.route, d.routes);
    std::printf("    mixer projection of each block, rms:"); for (const Err& x : d.block) std::printf(" %.2e", x.rel_rms()); std::printf("\n");
    std::fflush(stdout);
}

struct Variant {
    int prio = 0, ahead = 0;
    std::string text() const { return (prio ? ", AF_RDMA_PRIO=" + std::to_string(prio) : "") + (ahead ? ", AF_SEQ_FFN_AHEAD=" + std::to_string(ahead) : ""); }
};
static std::vector<Variant> variants() {
    std::vector<Variant> v; const char* e = std::getenv("SEQ_TEST_VARIANTS"); std::string list = e ? e : "0:0";
    for (char* t = std::strtok(list.data(), ","); t; t = std::strtok(nullptr, ",")) {
        Variant x; if (std::sscanf(t, "%d:%d", &x.prio, &x.ahead) != 2 || (x.prio != 0 && x.prio != 2) || x.ahead < 0 || x.ahead > 2) { std::printf("--variants takes pairs like 2:1\n"); std::exit(2); }
        v.push_back(x);
    }
    return v;
}

static void run_rank(RdmaMesh& mesh, const std::vector<int>& Ts, int D, int B, bool sweep) {
    set_fitq_moe_m64(true); set_fitq_moe_og10(true); set_fitq_ws_max_rows(B); set_rdma_wide_vec4_opt(false); set_wide_residual_vec4_opt(false);
    cudaStream_t st[4]; for (auto& s : st) CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    {
        Model m(D, g_rank, st[0]); Scratch sc(m.w, B); Tap tap(m.w, B);
        Rig rig{m, sc, lt, st[0], st[1], st[2], mesh.dev(), &tap};
        bool owner = g_owner;
        auto bufs = [&] { SeqTrunkBufs b = sc.bufs(); b.owner_ffn = owner; return b; };
        const std::string why = SeqTrunk::refusal(m.w, bufs(), 2);
        if (!why.empty()) { std::printf("refused: %s\n", why.c_str()); std::exit(4); }
        if (owner) {
            ModelWeights w = m.w; w.blocks[3].moe.peer_w2 = LinearWeight{};
            check(g_rank, "refusal without the other half of a matrix", SeqTrunk::refusal(w, bufs(), 2).find("AF_OWNER_FFN") == std::string::npos, true);
            const size_t w1 = size_t(m.w.cfg.local_moe_shared_hidden(2)) * D, need = OwnerFfn::Slots(w1, w1, size_t(D) * m.w.cfg.moe_latent_dim / 2).end;
            SeqTrunkBufs b = bufs(); b.moe_inter_bytes = need;
            check(g_rank, "expert scratch of just the right size", !SeqTrunk::refusal(m.w, b, 2).empty(), true);
            b.moe_inter_bytes = need - 1;
            check(g_rank, "refusal with one byte of expert scratch less", SeqTrunk::refusal(m.w, b, 2).find("AF_OWNER_FFN") == std::string::npos, true);
        }
        for (int T : Ts) {
            const std::string tag = "T=" + std::to_string(T) + " D=" + std::to_string(D);
            const auto h0 = rnd16(size_t(T) * 3 * D, 77u + T, 1.0f);
            auto fresh = [&] { CK(cudaMemset(tap.wide, 0x7f, tap.wide.n * 2)); tap.wide.put(h0); };
            unsigned long long schedule = 0;   // of the last trunk run: streams and kernels in the order of their launches
            auto trunk = [&](int stripe, int unit, const Variant& var) {
                SeqTrunkBufs tb = bufs();
                std::unique_ptr<Buf<bf16>> ring_shared;
                if (g_ring) {
                    const int sr = 2 * seq_shared_slot_rows(B, stripe, unit);
                    if (sr < B) {
                        ring_shared = std::make_unique<Buf<bf16>>(static_cast<size_t>(sr) * D, 0x55);
                        tb.shared_out = *ring_shared;
                        tb.shared_out_rows = static_cast<size_t>(sr);
                    }
                }
                SeqTrunk tr; tr.init(m.w, tb, stripe, unit, var.ahead); fresh();
                launch_wide_read_rmsnorm(tap.wide, m.w.blocks[0].attn_res.read_logit, m.w.blocks[0].attn_norm, sc.normed_a, T, D, 3, m.w.cfg.norm_eps, st[0]);
                size_t mb = 0;   // the latent reduction runs once per MoE block, on the stream that also delivered its routing
                if (gpuemu_mark) gpuemu_mark((tag + " stripes " + std::to_string(stripe) + "," + std::to_string(unit) + var.text()).c_str());
                if (gpuemu_schedule) gpuemu_schedule();
                tr.run(m.w, mesh.dev(), SeqTrunkStreams{st[0], st[1], st[2], var.prio == 2 ? st[3] : nullptr}, lt, T, tap.wide, sc.final_hidden(),
                       [&](int bi, const bf16* n, int t, bf16* o, bool pre) { rig.mixer(bi, n, t, o, pre); },
                       [&](bf16* b, size_t n, cudaStream_t s) {
                           while (m.w.blocks[mb].spec.ffn != FfnType::MOE) ++mb;
                           CK(cudaMemcpyAsync(tap.ids[mb++], sc.ids, size_t(T) * 40, cudaMemcpyDeviceToDevice, s)); rig.allreduce(b, n, s);
                       },
                       [&](int bi, int step) {   // the owner path has no all-reduce of the latents: the ids of a block are complete on the RDMA stream here
                           if (owner && step == 1 && m.w.blocks[bi].spec.ffn == FfnType::MOE) CK(cudaMemcpyAsync(tap.ids[bi], sc.ids, size_t(T) * 40, cudaMemcpyDeviceToDevice, st[2]));
                       });
                if (gpuemu_schedule) schedule = gpuemu_schedule();
                CK(cudaMemcpyAsync(tap.fin, sc.final_hidden(), size_t(T) * D * 2, cudaMemcpyDeviceToDevice, st[0]));
                CK(cudaStreamSynchronize(st[0]));                                   // must be enough: the trunk joins its streams
                if (ring_shared) check(g_rank, tag + " ring shared_out guard", ring_shared->guard());
                return shoot(tap, T, D, m.w);
            };
            int pairs = 4, unit = 2; if (const char* s = std::getenv("SEQ_TEST_STRIPES")) if (std::sscanf(s, "%d,%d", &pairs, &unit) != 2) { std::printf("--stripes takes two numbers\n"); std::exit(2); }
            if (g_a8_ab) {
                set_rdma_wide_vec4_opt(true);
                auto run = [&](int on) {
                    // Both processes start a fresh trunk with the same inputs and no cached graphs.
                    if (!af_set(AfKnob::AF_A8_SUM16, on) || af(AF_A8_SUM16) != on) std::exit(2);
                    same_as_peer(tag + " A8 mode", af_digest());
                    const auto arm = tag + " vec4 AF_A8_SUM16=" + std::to_string(on);
                    Shot x = trunk(pairs, unit, Variant{});
                    same_as_peer(arm + " final hidden", hash_of(x.fin));
                    check(g_rank, arm + " guard zones", sc.guards() + tap.wide.guard() + tap.fin.guard());
                    if (g_gather) check(g_rank, arm + " mixer gather", tap.gather_bad());
                    return x;
                };
                const Shot ref = run(0), opt = run(1);
                auto differs = [](const auto& x, const auto& y) {
                    return x.size() != y.size() || std::memcmp(x.data(), y.data(), x.size() * sizeof(x[0])) != 0;
                };
                size_t qkv = 0, aux = 0, ids = 0;
                for (size_t i = 0; i < m.w.blocks.size(); ++i) {
                    qkv += differs(ref.qkv[i], opt.qkv[i]);
                    aux += differs(ref.aux[i], opt.aux[i]);
                    if (m.w.blocks[i].spec.ffn == FfnType::MOE) ids += differs(ref.ids[i], opt.ids[i]);
                }
                check(g_rank, tag + " vec4 A8 wide bytes, including other rank's rows", differs(ref.wide, opt.wide));
                check(g_rank, tag + " vec4 A8 final hidden bytes", differs(ref.fin, opt.fin));
                check(g_rank, tag + " vec4 A8 mixer projection bytes", qkv);
                check(g_rank, tag + " vec4 A8 decay, beta and index bytes", aux);
                check(g_rank, tag + " vec4 A8 ordered expert IDs", ids);
                std::printf("  rank %d %s vec4 A8 off/on complete, failed checks so far %d\n", g_rank, tag.c_str(), int(g_fail));
                std::fflush(stdout);
                continue;
            }
            fresh(); serial(rig, T, tap.wide, tap.fin, true);  const Shot A = shoot(tap, T, D, m.w);
            Shot Bs; if (!g_quick) { fresh(); serial(rig, T, tap.wide, tap.fin, false); Bs = shoot(tap, T, D, m.w); }
            same_as_peer(tag + " serial A: final hidden", hash_of(A.fin)); if (!g_quick) same_as_peer(tag + " serial B: final hidden", hash_of(Bs.fin));
            auto exact = [&](const Shot& s, const std::string& what) {
                const Diff d = compare(A, s, T, D, m.w);
                if (d.qkv.diff + d.aux.diff + d.fin.diff) where(A, s, T, D);
                check(g_rank, tag + " " + what + ": wide stream, owned rows", d.wide.diff); check(g_rank, tag + " " + what + ": final hidden, all rows", d.fin.diff);
                check(g_rank, tag + " " + what + ": mixer projections, all rows", d.qkv.diff); check(g_rank, tag + " " + what + ": decay/beta and index keys", d.aux.diff);
                check(g_rank, tag + " " + what + ": expert sets", d.route); check(g_rank, tag + " " + what + ": guard zones", sc.guards() + tap.wide.guard());
                same_as_peer(tag + " " + what + ": final hidden", hash_of(s.fin));
                if (g_gather) check(g_rank, tag + " " + what + ": the collective of the SMQA mixer", tap.gather_bad());
                if (af(AF_FITQ_WS_LAZY)) check(g_rank, tag + " " + what + ": FITQ2 workspaces for main and moe only", fitq_workspace_sets() != 2);
            };
            const auto name = [](int p, int u, const Variant& v) { return "stripes of " + std::to_string(512 * p) + ", units of " + std::to_string(u) + v.text(); };
            const std::vector<Variant> vars = variants(); const Shot X = trunk(pairs, unit, vars[0]); exact(X, name(pairs, unit, vars[0]));
            std::vector<unsigned long long> seen = {schedule};
            for (size_t i = 1; i < vars.size(); ++i) {
                exact(trunk(pairs, unit, vars[i]), name(pairs, unit, vars[i]));
                if (gpuemu_schedule) check(g_rank, tag + " " + name(pairs, unit, vars[i]) + ": a schedule of its own", std::count(seen.begin(), seen.end(), schedule));
                seen.push_back(schedule);
            }
            if (sweep) for (auto p : {std::pair<int, int>{1, 1}, {1, 3}, {2, 1}, {3, 2}, {64, 1}}) for (const Variant& v : vars) exact(trunk(p.first, p.second, v), name(p.first, p.second, v));
            if (g_vec4) {
                set_rdma_wide_vec4_opt(true);
                auto same = [&](const Shot& x, const Shot& y) { const Diff z = compare(x, y, T, D, m.w); return z.wide.diff + z.fin.diff + z.qkv.diff + z.aux.diff + z.route; };
                for (int sum16 : {0, 1}) {
                    if (!af_set(AfKnob::AF_A8_SUM16, sum16)) std::exit(2);
                    owner = false; const Shot off = trunk(pairs, unit, vars[0]);
                    owner = true;  const Shot on = trunk(pairs, unit, vars[0]);
                    owner = g_owner;
                    check(g_rank, tag + " vec4, AF_A8_SUM16=" + std::to_string(sum16) + ": AF_OWNER_FFN off and on", same(off, on));
                    check(g_rank, tag + " vec4: guard zones", sc.guards() + tap.wide.guard());
                }
                af_set(AfKnob::AF_A8_SUM16, 0); set_rdma_wide_vec4_opt(false);
            }
            if (g_quick) continue;
            show(tag + " trunk against upstream arithmetic (B)", compare(Bs, X, T, D, m.w));
            set_rdma_wide_vec4_opt(true);
            const Shot V = trunk(4, 2, vars[0]); same_as_peer(tag + " vec4: final hidden", hash_of(V.fin));
            const Diff dv = compare(Bs, V, T, D, m.w); show(tag + " trunk with vec4 kernels against upstream arithmetic (B)", dv);
            set_wide_residual_vec4_opt(true); fresh(); serial(rig, T, tap.wide, tap.fin, false); const Shot Bv = shoot(tap, T, D, m.w);
            show(tag + " for scale: upstream arithmetic with and without its own vec4 kernels", compare(Bs, Bv, T, D, m.w));
            set_rdma_wide_vec4_opt(false); set_wide_residual_vec4_opt(false);
            auto h1 = h0; { std::mt19937 g(5u + T); for (auto& x : h1) { uint16_t u = bits(x); if (u & 0x7fff) u += (g() & 1) ? 1 : -1; std::memcpy(&x, &u, 2); } }
            CK(cudaMemset(tap.wide, 0x7f, tap.wide.n * 2)); tap.wide.put(h1); serial(rig, T, tap.wide, tap.fin, false); const Diff dp = compare(Bs, shoot(tap, T, D, m.w), T, D, m.w);
            show(tag + " for scale: upstream arithmetic, every input value moved by one BF16 step", dp);
            check(g_rank, tag + " trunk against upstream arithmetic: no further away than upstream with the moved input", dv.fin.rel_rms() > dp.fin.rel_rms() || dv.wide.rel_rms() > dp.wide.rel_rms());
        }
    }
    cublasLtDestroy(lt); for (auto& s : st) CK(cudaStreamDestroy(s));
}

int main(int argc, char** argv) {
    std::vector<int> Ts; int D = 512, B = 4096; bool sweep = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--a8-ab") g_a8_ab = true;
        if (a == "--owner") g_owner = true;
        if (a == "--vec4") g_vec4 = true;
        if (a == "--ring") g_ring = true;
        if (a == "--T") { for (char* t = std::strtok(argv[++i], ","); t; t = std::strtok(nullptr, ",")) Ts.push_back(std::atoi(t)); }
        else if (a == "--D") D = std::atoi(argv[++i]); else if (a == "--B") B = std::atoi(argv[++i]); else if (a == "--sweep") sweep = true; else if (a == "--w2-fq5") g_w2 = FitqCode::FQ5; else if (a == "--quick") g_quick = true; else if (a == "--gather") g_gather = true;
    }
    if (Ts.empty()) Ts = {2048, 2049, 2303, 3333, 4096};
    std::string joined; for (int t : Ts) joined += (joined.empty() ? "" : ",") + std::to_string(t);
    setenv("NC_RDMA_PROXY_CPU", "-1", 0);
    for (int i = 1; i + 1 < argc; ++i) if (!std::strcmp(argv[i], "--stripes")) setenv("SEQ_TEST_STRIPES", argv[i + 1], 1);   // for both processes
    for (int i = 1; i + 1 < argc; ++i) if (!std::strcmp(argv[i], "--variants")) setenv("SEQ_TEST_VARIANTS", argv[i + 1], 1);

    // Rank 1 is a second process: the FITQ2 workspaces are per process and there are four of them, the trunk uses three at most.
    const char* child = std::getenv("SEQ_TEST_CHILD"); int mesh_fd = -1; pid_t pid = 0;
    if (child) { std::sscanf(child, "%d,%d", &mesh_fd, &g_ctl); g_rank = 1; }
    else {
        int a[2], b[2]; if (socketpair(AF_UNIX, SOCK_STREAM, 0, a) || socketpair(AF_UNIX, SOCK_STREAM, 0, b)) { std::perror("socketpair"); return 1; }
        std::fflush(stdout); pid = fork();
        if (pid == 0) {
            setenv("SEQ_TEST_CHILD", (std::to_string(a[1]) + "," + std::to_string(b[1])).c_str(), 1); unsetenv("EMU_MANIFEST"); close(a[0]); close(b[0]);
            if (const char* t = std::getenv("EMU_ORDER_TRACE")) setenv("EMU_ORDER_TRACE", (std::string(t) + ".1").c_str(), 1);   // a trace per rank
            std::vector<std::string> v = {argv[0], "--T", joined, "--D", std::to_string(D), "--B", std::to_string(B)}; if (sweep) v.push_back("--sweep"); if (g_w2 == FitqCode::FQ5) v.push_back("--w2-fq5"); if (g_quick) v.push_back("--quick"); if (g_gather) v.push_back("--gather");
            if (g_a8_ab) v.push_back("--a8-ab");
            if (g_owner) v.push_back("--owner");
            if (g_vec4) v.push_back("--vec4");
            if (g_ring) v.push_back("--ring");
            std::vector<char*> p; for (auto& s : v) p.push_back(s.data()); p.push_back(nullptr);
            execv("/proc/self/exe", p.data()); std::perror("execv"); _exit(1);
        }
        close(a[1]); close(b[1]); mesh_fd = a[0]; g_ctl = b[0];
    }
    CK(cudaSetDevice(0));
    {
        RdmaMesh mesh;
        if (!mesh.init(2, g_rank, g_rank == 0 ? std::vector<int>{mesh_fd} : std::vector<int>{}, g_rank == 0 ? -1 : mesh_fd) || !mesh.active()) { std::printf("rank %d: no RDMA mesh\n", g_rank); return 1; }
        run_rank(mesh, Ts, D, B, sweep);
        uint64_t p; swap_str(1, p);   // both done before a slab goes away
    }
    int rc = 0;
    if (g_rank == 0) { int st = 0; waitpid(pid, &st, 0); if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) { std::printf("  [FAIL] rank 1 ended with status %d\n", st); g_fail++; } rc = finish(); }
    else rc = g_fail ? 1 : 0;
    return rc;
}
