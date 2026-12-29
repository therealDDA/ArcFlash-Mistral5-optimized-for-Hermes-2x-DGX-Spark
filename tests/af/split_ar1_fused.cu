// Two emulated RDMA ranks: bitwise-exactness and RDMA-order verification for AF_SPLIT_AR1_FUSED.
//   1. Fused AR#1b (launch_rdma_fused_ar_latent_rmsnorm_a8 + launch_fitq_linear_decode_prequant) vs unfused
//      baseline across R = 5, 8, 12, 16, 20, 32 (single-rail + dual-rail, moe_accum_f32, og10, and bf16 paths).
//   2. Full split-AR#1 two-stream CUDA Graph sequence (POST -> RECEIVE -> AR#1a -> AR#1b -> routed_up -> AR#2)
//      with RdmaOrder checking and node-priority predecessor verification.
//   3. Above-16 fitq_dual_gate_down (<C,3> / <C,4>) across R = 17, 20, 24, 25, 32 and codes 1/2/3.
//
// Run under emulator:
//   EMU_ORDER=1 EMU_RACE=2 tools/gpuemu/run.sh -t tests/af/split_ar1_fused.cu
#include "af_knobs.h"
#include "af_node_prio.h"
#include "af_rdma_order.h"
#include "seq_test_util.h"

#include <pthread.h>
#include <cstring>
#include <string>
#include <vector>

using namespace nc;
using namespace seqtest;

namespace {

constexpr int L_DIM = 1536;
constexpr int TOP_K = 10;

template <class T>
size_t count_bit_diffs(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) ++bad;
    }
    return bad;
}

std::vector<float> rnd_f32(size_t n, uint32_t seed, float sd = 0.6f) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

std::vector<uint8_t> rnd_u8(size_t n, uint32_t seed) {
    std::mt19937 g(seed);
    std::vector<uint8_t> v(n);
    for (auto& x : v) x = static_cast<uint8_t>(g() & 0xFFu);
    return v;
}

struct FitqLinRig {
    int N, K;
    FitqCode code;
    Buf<uint32_t> data, sign_in, sign_out;
    Buf<float> s_row;
    LinearWeight W{};

    FitqLinRig(int n, int k, FitqCode c, bool with_sign_in, uint32_t seed)
        : N(n), K(k), code(c),
          data(rnd32(size_t(n / 16) * size_t(k / 16) * size_t(fitq_tile_words(c)), seed)),
          sign_in(rnd32(size_t(k / 32), seed + 1)),
          sign_out(rnd32(size_t(n / 32), seed + 2)),
          s_row(size_t(n)) {
        std::mt19937 g(seed + 3);
        std::uniform_real_distribution<float> d(0.004f, 0.015f);
        std::vector<float> sr(static_cast<size_t>(n));
        for (auto& x : sr) x = d(g);
        s_row.put(sr);
        W.data = data.p;
        W.N = n;
        W.K = k;
        W.mode = WeightQuantMode::FITQ2;
        W.fitq_code = c;
        W.fitq_rot_out = 128;
        W.fitq_s_row = s_row.p;
        W.fitq_sign_in = with_sign_in ? sign_in.p : nullptr;
        W.fitq_sign_out = sign_out.p;
    }
};

// Build valid planar og10 buffer for T*10 slots at L_DIM=1536
struct Og10Rig {
    int T, E;
    size_t slot_b;
    Buf<uint8_t> og10;
    Buf<int32_t> tok_to_slot, topk_ids;
    Buf<uint32_t> w2_sign_out;
    MoeRoutedWeights experts{};

    Og10Rig(int t, int e, uint32_t seed)
        : T(t), E(e),
          slot_b((size_t(L_DIM >> 7) * 164ULL + 31ULL) & ~31ULL),
          og10(size_t(t * TOP_K) * slot_b),
          tok_to_slot(size_t(t * TOP_K)),
          topk_ids(size_t(t * TOP_K)),
          w2_sign_out(rnd32(size_t(e) * size_t(L_DIM >> 5), seed + 7)) {
        const int total_slots = t * TOP_K;
        const int n_blks = L_DIM >> 7;
        const size_t hi_plane = size_t(n_blks) << 7;
        const size_t sc_plane = hi_plane + (size_t(n_blks) << 5);
        std::mt19937 g(seed);
        std::vector<int32_t> perm(total_slots), ids(total_slots);
        for (int i = 0; i < total_slots; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), g);
        for (int i = 0; i < total_slots; ++i) ids[i] = static_cast<int32_t>(g() % static_cast<uint32_t>(e));
        tok_to_slot.put(perm);
        topk_ids.put(ids);

        std::vector<uint8_t> raw = rnd_u8(size_t(total_slots) * slot_b, seed + 13);
        std::uniform_real_distribution<float> sd(0.0005f, 0.005f);
        for (int s = 0; s < total_slots; ++s) {
            float* sc = reinterpret_cast<float*>(raw.data() + size_t(s) * slot_b + sc_plane);
            for (int b = 0; b < n_blks; ++b) sc[b] = sd(g);
        }
        og10.put(raw);

        experts.is_fitq2 = true;
        experts.num_experts = e;
        experts.latent_dim = L_DIM;
        experts.fitq_w2_sign_out = w2_sign_out.p;
    }
};

// Test 1: Fused AR#1b + prequant routed_up vs unfused baseline across R=5,8,12,16,20,32
void test_fused_ar1b_case(int rank, const RdmaDevChannel& ch, cudaStream_t s,
                          int R, int mode, FitqCode code, bool with_sign_in) {
    // mode: 0 = BF16, 1 = F32 (R<=16), 2 = OG10 (R=17..32)
    constexpr int D_LOC = 256; // 2 N128 blocks; full L=1536 (12 WHT-128 blocks)
    constexpr float EPS = 1e-5f;
    const char* mname = (mode == 1) ? "f32" : (mode == 2 ? "og10" : "bf16");
    const std::string tag = "R=" + std::to_string(R) + " " + mname +
                            " c=" + std::to_string(int(code)) +
                            " sgn=" + std::to_string(with_sign_in);

    FitqLinRig up_rig(D_LOC, L_DIM, code, with_sign_in, 1000u + uint32_t(R * 17 + mode * 3));
    Buf<bf16> norm_w(rnd16(L_DIM, 2000u + uint32_t(R), 0.15f, 1.0f));

    // Inputs per rank
    std::vector<float> h_f32;
    std::vector<bf16> h_bf16;
    Buf<float> d_f32(mode == 1 ? size_t(R) * L_DIM : 1);
    Buf<bf16> d_ref_in(size_t(R) * L_DIM);
    std::unique_ptr<Og10Rig> og;

    if (mode == 1) {
        h_f32 = rnd_f32(size_t(R) * L_DIM, 3000u + uint32_t(R * 31 + rank * 7));
        d_f32.put(h_f32);
        h_bf16.resize(size_t(R) * L_DIM);
        for (size_t i = 0; i < h_f32.size(); ++i) h_bf16[i] = __float2bfloat16_rn(h_f32[i]);
        d_ref_in.put(h_bf16);
    } else if (mode == 2) {
        og = std::make_unique<Og10Rig>(R, 32, 4000u + uint32_t(R * 37 + rank * 11));
    } else {
        h_bf16 = rnd16(size_t(R) * L_DIM, 5000u + uint32_t(R * 41 + rank * 13));
        d_ref_in.put(h_bf16);
    }

    Buf<bf16> ref_ar(size_t(R) * L_DIM, 0x31);
    Buf<bf16> ref_out(size_t(R) * D_LOC, 0x32);
    Buf<bf16> fused_out(size_t(R) * D_LOC, 0x33);

    uint32_t* ws_q = nullptr;
    float* ws_sc = nullptr;
    float* ws_sum = nullptr;
    float* ws_sum2 = nullptr;
    get_fitq_a8_buffers(s, ws_q, ws_sc, ws_sum, ws_sum2);

    const size_t q_n = size_t(R) * (L_DIM / 4);
    const size_t sc_n = size_t(R) * (L_DIM / 128);
    const bool need_sum = (code == FitqCode::FQ5);

    // --- Unfused baseline ---
    if (mode == 2) {
        launch_moe_fitq2_reduce_og10(og->og10.p, og->tok_to_slot.p, og->topk_ids.p,
                                     og->experts, d_ref_in.p, R, 0, s);
    }
    launch_rdma_allreduce_bf16(ch, d_ref_in.p, ref_ar.p, size_t(R) * L_DIM, s);
    launch_fitq_rmsnorm_linear(ref_ar.p, norm_w.p, EPS, up_rig.W, ref_out.p, R, s);
    CK(cudaStreamSynchronize(s));

    std::vector<uint32_t> ref_q(q_n);
    std::vector<float> ref_sc(sc_n), ref_sum(R, 0.0f);
    CK(cudaMemcpy(ref_q.data(), ws_q, q_n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ref_sc.data(), ws_sc, sc_n * sizeof(float), cudaMemcpyDeviceToHost));
    if (need_sum) CK(cudaMemcpy(ref_sum.data(), ws_sum, size_t(R) * sizeof(float), cudaMemcpyDeviceToHost));

    // Poison workspace A8 buffers before fused run so stale data cannot mask a bug
    CK(cudaMemsetAsync(ws_q, 0x5A, q_n * sizeof(uint32_t), s));
    CK(cudaMemsetAsync(ws_sc, 0x5A, sc_n * sizeof(float), s));
    if (need_sum) CK(cudaMemsetAsync(ws_sum, 0x5A, size_t(R) * sizeof(float), s));

    // --- Fused AR#1b + prequant routed_up ---
    launch_rdma_fused_ar_latent_rmsnorm_a8(
        ch,
        (mode == 0) ? d_ref_in.p : nullptr,
        (mode == 1) ? d_f32.p : nullptr,
        (mode == 2) ? og->og10.p : nullptr,
        (mode == 2) ? og->tok_to_slot.p : nullptr,
        (mode == 2) ? og->topk_ids.p : nullptr,
        (mode == 2) ? og->w2_sign_out.p : nullptr,
        norm_w.p, up_rig.W.fitq_sign_in,
        ws_q, ws_sc, need_sum ? ws_sum : nullptr,
        R, L_DIM, EPS, s);
    launch_fitq_linear_decode_prequant(up_rig.W, fused_out.p, R, s);
    CK(cudaStreamSynchronize(s));

    std::vector<uint32_t> got_q(q_n);
    std::vector<float> got_sc(sc_n), got_sum(R, 0.0f);
    CK(cudaMemcpy(got_q.data(), ws_q, q_n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_sc.data(), ws_sc, sc_n * sizeof(float), cudaMemcpyDeviceToHost));
    if (need_sum) CK(cudaMemcpy(got_sum.data(), ws_sum, size_t(R) * sizeof(float), cudaMemcpyDeviceToHost));

    const auto ref_y = ref_out.get();
    const auto got_y = fused_out.get();
    size_t bad = ref_ar.guard() + ref_out.guard() + fused_out.guard() + d_ref_in.guard() + norm_w.guard();
    bad += count_bit_diffs(ref_q, got_q);
    bad += count_bit_diffs(ref_sc, got_sc);
    if (need_sum) bad += count_bit_diffs(ref_sum, got_sum);
    bad += count_bit_diffs(ref_y, got_y);
    check(rank, "fused_ar1b " + tag + " (0 bit diffs)", bad);
    same_on_ranks("fused_ar1b " + tag + " a8_q", hash_of(got_q));
    same_on_ranks("fused_ar1b " + tag + " routed_out", hash_of(got_y));
}

// Test 2: Full two-stream split-AR#1 CUDA Graph sequence + RdmaOrder + node-prio predecessor check
void test_split_ar1_graph_sequence(int rank, const RdmaDevChannel& ch,
                                   cudaStream_t main_s, cudaStream_t moe_s, int R) {
    constexpr int D = 512;      // compact D divisible by 128 & 2*8 for fast graph replay in gpuemu
    constexpr int D_LOC = D / 2;
    constexpr int L_LOC = L_DIM / 2;
    constexpr int E_LOC = 32;
    constexpr float EPS = 1e-5f;

    cudaEvent_t ev_short{}, ev_unpack{}, ev_mix_ar{}, ev_moe_done{};
    CK(cudaEventCreateWithFlags(&ev_short, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_unpack, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_mix_ar, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_moe_done, cudaEventDisableTiming));

    Buf<bf16> lat_loc(rnd16(size_t(R) * L_LOC, 6001u + rank));
    Buf<float> rtr_loc(rnd_f32(size_t(R) * E_LOC, 6005u + rank));
    Buf<bf16> lat_full(size_t(R) * L_DIM, 0x11);
    Buf<float> rtr_full(size_t(R) * (E_LOC * 2), 0x12);
    Buf<bf16> wide(rnd16(size_t(R) * 3 * D, 6010u));
    Buf<bf16> mix_part(rnd16(size_t(R) * D, 6015u + rank));
    Buf<bf16> sh_part(rnd16(size_t(R) * D, 6020u + rank));
    Buf<bf16> wlog(rnd16(3, 6021)), rlog(rnd16(3, 6022)), r1log(rnd16(3, 6023)), nw(rnd16(D, 6024, 0.1f, 1.0f));
    Buf<bf16> normed_ffn(size_t(R) * D, 0x13), next_out(size_t(R) * D, 0x14);
    Buf<bf16> routed_out(size_t(R) * D_LOC, 0x15);
    Buf<float> moe_f32(rnd_f32(size_t(R) * L_DIM, 6030u + rank));
    Buf<bf16> routed_nw(rnd16(L_DIM, 6035u, 0.1f, 1.0f));

    FitqLinRig up_rig(D_LOC, L_DIM, FitqCode::FQ5, true, 6040u);
    FitqLinRig main_proj(D, D, FitqCode::FQ5, true, 6050u); // main-stream N128 decode kernel (must NOT be low-prio!)
    Buf<bf16> main_proj_out(size_t(R) * D, 0x16);

    uint32_t *moe_q = nullptr;
    float *moe_sc = nullptr, *moe_sum = nullptr, *moe_sum2 = nullptr;
    get_fitq_a8_buffers(moe_s, moe_q, moe_sc, moe_sum, moe_sum2);

    RdmaPfPlan pl_zero{};

    // Capture full split-AR#1 sequence into a CUDA graph (matching src/engine.cu)
    cudaGraph_t graph{};
    CK(cudaStreamBeginCapture(main_s, cudaStreamCaptureModeThreadLocal));
    // 1. Pre-AR post on main_s, unpack on moe_s
    launch_rdma_post_moe_proj(ch, lat_loc.p, rtr_loc.p, R, L_LOC, E_LOC, main_s);
    CK(cudaEventRecord(ev_short, main_s));
    CK(cudaStreamWaitEvent(moe_s, ev_short, 0));
    launch_rdma_wait_unpack_moe_proj(ch, lat_full.p, rtr_full.p, R, L_LOC, E_LOC, moe_s, true);
    CK(cudaEventRecord(ev_unpack, moe_s));
    CK(cudaEventRecord(ev_moe_done, moe_s));
    // 2. Main stream projection (must stay high-prio!) + wait unpack + AR#1a
    launch_fitq_linear(normed_ffn.p, main_proj.W, main_proj_out.p, nullptr, 0, R, false, main_s);
    CK(cudaStreamWaitEvent(main_s, ev_unpack, 0));
    launch_rdma_fused_allreduce_wide_residual(
        ch, wide.p, mix_part.p, nullptr, nullptr, 0,
        wlog.p, rlog.p, 0.5f, r1log.p, nw.p, normed_ffn.p,
        nullptr, nullptr, nullptr, R, D, 3, EPS, main_s,
        nullptr, 0u, false, &pl_zero, nullptr, nullptr);
    CK(cudaEventRecord(ev_mix_ar, main_s));
    CK(cudaStreamWaitEvent(main_s, ev_moe_done, 0));
    // 3. moe_s: wait AR#1a -> fused AR#1b -> prequant routed_up -> ev_moe_done (#2)
    CK(cudaStreamWaitEvent(moe_s, ev_mix_ar, 0));
    launch_rdma_fused_ar_latent_rmsnorm_a8(
        ch, nullptr, moe_f32.p, nullptr, nullptr, nullptr, nullptr,
        routed_nw.p, up_rig.W.fitq_sign_in, moe_q, moe_sc, moe_sum,
        R, L_DIM, EPS, moe_s);
    launch_fitq_linear_decode_prequant(up_rig.W, routed_out.p, R, moe_s);
    CK(cudaEventRecord(ev_moe_done, moe_s));
    // 4. main_s: wait moe_done (#2) -> AR#2
    CK(cudaStreamWaitEvent(main_s, ev_moe_done, 0));
    launch_rdma_fused_allreduce_wide_residual(
        ch, wide.p, sh_part.p, routed_out.p, nullptr, 0,
        wlog.p, rlog.p, 0.5f, r1log.p, nw.p, next_out.p,
        nullptr, nullptr, nullptr, R, D, 3, EPS, main_s,
        nullptr, 0u, true, &pl_zero, nullptr, nullptr);
    CK(cudaStreamEndCapture(main_s, &graph));

    // Verify graph node-priority classification: exactly 1 AR#1b and 1 routed_up marked low-prio, main_proj stays high-prio!
    size_t n_nodes = 0;
    CK(cudaGraphGetNodes(graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CK(cudaGraphGetNodes(graph, nodes.data(), &n_nodes));
    auto is_routed_up_node = [&](cudaGraphNode_t start) -> bool {
        std::vector<cudaGraphNode_t> stack{start}, visited{start}, dep;
        std::vector<cudaGraphEdgeData> edge;
        while (!stack.empty()) {
            cudaGraphNode_t cur = stack.back();
            stack.pop_back();
            size_t k = 0;
            CK(cudaGraphNodeGetDependencies(cur, nullptr, nullptr, &k));
            if (k == 0) continue;
            dep.resize(k);
            edge.resize(k);
            CK(cudaGraphNodeGetDependencies(cur, dep.data(), edge.data(), &k));
            for (size_t i = 0; i < k; ++i) {
                cudaGraphNode_t d = dep[i];
                if (std::find(visited.begin(), visited.end(), d) != visited.end()) continue;
                visited.push_back(d);
                cudaGraphNodeType dt{};
                CK(cudaGraphNodeGetType(d, &dt));
                if (dt == cudaGraphNodeTypeKernel) {
                    cudaKernelNodeParams dp{};
                    CK(cudaGraphKernelNodeGetParams(d, &dp));
                    const char* dnm = nullptr;
                    CK(cudaFuncGetName(&dnm, dp.func));
                    if (dnm != nullptr && std::strstr(dnm, "rdma_fused_ar_latent_rmsnorm_a8_kernel") != nullptr) return true;
                } else {
                    stack.push_back(d);
                }
            }
        }
        return false;
    };
    int cnt_ar1b = 0, cnt_routed_up = 0, cnt_n128_total = 0;
    for (auto nd : nodes) {
        cudaGraphNodeType nt{};
        CK(cudaGraphNodeGetType(nd, &nt));
        if (nt != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams kp{};
        CK(cudaGraphKernelNodeGetParams(nd, &kp));
        const char* nm = nullptr;
        CK(cudaFuncGetName(&nm, kp.func));
        const bool is_n128 = nm != nullptr && std::strstr(nm, "fitq_a8_imma_decode_n128_kernel") != nullptr;
        const bool is_rup = is_n128 && is_routed_up_node(nd);
        if (is_n128) ++cnt_n128_total;
        if (af_node_prio_expert(nm, 2, R, true, is_rup)) {
            if (std::strstr(nm, "rdma_fused_ar_latent_rmsnorm_a8_kernel") != nullptr) ++cnt_ar1b;
            if (is_rup) ++cnt_routed_up;
        }
    }
    check(rank, "graph_seq R=" + std::to_string(R) + " prio classification",
          size_t(cnt_ar1b != 1) + size_t(cnt_routed_up != 1) + size_t(cnt_n128_total != 2));

    // Replay the captured graph twice across both ranks under EMU_ORDER/EMU_RACE + RdmaOrder
    cudaGraphExec_t exec{};
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int iter = 0; iter < 2; ++iter) {
        rdma_graph_launch(ch, "split_ar1_graph", exec, main_s);
        CK(cudaStreamSynchronize(main_s));
    }
    same_on_ranks("graph_seq R=" + std::to_string(R) + " next_out", hash_of(next_out.get()));
    same_on_ranks("graph_seq R=" + std::to_string(R) + " routed_out", hash_of(routed_out.get()));

    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaEventDestroy(ev_short));
    CK(cudaEventDestroy(ev_unpack));
    CK(cudaEventDestroy(ev_mix_ar));
    CK(cudaEventDestroy(ev_moe_done));
}

// Test 3: Above-16 fitq_dual_gate_down (<C,3>/<C,4>) across R=17,20,24,25,32 and codes 1,2,3
void test_dual_gate_down_above16(cudaStream_t s) {
    constexpr int K = 512; // multiple of 128; exact same kernel math as K=5632
    constexpr int E_LOC = 16;
    constexpr int L_LOC = 256; // 2 N128 blocks

    for (FitqCode code : {FitqCode::FQ3P5, FitqCode::FQ5, FitqCode::FQ6}) {
        FitqLinRig down_rig(L_LOC, K, code, true, 7000u + uint32_t(code) * 19u);
        Buf<bf16> W_gate(rnd16(size_t(E_LOC) * K, 7100u + uint32_t(code)));
        const auto h_wgate = W_gate.get();

        for (int R : {17, 20, 24, 25, 32}) {
            const std::string tag = "dual_gd c=" + std::to_string(int(code)) + " R=" + std::to_string(R);
            Buf<bf16> X(rnd16(size_t(R) * K, 7200u + uint32_t(R * 7 + int(code))));
            const auto h_x = X.get();
            Buf<float> Y_gate(size_t(R) * E_LOC, 0x41);
            Buf<bf16> Y_down_dual(size_t(R) * L_LOC, 0x42);
            Buf<bf16> Y_down_ref(size_t(R) * L_LOC, 0x43);

            // Reference down via launch_fitq_linear (uses fitq_a8_imma_decode_n128_kernel<C, 3/4>)
            launch_fitq_linear(X.p, down_rig.W, Y_down_ref.p, nullptr, 0, R, false, s);
            // Fused dual gate+down
            launch_fitq_dual_gate_down(X.p, W_gate.p, Y_gate.p, E_LOC, down_rig.W, Y_down_dual.p, R, s);
            CK(cudaStreamSynchronize(s));

            size_t bad = X.guard() + W_gate.guard() + Y_gate.guard() + Y_down_dual.guard() + Y_down_ref.guard();
            // 0 bit diffs on FITQ2 down output!
            bad += count_bit_diffs(Y_down_ref.get(), Y_down_dual.get());

            // Verify BF16 gate GEMV against FP64 reference (exact dot product)
            const auto h_yg = Y_gate.get();
            double max_err = 0.0;
            for (int m = 0; m < R; ++m) {
                for (int n = 0; n < E_LOC; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        acc += double(__bfloat162float(h_x[size_t(m) * K + k])) *
                               double(__bfloat162float(h_wgate[size_t(n) * K + k]));
                    }
                    double err = std::fabs(double(h_yg[size_t(m) * E_LOC + n]) - acc);
                    if (err > max_err) max_err = err;
                }
            }
            if (max_err > 1e-4) ++bad;
            check(0, tag + " (down 0-bit-diff, gate max_err=" + std::to_string(max_err) + ")", bad);

            // Verify single-pass launch count (2 kernels: rot_quant + dual_gate_down, zero extra launches!)
            if (R == 20 || R == 32) {
                cudaGraph_t g{};
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                launch_fitq_dual_gate_down(X.p, W_gate.p, Y_gate.p, E_LOC, down_rig.W, Y_down_dual.p, R, s);
                CK(cudaStreamEndCapture(s, &g));
                size_t nn = 0;
                CK(cudaGraphGetNodes(g, nullptr, &nn));
                std::vector<cudaGraphNode_t> ns(nn);
                CK(cudaGraphGetNodes(g, ns.data(), &nn));
                int kcnt = 0;
                for (auto nd : ns) {
                    cudaGraphNodeType nt{};
                    CK(cudaGraphNodeGetType(nd, &nt));
                    if (nt == cudaGraphNodeTypeKernel) ++kcnt;
                }
                CK(cudaGraphDestroy(g));
                check(0, tag + " single-pass launch count (" + std::to_string(kcnt) + "==2)", size_t(kcnt != 2));
            }
        }
    }
}

void worker(int rank, int, RdmaMesh& mesh, cudaStream_t s) {
    const RdmaDevChannel& ch = mesh.dev();
    rdma_order_set(ch, true, true);
    cudaStream_t moe_s{};
    CK(cudaStreamCreateWithFlags(&moe_s, cudaStreamNonBlocking));
    bind_fitq_workspace(s);
    bind_fitq_workspace(moe_s);

    // 1. moe_accum_f32 path: R = 5, 8 (single-rail), 12, 16 (dual-rail), FQ5 & FQ6
    for (int R : {5, 8, 12, 16}) {
        test_fused_ar1b_case(rank, ch, s, R, 1, FitqCode::FQ5, true);
        if (R == 5 || R == 16) test_fused_ar1b_case(rank, ch, s, R, 1, FitqCode::FQ6, false);
    }

    // 2. og10 path: R = 16, 20, 32 (dual-rail), FQ5 & FQ6
    for (int R : {16, 20, 32}) {
        test_fused_ar1b_case(rank, ch, s, R, 2, FitqCode::FQ5, true);
        if (R == 20 || R == 32) test_fused_ar1b_case(rank, ch, s, R, 2, FitqCode::FQ6, false);
    }

    // 3. BF16 fallback path: R = 20, 32
    for (int R : {20, 32}) {
        test_fused_ar1b_case(rank, ch, s, R, 0, FitqCode::FQ5, true);
    }

    // 4. Full two-stream split-AR#1 CUDA Graph sequence with RdmaOrder & node-prio verification
    for (int R : {8, 20}) {
        test_split_ar1_graph_sequence(rank, ch, s, moe_s, R);
    }

    // 5. Above-16 fitq_dual_gate_down (<C,3>/<C,4>) on rank 0
    if (rank == 0) {
        test_dual_gate_down_above16(s);
    }

    CK(cudaStreamDestroy(moe_s));
}

} // namespace

int main() {
    run_ranks(2, worker);
    return finish();
}
