// Bit-exact verification for AF_ARENA_SEQ_SLIM=1 kernels under gpuemu or on GPU:
//   1. launch_embed_wide_init_owned + launch_embed_wide_read_rmsnorm vs full embed_wide_init + wide_read_rmsnorm
//   2. launch_single_to_owned_wide + launch_wide_read_rmsnorm_from_single (in-place) vs full embed_wide_init + wide_read_rmsnorm
//   3. All 5 sequence-trunk RDMA/local wide-residual launchers with owned_wide=true vs owned_wide=false
//      (both vec4 and scalar modes, aligned and unaligned T, with tight owned-only wide buffers and guard zones)
//
// Run under gpuemu:
//   EMU_RACE=2 EMU_ORDER=1 tools/gpuemu/run.sh -t tests/af/arena_seq_slim.cu
//   EMU_RACE=2 EMU_ORDER=1 tools/gpuemu/run.sh -t tests/af/arena_seq_slim.cu -- --scalar
#include "af_knobs.h"
#include "af_seq_trunk.h"
#include "nc_kernels.cuh"
#include "seq_test_util.h"

#include <cstring>
#include <vector>

using namespace nc;
using namespace seqtest;

namespace {

template <class V>
size_t diff_vec(const std::vector<V>& a, const std::vector<V>& b) {
    if (a.size() != b.size()) return 1;
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += std::memcmp(&a[i], &b[i], sizeof(V)) != 0;
    return bad;
}

template <class V>
size_t diff_buf(const Buf<V>& a, const Buf<V>& b) {
    return diff_vec(a.get(), b.get()) + a.guard() + b.guard();
}

// Extract the owned rows [0..n_valid(rank)) from a full [T, S, D] wide buffer.
std::vector<bf16> extract_owned_wide(const std::vector<bf16>& full, int T, int S, int D, int rank) {
    const SeqPart sp(T, 2);
    const int valid = sp.n_valid(rank);
    const size_t row_elems = static_cast<size_t>(S) * static_cast<size_t>(D);
    std::vector<bf16> out(static_cast<size_t>(valid) * row_elems);
    for (int oi = 0; oi < valid; ++oi) {
        const int gt = sp.global_row(oi, rank);
        std::memcpy(out.data() + static_cast<size_t>(oi) * row_elems,
                    full.data() + static_cast<size_t>(gt) * row_elems,
                    row_elems * sizeof(bf16));
    }
    return out;
}

size_t compare_wide_owned(const Buf<bf16>& full_wide, const Buf<bf16>& owned_wide, int T, int S, int D, int rank) {
    const SeqPart sp(T, 2);
    const int valid = sp.n_valid(rank);
    const size_t row_elems = static_cast<size_t>(S) * static_cast<size_t>(D);
    auto want = extract_owned_wide(full_wide.get(), T, S, D, rank);
    auto got_all = owned_wide.get();
    if (got_all.size() < want.size()) return 1;
    std::vector<bf16> got(got_all.begin(), got_all.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(valid) * row_elems));
    return diff_vec(want, got) + full_wide.guard() + owned_wide.guard();
}

void test_block0_init(int rank, cudaStream_t s, int T, int D) {
    const int S = 3, V = 64;
    const float eps = 1e-5f;
    const SeqPart sp(T, 2);
    const std::string tag = "block0 T=" + std::to_string(T) + " D=" + std::to_string(D) + " ";

    std::vector<int> h_tok(T);
    for (int i = 0; i < T; ++i) h_tok[i] = (i * 17 + 5) % V;
    Buf<int> d_tok(h_tok);
    Buf<bf16> d_emb(rnd16(static_cast<size_t>(V) * D, 101u + T));
    Buf<bf16> d_read(rnd16(S, 202u)), d_norm(rnd16(D, 303u, 0.25f, 0.75f));

    // Reference: full embed_wide_init + wide_read_rmsnorm
    Buf<bf16> ref_wide(static_cast<size_t>(T) * S * D, 0x5a);
    Buf<bf16> ref_normed(static_cast<size_t>(T) * D, 0x5a);
    launch_embed_wide_init(d_tok, d_emb, ref_wide, T, D, S, s);
    launch_wide_read_rmsnorm(ref_wide, d_read, d_norm, ref_normed, T, D, S, eps, s);

    // Text path: embed_wide_init_owned + embed_wide_read_rmsnorm
    Buf<bf16> own_wide(static_cast<size_t>(sp.n_owned) * S * D, 0x3c);
    Buf<bf16> text_normed(static_cast<size_t>(T) * D, 0x3c);
    launch_embed_wide_init_owned(d_tok, d_emb, own_wide, T, D, S, rank, s);
    launch_embed_wide_read_rmsnorm(d_tok, d_emb, d_read, d_norm, text_normed, T, D, S, eps, s);

    // Multimodal path: single-stream embed -> single_to_owned_wide -> in-place wide_read_rmsnorm_from_single
    Buf<bf16> mm_single(static_cast<size_t>(T) * D, 0x4d);
    Buf<bf16> mm_wide(static_cast<size_t>(sp.n_owned) * S * D, 0x4d);
    launch_embed_wide_init(d_tok, d_emb, mm_single, T, D, 1, s);
    launch_single_to_owned_wide(mm_single, mm_wide, T, D, S, rank, s);
    launch_wide_read_rmsnorm_from_single(mm_single, d_read, d_norm, mm_single, T, D, S, eps, s);

    CK(cudaStreamSynchronize(s));
    check(rank, tag + "text owned wide", compare_wide_owned(ref_wide, own_wide, T, S, D, rank));
    check(rank, tag + "text block0 normed", diff_buf(ref_normed, text_normed));
    check(rank, tag + "mm owned wide", compare_wide_owned(ref_wide, mm_wide, T, S, D, rank));
    check(rank, tag + "mm in-place block0 normed", diff_buf(ref_normed, mm_single));
}

void test_rdma_owned_wide(int rank, const RdmaDevChannel& ch, cudaStream_t s, int T, int D) {
    const int S = 3;
    const float eps = 1e-5f, forget = 0.25f;
    const SeqPart sp(T, 2);
    const int n = sp.n_owned;
    const size_t d = static_cast<size_t>(D);
    const std::string tag = "rdma T=" + std::to_string(T) + " D=" + std::to_string(D) + " ";

    const auto h_wide_full = rnd16(static_cast<size_t>(T) * S * d, 500u + T);
    std::vector<bf16> h_wide_own(static_cast<size_t>(n) * S * d);
    {
        auto valid_own = extract_owned_wide(h_wide_full, T, S, D, rank);
        std::memcpy(h_wide_own.data(), valid_own.data(), valid_own.size() * sizeof(bf16));
    }
    Buf<bf16> partial(rnd16(static_cast<size_t>(T) * d, 600u + T + rank));
    Buf<bf16> own_p0(rnd16(static_cast<size_t>(n) * d, 700u + T + rank));
    Buf<bf16> own_p1(rnd16(static_cast<size_t>(n) * d, 800u + T + rank));
    Buf<bf16> wl(rnd16(S, 11)), rl(rnd16(S, 12)), r1(rnd16(S, 13)), r2(rnd16(S, 14));
    Buf<bf16> n1(rnd16(d, 15, 0.25f, 0.75f)), n2(rnd16(d, 16, 0.25f, 0.75f));
    Buf<uint32_t> signs(rnd32(d / 32, 17));

    // 1. launch_rdma_allreduce_bf16_rs_ag_wide (with read2)
    {
        Buf<bf16> w_ref(h_wide_full), w_own(h_wide_own);
        Buf<bf16> o1_ref(static_cast<size_t>(T) * d), o1_own(static_cast<size_t>(T) * d);
        Buf<bf16> o2_ref(static_cast<size_t>(n) * d), o2_own(static_cast<size_t>(n) * d);
        launch_rdma_allreduce_bf16_rs_ag_wide(ch, w_ref, partial, wl, rl, forget, r1, n1, o1_ref, r2, n2, o2_ref, T, D, S, eps, s, 0, nullptr, nullptr, 0, nullptr, 0, false);
        launch_rdma_allreduce_bf16_rs_ag_wide(ch, w_own, partial, wl, rl, forget, r1, n1, o1_own, r2, n2, o2_own, T, D, S, eps, s, 0, nullptr, nullptr, 0, nullptr, 0, true);
        CK(cudaStreamSynchronize(s));
        check(rank, tag + "rs_ag_wide wide", compare_wide_owned(w_ref, w_own, T, S, D, rank));
        check(rank, tag + "rs_ag_wide out1", diff_buf(o1_ref, o1_own));
        check(rank, tag + "rs_ag_wide out2", diff_buf(o2_ref, o2_own));
    }

    // 2. launch_rdma_allreduce_bf16_rs_ag_wide_a8 (both AF_A8_SUM16=0 and 1, with and without read2)
    for (int sum16 : {0, 1}) {
        af_set(AfKnob::AF_A8_SUM16, sum16);
        for (bool two : {false, true}) {
            Buf<bf16> w_ref(h_wide_full), w_own(h_wide_own);
            Buf<uint32_t> aq_ref(static_cast<size_t>(T) * (d >> 2)), aq_own(static_cast<size_t>(T) * (d >> 2));
            Buf<float> asc_ref(static_cast<size_t>(T) * (d >> 7)), asc_own(static_cast<size_t>(T) * (d >> 7));
            Buf<float> asum_ref(T), asum_own(T);
            Buf<bf16> o1_ref(static_cast<size_t>(n) * d), o1_own(static_cast<size_t>(n) * d);
            Buf<bf16> o2_ref(static_cast<size_t>(n) * d), o2_own(static_cast<size_t>(n) * d);
            launch_rdma_allreduce_bf16_rs_ag_wide_a8(ch, w_ref, partial, wl, rl, forget, r1, n1, signs, aq_ref, asc_ref, asum_ref, o1_ref,
                                                     two ? r2.p : nullptr, two ? n2.p : nullptr, two ? o2_ref.p : nullptr, T, D, S, eps, s, 0, nullptr, 0, nullptr, 0, false);
            launch_rdma_allreduce_bf16_rs_ag_wide_a8(ch, w_own, partial, wl, rl, forget, r1, n1, signs, aq_own, asc_own, asum_own, o1_own,
                                                     two ? r2.p : nullptr, two ? n2.p : nullptr, two ? o2_own.p : nullptr, T, D, S, eps, s, 0, nullptr, 0, nullptr, 0, true);
            CK(cudaStreamSynchronize(s));
            const std::string sub = tag + "rs_ag_wide_a8 s16=" + std::to_string(sum16) + " r2=" + std::to_string(two) + " ";
            check(rank, sub + "wide", compare_wide_owned(w_ref, w_own, T, S, D, rank));
            check(rank, sub + "aq", diff_buf(aq_ref, aq_own));
            check(rank, sub + "asc", diff_buf(asc_ref, asc_own));
            check(rank, sub + "asum", diff_buf(asum_ref, asum_own));
            check(rank, sub + "o1", diff_buf(o1_ref, o1_own));
            if (two) check(rank, sub + "o2", diff_buf(o2_ref, o2_own));
        }
    }
    af_set(AfKnob::AF_A8_SUM16, 0);

    // 3. launch_rdma_reducescatter_bf16_wide_owned (plain dual-read and RdmaA8Owned)
    {
        Buf<bf16> w_ref(h_wide_full), w_own(h_wide_own);
        Buf<bf16> o1_ref(static_cast<size_t>(n) * d), o1_own(static_cast<size_t>(n) * d);
        Buf<bf16> o2_ref(static_cast<size_t>(n) * d), o2_own(static_cast<size_t>(n) * d);
        launch_rdma_reducescatter_bf16_wide_owned(ch, w_ref, partial, wl, rl, forget, r1, n1, o1_ref, T, D, S, eps, s, r2, n2, o2_ref, 0, nullptr, 0, nullptr, false);
        launch_rdma_reducescatter_bf16_wide_owned(ch, w_own, partial, wl, rl, forget, r1, n1, o1_own, T, D, S, eps, s, r2, n2, o2_own, 0, nullptr, 0, nullptr, true);
        CK(cudaStreamSynchronize(s));
        check(rank, tag + "rs_wide_owned wide", compare_wide_owned(w_ref, w_own, T, S, D, rank));
        check(rank, tag + "rs_wide_owned o1", diff_buf(o1_ref, o1_own));
        check(rank, tag + "rs_wide_owned o2", diff_buf(o2_ref, o2_own));
    }
    {
        const SeqStripes st(T, 1, 2);
        Buf<bf16> w_ref(h_wide_full), w_own(h_wide_own);
        Buf<uint32_t> aq_ref(static_cast<size_t>(T) * (d >> 2), 0x22), aq_own(static_cast<size_t>(T) * (d >> 2), 0x22);
        Buf<float> asc_ref(static_cast<size_t>(T) * (d >> 7), 0x22), asc_own(static_cast<size_t>(T) * (d >> 7), 0x22);
        Buf<float> asum_ref(T, 0x22), asum_own(T, 0x22);
        const RdmaA8Owned a8_ref{signs, aq_ref, asc_ref, asum_ref, st.per_unit * st.stripe, st.n_units()};
        const RdmaA8Owned a8_own{signs, aq_own, asc_own, asum_own, st.per_unit * st.stripe, st.n_units()};
        launch_rdma_reducescatter_bf16_wide_owned(ch, w_ref, partial, wl, rl, forget, r1, n1, nullptr, T, D, S, eps, s, nullptr, nullptr, nullptr, 0, nullptr, 0, &a8_ref, false);
        launch_rdma_reducescatter_bf16_wide_owned(ch, w_own, partial, wl, rl, forget, r1, n1, nullptr, T, D, S, eps, s, nullptr, nullptr, nullptr, 0, nullptr, 0, &a8_own, true);
        CK(cudaStreamSynchronize(s));
        check(rank, tag + "rs_wide_owned_a8 wide", compare_wide_owned(w_ref, w_own, T, S, D, rank));
        check(rank, tag + "rs_wide_owned_a8 aq", diff_buf(aq_ref, aq_own));
        check(rank, tag + "rs_wide_owned_a8 asc", diff_buf(asc_ref, asc_own));
        check(rank, tag + "rs_wide_owned_a8 asum", diff_buf(asum_ref, asum_own));
    }

    // 4. launch_rdma_wide_local_ag_a8 (round_pair=true and pair_as_reduce=true)
    for (int mode = 0; mode < 2; ++mode) {
        const bool round_pair = (mode == 0);
        const bool pair_as_reduce = (mode == 1);
        Buf<bf16> w_ref(h_wide_full), w_own(h_wide_own);
        Buf<uint32_t> aq_ref(static_cast<size_t>(T) * (d >> 2)), aq_own(static_cast<size_t>(T) * (d >> 2));
        Buf<float> asc_ref(static_cast<size_t>(T) * (d >> 7)), asc_own(static_cast<size_t>(T) * (d >> 7));
        Buf<float> asum_ref(T), asum_own(T);
        Buf<bf16> o1_ref(static_cast<size_t>(n) * d), o1_own(static_cast<size_t>(n) * d);
        Buf<bf16> o2_ref(static_cast<size_t>(n) * d), o2_own(static_cast<size_t>(n) * d);
        launch_rdma_wide_local_ag_a8(ch, w_ref, own_p0, wl, rl, forget, r1, n1, signs, aq_ref, asc_ref, asum_ref, o1_ref,
                                     pair_as_reduce ? r2.p : nullptr, pair_as_reduce ? n2.p : nullptr, pair_as_reduce ? o2_ref.p : nullptr,
                                     T, D, S, eps, s, 0, nullptr, 0, nullptr, 0, nullptr, own_p1, round_pair, pair_as_reduce, false);
        launch_rdma_wide_local_ag_a8(ch, w_own, own_p0, wl, rl, forget, r1, n1, signs, aq_own, asc_own, asum_own, o1_own,
                                     pair_as_reduce ? r2.p : nullptr, pair_as_reduce ? n2.p : nullptr, pair_as_reduce ? o2_own.p : nullptr,
                                     T, D, S, eps, s, 0, nullptr, 0, nullptr, 0, nullptr, own_p1, round_pair, pair_as_reduce, true);
        CK(cudaStreamSynchronize(s));
        const std::string sub = tag + (round_pair ? "local_ag_round " : "local_ag_reduce ");
        check(rank, sub + "wide", compare_wide_owned(w_ref, w_own, T, S, D, rank));
        check(rank, sub + "aq", diff_buf(aq_ref, aq_own));
        check(rank, sub + "asc", diff_buf(asc_ref, asc_own));
        check(rank, sub + "asum", diff_buf(asum_ref, asum_own));
        check(rank, sub + "o1", diff_buf(o1_ref, o1_own));
        if (pair_as_reduce) check(rank, sub + "o2", diff_buf(o2_ref, o2_own));
    }

    // 5. launch_qp_local_ffn (multi-stripe)
    {
        const SeqStripes st(T, 1, 2);
        Buf<bf16> w_ref(h_wide_full), w_own(h_wide_own);
        Buf<bf16> halves(static_cast<size_t>(2) * n * d);
        CK(cudaMemcpyAsync(halves.p, own_p0.p, static_cast<size_t>(n) * d * sizeof(bf16), cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(halves.p + static_cast<size_t>(n) * d, own_p1.p, static_cast<size_t>(n) * d * sizeof(bf16), cudaMemcpyDeviceToDevice, s));
        DecoderBlockWeights blk{};
        blk.attn_res.write_logit = wl; blk.attn_res.retention_logit = rl; blk.ffn_res.read_logit = r1; blk.ffn_norm = n1;
        blk.moe.shared_w1.K = D; blk.moe.shared_w1.fitq_sign_in = signs;
        Buf<uint32_t> aq_ref(static_cast<size_t>(T) * (d >> 2), 0x33), aq_own(static_cast<size_t>(T) * (d >> 2), 0x33);
        Buf<float> asc_ref(static_cast<size_t>(T) * (d >> 7), 0x33), asc_own(static_cast<size_t>(T) * (d >> 7), 0x33);
        Buf<float> asum_ref(T, 0x33), asum_own(T, 0x33);
        std::vector<cudaEvent_t> ev(st.n_stripes());
        for (auto& e : ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        launch_qp_local_ffn(st, rank, blk, D, S, forget, eps, w_ref, halves, aq_ref, asc_ref, asum_ref, ev.data(), s, false);
        launch_qp_local_ffn(st, rank, blk, D, S, forget, eps, w_own, halves, aq_own, asc_own, asum_own, ev.data(), s, true);
        CK(cudaStreamSynchronize(s));
        for (auto e : ev) CK(cudaEventDestroy(e));
        check(rank, tag + "qp_local_ffn wide", compare_wide_owned(w_ref, w_own, T, S, D, rank));
        check(rank, tag + "qp_local_ffn aq", diff_buf(aq_ref, aq_own));
        check(rank, tag + "qp_local_ffn asc", diff_buf(asc_ref, asc_own));
        check(rank, tag + "qp_local_ffn asum", diff_buf(asum_ref, asum_own));
    }
}

void worker(int rank, int, RdmaMesh& mesh, cudaStream_t s) {
    for (int T : {256, 513, 1031}) {
        test_block0_init(rank, s, T, 512);
        test_rdma_owned_wide(rank, mesh.dev(), s, T, 512);
    }
    test_block0_init(rank, s, 261, 5632);
    test_rdma_owned_wide(rank, mesh.dev(), s, 261, 5632);
}

} // namespace

int main(int argc, char** argv) {
    bool vec = true;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--scalar") vec = false;
        else return 2;
    }
    set_rdma_wide_vec4_opt(vec);
    run_ranks(2, worker);
    return finish();
}
