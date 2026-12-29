// Owned-row collectives of src/kernels/rdma_collectives.cu on two (and four) emulated ranks against the full-row path.
//
//   tools/gpuemu/run.sh -t tests/af/seq_collectives.cu -- [--world 2,4] [--seed N] [--fuzz N] [--wide] [--only T,T,...]
//   --only: the owned-row collectives for these chunk lengths, nothing else
//   --a8-ab [--wide] [--only 1,257,513]: vec4 A8 with AF_A8_SUM16 off and on, all three output modes.
//   Compares all bytes on both ranks, including sums and compact tail rows. --wide selects D=5632 instead of 512.
//
// Reference: every rank reduces all rows (launch_rdma_allreduce_bf16_rs_ag), then runs the single-GPU wide write, RMSNorm
// and A8 quantiser on all rows, which is what the two-rank trunk does today. Checked for every chunk length:
//   owned rows of the wide stream, both normalised reads and the compact owned copies        bit exact
//   A8 codes and scales on all rows of both ranks                                            bit exact, given the same BF16 read
//   A8 row sums (float sum over 44 blocks, the two launchers add in a different order)       1e-5 relative
//   every output that both ranks hold for all rows                                           identical on the ranks
//   rows of other ranks in the wide stream, rows >= T and guard zones around every buffer    untouched
#include "af_knobs.h"
#include "seq_test_util.h"
#include <pthread.h>

using namespace nc;
using namespace seqtest;

static int  g_fuzz = 24;
static int  g_seed = 1;
static bool g_wide = false;
static bool g_a8_ab = false;
static pthread_barrier_t g_a8_barrier;
static std::vector<int> g_only;
static Err  g_vec4;
static size_t g_rows = 0, g_a8rows = 0;

struct Geo { int T, D; };

// The emulator runs the ranks as threads in one process. Change the BOOT value only between
// complete, synchronized launches. One rank writes it and both observe it before enqueueing.
static void a8_mode(int rank, int on) {
    pthread_barrier_wait(&g_a8_barrier);
    if (rank == 0 && !af_set(AfKnob::AF_A8_SUM16, on)) std::exit(2);
    pthread_barrier_wait(&g_a8_barrier);
    if (af(AF_A8_SUM16) != on) std::exit(2);
}

struct A8Output {
    Buf<bf16> wide, own1, own2;
    Buf<uint32_t> codes;
    Buf<float> scales, sums;
    A8Output(const std::vector<bf16>& input, int T, int D, int owned, int poison)
        : wide(input), own1(size_t(owned)*D, poison), own2(size_t(owned)*D, poison),
          codes(size_t(T)*(D/4), poison), scales(size_t(T)*(D/128), poison), sums(T, poison) {}
    size_t guards() const { return wide.guard() + own1.guard() + own2.guard() + codes.guard() + scales.guard() + sums.guard(); }
};

template <typename T>
static size_t different(const Buf<T>& a, const Buf<T>& b) {
    const auto x = a.get(), y = b.get();
    return x.size() != y.size() || std::memcmp(x.data(), y.data(), x.size() * sizeof(T)) != 0;
}

static void one_case(int rank, int world, RdmaMesh& mesh, cudaStream_t s, int T, int D, int variant) {
    const RdmaDevChannel& ch = mesh.dev();
    const int S = 3, NB = D >> 7;
    const float eps = 1e-5f, mf = 0.5f;
    const SeqPart sp(T, world);
    const std::string tag = "W=" + std::to_string(world) + " T=" + std::to_string(T) + " D=" + std::to_string(D) + (variant ? " vec4" : "");
    // The reference is always the scalar kernel. The vec4 kernels and the full-row A8 kernel add the squares of the RMSNorm in
    // another order, which can move a normalised value by one BF16 step. Those are counted and bounded, everything else is exact.
    if (!g_a8_ab) set_rdma_wide_vec4_opt(false);

    const uint32_t base = 7919u * T + 31u * D + g_seed;
    auto h_wide = rnd16(size_t(T) * S * D, base + 1);
    Buf<bf16> part(rnd16(size_t(T) * D, base + 100 + rank));
    Buf<bf16> wl({__float2bfloat16(0.1f), __float2bfloat16(-0.3f), __float2bfloat16(0.4f)}), rl({__float2bfloat16(0.2f), __float2bfloat16(1.4f), __float2bfloat16(-0.6f)});
    Buf<bf16> r1({__float2bfloat16(0.3f), __float2bfloat16(0.6f), __float2bfloat16(-0.9f)}), r2({__float2bfloat16(0.15f), __float2bfloat16(-0.2f), __float2bfloat16(0.45f)});
    Buf<bf16> n1(rnd16(D, base + 2, 0.2f, 0.7f)), n2(rnd16(D, base + 3, 0.2f, 0.7f));
    Buf<uint32_t> sign(rnd32(D >> 5, base + 4));

    if (g_a8_ab) {
        for (int mode = 0; mode < 3; ++mode) {
            const bool own = mode != 0, two = mode == 2;
            const auto label = tag + " A8 read2=" + std::to_string(two) + " owned1=" + std::to_string(own);
            A8Output ref(h_wide, T, D, sp.n_owned, 0x35), opt(h_wide, T, D, sp.n_owned, 0x59);
            for (int on : {0, 1}) {
                auto& y = on ? opt : ref;
                a8_mode(rank, on);
                launch_rdma_allreduce_bf16_rs_ag_wide_a8(ch, y.wide, part, wl, rl, mf, r1, n1, sign,
                    y.codes, y.scales, y.sums, own ? y.own1.p : nullptr, two ? r2.p : nullptr,
                    two ? n2.p : nullptr, two ? y.own2.p : nullptr, T, D, S, eps, s);
                CK(cudaStreamSynchronize(s));
                const auto arm = label + (on ? " on" : " off");
                same_on_ranks(arm + " codes", hash_of(y.codes.get()));
                same_on_ranks(arm + " scales", hash_of(y.scales.get()));
                same_on_ranks(arm + " sums", hash_of(y.sums.get()));
            }
            check(rank, label + " wide and owned BF16 bytes",
                  different(ref.wide, opt.wide) + (own && different(ref.own1, opt.own1)) + (two && different(ref.own2, opt.own2)));
            check(rank, label + " codes, scales and sum bytes",
                  different(ref.codes, opt.codes) + different(ref.scales, opt.scales) + different(ref.sums, opt.sums));
            check(rank, label + " guard zones", ref.guards() + opt.guards());
        }
        return;
    }

    // Reference on all rows.
    Buf<bf16> upd(size_t(T) * D), w_ref(h_wide), o1_ref(size_t(T) * D), o2_ref(size_t(T) * D);
    launch_rdma_allreduce_bf16_rs_ag(ch, part, upd, size_t(T) * D, s, 128ULL * D);
    launch_wide_write_dual_read_rmsnorm(w_ref, upd, nullptr, wl, rl, mf, r1, n1, o1_ref, r2, n2, o2_ref, T, D, S, eps, s);
    Buf<bf16> w_a8(h_wide), o1_a8(size_t(T) * D), o2_a8(size_t(T) * D);
    Buf<uint32_t> aq_ref(size_t(T) * (D >> 2)); Buf<float> sc_ref(size_t(T) * NB), sm_ref(T);
    launch_fitq_wide_write_dual_read_rmsnorm_a8(w_a8, nullptr, nullptr, nullptr, upd, nullptr, wl, rl, mf, r1, n1, sign, aq_ref, sc_ref, sm_ref, o1_a8,
                                                r2, n2, o2_a8, T, D, S, eps, s);
    CK(cudaStreamSynchronize(s));
    const auto R_w = w_ref.get(); auto R_1 = o1_ref.get(), R_2 = o2_ref.get(); const auto A_1 = o1_a8.get();
    const auto R_aq = aq_ref.get(); const auto R_sc = sc_ref.get(), R_sm = sm_ref.get();
    set_rdma_wide_vec4_opt(variant != 0);
    { const auto x = w_a8.get(); size_t bad = 0; for (size_t i = 0; i < x.size(); ++i) bad += bits(x[i]) != bits(R_w[i]); check(rank, tag + " references agree on the wide stream", bad, true); }

    auto cmp_wide = [&](const Buf<bf16>& w, const char* what) {
        const auto g = w.get(); size_t bad = 0, foreign = 0;
        std::vector<char> mine(T, 0);
        for (int oi = 0; oi < sp.n_owned; ++oi) { const int t = sp.global_row(oi, rank); if (t < T) mine[t] = 1; }
        for (int t = 0; t < T; ++t) for (size_t i = size_t(t) * S * D; i < size_t(t + 1) * S * D; ++i) {
            if (mine[t]) bad += bits(g[i]) != bits(R_w[i]); else foreign += bits(g[i]) != bits(h_wide[i]);
        }
        check(rank, tag + " " + what + ": owned wide rows", bad, true);
        check(rank, tag + " " + what + ": wide rows of the peer untouched", foreign + w.guard(), true);
    };
    auto cmp_owned = [&](const Buf<bf16>& o, const std::vector<bf16>& ref, const char* what) {
        const auto g = o.get(); size_t bad = 0;
        for (int oi = 0; oi < sp.n_owned; ++oi) {
            const int t = sp.global_row(oi, rank);
            for (int d = 0; d < D; ++d) bad += bits(g[size_t(oi) * D + d]) != (t < T ? bits(ref[size_t(t) * D + d]) : 0);
        }
        check(rank, tag + " " + what, bad + o.guard(), true);
    };
    auto cmp_full = [&](const Buf<bf16>& o, const std::vector<bf16>& ref, const char* what) {
        const auto g = o.get(); size_t bad = 0; for (size_t i = 0; i < ref.size(); ++i) bad += bits(g[i]) != bits(ref[i]);
        check(rank, tag + " " + what, bad + o.guard(), true);
    };
    auto cmp_a8 = [&](const Buf<uint32_t>& q, const Buf<float>& sc, const Buf<float>& sm, const char* what) {
        const auto gq = q.get(); const auto gs = sc.get(), gm = sm.get(); size_t bad = 0;
        for (int t = 0; t < T; ++t) {
            if (std::memcmp(&A_1[size_t(t) * D], &R_1[size_t(t) * D], size_t(D) * 2) != 0) continue;   // counted in g_a8rows
            for (size_t i = size_t(t) * (D >> 2); i < size_t(t + 1) * (D >> 2); ++i) bad += gq[i] != R_aq[i];
            for (size_t i = size_t(t) * NB; i < size_t(t + 1) * NB; ++i) bad += gs[i] != R_sc[i];
            bad += !(std::fabs(gm[t] - R_sm[t]) <= 1e-5f * (std::fabs(R_sm[t]) + 1.0f));
        }
        same_on_ranks(tag + " " + what, hash_of(gq) ^ hash_of(gs) * 3 ^ hash_of(gm) * 7);
        check(rank, tag + " " + what, bad + q.guard() + sc.guard() + sm.guard(), true);
    };

    // Events of the train: each waiter copies the rows its event promises, on another stream, while the collective runs.
    const int train_pairs = 1 + (T % 3), step = train_pairs * 2 * sp.macro, n_ev = (T + step - 1) / step;
    std::vector<cudaEvent_t> ev(n_ev); for (auto& e : ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    cudaStream_t s2; CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));

    {   // BF16 variant
        Buf<bf16> w(h_wide), o1(size_t(T) * D), o2(size_t(sp.n_owned) * D), o1o(size_t(sp.n_owned) * D), seen(size_t(T) * D);
        launch_rdma_allreduce_bf16_rs_ag_wide(ch, w, part, wl, rl, mf, r1, n1, o1, r2, n2, o2, T, D, S, eps, s, 0, nullptr, o1o, train_pairs, ev.data(), n_ev);
        for (int i = 0; i < n_ev; ++i) {
            const int a = i * step, b = std::min(T, a + step);
            CK(cudaStreamWaitEvent(s2, ev[i], 0));
            CK(cudaMemcpyAsync(seen.p + size_t(a) * D, o1.p + size_t(a) * D, size_t(b - a) * D * 2, cudaMemcpyDeviceToDevice, s2));
        }
        CK(cudaStreamSynchronize(s)); CK(cudaStreamSynchronize(s2));
        if (variant) {   // take the vec4 reads as the reference for everything below, after bounding their distance to the scalar kernel
            const auto x = o1.get(), y = o2.get(); Err e; size_t far = 0;
            auto near = [&](bf16& ref, bf16 got) { add_err(e, ref, got); far += std::abs(int(bits(ref)) - int(bits(got))) > 1; ref = got; };
            for (size_t i = 0; i < x.size(); ++i) near(R_1[i], x[i]);
            for (int oi = 0; oi < sp.n_owned; ++oi) { const int t = sp.global_row(oi, rank); if (t < T) for (int d = 0; d < D; ++d) near(R_2[size_t(t) * D + d], y[size_t(oi) * D + d]); }
            { std::lock_guard<std::mutex> l(g_print); g_vec4.n += e.n; g_vec4.diff += e.diff; }
            check(rank, tag + " vec4 reads within one BF16 step of the scalar kernel", far + (e.diff > 4 + e.n / 1000 ? e.diff : 0), true);
        }
        { std::lock_guard<std::mutex> l(g_print); for (int t = 0; t < T; ++t) { g_rows++; g_a8rows += std::memcmp(&A_1[size_t(t) * D], &R_1[size_t(t) * D], size_t(D) * 2) != 0; } }
        same_on_ranks(tag + " rs_ag_wide: read 1", hash_of(o1.get()));
        cmp_wide(w, "rs_ag_wide"); cmp_full(o1, R_1, "rs_ag_wide: read 1, all rows"); cmp_owned(o1o, R_1, "rs_ag_wide: read 1, owned copy"); cmp_owned(o2, R_2, "rs_ag_wide: read 2, owned");
        cmp_full(seen, R_1, "rs_ag_wide: rows visible at the train events");
    }
    {   // A8 variant
        Buf<bf16> w(h_wide), o1o(size_t(sp.n_owned) * D), o2(size_t(sp.n_owned) * D);
        Buf<uint32_t> q(size_t(T) * (D >> 2)), q2(size_t(T) * (D >> 2)); Buf<float> sc(size_t(T) * NB), sm(T), sc2(size_t(T) * NB), sm2(T);
        launch_rdma_allreduce_bf16_rs_ag_wide_a8(ch, w, part, wl, rl, mf, r1, n1, sign, q, sc, sm, o1o, r2, n2, o2, T, D, S, eps, s, 0, nullptr, train_pairs, ev.data(), n_ev);
        for (int i = 0; i < n_ev; ++i) {
            const int a = i * step, b = std::min(T, a + step);
            CK(cudaStreamWaitEvent(s2, ev[i], 0));
            CK(cudaMemcpyAsync(q2.p + size_t(a) * (D >> 2), q.p + size_t(a) * (D >> 2), size_t(b - a) * D, cudaMemcpyDeviceToDevice, s2));
            CK(cudaMemcpyAsync(sc2.p + size_t(a) * NB, sc.p + size_t(a) * NB, size_t(b - a) * NB * 4, cudaMemcpyDeviceToDevice, s2));
            CK(cudaMemcpyAsync(sm2.p + a, sm.p + a, size_t(b - a) * 4, cudaMemcpyDeviceToDevice, s2));
        }
        CK(cudaStreamSynchronize(s)); CK(cudaStreamSynchronize(s2));
        cmp_wide(w, "rs_ag_wide_a8"); cmp_a8(q, sc, sm, "rs_ag_wide_a8: A8 set, all rows"); cmp_owned(o1o, R_1, "rs_ag_wide_a8: read 1, owned copy"); cmp_owned(o2, R_2, "rs_ag_wide_a8: read 2, owned");
        cmp_a8(q2, sc2, sm2, "rs_ag_wide_a8: rows visible at the train events");
    }
    {   // reduce-scatter only
        Buf<bf16> w(h_wide), o1o(size_t(sp.n_owned) * D), o2(size_t(sp.n_owned) * D);
        launch_rdma_reducescatter_bf16_wide_owned(ch, w, part, wl, rl, mf, r1, n1, o1o, T, D, S, eps, s, r2, n2, o2); CK(cudaStreamSynchronize(s));
        cmp_wide(w, "rs_wide_owned"); cmp_owned(o1o, R_1, "rs_wide_owned: read 1"); cmp_owned(o2, R_2, "rs_wide_owned: read 2");
        Buf<bf16> w0(h_wide); launch_rdma_reducescatter_bf16_wide_owned(ch, w0, part, wl, rl, mf, nullptr, nullptr, nullptr, T, D, S, eps, s); CK(cudaStreamSynchronize(s)); cmp_wide(w0, "rs_wide_owned without reads");
    }
    {   // reduce-scatter of plain rows, then the local wide writes on them, with and without the all-gather
        Buf<bf16> own(size_t(sp.n_owned) * D);
        launch_rdma_reducescatter_bf16_rows(ch, part, own, T, D, s); CK(cudaStreamSynchronize(s));
        { const auto u = upd.get(); cmp_owned(own, u, "rs_rows"); }
        {
            Buf<bf16> w(h_wide), a(size_t(sp.n_owned) * D), b(size_t(sp.n_owned) * D);
            launch_wide_write_dual_read_owned(w, own, wl, rl, mf, r1, n1, a, r2, n2, b, T, D, S, eps, rank, sp.n_full, sp.q_tail, s, world); CK(cudaStreamSynchronize(s));
            cmp_wide(w, "wide_write_dual_read_owned"); cmp_owned(a, R_1, "wide_write_dual_read_owned: read 1"); cmp_owned(b, R_2, "wide_write_dual_read_owned: read 2");
        }
        {
            Buf<bf16> w(h_wide), a(size_t(sp.n_owned) * D);
            launch_wide_write_read1_owned(w, own, wl, rl, mf, r1, n1, a, T, D, S, eps, rank, sp.n_full, sp.q_tail, s, world); CK(cudaStreamSynchronize(s));
            cmp_wide(w, "wide_write_read1_owned"); cmp_owned(a, R_1, "wide_write_read1_owned: read 1");
            Buf<bf16> w1(h_wide); launch_wide_write_only_owned(w1, own, wl, rl, mf, T, D, S, rank, sp.n_full, sp.q_tail, s, nullptr, world); CK(cudaStreamSynchronize(s)); cmp_wide(w1, "wide_write_only_owned");
        }
        {
            Buf<bf16> w(h_wide), a(size_t(T) * D), b(size_t(sp.n_owned) * D);
            launch_rdma_wide_local_ag_bf16(ch, w, own, wl, rl, mf, r1, n1, a, r2, n2, b, T, D, S, eps, s); CK(cudaStreamSynchronize(s));
            cmp_wide(w, "wide_local_ag_bf16"); cmp_full(a, R_1, "wide_local_ag_bf16: read 1, all rows"); cmp_owned(b, R_2, "wide_local_ag_bf16: read 2");
        }
        {
            Buf<bf16> w(h_wide), a(size_t(sp.n_owned) * D), b(size_t(sp.n_owned) * D); Buf<uint32_t> q(size_t(T) * (D >> 2)); Buf<float> sc(size_t(T) * NB), sm(T);
            launch_rdma_wide_local_ag_a8(ch, w, own, wl, rl, mf, r1, n1, sign, q, sc, sm, a, r2, n2, b, T, D, S, eps, s); CK(cudaStreamSynchronize(s));
            cmp_wide(w, "wide_local_ag_a8"); cmp_a8(q, sc, sm, "wide_local_ag_a8: A8 set, all rows"); cmp_owned(a, R_1, "wide_local_ag_a8: read 1"); cmp_owned(b, R_2, "wide_local_ag_a8: read 2");
        }
    }
    for (auto& e : ev) cudaEventDestroy(e);
    cudaStreamDestroy(s2);
}

// All-gathers of owner-computed rows. Cheap enough for full size chunks.
static void gather_case(int rank, int world, RdmaMesh& mesh, cudaStream_t s, int T, int L) {
    const RdmaDevChannel& ch = mesh.dev();
    const SeqPart sp(T, world);
    const std::string tag = "W=" + std::to_string(world) + " T=" + std::to_string(T);
    const uint32_t base = 104729u * T + g_seed;
    {   // decay/beta: owner has all world * n columns, every rank receives its own columns for all rows
        const int n = 160 / world;
        std::mt19937 g(base); std::vector<uint16_t> full(size_t(T) * 160); for (auto& v : full) v = uint16_t(g() & 0x7f7f);
        std::vector<bf16> own(size_t(sp.n_owned) * 160);
        for (int oi = 0; oi < sp.n_owned; ++oi) { const int t = sp.global_row(oi, rank); if (t < T) std::memcpy(&own[size_t(oi) * 160], &full[size_t(t) * 160], 320); }
        Buf<bf16> in(own), out(size_t(T) * n); launch_rdma_allgather_decay_beta(ch, in, out, T, n, s); CK(cudaStreamSynchronize(s));
        const auto o = out.get(); size_t bad = out.guard(); for (int t = 0; t < T; ++t) for (int c = 0; c < n; ++c) bad += bits(o[size_t(t) * n + c]) != full[size_t(t) * 160 + rank * n + c];
        check(rank, tag + " allgather_decay_beta", bad, true);
    }
    {   // shortcut: latents, expert ids and weights
        const int K = 10; std::mt19937 g(base + 1);
        std::vector<uint16_t> lat(size_t(T) * L); std::vector<int32_t> id(size_t(T) * K); std::vector<float> wt(size_t(T) * K);
        for (auto& v : lat) v = uint16_t(g() & 0x7f7f); for (auto& v : id) v = int32_t(g() % 512); for (auto& v : wt) v = float(g() % 9973) * 1e-4f;
        std::vector<bf16> l_o(size_t(sp.n_owned) * L); std::vector<int32_t> i_o(size_t(sp.n_owned) * K, -7); std::vector<float> w_o(size_t(sp.n_owned) * K, -7.0f);
        for (int oi = 0; oi < sp.n_owned; ++oi) { const int t = sp.global_row(oi, rank); if (t >= T) continue; std::memcpy(&l_o[size_t(oi) * L], &lat[size_t(t) * L], L * 2); std::memcpy(&i_o[size_t(oi) * K], &id[size_t(t) * K], K * 4); std::memcpy(&w_o[size_t(oi) * K], &wt[size_t(t) * K], K * 4); }
        Buf<bf16> li(l_o), lo(size_t(T) * L); Buf<int32_t> ii(i_o), io(size_t(T) * K); Buf<float> wi(w_o), wo(size_t(T) * K);
        launch_rdma_shortcut_allgather(ch, li, ii, wi, lo, io, wo, T, L, K, s); CK(cudaStreamSynchronize(s));
        const auto a = lo.get(); const auto b = io.get(); const auto c = wo.get(); size_t bad = lo.guard() + io.guard() + wo.guard();
        for (size_t i = 0; i < a.size(); ++i) bad += bits(a[i]) != lat[i]; for (size_t i = 0; i < b.size(); ++i) bad += (b[i] != id[i]) + (c[i] != wt[i]);
        check(rank, tag + " shortcut_allgather", bad, true);
    }
}

static void kv_case(int rank, int world, RdmaMesh& mesh, cudaStream_t s, int T, int start) {
    const RdmaDevChannel& ch = mesh.dev(); const SeqPart sp(T, world);
    const int q = 256, stride = q + 512, pages = (start + T + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
    std::vector<uint32_t> pt(pages); for (int i = 0; i < pages; ++i) pt[i] = i; std::shuffle(pt.begin(), pt.end(), std::mt19937(T));
    const auto qkv = rnd16(size_t(T) * stride, 5 * T + 1), ik = rnd16(size_t(T) * 128, 5 * T + 2);
    std::vector<bf16> qo(size_t(sp.n_owned) * stride), io(size_t(sp.n_owned) * 128);
    for (int oi = 0; oi < sp.n_owned; ++oi) { const int t = sp.global_row(oi, rank); if (t < T) { std::copy_n(&qkv[size_t(t) * stride], stride, &qo[size_t(oi) * stride]); std::copy_n(&ik[size_t(t) * 128], 128, &io[size_t(oi) * 128]); } }
    Buf<uint32_t> dpt(pt); Buf<bf16> a(qkv), b(ik), c(qo), d(io);
    Buf<uint8_t> kr(size_t(pages) * KV_PAGE_BYTES), kt(size_t(pages) * KV_PAGE_BYTES), xr(size_t(pages) * INDEXER_PAGE_BYTES), xt(size_t(pages) * INDEXER_PAGE_BYTES);
    launch_sparse_mqa_write_fp8_kv_strided(a, stride, q, kr, T, start, s, dpt); launch_dsa_indexer_cache_k_only(b, xr, T, start, s, dpt);
    launch_rdma_smqa_kv_idx_allgather(ch, c, stride, q, d, kt, xt, dpt, T, start, s); CK(cudaStreamSynchronize(s));
    const auto g1 = kr.get(), g2 = kt.get(), g3 = xr.get(), g4 = xt.get(); size_t bad = kt.guard() + xt.guard();
    for (size_t i = 0; i < g1.size(); ++i) bad += g1[i] != g2[i]; for (size_t i = 0; i < g3.size(); ++i) bad += g3[i] != g4[i];
    check(rank, "W=" + std::to_string(world) + " T=" + std::to_string(T) + " smqa_kv_idx_allgather", bad, true);
}

static void rank_main(int rank, int world, RdmaMesh& mesh, cudaStream_t s) {
    if (g_a8_ab) {
        for (int t : g_only) one_case(rank, world, mesh, s, t, g_wide ? 5632 : 512, 1);
        return;
    }
    if (!g_only.empty()) { for (int T : g_only) one_case(rank, world, mesh, s, T, 512, T & 1); set_rdma_wide_vec4_opt(false); return; }
    const int M = 128 * world;
    std::vector<Geo> cs;
    // Every tail shape around the macro and pair boundaries, on a narrow model so that the emulator stays quick.
    for (int T : {1, 2, 3, world, world + 1, 9, 20, 127, 128, 129, M - 1, M, M + 1, M + 5, 2 * M - 1, 2 * M, 2 * M + 1, 2 * M + 11, 3 * M, 3 * M + 7, 4 * M, 4 * M + world, 5 * M - 1, 6 * M + 19}) cs.push_back({T, 512});
    std::mt19937 g(1234 + g_seed);
    for (int i = 0; i < g_fuzz; ++i) cs.push_back({1 + int(g() % (8 * M)), i % 4 == 3 ? 1024 : 512});
    if (g_wide) for (int T : {M - 3, 2 * M + 9, 5 * M + 77}) cs.push_back({T, 5632});
    for (const auto& c : cs) one_case(rank, world, mesh, s, c.T, c.D, int(c.T + c.D / 512) & 1);
    if (g_wide) one_case(rank, world, mesh, s, 2 * M + 9, 5632, 1);
    if (rank == 0) { std::printf("  %zu chunk lengths through the owned-row collectives, %d failures so far\n", cs.size(), (int)g_fail); std::fflush(stdout); }
    for (int T : {1, 3, 127, 257, 511, 513, 1025, 4099, 16384, 24576, 32767, 32768}) gather_case(rank, world, mesh, s, T, T > 8192 ? 1536 : 256);
    for (int i = 0; i < g_fuzz; ++i) gather_case(rank, world, mesh, s, 1 + int(g() % 9000), 256);
    if (rank == 0) { std::printf("  owner all-gathers up to 32768 rows, %d failures so far\n", (int)g_fail); std::fflush(stdout); }
    for (int T : {1, 255, 257, 600, 2307}) kv_case(rank, world, mesh, s, T, T % 300);
    set_rdma_wide_vec4_opt(false);
}

int main(int argc, char** argv) {
    std::vector<int> worlds = {2};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--world" && i + 1 < argc) { worlds.clear(); std::string v = argv[++i]; for (size_t p = 0; p < v.size(); p += 2) worlds.push_back(v[p] - '0'); }
        else if (a == "--seed" && i + 1 < argc) g_seed = std::atoi(argv[++i]);
        else if (a == "--fuzz" && i + 1 < argc) g_fuzz = std::atoi(argv[++i]);
        else if (a == "--wide") g_wide = true;
        else if (a == "--a8-ab") g_a8_ab = true;
        else if (a == "--only" && i + 1 < argc) { for (char* t = std::strtok(argv[++i], ","); t; t = std::strtok(nullptr, ",")) g_only.push_back(std::atoi(t)); }
        else { std::printf("unknown option %s\n", a.c_str()); return 2; }
    }
    if (g_a8_ab) {
        if (worlds != std::vector<int>{2}) return 2;
        if (g_only.empty()) g_only = {1, 257, 512, 513};
        if (std::any_of(g_only.begin(), g_only.end(), [](int t) { return t < 1; })) return 2;
        if (pthread_barrier_init(&g_a8_barrier, nullptr, 2)) return 2;
        set_rdma_wide_vec4_opt(true);
        std::printf("2 ranks, vec4 A8 off vs on, D=%d, seed=%d\n", g_wide ? 5632 : 512, g_seed);
        run_ranks(2, rank_main);
        pthread_barrier_destroy(&g_a8_barrier);
        return finish();
    }
    for (int w : worlds) { std::printf("%d ranks\n", w); std::fflush(stdout); run_ranks(w, rank_main); }
    std::printf("  vec4 kernels: %zu of %zu normalised BF16 values are one step away from the scalar kernel\n", g_vec4.diff, g_vec4.n);
    std::printf("  full-row A8 kernel: %zu of %zu rows have a normalised value that differs from the owned-row kernel (skipped in the A8 comparison)\n", g_a8rows, g_rows);
    return finish();
}
