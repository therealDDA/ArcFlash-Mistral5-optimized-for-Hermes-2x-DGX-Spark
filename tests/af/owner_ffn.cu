// The collectives and the quantiser of AF_OWNER_FFN on two emulated ranks against the distributed reduction they replace, byte for byte.
//   tools/gpuemu/run.sh -t tests/af/owner_ffn.cu -- [--scalar] [--sum16]
//   --round-pair: control. Adds the two partials with the rounding of AF_QP_SMQA instead, which keeps -0 + -0 = -0. Must fail.
#include "af_knobs.h"
#include "af_owner_ffn.h"
#include "seq_test_util.h"

using namespace nc;
using namespace seqtest;
namespace {
bool as_reduce = true;

bf16 from_bits(uint16_t u) { bf16 b; std::memcpy(static_cast<void*>(&b), &u, 2); return b; }

template <class V> size_t differences(const std::vector<V>& x, const std::vector<V>& y) {
    size_t bad = x.size() != y.size();
    for (size_t i = 0; i < std::min(x.size(), y.size()); ++i) bad += std::memcmp(&x[i], &y[i], sizeof(V)) != 0;
    return bad;
}
template <class V> size_t differences(const Buf<V>& a, const Buf<V>& b) { return differences(a.get(), b.get()) + a.guard() + b.guard(); }

void run(int rank, const RdmaDevChannel& ch, cudaStream_t s, int T, int D) {
    const std::string tag = "T=" + std::to_string(T) + " D=" + std::to_string(D) + " ";
    const SeqPart sp(T, 2);
    const SeqStripes st(T, 1, 1);
    const int n = sp.n_owned, S = 3, count = st.n_stripes() - 1, valid = sp.n_valid(rank);
    const float eps = 1e-5f, forget = 0.5f;
    const size_t d = size_t(D);
    auto wide = rnd16(size_t(T) * S * d, 813 + T);
    auto a = rnd16(size_t(T) * d, T + 44), b = rnd16(a.size(), T + 348);
    // Signed zeros, exact cancellation, a tie of the BF16 rounding, and a small partial next to a large one
    const uint16_t pairs[][2] = {{0x8000, 0x8000}, {0x0000, 0x8000}, {0x8000, 0x0000}, {0x3f80, 0xbf80}, {0x3f80, 0x3b80}, {0x3f81, 0x3b80}, {0x4700, 0x0001}};
    for (size_t i = 0; i < a.size(); i += 5) {
        const auto& p = pairs[i / 5 % 7];
        a[i] = from_bits(p[0]); b[i] = from_bits(p[1]);
        if (i / 5 % 7 < 4) for (int k = 0; k < S; ++k) wide[(i / d * S + size_t(k)) * d + i % d] = from_bits(0x8000);   // the sign of a zero update survives here
    }
    std::vector<bf16> h0(size_t(n) * d, from_bits(0x7f80)), h1(h0);   // padding must not be read
    for (int i = 0; i < valid; ++i) {
        const size_t g = size_t(sp.global_row(i, rank));
        std::copy_n(a.data() + g * d, d, h0.data() + size_t(i) * d);
        std::copy_n(b.data() + g * d, d, h1.data() + size_t(i) * d);
    }
    Buf<bf16> part(rank == 0 ? a : b), p0(h0), p1(h1);
    Buf<bf16> wl(rnd16(S, 31)), rl(rnd16(S, 339)), r1(rnd16(S, 183)), r2(rnd16(S, 314)), n1(rnd16(d, 19, 0.25f, 0.75f)), n2(rnd16(d, 17, 0.2f, 0.73f));
    LinearWeight W; W.K = D;
    Buf<uint32_t> sign(rnd32(d / 32, 147)); W.fitq_sign_in = sign;
    Buf<bf16> ref(wide), got(wide), o1(size_t(n) * d), o2(size_t(n) * d), u1(size_t(n) * d, 0x66), u2(size_t(n) * d, 0x66);
    Buf<uint32_t> q(size_t(T) * d / 4), lq(q.n, 0x67), early(size_t(count) * 128 * d);
    Buf<float> sc(size_t(T) * d / 128), lsc(sc.n, 0x67), su(static_cast<size_t>(T)), lsu(su.n, 0x67);
    std::vector<cudaEvent_t> ev(static_cast<size_t>(count));
    for (auto& e : ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    cudaStream_t consumer;
    CK(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
    auto snapshot = [&] {   // a consumer that waits for the stripe events only
        for (int i = 0; i < count; ++i) {
            CK(cudaStreamWaitEvent(consumer, ev[size_t(i)], 0));
            CK(cudaMemcpyAsync(early.p + size_t(i) * 128 * d, lq.p + size_t(i) * 128 * d, 512 * d, cudaMemcpyDeviceToDevice, consumer));
        }
        CK(cudaStreamSynchronize(consumer)); CK(cudaStreamSynchronize(s));
    };

    for (bool two : {true, false}) {   // both reads: another block with experts follows
        const std::string what = tag + (two ? "two reads" : "one read");
        ref.put(wide); got.put(wide);
        const bf16 *q2 = two ? r2.p : nullptr, *m2 = two ? n2.p : nullptr;
        launch_rdma_allreduce_bf16_rs_ag_wide_a8(ch, ref, part, wl, rl, forget, r1, n1, sign, q, sc, su, o1, q2, m2, two ? o2.p : nullptr, T, D, S, eps, s);
        launch_rdma_wide_local_ag_a8(ch, got, p0, wl, rl, forget, r1, n1, sign, lq, lsc, lsu, u1, q2, m2, two ? u2.p : nullptr, T, D, S, eps, s,
                                     0, nullptr, 2, ev.data(), count, nullptr, p1, /*round_pair=*/!as_reduce, as_reduce);
        snapshot();
        check(rank, what + ", local pair: wide stream", differences(ref, got));
        check(rank, what + ", local pair: A8 set of all rows", differences(q, lq) + differences(sc, lsc) + differences(su, lsu));
        check(rank, what + ", local pair: compact BF16 rows", differences(o1, u1) + (two ? differences(o2, u2) : 0));
        check(rank, what + ", local pair: stripe events", differences(q.get(early.n), early.get()) + early.guard());
    }

    // The rows a unit reads: codes, scales and sums of the owned rows from the first row of the unit on
    const auto rq = q.get(); const auto rsc = sc.get(), rsu = su.get();
    std::vector<uint32_t> want_q(q.n, 0x67676767u); std::vector<float> want_sc(sc.n), want_su(su.n);
    std::memset(want_sc.data(), 0x67, sc.n * 4); std::memset(want_su.data(), 0x67, su.n * 4);
    for (int u = 0, oi = 0; u < st.n_units(); ++u) {
        const int own = SeqPart(st.unit_rows(u), 2).n_valid(rank);
        for (int i = 0; i < own; ++i, ++oi) {
            const size_t g = size_t(sp.global_row(oi, rank)), to = size_t(st.unit_base(u) + i);
            std::copy_n(rq.data() + g * d / 4, d / 4, want_q.data() + to * d / 4);
            std::copy_n(rsc.data() + g * d / 128, d / 128, want_sc.data() + to * d / 128);
            want_su[to] = rsu[g];
        }
        if (u + 1 == st.n_units()) check(rank, tag + "the units cover the owned rows", size_t(oi != valid));
    }
    auto packed = [&](const std::string& what) {
        check(rank, tag + what + ": A8 rows of each unit, nothing else written", differences(want_q, lq.get()) + differences(want_sc, lsc.get()) + differences(want_su, lsu.get()) + lq.guard() + lsc.guard() + lsu.guard());
    };
    // The producer uses a nonblocking stream. A default-stream memset could
    // otherwise overwrite the rows between quantization and comparison.
    auto blank = [&] {
        CK(cudaMemsetAsync(lq.p, 0x67, lq.n * sizeof(*lq.p), s));
        CK(cudaMemsetAsync(lsc.p, 0x67, lsc.n * sizeof(*lsc.p), s));
        CK(cudaMemsetAsync(lsu.p, 0x67, lsu.n * sizeof(*lsu.p), s));
    };
    blank(); got.put(wide);
    const RdmaA8Owned rows{sign, lq, lsc, lsu, st.per_unit * st.stripe, st.n_units()};
    launch_rdma_reducescatter_bf16_wide_owned(ch, got, part, wl, rl, forget, r1, n1, nullptr, T, D, S, eps, s, nullptr, nullptr, nullptr, 2, ev.data(), count, &rows);
    snapshot();
    check(rank, tag + "reduce-scatter: wide stream", differences(ref, got));
    packed("reduce-scatter");
    size_t bad = 0;
    const auto e = early.get();
    for (int i = 0; i < count; ++i) bad += std::memcmp(e.data() + size_t(i) * 128 * d, want_q.data() + size_t(i) * 128 * d, 256 * d) != 0;
    check(rank, tag + "reduce-scatter: stripe events", bad);

    blank();   // AF_QP_SMQA blocks quantise the BF16 rows
    for (int u = 0; u < st.n_units(); ++u) {
        const size_t f = size_t(st.unit_base(u));
        launch_fitq_a8_rows(o1.p + f / 2 * d, W, lq.p + f * d / 4, lsc.p + f * d / 128, lsu.p + f, SeqPart(st.unit_rows(u), 2).n_valid(rank), s);
    }
    CK(cudaStreamSynchronize(s));
    packed("quantiser");
    check(rank, tag + "guard zones", part.guard() + p0.guard() + p1.guard() + sign.guard() + wl.guard() + rl.guard() + r1.guard() + r2.guard() + n1.guard() + n2.guard());
    for (auto x : ev) CK(cudaEventDestroy(x));
    CK(cudaStreamDestroy(consumer));
}

void worker(int rank, int, RdmaMesh& mesh, cudaStream_t s) {
    run(rank, mesh.dev(), s, 9, 5632);
    run(rank, mesh.dev(), s, 1031, 512);   // two units, the second one takes seven rows of a third with it
    run(rank, mesh.dev(), s, 1537, 512);   // six macros and one row, which only rank 0 owns
}
} // namespace

int main(int argc, char** argv) {
    bool vec = true;
    for (int i = 1; i < argc; ++i) {
        const std::string o = argv[i];
        if (o == "--scalar") vec = false;
        else if (o == "--sum16") { if (!af_set(AfKnob::AF_A8_SUM16, 1)) return 2; }
        else if (o == "--round-pair") as_reduce = false;
        else return 2;
    }
    set_rdma_wide_vec4_opt(vec);
    run_ranks(2, worker);
    return finish();
}
