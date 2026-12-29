// TP2 query-parallel WO -> shared FFN. Compare the actual local stripe loop to the
// previous all-gather and per-unit re-quantization. The next exchange uses the same channel.
// EMU_RACE=2 EMU_ORDER=1 tools/gpuemu/run.sh -t tests/af/qp_local_ffn.cu -- [--scalar] [--wide]
#include "af_seq_trunk.h"
#include "seq_test_util.h"

using namespace nc;
using namespace seqtest;
namespace {
bool wide_case = false;

bf16 from_bits(uint16_t bits) {
    bf16 value;
    std::memcpy(static_cast<void*>(&value), &bits, sizeof(value));
    return value;
}

unsigned long long sequence(const RdmaDevChannel& ch) {
    unsigned long long v;
    CK(cudaMemcpy(&v, ch.seq, sizeof(v), cudaMemcpyDeviceToHost));
    return v;
}

template<class V> size_t different(const Buf<V>& a, const Buf<V>& b) {
    const auto x = a.get(), y = b.get();
    if (x.size() != y.size()) return 1;
    size_t bad = 0;
    for (size_t i = 0; i < x.size(); ++i) bad += std::memcmp(&x[i], &y[i], sizeof(V)) != 0;
    return bad + a.guard() + b.guard();
}

struct A8 {
    Buf<uint32_t> q;
    Buf<float> sc, sum;
    A8(size_t n, int D) : q(n * D / 4, 0x67), sc(n * D / 128, 0x67), sum(n, 0x67) {}
    size_t compare(const A8& ref) const { return different(q, ref.q) + different(sc, ref.sc) + different(sum, ref.sum); }
    void copy(const A8& from, size_t off, size_t n, size_t D, cudaStream_t stream) {
        if (n == 0) return;
        CK(cudaMemcpyAsync(q.p + off * D / 4, from.q.p + off * D / 4, n * D, cudaMemcpyDeviceToDevice, stream));
        CK(cudaMemcpyAsync(sc.p + off * D / 128, from.sc.p + off * D / 128, n * D / 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CK(cudaMemcpyAsync(sum.p + off, from.sum.p + off, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
};

void run(int rank, const RdmaDevChannel& ch, cudaStream_t s, int T, int D, int pairs, int per_unit) {
    const SeqPart sp(T, 2);
    const SeqStripes st(T, pairs, per_unit);
    const int n = sp.n_owned, S = 3, valid = sp.n_valid(rank);
    const size_t d = static_cast<size_t>(D);
    const std::string tag = "T=" + std::to_string(T) + " D=" + std::to_string(D) + " stripes=" +
                            std::to_string(st.n_stripes()) + " units=" + std::to_string(st.n_units()) + " ";
    const float eps = 1e-5f, forget = 0.5f;
    auto wide = rnd16(size_t(T) * S * d, 813 + T);
    auto halves = rnd16(2 * n * d, T + 44 + rank);
    for (size_t i = 0; i < size_t(valid) * d; i += 11) {
        // Include signed zero and BF16 ties. The wide update sees the rounded sum, not the unrounded FP32 pair.
        const uint16_t first[] = {0x8000, 0x3f80, 0x3f81, 0x3f80, 0x4700};
        const uint16_t other[] = {0x8000, 0x3b80, 0x3b80, 0xbf80, 0x0001};
        const size_t j = i / 11 % 5;
        halves[i] = from_bits(first[j]);
        halves[n * d + i] = from_bits(other[j]);
        if (j == 0) for (int r = 0; r < S; ++r) {
            const int g = sp.global_row(int(i / d), rank);
            wide[(size_t(g) * S + r) * d + i % d] = from_bits(first[0]);
        }
    }
    if (n > valid) for (int half : {0, 1}) {
        std::fill_n(halves.data() + (half * n + valid) * d, d, from_bits(0xffff));
    }
    Buf<bf16> inputs(halves), ref(wide), got(wide), normed(n * d);
    Buf<bf16> wl(rnd16(S, 31)), rl(rnd16(S, 339)), read(rnd16(S, 183)), norm(rnd16(d, 19, 0.25f, 0.75f));
    Buf<uint32_t> signs(rnd32(d / 32, 147));
    DecoderBlockWeights b{};
    b.attn_res.write_logit = wl; b.attn_res.retention_logit = rl; b.ffn_res.read_logit = read; b.ffn_norm = norm;
    b.moe.shared_w1.K = D; b.moe.shared_w1.fitq_sign_in = signs;
    A8 exchanged(T, D), want(T, D), local(T, D), early(T, D);
    const auto before = sequence(ch);
    launch_rdma_wide_local_ag_a8(ch, ref, inputs, wl, rl, forget, read, norm, signs, exchanged.q, exchanged.sc, exchanged.sum,
                                  normed, nullptr, nullptr, nullptr, T, D, S, eps, s, 0, nullptr, 0, nullptr, 0,
                                  nullptr, inputs.p + n * d, true);
    for (int u = 0; u < st.n_units(); ++u) {
        const size_t off = st.unit_base(u);
        const int own = SeqPart(st.unit_rows(u), 2).n_valid(rank);
        launch_fitq_a8_rows(normed.p + (off / 2) * d, b.moe.shared_w1, want.q.p + off * d / 4,
                             want.sc.p + off * d / 128, want.sum.p + off, own, s);
    }
    CK(cudaStreamSynchronize(s));
    const auto after = sequence(ch);
    check(rank, tag + "reference exchange", after != before + sp.n_macros());

    // Consume each stripe as soon as its event fires on an independent stream. The
    // reference places rows by unit, so an error in the stripe offsets cannot cancel.
    cudaStream_t consumer;
    CK(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
    std::vector<cudaEvent_t> ready(st.n_stripes());
    for (auto& e : ready) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    launch_qp_local_ffn(st, rank, b, D, S, forget, eps, got, inputs, local.q, local.sc, local.sum, ready.data(), s);
    CK(cudaEventRecord(ready.back(), s));
    for (int u = 0; u < st.n_units(); ++u) {
        size_t off = st.unit_base(u);
        for (int j = 0; j < st.unit_n_stripes(u); ++j) {
            const int stripe = st.unit_stripe0(u) + j;
            const int count = SeqPart(st.stripe_rows(stripe), 2).n_valid(rank);
            CK(cudaStreamWaitEvent(consumer, ready[stripe], 0));
            early.copy(local, off, count, d, consumer);
            off += count;
        }
    }
    CK(cudaStreamSynchronize(consumer));
    CK(cudaStreamSynchronize(s));
    check(rank, tag + "no new exchange", sequence(ch) != after);
    check(rank, tag + "wide stream, both halves rounded", different(ref, got));
    check(rank, tag + "unit layout, A8 codes, scales, sums and untouched gaps", local.compare(want));
    check(rank, tag + "early reads after each stripe", early.compare(want));
    check(rank, tag + "guards", inputs.guard() + wl.guard() + rl.guard() + norm.guard() + read.guard() + signs.guard() +
          normed.guard() + exchanged.q.guard() + exchanged.sc.guard() + exchanged.sum.guard());
    for (auto e : ready) CK(cudaEventDestroy(e));
    CK(cudaStreamDestroy(consumer));
}

void worker(int rank, int, RdmaMesh& mesh, cudaStream_t stream) {
    // Keep the reference packet's 16-byte tail aligned (D plus D/128 FP32 scales).
    run(rank, mesh.dev(), stream, 1, 512, 1, 1);
    run(rank, mesh.dev(), stream, 9, 5632, 1, 1);
    run(rank, mesh.dev(), stream, 256, 512, 1, 1);
    run(rank, mesh.dev(), stream, 513, 512, 1, 1);
    run(rank, mesh.dev(), stream, 1031, 512, 1, 1);
    run(rank, mesh.dev(), stream, 2049, 512, 1, 2);
    run(rank, mesh.dev(), stream, 2307, 512, 2, 1);
    if (wide_case) run(rank, mesh.dev(), stream, 2049, 5632, 1, 2);
}
} // namespace

int main(int argc, char** argv) {
    bool vec = true;
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--scalar") vec = false;
        else if (option == "--wide") wide_case = true;
        else return 2;
    }
    set_rdma_wide_vec4_opt(vec);
    run_ranks(2, worker);
    return finish();
}
