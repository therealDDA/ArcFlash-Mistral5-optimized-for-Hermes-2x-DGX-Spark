// Emulated TP2. Compare owner-only input and output boundaries with the
// stock distributed launches. --raw-sum is a negative control and must fail.
// tools/gpuemu/run.sh -t tests/af/qp_reduce.cu -- [--scalar] [--stripe]
#include "af_qp_smqa.h"
#include "seq_test_util.h"

using namespace nc;
using namespace seqtest;
namespace {
bool stripe = false, round_pair = true;

template<class V> size_t differences(const Buf<V>& a, const Buf<V>& b) {
    const auto x = a.get(), y = b.get();
    if (x.size() != y.size()) return 1;
    size_t bad = 0;
    for (size_t i = 0; i < x.size(); ++i) bad += std::memcmp(&x[i], &y[i], sizeof(V)) != 0;
    return bad + a.guard() + b.guard();
}

void run(int rank, const RdmaDevChannel& ch, cudaStream_t s, int T, int D) {
    const std::string tag = "T=" + std::to_string(T) + " D=" + std::to_string(D) + " ";
    const SeqPart sp(T, 2);
    const int n = sp.n_owned, S = 3;
    const float eps = 1e-5f, forget = 0.5f;
    const auto wide = rnd16(size_t(T) * S * D, 813 + T);
    const auto a = rnd16(size_t(T) * D, T + 44), b = rnd16(a.size(), T + 348);
    std::vector<bf16> halves(2 * n * D);
    for (int i = 0; i < sp.n_valid(rank); ++i) {
        const int g = sp.global_row(i, rank);
        std::copy_n(a.data() + g * D, D, halves.data() + i * D);
        std::copy_n(b.data() + g * D, D, halves.data() + (n + i) * D);
    }
    Buf<bf16> part(rank == 0 ? a : b), local(halves);
    Buf<bf16> wl(rnd16(S, 31)), rl(rnd16(S, 339)), r1(rnd16(S, 183)), r2(rnd16(S, 314));
    Buf<bf16> n1(rnd16(D, 19, 0.25f, 0.75f)), n2(rnd16(D, 17, 0.2f, 0.73f));
    Buf<uint32_t> sign(rnd32(D / 32, 147));
    Buf<bf16> ref(wide), got(wide), o1(n * D), o2(n * D), u1(n * D, 0x66), u2(n * D, 0x66), full(T * D);
    const int count = SeqStripes(T, 1, 1).n_stripes() - 1;
    // Allocate before enqueueing either rank. cudaMalloc between the event
    // record and wait could serialize the streams and mask a premature event.
    Buf<bf16> snap(count * 256 * D), snap2(count * 256 * D);
    std::vector<cudaEvent_t> events(count);
    for (auto& e : events) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    cudaStream_t consumer;
    CK(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
    // Buf fills sentinels on the default stream. Finish setup before either
    // nonblocking stream uses a buffer. The snapshots still wait only on
    // stripe events once the producers start.
    CK(cudaStreamSynchronize(nullptr));

    launch_rdma_allreduce_bf16_rs_ag_wide(ch, ref, part, wl, rl, forget, r1, n1, full, r2, n2, o2,
                                           T, D, S, eps, s, 0, nullptr, o1);
    launch_rdma_reducescatter_bf16_wide_owned(ch, got, part, wl, rl, forget, r1, n1, u1,
                                             T, D, S, eps, s, r2, n2, u2, QpSmqa::stripe_macros(1), events.data(), count);
    for (int i = 0; i < count; ++i) {
        CK(cudaStreamWaitEvent(consumer, events[i], 0));
        CK(cudaMemcpyAsync(snap.p + i * 256 * D, u1.p + i * 256 * D, 256 * D * sizeof(bf16), cudaMemcpyDeviceToDevice, consumer));
        CK(cudaMemcpyAsync(snap2.p + i * 256 * D, u2.p + i * 256 * D, 256 * D * sizeof(bf16), cudaMemcpyDeviceToDevice, consumer));
    }
    CK(cudaStreamSynchronize(consumer));
    CK(cudaStreamSynchronize(s));
    check(rank, tag + "GDP owner residual and two compact reads", differences(ref, got) + differences(o1, u1) + differences(o2, u2));
    const auto rows = snap.get(), expected = o1.get(rows.size());
    const auto rows2 = snap2.get(), expected2 = o2.get(rows2.size());
    check(rank, tag + "RS stripe event", snap.guard() + snap2.guard() +
        (!rows.empty() && std::memcmp(rows.data(), expected.data(), rows.size() * sizeof(bf16))) +
        (!rows2.empty() && std::memcmp(rows2.data(), expected2.data(), rows2.size() * sizeof(bf16))));

    Buf<uint32_t> codes(T * D / 4), local_codes(codes.n, 0x67), early(count * 512 * D / 4);
    Buf<float> scale(T * D / 128), local_scale(scale.n, 0x67), sum(T), local_sum(T, 0x67);
    ref.put(wide);
    got.put(wide);
    CK(cudaStreamSynchronize(nullptr));
    launch_rdma_allreduce_bf16_rs_ag_wide_a8(ch, ref, part, wl, rl, forget, r1, n1, sign, codes, scale, sum,
                                             nullptr, nullptr, nullptr, nullptr, T, D, S, eps, s);
    launch_rdma_wide_local_ag_a8(ch, got, local, wl, rl, forget, r1, n1, sign, local_codes, local_scale, local_sum,
                                 nullptr, nullptr, nullptr, nullptr, T, D, S, eps, s,
                                 0, nullptr, QpSmqa::stripe_macros(1), events.data(), count, nullptr, local.p + n * D, round_pair);
    for (int i = 0; i < count; ++i) {
        CK(cudaStreamWaitEvent(consumer, events[i], 0));
        CK(cudaMemcpyAsync(early.p + i * 512 * D / 4, local_codes.p + i * 512 * D / 4, 512 * D, cudaMemcpyDeviceToDevice, consumer));
    }
    CK(cudaStreamSynchronize(consumer));
    CK(cudaStreamSynchronize(s));
    const auto e = early.get(), ref_e = codes.get(e.size());
    check(rank, tag + "local A8 stripe event", early.guard() + (!e.empty() && std::memcmp(e.data(), ref_e.data(), e.size() * sizeof(uint32_t))));
    check(rank, tag + "rank-ordered WO sum and BF16 residual", differences(ref, got));
    check(rank, tag + "A8 codes", differences(codes, local_codes));
    check(rank, tag + "scales and row sums", differences(scale, local_scale) + differences(sum, local_sum));
    check(rank, tag + "guard zones", full.guard() + part.guard() + local.guard() + sign.guard() + wl.guard() + rl.guard() +
                                      r1.guard() + r2.guard() + n1.guard() + n2.guard());
    for (auto ev : events) CK(cudaEventDestroy(ev));
    CK(cudaStreamDestroy(consumer));
}

void worker(int rank, int, RdmaMesh& mesh, cudaStream_t s) {
    run(rank, mesh.dev(), s, 9, 5632);
    if (stripe) run(rank, mesh.dev(), s, 1031, 512);
}
} // namespace

int main(int argc, char** argv) {
    bool vec = true;
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--scalar") vec = false;
        else if (option == "--stripe") stripe = true;
        else if (option == "--raw-sum") round_pair = false;
        else return 2;
    }
    set_rdma_wide_vec4_opt(vec);
    run_ranks(2, worker);
    return finish();
}
