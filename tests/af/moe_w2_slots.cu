// No checkpoint needed. Exercise the real FITQ2 decode path and graph replay.
// tools/gpuemu/run.sh -t tests/af/moe_w2_slots.cu -- [--wide | --fallback]
#include "af_knobs.h"
#include "af_moe.cuh"
#include "af_decode_dispatch.h"
#include "af_strict_sums.cuh"
#include "seq_test_util.h"
#include <numeric>

using namespace nc;
using namespace seqtest;
namespace {
constexpr int K = 10;
cudaStream_t stream;
void set(AfKnob k, int v) { if (!af_set(k, v)) std::exit(2); }
void sync() { CK(cudaStreamSynchronize(stream)); }

// Build ungrouped rows with cancellation, permute them and poison unused
// entries. A wrong stride, skipped split or reduction in scatter order fails.
void reduce_case(int rows, int l, int splits) {
    const int n = rows * K;
    std::vector<int32_t> index(n);
    std::iota(index.begin(), index.end(), 0);
    std::mt19937 rng(56 + rows);
    std::shuffle(index.begin(), index.end(), rng);
    std::vector<float> partial(n * l * splits, NAN), expected(rows * l, 0.f);
    for (int i = 0; i < n; ++i) {
        if (i % 13 == 7 || (rows > 1 && i < K)) { index[i] = -1; continue; }
        for (int z = 0; z < splits; ++z) for (int j = 0; j < l; ++j) {
            const float f = i % K == 0 ? 1e12f : i % K == 2 ? -1e12f : static_cast<float>((rng()%53)+1);
            partial[(z*n + index[i])*l + j] = f;
            expected[(i/K)*l+j] += f;
        }
    }
    Buf<float> src(partial), out(rows*l, 0xff);
    Buf<int32_t> map(index);
    CK(cudaStreamSynchronize(nullptr)); // Buf fills its guards and poison on the default stream.
    af_moe_w2_reduce(src, map, out, rows, l, splits, stream);
    sync();
    check(0, "original order, T=" + std::to_string(rows) + " splits=" + std::to_string(splits),
          (out.get() != expected) + src.guard() + map.guard() + out.guard());
}

void expert_case(int t, int h, int l, bool replay, bool skip_bf16, bool invalid) {
    constexpr int E = 10;
    const int n = t*K;
    const size_t words = static_cast<size_t>(E) * (h/16) * (l/16) * 28;
    const auto label = "T=" + std::to_string(t) + " H=" + std::to_string(h) + " L=" + std::to_string(l) +
        (replay ? " graph" : "") + (invalid ? " missing" : "") + (skip_bf16 ? " f32" : " bf16");
    Buf<uint32_t> w1(rnd32(words, 3)), w2(rnd32(words, 5)), in1(rnd32(l/32, 7)), out1(rnd32(E*h/32, 11)),
                  in2(rnd32(E*h/32, 13)), out2(rnd32(E*l/32, 17));
    Buf<float> scale1(std::vector<float>(E*h, .008f)), scale2(std::vector<float>(E*l, .007f));
    MoeRoutedWeights w{};
    w.is_fitq2 = true; w.num_experts = E; w.hidden_dim = h; w.latent_dim = l;
    w.fitq_w1_streams = w1.p; w.fitq_w1_srow = scale1.p; w.fitq_w1_sign_in = in1.p; w.fitq_w1_sign_out = out1.p;
    w.fitq_w2_streams = w2.p; w.fitq_w2_srow = scale2.p; w.fitq_w2_sign_in = in2.p; w.fitq_w2_sign_out = out2.p;

    std::vector<int32_t> routing(n);
    std::vector<float> weight(n);
    for (int i = 0; i < n; ++i) {
        routing[i] = (t > 1 && i < K) ? 0 : ((7*i + i/K) % E);
        weight[i] = (i%7 == 4 ? 0.f : static_cast<float>(i%K+1)/55.f);
        // Test invalid input only with the new path. The control gets
        // an in-range expert with zero weight at those same positions.
        if (invalid && (i < K || i%K == 8 || i%K == 9)) weight[i] = 0;
    }
    Buf<bf16> x(rnd16(t*l, 19)), inter(n*h), y(t*l, 0xff);
    Buf<int32_t> ids(routing), gather(n);
    Buf<float> weights(weight), gather_w(n), acc(t*l, 0xff);
    // The tested stream is nonblocking. Finish the default-stream test setup before racing launches.
    CK(cudaStreamSynchronize(nullptr));
    const auto enqueue = [&] {
        CK(cudaMemsetAsync(acc.p, 0xff, acc.n*sizeof(float), stream));
        CK(cudaMemsetAsync(y.p, 0xff, y.n*sizeof(bf16), stream));
        launch_moe_fitq2_latent(x, ids, weights, w, inter, acc, y, t, 4.f, stream,
                                nullptr, nullptr, gather, gather_w, skip_bf16);
    };
    set(AfKnob::AF_MOE_W2_NOATOMIC, 0);
    enqueue(); sync();
    const auto baseline = acc.get();
    if (invalid) {
        for (int i = 0; i < n; ++i) if (i < K || i%K >= 8) {
            routing[i] = (i & 1) ? E : -1;
            weight[i] = 1.f;
        }
        ids.put(routing);
        weights.put(weight);
        CK(cudaStreamSynchronize(nullptr));
    }
    set(AfKnob::AF_MOE_W2_NOATOMIC, 1);
    enqueue(); sync();
    const auto first = acc.get();
    const auto bf = y.get();
    size_t bad = 0, nonzero = 0;
    for (int i = 0; i < t*l; ++i) {
        const float tol = 2e-5f * (1.f+std::fabs(baseline[i]));
        bad += !(std::isfinite(first[i]) && std::isfinite(baseline[i]) && std::fabs(first[i]-baseline[i]) <= tol);
        bad += bits(bf[i]) != (skip_bf16 ? 0xffffu : bits(__float2bfloat16(first[i])));
        if (invalid && i < l) bad += first[i] != 0.f;
        nonzero += first[i] != 0.f;
    }
    bad += !nonzero;
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    if (replay) {
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        enqueue();
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    }
    for (int j = 0; j < (replay ? 3 : 1); ++j) {
        if (replay) CK(cudaGraphLaunch(exec, stream));
        else enqueue();
        sync();
        const auto again = acc.get();
        const auto rounded = y.get();
        // The unscoped prompt and large fallback cases still use atomics.
        if (AfDecodeDispatch::active() && t <= 16 && n*l*sizeof(float) <= (1U << 20)) {
            bad += std::memcmp(again.data(), first.data(), first.size()*sizeof(float)) != 0;
            bad += std::memcmp(rounded.data(), bf.data(), bf.size()*sizeof(bf16)) != 0;
        } else {
            for (int i = 0; i < t*l; ++i) {
                const float tol = 2e-5f * (1.f+std::fabs(baseline[i]));
                bad += !(std::isfinite(again[i]) && std::fabs(again[i]-baseline[i]) <= tol);
                bad += bits(rounded[i]) != (skip_bf16 ? 0xffffu : bits(__float2bfloat16(again[i])));
            }
        }
    }
    if (replay) { CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(graph)); }
    bad += ids.guard() + weights.guard() + acc.guard() + y.guard() + inter.guard() + gather.guard() + gather_w.guard();
    check(0, label, bad);
}
} // namespace

int main(int argc, char** argv) {
    const bool wide = argc == 2 && std::string(argv[1]) == "--wide";
    const bool fallback = argc == 2 && std::string(argv[1]) == "--fallback";
    if ((!wide && !fallback && argc != 1) || af(AF_MOE_W2_NOATOMIC)) return 2;
    set(AfKnob::AF_FITQ_WS_LAZY, 1);
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    // Same geometry as a decode, outside a decode graph. No slot kernels may run.
    if (fallback) expert_case(1, 256, 128, false, false, false);
    AfDecodeDispatch decode(true);
    if (fallback) {
        // With gpuemu, the manifest for this invocation must contain the
        // strict kernels and no af_reduce_w2_slots or slot-writing W2.
        set(AfKnob::AF_STRICT_SUMS, 1);
        af_strict_prepare(stream, 128);
        expert_case(1, 256, 128, true, false, false);
        set(AfKnob::AF_STRICT_SUMS, 0);
        expert_case(16, 256, 1792, false, false, false); // exceeds the partial budget
        expert_case(17, 256, 128, false, false, false);  // prefill
        CK(cudaStreamDestroy(stream));
        return finish();
    }
    reduce_case(1, 128, 1);
    reduce_case(6, 1536, 2);
    reduce_case(16, 1536, 1);
    expert_case(1, 256, 128, true, false, false);
    expert_case(6, 2048, 128, true, true, true);
    expert_case(7, 2048, 128, false, false, false);
    expert_case(16, 256, 128, true, false, true);
    if (wide) {
        expert_case(1, 1792, 1536, true, false, false);
        expert_case(2, 3584, 1536, false, true, false);
        expert_case(16, 1792, 1536, false, true, true);
    }
    CK(cudaStreamDestroy(stream));
    return finish();
}
