// First split-K use on two independent streams, immediately after allocation.
// Run separate processes with AF_FITQ_WS_LAZY=0 and 1. Use EMU_ORDER=1 for
// ordering diagnostics even when the final BF16 bytes happen to agree.
#include "af_decode_split.h"
#include "af_mem.h"
#include "seq_test_util.h"
#include <random>

using namespace nc;
using namespace seqtest;

int main() {
    std::string report;
    if (af_load_env(&report)) { std::fprintf(stderr, "%s", report.c_str()); return 2; }
    constexpr int M = 4, N = 256, K = 4096;
    if (af_decode_n128_splits(N, K, M, false) <= 1) return 2;
    cudaStream_t s[2];
    for (auto& stream : s) CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::mt19937 gen(943);
    auto bits32 = [&](size_t n) {
        std::vector<uint32_t> h(n);
        for (auto& x : h) x = gen();
        return h;
    };
    LinearWeight w{};
    w.N = N; w.K = K; w.mode = WeightQuantMode::FITQ2;
    w.fitq_code = FitqCode::FQ5; w.fitq_rot_out = 128;
    Buf<uint32_t> data(bits32(w.data_bytes()/4)), sinp(bits32(K/32)), sout(bits32(N/32));
    Buf<float> scales(std::vector<float>(N, 0.001f));
    w.data = data.p; w.fitq_s_row = scales.p;
    w.fitq_sign_in = sinp.p; w.fitq_sign_out = sout.p;
    std::vector<bf16> x(M * K);
    for (auto& v : x) v = __float2bfloat16((int(gen() % 2048) - 1024) * (1.f / 2048));
    Buf<bf16> input(x), eager(2 * M * N, 0xFF), replay(2 * M * N, 0);
    // Finish only the test data and guard fills. No workspace has been requested.
    CK(cudaStreamSynchronize(nullptr));
    check(0, "cold workspace", fitq_workspace_sets() != 0);
    const bool lazy = af(AF_FITQ_WS_LAZY);
    std::printf("FITQ2 lazy=%d, split count=%d, %d elements per stream\n",
                int(lazy), af_decode_n128_splits(N, K, M, false), M * N);
    warmup_fitq_workspace();
    check(0, "warmup allocation count", fitq_workspace_sets() != (lazy ? 0 : 4));
    auto run = [&](int i, bf16* dst) {
        launch_fitq_linear(input.p, w, dst + i * M * N, nullptr, 0, M, false, s[i]);
    };
    for (int i = 0; i < 2; ++i) {
        bind_fitq_workspace(s[i]);
        check(0, "bound only the requested sets", fitq_workspace_sets() != (lazy ? i + 1 : 4));
        run(i, eager.p);
    }
    for (auto stream : s) CK(cudaStreamSynchronize(stream));
    check(0, "two stream bindings", fitq_workspace_sets() != (lazy ? 2 : 4));
    cudaGraphExec_t exec[2];
    for (int i = 0; i < 2; ++i) {
        cudaGraph_t graph;
        CK(cudaStreamBeginCapture(s[i], cudaStreamCaptureModeThreadLocal));
        run(i, replay.p);
        CK(cudaStreamEndCapture(s[i], &graph));
        CK(cudaGraphInstantiate(&exec[i], graph, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(graph));
    }
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 2; ++i) CK(cudaGraphLaunch(exec[i], s[i]));
    for (auto stream : s) CK(cudaStreamSynchronize(stream));
    auto a = eager.get(), b = replay.get();
    size_t bad = 0, nz = 0;
    for (int i = 0; i < M*N; ++i) {
        bad += bits(a[i]) != bits(a[i + M*N]);
        bad += bits(a[i]) != bits(b[i]) || bits(a[i]) != bits(b[i + M*N]);
        bad += !std::isfinite(__bfloat162float(a[i]));
        nz += __bfloat162float(a[i]) != 0.f;
    }
    check(0, "eager and repeated graph bytes on both streams", bad + (nz == 0));
    check(0, "no extra sets on replay", fitq_workspace_sets() != (lazy ? 2 : 4));
    check(0, "buffer guards", input.guard() + eager.guard() + replay.guard() +
          data.guard() + sinp.guard() + sout.guard() + scales.guard());
    for (int i = 0; i < 2; ++i) { CK(cudaGraphExecDestroy(exec[i])); CK(cudaStreamDestroy(s[i])); }
    return finish();
}
