// Check the full FITQ2 route, quantize, W1, W2 and restore sequence.
// tools/gpuemu/run.sh -t tests/af/moe_thin.cu -- [--wide | --controls | --combine]
#include "af_decode_dispatch.h"
#include "af_knobs.h"
#include "seq_test_util.h"

using namespace nc;
using namespace seqtest;

namespace {
constexpr int K = 10;
cudaStream_t stream;
void set(AfKnob k, int v) { if (!af_set(k, v)) std::exit(2); }

// Comparing results alone would miss the case where the combined
// rotation groups routes and the thin path immediately groups them again.
size_t check_groups(cudaGraph_t graph, bool thin) {
    size_t n = 0;
    CK(cudaGraphGetNodes(graph, nullptr, &n));
    std::vector<cudaGraphNode_t> nodes(n);
    CK(cudaGraphGetNodes(graph, nodes.data(), &n));
    int groups = 0, prep = 0, w2 = 0;
    for (auto node : nodes) {
        cudaGraphNodeType type{};
        CK(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams args{};
        CK(cudaGraphKernelNodeGetParams(node, &args));
        const char* name = nullptr;
        CK(cudaFuncGetName(&name, args.func));
        groups += std::strstr(name, "fitq_moe_group_decode_fused_kernel") != nullptr;
        prep += std::strstr(name, "af_moe_prep_combine_kernel") != nullptr;
        w2 += std::strstr(name, "af_moe_w2_combine_kernel") != nullptr;
    }
    return (groups != int(thin)) + (prep != int(!thin)) + (w2 != int(!thin));
}

void exercise(int t, int e, int h, int l, bool holes, bool skip = false, bool controls = false, bool combine = false) {
    const int slots = t * K;
    const size_t words = size_t(e) * (h / 16) * (l / 16) * 28;
    Buf<uint32_t> w1(rnd32(words, 31)), w2(rnd32(words, 37)), in1(rnd32(l/32, 41)), out1(rnd32(e*h/32, 43)),
                  in2(rnd32(e*h/32, 47)), out2(rnd32(e*l/32, 53));
    Buf<float> sr1(std::vector<float>(e*h, .008f)), sr2(std::vector<float>(e*l, .007f));
    MoeRoutedWeights w{};
    w.is_fitq2 = true; w.num_experts = e; w.hidden_dim = h; w.latent_dim = l;
    w.fitq_w1_streams = w1.p; w.fitq_w1_srow = sr1.p; w.fitq_w1_sign_in = in1.p; w.fitq_w1_sign_out = out1.p;
    w.fitq_w2_streams = w2.p; w.fitq_w2_srow = sr2.p; w.fitq_w2_sign_in = in2.p; w.fitq_w2_sign_out = out2.p;
    // Exact INT8 capacity and the engine's two gather arrays. The control
    // arm also gets the grouped BF16 buffers needed for larger prompts.
    Buf<bf16> x(t*l), inter(slots*h/2), y(t*l), xg(slots*l), og(slots*l);
    Buf<int32_t> ids(slots), gather(slots);
    Buf<float> weights(slots), gather_w(slots), acc(t*l);
    auto fill = [&](int rep) {
        std::vector<int32_t> route(slots);
        std::vector<float> wt(slots);
        for (int i = 0; i < slots; ++i) {
            const int k = i % K, row = i / K;
            // The first replay mixes hot and cold experts. The second
            // alternates a dense single-expert run with a dispersed tail.
            const int split = std::min(3, e - K);
            route[i] = rep ? (row < t/2 ? e - 1 : (7*i + 3) % e)
                           : (k < split ? k : e - 1 - (row * (K-split) + k - split) % (e-split));
            wt[i] = float((i*7 + 5) % 19) / 99.f;
            if (holes && (row == 0 || i % 17 == 1 || i == 255 || i == 256 || i == 512 || i == slots - 1)) {
                route[i] = (i & 1) ? -1 : e;
                wt[i] = 1.f;
            }
        }
        ids.put(route); weights.put(wt); x.put(rnd16(t*l, 101 + rep));
        CK(cudaStreamSynchronize(nullptr));
    };
    auto enqueue = [&](int begin, int rows) {
        CK(cudaMemsetAsync(acc.p + begin*l, 0xff, rows*l*sizeof(float), stream));
        CK(cudaMemsetAsync(y.p + begin*l, 0xff, rows*l*sizeof(bf16), stream));
        launch_moe_fitq2_latent(x.p + begin*l, ids.p + begin*K, weights.p + begin*K, w, inter,
                                acc.p + begin*l, y.p + begin*l, rows, 4.f, stream,
                                xg, og, gather, gather_w, skip);
    };
    size_t bad = 0;
    AfDecodeDispatch decode(true);
    set(AfKnob::AF_MOE_THIN, 0);
    set(AfKnob::AF_MOE_COMBINE, 0);
    set(AfKnob::AF_MOE_W2_NOATOMIC, 1);
    if (controls) {
        // Strict, prompt, R8 and R65 must retain their original kernels.
        // No *thin* group kernel may appear in this invocation's manifest.
        AfDecodeDispatch scope(t != 17);
        set(AfKnob::AF_STRICT_SUMS, t == 32);
        fill(0);
        enqueue(0, t); CK(cudaStreamSynchronize(stream));
        const auto ref = y.get();
        set(AfKnob::AF_MOE_COMBINE, combine);
        for (int mode : {1, 2}) {
            set(AfKnob::AF_MOE_THIN, mode);
            if (combine) {
                cudaGraph_t graph{};
                CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                enqueue(0, t);
                CK(cudaStreamEndCapture(stream, &graph));
                bad += check_groups(graph, false);
                CK(cudaGraphDestroy(graph));
            }
            enqueue(0, t); CK(cudaStreamSynchronize(stream));
            const auto result = y.get();
            for (int j = 0; j < t*l; ++j)
                bad += !std::isfinite(__bfloat162float(ref[j])) || bits(result[j]) != bits(ref[j]);
        }
        set(AfKnob::AF_STRICT_SUMS, 0);
    } else {
        // Use the independent, single-round 8-row group kernel (#68) in
        // balanced batches of 8..16 so it never splits K, even on wide H.
        std::vector<std::vector<float>> reference;
        for (int rep : {0, 1}) {
            fill(rep);
            int parts = (t + 15) / 16;
            for (int p = 0; p < parts; ++p)
                enqueue(p*t/parts, (p+1)*t/parts - p*t/parts);
            CK(cudaStreamSynchronize(stream));
            reference.push_back(acc.get());
            size_t live = 0;
            for (int j = 0; j < t*l; ++j) {
                const float v = reference.back()[j];
                bad += !std::isfinite(v) || (holes && j < l && v != 0.f);
                live += v != 0.f;
            }
            bad += !live;
        }
        bad += hash_of(reference[0]) == hash_of(reference[1]);
        set(AfKnob::AF_MOE_W2_NOATOMIC, 0);
        set(AfKnob::AF_MOE_COMBINE, combine);
        for (int mode : {1, 2}) {
            set(AfKnob::AF_MOE_THIN, mode);
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            enqueue(0, t);
            CK(cudaStreamEndCapture(stream, &graph));
            if (combine) bad += check_groups(graph, true);
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int rep : {0, 1, 0}) {
                fill(rep);
                CK(cudaGraphLaunch(exec, stream));
                CK(cudaStreamSynchronize(stream));
                const auto result = acc.get();
                const auto rounded = y.get();
                bad += std::memcmp(result.data(), reference[rep].data(), result.size()*sizeof(float)) != 0;
                for (int j = 0; j < t*l; ++j)
                    bad += bits(rounded[j]) != (skip ? 0xffffu : bits(__float2bfloat16(reference[rep][j])));
            }
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
        }
    }
    bad += w1.guard() + w2.guard() + sr1.guard() + sr2.guard() + in1.guard() + in2.guard() + out1.guard() + out2.guard();
    bad += x.guard() + inter.guard() + y.guard() + xg.guard() + og.guard() + ids.guard() + gather.guard() +
           weights.guard() + gather_w.guard() + acc.guard();
    std::printf("T=%d E=%d H=%d L=%d holes=%d skip=%d controls=%d elements=%d\n",
                t, e, h, l, holes, skip, controls, t*l*(controls ? 2 : 6));
    check(0, "thin expert grouping, order, replay and guards", bad);
}
} // namespace

int main(int argc, char** argv) {
    const bool wide = argc == 2 && std::string(argv[1]) == "--wide";
    const bool controls = argc == 2 && std::string(argv[1]) == "--controls";
    const bool combine = argc == 2 && std::string(argv[1]) == "--combine";
    if ((!wide && !controls && !combine && argc != 1) || af(AF_MOE_THIN)) return 2;
    set(AfKnob::AF_FITQ_WS_LAZY, 1);
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (combine) {
        exercise(8, 10, 256, 256, false, false, true, true);
        exercise(9, 10, 256, 256, true, false, false, true);
        exercise(16, 10, 1792, 1536, false, true, false, true);
        exercise(17, 16, 128, 256, false, false, false, true);
    } else if (controls) {
        set_fitq_moe_m64(true);
        set_fitq_moe_og10(false);
        for (int t : {8, 17, 32, 65}) exercise(t, 10, 256, 256, false, false, true);
    } else {
        exercise(9, 10, 128, 128, false);
        exercise(16, 16, 256, 128, true, true);
        exercise(17, 32, 128, 256, false);
        exercise(25, 64, 128, 128, true);
        exercise(26, 65, 128, 128, true);
        exercise(32, 512, 128, 128, false);
        exercise(51, 31, 128, 128, false);
        exercise(52, 33, 128, 128, true);
        exercise(64, 512, 128, 128, true);
        if (wide) {
            exercise(16, 10, 1792, 1536, false, true);
            exercise(17, 10, 3584, 1536, false);
            exercise(64, 10, 256, 1536, true);
        }
    }
    CK(cudaStreamDestroy(stream));
    return finish();
}
