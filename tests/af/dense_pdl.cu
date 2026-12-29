// Same arithmetic on either side of a programmatic graph edge. Hardware
// must report the edge. gpuemu deliberately keeps full stream ordering.
#include "af_decode_dispatch.h"
#include "af_knobs.h"
#include "seq_test_util.h"

using namespace nc;
using namespace seqtest;
namespace {
cudaStream_t stream;
bool serial;
enum Path { LINEAR, SUM, NORM, GATE, FFN };

void set(AfKnob k, int v) { if (!af_set(k, v)) std::exit(2); }

struct Weights {
    LinearWeight w{};
    Buf<uint32_t> data, in, out;
    Buf<float> scales;
    static size_t words(int n, int k, FitqCode code) {
        LinearWeight a{};
        a.N = n; a.K = k; a.mode = WeightQuantMode::FITQ2; a.fitq_code = code;
        return a.data_bytes() / 4;
    }
    Weights(int n, int k, FitqCode code, int seed)
        : data(rnd32(words(n, k, code), seed)), in(rnd32(k / 32, seed + 1)), out(rnd32(n / 32, seed + 2)),
          scales(std::vector<float>(n, .022f / std::sqrt(float(k)))) {
        w.N = n; w.K = k; w.mode = WeightQuantMode::FITQ2; w.fitq_code = code; w.fitq_rot_out = 128;
        w.data = data.p; w.fitq_sign_in = in.p; w.fitq_sign_out = out.p; w.fitq_s_row = scales.p;
    }
    size_t guards() { return data.guard() + in.guard() + out.guard() + scales.guard(); }
};

size_t programmatic_edges(cudaGraph_t graph) {
    size_t count = 0, seen = 0;
    CK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    CK(cudaGraphGetNodes(graph, nodes.data(), &count));
    // The count bounds the fan-in of these single-stream captures. Supply
    // edge data even on the first query to avoid cudaErrorLossyQuery.
    std::vector<cudaGraphNode_t> prev(count);
    std::vector<cudaGraphEdgeData> edges(count);
    for (auto node : nodes) {
        size_t n = count;
        CK(cudaGraphNodeGetDependencies(node, prev.data(), edges.data(), &n));
        for (size_t i = 0; i < n; ++i) seen += edges[i].type == cudaGraphDependencyTypeProgrammatic;
    }
    return seen;
}

void run(int m, int n, int k, FitqCode code, Path path, bool strict = false) {
    set(AfKnob::AF_STRICT_SUMS, strict);
    Weights w(n, k, code, 919), first(k, n, FitqCode::FQ5, 843);
    const int width = path == FFN ? n : k;
    Buf<bf16> x(m * width), norm(rnd16(k, 883, 0.03f, 1.f)), gate(rnd16(m * k, 444)), y(m * n);
    auto fill = [&](int i) {
        x.put(rnd16(x.n, 100 + i));
        y.put(rnd16(y.n, 300 + i));
    };
    auto compute = [&] {
        if (path == FFN) launch_fitq_ffn_pair(x.p, first.w, w.w, y.p, m, 7.f, stream);
        else if (path == NORM) launch_fitq_rmsnorm_linear(x.p, norm.p, 1e-5f, w.w, y.p, m, stream);
        else if (path == GATE) launch_fitq_gdp_gated_rmsnorm_linear(x.p, gate.p, k, norm.p, k / 64, 64, 1e-5f, w.w, y.p, m, stream);
        else launch_fitq_linear(x.p, w.w, y.p, nullptr, 0, m, path == SUM, stream);
    };
    size_t bad = 0;
    std::vector<std::vector<bf16>> refs;
    set(AfKnob::AF_DENSE_PDL, 0);
    for (int i = 0; i < 2; ++i) {
        AfDecodeDispatch guard(true);
        fill(i); compute(); CK(cudaStreamSynchronize(stream)); refs.push_back(y.get());
    }
    bad += hash_of(refs[0]) == hash_of(refs[1]);
    for (const auto& v : refs) for (auto x0 : v) bad += !std::isfinite(__bfloat162float(x0));
    set(AfKnob::AF_DENSE_PDL, 1);
    for (bool decode : {false, true}) {
        cudaGraph_t g{};
        cudaGraphExec_t ex{};
        {
            AfDecodeDispatch guard(decode);
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            compute();
            CK(cudaStreamEndCapture(stream, &g));
        }
        const size_t edges = programmatic_edges(g);
        const size_t want = decode && m <= 8 ? 1 : 0;
        bad += edges != (serial ? 0 : want);
        CK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
        // Alternate inputs on a reused workspace to catch stale A and stale Y.
        for (int rep = 0; rep < (decode ? 3 : 1); ++rep) {
            const int i = rep & 1;
            fill(i); CK(cudaGraphLaunch(ex, stream)); CK(cudaStreamSynchronize(stream));
            const auto result = y.get();
            for (size_t j = 0; j < result.size(); ++j) bad += bits(result[j]) != bits(refs[i][j]);
        }
        CK(cudaGraphExecDestroy(ex));
        CK(cudaGraphDestroy(g));
    }
    bad += x.guard() + y.guard() + gate.guard() + norm.guard() + first.guards() + w.guards();
    std::printf("m=%d n=%d k=%d code=%d path=%d strict=%d serial=%d checked=%zu\n",
                m, n, k, int(code), int(path), strict, serial, y.n * 4);
    check(0, "PDL capture, alternating input and guards", bad);
}
} // namespace

int main(int argc, char** argv) {
    const bool wide = argc == 2 && std::string(argv[1]) == "--wide";
    if (!wide && argc != 1) return 2;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    serial = std::strstr(prop.name, "gpuemu") != nullptr;
    set(AfKnob::AF_FITQ_WS_LAZY, 1);
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    run(1, 256, 256, FitqCode::FQ3P5, LINEAR);
    run(2, 512, 1024, FitqCode::FQ3P5, SUM);
    run(3, 1024, 512, FitqCode::FQ5, LINEAR);
    run(4, 1280, 512, FitqCode::FQ5, SUM);
    run(5, 384, 768, FitqCode::FQ6, LINEAR);
    run(6, 512, 768, FitqCode::FQ6, SUM);
    run(7, 512, 512, FitqCode::FQ5, NORM);
    run(8, 512, 1024, FitqCode::FQ5, GATE);
    run(9, 512, 768, FitqCode::FQ5, LINEAR);
    run(4, 1024, 512, FitqCode::FQ5, FFN);
    run(8, 512, 1024, FitqCode::FQ5, FFN, true);
    if (wide) {
        run(1, 2816, 5632, FitqCode::FQ5, LINEAR);
        run(8, 3584, 5632, FitqCode::FQ5, SUM);
    }
    CK(cudaStreamDestroy(stream));
    return finish();
}
