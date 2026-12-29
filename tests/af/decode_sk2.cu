// Compare the ordinary and optional N128 dispatch, including a small prompt
// and graph replay on the same stream. No checkpoint needed.
#include "af_decode_dispatch.h"
#include "af_decode_split.h"
#include "af_knobs.h"
#include "seq_test_util.h"

using namespace nc;
using namespace seqtest;

namespace {
cudaStream_t stream;
std::mt19937 rng(2816);

void set(AfKnob k, int v) { if (!af_set(k, v)) std::exit(2); }

std::vector<uint32_t> random_words(size_t n) {
    std::vector<uint32_t> out(n);
    for (auto& w : out) w = rng();
    return out;
}

std::vector<bf16> noise(size_t n) {
    std::normal_distribution<float> normal(0.f, 0.25f);
    std::vector<bf16> x(n);
    for (auto& v : x) v = __float2bfloat16(normal(rng));
    return x;
}

void run(int m, int n, int k, FitqCode code, bool add = false, bool replay = false) {
    LinearWeight w{};
    w.N = n;
    w.K = k;
    w.mode = WeightQuantMode::FITQ2;
    w.fitq_code = code;
    w.fitq_rot_out = 128;
    Buf<uint32_t> data(random_words(w.data_bytes() / 4));
    Buf<uint32_t> signs_in(random_words(k / 32)), signs_out(random_words(n / 32));
    std::vector<float> s(n);
    for (auto& v : s) v = (0.75f + 0.5f * (rng() % 1024) / 1024.f) * 0.022f / std::sqrt(float(k));
    Buf<float> scales(s);
    w.data = data.p;
    w.fitq_s_row = scales.p;
    w.fitq_sign_in = signs_in.p;
    w.fitq_sign_out = signs_out.p;
    Buf<bf16> x(noise(m * k)), y(m * n);
    const auto seed = noise(m * n);
    auto compute = [&] {
        launch_fitq_linear(x.p, w, y.p, nullptr, 0, m, add, stream);
    };
    auto sample = [&](bool enabled, bool decode) {
        set(AfKnob::AF_FITQ_SK2, enabled);
        AfDecodeDispatch scope(decode);
        y.put(seed);
        compute();
        CK(cudaStreamSynchronize(stream));
        return y.get();
    };
    auto ref = sample(false, true);
    auto prompt = sample(true, false);
    auto test = sample(true, true);
    const int before = af_decode_n128_splits(n, k, m, false);
    const int after = af_decode_n128_splits(n, k, m, true);
    size_t bad = 0, delta = 0;
    double sum = 0, diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        bad += bits(ref[i]) != bits(prompt[i]);
        delta += bits(ref[i]) != bits(test[i]);
        const double a = __bfloat162float(ref[i]), b = __bfloat162float(test[i]);
        bad += !std::isfinite(a) || !std::isfinite(b);
        sum += a * a;
        diff += (b - a) * (b - a);
    }
    // A different split changes FP32 grouping before BF16. Identity is
    // required on every geometry with the same dispatch and every prompt.
    const double rel = std::sqrt(diff / sum);
    bad += !(sum > 0 && rel <= .002);
    if (before == after) bad += delta;
    if (replay) {
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        {
            AfDecodeDispatch scope(true);
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            compute();
            CK(cudaStreamEndCapture(stream, &graph));
        }
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int i = 0; i < 3; ++i) {
            y.put(seed);
            CK(cudaGraphLaunch(exec, stream));
            CK(cudaStreamSynchronize(stream));
            auto out = y.get();
            for (size_t j = 0; j < y.n; ++j) bad += bits(test[j]) != bits(out[j]);
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
    }
    bad += data.guard() + signs_in.guard() + signs_out.guard() + scales.guard() + x.guard() + y.guard();
    std::printf("M=%d N=%d K=%d code=%d add=%d sk=%d->%d delta=%zu/%zu rel=%.8g\n",
                m, n, k, int(code), add, before, after, delta, y.n, rel);
    check(0, "N128 + prompt + guards" + std::string(replay ? " + replay" : ""), bad);
}
} // namespace

int main(int argc, char** argv) {
    bool wide = argc == 2 && std::string(argv[1]) == "--wide";
    if ((!wide && argc != 1) || af(AF_FITQ_SK2)) return 2;
    set(AfKnob::AF_FITQ_WS_LAZY, 1);
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    run(8, 2816, 768, FitqCode::FQ5);
    run(9, 2048, 768, FitqCode::FQ5);
    run(9, 2176, 768, FitqCode::FQ5, false, true);
    run(16, 2816, 640, FitqCode::FQ5);
    run(12, 2816, 1024, FitqCode::FQ3P5);
    run(16, 3584, 1536, FitqCode::FQ5, true, true);
    run(17, 4096, 768, FitqCode::FQ6);
    run(32, 4224, 768, FitqCode::FQ5, true);
    if (wide) {
        run(9, 2816, 5632, FitqCode::FQ5, false, true);
        run(16, 3584, 5632, FitqCode::FQ5, true);
        run(32, 2816, 5632, FitqCode::FQ6);
    }
    CK(cudaStreamDestroy(stream));
    return finish();
}
