// The existing two-launch sequence trunk is the oracle. No checkpoint,
// fabric or engine setup is needed for this single-rank projection test.
#include "af_knobs.h"
#include "af_shared16.cuh"
#include "seq_test_util.h"

using namespace nc;
using namespace seqtest;
namespace {
cudaStream_t stream, producer;
cudaEvent_t ready;

void set(AfKnob k, int v) { if (!af_set(k, v)) std::exit(2); }

struct Projection {
    LinearWeight w{};
    Buf<uint32_t> data, in, out;
    Buf<float> scales;
    Buf<uint4> packed;
    static size_t words(int n, int k, FitqCode c) {
        LinearWeight v{};
        v.N = n; v.K = k; v.mode = WeightQuantMode::FITQ2; v.fitq_code = c;
        return v.data_bytes()/4;
    }
    Projection(int n, int k, FitqCode code, int seed, bool half)
        : data(rnd32(words(n, k, code), seed)), in(rnd32(k/32, seed+1)), out(rnd32(n/32, seed+2)),
          scales(std::vector<float>(n, .016f / std::sqrt(float(k)))), packed(size_t(n)*k/(half ? 32 : 16)) {
        w.mode = WeightQuantMode::FITQ2; w.fitq_code = code; w.fitq_rot_out = 128;
        w.N = n; w.K = k; w.data = data.p; w.fitq_sign_in = in.p; w.fitq_sign_out = out.p; w.fitq_s_row = scales.p;
    }
    size_t guard() const { return data.guard() + in.guard() + out.guard() + scales.guard() + packed.guard(); }
};

void exercise(int m, int d, int h, int l, int rank, FitqCode s, FitqCode r, bool strict) {
    set(AfKnob::AF_STRICT_SUMS, strict);
    Projection w1(h, d, FitqCode::FQ5, 5, false), w2(d, h, s, 13, false), up(d, l, r, 23, true);
    const int k = l/2, off = rank*k;
    const auto x = rnd32(size_t(m)*d/4, 19);
    Buf<uint32_t> q(x);
    Buf<float> sc(std::vector<float>(size_t(m)*d/128, .007f)), sums(std::vector<float>(m, .125f));
    Buf<bf16> norm(rnd16(l, 97, .2f, .9f)), src(rnd16(size_t(m)*l, 51)), latent(size_t(m)*l), y(size_t(m)*d);
    CK(cudaStreamSynchronize(nullptr));
    launch_fitq_expand_optc_s8(w1.w, w1.packed, stream);
    launch_fitq_expand_optc_s8(w2.w, w2.packed, stream);
    launch_fitq_expand_optc_s8_kslice(up.w, up.packed, off, k, stream);
    w1.w.fitq_optc_shadow = w1.packed.p;
    w2.w.fitq_optc_shadow = w2.packed.p;
    const AfShared16 a{latent, norm, 1e-5f, up.w, up.packed, off, k, ready};
    auto run = [&](const LinearWeight& b, const AfShared16& z, int rows) {
        return af_shared16_prefill(q, sc, sums, w1.w, b, y, rows, 5.f, stream, z);
    };
    size_t bad = 0;
    set(AfKnob::AF_SHARED16_COMBINE, 0);
    bad += run(w2.w, a, m);
    launch_fitq_ffn_pair_a8_prefill(q, sc, sums, w1.w, w2.w, y, m, 5.f, stream);
    CK(cudaStreamSynchronize(stream));
    const auto shared = y.get();
    launch_fitq_rmsnorm_linear_kslice_accum(src, norm, a.eps, up.w, up.packed, y, m, off, k, stream, true);
    CK(cudaStreamSynchronize(stream));
    const auto ref = y.get();
    bad += hash_of(ref) == hash_of(shared);
    for (auto value : ref) bad += !std::isfinite(__bfloat162float(value));

    set(AfKnob::AF_SHARED16_COMBINE, 1);
    auto copy = w2.w; copy.fitq_optc_shadow = nullptr;
    bad += run(copy, a, m) + run(w2.w, a, 127);
    copy = w2.w; copy.fitq_code = FitqCode::FQ3P5;
    bad += run(copy, a, m);
    auto shifted = a; shifted.offset = 1;
    bad += run(w2.w, shifted, m);
    auto missing = a; missing.expanded = nullptr;
    bad += run(w2.w, missing, m);
    // The two streams share no implicit ordering. The combined arm must
    // observe the ready event or it will read poisoned latent rows.
    CK(cudaMemsetAsync(y, 0xff, y.n*2, stream));
    CK(cudaMemsetAsync(latent, 0xff, latent.n*2, producer));
    CK(cudaMemcpyAsync(latent, src, latent.n*2, cudaMemcpyDeviceToDevice, producer));
    CK(cudaEventRecord(ready, producer));
    bad += !run(w2.w, a, m);
    CK(cudaStreamSynchronize(stream));
    const auto got = y.get();
    size_t different = 0;
    for (size_t i = 0; i < got.size(); ++i) different += bits(ref[i]) != bits(got[i]);
    bad += different + w1.guard() + w2.guard() + up.guard() + q.guard() + sc.guard() + sums.guard() +
           norm.guard() + src.guard() + latent.guard() + y.guard();
    std::printf("M=%d D=%d H=%d L=%d rank=%d codes=%d/%d strict=%d different=%zu/%zu\n",
                m, d, h, l, rank, int(s), int(r), strict, different, got.size());
    check(0, "shared W2 and routed-up against serial BF16, event and guards", bad);
}
} // namespace

int main(int argc, char** argv) {
    const bool wide = argc == 2 && std::string(argv[1]) == "--wide";
    if ((!wide && argc != 1) || af(AF_SHARED16_COMBINE)) return 2;
    set(AfKnob::AF_FITQ_WS_LAZY, 1);
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    constexpr auto f5 = FitqCode::FQ5, f6 = FitqCode::FQ6;
    exercise(128, 128, 128, 256, 0, f5, f5, false);
    exercise(129, 384, 384, 512, 1, f5, f6, true);
    exercise(253, 384, 512, 768, 0, f6, f5, false);
    exercise(256, 256, 256, 512, 1, f6, f6, true);
    exercise(513, 512, 384, 768, 1, f5, f5, true);
    if (wide) {
        exercise(4097, 128, 128, 256, 1, f5, f5, true);
        exercise(128, 5632, 1792, 1536, 0, f5, f5, true);
        exercise(129, 5632, 1792, 1536, 1, f6, f5, true);
        // Checkpoint shared H=7168, TP2 shards W1 rows and W2 columns.
        exercise(128, 5632, 3584, 1536, 0, f5, f5, true);
        exercise(129, 5632, 3584, 1536, 1, f5, f5, true);
    }
    CK(cudaEventDestroy(ready));
    CK(cudaStreamDestroy(producer));
    CK(cudaStreamDestroy(stream));
    return finish();
}
