// Compare the real dequantize + unrotate kernels with the BF16 digest
// produced independently by tests/test_af_pca.py on the same fixture.
#include "seq_test_util.h"

using namespace nc;
using namespace seqtest;

int main() {
    constexpr int N = 256, K = 128, WORDS = 48;
    std::vector<uint32_t> host((N / 16) * (K / 16) * WORDS);
    for (int n = 0; n < N / 16; ++n) {
        for (int k = 0; k < K / 16; ++k) {
            for (int w = 0; w < WORDS; ++w) {
                // The loader transposes safetensors [K/16,N/16,48] into [N/16,K/16,48].
                const uint32_t i = (k * (N / 16) + n) * WORDS + w;
                host[(n * (K / 16) + k) * WORDS + w] = ((i + 17u) * 0x9e3779b9u) ^ (i << 11);
            }
        }
    }
    std::vector<float> scale(N);
    for (int i = 0; i < N; ++i) scale[i] = ((i % 13 + 1) / 1024.f) * 0.03549775481224060f;
    Buf<uint32_t> words(host), signs(std::vector<uint32_t>{0xf011203b, 0x3b49532a, 0x11233edc, 0xfeff5512});
    Buf<float> scales(scale);
    Buf<bf16> rows(N * K);
    LinearWeight w{};
    w.N = N;
    w.K = K;
    w.mode = WeightQuantMode::FITQ2;
    w.fitq_code = FitqCode::FQ6;
    w.fitq_rot_out = 1;
    w.data = words.p;
    w.fitq_sign_in = signs.p;
    w.fitq_s_row = scales.p;
    for (int step : {256, 128, 16}) {
        CK(cudaMemset(rows.p, 0x55, rows.n * sizeof(bf16)));
        for (int n = 0; n < N; n += step)
            launch_fitq_dequant_unrotate_rows(w, n, step, rows.p + n * K, nullptr);
        CK(cudaStreamSynchronize(nullptr));
        uint64_t hash = 14695981039346656037ULL;
        for (auto v : rows.get()) {
            hash = (hash ^ (bits(v) & 255u)) * 1099511628211ULL;
            hash = (hash ^ (bits(v) >> 8)) * 1099511628211ULL;
        }
        std::printf("step %d, BF16 digest %016llx\n", step, static_cast<unsigned long long>(hash));
        check(0, "PCA rows " + std::to_string(step), hash != 0x36966d325cee4c01ULL);
    }
    check(0, "FQ6 guards", rows.guard() + scales.guard() + words.guard() + signs.guard());
    return finish();
}
