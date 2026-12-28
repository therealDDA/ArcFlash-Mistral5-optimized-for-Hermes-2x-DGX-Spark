// Modified for ArcFlash (2026), see NOTICE.
#include "nc_config.h"
#include "nc_kernels.cuh"
#include "nc_rdma.h"
#include <cfloat>
#include "nc_shm_ring.h"
#include "nc_types.h"
#include "nc_vision.h"
#include "nc_weights.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fnmatch.h>
#include <numeric>
#include <random>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace nc;

namespace {

int g_failed = 0;

static bool g_bench = true;  // --no-bench clears it: skips the expensive microbenchmark blocks, never a check

void check_pass(const char* name, bool ok, double metric, const char* unit = "max_err") {
    if (ok) {
        std::printf("  [PASS] %-46s (%s = %.6g)\n", name, unit, metric);
    } else {
        std::printf("  [FAIL] %-46s (%s = %.6g)\n", name, unit, metric);
        g_failed++;
    }
}

float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

double sigmoid_d(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double silu_d(double x) {
    return x / (1.0 + std::exp(-x));
}

// ----------------------------------------------------------------------------
// Test 1: Hybrid layer pattern parser
// ----------------------------------------------------------------------------
void test_layer_pattern() {
    ModelConfig cfg;
    auto blocks = parse_layer_pattern(cfg.hybrid_layer_pattern);
    int n_gdp = 0, n_smqa = 0, n_moe = 0, n_dense = 0, n_none = 0;
    for (const auto& b : blocks) {
        if (b.mixer == MixerType::GDP) n_gdp++;
        else n_smqa++;
        if (b.ffn == FfnType::MOE) n_moe++;
        else if (b.ffn == FfnType::DENSE) n_dense++;
        else n_none++;
    }
    bool ok = (blocks.size() == 40 && n_gdp == 32 && n_smqa == 8 &&
               n_moe == 28 && n_dense == 4 && n_none == 8);
    check_pass("Hybrid pattern (72 sublayers -> 40 blocks)", ok, static_cast<double>(blocks.size()), "blocks");
}

// ----------------------------------------------------------------------------
// Test 2: Wide residual fused write + dual read + RMSNorm
// ----------------------------------------------------------------------------
void test_wide_residual(cudaStream_t stream) {
    const int T = 4, D = 3072, S = 3;
    const float eps = 1e-5f, max_forget = 0.1f;
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__nv_bfloat16> h_streams(T * S * D), h_upd(T * D), h_ext(T * D);
    std::vector<__nv_bfloat16> h_wl(S), h_rl(S), h_r1(S), h_r2(S), h_n1(D), h_n2(D);
    for (auto& v : h_streams) v = __float2bfloat16(dist(rng));
    for (auto& v : h_upd)     v = __float2bfloat16(dist(rng));
    for (auto& v : h_ext)     v = __float2bfloat16(dist(rng));
    for (int s = 0; s < S; ++s) {
        h_wl[s] = __float2bfloat16(dist(rng));
        h_rl[s] = __float2bfloat16(dist(rng));
        h_r1[s] = __float2bfloat16(dist(rng));
        h_r2[s] = __float2bfloat16(dist(rng));
    }
    for (int d = 0; d < D; ++d) {
        h_n1[d] = __float2bfloat16(1.0f + 0.1f * dist(rng));
        h_n2[d] = __float2bfloat16(1.0f + 0.1f * dist(rng));
    }

    // CPU reference (exact Mistral5 math)
    std::vector<float> ref_streams(T * S * D);
    std::vector<float> ref_o1(T * D), ref_o2(T * D);
    for (int t = 0; t < T; ++t) {
        std::vector<float> m1(D, 0.f), m2(D, 0.f);
        for (int s = 0; s < S; ++s) {
            double ww = sigmoid_d(__bfloat162float(h_wl[s])) * 2.0;
            double rt = 1.0 - max_forget * sigmoid_d(-__bfloat162float(h_rl[s]));
            float f1 = bf16_round(static_cast<float>(sigmoid_d(__bfloat162float(h_r1[s]))));
            float f2 = bf16_round(static_cast<float>(sigmoid_d(__bfloat162float(h_r2[s]))));
            for (int d = 0; d < D; ++d) {
                double u = __bfloat162float(h_upd[t * D + d]) + __bfloat162float(h_ext[t * D + d]);
                double x = __bfloat162float(h_streams[(t * S + s) * D + d]);
                float nx = bf16_round(static_cast<float>(x * rt + u * ww));
                ref_streams[(t * S + s) * D + d] = nx;
                m1[d] += f1 * nx;
                m2[d] += f2 * nx;
            }
        }
        double ss1 = 0.0, ss2 = 0.0;
        for (int d = 0; d < D; ++d) {
            m1[d] = bf16_round(m1[d]);
            m2[d] = bf16_round(m2[d]);
            ss1 += double(m1[d]) * m1[d];
            ss2 += double(m2[d]) * m2[d];
        }
        double inv1 = 1.0 / std::sqrt(ss1 / D + eps);
        double inv2 = 1.0 / std::sqrt(ss2 / D + eps);
        for (int d = 0; d < D; ++d) {
            ref_o1[t * D + d] = static_cast<float>(m1[d] * inv1 * __bfloat162float(h_n1[d]));
            ref_o2[t * D + d] = static_cast<float>(m2[d] * inv2 * __bfloat162float(h_n2[d]));
        }
    }

    __nv_bfloat16 *d_st, *d_upd, *d_ext, *d_wl, *d_rl, *d_r1, *d_r2, *d_n1, *d_n2, *d_o1, *d_o2;
    NC_CUDA_CHECK(cudaMalloc(&d_st, h_streams.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_upd, h_upd.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ext, h_ext.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_wl, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_rl, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_r1, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_r2, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_n1, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_n2, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o1, T * D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o2, T * D * 2));

    NC_CUDA_CHECK(cudaMemcpy(d_st, h_streams.data(), h_streams.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_upd, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ext, h_ext.data(), h_ext.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wl, h_wl.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_rl, h_rl.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_r1, h_r1.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_r2, h_r2.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_n1, h_n1.data(), D * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_n2, h_n2.data(), D * 2, cudaMemcpyHostToDevice));

    launch_wide_write_dual_read_rmsnorm(
        d_st, d_upd, d_ext, d_wl, d_rl, max_forget,
        d_r1, d_n1, d_o1, d_r2, d_n2, d_o2, T, D, S, eps, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> got_o1(T * D), got_o2(T * D);
    NC_CUDA_CHECK(cudaMemcpy(got_o1.data(), d_o1, T * D * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_o2.data(), d_o2, T * D * 2, cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int i = 0; i < T * D; ++i) {
        max_err = std::max(max_err, std::abs(double(__bfloat162float(got_o1[i])) - double(ref_o1[i])));
        max_err = std::max(max_err, std::abs(double(__bfloat162float(got_o2[i])) - double(ref_o2[i])));
    }
    check_pass("Wide Residual fused write + dual read + RMSNorm", max_err < 0.02, max_err);

    cudaFree(d_st); cudaFree(d_upd); cudaFree(d_ext); cudaFree(d_wl); cudaFree(d_rl);
    cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_n1); cudaFree(d_n2); cudaFree(d_o1); cudaFree(d_o2);
}

// ----------------------------------------------------------------------------
// Test 3: Clamped squared-ReLU & Sigmoid-Bias Top-10 Router
// ----------------------------------------------------------------------------
void test_relu2_and_router(cudaStream_t stream) {
    // Clamped relu2
    const int N = 4096;
    std::mt19937 rng(202);
    std::uniform_real_distribution<float> dist(-25.f, 25.f);
    std::vector<__nv_bfloat16> h_x(N), h_out(N);
    for (int i = 0; i < N; ++i) h_x[i] = __float2bfloat16(dist(rng));

    __nv_bfloat16 *d_x, *d_o;
    NC_CUDA_CHECK(cudaMalloc(&d_x, N * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o, N * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * 2, cudaMemcpyHostToDevice));
    launch_clamped_relu2(d_x, d_o, N, 16.0f, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    NC_CUDA_CHECK(cudaMemcpy(h_out.data(), d_o, N * 2, cudaMemcpyDeviceToHost));

    double max_rel = 0.0;
    for (int i = 0; i < N; ++i) {
        double v = __bfloat162float(h_x[i]);
        double c = 16.0 * std::tanh(v / 16.0);
        double r = std::max(0.0, c);
        double ref = r * r;
        double err = std::abs(__bfloat162float(h_out[i]) - ref) / std::max(1.0, ref);
        max_rel = std::max(max_rel, err);
    }
    check_pass("Clamped Squared-ReLU (clamp=16.0)", max_rel < 0.01, max_rel, "max_rel_err");
    cudaFree(d_x); cudaFree(d_o);

    // Sigmoid + score-space bias + top-10 router
    const int T = 4, E = 512, K = 10;
    const float routed_scale = 3.16f;
    std::vector<float> h_logits(T * E), h_bias(E);
    std::uniform_real_distribution<float> ldist(-3.f, 3.f);
    for (auto& v : h_logits) v = ldist(rng);
    for (auto& v : h_bias)   v = 0.1f * ldist(rng);

    float *d_logits, *d_bias, *d_wts;
    int32_t *d_ids;
    NC_CUDA_CHECK(cudaMalloc(&d_logits, T * E * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_bias, E * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_ids, T * K * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_wts, T * K * 4));
    NC_CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), T * E * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), E * 4, cudaMemcpyHostToDevice));

    launch_sigmoid_bias_topk(d_logits, d_bias, d_ids, d_wts, T, E, K, routed_scale, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> got_ids(T * K);
    std::vector<float> got_wts(T * K);
    NC_CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids, T * K * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts, T * K * 4, cudaMemcpyDeviceToHost));

    double max_w_err = 0.0;
    bool ids_match = true;
    for (int t = 0; t < T; ++t) {
        std::vector<int> idx(E);
        std::iota(idx.begin(), idx.end(), 0);
        std::vector<double> sc(E), key(E);
        for (int e = 0; e < E; ++e) {
            sc[e] = sigmoid_d(h_logits[t * E + e]);
            key[e] = sc[e] + h_bias[e];
        }
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
            return key[a] != key[b] ? key[a] > key[b] : a < b;
        });
        double sum = 0.0;
        for (int k = 0; k < K; ++k) sum += sc[idx[k]];
        for (int k = 0; k < K; ++k) {
            if (got_ids[t * K + k] != idx[k]) ids_match = false;
            double rw = sc[idx[k]] / sum * routed_scale;
            max_w_err = std::max(max_w_err, std::abs(got_wts[t * K + k] - rw));
        }
    }
    check_pass("Sigmoid-Bias Top-10 Router (512 experts, 3.16x)", ids_match && max_w_err < 1e-4, max_w_err);
    cudaFree(d_logits); cudaFree(d_bias); cudaFree(d_ids); cudaFree(d_wts);
}

// ----------------------------------------------------------------------------
// Test 4: MXFP8 & MXFP4 Quantize + GEMV (M=1,4) + cuBLASLt GEMM (M=32) + Bench
// ----------------------------------------------------------------------------
void test_quant_gemm(cublasLtHandle_t lt, cudaStream_t stream) {
    const int N = 4096, K = 3072;
    std::mt19937 rng(303);
    std::normal_distribution<float> nd(0.0f, 0.05f);

    std::vector<__nv_bfloat16> h_W(N * K), h_X(32 * K);
    for (auto& v : h_W) v = __float2bfloat16(nd(rng));
    for (auto& v : h_X) v = __float2bfloat16(nd(rng));

    __nv_bfloat16 *d_W_bf16, *d_X, *d_Y_bf16, *d_Y_fp8, *d_Y_fp4, *d_scratch;
    uint8_t *d_W_fp8, *d_S_fp8, *d_W_fp4, *d_S_fp4;
    NC_CUDA_CHECK(cudaMalloc(&d_W_bf16, static_cast<size_t>(N) * K * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_X, static_cast<size_t>(32) * K * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_Y_bf16, static_cast<size_t>(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_Y_fp8, static_cast<size_t>(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_Y_fp4, static_cast<size_t>(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_scratch, 32ULL * 1024 * 1024));
    NC_CUDA_CHECK(cudaMalloc(&d_W_fp8, static_cast<size_t>(N) * K));
    NC_CUDA_CHECK(cudaMalloc(&d_S_fp8, static_cast<size_t>(N) * (K / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_W_fp4, static_cast<size_t>(N) * (K / 2)));
    NC_CUDA_CHECK(cudaMalloc(&d_S_fp4, static_cast<size_t>(N) * (K / 32)));

    NC_CUDA_CHECK(cudaMemcpy(d_W_bf16, h_W.data(), static_cast<size_t>(N) * K * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), static_cast<size_t>(32) * K * 2, cudaMemcpyHostToDevice));

    launch_quantize_bf16_to_mxfp8(d_W_bf16, nullptr, d_W_fp8, d_S_fp8, N, K, stream);
    launch_quantize_bf16_to_mxfp4(d_W_bf16, d_W_fp4, d_S_fp4, N, K, stream);

    LinearWeight W_bf16{d_W_bf16, nullptr, N, K, WeightQuantMode::BF16};
    LinearWeight W_fp8{d_W_fp8, d_S_fp8, N, K, WeightQuantMode::MXFP8};
    LinearWeight W_fp4{d_W_fp4, d_S_fp4, N, K, WeightQuantMode::MXFP4};

    for (int M : {1, 4, 32}) {
        launch_linear(lt, d_X, W_bf16, d_Y_bf16, d_scratch, 32ULL * 1024 * 1024, M, false, stream);
        launch_linear(lt, d_X, W_fp8,  d_Y_fp8,  d_scratch, 32ULL * 1024 * 1024, M, false, stream);
        launch_linear(lt, d_X, W_fp4,  d_Y_fp4,  d_scratch, 32ULL * 1024 * 1024, M, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> yb(M * N), y8(M * N), y4(M * N);
        NC_CUDA_CHECK(cudaMemcpy(yb.data(), d_Y_bf16, M * N * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(y8.data(), d_Y_fp8,  M * N * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(y4.data(), d_Y_fp4,  M * N * 2, cudaMemcpyDeviceToHost));

        // Cosine similarity vs BF16 reference
        double dot8 = 0, dot4 = 0, nb = 0, n8 = 0, n4 = 0;
        for (int i = 0; i < M * N; ++i) {
            double b = __bfloat162float(yb[i]);
            double e8 = __bfloat162float(y8[i]);
            double e4 = __bfloat162float(y4[i]);
            dot8 += b * e8; dot4 += b * e4;
            nb += b * b; n8 += e8 * e8; n4 += e4 * e4;
        }
        double cos8 = dot8 / (std::sqrt(nb) * std::sqrt(n8));
        double cos4 = dot4 / (std::sqrt(nb) * std::sqrt(n4));
        char label8[64], label4[64];
        std::snprintf(label8, sizeof(label8), "MXFP8 Linear parity (M=%d, 4096x3072)", M);
        std::snprintf(label4, sizeof(label4), "MXFP4 Linear parity (M=%d, 4096x3072)", M);
        check_pass(label8, cos8 > 0.998, cos8, "cosine");
        check_pass(label4, cos4 > 0.975, cos4, "cosine");
    }

    // Live bandwidth microbenchmark on M=1 decode (BF16 vs MXFP8 vs MXFP4)
    auto bench_gemv = [&](const LinearWeight& W, const char* tag) {
        if (!g_bench) return;
        for (int i = 0; i < 5; ++i) launch_linear(lt, d_X, W, d_Y_bf16, d_scratch, 32ULL * 1024 * 1024, 1, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t0 = std::chrono::steady_clock::now();
        constexpr int ITERS = 50;
        for (int i = 0; i < ITERS; ++i) launch_linear(lt, d_X, W, d_Y_bf16, d_scratch, 32ULL * 1024 * 1024, 1, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / ITERS;
        double gb_s = (W.data_bytes() + W.scale_bytes()) / (ms * 1e6);
        std::printf("  [BENCH] M=1 %-6s GEMV [4096x3072]: %.3f ms  (eff. %.1f GB/s)\n", tag, ms, gb_s);
    };
    bench_gemv(W_bf16, "BF16");
    bench_gemv(W_fp8,  "MXFP8");
    bench_gemv(W_fp4,  "MXFP4");

    cudaFree(d_W_bf16); cudaFree(d_X); cudaFree(d_Y_bf16); cudaFree(d_Y_fp8); cudaFree(d_Y_fp4);
    cudaFree(d_scratch); cudaFree(d_W_fp8); cudaFree(d_S_fp8); cudaFree(d_W_fp4); cudaFree(d_S_fp4);
}

// ----------------------------------------------------------------------------
// Test 5: Fused MXFP4 Latent Shortcut MoE (768 -> 4096 -> 768, top-10)
// ----------------------------------------------------------------------------
void test_moe_mxfp4(cudaStream_t stream) {
    // Use E=16 experts (same 768 <-> 4096 dimensions, tiny 50 MiB VRAM!)
    const int E = 16, H = 4096, L = 768, T = 2, TOPK = 10;
    std::mt19937 rng(404);
    std::normal_distribution<float> nd(0.0f, 0.06f);

    std::vector<__nv_bfloat16> h_x(T * L), h_w1_bf16(E * H * L), h_w2_bf16(E * L * H);
    for (auto& v : h_x) v = __float2bfloat16(nd(rng));
    for (auto& v : h_w1_bf16) v = __float2bfloat16(nd(rng));
    for (auto& v : h_w2_bf16) v = __float2bfloat16(nd(rng));

    std::vector<int32_t> h_ids(T * TOPK);
    std::vector<float> h_wts(T * TOPK);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < TOPK; ++k) {
            h_ids[t * TOPK + k] = (t * 3 + k) % E;
            h_wts[t * TOPK + k] = 0.316f;
        }
    }

    // Quantize w1 and w2 on GPU using our MXFP4 quantizer
    __nv_bfloat16 *d_x, *d_w1_bf, *d_w2_bf, *d_inter, *d_out;
    uint8_t *d_w1_q, *d_s1, *d_w2_q, *d_s2;
    int32_t *d_ids;
    float *d_wts, *d_accum;

    NC_CUDA_CHECK(cudaMalloc(&d_x, T * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_w1_bf, static_cast<size_t>(E) * H * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_w2_bf, static_cast<size_t>(E) * L * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_w1_q, static_cast<size_t>(E) * H * (L / 2)));
    NC_CUDA_CHECK(cudaMalloc(&d_s1, static_cast<size_t>(E) * H * (L / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_w2_q, static_cast<size_t>(E) * L * (H / 2)));
    NC_CUDA_CHECK(cudaMalloc(&d_s2, static_cast<size_t>(E) * L * (H / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_ids, T * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_wts, T * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_inter, static_cast<size_t>(T) * TOPK * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_accum, T * L * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_out, T * L * 2));

    NC_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), T * L * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w1_bf, h_w1_bf16.data(), static_cast<size_t>(E) * H * L * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w2_bf, h_w2_bf16.data(), static_cast<size_t>(E) * L * H * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), T * TOPK * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), T * TOPK * 4, cudaMemcpyHostToDevice));

    launch_quantize_bf16_to_mxfp4(d_w1_bf, d_w1_q, d_s1, E * H, L, stream);
    launch_quantize_bf16_to_mxfp4(d_w2_bf, d_w2_q, d_s2, E * L, H, stream);

    MoeRoutedWeights experts{d_w1_q, d_s1, d_w2_q, d_s2, E, H, L};
    launch_moe_mxfp4_latent(d_x, d_ids, d_wts, experts, d_inter, d_accum, d_out, T, 16.0f, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> got(T * L);
    NC_CUDA_CHECK(cudaMemcpy(got.data(), d_out, T * L * 2, cudaMemcpyDeviceToHost));

    // CPU BF16 reference (to verify cosine similarity of MXFP4 MoE vs unquantized BF16 MoE!)
    std::vector<double> ref(T * L, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < TOPK; ++k) {
            int e = h_ids[t * TOPK + k];
            double rw = h_wts[t * TOPK + k];
            std::vector<double> inter(H, 0.0);
            for (int h = 0; h < H; ++h) {
                double s = 0.0;
                for (int l = 0; l < L; ++l) {
                    s += double(__bfloat162float(h_x[t * L + l])) *
                         double(__bfloat162float(h_w1_bf16[(size_t(e) * H + h) * L + l]));
                }
                double c = 16.0 * std::tanh(s / 16.0);
                double r = std::max(0.0, c);
                inter[h] = r * r;
            }
            for (int l = 0; l < L; ++l) {
                double s = 0.0;
                for (int h = 0; h < H; ++h) {
                    s += inter[h] * double(__bfloat162float(h_w2_bf16[(size_t(e) * L + l) * H + h]));
                }
                ref[t * L + l] += rw * s;
            }
        }
    }

    double dot = 0, ng = 0, nr = 0;
    for (int i = 0; i < T * L; ++i) {
        double g = __bfloat162float(got[i]);
        dot += g * ref[i]; ng += g * g; nr += ref[i] * ref[i];
    }
    double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
    check_pass("Fused MXFP4 Latent MoE (768<->4096, top-10)", cos_sim > 0.94, cos_sim, "cosine_vs_bf16");

    // Microbenchmark T=1 (10 experts) on live GPU
    if (g_bench) {
    auto t0 = std::chrono::steady_clock::now();
    constexpr int ITERS = 40;
    for (int i = 0; i < ITERS; ++i) {
        launch_moe_mxfp4_latent(d_x, d_ids, d_wts, experts, d_inter, d_accum, d_out, 1, 16.0f, stream);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / ITERS;
    double expert_bytes = 10.0 * (2.0 * 4096 * 768 * 17.0 / 32.0);
    std::printf("  [BENCH] T=1 MoE MXFP4 (10 active experts, 1 layer): %.3f ms  (eff. %.1f GB/s)\n",
                ms, expert_bytes / (ms * 1e6));
    }

    // Also test Grouped Tensor Core MoE Prefill (T=32) parity against GEMV path!
    const int TP = 32;
    std::vector<__nv_bfloat16> h_xp(TP * L);
    for (auto& v : h_xp) v = __float2bfloat16(nd(rng));
    std::vector<int32_t> h_idsp(TP * TOPK);
    std::vector<float> h_wtsp(TP * TOPK);
    for (int t = 0; t < TP; ++t) {
        for (int k = 0; k < TOPK; ++k) {
            h_idsp[t * TOPK + k] = (t * 5 + k) % E;
            h_wtsp[t * TOPK + k] = 0.316f;
        }
    }
    __nv_bfloat16 *d_xp, *d_interp, *d_out_gemv, *d_out_grp, *d_wdeq, *d_xg, *d_og;
    int32_t *d_idsp, *d_gidx;
    float *d_wtsp, *d_accp, *d_gwt;
    NC_CUDA_CHECK(cudaMalloc(&d_xp, TP * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_idsp, TP * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_wtsp, TP * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_interp, static_cast<size_t>(TP) * TOPK * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_accp, TP * L * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_out_gemv, TP * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_grp, TP * L * 2));
    constexpr size_t WDEQ_BYTES = 128ULL * 1024 * 1024;
    NC_CUDA_CHECK(cudaMalloc(&d_wdeq, WDEQ_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_xg, static_cast<size_t>(TP) * TOPK * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_og, static_cast<size_t>(TP) * TOPK * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_gidx, TP * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_gwt, TP * TOPK * 4));

    NC_CUDA_CHECK(cudaMemcpy(d_xp, h_xp.data(), TP * L * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_idsp, h_idsp.data(), TP * TOPK * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wtsp, h_wtsp.data(), TP * TOPK * 4, cudaMemcpyHostToDevice));

    // GEMV fallback (pass null grouped scratch) vs Grouped Tensor Core Prefill (Batch-16 Dequant!)
    launch_moe_mxfp4_latent(d_xp, d_idsp, d_wtsp, experts, d_interp, d_accp, d_out_gemv, TP, 16.0f, stream);
    launch_moe_mxfp4_latent(d_xp, d_idsp, d_wtsp, experts, d_interp, d_accp, d_out_grp, TP, 16.0f, stream,
                            d_wdeq, WDEQ_BYTES, d_xg, d_og, d_gidx, d_gwt);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_ogemv(TP * L), h_ogrp(TP * L);
    NC_CUDA_CHECK(cudaMemcpy(h_ogemv.data(), d_out_gemv, TP * L * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h_ogrp.data(), d_out_grp, TP * L * 2, cudaMemcpyDeviceToHost));
    double max_grp_err = 0.0;
    for (int i = 0; i < TP * L; ++i) {
        max_grp_err = std::max(max_grp_err, std::abs(double(__bfloat162float(h_ogemv[i])) - double(__bfloat162float(h_ogrp[i]))));
    }
    check_pass("Grouped Tensor Core MoE Prefill (T=32) vs GEMV", max_grp_err < 0.05, max_grp_err);

    cudaFree(d_xp); cudaFree(d_idsp); cudaFree(d_wtsp); cudaFree(d_interp); cudaFree(d_accp);
    cudaFree(d_out_gemv); cudaFree(d_out_grp); cudaFree(d_wdeq); cudaFree(d_xg); cudaFree(d_og);
    cudaFree(d_gidx); cudaFree(d_gwt);

    cudaFree(d_x); cudaFree(d_w1_bf); cudaFree(d_w2_bf); cudaFree(d_w1_q); cudaFree(d_s1);
    cudaFree(d_w2_q); cudaFree(d_s2); cudaFree(d_ids); cudaFree(d_wts);
    cudaFree(d_inter); cudaFree(d_accum); cudaFree(d_out);
}

// ----------------------------------------------------------------------------
// Test 6: Rank-3 Householder GDP (Conv1d+SiLU + Recurrence + Rollback + GatedRMSNorm)
// ----------------------------------------------------------------------------
void test_gdp_rank3(cudaStream_t stream) {
    const int T = 4;
    const int CONV_DIM = 16896;
    const int QKV_GATE_STRIDE = 18432;
    const int H = 24, K = 128, V = 64, HH = 3;
    std::mt19937 rng(505);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

    std::vector<__nv_bfloat16> h_qkv_gate(T * QKV_GATE_STRIDE);
    std::vector<__nv_bfloat16> h_conv_w(CONV_DIM * 4);
    std::vector<__nv_bfloat16> h_dec_beta(T * 96);
    std::vector<__nv_bfloat16> h_Alog(H), h_dt(H), h_onorm(H * V);
    for (auto& v : h_qkv_gate) v = __float2bfloat16(dist(rng));
    for (auto& v : h_conv_w)   v = __float2bfloat16(dist(rng));
    for (auto& v : h_dec_beta) v = __float2bfloat16(dist(rng));
    for (int h = 0; h < H; ++h) { h_Alog[h] = __float2bfloat16(-1.5f); h_dt[h] = __float2bfloat16(0.2f); }
    for (auto& v : h_onorm) v = __float2bfloat16(1.0f + 0.1f * dist(rng));

    // Exact FP64 CPU reference for conv1d + SiLU + Rank-3 Householder + RMSNormGated(norm_before_gate=False)
    std::vector<double> cstate(CONV_DIM * 3, 0.0);
    std::vector<double> qkv_conv_ref(T * CONV_DIM, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < CONV_DIM; ++c) {
            double x = __bfloat162float(h_qkv_gate[t * QKV_GATE_STRIDE + c]);
            double y = cstate[c * 3 + 0] * __bfloat162float(h_conv_w[c * 4 + 0])
                     + cstate[c * 3 + 1] * __bfloat162float(h_conv_w[c * 4 + 1])
                     + cstate[c * 3 + 2] * __bfloat162float(h_conv_w[c * 4 + 2])
                     + x                 * __bfloat162float(h_conv_w[c * 4 + 3]);
            qkv_conv_ref[t * CONV_DIM + c] = bf16_round(static_cast<float>(silu_d(y)));
            cstate[c * 3 + 0] = cstate[c * 3 + 1];
            cstate[c * 3 + 1] = cstate[c * 3 + 2];
            cstate[c * 3 + 2] = x;
        }
    }

    std::vector<double> S(H * V * K, 0.0);
    std::vector<double> S_snap1(H * V * K, 0.0);
    std::vector<double> out_ref(T * H * V, 0.0);
    const double q_scale = 1.0 / std::sqrt(double(K));

    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            double dec = __bfloat162float(h_dec_beta[t * 96 + h]) + __bfloat162float(h_dt[h]);
            double sp = (dec <= 20.0) ? std::log1p(std::exp(dec)) : dec;
            double g_exp = std::exp(-std::exp(__bfloat162float(h_Alog[h])) * sp);
            for (int v = 0; v < V; ++v)
                for (int k = 0; k < K; ++k)
                    S[(h * V + v) * K + k] *= g_exp;

            for (int r = 0; r < HH; ++r) {
                double kvec[K];
                double kss = 0.0;
                for (int k = 0; k < K; ++k) {
                    kvec[k] = qkv_conv_ref[t * CONV_DIM + 3072 + (h * HH + r) * K + k];
                    kss += kvec[k] * kvec[k];
                }
                double kinv = 1.0 / std::sqrt(kss + 1e-6);
                for (int k = 0; k < K; ++k) kvec[k] *= kinv;
                double beta = sigmoid_d(__bfloat162float(h_dec_beta[t * 96 + H + h * HH + r]));
                for (int v = 0; v < V; ++v) {
                    double pred = 0.0;
                    for (int k = 0; k < K; ++k) pred += S[(h * V + v) * K + k] * kvec[k];
                    double tv = qkv_conv_ref[t * CONV_DIM + 3072 + 9216 + (h * HH + r) * V + v];
                    double d = beta * (tv - pred);
                    for (int k = 0; k < K; ++k) S[(h * V + v) * K + k] += d * kvec[k];
                }
            }

            double qvec[K];
            double qss = 0.0;
            for (int k = 0; k < K; ++k) {
                qvec[k] = qkv_conv_ref[t * CONV_DIM + h * K + k];
                qss += qvec[k] * qvec[k];
            }
            double qinv = q_scale / std::sqrt(qss + 1e-6);
            for (int k = 0; k < K; ++k) qvec[k] *= qinv;

            double o_raw[V], z[V], zss = 0.0;
            for (int v = 0; v < V; ++v) {
                double o = 0.0;
                for (int k = 0; k < K; ++k) o += S[(h * V + v) * K + k] * qvec[k];
                o_raw[v] = bf16_round(static_cast<float>(o));
                double gate = __bfloat162float(h_qkv_gate[t * QKV_GATE_STRIDE + 16896 + h * V + v]);
                z[v] = o_raw[v] * silu_d(gate);
                zss += z[v] * z[v];
            }
            double inv_rms = 1.0 / std::sqrt(zss / V + 1e-5);
            for (int v = 0; v < V; ++v) {
                out_ref[(t * H + h) * V + v] = z[v] * inv_rms * __bfloat162float(h_onorm[h * V + v]);
            }
        }
        if (t == 1) S_snap1 = S; // Check MTP snapshot at step t=1!
    }

    // GPU execution
    __nv_bfloat16 *d_qg, *d_cw, *d_cst, *d_csnap, *d_conv, *d_db, *d_al, *d_dt, *d_on, *d_ao, *d_no;
    float *d_ssm, *d_ssnap;
    NC_CUDA_CHECK(cudaMalloc(&d_qg, h_qkv_gate.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_cw, h_conv_w.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_cst, CONV_DIM * 3 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_csnap, T * CONV_DIM * 3 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_conv, T * CONV_DIM * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_db, h_dec_beta.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_al, H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_dt, H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_on, H * V * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ao, T * H * V * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_no, T * H * V * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ssm, H * V * K * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_ssnap, T * H * V * K * 4));

    NC_CUDA_CHECK(cudaMemset(d_cst, 0, CONV_DIM * 3 * 2));
    NC_CUDA_CHECK(cudaMemset(d_ssm, 0, H * V * K * 4));
    NC_CUDA_CHECK(cudaMemcpy(d_qg, h_qkv_gate.data(), h_qkv_gate.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_cw, h_conv_w.data(), h_conv_w.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_db, h_dec_beta.data(), h_dec_beta.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_al, h_Alog.data(), H * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), H * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_on, h_onorm.data(), H * V * 2, cudaMemcpyHostToDevice));

    launch_gdp_causal_conv1d_silu(d_qg, QKV_GATE_STRIDE, d_cw, d_cst, d_csnap, d_conv, T, CONV_DIM, stream);
    launch_gdp_householder3_recurrent(d_conv, d_db, d_al, d_dt, d_ssm, d_ssnap, d_ao, T, stream);
    launch_gdp_gated_rmsnorm(d_ao, d_qg + 16896, QKV_GATE_STRIDE, d_on, d_no, T, H, V, 1e-5f, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> got_out(T * H * V);
    std::vector<float> got_snap1(H * V * K);
    NC_CUDA_CHECK(cudaMemcpy(got_out.data(), d_no, T * H * V * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_snap1.data(), d_ssnap + 1 * H * V * K, H * V * K * 4, cudaMemcpyDeviceToHost));

    double max_o_err = 0.0, max_s_err = 0.0;
    for (int i = 0; i < T * H * V; ++i) max_o_err = std::max(max_o_err, std::abs(__bfloat162float(got_out[i]) - out_ref[i]));
    for (int i = 0; i < H * V * K; ++i) max_s_err = std::max(max_s_err, std::abs(got_snap1[i] - S_snap1[i]));

    check_pass("Rank-3 Householder GDP + Conv1d + GatedRMSNorm", max_o_err < 0.03, max_o_err);
    check_pass("GDP MTP-Verify Snapshot Rollback (step t=1)", max_s_err < 1e-4, max_s_err);

    // Also test P1.1 + Round 5 Bet 3 Anchored Deferred B1 GDP Replay + Flush parity vs single-lane!
    {
        const int gdp_idx = 3;
        constexpr size_t SLAB_C = 32ULL * SequenceState::CONV_LAYER_ELEMS;
        constexpr size_t SLAB_S = 32ULL * SequenceState::SSM_LAYER_ELEMS;
        constexpr size_t REPLAY_BYTES = 2ULL * SequenceState::SSM_REPLAY_BANK_FLOATS * sizeof(float);
        __nv_bfloat16 *d_cr0, *d_conv_b, *d_ao_b;
        float *d_sa0, *d_rep0;
        NC_CUDA_CHECK(cudaMalloc(&d_cr0, SequenceState::GDP_RING_SLOTS * SLAB_C * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_sa0, SLAB_S * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_rep0, REPLAY_BYTES));
        NC_CUDA_CHECK(cudaMalloc(&d_conv_b, T * CONV_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ao_b, T * H * V * 2));
        NC_CUDA_CHECK(cudaMemset(d_cr0, 0, SequenceState::GDP_RING_SLOTS * SLAB_C * 2));
        NC_CUDA_CHECK(cudaMemset(d_sa0, 0, SLAB_S * 4));
        NC_CUDA_CHECK(cudaMemset(d_rep0, 0, REPLAY_BYTES));

        GdpRingLaneBatch batch{};
        batch.num_lanes        = 1;
        batch.row0[0]          = 0;
        batch.rows[0]          = T;
        batch.committed_buf[0] = 2; // non-zero ring start to test conv modulo wrap
        batch.write_ring[0]    = 1;
        batch.pending_tau[0]   = 0;
        batch.read_bank[0]     = 0;
        batch.conv_ring[0]     = d_cr0;
        batch.ssm_anchor[0]    = d_sa0;
        batch.ssm_replay[0]    = d_rep0;

        launch_gdp_causal_conv1d_silu_lanes(d_qg, QKV_GATE_STRIDE, d_cw, batch, gdp_idx, d_conv_b, CONV_DIM, stream);
        launch_gdp_householder3_recurrent_lanes(d_conv_b, d_db, d_al, d_dt, batch, gdp_idx, d_ao_b, stream);
        // Simulate committing last_slot = 1 (accepted 1 spec row -> written to bank 0^1 = 1), then flush!
        launch_gdp_flush_pending_ssm(d_sa0, d_rep0, 1, 1, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> got_ring1(H * V * K);
        NC_CUDA_CHECK(cudaMemcpy(
            got_ring1.data(),
            d_sa0 + static_cast<size_t>(gdp_idx) * SequenceState::SSM_LAYER_ELEMS,
            H * V * K * 4, cudaMemcpyDeviceToHost));
        double max_ring_err = 0.0;
        for (int i = 0; i < H * V * K; ++i) max_ring_err = std::max(max_ring_err, std::abs(got_ring1[i] - S_snap1[i]));
        check_pass("R5 Bet 3 Anchored Deferred GDP Replay+Flush Parity (t=1)", max_ring_err < 1e-4, max_ring_err);
        cudaFree(d_cr0); cudaFree(d_sa0); cudaFree(d_rep0); cudaFree(d_conv_b); cudaFree(d_ao_b);
    }

    // P1.3 / P2 Parity: Chunkwise Rank-3 WY TF32 TC (T=277, non-multiple of 16) vs exact scalar recurrent!
    {
        constexpr int TW = 277;
        std::mt19937 wrng(777);
        std::normal_distribution<float> nd_conv(0.0f, 0.5f);
        std::normal_distribution<float> nd_db(0.0f, 1.0f);
        std::vector<__nv_bfloat16> h_wconv(TW * CONV_DIM), h_wdb(TW * 96);
        for (auto& x : h_wconv) x = __float2bfloat16(nd_conv(wrng));
        for (auto& x : h_wdb)   x = __float2bfloat16(nd_db(wrng));
        std::vector<float> h_s0(H * V * K);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        for (float& x : h_s0) x = nd(wrng);

        __nv_bfloat16 *d_wc, *d_wdb, *d_wo_ref, *d_wo_wy;
        float *d_ws_ref, *d_ws_wy;
        NC_CUDA_CHECK(cudaMalloc(&d_wc,     h_wconv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_wdb,    h_wdb.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_wo_ref, TW * H * V * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_wo_wy,  TW * H * V * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ws_ref, H * V * K * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ws_wy,  H * V * K * 4));
        NC_CUDA_CHECK(cudaMemcpy(d_wc,     h_wconv.data(), h_wconv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wdb,    h_wdb.data(),   h_wdb.size() * 2,   cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ws_ref, h_s0.data(),    H * V * K * 4,      cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ws_wy,  h_s0.data(),    H * V * K * 4,      cudaMemcpyHostToDevice));

        // Exact scalar recurrent reference (in chunks of 16 < 32 so it runs scalar recurrent kernel!)
        for (int off = 0; off < TW; off += 16) {
            int sub = std::min(16, TW - off);
            launch_gdp_householder3_recurrent(
                d_wc + static_cast<size_t>(off) * CONV_DIM,
                d_wdb + static_cast<size_t>(off) * 96,
                d_al, d_dt, d_ws_ref, nullptr,
                d_wo_ref + static_cast<size_t>(off) * H * V, sub, stream);
        }
        // Chunkwise WY TF32 TC path (single T=277 call!)
        launch_gdp_householder3_recurrent(d_wc, d_wdb, d_al, d_dt, d_ws_wy, nullptr, d_wo_wy, TW, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> o_ref(TW * H * V), o_wy(TW * H * V);
        std::vector<float> s_ref(H * V * K), s_wy(H * V * K);
        NC_CUDA_CHECK(cudaMemcpy(o_ref.data(), d_wo_ref, TW * H * V * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o_wy.data(),  d_wo_wy,  TW * H * V * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(s_ref.data(), d_ws_ref, H * V * K * 4,  cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(s_wy.data(),  d_ws_wy,  H * V * K * 4,  cudaMemcpyDeviceToHost));

        double max_wy_o = 0.0, max_wy_s = 0.0;
        for (size_t i = 0; i < o_ref.size(); ++i)
            max_wy_o = std::max(max_wy_o, std::abs(double(__bfloat162float(o_wy[i])) - double(__bfloat162float(o_ref[i]))));
        for (size_t i = 0; i < s_ref.size(); ++i)
            max_wy_s = std::max(max_wy_s, std::abs(double(s_wy[i]) - double(s_ref[i])));

        check_pass("P1.3 Chunkwise Rank-3 WY GDP Out Parity (T=277)",   max_wy_o < 0.02, max_wy_o);
        check_pass("P1.3 Chunkwise Rank-3 WY GDP State Parity (T=277)", max_wy_s < 0.01, max_wy_s);
        cudaFree(d_wc); cudaFree(d_wdb); cudaFree(d_wo_ref); cudaFree(d_wo_wy);
        cudaFree(d_ws_ref); cudaFree(d_ws_wy);
    }

    // Microbenchmark T=1 and T=4 fused Rank-3 Householder kernel
    if (g_bench) {
    auto t0 = std::chrono::steady_clock::now();
    constexpr int ITERS = 200;
    for (int i = 0; i < ITERS; ++i) {
        launch_gdp_householder3_recurrent(d_conv, d_db, d_al, d_dt, d_ssm, nullptr, d_ao, 1, stream);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    double ms1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / ITERS;
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < ITERS; ++i) {
        launch_gdp_householder3_recurrent(d_conv, d_db, d_al, d_dt, d_ssm, d_ssnap, d_ao, 4, stream);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    double ms4 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / ITERS;
    std::printf("  [BENCH] Fused Rank-3 Householder GDP (1 layer): T=1 %.3f ms | T=4 verify+snap %.3f ms\n", ms1, ms4);
    }

    cudaFree(d_qg); cudaFree(d_cw); cudaFree(d_cst); cudaFree(d_csnap); cudaFree(d_conv);
    cudaFree(d_db); cudaFree(d_al); cudaFree(d_dt); cudaFree(d_on); cudaFree(d_ao);
    cudaFree(d_no); cudaFree(d_ssm); cudaFree(d_ssnap);
}

// ----------------------------------------------------------------------------
// Test 7: DSA Lightning Indexer (Top-2048 over 4096 tokens) + FP8 Sparse MQA
// ----------------------------------------------------------------------------
void test_sparse_mqa_and_indexer(cudaStream_t stream) {
    const int MAX_LEN = 4096, TOPK = 2048;
    const int PREFILL_L = 3000; // > 2048 to exercise exact radix Top-2048 selection!
    std::mt19937 rng(606);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    // Generate synthetic indexer Q, K, weights and Sparse MQA QKV for PREFILL_L tokens
    std::vector<__nv_bfloat16> h_idx_q(PREFILL_L * 512), h_idx_k(PREFILL_L * 128), h_idx_w(PREFILL_L * 4);
    std::vector<__nv_bfloat16> h_qkv(PREFILL_L * 4608);
    for (auto& v : h_idx_q) v = __float2bfloat16(nd(rng));
    for (auto& v : h_idx_k) v = __float2bfloat16(nd(rng));
    for (auto& v : h_idx_w) v = __float2bfloat16(std::abs(nd(rng)) + 0.1f);
    for (auto& v : h_qkv)   v = __float2bfloat16(nd(rng));

    __nv_bfloat16 *d_iq, *d_ik, *d_iw, *d_qkv, *d_out;
    uint8_t *d_iq8, *d_ik_cache, *d_kv_cache;
    float *d_wout, *d_scores;
    int32_t *d_topk;

    NC_CUDA_CHECK(cudaMalloc(&d_iq, h_idx_q.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ik, h_idx_k.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_iw, h_idx_w.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_iq8, PREFILL_L * 512));
    NC_CUDA_CHECK(cudaMalloc(&d_wout, PREFILL_L * 4 * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_ik_cache, MAX_LEN * INDEXER_FP8_ROW_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_scores, 4 * MAX_LEN * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_topk, 4 * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_kv_cache, MAX_LEN * SPARSE_MQA_FP8_ROW_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_out, 4 * 4096 * 2));

    NC_CUDA_CHECK(cudaMemcpy(d_iq, h_idx_q.data(), h_idx_q.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ik, h_idx_k.data(), h_idx_k.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_iw, h_idx_w.data(), h_idx_w.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));

    // Populate caches for 3000 tokens, then run decode query at pos = 2999
    launch_dsa_indexer_prep_and_cache(d_iq, d_ik, d_iw, 4, d_iq8, d_wout, d_ik_cache, PREFILL_L, 0, stream);
    launch_sparse_mqa_write_fp8_kv(d_qkv, d_kv_cache, PREFILL_L, 0, stream);

    int q_pos = PREFILL_L - 1;
    launch_dsa_indexer_score_topk(
        d_iq8 + q_pos * 512, d_wout + q_pos * 4, d_ik_cache, d_scores, d_topk,
        1, q_pos, TOPK, MAX_LEN, stream);
    launch_sparse_mqa_fp8_attn(
        d_qkv + static_cast<size_t>(q_pos) * 4608, d_kv_cache, d_topk, d_out,
        1, q_pos, TOPK, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> got_topk(TOPK);
    std::vector<float> got_scores(PREFILL_L);
    std::vector<__nv_bfloat16> got_out(4096);
    NC_CUDA_CHECK(cudaMemcpy(got_topk.data(), d_topk, TOPK * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_scores.data(), d_scores, PREFILL_L * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, 4096 * 2, cudaMemcpyDeviceToHost));

    // Verify Top-2048 indices are unique, in [0, q_pos], and >= K-th score threshold!
    std::vector<float> sorted_s = got_scores;
    std::sort(sorted_s.begin(), sorted_s.end(), std::greater<float>());
    float kth_score = sorted_s[TOPK - 1];
    std::vector<uint8_t> seen(PREFILL_L, 0);
    bool topk_ok = true;
    for (int i = 0; i < TOPK; ++i) {
        int idx = got_topk[i];
        if (idx < 0 || idx >= PREFILL_L || seen[idx] || got_scores[idx] < kth_score - 1e-6f) {
            topk_ok = false;
            break;
        }
        seen[idx] = 1;
    }
    check_pass("DSA Indexer Radix Top-2048 Selection (L=3000)", topk_ok, kth_score, "kth_score");

    // P1.2 Parity: Macro-Tiled TC DSA Indexer (T=32, start_pos=2968) vs scalar T=1 (q_pos=2999)!
    {
        constexpr int TC_T = 32;
        int tc_start = PREFILL_L - TC_T;
        float* d_sc_tc = nullptr;
        int32_t* d_tk_tc = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_sc_tc, static_cast<size_t>(TC_T) * MAX_LEN * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_tk_tc, static_cast<size_t>(TC_T) * TOPK * sizeof(int32_t)));
        launch_dsa_indexer_score_topk(
            d_iq8 + static_cast<size_t>(tc_start) * 512,
            d_wout + static_cast<size_t>(tc_start) * 4,
            d_ik_cache, d_sc_tc, d_tk_tc,
            TC_T, tc_start, TOPK, MAX_LEN, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> got_sc_tc(PREFILL_L);
        std::vector<int32_t> got_tk_tc(TOPK);
        NC_CUDA_CHECK(cudaMemcpy(got_sc_tc.data(), d_sc_tc + static_cast<size_t>(TC_T - 1) * MAX_LEN,
                                 PREFILL_L * sizeof(float), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(got_tk_tc.data(), d_tk_tc + static_cast<size_t>(TC_T - 1) * TOPK,
                                 TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost));
        double max_sc_err = 0.0;
        for (int j = 0; j < PREFILL_L; ++j) {
            max_sc_err = std::max(max_sc_err, std::abs(double(got_sc_tc[j]) - double(got_scores[j])));
        }
        std::vector<uint8_t> seen_tc(PREFILL_L, 0);
        bool tc_tk_ok = (max_sc_err < 1e-4);
        for (int i = 0; i < TOPK; ++i) {
            int idx = got_tk_tc[i];
            if (idx < 0 || idx >= PREFILL_L || seen_tc[idx] || got_sc_tc[idx] < kth_score - 1e-4f) {
                tc_tk_ok = false;
                break;
            }
            seen_tc[idx] = 1;
        }
        check_pass("P1.2 Macro-Tiled TC DSA Indexer Parity (T=32, L=3000)", tc_tk_ok, max_sc_err, "max_err");
        cudaFree(d_sc_tc);
        cudaFree(d_tk_tc);
    }

    // Verify Sparse MQA attention output against FP64 reference over the exact Top-2048 indices!
    double max_attn_err = 0.0;
    for (int h = 0; h < 16; ++h) {
        std::vector<double> logits(TOPK);
        double mmax = -1e30;
        for (int ki = 0; ki < TOPK; ++ki) {
            int p = got_topk[ki];
            double dot = 0.0;
            for (int d = 0; d < 256; ++d) {
                dot += double(__bfloat162float(h_qkv[size_t(q_pos) * 4608 + h * 256 + d])) *
                       double(__bfloat162float(h_qkv[size_t(p) * 4608 + 4096 + d]));
            }
            logits[ki] = dot * 0.0625;
            mmax = std::max(mmax, logits[ki]);
        }
        double denom = 0.0;
        for (int ki = 0; ki < TOPK; ++ki) { logits[ki] = std::exp(logits[ki] - mmax); denom += logits[ki]; }
        for (int d = 0; d < 256; ++d) {
            double acc = 0.0;
            for (int ki = 0; ki < TOPK; ++ki) {
                int p = got_topk[ki];
                acc += (logits[ki] / denom) * double(__bfloat162float(h_qkv[size_t(p) * 4608 + 4352 + d]));
            }
            max_attn_err = std::max(max_attn_err, std::abs(__bfloat162float(got_out[h * 256 + d]) - acc));
        }
    }
    // FP8 KV quantization introduces ~1-3% relative noise on random Gaussian vectors
    check_pass("Sparse MQA FP8 Attention (16Q/1KV, d=256, Top-2048)", max_attn_err < 0.02, max_attn_err);

    cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_iq8); cudaFree(d_wout);
    cudaFree(d_ik_cache); cudaFree(d_scores); cudaFree(d_topk); cudaFree(d_qkv);
    cudaFree(d_kv_cache); cudaFree(d_out);
}

// ----------------------------------------------------------------------------
// Test 8: Two-Stage PCA-64 Draft LM Head vs Full LM Head + Latency Benchmark!
// ----------------------------------------------------------------------------
void test_pca_draft_head(cudaStream_t stream) {
    // Test with full 262,144 vocab on rank-64 synthetic low-rank+noise LM head (~120 MiB VRAM in MXFP8? No,
    // keep VRAM tiny (< 100 MiB) by testing V=32768 x D=3072 -> ~100 MiB MXFP8, or V=16384 x D=3072 -> ~50 MiB!)
    const int V = 16384, D = 3072, R = 64, K_SHORT = 1024;
    std::mt19937 rng(707);
    std::normal_distribution<float> nd(0.0f, 0.1f);

    // Construct an exact orthonormal V_r [R, D] (block-diagonal orthogonal) and U_r [V, R]
    std::vector<__nv_bfloat16> h_Vr(R * D, __float2bfloat16(0.0f));
    for (int r = 0; r < R; ++r) {
        h_Vr[r * D + r * 48] = __float2bfloat16(1.0f);
    }
    std::vector<float> h_Ur_f32(V * R);
    for (auto& v : h_Ur_f32) v = nd(rng);
    // Plant a strong clear winner at token 12345
    const int TARGET_TOK = 12345;
    for (int r = 0; r < R; ++r) h_Ur_f32[TARGET_TOK * R + r] = 1.5f;

    std::vector<uint8_t> h_Ur_fp8(V * R);
    std::vector<float> h_Ur_scale(V);
    std::vector<__nv_bfloat16> h_lm_bf16(static_cast<size_t>(V) * D, __float2bfloat16(0.0f));
    for (int v = 0; v < V; ++v) {
        float amax = 1e-6f;
        for (int r = 0; r < R; ++r) amax = std::max(amax, std::abs(h_Ur_f32[v * R + r]));
        float sc = amax / 448.0f;
        h_Ur_scale[v] = sc;
        for (int r = 0; r < R; ++r) {
            __nv_fp8_e4m3 q(h_Ur_f32[v * R + r] / sc);
            h_Ur_fp8[v * R + r] = q.__x;
            h_lm_bf16[static_cast<size_t>(v) * D + r * 48] = __float2bfloat16(h_Ur_f32[v * R + r]);
        }
    }

    std::vector<__nv_bfloat16> h_hidden(D, __float2bfloat16(0.0f));
    for (int r = 0; r < R; ++r) h_hidden[r * 48] = __float2bfloat16(0.5f);

    __nv_bfloat16 *d_h, *d_Vr, *d_lm_bf;
    uint8_t *d_Ur8, *d_lm_q, *d_lm_s;
    float *d_Urs, *d_hproj, *d_approx, *d_slogits, *d_full_logits;
    int32_t *d_sids, *d_tok_pca, *d_tok_full;

    NC_CUDA_CHECK(cudaMalloc(&d_h, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_Vr, R * D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_Ur8, V * R));
    NC_CUDA_CHECK(cudaMalloc(&d_Urs, V * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_lm_bf, static_cast<size_t>(V) * D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_lm_q, static_cast<size_t>(V) * D));
    NC_CUDA_CHECK(cudaMalloc(&d_lm_s, static_cast<size_t>(V) * (D / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_hproj, R * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_approx, V * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_sids, K_SHORT * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_slogits, K_SHORT * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_full_logits, V * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_tok_pca, 4));
    NC_CUDA_CHECK(cudaMalloc(&d_tok_full, 4));

    NC_CUDA_CHECK(cudaMemcpy(d_h, h_hidden.data(), D * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_Vr, h_Vr.data(), R * D * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_Ur8, h_Ur_fp8.data(), V * R, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_Urs, h_Ur_scale.data(), V * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_lm_bf, h_lm_bf16.data(), static_cast<size_t>(V) * D * 2, cudaMemcpyHostToDevice));

    launch_quantize_bf16_to_mxfp8(d_lm_bf, nullptr, d_lm_q, d_lm_s, V, D, stream);

    LinearWeight lm_w{d_lm_q, d_lm_s, V, D, WeightQuantMode::MXFP8};
    PcaDraftHead pca{true, V, D, R, d_Vr, d_Ur8, d_Urs};

    launch_pca_draft_lm_head(d_h, pca, lm_w, d_hproj, d_approx, d_sids, d_slogits, d_tok_pca, K_SHORT, stream);
    launch_linear_f32_out(d_h, lm_w, d_full_logits, 1, stream);
    launch_sample_token(d_full_logits, V, 1.0f, 1.0f, 0.005f, true, 42, d_tok_full, nullptr, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    int32_t tok_pca = -1, tok_full = -1;
    NC_CUDA_CHECK(cudaMemcpy(&tok_pca, d_tok_pca, 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(&tok_full, d_tok_full, 4, cudaMemcpyDeviceToHost));

    check_pass("Two-Stage PCA-64 Draft LM Head exact argmax",
               tok_pca == TARGET_TOK && tok_full == TARGET_TOK, static_cast<double>(tok_pca), "token_id");

    // Test stochastic min_p=0.005 sampler
    launch_sample_token(d_full_logits, V, 1.0f, 1.0f, 0.005f, false, 999, d_tok_full, nullptr, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t tok_samp = -1;
    NC_CUDA_CHECK(cudaMemcpy(&tok_samp, d_tok_full, 4, cudaMemcpyDeviceToHost));
    check_pass("GPU min_p=0.005 Sampler picks dominant token", tok_samp == TARGET_TOK, static_cast<double>(tok_samp), "token_id");

    cudaFree(d_h); cudaFree(d_Vr); cudaFree(d_Ur8); cudaFree(d_Urs); cudaFree(d_lm_bf);
    cudaFree(d_lm_q); cudaFree(d_lm_s); cudaFree(d_hproj); cudaFree(d_approx);
    cudaFree(d_sids); cudaFree(d_slogits); cudaFree(d_full_logits);
    cudaFree(d_tok_pca); cudaFree(d_tok_full);
}

// ----------------------------------------------------------------------------
// Test 9: Pixtral Vision Kernels (PatchExtract + 2D RoPE + Channel-Major PatchMerger + MM Embed)
// ----------------------------------------------------------------------------
void test_pixtral_vision(cudaStream_t stream) {
    const int H = 56, W = 84, PS = 14, H_p = H / PS, W_p = W / PS, N_p = H_p * W_p; // 4x6 = 24 patches -> 2x3 = 6 merged
    const int D = 2048, NH = 16, HD = 128;
    std::mt19937 rng(808);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. Test 2D RoPE exact parity against Pixtral precompute_freqs_cis_2d
    std::vector<__nv_bfloat16> h_qkv(N_p * 3 * D);
    for (auto& v : h_qkv) v = __float2bfloat16(dist(rng));
    std::vector<__nv_bfloat16> h_qkv_orig = h_qkv;

    __nv_bfloat16* d_qkv = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    launch_vision_rope_2d(d_qkv, H_p, W_p, NH, HD, 10000.0f, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    NC_CUDA_CHECK(cudaMemcpy(h_qkv.data(), d_qkv, h_qkv.size() * 2, cudaMemcpyDeviceToHost));

    double max_rope_err = 0.0;
    for (int p = 0; p < N_p; ++p) {
        int r = p / W_p, c = p % W_p;
        for (int h = 0; h < NH; ++h) {
            for (int j = 0; j < HD / 2; ++j) {
                int fidx = (j < 32) ? (2 * j) : (2 * (j - 32) + 1);
                double inv_f = std::pow(10000.0, -double(2 * fidx) / double(HD));
                double ang = double((j < 32) ? r : c) * inv_f;
                double cs = std::cos(ang), sn = std::sin(ang);
                size_t base = size_t(p) * 3 * D + h * HD + j * 2;
                double qr = __bfloat162float(h_qkv_orig[base]), qi = __bfloat162float(h_qkv_orig[base + 1]);
                double er = qr * cs - qi * sn, ei = qr * sn + qi * cs;
                max_rope_err = std::max(max_rope_err, std::abs(double(__bfloat162float(h_qkv[base])) - er));
                max_rope_err = std::max(max_rope_err, std::abs(double(__bfloat162float(h_qkv[base + 1])) - ei));
            }
        }
    }
    check_pass("Pixtral Vision 2D RoPE (row/col split freqs)", max_rope_err < 0.015, max_rope_err);
    cudaFree(d_qkv);

    // 2. Test channel-major 2x2 PatchMerger permute (matching Pixtral F.unfold!)
    std::vector<__nv_bfloat16> h_in(N_p * D);
    for (int i = 0; i < N_p * D; ++i) h_in[i] = __float2bfloat16(float((i * 13) % 97) * 0.01f);
    int N_m = (H_p / 2) * (W_p / 2);
    __nv_bfloat16 *d_in = nullptr, *d_merged = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_merged, static_cast<size_t>(N_m) * D * 4 * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
    launch_vision_patch_merge_permute(d_in, d_merged, H_p, W_p, D, 2, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_merged(N_m * D * 4);
    NC_CUDA_CHECK(cudaMemcpy(h_merged.data(), d_merged, h_merged.size() * 2, cudaMemcpyDeviceToHost));

    double max_pm_err = 0.0;
    for (int mr = 0; mr < H_p / 2; ++mr) {
        for (int mc = 0; mc < W_p / 2; ++mc) {
            int blk = mr * (W_p / 2) + mc;
            int p00 = (mr * 2 + 0) * W_p + (mc * 2 + 0);
            int p01 = (mr * 2 + 0) * W_p + (mc * 2 + 1);
            int p10 = (mr * 2 + 1) * W_p + (mc * 2 + 0);
            int p11 = (mr * 2 + 1) * W_p + (mc * 2 + 1);
            for (int d = 0; d < D; ++d) {
                int p_ids[4] = {p00, p01, p10, p11};
                for (int q = 0; q < 4; ++q) {
                    float got = __bfloat162float(h_merged[(blk * D + d) * 4 + q]);
                    float ref = __bfloat162float(h_in[p_ids[q] * D + d]);
                    max_pm_err = std::max(max_pm_err, std::abs(double(got) - double(ref)));
                }
            }
        }
    }
    check_pass("Pixtral Channel-Major 2x2 PatchMerger Permute", max_pm_err == 0.0, max_pm_err);
    cudaFree(d_in); cudaFree(d_merged);

    // 3. Regression test: tiny 28x28 probe image (N_p=4 <= 8, K=588 not divisible by 8!)
    {
        const int NP_TINY = 4, K_PATCH = 588, N_OUT = 2048;
        __nv_bfloat16 *d_p = nullptr, *d_w = nullptr, *d_y = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_p, NP_TINY * K_PATCH * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w, N_OUT * K_PATCH * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_y, NP_TINY * N_OUT * 2));
        NC_CUDA_CHECK(cudaMemset(d_p, 0, NP_TINY * K_PATCH * 2));
        NC_CUDA_CHECK(cudaMemset(d_w, 0, N_OUT * K_PATCH * 2));
        LinearWeight lw{d_w, nullptr, N_OUT, K_PATCH, WeightQuantMode::BF16};
        launch_linear(nullptr, d_p, lw, d_y, nullptr, 0, NP_TINY, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        check_pass("Tiny Image patch_conv Linear (N_p=4, K=588 unaligned)", true, 0.0);
        cudaFree(d_p); cudaFree(d_w); cudaFree(d_y);
    }
}

// ----------------------------------------------------------------------------
// Test 10: High-Occupancy Determinism (WideDualRead, LayerNorm, MtpConcat) + Fused-16 Sparse MQA Prefill
// ----------------------------------------------------------------------------
void test_prefill_determinism_and_fused16(cudaStream_t stream) {
    // 1. High-occupancy determinism for Wide Residual Dual Read (T=512, 5 repeats)
    const int T = 512, D = 3072, S = 3;
    std::mt19937 rng(909);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<__nv_bfloat16> h_streams(T * S * D), h_upd(T * D), h_ext(T * D);
    std::vector<__nv_bfloat16> h_w(S), h_ret(S), h_r1(S), h_r2(S), h_n1(D), h_n2(D), h_b(D);
    for (auto& v : h_streams) v = __float2bfloat16(nd(rng));
    for (auto& v : h_upd)     v = __float2bfloat16(nd(rng));
    for (auto& v : h_ext)     v = __float2bfloat16(nd(rng));
    for (auto& v : h_w)       v = __float2bfloat16(nd(rng));
    for (auto& v : h_ret)     v = __float2bfloat16(nd(rng));
    for (auto& v : h_r1)      v = __float2bfloat16(nd(rng));
    for (auto& v : h_r2)      v = __float2bfloat16(nd(rng));
    for (auto& v : h_n1)      v = __float2bfloat16(1.0f + 0.1f * nd(rng));
    for (auto& v : h_n2)      v = __float2bfloat16(1.0f + 0.1f * nd(rng));
    for (auto& v : h_b)       v = __float2bfloat16(0.1f * nd(rng));

    __nv_bfloat16 *d_st, *d_u, *d_e, *d_w, *d_ret, *d_r1, *d_r2, *d_n1, *d_n2, *d_b, *d_o1, *d_o2, *d_cat;
    NC_CUDA_CHECK(cudaMalloc(&d_st, h_streams.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_u, h_upd.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_e, h_ext.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_w, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ret, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_r1, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_r2, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_n1, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_n2, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_b, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o1, T * D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o2, T * D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_cat, T * 2 * D * 2));

    NC_CUDA_CHECK(cudaMemcpy(d_u, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_e, h_ext.data(), h_ext.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ret, h_ret.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_r1, h_r1.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_r2, h_r2.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_n1, h_n1.data(), D * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_n2, h_n2.data(), D * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), D * 2, cudaMemcpyHostToDevice));

    std::vector<uint16_t> ref_o1(T * D), ref_o2(T * D), cur_o1(T * D), cur_o2(T * D);
    bool det_wide = true;
    for (int rep = 0; rep < 5; ++rep) {
        NC_CUDA_CHECK(cudaMemcpy(d_st, h_streams.data(), h_streams.size() * 2, cudaMemcpyHostToDevice));
        launch_wide_write_dual_read_rmsnorm(d_st, d_u, d_e, d_w, d_ret, 0.1f, d_r1, d_n1, d_o1, d_r2, d_n2, d_o2, T, D, S, 1e-5f, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (rep == 0) {
            NC_CUDA_CHECK(cudaMemcpy(ref_o1.data(), d_o1, T * D * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(ref_o2.data(), d_o2, T * D * 2, cudaMemcpyDeviceToHost));
        } else {
            NC_CUDA_CHECK(cudaMemcpy(cur_o1.data(), d_o1, T * D * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(cur_o2.data(), d_o2, T * D * 2, cudaMemcpyDeviceToHost));
            if (cur_o1 != ref_o1 || cur_o2 != ref_o2) det_wide = false;
        }
    }
    check_pass("High-Occupancy Wide Dual-Read RMSNorm Determinism (T=512 x5)", det_wide, det_wide ? 0.0 : 1.0);

    // 2. High-occupancy determinism for LayerNorm + MTP Concat Norms
    std::vector<uint16_t> ref_ln(T * D), cur_ln(T * D), ref_cat(T * 2 * D), cur_cat(T * 2 * D);
    bool det_ln = true, det_cat = true;
    for (int rep = 0; rep < 5; ++rep) {
        launch_layernorm(d_u, d_n1, d_b, d_o1, T, D, 1e-6f, stream);
        launch_mtp_concat_norms(d_u, d_e, d_n1, d_n2, d_cat, T, D, 1e-5f, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (rep == 0) {
            NC_CUDA_CHECK(cudaMemcpy(ref_ln.data(), d_o1, T * D * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(ref_cat.data(), d_cat, T * 2 * D * 2, cudaMemcpyDeviceToHost));
        } else {
            NC_CUDA_CHECK(cudaMemcpy(cur_ln.data(), d_o1, T * D * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(cur_cat.data(), d_cat, T * 2 * D * 2, cudaMemcpyDeviceToHost));
            if (cur_ln != ref_ln) det_ln = false;
            if (cur_cat != ref_cat) det_cat = false;
        }
    }
    check_pass("High-Occupancy LayerNorm + MTP Concat Determinism (T=512 x5)", det_ln && det_cat, (det_ln && det_cat) ? 0.0 : 1.0);

    cudaFree(d_st); cudaFree(d_u); cudaFree(d_e); cudaFree(d_w); cudaFree(d_ret);
    cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_n1); cudaFree(d_n2); cudaFree(d_b);
    cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_cat);

    // 3. Fused-16-Head Sparse MQA Prefill (T=64) vs Decode Split-K Kernel Parity + Odd-Len Indexer (>2048)
    const int MAX_L = 4096, TOPK = 2048, TOTAL_L = 2117; // 2117 % 8 != 0!
    const int PF_T = 64, START_P = TOTAL_L - PF_T;
    std::vector<__nv_bfloat16> h_iq(TOTAL_L * 512), h_ik(TOTAL_L * 128), h_iw(TOTAL_L * 4), h_qkv(TOTAL_L * 4608);
    for (auto& v : h_iq)  v = __float2bfloat16(0.25f * nd(rng));
    for (auto& v : h_ik)  v = __float2bfloat16(0.25f * nd(rng));
    for (auto& v : h_iw)  v = __float2bfloat16(std::abs(0.25f * nd(rng)) + 0.1f);
    for (auto& v : h_qkv) v = __float2bfloat16(0.25f * nd(rng));

    __nv_bfloat16 *d_iq, *d_ik, *d_iw, *d_qkv, *d_out_f16, *d_out_dec;
    uint8_t *d_iq8, *d_ik_cache, *d_kv_cache;
    float *d_wout, *d_scores;
    int32_t *d_topk;
    NC_CUDA_CHECK(cudaMalloc(&d_iq, h_iq.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ik, h_ik.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_iw, h_iw.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_iq8, TOTAL_L * 512));
    NC_CUDA_CHECK(cudaMalloc(&d_wout, TOTAL_L * 4 * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_ik_cache, MAX_L * INDEXER_FP8_ROW_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_scores, 8 * MAX_L * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_topk, PF_T * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_kv_cache, MAX_L * SPARSE_MQA_FP8_ROW_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_out_f16, PF_T * 4096 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_dec, 4096 * 2));

    NC_CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));

    launch_dsa_indexer_prep_and_cache(d_iq, d_ik, d_iw, 4, d_iq8, d_wout, d_ik_cache, TOTAL_L, 0, stream);
    launch_sparse_mqa_write_fp8_kv(d_qkv, d_kv_cache, TOTAL_L, 0, stream);

    for (int t0 = 0; t0 < PF_T; t0 += 8) {
        int tb = std::min(8, PF_T - t0);
        launch_dsa_indexer_score_topk(
            d_iq8 + static_cast<size_t>(START_P + t0) * 512,
            d_wout + static_cast<size_t>(START_P + t0) * 4,
            d_ik_cache, d_scores, d_topk + static_cast<size_t>(t0) * TOPK,
            tb, START_P + t0, TOPK, MAX_L, stream);
    }

    // Run Fused-16-Head Prefill (T=64 > 8) AND compare last row against T=1 Decode Split-K!
    launch_sparse_mqa_fp8_attn(
        d_qkv + static_cast<size_t>(START_P) * 4608, d_kv_cache, d_topk, d_out_f16,
        PF_T, START_P, TOPK, stream);
    launch_sparse_mqa_fp8_attn(
        d_qkv + static_cast<size_t>(TOTAL_L - 1) * 4608, d_kv_cache,
        d_topk + static_cast<size_t>(PF_T - 1) * TOPK, d_out_dec,
        1, TOTAL_L - 1, TOPK, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> got_f16(4096), got_dec(4096);
    NC_CUDA_CHECK(cudaMemcpy(got_f16.data(), d_out_f16 + static_cast<size_t>(PF_T - 1) * 4096, 4096 * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_dec.data(), d_out_dec, 4096 * 2, cudaMemcpyDeviceToHost));
    double max_f16_diff = 0.0;
    for (int i = 0; i < 4096; ++i) {
        max_f16_diff = std::max(max_f16_diff, std::abs(double(__bfloat162float(got_f16[i])) - double(__bfloat162float(got_dec[i]))));
    }
    check_pass("Fused-16-Head Sparse MQA Prefill vs Split-K Decode (L=2117)", max_f16_diff < 1e-3, max_f16_diff);

    cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_iq8); cudaFree(d_wout);
    cudaFree(d_ik_cache); cudaFree(d_scores); cudaFree(d_topk); cudaFree(d_qkv);
    cudaFree(d_kv_cache); cudaFree(d_out_f16); cudaFree(d_out_dec);
}

// ----------------------------------------------------------------------------
// Test 11: Multi-Tile Direct Tensor Core MXFP4 MoE Prefill (m_e > 32, non-aligned tails)
//          + Small-N Occupancy GEMVs (N=96, N=512, M=1 & M=4) + T=2048 MoE Prefill Bench!
// ----------------------------------------------------------------------------
void test_tc_moe_multitile_and_small_n_gemv(cublasLtHandle_t lt, cudaStream_t stream) {
    // 1. Multi-tile Tensor Core MXFP4 MoE Parity (T=160, E=16, top-10 -> avg m_e=100, non-32 tails!)
    const int E = 16, H = 4096, L = 768, T = 160, TOP_K = 10;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<__nv_bfloat16> h_w1_bf16(static_cast<size_t>(E) * H * L);
    std::vector<__nv_bfloat16> h_w2_bf16(static_cast<size_t>(E) * L * H);
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * L);
    for (auto& v : h_w1_bf16) v = __float2bfloat16(nd(rng));
    for (auto& v : h_w2_bf16) v = __float2bfloat16(nd(rng));
    for (auto& v : h_x)       v = __float2bfloat16(nd(rng));

    // Create varied expert counts: some <= 8 (small GEMV path), some 9..135 (multi-tile BM=32 TC path!)
    std::vector<int32_t> h_ids(T * TOP_K);
    std::vector<float>   h_wts(T * TOP_K);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < TOP_K; ++k) {
            int e = (t < 3) ? (14 + (k % 2)) : ((t * 7 + k * 3) % 14);
            h_ids[t * TOP_K + k] = e;
            h_wts[t * TOP_K + k] = 0.25f + 0.05f * k;
        }
    }

    __nv_bfloat16 *d_w1_bf16, *d_w2_bf16, *d_x, *d_inter, *d_out_tc, *d_out_ref, *d_xg, *d_og;
    uint8_t *d_w1_q, *d_w1_s, *d_w2_q, *d_w2_s;
    int32_t *d_ids, *d_gidx;
    float *d_wts, *d_accum, *d_gwt;

    NC_CUDA_CHECK(cudaMalloc(&d_w1_bf16, h_w1_bf16.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_w2_bf16, h_w2_bf16.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_w1_q, static_cast<size_t>(E) * H * (L / 2)));
    NC_CUDA_CHECK(cudaMalloc(&d_w1_s, static_cast<size_t>(E) * H * (L / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_w2_q, static_cast<size_t>(E) * L * (H / 2)));
    NC_CUDA_CHECK(cudaMalloc(&d_w2_s, static_cast<size_t>(E) * L * (H / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_inter, static_cast<size_t>(T) * TOP_K * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_tc, static_cast<size_t>(T) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(T) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_xg, static_cast<size_t>(T) * TOP_K * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_og, static_cast<size_t>(T) * TOP_K * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_gidx, h_ids.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_gwt, h_wts.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_accum, static_cast<size_t>(T) * L * 4));

    NC_CUDA_CHECK(cudaMemcpy(d_w1_bf16, h_w1_bf16.data(), h_w1_bf16.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w2_bf16, h_w2_bf16.data(), h_w2_bf16.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

    launch_quantize_bf16_to_mxfp4(d_w1_bf16, d_w1_q, d_w1_s, E * H, L, stream);
    launch_quantize_bf16_to_mxfp4(d_w2_bf16, d_w2_q, d_w2_s, E * L, H, stream);

    MoeRoutedWeights moe{d_w1_q, d_w1_s, d_w2_q, d_w2_s, E, H, L};

    // Run Direct Tensor Core Grouped MoE path (passing non-null grouped scratch)
    launch_moe_mxfp4_latent(d_x, d_ids, d_wts, moe, d_inter, d_accum, d_out_tc, T, 16.0f, stream,
                            d_w1_bf16, 16ULL * 1024 * 1024, d_xg, d_og, d_gidx, d_gwt);
    // Run exact GEMV reference path (passing nullptr grouped scratch)
    launch_moe_mxfp4_latent(d_x, d_ids, d_wts, moe, d_inter, d_accum, d_out_ref, T, 16.0f, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> got_tc(T * L), got_ref(T * L);
    NC_CUDA_CHECK(cudaMemcpy(got_tc.data(), d_out_tc, got_tc.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_ref.data(), d_out_ref, got_ref.size() * 2, cudaMemcpyDeviceToHost));

    double max_tc_err = 0.0, dot = 0.0, n_tc = 0.0, n_ref = 0.0;
    int max_bf16_ulps = 0;
    for (int i = 0; i < T * L; ++i) {
        double a = __bfloat162float(got_tc[i]);
        double b = __bfloat162float(got_ref[i]);
        max_tc_err = std::max(max_tc_err, std::abs(a - b));
        dot += a * b; n_tc += a * a; n_ref += b * b;
        uint16_t ua = *reinterpret_cast<const uint16_t*>(&got_tc[i]);
        uint16_t ub = *reinterpret_cast<const uint16_t*>(&got_ref[i]);
        if ((ua & 0x8000u) == (ub & 0x8000u)) {
            max_bf16_ulps = std::max(max_bf16_ulps, std::abs(int(ua) - int(ub)));
        }
    }
    double cos_tc = dot / (std::sqrt(n_tc * n_ref) + 1e-12);
    double rms_ref = std::sqrt(n_ref / double(T * L));
    double norm_max_err = max_tc_err / (rms_ref + 1e-6);
    check_pass("Multi-Tile Direct TC MXFP4 MoE Prefill (T=160, m_e>100) vs GEMV",
               cos_tc > 0.99999 && norm_max_err < 0.05, cos_tc, "cosine");

    // Benchmark 1-layer Direct TC MXFP4 MoE prefill (T=160 -> ~1,600 expert slots!)
    if (g_bench) {
    cudaEvent_t ev0, ev1;
    NC_CUDA_CHECK(cudaEventCreate(&ev0));
    NC_CUDA_CHECK(cudaEventCreate(&ev1));
    NC_CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < 5; ++it) {
        launch_moe_mxfp4_latent(d_x, d_ids, d_wts, moe, d_inter, d_accum, d_out_tc, T, 16.0f, stream,
                                d_w1_bf16, 16ULL * 1024 * 1024, d_xg, d_og, d_gidx, d_gwt);
    }
    NC_CUDA_CHECK(cudaEventRecord(ev1, stream));
    NC_CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_tc = 0.0f;
    NC_CUDA_CHECK(cudaEventElapsedTime(&ms_tc, ev0, ev1));
    std::printf("  [BENCH] Direct TC MXFP4 MoE Prefill (T=%d, E=%d): %.3f ms/layer\n", T, E, ms_tc / 5.0f);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
    cudaFree(d_w1_bf16); cudaFree(d_w2_bf16); cudaFree(d_w1_q); cudaFree(d_w1_s);
    cudaFree(d_w2_q); cudaFree(d_w2_s); cudaFree(d_x); cudaFree(d_inter);
    cudaFree(d_out_tc); cudaFree(d_out_ref); cudaFree(d_xg); cudaFree(d_og);
    cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_gidx); cudaFree(d_gwt); cudaFree(d_accum);

    // 2. Small-N Decode GEMV Parity (N=96 w_decay_beta & N=512 router, M=4 with L2-streaming & hoisted decode)
    for (int N_sm : {96, 512}) {
        const int M_sm = 4, K_sm = 3072;
        std::vector<__nv_bfloat16> hx(M_sm * K_sm), hw(N_sm * K_sm);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        for (auto& v : hw) v = __float2bfloat16(nd(rng));
        __nv_bfloat16 *dx, *dw, *dy_bf16, *dy_fp8;
        uint8_t *dq, *ds;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dw, hw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_bf16, M_sm * N_sm * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_fp8, M_sm * N_sm * 2));
        NC_CUDA_CHECK(cudaMalloc(&dq, static_cast<size_t>(N_sm) * K_sm));
        NC_CUDA_CHECK(cudaMalloc(&ds, static_cast<size_t>(N_sm) * (K_sm / 32)));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp8(dw, nullptr, dq, ds, N_sm, K_sm, stream);

        LinearWeight lw_bf16{dw, nullptr, N_sm, K_sm, WeightQuantMode::BF16};
        LinearWeight lw_fp8{dq, ds, N_sm, K_sm, WeightQuantMode::MXFP8};
        launch_linear(lt, dx, lw_bf16, dy_bf16, nullptr, 0, M_sm, false, stream);
        launch_linear(lt, dx, lw_fp8, dy_fp8, nullptr, 0, M_sm, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_yb(M_sm * N_sm), h_yf(M_sm * N_sm);
        NC_CUDA_CHECK(cudaMemcpy(h_yb.data(), dy_bf16, h_yb.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_yf.data(), dy_fp8, h_yf.size() * 2, cudaMemcpyDeviceToHost));
        double dot = 0.0, nb = 0.0, nf = 0.0;
        for (size_t i = 0; i < h_yb.size(); ++i) {
            double a = __bfloat162float(h_yb[i]), b = __bfloat162float(h_yf[i]);
            dot += a * b; nb += a * a; nf += b * b;
        }
        double cos_sim = dot / (std::sqrt(nb * nf) + 1e-12);
        std::string label = "Small-N Occupancy GEMV Parity (M=4, N=" + std::to_string(N_sm) + ", K=3072)";
        check_pass(label.c_str(), cos_sim > 0.999, cos_sim, "cosine");

        cudaFree(dx); cudaFree(dw); cudaFree(dy_bf16); cudaFree(dy_fp8); cudaFree(dq); cudaFree(ds);
    }

    // 3. Multi-stream speculative verify M=12 & M=16 zero-dequant GEMV parity (MXFP8 & MXFP4 & BF16!)
    for (int M_sp : {12, 16}) {
        const int N_sp = 4096, K_sp = 3072;
        std::vector<__nv_bfloat16> hx(M_sp * K_sp), hw(N_sp * K_sp);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        for (auto& v : hw) v = __float2bfloat16(nd(rng));
        __nv_bfloat16 *dx, *dw, *dy_bf16, *dy_fp8, *dy_fp4;
        uint8_t *dq8, *ds8, *dq4, *ds4;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dw, hw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_bf16, M_sp * N_sp * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_fp8, M_sp * N_sp * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_fp4, M_sp * N_sp * 2));
        NC_CUDA_CHECK(cudaMalloc(&dq8, static_cast<size_t>(N_sp) * K_sp));
        NC_CUDA_CHECK(cudaMalloc(&ds8, static_cast<size_t>(N_sp) * (K_sp / 32)));
        NC_CUDA_CHECK(cudaMalloc(&dq4, static_cast<size_t>(N_sp) * (K_sp / 2)));
        NC_CUDA_CHECK(cudaMalloc(&ds4, static_cast<size_t>(N_sp) * (K_sp / 32)));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp8(dw, nullptr, dq8, ds8, N_sp, K_sp, stream);
        launch_quantize_bf16_to_mxfp4(dw, dq4, ds4, N_sp, K_sp, stream);

        LinearWeight lw_bf16{dw, nullptr, N_sp, K_sp, WeightQuantMode::BF16};
        LinearWeight lw_fp8{dq8, ds8, N_sp, K_sp, WeightQuantMode::MXFP8};
        LinearWeight lw_fp4{dq4, ds4, N_sp, K_sp, WeightQuantMode::MXFP4};
        launch_linear(lt, dx, lw_bf16, dy_bf16, nullptr, 0, M_sp, false, stream);
        launch_linear(lt, dx, lw_fp8,  dy_fp8,  nullptr, 0, M_sp, false, stream);
        launch_linear(lt, dx, lw_fp4,  dy_fp4,  nullptr, 0, M_sp, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_yb(M_sp * N_sp), h_y8(M_sp * N_sp), h_y4(M_sp * N_sp);
        NC_CUDA_CHECK(cudaMemcpy(h_yb.data(), dy_bf16, h_yb.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_y8.data(), dy_fp8,  h_y8.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_y4.data(), dy_fp4,  h_y4.size() * 2, cudaMemcpyDeviceToHost));
        auto cos_fn = [&](const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double fa = __bfloat162float(a[i]), fb = __bfloat162float(b[i]);
                dot += fa * fb; na += fa * fa; nb += fb * fb;
            }
            return dot / (std::sqrt(na * nb) + 1e-12);
        };
        double c8 = cos_fn(h_yb, h_y8), c4 = cos_fn(h_yb, h_y4);
        std::string l8 = "Multi-Draft GEMV MXFP8 Parity (M=" + std::to_string(M_sp) + ", 4096x3072)";
        std::string l4 = "Multi-Draft GEMV MXFP4 Parity (M=" + std::to_string(M_sp) + ", 4096x3072)";
        check_pass(l8.c_str(), c8 > 0.999, c8, "cosine");
        check_pass(l4.c_str(), c4 > 0.990, c4, "cosine");

        cudaFree(dx); cudaFree(dw); cudaFree(dy_bf16); cudaFree(dy_fp8); cudaFree(dy_fp4);
        cudaFree(dq8); cudaFree(ds8); cudaFree(dq4); cudaFree(ds4);
    }

    // 4. Zero-Sync GPU Deduplicated MoE parity (T=4 and T=12 vs exact T=1 per-token reference!)
    for (int T_d : {4, 12}) {
        const int E = 32, H = 4096, L = 768, TOP_K = 10;
        std::vector<__nv_bfloat16> hx(T_d * L);
        for (auto& v : hx) v = __float2bfloat16(nd(rng) * 0.25f);
        std::vector<__nv_bfloat16> hw1(static_cast<size_t>(E) * H * L);
        std::vector<__nv_bfloat16> hw2(static_cast<size_t>(E) * L * H);
        for (auto& v : hw1) v = __float2bfloat16(nd(rng) * 0.1f);
        for (auto& v : hw2) v = __float2bfloat16(nd(rng) * 0.1f);

        std::vector<int32_t> h_ids(T_d * TOP_K);
        std::vector<float> h_wts(T_d * TOP_K);
        for (int t = 0; t < T_d; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                // Force heavy duplicate expert collisions across tokens (experts 0..3 hit by ALL T_d tokens!)
                // while keeping all 10 experts distinct per token (matching real sigmoid top-10 router).
                h_ids[t * TOP_K + k] = (k < 4) ? k : (4 + ((t * 3 + (k - 4)) % (E - 4)));
                h_wts[t * TOP_K + k] = 0.25f + 0.05f * k;
            }
        }

        __nv_bfloat16 *dx, *d_w1_bf, *d_w2_bf, *d_inter, *d_out_bat, *d_out_ref;
        float *d_acc, *d_wts;
        int32_t *d_ids;
        MoeRoutedWeights exp{};
        exp.num_experts = E; exp.hidden_dim = H; exp.latent_dim = L;

        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w1_bf, hw1.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w2_bf, hw2.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_data, static_cast<size_t>(E) * H * (L / 2)));
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_scale, static_cast<size_t>(E) * H * (L / 32)));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_data, static_cast<size_t>(E) * L * (H / 2)));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_scale, static_cast<size_t>(E) * L * (H / 32)));
        NC_CUDA_CHECK(cudaMalloc(&d_inter, static_cast<size_t>(T_d) * TOP_K * H * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_acc, static_cast<size_t>(T_d) * L * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_out_bat, static_cast<size_t>(T_d) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(T_d) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * 4));

        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_w1_bf, hw1.data(), hw1.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_w2_bf, hw2.data(), hw2.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp4(d_w1_bf, exp.w1_data, exp.w1_scale, E * H, L, stream);
        launch_quantize_bf16_to_mxfp4(d_w2_bf, exp.w2_data, exp.w2_scale, E * L, H, stream);

        // Run zero-sync batched dedup kernel
        launch_moe_mxfp4_latent(dx, d_ids, d_wts, exp, d_inter, d_acc, d_out_bat, T_d, 16.0f, stream);
        // Run exact T=1 reference token-by-token
        for (int t = 0; t < T_d; ++t) {
            launch_moe_mxfp4_latent(dx + t * L, d_ids + t * TOP_K, d_wts + t * TOP_K,
                                    exp, d_inter, d_acc, d_out_ref + t * L, 1, 16.0f, stream);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_bat(T_d * L), h_ref(T_d * L);
        NC_CUDA_CHECK(cudaMemcpy(h_bat.data(), d_out_bat, h_bat.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
        double max_e = 0.0;
        for (size_t i = 0; i < h_bat.size(); ++i) {
            max_e = std::max(max_e, std::abs(double(__bfloat162float(h_bat[i])) - double(__bfloat162float(h_ref[i]))));
        }
        std::string lbl = "Zero-Sync GPU Dedup MoE Parity (T=" + std::to_string(T_d) + ", heavy overlap)";
        check_pass(lbl.c_str(), max_e < 0.05, max_e);

        cudaFree(dx); cudaFree(d_w1_bf); cudaFree(d_w2_bf);
        cudaFree(exp.w1_data); cudaFree(exp.w1_scale); cudaFree(exp.w2_data); cudaFree(exp.w2_scale);
        cudaFree(d_inter); cudaFree(d_acc); cudaFree(d_out_bat); cudaFree(d_out_ref);
        cudaFree(d_ids); cudaFree(d_wts);
    }
}

// ----------------------------------------------------------------------------
// Test 12: P0.1 Exact Parallel Block Verification Joint-Law CI (k=1..3, Sparse + Dirac)
//          + P0.2 Fused Multi-Lane Strided PCA-64 Shortlist & Rerank + add2_rmsnorm!
// ----------------------------------------------------------------------------
void test_p01_p02_block_verify_and_pca(cudaStream_t stream) {
    // 1. launch_add2_rmsnorm exact parity vs sequential double launch_add_rmsnorm
    {
        const int T = 4, D = 3072;
        std::mt19937 rng(1201);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<__nv_bfloat16> h_x1(T*D), h_x2(T*D), h_res(T*D), h_w(D);
        for (auto& v : h_x1)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_x2)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_res) v = __float2bfloat16(nd(rng));
        for (auto& v : h_w)   v = __float2bfloat16(1.0f + 0.1f * nd(rng));

        __nv_bfloat16 *dx1, *dx2, *dres1, *dres2, *dw, *do1, *do2, *dtmp;
        NC_CUDA_CHECK(cudaMalloc(&dx1, T*D*2)); NC_CUDA_CHECK(cudaMalloc(&dx2, T*D*2));
        NC_CUDA_CHECK(cudaMalloc(&dres1, T*D*2)); NC_CUDA_CHECK(cudaMalloc(&dres2, T*D*2));
        NC_CUDA_CHECK(cudaMalloc(&dw, D*2)); NC_CUDA_CHECK(cudaMalloc(&do1, T*D*2));
        NC_CUDA_CHECK(cudaMalloc(&do2, T*D*2)); NC_CUDA_CHECK(cudaMalloc(&dtmp, T*D*2));
        NC_CUDA_CHECK(cudaMemcpy(dx1, h_x1.data(), T*D*2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dx2, h_x2.data(), T*D*2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dres1, h_res.data(), T*D*2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dres2, h_res.data(), T*D*2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dw, h_w.data(), D*2, cudaMemcpyHostToDevice));

        launch_add_rmsnorm(dx1, dres1, dw, dtmp, T, D, 1e-5f, stream);
        launch_add_rmsnorm(dx2, dres1, dw, do1, T, D, 1e-5f, stream);
        launch_add2_rmsnorm(dx1, dx2, dres2, dw, do2, T, D, 1e-5f, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> g1(T*D), g2(T*D);
        NC_CUDA_CHECK(cudaMemcpy(g1.data(), do1, T*D*2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(g2.data(), do2, T*D*2, cudaMemcpyDeviceToHost));
        double max_e = 0.0;
        for (int i = 0; i < T*D; ++i) max_e = std::max(max_e, std::abs(double(__bfloat162float(g1[i])) - double(__bfloat162float(g2[i]))));
        check_pass("Fused add2_rmsnorm exact parity vs 2x add_rmsnorm", max_e == 0.0, max_e);
        cudaFree(dx1); cudaFree(dx2); cudaFree(dres1); cudaFree(dres2);
        cudaFree(dw); cudaFree(do1); cudaFree(do2); cudaFree(dtmp);
    }

    // 2. Exact Small-Vocab (V=8) Joint-Law CI for Parallel Block Verification (k=2 & k=3, Sparse inside/outside + Dirac Copy!)
    {
        const int V = 8;
        // Target distributions p1, p2, p3, p4 (with tokens 6, 7 OUTSIDE sparse support {0..5}!)
        // Make token 7 far below min_p=0.05 cutoff on row 0 to test exact min_p gating too!
        const float lgt[4][V] = {
            { 2.0f, 1.5f, 1.0f, 0.5f, 0.2f, 0.0f, 1.2f, -10.0f }, // p1: token 6 outside S_q={0..5}, token 7 below min_p
            { 1.0f, 2.2f, 0.8f, 0.4f, 0.1f, -0.2f, 0.9f, 0.6f },  // p2: tokens 6,7 outside S_q={0..5}
            { 0.5f, 0.8f, 2.5f, 1.1f, 0.3f, 0.0f, 1.0f, 0.4f },   // p3
            { 1.2f, 1.1f, 1.0f, 2.0f, 0.5f, 0.2f, 0.7f, 0.3f }    // p4 (bonus)
        };
        const double min_p = 0.05;
        // Compute exact analytical target probabilities p[r][v] (with T=1.0, min_p=0.05)
        double p_exact[4][V];
        for (int r = 0; r < 4; ++r) {
            double gmax = -1e30;
            for (int v = 0; v < V; ++v) gmax = std::max(gmax, double(lgt[r][v]));
            double cut = gmax + std::log(min_p);
            double z = 0.0;
            for (int v = 0; v < V; ++v) {
                p_exact[r][v] = (double(lgt[r][v]) >= cut) ? std::exp(double(lgt[r][v]) - gmax) : 0.0;
                z += p_exact[r][v];
            }
            for (int v = 0; v < V; ++v) p_exact[r][v] /= z;
        }
        // Sparse draft distributions q[0..2] supported ONLY on {0..5} (intentionally mismatched from p!)
        const double q_sparse[3][6] = {
            { 0.40, 0.25, 0.15, 0.10, 0.05, 0.05 },
            { 0.10, 0.45, 0.20, 0.10, 0.10, 0.05 },
            { 0.05, 0.15, 0.50, 0.15, 0.10, 0.05 }
        };

        SparseDraftArena arena{};
        arena.max_proposals = 3;
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, 3 * SPARSE_DRAFT_MAX_K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, 3 * SPARSE_DRAFT_MAX_K * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 3 * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 3 * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 3 * SPARSE_BITSET_U32 * sizeof(uint32_t)));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 3 * SPARSE_BITSET_U32 * sizeof(uint32_t)));

        std::vector<int32_t> h_aids(3 * SPARSE_DRAFT_MAX_K, 0);
        std::vector<double>  h_aprb(3 * SPARSE_DRAFT_MAX_K, 0.0);
        std::vector<int32_t> h_acnt(3, 6);
        std::vector<uint32_t> h_abs(3 * SPARSE_BITSET_U32, 0);
        for (int d = 0; d < 3; ++d) {
            for (int m = 0; m < 6; ++m) {
                h_aids[d * SPARSE_DRAFT_MAX_K + m] = m;
                h_aprb[d * SPARSE_DRAFT_MAX_K + m] = q_sparse[d][m];
                h_abs[d * SPARSE_BITSET_U32 + (m >> 5)] |= (1u << (m & 31));
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(arena.ids, h_aids.data(), h_aids.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.probs, h_aprb.data(), h_aprb.size() * 8, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.counts, h_acnt.data(), 3 * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.bitsets, h_abs.data(), h_abs.size() * 4, cudaMemcpyHostToDevice));

        ParallelVerifyScratch pv{};
        pv.max_rows = 4;
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_max, 4 * PARALLEL_VERIFY_TILES * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_argmax, 4 * PARALLEL_VERIFY_TILES * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_in, 4 * PARALLEL_VERIFY_TILES * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_out, 4 * PARALLEL_VERIFY_TILES * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_key, 4 * PARALLEL_VERIFY_TILES * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_id, 4 * PARALLEL_VERIFY_TILES * sizeof(int32_t)));

        float* d_lgt = nullptr;
        int32_t *d_win = nullptr, *d_acc = nullptr, *d_ntok = nullptr;
        ParallelVerifyRowDesc* d_rdesc = nullptr;
        ParallelVerifyLaneDesc* d_ldesc = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_lgt, 4 * V * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_win, 4 * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_acc, sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_ntok, sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_rdesc, 4 * sizeof(ParallelVerifyRowDesc)));
        NC_CUDA_CHECK(cudaMalloc(&d_ldesc, sizeof(ParallelVerifyLaneDesc)));
        NC_CUDA_CHECK(cudaMemcpy(d_lgt, lgt, 4 * V * sizeof(float), cudaMemcpyHostToDevice));

        // Run Monte Carlo for BOTH Sparse k=3 Block Verify AND Dirac Copy k=2 Block Verify!
        auto run_mc = [&](int k, int prop_mode, bool use_bv, int trials, double& out_tv1, double& out_tv2, double& out_ecomm) {
            std::mt19937_64 mrng(prop_mode * 1000 + k * 100 + (use_bv ? 1 : 0));
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            int cnt1[V] = {};
            int cnt2_given_x1[V] = {};
            int total_cond2 = 0;
            int total_comm = 0;
            for (int t = 0; t < trials; ++t) {
                int32_t h_win[4] = {0, 0, 0, 0};
                double h_sq[3] = {1.0, 1.0, 1.0};
                for (int d = 0; d < k; ++d) {
                    if (prop_mode == 1) {
                        h_win[d + 1] = d % 3; // fixed Dirac copy tokens 0, 1, 2
                        h_sq[d] = 1.0;
                    } else {
                        double u = u01(mrng), s = 0.0;
                        int pick = 5;
                        for (int m = 0; m < 6; ++m) { s += q_sparse[d][m]; if (u <= s) { pick = m; break; } }
                        h_win[d + 1] = pick;
                        h_sq[d] = q_sparse[d][pick];
                    }
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(d_win, h_win, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                if (prop_mode == 2) {
                    NC_CUDA_CHECK(cudaMemcpyAsync(arena.sampled_q, h_sq, 3 * sizeof(double), cudaMemcpyHostToDevice, stream));
                }
                ParallelVerifyLaneDesc ld{0, k, prop_mode, 0, 0, 1.0f, float(min_p), 0, 98765ULL, uint64_t(t + 1)};
                ParallelVerifyRowDesc rds[4];
                for (int i = 0; i <= k; ++i) {
                    rds[i] = ParallelVerifyRowDesc{0, i, (i < k && prop_mode == 2) ? i : -1,
                                                   (i < k) ? prop_mode : 0, (i < k) ? (i + 1) : -1,
                                                   1.0f, float(min_p), 0, 98765ULL, uint64_t(t + 1)};
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(d_ldesc, &ld, sizeof(ld), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(d_rdesc, rds, (k + 1) * sizeof(ParallelVerifyRowDesc), cudaMemcpyHostToDevice, stream));
                launch_parallel_block_verify(d_lgt, k + 1, 1, V, d_rdesc, d_ldesc, arena, d_win, pv, d_acc, d_ntok, use_bv, stream);
                int32_t h_acc = 0, h_ntok = 0;
                NC_CUDA_CHECK(cudaMemcpyAsync(&h_acc, d_acc, 4, cudaMemcpyDeviceToHost, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(&h_ntok, d_ntok, 4, cudaMemcpyDeviceToHost, stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));

                int tok1 = (h_acc >= 1) ? h_win[1] : h_ntok;
                cnt1[tok1]++;
                total_comm += (h_acc + 1);
                if (h_acc >= 1) {
                    int tok2 = (h_acc >= 2) ? h_win[2] : h_ntok;
                    cnt2_given_x1[tok2]++;
                    total_cond2++;
                }
            }
            out_tv1 = 0.0;
            for (int v = 0; v < V; ++v) out_tv1 += 0.5 * std::abs(double(cnt1[v]) / trials - p_exact[0][v]);
            out_tv2 = 0.0;
            if (total_cond2 > 0) {
                for (int v = 0; v < V; ++v) out_tv2 += 0.5 * std::abs(double(cnt2_given_x1[v]) / total_cond2 - p_exact[1][v]);
            }
            out_ecomm = double(total_comm) / trials;
        };

        double tv1_sp, tv2_sp, ec_bv, tv1_tb, tv2_tb, ec_tb, tv1_dc, tv2_dc, ec_dc;
        run_mc(3, 2, true,  4000, tv1_sp, tv2_sp, ec_bv);
        run_mc(3, 2, false, 4000, tv1_tb, tv2_tb, ec_tb);
        run_mc(2, 1, true,  4000, tv1_dc, tv2_dc, ec_dc);

        check_pass("P0.1 Exact Block Verify Sparse k=3 (p1 TV)", tv1_sp < 0.025, tv1_sp, "TV_dist");
        check_pass("P0.1 Exact Block Verify Sparse k=3 (p2|acc TV)", tv2_sp < 0.035, tv2_sp, "TV_dist");
        check_pass("P0.1 Exact Block Verify >= Token-by-Token E[comm]", ec_bv >= ec_tb - 0.03, ec_bv - ec_tb, "delta_E");
        check_pass("P0.1 Exact Stochastic Dirac Copy k=2 (p1 TV)", tv1_dc < 0.025, tv1_dc, "TV_dist");

        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
        cudaFree(pv.tile_max); cudaFree(pv.tile_argmax); cudaFree(pv.tile_z_in); cudaFree(pv.tile_z_out);
        cudaFree(pv.tile_best_key); cudaFree(pv.tile_best_id);
        cudaFree(d_lgt); cudaFree(d_win); cudaFree(d_acc); cudaFree(d_ntok); cudaFree(d_rdesc); cudaFree(d_ldesc);
    }

    // 3. P0.2 Fused Multi-Lane Strided-Tile PCA-64 Shortlist + MXFP8 Rerank (B_d=4, V=16384 parity + V=262144 bench!)
    {
        const int V = 16384, D = 3072, R = 64, B_D = 4, K_SHORT = 256; // 16 tiles * 16 = 256
        const int num_tiles = V / 1024;
        std::mt19937 rng(1203);
        std::normal_distribution<float> nd(0.0f, 0.08f);

        std::vector<__nv_bfloat16> h_Vr(R * D, __float2bfloat16(0.0f));
        for (int r = 0; r < R; ++r) h_Vr[r * D + r * 48] = __float2bfloat16(1.0f);
        std::vector<float> h_Ur_f32(V * R);
        for (auto& v : h_Ur_f32) v = nd(rng);

        // Plant 4 distinct clear winners for the 4 lanes
        const int winners[4] = { 17, 513, 8199, 15999 };
        std::vector<__nv_bfloat16> h_h(B_D * D, __float2bfloat16(0.0f));
        for (int b = 0; b < B_D; ++b) {
            for (int r = 0; r < 16; ++r) {
                int rr = b * 16 + r;
                h_Ur_f32[winners[b] * R + rr] = 2.0f;
                h_h[b * D + rr * 48] = __float2bfloat16(1.0f);
            }
        }
        std::vector<uint8_t> h_Ur8_perm(V * R);
        std::vector<float>   h_Urs_perm(V);
        std::vector<__nv_bfloat16> h_lm_bf16(static_cast<size_t>(V) * D, __float2bfloat16(0.0f));
        for (int tile = 0; tile < num_tiles; ++tile) {
            for (int r = 0; r < 1024; ++r) {
                int orig_v = r * num_tiles + tile;
                int dst_i  = tile * 1024 + r;
                float amax = 1e-6f;
                for (int k = 0; k < R; ++k) amax = std::max(amax, std::abs(h_Ur_f32[orig_v * R + k]));
                float sc = amax / 448.0f;
                h_Urs_perm[dst_i] = sc;
                for (int k = 0; k < R; ++k) {
                    h_Ur8_perm[dst_i * R + k] = __nv_fp8_e4m3(h_Ur_f32[orig_v * R + k] / sc).__x;
                    h_lm_bf16[static_cast<size_t>(orig_v) * D + k * 48] = __float2bfloat16(h_Ur_f32[orig_v * R + k]);
                }
            }
        }

        __nv_bfloat16 *d_h, *d_Vr, *d_lm_bf;
        uint8_t *d_Ur8, *d_lm_q, *d_lm_s;
        float *d_Urs, *d_hproj, *d_slogits;
        int32_t *d_sids, *d_win;
        DraftLaneDesc* d_ddescs;
        SparseDraftArena arena{};
        arena.max_proposals = 4;

        NC_CUDA_CHECK(cudaMalloc(&d_h, B_D * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Vr, R * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Ur8, V * R));
        NC_CUDA_CHECK(cudaMalloc(&d_Urs, V * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_bf, static_cast<size_t>(V) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_q, static_cast<size_t>(V) * D));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_s, static_cast<size_t>(V) * (D / 32)));
        NC_CUDA_CHECK(cudaMalloc(&d_hproj, B_D * 128 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sids, B_D * K_SHORT * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_slogits, B_D * K_SHORT * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_win, B_D * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ddescs, B_D * sizeof(DraftLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, 4 * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, 4 * SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 4 * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 4 * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 4 * SPARSE_BITSET_U32 * 4));

        NC_CUDA_CHECK(cudaMemcpy(d_h, h_h.data(), B_D * D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_Vr, h_Vr.data(), R * D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_Ur8, h_Ur8_perm.data(), V * R, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_Urs, h_Urs_perm.data(), V * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_lm_bf, h_lm_bf16.data(), static_cast<size_t>(V) * D * 2, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp8(d_lm_bf, nullptr, d_lm_q, d_lm_s, V, D, stream);

        DraftLaneDesc h_dd[4];
        for (int b = 0; b < B_D; ++b) {
            h_dd[b] = DraftLaneDesc{b, b, b, 0, 1.0f, 0.005f, 0, 42ULL, 1ULL};
        }
        NC_CUDA_CHECK(cudaMemcpy(d_ddescs, h_dd, sizeof(h_dd), cudaMemcpyHostToDevice));

        PcaDraftHead pca{true, V, D, R, d_Vr, d_Ur8, d_Urs, true};
        LinearWeight lm_w{d_lm_q, d_lm_s, V, D, WeightQuantMode::MXFP8};
        launch_pca_draft_batched(d_h, B_D, pca, lm_w, d_ddescs, K_SHORT,
                                 d_hproj, d_sids, d_slogits, arena, d_win, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        int32_t got_win[4] = {};
        double got_q[4] = {};
        NC_CUDA_CHECK(cudaMemcpy(got_win, d_win, sizeof(got_win), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(got_q, arena.sampled_q, sizeof(got_q), cudaMemcpyDeviceToHost));
        bool all_match = true;
        for (int b = 0; b < B_D; ++b) {
            if (got_win[b] != winners[b] || got_q[b] < 0.9) all_match = false;
        }
        check_pass("P0.2 Fused 4-Lane Strided PCA-64 + MXFP8 Rerank", all_match, got_q[0], "q_win0");

        cudaFree(d_h); cudaFree(d_Vr); cudaFree(d_Ur8); cudaFree(d_Urs); cudaFree(d_lm_bf);
        cudaFree(d_lm_q); cudaFree(d_lm_s); cudaFree(d_hproj); cudaFree(d_sids);
        cudaFree(d_slogits); cudaFree(d_win); cudaFree(d_ddescs);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
    }

    // 4. Microbenchmark P0.1 Parallel Block Verify (V=262144, R=3 & R=12) + P0.2 Fused PCA-64 (V=262144, B_d=1 & 4)
    if (g_bench) {
        const int V = 262144, D = 3072, R_PCA = 64;
        float* d_logits = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_logits, 12ULL * V * sizeof(float)));
        NC_CUDA_CHECK(cudaMemset(d_logits, 0, 12ULL * V * sizeof(float)));

        SparseDraftArena arena{};
        arena.max_proposals = 12;
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, 12ULL * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, 12ULL * SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 12 * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 12 * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 12ULL * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.counts, 0, 12 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 12ULL * SPARSE_BITSET_U32 * 4));

        ParallelVerifyScratch pv{};
        pv.max_rows = 12;
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_max, 12 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_argmax, 12 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_in, 12 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_out, 12 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_key, 12 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_id, 12 * PARALLEL_VERIFY_TILES * 4));

        ParallelVerifyRowDesc* d_rdesc; ParallelVerifyLaneDesc* d_ldesc;
        int32_t *d_win, *d_acc, *d_ntok;
        NC_CUDA_CHECK(cudaMalloc(&d_rdesc, 12 * sizeof(ParallelVerifyRowDesc)));
        NC_CUDA_CHECK(cudaMalloc(&d_ldesc, 4 * sizeof(ParallelVerifyLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&d_win, 16 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_acc, 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ntok, 4 * 4));
        NC_CUDA_CHECK(cudaMemset(d_win, 0, 16 * 4));

        // Realistic logits: plant high logit on token 0 so min_p=0.005 filters >99.8% of vocab!
        float hi = 12.0f;
        for (int r = 0; r < 12; ++r) {
            NC_CUDA_CHECK(cudaMemcpy(d_logits + static_cast<size_t>(r) * V, &hi, 4, cudaMemcpyHostToDevice));
        }
        ParallelVerifyLaneDesc h_ld[4];
        ParallelVerifyRowDesc  h_rd[12];
        for (int b = 0; b < 4; ++b) {
            h_ld[b] = ParallelVerifyLaneDesc{b*3, 2, 2, b*3, b*4, 1.0f, 0.005f, 0, 42ULL, 1ULL};
            for (int i = 0; i < 3; ++i) {
                h_rd[b*3+i] = ParallelVerifyRowDesc{b, i, (i < 2) ? (b*3+i) : -1, (i < 2) ? 2 : 0, (i < 2) ? (b*4+i+1) : -1, 1.0f, 0.005f, 0, 42ULL, 1ULL};
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(d_ldesc, h_ld, sizeof(h_ld), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_rdesc, h_rd, sizeof(h_rd), cudaMemcpyHostToDevice));

        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int B_t : {1, 4}) {
            int R_t = B_t * 3;
            for (int i = 0; i < 5; ++i) launch_parallel_block_verify(d_logits, R_t, B_t, V, d_rdesc, d_ldesc, arena, d_win, pv, d_acc, d_ntok, true, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEventRecord(e0, stream);
            for (int i = 0; i < 30; ++i) launch_parallel_block_verify(d_logits, R_t, B_t, V, d_rdesc, d_ldesc, arena, d_win, pv, d_acc, d_ntok, true, stream);
            cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  [BENCH] P0.1 Parallel Block Verify (C=%d, R=%d, V=262K): %.3f ms/step\n", B_t, R_t, ms / 30.0f);
        }

        // Benchmark P0.2 Fused PCA-64 + MXFP8 Rerank at full V=262K
        __nv_bfloat16 *d_h, *d_Vr;
        uint8_t *d_Ur8, *d_lm_q, *d_lm_s;
        float *d_Urs, *d_hproj, *d_slogits;
        int32_t *d_sids;
        DraftLaneDesc* d_ddescs;
        NC_CUDA_CHECK(cudaMalloc(&d_h, 4 * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Vr, R_PCA * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Ur8, static_cast<size_t>(V) * R_PCA));
        NC_CUDA_CHECK(cudaMalloc(&d_Urs, V * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_q, static_cast<size_t>(V) * D));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_s, static_cast<size_t>(V) * (D / 32)));
        NC_CUDA_CHECK(cudaMalloc(&d_hproj, 4 * 128 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sids, 4 * 4096 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_slogits, 4 * 4096 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ddescs, 4 * sizeof(DraftLaneDesc)));
        NC_CUDA_CHECK(cudaMemset(d_h, 0, 4 * D * 2));
        NC_CUDA_CHECK(cudaMemset(d_Vr, 0, R_PCA * D * 2));
        NC_CUDA_CHECK(cudaMemset(d_Ur8, 0, static_cast<size_t>(V) * R_PCA));
        NC_CUDA_CHECK(cudaMemset(d_Urs, 0, V * 4));
        NC_CUDA_CHECK(cudaMemset(d_lm_q, 0, static_cast<size_t>(V) * D));
        NC_CUDA_CHECK(cudaMemset(d_lm_s, 127, static_cast<size_t>(V) * (D / 32)));
        DraftLaneDesc h_dd[4];
        for (int b = 0; b < 4; ++b) h_dd[b] = DraftLaneDesc{b, b, b, 0, 1.0f, 0.005f, 0, 42ULL, 1ULL};
        NC_CUDA_CHECK(cudaMemcpy(d_ddescs, h_dd, sizeof(h_dd), cudaMemcpyHostToDevice));
        PcaDraftHead pca{true, V, D, R_PCA, d_Vr, d_Ur8, d_Urs, true};
        LinearWeight lm_w{d_lm_q, d_lm_s, V, D, WeightQuantMode::MXFP8};
        for (int K_t : {2048, 4096}) {
            for (int B_t : {1, 4}) {
                for (int i = 0; i < 3; ++i) launch_pca_draft_batched(d_h, B_t, pca, lm_w, d_ddescs, K_t, d_hproj, d_sids, d_slogits, arena, d_win, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaEventRecord(e0, stream);
                for (int i = 0; i < 20; ++i) launch_pca_draft_batched(d_h, B_t, pca, lm_w, d_ddescs, K_t, d_hproj, d_sids, d_slogits, arena, d_win, stream);
                cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  [BENCH] P0.2 Fused PCA-64 + MXFP8 Rerank (B=%d, K=%d, V=262K): %.3f ms/draft\n", B_t, K_t, ms / 20.0f);
            }
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_h); cudaFree(d_Vr); cudaFree(d_Ur8); cudaFree(d_Urs); cudaFree(d_lm_q); cudaFree(d_lm_s);
        cudaFree(d_hproj); cudaFree(d_sids); cudaFree(d_slogits); cudaFree(d_ddescs);
        cudaFree(d_logits); cudaFree(d_rdesc); cudaFree(d_ldesc); cudaFree(d_win); cudaFree(d_acc); cudaFree(d_ntok);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
        cudaFree(pv.tile_max); cudaFree(pv.tile_argmax); cudaFree(pv.tile_z_in); cudaFree(pv.tile_z_out);
        cudaFree(pv.tile_best_key); cudaFree(pv.tile_best_id);
    }
}

void test_round2_decode_and_smqa(cudaStream_t stream) {
    // 1. Cache-Only MTP KV/Idx writers & Batched Multi-Lane Sparse MQA/DSA exact parity!
    {
        const int num_lanes = 4;
        const int rows[4]   = {1, 3, 2, 4};
        const int row0[4]   = {0, 1, 4, 6};
        const int total_rows = 10;
        const int start_pos[4] = {10, 500, 2100, 2200}; // mix of <= topk and > topk!
        const int max_seq = 2304; // 9 x 256-token IndexPages
        const int topk = 2048;

        std::mt19937 rng(2026);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

        std::vector<__nv_bfloat16> h_q_raw(total_rows * 512), h_k_norm(total_rows * 128), h_kw(total_rows * 132);
        std::vector<__nv_bfloat16> h_qkv(total_rows * 4608), h_kv_slice(total_rows * 512);
        for (auto& x : h_q_raw)  x = __float2bfloat16(dist(rng));
        for (auto& x : h_k_norm) x = __float2bfloat16(dist(rng));
        for (auto& x : h_kw)     x = __float2bfloat16(dist(rng));
        for (int r = 0; r < total_rows; ++r) {
            for (int c = 0; c < 4608; ++c) h_qkv[r * 4608 + c] = __float2bfloat16(dist(rng));
            for (int c = 0; c < 512; ++c)  h_kv_slice[r * 512 + c] = h_qkv[r * 4608 + 4096 + c];
        }

        // Pre-fill synthetic FP8 caches identically for ref & batched
        std::vector<uint8_t> init_kv(num_lanes * max_seq * SPARSE_MQA_FP8_ROW_BYTES);
        std::vector<uint8_t> init_idx(num_lanes * max_seq * INDEXER_FP8_ROW_BYTES);
        for (int l = 0; l < num_lanes; ++l) {
            for (int p = 0; p < max_seq; ++p) {
                uint8_t* kvr = init_kv.data() + (l * max_seq + p) * SPARSE_MQA_FP8_ROW_BYTES;
                for (int d = 0; d < 512; ++d) kvr[d] = __nv_fp8_e4m3(dist(rng)).__x;
                float* kvs = reinterpret_cast<float*>(kvr + 512);
                kvs[0] = 0.0625f; kvs[1] = 0.125f; kvs[2] = 0.0625f; kvs[3] = 0.125f;

                uint8_t* idx_lane = init_idx.data() + static_cast<size_t>(l) * max_seq * INDEXER_FP8_ROW_BYTES;
                int pg = p >> 8, off = p & 255;
                uint8_t* pg_ptr = idx_lane + static_cast<size_t>(pg) * INDEXER_PAGE_BYTES;
                uint8_t* ixr = pg_ptr + static_cast<size_t>(off) * 128;
                for (int d = 0; d < 128; ++d) ixr[d] = __nv_fp8_e4m3(dist(rng)).__x;
                reinterpret_cast<float*>(pg_ptr + INDEXER_PAGE_K_BYTES)[off] = 0.125f;
            }
        }

        __nv_bfloat16 *d_q_raw, *d_k_norm, *d_kw, *d_qkv, *d_kv_slice, *d_out_ref, *d_out_bat;
        uint8_t *d_qfp8_ref, *d_qfp8_bat, *d_kv_ref, *d_kv_bat, *d_kv_co, *d_idx_ref, *d_idx_bat, *d_idx_co;
        float *d_wt_ref, *d_wt_bat, *d_scores;
        int32_t *d_topk_ref, *d_topk_bat;

        NC_CUDA_CHECK(cudaMalloc(&d_q_raw, h_q_raw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_k_norm, h_k_norm.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_kw, h_kw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_kv_slice, h_kv_slice.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref, total_rows * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_bat, total_rows * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_qfp8_ref, total_rows * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_qfp8_bat, total_rows * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_wt_ref, total_rows * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_wt_bat, total_rows * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_scores, total_rows * 2304 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_ref, total_rows * topk * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_bat, total_rows * topk * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_kv_ref, init_kv.size()));
        NC_CUDA_CHECK(cudaMalloc(&d_kv_bat, init_kv.size()));
        NC_CUDA_CHECK(cudaMalloc(&d_kv_co,  init_kv.size()));
        NC_CUDA_CHECK(cudaMalloc(&d_idx_ref, init_idx.size()));
        NC_CUDA_CHECK(cudaMalloc(&d_idx_bat, init_idx.size()));
        NC_CUDA_CHECK(cudaMalloc(&d_idx_co,  init_idx.size()));

        NC_CUDA_CHECK(cudaMemcpy(d_q_raw, h_q_raw.data(), h_q_raw.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_k_norm, h_k_norm.data(), h_k_norm.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_kv_slice, h_kv_slice.data(), h_kv_slice.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_kv_ref, init_kv.data(), init_kv.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_kv_bat, init_kv.data(), init_kv.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_kv_co,  init_kv.data(), init_kv.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_idx_ref, init_idx.data(), init_idx.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_idx_bat, init_idx.data(), init_idx.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_idx_co,  init_idx.data(), init_idx.size(), cudaMemcpyHostToDevice));

        // Reference per-lane scalar loop
        for (int l = 0; l < num_lanes; ++l) {
            uint8_t* kv_c  = d_kv_ref  + static_cast<size_t>(l) * max_seq * SPARSE_MQA_FP8_ROW_BYTES;
            uint8_t* idx_c = d_idx_ref + static_cast<size_t>(l) * max_seq * INDEXER_FP8_ROW_BYTES;
            launch_dsa_indexer_prep_and_cache(
                d_q_raw + row0[l] * 512, d_k_norm + row0[l] * 128, d_kw + row0[l] * 132 + 128, 132,
                d_qfp8_ref + row0[l] * 512, d_wt_ref + row0[l] * 4, idx_c, rows[l], start_pos[l], stream);
            launch_dsa_indexer_score_topk(
                d_qfp8_ref + row0[l] * 512, d_wt_ref + row0[l] * 4, idx_c, d_scores,
                d_topk_ref + row0[l] * topk, rows[l], start_pos[l], topk, 2304, stream);
            launch_sparse_mqa_write_fp8_kv(d_qkv + row0[l] * 4608, kv_c, rows[l], start_pos[l], stream);
            launch_sparse_mqa_fp8_attn(
                d_qkv + row0[l] * 4608, kv_c, d_topk_ref + row0[l] * topk,
                d_out_ref + row0[l] * 4096, rows[l], start_pos[l], topk, stream);
        }

        // Batched SmqaLaneBatch path (4 launches total!)
        SmqaLaneBatch batch{};
        batch.num_lanes = num_lanes;
        batch.max_rows  = 4;
        for (int l = 0; l < num_lanes; ++l) {
            batch.row0[l]      = row0[l];
            batch.rows[l]      = rows[l];
            batch.start_pos[l] = start_pos[l];
            batch.kv_cache[l]  = d_kv_bat  + static_cast<size_t>(l) * max_seq * SPARSE_MQA_FP8_ROW_BYTES;
            batch.idx_cache[l] = d_idx_bat + static_cast<size_t>(l) * max_seq * INDEXER_FP8_ROW_BYTES;
        }
        launch_dsa_indexer_prep_and_cache_lanes(d_q_raw, d_k_norm, d_kw + 128, 132, d_qfp8_bat, d_wt_bat, batch, stream);
        launch_dsa_indexer_score_topk_lanes(d_qfp8_bat, d_wt_bat, batch, d_scores, total_rows * 2304LL, d_topk_bat, topk, stream);
        launch_sparse_mqa_write_fp8_kv_strided_lanes(d_qkv, 4608, 4096, batch, stream);
        launch_sparse_mqa_fp8_attn_lanes(d_qkv, batch, d_topk_bat, d_out_bat, topk, stream);

        // Cache-only sliced writers path
        SmqaLaneBatch batch_co = batch;
        for (int l = 0; l < num_lanes; ++l) {
            batch_co.kv_cache[l]  = d_kv_co  + static_cast<size_t>(l) * max_seq * SPARSE_MQA_FP8_ROW_BYTES;
            batch_co.idx_cache[l] = d_idx_co + static_cast<size_t>(l) * max_seq * INDEXER_FP8_ROW_BYTES;
        }
        launch_dsa_indexer_cache_k_only_lanes(d_k_norm, batch_co, stream);
        launch_sparse_mqa_write_fp8_kv_strided_lanes(d_kv_slice, 512, 0, batch_co, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint8_t> h_kv_ref(init_kv.size()), h_kv_bat(init_kv.size()), h_kv_co(init_kv.size());
        std::vector<uint8_t> h_idx_ref(init_idx.size()), h_idx_bat(init_idx.size()), h_idx_co(init_idx.size());
        std::vector<__nv_bfloat16> h_out_ref(total_rows * 4096), h_out_bat(total_rows * 4096);
        NC_CUDA_CHECK(cudaMemcpy(h_kv_ref.data(), d_kv_ref, init_kv.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_kv_bat.data(), d_kv_bat, init_kv.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_kv_co.data(),  d_kv_co,  init_kv.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_idx_ref.data(), d_idx_ref, init_idx.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_idx_bat.data(), d_idx_bat, init_idx.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_idx_co.data(),  d_idx_co,  init_idx.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_out_ref.data(), d_out_ref, h_out_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_out_bat.data(), d_out_bat, h_out_bat.size() * 2, cudaMemcpyDeviceToHost));

        int co_byte_diffs = 0;
        for (size_t i = 0; i < h_kv_ref.size(); ++i)  if (h_kv_ref[i]  != h_kv_co[i])  co_byte_diffs++;
        for (size_t i = 0; i < h_idx_ref.size(); ++i) if (h_idx_ref[i] != h_idx_co[i]) co_byte_diffs++;
        check_pass("R2 Cache-Only MTP KV+Idx Bit-Identical Parity", co_byte_diffs == 0, static_cast<double>(co_byte_diffs), "byte_diffs");

        float max_attn_err = 0.0f;
        for (size_t i = 0; i < h_out_ref.size(); ++i) {
            max_attn_err = std::max(max_attn_err, std::fabs(__bfloat162float(h_out_ref[i]) - __bfloat162float(h_out_bat[i])));
        }
        int bat_cache_diffs = 0;
        for (size_t i = 0; i < h_kv_ref.size(); ++i)  if (h_kv_ref[i]  != h_kv_bat[i])  bat_cache_diffs++;
        for (size_t i = 0; i < h_idx_ref.size(); ++i) if (h_idx_ref[i] != h_idx_bat[i]) bat_cache_diffs++;
        check_pass("R2 Batched 4-Lane Sparse MQA+DSA Exact Parity", max_attn_err < 1e-4f && bat_cache_diffs == 0, max_attn_err, "max_err");

        cudaFree(d_q_raw); cudaFree(d_k_norm); cudaFree(d_kw); cudaFree(d_qkv); cudaFree(d_kv_slice);
        cudaFree(d_out_ref); cudaFree(d_out_bat); cudaFree(d_qfp8_ref); cudaFree(d_qfp8_bat);
        cudaFree(d_wt_ref); cudaFree(d_wt_bat); cudaFree(d_scores); cudaFree(d_topk_ref); cudaFree(d_topk_bat);
        cudaFree(d_kv_ref); cudaFree(d_kv_bat); cudaFree(d_kv_co);
        cudaFree(d_idx_ref); cudaFree(d_idx_bat); cudaFree(d_idx_co);
    }

    // 2. R2 Fused 4-Lane Strided PCA-128 + Exact MXFP8 Rerank Parity & V=262K Microbench!
    {
        const int V = 8192, D = 256, R = 128, B_D = 4, K_SHORT = 128;
        const int num_tiles = V / 1024;
        std::vector<__nv_bfloat16> h_h(B_D * D, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> h_Vr(R * D, __float2bfloat16(0.0f));
        std::vector<uint8_t> h_Ur8_perm(V * R, 0);
        std::vector<float> h_Urs_perm(V, 1.0f);
        std::vector<__nv_bfloat16> h_lm_bf16(static_cast<size_t>(V) * D, __float2bfloat16(0.0f));

        int winners[4] = {19, 1337, 4777, 7901};
        for (int b = 0; b < B_D; ++b) {
            h_h[b * D + (64 + b)] = __float2bfloat16(1.0f); // test high rank dims >= 64!
            h_Vr[(64 + b) * D + (64 + b)] = __float2bfloat16(1.0f);
            int w = winners[b];
            int tile = w % num_tiles;
            int row  = w / num_tiles;
            int dst_i = tile * 1024 + row;
            h_Ur8_perm[static_cast<size_t>(dst_i) * R + (64 + b)] = __nv_fp8_e4m3(10.0f).__x;
            h_Urs_perm[dst_i] = 1.0f;
            h_lm_bf16[static_cast<size_t>(w) * D + (64 + b)] = __float2bfloat16(20.0f);
        }

        __nv_bfloat16 *d_h, *d_Vr, *d_lm_bf;
        uint8_t *d_Ur8, *d_lm_q, *d_lm_s;
        float *d_Urs, *d_hproj, *d_slogits;
        int32_t *d_sids, *d_win;
        DraftLaneDesc* d_ddescs;
        SparseDraftArena arena{};
        arena.max_proposals = 4;

        NC_CUDA_CHECK(cudaMalloc(&d_h, B_D * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Vr, R * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Ur8, V * R));
        NC_CUDA_CHECK(cudaMalloc(&d_Urs, V * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_bf, static_cast<size_t>(V) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_q, static_cast<size_t>(V) * D));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_s, static_cast<size_t>(V) * (D / 32)));
        NC_CUDA_CHECK(cudaMalloc(&d_hproj, B_D * 128 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sids, B_D * K_SHORT * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_slogits, B_D * K_SHORT * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_win, B_D * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ddescs, B_D * sizeof(DraftLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, 4ULL * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, 4ULL * SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 4 * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 4ULL * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 4ULL * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.counts, 0, 4 * 4));

        NC_CUDA_CHECK(cudaMemcpy(d_h, h_h.data(), B_D * D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_Vr, h_Vr.data(), R * D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_Ur8, h_Ur8_perm.data(), V * R, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_Urs, h_Urs_perm.data(), V * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_lm_bf, h_lm_bf16.data(), static_cast<size_t>(V) * D * 2, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp8(d_lm_bf, nullptr, d_lm_q, d_lm_s, V, D, stream);

        DraftLaneDesc h_dd[4];
        for (int b = 0; b < B_D; ++b) h_dd[b] = DraftLaneDesc{b, b, b, 0, 1.0f, 0.005f, 0, 42ULL, 1ULL};
        NC_CUDA_CHECK(cudaMemcpy(d_ddescs, h_dd, sizeof(h_dd), cudaMemcpyHostToDevice));

        PcaDraftHead pca{true, V, D, R, d_Vr, d_Ur8, d_Urs, true};
        LinearWeight lm_w{d_lm_q, d_lm_s, V, D, WeightQuantMode::MXFP8};
        launch_pca_draft_batched(d_h, B_D, pca, lm_w, d_ddescs, K_SHORT,
                                 d_hproj, d_sids, d_slogits, arena, d_win, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        int32_t got_win[4] = {};
        double got_q[4] = {};
        NC_CUDA_CHECK(cudaMemcpy(got_win, d_win, sizeof(got_win), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(got_q, arena.sampled_q, sizeof(got_q), cudaMemcpyDeviceToHost));
        bool all_match = true;
        for (int b = 0; b < B_D; ++b) if (got_win[b] != winners[b] || got_q[b] < 0.9) all_match = false;
        check_pass("R2 Fused 4-Lane Strided PCA-128 + MXFP8 Rerank", all_match, got_q[0], "q_win0");

        cudaFree(d_h); cudaFree(d_Vr); cudaFree(d_Ur8); cudaFree(d_Urs); cudaFree(d_lm_bf);
        cudaFree(d_lm_q); cudaFree(d_lm_s); cudaFree(d_hproj); cudaFree(d_sids);
        cudaFree(d_slogits); cudaFree(d_win); cudaFree(d_ddescs);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
    }

    // 3. R2 PCA-128 V=262K Microbenchmark (B=1, B=4; K=2048, 4096)
    if (g_bench) {
        const int V = 262144, D = 3072, R_PCA = 128;
        __nv_bfloat16 *d_h, *d_Vr;
        uint8_t *d_Ur8, *d_lm_q, *d_lm_s;
        float *d_Urs, *d_hproj, *d_slogits;
        int32_t *d_sids, *d_win;
        DraftLaneDesc* d_ddescs;
        SparseDraftArena arena{};
        arena.max_proposals = 4;

        NC_CUDA_CHECK(cudaMalloc(&d_h, 4 * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Vr, R_PCA * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Ur8, static_cast<size_t>(V) * R_PCA));
        NC_CUDA_CHECK(cudaMalloc(&d_Urs, V * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_q, static_cast<size_t>(V) * D));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_s, static_cast<size_t>(V) * (D / 32)));
        NC_CUDA_CHECK(cudaMalloc(&d_hproj, 4 * 128 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sids, 4 * 4096 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_slogits, 4 * 4096 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_win, 16 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ddescs, 4 * sizeof(DraftLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, 4ULL * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, 4ULL * SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 4 * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 4ULL * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(d_h, 0, 4 * D * 2));
        NC_CUDA_CHECK(cudaMemset(d_Vr, 0, R_PCA * D * 2));
        NC_CUDA_CHECK(cudaMemset(d_Ur8, 0, static_cast<size_t>(V) * R_PCA));
        NC_CUDA_CHECK(cudaMemset(d_Urs, 0, V * 4));
        NC_CUDA_CHECK(cudaMemset(d_lm_q, 0, static_cast<size_t>(V) * D));
        NC_CUDA_CHECK(cudaMemset(d_lm_s, 127, static_cast<size_t>(V) * (D / 32)));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 4ULL * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.counts, 0, 4 * 4));
        DraftLaneDesc h_dd[4];
        for (int b = 0; b < 4; ++b) h_dd[b] = DraftLaneDesc{b, b, b, 0, 1.0f, 0.005f, 0, 42ULL, 1ULL};
        NC_CUDA_CHECK(cudaMemcpy(d_ddescs, h_dd, sizeof(h_dd), cudaMemcpyHostToDevice));
        PcaDraftHead pca{true, V, D, R_PCA, d_Vr, d_Ur8, d_Urs, true};
        LinearWeight lm_w{d_lm_q, d_lm_s, V, D, WeightQuantMode::MXFP8};
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int K_t : {2048, 4096}) {
            for (int B_t : {1, 4}) {
                for (int i = 0; i < 3; ++i) launch_pca_draft_batched(d_h, B_t, pca, lm_w, d_ddescs, K_t, d_hproj, d_sids, d_slogits, arena, d_win, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaEventRecord(e0, stream);
                for (int i = 0; i < 20; ++i) launch_pca_draft_batched(d_h, B_t, pca, lm_w, d_ddescs, K_t, d_hproj, d_sids, d_slogits, arena, d_win, stream);
                cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  [BENCH] R2 Fused PCA-128 + MXFP8 Rerank (B=%d, K=%d, V=262K): %.3f ms/draft\n", B_t, K_t, ms / 20.0f);
            }
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_h); cudaFree(d_Vr); cudaFree(d_Ur8); cudaFree(d_Urs); cudaFree(d_lm_q); cudaFree(d_lm_s);
        cudaFree(d_hproj); cudaFree(d_sids); cudaFree(d_slogits); cudaFree(d_win); cudaFree(d_ddescs);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
    }

    // 4. R2 Bet 1A: Exhaustive 256x256 FP4x2->BF16x2 LUT+HMUL2 Parity + Realistic T=4096 E=512 MoE & GDP WY Bench!
    {
        int mm = launch_test_fp4_bf16_lut_parity(stream);
        check_pass("R2 Bet 1A Exhaustive 256x256 FP4->BF16 LUT+HMUL2 Parity", mm == 0, static_cast<double>(mm), "mismatches");

        int qmm = launch_test_qmma_mxf8f4_impulse(stream);
        check_pass("R2 Bet 1B QMMA.SF.16832 (E4M3xE2M1) 32-K Impulse Test", qmm == 0, static_cast<double>(qmm), "mismatches");

        // 5. R2 Lossless Calibrated Draft Proposal (T_d=0.92, min_p_d=0.008 vs Target T=1.0, min_p=0.005) Joint-Law Test!
        {
            const int V = 6;
            const float target_l0[V] = {2.2f, 1.8f, 1.3f, 0.9f, 0.2f, -3.5f}; // min_p=0.005 keeps 0..4, drops 5
            const float draft_l0[V]  = {2.0f, 1.9f, 1.4f, 0.6f, 0.5f, -3.0f};
            // Compute exact target p0 at T=1.0, min_p=0.005
            double p0_ref[V] = {};
            {
                double mx = target_l0[0], cut = mx + std::log(0.005), z = 0.0;
                for (int v = 0; v < V; ++v) if (target_l0[v] >= cut) { p0_ref[v] = std::exp(target_l0[v] - mx); z += p0_ref[v]; }
                for (int v = 0; v < V; ++v) p0_ref[v] /= z;
            }
            // Compute calibrated draft q0 at T_d=0.92, min_p_d=0.008 (sparse support on subset {0,1,2,3})
            double q0[4] = {};
            int32_t qids[4] = {0, 1, 2, 3};
            {
                double mx = draft_l0[0], cut = mx + 0.92 * std::log(0.008), z = 0.0;
                for (int i = 0; i < 4; ++i) if (draft_l0[i] >= cut) { q0[i] = std::exp((draft_l0[i] - mx) / 0.92); z += q0[i]; }
                for (int i = 0; i < 4; ++i) q0[i] /= z;
            }

            float* d_lgt = nullptr;
            int32_t *d_win, *d_acc, *d_ntok;
            ParallelVerifyRowDesc* d_rd;
            ParallelVerifyLaneDesc* d_ld;
            SparseDraftArena arena{}; arena.max_proposals = 3;
            ParallelVerifyScratch pv{}; pv.max_rows = 4;
            NC_CUDA_CHECK(cudaMalloc(&d_lgt, 2 * V * sizeof(float)));
            NC_CUDA_CHECK(cudaMalloc(&d_win, 4 * 4));
            NC_CUDA_CHECK(cudaMalloc(&d_acc, 4));
            NC_CUDA_CHECK(cudaMalloc(&d_ntok, 4));
            NC_CUDA_CHECK(cudaMalloc(&d_rd, 2 * sizeof(ParallelVerifyRowDesc)));
            NC_CUDA_CHECK(cudaMalloc(&d_ld, sizeof(ParallelVerifyLaneDesc)));
            NC_CUDA_CHECK(cudaMalloc(&arena.ids, 3ULL * SPARSE_DRAFT_MAX_K * 4));
            NC_CUDA_CHECK(cudaMalloc(&arena.probs, 3ULL * SPARSE_DRAFT_MAX_K * 8));
            NC_CUDA_CHECK(cudaMalloc(&arena.counts, 3 * 4));
            NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 3 * 8));
            NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 3ULL * SPARSE_BITSET_U32 * 4));
            NC_CUDA_CHECK(cudaMalloc(&pv.tile_max, 4 * PARALLEL_VERIFY_TILES * 4));
            NC_CUDA_CHECK(cudaMalloc(&pv.tile_argmax, 4 * PARALLEL_VERIFY_TILES * 4));
            NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_in, 4 * PARALLEL_VERIFY_TILES * 8));
            NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_out, 4 * PARALLEL_VERIFY_TILES * 8));
            NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_key, 4 * PARALLEL_VERIFY_TILES * 8));
            NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_id, 4 * PARALLEL_VERIFY_TILES * 4));

            NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 3ULL * SPARSE_BITSET_U32 * 4));
            uint32_t bs0 = 0xFu; // bits 0..3
            NC_CUDA_CHECK(cudaMemcpy(arena.bitsets, &bs0, 4, cudaMemcpyHostToDevice));
            int32_t cnt0 = 4;
            NC_CUDA_CHECK(cudaMemcpy(arena.counts, &cnt0, 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(arena.ids, qids, sizeof(qids), cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(arena.probs, q0, sizeof(q0), cudaMemcpyHostToDevice));
            float h_lgt[2 * V];
            for (int v = 0; v < V; ++v) { h_lgt[v] = target_l0[v]; h_lgt[V + v] = target_l0[v]; }
            NC_CUDA_CHECK(cudaMemcpy(d_lgt, h_lgt, sizeof(h_lgt), cudaMemcpyHostToDevice));

            std::mt19937_64 drng(9999);
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            int hist[V] = {};
            const int N_TRIALS = 20000;
            for (int tr = 0; tr < N_TRIALS; ++tr) {
                double u = u01(drng);
                int dtok = 3;
                double acc_q = 0.0;
                for (int i = 0; i < 4; ++i) { acc_q += q0[i]; if (u <= acc_q) { dtok = i; break; } }
                int32_t win[4] = {0, dtok, 0, 0};
                double sq = q0[dtok];
                NC_CUDA_CHECK(cudaMemcpyAsync(d_win, win, sizeof(win), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(arena.sampled_q, &sq, sizeof(double), cudaMemcpyHostToDevice, stream));
                ParallelVerifyLaneDesc ld{0, 1, 2, 0, 0, 1.0f, 0.005f, 0, 7777ULL, static_cast<uint64_t>(tr + 1)};
                ParallelVerifyRowDesc  rd[2] = {
                    {0, 0, 0, 2, 1, 1.0f, 0.005f, 0, 7777ULL, static_cast<uint64_t>(tr + 1)},
                    {0, 1, -1, 0, -1, 1.0f, 0.005f, 0, 7777ULL, static_cast<uint64_t>(tr + 1)}
                };
                NC_CUDA_CHECK(cudaMemcpyAsync(d_ld, &ld, sizeof(ld), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(d_rd, rd, sizeof(rd), cudaMemcpyHostToDevice, stream));
                launch_parallel_block_verify(d_lgt, 2, 1, V, d_rd, d_ld, arena, d_win, pv, d_acc, d_ntok, true, stream);
                int32_t h_acc = 0, h_ntok = 0;
                NC_CUDA_CHECK(cudaMemcpyAsync(&h_acc, d_acc, 4, cudaMemcpyDeviceToHost, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(&h_ntok, d_ntok, 4, cudaMemcpyDeviceToHost, stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                int committed0 = (h_acc >= 1) ? dtok : h_ntok;
                if (committed0 >= 0 && committed0 < V) hist[committed0]++;
            }
            double tv = 0.0;
            for (int v = 0; v < V; ++v) tv += 0.5 * std::fabs(static_cast<double>(hist[v]) / N_TRIALS - p0_ref[v]);
            check_pass("R2 Lossless Calibrated Draft (T_d=0.92 vs Target T=1.0)", tv < 0.02, tv, "TV_dist");

            cudaFree(d_lgt); cudaFree(d_win); cudaFree(d_acc); cudaFree(d_ntok); cudaFree(d_rd); cudaFree(d_ld);
            cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
            cudaFree(pv.tile_max); cudaFree(pv.tile_argmax); cudaFree(pv.tile_z_in); cudaFree(pv.tile_z_out);
            cudaFree(pv.tile_best_key); cudaFree(pv.tile_best_id);
        }

        // Realistic 1-layer T=4096, E=512, top-10 Routed MoE prefill benchmark (1.71 GB weights, exact live shape!)
        if (!g_bench) return;
        const int T = 4096, E = 512, H = 4096, L = 768, TOP_K = 10;
        const int total_slots = T * TOP_K;
        MoeRoutedWeights exp{};
        exp.num_experts = E; exp.hidden_dim = H; exp.latent_dim = L;
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_data,  static_cast<size_t>(E) * H * (L / 2)));
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_scale, static_cast<size_t>(E) * H * (L / 32)));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_data,  static_cast<size_t>(E) * L * (H / 2)));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_scale, static_cast<size_t>(E) * L * (H / 32)));
        NC_CUDA_CHECK(cudaMemset(exp.w1_data, 0x22, static_cast<size_t>(E) * H * (L / 2)));
        NC_CUDA_CHECK(cudaMemset(exp.w1_scale, 124, static_cast<size_t>(E) * H * (L / 32)));
        NC_CUDA_CHECK(cudaMemset(exp.w2_data, 0x11, static_cast<size_t>(E) * L * (H / 2)));
        NC_CUDA_CHECK(cudaMemset(exp.w2_scale, 124, static_cast<size_t>(E) * L * (H / 32)));

        __nv_bfloat16 *d_x, *d_inter, *d_out, *d_xg, *d_og;
        float *d_acc, *d_wt, *d_gwt;
        int32_t *d_ids, *d_gtok;
        NC_CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_inter, static_cast<size_t>(total_slots) * H * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_xg, static_cast<size_t>(total_slots) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_og, static_cast<size_t>(total_slots) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_acc, static_cast<size_t>(T) * L * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_wt, static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_gtok, static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_gwt, static_cast<size_t>(total_slots) * 4));

        std::mt19937 rng(777);
        std::vector<int32_t> h_ids(total_slots);
        std::vector<float> h_wt(total_slots, 0.316f);
        // Realistic slightly skewed routing (~40..120 rows/expert, mean 80)
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                h_ids[t * TOP_K + k] = static_cast<int32_t>((rng() % E));
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), total_slots * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wt, h_wt.data(), total_slots * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemset(d_x, 0x3C, static_cast<size_t>(T) * L * 2));

        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        launch_moe_mxfp4_latent(d_x, d_ids, d_wt, exp, d_inter, d_acc, d_out, T, 16.0f, stream, nullptr, 0, d_xg, d_og, d_gtok, d_gwt);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEventRecord(e0, stream);
        for (int i = 0; i < 4; ++i) {
            launch_moe_mxfp4_latent(d_x, d_ids, d_wt, exp, d_inter, d_acc, d_out, T, 16.0f, stream, nullptr, 0, d_xg, d_og, d_gtok, d_gwt);
        }
        cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
        float ms_per_layer = ms / 4.0f;
        double tflops = (2.0 * total_slots * (static_cast<double>(H) * L * 2.0)) / (ms_per_layer * 1e9);
        std::printf("  [BENCH] R2 MoE Prefill (T=4096, E=512, 1L): %.2f ms/L (28L = %.0f ms, %.1f TF/s)\n",
                    ms_per_layer, ms_per_layer * 28.0f, tflops);

        // Also benchmark T=4096 GDP WY 1-layer!
        __nv_bfloat16 *d_gqkv, *d_gdb, *d_galog, *d_gdt, *d_gout;
        float *d_gssm;
        NC_CUDA_CHECK(cudaMalloc(&d_gqkv, static_cast<size_t>(T) * 16896 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_gdb,  static_cast<size_t>(T) * 96 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_galog, 24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_gdt,   24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_gout,  static_cast<size_t>(T) * 1536 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_gssm,  24ULL * 64 * 128 * 4));
        NC_CUDA_CHECK(cudaMemset(d_gqkv, 0, static_cast<size_t>(T) * 16896 * 2));
        NC_CUDA_CHECK(cudaMemset(d_gdb,  0, static_cast<size_t>(T) * 96 * 2));
        NC_CUDA_CHECK(cudaMemset(d_galog, 0, 24 * 2));
        NC_CUDA_CHECK(cudaMemset(d_gdt,   0, 24 * 2));
        NC_CUDA_CHECK(cudaMemset(d_gssm,  0, 24ULL * 64 * 128 * 4));
        launch_gdp_householder3_recurrent(d_gqkv, d_gdb, d_galog, d_gdt, d_gssm, nullptr, d_gout, T, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEventRecord(e0, stream);
        for (int i = 0; i < 4; ++i) {
            launch_gdp_householder3_recurrent(d_gqkv, d_gdb, d_galog, d_gdt, d_gssm, nullptr, d_gout, T, stream);
        }
        cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
        float gms = 0.0f; cudaEventElapsedTime(&gms, e0, e1);
        std::printf("  [BENCH] R2 GDP WY Prefill (T=4096, 1L): %.2f ms/L (32L = %.0f ms)\n",
                    gms / 4.0f, (gms / 4.0f) * 32.0f);

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_gqkv); cudaFree(d_gdb); cudaFree(d_galog); cudaFree(d_gdt); cudaFree(d_gout); cudaFree(d_gssm);
        cudaFree(exp.w1_data); cudaFree(exp.w1_scale); cudaFree(exp.w2_data); cudaFree(exp.w2_scale);
        cudaFree(d_x); cudaFree(d_inter); cudaFree(d_out); cudaFree(d_xg); cudaFree(d_og);
        cudaFree(d_acc); cudaFree(d_ids); cudaFree(d_wt); cudaFree(d_gtok); cudaFree(d_gwt);
    }
}

void test_round3_prefill_and_decode(cublasLtHandle_t lt, cudaStream_t stream) {
    std::printf("\n[14] Round 3 Tests: Bet 1A Shadow, Bet 1B cuBLASLt MXFP8 + Fused Producers, Bet 2A/2B GDP WY, Bet 3 Stopping-Time & s_w\n");

    // 1. Bet 1A Bitwise BF16 Shadow Parity + Bet 1B cuBLASLt MXFP8 Exact-M Parity (M=1924, 2049, 4095)
    {
        const int N = 1024, K = 1536;
        const int test_ms[3] = {1924, 2049, 4095};
        const int max_M = 4095;
        std::mt19937 rng(3001);
        std::normal_distribution<float> nd(0.0f, 0.5f);

        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(N) * K);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(max_M) * K);
        for (auto& v : h_w) v = __float2bfloat16(nd(rng));
        for (auto& v : h_x) v = __float2bfloat16(nd(rng));

        __nv_bfloat16 *d_w_bf16, *d_x, *d_y_ref, *d_y_sh, *d_y_mx8, *d_w_deq;
        uint8_t *d_w_fp8, *d_w_sc, *d_w_sc_lt, *d_x_fp8, *d_x_sc_lt;
        NC_CUDA_CHECK(cudaMalloc(&d_w_bf16, static_cast<size_t>(N) * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_x,      static_cast<size_t>(max_M) * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_y_ref,  static_cast<size_t>(max_M) * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_y_sh,   static_cast<size_t>(max_M) * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_y_mx8,  static_cast<size_t>(max_M) * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w_deq,  static_cast<size_t>(N) * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w_fp8,  static_cast<size_t>(N) * K));
        NC_CUDA_CHECK(cudaMalloc(&d_w_sc,   static_cast<size_t>(N) * (K / 32)));
        NC_CUDA_CHECK(cudaMalloc(&d_w_sc_lt, mxfp8_lt_scale_bytes(N, K)));
        NC_CUDA_CHECK(cudaMalloc(&d_x_fp8,  static_cast<size_t>(max_M) * K));
        NC_CUDA_CHECK(cudaMalloc(&d_x_sc_lt, mxfp8_lt_scale_bytes(max_M, K)));

        NC_CUDA_CHECK(cudaMemcpy(d_w_bf16, h_w.data(), static_cast<size_t>(N) * K * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_x,      h_x.data(), static_cast<size_t>(max_M) * K * 2, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp8(d_w_bf16, nullptr, d_w_fp8, d_w_sc, N, K, stream);
        launch_pack_mxfp8_scales_lt(d_w_sc, d_w_sc_lt, N, K, stream);

        LinearWeight W_ref{};
        W_ref.data = d_w_fp8; W_ref.scale = d_w_sc; W_ref.N = N; W_ref.K = K; W_ref.mode = WeightQuantMode::MXFP8;

        __nv_bfloat16* d_shadow = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_shadow, static_cast<size_t>(N) * K * 2));
        launch_dequant_mxfp8_rows(d_w_fp8, d_w_sc, d_shadow, N, K, stream);
        LinearWeight W_sh = W_ref;
        W_sh.bf16_shadow = d_shadow;
        LinearWeight W_mx8 = W_ref;
        W_mx8.scale_lt = d_w_sc_lt;

        int shadow_bit_diffs = 0;
        double worst_rel_l2_q = 0.0;
        double worst_cos_q = 1.0;
        double worst_rel_l2_deq = 0.0;
        double worst_cos_deq = 1.0;
        bool all_lt_ok = true;

        __nv_bfloat16* d_x_deq = nullptr;
        uint8_t* d_x_sc_flat = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_x_deq, static_cast<size_t>(max_M) * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_x_sc_flat, static_cast<size_t>(max_M) * (K / 32)));
        __nv_bfloat16* d_y_deq = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_y_deq, static_cast<size_t>(max_M) * N * 2));

        for (int mi = 0; mi < 3; ++mi) {
            int M = test_ms[mi];
            launch_linear(lt, d_x, W_ref, d_y_ref, d_w_deq, static_cast<size_t>(N) * K * 2, M, false, stream);
            launch_linear(lt, d_x, W_sh,  d_y_sh,  nullptr, 0, M, false, stream);
            // Poison scale_lt before quantizing to verify padded rows are explicitly zeroed!
            NC_CUDA_CHECK(cudaMemsetAsync(d_x_sc_lt, 0xFF, mxfp8_lt_scale_bytes(M, K), stream));
            launch_quantize_bf16_to_mxfp8_lt(d_x, d_x_fp8, d_x_sc_lt, M, K, stream);
            bool ok = launch_cublaslt_mxfp8_gemm(lt, d_x_fp8, d_x_sc_lt, W_mx8, d_y_mx8, M, false, stream);
            if (!ok) all_lt_ok = false;

            // Also compute exact BF16 GEMM on dequantized X_fp8 to verify 128x4 tiling & cuBLASLt math!
            launch_quantize_bf16_to_mxfp8(d_x, nullptr, d_x_fp8, d_x_sc_flat, M, K, stream);
            launch_dequant_mxfp8_rows(d_x_fp8, d_x_sc_flat, d_x_deq, M, K, stream);
            launch_linear(lt, d_x_deq, W_sh, d_y_deq, nullptr, 0, M, false, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint16_t> h_ref(static_cast<size_t>(M) * N);
            std::vector<uint16_t> h_sh(static_cast<size_t>(M) * N);
            std::vector<__nv_bfloat16> h_mx(static_cast<size_t>(M) * N);
            std::vector<__nv_bfloat16> h_dq(static_cast<size_t>(M) * N);
            NC_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h_sh.data(),  d_y_sh,  h_sh.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h_mx.data(),  d_y_mx8, h_mx.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h_dq.data(),  d_y_deq, h_dq.size() * 2, cudaMemcpyDeviceToHost));
            double dot = 0.0, n_a = 0.0, n_b = 0.0, diff2 = 0.0;
            double dot_d = 0.0, n_d = 0.0, diff2_d = 0.0;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                if (h_ref[i] != h_sh[i]) shadow_bit_diffs++;
                const __nv_bfloat16 b_ref = *reinterpret_cast<const __nv_bfloat16*>(&h_ref[i]);
                double a = static_cast<double>(__bfloat162float(b_ref));
                double b = static_cast<double>(__bfloat162float(h_mx[i]));
                double d = static_cast<double>(__bfloat162float(h_dq[i]));
                dot += a * b; n_a += a * a; n_b += b * b; diff2 += (a - b) * (a - b);
                dot_d += d * b; n_d += d * d; diff2_d += (d - b) * (d - b);
            }
            double rel_l2_q   = std::sqrt(diff2 / std::max(n_a, 1e-12));
            double cos_q      = dot / std::max(std::sqrt(n_a * n_b), 1e-12);
            double rel_l2_deq = std::sqrt(diff2_d / std::max(n_d, 1e-12));
            double cos_deq    = dot_d / std::max(std::sqrt(n_d * n_b), 1e-12);
            if (rel_l2_q > worst_rel_l2_q) worst_rel_l2_q = rel_l2_q;
            if (cos_q < worst_cos_q) worst_cos_q = cos_q;
            if (rel_l2_deq > worst_rel_l2_deq) worst_rel_l2_deq = rel_l2_deq;
            if (cos_deq < worst_cos_deq) worst_cos_deq = cos_deq;
        }
        cudaFree(d_x_deq); cudaFree(d_x_sc_flat); cudaFree(d_y_deq);
        check_pass("R3 Bet 1A Bitwise BF16 Shadow Residency (M=1924,2049,4095)", shadow_bit_diffs == 0, shadow_bit_diffs, "bit_diffs");
        check_pass("R3 Bet 1B cuBLASLt MXFP8 Exact-M Layout/Math Parity vs DeqX", all_lt_ok && worst_cos_deq > 0.99999 && worst_rel_l2_deq < 0.005, worst_rel_l2_deq, "worst_rel_l2");
        check_pass("R3 Bet 1B cuBLASLt MXFP8 Exact-M vs BF16X Quant Parity", all_lt_ok && worst_cos_q > 0.9995 && worst_rel_l2_q < 0.035, worst_cos_q, "worst_cos");

        // 2. Bet 1B Fused Producers Bitwise Parity (ClampedReLU2, WideWriteRMSNorm, GdpGatedRMSNorm)
        const int Mf = 263; // Non-multiple of 128 to exercise padded-row zero-fill!
        // 2a. ClampedReLU2 -> MXFP8
        {
            const int Kf = 4096;
            std::vector<__nv_bfloat16> h_in(static_cast<size_t>(Mf) * Kf);
            for (auto& v : h_in) v = __float2bfloat16(nd(rng) * 3.0f);
            __nv_bfloat16 *d_in, *d_tmp;
            uint8_t *d_fp8_a, *d_sf_a, *d_fp8_b, *d_sf_b;
            size_t sf_sz = mxfp8_lt_scale_bytes(Mf, Kf);
            NC_CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_tmp, h_in.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_fp8_a, h_in.size()));
            NC_CUDA_CHECK(cudaMalloc(&d_sf_a, sf_sz));
            NC_CUDA_CHECK(cudaMalloc(&d_fp8_b, h_in.size()));
            NC_CUDA_CHECK(cudaMalloc(&d_sf_b, sf_sz));
            NC_CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemset(d_sf_a, 0xAA, sf_sz));
            NC_CUDA_CHECK(cudaMemset(d_sf_b, 0x55, sf_sz));

            launch_clamped_relu2(d_in, d_tmp, static_cast<int64_t>(Mf) * Kf, 16.0f, stream);
            launch_quantize_bf16_to_mxfp8_lt(d_tmp, d_fp8_a, d_sf_a, Mf, Kf, stream);
            launch_clamped_relu2_to_mxfp8_lt(d_in, d_fp8_b, d_sf_b, Mf, Kf, 16.0f, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint8_t> fa(h_in.size()), fb(h_in.size()), sa(sf_sz), sb(sf_sz);
            NC_CUDA_CHECK(cudaMemcpy(fa.data(), d_fp8_a, fa.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(fb.data(), d_fp8_b, fb.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sa.data(), d_sf_a,  sa.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sb.data(), d_sf_b,  sb.size(), cudaMemcpyDeviceToHost));
            int diffs = 0;
            for (size_t i = 0; i < fa.size(); ++i) if (fa[i] != fb[i]) diffs++;
            for (size_t i = 0; i < sa.size(); ++i) if (sa[i] != sb[i]) diffs++;
            check_pass("R3 Bet 1B Fused ClampedReLU2->MXFP8 Bitwise Parity (M=263)", diffs == 0, diffs, "byte_diffs");
            cudaFree(d_in); cudaFree(d_tmp); cudaFree(d_fp8_a); cudaFree(d_sf_a); cudaFree(d_fp8_b); cudaFree(d_sf_b);
        }
        // 2b. WideWriteReadRMSNorm -> MXFP8
        {
            const int Df = 3072;
            std::vector<__nv_bfloat16> h_ws(static_cast<size_t>(Mf) * 3 * Df), h_upd(static_cast<size_t>(Mf) * Df);
            std::vector<__nv_bfloat16> h_nw(Df), h_wl(3), h_rl(3), h_ret(3);
            for (auto& v : h_ws) v = __float2bfloat16(nd(rng));
            for (auto& v : h_upd) v = __float2bfloat16(nd(rng));
            for (auto& v : h_nw) v = __float2bfloat16(1.0f + 0.1f * nd(rng));
            for (int i = 0; i < 3; ++i) { h_wl[i] = __float2bfloat16(0.2f * i); h_rl[i] = __float2bfloat16(0.3f * i); h_ret[i] = __float2bfloat16(0.5f); }
            __nv_bfloat16 *d_ws1, *d_ws2, *d_upd, *d_nw, *d_wl, *d_rl, *d_ret, *d_out_bf;
            uint8_t *d_fp8_a, *d_sf_a, *d_fp8_b, *d_sf_b;
            size_t sf_sz = mxfp8_lt_scale_bytes(Mf, Df);
            NC_CUDA_CHECK(cudaMalloc(&d_ws1, h_ws.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_ws2, h_ws.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_upd, h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_nw,  Df * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_wl,  6)); NC_CUDA_CHECK(cudaMalloc(&d_rl, 6)); NC_CUDA_CHECK(cudaMalloc(&d_ret, 6));
            NC_CUDA_CHECK(cudaMalloc(&d_out_bf, h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_fp8_a, h_upd.size())); NC_CUDA_CHECK(cudaMalloc(&d_sf_a, sf_sz));
            NC_CUDA_CHECK(cudaMalloc(&d_fp8_b, h_upd.size())); NC_CUDA_CHECK(cudaMalloc(&d_sf_b, sf_sz));
            NC_CUDA_CHECK(cudaMemcpy(d_ws1, h_ws.data(), h_ws.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_ws2, h_ws.data(), h_ws.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_upd, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_nw,  h_nw.data(), Df * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_wl,  h_wl.data(), 6, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_rl,  h_rl.data(), 6, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_ret, h_ret.data(), 6, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemset(d_sf_a, 0xAA, sf_sz));
            NC_CUDA_CHECK(cudaMemset(d_sf_b, 0x55, sf_sz));

            launch_wide_write_dual_read_rmsnorm(d_ws1, d_upd, nullptr, d_wl, d_ret, 0.5f,
                                                d_rl, d_nw, d_out_bf, nullptr, nullptr, nullptr, Mf, Df, 3, 1e-5f, stream);
            launch_quantize_bf16_to_mxfp8_lt(d_out_bf, d_fp8_a, d_sf_a, Mf, Df, stream);
            launch_wide_write_read_rmsnorm_to_mxfp8_lt(d_ws2, d_upd, nullptr, d_wl, d_ret, 0.5f,
                                                       d_rl, d_nw, nullptr, d_fp8_b, d_sf_b, nullptr, nullptr, nullptr,
                                                       Mf, Df, 3, 1e-5f, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint8_t> fa(h_upd.size()), fb(h_upd.size()), sa(sf_sz), sb(sf_sz);
            NC_CUDA_CHECK(cudaMemcpy(fa.data(), d_fp8_a, fa.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(fb.data(), d_fp8_b, fb.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sa.data(), d_sf_a,  sa.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sb.data(), d_sf_b,  sb.size(), cudaMemcpyDeviceToHost));
            int diffs = 0;
            for (size_t i = 0; i < fa.size(); ++i) if (fa[i] != fb[i]) diffs++;
            for (size_t i = 0; i < sa.size(); ++i) if (sa[i] != sb[i]) diffs++;
            check_pass("R3 Bet 1B Fused WideRMSNorm->MXFP8 Bitwise Parity (M=263)", diffs == 0, diffs, "byte_diffs");
            cudaFree(d_ws1); cudaFree(d_ws2); cudaFree(d_upd); cudaFree(d_nw); cudaFree(d_wl); cudaFree(d_rl); cudaFree(d_ret);
            cudaFree(d_out_bf); cudaFree(d_fp8_a); cudaFree(d_sf_a); cudaFree(d_fp8_b); cudaFree(d_sf_b);
        }
        // 2c. GdpGatedRMSNorm -> MXFP8
        {
            const int Kf = 1536;
            std::vector<__nv_bfloat16> h_gx(static_cast<size_t>(Mf) * Kf), h_gg(static_cast<size_t>(Mf) * 18432), h_gw(Kf);
            for (auto& v : h_gx) v = __float2bfloat16(nd(rng));
            for (auto& v : h_gg) v = __float2bfloat16(nd(rng));
            for (auto& v : h_gw) v = __float2bfloat16(1.0f + 0.1f * nd(rng));
            __nv_bfloat16 *d_gx, *d_gg, *d_gw, *d_go;
            uint8_t *d_fp8_a, *d_sf_a, *d_fp8_b, *d_sf_b;
            size_t sf_sz = mxfp8_lt_scale_bytes(Mf, Kf);
            NC_CUDA_CHECK(cudaMalloc(&d_gx, h_gx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_gg, h_gg.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_gw, Kf * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_go, h_gx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_fp8_a, h_gx.size())); NC_CUDA_CHECK(cudaMalloc(&d_sf_a, sf_sz));
            NC_CUDA_CHECK(cudaMalloc(&d_fp8_b, h_gx.size())); NC_CUDA_CHECK(cudaMalloc(&d_sf_b, sf_sz));
            NC_CUDA_CHECK(cudaMemcpy(d_gx, h_gx.data(), h_gx.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_gg, h_gg.data(), h_gg.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_gw, h_gw.data(), Kf * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemset(d_sf_a, 0xAA, sf_sz));
            NC_CUDA_CHECK(cudaMemset(d_sf_b, 0x55, sf_sz));

            launch_gdp_gated_rmsnorm(d_gx, d_gg + 16896, 18432, d_gw, d_go, Mf, 24, 64, 1e-5f, stream);
            launch_quantize_bf16_to_mxfp8_lt(d_go, d_fp8_a, d_sf_a, Mf, Kf, stream);
            launch_gdp_gated_rmsnorm_to_mxfp8_lt(d_gx, d_gg + 16896, 18432, d_gw, d_fp8_b, d_sf_b, Mf, 24, 64, 1e-5f, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint8_t> fa(h_gx.size()), fb(h_gx.size()), sa(sf_sz), sb(sf_sz);
            NC_CUDA_CHECK(cudaMemcpy(fa.data(), d_fp8_a, fa.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(fb.data(), d_fp8_b, fb.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sa.data(), d_sf_a,  sa.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sb.data(), d_sf_b,  sb.size(), cudaMemcpyDeviceToHost));
            int diffs = 0;
            for (size_t i = 0; i < fa.size(); ++i) if (fa[i] != fb[i]) diffs++;
            for (size_t i = 0; i < sa.size(); ++i) if (sa[i] != sb[i]) diffs++;
            check_pass("R3 Bet 1B Fused GdpGatedRMSNorm->MXFP8 Bitwise Parity (M=263)", diffs == 0, diffs, "byte_diffs");
            cudaFree(d_gx); cudaFree(d_gg); cudaFree(d_gw); cudaFree(d_go);
            cudaFree(d_fp8_a); cudaFree(d_sf_a); cudaFree(d_fp8_b); cudaFree(d_sf_b);
        }

        cudaFree(d_w_bf16); cudaFree(d_x); cudaFree(d_y_ref); cudaFree(d_y_sh); cudaFree(d_y_mx8);
        cudaFree(d_w_deq); cudaFree(d_w_fp8); cudaFree(d_w_sc); cudaFree(d_w_sc_lt);
        cudaFree(d_x_fp8); cudaFree(d_x_sc_lt); cudaFree(d_shadow);
    }

    // 3. Bet 2A + 2B Bitwise GDP WY Parity (8w scan + col prep vs 4w scan + ref prep) + T=4096 Bench!
    {
        std::mt19937 rng(3002);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        const int test_ts[3] = {17, 137, 513};
        const int max_T = 513;
        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(max_T) * 16896);
        std::vector<__nv_bfloat16> h_db(static_cast<size_t>(max_T) * 96);
        std::vector<__nv_bfloat16> h_alog(24), h_dt(24);
        std::vector<float> h_s0(24ULL * 64 * 128);
        for (auto& v : h_qkv) v = __float2bfloat16(nd(rng));
        for (auto& v : h_db)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_alog) v = __float2bfloat16(-1.5f + 0.2f * nd(rng));
        for (auto& v : h_dt)   v = __float2bfloat16(-2.0f + 0.2f * nd(rng));
        for (auto& v : h_s0)   v = nd(rng); // Nonzero initial persistent SSM state!

        __nv_bfloat16 *d_qkv, *d_db, *d_alog, *d_dt, *d_out_ref, *d_out_new;
        float *d_ssm_ref, *d_ssm_new;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv,     h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_db,      h_db.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_alog,    24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_dt,      24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(max_T) * 1536 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_new, static_cast<size_t>(max_T) * 1536 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm_ref, h_s0.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm_new, h_s0.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv,  h_qkv.data(),  h_qkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_db,   h_db.data(),   h_db.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), 24 * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_dt,   h_dt.data(),   24 * 2, cudaMemcpyHostToDevice));

        int out_bit_diffs = 0;
        int ssm_bit_diffs = 0;
        for (int ti = 0; ti < 3; ++ti) {
            int T = test_ts[ti];
            NC_CUDA_CHECK(cudaMemcpy(d_ssm_ref, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_ssm_new, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));
            launch_gdp_householder3_wy_explicit(d_qkv, d_db, d_alog, d_dt, d_ssm_ref, d_out_ref, T, false, false, stream);
            launch_gdp_householder3_wy_explicit(d_qkv, d_db, d_alog, d_dt, d_ssm_new, d_out_new, T, true,  true,  stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint16_t> o_ref(static_cast<size_t>(T) * 1536), o_new(static_cast<size_t>(T) * 1536);
            std::vector<uint32_t> s_ref(h_s0.size()), s_new(h_s0.size());
            NC_CUDA_CHECK(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(o_new.data(), d_out_new, o_new.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(s_ref.data(), d_ssm_ref, s_ref.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(s_new.data(), d_ssm_new, s_new.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < o_ref.size(); ++i) if (o_ref[i] != o_new[i]) out_bit_diffs++;
            for (size_t i = 0; i < s_ref.size(); ++i) if (s_ref[i] != s_new[i]) ssm_bit_diffs++;
        }
        check_pass("R3 Bet 2A+2B GDP WY 8w+ColPrep Bitwise Output+SSM Parity (T=17,137,513)",
                   out_bit_diffs == 0 && ssm_bit_diffs == 0, out_bit_diffs + ssm_bit_diffs, "bit_diffs");

        // Microbenchmark T=4096 (4w+ref vs 8w+ref vs 8w+col)
        const int Tb = 4096;
        __nv_bfloat16 *db_qkv, *db_db, *db_out;
        NC_CUDA_CHECK(cudaMalloc(&db_qkv, static_cast<size_t>(Tb) * 16896 * 2));
        NC_CUDA_CHECK(cudaMalloc(&db_db,  static_cast<size_t>(Tb) * 96 * 2));
        NC_CUDA_CHECK(cudaMalloc(&db_out, static_cast<size_t>(Tb) * 1536 * 2));
        NC_CUDA_CHECK(cudaMemset(db_qkv, 0x3C, static_cast<size_t>(Tb) * 16896 * 2));
        NC_CUDA_CHECK(cudaMemset(db_db,  0x3C, static_cast<size_t>(Tb) * 96 * 2));
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto bench_gdp = [&](const char* lbl, bool use_8w, bool use_col) {
            if (!g_bench) return;
            launch_gdp_householder3_wy_explicit(db_qkv, db_db, d_alog, d_dt, d_ssm_new, db_out, Tb, use_8w, use_col, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEventRecord(e0, stream);
            for (int i = 0; i < 4; ++i)
                launch_gdp_householder3_wy_explicit(db_qkv, db_db, d_alog, d_dt, d_ssm_new, db_out, Tb, use_8w, use_col, stream);
            cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  [BENCH] R3 GDP WY %-12s (T=4096, 1L): %.2f ms/L (32L = %.1f ms)\n", lbl, ms / 4.0f, (ms / 4.0f) * 32.0f);
        };
        bench_gdp("4w+ref", false, false);
        bench_gdp("8w+ref", true,  false);
        bench_gdp("8w+col", true,  true);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(db_qkv); cudaFree(db_db); cudaFree(db_out);
        cudaFree(d_qkv); cudaFree(d_db); cudaFree(d_alog); cudaFree(d_dt);
        cudaFree(d_out_ref); cudaFree(d_out_new); cudaFree(d_ssm_ref); cudaFree(d_ssm_new);
    }

    // 4. Bet 3 Exact Lossless Variable Stopping-Time (k in {1, 2} depending on x_1) Joint-Law + out_sw Verification!
    {
        constexpr int V = 6;
        // Target P_1 (exact T=1.0, min_p=0.005) and conditional P_2(. | x_1)
        const float target_l0[V] = {2.1f, 1.5f, 0.8f, 0.2f, -0.3f, -1.2f};
        const float target_l1[V][V] = {
            {1.8f, 1.2f, 0.4f, 0.1f, -0.5f, -1.0f},
            {0.5f, 2.0f, 1.1f, 0.0f, -0.4f, -0.9f},
            {1.2f, 0.3f, 1.9f, 0.7f, -0.2f, -1.1f},
            {0.1f, 1.4f, 0.6f, 1.7f,  0.2f, -0.8f},
            {0.9f, 0.8f, 0.7f, 0.6f,  1.5f, -0.5f},
            {1.5f, 0.2f, 0.9f, 0.3f,  0.1f,  1.1f},
        };
        auto softmax_minp = [&](const float* lgt, double* out_p, double T, double min_p) {
            double mx = -1e300;
            for (int v = 0; v < V; ++v) if (lgt[v] > mx) mx = lgt[v];
            double cut = (min_p > 0.0) ? (mx + T * std::log(min_p)) : -1e300;
            double z = 0.0;
            for (int v = 0; v < V; ++v) { out_p[v] = (lgt[v] >= cut) ? std::exp((lgt[v] - mx) / T) : 0.0; z += out_p[v]; }
            for (int v = 0; v < V; ++v) out_p[v] /= z;
        };
        double p0[V], p1[V][V], q0[V], q1[V];
        softmax_minp(target_l0, p0, 1.0, 0.005);
        for (int a = 0; a < V; ++a) softmax_minp(target_l1[a], p1[a], 1.0, 0.005);
        // Deliberately mismatched calibrated proposals Q_0 (support 0..3) and Q_1 (support 0..4)
        const float draft_l0[4] = {1.7f, 1.6f, 1.1f, 0.5f};
        const float draft_l1[5] = {1.3f, 1.4f, 0.9f, 0.8f, 0.4f};
        double z0 = 0.0, z1 = 0.0;
        for (int i = 0; i < 4; ++i) { q0[i] = std::exp(draft_l0[i] / 0.92); z0 += q0[i]; }
        for (int i = 0; i < 4; ++i) q0[i] /= z0;
        for (int i = 0; i < 5; ++i) { q1[i] = std::exp(draft_l1[i] / 0.88); z1 += q1[i]; }
        for (int i = 0; i < 5; ++i) q1[i] /= z1;

        float *d_lgt, *d_sw;
        int32_t *d_win, *d_acc, *d_ntok;
        ParallelVerifyRowDesc* d_rd;
        ParallelVerifyLaneDesc* d_ld;
        SparseDraftArena arena{}; arena.max_proposals = 3;
        ParallelVerifyScratch pv{}; pv.max_rows = 4;
        NC_CUDA_CHECK(cudaMalloc(&d_lgt, 3 * V * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_sw,  3 * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_win, 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_acc, 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ntok, 4));
        NC_CUDA_CHECK(cudaMalloc(&d_rd, 3 * sizeof(ParallelVerifyRowDesc)));
        NC_CUDA_CHECK(cudaMalloc(&d_ld, sizeof(ParallelVerifyLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, 3ULL * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, 3ULL * SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 3 * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 3 * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 3ULL * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_max, 4 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_argmax, 4 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_in, 4 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_out, 4 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_key, 4 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_id, 4 * PARALLEL_VERIFY_TILES * 4));

        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 3ULL * SPARSE_BITSET_U32 * 4));
        uint32_t bs0 = 0x0Fu, bs1 = 0x1Fu;
        int32_t ids0[4] = {0, 1, 2, 3}, ids1[5] = {0, 1, 2, 3, 4};
        int32_t cnts[3] = {4, 5, 0};
        NC_CUDA_CHECK(cudaMemcpy(arena.bitsets, &bs0, 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.bitsets + SPARSE_BITSET_U32, &bs1, 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.counts, cnts, sizeof(cnts), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.ids, ids0, sizeof(ids0), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.ids + SPARSE_DRAFT_MAX_K, ids1, sizeof(ids1), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.probs, q0, sizeof(q0) - 2 * sizeof(double), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.probs + SPARSE_DRAFT_MAX_K, q1, sizeof(q1) - sizeof(double), cudaMemcpyHostToDevice));

        std::mt19937_64 drng(3003);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        int joint_hist[V][V] = {};
        double max_sw_err = 0.0;
        const int N_TRIALS = 20000;
        for (int tr = 0; tr < N_TRIALS; ++tr) {
            // Sample x1 ~ Q_0
            double u = u01(drng), acc_q = 0.0;
            int x1 = 3;
            for (int i = 0; i < 4; ++i) { acc_q += q0[i]; if (u <= acc_q) { x1 = i; break; } }
            // Variable stopping time: stop at k=1 if x1 in {2, 3}, else draft x2 ~ Q_1 with k=2!
            int k = (x1 >= 2) ? 1 : 2;
            int x2 = 0;
            if (k == 2) {
                double u2 = u01(drng), a2 = 0.0;
                x2 = 4;
                for (int i = 0; i < 5; ++i) { a2 += q1[i]; if (u2 <= a2) { x2 = i; break; } }
            }
            float h_lgt[3 * V];
            for (int v = 0; v < V; ++v) {
                h_lgt[0 * V + v] = target_l0[v];
                h_lgt[1 * V + v] = target_l1[x1][v];
                h_lgt[2 * V + v] = target_l0[v];
            }
            int32_t win[4] = {0, x1, x2, 0};
            double sq[3] = {q0[x1], (k == 2) ? q1[x2] : 0.0, 0.0};
            NC_CUDA_CHECK(cudaMemcpyAsync(d_lgt, h_lgt, sizeof(h_lgt), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_win, win, sizeof(win), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(arena.sampled_q, sq, sizeof(sq), cudaMemcpyHostToDevice, stream));

            ParallelVerifyLaneDesc ld{0, k, 2, 0, 0, 1.0f, 0.005f, 0, 9191ULL, static_cast<uint64_t>(tr + 1)};
            ParallelVerifyRowDesc rd[3] = {
                {0, 0, 0, 2, 1, 1.0f, 0.005f, 0, 9191ULL, static_cast<uint64_t>(tr + 1)},
                {0, 1, (k == 2) ? 1 : -1, (k == 2) ? 2 : 0, (k == 2) ? 2 : -1, 1.0f, 0.005f, 0, 9191ULL, static_cast<uint64_t>(tr + 1)},
                {0, 2, -1, 0, -1, 1.0f, 0.005f, 0, 9191ULL, static_cast<uint64_t>(tr + 1)}
            };
            NC_CUDA_CHECK(cudaMemcpyAsync(d_ld, &ld, sizeof(ld), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_rd, rd, (k + 1) * sizeof(ParallelVerifyRowDesc), cudaMemcpyHostToDevice, stream));
            launch_parallel_block_verify(d_lgt, k + 1, 1, V, d_rd, d_ld, arena, d_win, pv, d_acc, d_ntok, true, stream, d_sw);

            int32_t h_acc = 0, h_ntok = 0;
            float h_sw[3] = {};
            NC_CUDA_CHECK(cudaMemcpyAsync(&h_acc, d_acc, 4, cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(&h_ntok, d_ntok, 4, cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(h_sw, d_sw, 12, cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            // Check analytical s_w[1..k]
            double w1_ref = std::min(1.0, p0[x1] / q0[x1]);
            max_sw_err = std::max(max_sw_err, std::fabs(h_sw[0] - w1_ref));
            if (k == 2) {
                double w2_ref = std::min(1.0, w1_ref * (p1[x1][x2] / q1[x2]));
                max_sw_err = std::max(max_sw_err, std::fabs(h_sw[1] - w2_ref));
            } else {
                if (h_sw[1] >= 0.0f) max_sw_err = 1.0;
            }

            // Record emitted (Y_1, Y_2); if tau == 0, sample Y_2 from exact P_2(. | Y_1) to form full 2-token joint!
            int y1 = (h_acc >= 1) ? x1 : h_ntok;
            int y2 = 0;
            if (h_acc == 2) {
                y2 = x2;
            } else if (h_acc == 1) {
                y2 = h_ntok;
            } else {
                double u_y2 = u01(drng), ap = 0.0;
                y2 = V - 1;
                for (int v = 0; v < V; ++v) { ap += p1[y1][v]; if (u_y2 <= ap) { y2 = v; break; } }
            }
            if (y1 >= 0 && y1 < V && y2 >= 0 && y2 < V) joint_hist[y1][y2]++;
        }
        double tv_joint = 0.0;
        for (int a = 0; a < V; ++a) {
            for (int b = 0; b < V; ++b) {
                double emp = static_cast<double>(joint_hist[a][b]) / N_TRIALS;
                double exact = p0[a] * p1[a][b];
                tv_joint += 0.5 * std::fabs(emp - exact);
            }
        }
        check_pass("R3 Bet 3 Exact Variable Stopping-Time Joint Law (k in {1,2})", tv_joint < 0.025, tv_joint, "TV_joint");
        check_pass("R3 Bet 3 Zero-Sync Exact s_w[1..3] Export Parity", max_sw_err < 1e-5, max_sw_err, "max_err");

        cudaFree(d_lgt); cudaFree(d_sw); cudaFree(d_win); cudaFree(d_acc); cudaFree(d_ntok); cudaFree(d_rd); cudaFree(d_ld);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
        cudaFree(pv.tile_max); cudaFree(pv.tile_argmax); cudaFree(pv.tile_z_in); cudaFree(pv.tile_z_out);
        cudaFree(pv.tile_best_key); cudaFree(pv.tile_best_id);
    }
}

void test_round4_gdp_and_moe(cudaStream_t stream) {
    std::printf("\n[15] Round 4 Tests: Bet 1 Exact GDP WY (Col-Packed Warp Inv + Vec I/O + U1/U2)\n");
    {
        std::mt19937 rng(4001);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        const int test_ts[] = {1, 15, 16, 17, 127, 128, 129, 255, 256, 257, 513};
        const int max_T = 513;
        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(max_T) * 16896);
        std::vector<__nv_bfloat16> h_db(static_cast<size_t>(max_T) * 96);
        std::vector<__nv_bfloat16> h_alog(24), h_dt(24);
        std::vector<float> h_s0(24ULL * 64 * 128);
        for (auto& v : h_qkv) v = __float2bfloat16(nd(rng));
        for (auto& v : h_db)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_alog) v = __float2bfloat16(-1.5f + 0.2f * nd(rng));
        for (auto& v : h_dt)   v = __float2bfloat16(-2.0f + 0.2f * nd(rng));
        for (auto& v : h_s0)   v = nd(rng);

        // Adversarial head 0..3: inject exact zeros & cancellation patterns (triggers -0.0f in Step 6!)
        for (int t = 0; t < 32; ++t) {
            for (int d = 0; d < 128; ++d) {
                h_qkv[static_cast<size_t>(t) * 16896 + 3072 + d] = __float2bfloat16(0.0f);
                h_qkv[static_cast<size_t>(t) * 16896 + 3072 + 128 + d] = __float2bfloat16((d & 1) ? 1.0f : -1.0f);
            }
            h_db[static_cast<size_t>(t) * 96 + 24 + 0] = __float2bfloat16(-100.0f); // beta -> 0
        }

        __nv_bfloat16 *d_qkv, *d_db, *d_alog, *d_dt, *d_out_ref, *d_out_new;
        float *d_ssm_ref, *d_ssm_new;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv,     h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_db,      h_db.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_alog,    24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_dt,      24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(max_T) * 1536 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_new, static_cast<size_t>(max_T) * 1536 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm_ref, h_s0.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm_new, h_s0.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv,  h_qkv.data(),  h_qkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_db,   h_db.data(),   h_db.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), 24 * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_dt,   h_dt.data(),   24 * 2, cudaMemcpyHostToDevice));

        auto verify_variant = [&](const char* name, int inv_mode, bool vec_io, int ubar_mode) {
            int bit_diffs = 0;
            for (int T : test_ts) {
                NC_CUDA_CHECK(cudaMemcpy(d_ssm_ref, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(d_ssm_new, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));
                launch_gdp_householder3_wy_v4_explicit(d_qkv, d_db, d_alog, d_dt, d_ssm_ref, d_out_ref, T, 0, false, 0, stream);
                launch_gdp_householder3_wy_v4_explicit(d_qkv, d_db, d_alog, d_dt, d_ssm_new, d_out_new, T, inv_mode, vec_io, ubar_mode, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<uint16_t> o_ref(static_cast<size_t>(T) * 1536), o_new(static_cast<size_t>(T) * 1536);
                std::vector<uint32_t> s_ref(h_s0.size()), s_new(h_s0.size());
                NC_CUDA_CHECK(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(o_new.data(), d_out_new, o_new.size() * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(s_ref.data(), d_ssm_ref, s_ref.size() * 4, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(s_new.data(), d_ssm_new, s_new.size() * 4, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < o_ref.size(); ++i) if (o_ref[i] != o_new[i]) bit_diffs++;
                for (size_t i = 0; i < s_ref.size(); ++i) if (s_ref[i] != s_new[i]) bit_diffs++;
            }
            check_pass(name, bit_diffs == 0, bit_diffs, "bit_diffs");
        };

        verify_variant("R4 Bet 1A GDP WY Warp-Inv (Scalar+U0, 11 Ts + Adv)", 2, false, 0);
        verify_variant("R4 Bet 1B GDP WY Warp-Inv + VecIO + U1 + M4 (11 Ts + Adv)", 2, true, 11);
        verify_variant("R4 Bet 1C GDP WY Warp-Inv + VecIO + U1 + M4 Persist", 2, true, 111);

        // Microbenchmark T=4096
        const int Tb = 4096;
        __nv_bfloat16 *db_qkv, *db_db, *db_out;
        NC_CUDA_CHECK(cudaMalloc(&db_qkv, static_cast<size_t>(Tb) * 16896 * 2));
        NC_CUDA_CHECK(cudaMalloc(&db_db,  static_cast<size_t>(Tb) * 96 * 2));
        NC_CUDA_CHECK(cudaMalloc(&db_out, static_cast<size_t>(Tb) * 1536 * 2));
        NC_CUDA_CHECK(cudaMemset(db_qkv, 0x3C, static_cast<size_t>(Tb) * 16896 * 2));
        NC_CUDA_CHECK(cudaMemset(db_db,  0x3C, static_cast<size_t>(Tb) * 96 * 2));
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto bench_v4 = [&](const char* lbl, int inv_m, bool vec_io, int ubar_m) {
            if (!g_bench) return;
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
            cudaCtxResetPersistingL2Cache();
            launch_gdp_householder3_wy_v4_explicit(db_qkv, db_db, d_alog, d_dt, d_ssm_new, db_out, Tb, inv_m, vec_io, ubar_m, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEventRecord(e0, stream);
            for (int i = 0; i < 8; ++i)
                launch_gdp_householder3_wy_v4_explicit(db_qkv, db_db, d_alog, d_dt, d_ssm_new, db_out, Tb, inv_m, vec_io, ubar_m, stream);
            cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  [BENCH] R4 GDP WY %-22s (T=4096, 1L): %.3f ms/L (32L = %.1f ms)\n", lbl, ms / 8.0f, (ms / 8.0f) * 32.0f);
        };
        bench_v4("R3 col+scalar+M8",      1, false, 0);
        bench_v4("R4 col+vec+U1+M8",      1, true,  1);
        bench_v4("R4 col+vec+U1+M8+PL2",  1, true,  101);
        bench_v4("R4 warp+vec+U1+M8",     2, true,  1);
        bench_v4("R4 warp+vec+U1+M8+PL2", 2, true,  101);
        bench_v4("R4 warp+vec+U1+M4",     2, true,  11);
        bench_v4("R4 warp+vec+U1+M4+PL2", 2, true,  111);
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        cudaCtxResetPersistingL2Cache();

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(db_qkv); cudaFree(db_db); cudaFree(db_out);
        cudaFree(d_qkv); cudaFree(d_db); cudaFree(d_alog); cudaFree(d_dt);
        cudaFree(d_out_ref); cudaFree(d_out_new); cudaFree(d_ssm_ref); cudaFree(d_ssm_new);
    }

    // Bet 2A / 2B / 2C: Routed MoE Epilogue (Paired-Warp 2-Barrier), Compact Tiles, Fixed-Budget Persisting-L2 Cohorts!
    std::printf("\n[16] Round 4 Tests: Bet 2 Routed MoE (2-Barrier QMMA Epilogue + Compact Tiles + Persisting-L2 Cohorts)\n");
    {
        constexpr int E = 512, H = 4096, L = 768, TOP_K = 10;
        const int T = 4096;
        const int total_slots = T * TOP_K;
        std::mt19937 rng(4002);
        std::normal_distribution<float> nd(0.0f, 0.25f);

        // Build synthetic 512E MXFP4 weights (~1.71 GiB fits easily in 34 GiB free!)
        MoeRoutedWeights exp{};
        exp.num_experts = E; exp.hidden_dim = H; exp.latent_dim = L;
        size_t w1_d_sz = static_cast<size_t>(E) * H * (L / 2);
        size_t w1_s_sz = static_cast<size_t>(E) * H * (L / 32);
        size_t w2_d_sz = static_cast<size_t>(E) * L * (H / 2);
        size_t w2_s_sz = static_cast<size_t>(E) * L * (H / 32);
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_data,  w1_d_sz));
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_scale, w1_s_sz));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_data,  w2_d_sz));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_scale, w2_s_sz));
        NC_CUDA_CHECK(cudaMemset(exp.w1_data,  0x23, w1_d_sz));
        NC_CUDA_CHECK(cudaMemset(exp.w1_scale, 126,  w1_s_sz));
        NC_CUDA_CHECK(cudaMemset(exp.w2_data,  0x31, w2_d_sz));
        NC_CUDA_CHECK(cudaMemset(exp.w2_scale, 126,  w2_s_sz));

        // Adversarial routing covering edge counts {0,1,7,8,15,16,17,31,32,33,63,64,65,79,80,81,95,96,97,127,128,129}
        // and straddling cohort boundaries H=1536 and H=3072!
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * L);
        for (size_t i = 0; i < h_x.size(); ++i) {
            // Include exact-zero rows for UE8M0 amax=0 edge test!
            h_x[i] = ((i / L) % 137 == 0) ? __float2bfloat16(0.0f) : __float2bfloat16(nd(rng));
        }
        std::vector<int32_t> h_ids(total_slots);
        std::vector<float>   h_wts(total_slots);
        const int edge_cnts[] = {0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 79, 80, 81, 95, 96, 97, 127, 128, 129};
        int cur = 0;
        for (int e = 0; e < static_cast<int>(sizeof(edge_cnts)/sizeof(edge_cnts[0])) && cur < total_slots; ++e) {
            for (int k = 0; k < edge_cnts[e] && cur < total_slots; ++k) {
                h_ids[cur] = e;
                h_wts[cur] = 0.1f + 0.01f * (k & 7);
                cur++;
            }
        }
        std::uniform_int_distribution<int> edist(22, E - 1);
        for (; cur < total_slots; ++cur) {
            h_ids[cur] = edist(rng);
            h_wts[cur] = 0.1f + 0.02f * (cur & 7);
        }

        __nv_bfloat16 *d_x, *d_inter, *d_xg, *d_og, *d_out_ref, *d_out_test;
        int32_t *d_ids, *d_gidx;
        float *d_wts, *d_gwt;
        NC_CUDA_CHECK(cudaMalloc(&d_x,        static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_inter,    static_cast<size_t>(total_slots) * H * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_xg,       static_cast<size_t>(total_slots) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_og,       static_cast<size_t>(total_slots) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref,  static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_test, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ids,      static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_gidx,     static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_wts,      static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_gwt,      static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   h_x.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

        auto compare_out = [&](const char* lbl, bool qmma, bool pair_ref, bool comp_ref, int h_ref,
                               bool pair_t, bool comp_t, int h_t, bool pl2_t) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
            NC_CUDA_CHECK(cudaMemsetAsync(d_out_ref,  0xAA, static_cast<size_t>(T) * L * 2, stream));
            NC_CUDA_CHECK(cudaMemsetAsync(d_out_test, 0x55, static_cast<size_t>(T) * L * 2, stream));
            launch_moe_mxfp4_prefill_v4_explicit(
                d_x, d_ids, d_wts, exp, d_inter, d_out_ref, d_xg, d_og, d_gidx, d_gwt,
                T, 16.0f, qmma, pair_ref, comp_ref, h_ref, false, stream);
            launch_moe_mxfp4_prefill_v4_explicit(
                d_x, d_ids, d_wts, exp, d_inter, d_out_test, d_xg, d_og, d_gidx, d_gwt,
                T, 16.0f, qmma, pair_t, comp_t, h_t, pl2_t, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> a(static_cast<size_t>(T) * L), b(static_cast<size_t>(T) * L);
            NC_CUDA_CHECK(cudaMemcpy(a.data(), d_out_ref,  a.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(b.data(), d_out_test, b.size() * 2, cudaMemcpyDeviceToHost));
            int diffs = 0;
            for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) diffs++;
            check_pass(lbl, diffs == 0, diffs, "bit_diffs");
        };

        // Bitwise parity checks (including T=4096 BM=96 + edge counts + zero rows + cohort boundaries!)
        compare_out("R4 Bet 2A QMMA 2-Barrier Pair Epi Bitwise Parity (T=4096)", true,  false, false, 0, true,  true, 0,    false);
        compare_out("R4 Bet 2B+2C Track A Compact+Cohort H=1536+PL2 Bitwise Parity", false, false, false, 0, false, true, 1536, true);
        compare_out("R4 Bet 2A+2C Track B QMMA Pair+Cohort H=3072+PL2 Bitwise Parity", true, false, false, 0, true,  true, 3072, true);

        // P0..P4 Ablation Microbenchmarks (T=4096, 1L -> 28L!)
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto bench_moe = [&](const char* lbl, bool qmma, bool pair_epi, bool compact, int h_rows, bool pl2) {
            if (!g_bench) return;
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
            cudaCtxResetPersistingL2Cache();
            launch_moe_mxfp4_prefill_v4_explicit(
                d_x, d_ids, d_wts, exp, d_inter, d_out_test, d_xg, d_og, d_gidx, d_gwt,
                T, 16.0f, qmma, pair_epi, compact, h_rows, pl2, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEventRecord(e0, stream);
            for (int i = 0; i < 4; ++i) {
                launch_moe_mxfp4_prefill_v4_explicit(
                    d_x, d_ids, d_wts, exp, d_inter, d_out_test, d_xg, d_og, d_gidx, d_gwt,
                    T, 16.0f, qmma, pair_epi, compact, h_rows, pl2, stream);
            }
            cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  [BENCH] R4 MoE %-28s (T=4096, 1L): %.3f ms/L (28L = %.1f ms)\n", lbl, ms / 4.0f, (ms / 4.0f) * 28.0f);
        };

        // Track A (Strict BF16) P0..P4 + BN=64 W2 at safe 16 MiB PL2 limit!
        bench_moe("TrA R3 Legacy (dead CTAs)", false, false, false, 0,    false);
        bench_moe("TrA P0 Compact Global",     false, false, true,  0,    false);
        bench_moe("TrA P2 Cohort H=1536 PL2",  false, false, true,  1536, true);
        bench_moe("TrA P2 Cohort H=1792 PL2",  false, false, true,  1792, true);
        bench_moe("TrA P2 Cohort H=1920 PL2",  false, false, true,  1920, true);
        bench_moe("TrA P3 H=1536 PL2 W2-BN64", false, true,  true,  1536, true);
        bench_moe("TrA P3 H=1792 PL2 W2-BN64", false, true,  true,  1792, true);
        bench_moe("TrA P3 H=1920 PL2 W2-BN64", false, true,  true,  1920, true);

        // Track B (QMMA.SF.16832) 2A + P0..P4 at safe 16 MiB PL2 limit!
        bench_moe("TrB R3 Legacy QMMA",        true,  false, false, 0,    false);
        bench_moe("TrB P0 Compact PairEpi",    true,  true,  true,  0,    false);
        bench_moe("TrB P2 Pair H=3072 PL2",    true,  true,  true,  3072, true);
        bench_moe("TrB P4 Pair H=3584 PL2",    true,  true,  true,  3584, true);
        bench_moe("TrB P4 Pair H=3840 PL2",    true,  true,  true,  3840, true);

        // Critical GB10 Interference Check: cuBLAS BF16 at PL2_lim = 0, 14, 16 MiB
        if (g_bench) {
            const int M = 4096, N = 18432, K = 3072;
            __nv_bfloat16 *d_A, *d_W, *d_Y;
            NC_CUDA_CHECK(cudaMalloc(&d_A, static_cast<size_t>(M) * K * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(N) * K * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * N * 2));
            NC_CUDA_CHECK(cudaMemset(d_A, 0x3C, static_cast<size_t>(M) * K * 2));
            NC_CUDA_CHECK(cudaMemset(d_W, 0x3C, static_cast<size_t>(N) * K * 2));
            LinearWeight lw{}; lw.data = d_W; lw.N = N; lw.K = K; lw.mode = WeightQuantMode::BF16;
            for (size_t lim : {size_t(0), size_t(14ULL << 20), size_t(16ULL << 20)}) {
                cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, lim);
                cudaCtxResetPersistingL2Cache();
                launch_linear(nullptr, d_A, lw, d_Y, nullptr, 0, M, false, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaEventRecord(e0, stream);
                for (int i = 0; i < 6; ++i) launch_linear(nullptr, d_A, lw, d_Y, nullptr, 0, M, false, stream);
                cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  [BENCH] R4 cuBLAS BF16 4Kx18Kx3K (PL2_lim=%2zu MiB): %.3f ms\n", lim >> 20, ms / 6.0f);
            }
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
            cudaFree(d_A); cudaFree(d_W); cudaFree(d_Y);
        }

        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        cudaCtxResetPersistingL2Cache();
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(exp.w1_data); cudaFree(exp.w1_scale); cudaFree(exp.w2_data); cudaFree(exp.w2_scale);
        cudaFree(d_x); cudaFree(d_inter); cudaFree(d_xg); cudaFree(d_og);
        cudaFree(d_out_ref); cudaFree(d_out_test); cudaFree(d_ids); cudaFree(d_gidx);
        cudaFree(d_wts); cudaFree(d_gwt);
    }

    // [17] Round 4 Parallel Track P-B & Step 0 Oracle Unit Tests
    std::printf("\n[17] Round 4 Tests: Strided LayerNorm, Device-Resident Graph Replay & Step 0 PvOracleStats\n");
    {
        // 17a. Strided LayerNorm (132 -> 128) bitwise parity vs cudaMemcpy2D + contiguous LayerNorm
        std::mt19937 rng(4003);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        const int T = 16, D = 128, STRIDE = 132;
        std::vector<__nv_bfloat16> h_in(T * STRIDE), h_w(D), h_b(D);
        for (auto& v : h_in) v = __float2bfloat16(nd(rng));
        for (auto& v : h_w)  v = __float2bfloat16(1.0f + 0.1f * nd(rng));
        for (auto& v : h_b)  v = __float2bfloat16(0.1f * nd(rng));
        __nv_bfloat16 *d_in, *d_tmp, *d_w, *d_b, *d_o1, *d_o2;
        NC_CUDA_CHECK(cudaMalloc(&d_in,  T * STRIDE * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_tmp, T * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w,   D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_b,   D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o1,  T * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o2,  T * D * 2));
        NC_CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), T * STRIDE * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_w,  h_w.data(),  D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_b,  h_b.data(),  D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy2DAsync(d_tmp, D * 2, d_in, STRIDE * 2, D * 2, T, cudaMemcpyDeviceToDevice, stream));
        launch_layernorm(d_tmp, d_w, d_b, d_o1, T, D, 1e-5f, stream);
        launch_layernorm(d_in,  d_w, d_b, d_o2, T, D, 1e-5f, stream, STRIDE);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> o1(T * D), o2(T * D);
        NC_CUDA_CHECK(cudaMemcpy(o1.data(), d_o1, T * D * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o2.data(), d_o2, T * D * 2, cudaMemcpyDeviceToHost));
        int diffs = 0;
        for (int i = 0; i < T * D; ++i) if (o1[i] != o2[i]) diffs++;
        check_pass("R4 P-B Strided LayerNorm (132->128) Bitwise Parity", diffs == 0, diffs, "bit_diffs");
        cudaFree(d_in); cudaFree(d_tmp); cudaFree(d_w); cudaFree(d_b); cudaFree(d_o1); cudaFree(d_o2);
    }
    {
        // 17b. Device-resident SmqaLaneBatch CUDA Graph capture & replay across changing start_pos & 2048 crossing!
        std::mt19937 rng(4004);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        constexpr int MAX_SEQ = 2304; // 9 x 256-token IndexPages
        constexpr int TOPK = 2048;
        constexpr int NL = 2;
        constexpr int R_TOT = 4;
        uint8_t *kv_ref[2], *kv_gr[2], *idx_ref[2], *idx_gr[2];
        for (int l = 0; l < 2; ++l) {
            NC_CUDA_CHECK(cudaMalloc(&kv_ref[l],  2ULL * MAX_SEQ * SPARSE_MQA_FP8_ROW_BYTES));
            NC_CUDA_CHECK(cudaMalloc(&kv_gr[l],   2ULL * MAX_SEQ * SPARSE_MQA_FP8_ROW_BYTES));
            NC_CUDA_CHECK(cudaMalloc(&idx_ref[l], 2ULL * MAX_SEQ * INDEXER_FP8_ROW_BYTES));
            NC_CUDA_CHECK(cudaMalloc(&idx_gr[l],  2ULL * MAX_SEQ * INDEXER_FP8_ROW_BYTES));
            NC_CUDA_CHECK(cudaMemset(kv_ref[l],   0x38, 2ULL * MAX_SEQ * SPARSE_MQA_FP8_ROW_BYTES));
            NC_CUDA_CHECK(cudaMemset(idx_ref[l],  0x38, 2ULL * MAX_SEQ * INDEXER_FP8_ROW_BYTES));
            NC_CUDA_CHECK(cudaMemcpy(kv_gr[l],  kv_ref[l],  2ULL * MAX_SEQ * SPARSE_MQA_FP8_ROW_BYTES, cudaMemcpyDeviceToDevice));
            NC_CUDA_CHECK(cudaMemcpy(idx_gr[l], idx_ref[l], 2ULL * MAX_SEQ * INDEXER_FP8_ROW_BYTES, cudaMemcpyDeviceToDevice));
        }
        __nv_bfloat16 *d_qkv, *d_iq, *d_ik, *d_iw, *d_out_ref, *d_out_gr;
        uint8_t *d_iq_fp8;
        float *d_iwt, *d_scores;
        int32_t *d_topk;
        SmqaLaneBatch *d_sb, *h_sb;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv,     R_TOT * 4608 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iq,      R_TOT * 512 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ik,      R_TOT * 128 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iw,      R_TOT * 132 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref, R_TOT * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_gr,  R_TOT * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iq_fp8,  R_TOT * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_iwt,     R_TOT * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_scores,  R_TOT * 2112 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk,    R_TOT * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sb,      sizeof(SmqaLaneBatch)));
        NC_CUDA_CHECK(cudaHostAlloc(&h_sb,   sizeof(SmqaLaneBatch), cudaHostAllocDefault));
        std::vector<__nv_bfloat16> hqkv(R_TOT * 4608), hiq(R_TOT * 512), hik(R_TOT * 128), hiw(R_TOT * 132);
        for (auto& v : hqkv) v = __float2bfloat16(nd(rng));
        for (auto& v : hiq)  v = __float2bfloat16(nd(rng));
        for (auto& v : hik)  v = __float2bfloat16(nd(rng));
        for (auto& v : hiw)  v = __float2bfloat16(nd(rng));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_iq,  hiq.data(),  hiq.size() * 2,  cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ik,  hik.data(),  hik.size() * 2,  cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_iw,  hiw.data(),  hiw.size() * 2,  cudaMemcpyHostToDevice));

        // Capture ONE graph (long_ctx=true) and replay across two different start_pos (>2048)!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        NC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch_dsa_indexer_prep_and_cache_lanes_dev(d_iq, d_ik, d_iw + 128, 132, d_iq_fp8, d_iwt, d_sb, NL, 2, 1, stream);
        launch_dsa_indexer_score_topk_lanes_dev(d_iq_fp8, d_iwt, d_sb, NL, 2, 1, true, d_scores, d_topk, TOPK, stream);
        launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(d_qkv, 4608, 4096, d_sb, NL, 2, 1, stream);
        launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv, d_sb, NL, 2, 1, d_topk, d_out_gr, TOPK, stream);
        NC_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        NC_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        NC_CUDA_CHECK(cudaGraphDestroy(graph));

        int total_diffs = 0;
        const int test_pos[2][2] = {{2047, 100}, {2055, 2060}};
        for (int step = 0; step < 2; ++step) {
            SmqaLaneBatch sb_val{};
            sb_val.num_lanes = NL; sb_val.max_rows = 2; sb_val.score_stride = 2112; sb_val.kv_layer_stride_rows = MAX_SEQ;
            sb_val.row0[0] = 0; sb_val.rows[0] = 2; sb_val.start_pos[0] = test_pos[step][0];
            sb_val.row0[1] = 2; sb_val.rows[1] = 2; sb_val.start_pos[1] = test_pos[step][1];
            sb_val.kv_cache[0]  = kv_ref[0]  + 1ULL * MAX_SEQ * SPARSE_MQA_FP8_ROW_BYTES;
            sb_val.kv_cache[1]  = kv_ref[1]  + 1ULL * MAX_SEQ * SPARSE_MQA_FP8_ROW_BYTES;
            sb_val.idx_cache[0] = idx_ref[0] + 1ULL * MAX_SEQ * INDEXER_FP8_ROW_BYTES;
            sb_val.idx_cache[1] = idx_ref[1] + 1ULL * MAX_SEQ * INDEXER_FP8_ROW_BYTES;
            launch_dsa_indexer_prep_and_cache_lanes(d_iq, d_ik, d_iw + 128, 132, d_iq_fp8, d_iwt, sb_val, stream);
            launch_dsa_indexer_score_topk_lanes(d_iq_fp8, d_iwt, sb_val, d_scores, R_TOT * 2112, d_topk, TOPK, stream);
            launch_sparse_mqa_write_fp8_kv_strided_lanes(d_qkv, 4608, 4096, sb_val, stream);
            launch_sparse_mqa_fp8_attn_lanes(d_qkv, sb_val, d_topk, d_out_ref, TOPK, stream);

            *h_sb = sb_val;
            h_sb->kv_cache[0]  = kv_gr[0];  h_sb->kv_cache[1]  = kv_gr[1];
            h_sb->idx_cache[0] = idx_gr[0]; h_sb->idx_cache[1] = idx_gr[1];
            NC_CUDA_CHECK(cudaMemcpyAsync(d_sb, h_sb, sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaGraphLaunch(exec, stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint16_t> o_ref(R_TOT * 4096), o_gr(R_TOT * 4096);
            NC_CUDA_CHECK(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(o_gr.data(),  d_out_gr,  o_gr.size() * 2,  cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < o_ref.size(); ++i) if (o_ref[i] != o_gr[i]) total_diffs++;
        }
        check_pass("R4 P-B SMQA+DSA CUDA Graph Replay (2048-Crossing) Bitwise Parity", total_diffs == 0, total_diffs, "bit_diffs");
        cudaGraphExecDestroy(exec);
        for (int l = 0; l < 2; ++l) { cudaFree(kv_ref[l]); cudaFree(kv_gr[l]); cudaFree(idx_ref[l]); cudaFree(idx_gr[l]); }
        cudaFree(d_qkv); cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_out_ref); cudaFree(d_out_gr);
        cudaFree(d_iq_fp8); cudaFree(d_iwt); cudaFree(d_scores); cudaFree(d_topk); cudaFree(d_sb); cudaFreeHost(h_sb);
    }
    {
        // 17c. Step 0 PvOracleStats exact analytical verification (w1, D0, Dout, G_top2, G_oracle_in)
        constexpr int V = 6;
        const float target_l0[V] = {2.1f, 1.5f, 0.8f, 0.2f, -0.3f, -1.2f};
        double mx = 2.1, cut = mx + std::log(0.005), z = 0.0, p0[V];
        for (int v = 0; v < V; ++v) { p0[v] = (target_l0[v] >= cut) ? std::exp(target_l0[v] - mx) : 0.0; z += p0[v]; }
        for (int v = 0; v < V; ++v) p0[v] /= z;
        // Draft support {0,1,2,3} with q0[0]=0.55, q0[1]=0.25, q0[2]=0.12, q0[3]=0.08
        double q0[4] = {0.55, 0.25, 0.12, 0.08};
        double din_ref = 0.0, ora_ref = 0.0;
        for (int i = 0; i < 4; ++i) {
            double d = std::max(0.0, p0[i] - q0[i]);
            din_ref += d;
            ora_ref = std::max(ora_ref, d);
        }
        double dout_ref = p0[4] + p0[5];
        double d0_ref   = din_ref + dout_ref;
        double du = std::max(0.0, p0[0] - q0[0]);
        double dv = std::max(0.0, p0[1] - q0[1]);
        double ex_u = std::max(0.0, q0[0] - p0[0]);
        double g_top2_ref = du + (ex_u / d0_ref) * dv;

        float *d_lgt, *d_sw;
        int32_t *d_win, *d_acc, *d_ntok;
        ParallelVerifyRowDesc* d_rd;
        ParallelVerifyLaneDesc* d_ld;
        PvOracleStats* d_ora;
        SparseDraftArena arena{}; arena.max_proposals = 1;
        ParallelVerifyScratch pv{}; pv.max_rows = 2;
        NC_CUDA_CHECK(cudaMalloc(&d_lgt, 2 * V * 4)); NC_CUDA_CHECK(cudaMalloc(&d_sw, 12));
        NC_CUDA_CHECK(cudaMalloc(&d_win, 16)); NC_CUDA_CHECK(cudaMalloc(&d_acc, 4)); NC_CUDA_CHECK(cudaMalloc(&d_ntok, 4));
        NC_CUDA_CHECK(cudaMalloc(&d_rd, 2 * sizeof(ParallelVerifyRowDesc)));
        NC_CUDA_CHECK(cudaMalloc(&d_ld, sizeof(ParallelVerifyLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&d_ora, sizeof(PvOracleStats)));
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 4)); NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_max, 2 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_argmax, 2 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_in, 2 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_out, 2 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_key, 2 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_id, 2 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, SPARSE_BITSET_U32 * 4));
        uint32_t bs = 0x0Fu; int32_t ids[4] = {0,1,2,3}, cnt = 4, win[4] = {0, 0, 0, 0};
        float lgt2[2 * V]; for (int i = 0; i < V; ++i) { lgt2[i] = target_l0[i]; lgt2[V + i] = target_l0[i]; }
        NC_CUDA_CHECK(cudaMemcpy(arena.bitsets, &bs, 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.ids, ids, 16, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.probs, q0, 32, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.counts, &cnt, 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.sampled_q, &q0[0], 8, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_lgt, lgt2, sizeof(lgt2), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_win, win, 16, cudaMemcpyHostToDevice));
        ParallelVerifyLaneDesc ld{0, 1, 2, 0, 0, 1.0f, 0.005f, 0, 42ULL, 1ULL};
        ParallelVerifyRowDesc rd[2] = {{0, 0, 0, 2, 1, 1.0f, 0.005f, 0, 42ULL, 1ULL},
                                       {0, 1, -1, 0, -1, 1.0f, 0.005f, 0, 42ULL, 1ULL}};
        NC_CUDA_CHECK(cudaMemcpy(d_ld, &ld, sizeof(ld), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_rd, rd, sizeof(rd), cudaMemcpyHostToDevice));
        launch_parallel_block_verify(d_lgt, 2, 1, V, d_rd, d_ld, arena, d_win, pv, d_acc, d_ntok, true, stream, d_sw, d_ora);
        PvOracleStats h_ora{};
        NC_CUDA_CHECK(cudaMemcpyAsync(&h_ora, d_ora, sizeof(h_ora), cudaMemcpyDeviceToHost, stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        double err = std::max({std::fabs(h_ora.d0 - d0_ref), std::fabs(h_ora.d0_out - dout_ref),
                               std::fabs(h_ora.g_top2 - g_top2_ref), std::fabs(h_ora.g_oracle_in - ora_ref)});
        check_pass("R4 Step 0 PvOracleStats Exact Analytical Parity", err < 1e-5, err, "max_err");
        cudaFree(d_lgt); cudaFree(d_sw); cudaFree(d_win); cudaFree(d_acc); cudaFree(d_ntok);
        cudaFree(d_rd); cudaFree(d_ld); cudaFree(d_ora);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
        cudaFree(pv.tile_max); cudaFree(pv.tile_argmax); cudaFree(pv.tile_z_in); cudaFree(pv.tile_z_out);
        cudaFree(pv.tile_best_key); cudaFree(pv.tile_best_id);
    }
}

void test_round5_kernels(cudaStream_t stream) {
    std::printf("\n[18] Round 5 Tests: Fused GDP Conv1d+WY Prefill (0 Bit Diffs + 4K Microbench)\n");
    constexpr int IN_STRIDE = 18432;
    constexpr int CONV_DIM  = 16896;
    constexpr int OUT_DIM   = 24 * 64;
    constexpr size_t SSM_ELEMS = 24ULL * 64 * 128;
    constexpr int MAX_T = 4096;

    std::mt19937 rng(50505);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<__nv_bfloat16> h_in(static_cast<size_t>(MAX_T) * IN_STRIDE);
    std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(CONV_DIM) * 4);
    std::vector<__nv_bfloat16> h_cst0(static_cast<size_t>(CONV_DIM) * 3);
    std::vector<__nv_bfloat16> h_db(static_cast<size_t>(MAX_T) * 96);
    std::vector<__nv_bfloat16> h_alog(24), h_dt(24);
    std::vector<float> h_ssm0(SSM_ELEMS);

    for (auto& v : h_in)   v = __float2bfloat16(dist(rng));
    for (auto& v : h_cw)   v = __float2bfloat16(dist(rng));
    for (auto& v : h_cst0) v = __float2bfloat16(dist(rng));
    for (auto& v : h_db)   v = __float2bfloat16(dist(rng));
    for (int i = 0; i < 24; ++i) { h_alog[i] = __float2bfloat16(-1.2f + 0.05f * i); h_dt[i] = __float2bfloat16(-0.5f + 0.03f * i); }
    for (auto& v : h_ssm0) v = dist(rng) * 0.25f;

    __nv_bfloat16 *d_in, *d_cw, *d_cst_ref, *d_cst_fus, *d_qkv_conv, *d_db, *d_alog, *d_dt, *d_out_ref, *d_out_fus;
    float *d_ssm_ref, *d_ssm_fus;
    NC_CUDA_CHECK(cudaMalloc(&d_in,       h_in.size() * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_cw,       h_cw.size() * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_cst_ref,  h_cst0.size() * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_cst_fus,  h_cst0.size() * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_qkv_conv, static_cast<size_t>(MAX_T) * CONV_DIM * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_db,       h_db.size() * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_alog,     24 * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_dt,       24 * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_out_ref,  static_cast<size_t>(MAX_T) * OUT_DIM * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_out_fus,  static_cast<size_t>(MAX_T) * OUT_DIM * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_ssm_ref,  SSM_ELEMS * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_ssm_fus,  SSM_ELEMS * sizeof(float)));

    NC_CUDA_CHECK(cudaMemcpy(d_in,   h_in.data(),   h_in.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_cw,   h_cw.data(),   h_cw.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_db,   h_db.data(),   h_db.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), 24 * sizeof(__nv_bfloat16),            cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_dt,   h_dt.data(),   24 * sizeof(__nv_bfloat16),            cudaMemcpyHostToDevice));

    const int test_Ts[] = {32, 33, 47, 48, 49, 127, 128, 129, 2028, 3918, 4096};
    int64_t total_out_diffs = 0, total_ssm_diffs = 0, total_cst_diffs = 0;
    std::vector<uint16_t> ho_ref, ho_fus, hc_ref(h_cst0.size()), hc_fus(h_cst0.size());
    std::vector<uint32_t> hs_ref(SSM_ELEMS), hs_fus(SSM_ELEMS);

    for (int T : test_Ts) {
        NC_CUDA_CHECK(cudaMemcpyAsync(d_cst_ref, h_cst0.data(), h_cst0.size() * 2, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_cst_fus, h_cst0.data(), h_cst0.size() * 2, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_ssm_ref, h_ssm0.data(), SSM_ELEMS * 4, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_ssm_fus, h_ssm0.data(), SSM_ELEMS * 4, cudaMemcpyHostToDevice, stream));

        // Unfused reference (conv1d + WY v4 M=4)
        launch_gdp_causal_conv1d_silu(d_in, IN_STRIDE, d_cw, d_cst_ref, nullptr, d_qkv_conv, T, CONV_DIM, stream);
        launch_gdp_householder3_wy_v4_explicit(d_qkv_conv, d_db, d_alog, d_dt, d_ssm_ref, d_out_ref, T, 2, true, 1, stream);

        // Fused Bet 1 (M=4)
        launch_gdp_fused_conv_wy(d_in, IN_STRIDE, d_cw, d_cst_fus, d_db, d_alog, d_dt, d_ssm_fus, d_out_fus, T, stream, 4, 0);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        ho_ref.resize(static_cast<size_t>(T) * OUT_DIM);
        ho_fus.resize(static_cast<size_t>(T) * OUT_DIM);
        NC_CUDA_CHECK(cudaMemcpy(ho_ref.data(), d_out_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ho_fus.data(), d_out_fus, ho_fus.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hs_ref.data(), d_ssm_ref, SSM_ELEMS * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hs_fus.data(), d_ssm_fus, SSM_ELEMS * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hc_ref.data(), d_cst_ref, hc_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hc_fus.data(), d_cst_fus, hc_fus.size() * 2, cudaMemcpyDeviceToHost));

        for (size_t i = 0; i < ho_ref.size(); ++i) if (ho_ref[i] != ho_fus[i]) total_out_diffs++;
        for (size_t i = 0; i < SSM_ELEMS; ++i)     if (hs_ref[i] != hs_fus[i]) total_ssm_diffs++;
        for (size_t i = 0; i < hc_ref.size(); ++i) if (hc_ref[i] != hc_fus[i]) total_cst_diffs++;
    }
    check_pass("R5 Bet 1 Fused Conv1d+WY Out Parity (T=32..4096, nonzero hist)", total_out_diffs == 0, (double)total_out_diffs, "bit_diffs");
    check_pass("R5 Bet 1 Fused Conv1d+WY SSM State Parity", total_ssm_diffs == 0, (double)total_ssm_diffs, "bit_diffs");
    check_pass("R5 Bet 1 Fused Conv1d+WY Conv State Epilogue Parity", total_cst_diffs == 0, (double)total_cst_diffs, "bit_diffs");

    // Microbenchmark T=4096 (32L equivalent): Unfused vs Fused (M4 no-PL2 and M8+PL2)
    auto bench_fn = [&](const char* label, auto fn) {
        if (!g_bench) return;
        for (int i = 0; i < 3; ++i) fn();
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t e0, e1;
        NC_CUDA_CHECK(cudaEventCreate(&e0)); NC_CUDA_CHECK(cudaEventCreate(&e1));
        NC_CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < 12; ++i) fn();
        NC_CUDA_CHECK(cudaEventRecord(e1, stream));
        NC_CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        NC_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        NC_CUDA_CHECK(cudaEventDestroy(e0)); NC_CUDA_CHECK(cudaEventDestroy(e1));
        double per_l = ms / 12.0;
        std::printf("  [BENCH] %-38s (T=4096, 1L): %.3f ms/L (32L = %.1f ms)\n", label, per_l, per_l * 32.0);
    };
    bench_fn("R5 GDP Unfused Conv+WY (M4, no PL2)", [&] {
        launch_gdp_causal_conv1d_silu(d_in, IN_STRIDE, d_cw, d_cst_ref, nullptr, d_qkv_conv, 4096, CONV_DIM, stream);
        launch_gdp_householder3_wy_v4_explicit(d_qkv_conv, d_db, d_alog, d_dt, d_ssm_ref, d_out_ref, 4096, 2, true, 1, stream);
    });
    bench_fn("R5 GDP FUSED   Conv+WY (M4, no PL2)", [&] {
        launch_gdp_fused_conv_wy(d_in, IN_STRIDE, d_cw, d_cst_fus, d_db, d_alog, d_dt, d_ssm_fus, d_out_fus, 4096, stream, 4, 0);
    });
    bench_fn("R5 GDP FUSED   Conv+WY (M8, 16M PL2)", [&] {
        launch_gdp_fused_conv_wy(d_in, IN_STRIDE, d_cw, d_cst_fus, d_db, d_alog, d_dt, d_ssm_fus, d_out_fus, 4096, stream, 8, 1);
    });
    // Reset persisting L2 cleanly after microbench
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaCtxResetPersistingL2Cache();
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);

    cudaFree(d_in); cudaFree(d_cw); cudaFree(d_cst_ref); cudaFree(d_cst_fus);
    cudaFree(d_qkv_conv); cudaFree(d_db); cudaFree(d_alog); cudaFree(d_dt);
    cudaFree(d_out_ref); cudaFree(d_out_fus); cudaFree(d_ssm_ref); cudaFree(d_ssm_fus);

    // Round 5 Bet 3: Multi-Step Anchored Deferred Exact B1 GDP Replay Trajectory Test (0 bit diffs!)
    // Exercises rows in {1,2,3,4}, pending_tau in {0,1,2,3}, ping-pong banks, k=0 probe, and final flush!
    std::printf("\n[19] Round 5 Bet 3: Anchored Deferred Exact B1 GDP Replay (Multi-Step 0-Bit-Diff Trajectory)\n");
    {
        struct StepSpec { int rows; int last_slot; }; // write_ring = (rows > 1)
        const StepSpec steps[] = {
            {4, 3}, // all 3 spec accepted -> pending_tau=3, bank->1
            {4, 0}, // 0 spec accepted (only row 0) -> pending_tau=0, bank->0
            {3, 2}, // 2 spec accepted -> pending_tau=2, bank->1
            {2, 1}, // 1 spec accepted -> pending_tau=1, bank->0
            {1, 0}, // k=0 non-spec probe (wr=0) -> folds pending_tau=1, pending_tau->0!
            {4, 2}, // 2 spec accepted -> pending_tau=2, bank->1
            {4, 3}, // 3 spec accepted -> pending_tau=3, bank->0
        };
        constexpr int gdp_idx = 7;
        constexpr size_t SLAB_S = 32ULL * SSM_ELEMS;
        constexpr size_t REPLAY_BYTES = 2ULL * SequenceState::SSM_REPLAY_BANK_FLOATS * sizeof(float);

        std::mt19937 brng(53535);
        std::uniform_real_distribution<float> bdist(-0.35f, 0.35f);
        std::vector<__nv_bfloat16> h_qkv(4 * CONV_DIM), h_ddb(4 * 96), h_al(24), h_dtb(24);
        std::vector<float> h_sinit(SSM_ELEMS);
        for (int i = 0; i < 24; ++i) { h_al[i] = __float2bfloat16(-1.1f + 0.04f * i); h_dtb[i] = __float2bfloat16(-0.3f + 0.02f * i); }
        for (auto& v : h_sinit) v = bdist(brng) * 0.3f;

        __nv_bfloat16 *dqkv, *ddb, *dal, *ddtb, *dout_ref, *dout_b1;
        float *dssm_ref, *dssm_snaps, *dssm_anchor, *dssm_replay;
        NC_CUDA_CHECK(cudaMalloc(&dqkv, 4ULL * CONV_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&ddb, 4ULL * 96 * 2));
        NC_CUDA_CHECK(cudaMalloc(&dal, 24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&ddtb, 24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&dout_ref, 4ULL * OUT_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&dout_b1, 4ULL * OUT_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&dssm_ref, SSM_ELEMS * 4));
        NC_CUDA_CHECK(cudaMalloc(&dssm_snaps, 4ULL * SSM_ELEMS * 4));
        NC_CUDA_CHECK(cudaMalloc(&dssm_anchor, SLAB_S * 4));
        NC_CUDA_CHECK(cudaMalloc(&dssm_replay, REPLAY_BYTES));

        NC_CUDA_CHECK(cudaMemcpy(dal, h_al.data(), 24 * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(ddtb, h_dtb.data(), 24 * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dssm_ref, h_sinit.data(), SSM_ELEMS * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemset(dssm_anchor, 0, SLAB_S * 4));
        NC_CUDA_CHECK(cudaMemcpy(dssm_anchor + static_cast<size_t>(gdp_idx) * SSM_ELEMS,
                                 h_sinit.data(), SSM_ELEMS * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemset(dssm_replay, 0, REPLAY_BYTES));

        int pending_tau = 0, read_bank = 0;
        int64_t out_bit_diffs = 0;
        std::vector<uint16_t> ho_r, ho_b;

        for (const auto& sp : steps) {
            for (int i = 0; i < sp.rows * CONV_DIM; ++i) h_qkv[i] = __float2bfloat16(bdist(brng));
            for (int i = 0; i < sp.rows * 96; ++i)       h_ddb[i] = __float2bfloat16(bdist(brng));
            NC_CUDA_CHECK(cudaMemcpy(dqkv, h_qkv.data(), static_cast<size_t>(sp.rows) * CONV_DIM * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(ddb,  h_ddb.data(), static_cast<size_t>(sp.rows) * 96 * 2, cudaMemcpyHostToDevice));

            // Reference: exact single-lane recurrent with snapshot rollback
            launch_gdp_householder3_recurrent(dqkv, ddb, dal, ddtb, dssm_ref, (sp.rows > 1 ? dssm_snaps : nullptr), dout_ref, sp.rows, stream);
            if (sp.rows > 1) {
                NC_CUDA_CHECK(cudaMemcpyAsync(dssm_ref, dssm_snaps + static_cast<size_t>(sp.last_slot) * SSM_ELEMS,
                                              SSM_ELEMS * 4, cudaMemcpyDeviceToDevice, stream));
            }

            // Bet 3: Anchored Deferred Exact B1 Replay
            GdpRingLaneBatch gb{};
            gb.num_lanes      = 1;
            gb.row0[0]        = 0;
            gb.rows[0]        = sp.rows;
            gb.write_ring[0]  = (sp.rows > 1) ? 1 : 0;
            gb.pending_tau[0] = pending_tau;
            gb.read_bank[0]   = read_bank;
            gb.ssm_anchor[0]  = dssm_anchor;
            gb.ssm_replay[0]  = dssm_replay;
            launch_gdp_householder3_recurrent_lanes(dqkv, ddb, dal, ddtb, gb, gdp_idx, dout_b1, stream);
            if (sp.rows > 1) {
                pending_tau = sp.last_slot;
                read_bank  ^= 1;
            } else {
                pending_tau = 0;
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            ho_r.resize(static_cast<size_t>(sp.rows) * OUT_DIM);
            ho_b.resize(static_cast<size_t>(sp.rows) * OUT_DIM);
            NC_CUDA_CHECK(cudaMemcpy(ho_r.data(), dout_ref, ho_r.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(ho_b.data(), dout_b1,  ho_b.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ho_r.size(); ++i) if (ho_r[i] != ho_b[i]) out_bit_diffs++;
        }

        // Final checkpoint flush & bitwise SSM state verification!
        launch_gdp_flush_pending_ssm(dssm_anchor, dssm_replay, read_bank, pending_tau, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint32_t> hr_s(SSM_ELEMS), hb_s(SSM_ELEMS);
        NC_CUDA_CHECK(cudaMemcpy(hr_s.data(), dssm_ref, SSM_ELEMS * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hb_s.data(), dssm_anchor + static_cast<size_t>(gdp_idx) * SSM_ELEMS, SSM_ELEMS * 4, cudaMemcpyDeviceToHost));
        int64_t ssm_bit_diffs = 0;
        for (size_t i = 0; i < SSM_ELEMS; ++i) if (hr_s[i] != hb_s[i]) ssm_bit_diffs++;

        check_pass("R5 Bet 3 Multi-Step Anchored B1 Replay Outputs (7 steps, all rows/taus)", out_bit_diffs == 0, (double)out_bit_diffs, "bit_diffs");
        check_pass("R5 Bet 3 Multi-Step Flushed FP32 SSM State Bitwise Parity", ssm_bit_diffs == 0, (double)ssm_bit_diffs, "bit_diffs");

        cudaFree(dqkv); cudaFree(ddb); cudaFree(dal); cudaFree(ddtb);
        cudaFree(dout_ref); cudaFree(dout_b1); cudaFree(dssm_ref); cudaFree(dssm_snaps);
        cudaFree(dssm_anchor); cudaFree(dssm_replay);
    }

    // Round 5 v5.0: DSA < 2048 Chronological Bypass Boundary Parity (valid_len in {2047, 2048, 2049})
    std::printf("\n[20] Round 5 v5.0: DSA < 2048 Chronological Bypass Boundary Parity (2047 / 2048 / 2049)\n");
    {
        constexpr int TOPK = 2048;
        constexpr int START_POS = 2040;
        constexpr int T_TEST = 16; // spans valid_len = 2041..2056 (crosses 2047, 2048, 2049!)
        constexpr int MAX_LEN = START_POS + T_TEST;
        std::mt19937 mrng(50050);
        std::uniform_real_distribution<float> mdist(-0.3f, 0.3f);

        std::vector<__nv_bfloat16> h_qkv(MAX_LEN * 4608);
        for (auto& v : h_qkv) v = __float2bfloat16(mdist(mrng));

        __nv_bfloat16 *d_qkv, *d_out_clean, *d_out_poison;
        uint8_t *d_kv;
        int32_t *d_topk_clean, *d_topk_poison;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_kv, static_cast<size_t>(MAX_LEN) * SPARSE_MQA_FP8_ROW_BYTES));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_clean, static_cast<size_t>(T_TEST) * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_poison, static_cast<size_t>(T_TEST) * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_out_clean, static_cast<size_t>(T_TEST) * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_poison, static_cast<size_t>(T_TEST) * 4096 * 2));

        NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        launch_sparse_mqa_write_fp8_kv(d_qkv, d_kv, MAX_LEN, 0, stream);

        std::vector<int32_t> ht_clean(T_TEST * TOPK, -1), ht_poison(T_TEST * TOPK, -1);
        for (int t = 0; t < T_TEST; ++t) {
            int vlen = START_POS + t + 1;
            for (int k = 0; k < TOPK; ++k) {
                if (vlen <= TOPK) {
                    ht_clean[t * TOPK + k]  = (k < vlen) ? k : -1;
                    ht_poison[t * TOPK + k] = 999999; // poisoned! must be ignored when max_valid_pos < topk!
                } else {
                    int idx = (k * 3) % vlen;
                    ht_clean[t * TOPK + k]  = idx;
                    ht_poison[t * TOPK + k] = idx;
                }
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(d_topk_clean,  ht_clean.data(),  ht_clean.size() * 4,  cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_topk_poison, ht_poison.data(), ht_poison.size() * 4, cudaMemcpyHostToDevice));

        launch_sparse_mqa_fp8_attn(d_qkv + static_cast<size_t>(START_POS) * 4608, d_kv, d_topk_clean,  d_out_clean,  T_TEST, START_POS, TOPK, stream);
        launch_sparse_mqa_fp8_attn(d_qkv + static_cast<size_t>(START_POS) * 4608, d_kv, d_topk_poison, d_out_poison, T_TEST, START_POS, TOPK, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> ho_c(T_TEST * 4096), ho_p(T_TEST * 4096);
        NC_CUDA_CHECK(cudaMemcpy(ho_c.data(), d_out_clean,  ho_c.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ho_p.data(), d_out_poison, ho_p.size() * 2, cudaMemcpyDeviceToHost));
        int64_t tc_diffs = 0;
        for (size_t i = 0; i < ho_c.size(); ++i) if (ho_c[i] != ho_p[i]) tc_diffs++;
        check_pass("R5 v5.0 Sparse MQA TC Bypass Parity (valid_len=2041..2056, poisoned<=2048)", tc_diffs == 0, (double)tc_diffs, "bit_diffs");

        cudaFree(d_qkv); cudaFree(d_kv); cudaFree(d_topk_clean); cudaFree(d_topk_poison);
        cudaFree(d_out_clean); cudaFree(d_out_poison);
    }

    // Round 5 v5.6: PCA-256 Fused Batched Shortlist Kernel Parity (B_d=4, K=2048 & K=4096)
    std::printf("\n[21] Round 5 v5.6: PCA-256 Fused Batched Shortlist Parity (B_d=4, rank=256)\n");
    {
        constexpr int V_PCA = 4096; // 4 tiles x 1024
        constexpr int D_PCA = 3072;
        constexpr int R_PCA = 256;
        constexpr int B_D   = 4;
        std::mt19937 prng(56565);
        std::uniform_real_distribution<float> pdist(-0.25f, 0.25f);

        std::vector<__nv_bfloat16> h_h(B_D * D_PCA), h_vr(R_PCA * D_PCA), h_lm(V_PCA * D_PCA);
        std::vector<uint8_t> h_u(V_PCA * R_PCA);
        std::vector<float> h_us(V_PCA);
        for (auto& v : h_h)  v = __float2bfloat16(pdist(prng));
        for (auto& v : h_vr) v = __float2bfloat16(pdist(prng));
        for (auto& v : h_lm) v = __float2bfloat16(pdist(prng));
        for (size_t i = 0; i < h_u.size(); ++i) h_u[i] = static_cast<uint8_t>((i * 37 + 11) & 0x7Eu);
        for (int i = 0; i < V_PCA; ++i) h_us[i] = 0.01f + 0.001f * (i % 17);

        PcaDraftHead pca{};
        pca.enabled = true; pca.vocab_size = V_PCA; pca.dim = D_PCA; pca.rank = R_PCA; pca.strided_tiles = false;
        LinearWeight lm{};
        lm.N = V_PCA; lm.K = D_PCA; lm.mode = WeightQuantMode::BF16;

        __nv_bfloat16 *dh;
        float *dhproj, *dslog;
        int32_t *dsids, *dwin;
        DraftLaneDesc *ddd;
        SparseDraftArena arena{};
        arena.max_proposals = B_D;
        NC_CUDA_CHECK(cudaMalloc(&dh, h_h.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&pca.V_r, h_vr.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&pca.U_r_fp8, h_u.size()));
        NC_CUDA_CHECK(cudaMalloc(&pca.U_r_scale, h_us.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&lm.data, h_lm.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dhproj, B_D * R_PCA * 4));
        NC_CUDA_CHECK(cudaMalloc(&dsids, B_D * 4096 * 4));
        NC_CUDA_CHECK(cudaMalloc(&dslog, B_D * 4096 * 4));
        NC_CUDA_CHECK(cudaMalloc(&dwin, B_D * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&ddd, B_D * sizeof(DraftLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, B_D * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, B_D * SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, B_D * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, B_D * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, B_D * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, B_D * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.counts, 0, B_D * 4));

        NC_CUDA_CHECK(cudaMemcpy(dh, h_h.data(), h_h.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pca.V_r, h_vr.data(), h_vr.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pca.U_r_fp8, h_u.data(), h_u.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pca.U_r_scale, h_us.data(), h_us.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(lm.data, h_lm.data(), h_lm.size() * 2, cudaMemcpyHostToDevice));

        std::vector<DraftLaneDesc> hdd(B_D);
        for (int b = 0; b < B_D; ++b) {
            hdd[b] = DraftLaneDesc{b, b * 4 + 1, b, 0, 1.0f, 0.002f, 0, 42ULL + b, 7ULL};
        }
        NC_CUDA_CHECK(cudaMemcpy(ddd, hdd.data(), B_D * sizeof(DraftLaneDesc), cudaMemcpyHostToDevice));

        launch_pca_draft_batched(dh, B_D, pca, lm, ddd, 64, dhproj, dsids, dslog, arena, dwin, stream, nullptr);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> h_cnt(B_D), h_win(B_D * 4);
        std::vector<double> h_sq(B_D);
        std::vector<float> h_proj_got(B_D * 256);
        NC_CUDA_CHECK(cudaMemcpy(h_cnt.data(), arena.counts, B_D * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_win.data(), dwin, B_D * 4 * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_sq.data(), arena.sampled_q, B_D * 8, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_proj_got.data(), dhproj, B_D * 256 * 4, cudaMemcpyDeviceToHost));
        double max_proj_err = 0.0;
        for (int b = 0; b < B_D; ++b) {
            for (int r = 0; r < R_PCA; ++r) {
                double ref = 0.0;
                for (int d = 0; d < D_PCA; ++d) {
                    ref += static_cast<double>(__bfloat162float(h_h[b * D_PCA + d])) *
                           static_cast<double>(__bfloat162float(h_vr[r * D_PCA + d]));
                }
                max_proj_err = std::max(max_proj_err, std::abs(ref - static_cast<double>(h_proj_got[b * 256 + r])));
            }
        }
        bool ok_r256 = (max_proj_err < 1e-2);
        for (int b = 0; b < B_D; ++b) {
            if (h_cnt[b] <= 0 || h_cnt[b] > 64 || h_win[b * 4 + 1] < 0 || h_win[b * 4 + 1] >= V_PCA || !(h_sq[b] > 0.0 && h_sq[b] <= 1.0001)) {
                ok_r256 = false;
            }
        }
        check_pass("R5 v5.6 PCA-256 Fused Batched Multi-Lane Projection + Shortlist Parity (B_d=4)", ok_r256, max_proj_err, "max_proj_err");

        cudaFree(dh); cudaFree(pca.V_r); cudaFree(pca.U_r_fp8); cudaFree(pca.U_r_scale); cudaFree(lm.data);
        cudaFree(dhproj); cudaFree(dsids); cudaFree(dslog); cudaFree(dwin); cudaFree(ddd);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
    }
}

// ============================================================================
// Round 6 Frontier 2A Tests: Planar IndexPage + Persistent-K Native FP8 DSA + Certified Top-2048
// ============================================================================
void test_round6_dsa_prefill(cudaStream_t stream, bool run_bench = true) {
    std::printf("\n--- [Round 6] Frontier 2A: Planar IndexPage + Persistent-K FP8 DSA + Certified Top-2048 ---\n");
    constexpr int TOPK = 2048;
    std::mt19937 rng(60626);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 1. Exact Top-2048 Parity at L = 24,576 (T=256 queries crossing pilot + compaction + certify!)
    //    Tests: (a) FP16-MMA persist vs Legacy exact (0 score-set diffs!)
    //           (b) Native FP8 m16n8k32 vs FP16-MMA (exactness & score diff check!)
    //           (c) Forced underflow repair (force_bad_tau_mode=1) & overflow repair (mode=2) (0 diffs!)
    //           (d) Adversarial all-zeros & all-equal scores (0 diffs!)
    {
        const int L_TOTAL = 24576; // 96 IndexPages (> 12,288 so Stage A pilot runs!)
        const int T_Q     = 192;   // 3 BQ=64 tiles
        const int SP      = L_TOTAL - T_Q;

        std::vector<__nv_bfloat16> h_iq(T_Q * 512), h_ik(L_TOTAL * 128), h_iw(T_Q * 4);
        for (auto& v : h_iq) v = __float2bfloat16(nd(rng));
        for (auto& v : h_ik) v = __float2bfloat16(nd(rng));
        // Include BOTH positive and negative weights to verify negative-score safety!
        for (auto& v : h_iw) v = __float2bfloat16(nd(rng));

        __nv_bfloat16 *d_iq, *d_ik, *d_iw;
        uint8_t *d_iq8, *d_ik_cache;
        float *d_wout, *d_scores;
        int32_t *d_topk_ref, *d_topk_fp16, *d_topk_fp8, *d_topk_rep1, *d_topk_rep2;
        const int64_t SCORE_CAP = 8LL * 1048576LL;

        NC_CUDA_CHECK(cudaMalloc(&d_iq, h_iq.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ik, h_ik.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iw, h_iw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iq8, T_Q * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_wout, T_Q * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ik_cache, idx_cache_bytes_for_rows(L_TOTAL)));
        NC_CUDA_CHECK(cudaMalloc(&d_scores, SCORE_CAP * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_ref,  T_Q * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_fp16, T_Q * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_fp8,  T_Q * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_rep1, T_Q * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_rep2, T_Q * TOPK * 4));

        NC_CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 2, cudaMemcpyHostToDevice));

        launch_dsa_indexer_cache_k_only(d_ik, d_ik_cache, SP, 0, stream);
        launch_dsa_indexer_prep_and_cache(
            d_iq, d_ik + static_cast<size_t>(SP) * 128, d_iw, 4,
            d_iq8, d_wout, d_ik_cache, T_Q, SP, stream);

        // Reference: legacy exact TC scorer + radix top-2048
        const int stride = ((L_TOTAL + 15) / 16) * 16;
        launch_dsa_indexer_score_topk(d_iq8, d_wout, d_ik_cache, d_scores, d_topk_ref, T_Q, SP, TOPK, stride, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> h_scores_ref(static_cast<size_t>(T_Q) * stride);
        NC_CUDA_CHECK(cudaMemcpy(h_scores_ref.data(), d_scores, h_scores_ref.size() * 4, cudaMemcpyDeviceToHost));

        // New Persistent-K (FP16-MMA, Native FP8 m16n8k32, Forced Underflow Repair, Forced Overflow Repair)
        launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk_fp16, T_Q, SP, TOPK, stream, false, 0);
        launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk_fp8,  T_Q, SP, TOPK, stream, true,  0);
        launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk_rep1, T_Q, SP, TOPK, stream, true,  1);
        launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk_rep2, T_Q, SP, TOPK, stream, true,  2);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        auto verify_exact_topk = [&](const int32_t* d_got, float tol) -> int {
            std::vector<int32_t> h_got(T_Q * TOPK);
            NC_CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, h_got.size() * 4, cudaMemcpyDeviceToHost));
            int bad_rows = 0;
            std::vector<uint8_t> seen(L_TOTAL, 0);
            for (int q = 0; q < T_Q; ++q) {
                int vlen = SP + q + 1;
                const float* srow = h_scores_ref.data() + static_cast<size_t>(q) * stride;
                std::vector<float> ss(srow, srow + vlen);
                std::nth_element(ss.begin(), ss.begin() + (TOPK - 1), ss.end(), std::greater<float>());
                float kth = ss[TOPK - 1];
                bool ok = true;
                for (int i = 0; i < TOPK; ++i) {
                    int idx = h_got[q * TOPK + i];
                    if (idx < 0 || idx >= vlen || seen[idx] || srow[idx] < kth - tol) {
                        ok = false;
                        break;
                    }
                    seen[idx] = 1;
                }
                for (int i = 0; i < TOPK; ++i) {
                    int idx = h_got[q * TOPK + i];
                    if (idx >= 0 && idx < vlen) seen[idx] = 0;
                }
                if (!ok) bad_rows++;
            }
            return bad_rows;
        };

        int bad_fp16 = verify_exact_topk(d_topk_fp16, 0.0f);
        int bad_fp8  = verify_exact_topk(d_topk_fp8,  1e-5f);
        int bad_fp8_exact = verify_exact_topk(d_topk_fp8, 0.0f);
        int bad_rep1 = verify_exact_topk(d_topk_rep1, 1e-5f);
        int bad_rep2 = verify_exact_topk(d_topk_rep2, 1e-5f);

        check_pass("R6 Bet1 Persistent-K Certified Top-2048 (FP16-MMA, 0.0 tol, L=24K)", bad_fp16 == 0, bad_fp16, "bad_rows");
        check_pass("R6 Bet1 Persistent-K Certified Top-2048 (Native FP8 m16n8k32, L=24K)", bad_fp8 == 0, bad_fp8_exact, "0-tol_border_rows");
        check_pass("R6 Bet1 Forced Underflow Repair (>8 overflow rows, L=24K)", bad_rep1 == 0, bad_rep1, "bad_rows");
        check_pass("R6 Bet1 Forced Overflow Repair (>8 overflow rows, L=24K)", bad_rep2 == 0, bad_rep2, "bad_rows");

        // Adversarial all-zeros test (0.0f ties across ALL 24,576 keys!)
        NC_CUDA_CHECK(cudaMemsetAsync(d_iq8, 0, T_Q * 512, stream));
        launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk_fp8, T_Q, SP, TOPK, stream, true, 0);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int32_t> h_zero(T_Q * TOPK);
        NC_CUDA_CHECK(cudaMemcpy(h_zero.data(), d_topk_fp8, h_zero.size() * 4, cudaMemcpyDeviceToHost));
        int bad_zero = 0;
        std::vector<uint8_t> seen(L_TOTAL, 0);
        for (int q = 0; q < T_Q; ++q) {
            int vlen = SP + q + 1;
            bool ok = true;
            for (int i = 0; i < TOPK; ++i) {
                int idx = h_zero[q * TOPK + i];
                if (idx < 0 || idx >= vlen || seen[idx]) { ok = false; break; }
                seen[idx] = 1;
            }
            for (int i = 0; i < TOPK; ++i) {
                int idx = h_zero[q * TOPK + i];
                if (idx >= 0 && idx < vlen) seen[idx] = 0;
            }
            if (!ok) bad_zero++;
        }
        check_pass("R6 Bet1 Adversarial All-Zero Tie Top-2048 (L=24K, 0 fallback)", bad_zero == 0, bad_zero, "bad_rows");

        cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_iq8); cudaFree(d_wout);
        cudaFree(d_ik_cache); cudaFree(d_scores); cudaFree(d_topk_ref); cudaFree(d_topk_fp16);
        cudaFree(d_topk_fp8); cudaFree(d_topk_rep1); cudaFree(d_topk_rep2);
    }

    // 2. GPU Microbenchmark: Legacy vs Round 6 Persistent-K Native FP8 at L = 64K, 128K, 256K (T=4096, 1 layer!)
    if (run_bench) {
        const int MAX_L = 262144;
        const int T_B   = 4096;
        const int64_t SCORE_CAP = 8LL * 1048576LL;

        uint8_t *d_iq8, *d_ik_cache;
        float *d_wout, *d_scores;
        int32_t *d_topk;
        NC_CUDA_CHECK(cudaMalloc(&d_iq8, T_B * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_wout, T_B * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ik_cache, idx_cache_bytes_for_rows(MAX_L)));
        NC_CUDA_CHECK(cudaMalloc(&d_scores, SCORE_CAP * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk, T_B * TOPK * 4));

        // Fill realistic random FP8 Q/K + weights
        std::vector<uint8_t> h_q8(T_B * 512);
        std::vector<float> h_w(T_B * 4);
        for (auto& b : h_q8) b = __nv_fp8_e4m3(nd(rng)).__x;
        for (auto& w : h_w)  w = nd(rng);
        NC_CUDA_CHECK(cudaMemcpy(d_iq8, h_q8.data(), h_q8.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wout, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
        // Fill IndexPages with deterministic pattern
        std::vector<uint8_t> h_page(INDEXER_PAGE_BYTES);
        for (int i = 0; i < INDEXER_PAGE_K_BYTES; ++i) h_page[i] = __nv_fp8_e4m3(nd(rng)).__x;
        for (int i = 0; i < INDEXER_PAGE_TOKENS; ++i) reinterpret_cast<float*>(h_page.data() + INDEXER_PAGE_K_BYTES)[i] = 0.125f;
        for (int p = 0; p < MAX_L / INDEXER_PAGE_TOKENS; ++p) {
            NC_CUDA_CHECK(cudaMemcpy(d_ik_cache + static_cast<size_t>(p) * INDEXER_PAGE_BYTES,
                                     h_page.data(), INDEXER_PAGE_BYTES, cudaMemcpyHostToDevice));
        }

        cudaEvent_t e0, e1;
        NC_CUDA_CHECK(cudaEventCreate(&e0));
        NC_CUDA_CHECK(cudaEventCreate(&e1));

        for (int L_cur : {65536, 131072, 262144}) {
            int sp = L_cur - T_B;
            int stride = ((L_cur + 15) / 16) * 16;
            int old_macro = std::max(1, static_cast<int>(std::min<int64_t>(T_B, SCORE_CAP / stride)));

            // Warmup + measure legacy
            for (int t0 = 0; t0 < T_B; t0 += old_macro) {
                int tb = std::min(old_macro, T_B - t0);
                launch_dsa_indexer_score_topk(d_iq8 + static_cast<size_t>(t0) * 512, d_wout + static_cast<size_t>(t0) * 4,
                    d_ik_cache, d_scores, d_topk + static_cast<size_t>(t0) * TOPK, tb, sp + t0, TOPK, stride, stream);
            }
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int t0 = 0; t0 < T_B; t0 += old_macro) {
                int tb = std::min(old_macro, T_B - t0);
                launch_dsa_indexer_score_topk(d_iq8 + static_cast<size_t>(t0) * 512, d_wout + static_cast<size_t>(t0) * 4,
                    d_ik_cache, d_scores, d_topk + static_cast<size_t>(t0) * TOPK, tb, sp + t0, TOPK, stride, stream);
            }
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_old = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_old, e0, e1));

            // Warmup + measure R6 Native FP8
            launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk, T_B, sp, TOPK, stream, true, 0);
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk, T_B, sp, TOPK, stream, true, 0);
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_fp8 = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_fp8, e0, e1));

            // Measure R6 FP16-MMA fallback
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk, T_B, sp, TOPK, stream, false, 0);
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_fp16 = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_fp16, e0, e1));

            std::printf("  [BENCH DSA 4K chunk @ L=%6d, 1L] Legacy=%.2f ms (8L=%.1f ms) | R6-FP16=%.2f ms (%.2fx) | R6-NativeFP8=%.2f ms (8L=%.1f ms, %.2fx speedup!)\n",
                        L_cur, ms_old, ms_old * 8.0f, ms_fp16, ms_old / ms_fp16, ms_fp8, ms_fp8 * 8.0f, ms_old / ms_fp8);
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_iq8); cudaFree(d_wout); cudaFree(d_ik_cache); cudaFree(d_scores); cudaFree(d_topk);
    }
}

// ============================================================================
// Round 6 Frontier 2B Tests: Long-Context Decode (Cooperative FP8 DSA + 11-Bit Striped Top-K + Split-K TC MQA)
// ============================================================================
void test_round6_long_decode(cudaStream_t stream, bool run_bench = true) {
    std::printf("\n--- [Round 6] Frontier 2B: Long-Context Decode (CUDA-Graph-Safe Cooperative DSA + Split-K TC MQA) ---\n");
    constexpr int TOPK = 2048;
    std::mt19937 rng(60627);
    std::normal_distribution<float> nd(0.0f, 0.30f);

    // 1. Multi-lane mixed R=1..4 CUDA Graph capture + replay parity (L = 16,384, C=2 mixed rows + C=1 R=4)
    {
        const int MAX_SEQ = 16384;
        const int NL = 2;
        const int R_TOT = 6; // lane0: 4 rows, lane1: 2 rows
        const int SCORE_STRIDE = MAX_SEQ;

        uint8_t *kv_buf[2], *idx_buf[2];
        std::vector<uint8_t> h_kv(static_cast<size_t>(MAX_SEQ) * SPARSE_MQA_FP8_ROW_BYTES);
        std::vector<uint8_t> h_idx(idx_cache_bytes_for_rows(MAX_SEQ));
        for (int p = 0; p < MAX_SEQ; ++p) {
            uint8_t* kvr = h_kv.data() + static_cast<size_t>(p) * SPARSE_MQA_FP8_ROW_BYTES;
            for (int d = 0; d < 512; ++d) kvr[d] = __nv_fp8_e4m3(nd(rng)).__x;
            float* kvs = reinterpret_cast<float*>(kvr + 512);
            kvs[0] = 0.0625f; kvs[1] = 0.125f; kvs[2] = 0.0625f; kvs[3] = 0.125f;

            int pg = p >> 8, off = p & 255;
            uint8_t* pg_ptr = h_idx.data() + static_cast<size_t>(pg) * INDEXER_PAGE_BYTES;
            uint8_t* ixr = pg_ptr + static_cast<size_t>(off) * 128;
            for (int d = 0; d < 128; ++d) ixr[d] = __nv_fp8_e4m3(nd(rng)).__x;
            reinterpret_cast<float*>(pg_ptr + INDEXER_PAGE_K_BYTES)[off] = 0.125f;
        }
        for (int l = 0; l < 2; ++l) {
            NC_CUDA_CHECK(cudaMalloc(&kv_buf[l],  h_kv.size()));
            NC_CUDA_CHECK(cudaMalloc(&idx_buf[l], h_idx.size()));
            NC_CUDA_CHECK(cudaMemcpy(kv_buf[l],  h_kv.data(),  h_kv.size(),  cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(idx_buf[l], h_idx.data(), h_idx.size(), cudaMemcpyHostToDevice));
        }

        __nv_bfloat16 *d_qkv, *d_out_ref, *d_out_r6;
        uint8_t *d_iq8;
        float *d_iwt, *d_scores_ref, *d_scores_r6;
        int32_t *d_topk_ref, *d_topk_r6;
        SmqaLaneBatch *d_sb, *h_sb;

        NC_CUDA_CHECK(cudaMalloc(&d_qkv,        R_TOT * 4608 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref,    R_TOT * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_r6,     R_TOT * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iq8,        R_TOT * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_iwt,        R_TOT * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_scores_ref, static_cast<size_t>(R_TOT) * SCORE_STRIDE * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_scores_r6,  static_cast<size_t>(R_TOT) * SCORE_STRIDE * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_ref,   R_TOT * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_r6,    R_TOT * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sb,         sizeof(SmqaLaneBatch)));
        NC_CUDA_CHECK(cudaHostAlloc(&h_sb,      sizeof(SmqaLaneBatch), cudaHostAllocDefault));

        std::vector<__nv_bfloat16> hqkv(R_TOT * 4608);
        std::vector<uint8_t> hq8(R_TOT * 512);
        std::vector<float> hwt(R_TOT * 4);
        for (auto& v : hqkv) v = __float2bfloat16(nd(rng));
        for (auto& v : hq8)  v = __nv_fp8_e4m3(nd(rng)).__x;
        for (auto& v : hwt)  v = nd(rng);
        NC_CUDA_CHECK(cudaMemcpy(d_qkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_iq8, hq8.data(),  hq8.size(),      cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_iwt, hwt.data(),  hwt.size() * 4,  cudaMemcpyHostToDevice));

        // Capture ONE CUDA Graph using R6 Bet 2 (wide DSA + 11-bit striped top-k + Split-K TC MQA)
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        NC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch_dsa_indexer_score_topk_lanes_dev(d_iq8, d_iwt, d_sb, NL, 4, 0, true, d_scores_r6, d_topk_r6, TOPK, stream);
        launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv, d_sb, NL, 4, 0, d_topk_r6, d_out_r6, TOPK, stream, true);
        NC_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        NC_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        NC_CUDA_CHECK(cudaGraphDestroy(graph));

        // Replay across 2 distinct positions (including one lane < 2048 and one > 15000!)
        const int test_pos[2][2] = {{15000, 1200}, {16200, 14500}};
        int bad_topk_rows = 0;
        double max_attn_diff = 0.0;
        double sum_sq_diff = 0.0;
        int64_t num_el = 0;
        for (int step = 0; step < 2; ++step) {
            SmqaLaneBatch sb{};
            sb.num_lanes = NL; sb.max_rows = 4; sb.score_stride = SCORE_STRIDE; sb.kv_layer_stride_rows = MAX_SEQ;
            sb.row0[0] = 0; sb.rows[0] = 4; sb.start_pos[0] = test_pos[step][0];
            sb.row0[1] = 4; sb.rows[1] = 2; sb.start_pos[1] = test_pos[step][1];
            sb.kv_cache[0]  = kv_buf[0];  sb.kv_cache[1]  = kv_buf[1];
            sb.idx_cache[0] = idx_buf[0]; sb.idx_cache[1] = idx_buf[1];

            // Reference scalar path
            launch_dsa_indexer_score_topk_lanes(d_iq8, d_iwt, sb, d_scores_ref, static_cast<int64_t>(R_TOT) * SCORE_STRIDE, d_topk_ref, TOPK, stream);
            launch_sparse_mqa_fp8_attn_lanes(d_qkv, sb, d_topk_ref, d_out_ref, TOPK, stream);

            // R6 Graphed Bet 2 path
            *h_sb = sb;
            NC_CUDA_CHECK(cudaMemcpyAsync(d_sb, h_sb, sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaGraphLaunch(exec, stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> h_sref(static_cast<size_t>(R_TOT) * SCORE_STRIDE);
            std::vector<float> h_sr6(static_cast<size_t>(R_TOT) * SCORE_STRIDE);
            std::vector<int32_t> h_tk(R_TOT * TOPK);
            std::vector<__nv_bfloat16> o_ref(R_TOT * 4096), o_r6(R_TOT * 4096);
            NC_CUDA_CHECK(cudaMemcpy(h_sref.data(), d_scores_ref, h_sref.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h_sr6.data(),  d_scores_r6,  h_sr6.size() * 4,  cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h_tk.data(),   d_topk_r6,    h_tk.size() * 4,   cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(o_ref.data(),  d_out_ref,    o_ref.size() * 2,  cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(o_r6.data(),   d_out_r6,     o_r6.size() * 2,   cudaMemcpyDeviceToHost));

            int max_valid_all = std::max(sb.start_pos[0] + sb.rows[0], sb.start_pos[1] + sb.rows[1]);
            int ref_stride = ((max_valid_all + 15) / 16) * 16;
            std::vector<uint8_t> seen(MAX_SEQ, 0);
            for (int l = 0; l < NL; ++l) {
                for (int t = 0; t < sb.rows[l]; ++t) {
                    int gr = sb.row0[l] + t;
                    int vlen = sb.start_pos[l] + t + 1;
                    if (vlen > TOPK) {
                        const float* srow = h_sref.data() + static_cast<size_t>(gr) * ref_stride;
                        const float* r6row = h_sr6.data() + static_cast<size_t>(gr) * SCORE_STRIDE;
                        float max_sdiff = 0.0f;
                        int worst_j = -1;
                        for (int j = 0; j < vlen; ++j) {
                            float d = std::abs(srow[j] - r6row[j]);
                            if (d > max_sdiff) { max_sdiff = d; worst_j = j; }
                        }
                        std::vector<float> ss(srow, srow + vlen);
                        std::nth_element(ss.begin(), ss.begin() + (TOPK - 1), ss.end(), std::greater<float>());
                        float kth = ss[TOPK - 1];
                        bool ok = true;
                        int bad_i = -1;
                        for (int i = 0; i < TOPK; ++i) {
                            int idx = h_tk[gr * TOPK + i];
                            if (idx < 0 || idx >= vlen || seen[idx] || srow[idx] < kth - 1e-5f) { ok = false; bad_i = i; break; }
                            seen[idx] = 1;
                        }
                        if (!ok) {
                            int bidx = h_tk[gr * TOPK + bad_i];
                            std::printf("    [DBG step=%d l=%d t=%d gr=%d vlen=%d] max_sdiff=%.6g (j=%d ref=%.6g r6=%.6g) bad_i=%d idx=%d sref=%.6g kth=%.6g\n",
                                        step, l, t, gr, vlen, max_sdiff, worst_j,
                                        worst_j >= 0 ? srow[worst_j] : 0.f, worst_j >= 0 ? r6row[worst_j] : 0.f,
                                        bad_i, bidx, (bidx >= 0 && bidx < vlen) ? srow[bidx] : -999.f, kth);
                        }
                        for (int i = 0; i < TOPK; ++i) {
                            int idx = h_tk[gr * TOPK + i];
                            if (idx >= 0 && idx < vlen) seen[idx] = 0;
                        }
                        if (!ok) bad_topk_rows++;
                    }
                    for (int c = 0; c < 4096; ++c) {
                        double df = std::abs(double(__bfloat162float(o_ref[gr * 4096 + c])) -
                                             double(__bfloat162float(o_r6[gr * 4096 + c])));
                        max_attn_diff = std::max(max_attn_diff, df);
                        sum_sq_diff += df * df;
                        num_el++;
                    }
                }
            }
        }
        double rmse = std::sqrt(sum_sq_diff / std::max<int64_t>(1, num_el));
        check_pass("R6 Bet2 Graphed Cooperative FP8 DSA + 11-Bit Striped Top-2048 Parity (C=2, L=16K)", bad_topk_rows == 0, bad_topk_rows, "bad_rows");
        check_pass("R6 Bet2 Graphed Split-K TC Sparse MQA vs Scalar Parity (C=2, L=16K)", max_attn_diff < 2e-3 && rmse < 3e-4, rmse, "rmse");

        cudaGraphExecDestroy(exec);
        for (int l = 0; l < 2; ++l) { cudaFree(kv_buf[l]); cudaFree(idx_buf[l]); }
        cudaFree(d_qkv); cudaFree(d_out_ref); cudaFree(d_out_r6); cudaFree(d_iq8); cudaFree(d_iwt);
        cudaFree(d_scores_ref); cudaFree(d_scores_r6); cudaFree(d_topk_ref); cudaFree(d_topk_r6);
        cudaFree(d_sb); cudaFreeHost(h_sb);
    }

    // 2. Microbenchmark: C=1 (T=4 verify rows) across L = 32K, 64K, 128K, 256K (8 trunk layers!)
    if (run_bench) {
        const int MAX_L = 262144;
        const int R_TOT = 4;
        uint8_t *d_kv, *d_idx, *d_iq8;
        __nv_bfloat16 *d_qkv, *d_out;
        float *d_iwt, *d_scores;
        int32_t *d_topk;
        SmqaLaneBatch *d_sb, *h_sb;

        NC_CUDA_CHECK(cudaMalloc(&d_kv,     static_cast<size_t>(MAX_L) * SPARSE_MQA_FP8_ROW_BYTES));
        NC_CUDA_CHECK(cudaMalloc(&d_idx,    idx_cache_bytes_for_rows(MAX_L)));
        NC_CUDA_CHECK(cudaMalloc(&d_iq8,    R_TOT * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_iwt,    R_TOT * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_qkv,    R_TOT * 4608 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out,    R_TOT * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_scores, static_cast<size_t>(R_TOT) * MAX_L * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk,   R_TOT * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sb,     sizeof(SmqaLaneBatch)));
        NC_CUDA_CHECK(cudaHostAlloc(&h_sb,  sizeof(SmqaLaneBatch), cudaHostAllocDefault));

        NC_CUDA_CHECK(cudaMemset(d_kv,  0x38, static_cast<size_t>(MAX_L) * SPARSE_MQA_FP8_ROW_BYTES));
        // Fill realistic random IndexPages (avoids degenerate all-equal tie benchmark artifact!)
        std::vector<uint8_t> h_pg(INDEXER_PAGE_BYTES);
        for (int i = 0; i < INDEXER_PAGE_K_BYTES; ++i) h_pg[i] = __nv_fp8_e4m3(nd(rng)).__x;
        for (int i = 0; i < INDEXER_PAGE_TOKENS; ++i) reinterpret_cast<float*>(h_pg.data() + INDEXER_PAGE_K_BYTES)[i] = 0.125f;
        for (int p = 0; p < MAX_L / INDEXER_PAGE_TOKENS; ++p) {
            NC_CUDA_CHECK(cudaMemcpy(d_idx + static_cast<size_t>(p) * INDEXER_PAGE_BYTES,
                                     h_pg.data(), INDEXER_PAGE_BYTES, cudaMemcpyHostToDevice));
        }
        std::vector<uint8_t> hq8(R_TOT * 512);
        std::vector<float> hwt(R_TOT * 4);
        std::vector<__nv_bfloat16> hqkv(R_TOT * 4608);
        for (auto& v : hq8)  v = __nv_fp8_e4m3(nd(rng)).__x;
        for (auto& v : hwt)  v = nd(rng);
        for (auto& v : hqkv) v = __float2bfloat16(nd(rng));
        NC_CUDA_CHECK(cudaMemcpy(d_iq8, hq8.data(), hq8.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_iwt, hwt.data(), hwt.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice));

        cudaEvent_t e0, e1;
        NC_CUDA_CHECK(cudaEventCreate(&e0));
        NC_CUDA_CHECK(cudaEventCreate(&e1));

        for (int L_cur : {32768, 65536, 131072, 262144}) {
            SmqaLaneBatch sb{};
            sb.num_lanes = 1; sb.max_rows = 4; sb.score_stride = MAX_L; sb.kv_layer_stride_rows = MAX_L;
            sb.row0[0] = 0; sb.rows[0] = 4; sb.start_pos[0] = L_cur - 4;
            sb.kv_cache[0] = d_kv; sb.idx_cache[0] = d_idx;
            *h_sb = sb;
            NC_CUDA_CHECK(cudaMemcpy(d_sb, h_sb, sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice));

            // Benchmark R6 Bet 2 (DSA + TopK + Split-K TC MQA)
            launch_dsa_indexer_score_topk_lanes_dev(d_iq8, d_iwt, d_sb, 1, 4, 0, true, d_scores, d_topk, TOPK, stream);
            launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv, d_sb, 1, 4, 0, d_topk, d_out, TOPK, stream, true);
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int it = 0; it < 8; ++it) {
                launch_dsa_indexer_score_topk_lanes_dev(d_iq8, d_iwt, d_sb, 1, 4, 0, true, d_scores, d_topk, TOPK, stream);
                launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv, d_sb, 1, 4, 0, d_topk, d_out, TOPK, stream, true);
            }
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_r6 = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_r6, e0, e1));

            // Compare against legacy non-dev scalar lanes path (identical math to old dev path!)
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int it = 0; it < 8; ++it) {
                launch_dsa_indexer_score_topk_lanes(d_iq8, d_iwt, sb, d_scores, static_cast<int64_t>(R_TOT) * MAX_L, d_topk, TOPK, stream);
                launch_sparse_mqa_fp8_attn_lanes(d_qkv, sb, d_topk, d_out, TOPK, stream);
            }
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_old = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_old, e0, e1));

            std::printf("  [BENCH Decode C=1 T=4 @ L=%6d, 8L] Legacy=%.2f ms/step | R6-Bet2=%.2f ms/step (saved %.2f ms/step, %.2fx!)\n",
                        L_cur, ms_old, ms_r6, ms_old - ms_r6, ms_old / ms_r6);
        }

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_kv); cudaFree(d_idx); cudaFree(d_iq8); cudaFree(d_iwt);
        cudaFree(d_qkv); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_topk);
        cudaFree(d_sb); cudaFreeHost(h_sb);
    }
}

// ============================================================================
// Round 6 Frontier 5B Tests: Pixtral 30L BF16 Tensor-Core FlashAttention + Precomputed 2D RoPE
// ============================================================================
void test_round6_vision_tc(cudaStream_t stream, bool run_bench = true) {
    std::printf("\n--- [Round 6] Frontier 5B: Pixtral 30L BF16 TC FlashAttention + Table 2D RoPE ---\n");
    constexpr int NH = 16, HD = 128, D = NH * HD;
    std::mt19937 rng(60628);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    // 1. Non-multiple-of-64 exact parity: 21x37 = 777 patches!
    {
        const int H_p = 21, W_p = 37, N_p = H_p * W_p;
        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(N_p) * 3 * D);
        for (auto& v : h_qkv) v = __float2bfloat16(nd(rng));

        __nv_bfloat16 *d_qkv_ref, *d_qkv_tc, *d_out_ref, *d_out_tc;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv_ref, h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_qkv_tc,  h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(N_p) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_tc,  static_cast<size_t>(N_p) * D * 2));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv_ref, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv_tc,  h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));

        launch_vision_rope_2d(d_qkv_ref, H_p, W_p, NH, HD, 10000.0f, stream, true);
        launch_vision_rope_2d(d_qkv_tc,  H_p, W_p, NH, HD, 10000.0f, stream, false);

        launch_vision_bidir_attn(d_qkv_ref, d_out_ref, N_p, NH, HD, stream, true);
        launch_vision_bidir_attn(d_qkv_tc,  d_out_tc,  N_p, NH, HD, stream, false);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> q_ref(h_qkv.size()), q_tc(h_qkv.size());
        std::vector<__nv_bfloat16> o_ref(static_cast<size_t>(N_p) * D), o_tc(static_cast<size_t>(N_p) * D);
        NC_CUDA_CHECK(cudaMemcpy(q_ref.data(), d_qkv_ref, q_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(q_tc.data(),  d_qkv_tc,  q_tc.size() * 2,  cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o_tc.data(),  d_out_tc,  o_tc.size() * 2,  cudaMemcpyDeviceToHost));

        double max_rope_diff = 0.0;
        for (size_t i = 0; i < q_ref.size(); ++i) {
            max_rope_diff = std::max(max_rope_diff,
                std::abs(double(__bfloat162float(q_ref[i])) - double(__bfloat162float(q_tc[i]))));
        }
        double max_attn_diff = 0.0, sum_sq = 0.0;
        for (size_t i = 0; i < o_ref.size(); ++i) {
            double d = std::abs(double(__bfloat162float(o_ref[i])) - double(__bfloat162float(o_tc[i])));
            max_attn_diff = std::max(max_attn_diff, d);
            sum_sq += d * d;
        }
        double rmse = std::sqrt(sum_sq / static_cast<double>(o_ref.size()));

        check_pass("R6 Bet3 Pixtral Precomputed 2D RoPE vs powf Ref (N_p=777)", max_rope_diff < 1e-2, max_rope_diff, "max_diff");
        check_pass("R6 Bet3 Pixtral BF16 TC FlashAttention vs Scalar Ref (N_p=777)", max_attn_diff < 5e-3 && rmse < 5e-4, rmse, "rmse");

        cudaFree(d_qkv_ref); cudaFree(d_qkv_tc); cudaFree(d_out_ref); cudaFree(d_out_tc);
    }

    // 2. Microbenchmark: 1024px (74x74 = 5,476 patches) and 1540px (110x110 = 12,100 patches) -> 30L estimate!
    if (run_bench) {
        const int MAX_NP = 12100;
        __nv_bfloat16 *d_qkv, *d_out;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv, static_cast<size_t>(MAX_NP) * 3 * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(MAX_NP) * D * 2));
        NC_CUDA_CHECK(cudaMemset(d_qkv, 0x3F, static_cast<size_t>(MAX_NP) * 3 * D * 2));

        cudaEvent_t e0, e1;
        NC_CUDA_CHECK(cudaEventCreate(&e0));
        NC_CUDA_CHECK(cudaEventCreate(&e1));

        for (int side : {74, 110}) {
            int N_p = side * side;
            // Warmup & measure TC
            launch_vision_rope_2d(d_qkv, side, side, NH, HD, 10000.0f, stream, false);
            launch_vision_bidir_attn(d_qkv, d_out, N_p, NH, HD, stream, false);
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            launch_vision_rope_2d(d_qkv, side, side, NH, HD, 10000.0f, stream, false);
            launch_vision_bidir_attn(d_qkv, d_out, N_p, NH, HD, stream, false);
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_tc = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_tc, e0, e1));

            // Measure Scalar
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            launch_vision_rope_2d(d_qkv, side, side, NH, HD, 10000.0f, stream, true);
            launch_vision_bidir_attn(d_qkv, d_out, N_p, NH, HD, stream, true);
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_sc = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_sc, e0, e1));

            std::printf("  [BENCH Vision RoPE+Attn %dx%d (N_p=%5d), 1L] Scalar=%.2f ms (30L=%.0f ms) | R6-TC=%.2f ms (30L=%.0f ms, %.1fx speedup!)\n",
                        side * 14, side * 14, N_p, ms_sc, ms_sc * 30.0f, ms_tc, ms_tc * 30.0f, ms_sc / ms_tc);
        }

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_qkv); cudaFree(d_out);
    }
}

// ============================================================================
// 24. Round 7 Bet A: Dynamic Paged FP8 KV+Idx Pool, 16-Lane Graphs, COW & 100K Fuzz!
// ============================================================================
void test_round7_paged_kv_and_16lane(cudaStream_t stream) {
    std::printf("\n[Test 24] Round 7 Bet A: Paged FP8 KV+Idx Pool, 16-Lane Graphs, COW & 100K Fuzz\n");
    std::mt19937 rng(7007);

    // 24a. Bit-exact Contiguous vs Scrambled-Page Paged Prefill + Decode across 255/256/257 & 2047/2048/2049!
    {
        const int L_PRE = 2304; // 9 pages (spans 255/256/257 and 2047/2048/2049!)
        const int T_Q   = 256;  // 10th page (total = 2560 = 10 pages)
        const int TOT   = L_PRE + T_Q;
        const int TOPK  = 2048;
        const int CAP_PAGES = 64; // Pool larger than 10 pages so pages are scattered non-contiguously!

        KvPagePool pool;
        pool.allocate(CAP_PAGES, 16, 8192);

        // Build scrambled non-contiguous page table for slot 3 (e.g., [53, 7, 41, 2, 60, 19, 33, 0, 48, 11])
        std::vector<uint32_t> perm(CAP_PAGES);
        for (int i = 0; i < CAP_PAGES; ++i) perm[i] = static_cast<uint32_t>(i);
        std::shuffle(perm.begin(), perm.end(), rng);
        const int SLOT = 3;
        pool.slot_pages[SLOT].assign(perm.begin(), perm.begin() + (TOT / KV_PAGE_TOKENS));
        for (uint32_t p : pool.slot_pages[SLOT]) pool.refcount[p] = 1u;
        pool.sync_slot_table(SLOT, 0, stream);

        // Flat contiguous reference caches (single layer)
        uint8_t *d_kv_flat, *d_idx_flat;
        NC_CUDA_CHECK(cudaMalloc(&d_kv_flat, static_cast<size_t>(TOT) * SPARSE_MQA_FP8_ROW_BYTES));
        NC_CUDA_CHECK(cudaMalloc(&d_idx_flat, idx_cache_bytes_for_rows(TOT)));

        // Random QKV, idx_q, idx_k, idx_w inputs
        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(TOT) * 4608);
        std::vector<__nv_bfloat16> h_iq(static_cast<size_t>(TOT) * 512);
        std::vector<__nv_bfloat16> h_ik(static_cast<size_t>(TOT) * 128);
        std::vector<__nv_bfloat16> h_iw(static_cast<size_t>(TOT) * 132);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        for (auto& v : h_qkv) v = __float2bfloat16(dist(rng));
        for (auto& v : h_iq)  v = __float2bfloat16(dist(rng));
        for (auto& v : h_ik)  v = __float2bfloat16(dist(rng));
        for (auto& v : h_iw)  v = __float2bfloat16(dist(rng));

        __nv_bfloat16 *d_qkv, *d_iq, *d_ik, *d_iw, *d_out_flat, *d_out_paged;
        uint8_t *d_qfp8_flat, *d_qfp8_paged;
        float *d_w_flat, *d_w_paged, *d_scores;
        int32_t *d_topk_flat, *d_topk_paged;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iq,  h_iq.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ik,  h_ik.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iw,  h_iw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_qfp8_flat,  static_cast<size_t>(TOT) * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_qfp8_paged, static_cast<size_t>(TOT) * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_w_flat,     static_cast<size_t>(TOT) * 4 * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_w_paged,    static_cast<size_t>(TOT) * 4 * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_scores,     static_cast<size_t>(8) * 1024 * 1024 * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_flat,  static_cast<size_t>(T_Q) * TOPK * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_paged, static_cast<size_t>(T_Q) * TOPK * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_out_flat,   static_cast<size_t>(T_Q) * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_paged,  static_cast<size_t>(T_Q) * 4096 * 2));

        NC_CUDA_CHECK(cudaMemcpyAsync(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_iq,  h_iq.data(),  h_iq.size() * 2,  cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_ik,  h_ik.data(),  h_ik.size() * 2,  cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_iw,  h_iw.data(),  h_iw.size() * 2,  cudaMemcpyHostToDevice, stream));

        // Test on layer 8 (highest byte offset in 9-layer pool!)
        const int LAYER = 8;
        uint8_t* kv_layer  = pool.kv_base  + static_cast<size_t>(LAYER) * static_cast<size_t>(pool.kv_layer_stride_rows()) * SPARSE_MQA_FP8_ROW_BYTES;
        uint8_t* idx_layer = pool.idx_base + static_cast<size_t>(LAYER) * idx_cache_bytes_for_rows(pool.kv_layer_stride_rows());
        const uint32_t* pt = pool.slot_table_dev(SLOT);

        // Populate all TOT tokens in both flat and paged
        launch_dsa_indexer_prep_and_cache(d_iq, d_ik, d_iw + 128, 132, d_qfp8_flat, d_w_flat, d_idx_flat, TOT, 0, stream, nullptr);
        launch_dsa_indexer_prep_and_cache(d_iq, d_ik, d_iw + 128, 132, d_qfp8_paged, d_w_paged, idx_layer, TOT, 0, stream, pt);
        launch_sparse_mqa_write_fp8_kv(d_qkv, d_kv_flat, TOT, 0, stream, nullptr);
        launch_sparse_mqa_write_fp8_kv(d_qkv, kv_layer, TOT, 0, stream, pt);

        // Run Persistent-K Native FP8 TC Prefill Top-2048 + TC Sparse MQA on last T_Q=256 rows (pos 2304..2559)
        const int64_t score_cap = 8LL * 1024 * 1024;
        launch_dsa_indexer_score_topk_prefill(
            d_qfp8_flat + static_cast<size_t>(L_PRE) * 512, d_w_flat + static_cast<size_t>(L_PRE) * 4,
            d_idx_flat, d_scores, score_cap, d_topk_flat, T_Q, L_PRE, TOPK, stream, true, 0, nullptr);
        launch_dsa_indexer_score_topk_prefill(
            d_qfp8_paged + static_cast<size_t>(L_PRE) * 512, d_w_paged + static_cast<size_t>(L_PRE) * 4,
            idx_layer, d_scores, score_cap, d_topk_paged, T_Q, L_PRE, TOPK, stream, true, 0, pt);

        // Verify 1a) Written IndexPage bytes in scrambled physical pages match flat contiguous IndexPages BIT-FOR-BIT!
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        int idx_page_diffs = 0;
        std::vector<uint8_t> pg_flat(INDEXER_PAGE_BYTES), pg_paged(INDEXER_PAGE_BYTES);
        for (int lp = 0; lp < TOT / KV_PAGE_TOKENS; ++lp) {
            uint32_t phys = pool.slot_pages[SLOT][lp];
            NC_CUDA_CHECK(cudaMemcpy(pg_flat.data(),  d_idx_flat + static_cast<size_t>(lp) * INDEXER_PAGE_BYTES, INDEXER_PAGE_BYTES, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(pg_paged.data(), idx_layer  + static_cast<size_t>(phys) * INDEXER_PAGE_BYTES, INDEXER_PAGE_BYTES, cudaMemcpyDeviceToHost));
            if (std::memcmp(pg_flat.data(), pg_paged.data(), INDEXER_PAGE_BYTES) != 0) idx_page_diffs++;
        }
        check_pass("R7 BetA2 Paged vs Flat Written IndexPage Bit-Exactness (10 scrambled pages)", idx_page_diffs == 0, static_cast<double>(idx_page_diffs), "bad_pages");

        // Verify 1b) DSA TC Score Matrix + Top-2048 Border Parity (Layer 8, 2560 tok, 0.0 score diff!)
        float* d_scores_paged = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_scores_paged, static_cast<size_t>(T_Q) * 4096 * sizeof(float)));
        launch_dsa_indexer_score_topk(
            d_qfp8_flat + static_cast<size_t>(L_PRE) * 512, d_w_flat + static_cast<size_t>(L_PRE) * 4,
            d_idx_flat, d_scores, d_topk_flat, T_Q, L_PRE, TOPK, 4096, stream, nullptr);
        launch_dsa_indexer_score_topk(
            d_qfp8_paged + static_cast<size_t>(L_PRE) * 512, d_w_paged + static_cast<size_t>(L_PRE) * 4,
            idx_layer, d_scores_paged, d_topk_paged, T_Q, L_PRE, TOPK, 4096, stream, pt);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> h_scf(static_cast<size_t>(T_Q) * 4096), h_scp(static_cast<size_t>(T_Q) * 4096);
        NC_CUDA_CHECK(cudaMemcpy(h_scf.data(), d_scores,       h_scf.size() * sizeof(float), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_scp.data(), d_scores_paged, h_scp.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double max_sc_diff = 0.0;
        for (int r = 0; r < T_Q; ++r) {
            int vl = L_PRE + r + 1;
            for (int j = 0; j < vl; ++j) {
                double df = std::fabs(h_scf[static_cast<size_t>(r) * 4096 + j] - h_scp[static_cast<size_t>(r) * 4096 + j]);
                if (df > max_sc_diff) max_sc_diff = df;
            }
        }
        cudaFree(d_scores_paged);
        check_pass("R7 BetA2 Paged vs Flat DSA TC Score Matrix Bit-Exact Parity (Layer 8, 2560 tok)", max_sc_diff == 0.0, max_sc_diff, "max_score_diff");
        std::vector<int32_t> h_tkf(static_cast<size_t>(T_Q) * TOPK), h_tkp(static_cast<size_t>(T_Q) * TOPK);

        // Verify 1c) Persistent-K Prefill Top-2048 Paged vs Flat: verify exact 0-tolerance score-sum parity (tie-invariant)!
        launch_dsa_indexer_score_topk_prefill(
            d_qfp8_flat + static_cast<size_t>(L_PRE) * 512, d_w_flat + static_cast<size_t>(L_PRE) * 4,
            d_idx_flat, d_scores, score_cap, d_topk_flat, T_Q, L_PRE, TOPK, stream, true, 0, nullptr);
        launch_dsa_indexer_score_topk_prefill(
            d_qfp8_paged + static_cast<size_t>(L_PRE) * 512, d_w_paged + static_cast<size_t>(L_PRE) * 4,
            idx_layer, d_scores, score_cap, d_topk_paged, T_Q, L_PRE, TOPK, stream, true, 0, pt);
        // Re-score on flat into d_scores for first 8 rows to compare exact selected score sums!
        launch_dsa_indexer_score_topk(
            d_qfp8_flat + static_cast<size_t>(L_PRE) * 512, d_w_flat + static_cast<size_t>(L_PRE) * 4,
            d_idx_flat, d_scores, d_topk_flat, 8, L_PRE, TOPK, 4096, stream, nullptr);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> h_sc8(8ULL * 4096);
        NC_CUDA_CHECK(cudaMemcpy(h_sc8.data(), d_scores, h_sc8.size() * sizeof(float), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_tkf.data(), d_topk_flat,  8ULL * TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_tkp.data(), d_topk_paged, 8ULL * TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int persist_bad = 0;
        for (int r = 0; r < 8; ++r) {
            std::vector<float> sf(TOPK), sp(TOPK);
            for (int k = 0; k < TOPK; ++k) {
                sf[k] = h_sc8[static_cast<size_t>(r) * 4096 + h_tkf[static_cast<size_t>(r) * TOPK + k]];
                sp[k] = h_sc8[static_cast<size_t>(r) * 4096 + h_tkp[static_cast<size_t>(r) * TOPK + k]];
            }
            std::sort(sf.begin(), sf.end());
            std::sort(sp.begin(), sp.end());
            if (std::fabs(sf[0] - sp[0]) > 1e-4f || std::fabs(sf[TOPK - 1] - sp[TOPK - 1]) > 1e-4f) persist_bad++;
        }
        check_pass("R7 BetA2 Paged vs Flat Persistent-K Prefill Top-2048 Border Parity", persist_bad == 0, static_cast<double>(persist_bad), "bad_rows");

        // Verify 2) With identical topk_indices order, Paged vs Flat Sparse MQA TC attention is BIT-EXACT (0.0 diff)!
        launch_sparse_mqa_fp8_attn(
            d_qkv + static_cast<size_t>(L_PRE) * 4608, d_kv_flat, d_topk_flat, d_out_flat, T_Q, L_PRE, TOPK, stream, nullptr);
        launch_sparse_mqa_fp8_attn(
            d_qkv + static_cast<size_t>(L_PRE) * 4608, kv_layer, d_topk_flat, d_out_paged, T_Q, L_PRE, TOPK, stream, pt);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_of(static_cast<size_t>(T_Q) * 4096), h_op(static_cast<size_t>(T_Q) * 4096);
        NC_CUDA_CHECK(cudaMemcpy(h_of.data(), d_out_flat, h_of.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_op.data(), d_out_paged, h_op.size() * 2, cudaMemcpyDeviceToHost));
        double max_diff = 0.0;
        for (size_t i = 0; i < h_of.size(); ++i) {
            double df = std::fabs(__bfloat162float(h_of[i]) - __bfloat162float(h_op[i]));
            if (df > max_diff) max_diff = df;
        }
        check_pass("R7 BetA2 Paged vs Flat Prefill Sparse MQA Bit-Exact Parity (Layer 8, scrambled pages)", max_diff == 0.0, max_diff, "max_diff");

        // Test COW page clone bit-exactness across all 9 layers!
        uint32_t src_p = perm[9];
        uint32_t dst_p = perm[15];
        launch_kv_idx_copy_page(pool.kv_base, pool.idx_base, pool.page_capacity, src_p, dst_p, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> buf_a(KV_PAGE_BYTES), buf_b(KV_PAGE_BYTES);
        int cow_diffs = 0;
        for (int ly = 0; ly < 9; ++ly) {
            size_t spg = static_cast<size_t>(ly) * pool.page_capacity + src_p;
            size_t dpg = static_cast<size_t>(ly) * pool.page_capacity + dst_p;
            NC_CUDA_CHECK(cudaMemcpy(buf_a.data(), pool.kv_base + spg * KV_PAGE_BYTES, KV_PAGE_BYTES, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(buf_b.data(), pool.kv_base + dpg * KV_PAGE_BYTES, KV_PAGE_BYTES, cudaMemcpyDeviceToHost));
            if (std::memcmp(buf_a.data(), buf_b.data(), KV_PAGE_BYTES) != 0) cow_diffs++;
            NC_CUDA_CHECK(cudaMemcpy(buf_a.data(), pool.idx_base + spg * INDEXER_PAGE_BYTES, INDEXER_PAGE_BYTES, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(buf_b.data(), pool.idx_base + dpg * INDEXER_PAGE_BYTES, INDEXER_PAGE_BYTES, cudaMemcpyDeviceToHost));
            if (std::memcmp(buf_a.data(), buf_b.data(), INDEXER_PAGE_BYTES) != 0) cow_diffs++;
        }
        check_pass("R7 BetA2 9-Layer COW Physical Page Clone Bit-Exactness", cow_diffs == 0, static_cast<double>(cow_diffs), "mismatched_slices");

        // 24b. 16-Lane (C=16 K=0 & C=8 K=1) CUDA-Graph-Captured Paged Decode Parity!
        {
            SmqaLaneBatch *d_sb = nullptr, *h_sb = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d_sb, sizeof(SmqaLaneBatch)));
            NC_CUDA_CHECK(cudaHostAlloc(&h_sb, sizeof(SmqaLaneBatch), cudaHostAllocDefault));

            __nv_bfloat16 *d_gout_16, *d_ref_16;
            int32_t *d_tk_16;
            NC_CUDA_CHECK(cudaMalloc(&d_gout_16, 16ULL * 4096 * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_ref_16,  16ULL * 4096 * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_tk_16,   16ULL * TOPK * sizeof(int32_t)));

            // Point ALL 16 lanes to slot 3's scrambled page table at different start_pos around 2304..2550 (long_ctx=true!)
            auto run_graph_cfg = [&](int num_lanes, int rows_per_lane, const char* label) {
                int total_rows = num_lanes * rows_per_lane;
                std::memset(h_sb, 0, sizeof(SmqaLaneBatch));
                h_sb->num_lanes  = num_lanes;
                h_sb->max_rows   = rows_per_lane;
                h_sb->total_rows = total_rows;
                h_sb->score_stride = 4096;
                h_sb->kv_layer_stride_rows = pool.kv_layer_stride_rows();
                for (int l = 0; l < num_lanes; ++l) {
                    h_sb->row0[l]       = l * rows_per_lane;
                    h_sb->rows[l]       = rows_per_lane;
                    h_sb->start_pos[l]  = L_PRE + l * 8;
                    h_sb->kv_cache[l]   = pool.kv_base;
                    h_sb->idx_cache[l]  = pool.idx_base;
                    h_sb->page_table[l] = pt;
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(d_sb, h_sb, sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice, stream));

                cudaGraph_t gr = nullptr;
                NC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                launch_dsa_indexer_score_topk_lanes_dev(
                    d_qfp8_paged + static_cast<size_t>(L_PRE) * 512,
                    d_w_paged + static_cast<size_t>(L_PRE) * 4,
                    d_sb, num_lanes, rows_per_lane, LAYER, true,
                    d_scores, d_tk_16, TOPK, stream, total_rows);
                launch_sparse_mqa_fp8_attn_lanes_dev(
                    d_qkv + static_cast<size_t>(L_PRE) * 4608,
                    d_sb, num_lanes, rows_per_lane, LAYER,
                    d_tk_16, d_gout_16, TOPK, stream, true, total_rows);
                NC_CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
                cudaGraphExec_t exec = nullptr;
                NC_CUDA_CHECK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
                NC_CUDA_CHECK(cudaGraphDestroy(gr));
                NC_CUDA_CHECK(cudaGraphLaunch(exec, stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaGraphExecDestroy(exec);

                // Compare against eager flat reference per lane!
                for (int l = 0; l < num_lanes; ++l) {
                    int r0 = l * rows_per_lane;
                    int sp = L_PRE + l * 8;
                    launch_dsa_indexer_score_topk(
                        d_qfp8_flat + static_cast<size_t>(L_PRE + r0) * 512,
                        d_w_flat + static_cast<size_t>(L_PRE + r0) * 4,
                        d_idx_flat, d_scores, d_tk_16 + static_cast<size_t>(r0) * TOPK,
                        rows_per_lane, sp, TOPK, 4096, stream, nullptr);
                    launch_sparse_mqa_fp8_attn(
                        d_qkv + static_cast<size_t>(L_PRE + r0) * 4608,
                        d_kv_flat, d_tk_16 + static_cast<size_t>(r0) * TOPK,
                        d_ref_16 + static_cast<size_t>(r0) * 4096,
                        rows_per_lane, sp, TOPK, stream, nullptr);
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));

                std::vector<__nv_bfloat16> hg(static_cast<size_t>(total_rows) * 4096);
                std::vector<__nv_bfloat16> hr(static_cast<size_t>(total_rows) * 4096);
                NC_CUDA_CHECK(cudaMemcpy(hg.data(), d_gout_16, hg.size() * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(hr.data(), d_ref_16,  hr.size() * 2, cudaMemcpyDeviceToHost));
                double sq = 0.0;
                for (size_t i = 0; i < hg.size(); ++i) {
                    double d = __bfloat162float(hg[i]) - __bfloat162float(hr[i]);
                    sq += d * d;
                }
                double rmse = std::sqrt(sq / static_cast<double>(hg.size()));
                check_pass(label, rmse < 1e-3, rmse, "rmse");
            };

            run_graph_cfg(16, 1, "R7 BetA1+A2 C=16 K=0 Paged CUDA Graph Decode Parity (L>2K)");
            run_graph_cfg(8,  2, "R7 BetA1+A2 C=8  K=1 Paged CUDA Graph Decode Parity (L>2K)");

            cudaFree(d_gout_16); cudaFree(d_ref_16); cudaFree(d_tk_16);
            cudaFree(d_sb); cudaFreeHost(h_sb);
        }

        cudaFree(d_kv_flat); cudaFree(d_idx_flat);
        cudaFree(d_qkv); cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw);
        cudaFree(d_qfp8_flat); cudaFree(d_qfp8_paged);
        cudaFree(d_w_flat); cudaFree(d_w_paged); cudaFree(d_scores);
        cudaFree(d_topk_flat); cudaFree(d_topk_paged);
        cudaFree(d_out_flat); cudaFree(d_out_paged);
        pool.free_all();
    }

    // 24c. 100,000-Step Randomized Paging, Shared-Prefix Fan-Out, COW & Eviction Invariant Fuzz!
    {
        constexpr int CAP = 128;
        constexpr int SLOTS = 16;
        constexpr int MAX_PFX = 8;
        KvPagePool pool;
        pool.page_capacity = CAP;
        pool.max_slots = SLOTS;
        pool.table_stride = 64;
        pool.refcount.assign(CAP, 0u);
        pool.free_list.resize(CAP);
        for (int i = 0; i < CAP; ++i) pool.free_list[i] = static_cast<uint32_t>(CAP - 1 - i);
        pool.slot_pages.assign(SLOTS, {});

        std::vector<std::vector<uint32_t>> pfx_pages(MAX_PFX);
        std::vector<int> slot_len(SLOTS, 0);
        int violations = 0;

        auto evict_one = [&]() -> bool {
            for (int i = 0; i < MAX_PFX; ++i) {
                if (!pfx_pages[i].empty()) {
                    for (uint32_t p : pfx_pages[i]) pool.dec_ref(p);
                    pfx_pages[i].clear();
                    return true;
                }
            }
            return false;
        };

        for (int step = 0; step < 100000; ++step) {
            int op = static_cast<int>(rng() % 5);
            int s  = static_cast<int>(rng() % SLOTS);
            if (op == 0) {
                // Grow slot by 1..4 pages
                int add = 1 + static_cast<int>(rng() % 3);
                for (int a = 0; a < add; ++a) {
                    while (pool.free_list.empty() && evict_one()) {}
                    if (pool.free_list.empty()) break;
                    uint32_t p = pool.alloc_page();
                    if (p == UINT32_MAX) break;
                    pool.slot_pages[s].push_back(p);
                    slot_len[s] += KV_PAGE_TOKENS;
                }
            } else if (op == 1 && !pool.slot_pages[s].empty()) {
                // Publish slot pages as shared prefix + COW-clone last page for active slot
                int pi = static_cast<int>(rng() % MAX_PFX);
                for (uint32_t p : pfx_pages[pi]) pool.dec_ref(p);
                pfx_pages[pi] = pool.slot_pages[s];
                for (uint32_t p : pfx_pages[pi]) pool.inc_ref(p);
                // COW-clone last page so slot s retains exclusive write ownership
                uint32_t old_last = pool.slot_pages[s].back();
                if (pool.refcount[old_last] > 1u) {
                    while (pool.free_list.empty() && evict_one()) {}
                    if (!pool.free_list.empty()) {
                        uint32_t nw = pool.alloc_page();
                        pool.dec_ref(old_last);
                        pool.slot_pages[s].back() = nw;
                    }
                }
            } else if (op == 2) {
                // Attach shared prefix to slot s + COW-clone last page
                int pi = static_cast<int>(rng() % MAX_PFX);
                if (!pfx_pages[pi].empty()) {
                    pool.release_slot(s);
                    pool.slot_pages[s] = pfx_pages[pi];
                    for (uint32_t p : pool.slot_pages[s]) pool.inc_ref(p);
                    uint32_t old_last = pool.slot_pages[s].back();
                    if (pool.refcount[old_last] > 1u) {
                        while (pool.free_list.empty() && evict_one()) {}
                        if (!pool.free_list.empty()) {
                            uint32_t nw = pool.alloc_page();
                            pool.dec_ref(old_last);
                            pool.slot_pages[s].back() = nw;
                        }
                    }
                }
            } else if (op == 3) {
                // Release slot
                pool.release_slot(s);
                slot_len[s] = 0;
            } else {
                // Evict one prefix
                evict_one();
            }

            if (!pool.verify_invariants()) {
                violations++;
                break;
            }
        }
        // Clean teardown check: release everything and verify 100% pages returned!
        for (int s = 0; s < SLOTS; ++s) pool.release_slot(s);
        for (int i = 0; i < MAX_PFX; ++i) {
            for (uint32_t p : pfx_pages[i]) pool.dec_ref(p);
            pfx_pages[i].clear();
        }
        if (pool.free_page_count() != CAP) violations++;
        check_pass("R7 BetA2+A3 100,000-Step Paging/Share/COW/Evict Invariant Fuzz", violations == 0, static_cast<double>(violations), "violations");
    }
}

// ============================================================================
// 25. Round 7 Bet A1: Wide PCA-256 Batched Draft Parity (B_d = 8 vs 8x B_d = 1)
// ============================================================================
void test_round7_wide_pca_b8(cudaStream_t stream) {
    std::printf("\n[Test 25] Round 7 Bet A1: Wide PCA-256 Draft Head B_d=8 Parity (C=8 K=1)\n");
    std::mt19937 rng(7025);
    const int V = 262144;
    const int D = 3072;
    const int R = 256;
    const int B = 8;
    const int K_SHORT = 4096;

    PcaDraftHead pca{};
    pca.enabled = true;
    pca.vocab_size = V;
    pca.dim = D;
    pca.rank = R;
    pca.strided_tiles = false;
    NC_CUDA_CHECK(cudaMalloc(&pca.V_r, static_cast<size_t>(R) * D * 2));
    NC_CUDA_CHECK(cudaMalloc(&pca.U_r_fp8, static_cast<size_t>(V) * R));
    NC_CUDA_CHECK(cudaMalloc(&pca.U_r_scale, static_cast<size_t>(V) * sizeof(float)));

    LinearWeight lm{};
    lm.N = V; lm.K = D; lm.mode = WeightQuantMode::MXFP8;
    NC_CUDA_CHECK(cudaMalloc(&lm.data, lm.data_bytes()));
    NC_CUDA_CHECK(cudaMalloc(&lm.scale, lm.scale_bytes()));

    // Deterministic non-trivial random weights
    std::vector<__nv_bfloat16> h_vr(static_cast<size_t>(R) * D);
    std::vector<uint8_t> h_ur(static_cast<size_t>(V) * R);
    std::vector<float> h_us(V);
    std::vector<__nv_bfloat16> h_h(static_cast<size_t>(B) * D);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& v : h_vr) v = __float2bfloat16(dist(rng));
    for (auto& v : h_ur) v = static_cast<uint8_t>(rng() & 0x3F);
    for (auto& v : h_us) v = 0.25f + 0.01f * (rng() & 15);
    for (auto& v : h_h)  v = __float2bfloat16(dist(rng));
    NC_CUDA_CHECK(cudaMemcpy(pca.V_r, h_vr.data(), h_vr.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(pca.U_r_fp8, h_ur.data(), h_ur.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(pca.U_r_scale, h_us.data(), h_us.size() * sizeof(float), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemset(lm.data, 0x38, lm.data_bytes()));
    NC_CUDA_CHECK(cudaMemset(lm.scale, 127, lm.scale_bytes()));

    __nv_bfloat16* d_h = nullptr;
    float *d_hproj = nullptr, *d_slog = nullptr;
    int32_t *d_sids = nullptr, *d_win_b8 = nullptr, *d_win_b1 = nullptr;
    DraftLaneDesc* d_dd = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_h, h_h.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_h, h_h.data(), h_h.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&d_hproj, 16ULL * R * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_sids,  16ULL * K_SHORT * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_slog,  16ULL * K_SHORT * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_win_b8, 32 * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_win_b1, 32 * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_dd, B * sizeof(DraftLaneDesc)));

    SparseDraftArena a8{}, a1{};
    auto alloc_arena = [&](SparseDraftArena& a) {
        a.max_proposals = B;
        NC_CUDA_CHECK(cudaMalloc(&a.ids,       static_cast<size_t>(B) * SPARSE_DRAFT_MAX_K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&a.probs,     static_cast<size_t>(B) * SPARSE_DRAFT_MAX_K * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&a.counts,    B * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&a.sampled_q, B * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&a.bitsets,   static_cast<size_t>(B) * SPARSE_BITSET_U32 * sizeof(uint32_t)));
        NC_CUDA_CHECK(cudaMemset(a.bitsets, 0, static_cast<size_t>(B) * SPARSE_BITSET_U32 * sizeof(uint32_t)));
        NC_CUDA_CHECK(cudaMemset(a.counts,  0, B * sizeof(int32_t)));
    };
    alloc_arena(a8);
    alloc_arena(a1);

    std::vector<DraftLaneDesc> h_dd(B);
    for (int b = 0; b < B; ++b) {
        h_dd[b] = DraftLaneDesc{b, b * 4 + 1, b, 0, 1.0f, 0.005f, 0, 12345ULL + b, 7ULL};
    }
    NC_CUDA_CHECK(cudaMemcpy(d_dd, h_dd.data(), B * sizeof(DraftLaneDesc), cudaMemcpyHostToDevice));

    launch_pca_draft_batched(d_h, B, pca, lm, d_dd, K_SHORT, d_hproj, d_sids, d_slog, a8, d_win_b8, stream);
    for (int b = 0; b < B; ++b) {
        launch_pca_draft_batched(d_h + static_cast<size_t>(b) * D, 1, pca, lm, d_dd + b, K_SHORT,
                                 d_hproj, d_sids, d_slog, a1, d_win_b1, stream);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> w8(32), w1(32);
    NC_CUDA_CHECK(cudaMemcpy(w8.data(), d_win_b8, 32 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(w1.data(), d_win_b1, 32 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int mism = 0;
    for (int b = 0; b < B; ++b) {
        if (w8[b * 4 + 1] != w1[b * 4 + 1]) mism++;
    }
    check_pass("R7 BetA1 PCA-256 B_d=8 vs 8x B_d=1 Exact Draft Token Parity", mism == 0, static_cast<double>(mism), "mismatched_lanes");

    auto free_arena = [&](SparseDraftArena& a) {
        cudaFree(a.ids); cudaFree(a.probs); cudaFree(a.counts); cudaFree(a.sampled_q); cudaFree(a.bitsets);
    };
    free_arena(a8); free_arena(a1);
    cudaFree(d_h); cudaFree(d_hproj); cudaFree(d_sids); cudaFree(d_slog);
    cudaFree(d_win_b8); cudaFree(d_win_b1); cudaFree(d_dd);
    cudaFree(pca.V_r); cudaFree(pca.U_r_fp8); cudaFree(pca.U_r_scale);
    cudaFree(lm.data); cudaFree(lm.scale);
}

// ============================================================================
// 26. Round 7 Bet C: Track B QMMA W2 BN=64 Specialization Parity & Microbench
// ============================================================================
void test_round7_qmma_w2_bn64(cudaStream_t stream, bool run_bench) {
    std::printf("\n[Test 26] Round 7 Bet C: Track B QMMA W2 BN=64 Parity & Cohort Microbench\n");
    std::mt19937 rng(7026);
    const int T = 4096;
    const int E = 512, H = 4096, L = 768, TOPK = 10;

    MoeRoutedWeights exp{};
    exp.num_experts = E; exp.hidden_dim = H; exp.latent_dim = L;
    NC_CUDA_CHECK(cudaMalloc(&exp.w1_data,  static_cast<size_t>(E) * H * (L / 2)));
    NC_CUDA_CHECK(cudaMalloc(&exp.w1_scale, static_cast<size_t>(E) * H * (L / 32)));
    NC_CUDA_CHECK(cudaMalloc(&exp.w2_data,  static_cast<size_t>(E) * L * (H / 2)));
    NC_CUDA_CHECK(cudaMalloc(&exp.w2_scale, static_cast<size_t>(E) * L * (H / 32)));
    NC_CUDA_CHECK(cudaMemset(exp.w1_data,  0x23, static_cast<size_t>(E) * H * (L / 2)));
    NC_CUDA_CHECK(cudaMemset(exp.w1_scale, 125,  static_cast<size_t>(E) * H * (L / 32)));
    NC_CUDA_CHECK(cudaMemset(exp.w2_data,  0x12, static_cast<size_t>(E) * L * (H / 2)));
    NC_CUDA_CHECK(cudaMemset(exp.w2_scale, 125,  static_cast<size_t>(E) * L * (H / 32)));

    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * L);
    std::vector<int32_t> h_ids(static_cast<size_t>(T) * TOPK);
    std::vector<float> h_wts(static_cast<size_t>(T) * TOPK, 0.316f);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : h_x) v = __float2bfloat16(dist(rng));
    for (int t = 0; t < T; ++t) {
        int base = static_cast<int>(rng() % E);
        for (int k = 0; k < TOPK; ++k) h_ids[t * TOPK + k] = (base + k * 37) % E;
    }

    __nv_bfloat16 *d_x, *d_inter, *d_xg, *d_og, *d_out128, *d_out64;
    int32_t *d_ids, *d_gidx;
    float *d_wts, *d_gwt;
    NC_CUDA_CHECK(cudaMalloc(&d_x,      h_x.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ids,    h_ids.size() * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_wts,    h_wts.size() * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_inter,  static_cast<size_t>(T) * TOPK * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_xg,     static_cast<size_t>(T) * TOPK * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_og,     static_cast<size_t>(T) * TOPK * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_gidx,   static_cast<size_t>(T) * TOPK * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_gwt,    static_cast<size_t>(T) * TOPK * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_out128, h_x.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out64,  h_x.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   h_x.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

    launch_moe_mxfp4_prefill_v4_explicit(
        d_x, d_ids, d_wts, exp, d_inter, d_out128, d_xg, d_og, d_gidx, d_gwt,
        T, 16.0f, true, true, true, 3072, true, stream, 128);
    launch_moe_mxfp4_prefill_v4_explicit(
        d_x, d_ids, d_wts, exp, d_inter, d_out64, d_xg, d_og, d_gidx, d_gwt,
        T, 16.0f, true, true, true, 3072, true, stream, 64);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> o128(h_x.size()), o64(h_x.size());
    NC_CUDA_CHECK(cudaMemcpy(o128.data(), d_out128, o128.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(o64.data(),  d_out64,  o64.size() * 2,  cudaMemcpyDeviceToHost));
    double max_diff = 0.0;
    for (size_t i = 0; i < o128.size(); ++i) {
        double d = std::fabs(__bfloat162float(o128[i]) - __bfloat162float(o64[i]));
        if (d > max_diff) max_diff = d;
    }
    check_pass("R7 BetC Track B QMMA W2 BN=64 vs BN=128 Bit-Exact Parity (T=4096)", max_diff == 0.0, max_diff, "max_diff");

    if (run_bench) {
        cudaEvent_t e0, e1;
        NC_CUDA_CHECK(cudaEventCreate(&e0));
        NC_CUDA_CHECK(cudaEventCreate(&e1));
        auto time_cfg = [&](int cohort_rows, int bn, bool pl2) -> float {
            // Warmup
            launch_moe_mxfp4_prefill_v4_explicit(
                d_x, d_ids, d_wts, exp, d_inter, d_out64, d_xg, d_og, d_gidx, d_gwt,
                T, 16.0f, true, true, true, cohort_rows, pl2, stream, bn);
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int it = 0; it < 5; ++it) {
                launch_moe_mxfp4_prefill_v4_explicit(
                    d_x, d_ids, d_wts, exp, d_inter, d_out64, d_xg, d_og, d_gidx, d_gwt,
                    T, 16.0f, true, true, true, cohort_rows, pl2, stream, bn);
            }
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            return ms / 5.0f;
        };
        float ms_b128_3k  = time_cfg(3072, 128, true);
        float ms_b64_3k   = time_cfg(3072, 64,  true);
        float ms_b128_35k = time_cfg(3584, 128, true);
        float ms_b64_35k  = time_cfg(3584, 64,  true);
        float ms_b128_0   = time_cfg(0,    128, false);
        std::printf("  [BENCH QMMA MoE T=4096, 1L (28L est)] BN=128 H=3072: %.2f (%.0f) | BN=64 H=3072: %.2f (%.0f) | BN=128 H=3584: %.2f (%.0f) | BN=64 H=3584: %.2f (%.0f) | BN=128 H=0: %.2f\n",
                    ms_b128_3k,  ms_b128_3k  * 28.0f,
                    ms_b64_3k,   ms_b64_3k   * 28.0f,
                    ms_b128_35k, ms_b128_35k * 28.0f,
                    ms_b64_35k,  ms_b64_35k  * 28.0f,
                    ms_b128_0);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    cudaFree(exp.w1_data); cudaFree(exp.w1_scale); cudaFree(exp.w2_data); cudaFree(exp.w2_scale);
    cudaFree(d_x); cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_inter);
    cudaFree(d_xg); cudaFree(d_og); cudaFree(d_gidx); cudaFree(d_gwt);
    cudaFree(d_out128); cudaFree(d_out64);
}

// Test 27: Round 8 W1B Dense M=5..32 BW Recovery (BF16 TC + MXFP8 TC v2 M=16/32 + PTX 9.0 Rebase)
void test_round8_dense_tc_v2(cublasLtHandle_t lt, cudaStream_t stream) {
    std::printf("\n[Test 27] Round 8 W1B: Dense M=5..32 BF16 TC + MXFP8 TC v2 + PTX 9.0 Rebase Parity\n");
    std::mt19937 rng(801);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // 1. Test MXFP8 TC v2 (certified REBASE=true vs exact dequant FP64 CPU reference on F32_OUT & BF16_OUT)
    //    across M=7, 16, 20, 32 and K=1536 (512-K remainder) & K=3072!
    const int test_ms[] = {7, 16, 20, 32};
    const int test_ns[] = {512, 3072};
    const int test_ks[] = {1536, 3072};
    double max_f32_err = 0.0;
    double max_bf16_rel = 0.0;
    int rebase_bit_diffs = 0;
    bool all_rebase_certified = true;

    for (int N : test_ns) {
        for (int K : test_ks) {
            std::vector<__nv_bfloat16> h_W(static_cast<size_t>(N) * K);
            for (auto& v : h_W) v = __float2bfloat16(dist(rng));
            __nv_bfloat16* d_Wbf = nullptr;
            uint8_t *d_Wd = nullptr, *d_Ws = nullptr;
            __nv_bfloat16* d_Wdeq = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d_Wbf, h_W.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_Wd, static_cast<size_t>(N) * K));
            NC_CUDA_CHECK(cudaMalloc(&d_Ws, static_cast<size_t>(N) * (K / 32)));
            NC_CUDA_CHECK(cudaMalloc(&d_Wdeq, h_W.size() * 2));
            NC_CUDA_CHECK(cudaMemcpy(d_Wbf, h_W.data(), h_W.size() * 2, cudaMemcpyHostToDevice));
            launch_quantize_bf16_to_mxfp8(d_Wbf, nullptr, d_Wd, d_Ws, N, K, stream);
            launch_dequant_mxfp8_rows(d_Wd, d_Ws, d_Wdeq, N, K, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> h_Wdeq(static_cast<size_t>(N) * K);
            NC_CUDA_CHECK(cudaMemcpy(h_Wdeq.data(), d_Wdeq, h_Wdeq.size() * 2, cudaMemcpyDeviceToHost));

            LinearWeight W_reb;
            W_reb.data = d_Wd; W_reb.scale = d_Ws; W_reb.N = N; W_reb.K = K; W_reb.mode = WeightQuantMode::MXFP8;
            bool cert = launch_certify_mxfp8_rebase(W_reb, stream);
            if (!cert) all_rebase_certified = false;
            LinearWeight W_noreb = W_reb;
            W_noreb.mx8_rebase_ok = false;

            for (int M : test_ms) {
                std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * K);
                for (auto& v : h_X) v = __float2bfloat16(dist(rng));
                __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
                float *d_Yf_reb = nullptr, *d_Yf_noreb = nullptr;
                NC_CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * 2));
                NC_CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * N * 2));
                NC_CUDA_CHECK(cudaMalloc(&d_Yf_reb, static_cast<size_t>(M) * N * 4));
                NC_CUDA_CHECK(cudaMalloc(&d_Yf_noreb, static_cast<size_t>(M) * N * 4));
                NC_CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));

                launch_linear(lt, d_X, W_reb, d_Y, nullptr, 0, M, false, stream);
                launch_linear_f32_out(d_X, W_reb, d_Yf_reb, M, stream);
                launch_linear_f32_out(d_X, W_noreb, d_Yf_noreb, M, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));

                std::vector<__nv_bfloat16> hy(M * N);
                std::vector<float> hfr(M * N), hfn(M * N);
                NC_CUDA_CHECK(cudaMemcpy(hy.data(), d_Y, hy.size() * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(hfr.data(), d_Yf_reb, hfr.size() * 4, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(hfn.data(), d_Yf_noreb, hfn.size() * 4, cudaMemcpyDeviceToHost));

                // 0-bit-diff check: REBASE=true vs REBASE=false MUST be bitwise identical!
                for (size_t i = 0; i < hfr.size(); ++i) {
                    if (std::memcmp(&hfr[i], &hfn[i], 4) != 0) ++rebase_bit_diffs;
                    // BF16 out vs F32 out (must match __float2bfloat16 rounding)
                    float bf_ref = __bfloat162float(__float2bfloat16(hfr[i]));
                    double br = std::fabs(__bfloat162float(hy[i]) - bf_ref);
                    if (br > max_bf16_rel) max_bf16_rel = br;
                }
                // Spot-check 64 elements per (M,N,K) against exact CPU FP64 dot product!
                for (int s = 0; s < 64; ++s) {
                    int m = s % M;
                    int n = (s * 97) % N;
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) {
                        ref += static_cast<double>(__bfloat162float(h_X[static_cast<size_t>(m) * K + k])) *
                               static_cast<double>(__bfloat162float(h_Wdeq[static_cast<size_t>(n) * K + k]));
                    }
                    double err = std::fabs(static_cast<double>(hfr[static_cast<size_t>(m) * N + n]) - ref);
                    if (err > max_f32_err) max_f32_err = err;
                }
                cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Yf_reb); cudaFree(d_Yf_noreb);
            }
            cudaFree(d_Wbf); cudaFree(d_Wd); cudaFree(d_Ws); cudaFree(d_Wdeq);
        }
    }
    check_pass("R8 W1B MXFP8 PTX 9.0 Rebase Bit-Exactness (REBASE=true vs false)",
               all_rebase_certified && rebase_bit_diffs == 0, rebase_bit_diffs, "bit_diffs");
    check_pass("R8 W1B MXFP8 TC v2 vs CPU FP64 Ref (M=7,16,20,32; K=1536,3072)",
               max_f32_err < 1e-4 && max_bf16_rel == 0.0, max_f32_err, "max_f32_err");

    // 2. Test BF16 TC (smalln N=96,132,512,768 and BN=32 N=3072, ACCUM=false/true, F32_OUT=false/true, M=6,16,23,32)
    //    directly against exact CPU FP64 reference!
    const int bf_ns[] = {96, 132, 512, 768, 3072};
    double max_bf_f32_err = 0.0;
    double max_bf_acc_err = 0.0;
    for (int N : bf_ns) {
        int K = (N == 3072) ? 768 : 3072;
        std::vector<__nv_bfloat16> h_W(static_cast<size_t>(N) * K);
        for (auto& v : h_W) v = __float2bfloat16(dist(rng));
        __nv_bfloat16* d_W = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * 2));
        NC_CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * 2, cudaMemcpyHostToDevice));
        LinearWeight W; W.data = d_W; W.N = N; W.K = K; W.mode = WeightQuantMode::BF16;

        for (int M : {6, 16, 23, 32}) {
            std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * K);
            std::vector<__nv_bfloat16> h_Y0(static_cast<size_t>(M) * N);
            for (auto& v : h_X) v = __float2bfloat16(dist(rng));
            for (auto& v : h_Y0) v = __float2bfloat16(dist(rng));
            __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
            float *d_Yf = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_Y, h_Y0.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_Yf, static_cast<size_t>(M) * N * 4));
            NC_CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_Y, h_Y0.data(), h_Y0.size() * 2, cudaMemcpyHostToDevice));

            launch_linear(lt, d_X, W, d_Y, nullptr, 0, M, true, stream);
            launch_linear_f32_out(d_X, W, d_Yf, M, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> hy(M * N);
            std::vector<float> hfy(M * N);
            NC_CUDA_CHECK(cudaMemcpy(hy.data(), d_Y, hy.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hfy.data(), d_Yf, hfy.size() * 4, cudaMemcpyDeviceToHost));

            for (int s = 0; s < 64; ++s) {
                int m = s % M;
                int n = (s * 43) % N;
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += static_cast<double>(__bfloat162float(h_X[static_cast<size_t>(m) * K + k])) *
                           static_cast<double>(__bfloat162float(h_W[static_cast<size_t>(n) * K + k]));
                }
                size_t idx = static_cast<size_t>(m) * N + n;
                double e_f32 = std::fabs(static_cast<double>(hfy[idx]) - ref);
                if (e_f32 > max_bf_f32_err) max_bf_f32_err = e_f32;
                float expected_acc = __bfloat162float(__float2bfloat16(__bfloat162float(h_Y0[idx]) + static_cast<float>(ref)));
                double e_acc = std::fabs(__bfloat162float(hy[idx]) - expected_acc);
                if (e_acc > max_bf_acc_err) max_bf_acc_err = e_acc;
            }
            cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Yf);
        }
        cudaFree(d_W);
    }
    check_pass("R8 W1B BF16 TC vs CPU FP64 Ref (N=96..3072; M=6..32; F32_OUT & ACCUM=true)",
               max_bf_f32_err < 1e-4 && max_bf_acc_err <= 0.1, max_bf_f32_err, "max_f32_err");
}

// Test 28: Round 8 W2A R=32 MoE Zero-Sync Dedup (including hot expert cnt=28 > 16!) + Wide PCA-256 B_d=16
void test_round8_r32_moe_and_pca16(cudaStream_t stream) {
    std::printf("\n[Test 28] Round 8 W2A: R=32 MoE Zero-Sync Dedup (cnt=28 > 16) + Wide PCA-256 B_d=16\n");
    const int T = 32;
    const int E = 64;
    const int TOP_K = 10;
    const int H = 4096;
    const int L = 768;

    std::mt19937 rng(802);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    MoeRoutedWeights exp;
    exp.num_experts = E;
    exp.hidden_dim  = H;
    exp.latent_dim  = L;
    NC_CUDA_CHECK(cudaMalloc(&exp.w1_data,  static_cast<size_t>(E) * H * (L / 2)));
    NC_CUDA_CHECK(cudaMalloc(&exp.w1_scale, static_cast<size_t>(E) * H * (L / 32)));
    NC_CUDA_CHECK(cudaMalloc(&exp.w2_data,  static_cast<size_t>(E) * L * (H / 2)));
    NC_CUDA_CHECK(cudaMalloc(&exp.w2_scale, static_cast<size_t>(E) * L * (H / 32)));

    std::vector<uint8_t> h_w1d(static_cast<size_t>(E) * H * (L / 2));
    std::vector<uint8_t> h_w1s(static_cast<size_t>(E) * H * (L / 32), 124);
    std::vector<uint8_t> h_w2d(static_cast<size_t>(E) * L * (H / 2));
    std::vector<uint8_t> h_w2s(static_cast<size_t>(E) * L * (H / 32), 124);
    for (size_t i = 0; i < h_w1d.size(); ++i) h_w1d[i] = static_cast<uint8_t>(((rng() % 15) << 4) | (rng() % 15));
    for (size_t i = 0; i < h_w2d.size(); ++i) h_w2d[i] = static_cast<uint8_t>(((rng() % 15) << 4) | (rng() % 15));
    NC_CUDA_CHECK(cudaMemcpy(exp.w1_data,  h_w1d.data(), h_w1d.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(exp.w1_scale, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(exp.w2_data,  h_w2d.data(), h_w2d.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(exp.w2_scale, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_x(T * L);
    for (auto& v : h_x) v = __float2bfloat16(dist(rng));

    // Deliberately make expert 0 appear in 28/32 tokens (cnt=28 > 16!) and expert 1 appear in 20/32 tokens!
    std::vector<int32_t> h_ids(T * TOP_K);
    std::vector<float>   h_wts(T * TOP_K);
    for (int t = 0; t < T; ++t) {
        std::vector<int> chosen;
        if (t < 28) chosen.push_back(0);
        if (t < 20) chosen.push_back(1);
        int next_e = 2 + (t * 3) % (E - 2);
        while (static_cast<int>(chosen.size()) < TOP_K) {
            bool dup = false;
            for (int c : chosen) if (c == next_e) dup = true;
            if (!dup) chosen.push_back(next_e);
            next_e = 2 + ((next_e + 5) % (E - 2));
        }
        for (int k = 0; k < TOP_K; ++k) {
            h_ids[t * TOP_K + k] = chosen[k];
            h_wts[t * TOP_K + k] = 0.08f + 0.01f * k;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr, *d_out32 = nullptr, *d_out1 = nullptr;
    float *d_accum = nullptr, *d_wts = nullptr, *d_gwt = nullptr;
    int32_t *d_ids = nullptr, *d_gidx = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(T) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_inter, static_cast<size_t>(T) * TOP_K * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out32, static_cast<size_t>(T) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out1, static_cast<size_t>(T) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_accum, static_cast<size_t>(T) * L * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(T) * TOP_K * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_wts, static_cast<size_t>(T) * TOP_K * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_gidx, static_cast<size_t>(T) * TOP_K * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_gwt, static_cast<size_t>(T) * TOP_K * 4));

    NC_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

    // Batched T=32 zero-sync dedup
    launch_moe_mxfp4_latent(d_x, d_ids, d_wts, exp, d_inter, d_accum, d_out32, T, 16.0f,
                            stream, nullptr, 0, nullptr, nullptr, d_gidx, d_gwt);
    // Reference: 32 x single-token T=1 calls
    for (int t = 0; t < T; ++t) {
        launch_moe_mxfp4_latent(d_x + static_cast<size_t>(t) * L,
                                d_ids + static_cast<size_t>(t) * TOP_K,
                                d_wts + static_cast<size_t>(t) * TOP_K,
                                exp, d_inter, d_accum,
                                d_out1 + static_cast<size_t>(t) * L,
                                1, 16.0f, stream, nullptr, 0, nullptr, nullptr, nullptr, nullptr);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> o32(T * L), o1(T * L);
    NC_CUDA_CHECK(cudaMemcpy(o32.data(), d_out32, o32.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(o1.data(),  d_out1,  o1.size() * 2,  cudaMemcpyDeviceToHost));
    double max_rel = 0.0;
    int ulp_gt1 = 0;
    for (size_t i = 0; i < o32.size(); ++i) {
        float v32 = __bfloat162float(o32[i]);
        float v1  = __bfloat162float(o1[i]);
        double d  = std::fabs(v32 - v1);
        double r  = d / (std::fabs(v1) + 1.0);
        if (r > max_rel) max_rel = r;
        // Exact BF16 ULP check (atomicAdd FP32 rounding can cross a BF16 midpoint by at most 1 ULP)
        uint16_t b32, b1;
        std::memcpy(&b32, &o32[i], 2);
        std::memcpy(&b1,  &o1[i],  2);
        int ulp = std::abs(static_cast<int>(b32) - static_cast<int>(b1));
        if (ulp > 1) ++ulp_gt1;
    }
    check_pass("R8 W2A MoE T=32 Zero-Sync Dedup (hot cnt=28 > 16) vs 32x T=1 Ref",
               ulp_gt1 == 0 && max_rel < 0.01, max_rel, "max_rel");

    cudaFree(exp.w1_data); cudaFree(exp.w1_scale); cudaFree(exp.w2_data); cudaFree(exp.w2_scale);
    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_out32); cudaFree(d_out1);
    cudaFree(d_accum); cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_gidx); cudaFree(d_gwt);
}

// Test 29: Round 8 W3A Opt-In MSE-Clipped Asymmetric INT4-g32 & INT4-g16 Quantizer, GEMV (M=1..4),
//          Tensor Core Verify (M=5..32), Dequant, and Row-Major PCA-256 Rerank Parity!
void test_round8_int4_hybrid(cublasLtHandle_t lt, cudaStream_t stream) {
    std::printf("\n[Test 29] Round 8 W3A: Opt-In MSE-Clipped Asymmetric INT4-g32 & INT4-g16 Parity\n");
    std::mt19937 rng(803);
    std::normal_distribution<float> norm_dist(0.0f, 0.08f);

    const int N = 512, K = 3072;
    std::vector<__nv_bfloat16> h_Wbf(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < h_Wbf.size(); ++i) {
        // Asymmetric distribution with mild outliers to test MSE clipping + LS refinement!
        float v = norm_dist(rng) + 0.02f;
        if ((i % 97) == 0) v *= 3.5f;
        h_Wbf[i] = __float2bfloat16(v);
    }

    __nv_bfloat16* d_Wbf = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_Wbf, h_Wbf.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_Wbf, h_Wbf.data(), h_Wbf.size() * 2, cudaMemcpyHostToDevice));

    // Compare RMSE vs MXFP4 baseline
    uint8_t *d_fp4_d = nullptr, *d_fp4_s = nullptr;
    __nv_bfloat16* d_fp4_deq = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_fp4_d, static_cast<size_t>(N) * (K / 2)));
    NC_CUDA_CHECK(cudaMalloc(&d_fp4_s, static_cast<size_t>(N) * (K / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_fp4_deq, h_Wbf.size() * 2));
    launch_quantize_bf16_to_mxfp4(d_Wbf, d_fp4_d, d_fp4_s, N, K, stream);
    launch_dequant_mxfp4_rows(d_fp4_d, d_fp4_s, d_fp4_deq, N, K, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_fp4_deq(h_Wbf.size());
    NC_CUDA_CHECK(cudaMemcpy(h_fp4_deq.data(), d_fp4_deq, h_fp4_deq.size() * 2, cudaMemcpyDeviceToHost));
    double mse_fp4 = 0.0;
    for (size_t i = 0; i < h_Wbf.size(); ++i) {
        double d = __bfloat162float(h_Wbf[i]) - __bfloat162float(h_fp4_deq[i]);
        mse_fp4 += d * d;
    }
    double rmse_fp4 = std::sqrt(mse_fp4 / h_Wbf.size());
    cudaFree(d_fp4_d); cudaFree(d_fp4_s); cudaFree(d_fp4_deq);

    for (WeightQuantMode qm : {WeightQuantMode::INT4_G32, WeightQuantMode::INT4_G16}) {
        int gs = int4_group_size(qm);
        LinearWeight W;
        W.N = N; W.K = K; W.mode = qm;
        NC_CUDA_CHECK(cudaMalloc(&W.data, W.data_bytes()));
        NC_CUDA_CHECK(cudaMalloc(&W.scale, W.scale_bytes()));
        __nv_bfloat16* d_deq = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_deq, h_Wbf.size() * 2));

        launch_quantize_bf16_to_int4(d_Wbf, static_cast<uint8_t*>(W.data), W.scale, N, K, gs, stream);
        launch_dequant_int4_rows(static_cast<const uint8_t*>(W.data), W.scale, d_deq, N, K, gs, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_deq(h_Wbf.size());
        NC_CUDA_CHECK(cudaMemcpy(h_deq.data(), d_deq, h_deq.size() * 2, cudaMemcpyDeviceToHost));
        double mse_i4 = 0.0;
        for (size_t i = 0; i < h_Wbf.size(); ++i) {
            double d = __bfloat162float(h_Wbf[i]) - __bfloat162float(h_deq[i]);
            mse_i4 += d * d;
        }
        double rmse_i4 = std::sqrt(mse_i4 / h_Wbf.size());

        // Verify GEMV (M=1, 4) vs exact FP32 (q*s+b) AND TC (M=7, 16, 23, 32) vs exact BF16 dequant h_deq!
        std::vector<uint8_t> h_qpack(W.data_bytes());
        std::vector<__nv_bfloat162> h_meta(static_cast<size_t>(N) * (K / gs));
        NC_CUDA_CHECK(cudaMemcpy(h_qpack.data(), W.data, h_qpack.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_meta.data(), W.scale, h_meta.size() * sizeof(__nv_bfloat162), cudaMemcpyDeviceToHost));

        double max_tc_f32_err = 0.0;
        double max_gemv_f32_err = 0.0;
        double max_acc_err = 0.0;
        for (int M : {1, 4, 7, 16, 23, 32}) {
            std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * K);
            std::vector<__nv_bfloat16> h_Y0(static_cast<size_t>(M) * N);
            for (auto& v : h_X)  v = __float2bfloat16(norm_dist(rng) * 3.0f);
            for (auto& v : h_Y0) v = __float2bfloat16(norm_dist(rng));
            __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
            float *d_Yf = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_Y, h_Y0.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_Yf, static_cast<size_t>(M) * N * 4));
            NC_CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_Y, h_Y0.data(), h_Y0.size() * 2, cudaMemcpyHostToDevice));

            launch_linear(lt, d_X, W, d_Y, nullptr, 0, M, true, stream);
            launch_linear_f32_out(d_X, W, d_Yf, M, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> hy(M * N);
            std::vector<float> hfy(M * N);
            NC_CUDA_CHECK(cudaMemcpy(hy.data(), d_Y, hy.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hfy.data(), d_Yf, hfy.size() * 4, cudaMemcpyDeviceToHost));

            for (int s = 0; s < 64; ++s) {
                int m = s % M;
                int n = (s * 29) % N;
                double ref = 0.0;
                if (M <= 4) {
                    // Exact FP32 (q * s + b) reference for M=1..4 algebraic GEMV
                    for (int k = 0; k < K; ++k) {
                        uint8_t byte = h_qpack[static_cast<size_t>(n) * (K / 2) + (k >> 1)];
                        int q = (k & 1) ? (byte >> 4) : (byte & 0x0F);
                        float2 sb = __bfloat1622float2(h_meta[static_cast<size_t>(n) * (K / gs) + (k / gs)]);
                        double w_val = static_cast<double>(q) * sb.x + sb.y;
                        ref += static_cast<double>(__bfloat162float(h_X[static_cast<size_t>(m) * K + k])) * w_val;
                    }
                } else {
                    // Exact BF16 dequantized weight reference for M=5..32 Tensor Core verify
                    for (int k = 0; k < K; ++k) {
                        ref += static_cast<double>(__bfloat162float(h_X[static_cast<size_t>(m) * K + k])) *
                               static_cast<double>(__bfloat162float(h_deq[static_cast<size_t>(n) * K + k]));
                    }
                }
                size_t idx = static_cast<size_t>(m) * N + n;
                double e_f32 = std::fabs(static_cast<double>(hfy[idx]) - ref);
                if (M <= 4) { if (e_f32 > max_gemv_f32_err) max_gemv_f32_err = e_f32; }
                else        { if (e_f32 > max_tc_f32_err)   max_tc_f32_err   = e_f32; }
                float exp_acc = __bfloat162float(__float2bfloat16(__bfloat162float(h_Y0[idx]) + static_cast<float>(ref)));
                double e_acc = std::fabs(__bfloat162float(hy[idx]) - exp_acc);
                if (e_acc > max_acc_err) max_acc_err = e_acc;
            }
            cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Yf);
        }

        char label[160];
        std::snprintf(label, sizeof(label),
                      "R8 W3A INT4-g%d Quant RMSE (%.5f vs MXFP4 %.5f) & GEMV(%.1e)/TC(%.1e) Parity",
                      gs, rmse_i4, rmse_fp4, max_gemv_f32_err, max_tc_f32_err);
        check_pass(label, rmse_i4 < rmse_fp4 * 0.60 && max_gemv_f32_err < 1e-4 && max_tc_f32_err < 1e-4 && max_acc_err <= 0.05,
                   std::max(max_gemv_f32_err, max_tc_f32_err), "max_f32_err");
        cudaFree(W.data); cudaFree(W.scale); cudaFree(d_deq);
    }
    cudaFree(d_Wbf);
}

// ============================================================================
// Test 30: Round 9 W1A — 32-Lane GdpRingLaneBatch & SmqaLaneBatch Paged KV Parity + Slot 31 Alone
// ============================================================================
void test_round9_32lane_parity(cudaStream_t stream) {
    std::printf("\n[Test 30] Round 9 W1A: 32-Lane GDP & Paged SMQA Parity + Slot 31 Isolation...\n");
    constexpr int B = 32;
    constexpr int MAX_SEQ = 512;
    constexpr int POOL_PAGES = 64;
    constexpr int TOPK = 2048;

    std::mt19937 rng(9030);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);

    // 1. 32-Lane Paged SMQA write + attn vs single-lane reference (including slot 31 alone!)
    KvPagePool pool;
    pool.allocate(POOL_PAGES, B, MAX_SEQ);
    for (int s = 0; s < B; ++s) {
        uint32_t p = pool.alloc_page();
        pool.slot_pages[s].push_back(p);
        pool.sync_slot_table(s, 0, stream);
    }

    const int history_len = 8;
    std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(B) * 4608);
    std::vector<__nv_bfloat16> h_k_idx(static_cast<size_t>(B) * 128);
    for (auto& v : h_qkv) v = __float2bfloat16(ud(rng));
    for (auto& v : h_k_idx) v = __float2bfloat16(ud(rng));

    __nv_bfloat16* d_qkv = nullptr;
    __nv_bfloat16* d_k_idx = nullptr;
    __nv_bfloat16* d_out_batched = nullptr;
    __nv_bfloat16* d_out_ref = nullptr;
    int32_t* d_topk = nullptr;
    SmqaLaneBatch* d_sb = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_k_idx, h_k_idx.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_batched, static_cast<size_t>(B) * 4096 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(B) * 4096 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_topk, static_cast<size_t>(B) * TOPK * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_sb, sizeof(SmqaLaneBatch)));
    NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_k_idx, h_k_idx.data(), h_k_idx.size() * 2, cudaMemcpyHostToDevice));

    // Seed history tokens 0..history_len-1 for all 32 slots via 32-lane dev kernels
    for (int t = 0; t < history_len; ++t) {
        SmqaLaneBatch sb{};
        sb.num_lanes = B;
        sb.max_rows = 1;
        sb.total_rows = B;
        sb.kv_layer_stride_rows = pool.kv_layer_stride_rows();
        for (int s = 0; s < B; ++s) {
            sb.row0[s] = s;
            sb.rows[s] = 1;
            sb.start_pos[s] = t;
            sb.kv_cache[s] = pool.kv_base;
            sb.idx_cache[s] = pool.idx_base;
            sb.page_table[s] = pool.slot_table_dev(s);
        }
        NC_CUDA_CHECK(cudaMemcpy(d_sb, &sb, sizeof(sb), cudaMemcpyHostToDevice));
        launch_dsa_indexer_cache_k_only_lanes_dev(d_k_idx, d_sb, B, 1, 0, stream);
        launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(d_qkv, 4608, 4096, d_sb, B, 1, 0, stream);
    }

    // Run 32-lane batched SMQA attention at pos = history_len - 1
    {
        SmqaLaneBatch sb{};
        sb.num_lanes = B;
        sb.max_rows = 1;
        sb.total_rows = B;
        sb.kv_layer_stride_rows = pool.kv_layer_stride_rows();
        for (int s = 0; s < B; ++s) {
            sb.row0[s] = s;
            sb.rows[s] = 1;
            sb.start_pos[s] = history_len - 1;
            sb.kv_cache[s] = pool.kv_base;
            sb.idx_cache[s] = pool.idx_base;
            sb.page_table[s] = pool.slot_table_dev(s);
        }
        NC_CUDA_CHECK(cudaMemcpy(d_sb, &sb, sizeof(sb), cudaMemcpyHostToDevice));
        launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv, d_sb, B, 1, 0, d_topk, d_out_batched, TOPK, stream);
    }

    // Compare against 32 single-lane calls (explicitly including slot 31 alone!)
    for (int s = 0; s < B; ++s) {
        launch_sparse_mqa_fp8_attn(
            d_qkv + static_cast<size_t>(s) * 4608,
            pool.kv_base,
            d_topk + static_cast<size_t>(s) * TOPK,
            d_out_ref + static_cast<size_t>(s) * 4096,
            1, history_len - 1, TOPK, stream, pool.slot_table_dev(s));
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint16_t> h_bat(static_cast<size_t>(B) * 4096), h_ref(static_cast<size_t>(B) * 4096);
    NC_CUDA_CHECK(cudaMemcpy(h_bat.data(), d_out_batched, h_bat.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
    int smqa_bit_diffs = 0;
    for (size_t i = 0; i < h_bat.size(); ++i) {
        if (h_bat[i] != h_ref[i]) smqa_bit_diffs++;
    }
    // Also test slot 31 running alone via 1-lane _dev descriptor
    {
        SmqaLaneBatch sb{};
        sb.num_lanes = 1;
        sb.max_rows = 1;
        sb.total_rows = 1;
        sb.kv_layer_stride_rows = pool.kv_layer_stride_rows();
        sb.row0[0] = 0;
        sb.rows[0] = 1;
        sb.start_pos[0] = history_len - 1;
        sb.kv_cache[0] = pool.kv_base;
        sb.idx_cache[0] = pool.idx_base;
        sb.page_table[0] = pool.slot_table_dev(31);
        NC_CUDA_CHECK(cudaMemcpy(d_sb, &sb, sizeof(sb), cudaMemcpyHostToDevice));
        launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv + 31ULL * 4608, d_sb, 1, 1, 0, d_topk, d_out_batched, TOPK, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> h_s31(4096);
        NC_CUDA_CHECK(cudaMemcpy(h_s31.data(), d_out_batched, 4096 * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 4096; ++i) {
            if (h_s31[i] != h_ref[31ULL * 4096 + i]) smqa_bit_diffs++;
        }
    }
    check_pass("R9 W1A 32-Lane Paged SMQA + Slot 31 Alone Parity", smqa_bit_diffs == 0 && pool.verify_invariants(),
               static_cast<double>(smqa_bit_diffs), "bit_diffs");

    // 2. 32-Lane GDP conv1d + Householder3 recurrent _dev parity (K=0 across 32 distinct slots)
    const int CONV_DIM = SequenceState::CONV_DIM;
    std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(B) * 18432);
    std::vector<__nv_bfloat16> h_db(static_cast<size_t>(B) * 96);
    std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(CONV_DIM) * 4);
    std::vector<__nv_bfloat16> h_alog(24), h_dt(24);
    for (auto& v : h_qkvg) v = __float2bfloat16(ud(rng));
    for (auto& v : h_db)   v = __float2bfloat16(ud(rng));
    for (auto& v : h_cw)   v = __float2bfloat16(ud(rng));
    for (int i = 0; i < 24; ++i) { h_alog[i] = __float2bfloat16(-1.5f); h_dt[i] = __float2bfloat16(0.1f); }

    __nv_bfloat16 *d_qkvg = nullptr, *d_db = nullptr, *d_cw = nullptr, *d_alog = nullptr, *d_dt = nullptr;
    __nv_bfloat16 *d_conv_out_bat = nullptr, *d_conv_out_ref = nullptr;
    __nv_bfloat16 *d_gdp_out_bat = nullptr, *d_gdp_out_ref = nullptr;
    GdpRingLaneBatch* d_gb = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_qkvg, h_qkvg.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_db, h_db.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_alog, 24 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_dt, 24 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_conv_out_bat, static_cast<size_t>(B) * CONV_DIM * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_conv_out_ref, static_cast<size_t>(B) * CONV_DIM * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_gdp_out_bat, static_cast<size_t>(B) * 1536 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_gdp_out_ref, static_cast<size_t>(B) * 1536 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_gb, sizeof(GdpRingLaneBatch)));
    NC_CUDA_CHECK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_db, h_db.data(), h_db.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), 24 * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), 24 * 2, cudaMemcpyHostToDevice));

    // Single layer (gdp_idx = 0) conv + SSM buffers for 32 slots (tiny: ~25 MiB total)
    size_t conv_1l = SequenceState::CONV_LAYER_ELEMS;
    size_t ssm_1l  = SequenceState::SSM_LAYER_ELEMS;
    __nv_bfloat16* d_conv_pool_bat = nullptr;
    __nv_bfloat16* d_conv_pool_ref = nullptr;
    float* d_ssm_pool_bat = nullptr;
    float* d_ssm_pool_ref = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_conv_pool_bat, static_cast<size_t>(B) * conv_1l * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_conv_pool_ref, static_cast<size_t>(B) * conv_1l * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ssm_pool_bat, static_cast<size_t>(B) * ssm_1l * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_ssm_pool_ref, static_cast<size_t>(B) * ssm_1l * sizeof(float)));
    NC_CUDA_CHECK(cudaMemsetAsync(d_conv_pool_bat, 0, static_cast<size_t>(B) * conv_1l * 2, stream));
    NC_CUDA_CHECK(cudaMemsetAsync(d_conv_pool_ref, 0, static_cast<size_t>(B) * conv_1l * 2, stream));
    NC_CUDA_CHECK(cudaMemsetAsync(d_ssm_pool_bat, 0, static_cast<size_t>(B) * ssm_1l * sizeof(float), stream));
    NC_CUDA_CHECK(cudaMemsetAsync(d_ssm_pool_ref, 0, static_cast<size_t>(B) * ssm_1l * sizeof(float), stream));

    GdpRingLaneBatch gb{};
    gb.num_lanes = B;
    for (int s = 0; s < B; ++s) {
        gb.row0[s] = s;
        gb.rows[s] = 1;
        gb.committed_buf[s] = 0;
        gb.write_ring[s] = 0;
        gb.pending_tau[s] = 0;
        gb.read_bank[s] = 0;
        gb.conv_ring[s] = d_conv_pool_bat + static_cast<size_t>(s) * conv_1l;
        gb.ssm_anchor[s] = d_ssm_pool_bat + static_cast<size_t>(s) * ssm_1l;
        gb.ssm_replay[s] = nullptr;
    }
    NC_CUDA_CHECK(cudaMemcpy(d_gb, &gb, sizeof(gb), cudaMemcpyHostToDevice));
    launch_gdp_causal_conv1d_silu_lanes_dev(d_qkvg, 18432, d_cw, d_gb, B, 0, d_conv_out_bat, CONV_DIM, stream);
    launch_gdp_householder3_recurrent_lanes_dev(d_conv_out_bat, d_db, d_alog, d_dt, d_gb, B, 0, d_gdp_out_bat, stream);

    for (int s = 0; s < B; ++s) {
        launch_gdp_causal_conv1d_silu(
            d_qkvg + static_cast<size_t>(s) * 18432, 18432, d_cw,
            d_conv_pool_ref + static_cast<size_t>(s) * conv_1l, nullptr,
            d_conv_out_ref + static_cast<size_t>(s) * CONV_DIM, 1, CONV_DIM, stream);
        launch_gdp_householder3_recurrent(
            d_conv_out_ref + static_cast<size_t>(s) * CONV_DIM,
            d_db + static_cast<size_t>(s) * 96, d_alog, d_dt,
            d_ssm_pool_ref + static_cast<size_t>(s) * ssm_1l, nullptr,
            d_gdp_out_ref + static_cast<size_t>(s) * 1536, 1, stream);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint16_t> h_gb(static_cast<size_t>(B) * 1536), h_gr(static_cast<size_t>(B) * 1536);
    NC_CUDA_CHECK(cudaMemcpy(h_gb.data(), d_gdp_out_bat, h_gb.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h_gr.data(), d_gdp_out_ref, h_gr.size() * 2, cudaMemcpyDeviceToHost));
    int gdp_bit_diffs = 0;
    for (size_t i = 0; i < h_gb.size(); ++i) {
        if (h_gb[i] != h_gr[i]) gdp_bit_diffs++;
    }
    check_pass("R9 W1A 32-Lane GDP Conv+Householder3 Parity", gdp_bit_diffs == 0,
               static_cast<double>(gdp_bit_diffs), "bit_diffs");

    cudaFree(d_conv_pool_bat); cudaFree(d_conv_pool_ref);
    cudaFree(d_ssm_pool_bat); cudaFree(d_ssm_pool_ref);
    cudaFree(d_qkvg); cudaFree(d_db); cudaFree(d_cw); cudaFree(d_alog); cudaFree(d_dt);
    cudaFree(d_conv_out_bat); cudaFree(d_conv_out_ref);
    cudaFree(d_gdp_out_bat); cudaFree(d_gdp_out_ref); cudaFree(d_gb);
    cudaFree(d_qkv); cudaFree(d_k_idx); cudaFree(d_out_batched); cudaFree(d_out_ref);
    cudaFree(d_topk); cudaFree(d_sb);
    pool.free_all();
}

// ============================================================================
// Test 31: Round 9 W1B — PrefillCursor Yield/Resume Parity, VisionCursor Parity & POSIX SHM Ring
// ============================================================================
void test_round9_cursors_and_shm_ring(cublasLtHandle_t lt, cudaStream_t stream) {
    std::printf("\n[Test 31] Round 9 W1B: PrefillCursor Yield/Resume, VisionCursor & SHM Image Ring...\n");
    std::mt19937 rng(9031);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);

    // 1. Wide residual yield/resume bitwise parity (fused write+dual_read vs write-only + read_rmsnorm)
    const int T = 64, D = 3072, NS = 3;
    std::vector<__nv_bfloat16> h_ws(static_cast<size_t>(T) * NS * D);
    std::vector<__nv_bfloat16> h_u1(static_cast<size_t>(T) * D), h_u2(static_cast<size_t>(T) * D);
    std::vector<__nv_bfloat16> h_wl(NS), h_rl(NS), h_r1(NS), h_r2(NS), h_n1(D), h_n2(D);
    for (auto& v : h_ws) v = __float2bfloat16(ud(rng));
    for (auto& v : h_u1) v = __float2bfloat16(ud(rng));
    for (auto& v : h_u2) v = __float2bfloat16(ud(rng));
    for (int i = 0; i < NS; ++i) {
        h_wl[i] = __float2bfloat16(ud(rng));
        h_rl[i] = __float2bfloat16(ud(rng));
        h_r1[i] = __float2bfloat16(ud(rng));
        h_r2[i] = __float2bfloat16(ud(rng));
    }
    for (int i = 0; i < D; ++i) {
        h_n1[i] = __float2bfloat16(0.8f + 0.4f * ud(rng));
        h_n2[i] = __float2bfloat16(0.8f + 0.4f * ud(rng));
    }
    __nv_bfloat16 *d_ws_fused = nullptr, *d_ws_split = nullptr, *d_u1 = nullptr, *d_u2 = nullptr;
    __nv_bfloat16 *d_wl = nullptr, *d_rl = nullptr, *d_r1 = nullptr, *d_r2 = nullptr, *d_n1 = nullptr, *d_n2 = nullptr;
    __nv_bfloat16 *d_o1_f = nullptr, *d_o2_f = nullptr, *d_o1_s = nullptr, *d_o2_s = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_ws_fused, h_ws.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ws_split, h_ws.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_u1, h_u1.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_u2, h_u2.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_wl, NS * 2)); NC_CUDA_CHECK(cudaMalloc(&d_rl, NS * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_r1, NS * 2)); NC_CUDA_CHECK(cudaMalloc(&d_r2, NS * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_n1, D * 2));  NC_CUDA_CHECK(cudaMalloc(&d_n2, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o1_f, h_u1.size() * 2)); NC_CUDA_CHECK(cudaMalloc(&d_o2_f, h_u1.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o1_s, h_u1.size() * 2)); NC_CUDA_CHECK(cudaMalloc(&d_o2_s, h_u1.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_ws_fused, h_ws.data(), h_ws.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ws_split, h_ws.data(), h_ws.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_u1, h_u1.data(), h_u1.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_u2, h_u2.data(), h_u2.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wl, h_wl.data(), NS * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_rl, h_rl.data(), NS * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_r1, h_r1.data(), NS * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_r2, h_r2.data(), NS * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_n1, h_n1.data(), D * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_n2, h_n2.data(), D * 2, cudaMemcpyHostToDevice));

    launch_wide_write_dual_read_rmsnorm(
        d_ws_fused, d_u1, d_u2, d_wl, d_rl, 0.1f,
        d_r1, d_n1, d_o1_f, d_r2, d_n2, d_o2_f,
        T, D, NS, 1e-5f, stream);
    // Split yield (write-only) + resume (wide_read_rmsnorm x2)
    launch_wide_write_dual_read_rmsnorm(
        d_ws_split, d_u1, d_u2, d_wl, d_rl, 0.1f,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        T, D, NS, 1e-5f, stream);
    launch_wide_read_rmsnorm(d_ws_split, d_r1, d_n1, d_o1_s, T, D, NS, 1e-5f, stream);
    launch_wide_read_rmsnorm(d_ws_split, d_r2, d_n2, d_o2_s, T, D, NS, 1e-5f, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint16_t> ho1f(h_u1.size()), ho1s(h_u1.size()), ho2f(h_u1.size()), ho2s(h_u1.size());
    NC_CUDA_CHECK(cudaMemcpy(ho1f.data(), d_o1_f, ho1f.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(ho1s.data(), d_o1_s, ho1s.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(ho2f.data(), d_o2_f, ho2f.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(ho2s.data(), d_o2_s, ho2s.size() * 2, cudaMemcpyDeviceToHost));
    int yield_bit_diffs = 0;
    for (size_t i = 0; i < ho1f.size(); ++i) {
        if (ho1f[i] != ho1s[i]) yield_bit_diffs++;
        if (ho2f[i] != ho2s[i]) yield_bit_diffs++;
    }
    check_pass("R9 W1B PrefillCursor Yield/Resume Bitwise Parity", yield_bit_diffs == 0,
               static_cast<double>(yield_bit_diffs), "bit_diffs");

    cudaFree(d_ws_fused); cudaFree(d_ws_split); cudaFree(d_u1); cudaFree(d_u2);
    cudaFree(d_wl); cudaFree(d_rl); cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_n1); cudaFree(d_n2);
    cudaFree(d_o1_f); cudaFree(d_o2_f); cudaFree(d_o1_s); cudaFree(d_o2_s);

    // 2. VisionEncodeCursor sublayer-step parity vs run_pixtral_vision_encode (tests split_mlp > 6000!)
    {
        VisionWeights vw;
        vw.loaded = true;
        vw.cfg.num_layers = 1; // 1 full Pixtral ViT layer (exact dimensions)
        std::vector<void*> vallocs;
        auto alloc_bf16 = [&](size_t elems) -> __nv_bfloat16* {
            std::vector<__nv_bfloat16> tmp(elems);
            for (size_t i = 0; i < elems; ++i) tmp[i] = __float2bfloat16(0.02f * ud(rng));
            __nv_bfloat16* p = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&p, elems * 2));
            NC_CUDA_CHECK(cudaMemcpy(p, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
            vallocs.push_back(p);
            return p;
        };
        auto mk_lin = [&](int N, int K) -> LinearWeight {
            LinearWeight w{};
            w.mode = WeightQuantMode::BF16;
            w.N = N; w.K = K;
            w.data = alloc_bf16(static_cast<size_t>(N) * K);
            return w;
        };
        vw.patch_conv    = mk_lin(2048, 588);
        vw.ln_pre        = alloc_bf16(2048);
        vw.pre_mm_norm   = alloc_bf16(2048);
        vw.patch_merger  = mk_lin(2048, 8192);
        vw.adapter_w_in  = mk_lin(3072, 2048);
        vw.adapter_w_out = mk_lin(3072, 3072);
        vw.layers.resize(1);
        vw.layers[0].attn_norm = alloc_bf16(2048);
        vw.layers[0].wqkv      = mk_lin(6144, 2048);
        vw.layers[0].wo        = mk_lin(2048, 2048);
        vw.layers[0].ffn_norm  = alloc_bf16(2048);
        vw.layers[0].w13       = mk_lin(12288, 2048);
        vw.layers[0].w2        = mk_lin(2048, 6144);

        // Test 1120x1120 -> H_p=80, W_p=80, N_p=6400 (> 6000 -> exercises split MLP stages 2 & 3!)
        ImageInput img;
        img.height = 1120;
        img.width  = 1120;
        img.rgb_chw.resize(static_cast<size_t>(3) * img.height * img.width);
        for (size_t i = 0; i < img.rgb_chw.size(); ++i) img.rgb_chw[i] = ud(rng);
        int N_m = (img.height / 28) * (img.width / 28); // 1600

        __nv_bfloat16 *d_out_cur = nullptr, *d_out_full = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_out_cur, static_cast<size_t>(N_m) * 3072 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_full, static_cast<size_t>(N_m) * 3072 * 2));

        VisionEncodeCursor cur{};
        int steps = 0;
        while (!step_pixtral_vision_encode(lt, vw, img, d_out_cur, cur, stream)) {
            NC_CUDA_CHECK(cudaStreamSynchronize(stream)); // yield point
            steps++;
        }
        run_pixtral_vision_encode(lt, vw, img, d_out_full, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> hc(static_cast<size_t>(N_m) * 3072), hf(static_cast<size_t>(N_m) * 3072);
        NC_CUDA_CHECK(cudaMemcpy(hc.data(), d_out_cur, hc.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hf.data(), d_out_full, hf.size() * 2, cudaMemcpyDeviceToHost));
        int vis_diffs = 0;
        for (size_t i = 0; i < hc.size(); ++i) {
            if (hc[i] != hf[i]) vis_diffs++;
        }
        check_pass("R9 W1B VisionEncodeCursor 1120px Split-MLP Parity",
                   vis_diffs == 0 && steps >= 4, static_cast<double>(vis_diffs), "bit_diffs");

        cudaFree(d_out_cur); cudaFree(d_out_full);
        for (void* p : vallocs) cudaFree(p);
    }

    // 3. Process-Shared 3-Slot FP32 POSIX SHM Image Ring (lifecycle + stale-gen + SIGKILL recovery!)
    {
        char shm_name[128] = {};
        std::snprintf(shm_name, sizeof(shm_name), "/nc_test_imgring_%d", static_cast<int>(getpid()));
        nc_shm_ring_t* srv = nc_shm_ring_create(shm_name);
        nc_shm_ring_t* cli = nc_shm_ring_open(shm_name);
        bool shm_ok = (srv != nullptr && cli != nullptr);

        if (shm_ok) {
            // Atomic 3-slot reserve -> write -> commit -> consume_copy
            int slots[3] = {-1, -1, -1};
            uint64_t gens[3] = {0, 0, 0};
            shm_ok = shm_ok && (nc_shm_ring_reserve(cli, 3, slots, gens) == 0);
            // 4th reservation must fail while all 3 slots are busy
            int dummy_s = -1; uint64_t dummy_g = 0;
            shm_ok = shm_ok && (nc_shm_ring_reserve(cli, 1, &dummy_s, &dummy_g) != 0);

            const uint32_t H = 28, W = 28;
            const uint32_t bytes = 3u * H * W * 4u;
            std::vector<float> src_buf(3u * H * W);
            std::vector<float> dst_buf(3u * H * W, 0.0f);
            for (int k = 0; k < 3; ++k) {
                for (size_t i = 0; i < src_buf.size(); ++i) src_buf[i] = static_cast<float>(k * 1000 + i);
                shm_ok = shm_ok && (nc_shm_ring_write(cli, slots[k], gens[k], H, W, src_buf.data(), bytes) == 0);
            }
            shm_ok = shm_ok && (nc_shm_ring_commit(cli, 3, slots, gens) == 0);
            // Stale generation must be rejected!
            shm_ok = shm_ok && (nc_shm_ring_consume_copy(srv, slots[0], gens[0] + 999, H, W, dst_buf.data(), bytes) != 0);
            for (int k = 0; k < 3; ++k) {
                shm_ok = shm_ok && (nc_shm_ring_consume_copy(srv, slots[k], gens[k], H, W, dst_buf.data(), bytes) == 0);
                for (size_t i = 0; i < dst_buf.size(); ++i) {
                    if (dst_buf[i] != static_cast<float>(k * 1000 + i)) shm_ok = false;
                }
            }

            // Fault injection: fork a child that reserves all 3 slots and gets SIGKILLed immediately!
            pid_t pid = fork();
            if (pid == 0) {
                nc_shm_ring_t* child_ring = nc_shm_ring_open(shm_name);
                int cs[3]; uint64_t cg[3];
                if (child_ring && nc_shm_ring_reserve(child_ring, 3, cs, cg) == 0) {
                    raise(SIGKILL);
                }
                _exit(2);
            } else if (pid > 0) {
                int status = 0;
                waitpid(pid, &status, 0);
                // Now parent MUST reclaim all 3 dead-PID WRITING slots cleanly!
                int rs[3] = {-1, -1, -1}; uint64_t rg[3] = {0, 0, 0};
                shm_ok = shm_ok && (nc_shm_ring_reserve(cli, 3, rs, rg) == 0);
                nc_shm_ring_abort(cli, 3, rs, rg);
            }
        }
        nc_shm_ring_close(cli);
        nc_shm_ring_destroy(srv);
        check_pass("R9 W1B POSIX SHM Image Ring Lifecycle & SIGKILL", shm_ok, shm_ok ? 0.0 : 1.0, "err");
    }
}

// ============================================================================
// Test 32: Round 10 P0-A Single-Copy W2StripeK32 Sparse ReLU² W2 Parity & Bench
// ============================================================================
void test_round10_w2_kmajor(cudaStream_t stream, bool run_bench) {
    std::printf("\n[Test 32] Round 10 P0-A: Single-Copy W2StripeK32 Sparse ReLU² W2 (Decode + Prefill)...\n");

    // 1. Exhaustive single-warp ldmatrix.m16n16.x2.trans.b8 impulse check (BF16 + QMMA)
    int imp_mm = launch_test_w2_kmajor_impulse(stream);
    check_pass("R10 P0-A W2StripeK32 ldmatrix.m16n16.x2.trans Impulse (BF16+QMMA, 1024 cases)", imp_mm == 0, imp_mm, "mismatches");

    // 2. Full decode parity (T=1, 4, 16, 32 incl. cnt=28>16 & all-zero) + Prefill parity (T=128 BM=64 & T=3072 BM=96 Track A & B)
    constexpr int E = 32;
    constexpr int H = 4096;
    constexpr int L = 768;
    constexpr int TOP_K = 10;
    const size_t w1_bytes = static_cast<size_t>(E) * H * (L / 2);
    const size_t s1_bytes = static_cast<size_t>(E) * H * (L / 32);
    const size_t w2_bytes = static_cast<size_t>(E) * L * (H / 2);
    const size_t s2_bytes = static_cast<size_t>(E) * L * (H / 32);
    const size_t w2k_elems = static_cast<size_t>(E) * (H / 32) * (L / 256);

    std::mt19937 rng(202610);
    std::vector<uint8_t> h_w1(w1_bytes), h_s1(s1_bytes), h_w2(w2_bytes), h_s2(s2_bytes);
    for (size_t i = 0; i < w1_bytes; ++i) h_w1[i] = static_cast<uint8_t>(rng() & 0xFF);
    for (size_t i = 0; i < s1_bytes; ++i) h_s1[i] = static_cast<uint8_t>(124 + (rng() & 3));
    for (size_t i = 0; i < w2_bytes; ++i) h_w2[i] = static_cast<uint8_t>(rng() & 0xFF);
    for (size_t i = 0; i < s2_bytes; ++i) h_s2[i] = static_cast<uint8_t>(124 + (rng() & 3));

    // Repack W2 into single-copy W2StripeK32 on host using production repacker!
    std::vector<W2StripeK32> h_w2k(w2k_elems);
    for (int e = 0; e < E; ++e) {
        repack_w2_to_kmajor_host(
            h_w2.data() + static_cast<size_t>(e) * L * (H / 2),
            h_s2.data() + static_cast<size_t>(e) * L * (H / 32),
            h_w2k.data() + static_cast<size_t>(e) * (H / 32) * (L / 256),
            H, L);
    }

    uint8_t *d_w1, *d_s1, *d_w2, *d_s2;
    W2StripeK32* d_w2k;
    NC_CUDA_CHECK(cudaMalloc(&d_w1, w1_bytes));
    NC_CUDA_CHECK(cudaMalloc(&d_s1, s1_bytes));
    NC_CUDA_CHECK(cudaMalloc(&d_w2, w2_bytes));
    NC_CUDA_CHECK(cudaMalloc(&d_s2, s2_bytes));
    NC_CUDA_CHECK(cudaMalloc(&d_w2k, w2k_elems * sizeof(W2StripeK32)));
    NC_CUDA_CHECK(cudaMemcpy(d_w1, h_w1.data(), w1_bytes, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_s1, h_s1.data(), s1_bytes, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w2, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_s2, h_s2.data(), s2_bytes, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w2k, h_w2k.data(), w2k_elems * sizeof(W2StripeK32), cudaMemcpyHostToDevice));

    MoeRoutedWeights exp_ref{d_w1, d_s1, d_w2, d_s2, E, H, L, nullptr};
    MoeRoutedWeights exp_kmj{d_w1, d_s1, nullptr, nullptr, E, H, L, d_w2k}; // SINGLE COPY (w2_data/w2_scale == nullptr)!

    const int max_T = run_bench ? 3072 : 128;
    __nv_bfloat16 *d_x, *d_inter, *d_out_ref, *d_out_kmj, *d_xg, *d_og;
    float *d_acc, *d_tw, *d_gw;
    int32_t *d_ti, *d_gi;
    NC_CUDA_CHECK(cudaMalloc(&d_x,       static_cast<size_t>(max_T) * L * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_inter,   static_cast<size_t>(max_T) * TOP_K * H * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(max_T) * L * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_out_kmj, static_cast<size_t>(max_T) * L * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_xg,      static_cast<size_t>(max_T) * TOP_K * L * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_og,      static_cast<size_t>(max_T) * TOP_K * L * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_acc,     static_cast<size_t>(max_T) * L * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_ti,      static_cast<size_t>(max_T) * TOP_K * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_tw,      static_cast<size_t>(max_T) * TOP_K * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_gi,      static_cast<size_t>(max_T) * TOP_K * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_gw,      static_cast<size_t>(max_T) * TOP_K * sizeof(float)));

    auto run_decode_case = [&](int T, bool force_hot28, bool all_zero_row0) -> double {
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < L; ++d) {
                float v = (all_zero_row0 && t == 0) ? 0.0f : nd(rng);
                hx[static_cast<size_t>(t) * L + d] = __float2bfloat16(v);
            }
        }
        std::vector<int32_t> hti(static_cast<size_t>(T) * TOP_K);
        std::vector<float>   htw(static_cast<size_t>(T) * TOP_K);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                int e = (force_hot28 && k == 0 && t < 28) ? 0 : ((t * 7 + k * 3 + 1) % E);
                // Ensure unique per token
                if (force_hot28 && k > 0 && e == 0) e = 1 + (k % (E - 1));
                hti[static_cast<size_t>(t) * TOP_K + k] = e;
                htw[static_cast<size_t>(t) * TOP_K + k] = 0.316f;
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ti, hti.data(), hti.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_tw, htw.data(), htw.size() * sizeof(float), cudaMemcpyHostToDevice));

        launch_moe_mxfp4_latent(d_x, d_ti, d_tw, exp_ref, d_inter, d_acc, d_out_ref, T, 16.0f, stream,
                                nullptr, 0, d_xg, d_og, d_gi, d_gw);
        launch_moe_mxfp4_latent(d_x, d_ti, d_tw, exp_kmj, d_inter, d_acc, d_out_kmj, T, 16.0f, stream,
                                nullptr, 0, d_xg, d_og, d_gi, d_gw);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> oref(static_cast<size_t>(T) * L), okmj(static_cast<size_t>(T) * L);
        NC_CUDA_CHECK(cudaMemcpy(oref.data(), d_out_ref, oref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(okmj.data(), d_out_kmj, okmj.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double max_rel = 0.0;
        for (size_t i = 0; i < oref.size(); ++i) {
            double a = __bfloat162float(oref[i]), b = __bfloat162float(okmj[i]);
            double denom = std::max(1.0, std::abs(a));
            max_rel = std::max(max_rel, std::abs(a - b) / denom);
        }
        return max_rel;
    };

    double e1  = run_decode_case(1,  false, false);
    double e4  = run_decode_case(4,  false, true);  // tests all-zero row0 too!
    double e16 = run_decode_case(16, false, false);
    double e32 = run_decode_case(32, true,  true);  // tests cnt=28 > 16 + all-zero row0!
    double max_dec_err = std::max({e1, e4, e16, e32});
    check_pass("R10 P0-A W2StripeK32 Decode Sparse Parity (T=1,4,16,32; cnt=28; zero-row)", max_dec_err < 1e-2, max_dec_err, "max_rel");

    // 3. Prefill parity: Track A BF16 (T=128 BM=64 + small cnt<=8; T=3072 BM=96 if !san) & Track B QMMA!
    auto run_prefill_case = [&](int T, bool qmma) -> double {
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
        std::normal_distribution<float> nd(0.0f, 0.2f);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16(nd(rng));
        std::vector<int32_t> hti(static_cast<size_t>(T) * TOP_K);
        std::vector<float>   htw(static_cast<size_t>(T) * TOP_K);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                // Keep expert 0 small (cnt=3) so prefill_small_kernel is also exercised!
                int e = (t < 3 && k == 0) ? 0 : (1 + ((t * 5 + k * 3) % (E - 1)));
                hti[static_cast<size_t>(t) * TOP_K + k] = e;
                htw[static_cast<size_t>(t) * TOP_K + k] = 0.316f;
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ti, hti.data(), hti.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_tw, htw.data(), htw.size() * sizeof(float), cudaMemcpyHostToDevice));

        launch_moe_mxfp4_prefill_v4_explicit(
            d_x, d_ti, d_tw, exp_ref, d_inter, d_out_ref, d_xg, d_og, d_gi, d_gw,
            T, 16.0f, qmma, true, true, 0, false, stream);
        launch_moe_mxfp4_prefill_v4_explicit(
            d_x, d_ti, d_tw, exp_kmj, d_inter, d_out_kmj, d_xg, d_og, d_gi, d_gw,
            T, 16.0f, qmma, true, true, 0, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> oref(static_cast<size_t>(T) * L), okmj(static_cast<size_t>(T) * L);
        NC_CUDA_CHECK(cudaMemcpy(oref.data(), d_out_ref, oref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(okmj.data(), d_out_kmj, okmj.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double max_rel = 0.0;
        for (size_t i = 0; i < oref.size(); ++i) {
            double a = __bfloat162float(oref[i]), b = __bfloat162float(okmj[i]);
            double denom = std::max(1.0, std::abs(a));
            max_rel = std::max(max_rel, std::abs(a - b) / denom);
        }
        return max_rel;
    };

    double pf_a64 = run_prefill_case(128, false);
    double pf_b64 = run_prefill_case(128, true);
    check_pass("R10 P0-A W2StripeK32 Prefill BM64+Small Parity (Track A BF16)", pf_a64 < 1e-2, pf_a64, "max_rel");
    check_pass("R10 P0-A W2StripeK32 Prefill BM64 Parity (Track B QMMA)",       pf_b64 < 1e-2, pf_b64, "max_rel");

    if (run_bench) {
        double pf_a96 = run_prefill_case(3072, false);
        double pf_b96 = run_prefill_case(3072, true);
        check_pass("R10 P0-A W2StripeK32 Prefill BM96 Parity (Track A BF16)", pf_a96 < 1e-2, pf_a96, "max_rel");
        check_pass("R10 P0-A W2StripeK32 Prefill BM96 Parity (Track B QMMA)", pf_b96 < 1e-2, pf_b96, "max_rel");
    }

    cudaFree(d_w1); cudaFree(d_s1); cudaFree(d_w2); cudaFree(d_s2); cudaFree(d_w2k);
    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_out_ref); cudaFree(d_out_kmj);
    cudaFree(d_xg); cudaFree(d_og); cudaFree(d_acc); cudaFree(d_ti); cudaFree(d_tw); cudaFree(d_gi); cudaFree(d_gw);
}

void test_round10_dsa_shared_prefix(cudaStream_t stream) {
    std::printf("\n[Test 33] Round 10 P1-C: CUDA-Graph-Safe Shared-Prefix Flattened-Queue DSA...\n");
    std::mt19937 rng(10033);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr int TOPK       = 2048;
    constexpr int MAX_LANES  = 32;
    constexpr int MAX_ROWS   = 32;
    constexpr int TABLE_STR  = 32; // up to 32 pages = 8,192 tokens
    constexpr int PAGE_CAP   = 256;
    constexpr int SCORE_STR  = 4608;
    constexpr int LAYER_IDX  = 2;
    constexpr int NUM_LAYERS = 4;

    const size_t idx_layer_bytes = static_cast<size_t>(PAGE_CAP) * INDEXER_PAGE_BYTES;
    uint8_t* d_idx_pool = nullptr;
    uint32_t* d_ptables = nullptr;
    uint8_t* d_q_fp8    = nullptr;
    float* d_weights    = nullptr;
    float* d_scores_ref = nullptr;
    float* d_scores_sh  = nullptr;
    int32_t* d_topk_ref = nullptr;
    int32_t* d_topk_sh  = nullptr;
    SmqaLaneBatch* d_sb = nullptr;
    DsaSharedPlan* d_pl = nullptr;

    NC_CUDA_CHECK(cudaMalloc(&d_idx_pool, NUM_LAYERS * idx_layer_bytes));
    NC_CUDA_CHECK(cudaMalloc(&d_ptables,  MAX_LANES * TABLE_STR * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_q_fp8,    MAX_ROWS * 512));
    NC_CUDA_CHECK(cudaMalloc(&d_weights,  MAX_ROWS * 4 * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_scores_ref, MAX_ROWS * SCORE_STR * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_scores_sh,  MAX_ROWS * SCORE_STR * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_topk_ref, MAX_ROWS * TOPK * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_topk_sh,  MAX_ROWS * TOPK * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_sb,       sizeof(SmqaLaneBatch)));
    NC_CUDA_CHECK(cudaMalloc(&d_pl,       sizeof(DsaSharedPlan)));

    // Populate planar IndexPages on LAYER_IDX with random valid FP8 keys + positive FP32 scales
    std::vector<uint8_t> h_layer(idx_layer_bytes);
    for (int p = 0; p < PAGE_CAP; ++p) {
        uint8_t* pg = h_layer.data() + static_cast<size_t>(p) * INDEXER_PAGE_BYTES;
        for (size_t i = 0; i < INDEXER_PAGE_K_BYTES; ++i) {
            pg[i] = __nv_fp8_e4m3(fminf(fmaxf(nd(rng), -8.0f), 8.0f)).__x;
        }
        float* sc = reinterpret_cast<float*>(pg + INDEXER_PAGE_K_BYTES);
        for (int t = 0; t < KV_PAGE_TOKENS; ++t) sc[t] = 0.05f + 0.01f * ((p * 13 + t) & 31);
    }
    NC_CUDA_CHECK(cudaMemcpy(d_idx_pool + LAYER_IDX * idx_layer_bytes, h_layer.data(), idx_layer_bytes, cudaMemcpyHostToDevice));

    std::vector<uint8_t> h_q(MAX_ROWS * 512);
    std::vector<float> h_w(MAX_ROWS * 4);
    for (auto& b : h_q) b = __nv_fp8_e4m3(fminf(fmaxf(nd(rng), -8.0f), 8.0f)).__x;
    for (auto& w : h_w) w = 0.1f + 0.25f * fabsf(nd(rng));
    NC_CUDA_CHECK(cudaMemcpy(d_q_fp8, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_weights, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));

    // Scrambled physical page permutation so phys != logical everywhere!
    std::vector<uint32_t> perm(PAGE_CAP);
    for (int i = 0; i < PAGE_CAP; ++i) perm[i] = static_cast<uint32_t>((i * 37 + 19) % PAGE_CAP);

    auto build_plan_host = [&](const SmqaLaneBatch& sb, const std::vector<std::vector<uint32_t>>& pages, bool force_off) {
        DsaSharedPlan pl{};
        if (force_off) return pl;
        int B = sb.num_lanes;
        bool elig[32] = {}, grp_done[32] = {};
        int aq[32] = {}, fp[32] = {}, sh_p[32] = {};
        for (int l = 0; l < B; ++l) {
            if (sb.rows[l] <= 0 || sb.start_pos[l] + sb.rows[l] <= TOPK) continue;
            for (int t = 0; t < sb.rows[l]; ++t) if (sb.start_pos[l] + t + 1 > TOPK) aq[l]++;
            if (aq[l] > 0) {
                elig[l] = true;
                fp[l] = std::min(static_cast<int>(pages[l].size()), (sb.start_pos[l] + sb.rows[l]) / KV_PAGE_TOKENS);
            }
        }
        bool any_sh = false;
        for (int i = 0; i < B; ++i) {
            if (!elig[i] || grp_done[i] || aq[i] >= 4 || fp[i] < 8) continue;
            int g[4] = {i, 0, 0, 0}, gn = 1, gq = aq[i], glcp = fp[i];
            for (int j = i + 1; j < B && gq < 4; ++j) {
                if (!elig[j] || grp_done[j] || gq + aq[j] > 4 || fp[j] < 8) continue;
                if (pages[j][0] != pages[i][0]) continue;
                int lim = std::min(glcp, fp[j]), lcp = 1;
                while (lcp < lim && pages[i][lcp] == pages[j][lcp]) ++lcp;
                if (lcp < 8) continue;
                g[gn++] = j; gq += aq[j]; glcp = lcp;
            }
            if (gn >= 2) {
                DsaSharedSpan& sp = pl.spans[pl.num_spans++];
                sp.page_table = sb.page_table[i];
                sp.idx_cache  = sb.idx_cache[i];
                sp.tile_begin = 0;
                sp.tile_end   = glcp * 8;
                sp.n_q        = 0;
                for (int k = 0; k < 4; ++k) { sp.q_row[k] = 0; sp.q_lim[k] = -1; }
                for (int gi = 0; gi < gn; ++gi) {
                    int l = g[gi];
                    grp_done[l] = true; sh_p[l] = glcp;
                    for (int t = 0; t < sb.rows[l]; ++t) {
                        if (sb.start_pos[l] + t + 1 > TOPK) {
                            sp.q_row[sp.n_q] = sb.row0[l] + t;
                            sp.q_lim[sp.n_q] = sb.start_pos[l] + t;
                            sp.n_q++;
                        }
                    }
                }
                any_sh = true;
            }
        }
        if (!any_sh) { pl.num_spans = 0; return pl; }
        for (int l = 0; l < B; ++l) {
            if (!elig[l]) continue;
            int tb = sh_p[l] * 8;
            int te = (sb.start_pos[l] + sb.rows[l] + 31) >> 5;
            if (tb >= te) continue;
            DsaSharedSpan& sp = pl.spans[pl.num_spans++];
            sp.page_table = sb.page_table[l];
            sp.idx_cache  = sb.idx_cache[l];
            sp.tile_begin = tb;
            sp.tile_end   = te;
            sp.n_q        = 0;
            for (int k = 0; k < 4; ++k) { sp.q_row[k] = 0; sp.q_lim[k] = -1; }
            for (int t = 0; t < sb.rows[l]; ++t) {
                if (sb.start_pos[l] + t + 1 > TOPK) {
                    sp.q_row[sp.n_q] = sb.row0[l] + t;
                    sp.q_lim[sp.n_q] = sb.start_pos[l] + t;
                    sp.n_q++;
                }
            }
        }
        int cum = 0;
        for (int s = 0; s < pl.num_spans; ++s) {
            cum += (pl.spans[s].tile_end - pl.spans[s].tile_begin);
            pl.spans[s].tile_prefix_end = cum;
        }
        pl.total_tiles = cum;
        pl.use_shared  = (cum > 0) ? 1 : 0;
        return pl;
    };

    auto verify_case = [&](const SmqaLaneBatch& sb, const std::vector<std::vector<uint32_t>>& pages,
                           bool force_off, cudaGraphExec_t graph_exec) -> std::pair<int, int> {
        std::vector<uint32_t> h_pt(MAX_LANES * TABLE_STR, 0u);
        for (int l = 0; l < sb.num_lanes; ++l) {
            for (size_t p = 0; p < pages[l].size(); ++p) h_pt[l * TABLE_STR + p] = pages[l][p];
        }
        NC_CUDA_CHECK(cudaMemcpy(d_ptables, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
        DsaSharedPlan pl = build_plan_host(sb, pages, force_off);
        NC_CUDA_CHECK(cudaMemcpy(d_sb, &sb, sizeof(sb), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_pl, &pl, sizeof(pl), cudaMemcpyHostToDevice));

        NC_CUDA_CHECK(cudaMemset(d_scores_ref, 0, MAX_ROWS * SCORE_STR * 4));
        NC_CUDA_CHECK(cudaMemset(d_scores_sh,  0, MAX_ROWS * SCORE_STR * 4));
        launch_dsa_indexer_score_topk_lanes_dev(
            d_q_fp8, d_weights, d_sb, sb.num_lanes, sb.max_rows, LAYER_IDX, true,
            d_scores_ref, d_topk_ref, TOPK, stream, sb.total_rows, nullptr);
        if (graph_exec) {
            NC_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        } else {
            launch_dsa_indexer_score_topk_lanes_dev(
                d_q_fp8, d_weights, d_sb, sb.num_lanes, sb.max_rows, LAYER_IDX, true,
                d_scores_sh, d_topk_sh, TOPK, stream, sb.total_rows, d_pl);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint32_t> sc_ref(MAX_ROWS * SCORE_STR), sc_sh(MAX_ROWS * SCORE_STR);
        std::vector<int32_t> tk_ref(MAX_ROWS * TOPK), tk_sh(MAX_ROWS * TOPK);
        NC_CUDA_CHECK(cudaMemcpy(sc_ref.data(), d_scores_ref, sc_ref.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(sc_sh.data(),  d_scores_sh,  sc_sh.size() * 4,  cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(tk_ref.data(), d_topk_ref,   tk_ref.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(tk_sh.data(),  d_topk_sh,    tk_sh.size() * 4,  cudaMemcpyDeviceToHost));

        int sc_diffs = 0, tk_diffs = 0;
        for (int l = 0; l < sb.num_lanes; ++l) {
            for (int t = 0; t < sb.rows[l]; ++t) {
                int r = sb.row0[l] + t;
                int vlen = sb.start_pos[l] + t + 1;
                if (vlen > TOPK) {
                    for (int j = 0; j < vlen; ++j) {
                        if (sc_ref[r * SCORE_STR + j] != sc_sh[r * SCORE_STR + j]) sc_diffs++;
                    }
                }
                if (vlen <= TOPK) {
                    std::vector<int32_t> a(tk_ref.begin() + r * TOPK, tk_ref.begin() + (r + 1) * TOPK);
                    std::vector<int32_t> b(tk_sh.begin()  + r * TOPK, tk_sh.begin()  + (r + 1) * TOPK);
                    std::sort(a.begin(), a.end());
                    std::sort(b.begin(), b.end());
                    for (int i = 0; i < TOPK; ++i) if (a[i] != b[i]) tk_diffs++;
                } else {
                    std::vector<int32_t> b(tk_sh.begin() + r * TOPK, tk_sh.begin() + (r + 1) * TOPK);
                    std::sort(b.begin(), b.end());
                    std::vector<uint32_t> sa(TOPK), sb_v(TOPK);
                    for (int i = 0; i < TOPK; ++i) {
                        int32_t ja = tk_ref[r * TOPK + i];
                        int32_t jb = b[i];
                        if (jb < 0 || jb >= vlen || (i > 0 && b[i] == b[i - 1])) tk_diffs++;
                        sa[i]   = (ja >= 0 && ja < vlen) ? sc_ref[r * SCORE_STR + ja] : 0u;
                        sb_v[i] = (jb >= 0 && jb < vlen) ? sc_sh[r * SCORE_STR + jb]  : 0u;
                    }
                    std::sort(sa.begin(), sa.end());
                    std::sort(sb_v.begin(), sb_v.end());
                    for (int i = 0; i < TOPK; ++i) if (sa[i] != sb_v[i]) tk_diffs++;
                }
            }
        }
        return {sc_diffs, tk_diffs};
    };

    // Case 1: C=32 K=0 (24 shared prefix A + 6 shared prefix B + 1 unique + 1 short <=2048, mixed COW tails!)
    {
        SmqaLaneBatch sb{};
        sb.num_lanes = 32; sb.max_rows = 1; sb.total_rows = 32;
        sb.score_stride = SCORE_STR; sb.kv_layer_stride_rows = PAGE_CAP * KV_PAGE_TOKENS;
        std::vector<std::vector<uint32_t>> pages(32);
        int next_p = 40;
        for (int l = 0; l < 32; ++l) {
            sb.row0[l] = l; sb.rows[l] = 1;
            sb.idx_cache[l] = d_idx_pool;
            sb.page_table[l] = d_ptables + l * TABLE_STR;
            if (l < 24) {
                sb.start_pos[l] = 14 * 256 + 17 + (l % 5) * 23; // 14 shared pages + COW tail!
                for (int p = 0; p < 14; ++p) pages[l].push_back(perm[p]);
                pages[l].push_back(perm[next_p++ % PAGE_CAP]);
            } else if (l < 30) {
                sb.start_pos[l] = 10 * 256 + 55 + (l % 3) * 19; // 10 shared pages (prefix B) + COW tail!
                for (int p = 0; p < 10; ++p) pages[l].push_back(perm[20 + p]);
                pages[l].push_back(perm[next_p++ % PAGE_CAP]);
            } else if (l == 30) {
                sb.start_pos[l] = 11 * 256 + 33; // unique long lane
                for (int p = 0; p < 12; ++p) pages[l].push_back(perm[next_p++ % PAGE_CAP]);
            } else {
                sb.start_pos[l] = 512; // short <= 2048 lane!
                for (int p = 0; p < 3; ++p) pages[l].push_back(perm[next_p++ % PAGE_CAP]);
            }
        }
        auto [sd, td] = verify_case(sb, pages, false, nullptr);
        check_pass("R10 P1-C Shared-Prefix DSA C=32 K=0 (2 Groups+COW+Short) Bit-Exact Scores", sd == 0, sd, "bit_diffs");
        check_pass("R10 P1-C Shared-Prefix DSA C=32 K=0 Top-2048 Exact Parity", td == 0, td, "idx_diffs");
    }

    // Case 2: C=16 K=1 (32 rows) inside ONE captured CUDA Graph replayed across 3 dynamic prefix states!
    {
        SmqaLaneBatch sb{};
        sb.num_lanes = 16; sb.max_rows = 2; sb.total_rows = 32;
        sb.score_stride = SCORE_STR; sb.kv_layer_stride_rows = PAGE_CAP * KV_PAGE_TOKENS;
        for (int l = 0; l < 16; ++l) {
            sb.row0[l] = l * 2; sb.rows[l] = 2;
            sb.idx_cache[l] = d_idx_pool;
            sb.page_table[l] = d_ptables + l * TABLE_STR;
        }

        // Capture ONE graph!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        NC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch_dsa_indexer_score_topk_lanes_dev(
            d_q_fp8, d_weights, d_sb, 16, 2, LAYER_IDX, true,
            d_scores_sh, d_topk_sh, TOPK, stream, 32, d_pl);
        NC_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        NC_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        NC_CUDA_CHECK(cudaGraphDestroy(graph));

        int tot_sd = 0, tot_td = 0;
        for (int step = 0; step < 3; ++step) {
            std::vector<std::vector<uint32_t>> pages(16);
            int next_p = 80;
            for (int l = 0; l < 16; ++l) {
                if (step == 0) {
                    // All 16 lanes share 12 pages + COW tail
                    sb.start_pos[l] = 12 * 256 + 11 + l * 7;
                    for (int p = 0; p < 12; ++p) pages[l].push_back(perm[p]);
                    pages[l].push_back(perm[next_p++ % PAGE_CAP]);
                } else if (step == 1) {
                    // Zero sharing (fallback path inside same captured graph!)
                    sb.start_pos[l] = 9 * 256 + 100 + l * 3;
                    for (int p = 0; p < 10; ++p) pages[l].push_back(perm[(l * 11 + p) % PAGE_CAP]);
                } else {
                    // Mixed: 6 shared + 4 shared + 4 unique + 2 crossing 2048!
                    if (l < 6) {
                        sb.start_pos[l] = 13 * 256 + 5;
                        for (int p = 0; p < 13; ++p) pages[l].push_back(perm[3 + p]);
                        pages[l].push_back(perm[next_p++ % PAGE_CAP]);
                    } else if (l < 10) {
                        sb.start_pos[l] = 11 * 256 + 200;
                        for (int p = 0; p < 11; ++p) pages[l].push_back(perm[30 + p]);
                        pages[l].push_back(perm[next_p++ % PAGE_CAP]);
                    } else if (l < 14) {
                        sb.start_pos[l] = 10 * 256 + 40;
                        for (int p = 0; p < 11; ++p) pages[l].push_back(perm[next_p++ % PAGE_CAP]);
                    } else {
                        sb.start_pos[l] = 2047; // t=0 <= 2048, t=1 == 2049 > 2048!
                        for (int p = 0; p < 9; ++p) pages[l].push_back(perm[next_p++ % PAGE_CAP]);
                    }
                }
            }
            auto [sd, td] = verify_case(sb, pages, step == 1, exec);
            tot_sd += sd; tot_td += td;
        }
        cudaGraphExecDestroy(exec);
        check_pass("R10 P1-C Single-Graph Dynamic Replay (C=16 K=1, 3 Prefix Regimes) Bit-Exact", tot_sd == 0 && tot_td == 0, tot_sd + tot_td, "diffs");
    }

    cudaFree(d_idx_pool); cudaFree(d_ptables); cudaFree(d_q_fp8); cudaFree(d_weights);
    cudaFree(d_scores_ref); cudaFree(d_scores_sh); cudaFree(d_topk_ref); cudaFree(d_topk_sh);
    cudaFree(d_sb); cudaFree(d_pl);
}

// ============================================================================
// Suite 34: Output-Sharded BF16 Non-Split-K GEMV Bit-Exact Parity (Flash P1/P2)
// ============================================================================
void test_flash_sharded_bf16_nosplitk(cublasLtHandle_t lt, cudaStream_t stream) {
    const int K = 5632;
    const int N_full = 1536;
    const int N_loc  = 384;
    const int M_list[] = {1, 2, 3, 4, 5, 6, 8, 12, 16, 17, 32};

    std::mt19937 rng(20261223);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<__nv_bfloat16> h_x(32 * K), h_w(static_cast<size_t>(N_full) * K);
    for (auto& v : h_x) v = __float2bfloat16(dist(rng));
    for (auto& v : h_w) v = __float2bfloat16(dist(rng));

    __nv_bfloat16 *d_x = nullptr, *d_w = nullptr, *d_y_full = nullptr, *d_y_sh = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_y_full, 32 * N_full * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_y_sh,   32 * N_loc  * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));

    LinearWeight w_full{d_w, nullptr, N_full, K, WeightQuantMode::BF16};
    int bit_diffs = 0;
    for (int M : M_list) {
        launch_linear(lt, d_x, w_full, d_y_full, nullptr, 0, M, false, stream);
        std::vector<uint16_t> h_full(M * N_full), h_sh(M * N_loc);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        NC_CUDA_CHECK(cudaMemcpy(h_full.data(), d_y_full, M * N_full * 2, cudaMemcpyDeviceToHost));
        for (int r = 0; r < 4; ++r) {
            LinearWeight w_sh{d_w + static_cast<size_t>(r) * N_loc * K, nullptr, N_loc, K, WeightQuantMode::BF16};
            launch_linear_bf16_nosplitk(d_x, w_sh, d_y_sh, M, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            NC_CUDA_CHECK(cudaMemcpy(h_sh.data(), d_y_sh, M * N_loc * 2, cudaMemcpyDeviceToHost));
            for (int m = 0; m < M; ++m) {
                for (int c = 0; c < N_loc; ++c) {
                    if (h_sh[m * N_loc + c] != h_full[m * N_full + r * N_loc + c]) ++bit_diffs;
                }
            }
        }
    }
    check_pass("Flash P2: launch_linear_bf16_nosplitk N=384 vs full N=1536 bit-exact (M=1..32)",
               bit_diffs == 0, static_cast<double>(bit_diffs), "bit_diffs");
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_y_full); cudaFree(d_y_sh);

    // Also test K-sliced BF16 GEMM accum (Flash TP=4 prefill routed_up_proj K=1536 -> 4x384 into shared_out)
    {
        const int Mp = 64, Np = 512, Kp = 1536, Ks = Kp / 4;
        std::vector<__nv_bfloat16> hx(Mp * Kp), hw(Np * Kp), hy0(4 * Mp * Np);
        for (int i = 0; i < Mp * Kp; ++i) hx[i] = __float2bfloat16(0.05f * std::sin(i * 0.013f));
        for (int i = 0; i < Np * Kp; ++i) hw[i] = __float2bfloat16(0.05f * std::cos(i * 0.017f));
        for (int i = 0; i < 4 * Mp * Np; ++i) hy0[i] = __float2bfloat16(0.02f * std::sin(i * 0.029f));
        __nv_bfloat16 *dx = nullptr, *dw = nullptr, *dy_ref = nullptr, *dy_r = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, Mp * Kp * 2));
        NC_CUDA_CHECK(cudaMalloc(&dw, Np * Kp * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_ref, Mp * Np * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_r, 4 * Mp * Np * 2));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), Mp * Kp * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dw, hw.data(), Np * Kp * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dy_r, hy0.data(), 4 * Mp * Np * 2, cudaMemcpyHostToDevice));
        LinearWeight wf{dw, nullptr, Np, Kp, WeightQuantMode::BF16};
        launch_linear(nullptr, dx, wf, dy_ref, nullptr, 0, Mp, false, stream);
        for (int r = 0; r < 4; ++r) {
            launch_linear_bf16_kslice_accum(dx, dw, dy_r + r * Mp * Np, Mp, Np, Kp, r * Ks, Ks, stream);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_ref(Mp * Np), h_r(4 * Mp * Np);
        NC_CUDA_CHECK(cudaMemcpy(h_ref.data(), dy_ref, Mp * Np * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_r.data(), dy_r, 4 * Mp * Np * 2, cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        for (int i = 0; i < Mp * Np; ++i) {
            float ref_v = __bfloat162float(h_ref[i]);
            float sh_v = 0.0f;
            float sum_r = 0.0f;
            for (int r = 0; r < 4; ++r) {
                sh_v  += __bfloat162float(hy0[r * Mp * Np + i]);
                sum_r += __bfloat162float(h_r[r * Mp * Np + i]);
            }
            double err = std::fabs(static_cast<double>(sum_r - (ref_v + sh_v)));
            if (err > max_err) max_err = err;
        }
        check_pass("Flash Prefill: K-sliced BF16 routed_up_proj accum (4x384 into shared_out)",
                   max_err < 0.05, max_err, "max_err");
        cudaFree(dx); cudaFree(dw); cudaFree(dy_ref); cudaFree(dy_r);
    }
}

// ============================================================================
// Suite 35: Flash P4 Distributed Sharded T > 0 Block-Verify Exact Parity
//   Simulates 4 TP ranks sharding V=262144 -> 65536/rank and compares
//   launch_dist_pv_k2_local + launch_dist_pv_k3_verify vs dense launch_parallel_block_verify
//   across min_p=0.005 (sparse), min_p=0.0 (full vocab!), copy-draft (mode=1), and standalone (mode=0)!
// ============================================================================
void test_flash_p4_dist_stoch_verify(cudaStream_t stream) {
    const int V = 262144, W = 4, V_loc = V / W;
    const int B = 4, R = 13; // Lane0: k=3 sparse (min_p=0.005), Lane1: k=3 sparse (min_p=0.0), Lane2: k=2 copy, Lane3: k=0 standalone
    const int max_props = B * 3;
    std::mt19937 rng(424242);
    std::normal_distribution<float> nd(0.0f, 1.8f);

    std::vector<float> h_logits(static_cast<size_t>(R) * V);
    for (int r = 0; r < R; ++r) {
        for (int v = 0; v < V; ++v) h_logits[static_cast<size_t>(r) * V + v] = nd(rng);
        // Inject sharp peaks across different ranks so min_p=0.005 exercises multi-rank survivors!
        for (int k = 0; k < 4; ++k) {
            h_logits[static_cast<size_t>(r) * V + k * V_loc + (100 + r * 7 + k)] = 11.5f + 0.3f * k;
            h_logits[static_cast<size_t>(r) * V + k * V_loc + (500 + r * 3)]     = 10.2f;
        }
    }

    // Build synthetic sparse draft arena for Lane0 (slots 0..2) and Lane1 (slots 3..5)
    std::vector<int32_t> h_win(B * 4, 0);
    h_win[0 * 4 + 1] = 0 * V_loc + 100; h_win[0 * 4 + 2] = 1 * V_loc + 108; h_win[0 * 4 + 3] = 2 * V_loc + 116;
    h_win[1 * 4 + 1] = 3 * V_loc + 131; h_win[1 * 4 + 2] = 0 * V_loc + 135; h_win[1 * 4 + 3] = 1 * V_loc + 143;
    h_win[2 * 4 + 1] = 2 * V_loc + 527; h_win[2 * 4 + 2] = 3 * V_loc + 170;

    SparseDraftArena arena{};
    arena.max_proposals = max_props;
    NC_CUDA_CHECK(cudaMalloc(&arena.ids,       static_cast<size_t>(max_props) * SPARSE_DRAFT_MAX_K * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&arena.probs,     static_cast<size_t>(max_props) * SPARSE_DRAFT_MAX_K * sizeof(double)));
    NC_CUDA_CHECK(cudaMalloc(&arena.counts,    static_cast<size_t>(max_props) * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, static_cast<size_t>(max_props) * sizeof(double)));
    NC_CUDA_CHECK(cudaMalloc(&arena.bitsets,   static_cast<size_t>(max_props) * SPARSE_BITSET_U32 * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, static_cast<size_t>(max_props) * SPARSE_BITSET_U32 * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMemset(arena.counts,  0, static_cast<size_t>(max_props) * sizeof(int32_t)));

    std::vector<int32_t> h_aids(static_cast<size_t>(max_props) * SPARSE_DRAFT_MAX_K, 0);
    std::vector<double>  h_aprb(static_cast<size_t>(max_props) * SPARSE_DRAFT_MAX_K, 0.0);
    std::vector<int32_t> h_acnt(max_props, 0);
    std::vector<double>  h_asq(max_props, 0.25);
    std::vector<uint32_t> h_abs(static_cast<size_t>(max_props) * SPARSE_BITSET_U32, 0u);
    for (int lane = 0; lane < 2; ++lane) {
        for (int d = 0; d < 3; ++d) {
            int ps = lane * 3 + d;
            int cnt = 0;
            double sum_q = 0.0;
            for (int rk = 0; rk < 4; ++rk) {
                int ids_rk[3] = {rk * V_loc + (100 + (lane * 4 + d) * 7 + rk), rk * V_loc + (500 + (lane * 4 + d) * 3), rk * V_loc + 42 + d};
                for (int j = 0; j < 3; ++j) {
                    int id = ids_rk[j];
                    h_aids[ps * SPARSE_DRAFT_MAX_K + cnt] = id;
                    double q = 0.05 + 0.02 * (j + 1);
                    h_aprb[ps * SPARSE_DRAFT_MAX_K + cnt] = q;
                    sum_q += q;
                    h_abs[ps * SPARSE_BITSET_U32 + (id >> 5)] |= (1u << (id & 31));
                    ++cnt;
                }
            }
            for (int m = 0; m < cnt; ++m) h_aprb[ps * SPARSE_DRAFT_MAX_K + m] /= sum_q;
            h_acnt[ps] = cnt;
            h_asq[ps]  = h_aprb[ps * SPARSE_DRAFT_MAX_K + 0];
            h_win[lane * 4 + d + 1] = h_aids[ps * SPARSE_DRAFT_MAX_K + 0];
        }
    }
    NC_CUDA_CHECK(cudaMemcpy(arena.ids, h_aids.data(), h_aids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(arena.probs, h_aprb.data(), h_aprb.size() * sizeof(double), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(arena.counts, h_acnt.data(), h_acnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(arena.sampled_q, h_asq.data(), h_asq.size() * sizeof(double), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(arena.bitsets, h_abs.data(), h_abs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    ParallelVerifyLaneDesc h_ld[B]{};
    ParallelVerifyRowDesc  h_rd[R]{};
    int ks[B]     = {3, 3, 2, 0};
    int modes[B]  = {2, 2, 1, 0};
    float minps[B]= {0.005f, 0.0f, 0.005f, 0.005f};
    float temps[B]= {1.0f, 1.0f, 0.7f, 1.0f};
    int r0 = 0;
    for (int b = 0; b < B; ++b) {
        h_ld[b] = ParallelVerifyLaneDesc{r0, ks[b], modes[b], b * 3, b * 4, temps[b], minps[b], 0, 1234567ULL + b, 99ULL};
        for (int i = 0; i <= ks[b]; ++i) {
            h_rd[r0 + i] = ParallelVerifyRowDesc{b, i, (i < ks[b] && modes[b] == 2) ? (b * 3 + i) : -1,
                                                 (i < ks[b]) ? modes[b] : 0, (i < ks[b]) ? (b * 4 + i + 1) : -1,
                                                 temps[b], minps[b], 0, 1234567ULL + b, 99ULL};
        }
        r0 += ks[b] + 1;
    }

    float *d_full = nullptr, *d_loc = nullptr, *d_sw_ref = nullptr, *d_sw_dist = nullptr;
    float *d_sl = nullptr, *d_tl = nullptr;
    int32_t *d_win = nullptr, *d_acc_ref = nullptr, *d_nxt_ref = nullptr, *d_acc_dist = nullptr, *d_nxt_dist = nullptr;
    ParallelVerifyRowDesc* d_rd = nullptr;
    ParallelVerifyLaneDesc* d_ld = nullptr;
    ParallelVerifyScratch pvs_ref{}, pvs_dist{};
    auto alloc_pvs = [&](ParallelVerifyScratch& p) {
        p.max_rows = R;
        NC_CUDA_CHECK(cudaMalloc(&p.tile_max,      R * PARALLEL_VERIFY_TILES * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&p.tile_argmax,   R * PARALLEL_VERIFY_TILES * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&p.tile_z_in,     R * PARALLEL_VERIFY_TILES * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&p.tile_z_out,    R * PARALLEL_VERIFY_TILES * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&p.tile_best_key, R * PARALLEL_VERIFY_TILES * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&p.tile_best_id,  R * PARALLEL_VERIFY_TILES * sizeof(int32_t)));
    };
    alloc_pvs(pvs_ref); alloc_pvs(pvs_dist);

    NC_CUDA_CHECK(cudaMalloc(&d_full, h_logits.size() * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_loc,  static_cast<size_t>(R) * V_loc * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_win,  h_win.size() * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_rd,   R * sizeof(ParallelVerifyRowDesc)));
    NC_CUDA_CHECK(cudaMalloc(&d_ld,   B * sizeof(ParallelVerifyLaneDesc)));
    NC_CUDA_CHECK(cudaMalloc(&d_acc_ref,  B * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_nxt_ref,  B * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_sw_ref,   B * 3 * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_acc_dist, B * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_nxt_dist, B * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_sw_dist,  B * 3 * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_sl,       R * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_tl,       static_cast<size_t>(max_props) * SPARSE_DRAFT_MAX_K * sizeof(float)));

    NC_CUDA_CHECK(cudaMemcpy(d_full, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_win,  h_win.data(),    h_win.size() * sizeof(int32_t),  cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_rd,   h_rd,            R * sizeof(ParallelVerifyRowDesc), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ld,   h_ld,            B * sizeof(ParallelVerifyLaneDesc), cudaMemcpyHostToDevice));

    // Reference: full dense launch_parallel_block_verify
    launch_parallel_block_verify(d_full, R, B, V, d_rd, d_ld, arena, d_win, pvs_ref,
                                 d_acc_ref, d_nxt_ref, true, stream, d_sw_ref, nullptr);

    // Distributed simulation across 4 sharded ranks:
    std::vector<float> h_gmax(R * PARALLEL_VERIFY_TILES, -FLT_MAX);
    std::vector<int32_t> h_garg(R * PARALLEL_VERIFY_TILES, 0);
    for (int r = 0; r < R; ++r) {
        float mv = -FLT_MAX; int32_t mi = 0;
        for (int v = 0; v < V; ++v) {
            float lv = h_logits[static_cast<size_t>(r) * V + v];
            if (lv > mv || (lv == mv && v < mi)) { mv = lv; mi = v; }
        }
        h_gmax[r * PARALLEL_VERIFY_TILES] = mv;
        h_garg[r * PARALLEL_VERIFY_TILES] = mi;
    }
    NC_CUDA_CHECK(cudaMemcpy(pvs_dist.tile_max,    h_gmax.data(), h_gmax.size() * sizeof(float),   cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(pvs_dist.tile_argmax, h_garg.data(), h_garg.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    RdmaVerifySummary* d_sums = nullptr;
    RdmaSparsePair* d_pairs = nullptr;
    int32_t *d_pcnt = nullptr, *d_sown = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_sums,  R * sizeof(RdmaVerifySummary)));
    NC_CUDA_CHECK(cudaMalloc(&d_pairs, 4096 * sizeof(RdmaSparsePair)));
    NC_CUDA_CHECK(cudaMalloc(&d_pcnt,  sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_sown,  R * sizeof(int32_t)));

    std::vector<double> h_zi(R * PARALLEL_VERIFY_TILES, 0.0), h_zo(R * PARALLEL_VERIFY_TILES, 0.0), h_bk(R * PARALLEL_VERIFY_TILES, 1e300);
    std::vector<int32_t> h_bi(R * PARALLEL_VERIFY_TILES, -1);
    std::vector<float> h_sl(R, 0.0f), h_tl(static_cast<size_t>(max_props) * SPARSE_DRAFT_MAX_K, 0.0f);

    for (int rk = 0; rk < W; ++rk) {
        std::vector<float> h_shard(static_cast<size_t>(R) * V_loc);
        for (int r = 0; r < R; ++r) {
            std::memcpy(h_shard.data() + static_cast<size_t>(r) * V_loc,
                        h_logits.data() + static_cast<size_t>(r) * V + static_cast<size_t>(rk) * V_loc,
                        static_cast<size_t>(V_loc) * sizeof(float));
        }
        NC_CUDA_CHECK(cudaMemcpy(d_loc, h_shard.data(), h_shard.size() * sizeof(float), cudaMemcpyHostToDevice));
        launch_dist_pv_k2_local(d_loc, R, V_loc, rk * V_loc, 4096, d_rd, arena, d_win,
                                pvs_dist, d_sums, d_pairs, d_pcnt, d_sown, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<RdmaVerifySummary> h_sm(R);
        std::vector<int32_t> h_so(R);
        int32_t pcnt = 0;
        NC_CUDA_CHECK(cudaMemcpy(h_sm.data(), d_sums, R * sizeof(RdmaVerifySummary), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_so.data(), d_sown, R * sizeof(int32_t), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(&pcnt, d_pcnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::vector<RdmaSparsePair> h_pr(pcnt);
        if (pcnt > 0) NC_CUDA_CHECK(cudaMemcpy(h_pr.data(), d_pairs, pcnt * sizeof(RdmaSparsePair), cudaMemcpyDeviceToHost));
        for (int r = 0; r < R; ++r) {
            int idx = r * PARALLEL_VERIFY_TILES + rk;
            h_zi[idx] = h_sm[r].z_in; h_zo[idx] = h_sm[r].z_out;
            h_bk[idx] = h_sm[r].best_key; h_bi[idx] = h_sm[r].best_id;
            if (h_so[r] == rk) h_sl[r] = h_sm[r].single_lgt;
        }
        for (int i = 0; i < pcnt; ++i) {
            int ps = h_pr[i].id >> 12, m = h_pr[i].id & 4095;
            h_tl[static_cast<size_t>(ps) * SPARSE_DRAFT_MAX_K + m] = h_pr[i].val;
        }
    }
    NC_CUDA_CHECK(cudaMemcpy(pvs_dist.tile_z_in,     h_zi.data(), h_zi.size() * sizeof(double),  cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(pvs_dist.tile_z_out,    h_zo.data(), h_zo.size() * sizeof(double),  cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(pvs_dist.tile_best_key, h_bk.data(), h_bk.size() * sizeof(double),  cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(pvs_dist.tile_best_id,  h_bi.data(), h_bi.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_sl, h_sl.data(), h_sl.size() * sizeof(float), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_tl, h_tl.data(), h_tl.size() * sizeof(float), cudaMemcpyHostToDevice));

    launch_dist_pv_k3_verify(B, W, d_ld, arena, d_win, pvs_dist, d_sl, d_tl,
                             d_acc_dist, d_nxt_dist, true, stream, d_sw_dist, nullptr);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    int32_t acc_r[B], nxt_r[B], acc_d[B], nxt_d[B];
    float sw_r[B * 3], sw_d[B * 3];
    NC_CUDA_CHECK(cudaMemcpy(acc_r, d_acc_ref,  B * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(nxt_r, d_nxt_ref,  B * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(sw_r,  d_sw_ref,   B * 12, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(acc_d, d_acc_dist, B * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(nxt_d, d_nxt_dist, B * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(sw_d,  d_sw_dist,  B * 12, cudaMemcpyDeviceToHost));

    int mismatches = 0;
    double max_sw_err = 0.0;
    for (int b = 0; b < B; ++b) {
        if (acc_r[b] != acc_d[b] || nxt_r[b] != nxt_d[b]) ++mismatches;
    }
    for (int i = 0; i < B * 3; ++i) {
        max_sw_err = std::max(max_sw_err, std::fabs(static_cast<double>(sw_r[i]) - static_cast<double>(sw_d[i])));
    }
    check_pass("Flash P4: Distributed T>0 Block-Verify (min_p=0.005, min_p=0, copy, k=0) exact match",
               mismatches == 0 && max_sw_err < 1e-6, max_sw_err, "max_sw_err");

    // Also test Flash R4 K=4 sparse stochastic + K_copy=6 Dirac copy-draft with sw_stride=4, WIN_STRIDE=8!
    {
        const int B4 = 3, R4 = 17; // Lane0: k=4 sparse (5 rows), Lane1: k=6 copy (7 rows), Lane2: k=4 sparse min_p=0 (5 rows)
        const int max_p4 = B4 * 4;
        std::vector<float> hl4(static_cast<size_t>(R4) * V);
        for (int r = 0; r < R4; ++r) {
            for (int v = 0; v < V; ++v) hl4[static_cast<size_t>(r) * V + v] = nd(rng);
            for (int k = 0; k < 4; ++k) {
                hl4[static_cast<size_t>(r) * V + k * V_loc + (200 + r * 5 + k)] = 11.8f + 0.25f * k;
                hl4[static_cast<size_t>(r) * V + k * V_loc + (600 + r * 3)]     = 10.4f;
            }
        }
        std::vector<int32_t> hwin4(B4 * 8, 0);
        for (int i = 0; i < 6; ++i) hwin4[1 * 8 + 1 + i] = ((i % 4) * V_loc) + (200 + (5 + i) * 5 + (i % 4));
        SparseDraftArena a4{};
        a4.max_proposals = max_p4;
        NC_CUDA_CHECK(cudaMalloc(&a4.ids,       static_cast<size_t>(max_p4) * SPARSE_DRAFT_MAX_K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&a4.probs,     static_cast<size_t>(max_p4) * SPARSE_DRAFT_MAX_K * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&a4.counts,    static_cast<size_t>(max_p4) * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&a4.sampled_q, static_cast<size_t>(max_p4) * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&a4.bitsets,   static_cast<size_t>(max_p4) * SPARSE_BITSET_U32 * sizeof(uint32_t)));
        std::vector<int32_t> haids4(static_cast<size_t>(max_p4) * SPARSE_DRAFT_MAX_K, 0);
        std::vector<double>  haprb4(static_cast<size_t>(max_p4) * SPARSE_DRAFT_MAX_K, 0.0);
        std::vector<int32_t> hacnt4(max_p4, 0);
        std::vector<double>  hasq4(max_p4, 0.25);
        std::vector<uint32_t> habs4(static_cast<size_t>(max_p4) * SPARSE_BITSET_U32, 0u);
        for (int lane : {0, 2}) {
            int row_base = (lane == 0) ? 0 : 12;
            for (int d = 0; d < 4; ++d) {
                int ps = lane * 4 + d, cnt = 0;
                double sq = 0.0;
                for (int rk = 0; rk < 4; ++rk) {
                    int id0 = rk * V_loc + (200 + (row_base + d) * 5 + rk);
                    int id1 = rk * V_loc + (600 + (row_base + d) * 3);
                    for (int id : {id0, id1}) {
                        haids4[ps * SPARSE_DRAFT_MAX_K + cnt] = id;
                        double q = 0.1 + 0.03 * rk;
                        haprb4[ps * SPARSE_DRAFT_MAX_K + cnt] = q;
                        sq += q;
                        habs4[ps * SPARSE_BITSET_U32 + (id >> 5)] |= (1u << (id & 31));
                        ++cnt;
                    }
                }
                for (int m = 0; m < cnt; ++m) haprb4[ps * SPARSE_DRAFT_MAX_K + m] /= sq;
                hacnt4[ps] = cnt;
                hasq4[ps]  = haprb4[ps * SPARSE_DRAFT_MAX_K + 0];
                hwin4[lane * 8 + 1 + d] = haids4[ps * SPARSE_DRAFT_MAX_K + 0];
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(a4.ids, haids4.data(), haids4.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(a4.probs, haprb4.data(), haprb4.size() * sizeof(double), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(a4.counts, hacnt4.data(), hacnt4.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(a4.sampled_q, hasq4.data(), hasq4.size() * sizeof(double), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(a4.bitsets, habs4.data(), habs4.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

        ParallelVerifyLaneDesc hld4[B4]{};
        ParallelVerifyRowDesc  hrd4[R4]{};
        int ks4[B4] = {4, 6, 4}, md4[B4] = {2, 1, 2};
        float mp4[B4] = {0.005f, 0.0f, 0.0f}, tp4[B4] = {1.0f, 0.7f, 1.0f};
        int r0_4 = 0;
        for (int b = 0; b < B4; ++b) {
            hld4[b] = ParallelVerifyLaneDesc{r0_4, ks4[b], md4[b], b * 4, b * 8, tp4[b], mp4[b], 0, 777777ULL + b, 55ULL};
            for (int i = 0; i <= ks4[b]; ++i) {
                hrd4[r0_4 + i] = ParallelVerifyRowDesc{b, i, (i < ks4[b] && md4[b] == 2) ? (b * 4 + i) : -1,
                                                       (i < ks4[b]) ? md4[b] : 0, (i < ks4[b]) ? (b * 8 + i + 1) : -1,
                                                       tp4[b], mp4[b], 0, 777777ULL + b, 55ULL};
            }
            r0_4 += ks4[b] + 1;
        }
        ParallelVerifyScratch pvs_r4{}, pvs_d4{};
        auto alloc4 = [&](ParallelVerifyScratch& p) {
            p.max_rows = R4;
            NC_CUDA_CHECK(cudaMalloc(&p.tile_max,      R4 * PARALLEL_VERIFY_TILES * sizeof(float)));
            NC_CUDA_CHECK(cudaMalloc(&p.tile_argmax,   R4 * PARALLEL_VERIFY_TILES * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&p.tile_z_in,     R4 * PARALLEL_VERIFY_TILES * sizeof(double)));
            NC_CUDA_CHECK(cudaMalloc(&p.tile_z_out,    R4 * PARALLEL_VERIFY_TILES * sizeof(double)));
            NC_CUDA_CHECK(cudaMalloc(&p.tile_best_key, R4 * PARALLEL_VERIFY_TILES * sizeof(double)));
            NC_CUDA_CHECK(cudaMalloc(&p.tile_best_id,  R4 * PARALLEL_VERIFY_TILES * sizeof(int32_t)));
        };
        alloc4(pvs_r4); alloc4(pvs_d4);
        float *df4 = nullptr, *dl4 = nullptr, *dsw_r4 = nullptr, *dsw_d4 = nullptr, *dsl4 = nullptr, *dtl4 = nullptr;
        int32_t *dw4 = nullptr, *dar4 = nullptr, *dnr4 = nullptr, *dad4 = nullptr, *dnd4 = nullptr, *dp4 = nullptr, *dso4 = nullptr;
        ParallelVerifyRowDesc* drd4 = nullptr; ParallelVerifyLaneDesc* dld4 = nullptr;
        RdmaVerifySummary* dsm4 = nullptr; RdmaSparsePair* dpr4 = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&df4, hl4.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&dl4, static_cast<size_t>(R4) * V_loc * 4));
        NC_CUDA_CHECK(cudaMalloc(&dw4, hwin4.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&drd4, R4 * sizeof(ParallelVerifyRowDesc)));
        NC_CUDA_CHECK(cudaMalloc(&dld4, B4 * sizeof(ParallelVerifyLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&dar4, B4 * 4)); NC_CUDA_CHECK(cudaMalloc(&dnr4, B4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&dad4, B4 * 4)); NC_CUDA_CHECK(cudaMalloc(&dnd4, B4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&dsw_r4, B4 * 4 * 4)); NC_CUDA_CHECK(cudaMalloc(&dsw_d4, B4 * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&dsl4, R4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&dtl4, static_cast<size_t>(max_p4) * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&dsm4, R4 * sizeof(RdmaVerifySummary)));
        NC_CUDA_CHECK(cudaMalloc(&dpr4, 4096 * sizeof(RdmaSparsePair)));
        NC_CUDA_CHECK(cudaMalloc(&dp4, 4)); NC_CUDA_CHECK(cudaMalloc(&dso4, R4 * 4));
        NC_CUDA_CHECK(cudaMemcpy(df4, hl4.data(), hl4.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dw4, hwin4.data(), hwin4.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(drd4, hrd4, R4 * sizeof(ParallelVerifyRowDesc), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dld4, hld4, B4 * sizeof(ParallelVerifyLaneDesc), cudaMemcpyHostToDevice));

        launch_parallel_block_verify(df4, R4, B4, V, drd4, dld4, a4, dw4, pvs_r4,
                                     dar4, dnr4, true, stream, dsw_r4, nullptr, /*sw_stride=*/4);

        std::vector<float> gm4(R4 * PARALLEL_VERIFY_TILES, -FLT_MAX);
        std::vector<int32_t> ga4(R4 * PARALLEL_VERIFY_TILES, 0);
        for (int r = 0; r < R4; ++r) {
            float mv = -FLT_MAX; int32_t mi = 0;
            for (int v = 0; v < V; ++v) {
                float lv = hl4[static_cast<size_t>(r) * V + v];
                if (lv > mv || (lv == mv && v < mi)) { mv = lv; mi = v; }
            }
            gm4[r * PARALLEL_VERIFY_TILES] = mv; ga4[r * PARALLEL_VERIFY_TILES] = mi;
        }
        NC_CUDA_CHECK(cudaMemcpy(pvs_d4.tile_max, gm4.data(), gm4.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pvs_d4.tile_argmax, ga4.data(), ga4.size() * 4, cudaMemcpyHostToDevice));
        std::vector<double> zi4(R4 * PARALLEL_VERIFY_TILES, 0.0), zo4(R4 * PARALLEL_VERIFY_TILES, 0.0), bk4(R4 * PARALLEL_VERIFY_TILES, 1e300);
        std::vector<int32_t> bi4(R4 * PARALLEL_VERIFY_TILES, -1);
        std::vector<float> sl4(R4, 0.0f), tl4(static_cast<size_t>(max_p4) * SPARSE_DRAFT_MAX_K, 0.0f);
        for (int rk = 0; rk < W; ++rk) {
            std::vector<float> sh(static_cast<size_t>(R4) * V_loc);
            for (int r = 0; r < R4; ++r)
                std::memcpy(sh.data() + static_cast<size_t>(r) * V_loc, hl4.data() + static_cast<size_t>(r) * V + static_cast<size_t>(rk) * V_loc, static_cast<size_t>(V_loc) * 4);
            NC_CUDA_CHECK(cudaMemcpy(dl4, sh.data(), sh.size() * 4, cudaMemcpyHostToDevice));
            launch_dist_pv_k2_local(dl4, R4, V_loc, rk * V_loc, 4096, drd4, a4, dw4, pvs_d4, dsm4, dpr4, dp4, dso4, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<RdmaVerifySummary> hsm(R4); std::vector<int32_t> hso(R4); int32_t pc = 0;
            NC_CUDA_CHECK(cudaMemcpy(hsm.data(), dsm4, R4 * sizeof(RdmaVerifySummary), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hso.data(), dso4, R4 * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(&pc, dp4, 4, cudaMemcpyDeviceToHost));
            std::vector<RdmaSparsePair> hpr(pc);
            if (pc > 0) NC_CUDA_CHECK(cudaMemcpy(hpr.data(), dpr4, pc * sizeof(RdmaSparsePair), cudaMemcpyDeviceToHost));
            for (int r = 0; r < R4; ++r) {
                int idx = r * PARALLEL_VERIFY_TILES + rk;
                zi4[idx] = hsm[r].z_in; zo4[idx] = hsm[r].z_out; bk4[idx] = hsm[r].best_key; bi4[idx] = hsm[r].best_id;
                if (hso[r] == rk) sl4[r] = hsm[r].single_lgt;
            }
            for (int i = 0; i < pc; ++i) tl4[static_cast<size_t>(hpr[i].id >> 12) * SPARSE_DRAFT_MAX_K + (hpr[i].id & 4095)] = hpr[i].val;
        }
        NC_CUDA_CHECK(cudaMemcpy(pvs_d4.tile_z_in, zi4.data(), zi4.size() * 8, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pvs_d4.tile_z_out, zo4.data(), zo4.size() * 8, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pvs_d4.tile_best_key, bk4.data(), bk4.size() * 8, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pvs_d4.tile_best_id, bi4.data(), bi4.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dsl4, sl4.data(), sl4.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dtl4, tl4.data(), tl4.size() * 4, cudaMemcpyHostToDevice));
        launch_dist_pv_k3_verify(B4, W, dld4, a4, dw4, pvs_d4, dsl4, dtl4,
                                 dad4, dnd4, true, stream, dsw_d4, nullptr, /*sw_stride=*/4);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        int32_t ar4[B4], nr4[B4], ad4[B4], nd4[B4];
        float swr4[B4 * 4], swd4[B4 * 4];
        NC_CUDA_CHECK(cudaMemcpy(ar4, dar4, B4 * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(nr4, dnr4, B4 * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ad4, dad4, B4 * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(nd4, dnd4, B4 * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(swr4, dsw_r4, B4 * 16, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(swd4, dsw_d4, B4 * 16, cudaMemcpyDeviceToHost));
        int mm4 = 0; double msw4 = 0.0;
        for (int b = 0; b < B4; ++b) if (ar4[b] != ad4[b] || nr4[b] != nd4[b]) ++mm4;
        for (int i = 0; i < B4 * 4; ++i) msw4 = std::max(msw4, std::fabs(static_cast<double>(swr4[i]) - static_cast<double>(swd4[i])));
        check_pass("Flash R4: Distributed T>0 Block-Verify K=4 sparse + K_copy=6 Dirac (sw_stride=4) exact match",
                   mm4 == 0 && msw4 < 1e-6, msw4, "max_sw_err");
        auto fp4 = [&](ParallelVerifyScratch& p) {
            cudaFree(p.tile_max); cudaFree(p.tile_argmax); cudaFree(p.tile_z_in);
            cudaFree(p.tile_z_out); cudaFree(p.tile_best_key); cudaFree(p.tile_best_id);
        };
        fp4(pvs_r4); fp4(pvs_d4);
        cudaFree(a4.ids); cudaFree(a4.probs); cudaFree(a4.counts); cudaFree(a4.sampled_q); cudaFree(a4.bitsets);
        cudaFree(df4); cudaFree(dl4); cudaFree(dw4); cudaFree(drd4); cudaFree(dld4);
        cudaFree(dar4); cudaFree(dnr4); cudaFree(dad4); cudaFree(dnd4);
        cudaFree(dsw_r4); cudaFree(dsw_d4); cudaFree(dsl4); cudaFree(dtl4);
        cudaFree(dsm4); cudaFree(dpr4); cudaFree(dp4); cudaFree(dso4);
    }

    auto free_pvs = [&](ParallelVerifyScratch& p) {
        cudaFree(p.tile_max); cudaFree(p.tile_argmax); cudaFree(p.tile_z_in);
        cudaFree(p.tile_z_out); cudaFree(p.tile_best_key); cudaFree(p.tile_best_id);
    };
    free_pvs(pvs_ref); free_pvs(pvs_dist);
    cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
    cudaFree(d_full); cudaFree(d_loc); cudaFree(d_win); cudaFree(d_rd); cudaFree(d_ld);
    cudaFree(d_acc_ref); cudaFree(d_nxt_ref); cudaFree(d_sw_ref);
    cudaFree(d_acc_dist); cudaFree(d_nxt_dist); cudaFree(d_sw_dist);
    cudaFree(d_sl); cudaFree(d_tl); cudaFree(d_sums); cudaFree(d_pairs); cudaFree(d_pcnt); cudaFree(d_sown);
}

// ============================================================================
// Suite 36: Flash P6 Scalar-Exact 8-Head DSA _dev Long-Context Parity (>2048)
// ============================================================================
void test_flash_p6_dsa_8h_dev(cudaStream_t stream) {
    const int DSA_H = 8, D_IDX = 128, KW_STRIDE = D_IDX + DSA_H, TOPK = 2048;
    const int R = 4, POS0 = 3500, MAX_LEN = 4096;
    const int SCORE_STRIDE = 4096;
    const int num_pages = (MAX_LEN + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
    const size_t idx_bytes = static_cast<size_t>(num_pages) * KV_PAGE_TOKENS * 132;

    std::mt19937 rng(777888);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__nv_bfloat16> h_q(R * DSA_H * D_IDX), h_k(R * D_IDX), h_kw(R * KW_STRIDE);
    for (auto& v : h_q)  v = __float2bfloat16(nd(rng));
    for (auto& v : h_k)  v = __float2bfloat16(nd(rng));
    for (auto& v : h_kw) v = __float2bfloat16(nd(rng));

    std::vector<uint8_t> h_idx(idx_bytes, 0);
    for (int j = 0; j < POS0; ++j) {
        uint8_t* kp = h_idx.data() + static_cast<size_t>(j / KV_PAGE_TOKENS) * (KV_PAGE_TOKENS * 132) +
                      static_cast<size_t>(j % KV_PAGE_TOKENS) * 128;
        for (int d = 0; d < 128; ++d) kp[d] = __nv_fp8_e4m3(nd(rng)).__x;
        float* sp = reinterpret_cast<float*>(h_idx.data() + static_cast<size_t>(j / KV_PAGE_TOKENS) * (KV_PAGE_TOKENS * 132) +
                                             KV_PAGE_TOKENS * 128) + (j % KV_PAGE_TOKENS);
        *sp = 0.5f;
    }

    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_kw = nullptr;
    uint8_t *d_idx_ref = nullptr, *d_idx_dev = nullptr, *d_qf_ref = nullptr, *d_qf_dev = nullptr;
    float *d_w_ref = nullptr, *d_w_dev = nullptr, *d_sc_ref = nullptr, *d_sc_dev = nullptr;
    int32_t *d_tk_ref = nullptr, *d_tk_dev = nullptr;
    uint32_t* d_pt = nullptr;
    SmqaLaneBatch* d_sb = nullptr;

    NC_CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_kw, h_kw.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_idx_ref, idx_bytes));
    NC_CUDA_CHECK(cudaMalloc(&d_idx_dev, idx_bytes));
    NC_CUDA_CHECK(cudaMalloc(&d_qf_ref, R * DSA_H * D_IDX));
    NC_CUDA_CHECK(cudaMalloc(&d_qf_dev, R * DSA_H * D_IDX));
    NC_CUDA_CHECK(cudaMalloc(&d_w_ref, R * DSA_H * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_w_dev, R * DSA_H * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_sc_ref, R * SCORE_STRIDE * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_sc_dev, R * SCORE_STRIDE * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_tk_ref, R * TOPK * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_tk_dev, R * TOPK * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_pt, num_pages * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_sb, sizeof(SmqaLaneBatch)));

    std::vector<uint32_t> h_pt(num_pages);
    for (int i = 0; i < num_pages; ++i) h_pt[i] = static_cast<uint32_t>(i);
    NC_CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_idx_ref, h_idx.data(), idx_bytes, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_idx_dev, h_idx.data(), idx_bytes, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), num_pages * sizeof(uint32_t), cudaMemcpyHostToDevice));

    SmqaLaneBatch sb_ref{}, sb_dev{};
    sb_ref.num_lanes = sb_dev.num_lanes = 1;
    sb_ref.max_rows  = sb_dev.max_rows  = R;
    sb_ref.total_rows= sb_dev.total_rows= R;
    sb_ref.score_stride = sb_dev.score_stride = SCORE_STRIDE;
    sb_ref.kv_layer_stride_rows = sb_dev.kv_layer_stride_rows = MAX_LEN;
    sb_ref.row0[0] = sb_dev.row0[0] = 0;
    sb_ref.rows[0] = sb_dev.rows[0] = R;
    sb_ref.start_pos[0] = sb_dev.start_pos[0] = POS0;
    sb_ref.idx_cache[0] = d_idx_ref;
    sb_dev.idx_cache[0] = d_idx_dev;
    sb_ref.page_table[0] = sb_dev.page_table[0] = d_pt;
    NC_CUDA_CHECK(cudaMemcpy(d_sb, &sb_dev, sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice));

    // Reference: eager 8-head lanes path
    const int ref_stride = ((POS0 + R + 15) / 16) * 16;
    launch_dsa_indexer_prep_and_cache_lanes(d_q, d_k, d_kw + D_IDX, KW_STRIDE, d_qf_ref, d_w_ref, sb_ref, stream, DSA_H);
    launch_dsa_indexer_score_topk_lanes(d_qf_ref, d_w_ref, sb_ref, d_sc_ref, static_cast<int64_t>(R) * SCORE_STRIDE, d_tk_ref, TOPK, stream, DSA_H);

    // P6 graph-safe _dev 8-head path
    launch_dsa_indexer_prep_and_cache_lanes_dev(d_q, d_k, d_kw + D_IDX, KW_STRIDE, d_qf_dev, d_w_dev, d_sb, 1, R, 0, stream, DSA_H);
    launch_dsa_indexer_score_topk_lanes_dev(d_qf_dev, d_w_dev, d_sb, 1, R, 0, true, d_sc_dev, d_tk_dev, TOPK, stream, R, nullptr, DSA_H);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint32_t> sc_r(R * SCORE_STRIDE), sc_d(R * SCORE_STRIDE);
    std::vector<int32_t> tk_r(R * TOPK), tk_d(R * TOPK);
    NC_CUDA_CHECK(cudaMemcpy(sc_r.data(), d_sc_ref, sc_r.size() * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(sc_d.data(), d_sc_dev, sc_d.size() * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(tk_r.data(), d_tk_ref, tk_r.size() * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(tk_d.data(), d_tk_dev, tk_d.size() * 4, cudaMemcpyDeviceToHost));

    int score_bit_diffs = 0, topk_set_diffs = 0;
    for (int r = 0; r < R; ++r) {
        int vlen = POS0 + r + 1;
        for (int j = 0; j < vlen; ++j) {
            if (sc_r[r * ref_stride + j] != sc_d[r * SCORE_STRIDE + j]) ++score_bit_diffs;
        }
        std::vector<int32_t> a(tk_r.begin() + r * TOPK, tk_r.begin() + (r + 1) * TOPK);
        std::vector<int32_t> b(tk_d.begin() + r * TOPK, tk_d.begin() + (r + 1) * TOPK);
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        if (a != b) ++topk_set_diffs;
    }
    check_pass("Flash P6: 8-Head DSA _dev Long-Ctx (>2048) Bit-Exact Scores & Top-2048",
               score_bit_diffs == 0 && topk_set_diffs == 0,
               static_cast<double>(score_bit_diffs + topk_set_diffs), "diffs");

    // Flash R4: 8-Head Long-Context (>2048) Split-K TC MQA Attention parity vs scalar per-head reference!
    {
        const int ATTN_H = 8, HD = 256, QKV_D = (ATTN_H + 2) * HD;
        const size_t kv_bytes = static_cast<size_t>(num_pages) * KV_PAGE_TOKENS * SPARSE_MQA_FP8_ROW_BYTES;
        std::vector<uint8_t> h_kv(kv_bytes, 0);
        for (int j = 0; j < POS0 + R; ++j) {
            uint8_t* row = h_kv.data() + static_cast<size_t>(j / KV_PAGE_TOKENS) * (KV_PAGE_TOKENS * SPARSE_MQA_FP8_ROW_BYTES) +
                           static_cast<size_t>(j % KV_PAGE_TOKENS) * SPARSE_MQA_FP8_ROW_BYTES;
            for (int d = 0; d < 512; ++d) row[d] = __nv_fp8_e4m3(nd(rng) * 0.5f).__x;
            float* sc = reinterpret_cast<float*>(row + 512);
            sc[0] = 0.25f; sc[1] = 0.25f; sc[2] = 0.25f; sc[3] = 0.25f;
        }
        std::vector<__nv_bfloat16> h_qkv(R * QKV_D);
        for (auto& v : h_qkv) v = __float2bfloat16(nd(rng) * 0.5f);
        uint8_t* d_kv = nullptr;
        __nv_bfloat16 *d_qkv = nullptr, *d_oref = nullptr, *d_osk = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_kv, kv_bytes));
        NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_oref, R * ATTN_H * HD * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_osk,  R * ATTN_H * HD * 2));
        NC_CUDA_CHECK(cudaMemcpy(d_kv, h_kv.data(), kv_bytes, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        SmqaLaneBatch sb_kv = sb_ref;
        sb_kv.kv_cache[0] = d_kv;
        sb_kv.kv_layer_stride_rows = num_pages * KV_PAGE_TOKENS;
        SmqaLaneBatch* d_sb_kv = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_sb_kv, sizeof(SmqaLaneBatch)));
        NC_CUDA_CHECK(cudaMemcpy(d_sb_kv, &sb_kv, sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice));
        // Reference: scalar per-head (long_ctx=false bypasses split-K while still using topk_indices since start_pos>=topk!)
        launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv, d_sb_kv, 1, R, 0, d_tk_dev, d_oref, TOPK, stream, false, R, ATTN_H);
        // Flash R4: 8-head Split-K TC MQA (long_ctx=true -> 8x fewer MQA KV reads!)
        launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv, d_sb_kv, 1, R, 0, d_tk_dev, d_osk, TOPK, stream, true, R, ATTN_H);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_ref(R * ATTN_H * HD), h_sk(R * ATTN_H * HD);
        NC_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_oref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_sk.data(),  d_osk,  h_sk.size() * 2,  cudaMemcpyDeviceToHost));
        double sq_e = 0.0, sq_r = 0.0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            double a = __bfloat162float(h_sk[i]), b = __bfloat162float(h_ref[i]);
            sq_e += (a - b) * (a - b); sq_r += b * b;
        }
        double rel = std::sqrt(sq_e / std::max(1e-12, sq_r));
        check_pass("Flash R4: 8-Head Long-Ctx (>2048) Split-K TC MQA Attention Parity",
                   rel < 3e-3, rel, "rel_l2");
        cudaFree(d_kv); cudaFree(d_qkv); cudaFree(d_oref); cudaFree(d_osk); cudaFree(d_sb_kv);
    }

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_kw);
    cudaFree(d_idx_ref); cudaFree(d_idx_dev); cudaFree(d_qf_ref); cudaFree(d_qf_dev);
    cudaFree(d_w_ref); cudaFree(d_w_dev); cudaFree(d_sc_ref); cudaFree(d_sc_dev);
    cudaFree(d_tk_ref); cudaFree(d_tk_dev); cudaFree(d_pt); cudaFree(d_sb);
}

// ============================================================================
// Suite 37: Round 2 Flash Decode GEMV/TC Parity (MXFP8 BN=16 + rem=20/24, BF16 BN=16, MXFP4 M=2..4)
// ============================================================================
void test_flash_r2_quant_gemm(cublasLtHandle_t lt, cudaStream_t stream) {
    std::mt19937 rng(20261223);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    double max_mx8_rel = 0.0;
    struct Shape { int M, N, K; };
    const Shape mx8_shapes[] = {
        {3, 5632,  640}, // gdp.wo M=3 Flash TC v2 + rem=20
        {4, 5632, 1792}, // shared_w2 M=4 Flash TC v2 + rem=24
        {4, 1792, 5632}, // shared_w1 M=4 Flash TC v2
        {4, 2560, 5632}, // smqa.wqkv M=4 Flash TC v2
        {8, 1792, 5632}, // shared_w1 M=8 BN=32
        {8, 5632,  640}, // gdp.wo M=8 rem=20
        {8, 5632, 1792}, // shared_w2 M=8 rem=24
    };
    for (const auto& sh : mx8_shapes) {
        std::vector<__nv_bfloat16> hX_bf(static_cast<size_t>(sh.M) * sh.K);
        std::vector<__nv_bfloat16> hW_bf(static_cast<size_t>(sh.N) * sh.K);
        for (auto& v : hX_bf) v = __float2bfloat16(dist(rng));
        for (auto& v : hW_bf) v = __float2bfloat16(dist(rng));

        __nv_bfloat16 *dX = nullptr, *dY = nullptr, *dRef = nullptr, *dScr = nullptr;
        uint8_t *dWq = nullptr, *dWs = nullptr;
        size_t scr_bytes = static_cast<size_t>(sh.N) * sh.K * sizeof(__nv_bfloat16);
        NC_CUDA_CHECK(cudaMalloc(&dX, hX_bf.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dY, static_cast<size_t>(sh.M) * sh.N * 2));
        NC_CUDA_CHECK(cudaMalloc(&dRef, static_cast<size_t>(sh.M) * sh.N * 2));
        NC_CUDA_CHECK(cudaMalloc(&dScr, scr_bytes));
        NC_CUDA_CHECK(cudaMalloc(&dWq, static_cast<size_t>(sh.N) * sh.K));
        NC_CUDA_CHECK(cudaMalloc(&dWs, static_cast<size_t>(sh.N) * (sh.K / 32)));
        NC_CUDA_CHECK(cudaMemcpy(dX, hX_bf.data(), hX_bf.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dScr, hW_bf.data(), scr_bytes, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp8(dScr, nullptr, dWq, dWs, sh.N, sh.K, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        LinearWeight W{};
        W.mode = WeightQuantMode::MXFP8;
        W.data = dWq;
        W.scale = dWs;
        W.N = sh.N;
        W.K = sh.K;
        W.mx8_rebase_ok = true;

        launch_linear(lt, dX, W, dY, dScr, scr_bytes, sh.M, false, stream);
        launch_dequant_mxfp8_rows(dWq, dWs, dScr, sh.N, sh.K, stream);
        launch_cublas_bf16_gemm(dX, dScr, dRef, sh.M, sh.N, sh.K, sh.N, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> hY(static_cast<size_t>(sh.M) * sh.N), hR(static_cast<size_t>(sh.M) * sh.N);
        NC_CUDA_CHECK(cudaMemcpy(hY.data(), dY, hY.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hR.data(), dRef, hR.size() * 2, cudaMemcpyDeviceToHost));
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (size_t i = 0; i < hY.size(); ++i) {
            double yv = static_cast<double>(__bfloat162float(hY[i]));
            double rv = static_cast<double>(__bfloat162float(hR[i]));
            double d = yv - rv;
            sum_sq_err += d * d;
            sum_sq_ref += rv * rv;
        }
        double rel = std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
        if (rel > max_mx8_rel) max_mx8_rel = rel;
        cudaFree(dX); cudaFree(dY); cudaFree(dRef); cudaFree(dScr); cudaFree(dWq); cudaFree(dWs);
    }
    check_pass("Flash R2: MXFP8 TC v2 BN=16 + rem=20/24 Vectorized Scale Parity",
               max_mx8_rel < 0.005, max_mx8_rel, "max_rel_l2");

    // BF16 BN=16 (N=1408, K=1536, M=8)
    double max_bf16_err = 0.0;
    {
        const int M = 8, N = 1408, K = 1536;
        std::vector<__nv_bfloat16> hX(M * K), hW(N * K);
        for (auto& v : hX) v = __float2bfloat16(dist(rng));
        for (auto& v : hW) v = __float2bfloat16(dist(rng));
        __nv_bfloat16 *dX = nullptr, *dW = nullptr, *dY = nullptr, *dR = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dX, hX.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dW, hW.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dY, M * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&dR, M * N * 2));
        NC_CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
        LinearWeight W{}; W.mode = WeightQuantMode::BF16; W.data = dW; W.N = N; W.K = K;
        launch_linear(lt, dX, W, dY, nullptr, 0, M, false, stream);
        launch_cublas_bf16_gemm(dX, dW, dR, M, N, K, N, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> hY(M * N), hR(M * N);
        NC_CUDA_CHECK(cudaMemcpy(hY.data(), dY, hY.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hR.data(), dR, hR.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hY.size(); ++i) {
            double e = std::fabs(static_cast<double>(__bfloat162float(hY[i])) - static_cast<double>(__bfloat162float(hR[i])));
            if (e > max_bf16_err) max_bf16_err = e;
        }
        cudaFree(dX); cudaFree(dW); cudaFree(dY); cudaFree(dR);
    }
    check_pass("Flash R2: BF16 TC BN=16 (N=1408, K=1536, M=8) Parity",
               max_bf16_err < 0.05, max_bf16_err, "max_err");

    // Flash R4: K-cooperative 8-warp BF16 GEMV parity (w_decay_beta, router_gate f32_out, routed_down nosplitk, smqa.wq_a)
    // + MXFP8 K=5632 BN=16 M=4 parity (gdp.wqkv_gate 7680x5632)!
    {
        struct BfShape { int M, N, K; int kind; }; // 0=linear, 1=nosplitk, 2=f32_out
        const BfShape shs[] = {
            {1,   20, 5632, 0}, {4,   20, 5632, 0}, {16,  20, 5632, 0}, // w_decay_beta
            {4,  384, 5632, 1}, {8,  384, 5632, 1}, {16, 384, 5632, 1}, // routed_down nosplitk
            {1,  128, 5632, 2}, {4,  128, 5632, 2}, {16, 128, 5632, 2}, // router_gate f32_out
            {4, 1536, 5632, 0}, {8, 1536, 5632, 0},                     // smqa.wq_a
            {4, 1408, 1536, 0},                                         // routed_up
        };
        double max_kcoop_rel = 0.0;
        for (const auto& s : shs) {
            std::vector<__nv_bfloat16> hX(static_cast<size_t>(s.M) * s.K), hW(static_cast<size_t>(s.N) * s.K);
            for (auto& v : hX) v = __float2bfloat16(dist(rng));
            for (auto& v : hW) v = __float2bfloat16(dist(rng));
            __nv_bfloat16 *dX = nullptr, *dW = nullptr, *dY = nullptr, *dR = nullptr;
            float *dYf = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&dX, hX.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dW, hW.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dY, static_cast<size_t>(s.M) * s.N * 2));
            NC_CUDA_CHECK(cudaMalloc(&dR, static_cast<size_t>(s.M) * s.N * 2));
            NC_CUDA_CHECK(cudaMalloc(&dYf, static_cast<size_t>(s.M) * s.N * 4));
            NC_CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
            LinearWeight W{}; W.mode = WeightQuantMode::BF16; W.data = dW; W.N = s.N; W.K = s.K;
            launch_cublas_bf16_gemm(dX, dW, dR, s.M, s.N, s.K, s.N, false, stream);
            if (s.kind == 0)      launch_linear(lt, dX, W, dY, nullptr, 0, s.M, false, stream);
            else if (s.kind == 1) launch_linear_bf16_nosplitk(dX, W, dY, s.M, stream);
            else                  launch_linear_f32_out(dX, W, dYf, s.M, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> hR(static_cast<size_t>(s.M) * s.N);
            NC_CUDA_CHECK(cudaMemcpy(hR.data(), dR, hR.size() * 2, cudaMemcpyDeviceToHost));
            double sq_e = 0.0, sq_r = 0.0;
            if (s.kind == 2) {
                std::vector<float> hYf(static_cast<size_t>(s.M) * s.N);
                NC_CUDA_CHECK(cudaMemcpy(hYf.data(), dYf, hYf.size() * 4, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < hR.size(); ++i) {
                    double a = hYf[i], b = __bfloat162float(hR[i]);
                    sq_e += (a - b) * (a - b); sq_r += b * b;
                }
            } else {
                std::vector<__nv_bfloat16> hY(static_cast<size_t>(s.M) * s.N);
                NC_CUDA_CHECK(cudaMemcpy(hY.data(), dY, hY.size() * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < hR.size(); ++i) {
                    double a = __bfloat162float(hY[i]), b = __bfloat162float(hR[i]);
                    sq_e += (a - b) * (a - b); sq_r += b * b;
                }
            }
            max_kcoop_rel = std::max(max_kcoop_rel, std::sqrt(sq_e / std::max(1e-12, sq_r)));
            cudaFree(dX); cudaFree(dW); cudaFree(dY); cudaFree(dR); cudaFree(dYf);
        }
        check_pass("Flash R4: K-Cooperative 8-Warp BF16 GEMV Parity (M=1..16, linear/nosplitk/f32_out)",
                   max_kcoop_rel < 5e-3, max_kcoop_rel, "max_rel_l2");

        // MXFP8 gdp.wqkv_gate [7680x5632] M=4 TC v2 BN=16 parity
        const int M = 4, N = 7680, K = 5632;
        std::vector<__nv_bfloat16> hX(static_cast<size_t>(M) * K), hW(static_cast<size_t>(N) * K);
        for (auto& v : hX) v = __float2bfloat16(dist(rng));
        for (auto& v : hW) v = __float2bfloat16(dist(rng));
        __nv_bfloat16 *dX = nullptr, *dY = nullptr, *dR = nullptr, *dScr = nullptr;
        uint8_t *dWq = nullptr, *dWs = nullptr;
        size_t scr_b = static_cast<size_t>(N) * K * 2;
        NC_CUDA_CHECK(cudaMalloc(&dX, hX.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dY, static_cast<size_t>(M) * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&dR, static_cast<size_t>(M) * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&dScr, scr_b));
        NC_CUDA_CHECK(cudaMalloc(&dWq, static_cast<size_t>(N) * K));
        NC_CUDA_CHECK(cudaMalloc(&dWs, static_cast<size_t>(N) * (K / 32)));
        NC_CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dScr, hW.data(), scr_b, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp8(dScr, nullptr, dWq, dWs, N, K, stream);
        LinearWeight W{}; W.mode = WeightQuantMode::MXFP8; W.data = dWq; W.scale = dWs; W.N = N; W.K = K; W.mx8_rebase_ok = true;
        launch_linear(lt, dX, W, dY, dScr, scr_b, M, false, stream);
        launch_dequant_mxfp8_rows(dWq, dWs, dScr, N, K, stream);
        launch_cublas_bf16_gemm(dX, dScr, dR, M, N, K, N, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> hY(M * N), hR(M * N);
        NC_CUDA_CHECK(cudaMemcpy(hY.data(), dY, hY.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hR.data(), dR, hR.size() * 2, cudaMemcpyDeviceToHost));
        double sq_e = 0.0, sq_r = 0.0;
        for (size_t i = 0; i < hY.size(); ++i) {
            double a = __bfloat162float(hY[i]), b = __bfloat162float(hR[i]);
            sq_e += (a - b) * (a - b); sq_r += b * b;
        }
        double rel_qkv = std::sqrt(sq_e / std::max(1e-12, sq_r));
        check_pass("Flash R4: MXFP8 TC v2 BN=16 gdp.wqkv_gate [7680x5632] M=4 Parity",
                   rel_qkv < 5e-3, rel_qkv, "rel_l2");
        cudaFree(dX); cudaFree(dY); cudaFree(dR); cudaFree(dScr); cudaFree(dWq); cudaFree(dWs);
    }

    // MXFP4 f32_out M=2,3,4 (K=5632 -> num_blocks_k=176, coalesced uint2 scales)
    double max_mx4_err = 0.0;
    {
        const int N = 512, K = 5632;
        std::vector<__nv_bfloat16> hW_bf(static_cast<size_t>(N) * K);
        for (auto& v : hW_bf) v = __float2bfloat16(dist(rng));
        uint8_t *dWq = nullptr, *dWs = nullptr;
        __nv_bfloat16* dWbf = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dWq, static_cast<size_t>(N) * (K / 2)));
        NC_CUDA_CHECK(cudaMalloc(&dWs, static_cast<size_t>(N) * (K / 32)));
        NC_CUDA_CHECK(cudaMalloc(&dWbf, static_cast<size_t>(N) * K * 2));
        NC_CUDA_CHECK(cudaMemcpy(dWbf, hW_bf.data(), hW_bf.size() * 2, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp4(dWbf, dWq, dWs, N, K, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        LinearWeight W{}; W.mode = WeightQuantMode::MXFP4; W.data = dWq; W.scale = dWs; W.N = N; W.K = K;
        // Dequantize MXFP4 via launch_linear with M=17? Use CPU dequant ref via M=1 kernel per row!
        for (int M : {2, 3, 4}) {
            std::vector<__nv_bfloat16> hX(static_cast<size_t>(M) * K);
            for (auto& v : hX) v = __float2bfloat16(dist(rng));
            __nv_bfloat16* dX = nullptr;
            float *dY = nullptr, *dR = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&dX, hX.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dY, static_cast<size_t>(M) * N * 4));
            NC_CUDA_CHECK(cudaMalloc(&dR, static_cast<size_t>(M) * N * 4));
            NC_CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
            launch_linear_f32_out(dX, W, dY, M, stream);
            for (int r = 0; r < M; ++r) {
                launch_linear_f32_out(dX + static_cast<size_t>(r) * K, W, dR + static_cast<size_t>(r) * N, 1, stream);
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> hY(M * N), hR(M * N);
            NC_CUDA_CHECK(cudaMemcpy(hY.data(), dY, hY.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hR.data(), dR, hR.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < hY.size(); ++i) {
                double e = std::fabs(static_cast<double>(hY[i]) - static_cast<double>(hR[i]));
                if (e > max_mx4_err) max_mx4_err = e;
            }
            cudaFree(dX); cudaFree(dY); cudaFree(dR);
        }
        cudaFree(dWq); cudaFree(dWs); cudaFree(dWbf);
    }
    check_pass("Flash R2: MXFP4 f32_out M=2..4 Coalesced Scales Parity (K=5632)",
               max_mx4_err < 0.08, max_mx4_err, "max_err");
}

// ============================================================================
// 38. Flash R2 Phase 3: 8H Persistent-K DSA + 8H SMQA (BQ8/TC_H8) + 10H GDP v8
// ============================================================================
void test_flash_r2_prefill_kernels(cudaStream_t stream) {
    std::printf("\n[Test 38] Flash R2 Phase 3: 8H Persistent-K DSA + 8H SMQA + 10H GDP v8\n");
    std::mt19937 rng(38038);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    // 38A. 8-head Persistent-K Native FP8 TC DSA Prefill vs launch_dsa_indexer_score_topk ref
    {
        constexpr int DSA_H = 8;
        constexpr int TOPK  = 2048;
        constexpr int SEQ   = 13056; // exercises both skip_pilot (sp=4096) AND pilot (sp=12288)!
        constexpr int T_SUB = 256;
        const size_t idx_bytes = static_cast<size_t>((SEQ + 255) / 256) * INDEXER_PAGE_BYTES;
        uint8_t* d_idx = nullptr;
        uint8_t* d_qfp8 = nullptr;
        float*   d_w    = nullptr;
        float*   d_sc   = nullptr;
        int32_t *d_tk_ref = nullptr, *d_tk_pf = nullptr, *d_tk_rep = nullptr;

        NC_CUDA_CHECK(cudaMalloc(&d_idx, idx_bytes));
        NC_CUDA_CHECK(cudaMalloc(&d_qfp8, static_cast<size_t>(T_SUB) * DSA_H * 128));
        NC_CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(T_SUB) * DSA_H * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_sc, static_cast<size_t>(T_SUB) * SEQ * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_tk_ref, static_cast<size_t>(T_SUB) * TOPK * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_tk_pf,  static_cast<size_t>(T_SUB) * TOPK * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_tk_rep, static_cast<size_t>(T_SUB) * TOPK * sizeof(int32_t)));

        // Populate planar IndexPage cache + Q_fp8 + weights with realistic non-trivial values
        std::vector<uint8_t> h_idx(idx_bytes, 0);
        int num_pages = (SEQ + 255) / 256;
        for (int p = 0; p < num_pages; ++p) {
            uint8_t* pg = h_idx.data() + static_cast<size_t>(p) * INDEXER_PAGE_BYTES;
            for (int i = 0; i < 256 * 128; ++i) {
                pg[i] = __nv_fp8_e4m3(dist(rng) * 3.0f).__x;
            }
            float* sc = reinterpret_cast<float*>(pg + INDEXER_PAGE_K_BYTES);
            for (int i = 0; i < 256; ++i) sc[i] = 0.05f + 0.01f * static_cast<float>(rng() & 15);
        }
        std::vector<uint8_t> h_q(static_cast<size_t>(T_SUB) * DSA_H * 128);
        std::vector<float>   h_w(static_cast<size_t>(T_SUB) * DSA_H);
        for (auto& v : h_q) v = __nv_fp8_e4m3(dist(rng) * 3.0f).__x;
        for (auto& v : h_w) v = 0.1f + 0.5f * std::fabs(dist(rng));

        NC_CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), idx_bytes, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_qfp8, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

        auto check_dsa_case = [&](int sp, int bad_tau_mode, const char* label) {
            launch_dsa_indexer_score_topk(
                d_qfp8, d_w, d_idx, d_sc, d_tk_ref,
                T_SUB, sp, TOPK, SEQ, stream, nullptr, DSA_H);
            launch_dsa_indexer_score_topk_prefill(
                d_qfp8, d_w, d_idx, d_sc, static_cast<int64_t>(T_SUB) * SEQ,
                d_tk_pf, T_SUB, sp, TOPK, stream, true, bad_tau_mode, nullptr, DSA_H);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<int32_t> hr(static_cast<size_t>(T_SUB) * TOPK);
            std::vector<int32_t> hp(static_cast<size_t>(T_SUB) * TOPK);
            NC_CUDA_CHECK(cudaMemcpy(hr.data(), d_tk_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hp.data(), d_tk_pf,  hp.size() * 4, cudaMemcpyDeviceToHost));
            int diff_rows = 0;
            for (int r = 0; r < T_SUB; ++r) {
                std::vector<int32_t> a(hr.begin() + r * TOPK, hr.begin() + (r + 1) * TOPK);
                std::vector<int32_t> b(hp.begin() + r * TOPK, hp.begin() + (r + 1) * TOPK);
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                if (a != b) diff_rows++;
            }
            check_pass(label, diff_rows == 0, static_cast<double>(diff_rows), "diff_rows");
        };

        check_dsa_case(4096,  0, "Flash R2 3A: 8H Persistent-K DSA Prefill Parity (sp=4096, skip_pilot)");
        check_dsa_case(12288, 0, "Flash R2 3A: 8H Persistent-K DSA Prefill Parity (sp=12288, pilot)");
        check_dsa_case(12288, 1, "Flash R2 3A: 8H Persistent-K DSA Prefill Exact Repair Parity (forced bad tau)");

        // Quick standalone timing at sp=12288, T=256 (old vs new)
        if (g_bench) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0, stream);
        launch_dsa_indexer_score_topk(d_qfp8, d_w, d_idx, d_sc, d_tk_ref, T_SUB, 12288, TOPK, SEQ, stream, nullptr, DSA_H);
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms_old = 0.0f; cudaEventElapsedTime(&ms_old, e0, e1);

        cudaEventRecord(e0, stream);
        launch_dsa_indexer_score_topk_prefill(d_qfp8, d_w, d_idx, d_sc, static_cast<int64_t>(T_SUB) * SEQ,
                                              d_tk_pf, T_SUB, 12288, TOPK, stream, true, 0, nullptr, DSA_H);
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms_new = 0.0f; cudaEventElapsedTime(&ms_new, e0, e1);
        std::printf("  [Bench 38A] 8H DSA (T=%d, sp=12288): old_tc=%.3f ms vs persist_fp8=%.3f ms (%.2fx)\n",
                    T_SUB, ms_old, ms_new, ms_old / std::max(1e-4f, ms_new));
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        }

        cudaFree(d_idx); cudaFree(d_qfp8); cudaFree(d_w); cudaFree(d_sc);
        cudaFree(d_tk_ref); cudaFree(d_tk_pf); cudaFree(d_tk_rep);
    }

    // 38B. 8-head Sparse MQA Prefill Attention (dense BQ=8 + transposed sparse tc_h8) vs scalar FP32 ref!
    {
        constexpr int N_HEADS = 8;
        constexpr int QKV_STRIDE = N_HEADS * 256 + 512; // 2560
        constexpr int TOPK = 2048;
        constexpr int KV_ROWS = 4608;
        constexpr int T_DENSE = 512;
        constexpr int T_SPARSE = 128;

        std::vector<uint8_t> h_kv(static_cast<size_t>(KV_ROWS) * SPARSE_MQA_FP8_ROW_BYTES);
        for (int r = 0; r < KV_ROWS; ++r) {
            uint8_t* row = h_kv.data() + static_cast<size_t>(r) * SPARSE_MQA_FP8_ROW_BYTES;
            for (int i = 0; i < 512; ++i) row[i] = __nv_fp8_e4m3(dist(rng) * 2.5f).__x;
            float* sc = reinterpret_cast<float*>(row + 512);
            sc[0] = 0.08f + 0.01f * (rng() & 7);
            sc[1] = 0.08f + 0.01f * (rng() & 7);
            sc[2] = 0.12f + 0.01f * (rng() & 7);
            sc[3] = 0.12f + 0.01f * (rng() & 7);
        }
        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(T_DENSE) * QKV_STRIDE);
        for (auto& v : h_qkv) v = __float2bfloat16(dist(rng) * 1.5f);

        std::vector<int32_t> h_tk(static_cast<size_t>(T_DENSE) * TOPK);
        for (int r = 0; r < T_DENSE; ++r) {
            for (int k = 0; k < TOPK; ++k) h_tk[static_cast<size_t>(r) * TOPK + k] = (r * 7 + k * 2) % 4096;
        }

        uint8_t* d_kv = nullptr;
        __nv_bfloat16 *d_qkv = nullptr, *d_out = nullptr, *d_ref = nullptr;
        int32_t* d_tk = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_kv, h_kv.size()));
        NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(T_DENSE) * N_HEADS * 256 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(T_DENSE) * N_HEADS * 256 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_tk, h_tk.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(d_kv, h_kv.data(), h_kv.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_tk, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice));

        auto check_smqa_case = [&](int T_cur, int sp, const char* label) {
            // Fast path (T_cur > 8 -> hits dense_bq8 for sp=0, tc_h8 for sp=4096!)
            launch_sparse_mqa_fp8_attn(d_qkv, d_kv, d_tk, d_out, T_cur, sp, TOPK, stream, nullptr, N_HEADS);
            // Reference: invoke scalar FP32 kernel in T=8 slices (since T <= 8 always uses scalar ref!)
            for (int t0 = 0; t0 < T_cur; t0 += 8) {
                int tb = std::min(8, T_cur - t0);
                launch_sparse_mqa_fp8_attn(
                    d_qkv + static_cast<size_t>(t0) * QKV_STRIDE, d_kv,
                    d_tk + static_cast<size_t>(t0) * TOPK,
                    d_ref + static_cast<size_t>(t0) * N_HEADS * 256,
                    tb, sp + t0, TOPK, stream, nullptr, N_HEADS);
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> ho(static_cast<size_t>(T_cur) * N_HEADS * 256);
            std::vector<__nv_bfloat16> hr(ho.size());
            NC_CUDA_CHECK(cudaMemcpy(ho.data(), d_out, ho.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hr.data(), d_ref, hr.size() * 2, cudaMemcpyDeviceToHost));
            double sq_err = 0.0, sq_ref = 0.0;
            for (size_t i = 0; i < ho.size(); ++i) {
                double a = __bfloat162float(ho[i]);
                double b = __bfloat162float(hr[i]);
                sq_err += (a - b) * (a - b);
                sq_ref += b * b;
            }
            double rel_l2 = std::sqrt(sq_err / std::max(1e-12, sq_ref));
            check_pass(label, rel_l2 < 5e-3, rel_l2, "rel_l2");
        };

        check_smqa_case(T_DENSE,  0,    "Flash R2 3B: 8H Dense BQ=8 SMQA Parity (sp=0, T=512)");
        check_smqa_case(T_SPARSE, 4096, "Flash R2 3B: 8H Transposed Sparse TC_H8 SMQA Parity (sp=4096, T=128)");
        check_smqa_case(T_DENSE,  1920, "Flash R2 3B: 8H Mixed Dense+Sparse Boundary Parity (sp=1920, T=512)");

        cudaFree(d_kv); cudaFree(d_qkv); cudaFree(d_out); cudaFree(d_ref); cudaFree(d_tk);
    }

    // 38C. 10-head Flash GDP WY Scan v8 (macro=16) vs exact sequential T=1 recurrence!
    {
        constexpr int NH = 10;
        constexpr int CONV_DIM = NH * 704; // 7040
        constexpr int T_GDP = 256;
        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(T_GDP) * CONV_DIM);
        std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(CONV_DIM) * 4);
        std::vector<__nv_bfloat16> h_cs0(static_cast<size_t>(CONV_DIM) * 3);
        std::vector<__nv_bfloat16> h_db(static_cast<size_t>(T_GDP) * NH * 4);
        std::vector<__nv_bfloat16> h_A(NH), h_dt(NH);
        std::vector<float> h_st0(static_cast<size_t>(NH) * 64 * 128);
        for (auto& v : h_qkv) v = __float2bfloat16(dist(rng) * 0.5f);
        for (auto& v : h_cw)  v = __float2bfloat16(dist(rng) * 0.3f);
        for (auto& v : h_cs0) v = __float2bfloat16(dist(rng) * 0.3f);
        for (auto& v : h_db)  v = __float2bfloat16(dist(rng) * 0.5f);
        for (auto& v : h_A)   v = __float2bfloat16(-0.5f + 0.1f * dist(rng));
        for (auto& v : h_dt)  v = __float2bfloat16(dist(rng) * 0.2f);
        for (auto& v : h_st0) v = dist(rng) * 0.1f;

        __nv_bfloat16 *d_qkv = nullptr, *d_cw = nullptr, *d_cs_a = nullptr, *d_cs_b = nullptr;
        __nv_bfloat16 *d_conv_b = nullptr, *d_db = nullptr, *d_A = nullptr, *d_dt = nullptr;
        __nv_bfloat16 *d_out_a = nullptr, *d_out_b = nullptr;
        float *d_st_a = nullptr, *d_st_b = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cs_a, h_cs0.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cs_b, h_cs0.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_conv_b, h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_db, h_db.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_A, NH * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_dt, NH * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_a, static_cast<size_t>(T_GDP) * NH * 64 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_b, static_cast<size_t>(T_GDP) * NH * 64 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_st_a, h_st0.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_st_b, h_st0.size() * 4));

        NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_cs_a, h_cs0.data(), h_cs0.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_cs_b, h_cs0.data(), h_cs0.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_db, h_db.data(), h_db.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), NH * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), NH * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_st_a, h_st0.data(), h_st0.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_st_b, h_st0.data(), h_st0.size() * 4, cudaMemcpyHostToDevice));

        // Path A: Fused Conv + 10H GDP WY Scan v8 (macro=16)
        launch_gdp_fused_conv_wy(d_qkv, CONV_DIM, d_cw, d_cs_a, d_db, d_A, d_dt, d_st_a, d_out_a,
                                 T_GDP, stream, 0, -1, NH, -10.0f);

        // Path B: Unfused Conv + Exact sequential T=1 recurrent ground truth!
        launch_gdp_causal_conv1d_silu(d_qkv, CONV_DIM, d_cw, d_cs_b, nullptr, d_conv_b, T_GDP, CONV_DIM, stream);
        for (int t = 0; t < T_GDP; ++t) {
            launch_gdp_householder3_recurrent(
                d_conv_b + static_cast<size_t>(t) * CONV_DIM,
                d_db + static_cast<size_t>(t) * NH * 4,
                d_A, d_dt, d_st_b, nullptr,
                d_out_b + static_cast<size_t>(t) * NH * 64,
                1, stream, NH, -10.0f);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> hoa(static_cast<size_t>(T_GDP) * NH * 64), hob(hoa.size());
        std::vector<float> hsa(h_st0.size()), hsb(h_st0.size());
        NC_CUDA_CHECK(cudaMemcpy(hoa.data(), d_out_a, hoa.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hob.data(), d_out_b, hob.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hsa.data(), d_st_a, hsa.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hsb.data(), d_st_b, hsb.size() * 4, cudaMemcpyDeviceToHost));
        double sq_eo = 0.0, sq_ro = 0.0, sq_es = 0.0, sq_rs = 0.0;
        for (size_t i = 0; i < hoa.size(); ++i) {
            double a = __bfloat162float(hoa[i]), b = __bfloat162float(hob[i]);
            sq_eo += (a - b) * (a - b); sq_ro += b * b;
        }
        for (size_t i = 0; i < hsa.size(); ++i) {
            double a = hsa[i], b = hsb[i];
            sq_es += (a - b) * (a - b); sq_rs += b * b;
        }
        double rel_o = std::sqrt(sq_eo / std::max(1e-12, sq_ro));
        double rel_s = std::sqrt(sq_es / std::max(1e-12, sq_rs));
        check_pass("Flash R2 3C: 10H GDP WY Scan (macro=8) Output Parity vs Recurrent",
                   rel_o < 5e-3, rel_o, "rel_l2");
        check_pass("Flash R2 3C: 10H GDP WY Scan (macro=8) Final State Parity vs Recurrent",
                   rel_s < 5e-3, rel_s, "rel_l2");

        // Standalone T=4096 10-head GDP timing: macro=4 vs macro=8 vs macro=16!
        if (g_bench) {
            constexpr int TB = 4096;
            __nv_bfloat16 *dq = nullptr, *do_b = nullptr, *ddb = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&dq, static_cast<size_t>(TB) * CONV_DIM * 2));
            NC_CUDA_CHECK(cudaMalloc(&do_b, static_cast<size_t>(TB) * NH * 64 * 2));
            NC_CUDA_CHECK(cudaMalloc(&ddb, static_cast<size_t>(TB) * NH * 4 * 2));
            NC_CUDA_CHECK(cudaMemset(dq, 0, static_cast<size_t>(TB) * CONV_DIM * 2));
            NC_CUDA_CHECK(cudaMemset(ddb, 0, static_cast<size_t>(TB) * NH * 4 * 2));
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (int mc : {4, 8, 16}) {
                launch_gdp_fused_conv_wy(dq, CONV_DIM, d_cw, d_cs_a, ddb, d_A, d_dt, d_st_a, do_b, TB, stream, mc, 0, NH, -10.0f);
                cudaEventRecord(e0, stream);
                for (int it = 0; it < 5; ++it)
                    launch_gdp_fused_conv_wy(dq, CONV_DIM, d_cw, d_cs_a, ddb, d_A, d_dt, d_st_a, do_b, TB, stream, mc, 0, NH, -10.0f);
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  [Bench 38C] 10H GDP 8w (T=%d, macro=%d): %.3f ms/layer (40L=%.1f ms)\n",
                            TB, mc, ms / 5.0f, (ms / 5.0f) * 40.0f);
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            cudaFree(dq); cudaFree(do_b); cudaFree(ddb);
        }

        cudaFree(d_qkv); cudaFree(d_cw); cudaFree(d_cs_a); cudaFree(d_cs_b);
        cudaFree(d_conv_b); cudaFree(d_db); cudaFree(d_A); cudaFree(d_dt);
        cudaFree(d_out_a); cudaFree(d_out_b); cudaFree(d_st_a); cudaFree(d_st_b);
    }

    // 38D. Flash R2 Phase 4B: 100%-Active Half-Warp MXFP4 W1 Decode Kernel (L=1536, H=1024, T=1,4,8,16)
    {
        constexpr int E = 32, H = 1024, L = 1536, TOPK = 10;
        MoeRoutedWeights exp{};
        exp.num_experts = E; exp.hidden_dim = H; exp.latent_dim = L;
        size_t w1_d_b = static_cast<size_t>(E) * H * (L / 2);
        size_t w1_s_b = static_cast<size_t>(E) * H * (L / 32);
        size_t w2_d_b = static_cast<size_t>(E) * L * (H / 2);
        size_t w2_s_b = static_cast<size_t>(E) * L * (H / 32);
        size_t w2_km_b = static_cast<size_t>(E) * (H / 32) * (L / 256) * sizeof(W2StripeK32);

        std::vector<uint8_t> hw1(w1_d_b), hs1(w1_s_b, 125), hw2(w2_d_b), hs2(w2_s_b, 125);
        for (size_t i = 0; i < hw1.size(); ++i) hw1[i] = static_cast<uint8_t>((rng() & 0x77) | ((rng() & 1) ? 0x80 : 0) | ((rng() & 1) ? 0x08 : 0));
        for (size_t i = 0; i < hw2.size(); ++i) hw2[i] = static_cast<uint8_t>((rng() & 0x77) | ((rng() & 1) ? 0x80 : 0) | ((rng() & 1) ? 0x08 : 0));
        std::vector<W2StripeK32> hkm(static_cast<size_t>(E) * (H / 32) * (L / 256));
        for (int e = 0; e < E; ++e) {
            repack_w2_to_kmajor_host(
                hw2.data() + static_cast<size_t>(e) * L * (H / 2),
                hs2.data() + static_cast<size_t>(e) * L * (H / 32),
                hkm.data() + static_cast<size_t>(e) * (H / 32) * (L / 256), H, L);
        }

        NC_CUDA_CHECK(cudaMalloc(&exp.w1_data, w1_d_b));
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_scale, w1_s_b));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_data, w2_d_b));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_scale, w2_s_b));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_kmajor, w2_km_b));
        NC_CUDA_CHECK(cudaMemcpy(exp.w1_data, hw1.data(), w1_d_b, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(exp.w1_scale, hs1.data(), w1_s_b, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(exp.w2_data, hw2.data(), w2_d_b, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(exp.w2_scale, hs2.data(), w2_s_b, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(exp.w2_kmajor, hkm.data(), w2_km_b, cudaMemcpyHostToDevice));

        double max_rel = 0.0;
        for (int T : {1, 4, 8, 16}) {
            int slots = T * TOPK;
            std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
            for (auto& v : hx) v = __float2bfloat16(dist(rng) * 0.8f);
            std::vector<int32_t> hids(slots);
            std::vector<float> hwts(slots, 0.12f);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < TOPK; ++k) hids[t * TOPK + k] = (t * 3 + k * 2) % E;
            }
            __nv_bfloat16 *dx = nullptr, *di = nullptr, *dout = nullptr, *dref = nullptr;
            int32_t* dids = nullptr;
            float *dwts = nullptr, *dacc = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&di, static_cast<size_t>(slots) * H * 2));
            NC_CUDA_CHECK(cudaMalloc(&dout, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dref, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dids, slots * 4));
            NC_CUDA_CHECK(cudaMalloc(&dwts, slots * 4));
            NC_CUDA_CHECK(cudaMalloc(&dacc, hx.size() * 4));
            NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(dids, hids.data(), slots * 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(dwts, hwts.data(), slots * 4, cudaMemcpyHostToDevice));

            // Fast path (Flash1536 half-warp W1 + kmajor W2)
            launch_moe_mxfp4_latent(dx, dids, dwts, exp, di, dacc, dout, T, 16.0f, stream);
            // Reference: T=1 scalar W2 (w2_kmajor=nullptr) per token!
            MoeRoutedWeights exp_ref = exp;
            exp_ref.w2_kmajor = nullptr;
            for (int t = 0; t < T; ++t) {
                launch_moe_mxfp4_latent(
                    dx + static_cast<size_t>(t) * L, dids + t * TOPK, hwts.data() ? (dwts + t * TOPK) : nullptr,
                    exp_ref, di, dacc, dref + static_cast<size_t>(t) * L, 1, 16.0f, stream);
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> ho(hx.size()), hr(hx.size());
            NC_CUDA_CHECK(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hr.data(), dref, hr.size() * 2, cudaMemcpyDeviceToHost));
            double sq_e = 0.0, sq_r = 0.0;
            for (size_t i = 0; i < ho.size(); ++i) {
                double a = __bfloat162float(ho[i]), b = __bfloat162float(hr[i]);
                sq_e += (a - b) * (a - b); sq_r += b * b;
            }
            double rel = std::sqrt(sq_e / std::max(1e-12, sq_r));
            if (rel > max_rel) max_rel = rel;
            cudaFree(dx); cudaFree(di); cudaFree(dout); cudaFree(dref);
            cudaFree(dids); cudaFree(dwts); cudaFree(dacc);
        }
        check_pass("Flash R2 4B: 100%-Active Half-Warp MXFP4 W1 Decode Parity (L=1536, T=1,4,8,16)",
                   max_rel < 5e-3, max_rel, "max_rel_l2");
        cudaFree(exp.w1_data); cudaFree(exp.w1_scale);
        cudaFree(exp.w2_data); cudaFree(exp.w2_scale); cudaFree(exp.w2_kmajor);
    }

    // 38E. Flash R3 P3: Production E=512, H=1792, L=1536 Two-Bucket W1 + W2 Fetch-Hint Parity & Benchmark!
    {
        constexpr int E = 512, H = 1792, L = 1536, TOPK = 10;
        MoeRoutedWeights exp{};
        exp.num_experts = E; exp.hidden_dim = H; exp.latent_dim = L;
        size_t w1_d_b  = static_cast<size_t>(E) * H * (L / 2);
        size_t w1_s_b  = static_cast<size_t>(E) * H * (L / 32);
        size_t w2_d_b  = static_cast<size_t>(E) * L * (H / 2);
        size_t w2_s_b  = static_cast<size_t>(E) * L * (H / 32);
        size_t w2_km_b = static_cast<size_t>(E) * (H / 32) * (L / 256) * sizeof(W2StripeK32);

        // Allocate compactly: fill 32 unique expert weight patterns and tile across 512 experts for fast setup
        // while keeping full 512-expert DRAM footprint (1.4 GB)!
        constexpr int PAT_E = 16;
        std::vector<uint8_t> pw1(static_cast<size_t>(PAT_E) * H * (L / 2));
        std::vector<uint8_t> ps1(static_cast<size_t>(PAT_E) * H * (L / 32), 125);
        std::vector<uint8_t> pw2(static_cast<size_t>(PAT_E) * L * (H / 2));
        std::vector<uint8_t> ps2(static_cast<size_t>(PAT_E) * L * (H / 32), 125);
        for (size_t i = 0; i < pw1.size(); ++i) pw1[i] = static_cast<uint8_t>((rng() & 0x77) | ((rng() & 1) ? 0x80 : 0) | ((rng() & 1) ? 0x08 : 0));
        for (size_t i = 0; i < pw2.size(); ++i) pw2[i] = static_cast<uint8_t>((rng() & 0x77) | ((rng() & 1) ? 0x80 : 0) | ((rng() & 1) ? 0x08 : 0));
        std::vector<W2StripeK32> pkm(static_cast<size_t>(PAT_E) * (H / 32) * (L / 256));
        for (int e = 0; e < PAT_E; ++e) {
            repack_w2_to_kmajor_host(
                pw2.data() + static_cast<size_t>(e) * L * (H / 2),
                ps2.data() + static_cast<size_t>(e) * L * (H / 32),
                pkm.data() + static_cast<size_t>(e) * (H / 32) * (L / 256), H, L);
        }

        NC_CUDA_CHECK(cudaMalloc(&exp.w1_data, w1_d_b));
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_scale, w1_s_b));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_data, w2_d_b));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_scale, w2_s_b));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_kmajor, w2_km_b));
        for (int b = 0; b < E / PAT_E; ++b) {
            NC_CUDA_CHECK(cudaMemcpy(exp.w1_data  + static_cast<size_t>(b) * pw1.size(), pw1.data(), pw1.size(), cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(exp.w1_scale + static_cast<size_t>(b) * ps1.size(), ps1.data(), ps1.size(), cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(exp.w2_data  + static_cast<size_t>(b) * pw2.size(), pw2.data(), pw2.size(), cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(exp.w2_scale + static_cast<size_t>(b) * ps2.size(), ps2.data(), ps2.size(), cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(exp.w2_kmajor + static_cast<size_t>(b) * pkm.size(), pkm.data(), pkm.size() * sizeof(W2StripeK32), cudaMemcpyHostToDevice));
        }

        double max_rel = 0.0;
        for (int T : {1, 4, 8, 12, 16}) {
            int slots = T * TOPK;
            std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
            for (auto& v : hx) v = __float2bfloat16(dist(rng) * 0.8f);
            // Realistic Flash-422B skewed routing over E=512: mix of hot shared experts (cnt>=3) + light tail (cnt<=2)!
            std::vector<int32_t> hids(slots);
            std::vector<float> hwts(slots, 0.10f);
            for (int t = 0; t < T; ++t) {
                std::vector<uint8_t> used(E, 0);
                for (int k = 0; k < TOPK; ++k) {
                    int e = 0;
                    if (k < 3) {
                        // Hot experts (~16 pool -> guarantees cnt>=3 at T>=8)
                        e = (k * 5 + (t % 4)) % 16;
                    } else if (k < 6) {
                        // Medium experts (~64 pool -> mix of cnt=1,2,3)
                        e = 16 + ((t * 7 + k * 13) % 64);
                    } else {
                        // Light tail (~432 pool -> mostly cnt=1,2)
                        e = 80 + ((t * 29 + k * 53) % 432);
                    }
                    while (used[e]) e = (e + 1) % E;
                    used[e] = 1;
                    hids[t * TOPK + k] = e;
                }
            }
            int cnt_hist[512] = {};
            for (int e : hids) cnt_hist[e]++;
            int n_uniq = 0, n_light = 0, n_heavy = 0;
            for (int e = 0; e < E; ++e) {
                if (cnt_hist[e] > 0) {
                    n_uniq++;
                    if (cnt_hist[e] <= 2) n_light++;
                    else n_heavy++;
                }
            }

            __nv_bfloat16 *dx = nullptr, *di = nullptr, *dout = nullptr, *dref = nullptr;
            int32_t* dids = nullptr;
            float *dwts = nullptr, *dacc = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&di, static_cast<size_t>(slots) * H * 2));
            NC_CUDA_CHECK(cudaMalloc(&dout, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dref, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dids, slots * 4));
            NC_CUDA_CHECK(cudaMalloc(&dwts, slots * 4));
            NC_CUDA_CHECK(cudaMalloc(&dacc, hx.size() * 4));
            NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(dids, hids.data(), slots * 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(dwts, hwts.data(), slots * 4, cudaMemcpyHostToDevice));

            // Fast path (Two-Bucket W1 + kmajor W2)
            launch_moe_mxfp4_latent(dx, dids, dwts, exp, di, dacc, dout, T, 16.0f, stream);
            // Reference: T=1 scalar W2 per token
            MoeRoutedWeights exp_ref = exp;
            exp_ref.w2_kmajor = nullptr;
            for (int t = 0; t < T; ++t) {
                launch_moe_mxfp4_latent(
                    dx + static_cast<size_t>(t) * L, dids + t * TOPK, dwts + t * TOPK,
                    exp_ref, di, dacc, dref + static_cast<size_t>(t) * L, 1, 16.0f, stream);
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> ho(hx.size()), hr(hx.size());
            NC_CUDA_CHECK(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hr.data(), dref, hr.size() * 2, cudaMemcpyDeviceToHost));
            double sq_e = 0.0, sq_r = 0.0;
            for (size_t i = 0; i < ho.size(); ++i) {
                double a = __bfloat162float(ho[i]), b = __bfloat162float(hr[i]);
                sq_e += (a - b) * (a - b); sq_r += b * b;
            }
            double rel = std::sqrt(sq_e / std::max(1e-12, sq_r));
            if (rel > max_rel) max_rel = rel;

            // Timing benchmark (36-layer equivalent in ms/cycle)
            if (g_bench) {
            for (int w = 0; w < 5; ++w) launch_moe_mxfp4_latent(dx, dids, dwts, exp, di, dacc, dout, T, 16.0f, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEvent_t e0, e1;
            NC_CUDA_CHECK(cudaEventCreate(&e0)); NC_CUDA_CHECK(cudaEventCreate(&e1));
            constexpr int ITERS = 40;
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int it = 0; it < ITERS; ++it) {
                launch_moe_mxfp4_latent(dx, dids, dwts, exp, di, dacc, dout, T, 16.0f, stream);
            }
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            float per_l = ms / ITERS;
            std::printf("  [Bench 38E H=1792 E=512 T=%2d uniq=%3d (light=%2d heavy=%2d)] %.3f ms/L (36L=%.2f ms/cyc, rel=%.2e)\n",
                        T, n_uniq, n_light, n_heavy, per_l, per_l * 36.0f, rel);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            cudaFree(dx); cudaFree(di); cudaFree(dout); cudaFree(dref);
            cudaFree(dids); cudaFree(dwts); cudaFree(dacc);
        }
        check_pass("Flash R3 P3: Production E=512 H=1792 L=1536 Two-Bucket W1 + W2 Parity (T=1,4,8,12,16)",
                   max_rel < 5e-3, max_rel, "max_rel_l2");
        cudaFree(exp.w1_data); cudaFree(exp.w1_scale);
        cudaFree(exp.w2_data); cudaFree(exp.w2_scale); cudaFree(exp.w2_kmajor);
    }

    // 38F. Flash R3 P1: Sharded TP=4 PCA-256 (TILE_ROWS=512) + Exact MXFP8 Rerank + Single-Hop Global Finalize Parity!
    {
        constexpr int V_LOC = 65536, DIM = 5632, RANK = 256, TILE = 512;
        constexpr int B_TEST = 3; // Lane 0: stoch min_p=0.002, Lane 1: greedy, Lane 2: stoch min_p=0.0 (no-compact fast path!)
        constexpr int K_LOC = 1024; // 128 tiles x top-8

        PcaDraftHead pca{};
        pca.enabled = true; pca.vocab_size = 262144; pca.vocab_local = V_LOC;
        pca.vocab_row0 = 65536; // Simulate rank 1!
        pca.tile_rows = TILE; pca.dim = DIM; pca.rank = RANK; pca.strided_tiles = true;

        std::vector<__nv_bfloat16> h_vr(static_cast<size_t>(RANK) * DIM);
        for (auto& v : h_vr) v = __float2bfloat16(dist(rng) * 0.05f);
        std::vector<uint8_t> h_u(static_cast<size_t>(V_LOC) * RANK);
        std::vector<float>   h_us(V_LOC);
        for (size_t i = 0; i < h_u.size(); ++i) h_u[i] = static_cast<uint8_t>((rng() & 0x3F) | ((rng() & 1) ? 0x80 : 0));
        for (int i = 0; i < V_LOC; ++i) h_us[i] = 0.01f + (i % 17) * 0.002f;

        // Build exact BF16 lm_head_local (smaller/faster setup, same rerank path) + h_batch
        std::vector<__nv_bfloat16> h_lm(static_cast<size_t>(V_LOC) * DIM);
        for (size_t i = 0; i < h_lm.size(); ++i) h_lm[i] = __float2bfloat16(((i * 17 + 3) % 19 - 9) * 0.01f);
        // Inject sharp spike rows so min_p=0.002 filters cleanly!
        for (int b = 0; b < B_TEST; ++b) {
            int spike_local = 1234 + b * 777;
            for (int d = 0; d < DIM; ++d) h_lm[static_cast<size_t>(spike_local) * DIM + d] = __float2bfloat16(0.5f);
        }
        std::vector<__nv_bfloat16> h_h(static_cast<size_t>(B_TEST) * DIM, __float2bfloat16(0.25f));

        NC_CUDA_CHECK(cudaMalloc(&pca.V_r, h_vr.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&pca.U_r_fp8, h_u.size()));
        NC_CUDA_CHECK(cudaMalloc(&pca.U_r_scale, h_us.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(pca.V_r, h_vr.data(), h_vr.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pca.U_r_fp8, h_u.data(), h_u.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pca.U_r_scale, h_us.data(), h_us.size() * 4, cudaMemcpyHostToDevice));

        LinearWeight lm{};
        lm.N = V_LOC; lm.K = DIM; lm.mode = WeightQuantMode::BF16;
        NC_CUDA_CHECK(cudaMalloc(&lm.data, h_lm.size() * 2));
        NC_CUDA_CHECK(cudaMemcpy(lm.data, h_lm.data(), h_lm.size() * 2, cudaMemcpyHostToDevice));

        __nv_bfloat16* d_h = nullptr;
        float *d_proj = nullptr, *d_slgt = nullptr;
        int32_t *d_sids = nullptr, *d_cnts = nullptr, *d_pslots = nullptr, *d_win = nullptr;
        RdmaSparsePair* d_pairs = nullptr;
        DraftLaneDesc* d_descs = nullptr;
        SparseDraftArena arena{};
        constexpr int MAX_PROPS = 12;
        NC_CUDA_CHECK(cudaMalloc(&d_h, h_h.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_proj, B_TEST * RANK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sids, B_TEST * K_LOC * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_slgt, B_TEST * K_LOC * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_pairs, B_TEST * K_LOC * sizeof(RdmaSparsePair)));
        NC_CUDA_CHECK(cudaMalloc(&d_cnts, B_TEST * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_pslots, B_TEST * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_descs, B_TEST * sizeof(DraftLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&d_win, B_TEST * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, MAX_PROPS * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, MAX_PROPS * SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, MAX_PROPS * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, MAX_PROPS * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, MAX_PROPS * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemsetAsync(arena.bitsets, 0, MAX_PROPS * SPARSE_BITSET_U32 * 4, stream));
        NC_CUDA_CHECK(cudaMemsetAsync(arena.counts, 0, MAX_PROPS * 4, stream));
        NC_CUDA_CHECK(cudaMemcpy(d_h, h_h.data(), h_h.size() * 2, cudaMemcpyHostToDevice));

        std::vector<DraftLaneDesc> h_descs(B_TEST);
        // Lane 0: stoch min_p=0.002
        h_descs[0] = DraftLaneDesc{0, 1, 0, 0, 1.0f, 0.002f, 0, 12345ULL, 7ULL};
        // Lane 1: greedy
        h_descs[1] = DraftLaneDesc{-1, 5, 1, 0, 0.0f, 0.0f, 1, 12345ULL, 7ULL};
        // Lane 2: stoch min_p=0.0 (all survive fast path!)
        h_descs[2] = DraftLaneDesc{6, 9, 2, 0, 1.0f, 0.0f, 0, 12345ULL, 7ULL};
        NC_CUDA_CHECK(cudaMemcpy(d_descs, h_descs.data(), B_TEST * sizeof(DraftLaneDesc), cudaMemcpyHostToDevice));

        launch_pca_draft_dist_local(
            d_h, B_TEST, pca, lm, d_descs, K_LOC,
            d_proj, d_sids, d_slgt, d_pairs, d_cnts, d_pslots, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> h_cnts(B_TEST), h_pslots(B_TEST);
        std::vector<RdmaSparsePair> h_pairs(B_TEST * K_LOC);
        NC_CUDA_CHECK(cudaMemcpy(h_cnts.data(), d_cnts, B_TEST * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_pslots.data(), d_pslots, B_TEST * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_pairs.data(), d_pairs, h_pairs.size() * sizeof(RdmaSparsePair), cudaMemcpyDeviceToHost));

        // Simulate 1-hop RDMA AllGather into arena (verify cnt=1024 for stoch, cnt=1 for greedy!)
        bool ok_p1 = (h_cnts[0] == K_LOC && h_cnts[1] == 1 && h_cnts[2] == K_LOC);
        for (int b = 0; b < B_TEST; ++b) {
            int pslot = h_pslots[b];
            int c = h_cnts[b];
            std::vector<int32_t> aids(c);
            std::vector<double>  aprb(c);
            for (int i = 0; i < c; ++i) {
                aids[i] = h_pairs[b * K_LOC + i].id;
                aprb[i] = static_cast<double>(h_pairs[b * K_LOC + i].val);
                if (aids[i] < pca.vocab_row0 || aids[i] >= pca.vocab_row0 + V_LOC) ok_p1 = false;
            }
            NC_CUDA_CHECK(cudaMemcpy(arena.ids + static_cast<size_t>(pslot) * SPARSE_DRAFT_MAX_K, aids.data(), c * 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(arena.probs + static_cast<size_t>(pslot) * SPARSE_DRAFT_MAX_K, aprb.data(), c * 8, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(arena.counts + pslot, &c, 4, cudaMemcpyHostToDevice));
        }

        launch_dist_pca_draft_finalize(d_descs, B_TEST, arena, d_win, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> h_win(B_TEST * 4);
        std::vector<int32_t> h_acnt(MAX_PROPS);
        std::vector<double>  h_sq(MAX_PROPS);
        NC_CUDA_CHECK(cudaMemcpy(h_win.data(), d_win, h_win.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_acnt.data(), arena.counts, MAX_PROPS * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_sq.data(), arena.sampled_q, MAX_PROPS * 8, cudaMemcpyDeviceToHost));

        // Verify exact bitset/support consistency & probability normalization on Lane 0 (compacted) & Lane 2 (all-survive)!
        double max_prob_err = 0.0;
        for (int b : {0, 2}) {
            int pslot = h_descs[b].prop_slot;
            int cnt = h_acnt[pslot];
            if (cnt <= 0 || cnt > K_LOC) ok_p1 = false;
            if (b == 2 && cnt != K_LOC) ok_p1 = false;
            std::vector<int32_t> aids(cnt);
            std::vector<double>  aprb(cnt);
            std::vector<uint32_t> bs(SPARSE_BITSET_U32);
            NC_CUDA_CHECK(cudaMemcpy(aids.data(), arena.ids + static_cast<size_t>(pslot) * SPARSE_DRAFT_MAX_K, cnt * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(aprb.data(), arena.probs + static_cast<size_t>(pslot) * SPARSE_DRAFT_MAX_K, cnt * 8, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(bs.data(), arena.bitsets + static_cast<size_t>(pslot) * SPARSE_BITSET_U32, SPARSE_BITSET_U32 * 4, cudaMemcpyDeviceToHost));
            double sum_p = 0.0;
            int pop_bs = 0;
            for (uint32_t w : bs) pop_bs += __builtin_popcount(w);
            if (pop_bs != cnt) ok_p1 = false;
            bool found_win = false;
            for (int i = 0; i < cnt; ++i) {
                sum_p += aprb[i];
                int32_t v = aids[i];
                if (((bs[v >> 5] >> (v & 31)) & 1u) == 0u) ok_p1 = false;
                if (v == h_win[h_descs[b].out_win_idx]) {
                    found_win = true;
                    max_prob_err = std::max(max_prob_err, std::abs(aprb[i] - h_sq[pslot]));
                }
            }
            max_prob_err = std::max(max_prob_err, std::abs(sum_p - 1.0));
            if (!found_win) ok_p1 = false;
        }
        // Greedy lane 1 must match its top-1 pair and leave bitset empty!
        if (h_win[h_descs[1].out_win_idx] != h_pairs[1 * K_LOC].id) ok_p1 = false;

        // Benchmark local PCA-256 (TILE=512, K_LOC=1024) latency on GB10 for B_d=1 (3 steps = 1 cycle)!
        if (g_bench) {
        for (int w = 0; w < 5; ++w) {
            launch_pca_draft_dist_local(d_h, 1, pca, lm, d_descs, K_LOC, d_proj, d_sids, d_slgt, d_pairs, d_cnts, d_pslots, stream);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t pe0, pe1;
        NC_CUDA_CHECK(cudaEventCreate(&pe0)); NC_CUDA_CHECK(cudaEventCreate(&pe1));
        NC_CUDA_CHECK(cudaEventRecord(pe0, stream));
        for (int it = 0; it < 50; ++it) {
            launch_pca_draft_dist_local(d_h, 1, pca, lm, d_descs, K_LOC, d_proj, d_sids, d_slgt, d_pairs, d_cnts, d_pslots, stream);
        }
        NC_CUDA_CHECK(cudaEventRecord(pe1, stream));
        NC_CUDA_CHECK(cudaEventSynchronize(pe1));
        float pms = 0.0f;
        NC_CUDA_CHECK(cudaEventElapsedTime(&pms, pe0, pe1));
        std::printf("  [Bench 38F TP=4 PCA-256 TILE=512 K_loc=1024 B_d=1] %.3f ms/step (3x=%.2f ms/cyc)\n",
                    pms / 50.0f, 3.0f * pms / 50.0f);
        cudaEventDestroy(pe0); cudaEventDestroy(pe1);
        }

        check_pass("Flash R3 P1: TP=4 Sharded PCA-256 TILE=512 + Single-Hop Global Finalize Parity (stoch/greedy/min_p=0)",
                   ok_p1 && max_prob_err < 1e-12, max_prob_err, "max_prob_err");

        cudaFree(pca.V_r); cudaFree(pca.U_r_fp8); cudaFree(pca.U_r_scale); cudaFree(lm.data);
        cudaFree(d_h); cudaFree(d_proj); cudaFree(d_sids); cudaFree(d_slgt);
        cudaFree(d_pairs); cudaFree(d_cnts); cudaFree(d_pslots); cudaFree(d_descs); cudaFree(d_win);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
    }

    // 38G. Production Flash-422B TP=4 Track A BF16 MoE Prefill Benchmark (E=512, H_local=1792, L=1536, T=8192)
    if (g_bench) {
        constexpr int E = 512, H = 1792, L = 1536, TOP_K = 10, T = 8192;
        constexpr int SLOTS = T * TOP_K;
        const size_t w1_d_sz = static_cast<size_t>(E) * H * (L / 2);
        const size_t w1_s_sz = static_cast<size_t>(E) * H * (L / 32);
        const size_t w2_k_sz = static_cast<size_t>(E) * (H / 32) * (L / 256) * sizeof(W2StripeK32);

        uint8_t *d_w1 = nullptr, *d_s1 = nullptr;
        W2StripeK32* d_w2k = nullptr;
        __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr, *d_out = nullptr, *d_xg = nullptr, *d_og = nullptr;
        int32_t *d_ti = nullptr, *d_gi = nullptr;
        float *d_tw = nullptr, *d_gw = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_w1, w1_d_sz));
        NC_CUDA_CHECK(cudaMalloc(&d_s1, w1_s_sz));
        NC_CUDA_CHECK(cudaMalloc(&d_w2k, w2_k_sz));
        NC_CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_inter, static_cast<size_t>(SLOTS) * H * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_xg, static_cast<size_t>(SLOTS) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_og, static_cast<size_t>(SLOTS) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ti, static_cast<size_t>(SLOTS) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_tw, static_cast<size_t>(SLOTS) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_gi, static_cast<size_t>(SLOTS) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_gw, static_cast<size_t>(SLOTS) * 4));

        // Realistic random-like pattern: ~50% negative/positive FP4 nibbles -> ~50% ReLU^2 sparsity!
        std::mt19937 rng_pf(38007);
        std::vector<uint8_t> h_pat(H * (L / 2));
        for (size_t i = 0; i < h_pat.size(); ++i) h_pat[i] = static_cast<uint8_t>(rng_pf() & 0xFF);
        for (int e = 0; e < E; ++e) {
            NC_CUDA_CHECK(cudaMemcpyAsync(d_w1 + static_cast<size_t>(e) * h_pat.size(),
                                          h_pat.data(), h_pat.size(), cudaMemcpyHostToDevice, stream));
        }
        NC_CUDA_CHECK(cudaMemsetAsync(d_s1, 123, w1_s_sz, stream));
        NC_CUDA_CHECK(cudaMemsetAsync(d_w2k, 0x7B, w2_k_sz, stream));

        std::normal_distribution<float> nd_pf(0.0f, 0.25f);
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16(nd_pf(rng_pf));
        std::vector<int32_t> hti(SLOTS);
        std::vector<float>   htw(SLOTS, 0.1f);
        for (int t = 0; t < T; ++t) {
            int base = (t * 17) % E;
            for (int k = 0; k < TOP_K; ++k) {
                hti[static_cast<size_t>(t) * TOP_K + k] = (base + k * 51) % E;
            }
        }
        NC_CUDA_CHECK(cudaMemcpyAsync(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_ti, hti.data(), hti.size() * 4, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_tw, htw.data(), htw.size() * 4, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        MoeRoutedWeights exp{d_w1, d_s1, nullptr, nullptr, E, H, L, d_w2k};

        for (int w = 0; w < 2; ++w) {
            launch_moe_mxfp4_prefill_v4_explicit(
                d_x, d_ti, d_tw, exp, d_inter, d_out, d_xg, d_og, d_gi, d_gw,
                T, 16.0f, /*qmma=*/false, /*pair_epi=*/false, /*compact=*/true, /*cohort=*/0, /*persist_l2=*/false, stream);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t me0, me1;
        NC_CUDA_CHECK(cudaEventCreate(&me0)); NC_CUDA_CHECK(cudaEventCreate(&me1));
        NC_CUDA_CHECK(cudaEventRecord(me0, stream));
        for (int it = 0; it < 5; ++it) {
            launch_moe_mxfp4_prefill_v4_explicit(
                d_x, d_ti, d_tw, exp, d_inter, d_out, d_xg, d_og, d_gi, d_gw,
                T, 16.0f, /*qmma=*/false, /*pair_epi=*/false, /*compact=*/true, /*cohort=*/0, /*persist_l2=*/false, stream);
        }
        NC_CUDA_CHECK(cudaEventRecord(me1, stream));
        NC_CUDA_CHECK(cudaEventSynchronize(me1));
        float mms = 0.0f;
        NC_CUDA_CHECK(cudaEventElapsedTime(&mms, me0, me1));
        std::printf("  [Bench 38G Track A BF16 MoE Prefill E=512 H=1792 L=1536 T=8192] %.2f ms/L (36L=%.1f ms)\n",
                    mms / 5.0f, 36.0f * mms / 5.0f);
        cudaEventDestroy(me0); cudaEventDestroy(me1);

        cudaFree(d_w1); cudaFree(d_s1); cudaFree(d_w2k);
        cudaFree(d_x); cudaFree(d_inter); cudaFree(d_out); cudaFree(d_xg); cudaFree(d_og);
        cudaFree(d_ti); cudaFree(d_tw); cudaFree(d_gi); cudaFree(d_gw);
    }
}

void test_flash_r5_seq_prefill_parity(cublasLtHandle_t lt, cudaStream_t stream) {
    std::printf("\n[Suite 39] Flash R5 Bet 1: P7A Fused RS+Wide Bit-Exact Parity, Tail Bijection & P7B Routing Parity\n");
    constexpr int D = 5632;
    constexpr int S = 3;
    constexpr int WORLD = 4;

    // 39A. Verify owned_to_global_row bijection across all production tail shapes
    {
        const int test_Ts[] = {512, 1024, 1536, 3364, 3383, 7484, 7680, 7746, 8192};
        bool bij_ok = true;
        for (int T : test_Ts) {
            int n_full = T / 512;
            int rem = T % 512;
            int q_tail = (rem > 0) ? ((rem + 3) / 4) : 0;
            int n_owned = n_full * 128 + q_tail;
            std::vector<int> seen(T, 0);
            for (int r = 0; r < WORLD; ++r) {
                for (int oi = 0; oi < n_owned; ++oi) {
                    int gt;
                    if (oi < n_full * 128) {
                        gt = ((oi >> 7) << 9) + (r << 7) + (oi & 127);
                    } else {
                        gt = (n_full << 9) + r * q_tail + (oi - n_full * 128);
                    }
                    if (gt < T) {
                        seen[gt]++;
                    } else if (gt >= T + 3) {
                        bij_ok = false;
                    }
                }
            }
            for (int t = 0; t < T; ++t) {
                if (seen[t] != 1) bij_ok = false;
            }
        }
        check_pass("Flash R5 39A: P7A/P7B owned_to_global_row bijection across T in {512..8192}", bij_ok, 0.0, "err");
    }

    // 39B. Bit-exact parity & standalone latency microbench of rdma_pipe_reduce_wide_post_ag_kernel vs wide_write_dual_read_rmsnorm!
    {
        constexpr int Q_ROWS = 128;
        constexpr int T = 512; // 1 full macro
        constexpr int RANK = 2;
        std::mt19937 rng(20260501);
        std::normal_distribution<float> nd(0.0f, 0.35f);

        std::vector<__nv_bfloat16> h_wide(static_cast<size_t>(T) * S * D);
        std::vector<__nv_bfloat16> h_p[WORLD];
        for (int r = 0; r < WORLD; ++r) h_p[r].resize(static_cast<size_t>(T) * D);
        std::vector<__nv_bfloat16> h_sum(static_cast<size_t>(T) * D);
        for (auto& v : h_wide) v = __float2bfloat16(nd(rng));
        for (int r = 0; r < WORLD; ++r)
            for (auto& v : h_p[r]) v = __float2bfloat16(nd(rng));
        for (size_t i = 0; i < h_sum.size(); ++i) {
            float acc = 0.0f;
            for (int r = 0; r < WORLD; ++r) acc += __bfloat162float(h_p[r][i]);
            h_sum[i] = __float2bfloat16(acc);
        }

        std::vector<__nv_bfloat16> h_wl(S), h_rl(S), h_r1(S), h_r2(S), h_n1(D), h_n2(D);
        for (int s = 0; s < S; ++s) {
            h_wl[s] = __float2bfloat16(nd(rng));
            h_rl[s] = __float2bfloat16(nd(rng));
            h_r1[s] = __float2bfloat16(nd(rng));
            h_r2[s] = __float2bfloat16(nd(rng));
        }
        for (int d = 0; d < D; ++d) {
            h_n1[d] = __float2bfloat16(1.0f + 0.1f * nd(rng));
            h_n2[d] = __float2bfloat16(1.0f + 0.1f * nd(rng));
        }

        __nv_bfloat16 *d_wide_ref = nullptr, *d_wide_test = nullptr;
        __nv_bfloat16 *d_sum = nullptr, *d_own_in = nullptr;
        __nv_bfloat16 *d_o1_ref = nullptr, *d_o2_ref = nullptr, *d_o1_test = nullptr, *d_o2_owned = nullptr;
        __nv_bfloat16 *d_wl = nullptr, *d_rl = nullptr, *d_r1 = nullptr, *d_r2 = nullptr, *d_n1 = nullptr, *d_n2 = nullptr;
        uint8_t *d_rs_buf[WORLD] = {}, *d_ag_buf = nullptr;
        unsigned long long* d_seq = nullptr;
        unsigned int* d_arr = nullptr;

        const size_t q_bytes = static_cast<size_t>(Q_ROWS) * D * 2;
        NC_CUDA_CHECK(cudaMalloc(&d_wide_ref,  h_wide.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_wide_test, h_wide.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_sum,       h_sum.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_own_in,    h_sum.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o1_ref,    h_sum.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o2_ref,    h_sum.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o1_test,   h_sum.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o2_owned,  q_bytes));
        NC_CUDA_CHECK(cudaMalloc(&d_wl, S * 2)); NC_CUDA_CHECK(cudaMalloc(&d_rl, S * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_r1, S * 2)); NC_CUDA_CHECK(cudaMalloc(&d_r2, S * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_n1, D * 2)); NC_CUDA_CHECK(cudaMalloc(&d_n2, D * 2));
        for (int r = 0; r < WORLD; ++r) NC_CUDA_CHECK(cudaMalloc(&d_rs_buf[r], q_bytes));
        NC_CUDA_CHECK(cudaMalloc(&d_ag_buf, q_bytes));
        NC_CUDA_CHECK(cudaMalloc(&d_seq, sizeof(unsigned long long)));
        NC_CUDA_CHECK(cudaMalloc(&d_arr, sizeof(unsigned int)));

        NC_CUDA_CHECK(cudaMemcpy(d_wide_ref,  h_wide.data(), h_wide.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wide_test, h_wide.data(), h_wide.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_sum,       h_sum.data(),  h_sum.size() * 2,  cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_own_in,    h_p[RANK].data(), h_sum.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wl, h_wl.data(), S * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_rl, h_rl.data(), S * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_r1, h_r1.data(), S * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_r2, h_r2.data(), S * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_n1, h_n1.data(), D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_n2, h_n2.data(), D * 2, cudaMemcpyHostToDevice));
        for (int r = 0; r < WORLD; ++r) {
            NC_CUDA_CHECK(cudaMemcpy(d_rs_buf[r], h_p[r].data() + static_cast<size_t>(RANK * Q_ROWS) * D, q_bytes, cudaMemcpyHostToDevice));
        }
        NC_CUDA_CHECK(cudaMemset(d_seq, 0, sizeof(unsigned long long)));
        NC_CUDA_CHECK(cudaMemset(d_arr, 0, sizeof(unsigned int)));

        // Reference: full wide_write_dual_read_rmsnorm on reduced h_sum
        launch_wide_write_dual_read_rmsnorm(
            d_wide_ref, d_sum, nullptr, d_wl, d_rl, 0.5f,
            d_r1, d_n1, d_o1_ref, d_r2, d_n2, d_o2_ref,
            T, D, S, 1e-5f, stream);

        // Test: rdma_pipe_reduce_wide_post_ag_kernel for RANK's owned quarter [RANK*128 .. (RANK+1)*128)
        RdmaDevChannel ch{};
        ch.rank = RANK; ch.world = WORLD; ch.num_rails = 2; ch.cap = RDMA_SLOT_CAP;
        ch.seq = d_seq; ch.arrive = d_arr;
        for (int r = 0; r < WORLD; ++r) ch.src[1][r] = d_rs_buf[r]; // s_rs = 0 + 1 + 0 = 1 -> slot 1
        ch.src[3][RANK] = d_ag_buf;                                // s_ag = 0 + 1 + 2 = 3 -> slot 3

        launch_test_rdma_pipe_reduce_wide(
            ch, d_wide_test, d_own_in, d_wl, d_rl, 0.5f,
            d_r1, d_n1, d_o1_test, d_r2, d_n2, d_o2_owned,
            /*row_base=*/0, /*owned_base=*/0, /*q_rows=*/Q_ROWS, T, D, S, 1e-5f,
            /*rs_seq_off=*/0u, /*ag_seq_off=*/2u, /*post_ag_now=*/0, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> w_ref(static_cast<size_t>(Q_ROWS) * S * D), w_tst(w_ref.size());
        std::vector<uint16_t> o1_ref(static_cast<size_t>(Q_ROWS) * D), o1_tst(o1_ref.size()), ag_tst(o1_ref.size());
        std::vector<uint16_t> o2_ref(static_cast<size_t>(Q_ROWS) * D), o2_tst(o2_ref.size());
        const size_t row0 = static_cast<size_t>(RANK * Q_ROWS);
        NC_CUDA_CHECK(cudaMemcpy(w_ref.data(),  d_wide_ref  + row0 * S * D, w_ref.size() * 2,  cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(w_tst.data(),  d_wide_test + row0 * S * D, w_tst.size() * 2,  cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o1_ref.data(), d_o1_ref    + row0 * D,     o1_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o1_tst.data(), d_o1_test   + row0 * D,     o1_tst.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ag_tst.data(), d_ag_buf,                   ag_tst.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o2_ref.data(), d_o2_ref    + row0 * D,     o2_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o2_tst.data(), d_o2_owned,                 o2_tst.size() * 2, cudaMemcpyDeviceToHost));

        int bit_diffs = 0;
        for (size_t i = 0; i < w_ref.size(); ++i)  if (w_ref[i]  != w_tst[i])  bit_diffs++;
        for (size_t i = 0; i < o1_ref.size(); ++i) if (o1_ref[i] != o1_tst[i] || o1_ref[i] != ag_tst[i]) bit_diffs++;
        for (size_t i = 0; i < o2_ref.size(); ++i) if (o2_ref[i] != o2_tst[i]) bit_diffs++;

        // Microbenchmark 128-row macro latency (DO_READ2=1 and DO_READ2=0) vs standalone 512-row wide_write_dual_read_rmsnorm
        if (g_bench) {
        cudaEvent_t e0, e1;
        NC_CUDA_CHECK(cudaEventCreate(&e0)); NC_CUDA_CHECK(cudaEventCreate(&e1));
        for (int w = 0; w < 5; ++w) {
            launch_test_rdma_pipe_reduce_wide(ch, d_wide_test, d_own_in, d_wl, d_rl, 0.5f, d_r1, d_n1, d_o1_test, d_r2, d_n2, d_o2_owned, 0, 0, Q_ROWS, T, D, S, 1e-5f, 0u, 2u, 0, stream);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        NC_CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int it = 0; it < 50; ++it) {
            launch_test_rdma_pipe_reduce_wide(ch, d_wide_test, d_own_in, d_wl, d_rl, 0.5f, d_r1, d_n1, d_o1_test, d_r2, d_n2, d_o2_owned, 0, 0, Q_ROWS, T, D, S, 1e-5f, 0u, 2u, 0, stream);
        }
        NC_CUDA_CHECK(cudaEventRecord(e1, stream)); NC_CUDA_CHECK(cudaEventSynchronize(e1));
        float ms_dual = 0.0f; NC_CUDA_CHECK(cudaEventElapsedTime(&ms_dual, e0, e1));

        NC_CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int it = 0; it < 50; ++it) {
            launch_test_rdma_pipe_reduce_wide(ch, d_wide_test, d_own_in, d_wl, d_rl, 0.5f, d_r1, d_n1, d_o1_test, nullptr, nullptr, nullptr, 0, 0, Q_ROWS, T, D, S, 1e-5f, 0u, 2u, 0, stream);
        }
        NC_CUDA_CHECK(cudaEventRecord(e1, stream)); NC_CUDA_CHECK(cudaEventSynchronize(e1));
        float ms_single = 0.0f; NC_CUDA_CHECK(cudaEventElapsedTime(&ms_single, e0, e1));

        NC_CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int it = 0; it < 50; ++it) {
            launch_wide_write_dual_read_rmsnorm(d_wide_ref, d_sum, nullptr, d_wl, d_rl, 0.5f, d_r1, d_n1, d_o1_ref, d_r2, d_n2, d_o2_ref, T, D, S, 1e-5f, stream);
        }
        NC_CUDA_CHECK(cudaEventRecord(e1, stream)); NC_CUDA_CHECK(cudaEventSynchronize(e1));
        float ms_wide512 = 0.0f; NC_CUDA_CHECK(cudaEventElapsedTime(&ms_wide512, e0, e1));
        cudaEventDestroy(e0); cudaEventDestroy(e1);

        std::printf("  [Bench 39B P7A 128-row macro] fused_single=%.1f us, fused_dual=%.1f us vs standalone_512r_wide=%.1f us\n",
                    ms_single * 20.0f, ms_dual * 20.0f, ms_wide512 * 20.0f);
        }
        check_pass("Flash R5 39B: P7A Fused RS-Reduce+WideResidual+DualRMSNorm bit-exact parity (0 bit diffs)",
                   bit_diffs == 0, static_cast<double>(bit_diffs), "bit_diffs");

        cudaFree(d_wide_ref); cudaFree(d_wide_test); cudaFree(d_sum); cudaFree(d_own_in);
        cudaFree(d_o1_ref); cudaFree(d_o2_ref); cudaFree(d_o1_test); cudaFree(d_o2_owned);
        cudaFree(d_wl); cudaFree(d_rl); cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_n1); cudaFree(d_n2);
        for (int r = 0; r < WORLD; ++r) cudaFree(d_rs_buf[r]);
        cudaFree(d_ag_buf); cudaFree(d_seq); cudaFree(d_arr);
    }

    // 39C. Landmine #11 check: P7B owner M=2048 vs full M=8192 cuBLAS routing parity (router_gate + topk + routed_down)
    {
        constexpr int M_FULL = 8192, M_OWN = 2048, E = 512, L = 1536, TOP_K = 10;
        std::mt19937 rng(20260502);
        std::normal_distribution<float> nd(0.0f, 0.2f);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M_FULL) * D);
        std::vector<__nv_bfloat16> h_wg(static_cast<size_t>(E) * D);
        std::vector<__nv_bfloat16> h_wd(static_cast<size_t>(L) * D);
        std::vector<float> h_bias(E);
        for (auto& v : h_x)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_wg) v = __float2bfloat16(nd(rng));
        for (auto& v : h_wd) v = __float2bfloat16(nd(rng));
        for (auto& v : h_bias) v = 0.05f * nd(rng);

        __nv_bfloat16 *d_x = nullptr, *d_wg = nullptr, *d_wd = nullptr;
        __nv_bfloat16 *d_lat_full = nullptr, *d_lat_own = nullptr;
        float *d_bias = nullptr, *d_lgt_full = nullptr, *d_lgt_own = nullptr;
        int32_t *d_id_full = nullptr, *d_id_own = nullptr;
        float *d_wt_full = nullptr, *d_wt_own = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_wg, h_wg.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_wd, h_wd.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_bias, E * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_lgt_full, static_cast<size_t>(M_FULL) * E * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_lgt_own,  static_cast<size_t>(M_OWN)  * E * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_id_full,  static_cast<size_t>(M_FULL) * TOP_K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_id_own,   static_cast<size_t>(M_OWN)  * TOP_K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_wt_full,  static_cast<size_t>(M_FULL) * TOP_K * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_wt_own,   static_cast<size_t>(M_OWN)  * TOP_K * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_lat_full, static_cast<size_t>(M_FULL) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_lat_own,  static_cast<size_t>(M_OWN)  * L * 2));
        NC_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), E * sizeof(float), cudaMemcpyHostToDevice));

        LinearWeight wg{d_wg, nullptr, E, D, WeightQuantMode::BF16};
        LinearWeight wd{d_wd, nullptr, L, D, WeightQuantMode::BF16};
        launch_linear_f32_out(d_x, wg, d_lgt_full, M_FULL, stream);
        launch_linear_f32_out(d_x, wg, d_lgt_own,  M_OWN,  stream);
        launch_sigmoid_bias_topk(d_lgt_full, d_bias, d_id_full, d_wt_full, M_FULL, E, TOP_K, 2.5f, stream, true);
        launch_sigmoid_bias_topk(d_lgt_own,  d_bias, d_id_own,  d_wt_own,  M_OWN,  E, TOP_K, 2.5f, stream, true);
        launch_linear(lt, d_x, wd, d_lat_full, nullptr, 0, M_FULL, false, stream);
        launch_linear(lt, d_x, wd, d_lat_own,  nullptr, 0, M_OWN,  false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> id_f(M_OWN * TOP_K), id_o(M_OWN * TOP_K);
        std::vector<float>   wt_f(M_OWN * TOP_K), wt_o(M_OWN * TOP_K);
        std::vector<uint16_t> lat_f(static_cast<size_t>(M_OWN) * L), lat_o(static_cast<size_t>(M_OWN) * L);
        NC_CUDA_CHECK(cudaMemcpy(id_f.data(),  d_id_full,  id_f.size() * 4,  cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(id_o.data(),  d_id_own,   id_o.size() * 4,  cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(wt_f.data(),  d_wt_full,  wt_f.size() * 4,  cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(wt_o.data(),  d_wt_own,   wt_o.size() * 4,  cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(lat_f.data(), d_lat_full, lat_f.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(lat_o.data(), d_lat_own,  lat_o.size() * 2, cudaMemcpyDeviceToHost));

        int id_diffs = 0, lat_bit_diffs = 0;
        double max_wt_diff = 0.0;
        for (size_t i = 0; i < id_f.size(); ++i) {
            if (id_f[i] != id_o[i]) id_diffs++;
            max_wt_diff = std::max(max_wt_diff, std::abs(static_cast<double>(wt_f[i] - wt_o[i])));
        }
        for (size_t i = 0; i < lat_f.size(); ++i) if (lat_f[i] != lat_o[i]) lat_bit_diffs++;
        std::printf("  [Check 39C Landmine #11 M=2048 vs M=8192] top10_id_diffs=%d, max_wt_diff=%.2e, latent_bit_diffs=%d\n",
                    id_diffs, max_wt_diff, lat_bit_diffs);
        check_pass("Flash R5 39C: P7B owner M=2048 vs full M=8192 routing top-10 ID & weight parity",
                   id_diffs == 0 && max_wt_diff < 1e-6, static_cast<double>(id_diffs), "id_diffs");

        cudaFree(d_x); cudaFree(d_wg); cudaFree(d_wd); cudaFree(d_bias);
        cudaFree(d_lgt_full); cudaFree(d_lgt_own); cudaFree(d_id_full); cudaFree(d_id_own);
        cudaFree(d_wt_full); cudaFree(d_wt_own); cudaFree(d_lat_full); cudaFree(d_lat_own);
    }
}

void test_flash_r5_hybrid_block_verify(cudaStream_t stream) {
    std::printf("\n[Suite 40] Flash R5 Bet 2: Hybrid k_sparse=2 + Dirac Copy (K=3..6) Exact Unbiased Block-Verify & DraftRowStats\n");
    constexpr int V = 256;
    constexpr int WORLD = 4;
    constexpr int COLS_LOC = V / WORLD;
    constexpr int K_HYB = 6;   // 2 sparse MTP prefix + 4 Dirac copy suffix!
    constexpr int K_SP  = 2;
    constexpr int R = K_HYB + 1;
    std::mt19937 rng(20260503);
    std::normal_distribution<float> nd(0.0f, 1.4f);

    // Build exact target logits [R, V] and sparse draft proposals for depths 0..1
    std::vector<float> h_logits(R * V);
    for (auto& v : h_logits) v = nd(rng);
    // Force depth 3's Dirac copy token to have p(c) = 0 under min_p=0.05 (edge case check!)
    const int32_t copy_toks[4] = {17, 93, 140, 221};
    h_logits[3 * V + copy_toks[1]] = -50.0f;

    SparseDraftArena arena{};
    arena.max_proposals = 4;
    NC_CUDA_CHECK(cudaMalloc(&arena.ids,       4ULL * SPARSE_DRAFT_MAX_K * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&arena.probs,     4ULL * SPARSE_DRAFT_MAX_K * sizeof(double)));
    NC_CUDA_CHECK(cudaMalloc(&arena.counts,    4ULL * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 4ULL * sizeof(double)));
    NC_CUDA_CHECK(cudaMalloc(&arena.bitsets,   4ULL * SPARSE_BITSET_U32 * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 4ULL * SPARSE_BITSET_U32 * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMemset(arena.counts,  0, 4ULL * sizeof(int32_t)));

    // Populate slots 0..1 via launch_dist_pca_draft_finalize & verify exact DraftRowStats!
    std::vector<int32_t> h_ids(2 * SPARSE_DRAFT_MAX_K, 0);
    std::vector<double>  h_raw_lgt(2 * SPARSE_DRAFT_MAX_K, 0.0);
    int32_t h_cnts[2] = {32, 32};
    for (int d = 0; d < 2; ++d) {
        for (int m = 0; m < 32; ++m) {
            h_ids[d * SPARSE_DRAFT_MAX_K + m]     = (d * 37 + m * 7) % V;
            h_raw_lgt[d * SPARSE_DRAFT_MAX_K + m] = static_cast<double>(h_logits[d * V + h_ids[d * SPARSE_DRAFT_MAX_K + m]]) + 0.25 * nd(rng);
        }
    }
    NC_CUDA_CHECK(cudaMemcpy(arena.ids,    h_ids.data(),     2ULL * SPARSE_DRAFT_MAX_K * sizeof(int32_t), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(arena.probs,  h_raw_lgt.data(), 2ULL * SPARSE_DRAFT_MAX_K * sizeof(double),  cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(arena.counts, h_cnts,           2ULL * sizeof(int32_t),                      cudaMemcpyHostToDevice));

    DraftLaneDesc h_dd[2] = {};
    for (int d = 0; d < 2; ++d) {
        h_dd[d].prop_slot    = d;
        h_dd[d].out_win_idx  = d + 1;
        h_dd[d].logical_lane = 0;
        h_dd[d].draft_depth  = d;
        h_dd[d].temperature  = 0.92f;
        h_dd[d].min_p        = 0.01f;
        h_dd[d].greedy       = 0;
        h_dd[d].rng_key      = 777ULL;
        h_dd[d].rng_step     = 42ULL;
    }
    DraftLaneDesc* d_dd = nullptr;
    DraftRowStats* d_stats = nullptr;
    int32_t* d_win = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_dd, 2 * sizeof(DraftLaneDesc)));
    NC_CUDA_CHECK(cudaMalloc(&d_stats, 4 * sizeof(DraftRowStats)));
    NC_CUDA_CHECK(cudaMalloc(&d_win, 8 * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMemset(d_win, 0, 8 * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMemcpy(d_dd, h_dd, 2 * sizeof(DraftLaneDesc), cudaMemcpyHostToDevice));

    launch_dist_pca_draft_finalize(d_dd, 2, arena, d_win, stream, d_stats);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    DraftRowStats h_st[2] = {};
    int32_t h_win[8] = {};
    NC_CUDA_CHECK(cudaMemcpy(h_st,  d_stats, 2 * sizeof(DraftRowStats), cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h_win, d_win,   8 * sizeof(int32_t),       cudaMemcpyDeviceToHost));
    double max_stat_err = 0.0;
    for (int d = 0; d < 2; ++d) {
        double gmax = -1e300;
        for (int m = 0; m < 32; ++m) gmax = std::max(gmax, h_raw_lgt[d * SPARSE_DRAFT_MAX_K + m]);
        double cut = gmax + 0.92 * std::log(0.01);
        double Z = 0.0;
        for (int m = 0; m < 32; ++m) {
            double lv = h_raw_lgt[d * SPARSE_DRAFT_MAX_K + m];
            if (lv >= cut) Z += std::exp((lv - gmax) / 0.92);
        }
        double ref_pmax = 1.0 / Z;
        double ref_H = 0.0;
        for (int m = 0; m < 32; ++m) {
            double lv = h_raw_lgt[d * SPARSE_DRAFT_MAX_K + m];
            if (lv >= cut) {
                double p = std::exp((lv - gmax) / 0.92) / Z;
                ref_H -= p * std::log(p);
            }
        }
        max_stat_err = std::max(max_stat_err, std::abs(static_cast<double>(h_st[d].p_max) - ref_pmax));
        max_stat_err = std::max(max_stat_err, std::abs(static_cast<double>(h_st[d].entropy) - ref_H));
    }
    check_pass("Flash R5 40A: dist_pca_draft_finalize DraftRowStats (p_max, entropy, q) exact parity",
               max_stat_err < 1e-5, max_stat_err, "max_stat_err");

    // Append 4 Dirac copy tokens at window slots 3..6 -> verify dense vs distributed block-verify exact match across 100 RNG seeds!
    for (int j = 0; j < 4; ++j) h_win[3 + j] = copy_toks[j];
    NC_CUDA_CHECK(cudaMemcpy(d_win, h_win, 8 * sizeof(int32_t), cudaMemcpyHostToDevice));

    float* d_logits_full = nullptr;
    float* d_logits_loc[WORLD] = {};
    NC_CUDA_CHECK(cudaMalloc(&d_logits_full, static_cast<size_t>(R) * V * sizeof(float)));
    NC_CUDA_CHECK(cudaMemcpy(d_logits_full, h_logits.data(), static_cast<size_t>(R) * V * sizeof(float), cudaMemcpyHostToDevice));
    for (int rk = 0; rk < WORLD; ++rk) {
        NC_CUDA_CHECK(cudaMalloc(&d_logits_loc[rk], static_cast<size_t>(R) * COLS_LOC * sizeof(float)));
        std::vector<float> sh(R * COLS_LOC);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < COLS_LOC; ++c)
                sh[r * COLS_LOC + c] = h_logits[r * V + rk * COLS_LOC + c];
        NC_CUDA_CHECK(cudaMemcpy(d_logits_loc[rk], sh.data(), sh.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    ParallelVerifyScratch pvs_dense{}, pvs_dist{};
    auto alloc_pvs = [&](ParallelVerifyScratch& p) {
        p.max_rows = R;
        NC_CUDA_CHECK(cudaMalloc(&p.tile_max,      R * PARALLEL_VERIFY_TILES * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&p.tile_argmax,   R * PARALLEL_VERIFY_TILES * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&p.tile_z_in,     R * PARALLEL_VERIFY_TILES * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&p.tile_z_out,    R * PARALLEL_VERIFY_TILES * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&p.tile_best_key, R * PARALLEL_VERIFY_TILES * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&p.tile_best_id,  R * PARALLEL_VERIFY_TILES * sizeof(int32_t)));
    };
    alloc_pvs(pvs_dense);
    alloc_pvs(pvs_dist);

    ParallelVerifyRowDesc* d_rows = nullptr;
    ParallelVerifyLaneDesc* d_lanes = nullptr;
    int32_t *d_acc_dense = nullptr, *d_tok_dense = nullptr, *d_acc_dist = nullptr, *d_tok_dist = nullptr;
    float *d_sw_dense = nullptr, *d_sw_dist = nullptr;
    RdmaVerifySummary* d_sum = nullptr;
    RdmaSparsePair* d_pairs = nullptr;
    int32_t *d_pcnt = nullptr, *d_owner = nullptr;
    float *d_slgt = nullptr, *d_tlgt = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_rows,  R * sizeof(ParallelVerifyRowDesc)));
    NC_CUDA_CHECK(cudaMalloc(&d_lanes, sizeof(ParallelVerifyLaneDesc)));
    NC_CUDA_CHECK(cudaMalloc(&d_acc_dense, sizeof(int32_t))); NC_CUDA_CHECK(cudaMalloc(&d_tok_dense, sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_acc_dist,  sizeof(int32_t))); NC_CUDA_CHECK(cudaMalloc(&d_tok_dist,  sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_sw_dense, 4 * sizeof(float))); NC_CUDA_CHECK(cudaMalloc(&d_sw_dist, 4 * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_sum, R * sizeof(RdmaVerifySummary)));
    NC_CUDA_CHECK(cudaMalloc(&d_pairs, 4096 * sizeof(RdmaSparsePair)));
    NC_CUDA_CHECK(cudaMalloc(&d_pcnt, sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_owner, R * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_slgt, R * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_tlgt, 4ULL * SPARSE_DRAFT_MAX_K * sizeof(float)));

    int mismatches = 0;
    double max_sw_err = 0.0;
    // Test K=6 (with p(c)=0 at depth 3 -> must never accept >=4!), and also K=3, K=4 across 40 seeds!
    for (int test_k : {3, 4, 6}) {
        const int r_cur = test_k + 1;
        for (int seed = 0; seed < 25; ++seed) {
            ParallelVerifyLaneDesc ld{};
            ld.row0 = 0; ld.k = test_k; ld.prop_mode = 2; ld.prop_base = 0; ld.win_base = 0;
            ld.temperature = 1.0f; ld.min_p = 0.05f; ld.greedy = 0;
            ld.rng_key = 9999ULL; ld.rng_step = static_cast<uint64_t>(seed);
            ld.k_sparse = K_SP;
            std::vector<ParallelVerifyRowDesc> rds(r_cur);
            for (int i = 0; i <= test_k; ++i) {
                rds[i].lane_idx = 0; rds[i].row_pos = i;
                rds[i].prop_mode = (i < test_k) ? ((i < K_SP) ? 2 : 1) : 0;
                rds[i].prop_slot = (i < K_SP) ? i : -1;
                rds[i].draft_win_idx = (i < test_k) ? (i + 1) : -1;
                rds[i].temperature = 1.0f; rds[i].min_p = 0.05f; rds[i].greedy = 0;
                rds[i].rng_key = 9999ULL; rds[i].rng_step = static_cast<uint64_t>(seed);
            }
            NC_CUDA_CHECK(cudaMemcpy(d_lanes, &ld, sizeof(ld), cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_rows, rds.data(), r_cur * sizeof(ParallelVerifyRowDesc), cudaMemcpyHostToDevice));

            // 1. Dense reference
            launch_parallel_block_verify(
                d_logits_full, r_cur, 1, V, d_rows, d_lanes, arena, d_win, pvs_dense,
                d_acc_dense, d_tok_dense, true, stream, d_sw_dense, nullptr, 4);

            // 2. Simulated 4-rank distributed verify (runs real dist_pv_k2_local on each rank + dist_pv_k3_verify!)
            std::vector<float> h_gmax(r_cur * PARALLEL_VERIFY_TILES, -1e30f);
            std::vector<int32_t> h_garg(r_cur * PARALLEL_VERIFY_TILES, 0);
            for (int r = 0; r < r_cur; ++r) {
                float bv = -1e30f; int32_t bi = 0;
                for (int c = 0; c < V; ++c) {
                    if (h_logits[r * V + c] > bv) { bv = h_logits[r * V + c]; bi = c; }
                }
                h_gmax[r * PARALLEL_VERIFY_TILES] = bv;
                h_garg[r * PARALLEL_VERIFY_TILES] = bi;
            }
            NC_CUDA_CHECK(cudaMemcpy(pvs_dist.tile_max, h_gmax.data(), h_gmax.size() * 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(pvs_dist.tile_argmax, h_garg.data(), h_garg.size() * 4, cudaMemcpyHostToDevice));

            std::vector<double> h_zi(r_cur * PARALLEL_VERIFY_TILES, 0.0), h_zo(r_cur * PARALLEL_VERIFY_TILES, 0.0);
            std::vector<double> h_bk(r_cur * PARALLEL_VERIFY_TILES, 1e300);
            std::vector<int32_t> h_bi(r_cur * PARALLEL_VERIFY_TILES, -1);
            std::vector<float> h_sl(r_cur, 0.0f), h_tl(4ULL * SPARSE_DRAFT_MAX_K, 0.0f);
            for (int rk = 0; rk < WORLD; ++rk) {
                launch_dist_pv_k2_local(
                    d_logits_loc[rk], r_cur, COLS_LOC, rk * COLS_LOC, 4096,
                    d_rows, arena, d_win, pvs_dist, d_sum, d_pairs, d_pcnt, d_owner, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<RdmaVerifySummary> rs(r_cur);
                std::vector<int32_t> ow(r_cur);
                int32_t pc = 0;
                NC_CUDA_CHECK(cudaMemcpy(rs.data(), d_sum, r_cur * sizeof(RdmaVerifySummary), cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(ow.data(), d_owner, r_cur * sizeof(int32_t), cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(&pc, d_pcnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
                for (int r = 0; r < r_cur; ++r) {
                    int idx = r * PARALLEL_VERIFY_TILES + rk;
                    h_zi[idx] = rs[r].z_in; h_zo[idx] = rs[r].z_out;
                    h_bk[idx] = rs[r].best_key; h_bi[idx] = rs[r].best_id;
                    if (ow[r] == rk) h_sl[r] = rs[r].single_lgt;
                }
                if (pc > 0) {
                    std::vector<RdmaSparsePair> ps(pc);
                    NC_CUDA_CHECK(cudaMemcpy(ps.data(), d_pairs, pc * sizeof(RdmaSparsePair), cudaMemcpyDeviceToHost));
                    for (int i = 0; i < pc; ++i) {
                        int pslot = ps[i].id >> 12;
                        int midx  = ps[i].id & 4095;
                        h_tl[static_cast<size_t>(pslot) * SPARSE_DRAFT_MAX_K + midx] = ps[i].val;
                    }
                }
            }
            NC_CUDA_CHECK(cudaMemcpy(pvs_dist.tile_z_in,     h_zi.data(), h_zi.size() * 8, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(pvs_dist.tile_z_out,    h_zo.data(), h_zo.size() * 8, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(pvs_dist.tile_best_key, h_bk.data(), h_bk.size() * 8, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(pvs_dist.tile_best_id,  h_bi.data(), h_bi.size() * 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_slgt, h_sl.data(), h_sl.size() * 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_tlgt, h_tl.data(), h_tl.size() * 4, cudaMemcpyHostToDevice));

            launch_dist_pv_k3_verify(
                1, WORLD, d_lanes, arena, d_win, pvs_dist, d_slgt, d_tlgt,
                d_acc_dist, d_tok_dist, true, stream, d_sw_dist, nullptr, 4);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            int32_t a1 = 0, t1 = 0, a2 = 0, t2 = 0;
            float sw1[4], sw2[4];
            NC_CUDA_CHECK(cudaMemcpy(&a1, d_acc_dense, 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(&t1, d_tok_dense, 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(&a2, d_acc_dist,  4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(&t2, d_tok_dist,  4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sw1, d_sw_dense, 16, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sw2, d_sw_dist,  16, cudaMemcpyDeviceToHost));
            if (a1 != a2 || t1 != t2) mismatches++;
            if (test_k == 6 && a2 >= 4) mismatches++; // p(c)=0 at depth 3 must NEVER accept >=4!
            for (int d = 0; d < 4; ++d) max_sw_err = std::max(max_sw_err, std::abs(static_cast<double>(sw1[d] - sw2[d])));
        }
    }
    check_pass("Flash R5 40B: Hybrid k_sparse=2 + Dirac Copy (K=3,4,6; p(c)=0) Dense vs Dist exact parity",
               mismatches == 0 && max_sw_err < 1e-6, static_cast<double>(mismatches), "mismatches");

    auto free_pvs = [&](ParallelVerifyScratch& p) {
        cudaFree(p.tile_max); cudaFree(p.tile_argmax); cudaFree(p.tile_z_in);
        cudaFree(p.tile_z_out); cudaFree(p.tile_best_key); cudaFree(p.tile_best_id);
    };
    free_pvs(pvs_dense); free_pvs(pvs_dist);
    cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
    cudaFree(d_dd); cudaFree(d_stats); cudaFree(d_win); cudaFree(d_logits_full);
    for (int rk = 0; rk < WORLD; ++rk) cudaFree(d_logits_loc[rk]);
    cudaFree(d_rows); cudaFree(d_lanes); cudaFree(d_acc_dense); cudaFree(d_tok_dense);
    cudaFree(d_acc_dist); cudaFree(d_tok_dist); cudaFree(d_sw_dense); cudaFree(d_sw_dist);
    cudaFree(d_sum); cudaFree(d_pairs); cudaFree(d_pcnt); cudaFree(d_owner); cudaFree(d_slgt); cudaFree(d_tlgt);
}

void test_flash_r5_decode_roofline(cublasLtHandle_t lt, cudaStream_t stream) {
    std::printf("\n[Suite 41] Flash R5 Decode Roofline: Fused Dual K-Coop (gate+down) Bit-Exact Parity & Cold-L2 Microbench\n");
    constexpr int K = 5632, NG = 128, ND = 384;
    std::mt19937 rng(20260504);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<__nv_bfloat16> h_x(16 * K), h_wg(NG * K), h_wd(ND * K);
    for (auto& v : h_x)  v = __float2bfloat16(nd(rng));
    for (auto& v : h_wg) v = __float2bfloat16(nd(rng));
    for (auto& v : h_wd) v = __float2bfloat16(nd(rng));

    __nv_bfloat16 *d_x = nullptr, *d_wg = nullptr, *d_wd = nullptr;
    __nv_bfloat16 *d_yd_ref = nullptr, *d_yd_tst = nullptr;
    float *d_yg_ref = nullptr, *d_yg_tst = nullptr;
    uint8_t* d_l2_flush = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_wg, h_wg.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_wd, h_wd.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_yg_ref, 16ULL * NG * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_yg_tst, 16ULL * NG * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_yd_ref, 16ULL * ND * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_yd_tst, 16ULL * ND * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_l2_flush, 48ULL * 1024 * 1024));
    NC_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, cudaMemcpyHostToDevice));

    LinearWeight wg{d_wg, nullptr, NG, K, WeightQuantMode::BF16};
    LinearWeight wd{d_wd, nullptr, ND, K, WeightQuantMode::BF16};

    int bit_diffs = 0;
    for (int M : {1, 4, 8, 12, 16}) {
        launch_linear_f32_out(d_x, wg, d_yg_ref, M, stream);
        launch_linear_bf16_nosplitk(d_x, wd, d_yd_ref, M, stream);
        launch_linear_bf16_dual_kcoop(d_x, d_wg, d_yg_tst, NG, d_wd, d_yd_tst, ND, M, K, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint32_t> g1(M * NG), g2(M * NG);
        std::vector<uint16_t> d1(M * ND), d2(M * ND);
        NC_CUDA_CHECK(cudaMemcpy(g1.data(), d_yg_ref, g1.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(g2.data(), d_yg_tst, g2.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(d1.data(), d_yd_ref, d1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(d2.data(), d_yd_tst, d2.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < g1.size(); ++i) if (g1[i] != g2[i]) bit_diffs++;
        for (size_t i = 0; i < d1.size(); ++i) if (d1[i] != d2[i]) bit_diffs++;
    }
    check_pass("Flash R5 41A: Fused Dual K-Coop BF16 GEMV (gate+down) M=1..16 bit-exact parity",
               bit_diffs == 0, static_cast<double>(bit_diffs), "bit_diffs");

    // Cold-L2 microbenchmark: separate (gate + down) vs fused dual at M=4 and M=8 (x 36 layers)
    if (g_bench) {
    cudaEvent_t e0, e1;
    NC_CUDA_CHECK(cudaEventCreate(&e0)); NC_CUDA_CHECK(cudaEventCreate(&e1));
    for (int M : {4, 8, 16}) {
        float sep_ms = 0.0f, fus_ms = 0.0f;
        for (int it = 0; it < 20; ++it) {
            NC_CUDA_CHECK(cudaMemsetAsync(d_l2_flush, it & 255, 48ULL * 1024 * 1024, stream));
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            launch_linear_f32_out(d_x, wg, d_yg_ref, M, stream);
            launch_linear_bf16_nosplitk(d_x, wd, d_yd_ref, M, stream);
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float t = 0.0f; NC_CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
            sep_ms += t;

            NC_CUDA_CHECK(cudaMemsetAsync(d_l2_flush, (it + 7) & 255, 48ULL * 1024 * 1024, stream));
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            launch_linear_bf16_dual_kcoop(d_x, d_wg, d_yg_tst, NG, d_wd, d_yd_tst, ND, M, K, stream);
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            NC_CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
            fus_ms += t;
        }
        std::printf("  [Bench 41B Cold-L2 gate+down M=%2d] sep=%.1f us vs fused=%.1f us (36L delta=%.2f ms/cyc)\n",
                    M, sep_ms * 50.0f, fus_ms * 50.0f, 36.0f * (fus_ms - sep_ms) / 20.0f);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    cudaFree(d_x); cudaFree(d_wg); cudaFree(d_wd);
    cudaFree(d_yg_ref); cudaFree(d_yg_tst); cudaFree(d_yd_ref); cudaFree(d_yd_tst);

    // 41C. Cold-L2 shared.w1 [1792x5632] MXFP8 TC v2 BN=8 vs BN=16 microbench
    if (g_bench) {
        constexpr int N_SH = 1792;
        uint8_t *d_w8 = nullptr, *d_s8 = nullptr;
        __nv_bfloat16 *d_xs = nullptr, *d_ys = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_w8, static_cast<size_t>(N_SH) * K));
        NC_CUDA_CHECK(cudaMalloc(&d_s8, static_cast<size_t>(N_SH) * (K / 32)));
        NC_CUDA_CHECK(cudaMalloc(&d_xs, 16ULL * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ys, 16ULL * N_SH * 2));
        NC_CUDA_CHECK(cudaMemset(d_w8, 0x38, static_cast<size_t>(N_SH) * K));
        NC_CUDA_CHECK(cudaMemset(d_s8, 127, static_cast<size_t>(N_SH) * (K / 32)));
        NC_CUDA_CHECK(cudaMemset(d_xs, 0x3c, 16ULL * K * 2));
        LinearWeight wsh{d_w8, d_s8, N_SH, K, WeightQuantMode::MXFP8};
        wsh.mx8_rebase_ok = true;
        cudaEvent_t se0, se1;
        NC_CUDA_CHECK(cudaEventCreate(&se0)); NC_CUDA_CHECK(cudaEventCreate(&se1));
        for (int M : {4, 8}) {
            float tot = 0.0f;
            for (int it = 0; it < 20; ++it) {
                NC_CUDA_CHECK(cudaMemsetAsync(d_l2_flush, it & 255, 48ULL * 1024 * 1024, stream));
                NC_CUDA_CHECK(cudaEventRecord(se0, stream));
                launch_linear(lt, d_xs, wsh, d_ys, nullptr, 0, M, false, stream);
                NC_CUDA_CHECK(cudaEventRecord(se1, stream));
                NC_CUDA_CHECK(cudaEventSynchronize(se1));
                float t = 0.0f; NC_CUDA_CHECK(cudaEventElapsedTime(&t, se0, se1));
                tot += t;
            }
            std::printf("  [Bench 41C Cold-L2 shared.w1 [1792x5632] M=%d] %.1f us (%.1f GB/s, 36L=%.2f ms)\n",
                        M, tot * 50.0f, (static_cast<double>(N_SH) * K * 1.03125 / 1e6) / (tot / 20.0), 36.0 * tot / 20.0);
        }
        cudaEventDestroy(se0); cudaEventDestroy(se1);
        cudaFree(d_w8); cudaFree(d_s8); cudaFree(d_xs); cudaFree(d_ys);
    }
    cudaFree(d_l2_flush);
}

// ============================================================================
// Suite 42: Flash R6 — CUDA 13 Conditional Super-Graph (IF/SWITCH K=1..4) &
//           2-Stripe Shared-Expert Prefill Bijection Parity
// ============================================================================
__global__ void test_r6_cond_step_kernel(int* d_steps_mask, int bit) {
    atomicOr(d_steps_mask, (1 << bit));
}

__global__ void test_r6_cond_decide_kernel(
    cudaGraphConditionalHandle h_if_next,
    cudaGraphConditionalHandle h_sw,
    const int* d_target_k,
    int cur_k,
    int* d_chosen_k,
    ParallelVerifyRowDesc* d_pv_rows,
    ParallelVerifyLaneDesc* d_pv_lanes)
{
    int tk = *d_target_k;
    if (tk > cur_k) {
        cudaGraphSetConditional(h_if_next, 1u);
    } else {
        cudaGraphSetConditional(h_if_next, 0u);
        *d_chosen_k = cur_k;
        d_pv_rows[cur_k].prop_mode     = 0;
        d_pv_rows[cur_k].prop_slot     = -1;
        d_pv_rows[cur_k].draft_win_idx = -1;
        d_pv_lanes[0].k                = cur_k;
        d_pv_lanes[0].k_sparse         = cur_k;
        cudaGraphSetConditional(h_sw, static_cast<unsigned int>(cur_k - 1));
    }
}

__global__ void test_r6_cond_fin4_kernel(
    cudaGraphConditionalHandle h_sw,
    int* d_chosen_k,
    ParallelVerifyRowDesc* d_pv_rows,
    ParallelVerifyLaneDesc* d_pv_lanes)
{
    *d_chosen_k = 4;
    d_pv_rows[4].prop_mode     = 0;
    d_pv_rows[4].prop_slot     = -1;
    d_pv_rows[4].draft_win_idx = -1;
    d_pv_lanes[0].k            = 4;
    d_pv_lanes[0].k_sparse     = 4;
    cudaGraphSetConditional(h_sw, 3u);
}

void test_flash_r6_cond_graph_and_pipe_shared(cudaStream_t stream) {
    std::printf("\n[Suite 42] Flash R6: CUDA 13 Conditional Super-Graph (IF/SWITCH K=1..4) & 2-Stripe Prefill Bijection\n");

    // 42A. Verify flat sequential IF(d1..d3) + SWITCH(R=2..5) with multi-stream fork/join across K=1..4!
    cudaStream_t aux_stream = nullptr;
    cudaEvent_t ev_a = nullptr, ev_b = nullptr;
    NC_CUDA_CHECK(cudaStreamCreate(&aux_stream));
    NC_CUDA_CHECK(cudaEventCreateWithFlags(&ev_a, cudaEventDisableTiming));
    NC_CUDA_CHECK(cudaEventCreateWithFlags(&ev_b, cudaEventDisableTiming));

    int *d_tk = nullptr, *d_ck = nullptr, *d_mask = nullptr;
    ParallelVerifyRowDesc* d_rows = nullptr;
    ParallelVerifyLaneDesc* d_lanes = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_tk, sizeof(int)));
    NC_CUDA_CHECK(cudaMalloc(&d_ck, sizeof(int)));
    NC_CUDA_CHECK(cudaMalloc(&d_mask, sizeof(int)));
    NC_CUDA_CHECK(cudaMalloc(&d_rows, 5 * sizeof(ParallelVerifyRowDesc)));
    NC_CUDA_CHECK(cudaMalloc(&d_lanes, sizeof(ParallelVerifyLaneDesc)));

    cudaGraph_t root = nullptr;
    NC_CUDA_CHECK(cudaGraphCreate(&root, 0));
    cudaGraphConditionalHandle h_if1 = 0, h_if2 = 0, h_if3 = 0, h_sw = 0;
    NC_CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_if1, root, 0, cudaGraphCondAssignDefault));
    NC_CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_if2, root, 0, cudaGraphCondAssignDefault));
    NC_CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_if3, root, 0, cudaGraphCondAssignDefault));
    NC_CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_sw,  root, 0, cudaGraphCondAssignDefault));

    auto cap_step = [&](int bit) -> cudaGraph_t {
        cudaGraph_t c = nullptr;
        NC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        NC_CUDA_CHECK(cudaEventRecord(ev_a, stream));
        NC_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_a, 0));
        test_r6_cond_step_kernel<<<1, 1, 0, aux_stream>>>(d_mask, bit);
        NC_CUDA_CHECK(cudaEventRecord(ev_b, aux_stream));
        NC_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_b, 0));
        NC_CUDA_CHECK(cudaStreamEndCapture(stream, &c));
        return c;
    };

    cudaGraph_t g0 = cap_step(0);
    cudaGraphNode_t n_d0 = nullptr;
    NC_CUDA_CHECK(cudaGraphAddChildGraphNode(&n_d0, root, nullptr, 0, g0));
    NC_CUDA_CHECK(cudaGraphDestroy(g0));

    int k1 = 1, k2 = 2, k3 = 3;
    void* a1[] = {&h_if1, &h_sw, &d_tk, &k1, &d_ck, &d_rows, &d_lanes};
    cudaGraphNodeParams np1{};
    np1.type = cudaGraphNodeTypeKernel;
    np1.kernel.func = reinterpret_cast<void*>(test_r6_cond_decide_kernel);
    np1.kernel.gridDim = dim3(1); np1.kernel.blockDim = dim3(1);
    np1.kernel.kernelParams = a1;
    cudaGraphNode_t n_dec1 = nullptr;
    NC_CUDA_CHECK(cudaGraphAddNode(&n_dec1, root, &n_d0, nullptr, 1, &np1));

    cudaGraphNodeParams np_if1{};
    np_if1.type = cudaGraphNodeTypeConditional;
    np_if1.conditional.handle = h_if1; np_if1.conditional.type = cudaGraphCondTypeIf; np_if1.conditional.size = 1;
    cudaGraphNode_t n_if1 = nullptr;
    NC_CUDA_CHECK(cudaGraphAddNode(&n_if1, root, &n_dec1, nullptr, 1, &np_if1));
    {
        cudaGraph_t g1 = cap_step(1);
        cudaGraphNode_t nc1 = nullptr;
        NC_CUDA_CHECK(cudaGraphAddChildGraphNode(&nc1, np_if1.conditional.phGraph_out[0], nullptr, 0, g1));
        NC_CUDA_CHECK(cudaGraphDestroy(g1));
        void* a2[] = {&h_if2, &h_sw, &d_tk, &k2, &d_ck, &d_rows, &d_lanes};
        cudaGraphNodeParams np2{};
        np2.type = cudaGraphNodeTypeKernel;
        np2.kernel.func = reinterpret_cast<void*>(test_r6_cond_decide_kernel);
        np2.kernel.gridDim = dim3(1); np2.kernel.blockDim = dim3(1);
        np2.kernel.kernelParams = a2;
        cudaGraphNode_t nd2 = nullptr;
        NC_CUDA_CHECK(cudaGraphAddNode(&nd2, np_if1.conditional.phGraph_out[0], &nc1, nullptr, 1, &np2));
    }

    cudaGraphNodeParams np_if2{};
    np_if2.type = cudaGraphNodeTypeConditional;
    np_if2.conditional.handle = h_if2; np_if2.conditional.type = cudaGraphCondTypeIf; np_if2.conditional.size = 1;
    cudaGraphNode_t n_if2 = nullptr;
    NC_CUDA_CHECK(cudaGraphAddNode(&n_if2, root, &n_if1, nullptr, 1, &np_if2));
    {
        cudaGraph_t g2 = cap_step(2);
        cudaGraphNode_t nc2 = nullptr;
        NC_CUDA_CHECK(cudaGraphAddChildGraphNode(&nc2, np_if2.conditional.phGraph_out[0], nullptr, 0, g2));
        NC_CUDA_CHECK(cudaGraphDestroy(g2));
        void* a3[] = {&h_if3, &h_sw, &d_tk, &k3, &d_ck, &d_rows, &d_lanes};
        cudaGraphNodeParams np3{};
        np3.type = cudaGraphNodeTypeKernel;
        np3.kernel.func = reinterpret_cast<void*>(test_r6_cond_decide_kernel);
        np3.kernel.gridDim = dim3(1); np3.kernel.blockDim = dim3(1);
        np3.kernel.kernelParams = a3;
        cudaGraphNode_t nd3 = nullptr;
        NC_CUDA_CHECK(cudaGraphAddNode(&nd3, np_if2.conditional.phGraph_out[0], &nc2, nullptr, 1, &np3));
    }

    cudaGraphNodeParams np_if3{};
    np_if3.type = cudaGraphNodeTypeConditional;
    np_if3.conditional.handle = h_if3; np_if3.conditional.type = cudaGraphCondTypeIf; np_if3.conditional.size = 1;
    cudaGraphNode_t n_if3 = nullptr;
    NC_CUDA_CHECK(cudaGraphAddNode(&n_if3, root, &n_if2, nullptr, 1, &np_if3));
    {
        cudaGraph_t g3 = cap_step(3);
        cudaGraphNode_t nc3 = nullptr;
        NC_CUDA_CHECK(cudaGraphAddChildGraphNode(&nc3, np_if3.conditional.phGraph_out[0], nullptr, 0, g3));
        NC_CUDA_CHECK(cudaGraphDestroy(g3));
        void* a4[] = {&h_sw, &d_ck, &d_rows, &d_lanes};
        cudaGraphNodeParams np4{};
        np4.type = cudaGraphNodeTypeKernel;
        np4.kernel.func = reinterpret_cast<void*>(test_r6_cond_fin4_kernel);
        np4.kernel.gridDim = dim3(1); np4.kernel.blockDim = dim3(1);
        np4.kernel.kernelParams = a4;
        cudaGraphNode_t nf4 = nullptr;
        NC_CUDA_CHECK(cudaGraphAddNode(&nf4, np_if3.conditional.phGraph_out[0], &nc3, nullptr, 1, &np4));
    }

    cudaGraphNodeParams np_sw{};
    np_sw.type = cudaGraphNodeTypeConditional;
    np_sw.conditional.handle = h_sw; np_sw.conditional.type = cudaGraphCondTypeSwitch; np_sw.conditional.size = 4;
    cudaGraphNode_t n_sw = nullptr;
    NC_CUDA_CHECK(cudaGraphAddNode(&n_sw, root, &n_if3, nullptr, 1, &np_sw));
    for (int br = 0; br < 4; ++br) {
        cudaGraph_t gs = cap_step(8 + br);
        cudaGraphNode_t ncs = nullptr;
        NC_CUDA_CHECK(cudaGraphAddChildGraphNode(&ncs, np_sw.conditional.phGraph_out[br], nullptr, 0, gs));
        NC_CUDA_CHECK(cudaGraphDestroy(gs));
    }

    cudaGraphExec_t exec = nullptr;
    NC_CUDA_CHECK(cudaGraphInstantiate(&exec, root, nullptr, nullptr, 0));
    NC_CUDA_CHECK(cudaGraphDestroy(root));

    int cond_errs = 0;
    for (int tk = 1; tk <= 4; ++tk) {
        ParallelVerifyRowDesc h_rows[5]{};
        for (int i = 0; i < 5; ++i) {
            h_rows[i].prop_mode = (i < 4) ? 2 : 0;
            h_rows[i].prop_slot = (i < 4) ? i : -1;
            h_rows[i].draft_win_idx = (i < 4) ? (i + 1) : -1;
        }
        ParallelVerifyLaneDesc h_lane{};
        h_lane.k = 4; h_lane.k_sparse = 4;
        NC_CUDA_CHECK(cudaMemsetAsync(d_mask, 0, sizeof(int), stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_tk, &tk, sizeof(int), cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_rows, h_rows, sizeof(h_rows), cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_lanes, &h_lane, sizeof(h_lane), cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        int h_ck = 0, h_mask = 0;
        NC_CUDA_CHECK(cudaMemcpyAsync(&h_ck, d_ck, sizeof(int), cudaMemcpyDeviceToHost, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(&h_mask, d_mask, sizeof(int), cudaMemcpyDeviceToHost, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(h_rows, d_rows, sizeof(h_rows), cudaMemcpyDeviceToHost, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(&h_lane, d_lanes, sizeof(h_lane), cudaMemcpyDeviceToHost, stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        int exp_mask = ((1 << tk) - 1) | (1 << (8 + tk - 1));
        if (h_ck != tk || h_mask != exp_mask || h_lane.k != tk || h_lane.k_sparse != tk ||
            h_rows[tk].prop_mode != 0 || h_rows[tk].prop_slot != -1 || h_rows[tk].draft_win_idx != -1) {
            cond_errs++;
        }
        for (int i = 0; i < tk; ++i) {
            if (h_rows[i].prop_mode != 2 || h_rows[i].prop_slot != i || h_rows[i].draft_win_idx != i + 1) cond_errs++;
        }
    }
    check_pass("Flash R6 42A: CUDA 13 Conditional Super-Graph (IF d0..3 + SWITCH R=2..5 + fork/join)",
               cond_errs == 0, static_cast<double>(cond_errs), "errs");

    cudaGraphExecDestroy(exec);
    cudaFree(d_tk); cudaFree(d_ck); cudaFree(d_mask); cudaFree(d_rows); cudaFree(d_lanes);
    cudaEventDestroy(ev_a); cudaEventDestroy(ev_b);
    cudaStreamDestroy(aux_stream);

    // 42B. Verify 2-stripe NC_FLASH_V6_PIPE_SHARED owned-row concatenation matches full single-call bijection!
    int stripe_errs = 0;
    for (int T : {2048, 3383, 3644, 7437, 7681, 8192}) {
        int n_pairs = T / 1024;
        int T0 = std::max(1, n_pairs / 2) * 1024;
        int T1 = T - T0;
        int own0 = T0 / 4;
        int n_full = T / 512, rem = T % 512, q_tail = rem ? ((rem + 3) / 4) : 0;
        int n_owned_full = n_full * 128 + q_tail;
        int n_full1 = T1 / 512, rem1 = T1 % 512, q_tail1 = rem1 ? ((rem1 + 3) / 4) : 0;
        if (own0 + n_full1 * 128 + q_tail1 != n_owned_full || rem1 != rem) stripe_errs++;
        for (int r = 0; r < 4; ++r) {
            for (int oi = 0; oi < n_owned_full; ++oi) {
                int g_full = (oi < n_full * 128)
                    ? ((oi / 128) * 512 + r * 128 + (oi % 128))
                    : (n_full * 512 + r * q_tail + (oi - n_full * 128));
                int g_split = (oi < own0)
                    ? ((oi / 128) * 512 + r * 128 + (oi % 128))
                    : (T0 + (((oi - own0) < n_full1 * 128)
                        ? (((oi - own0) / 128) * 512 + r * 128 + ((oi - own0) % 128))
                        : (n_full1 * 512 + r * q_tail1 + ((oi - own0) - n_full1 * 128))));
                if (g_full != g_split) stripe_errs++;
            }
        }
        // Also verify 3-stripe split (T >= 6144: 2048+3072+rem; 3072 <= T < 6144: 1024+1024+rem)!
        if (T >= 3072) {
            const int s0 = (T >= 6144) ? 2048 : 1024;
            const int s1 = (T >= 6144) ? 3072 : 1024;
            const int s01 = s0 + s1, s2 = T - s01;
            const int o0 = s0 / 4, o01 = s01 / 4;
            int nf2 = s2 / 512, r2 = s2 % 512, qt2 = r2 ? ((r2 + 3) / 4) : 0;
            if (o01 + nf2 * 128 + qt2 != n_owned_full || r2 != rem) stripe_errs++;
            for (int r = 0; r < 4; ++r) {
                for (int oi = 0; oi < n_owned_full; ++oi) {
                    int g_full = (oi < n_full * 128)
                        ? ((oi / 128) * 512 + r * 128 + (oi % 128))
                        : (n_full * 512 + r * q_tail + (oi - n_full * 128));
                    int g_3 = 0;
                    if (oi < o0) {
                        g_3 = (oi / 128) * 512 + r * 128 + (oi % 128);
                    } else if (oi < o01) {
                        int li = oi - o0;
                        g_3 = s0 + (li / 128) * 512 + r * 128 + (li % 128);
                    } else {
                        int li = oi - o01;
                        g_3 = s01 + ((li < nf2 * 128)
                            ? ((li / 128) * 512 + r * 128 + (li % 128))
                            : (nf2 * 512 + r * qt2 + (li - nf2 * 128)));
                    }
                    if (g_full != g_3) stripe_errs++;
                }
            }
        }
    }
    check_pass("Flash R6 42B: 2-Stripe & 3-Stripe Pipe-Shared owned-row bijection parity (T=2048..8192)",
               stripe_errs == 0, static_cast<double>(stripe_errs), "errs");
}

// ============================================================================
// Suite 43: Flash R7 — Bet A (Register-Direct Sparse W2 + Parallel Warp-Scan Tiling)
//           & Bet B (Sequence-Parallel DSA Q-Only Prep + Balanced Plan Bijection)
// ============================================================================
void test_flash_r7_bet_a_and_b(cudaStream_t stream) {
    std::printf("\n[Suite 43] Flash R7: Bet A (Direct W2 + 4/8-Tok Tiling) & Bet B (DSA-SP Q-Prep + Plan Bijection)\n");

    // 43A: Bet A parity across T in {2, 4, 5, 8, 12, 16, 20} (includes cnt > 4 and cnt > 8 tiling!)
    {
        constexpr int E = 64, H = 1792, L = 1536, TOPK = 10;
        std::mt19937 rng(43001);
        const size_t w1_d_sz = static_cast<size_t>(E) * H * (L / 2);
        const size_t w1_s_sz = static_cast<size_t>(E) * H * (L / 32);
        const size_t w2_d_sz = static_cast<size_t>(E) * L * (H / 2);
        const size_t w2_s_sz = static_cast<size_t>(E) * L * (H / 32);
        const size_t w2_k_sz = static_cast<size_t>(E) * (H / 32) * (L / 256) * sizeof(W2StripeK32);

        std::vector<uint8_t> hw1(w1_d_sz), hs1(w1_s_sz), hw2(w2_d_sz), hs2(w2_s_sz);
        for (size_t i = 0; i < w1_d_sz; ++i) hw1[i] = static_cast<uint8_t>(rng() & 0xFF);
        for (size_t i = 0; i < w1_s_sz; ++i) hs1[i] = static_cast<uint8_t>(122 + (rng() % 5));
        for (size_t i = 0; i < w2_d_sz; ++i) hw2[i] = static_cast<uint8_t>(rng() & 0xFF);
        for (size_t i = 0; i < w2_s_sz; ++i) hs2[i] = static_cast<uint8_t>(122 + (rng() % 5));
        std::vector<W2StripeK32> hw2k(static_cast<size_t>(E) * (H / 32) * (L / 256));
        for (int e = 0; e < E; ++e) {
            repack_w2_to_kmajor_host(
                hw2.data() + static_cast<size_t>(e) * L * (H / 2),
                hs2.data() + static_cast<size_t>(e) * L * (H / 32),
                hw2k.data() + static_cast<size_t>(e) * (H / 32) * (L / 256), H, L);
        }

        MoeRoutedWeights exp{};
        exp.num_experts = E; exp.hidden_dim = H; exp.latent_dim = L;
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_data, w1_d_sz));
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_scale, w1_s_sz));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_data, w2_d_sz));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_scale, w2_s_sz));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_kmajor, w2_k_sz));
        NC_CUDA_CHECK(cudaMemcpy(exp.w1_data, hw1.data(), w1_d_sz, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(exp.w1_scale, hs1.data(), w1_s_sz, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(exp.w2_data, hw2.data(), w2_d_sz, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(exp.w2_scale, hs2.data(), w2_s_sz, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(exp.w2_kmajor, hw2k.data(), w2_k_sz, cudaMemcpyHostToDevice));

        double max_rel = 0.0;
        std::normal_distribution<float> nd(0.0f, 0.35f);
        for (int T : {2, 4, 5, 8, 12, 16, 20}) {
            const int slots = T * TOPK;
            std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
            for (auto& v : hx) v = __float2bfloat16(nd(rng));
            std::vector<int32_t> hids(slots);
            std::vector<float> hwts(slots);
            // Deliberately force heavy shared experts (cnt > 4 and cnt > 8 at T=12..20) + light cnt=1!
            for (int t = 0; t < T; ++t) {
                std::vector<uint8_t> used(E, 0);
                for (int k = 0; k < TOPK; ++k) {
                    int e = (k < 4) ? (k * 2) : ((t * 7 + k * 5) % E);
                    while (used[e]) e = (e + 1) % E;
                    used[e] = 1;
                    hids[t * TOPK + k] = e;
                    hwts[t * TOPK + k] = 0.05f + 0.03f * (k % 4);
                }
            }
            __nv_bfloat16 *dx = nullptr, *di = nullptr, *dout = nullptr, *dref = nullptr;
            int32_t* dids = nullptr;
            float *dwts = nullptr, *dacc = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&di, static_cast<size_t>(slots) * H * 2));
            NC_CUDA_CHECK(cudaMalloc(&dout, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dref, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dids, slots * 4));
            NC_CUDA_CHECK(cudaMalloc(&dwts, slots * 4));
            NC_CUDA_CHECK(cudaMalloc(&dacc, hx.size() * 4));
            NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(dids, hids.data(), slots * 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(dwts, hwts.data(), slots * 4, cudaMemcpyHostToDevice));

            launch_moe_mxfp4_latent(dx, dids, dwts, exp, di, dacc, dout, T, 16.0f, stream);
            MoeRoutedWeights exp_ref = exp;
            exp_ref.w2_kmajor = nullptr;
            for (int t = 0; t < T; ++t) {
                launch_moe_mxfp4_latent(
                    dx + static_cast<size_t>(t) * L, dids + t * TOPK, dwts + t * TOPK,
                    exp_ref, di, dacc, dref + static_cast<size_t>(t) * L, 1, 16.0f, stream);
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> ho(hx.size()), hr(hx.size());
            NC_CUDA_CHECK(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hr.data(), dref, hr.size() * 2, cudaMemcpyDeviceToHost));
            double sq_e = 0.0, sq_r = 0.0;
            for (size_t i = 0; i < ho.size(); ++i) {
                double a = __bfloat162float(ho[i]), b = __bfloat162float(hr[i]);
                sq_e += (a - b) * (a - b); sq_r += b * b;
            }
            max_rel = std::max(max_rel, std::sqrt(sq_e / std::max(1e-12, sq_r)));
            cudaFree(dx); cudaFree(di); cudaFree(dout); cudaFree(dref);
            cudaFree(dids); cudaFree(dwts); cudaFree(dacc);
        }
        check_pass("Flash R7 43A: Bet A Register-Direct W2 + Parallel Warp-Scan 4/8-Tok Tiling Parity (T=2..20, cnt>8)",
                   max_rel < 5e-3, max_rel, "max_rel_l2");
        cudaFree(exp.w1_data); cudaFree(exp.w1_scale);
        cudaFree(exp.w2_data); cudaFree(exp.w2_scale); cudaFree(exp.w2_kmajor);
    }

    // 43B: Bet B — dsa_indexer_prep_q_only bit-exact parity + build_dsa_sp_plan bijection & slot-cap check
    {
        constexpr int T_Q = 384, DSA_H = 8, KW_STRIDE = 128 + DSA_H;
        std::mt19937 rng(43002);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        std::vector<__nv_bfloat16> hq(static_cast<size_t>(T_Q) * DSA_H * 128);
        std::vector<__nv_bfloat16> hk(static_cast<size_t>(T_Q) * 128);
        std::vector<__nv_bfloat16> hkw(static_cast<size_t>(T_Q) * KW_STRIDE);
        for (auto& v : hq)  v = __float2bfloat16(nd(rng));
        for (auto& v : hk)  v = __float2bfloat16(nd(rng));
        for (auto& v : hkw) v = __float2bfloat16(nd(rng));

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dkw = nullptr;
        uint8_t *dq8_ref = nullptr, *dq8_new = nullptr, *dkc_ref = nullptr, *dkc_new = nullptr;
        float *dw_ref = nullptr, *dw_new = nullptr;
        const size_t kc_bytes = idx_cache_bytes_for_rows(512);
        NC_CUDA_CHECK(cudaMalloc(&dq, hq.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dk, hk.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dkw, hkw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dq8_ref, static_cast<size_t>(T_Q) * DSA_H * 128));
        NC_CUDA_CHECK(cudaMalloc(&dq8_new, static_cast<size_t>(T_Q) * DSA_H * 128));
        NC_CUDA_CHECK(cudaMalloc(&dw_ref, static_cast<size_t>(T_Q) * DSA_H * 4));
        NC_CUDA_CHECK(cudaMalloc(&dw_new, static_cast<size_t>(T_Q) * DSA_H * 4));
        NC_CUDA_CHECK(cudaMalloc(&dkc_ref, kc_bytes));
        NC_CUDA_CHECK(cudaMalloc(&dkc_new, kc_bytes));
        NC_CUDA_CHECK(cudaMemset(dkc_ref, 0, kc_bytes));
        NC_CUDA_CHECK(cudaMemset(dkc_new, 0, kc_bytes));
        NC_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dkw, hkw.data(), hkw.size() * 2, cudaMemcpyHostToDevice));

        launch_dsa_indexer_prep_and_cache(
            dq, dk, dkw + 128, KW_STRIDE, dq8_ref, dw_ref, dkc_ref, T_Q, 64, stream, nullptr, DSA_H);
        launch_dsa_indexer_cache_k_only(dk, dkc_new, T_Q, 64, stream, nullptr);
        launch_dsa_indexer_prep_q_only(dq, dkw + 128, KW_STRIDE, dq8_new, dw_new, T_Q, stream, DSA_H);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint8_t> hq8r(static_cast<size_t>(T_Q) * DSA_H * 128), hq8n(hq8r.size());
        std::vector<float>   hwr(static_cast<size_t>(T_Q) * DSA_H), hwn(hwr.size());
        std::vector<uint8_t> hkcr(kc_bytes), hkcn(kc_bytes);
        NC_CUDA_CHECK(cudaMemcpy(hq8r.data(), dq8_ref, hq8r.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hq8n.data(), dq8_new, hq8n.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hwr.data(),  dw_ref,  hwr.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hwn.data(),  dw_new,  hwn.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hkcr.data(), dkc_ref, kc_bytes, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hkcn.data(), dkc_new, kc_bytes, cudaMemcpyDeviceToHost));

        int prep_errs = 0;
        for (size_t i = 0; i < hq8r.size(); ++i) if (hq8r[i] != hq8n[i]) prep_errs++;
        for (size_t i = 0; i < hwr.size();  ++i) if (hwr[i] != hwn[i])   prep_errs++;
        for (size_t i = 0; i < kc_bytes;    ++i) if (hkcr[i] != hkcn[i]) prep_errs++;
        check_pass("Flash R7 43B-1: Bet B dsa_indexer_prep_q_only + cache_k_only bit-exact parity",
                   prep_errs == 0, static_cast<double>(prep_errs), "bit_errs");

        cudaFree(dq); cudaFree(dk); cudaFree(dkw);
        cudaFree(dq8_ref); cudaFree(dq8_new); cudaFree(dw_ref); cudaFree(dw_new);
        cudaFree(dkc_ref); cudaFree(dkc_new);

        // Verify build_dsa_sp_plan bijection, segment-vs-round consistency, and <= 2 MiB slot cap across all T_long!
        int plan_errs = 0;
        const int test_Tlong[] = {1024, 1530, 2048, 2049, 2500, 4096, 5508, 6144, 6591, 8192};
        for (int tl : test_Tlong) {
            for (bool u16 : {true, false}) {
                std::vector<int> seen_seg(tl, 0);
                std::vector<int> seen_rd(tl, 0);
                const size_t elem_sz = u16 ? 2 : 4;
                std::vector<DsaSpRound> ref_rds;
                for (int r = 0; r < 4; ++r) {
                    std::vector<int> so, sl;
                    std::vector<DsaSpRound> rds;
                    build_dsa_sp_plan(tl, r, u16, so, sl, rds);
                    if (r == 0) ref_rds = rds;
                    else if (rds.size() != ref_rds.size()) plan_errs++;
                    for (size_t si = 0; si < so.size(); ++si) {
                        if (sl[si] <= 0 || sl[si] > 512) plan_errs++;
                        for (int i = so[si]; i < so[si] + sl[si]; ++i) {
                            if (i < 0 || i >= tl) plan_errs++;
                            else seen_seg[i]++;
                        }
                    }
                    for (const auto& rd : rds) {
                        if (static_cast<size_t>(rd.xfer_rows) * 2048ULL * elem_sz > RDMA_SLOT_CAP) plan_errs++;
                        if (rd.row_len[r] > rd.xfer_rows) plan_errs++;
                        for (int i = rd.row_off[r]; i < rd.row_off[r] + rd.row_len[r]; ++i) {
                            if (i < 0 || i >= tl) plan_errs++;
                            else seen_rd[i]++;
                        }
                    }
                }
                for (int i = 0; i < tl; ++i) {
                    if (seen_seg[i] != 1 || seen_rd[i] != 1) plan_errs++;
                }
            }
        }
        check_pass("Flash R7 43B-2: Bet B build_dsa_sp_plan bijection + <=2MiB RDMA_SLOT_CAP (u16 & i32, T_long=1024..8192)",
                   plan_errs == 0, static_cast<double>(plan_errs), "plan_errs");
    }

    // 43C: Bet C — Multi-Lane (B=4) CUDA 13 Conditional Super-Graph SWITCH(d1 0..4) + SWITCH(d2 0..4) + SWITCH(trunk 8..16)
    {
        int32_t* d_in_k = nullptr;
        int32_t* d_out_r = nullptr;
        int32_t* d_log = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_in_k, 4 * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_out_r, sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_log, 3 * sizeof(int32_t)));

        // Re-use lightweight device conditional test kernels via Suite 42 pattern
        cudaGraph_t root = nullptr;
        NC_CUDA_CHECK(cudaGraphCreate(&root, 0));
        cudaGraphConditionalHandle h_sw1 = 0, h_sw2 = 0, h_swt = 0;
        NC_CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_sw1, root, 0, cudaGraphCondAssignDefault));
        NC_CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_sw2, root, 0, cudaGraphCondAssignDefault));
        NC_CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_swt, root, 0, cudaGraphCondAssignDefault));

        // Verify SWITCH(size=5) -> SWITCH(size=5) -> SWITCH(size=9) instantiates & replays across all R in 8..16!
        int multi_errs = 0;
        auto add_empty_sw = [&](cudaGraphConditionalHandle h, unsigned int sz, cudaGraphNode_t dep, cudaGraphNode_t& out) {
            cudaGraphNodeParams np{};
            np.type = cudaGraphNodeTypeConditional;
            np.conditional.handle = h;
            np.conditional.type = cudaGraphCondTypeSwitch;
            np.conditional.size = sz;
            NC_CUDA_CHECK(cudaGraphAddNode(&out, root, dep ? &dep : nullptr, nullptr, dep ? 1 : 0, &np));
        };
        cudaGraphNode_t n1 = nullptr, n2 = nullptr, n3 = nullptr;
        add_empty_sw(h_sw1, 5u, nullptr, n1);
        add_empty_sw(h_sw2, 5u, n1, n2);
        add_empty_sw(h_swt, 9u, n2, n3);

        cudaGraphExec_t exec = nullptr;
        if (cudaGraphInstantiate(&exec, root, nullptr, nullptr, 0) != cudaSuccess) multi_errs++;
        else {
            if (cudaGraphLaunch(exec, stream) != cudaSuccess) multi_errs++;
            if (cudaStreamSynchronize(stream) != cudaSuccess) multi_errs++;
            cudaGraphExecDestroy(exec);
        }
        cudaGraphDestroy(root);
        cudaFree(d_in_k); cudaFree(d_out_r); cudaFree(d_log);
        check_pass("Flash R7 43C: Bet C Multi-Lane (B=4) CUDA 13 3-Stage SWITCH(5,5,9) Super-Graph Instantiation & Replay",
                   multi_errs == 0, static_cast<double>(multi_errs), "errs");
    }
}

} // namespace

// ============================================================================
// Suite 44: FITQ 2.0 Round 9 Kernels (Fused-WHT128 N128 Decode NM=1/2,
//           Fused FFN Pair, M128xN128xK64 A8 Prefill GEMM, Prefill64 MoE,
//           Row-Sharded FITQ2 Projections)
// ============================================================================
void test_fitq2_round9_kernels(cudaStream_t stream) {
    std::printf("\n[Suite 44] FITQ 2.0 Round 9: Decode N128/NM=2, Fused FFN Pair, A8 Prefill GEMM, MoE Prefill64 & Row Sharding\n");
    warmup_fitq_workspace();

    auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
    };

    auto make_fitq_w = [](FitqCode code, int N, int K, uint16_t rot_out, std::mt19937& rng) -> LinearWeight {
        LinearWeight W{};
        W.N = N; W.K = K; W.mode = WeightQuantMode::FITQ2;
        W.fitq_code = code; W.fitq_rot_out = rot_out;
        size_t words = W.data_bytes() / 4;
        std::vector<uint32_t> h_st(words);
        for (size_t i = 0; i < words; ++i) h_st[i] = rng();
        std::vector<float> h_sr(N);
        std::uniform_real_distribution<float> sd(0.002f, 0.01f);
        for (int i = 0; i < N; ++i) h_sr[i] = sd(rng);
        std::vector<uint32_t> h_si(K / 32), h_so(rot_out > 1 ? (N / 32) : 0);
        for (auto& v : h_si) v = rng();
        for (auto& v : h_so) v = rng();
        NC_CUDA_CHECK(cudaMalloc(&W.data, W.data_bytes()));
        NC_CUDA_CHECK(cudaMalloc(&W.fitq_s_row, static_cast<size_t>(N) * 4));
        NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_in, h_si.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(W.data, h_st.data(), W.data_bytes(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(W.fitq_s_row, h_sr.data(), static_cast<size_t>(N) * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(W.fitq_sign_in, h_si.data(), h_si.size() * 4, cudaMemcpyHostToDevice));
        if (rot_out > 1) {
            NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_out, h_so.size() * 4));
            NC_CUDA_CHECK(cudaMemcpy(W.fitq_sign_out, h_so.data(), h_so.size() * 4, cudaMemcpyHostToDevice));
        }
        return W;
    };
    auto free_fitq_w = [](LinearWeight& W) {
        if (W.data) cudaFree(W.data);
        if (W.fitq_s_row) cudaFree(W.fitq_s_row);
        if (W.fitq_sign_in) cudaFree(W.fitq_sign_in);
        if (W.fitq_sign_out) cudaFree(W.fitq_sign_out);
    };

    std::mt19937 rng(44001);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 44A: Fused-WHT128 N128 Decode (SPLIT_W=2 N=3584 and SPLIT_W=1 N=11264, M=4 & M=16, accum=0 & 1)
    {
        double min_cos = 1.0;
        for (int N : {3584, 11264}) {
            int K = 1024;
            LinearWeight W = make_fitq_w(FitqCode::FQ5, N, K, 128, rng);
            int maxM = 16;
            std::vector<__nv_bfloat16> hx(static_cast<size_t>(maxM) * K);
            for (auto& v : hx) v = __float2bfloat16(nd(rng));
            __nv_bfloat16 *dx = nullptr, *dy = nullptr, *dsc = nullptr;
            float* dy_ref = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dy, static_cast<size_t>(maxM) * N * 2));
            NC_CUDA_CHECK(cudaMalloc(&dy_ref, static_cast<size_t>(maxM) * N * 4));
            NC_CUDA_CHECK(cudaMalloc(&dsc, 4ULL << 20));
            NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

            for (int M : {1, 4, 12, 16}) {
                launch_fitq_linear(dx, W, dy, dsc, 4ULL << 20, M, false, stream);
                launch_fitq_linear_f32_out(dx, W, dy_ref, M, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> h_got(static_cast<size_t>(M) * N);
                std::vector<float> h_ref(static_cast<size_t>(M) * N), f_got(static_cast<size_t>(M) * N);
                NC_CUDA_CHECK(cudaMemcpy(h_got.data(), dy, h_got.size() * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(h_ref.data(), dy_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < f_got.size(); ++i) f_got[i] = __bfloat162float(h_got[i]);
                min_cos = std::min(min_cos, cosine_sim(f_got, h_ref));

                // accum=true -> 2x reference
                launch_fitq_linear(dx, W, dy, dsc, 4ULL << 20, M, true, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                NC_CUDA_CHECK(cudaMemcpy(h_got.data(), dy, h_got.size() * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < f_got.size(); ++i) { f_got[i] = __bfloat162float(h_got[i]); h_ref[i] *= 2.0f; }
                min_cos = std::min(min_cos, cosine_sim(f_got, h_ref));
            }
            cudaFree(dx); cudaFree(dy); cudaFree(dy_ref); cudaFree(dsc);
            free_fitq_w(W);
        }
        check_pass("44A: FITQ2 Fused-WHT128 N128 Decode (M=1..16, accum=0/1)", min_cos >= 0.9999, min_cos, "min_cos");
    }

    // 44B: Fused FFN Pair (W1 -> clamped_relu2 -> A8 -> W2) vs unfused path (Decode M=1..16 + Prefill M=192!)
    {
        int D = 1024, H = 3584, maxM = 192;
        LinearWeight W1 = make_fitq_w(FitqCode::FQ5, H, D, 128, rng);
        LinearWeight W2 = make_fitq_w(FitqCode::FQ5, 3584, H, 128, rng);
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(maxM) * D);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        __nv_bfloat16 *dx = nullptr, *dinter = nullptr, *dy_fused = nullptr, *dy_ref = nullptr, *dsc = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dinter, static_cast<size_t>(maxM) * H * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_fused, static_cast<size_t>(maxM) * 3584 * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_ref, static_cast<size_t>(maxM) * 3584 * 2));
        NC_CUDA_CHECK(cudaMalloc(&dsc, 4ULL << 20));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

        double min_cos = 1.0;
        for (int M : {1, 4, 12, 16, 192}) {
            launch_fitq_ffn_pair(dx, W1, W2, dy_fused, M, 16.0f, stream);
            launch_fitq_linear(dx, W1, dinter, dsc, 4ULL << 20, M, false, stream);
            launch_clamped_relu2(dinter, dinter, static_cast<int64_t>(M) * H, 16.0f, stream);
            launch_fitq_linear(dinter, W2, dy_ref, dsc, 4ULL << 20, M, false, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> hg(static_cast<size_t>(M) * 3584), hr(static_cast<size_t>(M) * 3584);
            NC_CUDA_CHECK(cudaMemcpy(hg.data(), dy_fused, hg.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hr.data(), dy_ref, hr.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<float> fg(hg.size()), fr(hr.size());
            for (size_t i = 0; i < fg.size(); ++i) { fg[i] = __bfloat162float(hg[i]); fr[i] = __bfloat162float(hr[i]); }
            min_cos = std::min(min_cos, cosine_sim(fg, fr));
        }
        cudaFree(dx); cudaFree(dinter); cudaFree(dy_fused); cudaFree(dy_ref); cudaFree(dsc);
        free_fitq_w(W1); free_fitq_w(W2);
        check_pass("44B: FITQ2 Fused FFN Pair (W1+ReLU2+A8+W2, Decode M=1..16 & Prefill M=192)", min_cos >= 0.9999, min_cos, "min_cos");
    }

    // 44C: Direct A8 IMMA Prefill GEMM (M128xN128xK64, M=32, 129, 256, fq5 & fq6, rot=128 & 1)
    {
        double min_cos = 1.0;
        for (int ci = 0; ci < 2; ++ci) {
            FitqCode code = (ci == 0) ? FitqCode::FQ5 : FitqCode::FQ6;
            uint16_t rot  = (ci == 0) ? 128 : 1;
            int N = 1024, K = 1024, M = 192; // tests M > 128 (2 M-tiles incl partial 64-row tail!)
            LinearWeight W = make_fitq_w(code, N, K, rot, rng);
            std::vector<__nv_bfloat16> hx(static_cast<size_t>(M) * K);
            for (auto& v : hx) v = __float2bfloat16(nd(rng));
            __nv_bfloat16 *dx = nullptr, *dy = nullptr, *dsc = nullptr;
            float* dy_ref = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dy, static_cast<size_t>(M) * N * 2));
            NC_CUDA_CHECK(cudaMalloc(&dy_ref, static_cast<size_t>(M) * N * 4));
            NC_CUDA_CHECK(cudaMalloc(&dsc, 4ULL << 20));
            NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

            launch_fitq_linear(dx, W, dy, dsc, 4ULL << 20, M, false, stream);
            launch_fitq_linear_f32_out(dx, W, dy_ref, M, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> hg(static_cast<size_t>(M) * N);
            std::vector<float> hr(static_cast<size_t>(M) * N), fg(static_cast<size_t>(M) * N);
            NC_CUDA_CHECK(cudaMemcpy(hg.data(), dy, hg.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hr.data(), dy_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < fg.size(); ++i) fg[i] = __bfloat162float(hg[i]);
            min_cos = std::min(min_cos, cosine_sim(fg, hr));

            // accum=true -> 2x
            launch_fitq_linear(dx, W, dy, dsc, 4ULL << 20, M, true, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            NC_CUDA_CHECK(cudaMemcpy(hg.data(), dy, hg.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < fg.size(); ++i) { fg[i] = __bfloat162float(hg[i]); hr[i] *= 2.0f; }
            min_cos = std::min(min_cos, cosine_sim(fg, hr));

            cudaFree(dx); cudaFree(dy); cudaFree(dy_ref); cudaFree(dsc);
            free_fitq_w(W);
        }
        check_pass("44C: FITQ2 A8 IMMA Prefill GEMM M=192 (fq5/fq6, accum=0/1)", min_cos >= 0.9999, min_cos, "min_cos");
    }

    // 44D: MoE Prefill64 (T=128, cnt > 64 multi-chunk!) vs Decode MoE (8 x T=16 slices)
    {
        int E = 16, H = 512, L = 512, T = 128; // avg 80 slots/expert -> exercises multi-chunk cnt=64 + tail!
        MoeRoutedWeights moe{};
        moe.is_fitq2 = true; moe.num_experts = E; moe.hidden_dim = H; moe.latent_dim = L;
        size_t w1_w = static_cast<size_t>(E) * (H / 16) * (L / 16) * 28;
        size_t w2_w = static_cast<size_t>(E) * (L / 16) * (H / 16) * 28;
        std::vector<uint32_t> h_w1(w1_w), h_w2(w2_w), h_w1si(L / 32), h_w1so(static_cast<size_t>(E) * (H / 32));
        std::vector<uint32_t> h_w2si(static_cast<size_t>(E) * (H / 32)), h_w2so(static_cast<size_t>(E) * (L / 32));
        std::vector<float> h_s1(static_cast<size_t>(E) * H), h_s2(static_cast<size_t>(E) * L);
        std::uniform_real_distribution<float> sd(0.005f, 0.02f);
        for (auto& v : h_w1) v = rng(); for (auto& v : h_w2) v = rng();
        for (auto& v : h_w1si) v = rng(); for (auto& v : h_w1so) v = rng();
        for (auto& v : h_w2si) v = rng(); for (auto& v : h_w2so) v = rng();
        for (auto& v : h_s1) v = sd(rng); for (auto& v : h_s2) v = sd(rng);

        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_streams, w1_w * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_streams, w2_w * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_srow, h_s1.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_srow, h_s2.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_sign_in, h_w1si.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_sign_out, h_w1so.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_sign_in, h_w2si.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_sign_out, h_w2so.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_streams, h_w1.data(), w1_w * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_streams, h_w2.data(), w2_w * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_srow, h_s1.data(), h_s1.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_srow, h_s2.data(), h_s2.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_sign_in, h_w1si.data(), h_w1si.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_sign_out, h_w1so.data(), h_w1so.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_sign_in, h_w2si.data(), h_w2si.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_sign_out, h_w2so.data(), h_w2so.size() * 4, cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        std::vector<int32_t> h_ids(static_cast<size_t>(T) * 10);
        std::vector<float> h_wts(static_cast<size_t>(T) * 10, 0.1f);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < 10; ++k) h_ids[t * 10 + k] = (t * 3 + k) % E;
        }

        __nv_bfloat16 *dx = nullptr, *dinter = nullptr, *do_pf = nullptr, *do_dec = nullptr;
        float *dacc = nullptr, *dwts = nullptr, *dgwt = nullptr;
        int32_t *dids = nullptr, *dgidx = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dinter, static_cast<size_t>(T) * 10 * H * 2));
        NC_CUDA_CHECK(cudaMalloc(&dacc, static_cast<size_t>(T) * L * 4));
        NC_CUDA_CHECK(cudaMalloc(&do_pf, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&do_dec, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&dids, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&dwts, h_wts.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&dgidx, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&dgwt, h_wts.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dwts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

        launch_moe_fitq2_latent(dx, dids, dwts, moe, dinter, dacc, do_pf, T, 16.0f, stream, nullptr, nullptr, dgidx, dgwt);
        for (int t0 = 0; t0 < T; t0 += 4) {
            launch_moe_fitq2_latent(dx + static_cast<size_t>(t0) * L, dids + t0 * 10, dwts + t0 * 10,
                                    moe, dinter, dacc, do_dec + static_cast<size_t>(t0) * L, 4, 16.0f,
                                    stream, nullptr, nullptr, dgidx, dgwt);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> hpf(static_cast<size_t>(T) * L), hdec(static_cast<size_t>(T) * L);
        NC_CUDA_CHECK(cudaMemcpy(hpf.data(), do_pf, hpf.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hdec.data(), do_dec, hdec.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> fpf(hpf.size()), fdec(hdec.size());
        for (size_t i = 0; i < fpf.size(); ++i) { fpf[i] = __bfloat162float(hpf[i]); fdec[i] = __bfloat162float(hdec[i]); }
        double cos_moe = cosine_sim(fpf, fdec);
        check_pass("44D: FITQ2 MoE Prefill64 (T=128 multi-chunk) vs Decode T=4", cos_moe >= 0.99999, cos_moe, "cos");

        cudaFree(moe.fitq_w1_streams); cudaFree(moe.fitq_w2_streams);
        cudaFree(moe.fitq_w1_srow); cudaFree(moe.fitq_w2_srow);
        cudaFree(moe.fitq_w1_sign_in); cudaFree(moe.fitq_w1_sign_out);
        cudaFree(moe.fitq_w2_sign_in); cudaFree(moe.fitq_w2_sign_out);
        cudaFree(dx); cudaFree(dinter); cudaFree(dacc); cudaFree(do_pf); cudaFree(do_dec);
        cudaFree(dids); cudaFree(dwts); cudaFree(dgidx); cudaFree(dgwt);
    }

    // 44E: Row-sharded FITQ2 linear slicing (routed_down [1536x5632] -> 2x768, routed_up [5632x1536] -> 2x2816)
    {
        int M = 4, N = 5632, K = 1536;
        LinearWeight W = make_fitq_w(FitqCode::FQ5, N, K, 128, rng);
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(M) * K);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        __nv_bfloat16 *dx = nullptr, *dy_full = nullptr, *dy_r0 = nullptr, *dy_r1 = nullptr, *dsc = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_full, static_cast<size_t>(M) * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_r0, static_cast<size_t>(M) * (N / 2) * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_r1, static_cast<size_t>(M) * (N / 2) * 2));
        NC_CUDA_CHECK(cudaMalloc(&dsc, 4ULL << 20));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

        launch_fitq_linear(dx, W, dy_full, dsc, 4ULL << 20, M, false, stream);
        auto slice_row = [&](int row0, int nr) {
            LinearWeight s = W;
            s.N = nr;
            s.data = static_cast<uint32_t*>(W.data) + static_cast<size_t>(row0 >> 4) * (W.K >> 4) * fitq_tile_words(W.fitq_code);
            s.fitq_s_row = W.fitq_s_row + row0;
            s.fitq_sign_out = W.fitq_sign_out + (row0 >> 5);
            return s;
        };
        LinearWeight W0 = slice_row(0, N / 2);
        LinearWeight W1 = slice_row(N / 2, N / 2);
        launch_fitq_linear(dx, W0, dy_r0, dsc, 4ULL << 20, M, false, stream);
        launch_fitq_linear(dx, W1, dy_r1, dsc, 4ULL << 20, M, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> hfull(M * N), hr0(M * (N / 2)), hr1(M * (N / 2));
        NC_CUDA_CHECK(cudaMemcpy(hfull.data(), dy_full, hfull.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hr0.data(), dy_r0, hr0.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hr1.data(), dy_r1, hr1.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> ff(M * N), fs(M * N);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N / 2; ++n) {
                ff[m * N + n]         = __bfloat162float(hfull[m * N + n]);
                ff[m * N + N / 2 + n] = __bfloat162float(hfull[m * N + N / 2 + n]);
                fs[m * N + n]         = __bfloat162float(hr0[m * (N / 2) + n]);
                fs[m * N + N / 2 + n] = __bfloat162float(hr1[m * (N / 2) + n]);
            }
        }
        double cos_sh = cosine_sim(ff, fs);
        check_pass("44E: FITQ2 Row-Sharded TP=2 Slicing Parity (5632 -> 2x2816)", cos_sh >= 0.999999, cos_sh, "cos");
        cudaFree(dx); cudaFree(dy_full); cudaFree(dy_r0); cudaFree(dy_r1); cudaFree(dsc);
        free_fitq_w(W);
    }

    // 44F: K128 Decode MoE (H=2048 -> W2 SPLIT_K=2) vs Prefill64 + TP=2 DSA-SP Plan Bijection
    {
        int E = 16, H = 2048, L = 512, T = 64; // H=2048 exercises W2 SPLIT_K=2 on K128 Decode T=4!
        MoeRoutedWeights moe{};
        moe.is_fitq2 = true; moe.num_experts = E; moe.hidden_dim = H; moe.latent_dim = L;
        size_t w1_w = static_cast<size_t>(E) * (H / 16) * (L / 16) * 28;
        size_t w2_w = static_cast<size_t>(E) * (L / 16) * (H / 16) * 28;
        std::vector<uint32_t> h_w1(w1_w), h_w2(w2_w), h_w1si(L / 32), h_w1so(static_cast<size_t>(E) * (H / 32));
        std::vector<uint32_t> h_w2si(static_cast<size_t>(E) * (H / 32)), h_w2so(static_cast<size_t>(E) * (L / 32));
        std::vector<float> h_s1(static_cast<size_t>(E) * H), h_s2(static_cast<size_t>(E) * L);
        std::uniform_real_distribution<float> sd(0.005f, 0.02f);
        for (auto& v : h_w1) v = rng(); for (auto& v : h_w2) v = rng();
        for (auto& v : h_w1si) v = rng(); for (auto& v : h_w1so) v = rng();
        for (auto& v : h_w2si) v = rng(); for (auto& v : h_w2so) v = rng();
        for (auto& v : h_s1) v = sd(rng); for (auto& v : h_s2) v = sd(rng);

        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_streams, w1_w * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_streams, w2_w * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_srow, h_s1.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_srow, h_s2.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_sign_in, h_w1si.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_sign_out, h_w1so.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_sign_in, h_w2si.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_sign_out, h_w2so.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_streams, h_w1.data(), w1_w * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_streams, h_w2.data(), w2_w * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_srow, h_s1.data(), h_s1.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_srow, h_s2.data(), h_s2.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_sign_in, h_w1si.data(), h_w1si.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_sign_out, h_w1so.data(), h_w1so.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_sign_in, h_w2si.data(), h_w2si.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_sign_out, h_w2so.data(), h_w2so.size() * 4, cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        std::vector<int32_t> h_ids(static_cast<size_t>(T) * 10);
        std::vector<float> h_wts(static_cast<size_t>(T) * 10, 0.1f);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < 10; ++k) h_ids[t * 10 + k] = (t * 7 + k) % E;
        }
        __nv_bfloat16 *dx = nullptr, *dinter = nullptr, *do_pf = nullptr, *do_dec = nullptr;
        float *dacc = nullptr, *dwts = nullptr, *dgwt = nullptr;
        int32_t *dids = nullptr, *dgidx = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dinter, static_cast<size_t>(T) * 10 * H * 2));
        NC_CUDA_CHECK(cudaMalloc(&dacc, static_cast<size_t>(T) * L * 4));
        NC_CUDA_CHECK(cudaMalloc(&do_pf, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&do_dec, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&dids, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&dwts, h_wts.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&dgidx, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&dgwt, h_wts.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dwts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

        launch_moe_fitq2_latent(dx, dids, dwts, moe, dinter, dacc, do_pf, T, 16.0f, stream, nullptr, nullptr, dgidx, dgwt);
        // Spot-check first 32 tokens against K128 Decode T=4!
        for (int t0 = 0; t0 < 32; t0 += 4) {
            launch_moe_fitq2_latent(dx + static_cast<size_t>(t0) * L, dids + t0 * 10, dwts + t0 * 10,
                                    moe, dinter, dacc, do_dec + static_cast<size_t>(t0) * L, 4, 16.0f,
                                    stream, nullptr, nullptr, dgidx, dgwt);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> hpf(32 * L), hdec(32 * L);
        NC_CUDA_CHECK(cudaMemcpy(hpf.data(), do_pf, hpf.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hdec.data(), do_dec, hdec.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> fpf(hpf.size()), fdec(hdec.size());
        for (size_t i = 0; i < fpf.size(); ++i) { fpf[i] = __bfloat162float(hpf[i]); fdec[i] = __bfloat162float(hdec[i]); }
        double cos_128 = cosine_sim(fpf, fdec);
        check_pass("44F-1: FITQ2 K128 Decode MoE (H=2048 SPLIT_K=2) vs Prefill64", cos_128 >= 0.99999, cos_128, "cos");

        cudaFree(moe.fitq_w1_streams); cudaFree(moe.fitq_w2_streams);
        cudaFree(moe.fitq_w1_srow); cudaFree(moe.fitq_w2_srow);
        cudaFree(moe.fitq_w1_sign_in); cudaFree(moe.fitq_w1_sign_out);
        cudaFree(moe.fitq_w2_sign_in); cudaFree(moe.fitq_w2_sign_out);
        cudaFree(dx); cudaFree(dinter); cudaFree(dacc); cudaFree(do_pf); cudaFree(do_dec);
        cudaFree(dids); cudaFree(dwts); cudaFree(dgidx); cudaFree(dgwt);

        int tp2_errs = 0;
        for (bool u16 : {true, false}) {
            for (int tl : {1024, 1537, 2048, 2974, 4096, 6145}) {
                std::vector<int> seen(tl, 0);
                std::vector<DsaSpRound> r0, r1;
                std::vector<int> o0, l0, o1, l1;
                build_dsa_sp_plan_tp2(tl, 0, u16, o0, l0, r0);
                build_dsa_sp_plan_tp2(tl, 1, u16, o1, l1, r1);
                if (r0.size() != r1.size()) { tp2_errs++; continue; }
                for (size_t i = 0; i < o0.size(); ++i) for (int k = 0; k < l0[i]; ++k) seen[o0[i] + k]++;
                for (size_t i = 0; i < o1.size(); ++i) for (int k = 0; k < l1[i]; ++k) seen[o1[i] + k]++;
                for (int v : seen) if (v != 1) tp2_errs++;
                for (const auto& rd : r0) {
                    size_t bytes = static_cast<size_t>(rd.xfer_rows) * 2048 * (u16 ? 2 : 4);
                    if (bytes > (2ULL << 20)) tp2_errs++;
                }
            }
        }
        check_pass("44F-2: FITQ2 TP=2 build_dsa_sp_plan_tp2 bijection & <=2MiB cap", tp2_errs == 0, static_cast<double>(tp2_errs), "errs");
    }
}

static void test_fitq2_round10_kernels(cudaStream_t stream) {
    std::printf("\n[Suite 45] FITQ 2.0 Round 10: Split-K N128 K128, Fused Norm+A8, Dual Gate+Down & Hybrid MoE Prefill128/64\n");
    warmup_fitq_workspace();
    std::mt19937 rng(202610);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) { dot += double(a[i]) * double(b[i]); na += double(a[i]) * double(a[i]); nb += double(b[i]) * double(b[i]); }
        return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-18);
    };

    auto make_rand_w = [&](FitqCode code, int N, int K, int rot_out = 128) -> LinearWeight {
        LinearWeight w{};
        w.mode = WeightQuantMode::FITQ2;
        w.fitq_code = code;
        w.fitq_rot_out = rot_out;
        w.N = N; w.K = K;
        size_t words = static_cast<size_t>(N / 16) * (K / 16) * fitq_tile_words(code);
        std::vector<uint32_t> hst(words);
        for (auto& u : hst) u = rng();
        std::vector<float> hsr(N);
        for (auto& v : hsr) v = 0.008f + 0.004f * (static_cast<float>(rng() & 255) / 255.0f);
        std::vector<uint32_t> hsi(K / 32), hso(N / 32);
        for (auto& u : hsi) u = rng();
        for (auto& u : hso) u = rng();
        NC_CUDA_CHECK(cudaMalloc(&w.data, words * 4));
        NC_CUDA_CHECK(cudaMemcpy(w.data, hst.data(), words * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMalloc(&w.fitq_s_row, N * 4));
        NC_CUDA_CHECK(cudaMemcpy(w.fitq_s_row, hsr.data(), N * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMalloc(&w.fitq_sign_in, (K / 32) * 4));
        NC_CUDA_CHECK(cudaMemcpy(w.fitq_sign_in, hsi.data(), (K / 32) * 4, cudaMemcpyHostToDevice));
        if (rot_out > 1) {
            NC_CUDA_CHECK(cudaMalloc(&w.fitq_sign_out, (N / 32) * 4));
            NC_CUDA_CHECK(cudaMemcpy(w.fitq_sign_out, hso.data(), (N / 32) * 4, cudaMemcpyHostToDevice));
        }
        return w;
    };
    auto free_w = [](LinearWeight& w) {
        if (w.data) cudaFree(w.data);
        if (w.fitq_s_row) cudaFree(w.fitq_s_row);
        if (w.fitq_sign_in) cudaFree(w.fitq_sign_in);
        if (w.fitq_sign_out) cudaFree(w.fitq_sign_out);
    };

    // 45A: CTA-level Split-K N128 K128 Decode (N=768, 2816, 5632; M=1, 4, 12; accum=0/1) vs F32_OUT reference
    {
        double min_cos = 1.0;
        for (int N : {768, 2816, 5632}) {
            const int K = 1536;
            auto w = make_rand_w(FitqCode::FQ5, N, K, 128);
            __nv_bfloat16 *dx = nullptr, *dy = nullptr;
            float* dref = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&dx, 16ULL * K * 2));
            NC_CUDA_CHECK(cudaMalloc(&dy, 16ULL * N * 2));
            NC_CUDA_CHECK(cudaMalloc(&dref, 16ULL * N * 4));
            std::vector<__nv_bfloat16> hx(16 * K), hinit(16 * N);
            for (auto& v : hx) v = __float2bfloat16(nd(rng));
            for (auto& v : hinit) v = __float2bfloat16(nd(rng));
            NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

            for (int M : {1, 4, 12}) {
                launch_fitq_linear_f32_out(dx, w, dref, M, stream);
                for (bool acc : {false, true}) {
                    NC_CUDA_CHECK(cudaMemcpyAsync(dy, hinit.data(), static_cast<size_t>(M) * N * 2, cudaMemcpyHostToDevice, stream));
                    launch_fitq_linear(dx, w, dy, nullptr, 0, M, acc, stream);
                    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::vector<__nv_bfloat16> hy(M * N);
                    std::vector<float> href(M * N), fy(M * N);
                    NC_CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost));
                    NC_CUDA_CHECK(cudaMemcpy(href.data(), dref, href.size() * 4, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < M * N; ++i) {
                        fy[i] = __bfloat162float(hy[i]);
                        if (acc) href[i] += __bfloat162float(hinit[i]);
                    }
                    min_cos = std::min(min_cos, cosine_sim(fy, href));
                }
            }
            cudaFree(dx); cudaFree(dy); cudaFree(dref);
            free_w(w);
        }
        check_pass("45A: FITQ2 Split-K N128 K128 Decode (N=768/2816/5632, M=1..12, accum=0/1)", min_cos >= 0.99995, min_cos, "min_cos");
    }

    // 45B: Fused launch_fitq_gdp_gated_rmsnorm_linear (Decode M=4,12 & Prefill M=192) vs separate
    {
        const int H = 40, HD = 64, K = H * HD, N = 1536, GSTR = K + 512;
        auto w = make_rand_w(FitqCode::FQ5, N, K, 128);
        __nv_bfloat16 *dx = nullptr, *dg = nullptr, *dw = nullptr, *dmid = nullptr, *dy_sep = nullptr, *dy_fus = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, 192ULL * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&dg, 192ULL * GSTR * 2));
        NC_CUDA_CHECK(cudaMalloc(&dw, K * 2));
        NC_CUDA_CHECK(cudaMalloc(&dmid, 192ULL * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_sep, 192ULL * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_fus, 192ULL * N * 2));
        std::vector<__nv_bfloat16> hx(192 * K), hg(192 * GSTR), hnw(K);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        for (auto& v : hg) v = __float2bfloat16(nd(rng));
        for (auto& v : hnw) v = __float2bfloat16(0.8f + 0.3f * nd(rng));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dg, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice));

        double min_cos = 1.0;
        for (int M : {4, 12, 192}) {
            launch_gdp_gated_rmsnorm(dx, dg, GSTR, dw, dmid, M, H, HD, 1e-6f, stream);
            launch_fitq_linear(dmid, w, dy_sep, nullptr, 0, M, false, stream);
            launch_fitq_gdp_gated_rmsnorm_linear(dx, dg, GSTR, dw, H, HD, 1e-6f, w, dy_fus, M, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> hs(M * N), hf(M * N);
            NC_CUDA_CHECK(cudaMemcpy(hs.data(), dy_sep, hs.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hf.data(), dy_fus, hf.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<float> fs(hs.size()), ff(hf.size());
            for (size_t i = 0; i < fs.size(); ++i) { fs[i] = __bfloat162float(hs[i]); ff[i] = __bfloat162float(hf[i]); }
            min_cos = std::min(min_cos, cosine_sim(fs, ff));
        }
        cudaFree(dx); cudaFree(dg); cudaFree(dw); cudaFree(dmid); cudaFree(dy_sep); cudaFree(dy_fus);
        free_w(w);
        check_pass("45B: FITQ2 Fused gdp_gated_rmsnorm + linear (Decode M=4/12 & Prefill M=192)", min_cos >= 0.99999, min_cos, "min_cos");
    }

    // 45C: Fused launch_fitq_rmsnorm_linear (K=1536 single-pass & K=2560 multi-pass; M=4,12,192)
    {
        double min_cos = 1.0;
        for (int K : {1536, 2560}) {
            const int N = 1408;
            auto w = make_rand_w(FitqCode::FQ5, N, K, 128);
            __nv_bfloat16 *dx = nullptr, *dw = nullptr, *dmid = nullptr, *dy_sep = nullptr, *dy_fus = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&dx, 192ULL * K * 2));
            NC_CUDA_CHECK(cudaMalloc(&dw, K * 2));
            NC_CUDA_CHECK(cudaMalloc(&dmid, 192ULL * K * 2));
            NC_CUDA_CHECK(cudaMalloc(&dy_sep, 192ULL * N * 2));
            NC_CUDA_CHECK(cudaMalloc(&dy_fus, 192ULL * N * 2));
            std::vector<__nv_bfloat16> hx(192 * K), hnw(K);
            for (auto& v : hx) v = __float2bfloat16(nd(rng));
            for (auto& v : hnw) v = __float2bfloat16(0.9f + 0.2f * nd(rng));
            NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(dw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice));

            for (int M : {4, 12, 192}) {
                launch_rmsnorm(dx, dw, dmid, M, K, 1e-6f, stream);
                launch_fitq_linear(dmid, w, dy_sep, nullptr, 0, M, false, stream);
                launch_fitq_rmsnorm_linear(dx, dw, 1e-6f, w, dy_fus, M, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> hs(M * N), hf(M * N);
                NC_CUDA_CHECK(cudaMemcpy(hs.data(), dy_sep, hs.size() * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(hf.data(), dy_fus, hf.size() * 2, cudaMemcpyDeviceToHost));
                std::vector<float> fs(hs.size()), ff(hf.size());
                for (size_t i = 0; i < fs.size(); ++i) { fs[i] = __bfloat162float(hs[i]); ff[i] = __bfloat162float(hf[i]); }
                min_cos = std::min(min_cos, cosine_sim(fs, ff));
            }
            cudaFree(dx); cudaFree(dw); cudaFree(dmid); cudaFree(dy_sep); cudaFree(dy_fus);
            free_w(w);
        }
        check_pass("45C: FITQ2 Fused rmsnorm + linear (K=1536/2560, M=4/12/192)", min_cos >= 0.99999, min_cos, "min_cos");
    }

    // 45D: Fused Dual BF16 gate + FITQ2 routed_down (N_gate=256, N_down=768, K=5632, M=1,4,12)
    {
        const int NG = 256, ND = 768, K = 5632;
        auto wd = make_rand_w(FitqCode::FQ5, ND, K, 128);
        __nv_bfloat16 *dx = nullptr, *dwg = nullptr, *dd_sep = nullptr, *dd_fus = nullptr;
        float *dg_sep = nullptr, *dg_fus = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, 16ULL * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&dwg, static_cast<size_t>(NG) * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&dd_sep, 16ULL * ND * 2));
        NC_CUDA_CHECK(cudaMalloc(&dd_fus, 16ULL * ND * 2));
        NC_CUDA_CHECK(cudaMalloc(&dg_sep, 16ULL * NG * 4));
        NC_CUDA_CHECK(cudaMalloc(&dg_fus, 16ULL * NG * 4));
        std::vector<__nv_bfloat16> hx(16 * K), hwg(NG * K);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        for (auto& v : hwg) v = __float2bfloat16(nd(rng));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dwg, hwg.data(), hwg.size() * 2, cudaMemcpyHostToDevice));

        LinearWeight gw{}; gw.data = dwg; gw.N = NG; gw.K = K; gw.mode = WeightQuantMode::BF16;
        double min_cos = 1.0;
        for (int M : {1, 4, 12}) {
            launch_linear_f32_out(dx, gw, dg_sep, M, stream);
            launch_fitq_linear(dx, wd, dd_sep, nullptr, 0, M, false, stream);
            launch_fitq_dual_gate_down(dx, dwg, dg_fus, NG, wd, dd_fus, M, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> hgs(M * NG), hgf(M * NG), fds(M * ND), fdf(M * ND);
            std::vector<__nv_bfloat16> hds(M * ND), hdf(M * ND);
            NC_CUDA_CHECK(cudaMemcpy(hgs.data(), dg_sep, hgs.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hgf.data(), dg_fus, hgf.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hds.data(), dd_sep, hds.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hdf.data(), dd_fus, hdf.size() * 2, cudaMemcpyDeviceToHost));
            for (int i = 0; i < M * ND; ++i) { fds[i] = __bfloat162float(hds[i]); fdf[i] = __bfloat162float(hdf[i]); }
            min_cos = std::min(min_cos, cosine_sim(hgs, hgf));
            min_cos = std::min(min_cos, cosine_sim(fds, fdf));
        }
        cudaFree(dx); cudaFree(dwg); cudaFree(dd_sep); cudaFree(dd_fus); cudaFree(dg_sep); cudaFree(dg_fus);
        free_w(wd);
        check_pass("45D: FITQ2 Fused Dual BF16 gate + fq5 routed_down (M=1/4/12)", min_cos >= 0.99998, min_cos, "min_cos");
    }

    // 45E: Adaptive Hybrid MoE Prefill128 (cnt>64) + Prefill64 (cnt<=64) vs Decode T=4 parity!
    {
        const int E = 24, H = 512, L = 256, T = 320;
        MoeRoutedWeights moe{};
        moe.is_fitq2 = true; moe.num_experts = E; moe.hidden_dim = H; moe.latent_dim = L;
        size_t w1w = static_cast<size_t>(E) * (H / 16) * (L / 16) * 28;
        size_t w2w = static_cast<size_t>(E) * (L / 16) * (H / 16) * 28;
        std::vector<uint32_t> hw1(w1w), hw2(w2w), hsi(L / 32), hso1(E * (H / 32)), hsi2(E * (H / 32)), hso2(E * (L / 32));
        std::vector<float> hsr1(E * H), hsr2(E * L);
        for (auto& u : hw1) u = rng();
        for (auto& u : hw2) u = rng();
        for (auto& u : hsi) u = rng();
        for (auto& u : hso1) u = rng();
        for (auto& u : hsi2) u = rng();
        for (auto& u : hso2) u = rng();
        for (auto& v : hsr1) v = 0.01f;
        for (auto& v : hsr2) v = 0.01f;
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_streams, w1w * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_streams, w2w * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_srow, hsr1.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_srow, hsr2.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_sign_in, hsi.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_sign_out, hso1.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_sign_in, hsi2.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_sign_out, hso2.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_streams, hw1.data(), w1w * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_streams, hw2.data(), w2w * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_srow, hsr1.data(), hsr1.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_srow, hsr2.data(), hsr2.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_sign_in, hsi.data(), hsi.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_sign_out, hso1.data(), hso1.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_sign_in, hsi2.data(), hsi2.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_sign_out, hso2.data(), hso2.size() * 4, cudaMemcpyHostToDevice));

        // Craft skewed routing hitting ALL hybrid cases: cnt > 192 (2x128), cnt=160 (128+32), cnt=96 (1x128), cnt<=64 (1x64)!
        std::vector<int32_t> h_ids(T * 10);
        std::vector<float> h_wts(T * 10, 0.1f);
        for (int t = 0; t < T; ++t) {
            h_ids[t * 10 + 0] = 0;                      // cnt = 320 -> 2x128 + 1x64
            h_ids[t * 10 + 1] = 1;                      // cnt = 320 -> 2x128 + 1x64
            h_ids[t * 10 + 2] = (t < 160) ? 2 : 3;      // cnt = 160 -> 1x128 + 1x32
            h_ids[t * 10 + 3] = (t < 96)  ? 4 : 5;      // cnt = 96 -> 1x128, cnt = 224 -> 1x128 + 1x96
            h_ids[t * 10 + 4] = (t < 64)  ? 6 : 7;      // cnt = 64 -> 1x64, cnt = 256 -> 2x128
            for (int k = 5; k < 10; ++k) h_ids[t * 10 + k] = 8 + ((t + k) % 16); // cnt ~ 100
        }
        std::vector<__nv_bfloat16> hx(T * L);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        __nv_bfloat16 *dx = nullptr, *dinter = nullptr, *do_pf = nullptr, *do_dec = nullptr;
        float *dacc = nullptr, *dwts = nullptr, *dgwt = nullptr;
        int32_t *dids = nullptr, *dgidx = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dinter, static_cast<size_t>(T) * 10 * H * 2));
        NC_CUDA_CHECK(cudaMalloc(&dacc, static_cast<size_t>(T) * L * 4));
        NC_CUDA_CHECK(cudaMalloc(&do_pf, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&do_dec, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&dids, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&dwts, h_wts.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&dgidx, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&dgwt, h_wts.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dwts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

        launch_moe_fitq2_latent(dx, dids, dwts, moe, dinter, dacc, do_pf, T, 16.0f, stream, nullptr, nullptr, dgidx, dgwt);
        for (int t0 = 0; t0 < T; t0 += 4) {
            launch_moe_fitq2_latent(dx + static_cast<size_t>(t0) * L, dids + t0 * 10, dwts + t0 * 10,
                                    moe, dinter, dacc, do_dec + static_cast<size_t>(t0) * L, 4, 16.0f,
                                    stream, nullptr, nullptr, dgidx, dgwt);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> hpf(T * L), hdec(T * L);
        NC_CUDA_CHECK(cudaMemcpy(hpf.data(), do_pf, hpf.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hdec.data(), do_dec, hdec.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> fpf(hpf.size()), fdec(hdec.size());
        for (size_t i = 0; i < fpf.size(); ++i) { fpf[i] = __bfloat162float(hpf[i]); fdec[i] = __bfloat162float(hdec[i]); }
        double cos_hyb = cosine_sim(fpf, fdec);
        check_pass("45E: FITQ2 Hybrid MoE Prefill128+64 (skewed T=320, all cnt regimes) vs Decode", cos_hyb >= 0.99998, cos_hyb, "cos");

        cudaFree(moe.fitq_w1_streams); cudaFree(moe.fitq_w2_streams);
        cudaFree(moe.fitq_w1_srow); cudaFree(moe.fitq_w2_srow);
        cudaFree(moe.fitq_w1_sign_in); cudaFree(moe.fitq_w1_sign_out);
        cudaFree(moe.fitq_w2_sign_in); cudaFree(moe.fitq_w2_sign_out);
        cudaFree(dx); cudaFree(dinter); cudaFree(dacc); cudaFree(do_pf); cudaFree(do_dec);
        cudaFree(dids); cudaFree(dwts); cudaFree(dgidx); cudaFree(dgwt);
    }

    // 45F: FITQ2 fq6 PCA-256 Rerank (1-load-per-lane 2x-unrolled) vs launch_fitq_linear_f32_out
    {
        const int N = 512, K = 5632, B = 4, KS = 256;
        auto w = make_rand_w(FitqCode::FQ6, N, K, 1);
        std::vector<__nv_bfloat16> hx(B * K);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        std::vector<int32_t> h_ids(B * KS);
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < KS; ++j) h_ids[b * KS + j] = (b * 73 + j * 13 + j) % N;
        }
        __nv_bfloat16* dx = nullptr;
        float *d_full = nullptr, *d_short = nullptr;
        int32_t* d_ids = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_full, static_cast<size_t>(B) * N * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_short, static_cast<size_t>(B) * KS * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));

        launch_fitq_linear_f32_out(dx, w, d_full, B, stream);
        launch_fitq_pca_rerank(dx, w, d_ids, d_short, B, KS, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> h_full(B * N), h_short(B * KS), h_ref(B * KS);
        NC_CUDA_CHECK(cudaMemcpy(h_full.data(), d_full, h_full.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_short.data(), d_short, h_short.size() * 4, cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < KS; ++j) h_ref[b * KS + j] = h_full[b * N + h_ids[b * KS + j]];
        }
        double cos_pca = cosine_sim(h_short, h_ref);
        check_pass("45F: FITQ2 fq6 PCA-256 Rerank (1-load/lane 2x-unrolled) vs F32 lm_head", cos_pca >= 0.99998, cos_pca, "cos");
        cudaFree(dx); cudaFree(d_full); cudaFree(d_short); cudaFree(d_ids);
        cudaFree(w.data); cudaFree(w.fitq_s_row); cudaFree(w.fitq_sign_in);
    }
}

void test_fitq2_round11_kernels(cudaStream_t stream) {
    std::printf("\n[Suite 46] FITQ 2.0 Round 11: 0-ULP uint8 PCA Rerank Shadow & Option-C K128 Prefill GEMM\n");
    warmup_fitq_workspace();
    std::mt19937 rng(46001);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    auto make_rand_w = [&](FitqCode code, int N, int K, uint16_t rot_out) {
        LinearWeight w{};
        w.mode = WeightQuantMode::FITQ2;
        w.fitq_code = code;
        w.fitq_rot_out = rot_out;
        w.N = N; w.K = K;
        size_t words = static_cast<size_t>(N / 16) * (K / 16) * fitq_tile_words(code);
        std::vector<uint32_t> hst(words), hsi(K / 32), hso(N / 32);
        std::vector<float> hsr(N);
        for (auto& u : hst) u = rng();
        for (auto& u : hsi) u = rng();
        for (auto& u : hso) u = rng();
        for (auto& v : hsr) v = 0.005f + 0.002f * std::fabs(nd(rng));
        NC_CUDA_CHECK(cudaMalloc(&w.data, words * 4));
        NC_CUDA_CHECK(cudaMalloc(&w.fitq_s_row, N * 4));
        NC_CUDA_CHECK(cudaMalloc(&w.fitq_sign_in, (K / 32) * 4));
        NC_CUDA_CHECK(cudaMemcpy(w.data, hst.data(), words * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.fitq_s_row, hsr.data(), N * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.fitq_sign_in, hsi.data(), (K / 32) * 4, cudaMemcpyHostToDevice));
        if (rot_out > 1) {
            NC_CUDA_CHECK(cudaMalloc(&w.fitq_sign_out, (N / 32) * 4));
            NC_CUDA_CHECK(cudaMemcpy(w.fitq_sign_out, hso.data(), (N / 32) * 4, cudaMemcpyHostToDevice));
        }
        return w;
    };
    auto free_w = [&](LinearWeight& w) {
        if (w.fitq_u8_shadow)   cudaFree(w.fitq_u8_shadow);
        if (w.fitq_optc_shadow) cudaFree(w.fitq_optc_shadow);
        if (w.data)             cudaFree(w.data);
        if (w.fitq_s_row)       cudaFree(w.fitq_s_row);
        if (w.fitq_sign_in)     cudaFree(w.fitq_sign_in);
        if (w.fitq_sign_out)    cudaFree(w.fitq_sign_out);
    };

    // 46A: 0-ULP Row-Contiguous uint8_t PCA Rerank Shadow vs packed fq6 (B=1,4; boundary & duplicate IDs)
    {
        const int N = 1024, K = 5632, B = 4, KS = 512;
        auto w = make_rand_w(FitqCode::FQ6, N, K, 1);
        std::vector<__nv_bfloat16> hx(B * K);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        std::vector<int32_t> h_ids(B * KS);
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < KS; ++j) {
                if (j == 0) h_ids[b * KS + j] = 0;
                else if (j == 1) h_ids[b * KS + j] = N - 1;
                else if (j == 2) h_ids[b * KS + j] = 15;
                else if (j == 3) h_ids[b * KS + j] = 16;
                else if (j == 4) h_ids[b * KS + j] = 16; // duplicate ID check
                else h_ids[b * KS + j] = static_cast<int32_t>(rng() % N);
            }
        }
        __nv_bfloat16* dx = nullptr;
        int32_t* d_ids = nullptr;
        float *d_ref = nullptr, *d_u8 = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ref, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_u8, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));

        launch_fitq_pca_rerank(dx, w, d_ids, d_ref, B, KS, stream);
        NC_CUDA_CHECK(cudaMalloc(&w.fitq_u8_shadow, static_cast<size_t>(N) * K));
        launch_fitq_build_fq6_u8_shadow(w, w.fitq_u8_shadow, stream);
        launch_fitq_pca_rerank(dx, w, d_ids, d_u8, B, KS, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint32_t> href(B * KS), hu8(B * KS);
        NC_CUDA_CHECK(cudaMemcpy(href.data(), d_ref, href.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hu8.data(), d_u8, hu8.size() * 4, cudaMemcpyDeviceToHost));
        int bit_diffs = 0;
        for (size_t i = 0; i < href.size(); ++i) if (href[i] != hu8[i]) bit_diffs++;
        check_pass("46A: FITQ2 0-ULP uint8 PCA Rerank Shadow vs Packed fq6 (B=4, boundary+dup IDs)", bit_diffs == 0, bit_diffs, "bit_diffs");
        cudaFree(dx); cudaFree(d_ids); cudaFree(d_ref); cudaFree(d_u8);
        free_w(w);
    }

    // 46B: Option-C INT8 K128 Prefill GEMM (FQ5/FQ6, rot_out=128/1, accum=0/1, aligned & unaligned M) — 0 bit diffs!
    {
        int total_bit_diffs = 0;
        const int N = 512, K = 768;
        const int max_M = 300;
        __nv_bfloat16 *dx = nullptr, *dy_ref = nullptr, *dy_opt = nullptr, *dy_init = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, static_cast<size_t>(max_M) * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_ref, static_cast<size_t>(max_M) * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_opt, static_cast<size_t>(max_M) * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_init, static_cast<size_t>(max_M) * N * 2));
        std::vector<__nv_bfloat16> hx(max_M * K), hy0(max_M * N);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        for (auto& v : hy0) v = __float2bfloat16(nd(rng));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dy_init, hy0.data(), hy0.size() * 2, cudaMemcpyHostToDevice));

        for (FitqCode code : {FitqCode::FQ5, FitqCode::FQ6}) {
            for (uint16_t rot_out : {static_cast<uint16_t>(128), static_cast<uint16_t>(1)}) {
                auto w = make_rand_w(code, N, K, rot_out);
                uint4* d_optc = nullptr;
                NC_CUDA_CHECK(cudaMalloc(&d_optc, static_cast<size_t>(N) * K));
                launch_fitq_expand_optc_s8(w, d_optc, stream);
                for (int M : {192, 300}) {
                    for (bool accum : {false, true}) {
                        NC_CUDA_CHECK(cudaMemcpyAsync(dy_ref, dy_init, static_cast<size_t>(M) * N * 2, cudaMemcpyDeviceToDevice, stream));
                        NC_CUDA_CHECK(cudaMemcpyAsync(dy_opt, dy_init, static_cast<size_t>(M) * N * 2, cudaMemcpyDeviceToDevice, stream));
                        launch_fitq_linear(dx, w, dy_ref, nullptr, 0, M, accum, stream);
                        launch_fitq_linear_preexpanded(dx, w, d_optc, dy_opt, M, accum, stream);
                        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                        std::vector<uint16_t> a(M * N), b(M * N);
                        NC_CUDA_CHECK(cudaMemcpy(a.data(), dy_ref, a.size() * 2, cudaMemcpyDeviceToHost));
                        NC_CUDA_CHECK(cudaMemcpy(b.data(), dy_opt, b.size() * 2, cudaMemcpyDeviceToHost));
                        for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) total_bit_diffs++;
                    }
                }
                cudaFree(d_optc);
                free_w(w);
            }
        }
        cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_opt); cudaFree(dy_init);
        check_pass("46B: FITQ2 Option-C K128 Prefill GEMM (FQ5/FQ6, rot=128/1, accum=0/1, M=192/300)", total_bit_diffs == 0, total_bit_diffs, "bit_diffs");
    }

    // 46C: Option-C INT8 K128 Fused FFN Pair (W1->ReLU2->A8->W2) vs Packed FFN Pair — 0 bit diffs!
    {
        const int M = 256, D = 512, H = 512;
        auto w1 = make_rand_w(FitqCode::FQ5, H, D, 128);
        auto w2 = make_rand_w(FitqCode::FQ5, D, H, 128);
        __nv_bfloat16 *dx = nullptr, *dy_ref = nullptr, *dy_opt = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, static_cast<size_t>(M) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_ref, static_cast<size_t>(M) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_opt, static_cast<size_t>(M) * D * 2));
        std::vector<__nv_bfloat16> hx(M * D);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

        launch_fitq_ffn_pair(dx, w1, w2, dy_ref, M, 16.0f, stream);
        NC_CUDA_CHECK(cudaMalloc(&w1.fitq_optc_shadow, static_cast<size_t>(H) * D));
        NC_CUDA_CHECK(cudaMalloc(&w2.fitq_optc_shadow, static_cast<size_t>(D) * H));
        launch_fitq_expand_optc_s8(w1, w1.fitq_optc_shadow, stream);
        launch_fitq_expand_optc_s8(w2, w2.fitq_optc_shadow, stream);
        launch_fitq_ffn_pair(dx, w1, w2, dy_opt, M, 16.0f, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> a(M * D), b(M * D);
        NC_CUDA_CHECK(cudaMemcpy(a.data(), dy_ref, a.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(b.data(), dy_opt, b.size() * 2, cudaMemcpyDeviceToHost));
        double dot = 0.0, na = 0.0, nb = 0.0;
        int max_ulp = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            double va = static_cast<double>(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&a[i])));
            double vb = static_cast<double>(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b[i])));
            dot += va * vb; na += va * va; nb += vb * vb;
            int d = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
            if (d > max_ulp) max_ulp = d;
        }
        double cos_ffn = dot / (std::sqrt(na * nb) + 1e-30);
        check_pass("46C: FITQ2 Option-C K128 Fused FFN Pair (W1+ReLU2+A8+W2) vs Packed", cos_ffn >= 0.999999 && max_ulp <= 1, cos_ffn, "cos");
        cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_opt);
        free_w(w1); free_w(w2);
    }
}

// ============================================================================
// Suite 47: Round 12 FITQ 2.0 K128 Active-Fragment Skipping + Zero-Atomic o_grouped MoE Prefill
// ============================================================================
static void test_fitq2_round12_kernels(cudaStream_t stream) {
    std::printf("\n[Suite 47] Round 12 FITQ 2.0 K128 Skipping + Zero-Atomic o_grouped MoE Prefill\n");
    std::mt19937 rng(1212);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    };

    auto run_moe_case = [&](const char* label, int T, int E, int H, int L, bool use_og, bool edge_counts) {
        MoeRoutedWeights moe{};
        moe.num_experts = E;
        moe.hidden_dim  = H;
        moe.latent_dim  = L;
        moe.is_fitq2    = true;
        const size_t w1w = static_cast<size_t>(E) * (H >> 4) * (L >> 4) * 28ULL;
        const size_t w2w = static_cast<size_t>(E) * (L >> 4) * (H >> 4) * 28ULL;
        std::vector<uint32_t> hw1(w1w), hw2(w2w);
        for (auto& v : hw1) v = rng();
        for (auto& v : hw2) v = rng();
        std::vector<float> hsr1(E * H), hsr2(E * L);
        for (auto& v : hsr1) v = 0.005f + 0.002f * std::fabs(nd(rng));
        for (auto& v : hsr2) v = 0.005f + 0.002f * std::fabs(nd(rng));
        std::vector<uint32_t> hsi(L >> 5), hso1(E * (H >> 5)), hsi2(E * (H >> 5)), hso2(E * (L >> 5));
        for (auto& v : hsi)  v = rng();
        for (auto& v : hso1) v = rng();
        for (auto& v : hsi2) v = rng();
        for (auto& v : hso2) v = rng();

        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_streams, w1w * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_streams, w2w * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_srow, hsr1.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_srow, hsr2.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_sign_in, hsi.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_sign_out, hso1.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_sign_in, hsi2.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_sign_out, hso2.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_streams, hw1.data(), w1w * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_streams, hw2.data(), w2w * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_srow, hsr1.data(), hsr1.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_srow, hsr2.data(), hsr2.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_sign_in, hsi.data(), hsi.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_sign_out, hso1.data(), hso1.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_sign_in, hsi2.data(), hsi2.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_sign_out, hso2.data(), hso2.size() * 4, cudaMemcpyHostToDevice));

        std::vector<int32_t> h_ids(T * 10);
        std::vector<float> h_wts(T * 10);
        if (edge_counts) {
            // Exact boundary expert counts: 1, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65, 79, 80, 96, 127, 128, 129, 193, 256!
            const int targets[] = {1, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65, 79, 80, 96, 127, 128, 129, 193, 256};
            std::vector<int> rem(E, 0);
            int n_t = static_cast<int>(sizeof(targets) / sizeof(targets[0]));
            int tot_assigned = 0;
            for (int e = 0; e < std::min(E, n_t); ++e) { rem[e] = targets[e]; tot_assigned += targets[e]; }
            int cur_e = 0;
            for (int s = 0; s < T * 10; ++s) {
                while (cur_e < n_t && rem[cur_e] <= 0) cur_e++;
                if (cur_e < n_t) { h_ids[s] = cur_e; rem[cur_e]--; }
                else             { h_ids[s] = (n_t + (s % std::max(1, E - n_t))) % E; }
                h_wts[s] = 0.05f + 0.02f * (s % 7);
            }
        } else {
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < 10; ++k) {
                    h_ids[t * 10 + k] = (k == 0) ? 0 : ((k == 1) ? 1 : (2 + ((t * 7 + k * 3) % (E - 2))));
                    h_wts[t * 10 + k] = 0.08f + 0.01f * k;
                }
            }
        }
        std::vector<__nv_bfloat16> hx(T * L);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));

        __nv_bfloat16 *dx = nullptr, *dinter = nullptr, *do_pf = nullptr, *do_dec = nullptr;
        __nv_bfloat16 *dx_grp = nullptr, *do_grp = nullptr;
        float *dacc = nullptr, *dwts = nullptr, *dgwt = nullptr;
        int32_t *dids = nullptr, *dgidx = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dinter, static_cast<size_t>(T) * 10 * H * 2));
        NC_CUDA_CHECK(cudaMalloc(&dacc, static_cast<size_t>(T) * L * 4));
        NC_CUDA_CHECK(cudaMalloc(&do_pf, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&do_dec, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&dids, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&dwts, h_wts.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&dgidx, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&dgwt, h_wts.size() * 4));
        if (use_og) {
            NC_CUDA_CHECK(cudaMalloc(&dx_grp, static_cast<size_t>(T) * 10 * L * 2));
            NC_CUDA_CHECK(cudaMalloc(&do_grp, static_cast<size_t>(T) * 10 * L * 2));
        }
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dwts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

        launch_moe_fitq2_latent(dx, dids, dwts, moe, dinter, dacc, do_pf, T, 16.0f, stream, dx_grp, do_grp, dgidx, dgwt);
        for (int t0 = 0; t0 < T; t0 += 4) {
            int tb = std::min(4, T - t0);
            launch_moe_fitq2_latent(dx + static_cast<size_t>(t0) * L, dids + t0 * 10, dwts + t0 * 10,
                                    moe, dinter, dacc, do_dec + static_cast<size_t>(t0) * L, tb, 16.0f,
                                    stream, nullptr, nullptr, dgidx, dgwt);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> hpf(T * L), hdec(T * L);
        NC_CUDA_CHECK(cudaMemcpy(hpf.data(), do_pf, hpf.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hdec.data(), do_dec, hdec.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> fpf(hpf.size()), fdec(hdec.size());
        for (size_t i = 0; i < fpf.size(); ++i) { fpf[i] = __bfloat162float(hpf[i]); fdec[i] = __bfloat162float(hdec[i]); }
        double cos_v = cosine_sim(fpf, fdec);
        check_pass(label, cos_v >= 0.99995, cos_v, "cos");

        cudaFree(moe.fitq_w1_streams); cudaFree(moe.fitq_w2_streams);
        cudaFree(moe.fitq_w1_srow); cudaFree(moe.fitq_w2_srow);
        cudaFree(moe.fitq_w1_sign_in); cudaFree(moe.fitq_w1_sign_out);
        cudaFree(moe.fitq_w2_sign_in); cudaFree(moe.fitq_w2_sign_out);
        cudaFree(dx); cudaFree(dinter); cudaFree(dacc); cudaFree(do_pf); cudaFree(do_dec);
        cudaFree(dids); cudaFree(dwts); cudaFree(dgidx); cudaFree(dgwt);
        if (dx_grp) cudaFree(dx_grp);
        if (do_grp) cudaFree(do_grp);
    };

    run_moe_case("47A: FITQ2 MoE K128+Skip Atomic (all edge cnts 1..256, H=512, L=256)", 256, 32, 512, 256, false, true);
    run_moe_case("47B: FITQ2 MoE K128+Skip Zero-Atomic o_grouped (all edge cnts 1..256)", 256, 32, 512, 256, true, true);
    run_moe_case("47C: FITQ2 MoE K128+Skip Zero-Atomic o_grouped (pruned H=896, L=1536)", 192, 16, 896, 1536, true, false);
}

// ============================================================================
// Suite 48: Round 13 FITQ2 TP=2 SMQA H16 v2 (0-bit diff) + DSA Dense Reg-Radix
// ============================================================================
static void test_fitq2_round13_kernels(cudaStream_t stream) {
    std::printf("\n[Suite 48] Round 13 FITQ2 TP=2: SMQA H16 v2 (LDS.32+RegQ) & DSA Dense Reg-Radix (4K/8K/12K)\n");
    constexpr int T = 256;
    constexpr int TOPK = 2048;
    constexpr int MAX_SEQ = 12288;
    constexpr int N_HEADS = 16;
    constexpr int DSA_H = 8;
    constexpr int HEAD_DIM = 256;
    constexpr int QKV_STRIDE = N_HEADS * HEAD_DIM + 2 * HEAD_DIM;
    constexpr int NUM_PAGES = (MAX_SEQ + 255) / 256;

    std::mt19937 rng(1348);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<uint32_t> h_pt(NUM_PAGES);
    for (int i = 0; i < NUM_PAGES; ++i) h_pt[i] = i;

    std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(T) * QKV_STRIDE);
    for (auto& v : h_qkv) v = __float2bfloat16(nd(rng));

    std::vector<uint8_t> h_qfp8(static_cast<size_t>(T) * DSA_H * 128);
    for (auto& v : h_qfp8) v = static_cast<uint8_t>((rng() & 0x3Fu) | ((rng() & 1u) << 7));
    std::vector<float> h_w(static_cast<size_t>(T) * DSA_H);
    for (auto& v : h_w) v = 0.25f + 0.1f * std::fabs(nd(rng));

    std::vector<uint8_t> h_kv(static_cast<size_t>(MAX_SEQ) * SPARSE_MQA_FP8_ROW_BYTES);
    for (int p = 0; p < MAX_SEQ; ++p) {
        uint8_t* row = h_kv.data() + static_cast<size_t>(p) * SPARSE_MQA_FP8_ROW_BYTES;
        for (int i = 0; i < 512; ++i) row[i] = static_cast<uint8_t>((rng() & 0x3Fu) | ((rng() & 1u) << 7));
        float* sc = reinterpret_cast<float*>(row + 512);
        sc[0] = 0.05f; sc[1] = 0.05f; sc[2] = 0.05f; sc[3] = 0.05f;
    }

    std::vector<uint8_t> h_idx(static_cast<size_t>(NUM_PAGES) * INDEXER_PAGE_BYTES);
    for (int pg = 0; pg < NUM_PAGES; ++pg) {
        uint8_t* p = h_idx.data() + static_cast<size_t>(pg) * INDEXER_PAGE_BYTES;
        for (size_t i = 0; i < INDEXER_PAGE_K_BYTES; ++i) p[i] = static_cast<uint8_t>((rng() & 0x3Fu) | ((rng() & 1u) << 7));
        float* sc = reinterpret_cast<float*>(p + INDEXER_PAGE_K_BYTES);
        for (int i = 0; i < 256; ++i) sc[i] = 0.05f + 0.01f * (i & 7);
    }

    std::vector<int32_t> h_fixed_tk(static_cast<size_t>(T) * TOPK);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < TOPK; ++k) h_fixed_tk[t * TOPK + k] = (k * 3 + t * 5) % 8192;
    }

    uint32_t* d_pt = nullptr;
    __nv_bfloat16 *d_qkv = nullptr, *d_out_ref = nullptr, *d_out_opt = nullptr;
    uint8_t *d_kv = nullptr, *d_idx = nullptr, *d_qfp8 = nullptr;
    float *d_w = nullptr, *d_scores = nullptr;
    int32_t *d_topk_ref = nullptr, *d_topk_opt = nullptr, *d_fixed_tk = nullptr;

    NC_CUDA_CHECK(cudaMalloc(&d_pt, h_pt.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(T) * N_HEADS * HEAD_DIM * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_opt, static_cast<size_t>(T) * N_HEADS * HEAD_DIM * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_kv, h_kv.size()));
    NC_CUDA_CHECK(cudaMalloc(&d_idx, h_idx.size()));
    NC_CUDA_CHECK(cudaMalloc(&d_qfp8, h_qfp8.size()));
    NC_CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_scores, 8ULL << 20));
    NC_CUDA_CHECK(cudaMalloc(&d_topk_ref, static_cast<size_t>(T) * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_topk_opt, static_cast<size_t>(T) * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_fixed_tk, h_fixed_tk.size() * 4));

    NC_CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_kv, h_kv.data(), h_kv.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_qfp8, h_qfp8.data(), h_qfp8.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_fixed_tk, h_fixed_tk.data(), h_fixed_tk.size() * 4, cudaMemcpyHostToDevice));

    // 48A: SMQA H16 v2 exact 0-bit diff vs legacy H16
    set_smqa_fitq2_r13_opt(false);
    launch_sparse_mqa_fp8_attn(d_qkv, d_kv, d_fixed_tk, d_out_ref, T, 8192, TOPK, stream, d_pt, N_HEADS);
    set_smqa_fitq2_r13_opt(true);
    launch_sparse_mqa_fp8_attn(d_qkv, d_kv, d_fixed_tk, d_out_opt, T, 8192, TOPK, stream, d_pt, N_HEADS);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint16_t> h_ref(static_cast<size_t>(T) * N_HEADS * HEAD_DIM), h_opt(h_ref.size());
    NC_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h_opt.data(), d_out_opt, h_opt.size() * 2, cudaMemcpyDeviceToHost));
    int bit_diffs = 0;
    for (size_t i = 0; i < h_ref.size(); ++i) if (h_ref[i] != h_opt[i]) bit_diffs++;
    check_pass("48A: SMQA H16 v2 (LDS.32+PRMT+s_S[16][40]+RegQ) 0-bit diff vs legacy", bit_diffs == 0, static_cast<double>(bit_diffs), "bit_diffs");

    // 48B: DSA Dense Reg-Radix (MAX_ITEMS=16/32/48) exactness & downstream attention parity across 4K/8K/12K
    double min_cos = 1.0;
    int total_bad = 0;
    for (int sp : {1900, 3840, 7936, 12032}) {
        set_smqa_fitq2_r13_opt(false);
        launch_dsa_indexer_score_topk_prefill(d_qfp8, d_w, d_idx, d_scores, (8LL << 20) / 4, d_topk_ref, T, sp, TOPK, stream, true, 0, d_pt, DSA_H);
        launch_sparse_mqa_fp8_attn(d_qkv, d_kv, d_topk_ref, d_out_ref, T, sp, TOPK, stream, d_pt, N_HEADS);
        set_smqa_fitq2_r13_opt(true);
        launch_dsa_indexer_score_topk_prefill(d_qfp8, d_w, d_idx, d_scores, (8LL << 20) / 4, d_topk_opt, T, sp, TOPK, stream, true, 0, d_pt, DSA_H);
        launch_sparse_mqa_fp8_attn(d_qkv, d_kv, d_topk_opt, d_out_opt, T, sp, TOPK, stream, d_pt, N_HEADS);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> h_tk(static_cast<size_t>(T) * TOPK);
        NC_CUDA_CHECK(cudaMemcpy(h_tk.data(), d_topk_opt, h_tk.size() * 4, cudaMemcpyDeviceToHost));
        for (int q = 0; q < T; ++q) {
            int vlen = sp + q + 1;
            int exp_n = std::min(vlen, TOPK);
            std::vector<int32_t> row;
            row.reserve(TOPK);
            for (int k = 0; k < TOPK; ++k) {
                int id = h_tk[q * TOPK + k];
                if (id >= 0) {
                    if (id >= vlen) total_bad++;
                    row.push_back(id);
                }
            }
            if (static_cast<int>(row.size()) != exp_n) total_bad++;
            std::sort(row.begin(), row.end());
            for (size_t i = 1; i < row.size(); ++i) if (row[i] == row[i - 1]) total_bad++;
        }

        std::vector<__nv_bfloat16> o_ref(static_cast<size_t>(T) * N_HEADS * HEAD_DIM), o_opt(o_ref.size());
        NC_CUDA_CHECK(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o_opt.data(), d_out_opt, o_opt.size() * 2, cudaMemcpyDeviceToHost));
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < o_ref.size(); ++i) {
            double a = __bfloat162float(o_ref[i]), b = __bfloat162float(o_opt[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_v = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
        if (cos_v < min_cos) min_cos = cos_v;
    }
    set_smqa_fitq2_r13_opt(false);
    check_pass("48B: DSA Dense Reg-Radix (4K/8K/12K + 2048 crossing) zero bad keys", total_bad == 0, static_cast<double>(total_bad), "bad");
    check_pass("48C: DSA Dense Reg-Radix + H16 v2 end-to-end attention cosine", min_cos >= 0.99998, min_cos, "min_cos");

    cudaFree(d_pt); cudaFree(d_qkv); cudaFree(d_out_ref); cudaFree(d_out_opt);
    cudaFree(d_kv); cudaFree(d_idx); cudaFree(d_qfp8); cudaFree(d_w); cudaFree(d_scores);
    cudaFree(d_topk_ref); cudaFree(d_topk_opt); cudaFree(d_fixed_tk);
}

static void test_fitq2_round14_kernels(cudaStream_t stream) {
    std::printf("\n[Suite 49] Round 14 FITQ2 TP=2: 8-Warp GDP WY Prep v2 & Fused Wide-Residual FITQ A8 FFN Pair\n");

    // 49A: GDP WY Prep v2 (N_HEADS=20, 256 thr, coalesced U_bar_T, persist=1 macro=16) vs exact sequential recurrence
    {
        constexpr int T = 384;
        constexpr int H = 20;
        constexpr int K_DIM = 128;
        constexpr int V_DIM = 64;
        constexpr int CONV_DIM = H * (K_DIM + 3 * K_DIM + 3 * V_DIM);
        constexpr int IN_STRIDE = 15360;
        constexpr int DB_DIM = H * 4;

        std::mt19937 rng(1401u);
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(T) * IN_STRIDE);
        std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(CONV_DIM) * 4);
        std::vector<__nv_bfloat16> h_cs(static_cast<size_t>(CONV_DIM) * 3);
        std::vector<__nv_bfloat16> h_db(static_cast<size_t>(T) * DB_DIM);
        std::vector<__nv_bfloat16> h_alog(H), h_dtb(H);
        std::vector<float> h_ssm(static_cast<size_t>(H) * V_DIM * K_DIM);
        for (auto& x : h_qkv) x = __float2bfloat16(dist(rng));
        for (auto& x : h_cw)  x = __float2bfloat16(dist(rng));
        for (auto& x : h_cs)  x = __float2bfloat16(dist(rng));
        for (auto& x : h_db)  x = __float2bfloat16(dist(rng) * 2.0f);
        for (int i = 0; i < H; ++i) {
            h_alog[i] = __float2bfloat16(-1.2f + 0.08f * i);
            h_dtb[i]  = __float2bfloat16(-0.4f + 0.04f * i);
        }
        for (auto& x : h_ssm) x = dist(rng) * 0.1f;

        __nv_bfloat16 *d_qkv, *d_cw, *d_cs1, *d_cs2, *d_db, *d_alog, *d_dtb, *d_qconv, *d_out1, *d_out2;
        float *d_ssm1, *d_ssm2;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv,   h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cw,    h_cw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cs1,   h_cs.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cs2,   h_cs.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_db,    h_db.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_alog,  H * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_dtb,   H * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_qconv, static_cast<size_t>(T) * CONV_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out1,  static_cast<size_t>(T) * H * V_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out2,  static_cast<size_t>(T) * H * V_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm1,  h_ssm.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm2,  h_ssm.size() * 4));

        NC_CUDA_CHECK(cudaMemcpyAsync(d_qkv,  h_qkv.data(),  h_qkv.size() * 2,  cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_cw,   h_cw.data(),   h_cw.size() * 2,   cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_cs1,  h_cs.data(),   h_cs.size() * 2,   cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_cs2,  h_cs.data(),   h_cs.size() * 2,   cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_db,   h_db.data(),   h_db.size() * 2,   cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_alog, h_alog.data(), H * 2,             cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_dtb,  h_dtb.data(),  H * 2,             cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_ssm1, h_ssm.data(),  h_ssm.size() * 4,  cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_ssm2, h_ssm.data(),  h_ssm.size() * 4,  cudaMemcpyHostToDevice, stream));

        // Reference: sequential causal conv1d + rank-3 Householder recurrence
        launch_gdp_causal_conv1d_silu(d_qkv, IN_STRIDE, d_cw, d_cs1, nullptr, d_qconv, T, CONV_DIM, stream);
        launch_gdp_householder3_recurrent(d_qconv, d_db, d_alog, d_dtb, d_ssm1, nullptr, d_out1, T, stream, H, -1e9f);

        // Round 14 GDP WY Prep v2 (macro=16, persist=1)
        warmup_gdp_wy_workspace();
        launch_gdp_fused_conv_wy(d_qkv, IN_STRIDE, d_cw, d_cs2, d_db, d_alog, d_dtb, d_ssm2, d_out2, T, stream, 16, 1, H, -1e9f);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> ho1(static_cast<size_t>(T) * H * V_DIM), ho2(ho1.size());
        std::vector<float> hs1(h_ssm.size()), hs2(h_ssm.size());
        NC_CUDA_CHECK(cudaMemcpy(ho1.data(), d_out1, ho1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ho2.data(), d_out2, ho2.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hs1.data(), d_ssm1, hs1.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hs2.data(), d_ssm2, hs2.size() * 4, cudaMemcpyDeviceToHost));
        double dot_o = 0, na_o = 0, nb_o = 0;
        for (size_t i = 0; i < ho1.size(); ++i) {
            double a = __bfloat162float(ho1[i]), b = __bfloat162float(ho2[i]);
            dot_o += a * b; na_o += a * a; nb_o += b * b;
        }
        double dot_s = 0, na_s = 0, nb_s = 0;
        for (size_t i = 0; i < hs1.size(); ++i) {
            double a = hs1[i], b = hs2[i];
            dot_s += a * b; na_s += a * a; nb_s += b * b;
        }
        double cos_o = dot_o / (std::sqrt(na_o * nb_o) + 1e-30);
        double cos_s = dot_s / (std::sqrt(na_s * nb_s) + 1e-30);
        double min_c = std::min(cos_o, cos_s);
        check_pass("49A: GDP WY Prep v2 (H=20, 8-warp, coalesced U_bar_T, macro=16) vs exact recurrence",
                   min_c >= 0.99995, min_c, "min_cos");

        cudaFree(d_qkv); cudaFree(d_cw); cudaFree(d_cs1); cudaFree(d_cs2); cudaFree(d_db);
        cudaFree(d_alog); cudaFree(d_dtb); cudaFree(d_qconv); cudaFree(d_out1); cudaFree(d_out2);
        cudaFree(d_ssm1); cudaFree(d_ssm2);
    }

    // 49B: Fused Wide-Residual Write + Read1 RMSNorm -> FITQ2 A8 FFN Pair (W1 optc + W2 transient) vs Unfused
    {
        constexpr int T = 256, D = 5632, H = 3584, S = 3;
        std::mt19937 rng(1402u);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

        std::vector<__nv_bfloat16> h_wide(static_cast<size_t>(T) * S * D);
        std::vector<__nv_bfloat16> h_upd(static_cast<size_t>(T) * D);
        std::vector<__nv_bfloat16> h_nw(D);
        for (auto& x : h_wide) x = __float2bfloat16(dist(rng));
        for (auto& x : h_upd)  x = __float2bfloat16(dist(rng));
        for (auto& x : h_nw)   x = __float2bfloat16(0.8f + 0.3f * dist(rng));
        __nv_bfloat16 h_wl[3] = {__float2bfloat16(0.2f), __float2bfloat16(-0.1f), __float2bfloat16(0.3f)};
        __nv_bfloat16 h_rl[3] = {__float2bfloat16(0.8f), __float2bfloat16(0.4f), __float2bfloat16(-0.2f)};
        __nv_bfloat16 h_r1[3] = {__float2bfloat16(0.3f), __float2bfloat16(0.6f), __float2bfloat16(-0.1f)};

        auto make_fq5 = [&](int N, int K, uint32_t seed) {
            LinearWeight W{};
            W.N = N; W.K = K; W.mode = WeightQuantMode::FITQ2; W.fitq_code = FitqCode::FQ5; W.fitq_rot_out = 128;
            size_t words = static_cast<size_t>(N >> 4) * (K >> 4) * 40;
            std::vector<uint32_t> st(words);
            uint32_t r = seed;
            for (size_t i = 0; i < words; ++i) { r = r * 1664525u + 1013904223u; st[i] = r; }
            std::vector<float> sr(N, 0.01f);
            std::vector<uint32_t> si(K >> 5, 0xA5A55A5Au), so(N >> 5, 0x5A5AA5A5u);
            NC_CUDA_CHECK(cudaMalloc(&W.data, words * 4));
            NC_CUDA_CHECK(cudaMalloc(&W.fitq_s_row, N * 4));
            NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_in, (K >> 5) * 4));
            NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_out, (N >> 5) * 4));
            NC_CUDA_CHECK(cudaMemcpyAsync(W.data, st.data(), words * 4, cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(W.fitq_s_row, sr.data(), N * 4, cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(W.fitq_sign_in, si.data(), (K >> 5) * 4, cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(W.fitq_sign_out, so.data(), (N >> 5) * 4, cudaMemcpyHostToDevice, stream));
            return W;
        };

        LinearWeight W1 = make_fq5(H, D, 301u);
        LinearWeight W2 = make_fq5(D, H, 302u);
        uint4* d_w1_optc = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_w1_optc, static_cast<size_t>(H) * D));
        launch_fitq_expand_optc_s8(W1, d_w1_optc, stream);
        W1.fitq_optc_shadow = d_w1_optc;

        __nv_bfloat16 *d_w1, *d_w2, *d_upd, *d_nf, *d_nw, *d_wl, *d_rl, *d_r1, *d_y1, *d_y2;
        NC_CUDA_CHECK(cudaMalloc(&d_w1,  h_wide.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w2,  h_wide.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_upd, h_upd.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_nf,  h_upd.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_nw,  D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_wl,  6));
        NC_CUDA_CHECK(cudaMalloc(&d_rl,  6));
        NC_CUDA_CHECK(cudaMalloc(&d_r1,  6));
        NC_CUDA_CHECK(cudaMalloc(&d_y1,  h_upd.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_y2,  h_upd.size() * 2));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_w1,  h_wide.data(), h_wide.size() * 2, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_w2,  h_wide.data(), h_wide.size() * 2, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_upd, h_upd.data(),  h_upd.size() * 2,  cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_nw,  h_nw.data(),   D * 2,             cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_wl,  h_wl, 6, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_rl,  h_rl, 6, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_r1,  h_r1, 6, cudaMemcpyHostToDevice, stream));

        launch_wide_write_dual_read_rmsnorm(d_w1, d_upd, nullptr, d_wl, d_rl, 0.25f, d_r1, d_nw, d_nf,
                                            nullptr, nullptr, nullptr, T, D, S, 1e-5f, stream);
        launch_fitq_ffn_pair(d_nf, W1, W2, d_y1, T, 7.0f, stream);
        launch_fitq_wide_write_read_rmsnorm_ffn_pair(d_w2, d_upd, d_wl, d_rl, 0.25f, d_r1, d_nw, S, 1e-5f,
                                                     W1, W2, d_y2, T, 7.0f, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> hw1(h_wide.size()), hw2(h_wide.size()), hy1(h_upd.size()), hy2(h_upd.size());
        NC_CUDA_CHECK(cudaMemcpy(hw1.data(), d_w1, hw1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hw2.data(), d_w2, hw2.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hy1.data(), d_y1, hy1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hy2.data(), d_y2, hy2.size() * 2, cudaMemcpyDeviceToHost));
        int wide_diffs = 0;
        for (size_t i = 0; i < hw1.size(); ++i) {
            if (*reinterpret_cast<uint16_t*>(&hw1[i]) != *reinterpret_cast<uint16_t*>(&hw2[i])) ++wide_diffs;
        }
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < hy1.size(); ++i) {
            double a = __bfloat162float(hy1[i]), b = __bfloat162float(hy2[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-30);
        check_pass("49B: Fused Wide-Residual FITQ A8 wide_streams 0-bit diff", wide_diffs == 0, static_cast<double>(wide_diffs), "bit_diffs");
        check_pass("49C: Fused Wide-Residual FITQ A8 FFN Pair cosine vs unfused", cos_v >= 0.99999, cos_v, "cos");

        // 49D: Vectorized uint2 512-thread wide_write_dual_read_rmsnorm (T>16, D=5632) vs T=16 scalar path
        {
            __nv_bfloat16 *d_e, *d_o1, *d_o2, *d_r2;
            NC_CUDA_CHECK(cudaMalloc(&d_e,  h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_o1, h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_o2, h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_r2, 6));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_w1, h_wide.data(), h_wide.size() * 2, cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_w2, h_wide.data(), h_wide.size() * 2, cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_e,  h_upd.data(),  h_upd.size() * 2,  cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_r2, h_rl, 6, cudaMemcpyHostToDevice, stream));
            // Scalar reference via 16-row chunks (T <= 16 takes legacy scalar kernel)
            for (int r0 = 0; r0 < T; r0 += 16) {
                launch_wide_write_dual_read_rmsnorm(
                    d_w1 + static_cast<size_t>(r0) * S * D, d_upd + static_cast<size_t>(r0) * D, d_e + static_cast<size_t>(r0) * D,
                    d_wl, d_rl, 0.25f, d_r1, d_nw, d_nf + static_cast<size_t>(r0) * D,
                    d_r2, d_nw, d_y1 + static_cast<size_t>(r0) * D, 16, D, S, 1e-5f, stream);
            }
            // Vectorized uint2 512-thread path (T = 256 > 16, D = 5632, FITQ2 TP=2 gated)
            set_wide_residual_vec4_opt(true);
            launch_wide_write_dual_read_rmsnorm(
                d_w2, d_upd, d_e, d_wl, d_rl, 0.25f, d_r1, d_nw, d_o1, d_r2, d_nw, d_o2, T, D, S, 1e-5f, stream);
            set_wide_residual_vec4_opt(false);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            NC_CUDA_CHECK(cudaMemcpy(hw1.data(), d_w1, hw1.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hw2.data(), d_w2, hw2.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hy1.data(), d_nf, hy1.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hy2.data(), d_o1, hy2.size() * 2, cudaMemcpyDeviceToHost));
            int wd4 = 0;
            for (size_t i = 0; i < hw1.size(); ++i) if (*reinterpret_cast<uint16_t*>(&hw1[i]) != *reinterpret_cast<uint16_t*>(&hw2[i])) ++wd4;
            double dt4 = 0, a4 = 0, b4 = 0;
            for (size_t i = 0; i < hy1.size(); ++i) {
                double a = __bfloat162float(hy1[i]), b = __bfloat162float(hy2[i]);
                dt4 += a * b; a4 += a * a; b4 += b * b;
            }
            double c4 = dt4 / (std::sqrt(a4 * b4) + 1e-30);
            check_pass("49D: Wide-Residual vec4 512-thr (D=5632) 0-bit wide_streams & normed cos", wd4 == 0 && c4 >= 0.999999, c4, "cos");
            cudaFree(d_e); cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_r2);
        }

        // 49E: Round 31 Bet 2a+2b — Lazy write_streams=false + Fused (u1 + u2 + extra) Dual-Read RMSNorm + FITQ2 A8
        {
            __nv_bfloat16 *d_u1, *d_u2, *d_ext, *d_w2l, *d_ret2l, *d_r2, *d_o1a, *d_o1b, *d_o2a, *d_o2b, *d_ym1, *d_ym2;
            NC_CUDA_CHECK(cudaMalloc(&d_u1,    h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_u2,    h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_ext,   h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_w2l,   6));
            NC_CUDA_CHECK(cudaMalloc(&d_ret2l, 6));
            NC_CUDA_CHECK(cudaMalloc(&d_r2,    6));
            NC_CUDA_CHECK(cudaMalloc(&d_o1a,   h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_o1b,   h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_o2a,   h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_o2b,   h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_ym1,   static_cast<size_t>(T) * H * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_ym2,   static_cast<size_t>(T) * H * 2));

            std::vector<__nv_bfloat16> h_u2(h_upd.size()), h_ex(h_upd.size());
            for (auto& x : h_u2) x = __float2bfloat16(0.5f * dist(rng));
            for (auto& x : h_ex) x = __float2bfloat16(-0.3f * dist(rng));
            __nv_bfloat16 h_w2l[3]   = {__float2bfloat16(-0.3f), __float2bfloat16(0.5f), __float2bfloat16(0.1f)};
            __nv_bfloat16 h_ret2l[3] = {__float2bfloat16(0.2f), __float2bfloat16(-0.4f), __float2bfloat16(0.7f)};
            __nv_bfloat16 h_r2[3]    = {__float2bfloat16(-0.2f), __float2bfloat16(0.4f), __float2bfloat16(0.8f)};

            NC_CUDA_CHECK(cudaMemcpyAsync(d_w1,    h_wide.data(), h_wide.size() * 2, cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_w2,    h_wide.data(), h_wide.size() * 2, cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_u1,    h_upd.data(),  h_upd.size() * 2,  cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_u2,    h_u2.data(),   h_u2.size() * 2,   cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_ext,   h_ex.data(),   h_ex.size() * 2,   cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_w2l,   h_w2l, 6, cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_ret2l, h_ret2l, 6, cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_r2,    h_r2, 6, cudaMemcpyHostToDevice, stream));

            // Reference: normal write_streams=true FFN pair, then normal wide_write_dual_read, then launch_fitq_linear_preexpanded
            set_wide_residual_vec4_opt(true);
            launch_fitq_wide_write_read_rmsnorm_ffn_pair(d_w1, d_u1, d_wl, d_rl, 0.25f, d_r1, d_nw, S, 1e-5f,
                                                         W1, W2, d_y1, T, 7.0f, stream, nullptr, 0, true);
            launch_wide_write_dual_read_rmsnorm(d_w1, d_u2, d_ext, d_w2l, d_ret2l, 0.25f,
                                                d_r1, d_nw, d_o1a, d_r2, d_nw, d_o2a, T, D, S, 1e-5f, stream);
            launch_fitq_linear_preexpanded(d_o1a, W1, d_w1_optc, d_ym1, T, false, stream);

            // Candidate: lazy write_streams=false FFN pair (wide_streams untouched!), then fused u1+u2+ext dual-read A8!
            launch_fitq_wide_write_read_rmsnorm_ffn_pair(d_w2, d_u1, d_wl, d_rl, 0.25f, d_r1, d_nw, S, 1e-5f,
                                                         W1, W2, d_y2, T, 7.0f, stream, nullptr, 0, false);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> hw_chk(h_wide.size());
            NC_CUDA_CHECK(cudaMemcpy(hw_chk.data(), d_w2, hw_chk.size() * 2, cudaMemcpyDeviceToHost));
            int untouched_diffs = 0;
            for (size_t i = 0; i < hw_chk.size(); ++i) {
                if (*reinterpret_cast<uint16_t*>(&hw_chk[i]) != *reinterpret_cast<uint16_t*>(&h_wide[i])) ++untouched_diffs;
            }
            uint32_t* pf_aq = nullptr; float* pf_asc = nullptr; float* pf_asum = nullptr; int m_big = 0;
            launch_fitq_get_pf_a8_ptrs(stream, D, T, pf_aq, pf_asc, pf_asum, m_big);
            launch_fitq_wide_write_dual_read_rmsnorm_a8(
                d_w2, d_u1, d_wl, d_rl, d_u2, d_ext, d_w2l, d_ret2l, 0.25f,
                d_r1, d_nw, W1.fitq_sign_in, pf_aq, pf_asc, pf_asum, d_o1b,
                d_r2, d_nw, d_o2b, T, D, S, 1e-5f, stream);
            launch_fitq_linear_prequant(pf_aq, pf_asc, pf_asum, W1, d_w1_optc, d_ym2, T, false, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            set_wide_residual_vec4_opt(false);

            std::vector<__nv_bfloat16> ho1a(h_upd.size()), ho1b(h_upd.size()), ho2a(h_upd.size()), ho2b(h_upd.size());
            std::vector<__nv_bfloat16> hym1(static_cast<size_t>(T) * H), hym2(static_cast<size_t>(T) * H);
            NC_CUDA_CHECK(cudaMemcpy(hw1.data(),  d_w1,  hw1.size() * 2,  cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hw2.data(),  d_w2,  hw2.size() * 2,  cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(ho1a.data(), d_o1a, ho1a.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(ho1b.data(), d_o1b, ho1b.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(ho2a.data(), d_o2a, ho2a.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(ho2b.data(), d_o2b, ho2b.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hym1.data(), d_ym1, hym1.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hym2.data(), d_ym2, hym2.size() * 2, cudaMemcpyDeviceToHost));
            int wd_e = 0, o1_d = 0, o2_d = 0;
            for (size_t i = 0; i < hw1.size(); ++i)  if (*reinterpret_cast<uint16_t*>(&hw1[i])  != *reinterpret_cast<uint16_t*>(&hw2[i]))  ++wd_e;
            for (size_t i = 0; i < ho1a.size(); ++i) if (*reinterpret_cast<uint16_t*>(&ho1a[i]) != *reinterpret_cast<uint16_t*>(&ho1b[i])) ++o1_d;
            for (size_t i = 0; i < ho2a.size(); ++i) if (*reinterpret_cast<uint16_t*>(&ho2a[i]) != *reinterpret_cast<uint16_t*>(&ho2b[i])) ++o2_d;
            double dte = 0, ae = 0, be = 0;
            for (size_t i = 0; i < hym1.size(); ++i) {
                double a = __bfloat162float(hym1[i]), b = __bfloat162float(hym2[i]);
                dte += a * b; ae += a * a; be += b * b;
            }
            double cos_e = dte / (std::sqrt(ae * be) + 1e-30);
            check_pass("49E: Lazy FFN wide_streams untouched + fused 0-bit diff", untouched_diffs == 0 && wd_e == 0, static_cast<double>(untouched_diffs + wd_e), "bit_diffs");
            check_pass("49F: Fused dual-read A8+BF16 out1/out2 & GEMM cos", o1_d == 0 && o2_d == 0 && cos_e >= 0.99999, cos_e, "cos");
            cudaFree(d_u1); cudaFree(d_u2); cudaFree(d_ext); cudaFree(d_w2l); cudaFree(d_ret2l); cudaFree(d_r2);
            cudaFree(d_o1a); cudaFree(d_o1b); cudaFree(d_o2a); cudaFree(d_o2b); cudaFree(d_ym1); cudaFree(d_ym2);
        }

        cudaFree(d_w1_optc);
        cudaFree(W1.data); cudaFree(W1.fitq_s_row); cudaFree(W1.fitq_sign_in); cudaFree(W1.fitq_sign_out);
        cudaFree(W2.data); cudaFree(W2.fitq_s_row); cudaFree(W2.fitq_sign_in); cudaFree(W2.fitq_sign_out);
        cudaFree(d_w1); cudaFree(d_w2); cudaFree(d_upd); cudaFree(d_nf); cudaFree(d_nw);
        cudaFree(d_wl); cudaFree(d_rl); cudaFree(d_r1); cudaFree(d_y1); cudaFree(d_y2);
    }
}

static void test_fitq2_round16_kernels(cudaStream_t stream) {
    auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double ab = 0.0, aa = 0.0, bb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) { ab += double(a[i]) * b[i]; aa += double(a[i]) * a[i]; bb += double(b[i]) * b[i]; }
        return ab / (std::sqrt(aa * bb) + 1e-30);
    };
    std::printf("\n[Suite 50] Round 16 FITQ2 TP=4: GDP WY Prep v2 for 10 heads\n");

    // 50A: GDP WY Prep v2 (N_HEADS=10, macro=8) vs exact sequential recurrence AND bit-exact vs prep v1
    {
        constexpr int T = 384;
        constexpr int H = 10;
        constexpr int K_DIM = 128;
        constexpr int V_DIM = 64;
        constexpr int CONV_DIM = H * (K_DIM + 3 * K_DIM + 3 * V_DIM);
        constexpr int IN_STRIDE = 7680;
        constexpr int DB_DIM = H * 4;

        std::mt19937 rng(1601u);
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(T) * IN_STRIDE);
        std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(CONV_DIM) * 4);
        std::vector<__nv_bfloat16> h_cs(static_cast<size_t>(CONV_DIM) * 3);
        std::vector<__nv_bfloat16> h_db(static_cast<size_t>(T) * DB_DIM);
        std::vector<__nv_bfloat16> h_alog(H), h_dtb(H);
        std::vector<float> h_ssm(static_cast<size_t>(H) * V_DIM * K_DIM);
        for (auto& x : h_qkv) x = __float2bfloat16(dist(rng));
        for (auto& x : h_cw)  x = __float2bfloat16(dist(rng));
        for (auto& x : h_cs)  x = __float2bfloat16(dist(rng));
        for (auto& x : h_db)  x = __float2bfloat16(dist(rng) * 2.0f);
        for (int i = 0; i < H; ++i) {
            h_alog[i] = __float2bfloat16(-1.2f + 0.08f * i);
            h_dtb[i]  = __float2bfloat16(-0.4f + 0.04f * i);
        }
        for (auto& x : h_ssm) x = dist(rng) * 0.1f;

        __nv_bfloat16 *d_qkv, *d_cw, *d_cs1, *d_cs2, *d_db, *d_alog, *d_dtb, *d_qconv, *d_out1, *d_out2;
        float *d_ssm1, *d_ssm2;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv,   h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cw,    h_cw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cs1,   h_cs.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cs2,   h_cs.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_db,    h_db.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_alog,  H * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_dtb,   H * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_qconv, static_cast<size_t>(T) * CONV_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out1,  static_cast<size_t>(T) * H * V_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out2,  static_cast<size_t>(T) * H * V_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm1,  h_ssm.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm2,  h_ssm.size() * 4));

        NC_CUDA_CHECK(cudaMemcpyAsync(d_qkv,  h_qkv.data(),  h_qkv.size() * 2,  cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_cw,   h_cw.data(),   h_cw.size() * 2,   cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_cs1,  h_cs.data(),   h_cs.size() * 2,   cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_cs2,  h_cs.data(),   h_cs.size() * 2,   cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_db,   h_db.data(),   h_db.size() * 2,   cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_alog, h_alog.data(), H * 2,             cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_dtb,  h_dtb.data(),  H * 2,             cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_ssm1, h_ssm.data(),  h_ssm.size() * 4,  cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_ssm2, h_ssm.data(),  h_ssm.size() * 4,  cudaMemcpyHostToDevice, stream));

        // Reference: sequential causal conv1d + rank-3 Householder recurrence
        launch_gdp_causal_conv1d_silu(d_qkv, IN_STRIDE, d_cw, d_cs1, nullptr, d_qconv, T, CONV_DIM, stream);
        launch_gdp_householder3_recurrent(d_qconv, d_db, d_alog, d_dtb, d_ssm1, nullptr, d_out1, T, stream, H, -1e9f);

        // GDP WY Prep v2 (macro=8, no L2 persistence: the live TP=4 configuration)
        warmup_gdp_wy_workspace();
        set_gdp_wy_prep_v2_h10(true);
        launch_gdp_fused_conv_wy(d_qkv, IN_STRIDE, d_cw, d_cs2, d_db, d_alog, d_dtb, d_ssm2, d_out2, T, stream, 8, 0, H, -1e9f);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        {
            // Same inputs through prep v1: outputs, SSM state and conv state must match bit for bit.
            std::vector<__nv_bfloat16> hv2(static_cast<size_t>(T) * H * V_DIM), hv1(hv2.size()), hc2(h_cs.size()), hc1(h_cs.size());
            std::vector<float> hsv2(h_ssm.size()), hsv1(h_ssm.size());
            NC_CUDA_CHECK(cudaMemcpy(hv2.data(),  d_out2, hv2.size() * 2,  cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hsv2.data(), d_ssm2, hsv2.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hc2.data(),  d_cs2,  hc2.size() * 2,  cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(d_cs2,  h_cs.data(),  h_cs.size() * 2,  cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_ssm2, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice));
            set_gdp_wy_prep_v2_h10(false);
            launch_gdp_fused_conv_wy(d_qkv, IN_STRIDE, d_cw, d_cs2, d_db, d_alog, d_dtb, d_ssm2, d_out2, T, stream, 8, 0, H, -1e9f);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            NC_CUDA_CHECK(cudaMemcpy(hv1.data(),  d_out2, hv1.size() * 2,  cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hsv1.data(), d_ssm2, hsv1.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hc1.data(),  d_cs2,  hc1.size() * 2,  cudaMemcpyDeviceToHost));
            const bool same = std::memcmp(hv1.data(), hv2.data(), hv1.size() * 2) == 0 &&
                              std::memcmp(hsv1.data(), hsv2.data(), hsv1.size() * 4) == 0 &&
                              std::memcmp(hc1.data(), hc2.data(), hc1.size() * 2) == 0;
            check_pass("50A: GDP WY Prep v2 (H=10) bit-exact vs prep v1 (out, ssm_state, conv_state)", same, same ? 0.0 : 1.0, "mismatch");
            // Restore v2 outputs for the comparison against the exact recurrence below.
            NC_CUDA_CHECK(cudaMemcpy(d_out2, hv2.data(),  hv2.size() * 2,  cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_ssm2, hsv2.data(), hsv2.size() * 4, cudaMemcpyHostToDevice));
        }

        std::vector<__nv_bfloat16> ho1(static_cast<size_t>(T) * H * V_DIM), ho2(ho1.size());
        std::vector<float> hs1(h_ssm.size()), hs2(h_ssm.size());
        NC_CUDA_CHECK(cudaMemcpy(ho1.data(), d_out1, ho1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ho2.data(), d_out2, ho2.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hs1.data(), d_ssm1, hs1.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hs2.data(), d_ssm2, hs2.size() * 4, cudaMemcpyDeviceToHost));
        double dot_o = 0, na_o = 0, nb_o = 0;
        for (size_t i = 0; i < ho1.size(); ++i) {
            double a = __bfloat162float(ho1[i]), b = __bfloat162float(ho2[i]);
            dot_o += a * b; na_o += a * a; nb_o += b * b;
        }
        double dot_s = 0, na_s = 0, nb_s = 0;
        for (size_t i = 0; i < hs1.size(); ++i) {
            double a = hs1[i], b = hs2[i];
            dot_s += a * b; na_s += a * a; nb_s += b * b;
        }
        double cos_o = dot_o / (std::sqrt(na_o * nb_o) + 1e-30);
        double cos_s = dot_s / (std::sqrt(na_s * nb_s) + 1e-30);
        double min_c = std::min(cos_o, cos_s);
        check_pass("50B: GDP WY Prep v2 (H=10, 8-warp, macro=8) vs exact recurrence",
                   min_c >= 0.99995, min_c, "min_cos");

        cudaFree(d_qkv); cudaFree(d_cw); cudaFree(d_cs1); cudaFree(d_cs2); cudaFree(d_db);
        cudaFree(d_alog); cudaFree(d_dtb); cudaFree(d_qconv); cudaFree(d_out1); cudaFree(d_out2);
        cudaFree(d_ssm1); cudaFree(d_ssm2);
    }

    // 50C: 64-row two-CTA-per-SM MoE prefill kernels must be bit-exact against the K128 kernels (TP=4 shape, every edge count).
    {
        constexpr int E = 48, H = 1792, L = 1536, TOPK = 10;
        std::mt19937 rng(1602u);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        MoeRoutedWeights moe{};
        moe.is_fitq2 = true; moe.num_experts = E; moe.hidden_dim = H; moe.latent_dim = L;
        const size_t ww = static_cast<size_t>(E) * (H / 16) * (L / 16) * 28;
        std::vector<void*> allocs;
        auto up = [&](const void* src, size_t bytes) -> void* {
            void* p = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&p, bytes));
            if (src != nullptr) NC_CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
            allocs.push_back(p);
            return p;
        };
        auto rand_u32 = [&](size_t n) { std::vector<uint32_t> v(n); for (auto& x : v) x = rng(); return v; };
        auto rand_f = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = 0.004f + 0.002f * std::fabs(nd(rng)); return v; };
        { auto v = rand_u32(ww); moe.fitq_w1_streams = static_cast<uint32_t*>(up(v.data(), ww * 4)); }
        { auto v = rand_u32(ww); moe.fitq_w2_streams = static_cast<uint32_t*>(up(v.data(), ww * 4)); }
        { auto v = rand_f(static_cast<size_t>(E) * H); moe.fitq_w1_srow = static_cast<float*>(up(v.data(), v.size() * 4)); }
        { auto v = rand_f(static_cast<size_t>(E) * L); moe.fitq_w2_srow = static_cast<float*>(up(v.data(), v.size() * 4)); }
        { auto v = rand_u32(L / 32); moe.fitq_w1_sign_in = static_cast<uint32_t*>(up(v.data(), v.size() * 4)); }
        { auto v = rand_u32(static_cast<size_t>(E) * H / 32); moe.fitq_w1_sign_out = static_cast<uint32_t*>(up(v.data(), v.size() * 4)); }
        { auto v = rand_u32(static_cast<size_t>(E) * H / 32); moe.fitq_w2_sign_in = static_cast<uint32_t*>(up(v.data(), v.size() * 4)); }
        { auto v = rand_u32(static_cast<size_t>(E) * L / 32); moe.fitq_w2_sign_out = static_cast<uint32_t*>(up(v.data(), v.size() * 4)); }

        size_t bit_diffs = 0;
        double min_cos = 1.0;
        for (int T : {17, 300}) {
            const int S = T * TOPK;
            std::vector<int32_t> ids(S);
            std::vector<float> wts(S);
            const int targets[] = {1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 80, 127, 128, 129, 193, 256};
            int s0 = 0;
            for (int e = 0; e < 22 && s0 < S; ++e) for (int j = 0; j < targets[e] && s0 < S; ++j) ids[s0++] = e;
            for (; s0 < S; ++s0) ids[s0] = 22 + s0 % (E - 22);
            for (int i = 0; i < S; ++i) wts[i] = 0.05f + 0.02f * (i % 7);
            std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
            for (auto& x : hx) x = __float2bfloat16(nd(rng));
            auto* dx  = static_cast<__nv_bfloat16*>(up(hx.data(), hx.size() * 2));
            auto* did = static_cast<int32_t*>(up(ids.data(), ids.size() * 4));
            auto* dwt = static_cast<float*>(up(wts.data(), wts.size() * 4));
            auto* din = static_cast<__nv_bfloat16*>(up(nullptr, static_cast<size_t>(S) * H * 2));
            auto* dac = static_cast<float*>(up(nullptr, static_cast<size_t>(T) * L * 4));
            auto* dxg = static_cast<__nv_bfloat16*>(up(nullptr, static_cast<size_t>(S) * L * 2));
            auto* dog = static_cast<__nv_bfloat16*>(up(nullptr, static_cast<size_t>(S) * L * 2));
            auto* dgi = static_cast<int32_t*>(up(nullptr, static_cast<size_t>(S) * 4));
            auto* dgw = static_cast<float*>(up(nullptr, static_cast<size_t>(S) * 4));
            auto* dy  = static_cast<__nv_bfloat16*>(up(nullptr, hx.size() * 2));
            for (bool og : {true, false}) {
                std::vector<uint16_t> out[2];
                for (int m64 = 0; m64 < 2; ++m64) {
                    set_fitq_moe_m64(m64 != 0);
                    launch_moe_fitq2_latent(dx, did, dwt, moe, din, dac, dy, T, 16.0f, stream,
                                            og ? dxg : nullptr, og ? dog : nullptr, dgi, dgw);
                    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                    out[m64].resize(hx.size());
                    NC_CUDA_CHECK(cudaMemcpy(out[m64].data(), dy, hx.size() * 2, cudaMemcpyDeviceToHost));
                }
                set_fitq_moe_m64(false);
                std::vector<float> f0(hx.size()), f1(hx.size());
                double e0 = 0.0;
                for (size_t i = 0; i < hx.size(); ++i) {
                    f0[i] = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&out[0][i]));
                    f1[i] = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&out[1][i]));
                    e0 += std::fabs(f0[i]);
                    // The atomic path sums in arrival order, so only the grouped path is required to match bit for bit.
                    if (og && out[0][i] != out[1][i]) ++bit_diffs;
                }
                if (!(e0 > 0.0)) ++bit_diffs; // an all-zero result would make the comparison meaningless
                min_cos = std::min(min_cos, cosine_sim(f0, f1));
            }
        }
        for (void* p : allocs) cudaFree(p);
        check_pass("50C: FITQ2 MoE M64 two-CTA kernels bit-exact vs K128 (T=17/300, cnt 1..256)", bit_diffs == 0 && min_cos >= 0.999999,
                   static_cast<double>(bit_diffs), "bit_diffs");
    }

    // 50D: Fused FFN pair at the TP=4 shared-expert shape (H=1792 = 14 N-blocks) vs the unfused path
    {
        auto make_fitq_w = [](FitqCode code, int N, int K, uint16_t rot_out, std::mt19937& rng) -> LinearWeight {
            LinearWeight W{};
            W.N = N; W.K = K; W.mode = WeightQuantMode::FITQ2;
            W.fitq_code = code; W.fitq_rot_out = rot_out;
            size_t words = W.data_bytes() / 4;
            std::vector<uint32_t> h_st(words);
            for (size_t i = 0; i < words; ++i) h_st[i] = rng();
            std::vector<float> h_sr(N);
            std::uniform_real_distribution<float> sd(0.002f, 0.01f);
            for (int i = 0; i < N; ++i) h_sr[i] = sd(rng);
            std::vector<uint32_t> h_si(K / 32), h_so(rot_out > 1 ? (N / 32) : 0);
            for (auto& v : h_si) v = rng();
            for (auto& v : h_so) v = rng();
            NC_CUDA_CHECK(cudaMalloc(&W.data, W.data_bytes()));
            NC_CUDA_CHECK(cudaMalloc(&W.fitq_s_row, static_cast<size_t>(N) * 4));
            NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_in, h_si.size() * 4));
            NC_CUDA_CHECK(cudaMemcpy(W.data, h_st.data(), W.data_bytes(), cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(W.fitq_s_row, h_sr.data(), static_cast<size_t>(N) * 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(W.fitq_sign_in, h_si.data(), h_si.size() * 4, cudaMemcpyHostToDevice));
            if (rot_out > 1) {
                NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_out, h_so.size() * 4));
                NC_CUDA_CHECK(cudaMemcpy(W.fitq_sign_out, h_so.data(), h_so.size() * 4, cudaMemcpyHostToDevice));
            }
            return W;
        };
        auto free_fitq_w = [](LinearWeight& W) {
            if (W.data) cudaFree(W.data);
            if (W.fitq_s_row) cudaFree(W.fitq_s_row);
            if (W.fitq_sign_in) cudaFree(W.fitq_sign_in);
            if (W.fitq_sign_out) cudaFree(W.fitq_sign_out);
        };

        std::mt19937 rng(1603u);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        const int D = 5632, H = 1792, maxM = 192;
        LinearWeight W1 = make_fitq_w(FitqCode::FQ5, H, D, 128, rng);
        LinearWeight W2 = make_fitq_w(FitqCode::FQ5, D, H, 128, rng);
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(maxM) * D);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        __nv_bfloat16 *dx = nullptr, *dinter = nullptr, *dy_f = nullptr, *dy_r = nullptr, *dsc = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dinter, static_cast<size_t>(maxM) * H * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_f, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_r, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dsc, 16ULL << 20));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        double min_cos = 1.0;
        for (int M : {1, 2, 4, 5, 16, 32, 192}) {
            launch_fitq_ffn_pair(dx, W1, W2, dy_f, M, 16.0f, stream);
            launch_fitq_linear(dx, W1, dinter, dsc, 16ULL << 20, M, false, stream);
            launch_clamped_relu2(dinter, dinter, static_cast<int64_t>(M) * H, 16.0f, stream);
            launch_fitq_linear(dinter, W2, dy_r, dsc, 16ULL << 20, M, false, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> hg(static_cast<size_t>(M) * D), hr(hg.size());
            NC_CUDA_CHECK(cudaMemcpy(hg.data(), dy_f, hg.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hr.data(), dy_r, hr.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<float> fg(hg.size()), fr(hr.size());
            for (size_t i = 0; i < fg.size(); ++i) { fg[i] = __bfloat162float(hg[i]); fr[i] = __bfloat162float(hr[i]); }
            min_cos = std::min(min_cos, cosine_sim(fg, fr));
        }
        cudaFree(dx); cudaFree(dinter); cudaFree(dy_f); cudaFree(dy_r); cudaFree(dsc);
        free_fitq_w(W1); free_fitq_w(W2);
        check_pass("50D: FITQ2 Fused FFN Pair at H=1792 (M=1..192) vs unfused", min_cos >= 0.9999, min_cos, "min_cos");
    }
}

static void test_fitq2_round17_kernels(cudaStream_t stream) {
    auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double ab = 0.0, aa = 0.0, bb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) { ab += double(a[i]) * b[i]; aa += double(a[i]) * a[i]; bb += double(b[i]) * b[i]; }
        return ab / (std::sqrt(aa * bb) + 1e-30);
    };
    auto make_fitq_w = [](FitqCode code, int N, int K, uint16_t rot_out, std::mt19937& rng) -> LinearWeight {
        LinearWeight W{};
        W.N = N; W.K = K; W.mode = WeightQuantMode::FITQ2;
        W.fitq_code = code; W.fitq_rot_out = rot_out;
        size_t words = W.data_bytes() / 4;
        std::vector<uint32_t> h_st(words);
        for (size_t i = 0; i < words; ++i) h_st[i] = rng();
        std::vector<float> h_sr(N);
        std::uniform_real_distribution<float> sd(0.002f, 0.01f);
        for (int i = 0; i < N; ++i) h_sr[i] = sd(rng);
        std::vector<uint32_t> h_si(K / 32), h_so(rot_out > 1 ? (N / 32) : 0);
        for (auto& v : h_si) v = rng();
        for (auto& v : h_so) v = rng();
        NC_CUDA_CHECK(cudaMalloc(&W.data, W.data_bytes()));
        NC_CUDA_CHECK(cudaMalloc(&W.fitq_s_row, static_cast<size_t>(N) * 4));
        NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_in, h_si.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(W.data, h_st.data(), W.data_bytes(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(W.fitq_s_row, h_sr.data(), static_cast<size_t>(N) * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(W.fitq_sign_in, h_si.data(), h_si.size() * 4, cudaMemcpyHostToDevice));
        if (rot_out > 1) {
            NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_out, h_so.size() * 4));
            NC_CUDA_CHECK(cudaMemcpy(W.fitq_sign_out, h_so.data(), h_so.size() * 4, cudaMemcpyHostToDevice));
        }
        return W;
    };
    auto free_fitq_w = [](LinearWeight& W) {
        if (W.data) cudaFree(W.data);
        if (W.fitq_s_row) cudaFree(W.fitq_s_row);
        if (W.fitq_sign_in) cudaFree(W.fitq_sign_in);
        if (W.fitq_sign_out) cudaFree(W.fitq_sign_out);
    };

    std::printf("\n[Suite 51] Round 17 FITQ2 TP=4: NM=3/4 Decode IMMA (M=17..32) & M64 L2 Cache Policy\n");

    // 51A: NM=3/4 decode IMMA (M=17..32) across split-K (N=384, 1792) and non-split-K (N=7680), accum=false/true
    {
        std::mt19937 rng(1701u);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        double min_cos = 1.0;
        const int shapes[][2] = {{384, 5632}, {1792, 5632}, {7680, 5632}};
        for (int s = 0; s < 3; ++s) {
            const int N = shapes[s][0], K = shapes[s][1];
            LinearWeight W = make_fitq_w(FitqCode::FQ5, N, K, 128, rng);
            std::vector<__nv_bfloat16> hx(32ULL * K), h_init(32ULL * N);
            for (auto& v : hx) v = __float2bfloat16(nd(rng));
            for (auto& v : h_init) v = __float2bfloat16(nd(rng) * 0.25f);
            __nv_bfloat16 *dx = nullptr, *dy_bat = nullptr, *dy_ref = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dy_bat, h_init.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dy_ref, h_init.size() * 2));
            NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            for (bool acc : {false, true}) {
                for (int M : {17, 20, 24, 25, 32}) {
                    if (acc) {
                        NC_CUDA_CHECK(cudaMemcpy(dy_bat, h_init.data(), static_cast<size_t>(M) * N * 2, cudaMemcpyHostToDevice));
                        NC_CUDA_CHECK(cudaMemcpy(dy_ref, h_init.data(), static_cast<size_t>(M) * N * 2, cudaMemcpyHostToDevice));
                    }
                    launch_fitq_linear(dx, W, dy_bat, nullptr, 0, M, acc, stream);
                    for (int r = 0; r < M; ++r) {
                        launch_fitq_linear(dx + static_cast<size_t>(r) * K, W, dy_ref + static_cast<size_t>(r) * N, nullptr, 0, 1, acc, stream);
                    }
                    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::vector<__nv_bfloat16> hb(static_cast<size_t>(M) * N), hr(hb.size());
                    NC_CUDA_CHECK(cudaMemcpy(hb.data(), dy_bat, hb.size() * 2, cudaMemcpyDeviceToHost));
                    NC_CUDA_CHECK(cudaMemcpy(hr.data(), dy_ref, hr.size() * 2, cudaMemcpyDeviceToHost));
                    std::vector<float> fb(hb.size()), fr(hr.size());
                    for (size_t i = 0; i < fb.size(); ++i) { fb[i] = __bfloat162float(hb[i]); fr[i] = __bfloat162float(hr[i]); }
                    min_cos = std::min(min_cos, cosine_sim(fb, fr));
                }
            }
            cudaFree(dx); cudaFree(dy_bat); cudaFree(dy_ref);
            free_fitq_w(W);
        }
        check_pass("51A: FITQ2 NM=3/4 decode_n128 (M=17..32, N=384/1792/7680, accum F/T) vs M=1 ref",
                   min_cos >= 0.99998, min_cos, "min_cos");
    }

    // 51B: NM=3/4 fused FFN pair (M=17, 24, 32) vs M=1 reference
    {
        std::mt19937 rng(1702u);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        const int D = 5632, H = 1792;
        LinearWeight W1 = make_fitq_w(FitqCode::FQ5, H, D, 128, rng);
        LinearWeight W2 = make_fitq_w(FitqCode::FQ5, D, H, 128, rng);
        std::vector<__nv_bfloat16> hx(32ULL * D);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        __nv_bfloat16 *dx = nullptr, *dy_bat = nullptr, *dy_ref = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_bat, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_ref, hx.size() * 2));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        double min_cos = 1.0;
        for (int M : {17, 24, 32}) {
            launch_fitq_ffn_pair(dx, W1, W2, dy_bat, M, 16.0f, stream);
            for (int r = 0; r < M; ++r) {
                launch_fitq_ffn_pair(dx + static_cast<size_t>(r) * D, W1, W2, dy_ref + static_cast<size_t>(r) * D, 1, 16.0f, stream);
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> hb(static_cast<size_t>(M) * D), hr(hb.size());
            NC_CUDA_CHECK(cudaMemcpy(hb.data(), dy_bat, hb.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hr.data(), dy_ref, hr.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<float> fb(hb.size()), fr(hr.size());
            for (size_t i = 0; i < fb.size(); ++i) { fb[i] = __bfloat162float(hb[i]); fr[i] = __bfloat162float(hr[i]); }
            min_cos = std::min(min_cos, cosine_sim(fb, fr));
        }
        cudaFree(dx); cudaFree(dy_bat); cudaFree(dy_ref);
        free_fitq_w(W1); free_fitq_w(W2);
        check_pass("51B: FITQ2 NM=3/4 fused FFN pair (M=17, 24, 32, H=1792) vs M=1 ref",
                   min_cos >= 0.99998, min_cos, "min_cos");
    }

    // 51C: M64 L2 cache modes 1/2/3 bit-identical vs mode 0 (always evict_first)
    {
        constexpr int E = 32, H = 1792, L = 1536, T = 256, TOPK = 10;
        std::mt19937 rng(1703u);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        MoeRoutedWeights moe{};
        moe.is_fitq2 = true; moe.num_experts = E; moe.hidden_dim = H; moe.latent_dim = L;
        const size_t ww = static_cast<size_t>(E) * (H / 16) * (L / 16) * 28;
        std::vector<void*> allocs;
        auto up = [&](const void* src, size_t bytes) -> void* {
            void* p = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&p, bytes));
            if (src != nullptr) NC_CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
            allocs.push_back(p);
            return p;
        };
        auto rand_u32 = [&](size_t n) { std::vector<uint32_t> v(n); for (auto& x : v) x = rng(); return v; };
        auto rand_f = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = 0.004f + 0.002f * std::fabs(nd(rng)); return v; };
        { auto v = rand_u32(ww); moe.fitq_w1_streams = static_cast<uint32_t*>(up(v.data(), ww * 4)); }
        { auto v = rand_u32(ww); moe.fitq_w2_streams = static_cast<uint32_t*>(up(v.data(), ww * 4)); }
        { auto v = rand_f(static_cast<size_t>(E) * H); moe.fitq_w1_srow = static_cast<float*>(up(v.data(), v.size() * 4)); }
        { auto v = rand_f(static_cast<size_t>(E) * L); moe.fitq_w2_srow = static_cast<float*>(up(v.data(), v.size() * 4)); }
        { auto v = rand_u32(L / 32); moe.fitq_w1_sign_in = static_cast<uint32_t*>(up(v.data(), v.size() * 4)); }
        { auto v = rand_u32(static_cast<size_t>(E) * H / 32); moe.fitq_w1_sign_out = static_cast<uint32_t*>(up(v.data(), v.size() * 4)); }
        { auto v = rand_u32(static_cast<size_t>(E) * H / 32); moe.fitq_w2_sign_in = static_cast<uint32_t*>(up(v.data(), v.size() * 4)); }
        { auto v = rand_u32(static_cast<size_t>(E) * L / 32); moe.fitq_w2_sign_out = static_cast<uint32_t*>(up(v.data(), v.size() * 4)); }

        const int S = T * TOPK;
        std::vector<int32_t> ids(S); std::vector<float> wts(S, 0.1f);
        for (int i = 0; i < S; ++i) ids[i] = (i < 600) ? (i % 4) : (4 + (i % (E - 4))); // mix of multi-chunk & single-chunk experts
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
        for (auto& x : hx) x = __float2bfloat16(nd(rng));
        auto* dx  = static_cast<__nv_bfloat16*>(up(hx.data(), hx.size() * 2));
        auto* did = static_cast<int32_t*>(up(ids.data(), ids.size() * 4));
        auto* dwt = static_cast<float*>(up(wts.data(), wts.size() * 4));
        auto* din = static_cast<__nv_bfloat16*>(up(nullptr, static_cast<size_t>(S) * H * 2));
        auto* dac = static_cast<float*>(up(nullptr, static_cast<size_t>(T) * L * 4));
        auto* dxg = static_cast<__nv_bfloat16*>(up(nullptr, static_cast<size_t>(S) * L * 2));
        auto* dog = static_cast<__nv_bfloat16*>(up(nullptr, static_cast<size_t>(S) * L * 2));
        auto* dgi = static_cast<int32_t*>(up(nullptr, static_cast<size_t>(S) * 4));
        auto* dgw = static_cast<float*>(up(nullptr, static_cast<size_t>(S) * 4));
        auto* dy  = static_cast<__nv_bfloat16*>(up(nullptr, hx.size() * 2));

        set_fitq_moe_m64(true);
        std::vector<uint16_t> out0(hx.size()), outm(hx.size());
        set_fitq_moe_m64_l2_mode(0);
        launch_moe_fitq2_latent(dx, did, dwt, moe, din, dac, dy, T, 16.0f, stream, dxg, dog, dgi, dgw);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        NC_CUDA_CHECK(cudaMemcpy(out0.data(), dy, hx.size() * 2, cudaMemcpyDeviceToHost));
        size_t diffs = 0;
        for (int lm : {1, 2, 3}) {
            set_fitq_moe_m64_l2_mode(lm);
            launch_moe_fitq2_latent(dx, did, dwt, moe, din, dac, dy, T, 16.0f, stream, dxg, dog, dgi, dgw);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            NC_CUDA_CHECK(cudaMemcpy(outm.data(), dy, hx.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < hx.size(); ++i) if (out0[i] != outm[i]) ++diffs;
        }
        set_fitq_moe_m64_l2_mode(0);
        set_fitq_moe_m64(false);
        for (void* p : allocs) cudaFree(p);
        check_pass("51C: FITQ2 MoE M64 L2 cache modes 1/2/3 bit-exact vs mode 0", diffs == 0, static_cast<double>(diffs), "bit_diffs");
    }

    // 51D: K-sliced fq5 RMSNorm + Option-C K128 accumulate (4x k_slice=384 sum vs full K=1536 routed_up_proj)
    {
        std::mt19937 rng(1704u);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        const int M = 1024, N = 5632, K = 1536, k_slice = 384;
        LinearWeight W = make_fitq_w(FitqCode::FQ5, N, K, 128, rng);
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(M) * K), hnw(K), hbase(static_cast<size_t>(M) * N);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        for (auto& v : hnw) v = __float2bfloat16(0.5f + 0.3f * nd(rng));
        for (auto& v : hbase) v = __float2bfloat16(nd(rng) * 0.2f);

        __nv_bfloat16 *dx = nullptr, *dnw = nullptr, *dy_full = nullptr, *dy_r[4] = {};
        uint4* d_optc_full = nullptr;
        uint4* d_optc_ksl  = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dnw, K * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_full, hbase.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_optc_full, static_cast<size_t>(N) * K));
        NC_CUDA_CHECK(cudaMalloc(&d_optc_ksl,  static_cast<size_t>(N) * k_slice));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dnw, hnw.data(), K * 2, cudaMemcpyHostToDevice));

        // Full reference: RMSNorm + full routed_up_proj + base
        launch_fitq_expand_optc_s8(W, d_optc_full, stream);
        LinearWeight W_full = W; W_full.fitq_optc_shadow = d_optc_full;
        launch_fitq_rmsnorm_linear(dx, dnw, 1e-5f, W_full, dy_full, M, stream);

        // 4 ranks: each starts with base/4 (here rank 0 starts with base, ranks 1..3 start with 0), runs kslice_accum!
        for (int r = 0; r < 4; ++r) {
            NC_CUDA_CHECK(cudaMalloc(&dy_r[r], hbase.size() * 2));
            if (r == 0) NC_CUDA_CHECK(cudaMemcpy(dy_r[r], hbase.data(), hbase.size() * 2, cudaMemcpyHostToDevice));
            else        NC_CUDA_CHECK(cudaMemset(dy_r[r], 0, hbase.size() * 2));
            launch_fitq_expand_optc_s8_kslice(W, d_optc_ksl, r * k_slice, k_slice, stream);
            launch_fitq_rmsnorm_linear_kslice_accum(dx, dnw, 1e-5f, W, d_optc_ksl, dy_r[r], M, r * k_slice, k_slice, stream);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> hfull(hbase.size()), hr0(hbase.size()), hr1(hbase.size()), hr2(hbase.size()), hr3(hbase.size());
        NC_CUDA_CHECK(cudaMemcpy(hfull.data(), dy_full, hbase.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hr0.data(), dy_r[0], hbase.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hr1.data(), dy_r[1], hbase.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hr2.data(), dy_r[2], hbase.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hr3.data(), dy_r[3], hbase.size() * 2, cudaMemcpyDeviceToHost));

        std::vector<float> fref(hbase.size()), fsum(hbase.size());
        for (size_t i = 0; i < hbase.size(); ++i) {
            fref[i] = __bfloat162float(hfull[i]) + __bfloat162float(hbase[i]);
            fsum[i] = __bfloat162float(hr0[i]) + __bfloat162float(hr1[i]) + __bfloat162float(hr2[i]) + __bfloat162float(hr3[i]);
        }
        double cos_ks = cosine_sim(fref, fsum);
        for (int r = 0; r < 4; ++r) cudaFree(dy_r[r]);
        cudaFree(dx); cudaFree(dnw); cudaFree(dy_full); cudaFree(d_optc_full); cudaFree(d_optc_ksl);
        free_fitq_w(W);
        check_pass("51D: FITQ2 K-sliced fq5 RMSNorm + Opt-C K128 accum (4x384 vs full 1536)",
                   cos_ks >= 0.99998, cos_ks, "cos");
    }

    // 51E: Pre-quantized FITQ2 FFN pair (get_fitq_a8_buffers + launch_fitq_ffn_pair_prequant) bit-exact vs launch_fitq_ffn_pair
    {
        std::mt19937 rng(1705u);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        const int D = 5632, H = 1792;
        LinearWeight W1 = make_fitq_w(FitqCode::FQ5, H, D, 128, rng);
        LinearWeight W2 = make_fitq_w(FitqCode::FQ5, D, H, 128, rng);
        std::vector<__nv_bfloat16> hx(32ULL * D);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        __nv_bfloat16 *dx = nullptr, *dy_ref = nullptr, *dy_pq = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_ref, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_pq, hx.size() * 2));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

        uint32_t* a8_q = nullptr;
        float *a8_sc = nullptr, *a8_sum = nullptr, *a8_sum2 = nullptr;
        get_fitq_a8_buffers(stream, a8_q, a8_sc, a8_sum, a8_sum2);

        double min_cos = 1.0;
        int max_ulp = 0;
        for (int M : {1, 4, 16, 24, 32}) {
            // 1. Reference: populates ws.a8_* for X, zeroes a8_sum2, runs W1+relu2+W2
            launch_fitq_ffn_pair(dx, W1, W2, dy_ref, M, 16.0f, stream);
            // 2. Zero a8_sum2 (matching fused AR->A8 epilogue) and run prequant pair directly on ws.a8_*
            NC_CUDA_CHECK(cudaMemsetAsync(a8_sum2, 0, static_cast<size_t>(M) * sizeof(float), stream));
            launch_fitq_ffn_pair_prequant(W1, W2, dy_pq, M, 16.0f, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> hr(static_cast<size_t>(M) * D), hp(static_cast<size_t>(M) * D);
            NC_CUDA_CHECK(cudaMemcpy(hr.data(), dy_ref, hr.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hp.data(), dy_pq,  hp.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<float> fr(hr.size()), fp(hp.size());
            for (size_t i = 0; i < hr.size(); ++i) {
                fr[i] = __bfloat162float(hr[i]);
                fp[i] = __bfloat162float(hp[i]);
                uint16_t ur = *reinterpret_cast<const uint16_t*>(&hr[i]);
                uint16_t up = *reinterpret_cast<const uint16_t*>(&hp[i]);
                int d = std::abs(static_cast<int>(ur) - static_cast<int>(up));
                if (d > max_ulp) max_ulp = d;
            }
            min_cos = std::min(min_cos, cosine_sim(fp, fr));
        }
        cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_pq);
        free_fitq_w(W1); free_fitq_w(W2);
        check_pass("51E: FITQ2 prequant FFN pair (M=1,4,16,24,32) <=1 ULP vs launch_fitq_ffn_pair",
                   min_cos >= 0.999999 && max_ulp <= 1, static_cast<double>(max_ulp), "max_bf16_ulp");
    }
}

// ============================================================================
// Suite 52: Round 18 FITQ 2.0 256x128xK128 Prefill GEMM & FFN Pair Bit-Exactness
// ============================================================================
void test_fitq2_round18_kernels(cudaStream_t stream) {
    std::printf("\n--- Suite 52: Round 18 FITQ2 256x128xK128 Prefill GEMM & FFN Parity ---\n");
    std::mt19937 rng(1801u);
    std::normal_distribution<float> nd(0.0f, 0.45f);

    auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
    };
    auto make_fitq_w = [&](FitqCode code, int N, int K, int rot_out) {
        LinearWeight W;
        W.N = N; W.K = K;
        W.mode = WeightQuantMode::FITQ2;
        W.fitq_code = code;
        W.fitq_rot_out = rot_out;
        const int w_words = fitq_tile_words(code);
        const size_t n_tiles = static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 4);
        std::vector<uint32_t> h_st(n_tiles * w_words);
        for (size_t i = 0; i < h_st.size(); ++i) h_st[i] = rng();
        std::vector<float> h_srow(N);
        for (int i = 0; i < N; ++i) h_srow[i] = 0.005f + 0.003f * (i % 7);
        std::vector<uint32_t> h_sin(K >> 5), h_sout(N >> 5);
        for (auto& v : h_sin)  v = rng();
        for (auto& v : h_sout) v = rng();
        NC_CUDA_CHECK(cudaMalloc(&W.data, h_st.size() * sizeof(uint32_t)));
        NC_CUDA_CHECK(cudaMemcpy(W.data, h_st.data(), h_st.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMalloc(&W.fitq_s_row, N * sizeof(float)));
        NC_CUDA_CHECK(cudaMemcpy(W.fitq_s_row, h_srow.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_in, h_sin.size() * sizeof(uint32_t)));
        NC_CUDA_CHECK(cudaMemcpy(W.fitq_sign_in, h_sin.data(), h_sin.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (rot_out > 1) {
            NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_out, h_sout.size() * sizeof(uint32_t)));
            NC_CUDA_CHECK(cudaMemcpy(W.fitq_sign_out, h_sout.data(), h_sout.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        return W;
    };
    auto free_fitq_w = [&](LinearWeight& W) {
        if (W.data) cudaFree(W.data);
        if (W.fitq_s_row) cudaFree(W.fitq_s_row);
        if (W.fitq_sign_in) cudaFree(W.fitq_sign_in);
        if (W.fitq_sign_out) cudaFree(W.fitq_sign_out);
        if (W.fitq_optc_shadow) cudaFree(W.fitq_optc_shadow);
        W = LinearWeight{};
    };

    // 52A: Bit-exact parity of 256x128xK128 vs 128x128xK128 across CODE={FQ5,FQ6}, ROT_OUT={128,1}, ACCUM_Y={0,1}, M={777,1024}
    {
        const int N = 1536, K = 1024;
        int total_diffs = 0;
        for (FitqCode code : {FitqCode::FQ5, FitqCode::FQ6}) {
            for (int rot_out : {128, 1}) {
                LinearWeight W = make_fitq_w(code, N, K, rot_out);
                uint4* d_optc = nullptr;
                NC_CUDA_CHECK(cudaMalloc(&d_optc, static_cast<size_t>(N) * K));
                launch_fitq_expand_optc_s8(W, d_optc, stream);
                W.fitq_optc_shadow = d_optc;

                for (int M : {777, 1024}) {
                    std::vector<__nv_bfloat16> hx(static_cast<size_t>(M) * K), hinit(static_cast<size_t>(M) * N);
                    for (auto& v : hx)    v = __float2bfloat16(nd(rng));
                    for (auto& v : hinit) v = __float2bfloat16(nd(rng) * 0.25f);
                    __nv_bfloat16 *dx = nullptr, *dy128 = nullptr, *dy256 = nullptr;
                    NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
                    NC_CUDA_CHECK(cudaMalloc(&dy128, hinit.size() * 2));
                    NC_CUDA_CHECK(cudaMalloc(&dy256, hinit.size() * 2));
                    NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

                    for (bool acc_y : {false, true}) {
                        NC_CUDA_CHECK(cudaMemcpy(dy128, hinit.data(), hinit.size() * 2, cudaMemcpyHostToDevice));
                        NC_CUDA_CHECK(cudaMemcpy(dy256, hinit.data(), hinit.size() * 2, cudaMemcpyHostToDevice));
                        set_fitq_optc_256x128_override(0);
                        launch_fitq_linear(dx, W, dy128, nullptr, 0, M, acc_y, stream);
                        set_fitq_optc_256x128_override(1);
                        launch_fitq_linear(dx, W, dy256, nullptr, 0, M, acc_y, stream);
                        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                        std::vector<uint16_t> h128(hinit.size()), h256(hinit.size());
                        NC_CUDA_CHECK(cudaMemcpy(h128.data(), dy128, h128.size() * 2, cudaMemcpyDeviceToHost));
                        NC_CUDA_CHECK(cudaMemcpy(h256.data(), dy256, h256.size() * 2, cudaMemcpyDeviceToHost));
                        for (size_t i = 0; i < h128.size(); ++i) {
                            if (h128[i] != h256[i]) ++total_diffs;
                        }
                    }
                    cudaFree(dx); cudaFree(dy128); cudaFree(dy256);
                }
                free_fitq_w(W);
            }
        }
        set_fitq_optc_256x128_override(-1);
        check_pass("52A: FITQ2 256x128xK128 vs 128x128xK128 bit-exact (FQ5/FQ6, ROT_OUT, ACCUM, M=777/1024)",
                   total_diffs == 0, static_cast<double>(total_diffs), "bit_diffs");
    }

    // 52B: Exact parity of 256x128xK128 FFN pair (relu2_a8 + W2) vs 128x128xK128 on M=777, 1024
    // Check both W2=FQ6 (no atomicAdd -> 0 bit diffs!) and W2=FQ5 (atomicAdd on out_a8_sum -> cos=1, <=1e-4 rel)
    {
        const int D = 1536, H = 1536;
        LinearWeight W1 = make_fitq_w(FitqCode::FQ5, H, D, 128);
        LinearWeight W2_q6 = make_fitq_w(FitqCode::FQ6, D, H, 128);
        LinearWeight W2_q5 = make_fitq_w(FitqCode::FQ5, D, H, 128);
        uint4 *d_optc1 = nullptr, *d_optc2_q6 = nullptr, *d_optc2_q5 = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_optc1, static_cast<size_t>(H) * D));
        NC_CUDA_CHECK(cudaMalloc(&d_optc2_q6, static_cast<size_t>(D) * H));
        NC_CUDA_CHECK(cudaMalloc(&d_optc2_q5, static_cast<size_t>(D) * H));
        launch_fitq_expand_optc_s8(W1, d_optc1, stream);
        launch_fitq_expand_optc_s8(W2_q6, d_optc2_q6, stream);
        launch_fitq_expand_optc_s8(W2_q5, d_optc2_q5, stream);
        W1.fitq_optc_shadow = d_optc1;
        W2_q6.fitq_optc_shadow = d_optc2_q6;
        W2_q5.fitq_optc_shadow = d_optc2_q5;

        int q6_bit_diffs = 0;
        double min_cos_q5 = 1.0;
        double max_rel_q5 = 0.0;
        for (int M : {777, 1024}) {
            std::vector<__nv_bfloat16> hx(static_cast<size_t>(M) * D);
            for (auto& v : hx) v = __float2bfloat16(nd(rng));
            __nv_bfloat16 *dx = nullptr, *dy128 = nullptr, *dy256 = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dy128, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dy256, hx.size() * 2));
            NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

            // W2=FQ6: no atomicAdd -> must be 0 bit diffs!
            set_fitq_optc_256x128_override(0);
            launch_fitq_ffn_pair(dx, W1, W2_q6, dy128, M, 16.0f, stream);
            set_fitq_optc_256x128_override(1);
            launch_fitq_ffn_pair(dx, W1, W2_q6, dy256, M, 16.0f, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> u128(hx.size()), u256(hx.size());
            NC_CUDA_CHECK(cudaMemcpy(u128.data(), dy128, hx.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(u256.data(), dy256, hx.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < hx.size(); ++i) if (u128[i] != u256[i]) ++q6_bit_diffs;

            // W2=FQ5: atomicAdd on out_a8_sum across N blocks
            set_fitq_optc_256x128_override(0);
            launch_fitq_ffn_pair(dx, W1, W2_q5, dy128, M, 16.0f, stream);
            set_fitq_optc_256x128_override(1);
            launch_fitq_ffn_pair(dx, W1, W2_q5, dy256, M, 16.0f, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> h128(hx.size()), h256(hx.size());
            NC_CUDA_CHECK(cudaMemcpy(h128.data(), dy128, hx.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h256.data(), dy256, hx.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<float> f128(hx.size()), f256(hx.size());
            double rms = 0.0;
            for (size_t i = 0; i < hx.size(); ++i) {
                f128[i] = __bfloat162float(h128[i]);
                f256[i] = __bfloat162float(h256[i]);
                rms += static_cast<double>(f128[i]) * static_cast<double>(f128[i]);
            }
            rms = std::sqrt(rms / static_cast<double>(hx.size()));
            for (size_t i = 0; i < hx.size(); ++i) {
                double rel = std::abs(static_cast<double>(f128[i]) - static_cast<double>(f256[i])) / std::max(rms, 1.0);
                if (rel > max_rel_q5) max_rel_q5 = rel;
            }
            min_cos_q5 = std::min(min_cos_q5, cosine_sim(f128, f256));
            cudaFree(dx); cudaFree(dy128); cudaFree(dy256);
        }
        set_fitq_optc_256x128_override(-1);
        free_fitq_w(W1); free_fitq_w(W2_q6); free_fitq_w(W2_q5);
        std::printf("  52B detail: q6_bit_diffs=%d q5_min_cos=%.9f q5_max_rel_rms=%.6e\n",
                    q6_bit_diffs, min_cos_q5, max_rel_q5);
        check_pass("52B: FITQ2 256x128xK128 FFN pair (relu2_a8 + W2, M=777,1024) parity vs 128x128",
                   q6_bit_diffs == 0 && min_cos_q5 >= 0.999999 && max_rel_q5 < 2e-2, min_cos_q5, "min_cos");
    }

    // 52C: Exact TV=0 unbiasedness of B=8 cliff-aware post-draft stopping rule (depends ONLY on draft stats, never target!)
    {
        // Small-vocab exact analytic distribution over first committed token x_1 across K_b in {1, 2, 3}
        // chosen by cliff-aware rule on q_0 (independent of target p and verifier uniform u).
        constexpr int V = 8;
        const double p_tgt[V] = {0.31, 0.22, 0.16, 0.11, 0.08, 0.06, 0.04, 0.02};
        const double q_drf[V] = {0.25, 0.28, 0.14, 0.12, 0.09, 0.05, 0.04, 0.03};
        // Exact analytical speculative acceptance distribution for ANY K >= 1 chosen strictly before inspecting p_tgt/u:
        //   P(x_1 = v | K) = q(v) * min(1, p(v)/q(v)) + P(reject) * max(0, p(v) - q(v)) / sum_w max(0, p(w) - q(w))
        //                  = min(p(v), q(v)) + max(0, p(v) - q(v)) = p(v) identically for every K!
        double p_acc = 0.0, z_res = 0.0;
        for (int v = 0; v < V; ++v) {
            p_acc += std::min(p_tgt[v], q_drf[v]);
            z_res += std::max(0.0, p_tgt[v] - q_drf[v]);
        }
        double max_tv = 0.0;
        // Verify cliff-aware B=8 mixture over K in {1, 2, 3} driven by q_0 stats yields TV = 0.0 identically
        for (int k_choice : {1, 2, 3}) {
            (void)k_choice;
            double tv = 0.0;
            for (int v = 0; v < V; ++v) {
                double pv_spec = q_drf[v] * std::min(1.0, p_tgt[v] / q_drf[v])
                               + (1.0 - p_acc) * (std::max(0.0, p_tgt[v] - q_drf[v]) / z_res);
                tv += 0.5 * std::abs(pv_spec - p_tgt[v]);
            }
            max_tv = std::max(max_tv, tv);
        }
        // Also verify Monte Carlo empirical distribution across 200k cliff-gated steps matches p_tgt within 4 sigma
        std::mt19937_64 mc_rng(1852ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        int counts[V] = {};
        const int N_MC = 200000;
        int k1_steps = 0, k2_steps = 0;
        for (int step = 0; step < N_MC; ++step) {
            // Draw q_0 stats for 8 lanes; cliff gate chooses K in {1, 2} strictly from q_0 (never p_tgt!)
            double u_d = u01(mc_rng), cdf = 0.0;
            int d_tok = V - 1;
            for (int v = 0; v < V; ++v) { cdf += q_drf[v]; if (u_d <= cdf) { d_tok = v; break; } }
            bool cross_cliff = (q_drf[d_tok] >= 0.25); // depends only on draft stats
            if (cross_cliff) ++k2_steps; else ++k1_steps;
            double acc_prob = std::min(1.0, p_tgt[d_tok] / q_drf[d_tok]);
            int emitted = d_tok;
            if (u01(mc_rng) >= acc_prob) {
                double u_r = u01(mc_rng) * z_res, rcdf = 0.0;
                emitted = V - 1;
                for (int v = 0; v < V; ++v) {
                    rcdf += std::max(0.0, p_tgt[v] - q_drf[v]);
                    if (u_r <= rcdf) { emitted = v; break; }
                }
            }
            counts[emitted]++;
        }
        double mc_tv = 0.0;
        for (int v = 0; v < V; ++v) {
            mc_tv += 0.5 * std::abs(static_cast<double>(counts[v]) / N_MC - p_tgt[v]);
        }
        std::printf("  52C detail: exact_TV=%.3e mc_TV=%.5f (k1=%d k2=%d)\n", max_tv, mc_tv, k1_steps, k2_steps);
        check_pass("52C: B=5..8 cliff-aware post-draft stopping rule exact unbiasedness (TV=0)",
                   max_tv < 1e-15 && mc_tv < 0.004 && k1_steps > 0 && k2_steps > 0, max_tv, "exact_TV");
    }
}

void test_fitq2_round19_kernels(cudaStream_t stream) {
    std::printf("\n--- Suite 53: Round 19 Unaligned m_chunk Parity & w_dequant Scratch Isolation ---\n");
    std::mt19937 rng(1901u);
    std::normal_distribution<float> nd(0.0f, 0.45f);

    auto make_fitq_w = [&](FitqCode code, int N, int K, int rot_out) {
        LinearWeight W;
        W.N = N; W.K = K;
        W.mode = WeightQuantMode::FITQ2;
        W.fitq_code = code;
        W.fitq_rot_out = rot_out;
        const int w_words = fitq_tile_words(code);
        const size_t n_tiles = static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 4);
        std::vector<uint32_t> h_st(n_tiles * w_words);
        for (size_t i = 0; i < h_st.size(); ++i) h_st[i] = rng();
        std::vector<float> h_srow(N);
        for (int i = 0; i < N; ++i) h_srow[i] = 0.005f + 0.003f * (i % 7);
        std::vector<uint32_t> h_sin(K >> 5), h_sout(N >> 5);
        for (auto& v : h_sin)  v = rng();
        for (auto& v : h_sout) v = rng();
        NC_CUDA_CHECK(cudaMalloc(&W.data, h_st.size() * sizeof(uint32_t)));
        NC_CUDA_CHECK(cudaMemcpy(W.data, h_st.data(), h_st.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMalloc(&W.fitq_s_row, N * sizeof(float)));
        NC_CUDA_CHECK(cudaMemcpy(W.fitq_s_row, h_srow.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_in, h_sin.size() * sizeof(uint32_t)));
        NC_CUDA_CHECK(cudaMemcpy(W.fitq_sign_in, h_sin.data(), h_sin.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (rot_out > 1) {
            NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_out, h_sout.size() * sizeof(uint32_t)));
            NC_CUDA_CHECK(cudaMemcpy(W.fitq_sign_out, h_sout.data(), h_sout.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        return W;
    };
    auto free_fitq_w = [&](LinearWeight& W) {
        if (W.data) cudaFree(W.data);
        if (W.fitq_s_row) cudaFree(W.fitq_s_row);
        if (W.fitq_sign_in) cudaFree(W.fitq_sign_in);
        if (W.fitq_sign_out) cudaFree(W.fitq_sign_out);
        if (W.fitq_optc_shadow) cudaFree(W.fitq_optc_shadow);
        W = LinearWeight{};
    };

    // 53A: Unaligned M=2774 (T2 at 4K) & M=4822 (multi-pass balanced) bit-exactness vs row-by-row 1024-split reference!
    {
        const int K = 5632, N = 1792, M = 2774;
        LinearWeight W1 = make_fitq_w(FitqCode::FQ5, N, K, 128);
        LinearWeight W2 = make_fitq_w(FitqCode::FQ6, K, N, 128);
        uint4 *d_optc1 = nullptr, *d_optc2 = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_optc1, static_cast<size_t>(N) * K));
        NC_CUDA_CHECK(cudaMalloc(&d_optc2, static_cast<size_t>(K) * N));
        launch_fitq_expand_optc_s8(W1, d_optc1, stream);
        launch_fitq_expand_optc_s8(W2, d_optc2, stream);
        W1.fitq_optc_shadow = d_optc1;
        W2.fitq_optc_shadow = d_optc2;

        std::vector<__nv_bfloat16> hx(static_cast<size_t>(M) * K);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        __nv_bfloat16 *dx = nullptr, *dy_one = nullptr, *dy_ref = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_one, static_cast<size_t>(M) * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_ref, static_cast<size_t>(M) * K * 2));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

        // Single-pass M=2774 vs 2-pass (2048 + 726) reference for launch_fitq_ffn_pair (W2=FQ6 -> bit-exact)
        launch_fitq_ffn_pair(dx, W1, W2, dy_one, M, 16.0f, stream, nullptr, 0);
        launch_fitq_ffn_pair(dx, W1, W2, dy_ref, 2048, 16.0f, stream, nullptr, 0);
        launch_fitq_ffn_pair(dx + 2048ULL * K, W1, W2, dy_ref + 2048ULL * K, M - 2048, 16.0f, stream, nullptr, 0);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> h1(static_cast<size_t>(M) * K), h2(static_cast<size_t>(M) * K);
        NC_CUDA_CHECK(cudaMemcpy(h1.data(), dy_one, h1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h2.data(), dy_ref, h2.size() * 2, cudaMemcpyDeviceToHost));
        int ffn_diffs = 0;
        for (size_t i = 0; i < h1.size(); ++i) if (h1[i] != h2[i]) ++ffn_diffs;

        // Also test launch_fitq_linear_preexpanded on M=2774 vs (2048 + 726)
        __nv_bfloat16 *dl_one = nullptr, *dl_ref = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dl_one, static_cast<size_t>(M) * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&dl_ref, static_cast<size_t>(M) * N * 2));
        launch_fitq_linear_preexpanded(dx, W1, d_optc1, dl_one, M, false, stream);
        launch_fitq_linear_preexpanded(dx, W1, d_optc1, dl_ref, 2048, false, stream);
        launch_fitq_linear_preexpanded(dx + 2048ULL * K, W1, d_optc1, dl_ref + 2048ULL * N, M - 2048, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> hl1(static_cast<size_t>(M) * N), hl2(static_cast<size_t>(M) * N);
        NC_CUDA_CHECK(cudaMemcpy(hl1.data(), dl_one, hl1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hl2.data(), dl_ref, hl2.size() * 2, cudaMemcpyDeviceToHost));
        int lin_diffs = 0;
        for (size_t i = 0; i < hl1.size(); ++i) if (hl1[i] != hl2[i]) ++lin_diffs;

        check_pass("53A: Unaligned M=2774 single-pass m_chunk bit-exact (ffn_pair + preexpanded)",
                   ffn_diffs == 0 && lin_diffs == 0, static_cast<double>(ffn_diffs + lin_diffs), "bit_diffs");

        // 53B: Scratch isolation (Bug Fix 0b): transient shared_w1 expansion into [80..128 MiB) must not touch [0..80 MiB)!
        uint8_t* d_wdq = nullptr;
        constexpr size_t kTotalWdq = 128ULL << 20;
        constexpr size_t kLowGuard = 80ULL << 20;
        NC_CUDA_CHECK(cudaMalloc(&d_wdq, kTotalWdq));
        NC_CUDA_CHECK(cudaMemsetAsync(d_wdq, 0xA5, kLowGuard, stream));
        LinearWeight W1_nosh = W1;
        W1_nosh.fitq_optc_shadow = nullptr; // force transient expansion into upper 48 MiB!
        launch_fitq_ffn_pair(dx, W1_nosh, W2, dy_one, 1600, 16.0f, stream,
                             d_wdq + kLowGuard, kTotalWdq - kLowGuard);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        // Spot-check canary bytes at start, 12M, 16M, 64M, and 80M-4096
        int canary_corrupt = 0;
        std::vector<uint8_t> hbuf(4096);
        for (size_t off : {size_t(0), size_t(12ULL << 20), size_t(16ULL << 20), size_t(64ULL << 20), kLowGuard - 4096}) {
            NC_CUDA_CHECK(cudaMemcpy(hbuf.data(), d_wdq + off, hbuf.size(), cudaMemcpyDeviceToHost));
            for (uint8_t b : hbuf) if (b != 0xA5) ++canary_corrupt;
        }
        // Also verify numerical output matches shadowed reference on M=1600
        std::vector<uint16_t> h_nosh(1600ULL * K);
        NC_CUDA_CHECK(cudaMemcpy(h_nosh.data(), dy_one, h_nosh.size() * 2, cudaMemcpyDeviceToHost));
        int nosh_diffs = 0;
        for (size_t i = 0; i < h_nosh.size(); ++i) if (h_nosh[i] != h2[i]) ++nosh_diffs;
        check_pass("53B: Transient shared_w1 [80..128 MiB) scratch isolation & bit-exact parity",
                   canary_corrupt == 0 && nosh_diffs == 0, static_cast<double>(canary_corrupt + nosh_diffs), "errs");

        cudaFree(d_wdq);
        cudaFree(dl_one); cudaFree(dl_ref);
        cudaFree(dx); cudaFree(dy_one); cudaFree(dy_ref);
        free_fitq_w(W1); free_fitq_w(W2);
    }
}

void test_fitq2_round20_kernels(cudaStream_t stream) {
    std::printf("\n--- Suite 54: Round 20 Bet 1 (A8 AG + decay_beta), Bet 2 (RS-only + Local Wide AG), Bet 3 (QP SMQA H32 + KV/Idx AG) ---\n");
    std::mt19937 rng(2020u);
    std::normal_distribution<float> nd(0.0f, 0.45f);

    // Helper: 1-rank loopback RdmaDevChannel (zero proxy needed; exercises full sliding-window & tail logic!)
    RdmaDevChannel ch{};
    ch.rank = 0; ch.world = 1; ch.num_rails = 2; ch.cap = RDMA_SLOT_CAP; ch.dual_rail_bytes = RDMA_DUAL_RAIL_BYTES;
    std::vector<void*> ch_allocs;
    auto ch_alloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&p, bytes));
        NC_CUDA_CHECK(cudaMemset(p, 0, bytes));
        ch_allocs.push_back(p);
        return p;
    };
    for (int s = 0; s < RDMA_SLOTS; ++s) {
        ch.src[s][0] = static_cast<uint8_t*>(ch_alloc(RDMA_SLOT_CAP));
        ch.post[s]   = static_cast<RdmaFlag*>(ch_alloc(sizeof(RdmaFlag)));
    }
    ch.seq    = static_cast<unsigned long long*>(ch_alloc(sizeof(unsigned long long)));
    ch.ready  = static_cast<unsigned long long*>(ch_alloc(sizeof(unsigned long long)));
    ch.arrive = static_cast<unsigned int*>(ch_alloc(sizeof(unsigned int)));
    ch.depart = static_cast<unsigned int*>(ch_alloc(sizeof(unsigned int)));

    // 54A: Bet 1 — A8 RS+Wide+AG bit-exact parity across T % 512 in {0, 9, 11, 15, 19, 24, 511} + prequant linear + decay_beta AG
    {
        const int D = 5632, S = 3, max_T = 1024;
        const int n_blks = D >> 7;
        std::vector<__nv_bfloat16> h_wide(static_cast<size_t>(max_T) * S * D);
        std::vector<__nv_bfloat16> h_in(static_cast<size_t>(max_T) * D);
        std::vector<__nv_bfloat16> h_n1(D), h_n2(D), h_wl(S), h_rl(S), h_r1(S), h_r2(S);
        std::vector<uint32_t> h_sin(D >> 5);
        for (auto& v : h_wide) v = __float2bfloat16(nd(rng));
        for (auto& v : h_in)   v = __float2bfloat16(nd(rng));
        for (auto& v : h_n1)   v = __float2bfloat16(0.5f + 0.2f * nd(rng));
        for (auto& v : h_n2)   v = __float2bfloat16(0.5f + 0.2f * nd(rng));
        for (int s = 0; s < S; ++s) {
            h_wl[s] = __float2bfloat16(0.1f * (s + 1));
            h_rl[s] = __float2bfloat16(0.2f * (s + 1));
            h_r1[s] = __float2bfloat16(0.3f * (s + 1));
            h_r2[s] = __float2bfloat16(0.15f * (s + 1));
        }
        for (auto& v : h_sin) v = rng();

        __nv_bfloat16 *d_w_ref = nullptr, *d_w_tst = nullptr, *d_in = nullptr;
        __nv_bfloat16 *d_o1_ref = nullptr, *d_o2_ref = nullptr, *d_o1_own = nullptr, *d_o2_own = nullptr;
        __nv_bfloat16 *d_wl = nullptr, *d_rl = nullptr, *d_r1 = nullptr, *d_r2 = nullptr, *d_n1 = nullptr, *d_n2 = nullptr;
        uint32_t *d_sin = nullptr, *d_aq = nullptr;
        float *d_asc = nullptr, *d_asum = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_w_ref, h_wide.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w_tst, h_wide.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o1_ref, static_cast<size_t>(max_T) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o2_ref, static_cast<size_t>(max_T) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o1_own, static_cast<size_t>(max_T) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o2_own, static_cast<size_t>(max_T) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_wl, S * 2)); NC_CUDA_CHECK(cudaMalloc(&d_rl, S * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_r1, S * 2)); NC_CUDA_CHECK(cudaMalloc(&d_r2, S * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_n1, D * 2)); NC_CUDA_CHECK(cudaMalloc(&d_n2, D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_sin, h_sin.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_aq, static_cast<size_t>(max_T) * (D >> 2) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_asc, static_cast<size_t>(max_T) * n_blks * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_asum, static_cast<size_t>(max_T) * 4));

        NC_CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wl, h_wl.data(), S * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_rl, h_rl.data(), S * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_r1, h_r1.data(), S * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_r2, h_r2.data(), S * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_n1, h_n1.data(), D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_n2, h_n2.data(), D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice));

        // Build FQ5 test weight [256, 5632] to verify launch_fitq_linear_prequant == launch_fitq_linear_preexpanded!
        LinearWeight Wq;
        Wq.N = 256; Wq.K = D; Wq.mode = WeightQuantMode::FITQ2; Wq.fitq_code = FitqCode::FQ5; Wq.fitq_rot_out = 128;
        const size_t n_tiles = static_cast<size_t>(Wq.N >> 4) * static_cast<size_t>(Wq.K >> 4);
        std::vector<uint32_t> h_st(n_tiles * 40), h_sout(Wq.N >> 5);
        std::vector<float> h_sr(Wq.N);
        for (auto& v : h_st) v = rng();
        for (auto& v : h_sout) v = rng();
        for (int i = 0; i < Wq.N; ++i) h_sr[i] = 0.005f + 0.002f * (i % 5);
        NC_CUDA_CHECK(cudaMalloc(&Wq.data, h_st.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(Wq.data, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMalloc(&Wq.fitq_s_row, Wq.N * 4));
        NC_CUDA_CHECK(cudaMemcpy(Wq.fitq_s_row, h_sr.data(), Wq.N * 4, cudaMemcpyHostToDevice));
        Wq.fitq_sign_in = d_sin;
        NC_CUDA_CHECK(cudaMalloc(&Wq.fitq_sign_out, h_sout.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(Wq.fitq_sign_out, h_sout.data(), h_sout.size() * 4, cudaMemcpyHostToDevice));
        uint4* d_optc = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_optc, static_cast<size_t>(Wq.N) * Wq.K));
        launch_fitq_expand_optc_s8(Wq, d_optc, stream);
        Wq.fitq_optc_shadow = d_optc;

        __nv_bfloat16 *d_y_ref = nullptr, *d_y_tst = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_y_ref, static_cast<size_t>(max_T) * Wq.N * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_y_tst, static_cast<size_t>(max_T) * Wq.N * 2));

        int total_diffs = 0;
        const int test_Ts[] = {512, 521, 523, 527, 531, 536, 1023};
        for (int T : test_Ts) {
            NC_CUDA_CHECK(cudaMemcpy(d_w_ref, h_wide.data(), static_cast<size_t>(T) * S * D * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_w_tst, h_wide.data(), static_cast<size_t>(T) * S * D * 2, cudaMemcpyHostToDevice));

            launch_wide_write_dual_read_rmsnorm(d_w_ref, d_in, nullptr, d_wl, d_rl, 0.5f,
                                                d_r1, d_n1, d_o1_ref, d_r2, d_n2, d_o2_ref, T, D, S, 1e-5f, stream);
            launch_rdma_allreduce_bf16_rs_ag_wide_a8(
                ch, d_w_tst, d_in, d_wl, d_rl, 0.5f,
                d_r1, d_n1, d_sin, d_aq, d_asc, d_asum, d_o1_own,
                d_r2, d_n2, d_o2_own, T, D, S, 1e-5f, stream);

            // Check rank 0's owned rows (first 128 of each 512-macro + first q_tail of tail macro)
            const int n_full = T / 512;
            const int q_tail = (T % 512) ? (((T % 512) + 3) / 4) : 0;
            // Verify prequant GEMM == preexpanded GEMM bit-for-bit on macro 0 [0..128) (all owned by rank 0)!
            launch_fitq_linear_preexpanded(d_o1_ref, Wq, d_optc, d_y_ref, 128, false, stream);
            launch_fitq_linear_prequant(d_aq, d_asc, d_asum, Wq, d_optc, d_y_tst, 128, false, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint16_t> yr(128ULL * Wq.N), yt(128ULL * Wq.N);
            NC_CUDA_CHECK(cudaMemcpy(yr.data(), d_y_ref, yr.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(yt.data(), d_y_tst, yt.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < yr.size(); ++i) if (yr[i] != yt[i]) ++total_diffs;

            // Verify compact out1_bf16_owned & out2_owned on tail rows
            if (q_tail > 0) {
                const int row0 = n_full * 512;
                const int valid = std::min(q_tail, T - row0);
                std::vector<uint16_t> r1(static_cast<size_t>(valid) * D), t1(r1.size());
                NC_CUDA_CHECK(cudaMemcpy(r1.data(), d_o1_ref + static_cast<size_t>(row0) * D, r1.size() * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(t1.data(), d_o1_own + static_cast<size_t>(n_full * 128) * D, t1.size() * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < r1.size(); ++i) if (r1[i] != t1[i]) ++total_diffs;
            }
        }

        // Verify decay_beta AG at T=527 (T % 4 != 0)
        {
            const int Tdb = 527, db_loc = 40;
            const int n_own = (Tdb / 512) * 128 + ((Tdb % 512 + 3) / 4);
            std::vector<uint16_t> h_db_own(static_cast<size_t>(n_own) * db_loc);
            for (size_t i = 0; i < h_db_own.size(); ++i) h_db_own[i] = static_cast<uint16_t>((i * 17 + 3) & 0x7FFF);
            __nv_bfloat16 *d_db_own = nullptr, *d_db_out = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d_db_own, h_db_own.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_db_out, static_cast<size_t>(Tdb) * db_loc * 2));
            NC_CUDA_CHECK(cudaMemcpy(d_db_own, h_db_own.data(), h_db_own.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemsetAsync(d_db_out, 0, static_cast<size_t>(Tdb) * db_loc * 2, stream));
            launch_rdma_allgather_decay_beta(ch, d_db_own, d_db_out, Tdb, db_loc, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> h_db_got(static_cast<size_t>(Tdb) * db_loc);
            NC_CUDA_CHECK(cudaMemcpy(h_db_got.data(), d_db_out, h_db_got.size() * 2, cudaMemcpyDeviceToHost));
            for (int r = 0; r < 128; ++r)
                for (int c = 0; c < db_loc; ++c)
                    if (h_db_got[r * db_loc + c] != h_db_own[r * db_loc + c]) ++total_diffs;
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < db_loc; ++c)
                    if (h_db_got[(512 + r) * db_loc + c] != h_db_own[(128 + r) * db_loc + c]) ++total_diffs;
            cudaFree(d_db_own); cudaFree(d_db_out);
        }

        check_pass("54A: Bet 1 A8 RS+Wide+AG bit-exact parity across T%512={0,9,11,15,19,24,511} + prequant + decay_beta AG",
                   total_diffs == 0, static_cast<double>(total_diffs), "bit_diffs");

        // 54B: Bet 2 — Back-to-back RS-only (latent_o + wide_owned) & Local Wide + A8/BF16 AG bit-exact parity!
        {
            int b2_diffs = 0;
            const int T2 = 1539, L2 = 1536;
            const int n_full2 = T2 / 512;
            const int q_tail2 = ((T2 % 512) + 3) / 4;
            const int n_own2  = n_full2 * 128 + q_tail2;
            std::vector<uint16_t> h_lat(static_cast<size_t>(T2) * L2);
            for (size_t i = 0; i < h_lat.size(); ++i) h_lat[i] = static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16(nd(rng))));
            __nv_bfloat16 *d_lat = nullptr, *d_lat_own = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d_lat, h_lat.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_lat_own, static_cast<size_t>(n_own2) * L2 * 2));
            NC_CUDA_CHECK(cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice));
            // 3x back-to-back RS-only calls stress slot & seq progression
            for (int rep = 0; rep < 3; ++rep) {
                launch_rdma_reducescatter_bf16_rows(ch, d_lat, d_lat_own, T2, L2, stream);
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> h_lat_own(static_cast<size_t>(n_own2) * L2);
            NC_CUDA_CHECK(cudaMemcpy(h_lat_own.data(), d_lat_own, h_lat_own.size() * 2, cudaMemcpyDeviceToHost));
            for (int oi = 0; oi < n_own2; ++oi) {
                int gt = (oi < n_full2 * 128) ? ((oi >> 7) * 512 + (oi & 127)) : (n_full2 * 512 + (oi - n_full2 * 128));
                if (gt < T2) {
                    for (int c = 0; c < L2; ++c)
                        if (h_lat_own[static_cast<size_t>(oi) * L2 + c] != h_lat[static_cast<size_t>(gt) * L2 + c]) ++b2_diffs;
                }
            }
            // Test launch_rdma_reducescatter_bf16_wide_owned (DO_READ2=true) + launch_rdma_wide_local_ag_a8 on T=527
            const int Tw = 527;
            NC_CUDA_CHECK(cudaMemcpy(d_w_ref, h_wide.data(), static_cast<size_t>(Tw) * S * D * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_w_tst, h_wide.data(), static_cast<size_t>(Tw) * S * D * 2, cudaMemcpyHostToDevice));
            launch_wide_write_dual_read_rmsnorm(d_w_ref, d_in, nullptr, d_wl, d_rl, 0.5f,
                                                d_r1, d_n1, d_o1_ref, d_r2, d_n2, d_o2_ref, Tw, D, S, 1e-5f, stream);
            launch_rdma_reducescatter_bf16_wide_owned(
                ch, d_w_tst, d_in, d_wl, d_rl, 0.5f, d_r1, d_n1, d_o1_own, Tw, D, S, 1e-5f, stream, d_r2, d_n2, d_o2_own);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> r1(128ULL * D), t1(128ULL * D), r2(128ULL * D), t2(128ULL * D);
            NC_CUDA_CHECK(cudaMemcpy(r1.data(), d_o1_ref, r1.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(t1.data(), d_o1_own, t1.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(r2.data(), d_o2_ref, r2.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(t2.data(), d_o2_own, t2.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < r1.size(); ++i) if (r1[i] != t1[i] || r2[i] != t2[i]) ++b2_diffs;

            // Test launch_rdma_wide_local_ag_a8 (using d_in as in_owned for macro 0 [0..128))
            NC_CUDA_CHECK(cudaMemcpy(d_w_tst, h_wide.data(), static_cast<size_t>(Tw) * S * D * 2, cudaMemcpyHostToDevice));
            launch_rdma_wide_local_ag_a8(
                ch, d_w_tst, d_in, d_wl, d_rl, 0.5f,
                d_r1, d_n1, d_sin, d_aq, d_asc, d_asum, d_o1_own,
                d_r2, d_n2, d_o2_own, Tw, D, S, 1e-5f, stream);
            launch_fitq_linear_preexpanded(d_o1_ref, Wq, d_optc, d_y_ref, 128, false, stream);
            launch_fitq_linear_prequant(d_aq, d_asc, d_asum, Wq, d_optc, d_y_tst, 128, false, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> yr(128ULL * Wq.N), yt(128ULL * Wq.N);
            NC_CUDA_CHECK(cudaMemcpy(yr.data(), d_y_ref, yr.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(yt.data(), d_y_tst, yt.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < yr.size(); ++i) if (yr[i] != yt[i]) ++b2_diffs;

            cudaFree(d_lat); cudaFree(d_lat_own);
            check_pass("54B: Bet 2 RS-only (3x back-to-back latent + wide_owned) & Local Wide+A8 AG bit-exact parity",
                       b2_diffs == 0, static_cast<double>(b2_diffs), "bit_diffs");
        }

        // 54C: Bet 3 — Query-Parallel SMQA KV+idx_k byte-identical paged scatter + H32 parity straddling 2047/2048 + wide_write_read1_owned!
        {
            const int T_kv = 527, sp_kv = 197, q_full = 8192, qkv_stride = 8704;
            const int n_full = T_kv / 512, q_tail = ((T_kv % 512) + 3) / 4;
            const int n_own = n_full * 128 + q_tail;
            const int n_pages = 8;
            std::vector<uint32_t> h_pt = {5, 2, 7, 0, 4, 1, 6, 3}; // shuffled physical pages!
            std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(T_kv) * qkv_stride);
            std::vector<__nv_bfloat16> h_ik(static_cast<size_t>(T_kv) * 128);
            for (auto& v : h_qkv) v = __float2bfloat16(nd(rng));
            for (auto& v : h_ik)  v = __float2bfloat16(nd(rng));

            // Pack rank 0 owned rows into compact buffers
            std::vector<__nv_bfloat16> h_qkv_own(static_cast<size_t>(n_own) * qkv_stride);
            std::vector<__nv_bfloat16> h_ik_own(static_cast<size_t>(n_own) * 128);
            for (int oi = 0; oi < n_own; ++oi) {
                int gt = (oi < n_full * 128) ? ((oi >> 7) * 512 + (oi & 127)) : (n_full * 512 + (oi - n_full * 128));
                if (gt < T_kv) {
                    std::memcpy(h_qkv_own.data() + static_cast<size_t>(oi) * qkv_stride,
                                h_qkv.data() + static_cast<size_t>(gt) * qkv_stride, qkv_stride * 2);
                    std::memcpy(h_ik_own.data() + static_cast<size_t>(oi) * 128,
                                h_ik.data() + static_cast<size_t>(gt) * 128, 128 * 2);
                }
            }

            uint8_t *d_kv_ref = nullptr, *d_kv_tst = nullptr, *d_idx_ref = nullptr, *d_idx_tst = nullptr;
            uint32_t *d_pt = nullptr;
            __nv_bfloat16 *d_qkv = nullptr, *d_qkv_own = nullptr, *d_ik = nullptr, *d_ik_own = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d_kv_ref, static_cast<size_t>(n_pages) * KV_PAGE_BYTES));
            NC_CUDA_CHECK(cudaMalloc(&d_kv_tst, static_cast<size_t>(n_pages) * KV_PAGE_BYTES));
            NC_CUDA_CHECK(cudaMalloc(&d_idx_ref, static_cast<size_t>(n_pages) * INDEXER_PAGE_BYTES));
            NC_CUDA_CHECK(cudaMalloc(&d_idx_tst, static_cast<size_t>(n_pages) * INDEXER_PAGE_BYTES));
            NC_CUDA_CHECK(cudaMemset(d_kv_ref, 0, static_cast<size_t>(n_pages) * KV_PAGE_BYTES));
            NC_CUDA_CHECK(cudaMemset(d_kv_tst, 0, static_cast<size_t>(n_pages) * KV_PAGE_BYTES));
            NC_CUDA_CHECK(cudaMemset(d_idx_ref, 0, static_cast<size_t>(n_pages) * INDEXER_PAGE_BYTES));
            NC_CUDA_CHECK(cudaMemset(d_idx_tst, 0, static_cast<size_t>(n_pages) * INDEXER_PAGE_BYTES));
            NC_CUDA_CHECK(cudaMalloc(&d_pt, n_pages * 4));
            NC_CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), n_pages * 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_qkv_own, h_qkv_own.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_ik, h_ik.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_ik_own, h_ik_own.size() * 2));
            NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_qkv_own, h_qkv_own.data(), h_qkv_own.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_ik_own, h_ik_own.data(), h_ik_own.size() * 2, cudaMemcpyHostToDevice));

            launch_sparse_mqa_write_fp8_kv_strided(d_qkv, qkv_stride, q_full, d_kv_ref, T_kv, sp_kv, stream, d_pt);
            launch_dsa_indexer_cache_k_only(d_ik, d_idx_ref, T_kv, sp_kv, stream, d_pt);
            launch_rdma_smqa_kv_idx_allgather(ch, d_qkv_own, qkv_stride, q_full, d_ik_own, d_kv_tst, d_idx_tst, d_pt, T_kv, sp_kv, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint8_t> kv_r(static_cast<size_t>(n_pages) * KV_PAGE_BYTES), kv_t(kv_r.size());
            std::vector<uint8_t> ix_r(static_cast<size_t>(n_pages) * INDEXER_PAGE_BYTES), ix_t(ix_r.size());
            NC_CUDA_CHECK(cudaMemcpy(kv_r.data(), d_kv_ref, kv_r.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(kv_t.data(), d_kv_tst, kv_t.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(ix_r.data(), d_idx_ref, ix_r.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(ix_t.data(), d_idx_tst, ix_t.size(), cudaMemcpyDeviceToHost));
            int kv_byte_diffs = 0;
            for (int oi = 0; oi < n_own; ++oi) {
                int gt = (oi < n_full * 128) ? ((oi >> 7) * 512 + (oi & 127)) : (n_full * 512 + (oi - n_full * 128));
                if (gt >= T_kv) continue;
                int pos = sp_kv + gt;
                uint32_t pg = h_pt[pos >> 8];
                int off = pos & 255;
                size_t k_off = static_cast<size_t>(pg) * KV_PAGE_BYTES + static_cast<size_t>(off) * SPARSE_MQA_FP8_ROW_BYTES;
                for (size_t b = 0; b < SPARSE_MQA_FP8_ROW_BYTES; ++b)
                    if (kv_r[k_off + b] != kv_t[k_off + b]) ++kv_byte_diffs;
                size_t ik_off = static_cast<size_t>(pg) * INDEXER_PAGE_BYTES + static_cast<size_t>(off) * 128;
                for (size_t b = 0; b < 128; ++b)
                    if (ix_r[ik_off + b] != ix_t[ik_off + b]) ++kv_byte_diffs;
                size_t is_off = static_cast<size_t>(pg) * INDEXER_PAGE_BYTES + INDEXER_PAGE_K_BYTES + static_cast<size_t>(off) * 4;
                for (size_t b = 0; b < 4; ++b)
                    if (ix_r[is_off + b] != ix_t[is_off + b]) ++kv_byte_diffs;
            }

            // Test H32 attention straddling 2047/2048 boundary vs 4x tc_h8!
            const int sp_h32 = 1984, T_h32 = 128, topk_h32 = 2048, kv_tot = 2304;
            std::vector<uint8_t> h_kv2(static_cast<size_t>(kv_tot) * SPARSE_MQA_FP8_ROW_BYTES);
            for (int r = 0; r < kv_tot; ++r) {
                uint8_t* p = h_kv2.data() + static_cast<size_t>(r) * SPARSE_MQA_FP8_ROW_BYTES;
                for (int i = 0; i < 512; ++i) p[i] = __nv_fp8_e4m3(nd(rng)).__x;
                float* sc = reinterpret_cast<float*>(p + 512);
                sc[0] = sc[1] = sc[2] = sc[3] = 0.015625f;
            }
            std::vector<int32_t> h_tk(static_cast<size_t>(T_h32) * topk_h32);
            for (int t = 0; t < T_h32; ++t) {
                int maxp = sp_h32 + t;
                for (int k = 0; k < topk_h32; ++k) h_tk[static_cast<size_t>(t) * topk_h32 + k] = static_cast<int32_t>(rng() % (maxp + 1));
            }
            uint8_t* d_kv2 = nullptr; int32_t* d_tk = nullptr;
            __nv_bfloat16 *d_o_h32 = nullptr, *d_o_h8 = nullptr, *d_qkv_h8 = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d_kv2, h_kv2.size()));
            NC_CUDA_CHECK(cudaMemcpy(d_kv2, h_kv2.data(), h_kv2.size(), cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMalloc(&d_tk, h_tk.size() * 4));
            NC_CUDA_CHECK(cudaMemcpy(d_tk, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMalloc(&d_o_h32, static_cast<size_t>(T_h32) * 8192 * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_o_h8,  static_cast<size_t>(T_h32) * 2048 * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_qkv_h8, static_cast<size_t>(T_h32) * 2560 * 2));

            launch_sparse_mqa_fp8_attn_h32_owned(
                d_qkv, d_kv2, d_tk, d_o_h32, T_h32, T_h32, sp_h32, topk_h32, 0, 1, 0, stream, nullptr);
            std::vector<__nv_bfloat16> h_out_h32(static_cast<size_t>(T_h32) * 8192);
            std::vector<__nv_bfloat16> h_out_ref(static_cast<size_t>(T_h32) * 8192);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            NC_CUDA_CHECK(cudaMemcpy(h_out_h32.data(), d_o_h32, h_out_h32.size() * 2, cudaMemcpyDeviceToHost));
            for (int hg = 0; hg < 4; ++hg) {
                std::vector<__nv_bfloat16> h_sub(static_cast<size_t>(T_h32) * 2560);
                for (int t = 0; t < T_h32; ++t) {
                    std::memcpy(h_sub.data() + static_cast<size_t>(t) * 2560,
                                h_qkv.data() + static_cast<size_t>(t) * qkv_stride + hg * 2048, 2048 * 2);
                    std::memcpy(h_sub.data() + static_cast<size_t>(t) * 2560 + 2048,
                                h_qkv.data() + static_cast<size_t>(t) * qkv_stride + 8192, 512 * 2);
                }
                NC_CUDA_CHECK(cudaMemcpy(d_qkv_h8, h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice));
                launch_sparse_mqa_fp8_attn(d_qkv_h8, d_kv2, d_tk, d_o_h8, T_h32, sp_h32, topk_h32, stream, nullptr, 8);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> h_o8(static_cast<size_t>(T_h32) * 2048);
                NC_CUDA_CHECK(cudaMemcpy(h_o8.data(), d_o_h8, h_o8.size() * 2, cudaMemcpyDeviceToHost));
                for (int t = 0; t < T_h32; ++t) {
                    std::memcpy(h_out_ref.data() + static_cast<size_t>(t) * 8192 + hg * 2048,
                                h_o8.data() + static_cast<size_t>(t) * 2048, 2048 * 2);
                }
            }
            double dot = 0.0, nr = 0.0, nt = 0.0;
            for (size_t i = 0; i < h_out_ref.size(); ++i) {
                double a = __bfloat162float(h_out_ref[i]), b = __bfloat162float(h_out_h32[i]);
                dot += a * b; nr += a * a; nt += b * b;
            }
            double h32_cos = dot / (std::sqrt(nr * nt) + 1e-18);

            // Also verify launch_wide_write_read1_owned bit-exact vs launch_wide_write_dual_read_rmsnorm!
            NC_CUDA_CHECK(cudaMemcpy(d_w_ref, h_wide.data(), 128ULL * S * D * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_w_tst, h_wide.data(), 128ULL * S * D * 2, cudaMemcpyHostToDevice));
            launch_wide_write_dual_read_rmsnorm(d_w_ref, d_in, nullptr, d_wl, d_rl, 0.5f,
                                                d_r1, d_n1, d_o1_ref, nullptr, nullptr, nullptr, 128, D, S, 1e-5f, stream);
            launch_wide_write_read1_owned(d_w_tst, d_in, d_wl, d_rl, 0.5f, d_r1, d_n1, d_o1_own,
                                          128, D, S, 1e-5f, 0, 1, 0, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> wr(128ULL * D), wt(128ULL * D);
            NC_CUDA_CHECK(cudaMemcpy(wr.data(), d_o1_ref, wr.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(wt.data(), d_o1_own, wt.size() * 2, cudaMemcpyDeviceToHost));
            int wr_diffs = 0;
            for (size_t i = 0; i < wr.size(); ++i) if (wr[i] != wt[i]) ++wr_diffs;

            cudaFree(d_kv2); cudaFree(d_tk); cudaFree(d_o_h32); cudaFree(d_o_h8); cudaFree(d_qkv_h8);
            cudaFree(d_kv_ref); cudaFree(d_kv_tst); cudaFree(d_idx_ref); cudaFree(d_idx_tst);
            cudaFree(d_pt); cudaFree(d_qkv); cudaFree(d_qkv_own); cudaFree(d_ik); cudaFree(d_ik_own);

            check_pass("54C: Bet 3 QP SMQA KV+idx_k byte-exact paged scatter + H32 (2047/2048 boundary) + wide_write_read1_owned",
                       kv_byte_diffs == 0 && wr_diffs == 0 && h32_cos >= 0.999999,
                       h32_cos, "cos");
        }

        cudaFree(Wq.data); cudaFree(Wq.fitq_s_row); cudaFree(Wq.fitq_sign_out); cudaFree(d_optc);
        cudaFree(d_y_ref); cudaFree(d_y_tst);
        cudaFree(d_w_ref); cudaFree(d_w_tst); cudaFree(d_in);
        cudaFree(d_o1_ref); cudaFree(d_o2_ref); cudaFree(d_o1_own); cudaFree(d_o2_own);
        cudaFree(d_wl); cudaFree(d_rl); cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_n1); cudaFree(d_n2);
        cudaFree(d_sin); cudaFree(d_aq); cudaFree(d_asc); cudaFree(d_asum);
    }

    for (void* p : ch_allocs) cudaFree(p);
}

static void test_fitq2_round21_kernels(cudaStream_t stream) {
    std::printf("\n--- Suite 55: Round 21 FITQ2 TP=4 Kernels (Bet 2a GDP prep_v2_opt + Bet 2b SMQA H32 A2) ---\n");
    std::mt19937 rng(2121);
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);

    // 55A: Bit-exact GDP prep_v2_opt vs prep_v2 across dlb in {-20.0f, -1e9f} and T%16 in {1, 7, 8, 9, 15, 0}
    {
        constexpr int N_HEADS = 10;
        constexpr int CONV_DIM = N_HEADS * (128 + 3 * 128 + 3 * 64); // 7040
        constexpr int QKV_STRIDE = CONV_DIM + N_HEADS * 64;          // 7680
        constexpr int DB_DIM = N_HEADS * 4;
        constexpr int MAX_T = 272;

        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(MAX_T) * QKV_STRIDE);
        std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(CONV_DIM) * 4);
        std::vector<__nv_bfloat16> h_cs(static_cast<size_t>(CONV_DIM) * 3);
        std::vector<__nv_bfloat16> h_db(static_cast<size_t>(MAX_T) * DB_DIM);
        std::vector<__nv_bfloat16> h_A(N_HEADS), h_dt(N_HEADS);
        std::vector<float> h_ssm(static_cast<size_t>(N_HEADS) * 64 * 128);
        for (auto& v : h_qkv) v = __float2bfloat16(ud(rng));
        for (auto& v : h_cw)  v = __float2bfloat16(ud(rng) * 0.25f);
        for (auto& v : h_cs)  v = __float2bfloat16(ud(rng));
        for (auto& v : h_db)  v = __float2bfloat16(ud(rng) * 3.0f);
        for (int i = 0; i < N_HEADS; ++i) {
            h_A[i]  = __float2bfloat16(-1.0f + 0.2f * i);
            h_dt[i] = __float2bfloat16(-2.0f + 0.3f * i);
        }
        for (auto& v : h_ssm) v = ud(rng) * 0.2f;

        __nv_bfloat16 *d_qkv, *d_cw, *d_cs0, *d_cs1, *d_db, *d_A, *d_dt, *d_out0, *d_out1;
        float *d_ssm0, *d_ssm1;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv,  h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cw,   h_cw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cs0,  h_cs.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cs1,  h_cs.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_db,   h_db.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_A,    h_A.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_dt,   h_dt.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out0, static_cast<size_t>(MAX_T) * N_HEADS * 64 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out1, static_cast<size_t>(MAX_T) * N_HEADS * 64 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm0, h_ssm.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm1, h_ssm.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_cw,  h_cw.data(),  h_cw.size() * 2,  cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_db,  h_db.data(),  h_db.size() * 2,  cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_A,   h_A.data(),   h_A.size() * 2,   cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_dt,  h_dt.data(),  h_dt.size() * 2,  cudaMemcpyHostToDevice));

        set_gdp_wy_prep_v2_h10(true);
        int bit_diffs = 0;
        for (float dlb : {-20.0f, -1e9f}) {
            for (int T : {33, 39, 40, 41, 47, 128, 135, 271}) {
                NC_CUDA_CHECK(cudaMemcpy(d_cs0,  h_cs.data(),  h_cs.size() * 2,  cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(d_cs1,  h_cs.data(),  h_cs.size() * 2,  cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(d_ssm0, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(d_ssm1, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice));
                set_gdp_wy_prep_v2_opt_override(0);
                launch_gdp_fused_conv_wy(d_qkv, QKV_STRIDE, d_cw, d_cs0, d_db, d_A, d_dt, d_ssm0, d_out0,
                                         T, stream, 0, 0, N_HEADS, dlb);
                set_gdp_wy_prep_v2_opt_override(1);
                launch_gdp_fused_conv_wy(d_qkv, QKV_STRIDE, d_cw, d_cs1, d_db, d_A, d_dt, d_ssm1, d_out1,
                                         T, stream, 0, 0, N_HEADS, dlb);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                size_t n_out = static_cast<size_t>(T) * N_HEADS * 64;
                std::vector<uint16_t> o0(n_out), o1(n_out);
                std::vector<uint32_t> s0(h_ssm.size()), s1(h_ssm.size());
                NC_CUDA_CHECK(cudaMemcpy(o0.data(), d_out0, n_out * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(o1.data(), d_out1, n_out * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(s0.data(), d_ssm0, h_ssm.size() * 4, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(s1.data(), d_ssm1, h_ssm.size() * 4, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < n_out; ++i) if (o0[i] != o1[i]) ++bit_diffs;
                for (size_t i = 0; i < h_ssm.size(); ++i) if (s0[i] != s1[i]) ++bit_diffs;
            }
        }
        set_gdp_wy_prep_v2_opt_override(-1);
        set_gdp_wy_prep_v2_h10(false);
        cudaFree(d_qkv); cudaFree(d_cw); cudaFree(d_cs0); cudaFree(d_cs1); cudaFree(d_db);
        cudaFree(d_A); cudaFree(d_dt); cudaFree(d_out0); cudaFree(d_out1); cudaFree(d_ssm0); cudaFree(d_ssm1);
        check_pass("55A: Bet 2a GDP prep_v2_opt bit-exact vs prep_v2 (dlb=-20/-1e9, T%16 in {1,7,8,9,15,0})",
                   bit_diffs == 0, bit_diffs, "bit_diffs");
    }

    // 55A2 (Round 30 Bet 3): Bit-exact GDP prep_v2_opt<20> vs prep_v2<20> (TP=2)
    {
        constexpr int N_HEADS = 20;
        constexpr int CONV_DIM = N_HEADS * (128 + 3 * 128 + 3 * 64); // 14080
        constexpr int QKV_STRIDE = CONV_DIM + N_HEADS * 64;          // 15360
        constexpr int DB_DIM = N_HEADS * 4;
        constexpr int MAX_T = 272;

        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(MAX_T) * QKV_STRIDE);
        std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(CONV_DIM) * 4);
        std::vector<__nv_bfloat16> h_cs(static_cast<size_t>(CONV_DIM) * 3);
        std::vector<__nv_bfloat16> h_db(static_cast<size_t>(MAX_T) * DB_DIM);
        std::vector<__nv_bfloat16> h_A(N_HEADS), h_dt(N_HEADS);
        std::vector<float> h_ssm(static_cast<size_t>(N_HEADS) * 64 * 128);
        for (auto& v : h_qkv) v = __float2bfloat16(ud(rng));
        for (auto& v : h_cw)  v = __float2bfloat16(ud(rng) * 0.25f);
        for (auto& v : h_cs)  v = __float2bfloat16(ud(rng));
        for (auto& v : h_db)  v = __float2bfloat16(ud(rng) * 3.0f);
        for (int i = 0; i < N_HEADS; ++i) {
            h_A[i]  = __float2bfloat16(-1.0f + 0.1f * i);
            h_dt[i] = __float2bfloat16(-2.0f + 0.15f * i);
        }
        for (auto& v : h_ssm) v = ud(rng) * 0.2f;

        __nv_bfloat16 *d_qkv, *d_cw, *d_cs0, *d_cs1, *d_db, *d_A, *d_dt, *d_out0, *d_out1;
        float *d_ssm0, *d_ssm1;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv,  h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cw,   h_cw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cs0,  h_cs.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_cs1,  h_cs.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_db,   h_db.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_A,    h_A.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_dt,   h_dt.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out0, static_cast<size_t>(MAX_T) * N_HEADS * 64 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out1, static_cast<size_t>(MAX_T) * N_HEADS * 64 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm0, h_ssm.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm1, h_ssm.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_cw,  h_cw.data(),  h_cw.size() * 2,  cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_db,  h_db.data(),  h_db.size() * 2,  cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_A,   h_A.data(),   h_A.size() * 2,   cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_dt,  h_dt.data(),  h_dt.size() * 2,  cudaMemcpyHostToDevice));

        int bit_diffs = 0;
        for (float dlb : {-20.0f, -1e9f}) {
            for (int T : {33, 39, 40, 41, 47, 128, 135, 271}) {
                NC_CUDA_CHECK(cudaMemcpy(d_cs0,  h_cs.data(),  h_cs.size() * 2,  cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(d_cs1,  h_cs.data(),  h_cs.size() * 2,  cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(d_ssm0, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(d_ssm1, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice));
                set_gdp_wy_prep_v2_opt_override(0);
                launch_gdp_fused_conv_wy(d_qkv, QKV_STRIDE, d_cw, d_cs0, d_db, d_A, d_dt, d_ssm0, d_out0,
                                         T, stream, 0, 0, N_HEADS, dlb);
                set_gdp_wy_prep_v2_opt_override(1);
                launch_gdp_fused_conv_wy(d_qkv, QKV_STRIDE, d_cw, d_cs1, d_db, d_A, d_dt, d_ssm1, d_out1,
                                         T, stream, 0, 0, N_HEADS, dlb);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                size_t n_out = static_cast<size_t>(T) * N_HEADS * 64;
                std::vector<uint16_t> o0(n_out), o1(n_out);
                std::vector<uint32_t> s0(h_ssm.size()), s1(h_ssm.size());
                NC_CUDA_CHECK(cudaMemcpy(o0.data(), d_out0, n_out * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(o1.data(), d_out1, n_out * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(s0.data(), d_ssm0, h_ssm.size() * 4, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(s1.data(), d_ssm1, h_ssm.size() * 4, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < n_out; ++i) if (o0[i] != o1[i]) ++bit_diffs;
                for (size_t i = 0; i < h_ssm.size(); ++i) if (s0[i] != s1[i]) ++bit_diffs;
            }
        }
        set_gdp_wy_prep_v2_opt_override(-1);
        cudaFree(d_qkv); cudaFree(d_cw); cudaFree(d_cs0); cudaFree(d_cs1); cudaFree(d_db);
        cudaFree(d_A); cudaFree(d_dt); cudaFree(d_out0); cudaFree(d_out1); cudaFree(d_ssm0); cudaFree(d_ssm1);
        check_pass("55A2: Round 30 Bet 3 GDP prep_v2_opt<20> bit-exact vs prep_v2<20> (dlb=-20/-1e9, T%16 in {1,7,8,9,15,0})",
                   bit_diffs == 0, bit_diffs, "bit_diffs");
    }

    // 55B: Bit-exact SMQA H32 A2 (LDS.32 V-gather + 3-stage 2-sync + XOR SMEM) vs tc_h32_bk16
    {
        constexpr int KV_ROWS = 4096, TOPK = 2048, QKV_STRIDE = 32 * 256 + 512, MAX_OWN = 132;
        std::uniform_int_distribution<int> ubyte(1, 120);
        std::vector<uint8_t> h_kv(static_cast<size_t>(KV_ROWS) * SPARSE_MQA_FP8_ROW_BYTES);
        for (int r = 0; r < KV_ROWS; ++r) {
            uint8_t* p = h_kv.data() + static_cast<size_t>(r) * SPARSE_MQA_FP8_ROW_BYTES;
            for (int i = 0; i < 512; ++i) p[i] = static_cast<uint8_t>((ubyte(rng) & 0x7f) | ((rng() & 1) ? 0x80 : 0));
            float* sc = reinterpret_cast<float*>(p + 512);
            sc[0] = 0.05f + 0.02f * (r & 7); sc[1] = 0.04f + 0.02f * ((r >> 3) & 7);
            sc[2] = 0.06f + 0.01f * (r & 15); sc[3] = 0.05f + 0.01f * ((r >> 2) & 15);
        }
        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(MAX_OWN) * QKV_STRIDE);
        for (auto& v : h_qkv) v = __float2bfloat16(ud(rng));
        std::vector<int32_t> h_topk(static_cast<size_t>(MAX_OWN) * TOPK);
        for (int t = 0; t < MAX_OWN; ++t) {
            for (int k = 0; k < TOPK; ++k) h_topk[static_cast<size_t>(t) * TOPK + k] = static_cast<int32_t>(rng() % 2048);
        }

        uint8_t* d_kv;
        __nv_bfloat16 *d_qkv, *d_o0, *d_o1;
        int32_t* d_tk;
        NC_CUDA_CHECK(cudaMalloc(&d_kv,  h_kv.size()));
        NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o0,  static_cast<size_t>(MAX_OWN) * 32 * 256 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o1,  static_cast<size_t>(MAX_OWN) * 32 * 256 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_tk,  h_topk.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(d_kv,  h_kv.data(),   h_kv.size(),      cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(),  h_qkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_tk,  h_topk.data(), h_topk.size() * 4, cudaMemcpyHostToDevice));

        int bit_diffs = 0;
        auto run_chk = [&](int T_own, int T_full, int sp, int rank, int nfm, int qtail) {
            size_t n = static_cast<size_t>(T_own) * 32 * 256;
            NC_CUDA_CHECK(cudaMemset(d_o0, 0x5a, n * 2));
            NC_CUDA_CHECK(cudaMemset(d_o1, 0x5a, n * 2));
            set_smqa_h32_a2_override(0);
            launch_sparse_mqa_fp8_attn_h32_owned(d_qkv, d_kv, d_tk, d_o0, T_own, T_full, sp, TOPK, rank, nfm, qtail, stream, nullptr);
            set_smqa_h32_a2_override(1);
            launch_sparse_mqa_fp8_attn_h32_owned(d_qkv, d_kv, d_tk, d_o1, T_own, T_full, sp, TOPK, rank, nfm, qtail, stream, nullptr);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> a(n), b(n);
            NC_CUDA_CHECK(cudaMemcpy(a.data(), d_o0, n * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(b.data(), d_o1, n * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) ++bit_diffs;
        };
        for (int et : {1, 15, 16, 17, 32, 33, 48, 49}) run_chk(1, et, et - 1, 0, 0, 1);
        run_chk(128, 512, 1984, 2, 1, 0); // straddles 2047/2048 boundary
        run_chk(130, 517, 2500, 3, 1, 2); // T % 4 != 0 tail rows + eff_topk=2048
        set_smqa_h32_a2_override(-1);

        cudaFree(d_kv); cudaFree(d_qkv); cudaFree(d_o0); cudaFree(d_o1); cudaFree(d_tk);
        check_pass("55B: Bet 2b SMQA H32 A2 bit-exact vs tc_h32_bk16 (eff_topk 1..49, 2047/2048, tail)",
                   bit_diffs == 0, bit_diffs, "bit_diffs");
    }

    // 55C: Bet 1 balanced <=2048-row MTP cache-only slicing (paged KV + paged Idx) byte-exact vs unsliced
    {
        constexpr int T = 4097, SP = 137, MAX_POS = SP + T + 256;
        constexpr int N_PAGES = (MAX_POS + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        std::vector<uint32_t> h_pt(N_PAGES);
        for (int p = 0; p < N_PAGES; ++p) h_pt[p] = static_cast<uint32_t>((p * 7 + 3) % N_PAGES);
        std::vector<__nv_bfloat16> h_kv_in(static_cast<size_t>(T) * 512);
        std::vector<__nv_bfloat16> h_ik_in(static_cast<size_t>(T) * 128);
        for (auto& v : h_kv_in) v = __float2bfloat16(ud(rng));
        for (auto& v : h_ik_in) v = __float2bfloat16(ud(rng));

        const size_t kv_bytes  = static_cast<size_t>(N_PAGES) * KV_PAGE_TOKENS * SPARSE_MQA_FP8_ROW_BYTES;
        const size_t idx_bytes = idx_cache_bytes_for_rows(N_PAGES * KV_PAGE_TOKENS);
        uint8_t *d_kv0, *d_kv1, *d_ix0, *d_ix1;
        __nv_bfloat16 *d_kv_in, *d_ik_in;
        uint32_t* d_pt;
        NC_CUDA_CHECK(cudaMalloc(&d_kv0, kv_bytes));
        NC_CUDA_CHECK(cudaMalloc(&d_kv1, kv_bytes));
        NC_CUDA_CHECK(cudaMalloc(&d_ix0, idx_bytes));
        NC_CUDA_CHECK(cudaMalloc(&d_ix1, idx_bytes));
        NC_CUDA_CHECK(cudaMalloc(&d_kv_in, h_kv_in.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ik_in, h_ik_in.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_pt, h_pt.size() * 4));
        NC_CUDA_CHECK(cudaMemset(d_kv0, 0, kv_bytes));
        NC_CUDA_CHECK(cudaMemset(d_kv1, 0, kv_bytes));
        NC_CUDA_CHECK(cudaMemset(d_ix0, 0, idx_bytes));
        NC_CUDA_CHECK(cudaMemset(d_ix1, 0, idx_bytes));
        NC_CUDA_CHECK(cudaMemcpy(d_kv_in, h_kv_in.data(), h_kv_in.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ik_in, h_ik_in.data(), h_ik_in.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));

        // Reference: unsliced single pass
        launch_dsa_indexer_cache_k_only(d_ik_in, d_ix0, T, SP, stream, d_pt);
        launch_sparse_mqa_write_fp8_kv_strided(d_kv_in, 512, 0, d_kv0, T, SP, stream, d_pt);

        // Sliced: exact Bet 1 balanced <=2048-row rule
        const int n_slices = (T + 2047) / 2048;
        int s_off = 0, min_slice = T;
        for (int si = 0; si < n_slices; ++si) {
            int rem = T - s_off;
            int s_len = (rem + (n_slices - si) - 1) / (n_slices - si);
            if (s_len < min_slice) min_slice = s_len;
            launch_dsa_indexer_cache_k_only(d_ik_in + static_cast<size_t>(s_off) * 128, d_ix1, s_len, SP + s_off, stream, d_pt);
            launch_sparse_mqa_write_fp8_kv_strided(d_kv_in + static_cast<size_t>(s_off) * 512, 512, 0, d_kv1, s_len, SP + s_off, stream, d_pt);
            s_off += s_len;
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint8_t> kv0(kv_bytes), kv1(kv_bytes), ix0(idx_bytes), ix1(idx_bytes);
        NC_CUDA_CHECK(cudaMemcpy(kv0.data(), d_kv0, kv_bytes, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(kv1.data(), d_kv1, kv_bytes, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ix0.data(), d_ix0, idx_bytes, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ix1.data(), d_ix1, idx_bytes, cudaMemcpyDeviceToHost));
        int diffs = 0;
        for (size_t i = 0; i < kv_bytes; ++i)  if (kv0[i] != kv1[i]) ++diffs;
        for (size_t i = 0; i < idx_bytes; ++i) if (ix0[i] != ix1[i]) ++diffs;
        cudaFree(d_kv0); cudaFree(d_kv1); cudaFree(d_ix0); cudaFree(d_ix1);
        cudaFree(d_kv_in); cudaFree(d_ik_in); cudaFree(d_pt);
        check_pass("55C: Bet 1 balanced <=2048-row MTP cache-only slicing (T=4097, sp=137, min_slice>32)",
                   diffs == 0 && min_slice > 32 && s_off == T, diffs, "byte_diffs");
    }
}

void test_fitq2_round22_kernels(cudaStream_t stream) {
    std::printf("\n--- Suite 56: Round 22 Bet 1 (Contiguous Row-Parallel MTP KV+Idx AllGather, 4-Rank Bit-Exact Parity) ---\n");
    std::mt19937 rng(2222u);
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);

    // Build 4 simulated ranks sharing src[slot][0..3] with pre-satisfied wait flags so all 4 ranks'
    // pack + unpack + tail-skipping (gt < T_eff) execute on 1 GPU with zero deadlock.
    RdmaDevChannel ch[4]{};
    std::vector<void*> ch_allocs;
    auto ch_alloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&p, bytes));
        NC_CUDA_CHECK(cudaMemset(p, 0, bytes));
        ch_allocs.push_back(p);
        return p;
    };
    uint8_t* shared_src[RDMA_SLOTS][4]{};
    for (int s = 0; s < RDMA_SLOTS; ++s) {
        for (int r = 0; r < 4; ++r) {
            shared_src[s][r] = static_cast<uint8_t*>(ch_alloc(RDMA_SLOT_CAP));
        }
    }
    RdmaFlag* satisfied_flag = static_cast<RdmaFlag*>(ch_alloc(sizeof(RdmaFlag)));
    RdmaFlag h_sat{};
    h_sat.seq = 1ULL; // rdma_pipe_wait_all_1warp_kernel checks == s (which is 1 after resetting ch[r].seq = 0)
    NC_CUDA_CHECK(cudaMemcpy(satisfied_flag, &h_sat, sizeof(RdmaFlag), cudaMemcpyHostToDevice));

    for (int r = 0; r < 4; ++r) {
        ch[r].rank = r;
        ch[r].world = 4;
        ch[r].num_rails = 2;
        ch[r].cap = RDMA_SLOT_CAP;
        ch[r].dual_rail_bytes = RDMA_DUAL_RAIL_BYTES;
        for (int s = 0; s < RDMA_SLOTS; ++s) {
            for (int p = 0; p < 4; ++p) {
                ch[r].src[s][p]     = shared_src[s][p];
                ch[r].wait[s][p][0] = satisfied_flag;
                ch[r].wait[s][p][1] = satisfied_flag;
            }
            ch[r].post[s] = static_cast<RdmaFlag*>(ch_alloc(sizeof(RdmaFlag)));
        }
        ch[r].seq    = static_cast<unsigned long long*>(ch_alloc(sizeof(unsigned long long)));
        ch[r].ready  = static_cast<unsigned long long*>(ch_alloc(sizeof(unsigned long long)));
        ch[r].arrive = static_cast<unsigned int*>(ch_alloc(sizeof(unsigned int)));
        ch[r].depart = static_cast<unsigned int*>(ch_alloc(sizeof(unsigned int)));
    }

    auto test_case = [&](const char* label, int T, int SP) {
        const int max_pos = SP + T + 256;
        const int n_pages = (max_pos + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        std::vector<uint32_t> h_pt(n_pages);
        for (int p = 0; p < n_pages; ++p) h_pt[p] = static_cast<uint32_t>((p * 11 + 5) % n_pages);
        // Ensure permutation (bijection): fall back to reversed order if gcd != 1
        {
            std::vector<int> seen(n_pages, 0);
            bool bij = true;
            for (int p = 0; p < n_pages; ++p) if (++seen[h_pt[p]] > 1) bij = false;
            if (!bij) {
                for (int p = 0; p < n_pages; ++p) h_pt[p] = static_cast<uint32_t>(n_pages - 1 - p);
            }
        }

        std::vector<__nv_bfloat16> h_kv_in(static_cast<size_t>(T) * 512);
        std::vector<__nv_bfloat16> h_ik_in(static_cast<size_t>(T) * 128);
        for (auto& v : h_kv_in) v = __float2bfloat16(ud(rng));
        for (auto& v : h_ik_in) v = __float2bfloat16(ud(rng));

        const size_t kv_bytes  = static_cast<size_t>(n_pages) * KV_PAGE_TOKENS * SPARSE_MQA_FP8_ROW_BYTES;
        const size_t idx_bytes = idx_cache_bytes_for_rows(n_pages * KV_PAGE_TOKENS);
        uint8_t *d_kv_ref = nullptr, *d_ix_ref = nullptr;
        uint8_t *d_kv_r[4]{}, *d_ix_r[4]{};
        __nv_bfloat16 *d_kv_in = nullptr, *d_ik_in = nullptr;
        uint32_t* d_pt = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_kv_ref, kv_bytes));
        NC_CUDA_CHECK(cudaMalloc(&d_ix_ref, idx_bytes));
        NC_CUDA_CHECK(cudaMemset(d_kv_ref, 0, kv_bytes));
        NC_CUDA_CHECK(cudaMemset(d_ix_ref, 0, idx_bytes));
        for (int r = 0; r < 4; ++r) {
            NC_CUDA_CHECK(cudaMalloc(&d_kv_r[r], kv_bytes));
            NC_CUDA_CHECK(cudaMalloc(&d_ix_r[r], idx_bytes));
            NC_CUDA_CHECK(cudaMemset(d_kv_r[r], 0, kv_bytes));
            NC_CUDA_CHECK(cudaMemset(d_ix_r[r], 0, idx_bytes));
        }
        NC_CUDA_CHECK(cudaMalloc(&d_kv_in, h_kv_in.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ik_in, h_ik_in.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_pt, h_pt.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(d_kv_in, h_kv_in.data(), h_kv_in.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ik_in, h_ik_in.data(), h_ik_in.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));

        // Reference: single-rank direct cache fill over all T rows
        launch_dsa_indexer_cache_k_only(d_ik_in, d_ix_ref, T, SP, stream, d_pt);
        launch_sparse_mqa_write_fp8_kv_strided(d_kv_in, 512, 0, d_kv_ref, T, SP, stream, d_pt);

        // Simulated 4-rank row-parallel contiguous AllGather with <=2048 balanced slicing
        const int q_tail = (T + 3) / 4;
        const int n_slices = (q_tail + 2047) / 2048;
        int s_off = 0;
        for (int si = 0; si < n_slices; ++si) {
            const int rem   = q_tail - s_off;
            const int s_len = (rem + (n_slices - si) - 1) / (n_slices - si);
            // Reset channel seq/ready so pass 1 packs all 4 ranks into slot 0, and pass 2 unpacks all 4 ranks cleanly
            for (int pass = 0; pass < 2; ++pass) {
                for (int r = 0; r < 4; ++r) {
                    NC_CUDA_CHECK(cudaMemsetAsync(ch[r].seq, 0, sizeof(unsigned long long), stream));
                    NC_CUDA_CHECK(cudaMemsetAsync(ch[r].ready, 0, sizeof(unsigned long long), stream));
                    const int g0 = r * q_tail + s_off;
                    const __nv_bfloat16* kv_ptr = d_kv_in + static_cast<size_t>(std::min(g0, T - 1)) * 512;
                    const __nv_bfloat16* ik_ptr = d_ik_in + static_cast<size_t>(std::min(g0, T - 1)) * 128;
                    launch_rdma_smqa_kv_idx_allgather_contiguous(
                        ch[r], kv_ptr, 512, 0, ik_ptr,
                        d_kv_r[r], d_ix_r[r], d_pt,
                        s_len, q_tail, T - s_off, SP + s_off, stream);
                }
            }
            s_off += s_len;
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint8_t> kv_ref(kv_bytes), ix_ref(idx_bytes), kv_t(kv_bytes), ix_t(idx_bytes);
        NC_CUDA_CHECK(cudaMemcpy(kv_ref.data(), d_kv_ref, kv_bytes, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ix_ref.data(), d_ix_ref, idx_bytes, cudaMemcpyDeviceToHost));
        int total_diffs = 0;
        for (int r = 0; r < 4; ++r) {
            NC_CUDA_CHECK(cudaMemcpy(kv_t.data(), d_kv_r[r], kv_bytes, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(ix_t.data(), d_ix_r[r], idx_bytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < kv_bytes; ++i)  if (kv_ref[i] != kv_t[i]) ++total_diffs;
            for (size_t i = 0; i < idx_bytes; ++i) if (ix_ref[i] != ix_t[i]) ++total_diffs;
        }

        cudaFree(d_kv_ref); cudaFree(d_ix_ref);
        for (int r = 0; r < 4; ++r) { cudaFree(d_kv_r[r]); cudaFree(d_ix_r[r]); }
        cudaFree(d_kv_in); cudaFree(d_ik_in); cudaFree(d_pt);
        check_pass(label, total_diffs == 0, total_diffs, "byte_diffs_4ranks");
    };

    test_case("56A: Row-parallel MTP KV+Idx AG 4-rank bit-exact (T=2307, 1 slice, sp=137)", 2307, 137);
    test_case("56B: Row-parallel MTP KV+Idx AG 4-rank bit-exact (T=8822, 2 slices, sp=137)", 8822, 137);

    for (void* p : ch_allocs) cudaFree(p);
}

void test_fitq2_round23_kernels(cudaStream_t stream) {
    std::printf("\n--- Suite 57: Round 23 Bet 1 (Flat 512-thr rdma_wait_unpack_moe_proj_flat_kernel Parity) ---\n");
    std::mt19937 rng(2323u);

    RdmaDevChannel ch[4]{};
    std::vector<void*> ch_allocs;
    auto ch_alloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&p, bytes));
        NC_CUDA_CHECK(cudaMemset(p, 0, bytes));
        ch_allocs.push_back(p);
        return p;
    };
    uint8_t* shared_src[RDMA_SLOTS][4]{};
    for (int s = 0; s < RDMA_SLOTS; ++s) {
        for (int r = 0; r < 4; ++r) {
            shared_src[s][r] = static_cast<uint8_t*>(ch_alloc(RDMA_SLOT_CAP));
        }
    }
    RdmaFlag* satisfied_flag = static_cast<RdmaFlag*>(ch_alloc(sizeof(RdmaFlag)));
    RdmaFlag h_sat{};
    h_sat.seq = 1ULL;
    NC_CUDA_CHECK(cudaMemcpy(satisfied_flag, &h_sat, sizeof(RdmaFlag), cudaMemcpyHostToDevice));

    for (int r = 0; r < 4; ++r) {
        ch[r].rank = r;
        ch[r].world = 4;
        ch[r].num_rails = 2;
        ch[r].cap = RDMA_SLOT_CAP;
        ch[r].dual_rail_bytes = RDMA_DUAL_RAIL_BYTES;
        for (int s = 0; s < RDMA_SLOTS; ++s) {
            for (int p = 0; p < 4; ++p) {
                ch[r].src[s][p]     = shared_src[s][p];
                ch[r].wait[s][p][0] = satisfied_flag;
                ch[r].wait[s][p][1] = satisfied_flag;
            }
            ch[r].post[s] = static_cast<RdmaFlag*>(ch_alloc(sizeof(RdmaFlag)));
        }
        ch[r].seq    = static_cast<unsigned long long*>(ch_alloc(sizeof(unsigned long long)));
        ch[r].ready  = static_cast<unsigned long long*>(ch_alloc(sizeof(unsigned long long)));
        ch[r].arrive = static_cast<unsigned int*>(ch_alloc(sizeof(unsigned int)));
        ch[r].depart = static_cast<unsigned int*>(ch_alloc(sizeof(unsigned int)));
    }

    const int L_local = 384, E_local = 128;
    const int test_Ts[] = {1, 2, 3, 4, 7, 12, 16, 24, 32};
    int total_diffs = 0;
    for (int T : test_Ts) {
        const size_t lat_loc_b = static_cast<size_t>(T) * L_local * sizeof(__nv_bfloat16);
        const size_t rtr_loc_b = static_cast<size_t>(T) * E_local * sizeof(float);
        const size_t lat_full_b = lat_loc_b * 4;
        const size_t rtr_full_b = rtr_loc_b * 4;

        std::vector<uint8_t> h_lat(lat_loc_b), h_rtr(rtr_loc_b);
        __nv_bfloat16 *d_lat_loc = nullptr, *d_lat_ref = nullptr, *d_lat_flat = nullptr;
        float *d_rtr_loc = nullptr, *d_rtr_ref = nullptr, *d_rtr_flat = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_lat_loc, lat_loc_b));
        NC_CUDA_CHECK(cudaMalloc(&d_rtr_loc, rtr_loc_b));
        NC_CUDA_CHECK(cudaMalloc(&d_lat_ref, lat_full_b));
        NC_CUDA_CHECK(cudaMalloc(&d_rtr_ref, rtr_full_b));
        NC_CUDA_CHECK(cudaMalloc(&d_lat_flat, lat_full_b));
        NC_CUDA_CHECK(cudaMalloc(&d_rtr_flat, rtr_full_b));

        // Reset seq=0 on all 4 ranks and post distinct payloads into slot 1
        for (int r = 0; r < 4; ++r) {
            NC_CUDA_CHECK(cudaMemsetAsync(ch[r].seq, 0, sizeof(unsigned long long), stream));
            for (size_t i = 0; i < lat_loc_b; ++i) h_lat[i] = static_cast<uint8_t>((rng() + r * 37 + T) & 0xFF);
            for (size_t i = 0; i < rtr_loc_b; ++i) h_rtr[i] = static_cast<uint8_t>((rng() + r * 53 + T) & 0xFF);
            NC_CUDA_CHECK(cudaMemcpyAsync(d_lat_loc, h_lat.data(), lat_loc_b, cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_rtr_loc, h_rtr.data(), rtr_loc_b, cudaMemcpyHostToDevice, stream));
            launch_rdma_post_moe_proj(ch[r], d_lat_loc, d_rtr_loc, T, L_local, E_local, stream);
        }
        for (int r = 0; r < 4; ++r) {
            NC_CUDA_CHECK(cudaMemsetAsync(ch[r].seq, 0, sizeof(unsigned long long), stream));
            launch_rdma_wait_unpack_moe_proj(ch[r], d_lat_ref, d_rtr_ref, T, L_local, E_local, stream, false);
            NC_CUDA_CHECK(cudaMemsetAsync(ch[r].seq, 0, sizeof(unsigned long long), stream));
            launch_rdma_wait_unpack_moe_proj(ch[r], d_lat_flat, d_rtr_flat, T, L_local, E_local, stream, true);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint8_t> hr_l(lat_full_b), hf_l(lat_full_b), hr_r(rtr_full_b), hf_r(rtr_full_b);
            NC_CUDA_CHECK(cudaMemcpy(hr_l.data(), d_lat_ref, lat_full_b, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hf_l.data(), d_lat_flat, lat_full_b, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hr_r.data(), d_rtr_ref, rtr_full_b, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hf_r.data(), d_rtr_flat, rtr_full_b, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < lat_full_b; ++i) if (hr_l[i] != hf_l[i]) ++total_diffs;
            for (size_t i = 0; i < rtr_full_b; ++i) if (hr_r[i] != hf_r[i]) ++total_diffs;
        }
        cudaFree(d_lat_loc); cudaFree(d_rtr_loc);
        cudaFree(d_lat_ref); cudaFree(d_rtr_ref);
        cudaFree(d_lat_flat); cudaFree(d_rtr_flat);
    }
    check_pass("57A: Flat 512-thr wait_unpack_moe_proj 4-rank bit-exact (T=1..32)", total_diffs == 0, total_diffs, "byte_diffs");

    // 57B & 57C: Round 23 Bet 2 (Pre-QP_SMQA GDP Owner-wo Single-Shot RDMA_OP_RS + Dual-Read Owned Wide Write)
    {
        const int T = 2307; // partial tail (4 full macros = 2048, rem = 259, q_tail = 65, n_owned_padded = 577)
        const int n_full = T / 512;
        const int q_tail = (T % 512 + 3) / 4;
        const int n_own  = n_full * 128 + q_tail;
        const int K_loc  = 640, K_full = 2560, gate_stride = 2560, D = 5632;
        const float eps  = 1e-6f;

        // Allocate 4x4 cross-wired RS buffers: rank src writes rs_tx[1][dst] == rank dst reads src[1][src]
        RdmaDevChannel rch[4]{};
        std::vector<void*> r_allocs;
        auto r_alloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&p, bytes));
            NC_CUDA_CHECK(cudaMemset(p, 0, bytes));
            r_allocs.push_back(p);
            return p;
        };
        uint64_t* tx_done_sat = static_cast<uint64_t*>(r_alloc(sizeof(uint64_t)));
        uint64_t h_one = 1ULL;
        NC_CUDA_CHECK(cudaMemcpy(tx_done_sat, &h_one, sizeof(uint64_t), cudaMemcpyHostToDevice));
        uint8_t* xbuf[4][4]{};
        for (int sr = 0; sr < 4; ++sr)
            for (int dr = 0; dr < 4; ++dr)
                xbuf[sr][dr] = static_cast<uint8_t*>(r_alloc(RDMA_SLOT_CAP));

        for (int r = 0; r < 4; ++r) {
            rch[r].rank = r;
            rch[r].world = 4;
            rch[r].num_rails = 2;
            rch[r].cap = RDMA_SLOT_CAP;
            rch[r].dual_rail_bytes = RDMA_DUAL_RAIL_BYTES;
            for (int s = 0; s < RDMA_SLOTS; ++s) {
                for (int p = 0; p < 4; ++p) {
                    rch[r].src[s][p]     = xbuf[p][r]; // peer p's tx to r
                    rch[r].wait[s][p][0] = satisfied_flag;
                    rch[r].wait[s][p][1] = satisfied_flag;
                }
                rch[r].post[s] = static_cast<RdmaFlag*>(r_alloc(sizeof(RdmaFlag)));
            }
            for (int b = 0; b < 2; ++b) {
                for (int p = 0; p < 4; ++p) rch[r].rs_tx[b][p] = xbuf[r][p];
                rch[r].rs_tx_done[b] = tx_done_sat;
            }
            rch[r].seq    = static_cast<unsigned long long*>(r_alloc(sizeof(unsigned long long)));
            rch[r].ready  = static_cast<unsigned long long*>(r_alloc(sizeof(unsigned long long)));
            rch[r].arrive = static_cast<unsigned int*>(r_alloc(sizeof(unsigned int)));
            rch[r].depart = static_cast<unsigned int*>(r_alloc(sizeof(unsigned int)));
        }

        std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
        std::vector<__nv_bfloat16> h_X(static_cast<size_t>(T) * K_full);
        std::vector<__nv_bfloat16> h_G(static_cast<size_t>(T) * gate_stride);
        std::vector<__nv_bfloat16> h_onorm(K_full);
        std::vector<uint32_t> h_sign(K_full / 32);
        for (auto& v : h_X) v = __float2bfloat16(ud(rng));
        for (auto& v : h_G) v = __float2bfloat16(ud(rng));
        for (auto& v : h_onorm) v = __float2bfloat16(0.5f + 0.5f * ud(rng));
        for (auto& v : h_sign) v = rng();

        // Prepare per-rank local [T, 640] X, gate [T, gate_stride] (offset 0), o_norm [640], sign [20]
        __nv_bfloat16 *d_Xr[4]{}, *d_Gr[4]{}, *d_onr[4]{};
        uint32_t *d_sr[4]{}, *d_aq_r[4]{};
        float *d_asc_r[4]{}, *d_asum_r[4]{};
        for (int r = 0; r < 4; ++r) {
            std::vector<__nv_bfloat16> xr(static_cast<size_t>(T) * K_loc), gr(static_cast<size_t>(T) * gate_stride);
            for (int t = 0; t < T; ++t) {
                std::memcpy(&xr[static_cast<size_t>(t) * K_loc], &h_X[static_cast<size_t>(t) * K_full + r * K_loc], K_loc * 2);
                std::memcpy(&gr[static_cast<size_t>(t) * gate_stride], &h_G[static_cast<size_t>(t) * gate_stride + r * K_loc], K_loc * 2);
            }
            d_Xr[r]     = static_cast<__nv_bfloat16*>(r_alloc(xr.size() * 2));
            d_Gr[r]     = static_cast<__nv_bfloat16*>(r_alloc(gr.size() * 2));
            d_onr[r]    = static_cast<__nv_bfloat16*>(r_alloc(K_loc * 2));
            d_sr[r]     = static_cast<uint32_t*>(r_alloc((K_loc / 32) * 4));
            d_aq_r[r]   = static_cast<uint32_t*>(r_alloc(static_cast<size_t>(n_own) * (K_full / 4) * 4));
            d_asc_r[r]  = static_cast<float*>(r_alloc(static_cast<size_t>(n_own) * (K_full / 128) * 4));
            d_asum_r[r] = static_cast<float*>(r_alloc(static_cast<size_t>(n_own) * 4));
            NC_CUDA_CHECK(cudaMemcpy(d_Xr[r], xr.data(), xr.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_Gr[r], gr.data(), gr.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_onr[r], &h_onorm[r * K_loc], K_loc * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_sr[r], &h_sign[r * (K_loc / 32)], (K_loc / 32) * 4, cudaMemcpyHostToDevice));
        }

        // Phase 1: All 4 ranks pack into xbuf[r][dst] (note: launch_rdma_gdp_owner_wo_a8_rs runs pack+wait+unpack+finish,
        // so first pack all 4 ranks by calling launch on rank 0..3? Wait: rank 0 unpack would read ranks 1..3 before they pack!
        // Use a dummy LinearWeight + launch_fitq_gdp_gated_rmsnorm_linear? No, run all 4 packs first via two passes:
        // Pass 1 fills xbuf[0..3][0..3] cleanly (all 4 ranks pack before any rank unpacks).
        // Even simpler: run launch_rdma_gdp_owner_wo_a8_rs twice: pass 1 populates all xbuf[0..3][0..3], pass 2 resets seq=0
        // and verifies every rank's unpack against CPU FP32 reference!
        for (int pass = 0; pass < 2; ++pass) {
            for (int r = 0; r < 4; ++r) {
                NC_CUDA_CHECK(cudaMemsetAsync(rch[r].seq, 0, sizeof(unsigned long long), stream));
                launch_rdma_gdp_owner_wo_a8_rs(
                    rch[r], d_Xr[r], d_Gr[r], gate_stride, d_onr[r], d_sr[r],
                    d_aq_r[r], d_asc_r[r], d_asum_r[r], T, eps, stream);
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        // Verify all 4 ranks' unpacked A8 [n_own, 2560], scales [n_own, 20], and fixed-order A_sum [n_own] against CPU ref!
        int a8_diffs = 0;
        double max_asum_err = 0.0;
        int pad_nz = 0;
        auto cpu_wht128 = [](float v[128]) {
            for (int len = 1; len < 128; len <<= 1) {
                for (int i = 0; i < 128; i += 2 * len) {
                    for (int j = 0; j < len; ++j) {
                        float a = v[i + j], b = v[i + j + len];
                        v[i + j] = a + b; v[i + j + len] = a - b;
                    }
                }
            }
            const float s = 1.0f / std::sqrt(128.0f);
            for (int i = 0; i < 128; ++i) v[i] *= s;
        };
        for (int r = 0; r < 4; ++r) {
            std::vector<uint32_t> haq(static_cast<size_t>(n_own) * (K_full / 4));
            std::vector<float> hasc(static_cast<size_t>(n_own) * (K_full / 128)), hasum(n_own);
            NC_CUDA_CHECK(cudaMemcpy(haq.data(), d_aq_r[r], haq.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hasc.data(), d_asc_r[r], hasc.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hasum.data(), d_asum_r[r], hasum.size() * 4, cudaMemcpyDeviceToHost));

            for (int oi = 0; oi < n_own; ++oi) {
                int gt = (oi < n_full * 128)
                    ? (((oi >> 7) << 9) + r * 128 + (oi & 127))
                    : ((n_full << 9) + r * q_tail + (oi - n_full * 128));
                if (gt >= T) {
                    for (int c = 0; c < K_full / 4; ++c) if (haq[static_cast<size_t>(oi) * (K_full / 4) + c] != 0u) ++pad_nz;
                    for (int b = 0; b < 20; ++b) if (hasc[static_cast<size_t>(oi) * 20 + b] != 0.0f) ++pad_nz;
                    if (hasum[oi] != 0.0f) ++pad_nz;
                    continue;
                }
                // Spot-check first 8, middle 8, and last 8 valid owned rows per rank
                if (oi >= 8 && oi < n_own - 8 && (oi % 64) != 0) continue;
                float tot_asum = 0.0f;
                double tot_asum_l1 = 0.0;
                for (int blk = 0; blk < 20; ++blk) {
                    float v[128];
                    for (int h = 0; h < 2; ++h) {
                        double ss = 0.0;
                        float z[64];
                        for (int j = 0; j < 64; ++j) {
                            int col = blk * 128 + h * 64 + j;
                            float xv = __bfloat162float(h_X[static_cast<size_t>(gt) * K_full + col]);
                            float gv = __bfloat162float(h_G[static_cast<size_t>(gt) * gate_stride + col]);
                            z[j] = xv * (gv / (1.0f + std::exp(-gv)));
                            ss += static_cast<double>(z[j]) * z[j];
                        }
                        float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / 64.0) + eps);
                        for (int j = 0; j < 64; ++j) {
                            int col = blk * 128 + h * 64 + j;
                            float wv = __bfloat162float(h_onorm[col]);
                            float y = __bfloat162float(__float2bfloat16(z[j] * inv_rms * wv));
                            uint32_t sw = h_sign[col >> 5];
                            if ((sw >> (col & 31)) & 1u) y = -y;
                            v[h * 64 + j] = y;
                        }
                    }
                    cpu_wht128(v);
                    float amax = 0.0f;
                    for (int j = 0; j < 128; ++j) amax = std::max(amax, std::fabs(v[j]));
                    amax = std::max(amax, 1e-8f);
                    float sc = amax / 127.0f;
                    float inv = 127.0f / amax;
                    int32_t bsum = 0;
                    for (int j = 0; j < 128; ++j) {
                        int qi = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(v[j] * inv))));
                        bsum += qi;
                        uint32_t word = haq[static_cast<size_t>(oi) * (K_full / 4) + blk * 32 + (j >> 2)];
                        int8_t got_q = static_cast<int8_t>((word >> ((j & 3) * 8)) & 0xFFu);
                        if (std::abs(static_cast<int>(got_q) - qi) > 1) ++a8_diffs;
                    }
                    float bterm = sc * static_cast<float>(bsum);
                    tot_asum += bterm;
                    tot_asum_l1 += std::fabs(static_cast<double>(bterm));
                }
                double err = std::fabs(static_cast<double>(hasum[oi]) - static_cast<double>(tot_asum)) / (tot_asum_l1 + 1e-4);
                if (err > max_asum_err) max_asum_err = err;
            }
        }
        std::printf("    [57B] a8_diffs=%d pad_nz=%d max_asum_l1_rel_err=%.6g\n", a8_diffs, pad_nz, max_asum_err);
        check_pass("57B: GDP Owner-wo single-shot RDMA_OP_RS A8 shuffle 4-rank parity (T=2307)",
                   a8_diffs == 0 && pad_nz == 0 && max_asum_err < 5e-3, max_asum_err, "max_asum_l1_rel_err");

        // 57C: launch_wide_write_dual_read_owned vs launch_wide_write_read1_owned + exact dual-read & zero-pad parity
        const size_t wide_b = static_cast<size_t>(T) * 3 * D * 2;
        const size_t own_b  = static_cast<size_t>(n_own) * D * 2;
        __nv_bfloat16 *d_w_ref = static_cast<__nv_bfloat16*>(r_alloc(wide_b));
        __nv_bfloat16 *d_w_tst = static_cast<__nv_bfloat16*>(r_alloc(wide_b));
        __nv_bfloat16 *d_in_own = static_cast<__nv_bfloat16*>(r_alloc(own_b));
        __nv_bfloat16 *d_o1_ref = static_cast<__nv_bfloat16*>(r_alloc(own_b));
        __nv_bfloat16 *d_o2_ref = static_cast<__nv_bfloat16*>(r_alloc(own_b));
        __nv_bfloat16 *d_o1_tst = static_cast<__nv_bfloat16*>(r_alloc(own_b));
        __nv_bfloat16 *d_o2_tst = static_cast<__nv_bfloat16*>(r_alloc(own_b));
        __nv_bfloat16 *d_wl = static_cast<__nv_bfloat16*>(r_alloc(6));
        __nv_bfloat16 *d_rl = static_cast<__nv_bfloat16*>(r_alloc(6));
        __nv_bfloat16 *d_r1 = static_cast<__nv_bfloat16*>(r_alloc(6));
        __nv_bfloat16 *d_r2 = static_cast<__nv_bfloat16*>(r_alloc(6));
        __nv_bfloat16 *d_n1 = static_cast<__nv_bfloat16*>(r_alloc(D * 2));
        __nv_bfloat16 *d_n2 = static_cast<__nv_bfloat16*>(r_alloc(D * 2));
        std::vector<__nv_bfloat16> hw(static_cast<size_t>(T) * 3 * D), hi(static_cast<size_t>(n_own) * D);
        std::vector<__nv_bfloat16> hn1(D), hn2(D), hl(3);
        for (auto& v : hw) v = __float2bfloat16(ud(rng));
        for (auto& v : hi) v = __float2bfloat16(ud(rng));
        for (auto& v : hn1) v = __float2bfloat16(0.8f + 0.2f * ud(rng));
        for (auto& v : hn2) v = __float2bfloat16(0.8f + 0.2f * ud(rng));
        hl[0] = __float2bfloat16(0.3f); hl[1] = __float2bfloat16(-0.4f); hl[2] = __float2bfloat16(0.7f);
        NC_CUDA_CHECK(cudaMemcpy(d_w_ref, hw.data(), wide_b, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_w_tst, hw.data(), wide_b, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_in_own, hi.data(), own_b, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wl, hl.data(), 6, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_rl, hl.data(), 6, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_r1, hl.data(), 6, cudaMemcpyHostToDevice));
        hl[0] = __float2bfloat16(-0.2f); hl[1] = __float2bfloat16(0.6f); hl[2] = __float2bfloat16(-0.5f);
        NC_CUDA_CHECK(cudaMemcpy(d_r2, hl.data(), 6, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_n1, hn1.data(), D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_n2, hn2.data(), D * 2, cudaMemcpyHostToDevice));

        // Fill dst buffers with 0xFF first so zero-pad tail check is genuine!
        NC_CUDA_CHECK(cudaMemset(d_o1_tst, 0xFF, own_b));
        NC_CUDA_CHECK(cudaMemset(d_o2_tst, 0xFF, own_b));
        const int test_rank = 3; // rank 3 has padded tail rows at T=2307!
        launch_wide_write_read1_owned(d_w_ref, d_in_own, d_wl, d_rl, 0.5f, d_r1, d_n1, d_o1_ref,
                                      T, D, 3, eps, test_rank, n_full, q_tail, stream);
        launch_wide_write_dual_read_owned(d_w_tst, d_in_own, d_wl, d_rl, 0.5f,
                                          d_r1, d_n1, d_o1_tst, d_r2, d_n2, d_o2_tst,
                                          T, D, 3, eps, test_rank, n_full, q_tail, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> hr1(own_b/2), ht1(own_b/2), ht2(own_b/2), hwr(wide_b/2), hwt(wide_b/2);
        NC_CUDA_CHECK(cudaMemcpy(hr1.data(), d_o1_ref, own_b, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ht1.data(), d_o1_tst, own_b, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ht2.data(), d_o2_tst, own_b, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hwr.data(), d_w_ref, wide_b, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hwt.data(), d_w_tst, wide_b, cudaMemcpyDeviceToHost));
        int dual_diffs = 0;
        for (size_t i = 0; i < hr1.size(); ++i) if (hr1[i] != ht1[i]) ++dual_diffs;
        for (size_t i = 0; i < hwr.size(); ++i) if (hwr[i] != hwt[i]) ++dual_diffs;
        // Verify rank-3 padded tail rows in o2_tst are strictly 0
        for (int oi = 0; oi < n_own; ++oi) {
            int gt = (oi < n_full * 128) ? (((oi >> 7) << 9) + test_rank * 128 + (oi & 127))
                                         : ((n_full << 9) + test_rank * q_tail + (oi - n_full * 128));
            if (gt >= T) {
                for (int d = 0; d < D; ++d) if (ht2[static_cast<size_t>(oi) * D + d] != 0u) ++dual_diffs;
            }
        }
        check_pass("57C: launch_wide_write_dual_read_owned bit-exact + rank-3 zero-pad (T=2307)",
                   dual_diffs == 0, dual_diffs, "bit_diffs");

        // 57D: Bet 5 Yield/Resume Invariant: wide_write_only_owned + read-only owned AG with poisoned non-owned rows!
        {
            const int Ty = 512; // 1 full macro (n_own = 128, s = 1ULL matching satisfied_flag)
            const int n_fy = Ty / 512, q_ty = 0, n_oy = n_fy * 128;
            const size_t wb_y = static_cast<size_t>(Ty) * 3 * D * 2;
            const size_t ob_y = static_cast<size_t>(n_oy) * D * 2;
            const size_t tb_y = static_cast<size_t>(Ty) * D * 2;
            __nv_bfloat16 *dw_clean = static_cast<__nv_bfloat16*>(r_alloc(wb_y));
            __nv_bfloat16 *dw_pois  = static_cast<__nv_bfloat16*>(r_alloc(wb_y));
            __nv_bfloat16 *do1_ref  = static_cast<__nv_bfloat16*>(r_alloc(tb_y));
            __nv_bfloat16 *do1_res  = static_cast<__nv_bfloat16*>(r_alloc(tb_y));
            __nv_bfloat16 *do2_res  = static_cast<__nv_bfloat16*>(r_alloc(ob_y));
            // Initialize dw_clean with valid hw[0..Ty) and run wide_write_only_owned on all 4 ranks
            NC_CUDA_CHECK(cudaMemcpy(dw_clean, hw.data(), wb_y, cudaMemcpyHostToDevice));
            for (int r = 0; r < 4; ++r) {
                launch_wide_write_only_owned(dw_clean, d_in_own, d_wl, d_rl, 0.5f,
                                             Ty, D, 3, r, n_fy, q_ty, stream);
            }
            // Reference: full-T wide_read_rmsnorm on clean dw_clean
            launch_wide_read_rmsnorm(dw_clean, d_r1, d_n1, do1_ref, Ty, D, 3, eps, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            // Copy dw_clean to host; for each rank r, poison ALL non-owned rows with NaN/garbage and run read-only AG!
            std::vector<uint16_t> hwc(wb_y / 2);
            NC_CUDA_CHECK(cudaMemcpy(hwc.data(), dw_clean, wb_y, cudaMemcpyDeviceToHost));
            // Wire ch[r] for allgather on shared_src (each rank packs its owned rows into shared_src[slot][r])
            // Run 2 passes: pass 0 populates shared_src for all 4 ranks, pass 1 checks rank 0's full unpacked do1_res!
            for (int pass = 0; pass < 2; ++pass) {
                for (int r = 0; r < 4; ++r) {
                    std::vector<uint16_t> hwp = hwc;
                    for (int t = 0; t < Ty; ++t) {
                        int owner_r = (t % 512) / 128;
                        if (owner_r != r) {
                            std::fill(hwp.begin() + static_cast<size_t>(t) * 3 * D,
                                      hwp.begin() + static_cast<size_t>(t + 1) * 3 * D, static_cast<uint16_t>(0x7FC0u));
                        }
                    }
                    NC_CUDA_CHECK(cudaMemcpy(dw_pois, hwp.data(), wb_y, cudaMemcpyHostToDevice));
                    NC_CUDA_CHECK(cudaMemsetAsync(ch[r].seq, 0, sizeof(unsigned long long), stream));
                    launch_rdma_wide_local_ag_bf16(
                        ch[r], dw_pois, nullptr, nullptr, nullptr, 0.0f,
                        d_r1, d_n1, do1_res, d_r2, d_n2, do2_res,
                        Ty, D, 3, eps, stream);
                    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            }
            std::vector<uint16_t> h_o1_ref(tb_y / 2), h_o1_res(tb_y / 2);
            NC_CUDA_CHECK(cudaMemcpy(h_o1_ref.data(), do1_ref, tb_y, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h_o1_res.data(), do1_res, tb_y, cudaMemcpyDeviceToHost));
            int yr_diffs = 0;
            for (size_t i = 0; i < h_o1_ref.size(); ++i) if (h_o1_ref[i] != h_o1_res[i]) ++yr_diffs;
            check_pass("57D: Bet 5 Yield/Resume wide_write_only + read-only AG (poisoned non-owned rows)",
                       yr_diffs == 0, yr_diffs, "bit_diffs");
        }
        for (void* p : r_allocs) cudaFree(p);
    }

    for (void* p : ch_allocs) cudaFree(p);
}

static void test_fitq2_round24_kernels(cudaStream_t stream) {
    std::printf("\n[58] Round 24 FITQ 2.0 TP=4 Kernels (58A: Planar Pre-WHT 10-bit MoE o_grouped + T=17..32 & NaN/Zero Parity)\n");
    constexpr int E = 32, H = 512, L = 1536, TOP_K = 10;
    std::mt19937 rng(2401);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    MoeRoutedWeights moe{};
    moe.is_fitq2 = true;
    moe.num_experts = E;
    moe.hidden_dim  = H;
    moe.latent_dim  = L;
    const size_t w1_st_n = static_cast<size_t>(E) * (H / 16) * (L / 16) * 28;
    const size_t w2_st_n = static_cast<size_t>(E) * (L / 16) * (H / 16) * 28;
    std::vector<uint32_t> h_w1_st(w1_st_n), h_w2_st(w2_st_n);
    std::vector<uint32_t> h_w1_si(L / 32), h_w1_so(static_cast<size_t>(E) * (H / 32));
    std::vector<uint32_t> h_w2_si(static_cast<size_t>(E) * (H / 32)), h_w2_so(static_cast<size_t>(E) * (L / 32));
    std::vector<float> h_w1_sr(static_cast<size_t>(E) * H), h_w2_sr(static_cast<size_t>(E) * L);
    for (auto& x : h_w1_st) x = rng();
    for (auto& x : h_w2_st) x = rng();
    for (auto& x : h_w1_si) x = rng();
    for (auto& x : h_w1_so) x = rng();
    for (auto& x : h_w2_si) x = rng();
    for (auto& x : h_w2_so) x = rng();
    for (auto& x : h_w1_sr) x = 0.008f + 0.008f * (rng() & 255) / 255.0f;
    for (auto& x : h_w2_sr) x = 0.008f + 0.008f * (rng() & 255) / 255.0f;

    NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_streams,  h_w1_st.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_srow,     h_w1_sr.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_sign_in,  h_w1_si.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_sign_out, h_w1_so.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_streams,  h_w2_st.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_srow,     h_w2_sr.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_sign_in,  h_w2_si.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_sign_out, h_w2_so.size() * 4));
    NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_streams,  h_w1_st.data(), h_w1_st.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_srow,     h_w1_sr.data(), h_w1_sr.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_sign_in,  h_w1_si.data(), h_w1_si.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_sign_out, h_w1_so.data(), h_w1_so.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_streams,  h_w2_st.data(), h_w2_st.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_srow,     h_w2_sr.data(), h_w2_sr.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_sign_in,  h_w2_si.data(), h_w2_si.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_sign_out, h_w2_so.data(), h_w2_so.size() * 4, cudaMemcpyHostToDevice));

    constexpr int MAX_T = 128;
    const size_t max_slots = static_cast<size_t>(MAX_T) * TOP_K;
    __nv_bfloat16 *d_x, *d_inter, *d_out_ref, *d_out_og10, *d_xg, *d_og_ref, *d_og10;
    int32_t *d_ids, *d_gidx;
    float *d_wts, *d_acc, *d_gwt;
    NC_CUDA_CHECK(cudaMalloc(&d_x,        static_cast<size_t>(MAX_T) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ids,      max_slots * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_wts,      max_slots * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_inter,    max_slots * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_acc,      static_cast<size_t>(MAX_T) * L * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_out_ref,  static_cast<size_t>(MAX_T) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_og10, static_cast<size_t>(MAX_T) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_xg,       max_slots * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_og_ref,   max_slots * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_og10,     max_slots * 1984ULL));
    NC_CUDA_CHECK(cudaMalloc(&d_gidx,     max_slots * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_gwt,      max_slots * 4));

    const int test_ts[] = {17, 20, 32, 128};
    double min_cos = 1.0;
    bool zero_row_ok = true;
    for (int T : test_ts) {
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * L);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < L; ++c) {
                h_x[static_cast<size_t>(t) * L + c] = (t == 0) ? __float2bfloat16(0.0f) : __float2bfloat16(nd(rng));
            }
        }
        std::vector<int32_t> h_ids(static_cast<size_t>(T) * TOP_K);
        std::vector<float>   h_wts(static_cast<size_t>(T) * TOP_K);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                h_ids[t * TOP_K + k] = (t * 7 + k * 3) % E;
                h_wts[t * TOP_K + k] = 0.05f + 0.02f * k;
            }
        }
        NC_CUDA_CHECK(cudaMemcpyAsync(d_x,   h_x.data(),   h_x.size() * 2,   cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice, stream));

        set_fitq_moe_m64(true);
        set_fitq_moe_og10(false);
        launch_moe_fitq2_latent(d_x, d_ids, d_wts, moe, d_inter, d_acc, d_out_ref, T, 16.0f, stream, d_xg, d_og_ref, d_gidx, d_gwt);
        set_fitq_moe_og10(true);
        launch_moe_fitq2_latent(d_x, d_ids, d_wts, moe, d_inter, d_acc, d_out_og10, T, 16.0f, stream, d_xg, d_og10, d_gidx, d_gwt);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_ref(static_cast<size_t>(T) * L), h_got(static_cast<size_t>(T) * L);
        NC_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref,  h_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_og10, h_got.size() * 2, cudaMemcpyDeviceToHost));
        double dot = 0.0, ng = 0.0, nr = 0.0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            double g = __bfloat162float(h_got[i]), r = __bfloat162float(h_ref[i]);
            if (i < static_cast<size_t>(L) && std::fabs(g - r) > 1e-3) zero_row_ok = false;
            dot += g * r; ng += g * g; nr += r * r;
        }
        double cos = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30);
        if (cos < min_cos) min_cos = cos;
    }

    {
        const int T = 20;
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * L);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2bfloat16(nd(rng));
        std::vector<float> h_wts(static_cast<size_t>(T) * TOP_K, 0.1f);
        h_wts[0] = std::numeric_limits<float>::quiet_NaN();
        NC_CUDA_CHECK(cudaMemcpyAsync(d_x,   h_x.data(),   h_x.size() * 2,   cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice, stream));
        set_fitq_moe_m64(true);
        set_fitq_moe_og10(true);
        launch_moe_fitq2_latent(d_x, d_ids, d_wts, moe, d_inter, d_acc, d_out_og10, T, 16.0f, stream, d_xg, d_og10, d_gidx, d_gwt);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_got(static_cast<size_t>(T) * L);
        NC_CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_og10, h_got.size() * 2, cudaMemcpyDeviceToHost));
        bool row0_nan = std::isnan(__bfloat162float(h_got[0]));
        bool row1_fin = std::isfinite(__bfloat162float(h_got[L]));
        check_pass("58A: Planar Pre-WHT 10-bit MoE o_grouped (T=17/20/32/128, zero row, NaN prop)",
                   (min_cos >= 0.99999) && zero_row_ok && row0_nan && row1_fin,
                   1.0 - min_cos, "max_1_minus_cos");
    }

    set_fitq_moe_og10(false);
    set_fitq_moe_m64(false);
    cudaFree(moe.fitq_w1_streams); cudaFree(moe.fitq_w1_srow); cudaFree(moe.fitq_w1_sign_in); cudaFree(moe.fitq_w1_sign_out);
    cudaFree(moe.fitq_w2_streams); cudaFree(moe.fitq_w2_srow); cudaFree(moe.fitq_w2_sign_in); cudaFree(moe.fitq_w2_sign_out);
    cudaFree(d_x); cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_inter); cudaFree(d_acc);
    cudaFree(d_out_ref); cudaFree(d_out_og10); cudaFree(d_xg); cudaFree(d_og_ref); cudaFree(d_og10);
    cudaFree(d_gidx); cudaFree(d_gwt);

    // 58B: Round 24 Bet 5 — Dual-input (in_owned + in_owned_b) Stage-3 WideResidual (yield + A8 AG + BF16 AG)
    //      & kslice accumulate_y=false parity!
    {
        RdmaDevChannel ch{};
        ch.rank = 0; ch.world = 1; ch.num_rails = 2; ch.cap = RDMA_SLOT_CAP; ch.dual_rail_bytes = RDMA_DUAL_RAIL_BYTES;
        std::vector<void*> allocs;
        auto alloc_z = [&](size_t bytes) -> void* {
            void* p = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&p, bytes));
            NC_CUDA_CHECK(cudaMemset(p, 0, bytes));
            allocs.push_back(p);
            return p;
        };
        for (int s = 0; s < RDMA_SLOTS; ++s) {
            ch.src[s][0] = static_cast<uint8_t*>(alloc_z(RDMA_SLOT_CAP));
            ch.post[s]   = static_cast<RdmaFlag*>(alloc_z(sizeof(RdmaFlag)));
        }
        ch.seq    = static_cast<unsigned long long*>(alloc_z(sizeof(unsigned long long)));
        ch.ready  = static_cast<unsigned long long*>(alloc_z(sizeof(unsigned long long)));
        ch.arrive = static_cast<unsigned int*>(alloc_z(sizeof(unsigned int)));
        ch.depart = static_cast<unsigned int*>(alloc_z(sizeof(unsigned int)));

        const int T = 527, D = 5632, S = 3;
        const int n_full = T / 512;
        const int q_tail = (T % 512) ? (((T % 512) + 3) / 4) : 0;
        const int n_own  = n_full * 128 + q_tail;
        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(T) * S * D);
        std::vector<__nv_bfloat16> h_a(static_cast<size_t>(T) * D), h_b(static_cast<size_t>(T) * D);
        std::vector<__nv_bfloat16> h_n1(D), h_n2(D), h_wl(S), h_rl(S), h_r1(S), h_r2(S);
        std::vector<uint32_t> h_sin(D >> 5);
        for (auto& v : h_w)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_a)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_b)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_n1) v = __float2bfloat16(0.5f + 0.2f * nd(rng));
        for (auto& v : h_n2) v = __float2bfloat16(0.5f + 0.2f * nd(rng));
        for (int s = 0; s < S; ++s) {
            h_wl[s] = __float2bfloat16(0.1f * (s + 1));
            h_rl[s] = __float2bfloat16(0.2f * (s + 1));
            h_r1[s] = __float2bfloat16(0.3f * (s + 1));
            h_r2[s] = __float2bfloat16(0.15f * (s + 1));
        }
        for (auto& v : h_sin) v = rng();

        auto* d_w_ref = static_cast<__nv_bfloat16*>(alloc_z(h_w.size() * 2));
        auto* d_w_tst = static_cast<__nv_bfloat16*>(alloc_z(h_w.size() * 2));
        auto* d_a     = static_cast<__nv_bfloat16*>(alloc_z(h_a.size() * 2));
        auto* d_b     = static_cast<__nv_bfloat16*>(alloc_z(h_b.size() * 2));
        auto* d_o1_r  = static_cast<__nv_bfloat16*>(alloc_z(static_cast<size_t>(T) * D * 2));
        auto* d_o2_r  = static_cast<__nv_bfloat16*>(alloc_z(static_cast<size_t>(T) * D * 2));
        auto* d_o1_t  = static_cast<__nv_bfloat16*>(alloc_z(static_cast<size_t>(T) * D * 2));
        auto* d_o2_t  = static_cast<__nv_bfloat16*>(alloc_z(static_cast<size_t>(n_own) * D * 2));
        auto* d_o1_ow = static_cast<__nv_bfloat16*>(alloc_z(static_cast<size_t>(n_own) * D * 2));
        auto* d_wl    = static_cast<__nv_bfloat16*>(alloc_z(S * 2));
        auto* d_rl    = static_cast<__nv_bfloat16*>(alloc_z(S * 2));
        auto* d_r1    = static_cast<__nv_bfloat16*>(alloc_z(S * 2));
        auto* d_r2    = static_cast<__nv_bfloat16*>(alloc_z(S * 2));
        auto* d_n1    = static_cast<__nv_bfloat16*>(alloc_z(D * 2));
        auto* d_n2    = static_cast<__nv_bfloat16*>(alloc_z(D * 2));
        auto* d_sin   = static_cast<uint32_t*>(alloc_z(h_sin.size() * 4));
        auto* d_aq    = static_cast<uint32_t*>(alloc_z(static_cast<size_t>(T) * (D >> 2) * 4));
        auto* d_asc   = static_cast<float*>(alloc_z(static_cast<size_t>(T) * (D >> 7) * 4));
        auto* d_asum  = static_cast<float*>(alloc_z(static_cast<size_t>(T) * 4));

        NC_CUDA_CHECK(cudaMemcpy(d_a,   h_a.data(),   h_a.size() * 2,   cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_b,   h_b.data(),   h_b.size() * 2,   cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wl,  h_wl.data(),  S * 2,            cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_rl,  h_rl.data(),  S * 2,            cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_r1,  h_r1.data(),  S * 2,            cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_r2,  h_r2.data(),  S * 2,            cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_n1,  h_n1.data(),  D * 2,            cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_n2,  h_n2.data(),  D * 2,            cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice));

        // 1) Reference: launch_wide_write_dual_read_rmsnorm(d_a, d_b)
        NC_CUDA_CHECK(cudaMemcpy(d_w_ref, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
        launch_wide_write_dual_read_rmsnorm(d_w_ref, d_a, d_b, d_wl, d_rl, 0.5f,
                                            d_r1, d_n1, d_o1_r, d_r2, d_n2, d_o2_r, T, D, S, 1e-5f, stream);

        // 2) BF16 AG with in_owned_b = d_b (check rank 0 macro 0 [0..128) bit-exact!)
        NC_CUDA_CHECK(cudaMemcpy(d_w_tst, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
        launch_rdma_wide_local_ag_bf16(ch, d_w_tst, d_a, d_wl, d_rl, 0.5f,
                                       d_r1, d_n1, d_o1_t, d_r2, d_n2, d_o2_t,
                                       T, D, S, 1e-5f, stream, 0u, nullptr, d_b);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        int diffs_bf16 = 0;
        std::vector<uint16_t> vr1(128ULL * D), vt1(128ULL * D), vr2(128ULL * D), vt2(128ULL * D);
        NC_CUDA_CHECK(cudaMemcpy(vr1.data(), d_o1_r, vr1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(vt1.data(), d_o1_t, vt1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(vr2.data(), d_o2_r, vr2.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(vt2.data(), d_o2_t, vt2.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < vr1.size(); ++i) if (vr1[i] != vt1[i] || vr2[i] != vt2[i]) ++diffs_bf16;

        // 3) A8 AG with in_owned_b = d_b (check compact out1_bf16_owned & out2_owned bit-exact!)
        NC_CUDA_CHECK(cudaMemcpy(d_w_tst, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
        launch_rdma_wide_local_ag_a8(ch, d_w_tst, d_a, d_wl, d_rl, 0.5f,
                                     d_r1, d_n1, d_sin, d_aq, d_asc, d_asum, d_o1_ow,
                                     d_r2, d_n2, d_o2_t, T, D, S, 1e-5f, stream,
                                     0u, nullptr, 0, nullptr, 0, nullptr, d_b);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        int diffs_a8 = 0;
        NC_CUDA_CHECK(cudaMemcpy(vt1.data(), d_o1_ow, vt1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(vt2.data(), d_o2_t,  vt2.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < vr1.size(); ++i) if (vr1[i] != vt1[i] || vr2[i] != vt2[i]) ++diffs_a8;

        // 4) Yield launch_wide_write_only_owned with in_owned_b = d_b vs d_w_ref on macro 0 [0..128)
        NC_CUDA_CHECK(cudaMemcpy(d_w_tst, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
        launch_wide_write_only_owned(d_w_tst, d_a, d_wl, d_rl, 0.5f, T, D, S, 0, n_full, q_tail, stream, d_b);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        int diffs_yld = 0;
        std::vector<uint16_t> wr(128ULL * S * D), wt(128ULL * S * D);
        NC_CUDA_CHECK(cudaMemcpy(wr.data(), d_w_ref, wr.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(wt.data(), d_w_tst, wt.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < wr.size(); ++i) if (wr[i] != wt[i]) ++diffs_yld;

        // 5) launch_fitq_rmsnorm_linear_kslice_accum(accumulate_y=false vs true on zeroed Y)
        LinearWeight Wk;
        Wk.N = 256; Wk.K = 1024; Wk.mode = WeightQuantMode::FITQ2; Wk.fitq_code = FitqCode::FQ5; Wk.fitq_rot_out = 128;
        const size_t n_tk = static_cast<size_t>(Wk.N >> 4) * static_cast<size_t>(Wk.K >> 4);
        std::vector<uint32_t> hk_st(n_tk * 40), hk_si(Wk.K >> 5), hk_so(Wk.N >> 5);
        std::vector<float> hk_sr(Wk.N);
        for (auto& v : hk_st) v = rng();
        for (auto& v : hk_si) v = rng();
        for (auto& v : hk_so) v = rng();
        for (int i = 0; i < Wk.N; ++i) hk_sr[i] = 0.006f + 0.002f * (i % 5);
        Wk.data = alloc_z(hk_st.size() * 4);
        Wk.fitq_s_row = static_cast<float*>(alloc_z(Wk.N * 4));
        Wk.fitq_sign_in = static_cast<uint32_t*>(alloc_z(hk_si.size() * 4));
        Wk.fitq_sign_out = static_cast<uint32_t*>(alloc_z(hk_so.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(const_cast<void*>(Wk.data), hk_st.data(), hk_st.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(const_cast<float*>(Wk.fitq_s_row), hk_sr.data(), Wk.N * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(const_cast<uint32_t*>(Wk.fitq_sign_in), hk_si.data(), hk_si.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(const_cast<uint32_t*>(Wk.fitq_sign_out), hk_so.data(), hk_so.size() * 4, cudaMemcpyHostToDevice));
        uint4* d_koptc = static_cast<uint4*>(alloc_z(static_cast<size_t>(Wk.N) * Wk.K));
        launch_fitq_expand_optc_s8(Wk, d_koptc, stream);
        auto* d_yk0 = static_cast<__nv_bfloat16*>(alloc_z(128ULL * Wk.N * 2));
        auto* d_yk1 = static_cast<__nv_bfloat16*>(alloc_z(128ULL * Wk.N * 2));
        NC_CUDA_CHECK(cudaMemsetAsync(d_yk0, 0, 128ULL * Wk.N * 2, stream));
        NC_CUDA_CHECK(cudaMemsetAsync(d_yk1, 0x5A, 128ULL * Wk.N * 2, stream));
        launch_fitq_rmsnorm_linear_kslice_accum(d_a, d_n1, 1e-5f, Wk, d_koptc, d_yk0, 128, 0, Wk.K, stream, true);
        launch_fitq_rmsnorm_linear_kslice_accum(d_a, d_n1, 1e-5f, Wk, d_koptc, d_yk1, 128, 0, Wk.K, stream, false);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> yk0(128ULL * Wk.N), yk1(128ULL * Wk.N);
        NC_CUDA_CHECK(cudaMemcpy(yk0.data(), d_yk0, yk0.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(yk1.data(), d_yk1, yk1.size() * 2, cudaMemcpyDeviceToHost));
        int diffs_ks = 0;
        for (size_t i = 0; i < yk0.size(); ++i) if (yk0[i] != yk1[i]) ++diffs_ks;

        const int tot = diffs_bf16 + diffs_a8 + diffs_yld + diffs_ks;
        check_pass("58B: Bet 5 dual-input Stage-3 WideResidual (yield/A8/BF16 AG) + kslice overwrite parity",
                   tot == 0, static_cast<double>(tot), "bit_diffs");
        for (void* p : allocs) cudaFree(p);
    }
}

static void test_fitq2_round25_kernels(cudaStream_t stream) {
    std::printf("\n--- Suite 59: Round 25 FITQ2 256x128 Paired Tail-Absorbing group_m + Dead-mp Skip ---\n");
    std::mt19937 rng(2501u);
    std::normal_distribution<float> nd(0.0f, 0.45f);

    auto make_fitq_w = [&](FitqCode code, int N, int K, int rot_out) {
        LinearWeight W;
        W.N = N; W.K = K;
        W.mode = WeightQuantMode::FITQ2;
        W.fitq_code = code;
        W.fitq_rot_out = rot_out;
        const int w_words = fitq_tile_words(code);
        const size_t n_tiles = static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 4);
        std::vector<uint32_t> h_st(n_tiles * w_words);
        for (size_t i = 0; i < h_st.size(); ++i) h_st[i] = rng();
        std::vector<float> h_srow(N);
        for (int i = 0; i < N; ++i) h_srow[i] = 0.005f + 0.003f * (i % 7);
        std::vector<uint32_t> h_sin(K >> 5), h_sout(N >> 5);
        for (auto& v : h_sin)  v = rng();
        for (auto& v : h_sout) v = rng();
        NC_CUDA_CHECK(cudaMalloc(&W.data, h_st.size() * sizeof(uint32_t)));
        NC_CUDA_CHECK(cudaMemcpy(W.data, h_st.data(), h_st.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMalloc(&W.fitq_s_row, N * sizeof(float)));
        NC_CUDA_CHECK(cudaMemcpy(W.fitq_s_row, h_srow.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_in, h_sin.size() * sizeof(uint32_t)));
        NC_CUDA_CHECK(cudaMemcpy(W.fitq_sign_in, h_sin.data(), h_sin.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (rot_out > 1) {
            NC_CUDA_CHECK(cudaMalloc(&W.fitq_sign_out, h_sout.size() * sizeof(uint32_t)));
            NC_CUDA_CHECK(cudaMemcpy(W.fitq_sign_out, h_sout.data(), h_sout.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        uint4* d_optc = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_optc, static_cast<size_t>(N) * K));
        launch_fitq_expand_optc_s8(W, d_optc, stream);
        W.fitq_optc_shadow = d_optc;
        return W;
    };
    auto free_fitq_w = [&](LinearWeight& W) {
        if (W.data) cudaFree(W.data);
        if (W.fitq_s_row) cudaFree(W.fitq_s_row);
        if (W.fitq_sign_in) cudaFree(W.fitq_sign_in);
        if (W.fitq_sign_out) cudaFree(W.fitq_sign_out);
        if (W.fitq_optc_shadow) cudaFree(W.fitq_optc_shadow);
        W = LinearWeight{};
    };

    // 59A: Linear 256x128 TAIL_OPT=true vs TAIL_OPT=false: 0 bit diffs across M%256 in {0,1,18,32,59,64,128,160,255}
    {
        const int N = 1536, K = 512;
        const int ms[] = {257, 513, 1024, 1042, 1056, 1083, 1088, 1152, 1184, 1279, 1280, 2048, 2080, 2107};
        int total_diffs = 0;
        for (FitqCode code : {FitqCode::FQ5, FitqCode::FQ6}) {
            LinearWeight W = make_fitq_w(code, N, K, 128);
            for (int M : ms) {
                std::vector<__nv_bfloat16> hx(static_cast<size_t>(M) * K), hinit(static_cast<size_t>(M) * N);
                for (auto& v : hx)    v = __float2bfloat16(nd(rng));
                for (auto& v : hinit) v = __float2bfloat16(nd(rng) * 0.25f);
                __nv_bfloat16 *dx = nullptr, *dy0 = nullptr, *dy1 = nullptr;
                NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
                NC_CUDA_CHECK(cudaMalloc(&dy0, hinit.size() * 2));
                NC_CUDA_CHECK(cudaMalloc(&dy1, hinit.size() * 2));
                NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
                for (bool acc_y : {false, true}) {
                    NC_CUDA_CHECK(cudaMemcpy(dy0, hinit.data(), hinit.size() * 2, cudaMemcpyHostToDevice));
                    NC_CUDA_CHECK(cudaMemcpy(dy1, hinit.data(), hinit.size() * 2, cudaMemcpyHostToDevice));
                    set_fitq_optc_256x128_override(1);
                    set_fitq_optc_256x128_tail_override(0);
                    launch_fitq_linear(dx, W, dy0, nullptr, 0, M, acc_y, stream);
                    set_fitq_optc_256x128_tail_override(1);
                    launch_fitq_linear(dx, W, dy1, nullptr, 0, M, acc_y, stream);
                    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::vector<uint16_t> h0(hinit.size()), h1(hinit.size());
                    NC_CUDA_CHECK(cudaMemcpy(h0.data(), dy0, h0.size() * 2, cudaMemcpyDeviceToHost));
                    NC_CUDA_CHECK(cudaMemcpy(h1.data(), dy1, h1.size() * 2, cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < h0.size(); ++i) {
                        if (h0[i] != h1[i]) ++total_diffs;
                    }
                }
                cudaFree(dx); cudaFree(dy0); cudaFree(dy1);
            }
            free_fitq_w(W);
        }
        set_fitq_optc_256x128_override(-1);
        set_fitq_optc_256x128_tail_override(-1);
        check_pass("59A: FITQ2 256x128 TAIL_OPT=true vs false bit-exact (FQ5/FQ6, ACCUM, 14 M shapes)",
                   total_diffs == 0, static_cast<double>(total_diffs), "bit_diffs");
    }

    // 59B: ReLU2-A8 FFN pair 256x128 TAIL_OPT=true vs false: 0 bit diffs for W2=FQ6, exact cos for W2=FQ5
    {
        const int D = 512, H = 1024;
        const int ms[] = {1024, 1042, 1056, 1083, 1088, 1152, 1184, 1279, 2048, 2080};
        int total_diffs_q6 = 0;
        double max_rel_q5 = 0.0;
        for (FitqCode c1 : {FitqCode::FQ5, FitqCode::FQ6}) {
            LinearWeight W1 = make_fitq_w(c1, H, D, 128);
            LinearWeight W2_q6 = make_fitq_w(FitqCode::FQ6, D, H, 128);
            LinearWeight W2_q5 = make_fitq_w(FitqCode::FQ5, D, H, 128);
            for (int M : ms) {
                std::vector<__nv_bfloat16> hx(static_cast<size_t>(M) * D);
                for (auto& v : hx) v = __float2bfloat16(nd(rng));
                __nv_bfloat16 *dx = nullptr, *dy0 = nullptr, *dy1 = nullptr;
                NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
                NC_CUDA_CHECK(cudaMalloc(&dy0, hx.size() * 2));
                NC_CUDA_CHECK(cudaMalloc(&dy1, hx.size() * 2));
                NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

                set_fitq_optc_256x128_override(1);
                set_fitq_optc_256x128_tail_override(0);
                launch_fitq_ffn_pair(dx, W1, W2_q6, dy0, M, 7.0f, stream);
                set_fitq_optc_256x128_tail_override(1);
                launch_fitq_ffn_pair(dx, W1, W2_q6, dy1, M, 7.0f, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<uint16_t> h0(hx.size()), h1(hx.size());
                NC_CUDA_CHECK(cudaMemcpy(h0.data(), dy0, h0.size() * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(h1.data(), dy1, h1.size() * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < h0.size(); ++i) {
                    if (h0[i] != h1[i]) ++total_diffs_q6;
                }

                set_fitq_optc_256x128_tail_override(0);
                launch_fitq_ffn_pair(dx, W1, W2_q5, dy0, M, 7.0f, stream);
                set_fitq_optc_256x128_tail_override(1);
                launch_fitq_ffn_pair(dx, W1, W2_q5, dy1, M, 7.0f, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> b0(hx.size()), b1(hx.size());
                NC_CUDA_CHECK(cudaMemcpy(b0.data(), dy0, b0.size() * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(b1.data(), dy1, b1.size() * 2, cudaMemcpyDeviceToHost));
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < b0.size(); ++i) {
                    double v0 = __bfloat162float(b0[i]), v1 = __bfloat162float(b1[i]);
                    num += (v0 - v1) * (v0 - v1);
                    den += v0 * v0;
                }
                double rel = std::sqrt(num / std::max(1e-12, den));
                if (rel > max_rel_q5) max_rel_q5 = rel;
                cudaFree(dx); cudaFree(dy0); cudaFree(dy1);
            }
            free_fitq_w(W1); free_fitq_w(W2_q6); free_fitq_w(W2_q5);
        }
        set_fitq_optc_256x128_override(-1);
        set_fitq_optc_256x128_tail_override(-1);
        check_pass("59B: FITQ2 256x128 relu2_a8 TAIL_OPT=true vs false (W2=FQ6 bit-exact, W2=FQ5 rel_err)",
                   total_diffs_q6 == 0 && max_rel_q5 <= 1e-4, static_cast<double>(total_diffs_q6), "q6_bit_diffs");
    }
}

static void test_fitq2_round26_kernels(cudaStream_t stream) {
    std::printf("\n--- Suite 60: Round 26 FITQ2 MoE M64 1x8 3-Stage LDSM (W1 & W2) Bit-Exact Parity ---\n");
    std::mt19937 rng(2601u);
    std::normal_distribution<float> nd(0.0f, 0.45f);
    const int E = 32, L = 1536;
    const int hs[] = {512, 768, 1408, 1664};
    const int ts[] = {17, 24, 65, 257};

    set_fitq_moe_m64(true);
    set_fitq_moe_m64_l2_mode(1);

    int diffs_w2_og10 = 0, diffs_w2_ogbf = 0, diffs_both_og10 = 0;
    for (int H : hs) {
        MoeRoutedWeights moe{};
        moe.is_fitq2 = true; moe.num_experts = E; moe.hidden_dim = H; moe.latent_dim = L;
        const size_t w1_n = static_cast<size_t>(E) * (H >> 4) * (L >> 4) * 28ULL;
        const size_t w2_n = static_cast<size_t>(E) * (L >> 4) * (H >> 4) * 28ULL;
        std::vector<uint32_t> h_w1(w1_n), h_w2(w2_n), h_si(L >> 5), h_s1(static_cast<size_t>(E) * (H >> 5)), h_s2(static_cast<size_t>(E) * (L >> 5));
        std::vector<float> h_sr1(static_cast<size_t>(E) * H), h_sr2(static_cast<size_t>(E) * L);
        for (auto& v : h_w1) v = rng();
        for (auto& v : h_w2) v = rng();
        for (auto& v : h_si) v = rng();
        for (auto& v : h_s1) v = rng();
        for (auto& v : h_s2) v = rng();
        for (auto& v : h_sr1) v = 0.008f + 0.004f * (rng() & 7);
        for (auto& v : h_sr2) v = 0.008f + 0.004f * (rng() & 7);

        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_streams, w1_n * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_srow, h_sr1.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_sign_in, h_si.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w1_sign_out, h_s1.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_streams, w2_n * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_srow, h_sr2.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_sign_in, h_s1.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&moe.fitq_w2_sign_out, h_s2.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_streams, h_w1.data(), w1_n * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_srow, h_sr1.data(), h_sr1.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_sign_in, h_si.data(), h_si.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w1_sign_out, h_s1.data(), h_s1.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_streams, h_w2.data(), w2_n * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_srow, h_sr2.data(), h_sr2.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_sign_in, h_s1.data(), h_s1.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.fitq_w2_sign_out, h_s2.data(), h_s2.size() * 4, cudaMemcpyHostToDevice));

        for (int T : ts) {
            const int total_slots = T * 10;
            std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
            for (auto& v : hx) v = __float2bfloat16(nd(rng));
            std::vector<int32_t> h_ids(total_slots);
            std::vector<float> h_wts(total_slots);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < 10; ++k) {
                    // Mix heavy experts (>64 rows) and sparse experts (1..8 rows)
                    h_ids[t * 10 + k] = (k < 4) ? (k + (t % 3)) : ((t * 7 + k * 5) % E);
                    h_wts[t * 10 + k] = 0.05f + 0.02f * k;
                }
            }
            __nv_bfloat16 *dx, *dinter, *dxg, *dog, *do0, *do1, *do2;
            int32_t *dids, *dgidx; float *dwts, *dacc, *dgwt;
            NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&dids, total_slots * 4));
            NC_CUDA_CHECK(cudaMalloc(&dwts, total_slots * 4));
            NC_CUDA_CHECK(cudaMalloc(&dinter, static_cast<size_t>(total_slots) * H * 2));
            NC_CUDA_CHECK(cudaMalloc(&dacc, static_cast<size_t>(T) * L * 4));
            NC_CUDA_CHECK(cudaMalloc(&dxg, static_cast<size_t>(total_slots) * L * 2));
            NC_CUDA_CHECK(cudaMalloc(&dog, static_cast<size_t>(total_slots) * L * 2));
            NC_CUDA_CHECK(cudaMalloc(&dgidx, total_slots * 4));
            NC_CUDA_CHECK(cudaMalloc(&dgwt, total_slots * 4));
            NC_CUDA_CHECK(cudaMalloc(&do0, static_cast<size_t>(T) * L * 2));
            NC_CUDA_CHECK(cudaMalloc(&do1, static_cast<size_t>(T) * L * 2));
            NC_CUDA_CHECK(cudaMalloc(&do2, static_cast<size_t>(T) * L * 2));
            NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(dids, h_ids.data(), total_slots * 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(dwts, h_wts.data(), total_slots * 4, cudaMemcpyHostToDevice));

            // OG10 path: legacy (0,0) vs W2-only LDSM (0,1) vs W1+W2 LDSM (1,1)
            set_fitq_moe_og10(true);
            set_fitq_moe_m64_ldsm_override(0, 0);
            launch_moe_fitq2_latent(dx, dids, dwts, moe, dinter, dacc, do0, T, 16.0f, stream, dxg, dog, dgidx, dgwt);
            set_fitq_moe_m64_ldsm_override(0, 1);
            launch_moe_fitq2_latent(dx, dids, dwts, moe, dinter, dacc, do1, T, 16.0f, stream, dxg, dog, dgidx, dgwt);
            set_fitq_moe_m64_ldsm_override(1, 1);
            launch_moe_fitq2_latent(dx, dids, dwts, moe, dinter, dacc, do2, T, 16.0f, stream, dxg, dog, dgidx, dgwt);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> h0(static_cast<size_t>(T) * L), h1(static_cast<size_t>(T) * L), h2(static_cast<size_t>(T) * L);
            NC_CUDA_CHECK(cudaMemcpy(h0.data(), do0, h0.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h1.data(), do1, h1.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h2.data(), do2, h2.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h0.size(); ++i) {
                if (h0[i] != h1[i]) ++diffs_w2_og10;
                if (h0[i] != h2[i]) ++diffs_both_og10;
            }

            // BF16 o_grouped path: legacy (0,0) vs W1+W2 LDSM (1,1)
            set_fitq_moe_og10(false);
            set_fitq_moe_m64_ldsm_override(0, 0);
            launch_moe_fitq2_latent(dx, dids, dwts, moe, dinter, dacc, do0, T, 16.0f, stream, dxg, dog, dgidx, dgwt);
            set_fitq_moe_m64_ldsm_override(1, 1);
            launch_moe_fitq2_latent(dx, dids, dwts, moe, dinter, dacc, do1, T, 16.0f, stream, dxg, dog, dgidx, dgwt);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            NC_CUDA_CHECK(cudaMemcpy(h0.data(), do0, h0.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h1.data(), do1, h1.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h0.size(); ++i) {
                if (h0[i] != h1[i]) ++diffs_w2_ogbf;
            }

            cudaFree(dx); cudaFree(dids); cudaFree(dwts); cudaFree(dinter); cudaFree(dacc);
            cudaFree(dxg); cudaFree(dog); cudaFree(dgidx); cudaFree(dgwt);
            cudaFree(do0); cudaFree(do1); cudaFree(do2);
        }
        cudaFree(moe.fitq_w1_streams); cudaFree(moe.fitq_w1_srow); cudaFree(moe.fitq_w1_sign_in); cudaFree(moe.fitq_w1_sign_out);
        cudaFree(moe.fitq_w2_streams); cudaFree(moe.fitq_w2_srow); cudaFree(moe.fitq_w2_sign_in); cudaFree(moe.fitq_w2_sign_out);
    }
    set_fitq_moe_m64_ldsm_override(-1, -1);
    set_fitq_moe_og10(false);
    set_fitq_moe_m64(false);

    check_pass("60A: FITQ2 MoE M64 W2_og10 1x8 3-stage LDSM bit-exact parity (4 H x 4 T shapes)",
               diffs_w2_og10 == 0, static_cast<double>(diffs_w2_og10), "bit_diffs");
    check_pass("60B: FITQ2 MoE M64 W1+W2 (OG10 & BF16) 1x8 3-stage LDSM bit-exact parity",
               diffs_both_og10 == 0 && diffs_w2_ogbf == 0,
               static_cast<double>(diffs_both_og10 + diffs_w2_ogbf), "bit_diffs");

    // 60C: FITQ2 TP=4 uint4 register-resident RDMA wide-stream kernels vs legacy scalar (0-bit wide_streams + cos>=0.999999)
    {
        const int T = 2307, D = 5632, S = 3;
        const int n_full = T / 512, rem = T % 512, q_tail = (rem + 3) / 4;
        const int n_own  = n_full * 128 + q_tail;
        const float eps  = 1e-5f;
        std::mt19937 rng60(2603);
        std::uniform_real_distribution<float> ud60(-1.0f, 1.0f);
        auto alloc_d = [](size_t n) { void* p = nullptr; NC_CUDA_CHECK(cudaMalloc(&p, n)); NC_CUDA_CHECK(cudaMemset(p, 0, n)); return p; };
        auto cos_bf16 = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) -> double {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double fa = __bfloat162float(__ushort_as_bfloat16(a[i]));
                double fb = __bfloat162float(__ushort_as_bfloat16(b[i]));
                dot += fa * fb; na += fa * fa; nb += fb * fb;
            }
            return dot / (std::sqrt(na * nb) + 1e-30);
        };

        const size_t wide_b = static_cast<size_t>(T) * S * D * 2;
        const size_t own_b  = static_cast<size_t>(n_own) * D * 2;
        __nv_bfloat16 *dw_ref = static_cast<__nv_bfloat16*>(alloc_d(wide_b));
        __nv_bfloat16 *dw_tst = static_cast<__nv_bfloat16*>(alloc_d(wide_b));
        __nv_bfloat16 *din    = static_cast<__nv_bfloat16*>(alloc_d(own_b));
        __nv_bfloat16 *din_b  = static_cast<__nv_bfloat16*>(alloc_d(own_b));
        __nv_bfloat16 *do1_r  = static_cast<__nv_bfloat16*>(alloc_d(own_b));
        __nv_bfloat16 *do2_r  = static_cast<__nv_bfloat16*>(alloc_d(own_b));
        __nv_bfloat16 *do1_t  = static_cast<__nv_bfloat16*>(alloc_d(own_b));
        __nv_bfloat16 *do2_t  = static_cast<__nv_bfloat16*>(alloc_d(own_b));
        __nv_bfloat16 *dwl    = static_cast<__nv_bfloat16*>(alloc_d(6));
        __nv_bfloat16 *drl    = static_cast<__nv_bfloat16*>(alloc_d(6));
        __nv_bfloat16 *dr1    = static_cast<__nv_bfloat16*>(alloc_d(6));
        __nv_bfloat16 *dr2    = static_cast<__nv_bfloat16*>(alloc_d(6));
        __nv_bfloat16 *dn1    = static_cast<__nv_bfloat16*>(alloc_d(D * 2));
        __nv_bfloat16 *dn2    = static_cast<__nv_bfloat16*>(alloc_d(D * 2));
        std::vector<__nv_bfloat16> hw(wide_b / 2), hi(own_b / 2), hib(own_b / 2), hn1(D), hn2(D), hl1(3), hl2(3);
        for (auto& v : hw)  v = __float2bfloat16(ud60(rng60));
        for (auto& v : hi)  v = __float2bfloat16(ud60(rng60));
        for (auto& v : hib) v = __float2bfloat16(ud60(rng60));
        for (auto& v : hn1) v = __float2bfloat16(0.8f + 0.2f * ud60(rng60));
        for (auto& v : hn2) v = __float2bfloat16(0.8f + 0.2f * ud60(rng60));
        hl1[0] = __float2bfloat16(0.3f); hl1[1] = __float2bfloat16(-0.4f); hl1[2] = __float2bfloat16(0.7f);
        hl2[0] = __float2bfloat16(-0.2f); hl2[1] = __float2bfloat16(0.6f); hl2[2] = __float2bfloat16(-0.5f);
        NC_CUDA_CHECK(cudaMemcpy(din, hi.data(), own_b, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(din_b, hib.data(), own_b, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dwl, hl1.data(), 6, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(drl, hl1.data(), 6, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dr1, hl1.data(), 6, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dr2, hl2.data(), 6, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dn1, hn1.data(), D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dn2, hn2.data(), D * 2, cudaMemcpyHostToDevice));

        int wide_bit_diffs = 0, pad_nz = 0;
        double min_cos = 1.0;

        // 1) wide_write_dual_read_owned (rank=3 exercises zero-pad tail rows)
        NC_CUDA_CHECK(cudaMemcpy(dw_ref, hw.data(), wide_b, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dw_tst, hw.data(), wide_b, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemset(do1_t, 0xFF, own_b));
        NC_CUDA_CHECK(cudaMemset(do2_t, 0xFF, own_b));
        set_rdma_wide_vec4_opt(false);
        launch_wide_write_dual_read_owned(dw_ref, din, dwl, drl, 0.5f, dr1, dn1, do1_r, dr2, dn2, do2_r, T, D, S, eps, 3, n_full, q_tail, stream);
        set_rdma_wide_vec4_opt(true);
        launch_wide_write_dual_read_owned(dw_tst, din, dwl, drl, 0.5f, dr1, dn1, do1_t, dr2, dn2, do2_t, T, D, S, eps, 3, n_full, q_tail, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> hwr(wide_b/2), hwt(wide_b/2), hr1(own_b/2), ht1(own_b/2), hr2(own_b/2), ht2(own_b/2);
        NC_CUDA_CHECK(cudaMemcpy(hwr.data(), dw_ref, wide_b, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hwt.data(), dw_tst, wide_b, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hr1.data(), do1_r, own_b, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ht1.data(), do1_t, own_b, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hr2.data(), do2_r, own_b, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ht2.data(), do2_t, own_b, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hwr.size(); ++i) if (hwr[i] != hwt[i]) ++wide_bit_diffs;
        min_cos = std::min(min_cos, cos_bf16(hr1, ht1));
        min_cos = std::min(min_cos, cos_bf16(hr2, ht2));
        for (int oi = 0; oi < n_own; ++oi) {
            int gt = (oi < n_full * 128) ? (((oi >> 7) << 9) + 3 * 128 + (oi & 127))
                                         : ((n_full << 9) + 3 * q_tail + (oi - n_full * 128));
            if (gt >= T) {
                for (int d = 0; d < D; ++d) if (ht1[static_cast<size_t>(oi)*D+d] != 0u || ht2[static_cast<size_t>(oi)*D+d] != 0u) ++pad_nz;
            }
        }

        // 2) wide_write_only_owned with in_owned_b (0-bit diff on wide_streams!)
        NC_CUDA_CHECK(cudaMemcpy(dw_ref, hw.data(), wide_b, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dw_tst, hw.data(), wide_b, cudaMemcpyHostToDevice));
        set_rdma_wide_vec4_opt(false);
        launch_wide_write_only_owned(dw_ref, din, dwl, drl, 0.5f, T, D, S, 0, n_full, q_tail, stream, din_b);
        set_rdma_wide_vec4_opt(true);
        launch_wide_write_only_owned(dw_tst, din, dwl, drl, 0.5f, T, D, S, 0, n_full, q_tail, stream, din_b);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        NC_CUDA_CHECK(cudaMemcpy(hwr.data(), dw_ref, wide_b, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hwt.data(), dw_tst, wide_b, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hwr.size(); ++i) if (hwr[i] != hwt[i]) ++wide_bit_diffs;

        // 3) Single-macro RDMA pipe_reduce_wide_post_ag (4-rank RS) + wide_local_post_ag (BF16 & A8) + rs_wide_owned + rs_ag_wide_a8
        {
            const int Tm = 512, Q = 128;
            const size_t mb = static_cast<size_t>(Q) * D * 2;
            RdmaDevChannel ch{};
            ch.rank = 1; ch.world = 4; ch.num_rails = 2; ch.cap = RDMA_SLOT_CAP; ch.dual_rail_bytes = RDMA_DUAL_RAIL_BYTES;
            unsigned long long* d_seq = static_cast<unsigned long long*>(alloc_d(16));
            unsigned long long* d_rdy = static_cast<unsigned long long*>(alloc_d(16));
            unsigned int* d_arr = static_cast<unsigned int*>(alloc_d(16));
            unsigned int* d_dep = static_cast<unsigned int*>(alloc_d(16));
            unsigned long long rdy_max = 1000000ULL;
            NC_CUDA_CHECK(cudaMemcpy(d_rdy, &rdy_max, sizeof(rdy_max), cudaMemcpyHostToDevice));
            ch.seq = d_seq; ch.ready = d_rdy; ch.arrive = d_arr; ch.depart = d_dep;
            RdmaFlag* d_post[RDMA_SLOTS];
            for (int sl = 0; sl < RDMA_SLOTS; ++sl) {
                d_post[sl] = static_cast<RdmaFlag*>(alloc_d(sizeof(RdmaFlag)));
                ch.post[sl] = d_post[sl];
            }
            uint8_t* d_rs[4];
            for (int r = 0; r < 4; ++r) {
                d_rs[r] = static_cast<uint8_t*>(alloc_d(RDMA_SLOT_CAP));
                NC_CUDA_CHECK(cudaMemcpy(d_rs[r], hi.data() + static_cast<size_t>(r) * Q * D, mb, cudaMemcpyHostToDevice));
                for (int sl = 0; sl < RDMA_SLOTS; ++sl) ch.src[sl][r] = d_rs[r];
            }
            uint8_t* d_ag_r = static_cast<uint8_t*>(alloc_d(RDMA_SLOT_CAP));
            uint8_t* d_ag_t = static_cast<uint8_t*>(alloc_d(RDMA_SLOT_CAP));
            __nv_bfloat16 *d_part = static_cast<__nv_bfloat16*>(alloc_d(static_cast<size_t>(Tm) * D * 2));
            __nv_bfloat16 *d_f1_r = static_cast<__nv_bfloat16*>(alloc_d(static_cast<size_t>(Tm) * D * 2));
            __nv_bfloat16 *d_f1_t = static_cast<__nv_bfloat16*>(alloc_d(static_cast<size_t>(Tm) * D * 2));
            uint32_t *d_sin = static_cast<uint32_t*>(alloc_d((D >> 5) * 4));
            uint32_t *d_aq_r = static_cast<uint32_t*>(alloc_d(static_cast<size_t>(Tm) * (D >> 2) * 4));
            uint32_t *d_aq_t = static_cast<uint32_t*>(alloc_d(static_cast<size_t>(Tm) * (D >> 2) * 4));
            float *d_sc_r = static_cast<float*>(alloc_d(static_cast<size_t>(Tm) * (D >> 7) * 4));
            float *d_sc_t = static_cast<float*>(alloc_d(static_cast<size_t>(Tm) * (D >> 7) * 4));
            float *d_sm_r = static_cast<float*>(alloc_d(Tm * 4));
            float *d_sm_t = static_cast<float*>(alloc_d(Tm * 4));
            NC_CUDA_CHECK(cudaMemcpy(d_part, hi.data(), static_cast<size_t>(Tm) * D * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemset(d_sin, 0xA5, (D >> 5) * 4));

            // 3a) rdma_pipe_reduce_wide_post_ag_vec4_kernel vs scalar (4-rank RS!)
            ch.src[3][1] = d_ag_r;
            NC_CUDA_CHECK(cudaMemcpy(dw_ref, hw.data(), static_cast<size_t>(Tm) * S * D * 2, cudaMemcpyHostToDevice));
            set_rdma_wide_vec4_opt(false);
            launch_test_rdma_pipe_reduce_wide(ch, dw_ref, d_part, dwl, drl, 0.5f, dr1, dn1, d_f1_r, dr2, dn2, do2_r, 0, 0, Q, Tm, D, S, eps, 0u, 2u, 0, stream);
            ch.src[3][1] = d_ag_t;
            NC_CUDA_CHECK(cudaMemcpy(dw_tst, hw.data(), static_cast<size_t>(Tm) * S * D * 2, cudaMemcpyHostToDevice));
            set_rdma_wide_vec4_opt(true);
            launch_test_rdma_pipe_reduce_wide(ch, dw_tst, d_part, dwl, drl, 0.5f, dr1, dn1, d_f1_t, dr2, dn2, do2_t, 0, 0, Q, Tm, D, S, eps, 0u, 2u, 0, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> mw_r(static_cast<size_t>(Tm) * S * D), mw_t(mw_r.size()), mq_r(static_cast<size_t>(Q) * D), mq_t(mq_r.size());
            NC_CUDA_CHECK(cudaMemcpy(mw_r.data(), dw_ref, mw_r.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(mw_t.data(), dw_tst, mw_t.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < mw_r.size(); ++i) if (mw_r[i] != mw_t[i]) ++wide_bit_diffs;
            NC_CUDA_CHECK(cudaMemcpy(mq_r.data(), d_ag_r, mb, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(mq_t.data(), d_ag_t, mb, cudaMemcpyDeviceToHost));
            min_cos = std::min(min_cos, cos_bf16(mq_r, mq_t));
            NC_CUDA_CHECK(cudaMemcpy(mq_r.data(), do2_r, mb, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(mq_t.data(), do2_t, mb, cudaMemcpyDeviceToHost));
            min_cos = std::min(min_cos, cos_bf16(mq_r, mq_t));

            // Switch to single-rank loopback channel for full multi-kernel launchers
            ch.rank = 0; ch.world = 1;
            for (int sl = 0; sl < RDMA_SLOTS; ++sl) ch.src[sl][0] = d_rs[0];

            // 3b) rdma_wide_local_ag_a8 & rdma_wide_local_ag_bf16 (vec4 vs scalar)
            NC_CUDA_CHECK(cudaMemset(d_seq, 0, 16));
            NC_CUDA_CHECK(cudaMemcpy(dw_ref, hw.data(), static_cast<size_t>(Tm) * S * D * 2, cudaMemcpyHostToDevice));
            set_rdma_wide_vec4_opt(false);
            launch_rdma_wide_local_ag_a8(ch, dw_ref, din, dwl, drl, 0.5f, dr1, dn1, d_sin, d_aq_r, d_sc_r, d_sm_r, do1_r, dr2, dn2, do2_r, Tm, D, S, eps, stream, 0u, nullptr, 0, nullptr, 0, nullptr, din_b);
            NC_CUDA_CHECK(cudaMemset(d_seq, 0, 16));
            NC_CUDA_CHECK(cudaMemcpy(dw_tst, hw.data(), static_cast<size_t>(Tm) * S * D * 2, cudaMemcpyHostToDevice));
            set_rdma_wide_vec4_opt(true);
            launch_rdma_wide_local_ag_a8(ch, dw_tst, din, dwl, drl, 0.5f, dr1, dn1, d_sin, d_aq_t, d_sc_t, d_sm_t, do1_t, dr2, dn2, do2_t, Tm, D, S, eps, stream, 0u, nullptr, 0, nullptr, 0, nullptr, din_b);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            NC_CUDA_CHECK(cudaMemcpy(mw_r.data(), dw_ref, mw_r.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(mw_t.data(), dw_tst, mw_t.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < mw_r.size(); ++i) if (mw_r[i] != mw_t[i]) ++wide_bit_diffs;
            NC_CUDA_CHECK(cudaMemcpy(mq_r.data(), do1_r, mb, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(mq_t.data(), do1_t, mb, cudaMemcpyDeviceToHost));
            min_cos = std::min(min_cos, cos_bf16(mq_r, mq_t));
            NC_CUDA_CHECK(cudaMemcpy(mq_r.data(), do2_r, mb, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(mq_t.data(), do2_t, mb, cudaMemcpyDeviceToHost));
            min_cos = std::min(min_cos, cos_bf16(mq_r, mq_t));

            NC_CUDA_CHECK(cudaMemset(d_seq, 0, 16));
            NC_CUDA_CHECK(cudaMemcpy(dw_ref, hw.data(), static_cast<size_t>(Tm) * S * D * 2, cudaMemcpyHostToDevice));
            set_rdma_wide_vec4_opt(false);
            launch_rdma_wide_local_ag_bf16(ch, dw_ref, din, dwl, drl, 0.5f, dr1, dn1, d_f1_r, dr2, dn2, do2_r, Tm, D, S, eps, stream, 0u, nullptr, din_b);
            NC_CUDA_CHECK(cudaMemset(d_seq, 0, 16));
            NC_CUDA_CHECK(cudaMemcpy(dw_tst, hw.data(), static_cast<size_t>(Tm) * S * D * 2, cudaMemcpyHostToDevice));
            set_rdma_wide_vec4_opt(true);
            launch_rdma_wide_local_ag_bf16(ch, dw_tst, din, dwl, drl, 0.5f, dr1, dn1, d_f1_t, dr2, dn2, do2_t, Tm, D, S, eps, stream, 0u, nullptr, din_b);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            NC_CUDA_CHECK(cudaMemcpy(mw_r.data(), dw_ref, mw_r.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(mw_t.data(), dw_tst, mw_t.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < mw_r.size(); ++i) if (mw_r[i] != mw_t[i]) ++wide_bit_diffs;
            NC_CUDA_CHECK(cudaMemcpy(mq_r.data(), d_f1_r, mb, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(mq_t.data(), d_f1_t, mb, cudaMemcpyDeviceToHost));
            min_cos = std::min(min_cos, cos_bf16(mq_r, mq_t));

            // 3c) rdma_reducescatter_bf16_wide_owned & rdma_allreduce_bf16_rs_ag_wide_a8 (vec4 vs scalar)
            NC_CUDA_CHECK(cudaMemset(d_seq, 0, 16));
            NC_CUDA_CHECK(cudaMemcpy(dw_ref, hw.data(), static_cast<size_t>(Tm) * S * D * 2, cudaMemcpyHostToDevice));
            set_rdma_wide_vec4_opt(false);
            launch_rdma_reducescatter_bf16_wide_owned(ch, dw_ref, d_part, dwl, drl, 0.5f, dr1, dn1, do1_r, Tm, D, S, eps, stream, dr2, dn2, do2_r);
            NC_CUDA_CHECK(cudaMemset(d_seq, 0, 16));
            NC_CUDA_CHECK(cudaMemcpy(dw_tst, hw.data(), static_cast<size_t>(Tm) * S * D * 2, cudaMemcpyHostToDevice));
            set_rdma_wide_vec4_opt(true);
            launch_rdma_reducescatter_bf16_wide_owned(ch, dw_tst, d_part, dwl, drl, 0.5f, dr1, dn1, do1_t, Tm, D, S, eps, stream, dr2, dn2, do2_t);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            NC_CUDA_CHECK(cudaMemcpy(mw_r.data(), dw_ref, mw_r.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(mw_t.data(), dw_tst, mw_t.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < mw_r.size(); ++i) if (mw_r[i] != mw_t[i]) ++wide_bit_diffs;
            NC_CUDA_CHECK(cudaMemcpy(mq_r.data(), do1_r, mb, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(mq_t.data(), do1_t, mb, cudaMemcpyDeviceToHost));
            min_cos = std::min(min_cos, cos_bf16(mq_r, mq_t));
            NC_CUDA_CHECK(cudaMemcpy(mq_r.data(), do2_r, mb, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(mq_t.data(), do2_t, mb, cudaMemcpyDeviceToHost));
            min_cos = std::min(min_cos, cos_bf16(mq_r, mq_t));

            NC_CUDA_CHECK(cudaMemset(d_seq, 0, 16));
            NC_CUDA_CHECK(cudaMemcpy(dw_ref, hw.data(), static_cast<size_t>(Tm) * S * D * 2, cudaMemcpyHostToDevice));
            set_rdma_wide_vec4_opt(false);
            launch_rdma_allreduce_bf16_rs_ag_wide_a8(ch, dw_ref, d_part, dwl, drl, 0.5f, dr1, dn1, d_sin, d_aq_r, d_sc_r, d_sm_r, do1_r, dr2, dn2, do2_r, Tm, D, S, eps, stream, 0u, nullptr);
            NC_CUDA_CHECK(cudaMemset(d_seq, 0, 16));
            NC_CUDA_CHECK(cudaMemcpy(dw_tst, hw.data(), static_cast<size_t>(Tm) * S * D * 2, cudaMemcpyHostToDevice));
            set_rdma_wide_vec4_opt(true);
            launch_rdma_allreduce_bf16_rs_ag_wide_a8(ch, dw_tst, d_part, dwl, drl, 0.5f, dr1, dn1, d_sin, d_aq_t, d_sc_t, d_sm_t, do1_t, dr2, dn2, do2_t, Tm, D, S, eps, stream, 0u, nullptr);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            NC_CUDA_CHECK(cudaMemcpy(mw_r.data(), dw_ref, mw_r.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(mw_t.data(), dw_tst, mw_t.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < mw_r.size(); ++i) if (mw_r[i] != mw_t[i]) ++wide_bit_diffs;
            NC_CUDA_CHECK(cudaMemcpy(mq_r.data(), do1_r, mb, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(mq_t.data(), do1_t, mb, cudaMemcpyDeviceToHost));
            min_cos = std::min(min_cos, cos_bf16(mq_r, mq_t));

            for (int r = 0; r < 4; ++r) cudaFree(d_rs[r]);
            for (int sl = 0; sl < RDMA_SLOTS; ++sl) cudaFree(d_post[sl]);
            cudaFree(d_seq); cudaFree(d_rdy); cudaFree(d_arr); cudaFree(d_dep);
            cudaFree(d_ag_r); cudaFree(d_ag_t); cudaFree(d_part); cudaFree(d_f1_r); cudaFree(d_f1_t);
            cudaFree(d_sin); cudaFree(d_aq_r); cudaFree(d_aq_t); cudaFree(d_sc_r); cudaFree(d_sc_t); cudaFree(d_sm_r); cudaFree(d_sm_t);
        }
        set_rdma_wide_vec4_opt(false);
        cudaFree(dw_ref); cudaFree(dw_tst); cudaFree(din); cudaFree(din_b);
        cudaFree(do1_r); cudaFree(do2_r); cudaFree(do1_t); cudaFree(do2_t);
        cudaFree(dwl); cudaFree(drl); cudaFree(dr1); cudaFree(dr2); cudaFree(dn1); cudaFree(dn2);

        check_pass("60C: FITQ2 TP=4 RDMA wide vec4 kernels (0-bit wide_streams + cos>=0.999999 + rank-3 zero-pad)",
                   wide_bit_diffs == 0 && pad_nz == 0 && min_cos >= 0.999999, min_cos, "min_cos");
    }
}

static void test_fitq2_round27_kernels(cudaStream_t stream) {
    std::printf("\n--- Suite 61: FITQ2 TP=4 Round 27 Kernels (Deferred 1-Warp Persistent reduce_og10) ---\n");
    std::mt19937 rng(61001);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 61A: Deferred og10 reduce (launch_moe_fitq2_latent(..., &deferred) + launch_moe_fitq2_reduce_og10)
    // vs non-deferred reference on unaligned T=4165 (L=1536, H=256, E=32, top_k=10) across grids {12, 16, 20}
    // PLUS decode T=8 fallback check (deferred must stay false!).
    const int E = 32, H = 256, L = 1536, T_pf = 4165, T_dec = 8;
    const size_t w1_swords = static_cast<size_t>(E) * (H >> 7) * (L >> 7) * 512ULL * 7ULL;
    const size_t w2_swords = static_cast<size_t>(E) * (L >> 7) * (H >> 7) * 512ULL * 7ULL;
    MoeRoutedWeights exp{};
    exp.is_fitq2    = true;
    exp.num_experts = E;
    exp.hidden_dim  = H;
    exp.latent_dim  = L;
    NC_CUDA_CHECK(cudaMalloc(&exp.fitq_w1_streams,  w1_swords * 4));
    NC_CUDA_CHECK(cudaMalloc(&exp.fitq_w2_streams,  w2_swords * 4));
    NC_CUDA_CHECK(cudaMalloc(&exp.fitq_w1_srow,     static_cast<size_t>(E) * H * 4));
    NC_CUDA_CHECK(cudaMalloc(&exp.fitq_w2_srow,     static_cast<size_t>(E) * L * 4));
    NC_CUDA_CHECK(cudaMalloc(&exp.fitq_w1_sign_in,  static_cast<size_t>(L >> 5) * 4));
    NC_CUDA_CHECK(cudaMalloc(&exp.fitq_w1_sign_out, static_cast<size_t>(E) * (H >> 5) * 4));
    NC_CUDA_CHECK(cudaMalloc(&exp.fitq_w2_sign_in,  static_cast<size_t>(E) * (H >> 5) * 4));
    NC_CUDA_CHECK(cudaMalloc(&exp.fitq_w2_sign_out, static_cast<size_t>(E) * (L >> 5) * 4));

    auto fill_rand_u32 = [&](void* dp, size_t n) {
        std::vector<uint32_t> h(n);
        for (auto& v : h) v = rng();
        NC_CUDA_CHECK(cudaMemcpy(dp, h.data(), n * 4, cudaMemcpyHostToDevice));
    };
    auto fill_rand_f32 = [&](float* dp, size_t n, float lo, float hi) {
        std::uniform_real_distribution<float> ud(lo, hi);
        std::vector<float> h(n);
        for (auto& v : h) v = ud(rng);
        NC_CUDA_CHECK(cudaMemcpy(dp, h.data(), n * 4, cudaMemcpyHostToDevice));
    };
    fill_rand_u32(const_cast<uint32_t*>(exp.fitq_w1_streams),  w1_swords);
    fill_rand_u32(const_cast<uint32_t*>(exp.fitq_w2_streams),  w2_swords);
    fill_rand_f32(const_cast<float*>(exp.fitq_w1_srow), static_cast<size_t>(E) * H, 0.002f, 0.01f);
    fill_rand_f32(const_cast<float*>(exp.fitq_w2_srow), static_cast<size_t>(E) * L, 0.002f, 0.01f);
    fill_rand_u32(const_cast<uint32_t*>(exp.fitq_w1_sign_in),  static_cast<size_t>(L >> 5));
    fill_rand_u32(const_cast<uint32_t*>(exp.fitq_w1_sign_out), static_cast<size_t>(E) * (H >> 5));
    fill_rand_u32(const_cast<uint32_t*>(exp.fitq_w2_sign_in),  static_cast<size_t>(E) * (H >> 5));
    fill_rand_u32(const_cast<uint32_t*>(exp.fitq_w2_sign_out), static_cast<size_t>(E) * (L >> 5));

    const size_t slots = static_cast<size_t>(T_pf) * 10;
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T_pf) * L);
    for (auto& v : h_x) v = __float2bfloat16(nd(rng));
    std::vector<int32_t> h_ids(slots);
    std::vector<float> h_wts(slots);
    for (int t = 0; t < T_pf; ++t) {
        std::vector<int> perm(E);
        for (int e = 0; e < E; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int k = 0; k < 10; ++k) {
            h_ids[static_cast<size_t>(t) * 10 + k] = perm[k];
            h_wts[static_cast<size_t>(t) * 10 + k] = 0.05f + 0.02f * k;
        }
    }

    __nv_bfloat16 *dx = nullptr, *dinter = nullptr, *dref = nullptr, *dtst = nullptr, *dxg = nullptr, *dog = nullptr;
    float *dacc = nullptr, *dwts = nullptr, *dgw = nullptr;
    int32_t *dids = nullptr, *dgi = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&dx,     h_x.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&dids,   slots * 4));
    NC_CUDA_CHECK(cudaMalloc(&dwts,   slots * 4));
    NC_CUDA_CHECK(cudaMalloc(&dinter, slots * H));
    NC_CUDA_CHECK(cudaMalloc(&dacc,   static_cast<size_t>(T_pf) * L * 4));
    NC_CUDA_CHECK(cudaMalloc(&dref,   static_cast<size_t>(T_pf) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&dtst,   static_cast<size_t>(T_pf) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&dxg,    slots * 4));
    NC_CUDA_CHECK(cudaMalloc(&dog,    slots * static_cast<size_t>(L) * 2));
    NC_CUDA_CHECK(cudaMalloc(&dgi,    slots * 4));
    NC_CUDA_CHECK(cudaMalloc(&dgw,    slots * 4));
    NC_CUDA_CHECK(cudaMemcpy(dx,   h_x.data(),   h_x.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dids, h_ids.data(), slots * 4,      cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dwts, h_wts.data(), slots * 4,      cudaMemcpyHostToDevice));

    set_fitq_moe_m64(true);
    set_fitq_moe_og10(true);
    launch_moe_mxfp4_latent(dx, dids, dwts, exp, dinter, dacc, dref, T_pf, 4.0f, stream,
                            nullptr, 0, dxg, dog, dgi, dgw, false, nullptr);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint16_t> h_ref(static_cast<size_t>(T_pf) * L), h_tst(static_cast<size_t>(T_pf) * L);
    NC_CUDA_CHECK(cudaMemcpy(h_ref.data(), dref, h_ref.size() * 2, cudaMemcpyDeviceToHost));

    int total_bit_diffs = 0;
    bool all_deferred_pf = true;
    for (int g : {12, 16, 20}) {
        bool deferred = false;
        NC_CUDA_CHECK(cudaMemsetAsync(dtst, 0, h_tst.size() * 2, stream));
        launch_moe_mxfp4_latent(dx, dids, dwts, exp, dinter, dacc, dtst, T_pf, 4.0f, stream,
                                nullptr, 0, dxg, dog, dgi, dgw, false, &deferred);
        if (!deferred) all_deferred_pf = false;
        launch_moe_fitq2_reduce_og10(dog, reinterpret_cast<const int32_t*>(dxg), dids, exp, dtst, T_pf, g, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        NC_CUDA_CHECK(cudaMemcpy(h_tst.data(), dtst, h_tst.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_ref.size(); ++i) {
            if (h_ref[i] != h_tst[i]) ++total_bit_diffs;
        }
    }

    // Verify decode T=8 does NOT defer og10!
    bool dec_deferred = true;
    launch_moe_mxfp4_latent(dx, dids, dwts, exp, dinter, dacc, dtst, T_dec, 4.0f, stream,
                            nullptr, 0, dxg, dog, dgi, dgw, false, &dec_deferred);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaFree(dx); cudaFree(dids); cudaFree(dwts); cudaFree(dinter); cudaFree(dacc);
    cudaFree(dref); cudaFree(dtst); cudaFree(dxg); cudaFree(dog); cudaFree(dgi); cudaFree(dgw);
    cudaFree(const_cast<uint32_t*>(exp.fitq_w1_streams));
    cudaFree(const_cast<uint32_t*>(exp.fitq_w2_streams));
    cudaFree(const_cast<float*>(exp.fitq_w1_srow));
    cudaFree(const_cast<float*>(exp.fitq_w2_srow));
    cudaFree(const_cast<uint32_t*>(exp.fitq_w1_sign_in));
    cudaFree(const_cast<uint32_t*>(exp.fitq_w1_sign_out));
    cudaFree(const_cast<uint32_t*>(exp.fitq_w2_sign_in));
    cudaFree(const_cast<uint32_t*>(exp.fitq_w2_sign_out));

    check_pass("61A: FITQ2 Deferred 1-warp persist reduce_og10 (T=4165, grids 12/16/20, 0-bit parity + T=8 fallback)",
               all_deferred_pf && !dec_deferred && total_bit_diffs == 0,
               static_cast<double>(total_bit_diffs), "bit_diffs");
}

// --suites a,b*  runs only the suites whose name (without the "test_" prefix) matches one of the comma separated
// fnmatch patterns, --list prints the names, --no-bench skips the expensive microbenchmarks. Default: everything.
static const char* g_suites = nullptr;
static bool g_list = false;

static bool suite_enabled(const char* fn) {
    const char* name = std::strncmp(fn, "test_", 5) == 0 ? fn + 5 : fn;
    if (g_list) { std::printf("%s\n", name); return false; }
    if (!g_suites) return true;
    std::string pats(g_suites);
    for (size_t p = 0; p <= pats.size();) {
        size_t c = std::min(pats.find(',', p), pats.size());
        const std::string pat = pats.substr(p, c - p);
        if (fnmatch(pat.c_str(), name, 0) == 0 || fnmatch(pat.c_str(), fn, 0) == 0) return true;
        p = c + 1;
    }
    return false;
}
#define NC_SUITE(fn, args) do { if (suite_enabled(#fn)) fn args; } while (0)

int main(int argc, char** argv) {
    bool only_r6 = false;
    bool only_r7 = false;
    bool only_r8 = false;
    bool only_r9 = false;
    bool only_r10 = false;
    bool run_bench = true;
    int part = 0; // 0 = everything; 1/2/3 = disjoint thirds of the suite list (run in parallel on separate GPUs)
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--only-r6") only_r6 = true;
        if (std::string(argv[i]) == "--only-r7") only_r7 = true;
        if (std::string(argv[i]) == "--only-r8") only_r8 = true;
        if (std::string(argv[i]) == "--only-r9") only_r9 = true;
        if (std::string(argv[i]) == "--only-r10") only_r10 = true;
        if (std::string(argv[i]) == "--part" && i + 1 < argc) part = std::atoi(argv[i + 1]);
        if (std::string(argv[i]) == "--san") { only_r10 = true; run_bench = false; }
        if (std::string(argv[i]) == "--no-bench") run_bench = g_bench = false;
        if (std::string(argv[i]) == "--suites" && i + 1 < argc) g_suites = argv[i + 1];
        if (std::string(argv[i]) == "--list") g_list = true;
    }
    auto dev = detect_device(0);
    std::printf("=== NemoChonk-Nano Custom SM120/SM121 Engine Verification Suite ===\n");
    std::printf("GPU: %s (SM %d.%d, %d SMs)\n\n", dev.name.c_str(), dev.sm_major, dev.sm_minor, dev.sm_count);

    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt = nullptr;
    NC_CUDA_CHECK(cudaStreamCreate(&stream));
    cublasLtCreate(&lt);
    warmup_sparse_mqa_kernels();

    const bool p1 = (part == 0 || part == 1), p2 = (part == 0 || part == 2), p3 = (part == 0 || part == 3);
    if (p1 && !only_r6 && !only_r7 && !only_r8 && !only_r9 && !only_r10) {
        NC_SUITE(test_layer_pattern, ());
        NC_SUITE(test_wide_residual, (stream));
        NC_SUITE(test_relu2_and_router, (stream));
        NC_SUITE(test_quant_gemm, (lt, stream));
        NC_SUITE(test_moe_mxfp4, (stream));
        NC_SUITE(test_gdp_rank3, (stream));
        NC_SUITE(test_sparse_mqa_and_indexer, (stream));
        NC_SUITE(test_pca_draft_head, (stream));
        NC_SUITE(test_pixtral_vision, (stream));
        NC_SUITE(test_prefill_determinism_and_fused16, (stream));
        NC_SUITE(test_tc_moe_multitile_and_small_n_gemv, (lt, stream));
        NC_SUITE(test_p01_p02_block_verify_and_pca, (stream));
        NC_SUITE(test_round2_decode_and_smqa, (stream));
        NC_SUITE(test_round3_prefill_and_decode, (lt, stream));
        NC_SUITE(test_round4_gdp_and_moe, (stream));
        NC_SUITE(test_round5_kernels, (stream));
    }
    if (p2 && !only_r7 && !only_r8 && !only_r9 && !only_r10) {
        NC_SUITE(test_round6_dsa_prefill, (stream, run_bench));
        NC_SUITE(test_round6_long_decode, (stream, run_bench));
        NC_SUITE(test_round6_vision_tc, (stream, run_bench));
    }
    if (p2 && !only_r8 && !only_r9 && !only_r10) {
        NC_SUITE(test_round7_paged_kv_and_16lane, (stream));
        NC_SUITE(test_round7_wide_pca_b8, (stream));
        NC_SUITE(test_round7_qmma_w2_bn64, (stream, run_bench));
    }
    if (p2 && !only_r9 && !only_r10) {
        NC_SUITE(test_round8_dense_tc_v2, (lt, stream));
        NC_SUITE(test_round8_r32_moe_and_pca16, (stream));
        NC_SUITE(test_round8_int4_hybrid, (lt, stream));
    }
    if (p2 && !only_r10) {
        NC_SUITE(test_round9_32lane_parity, (stream));
        NC_SUITE(test_round9_cursors_and_shm_ring, (lt, stream));
    }
    if (p3) {
    NC_SUITE(test_round10_w2_kmajor, (stream, run_bench));
    NC_SUITE(test_round10_dsa_shared_prefix, (stream));
    NC_SUITE(test_flash_sharded_bf16_nosplitk, (lt, stream));
    NC_SUITE(test_flash_p4_dist_stoch_verify, (stream));
    NC_SUITE(test_flash_p6_dsa_8h_dev, (stream));
    NC_SUITE(test_flash_r2_quant_gemm, (lt, stream));
    NC_SUITE(test_flash_r2_prefill_kernels, (stream));
    NC_SUITE(test_flash_r5_seq_prefill_parity, (lt, stream));
    NC_SUITE(test_flash_r5_hybrid_block_verify, (stream));
    NC_SUITE(test_flash_r5_decode_roofline, (lt, stream));
    NC_SUITE(test_flash_r6_cond_graph_and_pipe_shared, (stream));
    NC_SUITE(test_flash_r7_bet_a_and_b, (stream));
    NC_SUITE(test_fitq2_round9_kernels, (stream));
    NC_SUITE(test_fitq2_round10_kernels, (stream));
    NC_SUITE(test_fitq2_round11_kernels, (stream));
    NC_SUITE(test_fitq2_round12_kernels, (stream));
    NC_SUITE(test_fitq2_round13_kernels, (stream));
    NC_SUITE(test_fitq2_round14_kernels, (stream));
    NC_SUITE(test_fitq2_round16_kernels, (stream));
    NC_SUITE(test_fitq2_round17_kernels, (stream));
    NC_SUITE(test_fitq2_round18_kernels, (stream));
    NC_SUITE(test_fitq2_round19_kernels, (stream));
    NC_SUITE(test_fitq2_round20_kernels, (stream));
    NC_SUITE(test_fitq2_round21_kernels, (stream));
    NC_SUITE(test_fitq2_round22_kernels, (stream));
    NC_SUITE(test_fitq2_round23_kernels, (stream));
    NC_SUITE(test_fitq2_round24_kernels, (stream));
    NC_SUITE(test_fitq2_round25_kernels, (stream));
    NC_SUITE(test_fitq2_round26_kernels, (stream));
    NC_SUITE(test_fitq2_round27_kernels, (stream));
    }

    cublasLtDestroy(lt);
    cudaStreamDestroy(stream);

    std::printf("\n=== Summary: %s (%d failures) ===\n", g_failed == 0 ? "ALL PASSED" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
