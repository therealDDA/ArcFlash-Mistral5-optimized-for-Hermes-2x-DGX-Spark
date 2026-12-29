// Exact 262,144-Vocab KL-Distilled Rank-R BF16 MTP Hidden Adapter Trainer for NemoChonk-Flash-422B
//
// Architecture (100% strictly lossless — feeds ONLY the draft LM head; raw h_d still feeds MTP d+1):
//   u_d     = A @ h_d + C @ h_anchor + b_d          (R-dim)
//   z_d     = SiLU(u_d)                             (R-dim)
//   h_hat_d = alpha_d * h_d + beta_d + g_d * (B @ z_d)   (D-dim, D=5632)
//
// Trains with EXACT full-vocabulary KL(p_T(W h_trunk / T) || q(W h_hat / T_d)) via cuBLAS BF16/FP32 TC
// and evaluates exact held-out 1 - TV(p_T, q_hat) (matching deployed draft_temp_scale & min_p)!
//
// [AF:MTP_ADAPTER] --model-dir may be the FITQ2 checkpoint: its FQ6 output head is decoded to BF16 on the host (include/af_fq6_head.h). A raw
// BF16 "output.weight" is used when there is none. --train and --val are parts of a file that the engine wrote with AF_MTP_TRACE_OUT. [/AF]
//
// Build:
//   nvcc -O3 -std=c++17 -Iinclude -gencode arch=compute_121a,code=sm_121a scripts/train_mtp_adapter.cu -lcublas -lpthread -o build/train_mtp_adapter

// Modified for ArcFlash (2026), see NOTICE.

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "af_fq6_head.h"    // [AF:MTP_ADAPTER]
#include "af_mtp_adapter.h" // [/AF]

#define CHECK_CUDA(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

#define CHECK_CUBLAS(x) do { \
    cublasStatus_t s = (x); \
    if (s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)s); \
        exit(1); \
    } \
} while (0)

static constexpr int D_DIM = 5632;
static constexpr int MAX_D = 4;

struct TraceRec {
    uint16_t depth;
    uint16_t accepted;
    float    temp;
    __nv_bfloat16 h_anc[D_DIM];
    __nv_bfloat16 h_mtp[D_DIM];
    __nv_bfloat16 h_trk[D_DIM];
};
static_assert(sizeof(TraceRec) == 8 + 3 * D_DIM * 2, "TraceRec layout mismatch");
// [AF:MTP_ADAPTER] what the engine writes
static_assert(sizeof(TraceRec) == sizeof(nc::AfMtpTraceRec) && offsetof(TraceRec, accepted) == offsetof(nc::AfMtpTraceRec, accepted) &&
              offsetof(TraceRec, temp) == offsetof(nc::AfMtpTraceRec, temp) && offsetof(TraceRec, h_anc) == offsetof(nc::AfMtpTraceRec, h_anc) &&
              offsetof(TraceRec, h_mtp) == offsetof(nc::AfMtpTraceRec, h_mtp) && offsetof(TraceRec, h_trk) == offsetof(nc::AfMtpTraceRec, h_trk),
              "TraceRec differs from include/af_mtp_adapter.h");
// [/AF]

// ---------- CUDA Kernels ----------

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(in[i]);
}

// u[m, r] += b[depth[m], r]; z[m, r] = silu(u[m, r])
__global__ void add_bias_silu_kernel(
    float* __restrict__ u,
    float* __restrict__ z,
    const float* __restrict__ b_depth,
    const int* __restrict__ depths,
    int M, int R)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * R) return;
    int m = idx / R;
    int r = idx - m * R;
    int d = depths[m];
    float v = u[idx] + b_depth[d * R + r];
    u[idx] = v;
    float sig = 1.0f / (1.0f + expf(-v));
    z[idx] = v * sig;
}

// h_hat_f32[m, j] = alpha[d, j] * h_mtp[m, j] + beta[d, j] + g[d, j] * delta[m, j]
// Also emits h_hat_bf16[m, j] for fast cuBLAS BF16 LM-head GEMM!
__global__ void combine_residual_kernel(
    const float* __restrict__ h_mtp,
    const float* __restrict__ delta,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    const int* __restrict__ depths,
    __nv_bfloat16* __restrict__ h_hat_bf16,
    int M, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int j = idx - m * D;
    int d = depths[m];
    float v = alpha[d * D + j] * h_mtp[idx] + beta[d * D + j] + g[d * D + j] * delta[idx];
    h_hat_bf16[idx] = __float2bfloat16(v);
}

// Exact 262,144-vocab KL(p_T || q_hat) + TV overlap + exact dL/dZ_q kernel (1 CTA per sample m)
// Each CTA has 256 threads scanning V=262144 in 3 streaming passes (max -> sum -> grad+metrics).
__global__ void vocab_kl_tv_grad_kernel(
    const float* __restrict__ Z_t,       // [M, V]
    const float* __restrict__ Z_q,       // [M, V]
    const float* __restrict__ temps,     // [M] target T (0.7 or 1.0)
    float draft_temp_scale,              // e.g. 0.92f (or 1.0f)
    float draft_min_p,                   // e.g. 0.002f for eval TV (0.0f for pure KL)
    int M, int V,
    bool write_grad,
    __nv_bfloat16* __restrict__ dZ_q,    // [M, V] output gradient (when write_grad)
    float* __restrict__ out_kl,          // [M]
    float* __restrict__ out_tv_raw,      // [M] 1 - TV(p_T, q_raw)
    float* __restrict__ out_tv_minp)     // [M] 1 - TV(p_T, q_minp) (exact deployed acceptance!)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float s_val[8];
    __shared__ double s_dval[8];

    const float T_t = fmaxf(0.1f, temps[m]);
    const float inv_Tt = 1.0f / T_t;
    const float T_q = fmaxf(0.1f, T_t * draft_temp_scale);
    const float inv_Tq = 1.0f / T_q;

    const float* zt = Z_t + static_cast<size_t>(m) * V;
    const float* zq = Z_q + static_cast<size_t>(m) * V;

    // Pass 1: exact max(zt) and max(zq)
    float mt = -1e30f, mq = -1e30f;
    for (int v = tid; v < V; v += 256) {
        mt = fmaxf(mt, zt[v]);
        mq = fmaxf(mq, zq[v]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
        mq = fmaxf(mq, __shfl_xor_sync(0xffffffffu, mq, off));
    }
    if (lane == 0) s_val[warp] = mt;
    __syncthreads();
    if (tid == 0) {
        float r = s_val[0];
        for (int w = 1; w < 8; ++w) r = fmaxf(r, s_val[w]);
        s_val[0] = r;
    }
    __syncthreads();
    const float max_t = s_val[0];
    __syncthreads();
    if (lane == 0) s_val[warp] = mq;
    __syncthreads();
    if (tid == 0) {
        float r = s_val[0];
        for (int w = 1; w < 8; ++w) r = fmaxf(r, s_val[w]);
        s_val[0] = r;
    }
    __syncthreads();
    const float max_q = s_val[0];
    const float eff_mp_p2 = fabsf(draft_min_p);
    const float minp_cut = (eff_mp_p2 > 0.0f) ? (max_q + T_q * logf(eff_mp_p2)) : -1e30f;

    // Pass 2: Z_t sum, Z_q sum, Z_q_minp sum (FP64 for exact precision!)
    double sum_t = 0.0, sum_q = 0.0, sum_qm = 0.0;
    for (int v = tid; v < V; v += 256) {
        float vt = zt[v];
        float vq = zq[v];
        double et = exp(static_cast<double>((vt - max_t) * inv_Tt));
        double eq = exp(static_cast<double>((vq - max_q) * inv_Tq));
        sum_t += et;
        sum_q += eq;
        if (vq >= minp_cut) sum_qm += eq;
    }
    auto reduce_d = [&](double x) -> double {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
        if (lane == 0) s_dval[warp] = x;
        __syncthreads();
        if (tid == 0) {
            double r = 0.0;
            for (int w = 0; w < 8; ++w) r += s_dval[w];
            s_dval[0] = r;
        }
        __syncthreads();
        double res = s_dval[0];
        __syncthreads();
        return res;
    };
    const double inv_sum_t  = 1.0 / reduce_d(sum_t);
    const double inv_sum_q  = 1.0 / reduce_d(sum_q);
    const double inv_sum_qm = 1.0 / fmax(1e-30, reduce_d(sum_qm));
    const double log_sum_t  = -log(inv_sum_t);
    const double log_sum_q  = -log(inv_sum_q);

    // Pass 3: KL, TV_raw, TV_minp, and gradient (Forward KL OR Direct Smooth-TV!)
    double kl_acc = 0.0, tv_raw = 0.0, tv_mp = 0.0;
    const double grad_scale = 1.0 / (static_cast<double>(M) * static_cast<double>(T_q));
    __nv_bfloat16* dz = write_grad ? (dZ_q + static_cast<size_t>(m) * V) : nullptr;

    // If draft_min_p < 0, use direct Smooth-TV loss gradient (exact max 1 - TV(p, q)!):
    //   g_v = 0.5 * (q_v - p_v) / sqrt((q_v - p_v)^2 + eps^2)
    //   dL/dZ_q[v] = (q_v / (M * T_q)) * (g_v - sum_u q_u * g_u)
    const bool use_tv_loss = (draft_min_p < 0.0f);
    const float eff_minp = fabsf(draft_min_p);
    const float eff_cut  = (eff_minp > 0.0f) ? (max_q + T_q * logf(eff_minp)) : -1e30f;

    double q_dot_g = 0.0;
    if (write_grad && use_tv_loss) {
        for (int v = tid; v < V; v += 256) {
            double lt = static_cast<double>((zt[v] - max_t) * inv_Tt);
            double lq = static_cast<double>((zq[v] - max_q) * inv_Tq);
            double pt = exp(lt) * inv_sum_t;
            double pq = exp(lq) * inv_sum_q;
            double diff = pq - pt;
            double gv = 0.5 * diff / sqrt(diff * diff + 1e-8);
            q_dot_g += pq * gv;
        }
        q_dot_g = reduce_d(q_dot_g);
    }

    for (int v = tid; v < V; v += 256) {
        double lt = static_cast<double>((zt[v] - max_t) * inv_Tt);
        double lq = static_cast<double>((zq[v] - max_q) * inv_Tq);
        double pt = exp(lt) * inv_sum_t;
        double pq = exp(lq) * inv_sum_q;
        if (pt > 1e-18) {
            kl_acc += pt * ((lt - log_sum_t) - (lq - log_sum_q));
        }
        tv_raw += fmin(pt, pq);
        double pqm = (zq[v] >= eff_cut) ? (exp(lq) * inv_sum_qm) : 0.0;
        tv_mp += fmin(pt, pqm);
        if (write_grad) {
            if (use_tv_loss) {
                double diff = pq - pt;
                double gv = 0.5 * diff / sqrt(diff * diff + 1e-8);
                // Blend 0.85 smooth-TV + 0.15 KL so support stays well-conditioned!
                double g_tv = pq * (gv - q_dot_g);
                double g_kl = (pq - pt);
                dz[v] = __float2bfloat16(static_cast<float>((0.85 * g_tv + 0.15 * g_kl) * grad_scale));
            } else {
                dz[v] = __float2bfloat16(static_cast<float>((pq - pt) * grad_scale));
            }
        }
    }
    double kl_tot = reduce_d(kl_acc);
    double tr_tot = reduce_d(tv_raw);
    double tm_tot = reduce_d(tv_mp);
    if (tid == 0) {
        out_kl[m]      = static_cast<float>(kl_tot);
        out_tv_raw[m]  = static_cast<float>(tr_tot);
        out_tv_minp[m] = static_cast<float>(tm_tot);
    }
}

// Backward through residual combine:
//   h_hat = alpha[d]*h_mtp + beta[d] + g[d]*delta
//   -> d_delta[m,j] = d_hhat[m,j] * g[d,j]
//   -> atomicAdd into grad_alpha[d,j], grad_beta[d,j], grad_g[d,j]
__global__ void bwd_residual_kernel(
    const float* __restrict__ d_hhat,
    const float* __restrict__ h_mtp,
    const float* __restrict__ delta,
    const float* __restrict__ g,
    const int* __restrict__ depths,
    float* __restrict__ d_delta,
    float* __restrict__ grad_alpha,
    float* __restrict__ grad_beta,
    float* __restrict__ grad_g,
    int M, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int j = idx - m * D;
    int d = depths[m];
    float dh = d_hhat[idx];
    d_delta[idx] = dh * g[d * D + j];
    atomicAdd(&grad_alpha[d * D + j], dh * h_mtp[idx]);
    atomicAdd(&grad_beta[d * D + j],  dh);
    atomicAdd(&grad_g[d * D + j],     dh * delta[idx]);
}

// Backward through SiLU + depth bias:
//   z = u * sig(u); dz/du = sig(u) * (1 + u * (1 - sig(u)))
__global__ void bwd_silu_bias_kernel(
    const float* __restrict__ d_z,
    const float* __restrict__ u,
    const int* __restrict__ depths,
    float* __restrict__ d_u,
    float* __restrict__ grad_b,
    int M, int R)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * R) return;
    int m = idx / R;
    int r = idx - m * R;
    int d = depths[m];
    float uv  = u[idx];
    float sig = 1.0f / (1.0f + expf(-uv));
    float du  = d_z[idx] * (sig * (1.0f + uv * (1.0f - sig)));
    d_u[idx]  = du;
    atomicAdd(&grad_b[d * R + r], du);
}

__global__ void adamw_step_kernel(
    float* __restrict__ w,
    float* __restrict__ m1,
    float* __restrict__ m2,
    const float* __restrict__ grad,
    size_t n,
    float lr, float wd, float beta1, float beta2, float bc1, float bc2, float eps,
    float w_anchor) // 1.0f for alpha/g so weight decay pulls toward identity, 0.0f otherwise!
{
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad[i];
    // Clip elementwise extreme grads for rock-solid stability
    g = fminf(fmaxf(g, -5.0f), 5.0f);
    float m = beta1 * m1[i] + (1.0f - beta1) * g;
    float v = beta2 * m2[i] + (1.0f - beta2) * g * g;
    m1[i] = m;
    m2[i] = v;
    float mh = m / bc1;
    float vh = v / bc2;
    float wi = w[i];
    wi -= lr * (mh / (sqrtf(vh) + eps) + wd * (wi - w_anchor));
    w[i] = wi;
}

struct ParamTensor {
    float *w = nullptr, *m1 = nullptr, *m2 = nullptr, *g = nullptr;
    size_t n = 0;
    float anchor = 0.0f;
    float wd_mult = 1.0f;

    void alloc(size_t count, float init_val, float wd_anchor = 0.0f, float wd_m = 1.0f) {
        n = count;
        anchor = wd_anchor;
        wd_mult = wd_m;
        CHECK_CUDA(cudaMalloc(&w,  n * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&m1, n * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&m2, n * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&g,  n * sizeof(float)));
        CHECK_CUDA(cudaMemset(m1, 0, n * sizeof(float)));
        CHECK_CUDA(cudaMemset(m2, 0, n * sizeof(float)));
        std::vector<float> h(n, init_val);
        CHECK_CUDA(cudaMemcpy(w, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    }
    void init_normal(float std, std::mt19937& rng) {
        std::normal_distribution<float> dist(0.0f, std);
        std::vector<float> h(n);
        for (auto& x : h) x = dist(rng);
        CHECK_CUDA(cudaMemcpy(w, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    }
    void zero_grad() { CHECK_CUDA(cudaMemset(g, 0, n * sizeof(float))); }
    void step(float lr, float wd, float b1, float b2, float bc1, float bc2) {
        int blocks = static_cast<int>((n + 255) / 256);
        adamw_step_kernel<<<blocks, 256>>>(w, m1, m2, g, n, lr, wd * wd_mult, b1, b2, bc1, bc2, 1e-8f, anchor);
    }
};

static std::vector<TraceRec> load_traces(const std::string& path, size_t max_n) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    size_t sz = static_cast<size_t>(f.tellg());
    size_t n = sz / sizeof(TraceRec);
    // [AF:MTP_ADAPTER] a file that was cut in the wrong place would train on shifted records
    if (n == 0 || sz % sizeof(TraceRec) != 0) {
        fprintf(stderr, "%s holds %zu bytes, not one or more whole records of %zu bytes\n", path.c_str(), sz, sizeof(TraceRec));
        exit(1);
    }
    // [/AF]
    if (max_n > 0 && n > max_n) n = max_n;
    f.seekg(0);
    std::vector<TraceRec> out(n);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * sizeof(TraceRec)));
    printf("[data] Loaded %zu tuples (%.2f GiB) from %s\n", n, (n * sizeof(TraceRec)) / (1024.0*1024.0*1024.0), path.c_str());
    return out;
}

int main(int argc, char** argv) {
    std::string model_dir = "/home/zurih/models/hf/NemoChonk-Flash-422B-A24B-Preview";
    std::string train_path, val_path, out_path;
    int rank = 128;
    int epochs = 8;
    int batch_size = 64;
    float lr = 1e-3f;
    float wd = 1e-2f;
    float draft_temp_scale = 0.92f;
    float draft_min_p = 0.002f;
    size_t max_train = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--train" && i + 1 < argc) train_path = argv[++i];
        else if (a == "--val" && i + 1 < argc) val_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--rank" && i + 1 < argc) rank = atoi(argv[++i]);
        else if (a == "--epochs" && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch_size = atoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr = atof(argv[++i]);
        else if (a == "--wd" && i + 1 < argc) wd = atof(argv[++i]);
        else if (a == "--draft-temp-scale" && i + 1 < argc) draft_temp_scale = atof(argv[++i]);
        else if (a == "--draft-min-p" && i + 1 < argc) draft_min_p = atof(argv[++i]);
        else if (a == "--max-train" && i + 1 < argc) max_train = static_cast<size_t>(atoll(argv[++i]));
    }
    if (train_path.empty() || val_path.empty()) {
        fprintf(stderr, "Usage: %s --train <train.bin> --val <val.bin> [--out adapter.bin] [--rank 128] [--epochs 8] [--lr 1e-3]\n", argv[0]);
        return 1;
    }

    // [AF:MTP_ADAPTER]
    if (!nc::af_mtp_shape_ok(D_DIM, rank, MAX_D) || batch_size < 1 || epochs < 0) {
        fprintf(stderr, "--rank must be a multiple of 8 up to %d (the engine takes no other), --batch at least 1\n", nc::AF_MTP_MAX_RANK);
        return 1;
    }
    int V = 0, D = 0;
    std::vector<__nv_bfloat16> h_W;
    std::string from;
    if (const std::string why = nc::af_load_output_head(model_dir, h_W, V, D, from); !why.empty()) {
        fprintf(stderr, "Failed to load the output head: %s\n", why.c_str());
        return 1;
    }
    printf("[load] Output head [%d, %d] from %s (%.2f GiB as BF16)\n", V, D, from.c_str(), (double)V * D * 2 / (1024.0 * 1024.0 * 1024.0));
    fflush(stdout);
    if (D != D_DIM) {
        fprintf(stderr, "The output head has D=%d, expected %d\n", D, D_DIM);
        return 1;
    }
    // [/AF]
    __nv_bfloat16* d_W = nullptr;
    CHECK_CUDA(cudaMalloc(&d_W, static_cast<size_t>(V) * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_W, h_W.data(), static_cast<size_t>(V) * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    h_W.clear(); h_W.shrink_to_fit();

    auto train_data = load_traces(train_path, max_train);
    auto val_data   = load_traces(val_path, 0);

    cublasHandle_t cublas;
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUBLAS(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH));

    // Model parameters
    std::mt19937 rng(42);
    ParamTensor p_A, p_C, p_B, p_b, p_alpha, p_beta, p_g;
    p_A.alloc(static_cast<size_t>(rank) * D, 0.0f, 0.0f, 1.0f);
    p_C.alloc(static_cast<size_t>(rank) * D, 0.0f, 0.0f, 1.0f);
    p_B.alloc(static_cast<size_t>(D) * rank, 0.0f, 0.0f, 1.0f);
    p_b.alloc(static_cast<size_t>(MAX_D) * rank, 0.0f, 0.0f, 0.0f);
    p_alpha.alloc(static_cast<size_t>(MAX_D) * D, 1.0f, 1.0f, 1.0f);
    p_beta.alloc(static_cast<size_t>(MAX_D) * D,  0.0f, 0.0f, 1.0f);
    p_g.alloc(static_cast<size_t>(MAX_D) * D,     1.0f, 1.0f, 0.1f);
    p_A.init_normal(1.0f / std::sqrt(static_cast<float>(D)), rng);
    p_C.init_normal(1.0f / std::sqrt(static_cast<float>(D)), rng);
    // B initialized to 0 -> exact identity h_hat == h_mtp at step 0!

    // Batch workspaces
    const int M = batch_size;
    __nv_bfloat16 *d_anc_bf16, *d_mtp_bf16, *d_trk_bf16, *d_hhat_bf16, *d_dZq_bf16;
    float *d_anc, *d_mtp, *d_u, *d_z, *d_delta, *d_Zt, *d_Zq, *d_dhhat, *d_ddelta, *d_dz, *d_du;
    float *d_temps, *d_kl, *d_tvr, *d_tvm;
    int *d_depths;

    CHECK_CUDA(cudaMalloc(&d_anc_bf16,  (size_t)M * D * 2));
    CHECK_CUDA(cudaMalloc(&d_mtp_bf16,  (size_t)M * D * 2));
    CHECK_CUDA(cudaMalloc(&d_trk_bf16,  (size_t)M * D * 2));
    CHECK_CUDA(cudaMalloc(&d_hhat_bf16, (size_t)M * D * 2));
    CHECK_CUDA(cudaMalloc(&d_dZq_bf16,  (size_t)M * V * 2));
    CHECK_CUDA(cudaMalloc(&d_anc,       (size_t)M * D * 4));
    CHECK_CUDA(cudaMalloc(&d_mtp,       (size_t)M * D * 4));
    CHECK_CUDA(cudaMalloc(&d_u,         (size_t)M * rank * 4));
    CHECK_CUDA(cudaMalloc(&d_z,         (size_t)M * rank * 4));
    CHECK_CUDA(cudaMalloc(&d_delta,     (size_t)M * D * 4));
    CHECK_CUDA(cudaMalloc(&d_Zt,        (size_t)M * V * 4));
    CHECK_CUDA(cudaMalloc(&d_Zq,        (size_t)M * V * 4));
    CHECK_CUDA(cudaMalloc(&d_dhhat,     (size_t)M * D * 4));
    CHECK_CUDA(cudaMalloc(&d_ddelta,    (size_t)M * D * 4));
    CHECK_CUDA(cudaMalloc(&d_dz,        (size_t)M * rank * 4));
    CHECK_CUDA(cudaMalloc(&d_du,        (size_t)M * rank * 4));
    CHECK_CUDA(cudaMalloc(&d_temps,     (size_t)M * 4));
    CHECK_CUDA(cudaMalloc(&d_kl,        (size_t)M * 4));
    CHECK_CUDA(cudaMalloc(&d_tvr,       (size_t)M * 4));
    CHECK_CUDA(cudaMalloc(&d_tvm,       (size_t)M * 4));
    CHECK_CUDA(cudaMalloc(&d_depths,    (size_t)M * 4));

    std::vector<__nv_bfloat16> h_anc_b((size_t)M * D), h_mtp_b((size_t)M * D), h_trk_b((size_t)M * D);
    std::vector<float> h_temps(M), h_kl(M), h_tvr(M), h_tvm(M);
    std::vector<int> h_depths(M);

    auto run_batch = [&](const std::vector<TraceRec>& ds, const std::vector<size_t>& perm, size_t start, int cur_m, bool do_train) {
        for (int i = 0; i < cur_m; ++i) {
            const auto& r = ds[perm[start + i]];
            h_depths[i] = std::min(MAX_D - 1, (int)r.depth);
            h_temps[i]  = (r.temp > 0.05f) ? r.temp : 1.0f;
            memcpy(&h_anc_b[(size_t)i * D], r.h_anc, D * 2);
            memcpy(&h_mtp_b[(size_t)i * D], r.h_mtp, D * 2);
            memcpy(&h_trk_b[(size_t)i * D], r.h_trk, D * 2);
        }
        CHECK_CUDA(cudaMemcpy(d_anc_bf16, h_anc_b.data(), (size_t)cur_m * D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_mtp_bf16, h_mtp_b.data(), (size_t)cur_m * D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_trk_bf16, h_trk_b.data(), (size_t)cur_m * D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_depths,   h_depths.data(), (size_t)cur_m * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_temps,    h_temps.data(),  (size_t)cur_m * 4, cudaMemcpyHostToDevice));

        int nD = cur_m * D;
        int nR = cur_m * rank;
        bf16_to_f32_kernel<<<(nD + 255) / 256, 256>>>(d_anc_bf16, d_anc, nD);
        bf16_to_f32_kernel<<<(nD + 255) / 256, 256>>>(d_mtp_bf16, d_mtp, nD);

        float one = 1.0f, zero = 0.0f;
        // Row-major u[m, R] = h_mtp[m, D] @ A[R, D]^T + h_anc[m, D] @ C[R, D]^T
        // Col-major: u^T[R, m] = A^T_cm[R, D] @ h_mtp^T_cm[D, m] -> A stored row-major [R, D] is col-major [D, R], so OP_T!
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, rank, cur_m, D, &one, p_A.w, D, d_mtp, D, &zero, d_u, rank));
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, rank, cur_m, D, &one, p_C.w, D, d_anc, D, &one,  d_u, rank));
        add_bias_silu_kernel<<<(nR + 255) / 256, 256>>>(d_u, d_z, p_b.w, d_depths, cur_m, rank);

        // Row-major delta[m, D] = z[m, R] @ B[D, R]^T
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, cur_m, rank, &one, p_B.w, rank, d_z, rank, &zero, d_delta, D));
        combine_residual_kernel<<<(nD + 255) / 256, 256>>>(d_mtp, d_delta, p_alpha.w, p_beta.w, p_g.w, d_depths, d_hhat_bf16, cur_m, D);

        // Exact 262,144-vocab target & draft logits via BF16 Tensor Core GEMM -> FP32!
        // Row-major Z[m, V] = H[m, D] @ W[V, D]^T  => Col-major Z^T[V, m] = W_cm[D, V]^T @ H_cm[D, m]
        CHECK_CUBLAS(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, V, cur_m, D, &one,
                                  d_W, CUDA_R_16BF, D, d_trk_bf16, CUDA_R_16BF, D, &zero,
                                  d_Zt, CUDA_R_32F, V, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CHECK_CUBLAS(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, V, cur_m, D, &one,
                                  d_W, CUDA_R_16BF, D, d_hhat_bf16, CUDA_R_16BF, D, &zero,
                                  d_Zq, CUDA_R_32F, V, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        vocab_kl_tv_grad_kernel<<<cur_m, 256>>>(d_Zt, d_Zq, d_temps, draft_temp_scale, draft_min_p,
                                                cur_m, V, do_train, d_dZq_bf16, d_kl, d_tvr, d_tvm);

        if (do_train) {
            // Backward through frozen W: d_hhat[m, D] = dZq[m, V] @ W[V, D]
            // Col-major: d_hhat^T[D, m] = W_cm[D, V] @ dZq^T[V, m] -> OP_N, OP_N!
            CHECK_CUBLAS(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, D, cur_m, V, &one,
                                      d_W, CUDA_R_16BF, D, d_dZq_bf16, CUDA_R_16BF, V, &zero,
                                      d_dhhat, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            p_alpha.zero_grad(); p_beta.zero_grad(); p_g.zero_grad(); p_b.zero_grad();
            bwd_residual_kernel<<<(nD + 255) / 256, 256>>>(d_dhhat, d_mtp, d_delta, p_g.w, d_depths,
                                                           d_ddelta, p_alpha.g, p_beta.g, p_g.g, cur_m, D);

            // delta[m, D] = z[m, R] @ B[D, R]^T
            // grad_B[D, R] = d_delta^T[D, m] @ z[m, R] => Col-major grad_B^T[R, D] = z^T[R, m] @ d_delta[m, D] (OP_N, OP_T)
            CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, rank, D, cur_m, &one, d_z, rank, d_ddelta, D, &zero, p_B.g, rank));
            // d_z[m, R] = d_delta[m, D] @ B[D, R] => Col-major d_z^T[R, m] = B_cm[R, D] @ d_delta^T[D, m] (OP_N, OP_N)
            CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, rank, cur_m, D, &one, p_B.w, rank, d_ddelta, D, &zero, d_dz, rank));

            bwd_silu_bias_kernel<<<(nR + 255) / 256, 256>>>(d_dz, d_u, d_depths, d_du, p_b.g, cur_m, rank);

            // u[m, R] = h_mtp[m, D] @ A[R, D]^T + h_anc[m, D] @ C[R, D]^T
            // grad_A[R, D] = d_u^T @ h_mtp => Col-major grad_A^T[D, R] = h_mtp^T[D, m] @ d_u[m, R] (OP_N, OP_T)
            CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, D, rank, cur_m, &one, d_mtp, D, d_du, rank, &zero, p_A.g, D));
            CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, D, rank, cur_m, &one, d_anc, D, d_du, rank, &zero, p_C.g, D));
        }
        CHECK_CUDA(cudaMemcpy(h_kl.data(),  d_kl,  cur_m * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_tvr.data(), d_tvr, cur_m * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_tvm.data(), d_tvm, cur_m * 4, cudaMemcpyDeviceToHost));
    };

    auto eval_split = [&](const char* tag, const std::vector<TraceRec>& ds) {
        std::vector<size_t> idxs(ds.size());
        for (size_t i = 0; i < ds.size(); ++i) idxs[i] = i;
        double kl_d[MAX_D] = {}, tvr_d[MAX_D] = {}, tvm_d[MAX_D] = {};
        int cnt_d[MAX_D] = {};
        double kl_t1 = 0, tvm_t1 = 0; int cnt_t1 = 0;
        double kl_t07 = 0, tvm_t07 = 0; int cnt_t07 = 0;
        for (size_t s = 0; s < ds.size(); s += M) {
            int cur_m = static_cast<int>(std::min<size_t>(M, ds.size() - s));
            run_batch(ds, idxs, s, cur_m, false);
            for (int i = 0; i < cur_m; ++i) {
                int d = h_depths[i];
                kl_d[d]  += h_kl[i];
                tvr_d[d] += h_tvr[i];
                tvm_d[d] += h_tvm[i];
                cnt_d[d]++;
                if (h_temps[i] > 0.85f) { kl_t1 += h_kl[i]; tvm_t1 += h_tvm[i]; cnt_t1++; }
                else                    { kl_t07 += h_kl[i]; tvm_t07 += h_tvm[i]; cnt_t07++; }
            }
        }
        double w0 = cnt_d[0] ? tvm_d[0] / cnt_d[0] : 0.0;
        double w1 = cnt_d[1] ? tvm_d[1] / cnt_d[1] : 0.0;
        double w2 = cnt_d[2] ? tvm_d[2] / cnt_d[2] : 0.0;
        // Approximate E[committed] for K=3 from per-depth marginal overlaps: 1 + w0 + w0*w1 + w0*w1*w2
        double e_est = 1.0 + w0 + w0 * w1 + w0 * w1 * w2;
        printf("[%s] d0: KL=%.4f TV=%.4f (n=%d) | d1: KL=%.4f TV=%.4f (n=%d) | d2: KL=%.4f TV=%.4f (n=%d) | E_est=%.4f | T1.0 TV=%.4f(n=%d) T0.7 TV=%.4f(n=%d)\n",
               tag,
               cnt_d[0] ? kl_d[0]/cnt_d[0] : 0, w0, cnt_d[0],
               cnt_d[1] ? kl_d[1]/cnt_d[1] : 0, w1, cnt_d[1],
               cnt_d[2] ? kl_d[2]/cnt_d[2] : 0, w2, cnt_d[2],
               e_est,
               cnt_t1 ? tvm_t1/cnt_t1 : 0, cnt_t1,
               cnt_t07 ? tvm_t07/cnt_t07 : 0, cnt_t07);
        fflush(stdout);
        return e_est;
    };

    // Epoch 0: Exact native baseline (identity init!) -> also proves 100% alignment!
    double best_e = eval_split("VAL ep=0 (BASELINE)", val_data);

    std::vector<size_t> perm(train_data.size());
    for (size_t i = 0; i < perm.size(); ++i) perm[i] = i;
    size_t steps_per_ep = train_data.size() / M;
    size_t total_steps  = steps_per_ep * epochs;
    size_t gstep = 0;

    auto save_sidecar = [&](const std::string& path) {
        if (path.empty()) return;
        // [AF:MTP_ADAPTER] the layout and the writer that the engine's reader is tested against
        nc::AfMtpAdapter a = nc::af_mtp_identity(D_DIM, rank, MAX_D);
        const nc::AfMtpAdapterLayout l = a.at();
        auto fetch = [](const ParamTensor& p) {
            std::vector<float> hf(p.n);
            CHECK_CUDA(cudaMemcpy(hf.data(), p.w, p.n * sizeof(float), cudaMemcpyDeviceToHost));
            return hf;
        };
        auto put_bf16 = [&](size_t off, const ParamTensor& p) {
            const std::vector<float> hf = fetch(p);
            for (size_t i = 0; i < p.n; ++i) a.u16(off)[i] = nc::af_f32_to_bf16(hf[i]);
        };
        put_bf16(l.A, p_A);
        put_bf16(l.C, p_C);
        put_bf16(l.B, p_B);
        const std::vector<float> hb = fetch(p_b);
        memcpy(a.f32(l.b), hb.data(), hb.size() * sizeof(float));
        put_bf16(l.alpha, p_alpha);
        put_bf16(l.beta, p_beta);
        put_bf16(l.g, p_g);
        if (const std::string why = nc::af_mtp_adapter_write(path, a); !why.empty()) { fprintf(stderr, "[save] %s\n", why.c_str()); exit(1); }
        // [/AF]
        printf("[save] Wrote best BF16 adapter -> %s (rank=%d)\n", path.c_str(), rank);
        fflush(stdout);
    };

    bool saved = false; // [AF:MTP_ADAPTER] [/AF]
    for (int ep = 1; ep <= epochs; ++ep) {
        std::shuffle(perm.begin(), perm.end(), rng);
        double tr_kl = 0.0, tr_tv = 0.0;
        size_t tr_n = 0;
        for (size_t s = 0; s + M <= train_data.size(); s += M) {
            run_batch(train_data, perm, s, M, true);
            for (int i = 0; i < M; ++i) { tr_kl += h_kl[i]; tr_tv += h_tvm[i]; }
            tr_n += M;

            gstep++;
            float prog = static_cast<float>(gstep) / static_cast<float>(std::max<size_t>(1, total_steps));
            float warmup = std::min(1.0f, static_cast<float>(gstep) / 50.0f);
            float cur_lr = lr * warmup * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
            float b1 = 0.9f, b2 = 0.999f;
            float bc1 = 1.0f - powf(b1, static_cast<float>(gstep));
            float bc2 = 1.0f - powf(b2, static_cast<float>(gstep));

            p_A.step(cur_lr, wd, b1, b2, bc1, bc2);
            p_C.step(cur_lr, wd, b1, b2, bc1, bc2);
            p_B.step(cur_lr, wd, b1, b2, bc1, bc2);
            p_b.step(cur_lr, 0.0f, b1, b2, bc1, bc2);
            p_alpha.step(cur_lr * 0.5f, wd, b1, b2, bc1, bc2);
            p_beta.step(cur_lr * 0.5f, wd, b1, b2, bc1, bc2);
            p_g.step(cur_lr * 0.5f, wd, b1, b2, bc1, bc2);
        }
        printf("[TRAIN ep=%d] KL=%.4f TV_minp=%.4f (n=%zu)\n", ep, tr_kl / tr_n, tr_tv / tr_n, tr_n);
        char tag[64];
        snprintf(tag, sizeof(tag), "VAL ep=%d", ep);
        double cur_e = eval_split(tag, val_data);
        if (cur_e > best_e) {
            best_e = cur_e;
            save_sidecar(out_path);
            saved = true; // [AF:MTP_ADAPTER] [/AF]
        }
    }
    // [AF:MTP_ADAPTER]
    if (!saved) {
        fprintf(stderr, "[save] No epoch beat the drafter without adapter on --val, so NO file was written.\n");
        return 3;
    }
    // [/AF]
    return 0;
}
