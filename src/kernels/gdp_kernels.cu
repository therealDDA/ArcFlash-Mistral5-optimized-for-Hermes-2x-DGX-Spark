// Modified for ArcFlash (2026), see NOTICE.
#include "nc_kernels.cuh"
#include "af_gdp_wy3.cuh" // [AF]
#include "af_knobs.h" // [AF]

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace nc {

namespace {

__device__ __forceinline__ float siluf_fast(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t f32_to_tf32(float x) {
    uint32_t out;
    asm volatile("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// [AF:AF_GDP_SCAN_BF16]
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool BF16_SLAB>
struct GdpSlabType { using type = float; };
template <>
struct GdpSlabType<true> { using type = __nv_bfloat16; };
// [/AF]

// Causal depthwise Conv1d (kernel_size = 4, no bias) + SiLU
// conv_w     : [conv_dim, 4] (w[0] oldest .. w[3] current)
// conv_state : [conv_dim, 3] (history of last 3 inputs: [t-3, t-2, t-1])
// Updates conv_state in-place and optionally writes snapshots[t, conv_dim, 3] after each token t.
__global__ void gdp_causal_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ qkv_out,
    int T, int conv_dim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const __nv_bfloat16* w = conv_w + static_cast<int64_t>(c) * 4;
    float w0 = __bfloat162float(w[0]);
    float w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]);
    float w3 = __bfloat162float(w[3]);

    __nv_bfloat16* st = conv_state + static_cast<int64_t>(c) * 3;
    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = __bfloat162float(qkv_in[static_cast<int64_t>(t) * in_row_stride + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        qkv_out[static_cast<int64_t>(t) * conv_dim + c] = __float2bfloat16(siluf_fast(y));

        // Shift window: [s1, s2, x]
        s0 = s1;
        s1 = s2;
        s2 = x;

        if (conv_snapshots != nullptr) {
            __nv_bfloat16* snap = conv_snapshots + (static_cast<int64_t>(t) * conv_dim + c) * 3;
            snap[0] = __float2bfloat16(s0);
            snap[1] = __float2bfloat16(s1);
            snap[2] = __float2bfloat16(s2);
        }
    }

    st[0] = __float2bfloat16(s0);
    st[1] = __float2bfloat16(s1);
    st[2] = __float2bfloat16(s2);
}

// ============================================================================
// Fused Single-Pass Register-Resident Rank-3 Householder GDP Kernel!
//
// Exact NemoChonk-Nano geometry:
//   n_qk_heads = n_v_heads = 24, K = 128, V = 64, num_householder = 3
//
// Launch geometry:
//   Grid  : (24 heads, 4 v-tiles) = 96 blocks -> saturates BOTH GB10 (SM121) & RTX PRO 6000 (SM120)
//   Block : 8 warps = 256 threads
//   Each warp owns 2 V-rows (16 V-rows per block), each thread owns 4 K-cols (32 * 4 = 128 = K).
//   State per thread: ONLY 8 FP32 registers (S0[0..3], S1[0..3])!
//
// Zero global state reloads across all 3 Householder updates AND across all T tokens!
// ============================================================================
__global__ void gdp_householder3_recurrent_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,   // [T, conv_dim] = [q | k | v]
    const __nv_bfloat16* __restrict__ decay_beta, // [T, n_heads * 4] = [decay | beta]
    const __nv_bfloat16* __restrict__ A_log,      // [n_heads]
    const __nv_bfloat16* __restrict__ dt_bias,    // [n_heads]
    float* __restrict__ ssm_state,                // [n_heads, 64, 128] FP32
    float* __restrict__ ssm_snapshots,            // nullable: [T, n_heads, 64, 128] FP32
    __nv_bfloat16* __restrict__ out,              // [T, n_heads, 64]
    int T,
    int n_heads,
    float decay_lower_bound)
{
    constexpr int K_DIM     = 128;
    constexpr int V_DIM     = 64;
    constexpr int H_STEPS   = 3;
    const int q_off         = 0;
    const int k_off         = n_heads * K_DIM;
    const int v_off         = n_heads * (K_DIM + H_STEPS * K_DIM);
    const int conv_dim      = n_heads * (K_DIM + H_STEPS * K_DIM + H_STEPS * V_DIM);
    const int db_dim        = n_heads * (1 + H_STEPS);
    constexpr float Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float L2_EPS  = 1e-6f;

    int head   = blockIdx.x;  // 0..n_heads-1
    int v_tile = blockIdx.y;  // 0..3 (16 V-rows per tile)
    if (head >= n_heads) return;
    int warp   = threadIdx.x >> 5; // 0..7
    int lane   = threadIdx.x & 31; // 0..31

    int v0 = v_tile * 16 + warp * 2;
    int v1 = v0 + 1;
    int k_base = lane * 4;

    float a_neg_exp = -expf(__bfloat162float(A_log[head]));
    float dt_b      = __bfloat162float(dt_bias[head]);

    // Load 2 V-rows of state [V=64, K=128] into 8 registers via float4!
    float4* s_ptr0 = reinterpret_cast<float4*>(ssm_state + ((head * V_DIM + v0) * K_DIM + k_base));
    float4* s_ptr1 = reinterpret_cast<float4*>(ssm_state + ((head * V_DIM + v1) * K_DIM + k_base));
    float4 st0 = *s_ptr0;
    float4 st1 = *s_ptr1;

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* tok_qkv = qkv_conv + static_cast<int64_t>(t) * conv_dim;
        const __nv_bfloat16* tok_db  = decay_beta + static_cast<int64_t>(t) * db_dim;

        // 1. Decay applied ONCE at the beginning of each token (step 0 of Householder)
        float decay_raw = __bfloat162float(tok_db[head]) + dt_b;
        float sp = (decay_raw <= 20.0f) ? log1pf(expf(decay_raw)) : decay_raw;
        float g_log = a_neg_exp * sp;
        if (decay_lower_bound > -1e8f) g_log = fmaxf(g_log, decay_lower_bound);
        float g_exp = expf(g_log);

        st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
        st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;

        // 2. Rank-3 Householder delta-rule updates (r = 0, 1, 2)
        #pragma unroll
        for (int r = 0; r < H_STEPS; ++r) {
            const __nv_bfloat16* k_ptr = tok_qkv + k_off + ((head * H_STEPS + r) * K_DIM + k_base);
            float k0 = __bfloat162float(k_ptr[0]);
            float k1 = __bfloat162float(k_ptr[1]);
            float k2 = __bfloat162float(k_ptr[2]);
            float k3 = __bfloat162float(k_ptr[3]);

            // L2-normalize k across K=128
            float k_ss = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            float k_inv = rsqrtf(k_ss + L2_EPS);
            k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;

            float beta_r = sigmoidf_fast(__bfloat162float(tok_db[n_heads + head * H_STEPS + r]));
            const __nv_bfloat16* v_ptr = tok_qkv + v_off + (head * H_STEPS + r) * V_DIM;
            float target_v0 = __bfloat162float(v_ptr[v0]);
            float target_v1 = __bfloat162float(v_ptr[v1]);

            float pred0 = warp_reduce_sum(fmaf(st0.x, k0, fmaf(st0.y, k1, fmaf(st0.z, k2, st0.w * k3))));
            float pred1 = warp_reduce_sum(fmaf(st1.x, k0, fmaf(st1.y, k1, fmaf(st1.z, k2, st1.w * k3))));

            float d0 = beta_r * (target_v0 - pred0);
            float d1 = beta_r * (target_v1 - pred1);

            st0.x = fmaf(d0, k0, st0.x);
            st0.y = fmaf(d0, k1, st0.y);
            st0.z = fmaf(d0, k2, st0.z);
            st0.w = fmaf(d0, k3, st0.w);

            st1.x = fmaf(d1, k0, st1.x);
            st1.y = fmaf(d1, k1, st1.y);
            st1.z = fmaf(d1, k2, st1.z);
            st1.w = fmaf(d1, k3, st1.w);
        }

        // 3. Read output with L2-normalized & scaled q AFTER the final Householder step
        const __nv_bfloat16* q_ptr = tok_qkv + q_off + head * K_DIM + k_base;
        float q0 = __bfloat162float(q_ptr[0]);
        float q1 = __bfloat162float(q_ptr[1]);
        float q2 = __bfloat162float(q_ptr[2]);
        float q3 = __bfloat162float(q_ptr[3]);

        float q_ss = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float q_inv = rsqrtf(q_ss + L2_EPS) * Q_SCALE;
        q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;

        float o0 = warp_reduce_sum(fmaf(st0.x, q0, fmaf(st0.y, q1, fmaf(st0.z, q2, st0.w * q3))));
        float o1 = warp_reduce_sum(fmaf(st1.x, q0, fmaf(st1.y, q1, fmaf(st1.z, q2, st1.w * q3))));

        if (lane == 0) {
            __nv_bfloat16* o_row = out + static_cast<int64_t>(t) * (n_heads * V_DIM) + head * V_DIM;
            o_row[v0] = __float2bfloat16(o0);
            o_row[v1] = __float2bfloat16(o1);
        }

        // Optional MTP verify snapshot
        if (ssm_snapshots != nullptr) {
            int64_t snap_base = static_cast<int64_t>(t) * (n_heads * V_DIM * K_DIM);
            *reinterpret_cast<float4*>(ssm_snapshots + snap_base + (head * V_DIM + v0) * K_DIM + k_base) = st0;
            *reinterpret_cast<float4*>(ssm_snapshots + snap_base + (head * V_DIM + v1) * K_DIM + k_base) = st1;
        }
    }

    // Store final state back to global memory ONCE
    *s_ptr0 = st0;
    *s_ptr1 = st1;
}

// ============================================================================
// P1.3 / P2: Exact Chunkwise Rank-3 Householder WY TF32 Tensor Core GDP Prefill!
//   Chunk size B = 16 tokens -> M = 48 elementary rank-1 Householder updates.
//   Stage 1 (gdp_wy_prep_chunk16_kernel): 100% parallel across (num_chunks x 24 heads)!
//     Computes exact L2-normalized Q/K, decay prefix Gamma, strictly-lower L[48,48],
//     exact T = (I + L)^-1, W = T * K_tilde, U_bar^T = (T * V_tilde)^T, K_end^T, Q_dec, M_attn.
//   Stage 2 (gdp_wy_scan_chunk16_kernel): 96 CTAs (24 heads x 4 v-tiles), S[16,128] on-chip!
//     16x fewer sequential steps + TF32 Tensor Core GEMMs for U, O, and S_next!
// ============================================================================
template <int INV_MODE, bool VEC_IO, bool UBAR_BLK>
__launch_bounds__(128, 2)
__global__ void gdp_wy_prep_chunk16_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,   // [T_macro, 16896]
    const __nv_bfloat16* __restrict__ decay_beta, // [T_macro, 96]
    const __nv_bfloat16* __restrict__ A_log,      // [24]
    const __nv_bfloat16* __restrict__ dt_bias,    // [24]
    float* __restrict__ d_W,                      // [24 * num_chunks, 48, 128]
    float* __restrict__ d_K_end_T,                // [24 * num_chunks, 128, 48]
    float* __restrict__ d_U_bar_T,                // !UBAR_BLK: [24*nc, 64, 48] | UBAR_BLK: [24*nc, 4, 48, 16]
    float* __restrict__ d_Q_dec,                  // [24 * num_chunks, 16, 128]
    float* __restrict__ d_M_attn,                 // [24 * num_chunks, 16, 48]
    float* __restrict__ d_g_end,                  // [24 * num_chunks]
    int T_macro, int num_chunks)
{
    constexpr int N_HEADS   = 24;
    constexpr int K_DIM     = 128;
    constexpr int V_DIM     = 64;
    constexpr int H_STEPS   = 3;
    constexpr int B         = 16;
    constexpr int M         = 48;
    constexpr int CONV_DIM  = 16896;
    constexpr int Q_OFF     = 0;
    constexpr int K_OFF     = 3072;
    constexpr int V_OFF     = 12288;
    constexpr float Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float L2_EPS  = 1e-6f;

    int c    = blockIdx.x;
    int head = blockIdx.y;
    if (c >= num_chunks || head >= N_HEADS) return;

    int tid  = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;   // 0..7
    int r    = lane & 3;    // 0..3

    int t0    = c * B;
    int b_act = T_macro - t0;
    if (b_act > B) b_act = B;
    const int chunk_id = head * num_chunks + c;

    __shared__ float s_K[M][132];   // 25,344 B (reused for V_tilde[48][68] at end!)
    __shared__ float s_T[M][52];    //  9,984 B (L -> in-place T = (I+L)^-1)
    __shared__ union {
        float Q[B][132];            //  8,448 B (dead after Step 4!)
        float L_pack[M * (M - 1) / 2]; // 4,512 B (1,128 floats: packed strict lower L for barrier-free col solve!)
    } s_QL;
    __shared__ float s_gamma[B];    //     64 B
    __shared__ float s_beta[M];     //    192 B

    // 1. Decay prefix sum Gamma[0..15] & beta[0..47]
    if (tid == 0) {
        float a_neg_exp = -expf(__bfloat162float(A_log[head]));
        float dt_b      = __bfloat162float(dt_bias[head]);
        float acc = 0.0f;
        for (int tau = 0; tau < B; ++tau) {
            if (tau < b_act) {
                float d_raw = __bfloat162float(decay_beta[static_cast<int64_t>(t0 + tau) * 96 + head]) + dt_b;
                float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
                acc += a_neg_exp * sp;
            }
            s_gamma[tau] = acc;
        }
        d_g_end[chunk_id] = expf(acc);
    }
    if (tid < M) {
        int tau = tid / 3;
        int hr  = tid - tau * 3;
        if (tau < b_act) {
            float br = __bfloat162float(decay_beta[static_cast<int64_t>(t0 + tau) * 96 + N_HEADS + head * H_STEPS + hr]);
            s_beta[tid] = sigmoidf_fast(br);
        } else {
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Load & L2-normalize K[48, 128] -> s_K[48][132]
    #pragma unroll
    for (int ri = 0; ri < 12; ++ri) {
        int i   = warp * 12 + ri;
        int tau = i / 3;
        int hr  = i - tau * 3;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        if (tau < b_act) {
            const __nv_bfloat16* kp = qkv_conv + static_cast<int64_t>(t0 + tau) * CONV_DIM +
                                      K_OFF + (head * H_STEPS + hr) * K_DIM + lane * 4;
            if constexpr (VEC_IO) {
                uint2 kv = *reinterpret_cast<const uint2*>(kp);
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
                k0 = f01.x; k1 = f01.y; k2 = f23.x; k3 = f23.y;
            } else {
                k0 = __bfloat162float(kp[0]);
                k1 = __bfloat162float(kp[1]);
                k2 = __bfloat162float(kp[2]);
                k3 = __bfloat162float(kp[3]);
            }
            float ss = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            float inv = rsqrtf(ss + L2_EPS);
            k0 *= inv; k1 *= inv; k2 *= inv; k3 *= inv;
        }
        s_K[i][lane * 4 + 0] = k0;
        s_K[i][lane * 4 + 1] = k1;
        s_K[i][lane * 4 + 2] = k2;
        s_K[i][lane * 4 + 3] = k3;
    }

    // 3. Load & L2-normalize Q[16, 128] -> s_Q[16][132], and write out_Q_dec[16, 128]
    float* q_dec_out = d_Q_dec + static_cast<int64_t>(chunk_id) * (B * K_DIM);
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int tau = warp * 4 + ri;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float dec = 0.0f;
        if (tau < b_act) {
            const __nv_bfloat16* qp = qkv_conv + static_cast<int64_t>(t0 + tau) * CONV_DIM +
                                      Q_OFF + head * K_DIM + lane * 4;
            if constexpr (VEC_IO) {
                uint2 qv = *reinterpret_cast<const uint2*>(qp);
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
                q0 = f01.x; q1 = f01.y; q2 = f23.x; q3 = f23.y;
            } else {
                q0 = __bfloat162float(qp[0]);
                q1 = __bfloat162float(qp[1]);
                q2 = __bfloat162float(qp[2]);
                q3 = __bfloat162float(qp[3]);
            }
            float ss = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float inv = rsqrtf(ss + L2_EPS) * Q_SCALE;
            q0 *= inv; q1 *= inv; q2 *= inv; q3 *= inv;
            dec = expf(s_gamma[tau]);
        }
        s_QL.Q[tau][lane * 4 + 0] = q0;
        s_QL.Q[tau][lane * 4 + 1] = q1;
        s_QL.Q[tau][lane * 4 + 2] = q2;
        s_QL.Q[tau][lane * 4 + 3] = q3;
        float4 qd4 = make_float4(q0 * dec, q1 * dec, q2 * dec, q3 * dec);
        *reinterpret_cast<float4*>(q_dec_out + tau * K_DIM + lane * 4) = qd4;
    }
    __syncthreads();

    // 4. Compute M_attn[16, 48] = causal(exp(Gamma[tau] - Gamma[j/3]) * (s_Q * s_K^T))
    float* m_attn_out = d_M_attn + static_cast<int64_t>(chunk_id) * (B * M);
    for (int nt = warp; nt < 6; nt += 4) {
        int n0 = nt * 8;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int k0 = ks * 8;
            uint32_t a0 = f32_to_tf32(s_QL.Q[g    ][k0 + r    ]);
            uint32_t a1 = f32_to_tf32(s_QL.Q[g + 8][k0 + r    ]);
            uint32_t a2 = f32_to_tf32(s_QL.Q[g    ][k0 + r + 4]);
            uint32_t a3 = f32_to_tf32(s_QL.Q[g + 8][k0 + r + 4]);
            uint32_t b0 = f32_to_tf32(s_K[n0 + g][k0 + r    ]);
            uint32_t b1 = f32_to_tf32(s_K[n0 + g][k0 + r + 4]);
            mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        int col0 = n0 + 2 * r;
        int col1 = col0 + 1;
        int row0 = g;
        int row1 = g + 8;
        float g_c0 = s_gamma[col0 / 3];
        float g_c1 = s_gamma[col1 / 3];
        float m00 = (col0 <= 3 * row0 + 2) ? (c0 * expf(s_gamma[row0] - g_c0)) : 0.0f;
        float m01 = (col1 <= 3 * row0 + 2) ? (c1 * expf(s_gamma[row0] - g_c1)) : 0.0f;
        float m10 = (col0 <= 3 * row1 + 2) ? (c2 * expf(s_gamma[row1] - g_c0)) : 0.0f;
        float m11 = (col1 <= 3 * row1 + 2) ? (c3 * expf(s_gamma[row1] - g_c1)) : 0.0f;
        if constexpr (VEC_IO) {
            *reinterpret_cast<float2*>(m_attn_out + row0 * M + col0) = make_float2(m00, m01);
            *reinterpret_cast<float2*>(m_attn_out + row1 * M + col0) = make_float2(m10, m11);
        } else {
            m_attn_out[row0 * M + col0] = m00;
            m_attn_out[row0 * M + col1] = m01;
            m_attn_out[row1 * M + col0] = m10;
            m_attn_out[row1 * M + col1] = m11;
        }
    }

    // 5. Compute strictly lower L[48, 48] + identity diagonal in s_T[48][52]
    //    12 lower-triangular 16x8 tiles -> 3 tiles per warp!
    //    Zero upper-right tiles first
    for (int idx = tid; idx < M * M; idx += 128) {
        int i = idx / M;
        int j = idx - i * M;
        if (j >= i) s_T[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    static constexpr int8_t LT_MT[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
    static constexpr int8_t LT_NT[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
    #pragma unroll
    for (int ti = 0; ti < 3; ++ti) {
        int t_idx = warp * 3 + ti;
        int m0 = LT_MT[t_idx] * 16;
        int n0 = LT_NT[t_idx] * 8;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int k0 = ks * 8;
            uint32_t a0 = f32_to_tf32(s_K[m0 + g    ][k0 + r    ]);
            uint32_t a1 = f32_to_tf32(s_K[m0 + g + 8][k0 + r    ]);
            uint32_t a2 = f32_to_tf32(s_K[m0 + g    ][k0 + r + 4]);
            uint32_t a3 = f32_to_tf32(s_K[m0 + g + 8][k0 + r + 4]);
            uint32_t b0 = f32_to_tf32(s_K[n0 + g    ][k0 + r    ]);
            uint32_t b1 = f32_to_tf32(s_K[n0 + g    ][k0 + r + 4]);
            mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        int row0 = m0 + g, row1 = m0 + g + 8;
        int col0 = n0 + 2 * r, col1 = col0 + 1;
        float gc0 = s_gamma[col0 / 3], gc1 = s_gamma[col1 / 3];
        if (row0 > col0) s_T[row0][col0] = s_beta[row0] * expf(s_gamma[row0 / 3] - gc0) * c0;
        if (row0 > col1) s_T[row0][col1] = s_beta[row0] * expf(s_gamma[row0 / 3] - gc1) * c1;
        if (row1 > col0) s_T[row1][col0] = s_beta[row1] * expf(s_gamma[row1 / 3] - gc0) * c2;
        if (row1 > col1) s_T[row1][col1] = s_beta[row1] * expf(s_gamma[row1 / 3] - gc1) * c3;
    }
    __syncthreads();

    // 6. Exact in-place unit-lower-triangular inversion: s_T <- (I + L)^-1
    if constexpr (INV_MODE == 2) {
        // Round 4 Bet 1A: Column-packed L_pack (0 extra SMEM, 0 bank conflicts) + 1-warp-per-column
        // right-looking solve with exact 282/282/282/282 snake load balance! Bitwise IEEE-754 exact (incl. -0.0f).
        for (int idx = tid; idx < M * M; idx += 128) {
            int i = idx / M;
            int p = idx - i * M;
            if (p < i) {
                int col_base = (p * (95 - p)) >> 1;
                s_QL.L_pack[col_base + (i - p - 1)] = s_T[i][p];
            }
        }
        __syncthreads();
        const int i0 = lane;
        const int i1 = lane + 32;
        for (int ci = 0; ci < 12; ++ci) {
            int j = (ci & 1) ? (ci * 4 + (3 - warp)) : (ci * 4 + warp);
            if (j < M - 1) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int col_base = (j * (95 - j)) >> 1;
                for (int p = j; p < M - 1; ++p) {
                    float own = (p < 32) ? -acc0 : -acc1;
                    float pivot = __shfl_sync(0xffffffffu, own, p & 31);
                    if (p == j) pivot = 1.0f;
                    const float* lp = s_QL.L_pack + col_base - p - 1;
                    if (i0 > p) acc0 = fmaf(lp[i0], pivot, acc0);
                    if (i1 < M && i1 > p) acc1 = fmaf(lp[i1], pivot, acc1);
                    col_base += (M - 1 - p);
                }
                if (i0 > j) s_T[i0][j] = -acc0;
                if (i1 < M && i1 > j) s_T[i1][j] = -acc1;
            }
        }
        __syncthreads();
    } else if constexpr (INV_MODE == 1) {
        // Round 3 Bet 2B: Reuse dead s_Q slab (1,128 floats) for read-only strict lower L,
        // then let each thread j=tid compute its entire inverse column independently in exact
        // original FMA order (eliminates 94 block barriers/chunk -> 2 barriers/chunk, 0 extra SMEM!).
        for (int idx = tid; idx < M * M; idx += 128) {
            int i = idx / M;
            int p = idx - i * M;
            if (p < i) {
                s_QL.L_pack[((i * (i - 1)) >> 1) + p] = s_T[i][p];
            }
        }
        __syncthreads();
        if (tid < M - 1) {
            int j = tid;
            for (int i = j + 1; i < M; ++i) {
                int row_base = (i * (i - 1)) >> 1;
                float acc = 0.0f;
                for (int p = j; p < i; ++p) {
                    acc = fmaf(s_QL.L_pack[row_base + p], s_T[p][j], acc);
                }
                s_T[i][j] = -acc;
            }
        }
        __syncthreads();
    } else {
        for (int i = 1; i < M; ++i) {
            float val = 0.0f;
            if (tid < i) {
                float acc = 0.0f;
                for (int p = tid; p < i; ++p) {
                    acc = fmaf(s_T[i][p], s_T[p][tid], acc);
                }
                val = -acc;
            }
            __syncthreads();
            if (tid < i) {
                s_T[i][tid] = val;
            }
            __syncthreads();
        }
    }

    // 7. Write out_K_end_T[128, 48] = exp(Gamma[15] - Gamma[i/3]) * s_K[i, k] (coalesced!)
    float* k_end_t_out = d_K_end_T + static_cast<int64_t>(chunk_id) * (K_DIM * M);
    float gamma_end = s_gamma[B - 1];
    float k_end_sc0 = expf(gamma_end - s_gamma[lane / 3]);
    float k_end_sc1 = (lane < 16) ? expf(gamma_end - s_gamma[(lane + 32) / 3]) : 0.0f;
    #pragma unroll
    for (int ki = 0; ki < 32; ++ki) {
        int k = warp * 32 + ki;
        float* dst = k_end_t_out + k * M;
        dst[lane] = s_K[lane][k] * k_end_sc0;
        if (lane < 16) {
            dst[lane + 32] = s_K[lane + 32][k] * k_end_sc1;
        }
    }
    __syncthreads();

    // 8. Scale s_K in-place -> K_tilde[48, 128] = (beta[i] * exp(Gamma[i/3])) * s_K[i, :]
    #pragma unroll
    for (int ri = 0; ri < 12; ++ri) {
        int i = warp * 12 + ri;
        float sc = s_beta[i] * expf(s_gamma[i / 3]);
        s_K[i][lane * 4 + 0] *= sc;
        s_K[i][lane * 4 + 1] *= sc;
        s_K[i][lane * 4 + 2] *= sc;
        s_K[i][lane * 4 + 3] *= sc;
    }
    __syncthreads();

    // 9. Compute out_W[48, 128] = s_T[48, 48] x K_tilde[48, 128] (48 tiles -> 12/warp!)
    float* w_out = d_W + static_cast<int64_t>(chunk_id) * (M * K_DIM);
    #pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        int m0 = mt * 16;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int n0 = (warp * 4 + ni) * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_T[m0 + g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_T[m0 + g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_T[m0 + g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_T[m0 + g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_K[k0 + r    ][n0 + g]);
                uint32_t b1 = f32_to_tf32(s_K[k0 + r + 4][n0 + g]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            if constexpr (VEC_IO) {
                *reinterpret_cast<float2*>(w_out + (m0 + g    ) * K_DIM + col0) = make_float2(c0, c1);
                *reinterpret_cast<float2*>(w_out + (m0 + g + 8) * K_DIM + col0) = make_float2(c2, c3);
            } else {
                w_out[(m0 + g    ) * K_DIM + col0    ] = c0;
                w_out[(m0 + g    ) * K_DIM + col0 + 1] = c1;
                w_out[(m0 + g + 8) * K_DIM + col0    ] = c2;
                w_out[(m0 + g + 8) * K_DIM + col0 + 1] = c3;
            }
        }
    }
    __syncthreads();

    // 10. Reuse s_K to load V_tilde[48, 64] = beta[i] * V[i, :]
    #pragma unroll
    for (int ri = 0; ri < 12; ++ri) {
        int i   = warp * 12 + ri;
        int tau = i / 3;
        int hr  = i - tau * 3;
        float sc = s_beta[i];
        float v0 = 0.0f, v1 = 0.0f;
        if constexpr (VEC_IO) {
            if (tau < b_act) {
                const __nv_bfloat162* vp2 = reinterpret_cast<const __nv_bfloat162*>(
                    qkv_conv + static_cast<int64_t>(t0 + tau) * CONV_DIM +
                    V_OFF + (head * H_STEPS + hr) * V_DIM);
                float2 vf = __bfloat1622float2(vp2[lane]);
                v0 = vf.x * sc;
                v1 = vf.y * sc;
            }
            *reinterpret_cast<float2*>(&s_K[i][lane * 2]) = make_float2(v0, v1);
        } else {
            if (tau < b_act) {
                const __nv_bfloat16* vp = qkv_conv + static_cast<int64_t>(t0 + tau) * CONV_DIM +
                                          V_OFF + (head * H_STEPS + hr) * V_DIM;
                v0 = __bfloat162float(vp[lane]) * sc;
                v1 = __bfloat162float(vp[lane + 32]) * sc;
            }
            s_K[i][lane]      = v0;
            s_K[i][lane + 32] = v1;
        }
    }
    __syncthreads();

    // 11. Compute out_U_bar_T[64, 48] = (s_T[48, 48] x V_tilde[48, 64])^T (24 tiles -> 6/warp!)
    float* u_bar_t_out = d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M);
    #pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        int m0 = mt * 16;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = (warp * 2 + ni) * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_T[m0 + g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_T[m0 + g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_T[m0 + g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_T[m0 + g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_K[k0 + r    ][n0 + g]);
                uint32_t b1 = f32_to_tf32(s_K[k0 + r + 4][n0 + g]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (UBAR_BLK) {
                // U2: Blocked [chunk_id, v_tile(4), m(48), vl(16)] -> aligned coalesced float2 stores!
                int vl0 = ni * 8 + 2 * r;
                float* tile_dst = u_bar_t_out + warp * (M * 16);
                *reinterpret_cast<float2*>(tile_dst + (m0 + g    ) * 16 + vl0) = make_float2(c0, c1);
                *reinterpret_cast<float2*>(tile_dst + (m0 + g + 8) * 16 + vl0) = make_float2(c2, c3);
            } else {
                int v0 = n0 + 2 * r;
                int v1 = v0 + 1;
                u_bar_t_out[v0 * M + (m0 + g    )] = c0;
                u_bar_t_out[v1 * M + (m0 + g    )] = c1;
                u_bar_t_out[v0 * M + (m0 + g + 8)] = c2;
                u_bar_t_out[v1 * M + (m0 + g + 8)] = c3;
            }
        }
    }
}

// ============================================================================
// Round 5 Bet 1: Fused Causal Conv1d (k=4) + SiLU -> WY Chunk-16 Prep Kernel!
//   - Eliminates 8.474 GB/4K DRAM round-trip of gdp_qkv_conv + 66-CTA serial conv1d!
//   - Same 45,056 B SMEM (0 extra SMEM -> 2 CTAs/SM), exact FMA + BF16 rounding (0 bit diffs!)
//   - Phase Q/K: Warp 0 = Q (128 ch), Warps 1..3 = K ranks 0..2 (128 ch each, uint2 loads)
//   - Phase V:   Warps 0..2 = V ranks 0..2 (64 ch each, uint32_t loads) into reused s_K
// ============================================================================
template <int N_HEADS = 24>
__launch_bounds__(128, 2)
__global__ void gdp_wy_prep_chunk16_fused_conv_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,     // [T_total, in_row_stride]
    int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w,     // [conv_dim, 4]
    const __nv_bfloat16* __restrict__ conv_state, // [conv_dim, 3] (read-only!)
    int t_off,                                    // macro-chunk global token offset
    const __nv_bfloat16* __restrict__ decay_beta, // [T_macro, N_HEADS * 4]
    const __nv_bfloat16* __restrict__ A_log,      // [N_HEADS]
    const __nv_bfloat16* __restrict__ dt_bias,    // [N_HEADS]
    float* __restrict__ d_W,                      // [N_HEADS * num_chunks, 48, 128]
    float* __restrict__ d_K_end_T,                // [N_HEADS * num_chunks, 128, 48]
    float* __restrict__ d_U_bar_T,                // [N_HEADS * num_chunks, 64, 48]
    float* __restrict__ d_Q_dec,                  // [N_HEADS * num_chunks, 16, 128]
    float* __restrict__ d_M_attn,                 // [N_HEADS * num_chunks, 16, 48]
    float* __restrict__ d_g_end,                  // [N_HEADS * num_chunks]
    int T_macro, int num_chunks,
    float decay_lower_bound)
{
    constexpr int K_DIM     = 128;
    constexpr int V_DIM     = 64;
    constexpr int H_STEPS   = 3;
    constexpr int B         = 16;
    constexpr int M         = 48;
    constexpr int Q_OFF     = 0;
    constexpr int K_OFF     = N_HEADS * K_DIM;
    constexpr int V_OFF     = N_HEADS * (K_DIM + H_STEPS * K_DIM);
    constexpr int DB_DIM    = N_HEADS * (1 + H_STEPS);
    constexpr float Q_SCALE = 0.08838834764831845f;
    constexpr float L2_EPS  = 1e-6f;

    int c    = blockIdx.x;
    int head = blockIdx.y;
    if (c >= num_chunks || head >= N_HEADS) return;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int r    = lane & 3;

    int t0      = c * B;
    int t_start = t_off + t0;
    int b_act   = T_macro - t0;
    if (b_act > B) b_act = B;
    const int chunk_id = head * num_chunks + c;

    __shared__ float s_K[M][132];   // 25,344 B (reused for V_tilde[48][68] in Phase V!)
    __shared__ float s_T[M][52];    //  9,984 B
    __shared__ union {
        float Q[B][132];            //  8,448 B
        float L_pack[M * (M - 1) / 2]; // 4,512 B
    } s_QL;
    __shared__ float s_gamma[B];    //     64 B
    __shared__ float s_beta[M];     //    192 B

    // 1. Decay prefix sum Gamma[0..15] & beta[0..47]
    if (tid == 0) {
        float a_neg_exp = -expf(__bfloat162float(A_log[head]));
        float dt_b      = __bfloat162float(dt_bias[head]);
        float acc = 0.0f;
        for (int tau = 0; tau < B; ++tau) {
            if (tau < b_act) {
                float d_raw = __bfloat162float(decay_beta[static_cast<int64_t>(t0 + tau) * DB_DIM + head]) + dt_b;
                float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
                if (decay_lower_bound > -1e8f) {
                    acc += fmaxf(a_neg_exp * sp, decay_lower_bound);
                } else {
                    acc += a_neg_exp * sp;
                }
            }
            s_gamma[tau] = acc;
        }
        d_g_end[chunk_id] = expf(acc);
    }
    if (tid < M) {
        int tau = tid / 3;
        int hr  = tid - tau * 3;
        if (tau < b_act) {
            float br = __bfloat162float(decay_beta[static_cast<int64_t>(t0 + tau) * DB_DIM + N_HEADS + head * H_STEPS + hr]);
            s_beta[tid] = sigmoidf_fast(br);
        } else {
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    // 2+3 Fused: Causal Conv1d (k=4) + SiLU + BF16 round + L2-Norm for Q (warp 0) & K[0..2] (warps 1..3)!
    {
        const int ch_base = (warp == 0)
            ? (Q_OFF + head * K_DIM)
            : (K_OFF + (head * H_STEPS + (warp - 1)) * K_DIM);
        const int ch4 = ch_base + lane * 4;

        // Load 4-tap conv weights for 4 contiguous channels (packed BF16 uint2 per channel)
        const uint2* cw_ptr = reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(ch4) * 4);
        uint2 cw0 = cw_ptr[0];
        uint2 cw1 = cw_ptr[1];
        uint2 cw2 = cw_ptr[2];
        uint2 cw3 = cw_ptr[3];

        auto load_qkv4 = [&](int t_abs) -> uint2 {
            if (t_abs < 0) {
                int hi = t_abs + 3; // 0, 1, or 2
                __nv_bfloat162 p01 = __halves2bfloat162(
                    conv_state[static_cast<int64_t>(ch4 + 0) * 3 + hi],
                    conv_state[static_cast<int64_t>(ch4 + 1) * 3 + hi]);
                __nv_bfloat162 p23 = __halves2bfloat162(
                    conv_state[static_cast<int64_t>(ch4 + 2) * 3 + hi],
                    conv_state[static_cast<int64_t>(ch4 + 3) * 3 + hi]);
                uint2 res;
                res.x = *reinterpret_cast<uint32_t*>(&p01);
                res.y = *reinterpret_cast<uint32_t*>(&p23);
                return res;
            }
            return *reinterpret_cast<const uint2*>(qkv_in + static_cast<int64_t>(t_abs) * in_row_stride + ch4);
        };

        auto eval_conv_ch = [](float s0, float s1, float s2, float x, uint2 cw) -> float {
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.y));
            float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
            return __bfloat162float(__float2bfloat16(siluf_fast(y)));
        };

        uint2 h0 = load_qkv4(t_start - 3);
        uint2 h1 = load_qkv4(t_start - 2);
        uint2 h2 = load_qkv4(t_start - 1);

        float* q_dec_out = d_Q_dec + static_cast<int64_t>(chunk_id) * (B * K_DIM);

        #pragma unroll 1
        for (int tau = 0; tau < B; ++tau) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float dec = 0.0f;
            if (tau < b_act) {
                uint2 xr = *reinterpret_cast<const uint2*>(
                    qkv_in + static_cast<int64_t>(t_start + tau) * in_row_stride + ch4);
                float2 s0_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0.x));
                float2 s0_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0.y));
                float2 s1_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1.x));
                float2 s1_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1.y));
                float2 s2_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2.x));
                float2 s2_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2.y));
                float2 x_01  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
                float2 x_23  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));

                v0 = eval_conv_ch(s0_01.x, s1_01.x, s2_01.x, x_01.x, cw0);
                v1 = eval_conv_ch(s0_01.y, s1_01.y, s2_01.y, x_01.y, cw1);
                v2 = eval_conv_ch(s0_23.x, s1_23.x, s2_23.x, x_23.x, cw2);
                v3 = eval_conv_ch(s0_23.y, s1_23.y, s2_23.y, x_23.y, cw3);

                h0 = h1; h1 = h2; h2 = xr;

                float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
                float inv = rsqrtf(ss + L2_EPS);
                if (warp == 0) {
                    inv *= Q_SCALE;
                    dec = expf(s_gamma[tau]);
                }
                v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
            }
            if (warp == 0) {
                s_QL.Q[tau][lane * 4 + 0] = v0;
                s_QL.Q[tau][lane * 4 + 1] = v1;
                s_QL.Q[tau][lane * 4 + 2] = v2;
                s_QL.Q[tau][lane * 4 + 3] = v3;
                *reinterpret_cast<float4*>(q_dec_out + tau * K_DIM + lane * 4) =
                    make_float4(v0 * dec, v1 * dec, v2 * dec, v3 * dec);
            } else {
                int i = tau * 3 + (warp - 1);
                s_K[i][lane * 4 + 0] = v0;
                s_K[i][lane * 4 + 1] = v1;
                s_K[i][lane * 4 + 2] = v2;
                s_K[i][lane * 4 + 3] = v3;
            }
        }
    }
    __syncthreads();

    // 4. Compute M_attn[16, 48] = causal(exp(Gamma[tau] - Gamma[j/3]) * (s_Q * s_K^T))
    float* m_attn_out = d_M_attn + static_cast<int64_t>(chunk_id) * (B * M);
    for (int nt = warp; nt < 6; nt += 4) {
        int n0 = nt * 8;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int k0 = ks * 8;
            uint32_t a0 = f32_to_tf32(s_QL.Q[g    ][k0 + r    ]);
            uint32_t a1 = f32_to_tf32(s_QL.Q[g + 8][k0 + r    ]);
            uint32_t a2 = f32_to_tf32(s_QL.Q[g    ][k0 + r + 4]);
            uint32_t a3 = f32_to_tf32(s_QL.Q[g + 8][k0 + r + 4]);
            uint32_t b0 = f32_to_tf32(s_K[n0 + g][k0 + r    ]);
            uint32_t b1 = f32_to_tf32(s_K[n0 + g][k0 + r + 4]);
            mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        int col0 = n0 + 2 * r;
        int col1 = col0 + 1;
        int row0 = g;
        int row1 = g + 8;
        float g_c0 = s_gamma[col0 / 3];
        float g_c1 = s_gamma[col1 / 3];
        float m00 = (col0 <= 3 * row0 + 2) ? (c0 * expf(s_gamma[row0] - g_c0)) : 0.0f;
        float m01 = (col1 <= 3 * row0 + 2) ? (c1 * expf(s_gamma[row0] - g_c1)) : 0.0f;
        float m10 = (col0 <= 3 * row1 + 2) ? (c2 * expf(s_gamma[row1] - g_c0)) : 0.0f;
        float m11 = (col1 <= 3 * row1 + 2) ? (c3 * expf(s_gamma[row1] - g_c1)) : 0.0f;
        *reinterpret_cast<float2*>(m_attn_out + row0 * M + col0) = make_float2(m00, m01);
        *reinterpret_cast<float2*>(m_attn_out + row1 * M + col0) = make_float2(m10, m11);
    }

    // 5. Compute strictly lower L[48, 48] + identity diagonal in s_T[48][52]
    for (int idx = tid; idx < M * M; idx += 128) {
        int i = idx / M;
        int j = idx - i * M;
        if (j >= i) s_T[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    static constexpr int8_t LT_MT[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
    static constexpr int8_t LT_NT[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
    #pragma unroll
    for (int ti = 0; ti < 3; ++ti) {
        int t_idx = warp * 3 + ti;
        int m0 = LT_MT[t_idx] * 16;
        int n0 = LT_NT[t_idx] * 8;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int k0 = ks * 8;
            uint32_t a0 = f32_to_tf32(s_K[m0 + g    ][k0 + r    ]);
            uint32_t a1 = f32_to_tf32(s_K[m0 + g + 8][k0 + r    ]);
            uint32_t a2 = f32_to_tf32(s_K[m0 + g    ][k0 + r + 4]);
            uint32_t a3 = f32_to_tf32(s_K[m0 + g + 8][k0 + r + 4]);
            uint32_t b0 = f32_to_tf32(s_K[n0 + g    ][k0 + r    ]);
            uint32_t b1 = f32_to_tf32(s_K[n0 + g    ][k0 + r + 4]);
            mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        int row0 = m0 + g, row1 = m0 + g + 8;
        int col0 = n0 + 2 * r, col1 = col0 + 1;
        float gc0 = s_gamma[col0 / 3], gc1 = s_gamma[col1 / 3];
        if (row0 > col0) s_T[row0][col0] = s_beta[row0] * expf(s_gamma[row0 / 3] - gc0) * c0;
        if (row0 > col1) s_T[row0][col1] = s_beta[row0] * expf(s_gamma[row0 / 3] - gc1) * c1;
        if (row1 > col0) s_T[row1][col0] = s_beta[row1] * expf(s_gamma[row1 / 3] - gc0) * c2;
        if (row1 > col1) s_T[row1][col1] = s_beta[row1] * expf(s_gamma[row1 / 3] - gc1) * c3;
    }
    __syncthreads();

    // 6. Exact column-packed 1-warp/column right-looking inverse: s_T <- (I + L)^-1
    for (int idx = tid; idx < M * M; idx += 128) {
        int i = idx / M;
        int p = idx - i * M;
        if (p < i) {
            int col_base = (p * (95 - p)) >> 1;
            s_QL.L_pack[col_base + (i - p - 1)] = s_T[i][p];
        }
    }
    __syncthreads();
    {
        const int i0 = lane;
        const int i1 = lane + 32;
        for (int ci = 0; ci < 12; ++ci) {
            int j = (ci & 1) ? (ci * 4 + (3 - warp)) : (ci * 4 + warp);
            if (j < M - 1) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int col_base = (j * (95 - j)) >> 1;
                for (int p = j; p < M - 1; ++p) {
                    float own = (p < 32) ? -acc0 : -acc1;
                    float pivot = __shfl_sync(0xffffffffu, own, p & 31);
                    if (p == j) pivot = 1.0f;
                    const float* lp = s_QL.L_pack + col_base - p - 1;
                    if (i0 > p) acc0 = fmaf(lp[i0], pivot, acc0);
                    if (i1 < M && i1 > p) acc1 = fmaf(lp[i1], pivot, acc1);
                    col_base += (M - 1 - p);
                }
                if (i0 > j) s_T[i0][j] = -acc0;
                if (i1 < M && i1 > j) s_T[i1][j] = -acc1;
            }
        }
    }
    __syncthreads();

    // 7. Write out_K_end_T[128, 48] = exp(Gamma[15] - Gamma[i/3]) * s_K[i, k]
    float* k_end_t_out = d_K_end_T + static_cast<int64_t>(chunk_id) * (K_DIM * M);
    float gamma_end = s_gamma[B - 1];
    float k_end_sc0 = expf(gamma_end - s_gamma[lane / 3]);
    float k_end_sc1 = (lane < 16) ? expf(gamma_end - s_gamma[(lane + 32) / 3]) : 0.0f;
    #pragma unroll
    for (int ki = 0; ki < 32; ++ki) {
        int k = warp * 32 + ki;
        float* dst = k_end_t_out + k * M;
        dst[lane] = s_K[lane][k] * k_end_sc0;
        if (lane < 16) {
            dst[lane + 32] = s_K[lane + 32][k] * k_end_sc1;
        }
    }
    __syncthreads();

    // 8. Scale s_K in-place -> K_tilde[48, 128] = (beta[i] * exp(Gamma[i/3])) * s_K[i, :]
    #pragma unroll
    for (int ri = 0; ri < 12; ++ri) {
        int i = warp * 12 + ri;
        float sc = s_beta[i] * expf(s_gamma[i / 3]);
        s_K[i][lane * 4 + 0] *= sc;
        s_K[i][lane * 4 + 1] *= sc;
        s_K[i][lane * 4 + 2] *= sc;
        s_K[i][lane * 4 + 3] *= sc;
    }
    __syncthreads();

    // 9. Compute out_W[48, 128] = s_T[48, 48] x K_tilde[48, 128]
    float* w_out = d_W + static_cast<int64_t>(chunk_id) * (M * K_DIM);
    #pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        int m0 = mt * 16;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int n0 = (warp * 4 + ni) * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_T[m0 + g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_T[m0 + g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_T[m0 + g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_T[m0 + g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_K[k0 + r    ][n0 + g]);
                uint32_t b1 = f32_to_tf32(s_K[k0 + r + 4][n0 + g]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            *reinterpret_cast<float2*>(w_out + (m0 + g    ) * K_DIM + col0) = make_float2(c0, c1);
            *reinterpret_cast<float2*>(w_out + (m0 + g + 8) * K_DIM + col0) = make_float2(c2, c3);
        }
    }
    __syncthreads();

    // 10 Fused: Causal Conv1d + SiLU + BF16 round + beta scaling for V[0..2] (warps 0..2) -> reused s_K!
    if (warp < 3) {
        const int hr  = warp;
        const int ch2 = V_OFF + (head * H_STEPS + hr) * V_DIM + lane * 2;
        const uint2* cw_ptr = reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(ch2) * 4);
        uint2 cw0 = cw_ptr[0];
        uint2 cw1 = cw_ptr[1];

        auto load_v2 = [&](int t_abs) -> uint32_t {
            if (t_abs < 0) {
                int hi = t_abs + 3;
                __nv_bfloat162 p01 = __halves2bfloat162(
                    conv_state[static_cast<int64_t>(ch2 + 0) * 3 + hi],
                    conv_state[static_cast<int64_t>(ch2 + 1) * 3 + hi]);
                return *reinterpret_cast<uint32_t*>(&p01);
            }
            return *reinterpret_cast<const uint32_t*>(qkv_in + static_cast<int64_t>(t_abs) * in_row_stride + ch2);
        };

        auto eval_conv_ch = [](float s0, float s1, float s2, float x, uint2 cw) -> float {
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.y));
            float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
            return __bfloat162float(__float2bfloat16(siluf_fast(y)));
        };

        uint32_t h0 = load_v2(t_start - 3);
        uint32_t h1 = load_v2(t_start - 2);
        uint32_t h2 = load_v2(t_start - 1);

        #pragma unroll 1
        for (int tau = 0; tau < B; ++tau) {
            int i = tau * 3 + hr;
            float v0 = 0.0f, v1 = 0.0f;
            if (tau < b_act) {
                uint32_t xr = *reinterpret_cast<const uint32_t*>(
                    qkv_in + static_cast<int64_t>(t_start + tau) * in_row_stride + ch2);
                float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0));
                float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1));
                float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2));
                float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr));
                float sc = s_beta[i];
                v0 = eval_conv_ch(s0.x, s1.x, s2.x, xf.x, cw0) * sc;
                v1 = eval_conv_ch(s0.y, s1.y, s2.y, xf.y, cw1) * sc;
                h0 = h1; h1 = h2; h2 = xr;
            }
            *reinterpret_cast<float2*>(&s_K[i][lane * 2]) = make_float2(v0, v1);
        }
    }
    __syncthreads();

    // 11. Compute out_U_bar_T[64, 48] = (s_T[48, 48] x V_tilde[48, 64])^T
    float* u_bar_t_out = d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M);
    #pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        int m0 = mt * 16;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = (warp * 2 + ni) * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_T[m0 + g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_T[m0 + g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_T[m0 + g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_T[m0 + g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_K[k0 + r    ][n0 + g]);
                uint32_t b1 = f32_to_tf32(s_K[k0 + r + 4][n0 + g]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            int v0 = n0 + 2 * r;
            int v1 = v0 + 1;
            u_bar_t_out[v0 * M + (m0 + g    )] = c0;
            u_bar_t_out[v1 * M + (m0 + g    )] = c1;
            u_bar_t_out[v0 * M + (m0 + g + 8)] = c2;
            u_bar_t_out[v1 * M + (m0 + g + 8)] = c3;
        }
    }
}

// Round 14 Bet 1: 256-thread (8-warp) High-Occupancy GDP WY Prep Kernel for TP=2 Flash (N_HEADS == 20)!
// Key wins (0 MiB new RAM, same 44 KiB SMEM -> 2 CTAs/SM = 16 warps/SM, 0-bit exact vs v1):
//   1. 256 threads (8 warps) doubles occupancy & parallelism across Steps 2..11 (2x shorter Q/K/V conv1d loops,
//      fused 18-tile Step 4+5 M_attn+L with zero idle warps, 6-iter snake triangular inverse vs 12-iter).
//   2. Step 7 K_end_T uses bank-conflict-free float4 LDS.128 loads (4x fewer LDS ops).
//   3. Step 11 U_bar_T transposes through existing s_QL (0 extra SMEM, 0 __syncthreads) -> 100% coalesced STG.128!
//   4. Prep-local TF32 bit pre-conversion in SMEM for Q, s_T, K_tilde, V_tilde (0-bit identical FP32 global outputs).
template <int N_HEADS = 20>
__launch_bounds__(256, 2)
__global__ void gdp_wy_prep_chunk16_fused_conv_v2_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,     // [T_total, in_row_stride]
    int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w,     // [conv_dim, 4]
    const __nv_bfloat16* __restrict__ conv_state, // [conv_dim, 3] (read-only!)
    int t_off,                                    // macro-chunk global token offset
    const __nv_bfloat16* __restrict__ decay_beta, // [T_macro, N_HEADS * 4]
    const __nv_bfloat16* __restrict__ A_log,      // [N_HEADS]
    const __nv_bfloat16* __restrict__ dt_bias,    // [N_HEADS]
    float* __restrict__ d_W,                      // [N_HEADS * num_chunks, 48, 128]
    float* __restrict__ d_K_end_T,                // [N_HEADS * num_chunks, 128, 48]
    float* __restrict__ d_U_bar_T,                // [N_HEADS * num_chunks, 64, 48]
    float* __restrict__ d_Q_dec,                  // [N_HEADS * num_chunks, 16, 128]
    float* __restrict__ d_M_attn,                 // [N_HEADS * num_chunks, 16, 48]
    float* __restrict__ d_g_end,                  // [N_HEADS * num_chunks]
    int T_macro, int num_chunks,
    float decay_lower_bound)
{
    constexpr int K_DIM     = 128;
    constexpr int V_DIM     = 64;
    constexpr int H_STEPS   = 3;
    constexpr int B         = 16;
    constexpr int M         = 48;
    constexpr int Q_OFF     = 0;
    constexpr int K_OFF     = N_HEADS * K_DIM;
    constexpr int V_OFF     = N_HEADS * (K_DIM + H_STEPS * K_DIM);
    constexpr int DB_DIM    = N_HEADS * (1 + H_STEPS);
    constexpr float Q_SCALE = 0.08838834764831845f;
    constexpr float L2_EPS  = 1e-6f;

    int c    = blockIdx.x;
    int head = blockIdx.y;
    if (c >= num_chunks || head >= N_HEADS) return;

    int tid  = threadIdx.x;
    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;
    int g    = lane >> 2;
    int r    = lane & 3;

    int t0      = c * B;
    int t_start = t_off + t0;
    int b_act   = T_macro - t0;
    if (b_act > B) b_act = B;
    const int chunk_id = head * num_chunks + c;

    __shared__ union {
        float    f[M][132];
        uint32_t u[M][132];
    } s_K;                          // 25,344 B (K -> K_tilde_tf32 -> V_tilde_tf32)
    __shared__ union {
        float    f[M][52];
        uint32_t u[M][52];
    } s_T;                          //  9,984 B (L+I -> (I+L)^-1 -> TF32)
    __shared__ union {
        uint32_t Q_tf32[B][132];    //  8,448 B
        float    L_pack[M * (M - 1) / 2]; // 4,512 B
        float    U_tile[8][8][17];  //  4,352 B (per-warp coalesced U_bar_T transpose!)
    } s_QL;
    __shared__ float s_gamma[B];    //     64 B
    __shared__ float s_beta[M];     //    192 B

    // 1. Decay prefix sum Gamma[0..15] & beta[0..47]
    if (tid == 0) {
        float a_neg_exp = -expf(__bfloat162float(A_log[head]));
        float dt_b      = __bfloat162float(dt_bias[head]);
        float acc = 0.0f;
        for (int tau = 0; tau < B; ++tau) {
            if (tau < b_act) {
                float d_raw = __bfloat162float(decay_beta[static_cast<int64_t>(t0 + tau) * DB_DIM + head]) + dt_b;
                float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
                if (decay_lower_bound > -1e8f) {
                    acc += fmaxf(a_neg_exp * sp, decay_lower_bound);
                } else {
                    acc += a_neg_exp * sp;
                }
            }
            s_gamma[tau] = acc;
        }
        d_g_end[chunk_id] = expf(acc);
    }
    if (tid < M) {
        int tau = tid / 3;
        int hr  = tid - tau * 3;
        if (tau < b_act) {
            float br = __bfloat162float(decay_beta[static_cast<int64_t>(t0 + tau) * DB_DIM + N_HEADS + head * H_STEPS + hr]);
            s_beta[tid] = sigmoidf_fast(br);
        } else {
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    // 2+3 Fused (8 warps -> 2x shorter loop!): Warps 0..3 handle tau=0..7, Warps 4..7 handle tau=8..15!
    {
        const int role    = warp & 3;   // 0=Q, 1..3=K[0..2]
        const int half    = warp >> 2;  // 0=[0..7], 1=[8..15]
        const int tau_beg = half * 8;
        const int ch_base = (role == 0)
            ? (Q_OFF + head * K_DIM)
            : (K_OFF + (head * H_STEPS + (role - 1)) * K_DIM);
        const int ch4 = ch_base + lane * 4;

        const uint2* cw_ptr = reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(ch4) * 4);
        uint2 cw0 = cw_ptr[0];
        uint2 cw1 = cw_ptr[1];
        uint2 cw2 = cw_ptr[2];
        uint2 cw3 = cw_ptr[3];

        auto load_qkv4 = [&](int t_abs) -> uint2 {
            if (t_abs < 0) {
                int hi = t_abs + 3;
                __nv_bfloat162 p01 = __halves2bfloat162(
                    conv_state[static_cast<int64_t>(ch4 + 0) * 3 + hi],
                    conv_state[static_cast<int64_t>(ch4 + 1) * 3 + hi]);
                __nv_bfloat162 p23 = __halves2bfloat162(
                    conv_state[static_cast<int64_t>(ch4 + 2) * 3 + hi],
                    conv_state[static_cast<int64_t>(ch4 + 3) * 3 + hi]);
                uint2 res;
                res.x = *reinterpret_cast<uint32_t*>(&p01);
                res.y = *reinterpret_cast<uint32_t*>(&p23);
                return res;
            }
            return *reinterpret_cast<const uint2*>(qkv_in + static_cast<int64_t>(t_abs) * in_row_stride + ch4);
        };

        auto eval_conv_ch = [](float s0, float s1, float s2, float x, uint2 cw) -> float {
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.y));
            float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
            return __bfloat162float(__float2bfloat16(siluf_fast(y)));
        };

        uint2 h0 = load_qkv4(t_start + tau_beg - 3);
        uint2 h1 = load_qkv4(t_start + tau_beg - 2);
        uint2 h2 = load_qkv4(t_start + tau_beg - 1);

        float* q_dec_out = d_Q_dec + static_cast<int64_t>(chunk_id) * (B * K_DIM);

        #pragma unroll 1
        for (int dt = 0; dt < 8; ++dt) {
            int tau = tau_beg + dt;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float dec = 0.0f;
            if (tau < b_act) {
                uint2 xr = *reinterpret_cast<const uint2*>(
                    qkv_in + static_cast<int64_t>(t_start + tau) * in_row_stride + ch4);
                float2 s0_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0.x));
                float2 s0_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0.y));
                float2 s1_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1.x));
                float2 s1_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1.y));
                float2 s2_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2.x));
                float2 s2_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2.y));
                float2 x_01  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
                float2 x_23  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));

                v0 = eval_conv_ch(s0_01.x, s1_01.x, s2_01.x, x_01.x, cw0);
                v1 = eval_conv_ch(s0_01.y, s1_01.y, s2_01.y, x_01.y, cw1);
                v2 = eval_conv_ch(s0_23.x, s1_23.x, s2_23.x, x_23.x, cw2);
                v3 = eval_conv_ch(s0_23.y, s1_23.y, s2_23.y, x_23.y, cw3);

                h0 = h1; h1 = h2; h2 = xr;

                float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
                float inv = rsqrtf(ss + L2_EPS);
                if (role == 0) {
                    inv *= Q_SCALE;
                    dec = expf(s_gamma[tau]);
                }
                v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
            }
            if (role == 0) {
                // Store Q directly as TF32 bits (only consumed by Step 4 HMMA) while writing exact FP32 Q_dec!
                *reinterpret_cast<uint4*>(&s_QL.Q_tf32[tau][lane * 4]) =
                    make_uint4(f32_to_tf32(v0), f32_to_tf32(v1), f32_to_tf32(v2), f32_to_tf32(v3));
                *reinterpret_cast<float4*>(q_dec_out + tau * K_DIM + lane * 4) =
                    make_float4(v0 * dec, v1 * dec, v2 * dec, v3 * dec);
            } else {
                int i = tau * 3 + (role - 1);
                *reinterpret_cast<float4*>(&s_K.f[i][lane * 4]) = make_float4(v0, v1, v2, v3);
            }
        }
    }
    // Initialize upper triangle + diagonal of s_T[48][48] before the sync (disjoint from Step 5 writes!)
    for (int idx = tid; idx < M * M; idx += 256) {
        int i = idx / M;
        int j = idx - i * M;
        if (j >= i) s_T.f[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // 4+5 Fused across ALL 8 warps (18 HMMA tiles total: 6 for M_attn + 12 for strictly lower L)!
    // Zero idle warps and zero extra barrier between Step 4 and Step 5!
    {
        float* m_attn_out = d_M_attn + static_cast<int64_t>(chunk_id) * (B * M);
        static constexpr int8_t LT_MT[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
        static constexpr int8_t LT_NT[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
        for (int task = warp; task < 18; task += 8) {
            if (task < 6) {
                int n0 = task * 8;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    int k0 = ks * 8;
                    uint32_t a0 = s_QL.Q_tf32[g    ][k0 + r    ];
                    uint32_t a1 = s_QL.Q_tf32[g + 8][k0 + r    ];
                    uint32_t a2 = s_QL.Q_tf32[g    ][k0 + r + 4];
                    uint32_t a3 = s_QL.Q_tf32[g + 8][k0 + r + 4];
                    uint32_t b0 = f32_to_tf32(s_K.f[n0 + g][k0 + r    ]);
                    uint32_t b1 = f32_to_tf32(s_K.f[n0 + g][k0 + r + 4]);
                    mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                }
                int col0 = n0 + 2 * r;
                int col1 = col0 + 1;
                int row0 = g;
                int row1 = g + 8;
                float g_c0 = s_gamma[col0 / 3];
                float g_c1 = s_gamma[col1 / 3];
                float m00 = (col0 <= 3 * row0 + 2) ? (c0 * expf(s_gamma[row0] - g_c0)) : 0.0f;
                float m01 = (col1 <= 3 * row0 + 2) ? (c1 * expf(s_gamma[row0] - g_c1)) : 0.0f;
                float m10 = (col0 <= 3 * row1 + 2) ? (c2 * expf(s_gamma[row1] - g_c0)) : 0.0f;
                float m11 = (col1 <= 3 * row1 + 2) ? (c3 * expf(s_gamma[row1] - g_c1)) : 0.0f;
                *reinterpret_cast<float2*>(m_attn_out + row0 * M + col0) = make_float2(m00, m01);
                *reinterpret_cast<float2*>(m_attn_out + row1 * M + col0) = make_float2(m10, m11);
            } else {
                int t_idx = task - 6;
                int m0 = LT_MT[t_idx] * 16;
                int n0 = LT_NT[t_idx] * 8;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    int k0 = ks * 8;
                    uint32_t a0 = f32_to_tf32(s_K.f[m0 + g    ][k0 + r    ]);
                    uint32_t a1 = f32_to_tf32(s_K.f[m0 + g + 8][k0 + r    ]);
                    uint32_t a2 = f32_to_tf32(s_K.f[m0 + g    ][k0 + r + 4]);
                    uint32_t a3 = f32_to_tf32(s_K.f[m0 + g + 8][k0 + r + 4]);
                    uint32_t b0 = f32_to_tf32(s_K.f[n0 + g    ][k0 + r    ]);
                    uint32_t b1 = f32_to_tf32(s_K.f[n0 + g    ][k0 + r + 4]);
                    mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                }
                int row0 = m0 + g, row1 = m0 + g + 8;
                int col0 = n0 + 2 * r, col1 = col0 + 1;
                float gc0 = s_gamma[col0 / 3], gc1 = s_gamma[col1 / 3];
                if (row0 > col0) s_T.f[row0][col0] = s_beta[row0] * expf(s_gamma[row0 / 3] - gc0) * c0;
                if (row0 > col1) s_T.f[row0][col1] = s_beta[row0] * expf(s_gamma[row0 / 3] - gc1) * c1;
                if (row1 > col0) s_T.f[row1][col0] = s_beta[row1] * expf(s_gamma[row1 / 3] - gc0) * c2;
                if (row1 > col1) s_T.f[row1][col1] = s_beta[row1] * expf(s_gamma[row1 / 3] - gc1) * c3;
            }
        }
    }
    __syncthreads();

    // 6. Exact column-packed 1-warp/column right-looking inverse across 8 warps (6 iters vs 12!)
    for (int idx = tid; idx < M * M; idx += 256) {
        int i = idx / M;
        int p = idx - i * M;
        if (p < i) {
            int col_base = (p * (95 - p)) >> 1;
            s_QL.L_pack[col_base + (i - p - 1)] = s_T.f[i][p];
        }
    }
    __syncthreads();
    {
        const int i0 = lane;
        const int i1 = lane + 32;
        for (int ci = 0; ci < 6; ++ci) {
            int j = (ci & 1) ? (ci * 8 + (7 - warp)) : (ci * 8 + warp);
            if (j < M - 1) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int col_base = (j * (95 - j)) >> 1;
                for (int p = j; p < M - 1; ++p) {
                    float own = (p < 32) ? -acc0 : -acc1;
                    float pivot = __shfl_sync(0xffffffffu, own, p & 31);
                    if (p == j) pivot = 1.0f;
                    const float* lp = s_QL.L_pack + col_base - p - 1;
                    if (i0 > p) acc0 = fmaf(lp[i0], pivot, acc0);
                    if (i1 < M && i1 > p) acc1 = fmaf(lp[i1], pivot, acc1);
                    col_base += (M - 1 - p);
                }
                if (i0 > j) s_T.f[i0][j] = -acc0;
                if (i1 < M && i1 > j) s_T.f[i1][j] = -acc1;
            }
        }
    }

    // 7. Write out_K_end_T[128, 48] using bank-conflict-free float4 LDS.128 reads across 8 warps!
    // Does not read s_T or s_QL -> executes immediately without an extra barrier after Step 6!
    {
        float* k_end_t_out = d_K_end_T + static_cast<int64_t>(chunk_id) * (K_DIM * M);
        float gamma_end = s_gamma[B - 1];
        float k_end_sc0 = expf(gamma_end - s_gamma[lane / 3]);
        float k_end_sc1 = (lane < 16) ? expf(gamma_end - s_gamma[(lane + 32) / 3]) : 0.0f;
        const int k_base = warp * 16;
        #pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            int k0 = k_base + kg * 4;
            float4 v0 = *reinterpret_cast<const float4*>(&s_K.f[lane][k0]);
            k_end_t_out[(k0 + 0) * M + lane] = v0.x * k_end_sc0;
            k_end_t_out[(k0 + 1) * M + lane] = v0.y * k_end_sc0;
            k_end_t_out[(k0 + 2) * M + lane] = v0.z * k_end_sc0;
            k_end_t_out[(k0 + 3) * M + lane] = v0.w * k_end_sc0;
            if (lane < 16) {
                float4 v1 = *reinterpret_cast<const float4*>(&s_K.f[lane + 32][k0]);
                k_end_t_out[(k0 + 0) * M + lane + 32] = v1.x * k_end_sc1;
                k_end_t_out[(k0 + 1) * M + lane + 32] = v1.y * k_end_sc1;
                k_end_t_out[(k0 + 2) * M + lane + 32] = v1.z * k_end_sc1;
                k_end_t_out[(k0 + 3) * M + lane + 32] = v1.w * k_end_sc1;
            }
        }
    }
    __syncthreads();

    // 8. Scale s_K in-place -> K_tilde (TF32 bits!) AND convert s_T in-place -> TF32 bits ONCE for Steps 9 & 11!
    #pragma unroll
    for (int ri = 0; ri < 6; ++ri) {
        int i = warp * 6 + ri;
        float sc = s_beta[i] * expf(s_gamma[i / 3]);
        float4 kv = *reinterpret_cast<const float4*>(&s_K.f[i][lane * 4]);
        *reinterpret_cast<uint4*>(&s_K.u[i][lane * 4]) = make_uint4(
            f32_to_tf32(kv.x * sc), f32_to_tf32(kv.y * sc),
            f32_to_tf32(kv.z * sc), f32_to_tf32(kv.w * sc));
    }
    for (int idx = tid; idx < M * M; idx += 256) {
        int i = idx / M;
        int j = idx - i * M;
        s_T.u[i][j] = f32_to_tf32(s_T.f[i][j]);
    }
    __syncthreads();

    // 9. Compute out_W[48, 128] = s_T[48, 48] x K_tilde[48, 128] (8 warps = 6 tiles/warp, 0 TF32 converts!)
    {
        float* w_out = d_W + static_cast<int64_t>(chunk_id) * (M * K_DIM);
        #pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            int m0 = mt * 16;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int n0 = (warp * 2 + ni) * 8;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 6; ++ks) {
                    int k0 = ks * 8;
                    uint32_t a0 = s_T.u[m0 + g    ][k0 + r    ];
                    uint32_t a1 = s_T.u[m0 + g + 8][k0 + r    ];
                    uint32_t a2 = s_T.u[m0 + g    ][k0 + r + 4];
                    uint32_t a3 = s_T.u[m0 + g + 8][k0 + r + 4];
                    uint32_t b0 = s_K.u[k0 + r    ][n0 + g];
                    uint32_t b1 = s_K.u[k0 + r + 4][n0 + g];
                    mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                }
                int col0 = n0 + 2 * r;
                *reinterpret_cast<float2*>(w_out + (m0 + g    ) * K_DIM + col0) = make_float2(c0, c1);
                *reinterpret_cast<float2*>(w_out + (m0 + g + 8) * K_DIM + col0) = make_float2(c2, c3);
            }
        }
    }
    __syncthreads();

    // 10 Fused (6 warps -> 2x shorter loop!): V[0..2] Conv1d + SiLU + BF16 + beta -> s_K as TF32 bits!
    if (warp < 6) {
        const int hr      = warp % 3;
        const int half    = warp / 3;  // 0=[0..7], 1=[8..15]
        const int tau_beg = half * 8;
        const int ch2 = V_OFF + (head * H_STEPS + hr) * V_DIM + lane * 2;
        const uint2* cw_ptr = reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(ch2) * 4);
        uint2 cw0 = cw_ptr[0];
        uint2 cw1 = cw_ptr[1];

        auto load_v2 = [&](int t_abs) -> uint32_t {
            if (t_abs < 0) {
                int hi = t_abs + 3;
                __nv_bfloat162 p01 = __halves2bfloat162(
                    conv_state[static_cast<int64_t>(ch2 + 0) * 3 + hi],
                    conv_state[static_cast<int64_t>(ch2 + 1) * 3 + hi]);
                return *reinterpret_cast<uint32_t*>(&p01);
            }
            return *reinterpret_cast<const uint32_t*>(qkv_in + static_cast<int64_t>(t_abs) * in_row_stride + ch2);
        };

        auto eval_conv_ch = [](float s0, float s1, float s2, float x, uint2 cw) -> float {
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.y));
            float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
            return __bfloat162float(__float2bfloat16(siluf_fast(y)));
        };

        uint32_t h0 = load_v2(t_start + tau_beg - 3);
        uint32_t h1 = load_v2(t_start + tau_beg - 2);
        uint32_t h2 = load_v2(t_start + tau_beg - 1);

        #pragma unroll 1
        for (int dt = 0; dt < 8; ++dt) {
            int tau = tau_beg + dt;
            int i = tau * 3 + hr;
            float v0 = 0.0f, v1 = 0.0f;
            if (tau < b_act) {
                uint32_t xr = *reinterpret_cast<const uint32_t*>(
                    qkv_in + static_cast<int64_t>(t_start + tau) * in_row_stride + ch2);
                float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0));
                float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1));
                float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2));
                float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr));
                float sc = s_beta[i];
                v0 = eval_conv_ch(s0.x, s1.x, s2.x, xf.x, cw0) * sc;
                v1 = eval_conv_ch(s0.y, s1.y, s2.y, xf.y, cw1) * sc;
                h0 = h1; h1 = h2; h2 = xr;
            }
            *reinterpret_cast<uint2*>(&s_K.u[i][lane * 2]) = make_uint2(f32_to_tf32(v0), f32_to_tf32(v1));
        }
    }
    __syncthreads();

    // 11. Compute out_U_bar_T[64, 48] = (s_T[48, 48] x V_tilde[48, 64])^T (8 warps = 3 tiles/warp, 0 TF32 converts!)
    // Stage each warp's 8x16 transposed tile into s_QL.U_tile[warp][8][17] -> 100% coalesced float4 global stores!
    {
        float* u_bar_t_out = d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M);
        const int n0 = warp * 8;
        const int v_out_row = n0 + g;  // 8 V-rows owned by this warp (4 lanes per row)
        const int m_sub4    = r * 4;   // 4 float4s = 16 M-cols per row
        #pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            int m0 = mt * 16;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = s_T.u[m0 + g    ][k0 + r    ];
                uint32_t a1 = s_T.u[m0 + g + 8][k0 + r    ];
                uint32_t a2 = s_T.u[m0 + g    ][k0 + r + 4];
                uint32_t a3 = s_T.u[m0 + g + 8][k0 + r + 4];
                uint32_t b0 = s_K.u[k0 + r    ][n0 + g];
                uint32_t b1 = s_K.u[k0 + r + 4][n0 + g];
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            s_QL.U_tile[warp][2 * r    ][g    ] = c0;
            s_QL.U_tile[warp][2 * r + 1][g    ] = c1;
            s_QL.U_tile[warp][2 * r    ][g + 8] = c2;
            s_QL.U_tile[warp][2 * r + 1][g + 8] = c3;
            __syncwarp();
            float4 out4 = make_float4(
                s_QL.U_tile[warp][g][m_sub4 + 0],
                s_QL.U_tile[warp][g][m_sub4 + 1],
                s_QL.U_tile[warp][g][m_sub4 + 2],
                s_QL.U_tile[warp][g][m_sub4 + 3]);
            *reinterpret_cast<float4*>(u_bar_t_out + v_out_row * M + m0 + m_sub4) = out4;
            __syncwarp();
        }
    }
}

// Round 21 Bet 2a: Bit-exact GDP prep_v2_opt (16-lane parallel decay + unblocked hoisted Q/K conv + hoisted V-conv before Step 4).
// Verified 0 bit diffs vs prep_v2 across dlb in {-20.0, -1e9} and T%16 in {0,1,7,8,9,15}; 91 regs, 0 spills, 44,032 B SMEM (2 CTAs/SM).
// [AF:AF_GDP_SCAN_BF16] Shared impl: BF16_SLAB=true writes W, K_end_T, U_bar_T, Q_dec, M_attn in BF16 (2x smaller slab, d_g_end stays FP32).
template <int N_HEADS, bool BF16_SLAB>
__device__ __forceinline__ void gdp_wy_prep_chunk16_fused_conv_v2_opt_impl(
    const __nv_bfloat16* __restrict__ qkv_in,
    int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_state,
    int t_off,
    const __nv_bfloat16* __restrict__ decay_beta,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    typename GdpSlabType<BF16_SLAB>::type* __restrict__ d_W,
    typename GdpSlabType<BF16_SLAB>::type* __restrict__ d_K_end_T,
    typename GdpSlabType<BF16_SLAB>::type* __restrict__ d_U_bar_T,
    typename GdpSlabType<BF16_SLAB>::type* __restrict__ d_Q_dec,
    typename GdpSlabType<BF16_SLAB>::type* __restrict__ d_M_attn,
    float* __restrict__ d_g_end,
    int T_macro, int num_chunks,
    float decay_lower_bound)
{
    using SlabT = typename GdpSlabType<BF16_SLAB>::type;
// [/AF]
    constexpr int K_DIM     = 128;
    constexpr int V_DIM     = 64;
    constexpr int H_STEPS   = 3;
    constexpr int B         = 16;
    constexpr int M         = 48;
    constexpr int Q_OFF     = 0;
    constexpr int K_OFF     = N_HEADS * K_DIM;
    constexpr int V_OFF     = N_HEADS * (K_DIM + H_STEPS * K_DIM);
    constexpr int DB_DIM    = N_HEADS * (1 + H_STEPS);
    constexpr float Q_SCALE = 0.08838834764831845f;
    constexpr float L2_EPS  = 1e-6f;

    int c    = blockIdx.x;
    int head = blockIdx.y;
    if (c >= num_chunks || head >= N_HEADS) return;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int r    = lane & 3;

    int t0      = c * B;
    int t_start = t_off + t0;
    int b_act   = T_macro - t0;
    if (b_act > B) b_act = B;
    const int chunk_id = head * num_chunks + c;

    __shared__ union {
        float    f[M][132];
        uint32_t u[M][132];
    } s_K;
    __shared__ union {
        float    f[M][52];
        uint32_t u[M][52];
    } s_T;
    __shared__ union {
        uint32_t Q_tf32[B][132];
        float    L_pack[M * (M - 1) / 2];
        float    U_tile[8][8][17];
    } s_QL;
    __shared__ float s_gamma[B];
    __shared__ float s_beta[M];

    // 1. 16-lane parallel decay evaluation + exact-order lane-0 prefix sum; warps 1..2 compute beta concurrently!
    if (warp == 0) {
        float a_neg_exp = -expf(__bfloat162float(A_log[head]));
        float dt_b      = __bfloat162float(dt_bias[head]);
        if (lane < B) {
            float term = 0.0f;
            if (lane < b_act) {
                float d_raw = __bfloat162float(decay_beta[static_cast<int64_t>(t0 + lane) * DB_DIM + head]) + dt_b;
                float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
                term = (decay_lower_bound > -1e8f) ? fmaxf(a_neg_exp * sp, decay_lower_bound) : sp;
            }
            s_gamma[lane] = term;
        }
        __syncwarp();
        if (lane == 0) {
            float acc = 0.0f;
            if (decay_lower_bound > -1e8f) {
                #pragma unroll
                for (int tau = 0; tau < B; ++tau) {
                    if (tau < b_act) acc += s_gamma[tau];
                    s_gamma[tau] = acc;
                }
            } else {
                #pragma unroll
                for (int tau = 0; tau < B; ++tau) {
                    if (tau < b_act) acc += a_neg_exp * s_gamma[tau];
                    s_gamma[tau] = acc;
                }
            }
            d_g_end[chunk_id] = expf(acc);
        }
    } else if (tid >= 32 && tid < 32 + M) {
        int bi  = tid - 32;
        int tau = bi / 3;
        int hr  = bi - tau * 3;
        if (tau < b_act) {
            float br = __bfloat162float(decay_beta[static_cast<int64_t>(t0 + tau) * DB_DIM + N_HEADS + head * H_STEPS + hr]);
            s_beta[bi] = sigmoidf_fast(br);
        } else {
            s_beta[bi] = 0.0f;
        }
    }
    __syncthreads();

    const int64_t rs = in_row_stride;

    // 2+3 Fused: Hoist all 8 Q/K qkv_in loads into named registers (0 stack spills) to hide DRAM latency!
    {
        const int role    = warp & 3;
        const int half    = warp >> 2;
        const int tau_beg = half * 8;
        const int ch_base = (role == 0)
            ? (Q_OFF + head * K_DIM)
            : (K_OFF + (head * H_STEPS + (role - 1)) * K_DIM);
        const int ch4 = ch_base + lane * 4;

        const uint2* cw_ptr = reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(ch4) * 4);
        uint2 cw0 = cw_ptr[0];
        uint2 cw1 = cw_ptr[1];
        uint2 cw2 = cw_ptr[2];
        uint2 cw3 = cw_ptr[3];

        auto load_qkv4 = [&](int t_abs) -> uint2 {
            if (t_abs < 0) {
                int hi = t_abs + 3;
                __nv_bfloat162 p01 = __halves2bfloat162(
                    conv_state[static_cast<int64_t>(ch4 + 0) * 3 + hi],
                    conv_state[static_cast<int64_t>(ch4 + 1) * 3 + hi]);
                __nv_bfloat162 p23 = __halves2bfloat162(
                    conv_state[static_cast<int64_t>(ch4 + 2) * 3 + hi],
                    conv_state[static_cast<int64_t>(ch4 + 3) * 3 + hi]);
                uint2 res;
                res.x = *reinterpret_cast<uint32_t*>(&p01);
                res.y = *reinterpret_cast<uint32_t*>(&p23);
                return res;
            }
            return *reinterpret_cast<const uint2*>(qkv_in + static_cast<int64_t>(t_abs) * rs + ch4);
        };

        auto eval_conv_ch = [](float s0, float s1, float s2, float x, uint2 cw) -> float {
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.y));
            float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
            return __bfloat162float(__float2bfloat16(siluf_fast(y)));
        };

        uint2 h0 = load_qkv4(t_start + tau_beg - 3);
        uint2 h1 = load_qkv4(t_start + tau_beg - 2);
        uint2 h2 = load_qkv4(t_start + tau_beg - 1);
        const __nv_bfloat16* q_row_base = qkv_in + static_cast<int64_t>(t_start + tau_beg) * rs + ch4;
        uint2 x0 = (tau_beg + 0 < b_act) ? *reinterpret_cast<const uint2*>(q_row_base + 0 * rs) : make_uint2(0u, 0u);
        uint2 x1 = (tau_beg + 1 < b_act) ? *reinterpret_cast<const uint2*>(q_row_base + 1 * rs) : make_uint2(0u, 0u);
        uint2 x2 = (tau_beg + 2 < b_act) ? *reinterpret_cast<const uint2*>(q_row_base + 2 * rs) : make_uint2(0u, 0u);
        uint2 x3 = (tau_beg + 3 < b_act) ? *reinterpret_cast<const uint2*>(q_row_base + 3 * rs) : make_uint2(0u, 0u);
        uint2 x4 = (tau_beg + 4 < b_act) ? *reinterpret_cast<const uint2*>(q_row_base + 4 * rs) : make_uint2(0u, 0u);
        uint2 x5 = (tau_beg + 5 < b_act) ? *reinterpret_cast<const uint2*>(q_row_base + 5 * rs) : make_uint2(0u, 0u);
        uint2 x6 = (tau_beg + 6 < b_act) ? *reinterpret_cast<const uint2*>(q_row_base + 6 * rs) : make_uint2(0u, 0u);
        uint2 x7 = (tau_beg + 7 < b_act) ? *reinterpret_cast<const uint2*>(q_row_base + 7 * rs) : make_uint2(0u, 0u);

        SlabT* q_dec_out = d_Q_dec + static_cast<int64_t>(chunk_id) * (B * K_DIM);

        auto step_qk = [&](int dt, uint2 xr) {
            int tau = tau_beg + dt;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float dec = 0.0f;
            if (tau < b_act) {
                float2 s0_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0.x));
                float2 s0_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0.y));
                float2 s1_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1.x));
                float2 s1_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1.y));
                float2 s2_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2.x));
                float2 s2_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2.y));
                float2 x_01  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
                float2 x_23  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));

                v0 = eval_conv_ch(s0_01.x, s1_01.x, s2_01.x, x_01.x, cw0);
                v1 = eval_conv_ch(s0_01.y, s1_01.y, s2_01.y, x_01.y, cw1);
                v2 = eval_conv_ch(s0_23.x, s1_23.x, s2_23.x, x_23.x, cw2);
                v3 = eval_conv_ch(s0_23.y, s1_23.y, s2_23.y, x_23.y, cw3);

                h0 = h1; h1 = h2; h2 = xr;

                float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
                float inv = rsqrtf(ss + L2_EPS);
                if (role == 0) {
                    inv *= Q_SCALE;
                    dec = expf(s_gamma[tau]);
                }
                v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
            }
            if (role == 0) {
                *reinterpret_cast<uint4*>(&s_QL.Q_tf32[tau][lane * 4]) =
                    make_uint4(f32_to_tf32(v0), f32_to_tf32(v1), f32_to_tf32(v2), f32_to_tf32(v3));
                // [AF:AF_GDP_SCAN_BF16]
                if constexpr (BF16_SLAB) {
                    *reinterpret_cast<uint2*>(q_dec_out + tau * K_DIM + lane * 4) = make_uint2(
                        f32x2_to_bf16x2_u32(v0 * dec, v1 * dec),
                        f32x2_to_bf16x2_u32(v2 * dec, v3 * dec));
                } else {
                    *reinterpret_cast<float4*>(q_dec_out + tau * K_DIM + lane * 4) =
                        make_float4(v0 * dec, v1 * dec, v2 * dec, v3 * dec);
                }
                // [/AF]
            } else {
                int i = tau * 3 + (role - 1);
                *reinterpret_cast<float4*>(&s_K.f[i][lane * 4]) = make_float4(v0, v1, v2, v3);
            }
        };

        step_qk(0, x0); step_qk(1, x1); step_qk(2, x2); step_qk(3, x3);
        step_qk(4, x4); step_qk(5, x5); step_qk(6, x6); step_qk(7, x7);
    }

    // Hoist 11 V-conv loads before Step 4 so their DRAM latency hides behind Steps 4..9!
    uint32_t vh0 = 0u, vh1 = 0u, vh2 = 0u;
    uint32_t vx0 = 0u, vx1 = 0u, vx2 = 0u, vx3 = 0u, vx4 = 0u, vx5 = 0u, vx6 = 0u, vx7 = 0u;
    if (warp < 6) {
        const int v_hr      = warp % 3;
        const int v_half    = warp / 3;
        const int v_tau_beg = v_half * 8;
        const int ch2 = V_OFF + (head * H_STEPS + v_hr) * V_DIM + lane * 2;
        auto load_v2 = [&](int t_abs) -> uint32_t {
            if (t_abs < 0) {
                int hi = t_abs + 3;
                __nv_bfloat162 p01 = __halves2bfloat162(
                    conv_state[static_cast<int64_t>(ch2 + 0) * 3 + hi],
                    conv_state[static_cast<int64_t>(ch2 + 1) * 3 + hi]);
                return *reinterpret_cast<uint32_t*>(&p01);
            }
            return *reinterpret_cast<const uint32_t*>(qkv_in + static_cast<int64_t>(t_abs) * rs + ch2);
        };
        vh0 = load_v2(t_start + v_tau_beg - 3);
        vh1 = load_v2(t_start + v_tau_beg - 2);
        vh2 = load_v2(t_start + v_tau_beg - 1);
        const __nv_bfloat16* v_row_base = qkv_in + static_cast<int64_t>(t_start + v_tau_beg) * rs + ch2;
        if (v_tau_beg + 0 < b_act) vx0 = *reinterpret_cast<const uint32_t*>(v_row_base + 0 * rs);
        if (v_tau_beg + 1 < b_act) vx1 = *reinterpret_cast<const uint32_t*>(v_row_base + 1 * rs);
        if (v_tau_beg + 2 < b_act) vx2 = *reinterpret_cast<const uint32_t*>(v_row_base + 2 * rs);
        if (v_tau_beg + 3 < b_act) vx3 = *reinterpret_cast<const uint32_t*>(v_row_base + 3 * rs);
        if (v_tau_beg + 4 < b_act) vx4 = *reinterpret_cast<const uint32_t*>(v_row_base + 4 * rs);
        if (v_tau_beg + 5 < b_act) vx5 = *reinterpret_cast<const uint32_t*>(v_row_base + 5 * rs);
        if (v_tau_beg + 6 < b_act) vx6 = *reinterpret_cast<const uint32_t*>(v_row_base + 6 * rs);
        if (v_tau_beg + 7 < b_act) vx7 = *reinterpret_cast<const uint32_t*>(v_row_base + 7 * rs);
    }

    for (int idx = tid; idx < M * M; idx += 256) {
        int i = idx / M;
        int j = idx - i * M;
        if (j >= i) s_T.f[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // 4+5 Fused across ALL 8 warps
    {
        SlabT* m_attn_out = d_M_attn + static_cast<int64_t>(chunk_id) * (B * M);
        static constexpr int8_t LT_MT[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
        static constexpr int8_t LT_NT[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
        for (int task = warp; task < 18; task += 8) {
            if (task < 6) {
                int n0 = task * 8;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    int k0 = ks * 8;
                    uint32_t a0 = s_QL.Q_tf32[g    ][k0 + r    ];
                    uint32_t a1 = s_QL.Q_tf32[g + 8][k0 + r    ];
                    uint32_t a2 = s_QL.Q_tf32[g    ][k0 + r + 4];
                    uint32_t a3 = s_QL.Q_tf32[g + 8][k0 + r + 4];
                    uint32_t b0 = f32_to_tf32(s_K.f[n0 + g][k0 + r    ]);
                    uint32_t b1 = f32_to_tf32(s_K.f[n0 + g][k0 + r + 4]);
                    mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                }
                int col0 = n0 + 2 * r;
                int col1 = col0 + 1;
                int row0 = g;
                int row1 = g + 8;
                float g_c0 = s_gamma[col0 / 3];
                float g_c1 = s_gamma[col1 / 3];
                float m00 = (col0 <= 3 * row0 + 2) ? (c0 * expf(s_gamma[row0] - g_c0)) : 0.0f;
                float m01 = (col1 <= 3 * row0 + 2) ? (c1 * expf(s_gamma[row0] - g_c1)) : 0.0f;
                float m10 = (col0 <= 3 * row1 + 2) ? (c2 * expf(s_gamma[row1] - g_c0)) : 0.0f;
                float m11 = (col1 <= 3 * row1 + 2) ? (c3 * expf(s_gamma[row1] - g_c1)) : 0.0f;
                // [AF:AF_GDP_SCAN_BF16]
                if constexpr (BF16_SLAB) {
                    *reinterpret_cast<uint32_t*>(m_attn_out + row0 * M + col0) = f32x2_to_bf16x2_u32(m00, m01);
                    *reinterpret_cast<uint32_t*>(m_attn_out + row1 * M + col0) = f32x2_to_bf16x2_u32(m10, m11);
                } else {
                    *reinterpret_cast<float2*>(m_attn_out + row0 * M + col0) = make_float2(m00, m01);
                    *reinterpret_cast<float2*>(m_attn_out + row1 * M + col0) = make_float2(m10, m11);
                }
                // [/AF]
            } else {
                int t_idx = task - 6;
                int m0 = LT_MT[t_idx] * 16;
                int n0 = LT_NT[t_idx] * 8;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    int k0 = ks * 8;
                    uint32_t a0 = f32_to_tf32(s_K.f[m0 + g    ][k0 + r    ]);
                    uint32_t a1 = f32_to_tf32(s_K.f[m0 + g + 8][k0 + r    ]);
                    uint32_t a2 = f32_to_tf32(s_K.f[m0 + g    ][k0 + r + 4]);
                    uint32_t a3 = f32_to_tf32(s_K.f[m0 + g + 8][k0 + r + 4]);
                    uint32_t b0 = f32_to_tf32(s_K.f[n0 + g    ][k0 + r    ]);
                    uint32_t b1 = f32_to_tf32(s_K.f[n0 + g    ][k0 + r + 4]);
                    mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                }
                int row0 = m0 + g, row1 = m0 + g + 8;
                int col0 = n0 + 2 * r, col1 = col0 + 1;
                float gc0 = s_gamma[col0 / 3], gc1 = s_gamma[col1 / 3];
                if (row0 > col0) s_T.f[row0][col0] = s_beta[row0] * expf(s_gamma[row0 / 3] - gc0) * c0;
                if (row0 > col1) s_T.f[row0][col1] = s_beta[row0] * expf(s_gamma[row0 / 3] - gc1) * c1;
                if (row1 > col0) s_T.f[row1][col0] = s_beta[row1] * expf(s_gamma[row1 / 3] - gc0) * c2;
                if (row1 > col1) s_T.f[row1][col1] = s_beta[row1] * expf(s_gamma[row1 / 3] - gc1) * c3;
            }
        }
    }
    __syncthreads();

    // 6. Exact column-packed right-looking inverse
    for (int idx = tid; idx < M * M; idx += 256) {
        int i = idx / M;
        int p = idx - i * M;
        if (p < i) {
            int col_base = (p * (95 - p)) >> 1;
            s_QL.L_pack[col_base + (i - p - 1)] = s_T.f[i][p];
        }
    }
    __syncthreads();
    {
        const int i0 = lane;
        const int i1 = lane + 32;
        for (int ci = 0; ci < 6; ++ci) {
            int j = (ci & 1) ? (ci * 8 + (7 - warp)) : (ci * 8 + warp);
            if (j < M - 1) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int col_base = (j * (95 - j)) >> 1;
                for (int p = j; p < M - 1; ++p) {
                    float own = (p < 32) ? -acc0 : -acc1;
                    float pivot = __shfl_sync(0xffffffffu, own, p & 31);
                    if (p == j) pivot = 1.0f;
                    const float* lp = s_QL.L_pack + col_base - p - 1;
                    if (i0 > p) acc0 = fmaf(lp[i0], pivot, acc0);
                    if (i1 < M && i1 > p) acc1 = fmaf(lp[i1], pivot, acc1);
                    col_base += (M - 1 - p);
                }
                if (i0 > j) s_T.f[i0][j] = -acc0;
                if (i1 < M && i1 > j) s_T.f[i1][j] = -acc1;
            }
        }
    }

    // 7. Write out_K_end_T
    {
        SlabT* k_end_t_out = d_K_end_T + static_cast<int64_t>(chunk_id) * (K_DIM * M);
        float gamma_end = s_gamma[B - 1];
        float k_end_sc0 = expf(gamma_end - s_gamma[lane / 3]);
        float k_end_sc1 = (lane < 16) ? expf(gamma_end - s_gamma[(lane + 32) / 3]) : 0.0f;
        const int k_base = warp * 16;
        #pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            int k0 = k_base + kg * 4;
            float4 v0 = *reinterpret_cast<const float4*>(&s_K.f[lane][k0]);
            // [AF:AF_GDP_SCAN_BF16]
            if constexpr (BF16_SLAB) {
                k_end_t_out[(k0 + 0) * M + lane] = __float2bfloat16_rn(v0.x * k_end_sc0);
                k_end_t_out[(k0 + 1) * M + lane] = __float2bfloat16_rn(v0.y * k_end_sc0);
                k_end_t_out[(k0 + 2) * M + lane] = __float2bfloat16_rn(v0.z * k_end_sc0);
                k_end_t_out[(k0 + 3) * M + lane] = __float2bfloat16_rn(v0.w * k_end_sc0);
                if (lane < 16) {
                    float4 v1 = *reinterpret_cast<const float4*>(&s_K.f[lane + 32][k0]);
                    k_end_t_out[(k0 + 0) * M + lane + 32] = __float2bfloat16_rn(v1.x * k_end_sc1);
                    k_end_t_out[(k0 + 1) * M + lane + 32] = __float2bfloat16_rn(v1.y * k_end_sc1);
                    k_end_t_out[(k0 + 2) * M + lane + 32] = __float2bfloat16_rn(v1.z * k_end_sc1);
                    k_end_t_out[(k0 + 3) * M + lane + 32] = __float2bfloat16_rn(v1.w * k_end_sc1);
                }
            } else {
                k_end_t_out[(k0 + 0) * M + lane] = v0.x * k_end_sc0;
                k_end_t_out[(k0 + 1) * M + lane] = v0.y * k_end_sc0;
                k_end_t_out[(k0 + 2) * M + lane] = v0.z * k_end_sc0;
                k_end_t_out[(k0 + 3) * M + lane] = v0.w * k_end_sc0;
                if (lane < 16) {
                    float4 v1 = *reinterpret_cast<const float4*>(&s_K.f[lane + 32][k0]);
                    k_end_t_out[(k0 + 0) * M + lane + 32] = v1.x * k_end_sc1;
                    k_end_t_out[(k0 + 1) * M + lane + 32] = v1.y * k_end_sc1;
                    k_end_t_out[(k0 + 2) * M + lane + 32] = v1.z * k_end_sc1;
                    k_end_t_out[(k0 + 3) * M + lane + 32] = v1.w * k_end_sc1;
                }
            }
            // [/AF]
        }
    }
    __syncthreads();

    // 8. Scale s_K -> K_tilde & s_T -> TF32
    #pragma unroll
    for (int ri = 0; ri < 6; ++ri) {
        int i = warp * 6 + ri;
        float sc = s_beta[i] * expf(s_gamma[i / 3]);
        float4 kv = *reinterpret_cast<const float4*>(&s_K.f[i][lane * 4]);
        *reinterpret_cast<uint4*>(&s_K.u[i][lane * 4]) = make_uint4(
            f32_to_tf32(kv.x * sc), f32_to_tf32(kv.y * sc),
            f32_to_tf32(kv.z * sc), f32_to_tf32(kv.w * sc));
    }
    for (int idx = tid; idx < M * M; idx += 256) {
        int i = idx / M;
        int j = idx - i * M;
        s_T.u[i][j] = f32_to_tf32(s_T.f[i][j]);
    }
    __syncthreads();

    // 9. Compute out_W
    {
        SlabT* w_out = d_W + static_cast<int64_t>(chunk_id) * (M * K_DIM);
        #pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            int m0 = mt * 16;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int n0 = (warp * 2 + ni) * 8;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 6; ++ks) {
                    int k0 = ks * 8;
                    uint32_t a0 = s_T.u[m0 + g    ][k0 + r    ];
                    uint32_t a1 = s_T.u[m0 + g + 8][k0 + r    ];
                    uint32_t a2 = s_T.u[m0 + g    ][k0 + r + 4];
                    uint32_t a3 = s_T.u[m0 + g + 8][k0 + r + 4];
                    uint32_t b0 = s_K.u[k0 + r    ][n0 + g];
                    uint32_t b1 = s_K.u[k0 + r + 4][n0 + g];
                    mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                }
                int col0 = n0 + 2 * r;
                // [AF:AF_GDP_SCAN_BF16]
                if constexpr (BF16_SLAB) {
                    *reinterpret_cast<uint32_t*>(w_out + (m0 + g    ) * K_DIM + col0) = f32x2_to_bf16x2_u32(c0, c1);
                    *reinterpret_cast<uint32_t*>(w_out + (m0 + g + 8) * K_DIM + col0) = f32x2_to_bf16x2_u32(c2, c3);
                } else {
                    *reinterpret_cast<float2*>(w_out + (m0 + g    ) * K_DIM + col0) = make_float2(c0, c1);
                    *reinterpret_cast<float2*>(w_out + (m0 + g + 8) * K_DIM + col0) = make_float2(c2, c3);
                }
                // [/AF]
            }
        }
    }
    __syncthreads();

    // 10. V Conv1d consuming hoisted registers vh0..vh2, vx0..vx7 (zero DRAM stalls!)
    if (warp < 6) {
        const int hr        = warp % 3;
        const int v_half    = warp / 3;
        const int v_tau_beg = v_half * 8;
        const int ch2 = V_OFF + (head * H_STEPS + hr) * V_DIM + lane * 2;
        const uint2* cw_ptr = reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(ch2) * 4);
        uint2 vcw0 = cw_ptr[0];
        uint2 vcw1 = cw_ptr[1];

        auto eval_conv_ch = [](float s0, float s1, float s2, float x, uint2 cw) -> float {
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.y));
            float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
            return __bfloat162float(__float2bfloat16(siluf_fast(y)));
        };

        auto step_v = [&](int dt, uint32_t xr) {
            int tau = v_tau_beg + dt;
            int i = tau * 3 + hr;
            float v0 = 0.0f, v1 = 0.0f;
            if (tau < b_act) {
                float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vh0));
                float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vh1));
                float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vh2));
                float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr));
                float sc = s_beta[i];
                v0 = eval_conv_ch(s0.x, s1.x, s2.x, xf.x, vcw0) * sc;
                v1 = eval_conv_ch(s0.y, s1.y, s2.y, xf.y, vcw1) * sc;
                vh0 = vh1; vh1 = vh2; vh2 = xr;
            }
            *reinterpret_cast<uint2*>(&s_K.u[i][lane * 2]) = make_uint2(f32_to_tf32(v0), f32_to_tf32(v1));
        };

        step_v(0, vx0); step_v(1, vx1); step_v(2, vx2); step_v(3, vx3);
        step_v(4, vx4); step_v(5, vx5); step_v(6, vx6); step_v(7, vx7);
    }
    __syncthreads();

    // 11. Compute out_U_bar_T
    {
        SlabT* u_bar_t_out = d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M);
        const int n0 = warp * 8;
        const int v_out_row = n0 + g;
        const int m_sub4    = r * 4;
        #pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            int m0 = mt * 16;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = s_T.u[m0 + g    ][k0 + r    ];
                uint32_t a1 = s_T.u[m0 + g + 8][k0 + r    ];
                uint32_t a2 = s_T.u[m0 + g    ][k0 + r + 4];
                uint32_t a3 = s_T.u[m0 + g + 8][k0 + r + 4];
                uint32_t b0 = s_K.u[k0 + r    ][n0 + g];
                uint32_t b1 = s_K.u[k0 + r + 4][n0 + g];
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            s_QL.U_tile[warp][2 * r    ][g    ] = c0;
            s_QL.U_tile[warp][2 * r + 1][g    ] = c1;
            s_QL.U_tile[warp][2 * r    ][g + 8] = c2;
            s_QL.U_tile[warp][2 * r + 1][g + 8] = c3;
            __syncwarp();
            // [AF:AF_GDP_SCAN_BF16]
            if constexpr (BF16_SLAB) {
                uint2 out2 = make_uint2(
                    f32x2_to_bf16x2_u32(s_QL.U_tile[warp][g][m_sub4 + 0], s_QL.U_tile[warp][g][m_sub4 + 1]),
                    f32x2_to_bf16x2_u32(s_QL.U_tile[warp][g][m_sub4 + 2], s_QL.U_tile[warp][g][m_sub4 + 3]));
                *reinterpret_cast<uint2*>(u_bar_t_out + v_out_row * M + m0 + m_sub4) = out2;
            } else {
                float4 out4 = make_float4(
                    s_QL.U_tile[warp][g][m_sub4 + 0],
                    s_QL.U_tile[warp][g][m_sub4 + 1],
                    s_QL.U_tile[warp][g][m_sub4 + 2],
                    s_QL.U_tile[warp][g][m_sub4 + 3]);
                *reinterpret_cast<float4*>(u_bar_t_out + v_out_row * M + m0 + m_sub4) = out4;
            }
            // [/AF]
            __syncwarp();
        }
    }
}

template <int N_HEADS = 10>
__launch_bounds__(256, 2)
__global__ void gdp_wy_prep_chunk16_fused_conv_v2_opt_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_state,
    int t_off,
    const __nv_bfloat16* __restrict__ decay_beta,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ d_W,
    float* __restrict__ d_K_end_T,
    float* __restrict__ d_U_bar_T,
    float* __restrict__ d_Q_dec,
    float* __restrict__ d_M_attn,
    float* __restrict__ d_g_end,
    int T_macro, int num_chunks,
    float decay_lower_bound)
{
    gdp_wy_prep_chunk16_fused_conv_v2_opt_impl<N_HEADS, false>(
        qkv_in, in_row_stride, conv_w, conv_state, t_off,
        decay_beta, A_log, dt_bias,
        d_W, d_K_end_T, d_U_bar_T, d_Q_dec, d_M_attn, d_g_end,
        T_macro, num_chunks, decay_lower_bound);
}

// [AF:AF_GDP_SCAN_BF16]
template <int N_HEADS = 20>
__launch_bounds__(256, 2)
__global__ void gdp_wy_prep_chunk16_fused_conv_v2_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_state,
    int t_off,
    const __nv_bfloat16* __restrict__ decay_beta,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ d_W,
    __nv_bfloat16* __restrict__ d_K_end_T,
    __nv_bfloat16* __restrict__ d_U_bar_T,
    __nv_bfloat16* __restrict__ d_Q_dec,
    __nv_bfloat16* __restrict__ d_M_attn,
    float* __restrict__ d_g_end,
    int T_macro, int num_chunks,
    float decay_lower_bound)
{
    gdp_wy_prep_chunk16_fused_conv_v2_opt_impl<N_HEADS, true>(
        qkv_in, in_row_stride, conv_w, conv_state, t_off,
        decay_beta, A_log, dt_bias,
        d_W, d_K_end_T, d_U_bar_T, d_Q_dec, d_M_attn, d_g_end,
        T_macro, num_chunks, decay_lower_bound);
}
// [/AF]

// 66-CTA epilogue writing final conv_state[:, 0..2] = qkv_in[T-3..T-1, :] after all WY macro-chunks finish!
__global__ void gdp_update_conv_state_epilogue_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    int in_row_stride,
    __nv_bfloat16* __restrict__ conv_state,
    int T, int conv_dim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    __nv_bfloat16* st = conv_state + static_cast<int64_t>(c) * 3;
    st[0] = qkv_in[static_cast<int64_t>(T - 3) * in_row_stride + c];
    st[1] = qkv_in[static_cast<int64_t>(T - 2) * in_row_stride + c];
    st[2] = qkv_in[static_cast<int64_t>(T - 1) * in_row_stride + c];
}

__global__ void gdp_wy_scan_chunk16_kernel(
    const float* __restrict__ d_W,        // [24 * num_chunks, 48, 128]
    const float* __restrict__ d_K_end_T,  // [24 * num_chunks, 128, 48]
    const float* __restrict__ d_U_bar_T,  // [24 * num_chunks, 64, 48]
    const float* __restrict__ d_Q_dec,    // [24 * num_chunks, 16, 128]
    const float* __restrict__ d_M_attn,   // [24 * num_chunks, 16, 48]
    const float* __restrict__ d_g_end,    // [24 * num_chunks]
    float* __restrict__ ssm_state,        // [24, 64, 128]
    __nv_bfloat16* __restrict__ out,      // [T_macro, 24, 64]
    int T_macro, int num_chunks)
{
    constexpr int N_HEADS = 24;
    constexpr int K_DIM   = 128;
    constexpr int V_DIM   = 64;
    constexpr int B       = 16;
    constexpr int M       = 48;

    int head   = blockIdx.x; // 0..23
    int v_tile = blockIdx.y; // 0..3
    if (head >= N_HEADS || v_tile >= 4) return;

    int tid  = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;   // 0..7
    int r    = lane & 3;    // 0..3

    const int v_base = v_tile * 16;

    __shared__ float s_S[16][132];        //  8,448 B (resident FP32 state S_tile[16, 128]!)
    __shared__ float s_U[16][52];         //  3,328 B (U_T[16, 48])
    __shared__ float s_M[16][52];         //  3,328 B (M_attn[16, 48])
    __shared__ float s_O[16][20];         //  1,280 B (O_T[16, 16] partial merge)
    __shared__ union {
        float W[M][132];                  // 25,344 B (also holds Q_dec[16][132])
        float K_end_T[K_DIM][52];         // 26,624 B
    } s_B;

    // Load initial S_tile[16, 128] into SMEM ONCE via coalesced float4!
    float* s_gmem = ssm_state + (static_cast<int64_t>(head) * V_DIM + v_base) * K_DIM;
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int vr = warp * 4 + ri;
        float4 sv = *reinterpret_cast<const float4*>(s_gmem + vr * K_DIM + lane * 4);
        s_S[vr][lane * 4 + 0] = sv.x;
        s_S[vr][lane * 4 + 1] = sv.y;
        s_S[vr][lane * 4 + 2] = sv.z;
        s_S[vr][lane * 4 + 3] = sv.w;
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const int chunk_id = head * num_chunks + c;
        const float* w_ptr     = d_W       + static_cast<int64_t>(chunk_id) * (M * K_DIM);
        const float* k_end_ptr = d_K_end_T + static_cast<int64_t>(chunk_id) * (K_DIM * M);
        const float* u_bar_ptr = d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M) + v_base * M;
        const float* q_dec_ptr = d_Q_dec   + static_cast<int64_t>(chunk_id) * (B * K_DIM);
        const float* m_ptr     = d_M_attn  + static_cast<int64_t>(chunk_id) * (B * M);
        const float  g_end     = d_g_end[chunk_id];

        // ── Step A: U_T[16, 48] = U_bar_T[16, 48] - S_tile[16, 128] x W^T[128, 48] ──
        // Load W[48, 128] -> s_B.W[48][132] (100% coalesced float4!)
        #pragma unroll
        for (int ri = 0; ri < 12; ++ri) {
            int i = warp * 12 + ri;
            float4 wv = *reinterpret_cast<const float4*>(w_ptr + i * K_DIM + lane * 4);
            s_B.W[i][lane * 4 + 0] = wv.x;
            s_B.W[i][lane * 4 + 1] = wv.y;
            s_B.W[i][lane * 4 + 2] = wv.z;
            s_B.W[i][lane * 4 + 3] = wv.w;
        }
        // Load M_attn[16, 48] -> s_M[16][52] (16*48 = 768 floats = 6 floats/thread)
        for (int idx = tid; idx < B * M; idx += 128) {
            int mr = idx / M;
            int mc = idx - mr * M;
            s_M[mr][mc] = m_ptr[idx];
        }
        __syncthreads();

        for (int nt = warp; nt < 6; nt += 4) {
            int n0 = nt * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_S[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_S[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_S[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_S[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.W[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.W[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            int col1 = col0 + 1;
            s_U[g    ][col0] = u_bar_ptr[(g    ) * M + col0] - c0;
            s_U[g    ][col1] = u_bar_ptr[(g    ) * M + col1] - c1;
            s_U[g + 8][col0] = u_bar_ptr[(g + 8) * M + col0] - c2;
            s_U[g + 8][col1] = u_bar_ptr[(g + 8) * M + col1] - c3;
        }
        __syncthreads();

        // ── Step B: O_T[16, 16] = S_tile[16, 128] x Q_dec^T + U_T[16, 48] x M_attn^T ──
        // Load Q_dec[16, 128] -> s_B.W[0..15][132]
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int tau = warp * 4 + ri;
            float4 qv = *reinterpret_cast<const float4*>(q_dec_ptr + tau * K_DIM + lane * 4);
            s_B.W[tau][lane * 4 + 0] = qv.x;
            s_B.W[tau][lane * 4 + 1] = qv.y;
            s_B.W[tau][lane * 4 + 2] = qv.z;
            s_B.W[tau][lane * 4 + 3] = qv.w;
        }
        __syncthreads();

        // Warps 0..1 compute S_tile x Q_dec^T (tokens 0..7 and 8..15);
        // Warps 2..3 compute U_T x M_attn^T (tokens 0..7 and 8..15) in parallel!
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (warp < 2) {
            int n0 = warp * 8;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_S[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_S[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_S[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_S[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.W[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.W[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            s_O[g    ][col0    ] = o0;
            s_O[g    ][col0 + 1] = o1;
            s_O[g + 8][col0    ] = o2;
            s_O[g + 8][col0 + 1] = o3;
        } else {
            int n0 = (warp - 2) * 8;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_U[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_U[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_U[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_U[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_M[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_M[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();

        // Merge & write final BF16 outputs out[c*16 + tau, head, v_base + vr]!
        if (warp >= 2) {
            int n0 = (warp - 2) * 8;
            int tau0 = c * B + n0 + 2 * r;
            int tau1 = tau0 + 1;
            int vr0  = v_base + g;
            int vr1  = v_base + g + 8;
            int col0 = n0 + 2 * r;
            if (tau0 < T_macro) {
                __nv_bfloat16* row = out + static_cast<int64_t>(tau0) * (N_HEADS * V_DIM) + head * V_DIM;
                row[vr0] = __float2bfloat16(s_O[g    ][col0] + o0);
                row[vr1] = __float2bfloat16(s_O[g + 8][col0] + o2);
            }
            if (tau1 < T_macro) {
                __nv_bfloat16* row = out + static_cast<int64_t>(tau1) * (N_HEADS * V_DIM) + head * V_DIM;
                row[vr0] = __float2bfloat16(s_O[g    ][col0 + 1] + o1);
                row[vr1] = __float2bfloat16(s_O[g + 8][col0 + 1] + o3);
            }
        }
        __syncthreads();

        // ── Step C: S_tile[16, 128] = g_end * S_tile + U_T[16, 48] x K_end[48, 128] ──
        // Load K_end_T[128, 48] -> s_B.K_end_T[128][52] via coalesced 16B float4 (128*12 = 1536 float4s)!
        #pragma unroll
        for (int idx = tid; idx < 128 * 12; idx += 128) {
            int k = idx / 12;
            int c4 = idx - k * 12; // 0..11 -> cols [c4*4 .. c4*4+3]
            float4 kv = *reinterpret_cast<const float4*>(k_end_ptr + k * M + c4 * 4);
            s_B.K_end_T[k][c4 * 4 + 0] = kv.x;
            s_B.K_end_T[k][c4 * 4 + 1] = kv.y;
            s_B.K_end_T[k][c4 * 4 + 2] = kv.z;
            s_B.K_end_T[k][c4 * 4 + 3] = kv.w;
        }
        __syncthreads();

        // 16 N-tiles of 8 -> 4 tiles per warp (100% balanced!), decay fused into accumulator init!
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int n0 = (warp * 4 + ni) * 8;
            int col0 = n0 + 2 * r;
            int col1 = col0 + 1;
            float c0 = g_end * s_S[g    ][col0];
            float c1 = g_end * s_S[g    ][col1];
            float c2 = g_end * s_S[g + 8][col0];
            float c3 = g_end * s_S[g + 8][col1];
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_U[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_U[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_U[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_U[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.K_end_T[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.K_end_T[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            s_S[g    ][col0] = c0;
            s_S[g    ][col1] = c1;
            s_S[g + 8][col0] = c2;
            s_S[g + 8][col1] = c3;
        }
        __syncthreads();
    }

    // Store final S_tile[16, 128] back to global memory ONCE via coalesced float4!
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int vr = warp * 4 + ri;
        float4 sv = make_float4(
            s_S[vr][lane * 4 + 0], s_S[vr][lane * 4 + 1],
            s_S[vr][lane * 4 + 2], s_S[vr][lane * 4 + 3]);
        *reinterpret_cast<float4*>(s_gmem + vr * K_DIM + lane * 4) = sv;
    }
}

// Round 3 Bet 2A: 8-Warp Fused GDP WY Scan (256 threads, 46,848 B SMEM, REG~50, 2 CTAs/SM!)
// Phase 1: Warps 0..5 run Step A (U_T = U_bar_T - S x W^T, 16 K-steps) while Warps 6..7 run Step B1 (S x Q_dec^T, 16 K-steps)
// Phase 2: All 8 warps run Step C (2 tiles/warp = 12 K-steps) while Warps 6..7 run Step B2 (U_T x M_attn^T + s_O -> BF16 out)
// Bitwise-identical per-MMA accumulation order for BOTH BF16 output and persistent FP32 ssm_state!
template <int UBAR_MODE, int N_HEADS = 24>
__launch_bounds__(256, 2)
__global__ void gdp_wy_scan_chunk16_8w_kernel(
    const float* __restrict__ d_W,        // [N_HEADS * num_chunks, 48, 128]
    const float* __restrict__ d_K_end_T,  // [N_HEADS * num_chunks, 128, 48]
    const float* __restrict__ d_U_bar_T,  // U0/U1: [N_HEADS*nc, 64, 48] | U2: [N_HEADS*nc, 4, 48, 16]
    const float* __restrict__ d_Q_dec,    // [N_HEADS * num_chunks, 16, 128]
    const float* __restrict__ d_M_attn,   // [N_HEADS * num_chunks, 16, 48]
    const float* __restrict__ d_g_end,    // [N_HEADS * num_chunks]
    float* __restrict__ ssm_state,        // [N_HEADS, 64, 128]
    __nv_bfloat16* __restrict__ out,      // [T_macro, N_HEADS, 64]
    int T_macro, int num_chunks)
{
    constexpr int K_DIM   = 128;
    constexpr int V_DIM   = 64;
    constexpr int B       = 16;
    constexpr int M       = 48;

    int head   = blockIdx.x; // 0..23
    int v_tile = blockIdx.y; // 0..3
    if (head >= N_HEADS || v_tile >= 4) return;

    int tid  = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;   // 0..7
    int r    = lane & 3;    // 0..3

    const int v_base = v_tile * 16;

    __shared__ float s_S[16][132];        //  8,448 B
    __shared__ float s_U[16][52];         //  3,328 B
    __shared__ float s_O[16][20];         //  1,280 B
    __shared__ union {
        struct {
            float W[M][132];              // 25,344 B
            float Q_dec[B][132];          //  8,448 B
        } a;                              // 33,792 B
        struct {
            float K_end_T[K_DIM][52];     // 26,624 B
            float M_attn[B][52];          //  3,328 B
        } bc;                             // 29,952 B
    } s_B;                                // Total SMEM = 46,848 B -> 2 CTAs/SM!

    float* s_gmem = ssm_state + (static_cast<int64_t>(head) * V_DIM + v_base) * K_DIM;
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int vr = warp * 2 + ri;
        float4 sv = *reinterpret_cast<const float4*>(s_gmem + vr * K_DIM + lane * 4);
        s_S[vr][lane * 4 + 0] = sv.x;
        s_S[vr][lane * 4 + 1] = sv.y;
        s_S[vr][lane * 4 + 2] = sv.z;
        s_S[vr][lane * 4 + 3] = sv.w;
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const int chunk_id = head * num_chunks + c;
        const float* w_ptr     = d_W       + static_cast<int64_t>(chunk_id) * (M * K_DIM);
        const float* k_end_ptr = d_K_end_T + static_cast<int64_t>(chunk_id) * (K_DIM * M);
        const float* u_bar_ptr = (UBAR_MODE == 2)
            ? (d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M) + v_tile * (M * 16))
            : (d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M) + v_base * M);
        const float* q_dec_ptr = d_Q_dec   + static_cast<int64_t>(chunk_id) * (B * K_DIM);
        const float* m_ptr     = d_M_attn  + static_cast<int64_t>(chunk_id) * (B * M);
        const float  g_end     = d_g_end[chunk_id];

        // ── Phase 1 Load: W[48,128] (6 rows/warp) + Q_dec[16,128] (2 rows/warp) (+ U2 blocked U_bar!) ──
        #pragma unroll
        for (int ri = 0; ri < 6; ++ri) {
            int i = warp * 6 + ri;
            float4 wv = *reinterpret_cast<const float4*>(w_ptr + i * K_DIM + lane * 4);
            s_B.a.W[i][lane * 4 + 0] = wv.x;
            s_B.a.W[i][lane * 4 + 1] = wv.y;
            s_B.a.W[i][lane * 4 + 2] = wv.z;
            s_B.a.W[i][lane * 4 + 3] = wv.w;
        }
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            int tau = warp * 2 + ri;
            float4 qv = *reinterpret_cast<const float4*>(q_dec_ptr + tau * K_DIM + lane * 4);
            s_B.a.Q_dec[tau][lane * 4 + 0] = qv.x;
            s_B.a.Q_dec[tau][lane * 4 + 1] = qv.y;
            s_B.a.Q_dec[tau][lane * 4 + 2] = qv.z;
            s_B.a.Q_dec[tau][lane * 4 + 3] = qv.w;
        }
        if constexpr (UBAR_MODE == 2) {
            // Conflict-free 6-warp float4 load of [48, 16] -> transposed s_U[16][52] (0 bank conflicts!)
            if (warp < 6) {
                int m  = (warp >> 1) * 16 + (lane >> 1);
                int vl = ((warp & 1) * 2 + (lane & 1)) * 4;
                float4 uv = *reinterpret_cast<const float4*>(u_bar_ptr + m * 16 + vl);
                s_U[vl + 0][m] = uv.x;
                s_U[vl + 1][m] = uv.y;
                s_U[vl + 2][m] = uv.z;
                s_U[vl + 3][m] = uv.w;
            }
        }
        __syncthreads();

        // ── Phase 1 Compute (100% balanced 16 K-steps across all 8 warps!) ──
        if (warp < 6) {
            // Step A: U_T[16, 48] = U_bar_T - S x W^T (warps 0..5 -> 1 N-tile each!)
            int n0 = warp * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_S[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_S[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_S[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_S[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.a.W[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.a.W[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            int col1 = col0 + 1;
            if constexpr (UBAR_MODE == 2) {
                s_U[g    ][col0] = s_U[g    ][col0] - c0;
                s_U[g    ][col1] = s_U[g    ][col1] - c1;
                s_U[g + 8][col0] = s_U[g + 8][col0] - c2;
                s_U[g + 8][col1] = s_U[g + 8][col1] - c3;
            } else if constexpr (UBAR_MODE == 1) {
                float2 u0 = *reinterpret_cast<const float2*>(u_bar_ptr + (g    ) * M + col0);
                float2 u1 = *reinterpret_cast<const float2*>(u_bar_ptr + (g + 8) * M + col0);
                s_U[g    ][col0] = u0.x - c0;
                s_U[g    ][col1] = u0.y - c1;
                s_U[g + 8][col0] = u1.x - c2;
                s_U[g + 8][col1] = u1.y - c3;
            } else {
                s_U[g    ][col0] = u_bar_ptr[(g    ) * M + col0] - c0;
                s_U[g    ][col1] = u_bar_ptr[(g    ) * M + col1] - c1;
                s_U[g + 8][col0] = u_bar_ptr[(g + 8) * M + col0] - c2;
                s_U[g + 8][col1] = u_bar_ptr[(g + 8) * M + col1] - c3;
            }
        } else {
            // Step B1: s_O[16, 16] = S x Q_dec^T (warps 6..7 -> 1 N-tile each!)
            int n0 = (warp - 6) * 8;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_S[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_S[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_S[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_S[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.a.Q_dec[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.a.Q_dec[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            s_O[g    ][col0    ] = o0;
            s_O[g    ][col0 + 1] = o1;
            s_O[g + 8][col0    ] = o2;
            s_O[g + 8][col0 + 1] = o3;
        }
        __syncthreads();

        // ── Phase 2 Load: K_end_T[128,48] (6 float4/thread) + M_attn[16,48] (192 float4s) ──
        #pragma unroll
        for (int idx = tid; idx < 128 * 12; idx += 256) {
            int k = idx / 12;
            int c4 = idx - k * 12;
            float4 kv = *reinterpret_cast<const float4*>(k_end_ptr + k * M + c4 * 4);
            s_B.bc.K_end_T[k][c4 * 4 + 0] = kv.x;
            s_B.bc.K_end_T[k][c4 * 4 + 1] = kv.y;
            s_B.bc.K_end_T[k][c4 * 4 + 2] = kv.z;
            s_B.bc.K_end_T[k][c4 * 4 + 3] = kv.w;
        }
        if (tid < 16 * 12) {
            int mr = tid / 12;
            int mc4 = tid - mr * 12;
            float4 mv = *reinterpret_cast<const float4*>(m_ptr + mr * M + mc4 * 4);
            s_B.bc.M_attn[mr][mc4 * 4 + 0] = mv.x;
            s_B.bc.M_attn[mr][mc4 * 4 + 1] = mv.y;
            s_B.bc.M_attn[mr][mc4 * 4 + 2] = mv.z;
            s_B.bc.M_attn[mr][mc4 * 4 + 3] = mv.w;
        }
        __syncthreads();

        // ── Phase 2 Compute: Step C (all 8 warps, 2 tiles/warp) + Step B2 (warps 6..7) ──
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = (warp * 2 + ni) * 8;
            int col0 = n0 + 2 * r;
            int col1 = col0 + 1;
            float c0 = g_end * s_S[g    ][col0];
            float c1 = g_end * s_S[g    ][col1];
            float c2 = g_end * s_S[g + 8][col0];
            float c3 = g_end * s_S[g + 8][col1];
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_U[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_U[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_U[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_U[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.bc.K_end_T[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.bc.K_end_T[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            s_S[g    ][col0] = c0;
            s_S[g    ][col1] = c1;
            s_S[g + 8][col0] = c2;
            s_S[g + 8][col1] = c3;
        }

        if (warp >= 6) {
            int n0 = (warp - 6) * 8;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_U[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_U[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_U[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_U[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.bc.M_attn[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.bc.M_attn[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            int tau0 = c * B + col0;
            int tau1 = tau0 + 1;
            int vr0  = v_base + g;
            int vr1  = v_base + g + 8;
            if (tau0 < T_macro) {
                __nv_bfloat16* row = out + static_cast<int64_t>(tau0) * (N_HEADS * V_DIM) + head * V_DIM;
                row[vr0] = __float2bfloat16(s_O[g    ][col0] + o0);
                row[vr1] = __float2bfloat16(s_O[g + 8][col0] + o2);
            }
            if (tau1 < T_macro) {
                __nv_bfloat16* row = out + static_cast<int64_t>(tau1) * (N_HEADS * V_DIM) + head * V_DIM;
                row[vr0] = __float2bfloat16(s_O[g    ][col0 + 1] + o1);
                row[vr1] = __float2bfloat16(s_O[g + 8][col0 + 1] + o3);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int vr = warp * 2 + ri;
        float4 sv = make_float4(
            s_S[vr][lane * 4 + 0], s_S[vr][lane * 4 + 1],
            s_S[vr][lane * 4 + 2], s_S[vr][lane * 4 + 3]);
        *reinterpret_cast<float4*>(s_gmem + vr * K_DIM + lane * 4) = sv;
    }
}

// [AF:AF_GDP_SCAN_V32]
// 32-column V tile per CTA variant of gdp_wy_scan_chunk16_8w_kernel (40 CTAs at N_HEADS=20,
// 59,904 B dynamic SMEM <= 99 KiB opt-in limit, 1 CTA/SM). Loads W, Q_dec, K_end_T, M_attn
// once per 32 V-columns (halving FP32 slab reads) while preserving 100% bit-identical TF32 MMA
// accumulation, subtraction, and rounding order for both BF16 output and FP32 ssm_state.
struct GdpScanV32Smem {
    float s_S[32][132];            // 16,896 B
    float s_U[32][52];             //  6,656 B
    float s_O[32][20];             //  2,560 B
    union {
        struct {
            float W[48][132];      // 25,344 B
            float Q_dec[16][132];  //  8,448 B
        } a;                       // 33,792 B
        struct {
            float K_end_T[128][52];// 26,624 B
            float M_attn[16][52];  //  3,328 B
        } bc;                      // 29,952 B
    } s_B;                         // 33,792 B
};
static_assert(sizeof(GdpScanV32Smem) == 59904, "GdpScanV32Smem must be 59,904 B");

template <int UBAR_MODE, int N_HEADS = 24>
__launch_bounds__(256, 1)
__global__ void gdp_wy_scan_chunk16_v32_8w_kernel(
    const float* __restrict__ d_W,        // [N_HEADS * num_chunks, 48, 128]
    const float* __restrict__ d_K_end_T,  // [N_HEADS * num_chunks, 128, 48]
    const float* __restrict__ d_U_bar_T,  // U0/U1: [N_HEADS*nc, 64, 48] | U2: [N_HEADS*nc, 4, 48, 16]
    const float* __restrict__ d_Q_dec,    // [N_HEADS * num_chunks, 16, 128]
    const float* __restrict__ d_M_attn,   // [N_HEADS * num_chunks, 16, 48]
    const float* __restrict__ d_g_end,    // [N_HEADS * num_chunks]
    float* __restrict__ ssm_state,        // [N_HEADS, 64, 128]
    __nv_bfloat16* __restrict__ out,      // [T_macro, N_HEADS, 64]
    int T_macro, int num_chunks)
{
    constexpr int K_DIM   = 128;
    constexpr int V_DIM   = 64;
    constexpr int B       = 16;
    constexpr int M       = 48;

    int head   = blockIdx.x; // 0..N_HEADS-1
    int v_tile = blockIdx.y; // 0..1
    if (head >= N_HEADS || v_tile >= 2) return;

    int tid  = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;   // 0..7
    int r    = lane & 3;    // 0..3

    const int v_base = v_tile * 32;

    extern __shared__ uint8_t gdp_v32_smem_raw[];
    auto& smem = *reinterpret_cast<GdpScanV32Smem*>(gdp_v32_smem_raw);
    auto& s_S  = smem.s_S;
    auto& s_U  = smem.s_U;
    auto& s_O  = smem.s_O;
    auto& s_B  = smem.s_B;

    float* s_gmem = ssm_state + (static_cast<int64_t>(head) * V_DIM + v_base) * K_DIM;
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int vr = warp * 4 + ri;
        float4 sv = *reinterpret_cast<const float4*>(s_gmem + vr * K_DIM + lane * 4);
        s_S[vr][lane * 4 + 0] = sv.x;
        s_S[vr][lane * 4 + 1] = sv.y;
        s_S[vr][lane * 4 + 2] = sv.z;
        s_S[vr][lane * 4 + 3] = sv.w;
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const int chunk_id = head * num_chunks + c;
        const float* w_ptr     = d_W       + static_cast<int64_t>(chunk_id) * (M * K_DIM);
        const float* k_end_ptr = d_K_end_T + static_cast<int64_t>(chunk_id) * (K_DIM * M);
        const float* u_bar_ptr = (UBAR_MODE == 2)
            ? (d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M) + (v_tile * 2) * (M * 16))
            : (d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M) + v_base * M);
        const float* q_dec_ptr = d_Q_dec   + static_cast<int64_t>(chunk_id) * (B * K_DIM);
        const float* m_ptr     = d_M_attn  + static_cast<int64_t>(chunk_id) * (B * M);
        const float  g_end     = d_g_end[chunk_id];

        // ── Phase 1 Load: W[48,128] (6 rows/warp) + Q_dec[16,128] (2 rows/warp) (+ U2 blocked U_bar for both halves!) ──
        #pragma unroll
        for (int ri = 0; ri < 6; ++ri) {
            int i = warp * 6 + ri;
            float4 wv = *reinterpret_cast<const float4*>(w_ptr + i * K_DIM + lane * 4);
            s_B.a.W[i][lane * 4 + 0] = wv.x;
            s_B.a.W[i][lane * 4 + 1] = wv.y;
            s_B.a.W[i][lane * 4 + 2] = wv.z;
            s_B.a.W[i][lane * 4 + 3] = wv.w;
        }
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            int tau = warp * 2 + ri;
            float4 qv = *reinterpret_cast<const float4*>(q_dec_ptr + tau * K_DIM + lane * 4);
            s_B.a.Q_dec[tau][lane * 4 + 0] = qv.x;
            s_B.a.Q_dec[tau][lane * 4 + 1] = qv.y;
            s_B.a.Q_dec[tau][lane * 4 + 2] = qv.z;
            s_B.a.Q_dec[tau][lane * 4 + 3] = qv.w;
        }
        if constexpr (UBAR_MODE == 2) {
            // Conflict-free 6-warp float4 load of both [48, 16] tiles -> transposed s_U[0..15][52] and s_U[16..31][52]
            if (warp < 6) {
                int m  = (warp >> 1) * 16 + (lane >> 1);
                int vl = ((warp & 1) * 2 + (lane & 1)) * 4;
                #pragma unroll
                for (int v_sub = 0; v_sub < 2; ++v_sub) {
                    const int v_off = v_sub * 16;
                    float4 uv = *reinterpret_cast<const float4*>(u_bar_ptr + v_sub * (M * 16) + m * 16 + vl);
                    s_U[v_off + vl + 0][m] = uv.x;
                    s_U[v_off + vl + 1][m] = uv.y;
                    s_U[v_off + vl + 2][m] = uv.z;
                    s_U[v_off + vl + 3][m] = uv.w;
                }
            }
        }
        __syncthreads();

        // ── Phase 1 Compute (100% balanced 16 K-steps x 2 V-halves across all 8 warps!) ──
        if (warp < 6) {
            // Step A: U_T[32, 48] = U_bar_T - S x W^T (warps 0..5 -> 1 N-tile each, both V-halves sharing W)
            int n0 = warp * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                int k0 = ks * 8;
                uint32_t b0 = f32_to_tf32(s_B.a.W[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.a.W[n0 + g][k0 + r + 4]);
                uint32_t a0 = f32_to_tf32(s_S[g     ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_S[g +  8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_S[g     ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_S[g +  8][k0 + r + 4]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                a0 = f32_to_tf32(s_S[g + 16][k0 + r    ]);
                a1 = f32_to_tf32(s_S[g + 24][k0 + r    ]);
                a2 = f32_to_tf32(s_S[g + 16][k0 + r + 4]);
                a3 = f32_to_tf32(s_S[g + 24][k0 + r + 4]);
                mma_m16n8k8_tf32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            int col1 = col0 + 1;
            if constexpr (UBAR_MODE == 2) {
                s_U[g     ][col0] = s_U[g     ][col0] - c0;
                s_U[g     ][col1] = s_U[g     ][col1] - c1;
                s_U[g +  8][col0] = s_U[g +  8][col0] - c2;
                s_U[g +  8][col1] = s_U[g +  8][col1] - c3;
                s_U[g + 16][col0] = s_U[g + 16][col0] - d0;
                s_U[g + 16][col1] = s_U[g + 16][col1] - d1;
                s_U[g + 24][col0] = s_U[g + 24][col0] - d2;
                s_U[g + 24][col1] = s_U[g + 24][col1] - d3;
            } else if constexpr (UBAR_MODE == 1) {
                float2 u0 = *reinterpret_cast<const float2*>(u_bar_ptr + (g     ) * M + col0);
                float2 u1 = *reinterpret_cast<const float2*>(u_bar_ptr + (g +  8) * M + col0);
                float2 u2 = *reinterpret_cast<const float2*>(u_bar_ptr + (g + 16) * M + col0);
                float2 u3 = *reinterpret_cast<const float2*>(u_bar_ptr + (g + 24) * M + col0);
                s_U[g     ][col0] = u0.x - c0;
                s_U[g     ][col1] = u0.y - c1;
                s_U[g +  8][col0] = u1.x - c2;
                s_U[g +  8][col1] = u1.y - c3;
                s_U[g + 16][col0] = u2.x - d0;
                s_U[g + 16][col1] = u2.y - d1;
                s_U[g + 24][col0] = u3.x - d2;
                s_U[g + 24][col1] = u3.y - d3;
            } else {
                s_U[g     ][col0] = u_bar_ptr[(g     ) * M + col0] - c0;
                s_U[g     ][col1] = u_bar_ptr[(g     ) * M + col1] - c1;
                s_U[g +  8][col0] = u_bar_ptr[(g +  8) * M + col0] - c2;
                s_U[g +  8][col1] = u_bar_ptr[(g +  8) * M + col1] - c3;
                s_U[g + 16][col0] = u_bar_ptr[(g + 16) * M + col0] - d0;
                s_U[g + 16][col1] = u_bar_ptr[(g + 16) * M + col1] - d1;
                s_U[g + 24][col0] = u_bar_ptr[(g + 24) * M + col0] - d2;
                s_U[g + 24][col1] = u_bar_ptr[(g + 24) * M + col1] - d3;
            }
        } else {
            // Step B1: s_O[32, 16] = S x Q_dec^T (warps 6..7 -> 1 N-tile each, both V-halves sharing Q_dec)
            int n0 = (warp - 6) * 8;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                int k0 = ks * 8;
                uint32_t b0 = f32_to_tf32(s_B.a.Q_dec[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.a.Q_dec[n0 + g][k0 + r + 4]);
                uint32_t a0 = f32_to_tf32(s_S[g     ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_S[g +  8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_S[g     ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_S[g +  8][k0 + r + 4]);
                mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
                a0 = f32_to_tf32(s_S[g + 16][k0 + r    ]);
                a1 = f32_to_tf32(s_S[g + 24][k0 + r    ]);
                a2 = f32_to_tf32(s_S[g + 16][k0 + r + 4]);
                a3 = f32_to_tf32(s_S[g + 24][k0 + r + 4]);
                mma_m16n8k8_tf32(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            s_O[g     ][col0    ] = o0;
            s_O[g     ][col0 + 1] = o1;
            s_O[g +  8][col0    ] = o2;
            s_O[g +  8][col0 + 1] = o3;
            s_O[g + 16][col0    ] = p0;
            s_O[g + 16][col0 + 1] = p1;
            s_O[g + 24][col0    ] = p2;
            s_O[g + 24][col0 + 1] = p3;
        }
        __syncthreads();

        // ── Phase 2 Load: K_end_T[128,48] (6 float4/thread) + M_attn[16,48] (192 float4s) ──
        #pragma unroll
        for (int idx = tid; idx < 128 * 12; idx += 256) {
            int k = idx / 12;
            int c4 = idx - k * 12;
            float4 kv = *reinterpret_cast<const float4*>(k_end_ptr + k * M + c4 * 4);
            s_B.bc.K_end_T[k][c4 * 4 + 0] = kv.x;
            s_B.bc.K_end_T[k][c4 * 4 + 1] = kv.y;
            s_B.bc.K_end_T[k][c4 * 4 + 2] = kv.z;
            s_B.bc.K_end_T[k][c4 * 4 + 3] = kv.w;
        }
        if (tid < 16 * 12) {
            int mr = tid / 12;
            int mc4 = tid - mr * 12;
            float4 mv = *reinterpret_cast<const float4*>(m_ptr + mr * M + mc4 * 4);
            s_B.bc.M_attn[mr][mc4 * 4 + 0] = mv.x;
            s_B.bc.M_attn[mr][mc4 * 4 + 1] = mv.y;
            s_B.bc.M_attn[mr][mc4 * 4 + 2] = mv.z;
            s_B.bc.M_attn[mr][mc4 * 4 + 3] = mv.w;
        }
        __syncthreads();

        // ── Phase 2 Compute: Step C (all 8 warps, 2 tiles/warp x 2 V-halves) + Step B2 (warps 6..7) ──
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = (warp * 2 + ni) * 8;
            int col0 = n0 + 2 * r;
            int col1 = col0 + 1;
            float c0 = g_end * s_S[g     ][col0];
            float c1 = g_end * s_S[g     ][col1];
            float c2 = g_end * s_S[g +  8][col0];
            float c3 = g_end * s_S[g +  8][col1];
            float d0 = g_end * s_S[g + 16][col0];
            float d1 = g_end * s_S[g + 16][col1];
            float d2 = g_end * s_S[g + 24][col0];
            float d3 = g_end * s_S[g + 24][col1];
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t b0 = f32_to_tf32(s_B.bc.K_end_T[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.bc.K_end_T[n0 + g][k0 + r + 4]);
                uint32_t a0 = f32_to_tf32(s_U[g     ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_U[g +  8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_U[g     ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_U[g +  8][k0 + r + 4]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                a0 = f32_to_tf32(s_U[g + 16][k0 + r    ]);
                a1 = f32_to_tf32(s_U[g + 24][k0 + r    ]);
                a2 = f32_to_tf32(s_U[g + 16][k0 + r + 4]);
                a3 = f32_to_tf32(s_U[g + 24][k0 + r + 4]);
                mma_m16n8k8_tf32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            s_S[g     ][col0] = c0;
            s_S[g     ][col1] = c1;
            s_S[g +  8][col0] = c2;
            s_S[g +  8][col1] = c3;
            s_S[g + 16][col0] = d0;
            s_S[g + 16][col1] = d1;
            s_S[g + 24][col0] = d2;
            s_S[g + 24][col1] = d3;
        }

        if (warp >= 6) {
            int n0 = (warp - 6) * 8;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t b0 = f32_to_tf32(s_B.bc.M_attn[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.bc.M_attn[n0 + g][k0 + r + 4]);
                uint32_t a0 = f32_to_tf32(s_U[g     ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_U[g +  8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_U[g     ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_U[g +  8][k0 + r + 4]);
                mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
                a0 = f32_to_tf32(s_U[g + 16][k0 + r    ]);
                a1 = f32_to_tf32(s_U[g + 24][k0 + r    ]);
                a2 = f32_to_tf32(s_U[g + 16][k0 + r + 4]);
                a3 = f32_to_tf32(s_U[g + 24][k0 + r + 4]);
                mma_m16n8k8_tf32(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            int tau0 = c * B + col0;
            int tau1 = tau0 + 1;
            int vr0  = v_base + g;
            int vr1  = v_base + g + 8;
            int vr2  = v_base + g + 16;
            int vr3  = v_base + g + 24;
            if (tau0 < T_macro) {
                __nv_bfloat16* row = out + static_cast<int64_t>(tau0) * (N_HEADS * V_DIM) + head * V_DIM;
                row[vr0] = __float2bfloat16(s_O[g     ][col0] + o0);
                row[vr1] = __float2bfloat16(s_O[g +  8][col0] + o2);
                row[vr2] = __float2bfloat16(s_O[g + 16][col0] + p0);
                row[vr3] = __float2bfloat16(s_O[g + 24][col0] + p2);
            }
            if (tau1 < T_macro) {
                __nv_bfloat16* row = out + static_cast<int64_t>(tau1) * (N_HEADS * V_DIM) + head * V_DIM;
                row[vr0] = __float2bfloat16(s_O[g     ][col0 + 1] + o1);
                row[vr1] = __float2bfloat16(s_O[g +  8][col0 + 1] + o3);
                row[vr2] = __float2bfloat16(s_O[g + 16][col0 + 1] + p1);
                row[vr3] = __float2bfloat16(s_O[g + 24][col0 + 1] + p3);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int vr = warp * 4 + ri;
        float4 sv = make_float4(
            s_S[vr][lane * 4 + 0], s_S[vr][lane * 4 + 1],
            s_S[vr][lane * 4 + 2], s_S[vr][lane * 4 + 3]);
        *reinterpret_cast<float4*>(s_gmem + vr * K_DIM + lane * 4) = sv;
    }
}
// [/AF]

// [AF:AF_GDP_SCAN_BF16]
// BF16-slab + V=32 scan kernel with mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (2x Tensor Core rate,
// 2x smaller L2 slab traffic, FP32 ssm_state and FP32 MMA accumulation).
// Static SMEM = 40,960 B <= 48 KiB -> 2 CTAs/SM occupancy with zero opt-in dynamic SMEM penalty!
struct alignas(16) GdpScanV32Bf16Smem {
    float s_S[32][136];                     // 17,408 B (FP32 state; stride 136 = 8 banks mod 32 -> 0-conflict float2)
    __nv_bfloat16 s_U[32][56];              //  3,584 B (BF16 U_T; stride 56 bf16 = 28 u32 = -4 banks mod 32 -> 0-conflict)
    float s_O[32][20];                      //  2,560 B (FP32 O partial)
    union {
        struct {
            __nv_bfloat16 W[48][136];       // 13,056 B (stride 136 bf16 = 68 u32 = +4 banks mod 32 -> 0-conflict)
            __nv_bfloat16 Q_dec[16][136];   //  4,352 B
        } a;                                // 17,408 B
        struct {
            __nv_bfloat16 K_end_T[128][56]; // 14,336 B (stride 56 bf16 = 28 u32 = -4 banks mod 32 -> 0-conflict)
            __nv_bfloat16 M_attn[16][56];   //  1,792 B
        } bc;                               // 16,128 B
    } s_B;                                  // 17,408 B
};
static_assert(sizeof(GdpScanV32Bf16Smem) == 40960, "GdpScanV32Bf16Smem must be 40,960 B (<= 48 KiB, 2 CTAs/SM)");

template <int N_HEADS = 20>
__launch_bounds__(256, 2)
__global__ void gdp_wy_scan_chunk16_v32_bf16_8w_kernel(
    const __nv_bfloat16* __restrict__ d_W,        // [N_HEADS * num_chunks, 48, 128]
    const __nv_bfloat16* __restrict__ d_K_end_T,  // [N_HEADS * num_chunks, 128, 48]
    const __nv_bfloat16* __restrict__ d_U_bar_T,  // [N_HEADS * num_chunks, 64, 48]
    const __nv_bfloat16* __restrict__ d_Q_dec,    // [N_HEADS * num_chunks, 16, 128]
    const __nv_bfloat16* __restrict__ d_M_attn,   // [N_HEADS * num_chunks, 16, 48]
    const float* __restrict__ d_g_end,            // [N_HEADS * num_chunks] FP32
    float* __restrict__ ssm_state,                // [N_HEADS, 64, 128] FP32
    __nv_bfloat16* __restrict__ out,              // [T_macro, N_HEADS, 64]
    int T_macro, int num_chunks)
{
    constexpr int K_DIM = 128;
    constexpr int V_DIM = 64;
    constexpr int B     = 16;
    constexpr int M     = 48;

    int head   = blockIdx.x; // 0..N_HEADS-1
    int v_tile = blockIdx.y; // 0..1
    if (head >= N_HEADS || v_tile >= 2) return;

    int tid  = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;   // 0..7
    int r    = lane & 3;    // 0..3

    const int v_base = v_tile * 32;

    __shared__ GdpScanV32Bf16Smem smem;
    auto& s_S = smem.s_S;
    auto& s_U = smem.s_U;
    auto& s_O = smem.s_O;
    auto& s_B = smem.s_B;

    float* s_gmem = ssm_state + (static_cast<int64_t>(head) * V_DIM + v_base) * K_DIM;
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int vr = warp * 4 + ri;
        *reinterpret_cast<float4*>(&s_S[vr][lane * 4]) =
            *reinterpret_cast<const float4*>(s_gmem + vr * K_DIM + lane * 4);
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const int chunk_id = head * num_chunks + c;
        const __nv_bfloat16* w_ptr     = d_W       + static_cast<int64_t>(chunk_id) * (M * K_DIM);
        const __nv_bfloat16* k_end_ptr = d_K_end_T + static_cast<int64_t>(chunk_id) * (K_DIM * M);
        const __nv_bfloat16* u_bar_ptr = d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M) + v_base * M;
        const __nv_bfloat16* q_dec_ptr = d_Q_dec   + static_cast<int64_t>(chunk_id) * (B * K_DIM);
        const __nv_bfloat16* m_ptr     = d_M_attn  + static_cast<int64_t>(chunk_id) * (B * M);
        const float          g_end     = d_g_end[chunk_id];

        // ── Phase 1 Load: W[48,128] (3 uint4/thread) + Q_dec[16,128] (1 uint4/thread) ──
        #pragma unroll
        for (int ri = 0; ri < 3; ++ri) {
            int i  = warp * 6 + ri * 2 + (lane >> 4);
            int c8 = lane & 15;
            *reinterpret_cast<uint4*>(&s_B.a.W[i][c8 * 8]) =
                *reinterpret_cast<const uint4*>(w_ptr + i * K_DIM + c8 * 8);
        }
        {
            int tau = warp * 2 + (lane >> 4);
            int c8  = lane & 15;
            *reinterpret_cast<uint4*>(&s_B.a.Q_dec[tau][c8 * 8]) =
                *reinterpret_cast<const uint4*>(q_dec_ptr + tau * K_DIM + c8 * 8);
        }
        __syncthreads();

        // ── Phase 1 Compute (8 BF16 K-steps x 2 V-halves across all 8 warps) ──
        if (warp < 6) {
            // Step A: U_T[32, 48] = U_bar_T - S x W^T (warps 0..5 -> 1 N-tile each, both V-halves sharing W)
            int n0 = warp * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int k0 = ks * 16;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B.a.W[n0 + g][k0 + 2 * r    ]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B.a.W[n0 + g][k0 + 2 * r + 8]);

                float2 s00 = *reinterpret_cast<const float2*>(&s_S[g     ][k0 + 2 * r    ]);
                float2 s10 = *reinterpret_cast<const float2*>(&s_S[g +  8][k0 + 2 * r    ]);
                float2 s01 = *reinterpret_cast<const float2*>(&s_S[g     ][k0 + 2 * r + 8]);
                float2 s11 = *reinterpret_cast<const float2*>(&s_S[g +  8][k0 + 2 * r + 8]);
                uint32_t a0 = f32x2_to_bf16x2_u32(s00.x, s00.y);
                uint32_t a1 = f32x2_to_bf16x2_u32(s10.x, s10.y);
                uint32_t a2 = f32x2_to_bf16x2_u32(s01.x, s01.y);
                uint32_t a3 = f32x2_to_bf16x2_u32(s11.x, s11.y);
                mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

                s00 = *reinterpret_cast<const float2*>(&s_S[g + 16][k0 + 2 * r    ]);
                s10 = *reinterpret_cast<const float2*>(&s_S[g + 24][k0 + 2 * r    ]);
                s01 = *reinterpret_cast<const float2*>(&s_S[g + 16][k0 + 2 * r + 8]);
                s11 = *reinterpret_cast<const float2*>(&s_S[g + 24][k0 + 2 * r + 8]);
                a0 = f32x2_to_bf16x2_u32(s00.x, s00.y);
                a1 = f32x2_to_bf16x2_u32(s10.x, s10.y);
                a2 = f32x2_to_bf16x2_u32(s01.x, s01.y);
                a3 = f32x2_to_bf16x2_u32(s11.x, s11.y);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            uint32_t ur0 = *reinterpret_cast<const uint32_t*>(u_bar_ptr + (g     ) * M + col0);
            uint32_t ur1 = *reinterpret_cast<const uint32_t*>(u_bar_ptr + (g +  8) * M + col0);
            uint32_t ur2 = *reinterpret_cast<const uint32_t*>(u_bar_ptr + (g + 16) * M + col0);
            uint32_t ur3 = *reinterpret_cast<const uint32_t*>(u_bar_ptr + (g + 24) * M + col0);
            float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur0));
            float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur1));
            float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur2));
            float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur3));
            *reinterpret_cast<uint32_t*>(&s_U[g     ][col0]) = f32x2_to_bf16x2_u32(u0.x - c0, u0.y - c1);
            *reinterpret_cast<uint32_t*>(&s_U[g +  8][col0]) = f32x2_to_bf16x2_u32(u1.x - c2, u1.y - c3);
            *reinterpret_cast<uint32_t*>(&s_U[g + 16][col0]) = f32x2_to_bf16x2_u32(u2.x - d0, u2.y - d1);
            *reinterpret_cast<uint32_t*>(&s_U[g + 24][col0]) = f32x2_to_bf16x2_u32(u3.x - d2, u3.y - d3);
        } else {
            // Step B1: s_O[32, 16] = S x Q_dec^T (warps 6..7 -> 1 N-tile each, both V-halves sharing Q_dec)
            int n0 = (warp - 6) * 8;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int k0 = ks * 16;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B.a.Q_dec[n0 + g][k0 + 2 * r    ]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B.a.Q_dec[n0 + g][k0 + 2 * r + 8]);

                float2 s00 = *reinterpret_cast<const float2*>(&s_S[g     ][k0 + 2 * r    ]);
                float2 s10 = *reinterpret_cast<const float2*>(&s_S[g +  8][k0 + 2 * r    ]);
                float2 s01 = *reinterpret_cast<const float2*>(&s_S[g     ][k0 + 2 * r + 8]);
                float2 s11 = *reinterpret_cast<const float2*>(&s_S[g +  8][k0 + 2 * r + 8]);
                uint32_t a0 = f32x2_to_bf16x2_u32(s00.x, s00.y);
                uint32_t a1 = f32x2_to_bf16x2_u32(s10.x, s10.y);
                uint32_t a2 = f32x2_to_bf16x2_u32(s01.x, s01.y);
                uint32_t a3 = f32x2_to_bf16x2_u32(s11.x, s11.y);
                mma_m16n8k16_bf16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);

                s00 = *reinterpret_cast<const float2*>(&s_S[g + 16][k0 + 2 * r    ]);
                s10 = *reinterpret_cast<const float2*>(&s_S[g + 24][k0 + 2 * r    ]);
                s01 = *reinterpret_cast<const float2*>(&s_S[g + 16][k0 + 2 * r + 8]);
                s11 = *reinterpret_cast<const float2*>(&s_S[g + 24][k0 + 2 * r + 8]);
                a0 = f32x2_to_bf16x2_u32(s00.x, s00.y);
                a1 = f32x2_to_bf16x2_u32(s10.x, s10.y);
                a2 = f32x2_to_bf16x2_u32(s01.x, s01.y);
                a3 = f32x2_to_bf16x2_u32(s11.x, s11.y);
                mma_m16n8k16_bf16(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            s_O[g     ][col0    ] = o0;
            s_O[g     ][col0 + 1] = o1;
            s_O[g +  8][col0    ] = o2;
            s_O[g +  8][col0 + 1] = o3;
            s_O[g + 16][col0    ] = p0;
            s_O[g + 16][col0 + 1] = p1;
            s_O[g + 24][col0    ] = p2;
            s_O[g + 24][col0 + 1] = p3;
        }
        __syncthreads();

        // ── Phase 2 Load: K_end_T[128,48] (3 uint4/thread) + M_attn[16,48] (96 uint4s) ──
        #pragma unroll
        for (int idx = tid; idx < 128 * 6; idx += 256) {
            int k  = idx / 6;
            int c8 = idx - k * 6;
            *reinterpret_cast<uint4*>(&s_B.bc.K_end_T[k][c8 * 8]) =
                *reinterpret_cast<const uint4*>(k_end_ptr + k * M + c8 * 8);
        }
        if (tid < 16 * 6) {
            int mr  = tid / 6;
            int mc8 = tid - mr * 6;
            *reinterpret_cast<uint4*>(&s_B.bc.M_attn[mr][mc8 * 8]) =
                *reinterpret_cast<const uint4*>(m_ptr + mr * M + mc8 * 8);
        }
        __syncthreads();

        // ── Phase 2 Compute: Step C (all 8 warps, 2 tiles/warp x 2 V-halves, 3 BF16 K-steps) + Step B2 (warps 6..7) ──
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0   = (warp * 2 + ni) * 8;
            int col0 = n0 + 2 * r;
            float2 s0 = *reinterpret_cast<const float2*>(&s_S[g     ][col0]);
            float2 s1 = *reinterpret_cast<const float2*>(&s_S[g +  8][col0]);
            float2 s2 = *reinterpret_cast<const float2*>(&s_S[g + 16][col0]);
            float2 s3 = *reinterpret_cast<const float2*>(&s_S[g + 24][col0]);
            float c0 = g_end * s0.x, c1 = g_end * s0.y;
            float c2 = g_end * s1.x, c3 = g_end * s1.y;
            float d0 = g_end * s2.x, d1 = g_end * s2.y;
            float d2 = g_end * s3.x, d3 = g_end * s3.y;
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                int k0 = ks * 16;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B.bc.K_end_T[n0 + g][k0 + 2 * r    ]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B.bc.K_end_T[n0 + g][k0 + 2 * r + 8]);
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_U[g     ][k0 + 2 * r    ]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_U[g +  8][k0 + 2 * r    ]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_U[g     ][k0 + 2 * r + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_U[g +  8][k0 + 2 * r + 8]);
                mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                a0 = *reinterpret_cast<const uint32_t*>(&s_U[g + 16][k0 + 2 * r    ]);
                a1 = *reinterpret_cast<const uint32_t*>(&s_U[g + 24][k0 + 2 * r    ]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_U[g + 16][k0 + 2 * r + 8]);
                a3 = *reinterpret_cast<const uint32_t*>(&s_U[g + 24][k0 + 2 * r + 8]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            *reinterpret_cast<float2*>(&s_S[g     ][col0]) = make_float2(c0, c1);
            *reinterpret_cast<float2*>(&s_S[g +  8][col0]) = make_float2(c2, c3);
            *reinterpret_cast<float2*>(&s_S[g + 16][col0]) = make_float2(d0, d1);
            *reinterpret_cast<float2*>(&s_S[g + 24][col0]) = make_float2(d2, d3);
        }

        if (warp >= 6) {
            int n0 = (warp - 6) * 8;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                int k0 = ks * 16;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B.bc.M_attn[n0 + g][k0 + 2 * r    ]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B.bc.M_attn[n0 + g][k0 + 2 * r + 8]);
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_U[g     ][k0 + 2 * r    ]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_U[g +  8][k0 + 2 * r    ]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_U[g     ][k0 + 2 * r + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_U[g +  8][k0 + 2 * r + 8]);
                mma_m16n8k16_bf16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
                a0 = *reinterpret_cast<const uint32_t*>(&s_U[g + 16][k0 + 2 * r    ]);
                a1 = *reinterpret_cast<const uint32_t*>(&s_U[g + 24][k0 + 2 * r    ]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_U[g + 16][k0 + 2 * r + 8]);
                a3 = *reinterpret_cast<const uint32_t*>(&s_U[g + 24][k0 + 2 * r + 8]);
                mma_m16n8k16_bf16(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            int tau0 = c * B + col0;
            int tau1 = tau0 + 1;
            int vr0  = v_base + g;
            int vr1  = v_base + g + 8;
            int vr2  = v_base + g + 16;
            int vr3  = v_base + g + 24;
            if (tau0 < T_macro) {
                __nv_bfloat16* row = out + static_cast<int64_t>(tau0) * (N_HEADS * V_DIM) + head * V_DIM;
                row[vr0] = __float2bfloat16(s_O[g     ][col0] + o0);
                row[vr1] = __float2bfloat16(s_O[g +  8][col0] + o2);
                row[vr2] = __float2bfloat16(s_O[g + 16][col0] + p0);
                row[vr3] = __float2bfloat16(s_O[g + 24][col0] + p2);
            }
            if (tau1 < T_macro) {
                __nv_bfloat16* row = out + static_cast<int64_t>(tau1) * (N_HEADS * V_DIM) + head * V_DIM;
                row[vr0] = __float2bfloat16(s_O[g     ][col0 + 1] + o1);
                row[vr1] = __float2bfloat16(s_O[g +  8][col0 + 1] + o3);
                row[vr2] = __float2bfloat16(s_O[g + 16][col0 + 1] + p1);
                row[vr3] = __float2bfloat16(s_O[g + 24][col0 + 1] + p3);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int vr = warp * 4 + ri;
        *reinterpret_cast<float4*>(s_gmem + vr * K_DIM + lane * 4) =
            *reinterpret_cast<const float4*>(&s_S[vr][lane * 4]);
    }
}
// [/AF]

// Fused RMSNormGated with norm_before_gate = False (exact match to Mistral5!):
//   z[d]   = x[d] * silu(gate[d])
//   out[d] = (z[d] * rsqrt(mean(z^2) + eps)) * weight[d]
// Each warp handles 1 value head (head_dim = 64 -> 2 elements per lane!).
__global__ void gdp_gated_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    int gate_stride,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T, int n_heads, int head_dim, float eps)
{
    int total_groups = T * n_heads;
    int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_global >= total_groups) return;

    int t = warp_global / n_heads;
    int h = warp_global % n_heads;

    const __nv_bfloat16* x_ptr = x + static_cast<int64_t>(t) * (n_heads * head_dim) + h * head_dim;
    const __nv_bfloat16* g_ptr = gate + static_cast<int64_t>(t) * gate_stride + h * head_dim;
    const __nv_bfloat16* w_ptr = weight + h * head_dim;
    __nv_bfloat16* o_ptr       = out + static_cast<int64_t>(t) * (n_heads * head_dim) + h * head_dim;

    // head_dim = 64 -> 2 elements per lane
    float z0 = 0.0f, z1 = 0.0f;
    if (lane < head_dim) {
        z0 = __bfloat162float(x_ptr[lane]) * siluf_fast(__bfloat162float(g_ptr[lane]));
    }
    if (lane + 32 < head_dim) {
        z1 = __bfloat162float(x_ptr[lane + 32]) * siluf_fast(__bfloat162float(g_ptr[lane + 32]));
    }
    float ss = warp_reduce_sum(z0 * z0 + z1 * z1);
    float inv_rms = rsqrtf(ss / static_cast<float>(head_dim) + eps);

    if (lane < head_dim) {
        o_ptr[lane] = __float2bfloat16(z0 * inv_rms * __bfloat162float(w_ptr[lane]));
    }
    if (lane + 32 < head_dim) {
        o_ptr[lane + 32] = __float2bfloat16(z1 * inv_rms * __bfloat162float(w_ptr[lane + 32]));
    }
}

__device__ __forceinline__ uint8_t gdp_float_to_ue8m0_ceil(float scale) {
    if (scale <= 0.0f) return 0;
    uint32_t bits = __float_as_uint(scale);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    uint32_t round_up = (mant != 0 && (exp != 0 || mant > 0x400000u)) ? 1u : 0u;
    uint32_t e8m0 = exp + round_up;
    return static_cast<uint8_t>(e8m0 > 254u ? 254u : e8m0);
}

__device__ __forceinline__ size_t gdp_mxfp8_lt_offset(int r, int g, int K) {
    size_t tile = (static_cast<size_t>(r) >> 7) * static_cast<size_t>(K >> 7) + (static_cast<size_t>(g) >> 2);
    return 512ULL * tile + 16ULL * (r & 31) + 4ULL * ((r >> 5) & 3) + (g & 3);
}

// Round 3 Bet 1B Producer Fusion #3: RMSNormGated -> exact BF16 round -> E4M3 + 128x4 UE8M0 scales!
// Head dim = 64 -> lane 0..31 naturally spans block (h*2 + 0) and block (h*2 + 1)!
__global__ void gdp_gated_rmsnorm_to_mxfp8_lt_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    int gate_stride,
    const __nv_bfloat16* __restrict__ weight,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_scale_lt,
    int T, int sf_rows, int n_heads, int head_dim, float eps)
{
    int total_groups = sf_rows * n_heads;
    int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_global >= total_groups) return;

    int t = warp_global / n_heads;
    int h = warp_global % n_heads;
    int K = n_heads * head_dim; // 24 * 64 = 1536 (divisible by 128)

    if (t >= T) {
        if (lane == 0) {
            dst_scale_lt[gdp_mxfp8_lt_offset(t, h * 2 + 0, K)] = 0u;
            dst_scale_lt[gdp_mxfp8_lt_offset(t, h * 2 + 1, K)] = 0u;
        }
        return;
    }

    const __nv_bfloat16* x_ptr = x + static_cast<int64_t>(t) * K + h * head_dim;
    const __nv_bfloat16* g_ptr = gate + static_cast<int64_t>(t) * gate_stride + h * head_dim;
    const __nv_bfloat16* w_ptr = weight + h * head_dim;
    uint8_t* o_fp8 = dst_fp8 + static_cast<int64_t>(t) * K + h * head_dim;

    float z0 = __bfloat162float(x_ptr[lane])      * siluf_fast(__bfloat162float(g_ptr[lane]));
    float z1 = __bfloat162float(x_ptr[lane + 32]) * siluf_fast(__bfloat162float(g_ptr[lane + 32]));
    float ss = warp_reduce_sum(z0 * z0 + z1 * z1);
    float inv_rms = rsqrtf(ss / static_cast<float>(head_dim) + eps);

    // Exact BF16 rounding point before amax/E4M3 quantization
    float y0 = __bfloat162float(__float2bfloat16(z0 * inv_rms * __bfloat162float(w_ptr[lane])));
    float y1 = __bfloat162float(__float2bfloat16(z1 * inv_rms * __bfloat162float(w_ptr[lane + 32])));

    float amax0 = fabsf(y0);
    float amax1 = fabsf(y1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, off));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, off));
    }
    uint8_t e0 = gdp_float_to_ue8m0_ceil(amax0 * (1.0f / 448.0f));
    uint8_t e1 = gdp_float_to_ue8m0_ceil(amax1 * (1.0f / 448.0f));
    float inv0 = (e0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e0)) << 23);
    float inv1 = (e1 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e1)) << 23);

    __nv_fp8_e4m3 q0(fminf(fmaxf(y0 * inv0, -448.0f), 448.0f));
    __nv_fp8_e4m3 q1(fminf(fmaxf(y1 * inv1, -448.0f), 448.0f));
    o_fp8[lane]      = q0.__x;
    o_fp8[lane + 32] = q1.__x;
    if (lane == 0) {
        dst_scale_lt[gdp_mxfp8_lt_offset(t, h * 2 + 0, K)] = e0;
        dst_scale_lt[gdp_mxfp8_lt_offset(t, h * 2 + 1, K)] = e1;
    }
}

} // namespace

void launch_gdp_causal_conv1d_silu(
    const __nv_bfloat16* qkv_in,
    int in_row_stride,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* conv_snapshots,
    __nv_bfloat16* qkv_out,
    int T, int conv_dim,
    cudaStream_t stream)
{
    if (T <= 0) return;
    int threads = 256;
    int grid = (conv_dim + threads - 1) / threads;
    gdp_causal_conv1d_silu_kernel<<<grid, threads, 0, stream>>>(
        qkv_in, in_row_stride, conv_w, conv_state, conv_snapshots, qkv_out, T, conv_dim);
}

namespace {
struct GdpWyWorkspaceV4 {
    static constexpr int N_HEADS = 24;
    static constexpr int K_DIM   = 128;
    static constexpr int V_DIM   = 64;
    static constexpr int B       = 16;
    static constexpr int M       = 48;
    static constexpr int MAX_CHUNKS_MACRO = 8;
    static constexpr int MAX_TOTAL_CHUNKS = N_HEADS * MAX_CHUNKS_MACRO;

    uint8_t* slab      = nullptr;
    size_t   slab_bytes = 0;
    float* d_W         = nullptr;
    float* d_K_end_T   = nullptr;
    float* d_U_bar_T   = nullptr;
    float* d_Q_dec     = nullptr;
    float* d_M_attn    = nullptr;
    float* d_g_end     = nullptr;
    int    sm_count    = 48;
    bool   has_persist = false;

    void ensure() {
        if (!slab) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
                sm_count = prop.multiProcessorCount;
                has_persist = (prop.persistingL2CacheMaxSize >= (16 << 20));
            }
            auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
            size_t sz_W = align256(static_cast<size_t>(MAX_TOTAL_CHUNKS) * M * K_DIM * sizeof(float));
            size_t sz_K = align256(static_cast<size_t>(MAX_TOTAL_CHUNKS) * K_DIM * M * sizeof(float));
            size_t sz_U = align256(static_cast<size_t>(MAX_TOTAL_CHUNKS) * V_DIM * M * sizeof(float));
            size_t sz_Q = align256(static_cast<size_t>(MAX_TOTAL_CHUNKS) * B * K_DIM * sizeof(float));
            size_t sz_M = align256(static_cast<size_t>(MAX_TOTAL_CHUNKS) * B * M * sizeof(float));
            size_t sz_g = align256(static_cast<size_t>(MAX_TOTAL_CHUNKS) * sizeof(float));
            slab_bytes = sz_W + sz_K + sz_U + sz_Q + sz_M + sz_g;
            NC_CUDA_CHECK(cudaMalloc(&slab, slab_bytes));
            size_t off = 0;
            d_W       = reinterpret_cast<float*>(slab + off); off += sz_W;
            d_K_end_T = reinterpret_cast<float*>(slab + off); off += sz_K;
            d_U_bar_T = reinterpret_cast<float*>(slab + off); off += sz_U;
            d_Q_dec   = reinterpret_cast<float*>(slab + off); off += sz_Q;
            d_M_attn  = reinterpret_cast<float*>(slab + off); off += sz_M;
            d_g_end   = reinterpret_cast<float*>(slab + off); off += sz_g;
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_kernel<0, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_kernel<1, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_kernel<1, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_kernel<2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_kernel<2, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_fused_conv_kernel<24>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_fused_conv_kernel<10>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_fused_conv_kernel<20>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_fused_conv_v2_kernel<20>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_fused_conv_v2_opt_kernel<20>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_fused_conv_v2_kernel<10>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_fused_conv_v2_opt_kernel<10>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_kernel,                  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_8w_kernel<0, 24>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_8w_kernel<1, 24>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_8w_kernel<1, 10>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_8w_kernel<1, 20>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
    }
};
static GdpWyWorkspaceV4 g_wy_v4;

// [AF:GDP_PIPE2] Second stream for the WY prep kernels, so that prep of macro m+1 runs next to the scan of macro m. The slab
// holds two banks: prep m writes bank m & 1, which scan m-2 has finished reading.
struct AfGdpPipe {
    cudaStream_t stream  = nullptr;
    cudaEvent_t  go      = nullptr;     // inputs and slab are ready
    cudaEvent_t  prep[2] = {}, scan[2] = {};

    void open(cudaStream_t main) {
        if (!stream) {
            int prio = 0;
            NC_CUDA_CHECK(cudaStreamGetPriority(main, &prio));
            NC_CUDA_CHECK(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, prio));
            for (cudaEvent_t* e : {&go, &prep[0], &prep[1], &scan[0], &scan[1]})
                NC_CUDA_CHECK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaEventRecord(go, main));
        NC_CUDA_CHECK(cudaStreamWaitEvent(stream, go, 0));
    }
    void before_prep(int m) { if (m >= 2) NC_CUDA_CHECK(cudaStreamWaitEvent(stream, scan[m & 1], 0)); }
    void before_scan(int m, cudaStream_t main) {
        NC_CUDA_CHECK(cudaEventRecord(prep[m & 1], stream));
        NC_CUDA_CHECK(cudaStreamWaitEvent(main, prep[m & 1], 0));
    }
    void after_scan(int m, cudaStream_t main) { NC_CUDA_CHECK(cudaEventRecord(scan[m & 1], main)); }
};
static AfGdpPipe g_af_gdp_pipe;
// [/AF]

} // namespace

static bool g_gdp_wy_persist_default = false;
static bool g_gdp_wy_prep_v2_h10 = false; // Round 16: FITQ2 TP=4 only (native lossless TP=4 keeps prep v1)
static int  g_gdp_wy_prep_v2_opt_ovr = -1; // Round 21 Bet 2a: -1=env(default on), 0=off, 1=on

void set_gdp_wy_prep_v2_h10(bool enable) {
    g_gdp_wy_prep_v2_h10 = enable;
}

void set_gdp_wy_prep_v2_opt_override(int mode) {
    g_gdp_wy_prep_v2_opt_ovr = mode;
}

void set_gdp_wy_persist_default(bool enable) {
    g_gdp_wy_persist_default = enable;
}

void warmup_gdp_wy_workspace() {
    g_wy_v4.ensure();
}

void launch_gdp_fused_conv_wy(
    const __nv_bfloat16* qkv_in,
    int in_row_stride,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_state,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_state,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream,
    int macro_chunks_override,
    int persist_l2_override,
    int n_heads,
    float decay_lower_bound)
{
    if (T <= 0) return;
    g_wy_v4.ensure();
    // [AF:AF_GDP_WY3] AF_GDP_SCAN_BF16 changes bits and belongs to the numerics tag, so it wins, as it does over AF_GDP_SCAN_V32
    if (af(AF_GDP_WY3) != 0 && af(AF_GDP_SCAN_BF16) == 0 && af_gdp_wy3(qkv_in, in_row_stride, conv_w, conv_state, decay_beta, A_log, dt_bias, ssm_state,
                                                                         out, T, stream, n_heads, decay_lower_bound, g_wy_v4.slab, g_wy_v4.slab_bytes)) {
        const int dims = n_heads * (128 + 3 * 128 + 3 * 64);
        gdp_update_conv_state_epilogue_kernel<<<(dims + 255) / 256, 256, 0, stream>>>(qkv_in, in_row_stride, conv_state, T, dims);
        return;
    }
    // [/AF]

    static const int env_macro_chunks = []() {
        const char* e = std::getenv("NC_GDP_WY_MACRO");
        return e ? std::atoi(e) : 0;
    }();
    static const int env_persist_l2 = []() {
        const char* e = std::getenv("NC_GDP_WY_PERSIST");
        if (e) return std::atoi(e) != 0 ? 1 : 0;
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            if (prop.l2CacheSize >= (48 << 20)) return 1;
        }
        const char* emx = std::getenv("NC_DENSE_PREFILL_MX8");
        const char* eqm = std::getenv("NC_MOE_PREFILL_QMMA");
        if ((emx && std::atoi(emx) != 0) || (eqm && std::atoi(eqm) != 0)) return 1;
        return -1;
    }();

    const bool use_persist_l2 = (persist_l2_override >= 0) ? (persist_l2_override != 0)
                                : ((env_persist_l2 >= 0) ? (env_persist_l2 != 0) : g_gdp_wy_persist_default);
    const int max_macro_for_heads = GdpWyWorkspaceV4::MAX_TOTAL_CHUNKS / n_heads;
    // [AF:AF_GDP_SCAN_BF16]
    const bool af_scan_bf16 = af(AF_GDP_SCAN_BF16) != 0 && (n_heads == 10 || n_heads == 20 || n_heads == 24);
    // [/AF]
    int macro_chunks = (macro_chunks_override > 0) ? macro_chunks_override : env_macro_chunks;
    if (macro_chunks <= 0) {
        // [AF:AF_GDP_SCAN_BF16]
        if (af_scan_bf16) {
            // BF16 slab is half-size: macro=8 (128 tok/macro) uses 5.55 MiB at H=20 (same L2 footprint as FP32 macro=4)
            // and 2.77 MiB at H=10, fitting in the existing FP32 slab buffer (8 BF16 <= 4 FP32) with zero extra VRAM.
            macro_chunks = std::min(8, max_macro_for_heads);
        } else
        // [/AF]
        if (use_persist_l2 && g_wy_v4.has_persist) {
            macro_chunks = GdpWyWorkspaceV4::MAX_CHUNKS_MACRO;
        } else {
            // For 10-head Flash TP=4, macro=8 = 80 prep CTAs & 5.8 MiB slab (100% L2 resident on GB10 24 MiB L2;
            // 1.56x faster than macro=4 and 11% faster than macro=16 while keeping 1-wave 40-CTA 8w scan!)
            macro_chunks = (n_heads <= 12) ? std::min(8, max_macro_for_heads) : 4;
        }
    }
    if (macro_chunks > max_macro_for_heads) macro_chunks = max_macro_for_heads;

    constexpr int V_DIM   = GdpWyWorkspaceV4::V_DIM;
    constexpr int B       = GdpWyWorkspaceV4::B;
    const int T_MACRO_MAX = macro_chunks * B;
    const int db_dim      = n_heads * 4;
    const int conv_dim    = n_heads * (128 + 3 * 128 + 3 * 64);

    auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
    const int act_chunks = n_heads * macro_chunks;
    // [AF:AF_GDP_SCAN_BF16]
    const size_t slab_elem = af_scan_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
    size_t sz_W = align256(static_cast<size_t>(act_chunks) * 48 * 128 * slab_elem);
    size_t sz_K = align256(static_cast<size_t>(act_chunks) * 128 * 48 * slab_elem);
    size_t sz_U = align256(static_cast<size_t>(act_chunks) * 64 * 48 * slab_elem);
    size_t sz_Q = align256(static_cast<size_t>(act_chunks) * 16 * 128 * slab_elem);
    size_t sz_M = align256(static_cast<size_t>(act_chunks) * 16 * 48 * slab_elem);
    // [/AF]
    size_t sz_g = align256(static_cast<size_t>(act_chunks) * sizeof(float));
    size_t act_bytes = sz_W + sz_K + sz_U + sz_Q + sz_M + sz_g;
    size_t off = 0;
    float* p_W = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_W;
    float* p_K = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_K;
    float* p_U = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_U;
    float* p_Q = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_Q;
    float* p_M = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_M;
    float* p_g = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_g;

    bool set_persist = false;
    if (use_persist_l2 && g_wy_v4.has_persist && T >= T_MACRO_MAX * 2) {
        size_t cur_lim = 0;
        if (cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur_lim < (16ULL << 20)) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 16ULL << 20);
        }
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = g_wy_v4.slab;
        attr.accessPolicyWindow.num_bytes = act_bytes;
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
            set_persist = true;
        }
    }

    // [AF:GDP_PIPE2]
    const bool af_pipe2 = af(AF_GDP_PIPE2) != 0 && n_heads == 20 && !use_persist_l2 && T >= 4 * T_MACRO_MAX &&
                          2 * act_bytes <= g_wy_v4.slab_bytes;
    // [/AF]
    // [AF:AF_GDP_SCAN_BF16]
    if (af_scan_bf16) {
        static const bool bf16_attr_init = []() {
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_fused_conv_v2_bf16_kernel<10>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_fused_conv_v2_bf16_kernel<20>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_fused_conv_v2_bf16_kernel<24>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_v32_bf16_8w_kernel<10>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_v32_bf16_8w_kernel<20>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_v32_bf16_8w_kernel<24>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            return true;
        }();
        (void)bf16_attr_init;
    }
    // [/AF]
    // [AF:AF_GDP_SCAN_V32]
    const bool af_scan_v32 = !af_scan_bf16 && af(AF_GDP_SCAN_V32) != 0;
    if (af_scan_v32) {
        static const bool v32_attr_init = []() {
            constexpr int smem_bytes = static_cast<int>(sizeof(GdpScanV32Smem));
            NC_CUDA_CHECK(cudaFuncSetAttribute(gdp_wy_scan_chunk16_v32_8w_kernel<1, 10>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_v32_8w_kernel<1, 10>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            NC_CUDA_CHECK(cudaFuncSetAttribute(gdp_wy_scan_chunk16_v32_8w_kernel<1, 20>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_v32_8w_kernel<1, 20>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            NC_CUDA_CHECK(cudaFuncSetAttribute(gdp_wy_scan_chunk16_v32_8w_kernel<1, 24>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_v32_8w_kernel<1, 24>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            return true;
        }();
        (void)v32_attr_init;
    }
    // [/AF]
    for (int t_off = 0; t_off < T; t_off += T_MACRO_MAX) {
        int t_macro = (T - t_off < T_MACRO_MAX) ? (T - t_off) : T_MACRO_MAX;
        int n_chunks = (t_macro + B - 1) / B;
        const __nv_bfloat16* db_sub = decay_beta + static_cast<int64_t>(t_off) * db_dim;
        __nv_bfloat16* out_sub      = out + static_cast<int64_t>(t_off) * (n_heads * V_DIM);

        // [AF:AF_GDP_SCAN_BF16]
        if (af_scan_bf16) {
            auto* b_W = reinterpret_cast<__nv_bfloat16*>(p_W);
            auto* b_K = reinterpret_cast<__nv_bfloat16*>(p_K);
            auto* b_U = reinterpret_cast<__nv_bfloat16*>(p_U);
            auto* b_Q = reinterpret_cast<__nv_bfloat16*>(p_Q);
            auto* b_M = reinterpret_cast<__nv_bfloat16*>(p_M);
            if (n_heads == 20 && af_pipe2) {
                AfGdpPipe& pipe = g_af_gdp_pipe;
                const int m = t_off / T_MACRO_MAX;
                const size_t sel_b = (m & 1) ? (act_bytes / sizeof(__nv_bfloat16)) : 0;
                const size_t sel_g = (m & 1) ? (act_bytes / sizeof(float)) : 0;
                if (m == 0) pipe.open(stream);
                pipe.before_prep(m);
                gdp_wy_prep_chunk16_fused_conv_v2_bf16_kernel<20><<<dim3(n_chunks, 20), 256, 0, pipe.stream>>>(
                    qkv_in, in_row_stride, conv_w, conv_state, t_off, db_sub, A_log, dt_bias,
                    b_W + sel_b, b_K + sel_b, b_U + sel_b, b_Q + sel_b, b_M + sel_b, p_g + sel_g,
                    t_macro, n_chunks, decay_lower_bound);
                pipe.before_scan(m, stream);
                gdp_wy_scan_chunk16_v32_bf16_8w_kernel<20><<<dim3(20, 2), 256, 0, stream>>>(
                    b_W + sel_b, b_K + sel_b, b_U + sel_b, b_Q + sel_b, b_M + sel_b, p_g + sel_g,
                    ssm_state, out_sub, t_macro, n_chunks);
                pipe.after_scan(m, stream);
            } else if (n_heads == 20) {
                gdp_wy_prep_chunk16_fused_conv_v2_bf16_kernel<20><<<dim3(n_chunks, 20), 256, 0, stream>>>(
                    qkv_in, in_row_stride, conv_w, conv_state, t_off, db_sub, A_log, dt_bias,
                    b_W, b_K, b_U, b_Q, b_M, p_g, t_macro, n_chunks, decay_lower_bound);
                gdp_wy_scan_chunk16_v32_bf16_8w_kernel<20><<<dim3(20, 2), 256, 0, stream>>>(
                    b_W, b_K, b_U, b_Q, b_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
            } else if (n_heads == 10) {
                gdp_wy_prep_chunk16_fused_conv_v2_bf16_kernel<10><<<dim3(n_chunks, 10), 256, 0, stream>>>(
                    qkv_in, in_row_stride, conv_w, conv_state, t_off, db_sub, A_log, dt_bias,
                    b_W, b_K, b_U, b_Q, b_M, p_g, t_macro, n_chunks, decay_lower_bound);
                gdp_wy_scan_chunk16_v32_bf16_8w_kernel<10><<<dim3(10, 2), 256, 0, stream>>>(
                    b_W, b_K, b_U, b_Q, b_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
            } else {
                gdp_wy_prep_chunk16_fused_conv_v2_bf16_kernel<24><<<dim3(n_chunks, 24), 256, 0, stream>>>(
                    qkv_in, in_row_stride, conv_w, conv_state, t_off, db_sub, A_log, dt_bias,
                    b_W, b_K, b_U, b_Q, b_M, p_g, t_macro, n_chunks, decay_lower_bound);
                gdp_wy_scan_chunk16_v32_bf16_8w_kernel<24><<<dim3(24, 2), 256, 0, stream>>>(
                    b_W, b_K, b_U, b_Q, b_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
            }
            continue;
        }
        // [/AF]

        static const bool env_prep_v2_opt = []() {
            const char* e = std::getenv("NC_GDP_PREP_V2_OPT");
            return e ? (std::atoi(e) != 0) : true; // Round 21 Bet 2a (TP=4) + Round 30 Bet 3 (TP=2)
        }();
        const bool use_prep_v2_opt = (g_gdp_wy_prep_v2_opt_ovr >= 0) ? (g_gdp_wy_prep_v2_opt_ovr != 0) : env_prep_v2_opt;

        if (n_heads == 10) {
            if (g_gdp_wy_prep_v2_h10) {
                if (use_prep_v2_opt) {
                    gdp_wy_prep_chunk16_fused_conv_v2_opt_kernel<10><<<dim3(n_chunks, 10), 256, 0, stream>>>(
                        qkv_in, in_row_stride, conv_w, conv_state, t_off,
                        db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks, decay_lower_bound);
                } else {
                    gdp_wy_prep_chunk16_fused_conv_v2_kernel<10><<<dim3(n_chunks, 10), 256, 0, stream>>>(
                        qkv_in, in_row_stride, conv_w, conv_state, t_off,
                        db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks, decay_lower_bound);
                }
            } else {
                gdp_wy_prep_chunk16_fused_conv_kernel<10><<<dim3(n_chunks, 10), 128, 0, stream>>>(
                    qkv_in, in_row_stride, conv_w, conv_state, t_off,
                    db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks, decay_lower_bound);
            }
            // [AF:AF_GDP_SCAN_V32]
            if (af_scan_v32) {
                gdp_wy_scan_chunk16_v32_8w_kernel<1, 10><<<dim3(10, 2), 256, sizeof(GdpScanV32Smem), stream>>>(
                    p_W, p_K, p_U, p_Q, p_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
            } else
            // [/AF]
            gdp_wy_scan_chunk16_8w_kernel<1, 10><<<dim3(10, 4), 256, 0, stream>>>(
                p_W, p_K, p_U, p_Q, p_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
        } else if (n_heads == 20) {
            static const bool env_prep_v2 = []() {
                const char* e = std::getenv("NC_GDP_WY_PREP_V2");
                return e ? (std::atoi(e) != 0) : true;
            }();
            // [AF:GDP_PIPE2] same kernels and arguments as below, prep on its own stream and every other macro in the second bank
            if (af_pipe2 && env_prep_v2) {
                AfGdpPipe& pipe  = g_af_gdp_pipe;
                const int m      = t_off / T_MACRO_MAX;
                const size_t sel = (m & 1) ? act_bytes / sizeof(float) : 0;
                if (m == 0) pipe.open(stream);
                pipe.before_prep(m);
                (use_prep_v2_opt ? gdp_wy_prep_chunk16_fused_conv_v2_opt_kernel<20>
                                 : gdp_wy_prep_chunk16_fused_conv_v2_kernel<20>)<<<dim3(n_chunks, 20), 256, 0, pipe.stream>>>(
                    qkv_in, in_row_stride, conv_w, conv_state, t_off, db_sub, A_log, dt_bias,
                    p_W + sel, p_K + sel, p_U + sel, p_Q + sel, p_M + sel, p_g + sel, t_macro, n_chunks, decay_lower_bound);
                pipe.before_scan(m, stream);
                if (af_scan_v32) { // AF_GDP_SCAN_V32
                    gdp_wy_scan_chunk16_v32_8w_kernel<1, 20><<<dim3(20, 2), 256, sizeof(GdpScanV32Smem), stream>>>(
                        p_W + sel, p_K + sel, p_U + sel, p_Q + sel, p_M + sel, p_g + sel, ssm_state, out_sub, t_macro, n_chunks);
                } else
                gdp_wy_scan_chunk16_8w_kernel<1, 20><<<dim3(20, 4), 256, 0, stream>>>(
                    p_W + sel, p_K + sel, p_U + sel, p_Q + sel, p_M + sel, p_g + sel, ssm_state, out_sub, t_macro, n_chunks);
                pipe.after_scan(m, stream);
                continue;
            }
            // [/AF]
            const int af_part = gdp_wy_part_for_bench(); // [AF] 0 outside of tests/af/bench_layers.cu
            if (af_part == 2) {
            } else if (env_prep_v2) {
                if (use_prep_v2_opt) {
                    gdp_wy_prep_chunk16_fused_conv_v2_opt_kernel<20><<<dim3(n_chunks, 20), 256, 0, stream>>>(
                        qkv_in, in_row_stride, conv_w, conv_state, t_off,
                        db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks, decay_lower_bound);
                } else {
                    gdp_wy_prep_chunk16_fused_conv_v2_kernel<20><<<dim3(n_chunks, 20), 256, 0, stream>>>(
                        qkv_in, in_row_stride, conv_w, conv_state, t_off,
                        db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks, decay_lower_bound);
                }
            } else {
                gdp_wy_prep_chunk16_fused_conv_kernel<20><<<dim3(n_chunks, 20), 128, 0, stream>>>(
                    qkv_in, in_row_stride, conv_w, conv_state, t_off,
                    db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks, decay_lower_bound);
            }
            if (af_part == 1) continue;
            // [AF:AF_GDP_SCAN_V32]
            if (af_scan_v32) {
                gdp_wy_scan_chunk16_v32_8w_kernel<1, 20><<<dim3(20, 2), 256, sizeof(GdpScanV32Smem), stream>>>(
                    p_W, p_K, p_U, p_Q, p_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
            } else
            // [/AF]
            gdp_wy_scan_chunk16_8w_kernel<1, 20><<<dim3(20, 4), 256, 0, stream>>>(
                p_W, p_K, p_U, p_Q, p_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
        } else if (n_heads == 24) {
            gdp_wy_prep_chunk16_fused_conv_kernel<24><<<dim3(n_chunks, 24), 128, 0, stream>>>(
                qkv_in, in_row_stride, conv_w, conv_state, t_off,
                db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks, decay_lower_bound);
            // [AF:AF_GDP_SCAN_V32]
            if (af_scan_v32) {
                gdp_wy_scan_chunk16_v32_8w_kernel<1, 24><<<dim3(24, 2), 256, sizeof(GdpScanV32Smem), stream>>>(
                    p_W, p_K, p_U, p_Q, p_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
            } else
            // [/AF]
            gdp_wy_scan_chunk16_8w_kernel<1, 24><<<dim3(24, 4), 256, 0, stream>>>(
                p_W, p_K, p_U, p_Q, p_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
        } else {
            std::fprintf(stderr, "[gdp] Fatal: launch_gdp_fused_conv_wy unsupported n_heads=%d\n", n_heads);
            std::abort();
        }
    }

    // Update persistent conv_state[:, 0..2] AFTER all macro-chunks have finished reading it (zero R/W hazard!)
    gdp_update_conv_state_epilogue_kernel<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
        qkv_in, in_row_stride, conv_state, T, conv_dim);

    if (set_persist) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    }
}

namespace {

void dispatch_gdp_wy_impl(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_state,
    __nv_bfloat16* out,
    int T,
    bool use_8w_scan,
    int inv_mode,
    bool vec_io,
    int ubar_mode,
    cudaStream_t stream,
    int macro_chunks_override = 0,
    bool use_persist_l2 = false)
{
    g_wy_v4.ensure();
    constexpr int N_HEADS = GdpWyWorkspaceV4::N_HEADS;
    constexpr int V_DIM   = GdpWyWorkspaceV4::V_DIM;
    constexpr int B       = GdpWyWorkspaceV4::B;
    int macro_chunks = macro_chunks_override;
    if (macro_chunks <= 0) {
        // M8 (13.31 MiB) fits 16 MiB persisting L2; without persisting L2, M4 (6.66 MiB) stays naturally L2-resident.
        macro_chunks = (use_persist_l2 && g_wy_v4.has_persist) ? GdpWyWorkspaceV4::MAX_CHUNKS_MACRO : 4;
    }
    if (macro_chunks > GdpWyWorkspaceV4::MAX_CHUNKS_MACRO) macro_chunks = GdpWyWorkspaceV4::MAX_CHUNKS_MACRO;
    const int T_MACRO_MAX = macro_chunks * B;

    // Pack buffers tightly for active macro_chunks so persisting window covers 100% of active bytes!
    auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
    const int act_chunks = N_HEADS * macro_chunks;
    size_t sz_W = align256(static_cast<size_t>(act_chunks) * 48 * 128 * sizeof(float));
    size_t sz_K = align256(static_cast<size_t>(act_chunks) * 128 * 48 * sizeof(float));
    size_t sz_U = align256(static_cast<size_t>(act_chunks) * 64 * 48 * sizeof(float));
    size_t sz_Q = align256(static_cast<size_t>(act_chunks) * 16 * 128 * sizeof(float));
    size_t sz_M = align256(static_cast<size_t>(act_chunks) * 16 * 48 * sizeof(float));
    size_t sz_g = align256(static_cast<size_t>(act_chunks) * sizeof(float));
    size_t act_bytes = sz_W + sz_K + sz_U + sz_Q + sz_M + sz_g;
    size_t off = 0;
    float* p_W = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_W;
    float* p_K = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_K;
    float* p_U = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_U;
    float* p_Q = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_Q;
    float* p_M = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_M;
    float* p_g = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_g;

    bool set_persist = false;
    if (use_persist_l2 && g_wy_v4.has_persist && T >= T_MACRO_MAX * 2) {
        size_t cur_lim = 0;
        if (cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur_lim < (16ULL << 20)) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 16ULL << 20);
        }
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = g_wy_v4.slab;
        attr.accessPolicyWindow.num_bytes = act_bytes;
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
            set_persist = true;
        }
    }

    const int eff_ubar = use_8w_scan ? (ubar_mode > 1 ? 1 : ubar_mode) : 0;

    for (int t_off = 0; t_off < T; t_off += T_MACRO_MAX) {
        int t_macro = (T - t_off < T_MACRO_MAX) ? (T - t_off) : T_MACRO_MAX;
        int n_chunks = (t_macro + B - 1) / B;

        const __nv_bfloat16* qkv_sub = qkv_conv + static_cast<int64_t>(t_off) * 16896;
        const __nv_bfloat16* db_sub  = decay_beta + static_cast<int64_t>(t_off) * 96;
        __nv_bfloat16* out_sub       = out + static_cast<int64_t>(t_off) * (N_HEADS * V_DIM);

        if (inv_mode == 2) {
            if (vec_io) {
                gdp_wy_prep_chunk16_kernel<2, true, false><<<dim3(n_chunks, N_HEADS), 128, 0, stream>>>(
                    qkv_sub, db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks);
            } else {
                gdp_wy_prep_chunk16_kernel<2, false, false><<<dim3(n_chunks, N_HEADS), 128, 0, stream>>>(
                    qkv_sub, db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks);
            }
        } else if (inv_mode == 1) {
            if (vec_io) {
                gdp_wy_prep_chunk16_kernel<1, true, false><<<dim3(n_chunks, N_HEADS), 128, 0, stream>>>(
                    qkv_sub, db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks);
            } else {
                gdp_wy_prep_chunk16_kernel<1, false, false><<<dim3(n_chunks, N_HEADS), 128, 0, stream>>>(
                    qkv_sub, db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks);
            }
        } else {
            gdp_wy_prep_chunk16_kernel<0, false, false><<<dim3(n_chunks, N_HEADS), 128, 0, stream>>>(
                qkv_sub, db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks);
        }

        if (!use_8w_scan) {
            gdp_wy_scan_chunk16_kernel<<<dim3(N_HEADS, 4), 128, 0, stream>>>(
                p_W, p_K, p_U, p_Q, p_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
        } else if (eff_ubar == 1) {
            gdp_wy_scan_chunk16_8w_kernel<1><<<dim3(N_HEADS, 4), 256, 0, stream>>>(
                p_W, p_K, p_U, p_Q, p_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
        } else {
            gdp_wy_scan_chunk16_8w_kernel<0><<<dim3(N_HEADS, 4), 256, 0, stream>>>(
                p_W, p_K, p_U, p_Q, p_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
        }
    }

    if (set_persist) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    }
}
} // namespace

void launch_gdp_householder3_recurrent(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_state,
    float* ssm_snapshots,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream,
    int n_heads,
    float decay_lower_bound)
{
    if (T <= 0) return;

    // P1.3 / P2 / Round 4 Bet 1: Exact Chunkwise Rank-3 Householder WY TF32 Tensor Core prefill path!
    if (n_heads == 24 && decay_lower_bound <= -1e8f && T >= 32 && ssm_snapshots == nullptr) {
        static const bool env_use_8w_scan = []() {
            const char* e = std::getenv("NC_GDP_WY_SCAN");
            if (!e) return true;
            return std::strcmp(e, "4w") != 0 && std::strcmp(e, "0") != 0;
        }();
        static const int env_inv_mode = []() {
            const char* e = std::getenv("NC_GDP_WY_INV");
            if (e) {
                if (std::strcmp(e, "ref") == 0 || std::strcmp(e, "0") == 0) return 0;
                if (std::strcmp(e, "col") == 0 || std::strcmp(e, "1") == 0) return 1;
                return 2;
            }
            const char* ep = std::getenv("NC_GDP_WY_PREP");
            if (ep) {
                if (std::strcmp(ep, "reference") == 0 || std::strcmp(ep, "0") == 0) return 0;
                if (std::strcmp(ep, "columns") == 0) return 1;
            }
            return 2; // Round 4 Bet 1A: column-packed 1-warp/col right-looking exact inverse
        }();
        static const bool env_vec_io = []() {
            const char* e = std::getenv("NC_GDP_WY_IO");
            if (!e) return true;
            return std::strcmp(e, "scalar") != 0 && std::strcmp(e, "0") != 0;
        }();
        static const int env_ubar_mode = []() {
            const char* e = std::getenv("NC_GDP_WY_UBAR");
            if (!e) return 1; // U1 float2 scan loads (strictly beat U2 on GB10!)
            if (std::strcmp(e, "legacy") == 0 || std::strcmp(e, "0") == 0) return 0;
            return 1;
        }();
        static const int env_macro_chunks = []() {
            const char* e = std::getenv("NC_GDP_WY_MACRO");
            return e ? std::atoi(e) : 0; // 0 = auto (M4 on GB10 6.65 MiB L2-hot, M8 on RTX PRO 6000)
        }();
        static const bool env_persist_l2 = []() {
            const char* e = std::getenv("NC_GDP_WY_PERSIST");
            if (e) return std::atoi(e) != 0;
            // On 24 MiB L2 (GB10), reserving 16 MiB persisting L2 wins hugely on Track B (MXFP8+QMMA)
            // but starves Track A BF16 dense/MoE GEMMs. Only auto-enable on Track B or >=48 MiB L2 GPUs!
            int dev = 0;
            cudaDeviceProp prop{};
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                if (prop.l2CacheSize >= (48 << 20)) return true;
            }
            const char* emx = std::getenv("NC_DENSE_PREFILL_MX8");
            const char* eqm = std::getenv("NC_MOE_PREFILL_QMMA");
            bool track_b = (emx && std::atoi(emx) != 0) || (eqm && std::atoi(eqm) != 0);
            return track_b;
        }();

        dispatch_gdp_wy_impl(
            qkv_conv, decay_beta, A_log, dt_bias, ssm_state, out, T,
            env_use_8w_scan, env_inv_mode, env_vec_io, env_ubar_mode, stream,
            env_macro_chunks, env_persist_l2);
        return;
    }

    dim3 grid(n_heads, 4);
    gdp_householder3_recurrent_kernel<<<grid, 256, 0, stream>>>(
        qkv_conv, decay_beta, A_log, dt_bias, ssm_state, ssm_snapshots, out, T, n_heads, decay_lower_bound);
}

void launch_gdp_householder3_wy_explicit(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_state,
    __nv_bfloat16* out,
    int T,
    bool use_8w_scan,
    bool use_col_prep,
    cudaStream_t stream)
{
    if (T <= 0) return;
    dispatch_gdp_wy_impl(
        qkv_conv, decay_beta, A_log, dt_bias, ssm_state, out, T,
        use_8w_scan, use_col_prep ? 1 : 0, false, 0, stream);
}

void launch_gdp_householder3_wy_v4_explicit(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_state,
    __nv_bfloat16* out,
    int T,
    int inv_mode,
    bool vec_io,
    int ubar_mode,
    cudaStream_t stream)
{
    if (T <= 0) return;
    // Encoding in ubar_mode for clean bench sweeps:
    //   0..1: M8 normal | 10..11: M4 normal | 20..21: M2 normal | 30..31: M6 normal
    //   110..111: M4 persist | 100..101: M8 persist | 120..121: M2 persist
    bool persist = (ubar_mode >= 100);
    int code = persist ? (ubar_mode - 100) : ubar_mode;
    int mc = 8;
    if (code >= 30)      { mc = 6; code -= 30; }
    else if (code >= 20) { mc = 2; code -= 20; }
    else if (code >= 10) { mc = 4; code -= 10; }
    dispatch_gdp_wy_impl(
        qkv_conv, decay_beta, A_log, dt_bias, ssm_state, out, T,
        true, inv_mode, vec_io, code, stream, mc, persist);
}

void launch_gdp_gated_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    int gate_stride,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T, int n_heads, int head_dim, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    int total_groups = T * n_heads;
    int warps_per_blk = 4;
    int grid = (total_groups + warps_per_blk - 1) / warps_per_blk;
    gdp_gated_rmsnorm_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(
        x, gate, gate_stride, weight, out, T, n_heads, head_dim, eps);
}

void launch_gdp_gated_rmsnorm_to_mxfp8_lt(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    int gate_stride,
    const __nv_bfloat16* weight,
    uint8_t* dst_fp8,
    uint8_t* dst_scale_lt,
    int T, int n_heads, int head_dim, float eps,
    cudaStream_t stream)
{
    if (T <= 0 || head_dim != 64 || ((n_heads * head_dim) % 128) != 0) return;
    int sf_rows = ((T + 127) / 128) * 128;
    int total_groups = sf_rows * n_heads;
    int warps_per_blk = 4;
    int grid = (total_groups + warps_per_blk - 1) / warps_per_blk;
    gdp_gated_rmsnorm_to_mxfp8_lt_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(
        x, gate, gate_stride, weight, dst_fp8, dst_scale_lt, T, sf_rows, n_heads, head_dim, eps);
}

namespace {

__global__ void gdp_commit_snapshot_kernel(
    uint8_t* __restrict__ conv_state,
    const uint8_t* __restrict__ conv_snaps,
    uint8_t* __restrict__ ssm_state,
    const uint8_t* __restrict__ ssm_snaps,
    size_t conv_layer_bytes,
    size_t ssm_layer_bytes,
    int accepted_idx)
{
    int g = blockIdx.y; // 0 .. num_layers - 1
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    // 1. Copy SSM state (768 KiB per layer, 16-byte aligned uint4)
    size_t ssm_u4 = ssm_layer_bytes >> 4;
    const uint4* s_src = reinterpret_cast<const uint4*>(
        ssm_snaps + (static_cast<size_t>(g) * 4 + accepted_idx) * ssm_layer_bytes);
    uint4* s_dst = reinterpret_cast<uint4*>(
        ssm_state + static_cast<size_t>(g) * ssm_layer_bytes);
    for (size_t i = tid; i < ssm_u4; i += stride) {
        s_dst[i] = s_src[i];
    }

    // 2. Copy Conv1d state (~101 KiB per layer, 16-byte aligned uint4)
    size_t conv_u4 = conv_layer_bytes >> 4;
    const uint4* c_src = reinterpret_cast<const uint4*>(
        conv_snaps + (static_cast<size_t>(g) * 4 + accepted_idx) * conv_layer_bytes);
    uint4* c_dst = reinterpret_cast<uint4*>(
        conv_state + static_cast<size_t>(g) * conv_layer_bytes);
    for (size_t i = tid; i < conv_u4; i += stride) {
        c_dst[i] = c_src[i];
    }
}

} // namespace

void launch_gdp_commit_snapshot(
    __nv_bfloat16* conv_state,
    const __nv_bfloat16* conv_snaps,
    float* ssm_state,
    const float* ssm_snaps,
    int num_layers,
    size_t conv_layer_bytes,
    size_t ssm_layer_bytes,
    int accepted_idx,
    cudaStream_t stream)
{
    if (num_layers <= 0) return;
    // 8 blocks per layer * 32 layers = 256 blocks (saturates all 48 SMs on GB10 & 188 SMs on Pro 6000!)
    dim3 grid(8, num_layers);
    gdp_commit_snapshot_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<uint8_t*>(conv_state),
        reinterpret_cast<const uint8_t*>(conv_snaps),
        reinterpret_cast<uint8_t*>(ssm_state),
        reinterpret_cast<const uint8_t*>(ssm_snaps),
        conv_layer_bytes, ssm_layer_bytes, accepted_idx);
}

namespace {

// P1.1: Batched Multi-Lane GDP Conv1d+SiLU with Zero-Copy 5-Slot Ring Rotation
__device__ __forceinline__ void gdp_causal_conv1d_silu_lanes_impl(
    const __nv_bfloat16* __restrict__ qkv_in,
    int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    const GdpRingLaneBatch& batch,
    int gdp_idx,
    __nv_bfloat16* __restrict__ qkv_out,
    int conv_dim)
{
    int l = blockIdx.y;
    if (l >= batch.num_lanes) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    int row0 = batch.row0[l];
    int T    = batch.rows[l];
    int cbuf = batch.committed_buf[l];
    int wr   = batch.write_ring[l];
    __nv_bfloat16* ring = batch.conv_ring[l];

    const size_t conv_layer_elems = static_cast<size_t>(conv_dim) * SequenceState::CONV_HIST;
    const size_t slab_stride = static_cast<size_t>(batch.n_gdp_layers) * conv_layer_elems;
    const size_t layer_off = static_cast<size_t>(gdp_idx) * conv_layer_elems + static_cast<size_t>(c) * 3;

    const __nv_bfloat16* w = conv_w + static_cast<int64_t>(c) * 4;
    float w0 = __bfloat162float(w[0]);
    float w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]);
    float w3 = __bfloat162float(w[3]);

    __nv_bfloat16* st_in = ring + static_cast<size_t>(cbuf) * slab_stride + layer_off;
    float s0 = __bfloat162float(st_in[0]);
    float s1 = __bfloat162float(st_in[1]);
    float s2 = __bfloat162float(st_in[2]);

    for (int t = 0; t < T; ++t) {
        int r = row0 + t;
        float x = __bfloat162float(qkv_in[static_cast<int64_t>(r) * in_row_stride + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        qkv_out[static_cast<int64_t>(r) * conv_dim + c] = __float2bfloat16(siluf_fast(y));

        s0 = s1;
        s1 = s2;
        s2 = x;

        if (wr) {
            int dst_buf = (cbuf + 1 + t) % SequenceState::GDP_RING_SLOTS;
            __nv_bfloat16* st_out = ring + static_cast<size_t>(dst_buf) * slab_stride + layer_off;
            st_out[0] = __float2bfloat16(s0);
            st_out[1] = __float2bfloat16(s1);
            st_out[2] = __float2bfloat16(s2);
        }
    }

    if (!wr) {
        st_in[0] = __float2bfloat16(s0);
        st_in[1] = __float2bfloat16(s1);
        st_in[2] = __float2bfloat16(s2);
    }
}

__global__ void gdp_causal_conv1d_silu_lanes_kernel(
    const __nv_bfloat16* __restrict__ qkv_in, int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w, GdpRingLaneBatch batch,
    int gdp_idx, __nv_bfloat16* __restrict__ qkv_out, int conv_dim)
{
    gdp_causal_conv1d_silu_lanes_impl(qkv_in, in_row_stride, conv_w, batch, gdp_idx, qkv_out, conv_dim);
}

__global__ void gdp_causal_conv1d_silu_lanes_dev_kernel(
    const __nv_bfloat16* __restrict__ qkv_in, int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w, const GdpRingLaneBatch* __restrict__ d_batch,
    int gdp_idx, __nv_bfloat16* __restrict__ qkv_out, int conv_dim)
{
    gdp_causal_conv1d_silu_lanes_impl(qkv_in, in_row_stride, conv_w, *d_batch, gdp_idx, qkv_out, conv_dim);
}

// P1.1 + Round 5 Bet 3 (Variant B1): Batched Multi-Lane Rank-3 Householder GDP with
// Anchored Deferred Exact FP32 Rank-One Replay!
//   - Row t=0 is ALWAYS committed (proven invariant): anchor-write FP32 ssm_anchor ONCE after t=0!
//   - Speculative rows t=1..T-1 write compact B1 records (g_exp[24], k_norm[24,3,128], d_v[24,3,64]
//     = 55,392 B/L) into ping-pong bank (rb ^ 1) with single-writer ownership (0 redundant writes)!
//   - Next step replays ONLY pending_tau = committed_count - 1 (0..3, E=0.836 at C=4!) via exact
//     zero-reduction FP32 rank-one FMA (0 bit diffs vs full 5-slot ring, saves 173-262 MiB/step
//     and 343.4 MiB VRAM across 4 slots)!
__device__ __forceinline__ void gdp_householder3_recurrent_lanes_impl(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ decay_beta,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const GdpRingLaneBatch& batch,
    int gdp_idx,
    __nv_bfloat16* __restrict__ out)
{
    const int n_heads       = batch.n_gdp_heads;
    const int n_layers      = batch.n_gdp_layers;
    constexpr int K_DIM     = 128;
    constexpr int V_DIM     = 64;
    constexpr int H_STEPS   = 3;
    const int conv_dim      = batch.conv_dim;
    const int q_off         = 0;
    const int k_off         = n_heads * K_DIM;
    const int v_off         = n_heads * (K_DIM + H_STEPS * K_DIM);
    const int db_dim        = n_heads * (1 + H_STEPS);
    const float d_lb        = batch.decay_lower_bound;
    constexpr float Q_SCALE = 0.08838834764831845f;
    constexpr float L2_EPS  = 1e-6f;
    const size_t g_pad        = (static_cast<size_t>(n_heads) + 3ULL) & ~3ULL;
    const size_t replay_layer = g_pad + static_cast<size_t>(n_heads) * (3ULL * K_DIM + 3ULL * V_DIM);
    const size_t replay_bank  = static_cast<size_t>(SequenceState::GDP_SPEC_MAX) * static_cast<size_t>(n_layers) * replay_layer;
    const size_t dv_off       = g_pad + static_cast<size_t>(n_heads) * 3ULL * K_DIM;
    const size_t ssm_layer_el = static_cast<size_t>(n_heads) * V_DIM * K_DIM;

    int l = blockIdx.z;
    if (l >= batch.num_lanes) return;
    int head   = blockIdx.x;
    if (head >= n_heads) return;
    int v_tile = blockIdx.y;
    int warp   = threadIdx.x >> 5;
    int lane   = threadIdx.x & 31;

    int v0 = v_tile * 16 + warp * 2;
    int v1 = v0 + 1;
    int k_base = lane * 4;

    int row0    = batch.row0[l];
    int T       = batch.rows[l];
    int wr      = batch.write_ring[l];
    int p_tau   = batch.pending_tau[l];
    int rb      = batch.read_bank[l];
    float* anchor = batch.ssm_anchor[l];
    float* replay = batch.ssm_replay[l];

    float a_neg_exp = -expf(__bfloat162float(A_log[head]));
    float dt_b      = __bfloat162float(dt_bias[head]);

    size_t layer_base = static_cast<size_t>(gdp_idx) * ssm_layer_el;
    size_t off0 = layer_base + static_cast<size_t>((head * V_DIM + v0) * K_DIM + k_base);
    size_t off1 = layer_base + static_cast<size_t>((head * V_DIM + v1) * K_DIM + k_base);

    float4* s_ptr0 = reinterpret_cast<float4*>(anchor + off0);
    float4* s_ptr1 = reinterpret_cast<float4*>(anchor + off1);
    float4 st0 = *s_ptr0;
    float4 st1 = *s_ptr1;

    // Step A: Deferred exact zero-reduction FP32 rank-one replay of pending_tau (0..5) accepted spec rows!
    if (p_tau > 0 && replay != nullptr) {
        const float* rbank = replay + static_cast<size_t>(rb) * replay_bank;
        for (int p = 0; p < p_tau; ++p) {
            const float* rec = rbank + (static_cast<size_t>(p) * static_cast<size_t>(n_layers) + gdp_idx) * replay_layer;
            float g_exp = rec[head];
            st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
            st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;
            #pragma unroll
            for (int r = 0; r < H_STEPS; ++r) {
                float4 kv = *reinterpret_cast<const float4*>(rec + g_pad + static_cast<size_t>(head * H_STEPS + r) * K_DIM + k_base);
                float2 dv = *reinterpret_cast<const float2*>(rec + dv_off + static_cast<size_t>(head * H_STEPS + r) * V_DIM + v0);
                st0.x = fmaf(dv.x, kv.x, st0.x);
                st0.y = fmaf(dv.x, kv.y, st0.y);
                st0.z = fmaf(dv.x, kv.z, st0.z);
                st0.w = fmaf(dv.x, kv.w, st0.w);
                st1.x = fmaf(dv.y, kv.x, st1.x);
                st1.y = fmaf(dv.y, kv.y, st1.y);
                st1.z = fmaf(dv.y, kv.z, st1.z);
                st1.w = fmaf(dv.y, kv.w, st1.w);
            }
        }
    }

    const bool write_k_owner = (v_tile == 0 && warp == 0);
    float* wbank = (wr && replay != nullptr) ? (replay + static_cast<size_t>(rb ^ 1) * replay_bank) : nullptr;

    // Step B: Main token loop (t = 0..T-1)
    for (int t = 0; t < T; ++t) {
        int r_abs = row0 + t;
        const __nv_bfloat16* tok_qkv = qkv_conv + static_cast<int64_t>(r_abs) * conv_dim;
        const __nv_bfloat16* tok_db  = decay_beta + static_cast<int64_t>(r_abs) * db_dim;

        float decay_raw = __bfloat162float(tok_db[head]) + dt_b;
        float sp = (decay_raw <= 20.0f) ? log1pf(expf(decay_raw)) : decay_raw;
        float g_log = a_neg_exp * sp;
        if (d_lb > -1e8f) g_log = fmaxf(g_log, d_lb);
        float g_exp = expf(g_log);

        st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
        st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;

        float* wrec = (wbank != nullptr && t >= 1)
            ? (wbank + (static_cast<size_t>(t - 1) * static_cast<size_t>(n_layers) + gdp_idx) * replay_layer)
            : nullptr;
        if (wrec != nullptr && write_k_owner && lane == 0) {
            wrec[head] = g_exp;
        }

        #pragma unroll
        for (int r = 0; r < H_STEPS; ++r) {
            const __nv_bfloat16* k_ptr = tok_qkv + k_off + ((head * H_STEPS + r) * K_DIM + k_base);
            uint2 kv_raw = *reinterpret_cast<const uint2*>(k_ptr);
            float2 kf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv_raw.x));
            float2 kf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv_raw.y));
            float k0 = kf01.x, k1 = kf01.y, k2 = kf23.x, k3 = kf23.y;

            float k_ss = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            float k_inv = rsqrtf(k_ss + L2_EPS);
            k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;

            float beta_r = sigmoidf_fast(__bfloat162float(tok_db[n_heads + head * H_STEPS + r]));
            const __nv_bfloat16* v_ptr = tok_qkv + v_off + (head * H_STEPS + r) * V_DIM;
            float target_v0 = __bfloat162float(v_ptr[v0]);
            float target_v1 = __bfloat162float(v_ptr[v1]);

            float pred0 = warp_reduce_sum(fmaf(st0.x, k0, fmaf(st0.y, k1, fmaf(st0.z, k2, st0.w * k3))));
            float pred1 = warp_reduce_sum(fmaf(st1.x, k0, fmaf(st1.y, k1, fmaf(st1.z, k2, st1.w * k3))));

            float d0 = beta_r * (target_v0 - pred0);
            float d1 = beta_r * (target_v1 - pred1);

            st0.x = fmaf(d0, k0, st0.x);
            st0.y = fmaf(d0, k1, st0.y);
            st0.z = fmaf(d0, k2, st0.z);
            st0.w = fmaf(d0, k3, st0.w);

            st1.x = fmaf(d1, k0, st1.x);
            st1.y = fmaf(d1, k1, st1.y);
            st1.z = fmaf(d1, k2, st1.z);
            st1.w = fmaf(d1, k3, st1.w);

            if (wrec != nullptr) {
                if (write_k_owner) {
                    *reinterpret_cast<float4*>(wrec + g_pad + static_cast<size_t>(head * H_STEPS + r) * K_DIM + k_base) =
                        make_float4(k0, k1, k2, k3);
                }
                if (lane == 0) {
                    *reinterpret_cast<float2*>(wrec + dv_off + static_cast<size_t>(head * H_STEPS + r) * V_DIM + v0) =
                        make_float2(d0, d1);
                }
            }
        }

        const __nv_bfloat16* q_ptr = tok_qkv + q_off + head * K_DIM + k_base;
        uint2 qv_raw = *reinterpret_cast<const uint2*>(q_ptr);
        float2 qf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv_raw.x));
        float2 qf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv_raw.y));
        float q0 = qf01.x, q1 = qf01.y, q2 = qf23.x, q3 = qf23.y;

        float q_ss = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float q_inv = rsqrtf(q_ss + L2_EPS) * Q_SCALE;
        q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;

        float o0 = warp_reduce_sum(fmaf(st0.x, q0, fmaf(st0.y, q1, fmaf(st0.z, q2, st0.w * q3))));
        float o1 = warp_reduce_sum(fmaf(st1.x, q0, fmaf(st1.y, q1, fmaf(st1.z, q2, st1.w * q3))));

        if (lane == 0) {
            __nv_bfloat16* o_row = out + static_cast<int64_t>(r_abs) * (n_heads * V_DIM) + head * V_DIM;
            o_row[v0] = __float2bfloat16(o0);
            o_row[v1] = __float2bfloat16(o1);
        }

        // Anchor-write ONCE immediately after row t=0 (proven always committed!)
        if (wr && t == 0) {
            *s_ptr0 = st0;
            *s_ptr1 = st1;
        }
    }

    if (!wr) {
        *s_ptr0 = st0;
        *s_ptr1 = st1;
    }
}

// All-32-layer canonical SSM flush kernel: folds pending_tau (1..3) B1 records into ssm_anchor
// strictly before save_checkpoint() or any non-lanes forward_trunk() transition!
__global__ void gdp_flush_pending_ssm_kernel(
    float* __restrict__ ssm_anchor,
    const float* __restrict__ ssm_replay,
    int read_bank,
    int pending_tau,
    int n_heads,
    int n_gdp_layers)
{
    constexpr int V_DIM   = 64;
    constexpr int K_DIM   = 128;
    constexpr int H_STEPS = 3;
    const size_t g_pad        = (static_cast<size_t>(n_heads) + 3ULL) & ~3ULL;
    const size_t replay_layer = g_pad + static_cast<size_t>(n_heads) * (3ULL * K_DIM + 3ULL * V_DIM);
    const size_t replay_bank  = static_cast<size_t>(SequenceState::GDP_SPEC_MAX) * static_cast<size_t>(n_gdp_layers) * replay_layer;
    const size_t dv_off       = g_pad + static_cast<size_t>(n_heads) * 3ULL * K_DIM;
    const size_t ssm_layer_el = static_cast<size_t>(n_heads) * V_DIM * K_DIM;

    int head    = blockIdx.x;
    int v_tile  = blockIdx.y;
    int gdp_idx = blockIdx.z;
    if (head >= n_heads || gdp_idx >= n_gdp_layers) return;
    int warp    = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;

    int v0 = v_tile * 16 + warp * 2;
    int v1 = v0 + 1;
    int k_base = lane * 4;

    size_t layer_base = static_cast<size_t>(gdp_idx) * ssm_layer_el;
    size_t off0 = layer_base + static_cast<size_t>((head * V_DIM + v0) * K_DIM + k_base);
    size_t off1 = layer_base + static_cast<size_t>((head * V_DIM + v1) * K_DIM + k_base);

    float4* s_ptr0 = reinterpret_cast<float4*>(ssm_anchor + off0);
    float4* s_ptr1 = reinterpret_cast<float4*>(ssm_anchor + off1);
    float4 st0 = *s_ptr0;
    float4 st1 = *s_ptr1;

    const float* rbank = ssm_replay + static_cast<size_t>(read_bank) * replay_bank;
    for (int p = 0; p < pending_tau; ++p) {
        const float* rec = rbank + (static_cast<size_t>(p) * static_cast<size_t>(n_gdp_layers) + gdp_idx) * replay_layer;
        float g_exp = rec[head];
        st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
        st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;
        #pragma unroll
        for (int r = 0; r < H_STEPS; ++r) {
            float4 kv = *reinterpret_cast<const float4*>(rec + g_pad + static_cast<size_t>(head * H_STEPS + r) * K_DIM + k_base);
            float2 dv = *reinterpret_cast<const float2*>(rec + dv_off + static_cast<size_t>(head * H_STEPS + r) * V_DIM + v0);
            st0.x = fmaf(dv.x, kv.x, st0.x);
            st0.y = fmaf(dv.x, kv.y, st0.y);
            st0.z = fmaf(dv.x, kv.z, st0.z);
            st0.w = fmaf(dv.x, kv.w, st0.w);
            st1.x = fmaf(dv.y, kv.x, st1.x);
            st1.y = fmaf(dv.y, kv.y, st1.y);
            st1.z = fmaf(dv.y, kv.z, st1.z);
            st1.w = fmaf(dv.y, kv.w, st1.w);
        }
    }

    *s_ptr0 = st0;
    *s_ptr1 = st1;
}

__global__ void gdp_householder3_recurrent_lanes_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv, const __nv_bfloat16* __restrict__ decay_beta,
    const __nv_bfloat16* __restrict__ A_log, const __nv_bfloat16* __restrict__ dt_bias,
    GdpRingLaneBatch batch, int gdp_idx, __nv_bfloat16* __restrict__ out)
{
    gdp_householder3_recurrent_lanes_impl(qkv_conv, decay_beta, A_log, dt_bias, batch, gdp_idx, out);
}

__global__ void gdp_householder3_recurrent_lanes_dev_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv, const __nv_bfloat16* __restrict__ decay_beta,
    const __nv_bfloat16* __restrict__ A_log, const __nv_bfloat16* __restrict__ dt_bias,
    const GdpRingLaneBatch* __restrict__ d_batch, int gdp_idx, __nv_bfloat16* __restrict__ out)
{
    gdp_householder3_recurrent_lanes_impl(qkv_conv, decay_beta, A_log, dt_bias, *d_batch, gdp_idx, out);
}

} // namespace

void launch_gdp_causal_conv1d_silu_lanes(
    const __nv_bfloat16* qkv_in,
    int in_row_stride,
    const __nv_bfloat16* conv_w,
    const GdpRingLaneBatch& batch,
    int gdp_idx,
    __nv_bfloat16* qkv_out,
    int conv_dim,
    cudaStream_t stream)
{
    if (batch.num_lanes <= 0) return;
    int threads = 256;
    dim3 grid((conv_dim + threads - 1) / threads, batch.num_lanes);
    gdp_causal_conv1d_silu_lanes_kernel<<<grid, threads, 0, stream>>>(
        qkv_in, in_row_stride, conv_w, batch, gdp_idx, qkv_out, conv_dim);
}

void launch_gdp_householder3_recurrent_lanes(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const GdpRingLaneBatch& batch,
    int gdp_idx,
    __nv_bfloat16* out,
    cudaStream_t stream)
{
    if (batch.num_lanes <= 0) return;
    dim3 grid(batch.n_gdp_heads, 4, batch.num_lanes);
    gdp_householder3_recurrent_lanes_kernel<<<grid, 256, 0, stream>>>(
        qkv_conv, decay_beta, A_log, dt_bias, batch, gdp_idx, out);
}

void launch_gdp_causal_conv1d_silu_lanes_dev(
    const __nv_bfloat16* qkv_in,
    int in_row_stride,
    const __nv_bfloat16* conv_w,
    const GdpRingLaneBatch* d_batch,
    int num_lanes,
    int gdp_idx,
    __nv_bfloat16* qkv_out,
    int conv_dim,
    cudaStream_t stream)
{
    if (num_lanes <= 0) return;
    int threads = 256;
    dim3 grid((conv_dim + threads - 1) / threads, num_lanes);
    gdp_causal_conv1d_silu_lanes_dev_kernel<<<grid, threads, 0, stream>>>(
        qkv_in, in_row_stride, conv_w, d_batch, gdp_idx, qkv_out, conv_dim);
}

void launch_gdp_householder3_recurrent_lanes_dev(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const GdpRingLaneBatch* d_batch,
    int num_lanes,
    int gdp_idx,
    __nv_bfloat16* out,
    cudaStream_t stream,
    int n_heads)
{
    if (num_lanes <= 0) return;
    dim3 grid(n_heads, 4, num_lanes);
    gdp_householder3_recurrent_lanes_dev_kernel<<<grid, 256, 0, stream>>>(
        qkv_conv, decay_beta, A_log, dt_bias, d_batch, gdp_idx, out);
}

void launch_gdp_flush_pending_ssm(
    float* ssm_anchor,
    const float* ssm_replay,
    int read_bank,
    int pending_tau,
    cudaStream_t stream,
    int n_heads,
    int n_gdp_layers)
{
    if (pending_tau <= 0 || ssm_anchor == nullptr || ssm_replay == nullptr) return;
    dim3 grid(n_heads, 4, n_gdp_layers);
    gdp_flush_pending_ssm_kernel<<<grid, 256, 0, stream>>>(
        ssm_anchor, ssm_replay, read_bank, pending_tau, n_heads, n_gdp_layers);
}

} // namespace nc
