// AF_GDP_DECODE_FUSE: gdp_causal_conv1d_silu_lanes_dev_kernel, gdp_householder3_recurrent_lanes_dev_kernel and
// fitq_gdp_gated_rmsnorm_a8_kernel in one launch, with the bits of the three.
//
// Grid (heads, 4 V tiles, lanes), 8 warps, the grid of the recurrence. Every block convolves the 512 Q and K channels of its head and its own
// 3 x 16 V channels into shared memory, eight tokens at a time, so gdp_qkv_conv is neither written nor read. The arithmetic of the three
// kernels is copied word for word, including the points where they round to BF16: --use_fast_math contracts by expression.
//
// The last of the eight blocks of a head pair (128 columns, one rotation block) writes the convolution history and makes the int8 rows. The
// history cannot be written earlier: without the ring it is updated in place, and the four V tiles of a head all read it.
#include "af_gdp_fuse.cuh"

#include <cuda_bf16.h>

namespace nc {
namespace {

constexpr int K_DIM = 128, V_DIM = 64, HS = 3, TILES = 4;
constexpr int V_ROWS = V_DIM / TILES;                        // per block
constexpr int CHUNK = 8;                                     // tokens in shared memory at a time
constexpr int QK = (1 + HS) * K_DIM;                         // Q and K channels of one head
constexpr int CH = QK + HS * V_ROWS;                         // channels of one block
constexpr int HEAD_CH = QK + HS * V_DIM;                     // channels of one head
constexpr int PASSES = (CH + 255) / 256;                     // channels per thread
constexpr float INV_SQRT_128 = 0.08838834764831844296f;

__device__ __forceinline__ float siluf_fast(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoidf_fast(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Rows written by other blocks of this launch
__device__ __forceinline__ uint2 ld_cg_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ float ld_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint16_t raw(float x) {
    const __nv_bfloat16 b = __float2bfloat16(x);
    return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ float2 lo2(const uint2& u) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x)); }
__device__ __forceinline__ float2 hi2(const uint2& u) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y)); }

// Rotation and int8 rows as in src/kernels/fitq_kernels.cu
__device__ __forceinline__ void wht128_warp(float& v0, float& v1, float& v2, float& v3) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2;
    v2 = a0 - a2;
    v1 = a1 + a3;
    v3 = a1 - a3;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    v0 *= INV_SQRT_128;
    v1 *= INV_SQRT_128;
    v2 *= INV_SQRT_128;
    v3 *= INV_SQRT_128;
}

__device__ __forceinline__ void apply_signs4(float& v0, float& v1, float& v2, float& v3, uint32_t sign_word, int bit0) {
    uint32_t bits = (sign_word >> bit0) & 0xFu;
    if (bits & 1u) v0 = -v0;
    if (bits & 2u) v1 = -v1;
    if (bits & 4u) v2 = -v2;
    if (bits & 8u) v3 = -v3;
}

__device__ __forceinline__ uint32_t quant_block128_a8_warp(float v0, float v1, float v2, float v3, float& out_scale, int32_t& out_block_sum) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    amax = fmaxf(amax, 1e-8f);
    float inv = 127.0f / amax;
    out_scale = amax * (1.0f / 127.0f);

    auto q8 = [&](float x) -> uint32_t {
        int qi = __float2int_rn(x * inv);
        qi = max(-127, min(127, qi));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    uint32_t packed = q8(v0) | (q8(v1) << 8) | (q8(v2) << 16) | (q8(v3) << 24);
    int32_t s;
    asm("dp4a.s32.s32 %0, %1, 0x01010101, 0;" : "=r"(s) : "r"(packed));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    out_block_sum = s;
    return packed;
}

// Channel of the convolution. In a block, idx runs over [Q 128][K 3 x 128][V 3 x V_ROWS] of its head and V tile, with v_rows = V_DIM over the
// whole head.
__device__ __forceinline__ int channel(int idx, int head, int heads, int v0, int v_rows) {
    if (idx < K_DIM) return head * K_DIM + idx;
    if (idx < QK) return heads * K_DIM + head * HS * K_DIM + (idx - K_DIM);
    const int v = idx - QK, r = v / v_rows;
    return heads * QK + (head * HS + r) * V_DIM + v0 + (v - r * v_rows);
}

// True in every thread of the block that arrives last. All stores of the blocks before it are visible to it.
__device__ __forceinline__ bool last_block(int32_t* counter, int blocks, int& s_last) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        s_last = atomicAdd(counter, 1) + 1 == blocks;
        if (s_last) *counter = 0;
        __threadfence();
    }
    __syncthreads();
    return s_last != 0;
}

template <bool EARLY_WO>
__global__ void __launch_bounds__(256) af_gdp_decode_fuse_kernel(AfGdpFuse a) {
    // AF_GDP_WO_PDL. Every CTA participates, including inactive graph lanes.
    // The WO grid can fetch weights only. It waits for this entire grid before
    // reading activations or reusing the arrival counters and partial sums.
    if constexpr (EARLY_WO) cudaTriggerProgrammaticLaunchCompletion();
    const GdpRingLaneBatch& batch = *a.batch;
    const int head = blockIdx.x, v_tile = blockIdx.y, l = blockIdx.z;
    if (l >= batch.num_lanes) return;                        // canonical graphs hold more lanes than a step uses
    const int n_heads = a.heads, pairs = n_heads >> 1;
    const int conv_dim = n_heads * HEAD_CH;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_layers = batch.n_gdp_layers;

    const int row0 = batch.row0[l], T = batch.rows[l], wr = batch.write_ring[l], cbuf = batch.committed_buf[l];
    const int p_tau = batch.pending_tau[l], rb = batch.read_bank[l];
    const float d_lb = batch.decay_lower_bound;

    alignas(8) __shared__ uint16_t s_c[CHUNK][CH];
    __shared__ int s_last;

    // ---- convolution: two or three channels per thread, their history stays in registers ----
    const size_t conv_layer = static_cast<size_t>(conv_dim) * SequenceState::CONV_HIST;
    const size_t slab = static_cast<size_t>(n_layers) * conv_layer;
    __nv_bfloat16* ring_layer = batch.conv_ring[l] + static_cast<size_t>(a.layer) * conv_layer;
    const __nv_bfloat16* hist = ring_layer + static_cast<size_t>(cbuf) * slab;
    int   ch[PASSES];
    float w[PASSES][4], h[PASSES][3];
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int idx = p * 256 + tid;
        if (idx >= CH) { ch[p] = -1; continue; }
        const int c = channel(idx, head, n_heads, v_tile * V_ROWS, V_ROWS);
        ch[p] = c;
        const uint2 wv = *reinterpret_cast<const uint2*>(a.conv_w + static_cast<int64_t>(c) * 4);
        const float2 w01 = lo2(wv), w23 = hi2(wv);
        w[p][0] = w01.x; w[p][1] = w01.y; w[p][2] = w23.x; w[p][3] = w23.y;
        #pragma unroll
        for (int i = 0; i < 3; ++i) h[p][i] = __bfloat162float(hist[static_cast<size_t>(c) * 3 + i]);
    }

    // ---- state of the recurrence ----
    constexpr float Q_SCALE = 0.08838834764831845f;
    constexpr float L2_EPS  = 1e-6f;
    const size_t g_pad        = (static_cast<size_t>(n_heads) + 3ULL) & ~3ULL;
    const size_t replay_layer = g_pad + static_cast<size_t>(n_heads) * (3ULL * K_DIM + 3ULL * V_DIM);
    const size_t replay_bank  = static_cast<size_t>(SequenceState::GDP_SPEC_MAX) * static_cast<size_t>(n_layers) * replay_layer;
    const size_t dv_off       = g_pad + static_cast<size_t>(n_heads) * 3ULL * K_DIM;
    const size_t ssm_layer_el = static_cast<size_t>(n_heads) * V_DIM * K_DIM;

    const int v0 = v_tile * V_ROWS + warp * 2, v1 = v0 + 1, k_base = lane * 4;
    const float a_neg_exp = -expf(__bfloat162float(a.A_log[head]));
    const float dt_b      = __bfloat162float(a.dt_bias[head]);
    float* replay = batch.ssm_replay[l];
    float* state  = batch.ssm_anchor[l] + static_cast<size_t>(a.layer) * ssm_layer_el;
    float4* s_ptr0 = reinterpret_cast<float4*>(state + static_cast<size_t>((head * V_DIM + v0) * K_DIM + k_base));
    float4* s_ptr1 = reinterpret_cast<float4*>(state + static_cast<size_t>((head * V_DIM + v1) * K_DIM + k_base));
    float4 st0 = *s_ptr0;
    float4 st1 = *s_ptr1;

    // Accepted rows of the previous step
    if (p_tau > 0 && replay != nullptr) {
        const float* rbank = replay + static_cast<size_t>(rb) * replay_bank;
        for (int p = 0; p < p_tau; ++p) {
            const float* rec = rbank + (static_cast<size_t>(p) * static_cast<size_t>(n_layers) + a.layer) * replay_layer;
            float g_exp = rec[head];
            st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
            st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;
            #pragma unroll
            for (int r = 0; r < HS; ++r) {
                float4 kv = *reinterpret_cast<const float4*>(rec + g_pad + static_cast<size_t>(head * HS + r) * K_DIM + k_base);
                float2 dv = *reinterpret_cast<const float2*>(rec + dv_off + static_cast<size_t>(head * HS + r) * V_DIM + v0);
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

    for (int t0 = 0; t0 < T; t0 += CHUNK) {
        const int n = min(CHUNK, T - t0);
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            if (ch[p] < 0) continue;
            const __nv_bfloat16* in = a.qkvg + static_cast<int64_t>(row0 + t0) * a.stride + ch[p];
            #pragma unroll 1
            for (int i = 0; i < n; ++i) {
                float x = __bfloat162float(in[static_cast<int64_t>(i) * a.stride]);
                float y = fmaf(h[p][0], w[p][0], fmaf(h[p][1], w[p][1], fmaf(h[p][2], w[p][2], x * w[p][3])));
                s_c[i][p * 256 + tid] = raw(siluf_fast(y));
                h[p][0] = h[p][1];
                h[p][1] = h[p][2];
                h[p][2] = x;
            }
        }
        __syncthreads();

        for (int i = 0; i < n; ++i) {
            const int t = t0 + i, r_abs = row0 + t;
            const uint16_t* tok = s_c[i];
            const __nv_bfloat16* tok_db = a.beta + static_cast<int64_t>(r_abs) * (n_heads * (1 + HS));

            float decay_raw = __bfloat162float(tok_db[head]) + dt_b;
            float sp = (decay_raw <= 20.0f) ? log1pf(expf(decay_raw)) : decay_raw;
            float g_log = a_neg_exp * sp;
            if (d_lb > -1e8f) g_log = fmaxf(g_log, d_lb);
            float g_exp = expf(g_log);

            st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
            st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;

            float* wrec = (wbank != nullptr && t >= 1)
                ? (wbank + (static_cast<size_t>(t - 1) * static_cast<size_t>(n_layers) + a.layer) * replay_layer)
                : nullptr;
            if (wrec != nullptr && write_k_owner && lane == 0) wrec[head] = g_exp;

            #pragma unroll
            for (int r = 0; r < HS; ++r) {
                uint2 kv_raw = *reinterpret_cast<const uint2*>(tok + (1 + r) * K_DIM + k_base);
                float2 kf01 = lo2(kv_raw);
                float2 kf23 = hi2(kv_raw);
                float k0 = kf01.x, k1 = kf01.y, k2 = kf23.x, k3 = kf23.y;

                float k_ss = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
                float k_inv = rsqrtf(k_ss + L2_EPS);
                k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;

                float beta_r = sigmoidf_fast(__bfloat162float(tok_db[n_heads + head * HS + r]));
                const __nv_bfloat16* v_ptr = reinterpret_cast<const __nv_bfloat16*>(tok + QK + r * V_ROWS + warp * 2);
                float target_v0 = __bfloat162float(v_ptr[0]);
                float target_v1 = __bfloat162float(v_ptr[1]);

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
                        *reinterpret_cast<float4*>(wrec + g_pad + static_cast<size_t>(head * HS + r) * K_DIM + k_base) =
                            make_float4(k0, k1, k2, k3);
                    }
                    if (lane == 0) {
                        *reinterpret_cast<float2*>(wrec + dv_off + static_cast<size_t>(head * HS + r) * V_DIM + v0) =
                            make_float2(d0, d1);
                    }
                }
            }

            uint2 qv_raw = *reinterpret_cast<const uint2*>(tok + k_base);
            float2 qf01 = lo2(qv_raw);
            float2 qf23 = hi2(qv_raw);
            float q0 = qf01.x, q1 = qf01.y, q2 = qf23.x, q3 = qf23.y;

            float q_ss = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float q_inv = rsqrtf(q_ss + L2_EPS) * Q_SCALE;
            q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;

            float o0 = warp_reduce_sum(fmaf(st0.x, q0, fmaf(st0.y, q1, fmaf(st0.z, q2, st0.w * q3))));
            float o1 = warp_reduce_sum(fmaf(st1.x, q0, fmaf(st1.y, q1, fmaf(st1.z, q2, st1.w * q3))));

            if (lane == 0) {
                __nv_bfloat16* o_row = a.out + static_cast<int64_t>(r_abs) * (n_heads * V_DIM) + head * V_DIM;
                o_row[v0] = __float2bfloat16(o0);
                o_row[v1] = __float2bfloat16(o1);
            }

            // Row 0 is always accepted
            if (wr && t == 0) {
                *s_ptr0 = st0;
                *s_ptr1 = st1;
            }
        }
        if (t0 + CHUNK < T) __syncthreads();
    }
    if (!wr) {
        *s_ptr0 = st0;
        *s_ptr1 = st1;
    }

    // ---- the last block of the head pair: convolution history, then the int8 rows of its 128 columns ----
    const int pair = head >> 1;
    int32_t* counters = a.arrive + l * (pairs + 1);
    if (!last_block(counters + pair, 2 * TILES, s_last)) return;

    #pragma unroll 1
    for (int i = tid; i < 2 * HEAD_CH; i += 256) {
        const int second = i >= HEAD_CH ? 1 : 0;
        const int c = channel(i - second * HEAD_CH, 2 * pair + second, n_heads, 0, V_DIM);
        const __nv_bfloat16* in = a.qkvg + static_cast<int64_t>(row0) * a.stride + c;
        const size_t at = static_cast<size_t>(c) * 3;
        float s0 = __bfloat162float(hist[at]), s1 = __bfloat162float(hist[at + 1]), s2 = __bfloat162float(hist[at + 2]);
        #pragma unroll 1
        for (int t = wr ? 0 : max(0, T - 3); t < T; ++t) {   // in place only the last three inputs are left
            s0 = s1; s1 = s2; s2 = __bfloat162float(in[static_cast<int64_t>(t) * a.stride]);
            if (wr) {
                __nv_bfloat16* dst = ring_layer + static_cast<size_t>((cbuf + 1 + t) % SequenceState::GDP_RING_SLOTS) * slab + at;
                dst[0] = __float2bfloat16(s0);
                dst[1] = __float2bfloat16(s1);
                dst[2] = __float2bfloat16(s2);
            }
        }
        if (!wr) {
            __nv_bfloat16* dst = ring_layer + static_cast<size_t>(cbuf) * slab + at;
            dst[0] = __float2bfloat16(s0);
            dst[1] = __float2bfloat16(s1);
            dst[2] = __float2bfloat16(s2);
        }
    }

    const int K = n_heads * V_DIM, base = (pair << 7) + (lane << 2);
    #pragma unroll 1
    for (int t = warp; t < T; t += 8) {
        const int64_t m = row0 + t;
        const uint2 xr = ld_cg_u2(a.out + m * K + base);
        const uint2 gr = *reinterpret_cast<const uint2*>(a.qkvg + m * a.stride + conv_dim + base);
        const uint2 wv = *reinterpret_cast<const uint2*>(a.norm_w + base);
        const float2 x01 = lo2(xr), x23 = hi2(xr), g01 = lo2(gr), g23 = hi2(gr), w01 = lo2(wv), w23 = hi2(wv);

        float z0 = x01.x * siluf_fast(g01.x);
        float z1 = x01.y * siluf_fast(g01.y);
        float z2 = x23.x * siluf_fast(g23.x);
        float z3 = x23.y * siluf_fast(g23.y);

        float ss = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;    // half a warp is one head
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, off);
        }
        float inv_rms = rsqrtf(ss * (1.0f / 64.0f) + a.eps);

        float v0_ = __bfloat162float(__float2bfloat16(z0 * inv_rms * w01.x));
        float v1_ = __bfloat162float(__float2bfloat16(z1 * inv_rms * w01.y));
        float v2_ = __bfloat162float(__float2bfloat16(z2 * inv_rms * w23.x));
        float v3_ = __bfloat162float(__float2bfloat16(z3 * inv_rms * w23.y));
        if (a.sign_in != nullptr) apply_signs4(v0_, v1_, v2_, v3_, a.sign_in[(pair << 2) + (lane >> 3)], (lane & 7) << 2);
        wht128_warp(v0_, v1_, v2_, v3_);
        float sc = 0.0f;
        int32_t bsum = 0;
        a.aq[m * (K >> 2) + (pair << 5) + lane] = quant_block128_a8_warp(v0_, v1_, v2_, v3_, sc, bsum);
        if (lane == 0) {
            a.asc[m * pairs + pair] = sc;
            if (a.asum != nullptr) a.part[m * pairs + pair] = sc * static_cast<float>(bsum);
        }
    }
    if (a.asum == nullptr) return;

    // ---- the last head pair of the lane adds up the zero points, in the order of the columns ----
    if (!last_block(counters + pairs, pairs, s_last) || tid >= T) return;
    float tot = 0.0f;
    for (int p = 0; p < pairs; ++p) tot += ld_cg_f32(a.part + static_cast<int64_t>(row0 + tid) * pairs + p);
    a.asum[row0 + tid] = tot;
}

} // namespace

void af_gdp_fuse_launch(const AfGdpFuse& a, int lanes, cudaStream_t stream, bool early_wo) {
    const dim3 grid(a.heads, TILES, lanes);
    if (early_wo) af_gdp_decode_fuse_kernel<true><<<grid, 256, 0, stream>>>(a);
    else af_gdp_decode_fuse_kernel<false><<<grid, 256, 0, stream>>>(a);
}

} // namespace nc
