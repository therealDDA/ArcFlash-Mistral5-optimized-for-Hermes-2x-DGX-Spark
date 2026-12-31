// Modified for ArcFlash (2026), see NOTICE.
#include "nc_kernels.cuh"
#include "af_knobs.h"
#include "af_moe.cuh"
#include "af_moe_thin.h" // [AF:AF_MOE_THIN] [/AF]
#include "af_decode_dispatch.h" // [AF:DECODE_DISPATCH] [/AF]
#include "af_decode_split.h" // [AF:AF_FITQ_SK2] [/AF]
#include "af_gdp_fuse.cuh" // [AF:AF_GDP_DECODE_FUSE] [/AF]
#include "af_optc.cuh" // [AF:AF_OPTC_TILE] [/AF]
#include "af_shared16.cuh" // [AF:AF_SHARED16_COMBINE] [/AF]
#include "af_win3.cuh" // [AF:AF_FFN_PIPE] [/AF]
#include "af_strict_sums.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mutex>
#include <type_traits> // [AF:AF_MOE_W2_NOATOMIC] [/AF]
#include <stdexcept> // [AF] [/AF]

namespace nc {

namespace {

// FITQ 2.0 SWAR coarse constants (locked table)
__device__ __constant__ uint32_t c_fitq_k0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
__device__ __constant__ uint32_t c_fitq_k1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

constexpr float INV_SQRT_128 = 0.08838834764831844296f;

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint8_t ld_cs_u8(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ uint32_t ld_ca_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float4 ld_cg_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ float siluf_fitq(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void cp_async_cg_l2_256(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(saddr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ uint64_t make_l2_evict_first_policy() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
}

__device__ __forceinline__ void cp_async_cg_evict_first_256(void* smem_ptr, const void* gmem_ptr, uint64_t policy) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_ptr), "l"(policy) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(saddr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(saddr));
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ int32_t dp4a_s8_ones(uint32_t a_s8x4, int32_t acc) {
    int32_t out;
    asm("dp4a.s32.s32 %0, %1, 0x01010101, %2;" : "=r"(out) : "r"(a_s8x4), "r"(acc));
    return out;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// Exact Sylvester WHT-128 in-register across 1 warp (32 lanes x 4 floats = 128)
// ============================================================================
__device__ __forceinline__ void wht128_warp_unscaled(float& v0, float& v1, float& v2, float& v3) {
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
}

__device__ __forceinline__ void wht128_warp(float& v0, float& v1, float& v2, float& v3) {
    wht128_warp_unscaled(v0, v1, v2, v3);
    v0 *= INV_SQRT_128;
    v1 *= INV_SQRT_128;
    v2 *= INV_SQRT_128;
    v3 *= INV_SQRT_128;
}

__device__ __forceinline__ void apply_signs4(
    float& v0, float& v1, float& v2, float& v3,
    uint32_t sign_word, int bit0)
{
    uint32_t bits = (sign_word >> bit0) & 0xFu;
    if (bits & 1u) v0 = -v0;
    if (bits & 2u) v1 = -v1;
    if (bits & 4u) v2 = -v2;
    if (bits & 8u) v3 = -v3;
}

__device__ __forceinline__ float clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float t = clamp_scale * tanhf(x / clamp_scale);
    return t * t;
}

// Quantize 4 floats in a warp's 128-element block to dynamic INT8 (Normative FITQ 2.0 A8)
__device__ __forceinline__ uint32_t quant_block128_a8_warp(
    float v0, float v1, float v2, float v3,
    float& out_scale, int32_t& out_block_sum)
{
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
    int32_t s = dp4a_s8_ones(packed, 0);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    out_block_sum = s;
    return packed;
}

// Round 23 Bet 4 (Gate 0.1 verified: 0 diffs, 1.73x faster F2I pipe on sm_121a):
// Strictly inhibit --use_fast_math FFMA contraction via __fadd_rn(__fmul_rn(...))!
__device__ __forceinline__ uint32_t quant_block128_a8_warp_magic(
    float v0, float v1, float v2, float v3,
    float& out_scale, int32_t& out_block_sum)
{
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    amax = fmaxf(amax, 1e-8f);
    float inv = 127.0f / amax;
    out_scale = amax * (1.0f / 127.0f);

    uint32_t u0 = __float_as_uint(__fadd_rn(__fmul_rn(v0, inv), 12582912.0f)) & 0xFFu;
    uint32_t u1 = __float_as_uint(__fadd_rn(__fmul_rn(v1, inv), 12582912.0f)) & 0xFFu;
    uint32_t u2 = __float_as_uint(__fadd_rn(__fmul_rn(v2, inv), 12582912.0f)) & 0xFFu;
    uint32_t u3 = __float_as_uint(__fadd_rn(__fmul_rn(v3, inv), 12582912.0f)) & 0xFFu;
    uint32_t packed = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
    int32_t s = dp4a_s8_ones(packed, 0);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    out_block_sum = s;
    return packed;
}

// ============================================================================
// Option-C FITQ 2.0 Decoder (3-op _nib + zero-shuffle s8x4 for mma.m16n8k32!)
//   lane l: g = l >> 2 (0..7), c = l & 3 (0..3)
//   Decodes physical row 2*g (out0) and row 2*g+1 (out1), inputs 4*c .. 4*c+3.
// ============================================================================
template <int CODE> __device__ __forceinline__ constexpr int code_words();
template <> __device__ __forceinline__ constexpr int code_words<1>() { return 28; }
template <> __device__ __forceinline__ constexpr int code_words<2>() { return 40; }
template <> __device__ __forceinline__ constexpr int code_words<3>() { return 48; }

template <int CODE> __device__ __forceinline__ constexpr float code_centre();
template <> __device__ __forceinline__ constexpr float code_centre<1>() { return 21.0f; }
template <> __device__ __forceinline__ constexpr float code_centre<2>() { return 114.5f; }
template <> __device__ __forceinline__ constexpr float code_centre<3>() { return 120.0f; }

// 3-op nibble sum: (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F) == A - 15 * ((A >> 4) & 0x0F0F0F0F)
__device__ __forceinline__ uint32_t swar_nib_sum(uint32_t x, uint32_t k) {
    uint32_t A = x * k;
    uint32_t t = (A >> 4) & 0x0F0F0F0Fu;
    return A + t * 0xFFFFFFF1u;
}

template <int CODE>
__device__ __forceinline__ void fitq_decode_optc_raw(
    const uint32_t* __restrict__ s_tile, int g, int c,
    uint32_t& r0, uint32_t& r1);

template <>
__device__ __forceinline__ void fitq_decode_optc_raw<1>(
    const uint32_t* __restrict__ s_tile, int g, int c,
    uint32_t& r0, uint32_t& r1)
{
    // FQ3P5: L=24, kS_c=6, W_c=12, W_f=16, f_bits=2, Q2 coarse, r = c + 4*f
    const uint32_t k0 = c_fitq_k0[c];
    const int t0 = (g << 3) + c;
    const int t1 = t0 + 4;
    int s0 = (t0 + 1) * 6 - 24; if (s0 < 0) s0 += 384;
    int s1 = (t1 + 1) * 6 - 24; if (s1 < 0) s1 += 384;
    int j0 = s0 >> 5, o0 = s0 & 31, j0n = (j0 == 11) ? 0 : (j0 + 1);
    int j1 = s1 >> 5, o1 = s1 & 31, j1n = (j1 == 11) ? 0 : (j1 + 1);
    uint32_t x0 = __funnelshift_l(s_tile[j0n], s_tile[j0], o0) >> 8;
    uint32_t x1 = __funnelshift_l(s_tile[j1n], s_tile[j1], o1) >> 8;
    uint32_t q0 = swar_nib_sum(x0, k0);
    uint32_t q1 = swar_nib_sum(x1, k0);
    uint32_t f0 = (s_tile[12 + (g << 1)]     >> (c << 1)) & 0x03030303u;
    uint32_t f1 = (s_tile[12 + (g << 1) + 1] >> (c << 1)) & 0x03030303u;
    r0 = q0 + (f0 << 2);
    r1 = q1 + (f1 << 2);
}

template <>
__device__ __forceinline__ void fitq_decode_optc_raw<2>(
    const uint32_t* __restrict__ s_tile, int g, int c,
    uint32_t& r0, uint32_t& r1)
{
    // FQ5: L=32, kS_c=8, W_c=16, W_f=24, f_bits=3, Q3 coarse, r = 4*c + 7*f
    const uint32_t k0 = c_fitq_k0[c];
    const uint32_t k1 = c_fitq_k1[c];
    const int g2 = g << 1;
    uint32_t prev = s_tile[(g2 - 1) & 15];
    uint32_t c0   = s_tile[g2];
    uint32_t c1   = s_tile[g2 + 1];
    uint32_t x0   = (c == 3) ? c0 : __funnelshift_l(c0, prev, (c + 1) << 3);
    uint32_t x1   = (c == 3) ? c1 : __funnelshift_l(c1, c0,   (c + 1) << 3);
    uint32_t q0   = swar_nib_sum(x0, k0) + ((x0 * k1) & 0x0F0F0F0Fu);
    uint32_t q1   = swar_nib_sum(x1, k0) + ((x1 * k1) & 0x0F0F0F0Fu);

    const uint32_t* wf = s_tile + 16 + g * 3;
    uint32_t u0 = wf[0], u1 = wf[1], u2 = wf[2];
    uint32_t f0 = (((c < 2) ? u0 : u1) >> ((c & 1) * 3)) & 0x07070707u;
    uint32_t f1_lo = (u2 >> ((c & 1) * 3)) & 0x07070707u;
    uint32_t f1_2  = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
    uint32_t f1_3  = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
    uint32_t f1    = (c & 2) ? ((c & 1) ? f1_3 : f1_2) : f1_lo;
    r0 = (q0 << 2) + f0 * 7u;
    r1 = (q1 << 2) + f1 * 7u;
}

template <>
__device__ __forceinline__ void fitq_decode_optc_raw<3>(
    const uint32_t* __restrict__ s_tile, int g, int c,
    uint32_t& r0, uint32_t& r1)
{
    // FQ6: L=32, kS_c=8, W_c=16, W_f=32, f_bits=4, Q4 coarse, r = 3*c + 4*f
    const uint32_t k0 = c_fitq_k0[c];
    const uint32_t k1 = c_fitq_k1[c];
    const int g2 = g << 1;
    uint32_t prev = s_tile[(g2 - 1) & 15];
    uint32_t c0   = s_tile[g2];
    uint32_t c1   = s_tile[g2 + 1];
    uint32_t x0   = (c == 3) ? c0 : __funnelshift_l(c0, prev, (c + 1) << 3);
    uint32_t x1   = (c == 3) ? c1 : __funnelshift_l(c1, c0,   (c + 1) << 3);
    uint32_t q0   = swar_nib_sum(x0, k0) + swar_nib_sum(x0, k1);
    uint32_t q1   = swar_nib_sum(x1, k0) + swar_nib_sum(x1, k1);

    const int first = 16 + (g << 2) + (c >> 1);
    const int sh = (c & 1) << 2;
    uint32_t f0 = (s_tile[first]     >> sh) & 0x0F0F0F0Fu;
    uint32_t f1 = (s_tile[first + 2] >> sh) & 0x0F0F0F0Fu;
    r0 = q0 * 3u + (f0 << 2);
    r1 = q1 * 3u + (f1 << 2);
}

template <int CODE>
__device__ __forceinline__ void fitq_decode_optc_s8(
    const uint32_t* __restrict__ s_tile, int g, int c,
    uint32_t& s0, uint32_t& s1)
{
    uint32_t r0, r1;
    fitq_decode_optc_raw<CODE>(s_tile, g, c, r0, r1);
    if constexpr (CODE == 1) {
        // fq3p5: q - 21 in [-21, +21] (exact, zero centre residual!)
        s0 = (r0 + 0x6B6B6B6Bu) ^ 0x80808080u;
        s1 = (r1 + 0x6B6B6B6Bu) ^ 0x80808080u;
    } else if constexpr (CODE == 2) {
        // fq5: q - 128 in [-128, +101] (epilogue adds +13.5 * S[m])
        s0 = r0 ^ 0x80808080u;
        s1 = r1 ^ 0x80808080u;
    } else {
        // fq6: q - 120 in [-120, +120] (exact, zero centre residual!)
        s0 = (r0 + 0x08080808u) ^ 0x80808080u;
        s1 = (r1 + 0x08080808u) ^ 0x80808080u;
    }
}

// ============================================================================
// Per-Stream Pre-Allocated Workspaces (CUDA-graph safe & multi-stream safe!)
// ============================================================================
struct FitqChunkMeta {
    int32_t expert_id;
    int32_t start;
    int32_t count;
    int32_t pad;
};

struct FitqStreamWorkspace {
    cudaStream_t bound_stream = nullptr;
    bool in_use               = false;

    // A8 dynamic quantized activations (supports up to T=4096 x 1536 OR M=16 x 22528)
    uint32_t* a8_q            = nullptr; // packed int8x4 [max_elems / 4]
    float*    a8_scale        = nullptr; // [max_elems / 128]
    float*    a8_sum          = nullptr; // [4096] (for fq5 +13.5 * S[m] bias)

    // Decode FP32 rotation buffer (for PCA-256 fq6 shortlist rerank)
    float*    xrot_f32        = nullptr; // [16, 5632]
    float*    xsum_f32        = nullptr; // [16]

    // Prefill BF16 rotation buffers (M_CHUNK <= 512, max_dim <= 22528 -> 22 MiB each)
    __nv_bfloat16* xrot_bf16  = nullptr;
    __nv_bfloat16* ztmp_bf16  = nullptr;

    // MoE GPU-side deduplicated expert grouping + chunk metadata
    int32_t* d_exp_counts     = nullptr; // [512]
    int32_t* d_exp_offsets    = nullptr; // [513]
    int32_t* d_exp_cursor     = nullptr; // [512]
    int32_t* d_num_chunks     = nullptr; // [1]
    FitqChunkMeta* d_chunks   = nullptr; // [8192]
    int32_t* d_num_chunks128  = nullptr; // [1] (Hybrid prefill128 hot chunks: cnt in 65..128)
    FitqChunkMeta* d_chunks128= nullptr; // [8192]
    float*   d_inter_scale    = nullptr; // [4096 * 10 * 32] (for MoE W1 -> W2 A8 scales, ~5 MiB)

    // Self-resetting per-N128-block split-K arrival counters (zeroed once at init, CUDA-graph safe!)
    int32_t* d_sk_arrive      = nullptr; // [512]
};

constexpr int FITQ_MAX_STREAMS        = 4;
constexpr int FITQ_MAX_DIM            = 22528;
constexpr int FITQ_PREFILL_M_CHUNK    = 512;
constexpr int FITQ_PREFILL_XROT_ELEMS = FITQ_PREFILL_M_CHUNK * FITQ_MAX_DIM; // 11.53M BF16 (~22 MiB)
constexpr int FITQ_A8_MAX_ELEMS       = 4096 * 2048; // 8.38M int8 (~8 MiB) -> covers M=16x22528 & T=4096x1536!
constexpr int FITQ_MOE_MAX_CHUNKS     = 8192;
constexpr int FITQ_MOE_MAX_SLOTS      = 4096 * 10; // 40,960 slots

int  g_fitq_ws_max_rows      = 4096;  // Round 16: raised by set_fitq_ws_max_rows() before first use when MAX_BATCH > 4096
bool g_fitq_moe_inter_slim   = false; // [AF:AF_ARENA_QB_SLIM] cap d_inter_scale and wave W1->W2 at FITQ_MOE_MAX_SLOTS (40,960)
bool g_fitq_moe_wave_accum   = false; // [AF:AF_MOE_WAVE_ACCUM] accumulate W2 waves directly into FP32 out_accum_f32
bool g_fitq_moe_m64          = false; // Round 16: 64-row / two-CTA-per-SM MoE prefill kernels (TP=4)
int  g_fitq_moe_m64_l2_mode  = 0;     // Round 17: 0=always evict_first, 1=hybrid(W1 last / W2 multi), 2=both last, 3=both multi
bool g_fitq_moe_og10         = false; // Round 24 Bet 3: planar pre-WHT 10-bit o_grouped (1984 B/slot @ L=1536)
int  g_fitq_optc_256x128_ovr = -1;    // Round 18: -1=auto/env, 0=force 128x128, 1=force 256x128
int  g_fitq_optc_256x128_tail_ovr = -1; // Round 25 Bet 3: -1=auto/env, 0=legacy, 1=width_m=5 + dead-mp skip
int  g_fitq_moe_m64_w1_ldsm_ovr = -1;   // Round 26 Bet 1: -1=auto/env, 0=legacy M64, 1=1x8 3-stage LDSM
int  g_fitq_moe_m64_w2_ldsm_ovr = -1;   // Round 26 Bet 1: -1=auto/env, 0=legacy M64, 1=1x8 3-stage LDSM

static inline int fitq_decode_max_m() {
    static const int v = []() {
        const char* e = std::getenv("NC_FITQ2_DECODE_M32");
        return (e && std::atoi(e) == 0) ? 16 : 32;
    }();
    return v;
}

std::mutex g_fitq_ws_mu;
FitqStreamWorkspace g_fitq_ws[FITQ_MAX_STREAMS];
bool g_fitq_ws_ready = false;

void ensure_fitq_workspaces_locked() {
    if (g_fitq_ws_ready) return;
    bool initialized = false; // [AF:AF_FITQ_INIT_SYNC] [/AF]
    const size_t row_scale = static_cast<size_t>((std::max(4096, g_fitq_ws_max_rows) + 4095) / 4096);
    const bool af_lazy = af(AF_FITQ_WS_LAZY) != 0; // [AF:AF_FITQ_WS_LAZY] only sets that a stream is bound to [/AF]
    for (int i = 0; i < FITQ_MAX_STREAMS; ++i) {
        auto& w = g_fitq_ws[i];
        if (af_lazy && (!w.in_use || w.d_sk_arrive != nullptr)) continue; // [AF:AF_FITQ_WS_LAZY] [/AF]
        NC_CUDA_CHECK(cudaMalloc(&w.a8_q,          row_scale * (FITQ_A8_MAX_ELEMS / 4) * sizeof(uint32_t)));
        NC_CUDA_CHECK(cudaMalloc(&w.a8_scale,      row_scale * (FITQ_A8_MAX_ELEMS / 128) * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&w.a8_sum,        row_scale * 4096 * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&w.xrot_f32,      16ULL * 5632 * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&w.xsum_f32,      16ULL * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&w.xrot_bf16,     static_cast<size_t>(FITQ_PREFILL_XROT_ELEMS) * sizeof(__nv_bfloat16)));
        NC_CUDA_CHECK(cudaMalloc(&w.ztmp_bf16,     static_cast<size_t>(FITQ_PREFILL_XROT_ELEMS) * sizeof(__nv_bfloat16)));
        NC_CUDA_CHECK(cudaMalloc(&w.d_exp_counts,  512 * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&w.d_exp_offsets, 513 * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&w.d_exp_cursor,  512 * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&w.d_num_chunks,  sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&w.d_chunks,      FITQ_MOE_MAX_CHUNKS * sizeof(FitqChunkMeta)));
        NC_CUDA_CHECK(cudaMalloc(&w.d_num_chunks128, sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&w.d_chunks128,   FITQ_MOE_MAX_CHUNKS * sizeof(FitqChunkMeta)));
        const size_t inter_scale = g_fitq_moe_inter_slim ? 1ULL : row_scale;
        NC_CUDA_CHECK(cudaMalloc(&w.d_inter_scale, inter_scale * static_cast<size_t>(FITQ_MOE_MAX_SLOTS) * 32 * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&w.d_sk_arrive,   512 * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMemset(w.d_sk_arrive, 0, 512 * sizeof(int32_t)));
        initialized = true; // [AF:AF_FITQ_INIT_SYNC] [/AF]
    }
    // [AF:AF_FITQ_INIT_SYNC] The first split-K atomic can run on a
    // nonblocking stream. Publish all new counters before releasing the
    // workspace lock. Reusing a bound set, including capture, never waits.
    if (initialized && af(AF_FITQ_INIT_SYNC)) NC_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    // [/AF]
    g_fitq_ws_ready = !af_lazy; // [AF:AF_FITQ_WS_LAZY] true upstream [/AF]
}

FitqStreamWorkspace& get_fitq_ws(cudaStream_t stream) {
    std::lock_guard<std::mutex> lk(g_fitq_ws_mu);
    ensure_fitq_workspaces_locked();
    for (int i = 0; i < FITQ_MAX_STREAMS; ++i) {
        if (g_fitq_ws[i].in_use && g_fitq_ws[i].bound_stream == stream) return g_fitq_ws[i];
    }
    for (int i = 0; i < FITQ_MAX_STREAMS; ++i) {
        if (!g_fitq_ws[i].in_use) {
            g_fitq_ws[i].in_use = true;
            g_fitq_ws[i].bound_stream = stream;
            // [AF:AF_FITQ_WS_LAZY] the engine binds its streams at startup, so this allocates only for a stream it does not know
            if (!g_fitq_ws_ready) {
                ensure_fitq_workspaces_locked();
                std::printf("[fitq2] Workspace set %d allocated for a stream (%d rows).\n", i, g_fitq_ws_max_rows);
            }
            // [/AF]
            return g_fitq_ws[i];
        }
    }
    // [AF:AF_FITQ_WS_LAZY] upstream shares set 0 with the stream that owns it, which corrupts both
    if (!g_fitq_ws_ready) throw std::runtime_error("[fitq2] more streams than FITQ2 workspaces");
    // [/AF]
    return g_fitq_ws[0];
}

// ============================================================================
// 1. Input Rotation + Block-128 Dynamic INT8 Quantization (Normative FITQ 2.0 A8)
// ============================================================================

// Low-batch (M <= 16) and Prefill row quantizer: 1 CTA of 16 warps (512 thr) per token m -> zero atomics!
__global__ void fitq_rot_quant_a8_decode_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ sign_in,
    uint32_t* __restrict__ A_q,       // [M, K/4] packed int8x4
    float* __restrict__ A_scale,      // [M, K/128]
    float* __restrict__ A_sum,        // [M] (sum_kb scale[m,kb] * sum_a[m,kb])
    int K,
    float* __restrict__ zero_sum_out = nullptr)
{
    const int m = blockIdx.x;
    const int warp_id = threadIdx.x >> 5; // 0..15
    const int lane = threadIdx.x & 31;
    const int n_blks = K >> 7;
    const __nv_bfloat16* xm = X + static_cast<int64_t>(m) * K;
    uint32_t* qm = A_q + static_cast<int64_t>(m) * (K >> 2);
    float* scm = A_scale + static_cast<int64_t>(m) * n_blks;

    float w_sum = 0.0f;
    for (int blk = warp_id; blk < n_blks; blk += 16) {
        const int base = (blk << 7) + (lane << 2);
        uint2 raw = *reinterpret_cast<const uint2*>(xm + base);
        float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
        if (sign_in != nullptr) {
            uint32_t sw = sign_in[(blk << 2) + (lane >> 3)];
            apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
        }
        wht128_warp(v0, v1, v2, v3);
        float sc = 0.0f;
        int32_t bsum = 0;
        uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
        qm[(blk << 5) + lane] = packed;
        if (lane == 0) {
            scm[blk] = sc;
            w_sum = fmaf(sc, static_cast<float>(bsum), w_sum);
        }
    }
    __shared__ float s_wsum[16];
    if (lane == 0) s_wsum[warp_id] = w_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        if (A_sum != nullptr) {
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) tot += s_wsum[i];
            A_sum[m] = tot;
        }
        if (zero_sum_out != nullptr) zero_sum_out[m] = 0.0f;
    }
}

// Round 14 Bet 2: Fused Wide-Residual Write + Read1 RMSNorm -> FITQ2 A8 (sign_in + WHT-128 + INT8 quant)!
// Eliminates writing [T, D] BF16 normed_ffn + rereading it in fitq_rot_quant_a8_decode_kernel across all
// 36 shared_expert + 4 dense_ffn prefill layers (~3.69 GB DRAM traffic + 40 launches saved per 4K chunk!).
// Preserves the exact unfused BF16 rounding point before WHT-128 + dynamic INT8 quantization.
template <bool WRITE_STREAMS = true>
__global__ void fitq_wide_write_read_rmsnorm_a8_kernel(
    __nv_bfloat16* __restrict__ wide_streams,       // [M, num_streams, D]
    const __nv_bfloat16* __restrict__ update,       // [M, D]
    const __nv_bfloat16* __restrict__ write_logit,  // [num_streams]
    const __nv_bfloat16* __restrict__ retention_logit, // [num_streams]
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,  // [num_streams]
    const __nv_bfloat16* __restrict__ norm1_weight, // [D]
    const uint32_t* __restrict__ sign_in,           // [D/32]
    uint32_t* __restrict__ A_q,                     // [M, D/4]
    float* __restrict__ A_scale,                    // [M, D/128]
    float* __restrict__ A_sum,                      // [M] (nullable)
    float* __restrict__ zero_sum_out,               // [M] (nullable)
    int D, int num_streams, float eps)
{
    const int m       = blockIdx.x;
    const int warp_id = threadIdx.x >> 5; // 0..15
    const int lane    = threadIdx.x & 31;
    const int n_blks  = D >> 7;

    __shared__ float s_write[4];
    __shared__ float s_ret[4];
    __shared__ float s_r1[4];
    __shared__ float s_red[16];
    __shared__ __nv_bfloat16 s_mix[6144]; // 12 KiB (covers D <= 6144, 0 spills!)

    if (threadIdx.x < num_streams) {
        int s = threadIdx.x;
        float wl = __bfloat162float(write_logit[s]);
        float rl = __bfloat162float(retention_logit[s]);
        float r1 = __bfloat162float(read1_logit[s]);
        s_write[s] = (1.0f / (1.0f + expf(-wl))) * 2.0f;
        s_ret[s]   = 1.0f - max_forget * (1.0f / (1.0f + expf(rl)));
        s_r1[s]    = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-r1))));
    }
    __syncthreads();

    __nv_bfloat16* row_streams = wide_streams + static_cast<int64_t>(m) * num_streams * D;
    const __nv_bfloat16* row_upd = update + static_cast<int64_t>(m) * D;

    float ss = 0.0f;
    for (int blk = warp_id; blk < n_blks; blk += 16) {
        const int base = (blk << 7) + (lane << 2);
        uint2 u_raw = *reinterpret_cast<const uint2*>(row_upd + base);
        float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_raw.x));
        float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_raw.y));

        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                uint2* sp = reinterpret_cast<uint2*>(row_streams + static_cast<int64_t>(s) * D + base);
                uint2 sr = *sp;
                float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.x));
                float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.y));
                float ws = s_write[s], rt = s_ret[s], r1 = s_r1[s];

                __nv_bfloat162 b01 = __floats2bfloat162_rn(
                    fmaf(u01.x, ws, x01.x * rt),
                    fmaf(u01.y, ws, x01.y * rt));
                __nv_bfloat162 b23 = __floats2bfloat162_rn(
                    fmaf(u23.x, ws, x23.x * rt),
                    fmaf(u23.y, ws, x23.y * rt));
                if constexpr (WRITE_STREAMS) {
                    uint2 st_u;
                    st_u.x = *reinterpret_cast<const uint32_t*>(&b01);
                    st_u.y = *reinterpret_cast<const uint32_t*>(&b23);
                    *sp = st_u;
                }

                float2 xf01 = __bfloat1622float2(b01);
                float2 xf23 = __bfloat1622float2(b23);
                m0 = fmaf(r1, xf01.x, m0);
                m1 = fmaf(r1, xf01.y, m1);
                m2 = fmaf(r1, xf23.x, m2);
                m3 = fmaf(r1, xf23.y, m3);
            }
        }
        __nv_bfloat162 mb01 = __floats2bfloat162_rn(m0, m1);
        __nv_bfloat162 mb23 = __floats2bfloat162_rn(m2, m3);
        uint2 mix_u;
        mix_u.x = *reinterpret_cast<const uint32_t*>(&mb01);
        mix_u.y = *reinterpret_cast<const uint32_t*>(&mb23);
        *reinterpret_cast<uint2*>(s_mix + base) = mix_u;

        float2 mf01 = __bfloat1622float2(mb01);
        float2 mf23 = __bfloat1622float2(mb23);
        ss += mf01.x * mf01.x + mf01.y * mf01.y + mf23.x * mf23.x + mf23.y * mf23.y;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) s_red[warp_id] = ss;
    __syncthreads();
    float tot_ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) tot_ss += s_red[i];
    float inv_rms = rsqrtf(tot_ss / static_cast<float>(D) + eps);
    __syncthreads();

    uint32_t* qm = A_q + static_cast<int64_t>(m) * (D >> 2);
    float* scm   = A_scale + static_cast<int64_t>(m) * n_blks;
    float w_sum  = 0.0f;
    for (int blk = warp_id; blk < n_blks; blk += 16) {
        const int base = (blk << 7) + (lane << 2);
        uint2 mr = *reinterpret_cast<const uint2*>(s_mix + base);
        uint2 wr = *reinterpret_cast<const uint2*>(norm1_weight + base);
        float2 mf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mr.x));
        float2 mf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mr.y));
        float2 wf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
        float2 wf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));

        // Preserve exact unfused BF16 rounding point before sign_in + WHT-128 + dynamic INT8 quant!
        float v0 = __bfloat162float(__float2bfloat16(mf01.x * inv_rms * wf01.x));
        float v1 = __bfloat162float(__float2bfloat16(mf01.y * inv_rms * wf01.y));
        float v2 = __bfloat162float(__float2bfloat16(mf23.x * inv_rms * wf23.x));
        float v3 = __bfloat162float(__float2bfloat16(mf23.y * inv_rms * wf23.y));

        if (sign_in != nullptr) {
            uint32_t sw = sign_in[(blk << 2) + (lane >> 3)];
            apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
        }
        wht128_warp(v0, v1, v2, v3);
        float sc = 0.0f;
        int32_t bsum = 0;
        uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
        qm[(blk << 5) + lane] = packed;
        if (lane == 0) {
            scm[blk] = sc;
            w_sum = fmaf(sc, static_cast<float>(bsum), w_sum);
        }
    }
    if (lane == 0) s_red[warp_id] = w_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        if (A_sum != nullptr) {
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) tot += s_red[i];
            A_sum[m] = tot;
        }
        if (zero_sum_out != nullptr) zero_sum_out[m] = 0.0f;
    }
}

// Round 31 Bet 2a + 2b: Fused Wide-Residual (optional lazy u1 + u2 + extra_u2) + Dual RMSNorm ->
// optional BF16 out1 (for L2-hot small aux BF16 GEMM) + FITQ2 A8 (sign_in + WHT-128 + INT8) + optional BF16 out2!
template <bool HAS_U1, bool HAS_EXTRA, bool DO_READ1, bool DO_READ2>
__global__ void fitq_wide_write_dual_read_rmsnorm_a8_kernel(
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ u1,
    const __nv_bfloat16* __restrict__ w1_logit,
    const __nv_bfloat16* __restrict__ ret1_logit,
    const __nv_bfloat16* __restrict__ u2,
    const __nv_bfloat16* __restrict__ extra_u2,
    const __nv_bfloat16* __restrict__ w2_logit,
    const __nv_bfloat16* __restrict__ ret2_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    const uint32_t* __restrict__ sign_in,
    uint32_t* __restrict__ A_q,
    float* __restrict__ A_scale,
    float* __restrict__ A_sum,
    __nv_bfloat16* __restrict__ out1_bf16,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_normed,
    int D, int num_streams, float eps)
{
    const int m       = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_blks  = D >> 7;

    __shared__ float s_w1[4], s_ret1[4], s_w2[4], s_ret2[4], s_r1[4], s_r2[4];
    __shared__ float s_red[16];
    __shared__ __nv_bfloat16 s_mix1[DO_READ1 ? 6144 : 1];
    __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? 6144 : 1];

    if (threadIdx.x < num_streams) {
        int s = threadIdx.x;
        if constexpr (HAS_U1) {
            float wl = __bfloat162float(w1_logit[s]);
            float rl = __bfloat162float(ret1_logit[s]);
            s_w1[s]   = (1.0f / (1.0f + expf(-wl))) * 2.0f;
            s_ret1[s] = 1.0f - max_forget * (1.0f / (1.0f + expf(rl)));
        }
        {
            float wl = __bfloat162float(w2_logit[s]);
            float rl = __bfloat162float(ret2_logit[s]);
            s_w2[s]   = (1.0f / (1.0f + expf(-wl))) * 2.0f;
            s_ret2[s] = 1.0f - max_forget * (1.0f / (1.0f + expf(rl)));
        }
        if constexpr (DO_READ1) {
            float r1 = __bfloat162float(read1_logit[s]);
            s_r1[s] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-r1))));
        }
        if constexpr (DO_READ2) {
            float r2 = __bfloat162float(read2_logit[s]);
            s_r2[s] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-r2))));
        }
    }
    __syncthreads();

    __nv_bfloat16* row_streams = wide_streams + static_cast<int64_t>(m) * num_streams * D;
    const __nv_bfloat16* row_u1  = HAS_U1    ? (u1       + static_cast<int64_t>(m) * D) : nullptr;
    const __nv_bfloat16* row_u2  = u2 + static_cast<int64_t>(m) * D;
    const __nv_bfloat16* row_ext = HAS_EXTRA ? (extra_u2 + static_cast<int64_t>(m) * D) : nullptr;

    float ss1 = 0.0f, ss2 = 0.0f;
    for (int blk = warp_id; blk < n_blks; blk += 16) {
        const int base = (blk << 7) + (lane << 2);
        float2 u101, u123;
        if constexpr (HAS_U1) {
            uint2 r1 = *reinterpret_cast<const uint2*>(row_u1 + base);
            u101 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.x));
            u123 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.y));
        }
        uint2 r2 = *reinterpret_cast<const uint2*>(row_u2 + base);
        float2 u201 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2.x));
        float2 u223 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2.y));
        if constexpr (HAS_EXTRA) {
            uint2 re = *reinterpret_cast<const uint2*>(row_ext + base);
            float2 e01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&re.x));
            float2 e23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&re.y));
            u201.x += e01.x; u201.y += e01.y; u223.x += e23.x; u223.y += e23.y;
        }

        float m10 = 0.0f, m11 = 0.0f, m12 = 0.0f, m13 = 0.0f;
        float m20 = 0.0f, m21 = 0.0f, m22 = 0.0f, m23 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                uint2* sp = reinterpret_cast<uint2*>(row_streams + static_cast<int64_t>(s) * D + base);
                uint2 sr = *sp;
                float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.x));
                float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.y));
                __nv_bfloat162 b01, b23;
                if constexpr (HAS_U1) {
                    float ws1 = s_w1[s], rt1 = s_ret1[s];
                    b01 = __floats2bfloat162_rn(fmaf(u101.x, ws1, x01.x * rt1), fmaf(u101.y, ws1, x01.y * rt1));
                    b23 = __floats2bfloat162_rn(fmaf(u123.x, ws1, x23.x * rt1), fmaf(u123.y, ws1, x23.y * rt1));
                    x01 = __bfloat1622float2(b01);
                    x23 = __bfloat1622float2(b23);
                }
                float ws2 = s_w2[s], rt2 = s_ret2[s];
                b01 = __floats2bfloat162_rn(fmaf(u201.x, ws2, x01.x * rt2), fmaf(u201.y, ws2, x01.y * rt2));
                b23 = __floats2bfloat162_rn(fmaf(u223.x, ws2, x23.x * rt2), fmaf(u223.y, ws2, x23.y * rt2));
                uint2 st_u;
                st_u.x = *reinterpret_cast<const uint32_t*>(&b01);
                st_u.y = *reinterpret_cast<const uint32_t*>(&b23);
                *sp = st_u;

                if constexpr (DO_READ1 || DO_READ2) {
                    float2 xf01 = __bfloat1622float2(b01);
                    float2 xf23 = __bfloat1622float2(b23);
                    if constexpr (DO_READ1) {
                        float r1 = s_r1[s];
                        m10 = fmaf(r1, xf01.x, m10); m11 = fmaf(r1, xf01.y, m11);
                        m12 = fmaf(r1, xf23.x, m12); m13 = fmaf(r1, xf23.y, m13);
                    }
                    if constexpr (DO_READ2) {
                        float r2 = s_r2[s];
                        m20 = fmaf(r2, xf01.x, m20); m21 = fmaf(r2, xf01.y, m21);
                        m22 = fmaf(r2, xf23.x, m22); m23 = fmaf(r2, xf23.y, m23);
                    }
                }
            }
        }
        if constexpr (DO_READ1) {
            __nv_bfloat162 mb01 = __floats2bfloat162_rn(m10, m11);
            __nv_bfloat162 mb23 = __floats2bfloat162_rn(m12, m13);
            uint2 mu; mu.x = *reinterpret_cast<const uint32_t*>(&mb01); mu.y = *reinterpret_cast<const uint32_t*>(&mb23);
            *reinterpret_cast<uint2*>(s_mix1 + base) = mu;
            float2 mf01 = __bfloat1622float2(mb01), mf23 = __bfloat1622float2(mb23);
            ss1 += mf01.x * mf01.x + mf01.y * mf01.y + mf23.x * mf23.x + mf23.y * mf23.y;
        }
        if constexpr (DO_READ2) {
            __nv_bfloat162 mb01 = __floats2bfloat162_rn(m20, m21);
            __nv_bfloat162 mb23 = __floats2bfloat162_rn(m22, m23);
            uint2 mu; mu.x = *reinterpret_cast<const uint32_t*>(&mb01); mu.y = *reinterpret_cast<const uint32_t*>(&mb23);
            *reinterpret_cast<uint2*>(s_mix2 + base) = mu;
            float2 mf01 = __bfloat1622float2(mb01), mf23 = __bfloat1622float2(mb23);
            ss2 += mf01.x * mf01.x + mf01.y * mf01.y + mf23.x * mf23.x + mf23.y * mf23.y;
        }
    }

    if constexpr (!DO_READ1 && !DO_READ2) return;

    float inv_rms1 = 0.0f, inv_rms2 = 0.0f;
    if constexpr (DO_READ1) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss1 += __shfl_xor_sync(0xffffffffu, ss1, off);
        if (lane == 0) s_red[warp_id] = ss1;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_red[i];
        inv_rms1 = rsqrtf(tot / static_cast<float>(D) + eps);
        __syncthreads();
    }
    if constexpr (DO_READ2) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, off);
        if (lane == 0) s_red[warp_id] = ss2;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_red[i];
        inv_rms2 = rsqrtf(tot / static_cast<float>(D) + eps);
        __syncthreads();
    }

    uint32_t* qm = DO_READ1 ? (A_q + static_cast<int64_t>(m) * (D >> 2)) : nullptr;
    float* scm   = DO_READ1 ? (A_scale + static_cast<int64_t>(m) * n_blks) : nullptr;
    __nv_bfloat16* ob1_row = (DO_READ1 && out1_bf16 != nullptr) ? (out1_bf16 + static_cast<int64_t>(m) * D) : nullptr;
    __nv_bfloat16* ob2_row = DO_READ2 ? (out2_normed + static_cast<int64_t>(m) * D) : nullptr;
    float w_sum = 0.0f;
    for (int blk = warp_id; blk < n_blks; blk += 16) {
        const int base = (blk << 7) + (lane << 2);
        if constexpr (DO_READ1) {
            uint2 mr = *reinterpret_cast<const uint2*>(s_mix1 + base);
            uint2 wr = *reinterpret_cast<const uint2*>(norm1_weight + base);
            float2 mf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mr.x));
            float2 mf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mr.y));
            float2 wf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
            float2 wf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));

            __nv_bfloat162 nb01 = __floats2bfloat162_rn(mf01.x * inv_rms1 * wf01.x, mf01.y * inv_rms1 * wf01.y);
            __nv_bfloat162 nb23 = __floats2bfloat162_rn(mf23.x * inv_rms1 * wf23.x, mf23.y * inv_rms1 * wf23.y);
            if (ob1_row != nullptr) {
                uint2 ou; ou.x = *reinterpret_cast<const uint32_t*>(&nb01); ou.y = *reinterpret_cast<const uint32_t*>(&nb23);
                *reinterpret_cast<uint2*>(ob1_row + base) = ou;
            }
            float2 nf01 = __bfloat1622float2(nb01);
            float2 nf23 = __bfloat1622float2(nb23);
            float v0 = nf01.x, v1 = nf01.y, v2 = nf23.x, v3 = nf23.y;
            if (sign_in != nullptr) {
                uint32_t sw = sign_in[(blk << 2) + (lane >> 3)];
                apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
            }
            wht128_warp(v0, v1, v2, v3);
            float sc = 0.0f;
            int32_t bsum = 0;
            uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
            qm[(blk << 5) + lane] = packed;
            if (lane == 0) {
                scm[blk] = sc;
                w_sum = fmaf(sc, static_cast<float>(bsum), w_sum);
            }
        }
        if constexpr (DO_READ2) {
            uint2 mr = *reinterpret_cast<const uint2*>(s_mix2 + base);
            uint2 wr = *reinterpret_cast<const uint2*>(norm2_weight + base);
            float2 mf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mr.x));
            float2 mf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mr.y));
            float2 wf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
            float2 wf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
            __nv_bfloat162 nb01 = __floats2bfloat162_rn(mf01.x * inv_rms2 * wf01.x, mf01.y * inv_rms2 * wf01.y);
            __nv_bfloat162 nb23 = __floats2bfloat162_rn(mf23.x * inv_rms2 * wf23.x, mf23.y * inv_rms2 * wf23.y);
            uint2 ou; ou.x = *reinterpret_cast<const uint32_t*>(&nb01); ou.y = *reinterpret_cast<const uint32_t*>(&nb23);
            *reinterpret_cast<uint2*>(ob2_row + base) = ou;
        }
    }
    if constexpr (DO_READ1) {
        if (A_sum != nullptr) {
            if (lane == 0) s_red[warp_id] = w_sum;
            __syncthreads();
            if (threadIdx.x == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) tot += s_red[i];
                A_sum[m] = tot;
            }
        }
    }
}

// Fused GDP Gated-RMSNorm (head_dim=64) -> sign_in -> WHT-128 -> dynamic INT8 A8!
// 1 warp = 128 elements = 2 consecutive GDP heads (half-warp RMSNorm per head, full-warp WHT-128)!
// Works for BOTH decode (M<=16) and prefill (M>16), eliminating gdp_norm_out BF16 global roundtrip!
__global__ void fitq_gdp_gated_rmsnorm_a8_kernel(
    const __nv_bfloat16* __restrict__ X,         // [M, K] (K = n_heads * 64)
    const __nv_bfloat16* __restrict__ gate,      // [M, gate_stride]
    int gate_stride,
    const __nv_bfloat16* __restrict__ norm_w,    // [K]
    const uint32_t* __restrict__ sign_in,        // [K/32]
    uint32_t* __restrict__ A_q,                  // [M, K/4]
    float* __restrict__ A_scale,                 // [M, K/128]
    float* __restrict__ A_sum,                   // [M]
    int K, float eps)
{
    const int m = blockIdx.x;
    const int warp_id = threadIdx.x >> 5; // 0..15
    const int lane = threadIdx.x & 31;
    const int n_blks = K >> 7;
    const __nv_bfloat16* xm = X + static_cast<int64_t>(m) * K;
    const __nv_bfloat16* gm = gate + static_cast<int64_t>(m) * gate_stride;
    uint32_t* qm = A_q + static_cast<int64_t>(m) * (K >> 2);
    float* scm = A_scale + static_cast<int64_t>(m) * n_blks;

    float w_sum = 0.0f;
    for (int blk = warp_id; blk < n_blks; blk += 16) {
        const int base = (blk << 7) + (lane << 2);
        uint2 xr = *reinterpret_cast<const uint2*>(xm + base);
        uint2 gr = *reinterpret_cast<const uint2*>(gm + base);
        uint2 wr = *reinterpret_cast<const uint2*>(norm_w + base);
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
        float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.x));
        float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.y));
        float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
        float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));

        float z0 = x01.x * siluf_fitq(g01.x);
        float z1 = x01.y * siluf_fitq(g01.y);
        float z2 = x23.x * siluf_fitq(g23.x);
        float z3 = x23.y * siluf_fitq(g23.y);

        // Half-warp (16 lanes x 4 elems = 64 = head_dim) independent sum-of-squares!
        float ss = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, off);
        }
        float inv_rms = rsqrtf(ss * (1.0f / 64.0f) + eps);

        // Match BF16-rounded gdp_gated_rmsnorm output exactly before WHT-128!
        float v0 = __bfloat162float(__float2bfloat16(z0 * inv_rms * w01.x));
        float v1 = __bfloat162float(__float2bfloat16(z1 * inv_rms * w01.y));
        float v2 = __bfloat162float(__float2bfloat16(z2 * inv_rms * w23.x));
        float v3 = __bfloat162float(__float2bfloat16(z3 * inv_rms * w23.y));

        if (sign_in != nullptr) {
            uint32_t sw = sign_in[(blk << 2) + (lane >> 3)];
            apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
        }
        wht128_warp(v0, v1, v2, v3);
        float sc = 0.0f;
        int32_t bsum = 0;
        uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
        qm[(blk << 5) + lane] = packed;
        if (lane == 0) {
            scm[blk] = sc;
            w_sum = fmaf(sc, static_cast<float>(bsum), w_sum);
        }
    }
    __shared__ float s_wsum[16];
    if (lane == 0) s_wsum[warp_id] = w_sum;
    __syncthreads();
    if (threadIdx.x == 0 && A_sum != nullptr) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_wsum[i];
        A_sum[m] = tot;
    }
}

// Fused RMSNorm -> sign_in -> WHT-128 -> dynamic INT8 A8!
// Single-read register path when K <= 2048 (e.g. routed_norm K=1536 = 12 warps -> 1 pass, zero SMEM x!).
__global__ void fitq_rmsnorm_a8_kernel(
    const __nv_bfloat16* __restrict__ X,         // [M, K]
    const __nv_bfloat16* __restrict__ norm_w,    // [K]
    const uint32_t* __restrict__ sign_in,        // [K/32]
    uint32_t* __restrict__ A_q,                  // [M, K/4]
    float* __restrict__ A_scale,                 // [M, K/128]
    float* __restrict__ A_sum,                   // [M]
    int K, float eps)
{
    const int m = blockIdx.x;
    const int warp_id = threadIdx.x >> 5; // 0..15
    const int lane = threadIdx.x & 31;
    const int n_blks = K >> 7;
    const __nv_bfloat16* xm = X + static_cast<int64_t>(m) * K;
    uint32_t* qm = A_q + static_cast<int64_t>(m) * (K >> 2);
    float* scm = A_scale + static_cast<int64_t>(m) * n_blks;

    __shared__ float s_red[16];

    if (n_blks <= 16) {
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        float ss = 0.0f;
        if (warp_id < n_blks) {
            const int base = (warp_id << 7) + (lane << 2);
            uint2 xr = *reinterpret_cast<const uint2*>(xm + base);
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
            x0 = f01.x; x1 = f01.y; x2 = f23.x; x3 = f23.y;
            ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) s_red[warp_id] = ss;
        __syncthreads();
        float tot_ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot_ss += s_red[i];
        float inv_rms = rsqrtf(tot_ss / static_cast<float>(K) + eps);
        __syncthreads();

        float w_sum = 0.0f;
        if (warp_id < n_blks) {
            const int blk = warp_id;
            const int base = (blk << 7) + (lane << 2);
            uint2 wr = *reinterpret_cast<const uint2*>(norm_w + base);
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
            float v0 = __bfloat162float(__float2bfloat16(x0 * inv_rms * w01.x));
            float v1 = __bfloat162float(__float2bfloat16(x1 * inv_rms * w01.y));
            float v2 = __bfloat162float(__float2bfloat16(x2 * inv_rms * w23.x));
            float v3 = __bfloat162float(__float2bfloat16(x3 * inv_rms * w23.y));
            if (sign_in != nullptr) {
                uint32_t sw = sign_in[(blk << 2) + (lane >> 3)];
                apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
            }
            wht128_warp(v0, v1, v2, v3);
            float sc = 0.0f;
            int32_t bsum = 0;
            uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
            qm[(blk << 5) + lane] = packed;
            if (lane == 0) {
                scm[blk] = sc;
                w_sum = sc * static_cast<float>(bsum);
            }
        }
        if (lane == 0) s_red[warp_id] = w_sum;
        __syncthreads();
        if (threadIdx.x == 0 && A_sum != nullptr) {
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) tot += s_red[i];
            A_sum[m] = tot;
        }
        return;
    }

    float ss = 0.0f;
    for (int blk = warp_id; blk < n_blks; blk += 16) {
        const int base = (blk << 7) + (lane << 2);
        uint2 xr = *reinterpret_cast<const uint2*>(xm + base);
        float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
        float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
        ss += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) s_red[warp_id] = ss;
    __syncthreads();
    float tot_ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) tot_ss += s_red[i];
    float inv_rms = rsqrtf(tot_ss / static_cast<float>(K) + eps);
    __syncthreads();

    float w_sum = 0.0f;
    for (int blk = warp_id; blk < n_blks; blk += 16) {
        const int base = (blk << 7) + (lane << 2);
        uint2 xr = *reinterpret_cast<const uint2*>(xm + base);
        uint2 wr = *reinterpret_cast<const uint2*>(norm_w + base);
        float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
        float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
        float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
        float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
        float v0 = __bfloat162float(__float2bfloat16(f01.x * inv_rms * w01.x));
        float v1 = __bfloat162float(__float2bfloat16(f01.y * inv_rms * w01.y));
        float v2 = __bfloat162float(__float2bfloat16(f23.x * inv_rms * w23.x));
        float v3 = __bfloat162float(__float2bfloat16(f23.y * inv_rms * w23.y));
        if (sign_in != nullptr) {
            uint32_t sw = sign_in[(blk << 2) + (lane >> 3)];
            apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
        }
        wht128_warp(v0, v1, v2, v3);
        float sc = 0.0f;
        int32_t bsum = 0;
        uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
        qm[(blk << 5) + lane] = packed;
        if (lane == 0) {
            scm[blk] = sc;
            w_sum = fmaf(sc, static_cast<float>(bsum), w_sum);
        }
    }
    if (lane == 0) s_red[warp_id] = w_sum;
    __syncthreads();
    if (threadIdx.x == 0 && A_sum != nullptr) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_red[i];
        A_sum[m] = tot;
    }
}

// Round 17: K-sliced RMSNorm -> sign_in + WHT-128 + A8 for TP=4 sequence-parallel routed_up_proj!
// Computes full-row inv_rms over all K_full elements, then rotates & quantizes ONLY K-blocks [k_blk_beg, k_blk_end).
__global__ void fitq_rmsnorm_a8_kslice_kernel(
    const __nv_bfloat16* __restrict__ X,         // [M, K_full]
    const __nv_bfloat16* __restrict__ norm_w,    // [K_full]
    const uint32_t* __restrict__ sign_in,        // [K_full/32]
    uint32_t* __restrict__ A_q,                  // [M, k_slice/4]
    float* __restrict__ A_scale,                 // [M, n_loc_blks]
    float* __restrict__ A_sum,                   // [M]
    int K_full, int k_blk_beg, int k_blk_end, float eps)
{
    const int m = blockIdx.x;
    const int warp_id = threadIdx.x >> 5; // 0..15
    const int lane = threadIdx.x & 31;
    const int n_blks = K_full >> 7;
    const int n_loc_blks = k_blk_end - k_blk_beg;
    const int k_slice = n_loc_blks << 7;
    const __nv_bfloat16* xm = X + static_cast<int64_t>(m) * K_full;
    uint32_t* qm = A_q + static_cast<int64_t>(m) * (k_slice >> 2);
    float* scm = A_scale + static_cast<int64_t>(m) * n_loc_blks;

    __shared__ float s_red[16];

    if (n_blks <= 16) {
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        float ss = 0.0f;
        if (warp_id < n_blks) {
            const int base = (warp_id << 7) + (lane << 2);
            uint2 xr = *reinterpret_cast<const uint2*>(xm + base);
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
            x0 = f01.x; x1 = f01.y; x2 = f23.x; x3 = f23.y;
            ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) s_red[warp_id] = ss;
        __syncthreads();
        float tot_ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot_ss += s_red[i];
        float inv_rms = rsqrtf(tot_ss / static_cast<float>(K_full) + eps);
        __syncthreads();

        float w_sum = 0.0f;
        if (warp_id >= k_blk_beg && warp_id < k_blk_end) {
            const int blk = warp_id;
            const int loc_blk = blk - k_blk_beg;
            const int base = (blk << 7) + (lane << 2);
            uint2 wr = *reinterpret_cast<const uint2*>(norm_w + base);
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
            float v0 = __bfloat162float(__float2bfloat16(x0 * inv_rms * w01.x));
            float v1 = __bfloat162float(__float2bfloat16(x1 * inv_rms * w01.y));
            float v2 = __bfloat162float(__float2bfloat16(x2 * inv_rms * w23.x));
            float v3 = __bfloat162float(__float2bfloat16(x3 * inv_rms * w23.y));
            if (sign_in != nullptr) {
                uint32_t sw = sign_in[(blk << 2) + (lane >> 3)];
                apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
            }
            wht128_warp(v0, v1, v2, v3);
            float sc = 0.0f;
            int32_t bsum = 0;
            uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
            qm[(loc_blk << 5) + lane] = packed;
            if (lane == 0) {
                scm[loc_blk] = sc;
                w_sum = sc * static_cast<float>(bsum);
            }
        }
        if (lane == 0) s_red[warp_id] = w_sum;
        __syncthreads();
        if (threadIdx.x == 0 && A_sum != nullptr) {
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) tot += s_red[i];
            A_sum[m] = tot;
        }
        return;
    }

    float ss = 0.0f;
    for (int blk = warp_id; blk < n_blks; blk += 16) {
        const int base = (blk << 7) + (lane << 2);
        uint2 xr = *reinterpret_cast<const uint2*>(xm + base);
        float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
        float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
        ss += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) s_red[warp_id] = ss;
    __syncthreads();
    float tot_ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) tot_ss += s_red[i];
    float inv_rms = rsqrtf(tot_ss / static_cast<float>(K_full) + eps);
    __syncthreads();

    float w_sum = 0.0f;
    for (int loc_blk = warp_id; loc_blk < n_loc_blks; loc_blk += 16) {
        const int blk = k_blk_beg + loc_blk;
        const int base = (blk << 7) + (lane << 2);
        uint2 xr = *reinterpret_cast<const uint2*>(xm + base);
        uint2 wr = *reinterpret_cast<const uint2*>(norm_w + base);
        float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
        float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
        float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
        float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
        float v0 = __bfloat162float(__float2bfloat16(f01.x * inv_rms * w01.x));
        float v1 = __bfloat162float(__float2bfloat16(f01.y * inv_rms * w01.y));
        float v2 = __bfloat162float(__float2bfloat16(f23.x * inv_rms * w23.x));
        float v3 = __bfloat162float(__float2bfloat16(f23.y * inv_rms * w23.y));
        if (sign_in != nullptr) {
            uint32_t sw = sign_in[(blk << 2) + (lane >> 3)];
            apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
        }
        wht128_warp(v0, v1, v2, v3);
        float sc = 0.0f;
        int32_t bsum = 0;
        uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
        qm[(loc_blk << 5) + lane] = packed;
        if (lane == 0) {
            scm[loc_blk] = sc;
            w_sum = fmaf(sc, static_cast<float>(bsum), w_sum);
        }
    }
    if (lane == 0) s_red[warp_id] = w_sum;
    __syncthreads();
    if (threadIdx.x == 0 && A_sum != nullptr) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_red[i];
        A_sum[m] = tot;
    }
}

// High-batch (T > 16, MoE input): grid ((K/128 + 3)/4, T), 4 warps/CTA
__global__ void fitq_rot_quant_a8_batch_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ sign_in,
    uint32_t* __restrict__ A_q,
    float* __restrict__ A_scale,
    int K)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + warp_id;
    const int n_blks = K >> 7;
    if (blk >= n_blks) return;
    const int m = blockIdx.y;

    const int base = (blk << 7) + (lane << 2);
    uint2 raw = *reinterpret_cast<const uint2*>(X + static_cast<int64_t>(m) * K + base);
    float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
    if (sign_in != nullptr) {
        uint32_t sw = sign_in[(blk << 2) + (lane >> 3)];
        apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
    }
    wht128_warp(v0, v1, v2, v3);
    float sc = 0.0f;
    int32_t bsum = 0;
    uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
    A_q[static_cast<int64_t>(m) * (K >> 2) + (blk << 5) + lane] = packed;
    if (lane == 0) A_scale[static_cast<int64_t>(m) * n_blks + blk] = sc;
}

// FP32 decode rotation (for exact fq6 PCA-256 shortlist rerank)
__global__ void fitq_rot_in_decode_f32_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ sign_in,
    float* __restrict__ X_rot,
    float* __restrict__ x_sum,
    int K)
{
    const int m = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blks = K >> 7;
    const __nv_bfloat16* xm = X + static_cast<int64_t>(m) * K;
    float* ym = X_rot + static_cast<int64_t>(m) * K;

    float w_sum = 0.0f;
    for (int blk = warp_id; blk < n_blks; blk += 8) {
        const int base = (blk << 7) + (lane << 2);
        uint2 raw = *reinterpret_cast<const uint2*>(xm + base);
        float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
        if (sign_in != nullptr) {
            uint32_t sw = sign_in[(blk << 2) + (lane >> 3)];
            apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
        }
        wht128_warp(v0, v1, v2, v3);
        *reinterpret_cast<float4*>(ym + base) = make_float4(v0, v1, v2, v3);
        w_sum += (v0 + v1) + (v2 + v3);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) w_sum += __shfl_xor_sync(0xffffffffu, w_sum, off);
    __shared__ float s_wsum[8];
    if (lane == 0) s_wsum[warp_id] = w_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_wsum[i];
        x_sum[m] = tot;
    }
}

// Output unrotation: Y[m, n0..n0+nr) = (ACCUM ? Y : 0) + diag(sign_out) * H_128(Z)
template <bool ACCUM_Y>
__global__ void fitq_rot_out_bf16_kernel(
    const __nv_bfloat16* __restrict__ Z,
    int ldz,
    const uint32_t* __restrict__ sign_out,
    __nv_bfloat16* __restrict__ Y,
    int ldy,
    int nr)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + warp_id;
    if (blk >= (nr >> 7)) return;
    const int m = blockIdx.y;
    const int base = (blk << 7) + (lane << 2);
    const __nv_bfloat16* zm = Z + static_cast<int64_t>(m) * ldz + base;
    __nv_bfloat16* ym = Y + static_cast<int64_t>(m) * ldy + base;

    uint2 raw = *reinterpret_cast<const uint2*>(zm);
    float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
    wht128_warp(v0, v1, v2, v3);
    if (sign_out != nullptr) {
        uint32_t sw = sign_out[(blk << 2) + (lane >> 3)];
        apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
    }
    if (ACCUM_Y) {
        uint2 old_u = *reinterpret_cast<const uint2*>(ym);
        float2 o01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old_u.x));
        float2 o23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old_u.y));
        v0 += o01.x; v1 += o01.y; v2 += o23.x; v3 += o23.y;
    }
    __nv_bfloat162 r01 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 r23 = __floats2bfloat162_rn(v2, v3);
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<const uint32_t*>(&r01);
    out_u2.y = *reinterpret_cast<const uint32_t*>(&r23);
    *reinterpret_cast<uint2*>(ym) = out_u2;
}

template <bool ACCUM_Y>
__global__ void fitq_rot_out_f32_kernel(
    const float* __restrict__ Z,
    const uint32_t* __restrict__ sign_out,
    float* __restrict__ Y,
    int N)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + warp_id;
    if (blk >= (N >> 7)) return;
    const int m = blockIdx.y;
    const int base = (blk << 7) + (lane << 2);
    float4 z4 = *reinterpret_cast<const float4*>(Z + static_cast<int64_t>(m) * N + base);
    float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
    wht128_warp(v0, v1, v2, v3);
    if (sign_out != nullptr) {
        uint32_t sw = sign_out[(blk << 2) + (lane >> 3)];
        apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
    }
    float* yp = Y + static_cast<int64_t>(m) * N + base;
    if (ACCUM_Y) {
        float4 o4 = *reinterpret_cast<const float4*>(yp);
        v0 += o4.x; v1 += o4.y; v2 += o4.z; v3 += o4.w;
    }
    *reinterpret_cast<float4*>(yp) = make_float4(v0, v1, v2, v3);
}

// ============================================================================
// 2. High-Speed A8 s8x s8 IMMA Decode GEMM (m16n8k32 + 3-stage cp.async evict_first!)
//    - Mode A (Split-K N16/CTA): NW=4 or NW=8, NM=1 (M<=8) or NM=2 (M<=16)
//      Used for rot_out==1 (lm_head), F32_OUT, and small N <= 1536 (routed_down).
//    - Mode B (Fused-WHT128 N128/CTA): 8 N16 stripes x SPLIT_W (1 or 2) warps,
//      NM=1 (M<=8) or NM=2 (M<=16), fuses WHT-128 + sign_out + ACCUM_Y in SMEM!
// ============================================================================

template <int CODE, int NW, int NM, bool F32_OUT, bool ACCUM_Y>
__global__ void fitq_a8_imma_splitk_kernel(
    const uint32_t* __restrict__ A_q,     // [M, K/4]
    const float* __restrict__ A_scale,    // [M, K/128]
    const float* __restrict__ A_sum,      // [M] (used iff CODE == 2)
    const uint32_t* __restrict__ streams, // [N/16, K/16, W]
    const float* __restrict__ s_row,      // [N]
    void* __restrict__ Z_out,             // [M, N] (BF16 or FP32)
    int M, int N, int K)
{
    constexpr int W_WORDS    = code_words<CODE>();
    constexpr int K128_WORDS = 8 * W_WORDS;      // 224 (fq3p5), 320 (fq5), 384 (fq6)
    constexpr int K128_V4    = K128_WORDS / 4;   // 56, 80, 96 uint4s
    constexpr int STAGES     = 2;

    const int nt = blockIdx.x;
    if ((nt << 4) >= N) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int g       = lane >> 2; // 0..7
    const int c       = lane & 3;  // 0..3
    const int k_tiles = K >> 4;
    const int n_kb    = K >> 7;
    const int k_q_stride = K >> 2;

    union SharedMem {
        alignas(16) uint32_t tiles[NW][STAGES][K128_WORDS];
        float red[NW][NM][32][4];
    };
    __shared__ SharedMem smem;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const uint32_t* tile_row = streams + static_cast<int64_t>(nt) * k_tiles * W_WORDS;

    float acc0[NM], acc1[NM], acc2[NM], acc3[NM];
    #pragma unroll
    for (int nm = 0; nm < NM; ++nm) acc0[nm] = acc1[nm] = acc2[nm] = acc3[nm] = 0.0f;

    // Contiguous K128 partition per warp -> full K128 bursts (1.5 KiB/warp on fq6), zero sub==3 branch!
    const int kb_beg = (n_kb * warp_id) / NW;
    const int kb_end = (n_kb * (warp_id + 1)) / NW;
    const int n_loc  = kb_end - kb_beg;

    auto issue_k128 = [&](const uint32_t* src, int st) {
        #pragma unroll
        for (int v = 0; v < K128_V4; v += 32) {
            if (v + lane < K128_V4) {
                cp_async_cg_evict_first_256(&smem.tiles[warp_id][st][(v + lane) << 2], src + ((v + lane) << 2), l2_pol);
            }
        }
        cp_async_commit();
    };

    if (n_loc > 0) {
        const uint32_t* base_src = tile_row + static_cast<int64_t>(kb_beg << 3) * W_WORDS;
        issue_k128(base_src, 0);

        for (int lk = 0; lk < n_loc; ++lk) {
            const int st = lk & 1;
            const int pf = lk + 1;
            const int kb = kb_beg + lk;
            if (pf < n_loc) {
                issue_k128(base_src + static_cast<int64_t>(pf << 3) * W_WORDS, pf & 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();

            int32_t d0[NM], d1[NM], d2[NM], d3[NM];
            #pragma unroll
            for (int nm = 0; nm < NM; ++nm) d0[nm] = d1[nm] = d2[nm] = d3[nm] = 0;

            auto do_kk_step = [&](int kk) {
                uint32_t a0, a1, a2, a3;
                fitq_decode_optc_s8<CODE>(&smem.tiles[warp_id][st][kk * (2 * W_WORDS)],           g, c, a0, a1);
                fitq_decode_optc_s8<CODE>(&smem.tiles[warp_id][st][kk * (2 * W_WORDS) + W_WORDS], g, c, a2, a3);

                const int q_off = (kb << 5) + (kk << 3) + c;
                #pragma unroll
                for (int nm = 0; nm < NM; ++nm) {
                    int m_tok = (nm << 3) + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (m_tok < M) {
                        const uint32_t* ap = A_q + static_cast<int64_t>(m_tok) * k_q_stride + q_off;
                        b0 = ld_ca_u32(ap);
                        b1 = ld_ca_u32(ap + 4);
                    }
                    mma_m16n8k32_s8(d0[nm], d1[nm], d2[nm], d3[nm], a0, a1, a2, a3, b0, b1);
                }
            };
            if constexpr (NM <= 2) {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) do_kk_step(kk);
            } else {
                #pragma unroll 1
                for (int kk = 0; kk < 4; ++kk) do_kk_step(kk);
            }

            #pragma unroll
            for (int nm = 0; nm < NM; ++nm) {
                int m0 = (nm << 3) + (c << 1);
                int m1 = m0 + 1;
                float sc0 = (m0 < M) ? A_scale[static_cast<int64_t>(m0) * n_kb + kb] : 0.0f;
                float sc1 = (m1 < M) ? A_scale[static_cast<int64_t>(m1) * n_kb + kb] : 0.0f;
                acc0[nm] = fmaf(static_cast<float>(d0[nm]), sc0, acc0[nm]);
                acc1[nm] = fmaf(static_cast<float>(d1[nm]), sc1, acc1[nm]);
                acc2[nm] = fmaf(static_cast<float>(d2[nm]), sc0, acc2[nm]);
                acc3[nm] = fmaf(static_cast<float>(d3[nm]), sc1, acc3[nm]);
            }
        }
    }

    if constexpr (NW > 1) {
        __syncthreads();
        #pragma unroll
        for (int nm = 0; nm < NM; ++nm) {
            smem.red[warp_id][nm][lane][0] = acc0[nm];
            smem.red[warp_id][nm][lane][1] = acc1[nm];
            smem.red[warp_id][nm][lane][2] = acc2[nm];
            smem.red[warp_id][nm][lane][3] = acc3[nm];
        }
        __syncthreads();
        if (warp_id != 0) return;
        #pragma unroll
        for (int nm = 0; nm < NM; ++nm) {
            #pragma unroll
            for (int w = 1; w < NW; ++w) {
                acc0[nm] += smem.red[w][nm][lane][0];
                acc1[nm] += smem.red[w][nm][lane][1];
                acc2[nm] += smem.red[w][nm][lane][2];
                acc3[nm] += smem.red[w][nm][lane][3];
            }
        }
    }

    const int row0 = (nt << 4) + (g << 1);
    const int row1 = row0 + 1;
    const float sr0 = s_row[row0];
    const float sr1 = s_row[row1];

    auto store_val = [&](int m, int row, float v) {
        if constexpr (F32_OUT) {
            float* yp = static_cast<float*>(Z_out) + static_cast<int64_t>(m) * N + row;
            *yp = ACCUM_Y ? (*yp + v) : v;
        } else {
            __nv_bfloat16* yp = static_cast<__nv_bfloat16*>(Z_out) + static_cast<int64_t>(m) * N + row;
            *yp = __float2bfloat16_rn(ACCUM_Y ? (__bfloat162float(*yp) + v) : v);
        }
    };

    #pragma unroll
    for (int nm = 0; nm < NM; ++nm) {
        const int m0 = (nm << 3) + (c << 1);
        const int m1 = m0 + 1;
        if constexpr (CODE == 2) {
            float s0 = (m0 < M) ? A_sum[m0] : 0.0f;
            float s1 = (m1 < M) ? A_sum[m1] : 0.0f;
            acc0[nm] = fmaf(13.5f, s0, acc0[nm]);
            acc1[nm] = fmaf(13.5f, s1, acc1[nm]);
            acc2[nm] = fmaf(13.5f, s0, acc2[nm]);
            acc3[nm] = fmaf(13.5f, s1, acc3[nm]);
        }
        acc0[nm] *= sr0; acc1[nm] *= sr0;
        acc2[nm] *= sr1; acc3[nm] *= sr1;
        if (m0 < M) { store_val(m0, row0, acc0[nm]); store_val(m0, row1, acc2[nm]); }
        if (m1 < M) { store_val(m1, row0, acc1[nm]); store_val(m1, row1, acc3[nm]); }
    }
}

// Mode B: Fused-WHT128 N128/CTA Decode GEMM with CTA-Level SPLIT_K (Last-CTA Self-Reducing Epilogue!)
//   8 warps (256 thr = 1 warp/N16 stripe, 7.7 KiB SMEM -> up to 6 CTAs/SM!)
//   grid = dim3(N >> 7, split_k). When split_k == 1: zero global partial, zero atomic!
//   When split_k > 1: last arriving CTA reduces L2-hot partials via ld.global.cg, resets arrive=0,
//   runs fused WHT-128 + sign_out + ACCUM_Y (ZERO extra kernel launch, 100% CUDA-graph safe!).
template <int CODE, int NM, bool ACCUM_Y, bool PDL = false, bool GDP_WO = false> // [AF:AF_GDP_WO_PDL] [/AF]
__global__ void fitq_a8_imma_decode_n128_kernel(
    const uint32_t* __restrict__ A_q,       // [M, K/4]
    const float* __restrict__ A_scale,      // [M, K/128]
    const float* __restrict__ A_sum,        // [M] (used iff CODE == 2)
    const uint32_t* __restrict__ streams,   // [N/16, K/16, W]
    const float* __restrict__ s_row,        // [N]
    const uint32_t* __restrict__ sign_out,  // [N/32]
    __nv_bfloat16* __restrict__ Y_out,      // [M, N]
    float* __restrict__ sk_partial,         // [N/128, split_k, M, 128] (used iff gridDim.y > 1)
    int32_t* __restrict__ sk_arrive,        // [N/128] (self-resetting to 0)
    int M, int N, int K)
{
    constexpr int W_WORDS    = code_words<CODE>();
    constexpr int K128_WORDS = 8 * W_WORDS;      // 224 (fq3p5), 320 (fq5), 384 (fq6)
    constexpr int K128_V4    = K128_WORDS / 4;   // 56, 80, 96 uint4s
    constexpr int STAGES     = 2;
    constexpr int CHUNK_M    = NM * 8;

    const int blk     = blockIdx.x; // 0 .. N/128 - 1
    const int sk      = blockIdx.y; // 0 .. split_k - 1
    // [AF:AF_GDP_WO_PDL] Guarded by the ordinary split policy and both
    // dimensions. Keep the weight address math independent of a division.
    if constexpr (GDP_WO) { K = AF_GDP_WO_K; N = AF_GDP_WO_N; }
    const int split_k = GDP_WO ? af_gdp_wo_splits<NM> : int(gridDim.y);
    // [/AF]
    if ((blk << 7) >= N) return;

    const int warp_id = threadIdx.x >> 5; // 0..7 (N16 stripe inside N128)
    const int lane    = threadIdx.x & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;
    const int nt      = (blk << 3) + warp_id;
    const int k_tiles = K >> 4;
    const int n_kb    = K >> 7;
    const int k_q_stride = K >> 2;

    union SharedMem {
        alignas(16) uint32_t tiles[8][STAGES][K128_WORDS];
        float z[CHUNK_M][132];
    };
    __shared__ SharedMem smem;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const uint32_t* tile_row = streams + static_cast<int64_t>(nt) * k_tiles * W_WORDS;

    float acc0[NM], acc1[NM], acc2[NM], acc3[NM];
    #pragma unroll
    for (int nm = 0; nm < NM; ++nm) acc0[nm] = acc1[nm] = acc2[nm] = acc3[nm] = 0.0f;

    const int kb_beg = (n_kb * sk) / split_k;
    const int kb_end = (n_kb * (sk + 1)) / split_k;
    const int n_loc  = kb_end - kb_beg;

    auto issue_k128 = [&](const uint32_t* src, int st) {
        #pragma unroll
        for (int v = 0; v < K128_V4; v += 32) {
            if (v + lane < K128_V4) {
                cp_async_cg_evict_first_256(&smem.tiles[warp_id][st][(v + lane) << 2], src + ((v + lane) << 2), l2_pol);
            }
        }
        cp_async_commit();
    };

    // [AF:AF_DENSE_PDL] Even an empty partition waits before the epilogue.
    static_assert(!GDP_WO || (PDL && !ACCUM_Y));
    if constexpr (PDL) {
        static_assert(NM == 1 || GDP_WO);
        if (n_loc > 0) issue_k128(tile_row + static_cast<int64_t>(kb_beg << 3) * W_WORDS, 0);
        // AF_GDP_WO_PDL. The recurrent grid can still be writing A,
        // sk_partial and sk_arrive. Only immutable WO bytes are safe here.
        // Fill both existing stages and hint the remaining lines of this warp's
        // K partition to L2. Each 128-byte line belongs to exactly one warp.
        if constexpr (GDP_WO) {
            constexpr int lines = K128_WORDS / 32;
            static_assert(K128_WORDS % 32 == 0 && STAGES == 2);
            const uint32_t* base = tile_row + static_cast<int64_t>(kb_beg) * K128_WORDS;
            if (n_loc > 1) issue_k128(base + K128_WORDS, 1);
            constexpr int groups = (AF_GDP_WO_K / 128) / af_gdp_wo_splits<NM>;
            #pragma unroll
            for (int i = 2 * lines; i < groups * lines; i += 32) {
                if (i + lane < groups * lines)
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(base + (i + lane) * 32) : "memory");
            }
        }
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
    }
    // [/AF]
    if (n_loc > 0) {
        const uint32_t* base_src = tile_row + static_cast<int64_t>(kb_beg << 3) * W_WORDS;
        if constexpr (!PDL) issue_k128(base_src, 0); // [AF:AF_DENSE_PDL] [/AF]

        for (int lk = 0; lk < n_loc; ++lk) {
            const int st = lk & 1;
            const int pf = lk + 1;
            const int kb = kb_beg + lk;
            if (pf < n_loc) {
                // [AF:AF_GDP_WO_PDL] Stage 1 was committed before the wait.
                if (!GDP_WO || pf != 1) issue_k128(base_src + static_cast<int64_t>(pf << 3) * W_WORDS, pf & 1);
                // [/AF]
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();

            int32_t d0[NM], d1[NM], d2[NM], d3[NM];
            #pragma unroll
            for (int nm = 0; nm < NM; ++nm) d0[nm] = d1[nm] = d2[nm] = d3[nm] = 0;

            auto do_kk_step = [&](int kk) {
                uint32_t a0, a1, a2, a3;
                fitq_decode_optc_s8<CODE>(&smem.tiles[warp_id][st][kk * (2 * W_WORDS)],           g, c, a0, a1);
                fitq_decode_optc_s8<CODE>(&smem.tiles[warp_id][st][kk * (2 * W_WORDS) + W_WORDS], g, c, a2, a3);

                const int q_off = (kb << 5) + (kk << 3) + c;
                #pragma unroll
                for (int nm = 0; nm < NM; ++nm) {
                    int m_tok = (nm << 3) + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (m_tok < M) {
                        const uint32_t* ap = A_q + static_cast<int64_t>(m_tok) * k_q_stride + q_off;
                        b0 = ld_ca_u32(ap);
                        b1 = ld_ca_u32(ap + 4);
                    }
                    mma_m16n8k32_s8(d0[nm], d1[nm], d2[nm], d3[nm], a0, a1, a2, a3, b0, b1);
                }
            };
            if constexpr (NM <= 2) {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) do_kk_step(kk);
            } else {
                #pragma unroll 1
                for (int kk = 0; kk < 4; ++kk) do_kk_step(kk);
            }

            #pragma unroll
            for (int nm = 0; nm < NM; ++nm) {
                int m0 = (nm << 3) + (c << 1);
                int m1 = m0 + 1;
                float sc0 = (m0 < M) ? A_scale[static_cast<int64_t>(m0) * n_kb + kb] : 0.0f;
                float sc1 = (m1 < M) ? A_scale[static_cast<int64_t>(m1) * n_kb + kb] : 0.0f;
                acc0[nm] = fmaf(static_cast<float>(d0[nm]), sc0, acc0[nm]);
                acc1[nm] = fmaf(static_cast<float>(d1[nm]), sc1, acc1[nm]);
                acc2[nm] = fmaf(static_cast<float>(d2[nm]), sc0, acc2[nm]);
                acc3[nm] = fmaf(static_cast<float>(d3[nm]), sc1, acc3[nm]);
            }
        }
    }

    __syncthreads();

    const int lr0 = (warp_id << 4) + (g << 1);
    const int lr1 = lr0 + 1;
    const float sr0 = s_row[(blk << 7) + lr0];
    const float sr1 = s_row[(blk << 7) + lr1];

    #pragma unroll
    for (int nm = 0; nm < NM; ++nm) {
        int m0 = (nm << 3) + (c << 1);
        int m1 = m0 + 1;
        if constexpr (CODE == 2) {
            if (sk == 0) {
                float s0 = (m0 < M) ? A_sum[m0] : 0.0f;
                float s1 = (m1 < M) ? A_sum[m1] : 0.0f;
                acc0[nm] = fmaf(13.5f, s0, acc0[nm]);
                acc1[nm] = fmaf(13.5f, s1, acc1[nm]);
                acc2[nm] = fmaf(13.5f, s0, acc2[nm]);
                acc3[nm] = fmaf(13.5f, s1, acc3[nm]);
            }
        }
        if (m0 < M) { smem.z[m0][lr0] = acc0[nm] * sr0; smem.z[m0][lr1] = acc2[nm] * sr1; }
        if (m1 < M) { smem.z[m1][lr0] = acc1[nm] * sr0; smem.z[m1][lr1] = acc3[nm] * sr1; }
    }
    __syncthreads();

    const uint32_t sw = (sign_out != nullptr) ? sign_out[(blk << 2) + (lane >> 3)] : 0u;
    const int bit0 = (lane & 7) << 2;
    const int col4 = lane << 2;

    if (split_k == 1) {
        for (int m = warp_id; m < M; m += 8) {
            float4 z4 = *reinterpret_cast<const float4*>(&smem.z[m][col4]);
            float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
            wht128_warp(v0, v1, v2, v3);
            if (sign_out != nullptr) apply_signs4(v0, v1, v2, v3, sw, bit0);
            __nv_bfloat16* yp = Y_out + static_cast<int64_t>(m) * N + (blk << 7) + col4;
            if constexpr (ACCUM_Y) {
                uint2 old_u = *reinterpret_cast<const uint2*>(yp);
                float2 o01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old_u.x));
                float2 o23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old_u.y));
                v0 += o01.x; v1 += o01.y; v2 += o23.x; v3 += o23.y;
            }
            __nv_bfloat162 r01 = __floats2bfloat162_rn(v0, v1);
            __nv_bfloat162 r23 = __floats2bfloat162_rn(v2, v3);
            uint2 out_u2;
            out_u2.x = *reinterpret_cast<const uint32_t*>(&r01);
            out_u2.y = *reinterpret_cast<const uint32_t*>(&r23);
            *reinterpret_cast<uint2*>(yp) = out_u2;
        }
        return;
    }

    // CTA-level split-K self-reducing epilogue (L2-hot via ld.global.cg, zero extra launch!)
    const int64_t slice_elems = static_cast<int64_t>(M) * 128;
    const int64_t blk_base    = static_cast<int64_t>(blk) * split_k * slice_elems;
    float* my_dst = sk_partial + blk_base + static_cast<int64_t>(sk) * slice_elems;
    for (int m = warp_id; m < M; m += 8) {
        *reinterpret_cast<float4*>(my_dst + static_cast<int64_t>(m) * 128 + col4) =
            *reinterpret_cast<const float4*>(&smem.z[m][col4]);
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        int done = atomicAdd(sk_arrive + blk, 1) + 1;
        s_is_last = (done == split_k) ? 1 : 0;
        if (s_is_last) sk_arrive[blk] = 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    for (int m = warp_id; m < M; m += 8) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            float4 p4 = ld_cg_f4(reinterpret_cast<const float4*>(
                sk_partial + blk_base + static_cast<int64_t>(s) * slice_elems + static_cast<int64_t>(m) * 128 + col4));
            v0 += p4.x; v1 += p4.y; v2 += p4.z; v3 += p4.w;
        }
        wht128_warp(v0, v1, v2, v3);
        if (sign_out != nullptr) apply_signs4(v0, v1, v2, v3, sw, bit0);
        __nv_bfloat16* yp = Y_out + static_cast<int64_t>(m) * N + (blk << 7) + col4;
        if constexpr (ACCUM_Y) {
            uint2 old_u = *reinterpret_cast<const uint2*>(yp);
            float2 o01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old_u.x));
            float2 o23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old_u.y));
            v0 += o01.x; v1 += o01.y; v2 += o23.x; v3 += o23.y;
        }
        __nv_bfloat162 r01 = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 r23 = __floats2bfloat162_rn(v2, v3);
        uint2 out_u2;
        out_u2.x = *reinterpret_cast<const uint32_t*>(&r01);
        out_u2.y = *reinterpret_cast<const uint32_t*>(&r23);
        *reinterpret_cast<uint2*>(yp) = out_u2;
    }
}

// Mode B2: Fused W1 -> WHT-128 + sign_out -> clamped_relu2 -> W2.sign_in + WHT-128 -> INT8 A8 (CTA-level SPLIT_K!)
template <int CODE, int NM>
__global__ void fitq_a8_imma_decode_n128_relu2_a8_kernel(
    const uint32_t* __restrict__ A_q,
    const float* __restrict__ A_scale,
    const float* __restrict__ A_sum,
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ w1_sign_out,
    const uint32_t* __restrict__ w2_sign_in,
    uint32_t* __restrict__ out_a8_q,        // [M, N/4]
    float* __restrict__ out_a8_scale,       // [M, N/128]
    float* __restrict__ out_a8_sum,         // [M] (pre-zeroed by preceding rot_quant_a8!)
    float* __restrict__ sk_partial,
    int32_t* __restrict__ sk_arrive,
    int M, int N, int K, float clamp_scale)
{
    constexpr int W_WORDS    = code_words<CODE>();
    constexpr int K128_WORDS = 8 * W_WORDS;
    constexpr int K128_V4    = K128_WORDS / 4;
    constexpr int STAGES     = 2;
    constexpr int CHUNK_M    = NM * 8;

    const int blk     = blockIdx.x;
    const int sk      = blockIdx.y;
    const int split_k = gridDim.y;
    if ((blk << 7) >= N) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;
    const int nt      = (blk << 3) + warp_id;
    const int k_tiles = K >> 4;
    const int n_kb    = K >> 7;
    const int k_q_stride = K >> 2;

    union SharedMem {
        alignas(16) uint32_t tiles[8][STAGES][K128_WORDS];
        float z[CHUNK_M][132];
    };
    __shared__ SharedMem smem;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const uint32_t* tile_row = streams + static_cast<int64_t>(nt) * k_tiles * W_WORDS;

    float acc0[NM], acc1[NM], acc2[NM], acc3[NM];
    #pragma unroll
    for (int nm = 0; nm < NM; ++nm) acc0[nm] = acc1[nm] = acc2[nm] = acc3[nm] = 0.0f;

    const int kb_beg = (n_kb * sk) / split_k;
    const int kb_end = (n_kb * (sk + 1)) / split_k;
    const int n_loc  = kb_end - kb_beg;

    auto issue_k128 = [&](const uint32_t* src, int st) {
        #pragma unroll
        for (int v = 0; v < K128_V4; v += 32) {
            if (v + lane < K128_V4) {
                cp_async_cg_evict_first_256(&smem.tiles[warp_id][st][(v + lane) << 2], src + ((v + lane) << 2), l2_pol);
            }
        }
        cp_async_commit();
    };

    if (n_loc > 0) {
        const uint32_t* base_src = tile_row + static_cast<int64_t>(kb_beg << 3) * W_WORDS;
        issue_k128(base_src, 0);

        for (int lk = 0; lk < n_loc; ++lk) {
            const int st = lk & 1;
            const int pf = lk + 1;
            const int kb = kb_beg + lk;
            if (pf < n_loc) {
                issue_k128(base_src + static_cast<int64_t>(pf << 3) * W_WORDS, pf & 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();

            int32_t d0[NM], d1[NM], d2[NM], d3[NM];
            #pragma unroll
            for (int nm = 0; nm < NM; ++nm) d0[nm] = d1[nm] = d2[nm] = d3[nm] = 0;

            auto do_kk_step = [&](int kk) {
                uint32_t a0, a1, a2, a3;
                fitq_decode_optc_s8<CODE>(&smem.tiles[warp_id][st][kk * (2 * W_WORDS)],           g, c, a0, a1);
                fitq_decode_optc_s8<CODE>(&smem.tiles[warp_id][st][kk * (2 * W_WORDS) + W_WORDS], g, c, a2, a3);

                const int q_off = (kb << 5) + (kk << 3) + c;
                #pragma unroll
                for (int nm = 0; nm < NM; ++nm) {
                    int m_tok = (nm << 3) + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (m_tok < M) {
                        const uint32_t* ap = A_q + static_cast<int64_t>(m_tok) * k_q_stride + q_off;
                        b0 = ld_ca_u32(ap);
                        b1 = ld_ca_u32(ap + 4);
                    }
                    mma_m16n8k32_s8(d0[nm], d1[nm], d2[nm], d3[nm], a0, a1, a2, a3, b0, b1);
                }
            };
            if constexpr (NM <= 2) {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) do_kk_step(kk);
            } else {
                #pragma unroll 1
                for (int kk = 0; kk < 4; ++kk) do_kk_step(kk);
            }

            #pragma unroll
            for (int nm = 0; nm < NM; ++nm) {
                int m0 = (nm << 3) + (c << 1);
                int m1 = m0 + 1;
                float sc0 = (m0 < M) ? A_scale[static_cast<int64_t>(m0) * n_kb + kb] : 0.0f;
                float sc1 = (m1 < M) ? A_scale[static_cast<int64_t>(m1) * n_kb + kb] : 0.0f;
                acc0[nm] = fmaf(static_cast<float>(d0[nm]), sc0, acc0[nm]);
                acc1[nm] = fmaf(static_cast<float>(d1[nm]), sc1, acc1[nm]);
                acc2[nm] = fmaf(static_cast<float>(d2[nm]), sc0, acc2[nm]);
                acc3[nm] = fmaf(static_cast<float>(d3[nm]), sc1, acc3[nm]);
            }
        }
    }

    __syncthreads();
    const int lr0 = (warp_id << 4) + (g << 1);
    const int lr1 = lr0 + 1;
    const float sr0 = s_row[(blk << 7) + lr0];
    const float sr1 = s_row[(blk << 7) + lr1];

    #pragma unroll
    for (int nm = 0; nm < NM; ++nm) {
        int m0 = (nm << 3) + (c << 1);
        int m1 = m0 + 1;
        if constexpr (CODE == 2) {
            if (sk == 0) {
                float s0 = (m0 < M) ? A_sum[m0] : 0.0f;
                float s1 = (m1 < M) ? A_sum[m1] : 0.0f;
                acc0[nm] = fmaf(13.5f, s0, acc0[nm]);
                acc1[nm] = fmaf(13.5f, s1, acc1[nm]);
                acc2[nm] = fmaf(13.5f, s0, acc2[nm]);
                acc3[nm] = fmaf(13.5f, s1, acc3[nm]);
            }
        }
        if (m0 < M) { smem.z[m0][lr0] = acc0[nm] * sr0; smem.z[m0][lr1] = acc2[nm] * sr1; }
        if (m1 < M) { smem.z[m1][lr0] = acc1[nm] * sr0; smem.z[m1][lr1] = acc3[nm] * sr1; }
    }
    __syncthreads();

    const uint32_t sw_out = (w1_sign_out != nullptr) ? w1_sign_out[(blk << 2) + (lane >> 3)] : 0u;
    const uint32_t sw_in2 = (w2_sign_in  != nullptr) ? w2_sign_in[(blk << 2) + (lane >> 3)]  : 0u;
    const int bit0 = (lane & 7) << 2;
    const int col4 = lane << 2;
    const int n_q_stride = N >> 2;
    const int n_out_kb   = N >> 7;

    auto finish_m = [&](int m, float v0, float v1, float v2, float v3) {
        wht128_warp(v0, v1, v2, v3);
        if (w1_sign_out != nullptr) apply_signs4(v0, v1, v2, v3, sw_out, bit0);
        v0 = clamped_relu2(v0, clamp_scale);
        v1 = clamped_relu2(v1, clamp_scale);
        v2 = clamped_relu2(v2, clamp_scale);
        v3 = clamped_relu2(v3, clamp_scale);
        if (w2_sign_in != nullptr) apply_signs4(v0, v1, v2, v3, sw_in2, bit0);
        wht128_warp(v0, v1, v2, v3);
        float sc = 0.0f;
        int32_t bsum = 0;
        uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
        out_a8_q[static_cast<int64_t>(m) * n_q_stride + (blk << 5) + lane] = packed;
        if (lane == 0) {
            out_a8_scale[static_cast<int64_t>(m) * n_out_kb + blk] = sc;
            if (out_a8_sum != nullptr) atomicAdd(out_a8_sum + m, sc * static_cast<float>(bsum));
        }
    };

    if (split_k == 1) {
        for (int m = warp_id; m < M; m += 8) {
            float4 z4 = *reinterpret_cast<const float4*>(&smem.z[m][col4]);
            finish_m(m, z4.x, z4.y, z4.z, z4.w);
        }
        return;
    }

    const int64_t slice_elems = static_cast<int64_t>(M) * 128;
    const int64_t blk_base    = static_cast<int64_t>(blk) * split_k * slice_elems;
    float* my_dst = sk_partial + blk_base + static_cast<int64_t>(sk) * slice_elems;
    for (int m = warp_id; m < M; m += 8) {
        *reinterpret_cast<float4*>(my_dst + static_cast<int64_t>(m) * 128 + col4) =
            *reinterpret_cast<const float4*>(&smem.z[m][col4]);
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        int done = atomicAdd(sk_arrive + blk, 1) + 1;
        s_is_last = (done == split_k) ? 1 : 0;
        if (s_is_last) sk_arrive[blk] = 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    for (int m = warp_id; m < M; m += 8) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            float4 p4 = ld_cg_f4(reinterpret_cast<const float4*>(
                sk_partial + blk_base + static_cast<int64_t>(s) * slice_elems + static_cast<int64_t>(m) * 128 + col4));
            v0 += p4.x; v1 += p4.y; v2 += p4.z; v3 += p4.w;
        }
        finish_m(m, v0, v1, v2, v3);
    }
}

// Mode B3: Fused Dual BF16 gate + FITQ2 routed_down Decode Kernel!
//   CTAs [0 .. N_gate): BF16 K-coop GEMV -> Y_gate_f32 [M, N_gate]
//   CTAs [N_gate .. N_gate + (N_down/128)*split_k): FITQ2 fq5 N128 split-K + fused WHT-128 -> Y_down_bf16!
template <int CODE, int NM>
__global__ void fitq_dual_gate_down_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,   // [M, K]
    const __nv_bfloat16* __restrict__ W_gate,   // [N_gate, K]
    float* __restrict__ Y_gate_f32,             // [M, N_gate]
    int N_gate,
    const uint32_t* __restrict__ A_q,           // [M, K/4]
    const float* __restrict__ A_scale,          // [M, K/128]
    const float* __restrict__ A_sum,            // [M]
    const uint32_t* __restrict__ down_streams,  // [N_down/16, K/16, W]
    const float* __restrict__ down_srow,        // [N_down]
    const uint32_t* __restrict__ down_sign_out, // [N_down/32]
    __nv_bfloat16* __restrict__ Y_down_bf16,    // [M, N_down]
    float* __restrict__ sk_partial,
    int32_t* __restrict__ sk_arrive,
    int M, int N_down, int K, int split_k)
{
    constexpr int W_WORDS    = code_words<CODE>();
    constexpr int K128_WORDS = 8 * W_WORDS;
    constexpr int K128_V4    = K128_WORDS / 4;
    constexpr int STAGES     = 2;
    constexpr int CHUNK_M    = NM * 8;

    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;

    union SharedMem {
        alignas(16) uint32_t tiles[8][STAGES][K128_WORDS];
        float z[CHUNK_M][132];
        float gate_red[8][CHUNK_M];
    };
    __shared__ SharedMem smem;

    if (blockIdx.x < static_cast<unsigned>(N_gate)) {
        // Branch 1: BF16 K-cooperative GEMV for router gate row `row = blockIdx.x`!
        const int row = blockIdx.x;
        const int k_vec = K >> 3; // 8 BF16 per uint4
        const uint4* w_row = reinterpret_cast<const uint4*>(W_gate + static_cast<int64_t>(row) * K);
        float acc[CHUNK_M];
        #pragma unroll
        for (int m = 0; m < CHUNK_M; ++m) acc[m] = 0.0f;

        for (int kv = threadIdx.x; kv < k_vec; kv += 256) {
            uint4 wv;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w) : "l"(w_row + kv));
            float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            #pragma unroll
            for (int m = 0; m < CHUNK_M; ++m) {
                if (m < M) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X_bf16 + static_cast<int64_t>(m) * K) + kv;
                    uint4 xv = *xp;
                    float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    acc[m] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y,
                             fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                             fmaf(w2.x, x2.x, fmaf(w2.y, x2.y,
                             fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[m]))))))));
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < CHUNK_M; ++m) {
            if (m < M) {
                float v = acc[m];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                if (lane == 0) smem.gate_red[warp_id][m] = v;
            }
        }
        __syncthreads();
        if (warp_id == 0 && lane < M) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += smem.gate_red[w][lane];
            Y_gate_f32[static_cast<int64_t>(lane) * N_gate + row] = tot;
        }
        return;
    }

    // Branch 2: FITQ2 routed_down N128 split-K + Last-CTA fused WHT-128!
    const int n_blk = N_down >> 7;
    const int d_idx = static_cast<int>(blockIdx.x) - N_gate;
    const int blk   = d_idx % n_blk;
    const int sk    = d_idx / n_blk;
    if (sk >= split_k) return;

    const int g       = lane >> 2;
    const int c       = lane & 3;
    const int nt      = (blk << 3) + warp_id;
    const int k_tiles = K >> 4;
    const int n_kb    = K >> 7;
    const int k_q_stride = K >> 2;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const uint32_t* tile_row = down_streams + static_cast<int64_t>(nt) * k_tiles * W_WORDS;

    float acc0[NM], acc1[NM], acc2[NM], acc3[NM];
    #pragma unroll
    for (int nm = 0; nm < NM; ++nm) acc0[nm] = acc1[nm] = acc2[nm] = acc3[nm] = 0.0f;

    const int kb_beg = (n_kb * sk) / split_k;
    const int kb_end = (n_kb * (sk + 1)) / split_k;
    const int n_loc  = kb_end - kb_beg;

    auto issue_k128 = [&](const uint32_t* src, int st) {
        #pragma unroll
        for (int v = 0; v < K128_V4; v += 32) {
            if (v + lane < K128_V4) {
                cp_async_cg_evict_first_256(&smem.tiles[warp_id][st][(v + lane) << 2], src + ((v + lane) << 2), l2_pol);
            }
        }
        cp_async_commit();
    };

    if (n_loc > 0) {
        const uint32_t* base_src = tile_row + static_cast<int64_t>(kb_beg << 3) * W_WORDS;
        issue_k128(base_src, 0);

        for (int lk = 0; lk < n_loc; ++lk) {
            const int st = lk & 1;
            const int pf = lk + 1;
            const int kb = kb_beg + lk;
            if (pf < n_loc) {
                issue_k128(base_src + static_cast<int64_t>(pf << 3) * W_WORDS, pf & 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();

            int32_t d0[NM], d1[NM], d2[NM], d3[NM];
            #pragma unroll
            for (int nm = 0; nm < NM; ++nm) d0[nm] = d1[nm] = d2[nm] = d3[nm] = 0;

            auto do_kk_step = [&](int kk) {
                uint32_t a0, a1, a2, a3;
                fitq_decode_optc_s8<CODE>(&smem.tiles[warp_id][st][kk * (2 * W_WORDS)],           g, c, a0, a1);
                fitq_decode_optc_s8<CODE>(&smem.tiles[warp_id][st][kk * (2 * W_WORDS) + W_WORDS], g, c, a2, a3);

                const int q_off = (kb << 5) + (kk << 3) + c;
                #pragma unroll
                for (int nm = 0; nm < NM; ++nm) {
                    int m_tok = (nm << 3) + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (m_tok < M) {
                        const uint32_t* ap = A_q + static_cast<int64_t>(m_tok) * k_q_stride + q_off;
                        b0 = ld_ca_u32(ap);
                        b1 = ld_ca_u32(ap + 4);
                    }
                    mma_m16n8k32_s8(d0[nm], d1[nm], d2[nm], d3[nm], a0, a1, a2, a3, b0, b1);
                }
            };
            if constexpr (NM <= 2) {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) do_kk_step(kk);
            } else {
                #pragma unroll 1
                for (int kk = 0; kk < 4; ++kk) do_kk_step(kk);
            }

            #pragma unroll
            for (int nm = 0; nm < NM; ++nm) {
                int m0 = (nm << 3) + (c << 1);
                int m1 = m0 + 1;
                float sc0 = (m0 < M) ? A_scale[static_cast<int64_t>(m0) * n_kb + kb] : 0.0f;
                float sc1 = (m1 < M) ? A_scale[static_cast<int64_t>(m1) * n_kb + kb] : 0.0f;
                acc0[nm] = fmaf(static_cast<float>(d0[nm]), sc0, acc0[nm]);
                acc1[nm] = fmaf(static_cast<float>(d1[nm]), sc1, acc1[nm]);
                acc2[nm] = fmaf(static_cast<float>(d2[nm]), sc0, acc2[nm]);
                acc3[nm] = fmaf(static_cast<float>(d3[nm]), sc1, acc3[nm]);
            }
        }
    }

    __syncthreads();
    const int lr0 = (warp_id << 4) + (g << 1);
    const int lr1 = lr0 + 1;
    const float sr0 = down_srow[(blk << 7) + lr0];
    const float sr1 = down_srow[(blk << 7) + lr1];

    #pragma unroll
    for (int nm = 0; nm < NM; ++nm) {
        int m0 = (nm << 3) + (c << 1);
        int m1 = m0 + 1;
        if constexpr (CODE == 2) {
            if (sk == 0) {
                float s0 = (m0 < M) ? A_sum[m0] : 0.0f;
                float s1 = (m1 < M) ? A_sum[m1] : 0.0f;
                acc0[nm] = fmaf(13.5f, s0, acc0[nm]);
                acc1[nm] = fmaf(13.5f, s1, acc1[nm]);
                acc2[nm] = fmaf(13.5f, s0, acc2[nm]);
                acc3[nm] = fmaf(13.5f, s1, acc3[nm]);
            }
        }
        if (m0 < M) { smem.z[m0][lr0] = acc0[nm] * sr0; smem.z[m0][lr1] = acc2[nm] * sr1; }
        if (m1 < M) { smem.z[m1][lr0] = acc1[nm] * sr0; smem.z[m1][lr1] = acc3[nm] * sr1; }
    }
    __syncthreads();

    const uint32_t sw = (down_sign_out != nullptr) ? down_sign_out[(blk << 2) + (lane >> 3)] : 0u;
    const int bit0 = (lane & 7) << 2;
    const int col4 = lane << 2;

    if (split_k == 1) {
        for (int m = warp_id; m < M; m += 8) {
            float4 z4 = *reinterpret_cast<const float4*>(&smem.z[m][col4]);
            float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
            wht128_warp(v0, v1, v2, v3);
            if (down_sign_out != nullptr) apply_signs4(v0, v1, v2, v3, sw, bit0);
            __nv_bfloat162 r01 = __floats2bfloat162_rn(v0, v1);
            __nv_bfloat162 r23 = __floats2bfloat162_rn(v2, v3);
            uint2 out_u2;
            out_u2.x = *reinterpret_cast<const uint32_t*>(&r01);
            out_u2.y = *reinterpret_cast<const uint32_t*>(&r23);
            *reinterpret_cast<uint2*>(Y_down_bf16 + static_cast<int64_t>(m) * N_down + (blk << 7) + col4) = out_u2;
        }
        return;
    }

    const int64_t slice_elems = static_cast<int64_t>(M) * 128;
    const int64_t blk_base    = static_cast<int64_t>(blk) * split_k * slice_elems;
    float* my_dst = sk_partial + blk_base + static_cast<int64_t>(sk) * slice_elems;
    for (int m = warp_id; m < M; m += 8) {
        *reinterpret_cast<float4*>(my_dst + static_cast<int64_t>(m) * 128 + col4) =
            *reinterpret_cast<const float4*>(&smem.z[m][col4]);
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        int done = atomicAdd(sk_arrive + blk, 1) + 1;
        s_is_last = (done == split_k) ? 1 : 0;
        if (s_is_last) sk_arrive[blk] = 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    for (int m = warp_id; m < M; m += 8) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            float4 p4 = ld_cg_f4(reinterpret_cast<const float4*>(
                sk_partial + blk_base + static_cast<int64_t>(s) * slice_elems + static_cast<int64_t>(m) * 128 + col4));
            v0 += p4.x; v1 += p4.y; v2 += p4.z; v3 += p4.w;
        }
        wht128_warp(v0, v1, v2, v3);
        if (down_sign_out != nullptr) apply_signs4(v0, v1, v2, v3, sw, bit0);
        __nv_bfloat162 r01 = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 r23 = __floats2bfloat162_rn(v2, v3);
        uint2 out_u2;
        out_u2.x = *reinterpret_cast<const uint32_t*>(&r01);
        out_u2.y = *reinterpret_cast<const uint32_t*>(&r23);
        *reinterpret_cast<uint2*>(Y_down_bf16 + static_cast<int64_t>(m) * N_down + (blk << 7) + col4) = out_u2;
    }
}

// ============================================================================
// 2B. Direct-from-FITQ2 A8 s8x s8 IMMA Prefill GEMM (M > 16)
//     Tile: M_TILE=128 x N_TILE=128 x K_STEP=64, 512 threads (16 warps):
//       - Cooperative 16-warp decode: each warp decodes 1 (N16, K32) tile once
//         into IMMA-lane-ordered SMEM s_w[2][8][32][4] -> shared by 4 M-warps!
//       - 4 M-warps (M=32, NM=4) x 4 N-warps (N=32, NN=2) -> 16 MMAs per 1 decode!
//       - 2-stage cp.async.cg.L2::256B pipeline + GROUP_N=8 L2 CTA swizzling
//       - Fused WHT-128 + sign_out epilogue (zero BF16 weight dequant, zero rot_out!)
// ============================================================================
template <int CODE, bool ROT_OUT, bool ACCUM_Y>
__global__ void __launch_bounds__(512, 1) fitq_a8_imma_prefill_kernel(
    const uint32_t* __restrict__ A_q,       // [M, K/4] packed int8x4
    const float* __restrict__ A_scale,      // [M, K/128]
    const float* __restrict__ A_sum,        // [M] (used iff CODE == 2)
    const uint32_t* __restrict__ streams,   // [N/16, K/16, W]
    const float* __restrict__ s_row,        // [N]
    const uint32_t* __restrict__ sign_out,  // [N/32] (used iff ROT_OUT)
    __nv_bfloat16* __restrict__ Y_out,      // [M, N]
    int M, int N, int K)
{
    constexpr int W_WORDS   = code_words<CODE>();
    constexpr int K32_WORDS = 2 * W_WORDS;      // 56, 80, 96
    constexpr int K32_V4    = K32_WORDS / 4;    // 14, 20, 24
    constexpr int A_STRIDE  = 20;               // 80 B/row (16B-aligned, 0 bank conflicts for g=0..7!)

    // L2-friendly swizzle: group 8 N128 tiles (= 1024 output rows) across all M tiles
    const int num_m_tiles = (M + 127) >> 7;
    const int num_n_tiles = N >> 7;
    const int linear_id   = blockIdx.x;
    int bm, bn;
    if (M >= 1024 && N >= 2048) {
        const int group_m       = 8;
        const int tiles_per_grp = group_m * num_n_tiles;
        const int grp_id        = linear_id / tiles_per_grp;
        const int first_m       = grp_id * group_m;
        const int rem_m         = num_m_tiles - first_m;
        const int width_m       = (rem_m < group_m) ? rem_m : group_m;
        const int in_grp        = linear_id - grp_id * tiles_per_grp;
        bm                      = first_m + (in_grp % width_m);
        bn                      = in_grp / width_m;
    } else {
        const int group_n       = 8;
        const int tiles_per_grp = group_n * num_m_tiles;
        const int grp_id        = linear_id / tiles_per_grp;
        const int first_n       = grp_id * group_n;
        const int rem_n         = num_n_tiles - first_n;
        const int width_n       = (rem_n < group_n) ? rem_n : group_n;
        const int in_grp        = linear_id - grp_id * tiles_per_grp;
        bn                      = first_n + (in_grp % width_n);
        bm                      = in_grp / width_n;
    }
    if (bn >= num_n_tiles || bm >= num_m_tiles) return;

    const int m_block = bm << 7;
    const int n_block = bn << 7;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..15
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int dw_n = warp_id & 7;  // 0..7
    const int dw_k = warp_id >> 3; // 0..1
    const int wm   = warp_id >> 2; // 0..3 (32 rows each -> M_TILE=128)
    const int wn   = warp_id & 3;  // 0..3 (32 cols = 2 N16 tiles each -> N_TILE=128)

    const int k_tiles    = K >> 4;
    const int n_kb       = K >> 7;
    const int k_q_stride = K >> 2;
    const int total_k64  = n_kb * 2;

    union SharedMem {
        struct {
            alignas(16) uint32_t raw[16][K32_WORDS];   // 1-stage per-warp private raw buffer!
            alignas(16) uint32_t a[2][128][A_STRIDE];  // 2-stage activations
            alignas(16) uint4    w[2][2][8][32];       // 2-stage decoded weights
            float                asc[128];             // Coalesced SMEM A_scale!
        } pipe;
        float z[32][132];
    };
    __shared__ SharedMem smem;

    const int my_nt = (bn << 3) + dw_n;
    const uint32_t* my_tile_row = streams + (static_cast<int64_t>(my_nt) * k_tiles + (dw_k << 1)) * W_WORDS;

    const int a_row  = tid >> 2;
    const int a_q4   = (tid & 3) << 2;
    const int a_glob_m = m_block + a_row;
    const bool a_valid = (a_glob_m < M);
    const uint32_t* a_row_ptr = A_q + static_cast<int64_t>(a_glob_m) * k_q_stride + a_q4;

    auto issue_k64 = [&](int k64, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(k64 << 2) * W_WORDS;
        if (lane < K32_V4) {
            cp_async_cg_l2_256(&smem.pipe.raw[warp_id][lane << 2], wsrc + (lane << 2));
        }
        if (a_valid) {
            cp_async_cg_l2_256(&smem.pipe.a[st][a_row][a_q4], a_row_ptr + (k64 << 4));
        } else {
            *reinterpret_cast<uint4*>(&smem.pipe.a[st][a_row][a_q4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_commit();
    };

    // Prologue: load & decode k64=0 into w[0], prefetch k64=1 into raw/a[1], single sync!
    issue_k64(0, 0);
    cp_async_wait<0>();
    __syncwarp();
    {
        uint32_t a0, a1, a2, a3;
        fitq_decode_optc_s8<CODE>(smem.pipe.raw[warp_id],           g, c, a0, a1);
        fitq_decode_optc_s8<CODE>(smem.pipe.raw[warp_id] + W_WORDS, g, c, a2, a3);
        smem.pipe.w[0][dw_k][dw_n][lane] = make_uint4(a0, a1, a2, a3);
    }
    if (total_k64 > 1) {
        issue_k64(1, 1);
    }
    __syncthreads();

    float acc[2][4][4];
    int32_t d[2][4][4];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
            d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
        }
    }

    const int m_warp_off = wm << 5;
    const int n_warp_tile0 = wn << 1;

    // Main loop: 1 __syncthreads() per K64, FULL 16-MMA cp.async latency hiding, SMEM A_scale!
    for (int k64 = 0; k64 < total_k64; ++k64) {
        const int st  = k64 & 1;
        const int nxt = st ^ 1;

        // Full 16 MMAs/warp while k64+1 cp.async is in flight!
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k_off = kk << 3;
            const uint4 wa0 = smem.pipe.w[st][kk][n_warp_tile0][lane];
            const uint4 wa1 = smem.pipe.w[st][kk][n_warp_tile0 + 1][lane];
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int rm = m_warp_off + (nm << 3) + g;
                uint32_t b0 = smem.pipe.a[st][rm][k_off + c];
                uint32_t b1 = smem.pipe.a[st][rm][k_off + c + 4];
                mma_m16n8k32_s8(d[0][nm][0], d[0][nm][1], d[0][nm][2], d[0][nm][3],
                                wa0.x, wa0.y, wa0.z, wa0.w, b0, b1);
                mma_m16n8k32_s8(d[1][nm][0], d[1][nm][1], d[1][nm][2], d[1][nm][3],
                                wa1.x, wa1.y, wa1.z, wa1.w, b0, b1);
            }
        }

        if ((k64 & 1) == 0) {
            // Preload A_scale for this K128 block into SMEM (ready after the single __syncthreads() for odd k64!)
            if (tid < 128) {
                int gm = m_block + tid;
                smem.pipe.asc[tid] = (gm < M) ? A_scale[static_cast<int64_t>(gm) * n_kb + (k64 >> 1)] : 0.0f;
            }
        } else {
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int lm0 = m_warp_off + (nm << 3) + (c << 1);
                float sc0 = smem.pipe.asc[lm0];
                float sc1 = smem.pipe.asc[lm0 + 1];
                #pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    acc[nn][nm][0] = fmaf(static_cast<float>(d[nn][nm][0]), sc0, acc[nn][nm][0]);
                    acc[nn][nm][1] = fmaf(static_cast<float>(d[nn][nm][1]), sc1, acc[nn][nm][1]);
                    acc[nn][nm][2] = fmaf(static_cast<float>(d[nn][nm][2]), sc0, acc[nn][nm][2]);
                    acc[nn][nm][3] = fmaf(static_cast<float>(d[nn][nm][3]), sc1, acc[nn][nm][3]);
                    d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
                }
            }
        }

        if (k64 + 1 < total_k64) {
            cp_async_wait<0>();
            __syncwarp();
            uint32_t da0, da1, da2, da3;
            fitq_decode_optc_s8<CODE>(smem.pipe.raw[warp_id],           g, c, da0, da1);
            fitq_decode_optc_s8<CODE>(smem.pipe.raw[warp_id] + W_WORDS, g, c, da2, da3);
            smem.pipe.w[nxt][dw_k][dw_n][lane] = make_uint4(da0, da1, da2, da3);
        }
        __syncthreads();
        if (k64 + 2 < total_k64) {
            issue_k64(k64 + 2, st);
        }
    }

    float sr[2][2];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        int r0 = n_block + ((n_warp_tile0 + nn) << 4) + (g << 1);
        sr[nn][0] = s_row[r0];
        sr[nn][1] = s_row[r0 + 1];
    }
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) {
        int m0 = m_block + m_warp_off + (nm << 3) + (c << 1);
        int m1 = m0 + 1;
        float s0 = 0.0f, s1 = 0.0f;
        if constexpr (CODE == 2) {
            s0 = (m0 < M) ? A_sum[m0] : 0.0f;
            s1 = (m1 < M) ? A_sum[m1] : 0.0f;
        }
        #pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            if constexpr (CODE == 2) {
                acc[nn][nm][0] = fmaf(13.5f, s0, acc[nn][nm][0]);
                acc[nn][nm][1] = fmaf(13.5f, s1, acc[nn][nm][1]);
                acc[nn][nm][2] = fmaf(13.5f, s0, acc[nn][nm][2]);
                acc[nn][nm][3] = fmaf(13.5f, s1, acc[nn][nm][3]);
            }
            acc[nn][nm][0] *= sr[nn][0];
            acc[nn][nm][1] *= sr[nn][0];
            acc[nn][nm][2] *= sr[nn][1];
            acc[nn][nm][3] *= sr[nn][1];
        }
    }

    if constexpr (ROT_OUT) {
        const uint32_t sw = (sign_out != nullptr) ? sign_out[(bn << 2) + (lane >> 3)] : 0u;
        const int bit0 = (lane & 7) << 2;
        const int col4 = lane << 2;

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            __syncthreads();
            if (wm == pass) {
                #pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    int lr0 = ((n_warp_tile0 + nn) << 4) + (g << 1);
                    #pragma unroll
                    for (int nm = 0; nm < 4; ++nm) {
                        int lm0 = (nm << 3) + (c << 1);
                        smem.z[lm0][lr0]     = acc[nn][nm][0];
                        smem.z[lm0][lr0 + 1] = acc[nn][nm][2];
                        smem.z[lm0 + 1][lr0]     = acc[nn][nm][1];
                        smem.z[lm0 + 1][lr0 + 1] = acc[nn][nm][3];
                    }
                }
            }
            __syncthreads();

            const int m_pass_base = m_block + (pass << 5);
            for (int lm = warp_id; lm < 32; lm += 16) {
                int gm = m_pass_base + lm;
                if (gm >= M) continue;
                float4 z4 = *reinterpret_cast<const float4*>(&smem.z[lm][col4]);
                float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
                wht128_warp(v0, v1, v2, v3);
                if (sign_out != nullptr) apply_signs4(v0, v1, v2, v3, sw, bit0);
                __nv_bfloat16* yp = Y_out + static_cast<int64_t>(gm) * N + n_block + col4;
                if constexpr (ACCUM_Y) {
                    uint2 old_u = *reinterpret_cast<const uint2*>(yp);
                    float2 o01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old_u.x));
                    float2 o23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old_u.y));
                    v0 += o01.x; v1 += o01.y; v2 += o23.x; v3 += o23.y;
                }
                __nv_bfloat162 r01 = __floats2bfloat162_rn(v0, v1);
                __nv_bfloat162 r23 = __floats2bfloat162_rn(v2, v3);
                uint2 out_u2;
                out_u2.x = *reinterpret_cast<const uint32_t*>(&r01);
                out_u2.y = *reinterpret_cast<const uint32_t*>(&r23);
                *reinterpret_cast<uint2*>(yp) = out_u2;
            }
        }
    } else {
        #pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            int r0 = n_block + ((n_warp_tile0 + nn) << 4) + (g << 1);
            int r1 = r0 + 1;
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int m0 = m_block + m_warp_off + (nm << 3) + (c << 1);
                int m1 = m0 + 1;
                if (m0 < M) {
                    __nv_bfloat16* p0 = Y_out + static_cast<int64_t>(m0) * N + r0;
                    __nv_bfloat16* p1 = Y_out + static_cast<int64_t>(m0) * N + r1;
                    *p0 = __float2bfloat16_rn(ACCUM_Y ? (__bfloat162float(*p0) + acc[nn][nm][0]) : acc[nn][nm][0]);
                    *p1 = __float2bfloat16_rn(ACCUM_Y ? (__bfloat162float(*p1) + acc[nn][nm][2]) : acc[nn][nm][2]);
                }
                if (m1 < M) {
                    __nv_bfloat16* p0 = Y_out + static_cast<int64_t>(m1) * N + r0;
                    __nv_bfloat16* p1 = Y_out + static_cast<int64_t>(m1) * N + r1;
                    *p0 = __float2bfloat16_rn(ACCUM_Y ? (__bfloat162float(*p0) + acc[nn][nm][1]) : acc[nn][nm][1]);
                    *p1 = __float2bfloat16_rn(ACCUM_Y ? (__bfloat162float(*p1) + acc[nn][nm][3]) : acc[nn][nm][3]);
                }
            }
        }
    }
}

// Prefill Fused FFN W1: M128xN128xK64 -> WHT-128 + w1_sign_out -> clamped_relu2 -> w2_sign_in + WHT-128 -> INT8 A8!
// Eliminates clamped_relu2 + intermediate rot_quant_a8 launches and ~3.9 GB BF16 ffn_inter DRAM roundtrip per 4K chunk!
template <int CODE>
__global__ void __launch_bounds__(512, 1) fitq_a8_imma_prefill_relu2_a8_kernel(
    const uint32_t* __restrict__ A_q,
    const float* __restrict__ A_scale,
    const float* __restrict__ A_sum,
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ w1_sign_out,
    const uint32_t* __restrict__ w2_sign_in,
    uint32_t* __restrict__ out_a8_q,        // [M, N/4]
    float* __restrict__ out_a8_scale,       // [M, N/128]
    float* __restrict__ out_a8_sum,         // [M] (pre-zeroed by preceding rot_quant_a8!)
    int M, int N, int K, float clamp_scale)
{
    constexpr int W_WORDS   = code_words<CODE>();
    constexpr int K32_WORDS = 2 * W_WORDS;
    constexpr int K32_V4    = K32_WORDS / 4;
    constexpr int A_STRIDE  = 20;

    const int num_m_tiles = (M + 127) >> 7;
    const int num_n_tiles = N >> 7;
    const int linear_id   = blockIdx.x;
    int bm, bn;
    if (M >= 1024 && N >= 2048) {
        const int group_m       = 8;
        const int tiles_per_grp = group_m * num_n_tiles;
        const int grp_id        = linear_id / tiles_per_grp;
        const int first_m       = grp_id * group_m;
        const int rem_m         = num_m_tiles - first_m;
        const int width_m       = (rem_m < group_m) ? rem_m : group_m;
        const int in_grp        = linear_id - grp_id * tiles_per_grp;
        bm                      = first_m + (in_grp % width_m);
        bn                      = in_grp / width_m;
    } else {
        const int group_n       = 8;
        const int tiles_per_grp = group_n * num_m_tiles;
        const int grp_id        = linear_id / tiles_per_grp;
        const int first_n       = grp_id * group_n;
        const int rem_n         = num_n_tiles - first_n;
        const int width_n       = (rem_n < group_n) ? rem_n : group_n;
        const int in_grp        = linear_id - grp_id * tiles_per_grp;
        bn                      = first_n + (in_grp % width_n);
        bm                      = in_grp / width_n;
    }
    if (bn >= num_n_tiles || bm >= num_m_tiles) return;

    const int m_block = bm << 7;
    const int n_block = bn << 7;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int dw_n = warp_id & 7;
    const int dw_k = warp_id >> 3;
    const int wm   = warp_id >> 2;
    const int wn   = warp_id & 3;

    const int k_tiles    = K >> 4;
    const int n_kb       = K >> 7;
    const int k_q_stride = K >> 2;
    const int total_k64  = n_kb * 2;

    union SharedMem {
        struct {
            alignas(16) uint32_t raw[16][K32_WORDS];   // 1-stage per-warp private raw buffer!
            alignas(16) uint32_t a[2][128][A_STRIDE];  // 2-stage activations
            alignas(16) uint4    w[2][2][8][32];       // 2-stage decoded weights
            float                asc[128];             // Coalesced SMEM A_scale!
        } pipe;
        float z[32][132];
    };
    __shared__ SharedMem smem;

    const int my_nt = (bn << 3) + dw_n;
    const uint32_t* my_tile_row = streams + (static_cast<int64_t>(my_nt) * k_tiles + (dw_k << 1)) * W_WORDS;

    const int a_row  = tid >> 2;
    const int a_q4   = (tid & 3) << 2;
    const int a_glob_m = m_block + a_row;
    const bool a_valid = (a_glob_m < M);
    const uint32_t* a_row_ptr = A_q + static_cast<int64_t>(a_glob_m) * k_q_stride + a_q4;

    auto issue_k64 = [&](int k64, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(k64 << 2) * W_WORDS;
        if (lane < K32_V4) {
            cp_async_cg_l2_256(&smem.pipe.raw[warp_id][lane << 2], wsrc + (lane << 2));
        }
        if (a_valid) {
            cp_async_cg_l2_256(&smem.pipe.a[st][a_row][a_q4], a_row_ptr + (k64 << 4));
        } else {
            *reinterpret_cast<uint4*>(&smem.pipe.a[st][a_row][a_q4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_commit();
    };

    // Prologue: load & decode k64=0 into w[0], prefetch k64=1 into raw/a[1], single sync!
    issue_k64(0, 0);
    cp_async_wait<0>();
    __syncwarp();
    {
        uint32_t a0, a1, a2, a3;
        fitq_decode_optc_s8<CODE>(smem.pipe.raw[warp_id],           g, c, a0, a1);
        fitq_decode_optc_s8<CODE>(smem.pipe.raw[warp_id] + W_WORDS, g, c, a2, a3);
        smem.pipe.w[0][dw_k][dw_n][lane] = make_uint4(a0, a1, a2, a3);
    }
    if (total_k64 > 1) {
        issue_k64(1, 1);
    }
    __syncthreads();

    float acc[2][4][4];
    int32_t d[2][4][4];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
            d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
        }
    }

    const int m_warp_off = wm << 5;
    const int n_warp_tile0 = wn << 1;

    // Main loop: 1 __syncthreads() per K64, FULL 16-MMA cp.async latency hiding, SMEM A_scale!
    for (int k64 = 0; k64 < total_k64; ++k64) {
        const int st  = k64 & 1;
        const int nxt = st ^ 1;

        // Full 16 MMAs/warp while k64+1 cp.async is in flight!
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k_off = kk << 3;
            const uint4 wa0 = smem.pipe.w[st][kk][n_warp_tile0][lane];
            const uint4 wa1 = smem.pipe.w[st][kk][n_warp_tile0 + 1][lane];
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int rm = m_warp_off + (nm << 3) + g;
                uint32_t b0 = smem.pipe.a[st][rm][k_off + c];
                uint32_t b1 = smem.pipe.a[st][rm][k_off + c + 4];
                mma_m16n8k32_s8(d[0][nm][0], d[0][nm][1], d[0][nm][2], d[0][nm][3],
                                wa0.x, wa0.y, wa0.z, wa0.w, b0, b1);
                mma_m16n8k32_s8(d[1][nm][0], d[1][nm][1], d[1][nm][2], d[1][nm][3],
                                wa1.x, wa1.y, wa1.z, wa1.w, b0, b1);
            }
        }

        if ((k64 & 1) == 0) {
            // Preload A_scale for this K128 block into SMEM (ready after the single __syncthreads() for odd k64!)
            if (tid < 128) {
                int gm = m_block + tid;
                smem.pipe.asc[tid] = (gm < M) ? A_scale[static_cast<int64_t>(gm) * n_kb + (k64 >> 1)] : 0.0f;
            }
        } else {
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int lm0 = m_warp_off + (nm << 3) + (c << 1);
                float sc0 = smem.pipe.asc[lm0];
                float sc1 = smem.pipe.asc[lm0 + 1];
                #pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    acc[nn][nm][0] = fmaf(static_cast<float>(d[nn][nm][0]), sc0, acc[nn][nm][0]);
                    acc[nn][nm][1] = fmaf(static_cast<float>(d[nn][nm][1]), sc1, acc[nn][nm][1]);
                    acc[nn][nm][2] = fmaf(static_cast<float>(d[nn][nm][2]), sc0, acc[nn][nm][2]);
                    acc[nn][nm][3] = fmaf(static_cast<float>(d[nn][nm][3]), sc1, acc[nn][nm][3]);
                    d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
                }
            }
        }

        if (k64 + 1 < total_k64) {
            cp_async_wait<0>();
            __syncwarp();
            uint32_t da0, da1, da2, da3;
            fitq_decode_optc_s8<CODE>(smem.pipe.raw[warp_id],           g, c, da0, da1);
            fitq_decode_optc_s8<CODE>(smem.pipe.raw[warp_id] + W_WORDS, g, c, da2, da3);
            smem.pipe.w[nxt][dw_k][dw_n][lane] = make_uint4(da0, da1, da2, da3);
        }
        __syncthreads();
        if (k64 + 2 < total_k64) {
            issue_k64(k64 + 2, st);
        }
    }

    float sr[2][2];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        int r0 = n_block + ((n_warp_tile0 + nn) << 4) + (g << 1);
        sr[nn][0] = s_row[r0];
        sr[nn][1] = s_row[r0 + 1];
    }
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) {
        int m0 = m_block + m_warp_off + (nm << 3) + (c << 1);
        int m1 = m0 + 1;
        float s0 = 0.0f, s1 = 0.0f;
        if constexpr (CODE == 2) {
            s0 = (m0 < M) ? A_sum[m0] : 0.0f;
            s1 = (m1 < M) ? A_sum[m1] : 0.0f;
        }
        #pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            if constexpr (CODE == 2) {
                acc[nn][nm][0] = fmaf(13.5f, s0, acc[nn][nm][0]);
                acc[nn][nm][1] = fmaf(13.5f, s1, acc[nn][nm][1]);
                acc[nn][nm][2] = fmaf(13.5f, s0, acc[nn][nm][2]);
                acc[nn][nm][3] = fmaf(13.5f, s1, acc[nn][nm][3]);
            }
            acc[nn][nm][0] *= sr[nn][0];
            acc[nn][nm][1] *= sr[nn][0];
            acc[nn][nm][2] *= sr[nn][1];
            acc[nn][nm][3] *= sr[nn][1];
        }
    }

    const uint32_t sw_out = (w1_sign_out != nullptr) ? w1_sign_out[(bn << 2) + (lane >> 3)] : 0u;
    const uint32_t sw_in2 = (w2_sign_in  != nullptr) ? w2_sign_in[(bn << 2) + (lane >> 3)]  : 0u;
    const int bit0 = (lane & 7) << 2;
    const int col4 = lane << 2;
    const int n_q_stride = N >> 2;
    const int n_out_kb   = N >> 7;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int m_pass_base = m_block + (pass << 5);
        if (m_pass_base >= M) break;
        __syncthreads();
        if (wm == pass) {
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                int lr0 = ((n_warp_tile0 + nn) << 4) + (g << 1);
                #pragma unroll
                for (int nm = 0; nm < 4; ++nm) {
                    int lm0 = (nm << 3) + (c << 1);
                    smem.z[lm0][lr0]         = acc[nn][nm][0];
                    smem.z[lm0][lr0 + 1]     = acc[nn][nm][2];
                    smem.z[lm0 + 1][lr0]     = acc[nn][nm][1];
                    smem.z[lm0 + 1][lr0 + 1] = acc[nn][nm][3];
                }
            }
        }
        __syncthreads();

        for (int lm = warp_id; lm < 32; lm += 16) {
            int gm = m_pass_base + lm;
            if (gm >= M) continue;
            float4 z4 = *reinterpret_cast<const float4*>(&smem.z[lm][col4]);
            float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
            wht128_warp(v0, v1, v2, v3);
            if (w1_sign_out != nullptr) apply_signs4(v0, v1, v2, v3, sw_out, bit0);
            v0 = clamped_relu2(v0, clamp_scale);
            v1 = clamped_relu2(v1, clamp_scale);
            v2 = clamped_relu2(v2, clamp_scale);
            v3 = clamped_relu2(v3, clamp_scale);
            if (w2_sign_in != nullptr) apply_signs4(v0, v1, v2, v3, sw_in2, bit0);
            wht128_warp(v0, v1, v2, v3);
            float sc = 0.0f;
            int32_t bsum = 0;
            uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
            out_a8_q[static_cast<int64_t>(gm) * n_q_stride + (bn << 5) + lane] = packed;
            if (lane == 0) {
                out_a8_scale[static_cast<int64_t>(gm) * n_out_kb + bn] = sc;
                if (out_a8_sum != nullptr) atomicAdd(out_a8_sum + gm, sc * static_cast<float>(bsum));
            }
        }
    }
}

// ============================================================================
// 2C. Round 11 Bet #3: Exact Pre-Expanded Option-C INT8 K128 Prefill GEMM
//     - Weight-only expansion: packed FITQ2 [N/16, K/16, W] -> exact Option-C
//       uint4 tiles [N/128, K/64, 512] (= N*K bytes, 0 padding, 0 ULP vs packed!)
//     - K128 prefill kernel: M128 x N128 x K128, 70,656 B dynamic SMEM (opt-in
//       on GB10 99 KiB), 1 __syncthreads() per 32 MMAs/warp, ZERO decode ALU!
// ============================================================================
template <int CODE>
__global__ void __launch_bounds__(512, 1) fitq_expand_optc_s8_kernel(
    const uint32_t* __restrict__ streams, // [N/16, K/16, W_WORDS]
    uint4* __restrict__ dst_optc,         // [N/128, K/64, 512]
    int N, int K)
{
    constexpr int W_WORDS   = code_words<CODE>();
    constexpr int K32_WORDS = 2 * W_WORDS;
    constexpr int K32_V4    = K32_WORDS / 4;

    const int k64     = blockIdx.x; // 0 .. K/64 - 1
    const int bn      = blockIdx.y; // 0 .. N/128 - 1
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..15
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;
    const int dw_n    = warp_id & 7;
    const int dw_k    = warp_id >> 3;

    const int k_tiles = K >> 4;
    const int my_nt   = (bn << 3) + dw_n;
    const uint32_t* wsrc = streams
        + (static_cast<int64_t>(my_nt) * k_tiles + (k64 << 2) + (dw_k << 1)) * W_WORDS;

    __shared__ alignas(16) uint32_t s_raw[16][K32_WORDS];
    if (lane < K32_V4) {
        *reinterpret_cast<uint4*>(&s_raw[warp_id][lane << 2]) =
            *reinterpret_cast<const uint4*>(wsrc + (lane << 2));
    }
    __syncwarp();

    uint32_t a0, a1, a2, a3;
    fitq_decode_optc_s8<CODE>(s_raw[warp_id],           g, c, a0, a1);
    fitq_decode_optc_s8<CODE>(s_raw[warp_id] + W_WORDS, g, c, a2, a3);

    const int total_k64 = K >> 6;
    const int64_t out_tile = static_cast<int64_t>(bn) * total_k64 + k64;
    dst_optc[(out_tile << 9) + tid] = make_uint4(a0, a1, a2, a3);
}

template <int CODE>
__global__ void __launch_bounds__(512, 1) fitq_expand_optc_s8_kslice_kernel(
    const uint32_t* __restrict__ streams, // [N/16, K_full/16, W_WORDS]
    uint4* __restrict__ dst_optc,         // [N/128, k64_cnt, 512]
    int N, int K_full, int k64_off, int k64_cnt)
{
    constexpr int W_WORDS   = code_words<CODE>();
    constexpr int K32_WORDS = 2 * W_WORDS;
    constexpr int K32_V4    = K32_WORDS / 4;

    const int k64_loc = blockIdx.x; // 0 .. k64_cnt - 1
    const int bn      = blockIdx.y; // 0 .. N/128 - 1
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;
    const int dw_n    = warp_id & 7;
    const int dw_k    = warp_id >> 3;

    const int k_tiles = K_full >> 4;
    const int my_nt   = (bn << 3) + dw_n;
    const uint32_t* wsrc = streams
        + (static_cast<int64_t>(my_nt) * k_tiles + ((k64_off + k64_loc) << 2) + (dw_k << 1)) * W_WORDS;

    __shared__ alignas(16) uint32_t s_raw[16][K32_WORDS];
    if (lane < K32_V4) {
        *reinterpret_cast<uint4*>(&s_raw[warp_id][lane << 2]) =
            *reinterpret_cast<const uint4*>(wsrc + (lane << 2));
    }
    __syncwarp();

    uint32_t a0, a1, a2, a3;
    fitq_decode_optc_s8<CODE>(s_raw[warp_id],           g, c, a0, a1);
    fitq_decode_optc_s8<CODE>(s_raw[warp_id] + W_WORDS, g, c, a2, a3);

    const int64_t out_tile = static_cast<int64_t>(bn) * k64_cnt + k64_loc;
    dst_optc[(out_tile << 9) + tid] = make_uint4(a0, a1, a2, a3);
}

struct OptcK128Smem {
    union {
        struct {
            alignas(16) uint32_t a[2][128][36];  // 36,864 B (K128=32 uint32s + 4 pad -> 16B aligned, 0 bank conflict!)
            alignas(16) uint4    w[2][4][8][32]; // 32,768 B (2 stages x 4 K32 x 8 N16 x 32 lanes)
            alignas(16) float    asc[2][128];    //  1,024 B -> Total = 70,656 B (69.0 KiB <= 99 KiB GB10 opt-in!)
        } pipe;
        float z[32][132];                        // 16,896 B
    };
};

template <int CODE, bool ROT_OUT, bool ACCUM_Y>
__global__ void __launch_bounds__(512, 1) fitq_a8_imma_prefill_optc_k128_kernel(
    const uint32_t* __restrict__ A_q,       // [M, K/4]
    const float* __restrict__ A_scale,      // [M, K/128]
    const float* __restrict__ A_sum,        // [M] (used iff CODE == 2)
    const uint4* __restrict__ W_optc,       // [N/128, K/64, 512]
    const float* __restrict__ s_row,        // [N]
    const uint32_t* __restrict__ sign_out,  // [N/32] (used iff ROT_OUT)
    __nv_bfloat16* __restrict__ Y_out,      // [M, N]
    int M, int N, int K)
{
    const int num_m_tiles = (M + 127) >> 7;
    const int num_n_tiles = N >> 7;
    const int linear_id   = blockIdx.x;
    int bm, bn;
    if (M >= 1024 && N >= 2048) {
        const int group_m       = 8;
        const int tiles_per_grp = group_m * num_n_tiles;
        const int grp_id        = linear_id / tiles_per_grp;
        const int first_m       = grp_id * group_m;
        const int rem_m         = num_m_tiles - first_m;
        const int width_m       = (rem_m < group_m) ? rem_m : group_m;
        const int in_grp        = linear_id - grp_id * tiles_per_grp;
        bm                      = first_m + (in_grp % width_m);
        bn                      = in_grp / width_m;
    } else {
        const int group_n       = 8;
        const int tiles_per_grp = group_n * num_m_tiles;
        const int grp_id        = linear_id / tiles_per_grp;
        const int first_n       = grp_id * group_n;
        const int rem_n         = num_n_tiles - first_n;
        const int width_n       = (rem_n < group_n) ? rem_n : group_n;
        const int in_grp        = linear_id - grp_id * tiles_per_grp;
        bn                      = first_n + (in_grp % width_n);
        bm                      = in_grp / width_n;
    }
    if (bn >= num_n_tiles || bm >= num_m_tiles) return;

    const int m_block = bm << 7;
    const int n_block = bn << 7;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int dw_n = warp_id & 7;
    const int dw_k = warp_id >> 3; // 0..1
    const int wm   = warp_id >> 2; // 0..3
    const int wn   = warp_id & 3;  // 0..3

    const int n_kb       = K >> 7;
    const int total_k64  = K >> 6;
    const int k_q_stride = K >> 2;

    extern __shared__ uint8_t smem_raw[];
    OptcK128Smem& smem = *reinterpret_cast<OptcK128Smem*>(smem_raw);

    const uint4* w_bn_base = W_optc + (static_cast<int64_t>(bn) * total_k64 << 9) + tid;
    const int a_row        = tid >> 2;       // 0..127
    const int a_q4         = (tid & 3) << 2; // 0, 4, 8, 12
    const int a_glob_m     = m_block + a_row;
    const bool a_valid     = (a_glob_m < M);
    const uint32_t* a_row_ptr = A_q + static_cast<int64_t>(a_glob_m) * k_q_stride + a_q4;
    const bool asc_valid   = (tid < 128) && (m_block + tid < M);
    const float* asc_ptr   = A_scale + static_cast<int64_t>(m_block + tid) * n_kb;

    auto issue_k128 = [&](int kb, int st) {
        const uint4* wsrc = w_bn_base + (static_cast<int64_t>(kb) << 10); // 1024 uint4s = 16 KiB per K128
        cp_async_cg_l2_256(&smem.pipe.w[st][dw_k][dw_n][lane],     wsrc);
        cp_async_cg_l2_256(&smem.pipe.w[st][dw_k + 2][dw_n][lane], wsrc + 512);
        if (a_valid) {
            const uint32_t* ap = a_row_ptr + (kb << 5);
            cp_async_cg_l2_256(&smem.pipe.a[st][a_row][a_q4],      ap);
            cp_async_cg_l2_256(&smem.pipe.a[st][a_row][a_q4 + 16], ap + 16);
        } else {
            *reinterpret_cast<uint4*>(&smem.pipe.a[st][a_row][a_q4])      = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.pipe.a[st][a_row][a_q4 + 16]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 128) {
            smem.pipe.asc[st][tid] = asc_valid ? asc_ptr[kb] : 0.0f;
        }
        cp_async_commit();
    };

    issue_k128(0, 0);
    if (n_kb > 1) {
        issue_k128(1, 1);
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    float acc[2][4][4];
    int32_t d[2][4][4];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
            d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
        }
    }

    const int m_warp_off = wm << 5;
    const int n_warp_tile0 = wn << 1;

    for (int kb = 0; kb < n_kb; ++kb) {
        const int st = kb & 1;

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int k_off = kk << 3;
            const uint4 wa0 = smem.pipe.w[st][kk][n_warp_tile0][lane];
            const uint4 wa1 = smem.pipe.w[st][kk][n_warp_tile0 + 1][lane];
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int rm = m_warp_off + (nm << 3) + g;
                uint32_t b0 = smem.pipe.a[st][rm][k_off + c];
                uint32_t b1 = smem.pipe.a[st][rm][k_off + c + 4];
                mma_m16n8k32_s8(d[0][nm][0], d[0][nm][1], d[0][nm][2], d[0][nm][3],
                                wa0.x, wa0.y, wa0.z, wa0.w, b0, b1);
                mma_m16n8k32_s8(d[1][nm][0], d[1][nm][1], d[1][nm][2], d[1][nm][3],
                                wa1.x, wa1.y, wa1.z, wa1.w, b0, b1);
            }
        }

        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            int lm0 = m_warp_off + (nm << 3) + (c << 1);
            float sc0 = smem.pipe.asc[st][lm0];
            float sc1 = smem.pipe.asc[st][lm0 + 1];
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                acc[nn][nm][0] = fmaf(static_cast<float>(d[nn][nm][0]), sc0, acc[nn][nm][0]);
                acc[nn][nm][1] = fmaf(static_cast<float>(d[nn][nm][1]), sc1, acc[nn][nm][1]);
                acc[nn][nm][2] = fmaf(static_cast<float>(d[nn][nm][2]), sc0, acc[nn][nm][2]);
                acc[nn][nm][3] = fmaf(static_cast<float>(d[nn][nm][3]), sc1, acc[nn][nm][3]);
                d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
            }
        }

        if (kb + 1 < n_kb) {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (kb + 2 < n_kb) {
            issue_k128(kb + 2, st);
        }
    }

    float sr[2][2];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        int r0 = n_block + ((n_warp_tile0 + nn) << 4) + (g << 1);
        sr[nn][0] = s_row[r0];
        sr[nn][1] = s_row[r0 + 1];
    }
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) {
        int m0 = m_block + m_warp_off + (nm << 3) + (c << 1);
        int m1 = m0 + 1;
        float s0 = 0.0f, s1 = 0.0f;
        if constexpr (CODE == 2) {
            s0 = (m0 < M) ? A_sum[m0] : 0.0f;
            s1 = (m1 < M) ? A_sum[m1] : 0.0f;
        }
        #pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            if constexpr (CODE == 2) {
                acc[nn][nm][0] = fmaf(13.5f, s0, acc[nn][nm][0]);
                acc[nn][nm][1] = fmaf(13.5f, s1, acc[nn][nm][1]);
                acc[nn][nm][2] = fmaf(13.5f, s0, acc[nn][nm][2]);
                acc[nn][nm][3] = fmaf(13.5f, s1, acc[nn][nm][3]);
            }
            acc[nn][nm][0] *= sr[nn][0];
            acc[nn][nm][1] *= sr[nn][0];
            acc[nn][nm][2] *= sr[nn][1];
            acc[nn][nm][3] *= sr[nn][1];
        }
    }

    if constexpr (ROT_OUT) {
        const uint32_t sw = (sign_out != nullptr) ? sign_out[(bn << 2) + (lane >> 3)] : 0u;
        const int bit0 = (lane & 7) << 2;
        const int col4 = lane << 2;

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int m_pass_base = m_block + (pass << 5);
            if (m_pass_base >= M) break;
            __syncthreads();
            if (wm == pass) {
                #pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    int lr0 = ((n_warp_tile0 + nn) << 4) + (g << 1);
                    #pragma unroll
                    for (int nm = 0; nm < 4; ++nm) {
                        int lm0 = (nm << 3) + (c << 1);
                        smem.z[lm0][lr0]         = acc[nn][nm][0];
                        smem.z[lm0][lr0 + 1]     = acc[nn][nm][2];
                        smem.z[lm0 + 1][lr0]     = acc[nn][nm][1];
                        smem.z[lm0 + 1][lr0 + 1] = acc[nn][nm][3];
                    }
                }
            }
            __syncthreads();

            for (int lm = warp_id; lm < 32; lm += 16) {
                int gm = m_pass_base + lm;
                if (gm >= M) continue;
                float4 z4 = *reinterpret_cast<const float4*>(&smem.z[lm][col4]);
                float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
                wht128_warp(v0, v1, v2, v3);
                if (sign_out != nullptr) apply_signs4(v0, v1, v2, v3, sw, bit0);
                __nv_bfloat16* yp = Y_out + static_cast<int64_t>(gm) * N + n_block + col4;
                if constexpr (ACCUM_Y) {
                    uint2 old_u = *reinterpret_cast<const uint2*>(yp);
                    float2 o01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old_u.x));
                    float2 o23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old_u.y));
                    v0 += o01.x; v1 += o01.y; v2 += o23.x; v3 += o23.y;
                }
                __nv_bfloat162 r01 = __floats2bfloat162_rn(v0, v1);
                __nv_bfloat162 r23 = __floats2bfloat162_rn(v2, v3);
                uint2 out_u2;
                out_u2.x = *reinterpret_cast<const uint32_t*>(&r01);
                out_u2.y = *reinterpret_cast<const uint32_t*>(&r23);
                *reinterpret_cast<uint2*>(yp) = out_u2;
            }
        }
    } else {
        #pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            int r0 = n_block + ((n_warp_tile0 + nn) << 4) + (g << 1);
            int r1 = r0 + 1;
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int m0 = m_block + m_warp_off + (nm << 3) + (c << 1);
                int m1 = m0 + 1;
                if (m0 < M) {
                    __nv_bfloat16* p0 = Y_out + static_cast<int64_t>(m0) * N + r0;
                    __nv_bfloat16* p1 = Y_out + static_cast<int64_t>(m0) * N + r1;
                    *p0 = __float2bfloat16_rn(ACCUM_Y ? (__bfloat162float(*p0) + acc[nn][nm][0]) : acc[nn][nm][0]);
                    *p1 = __float2bfloat16_rn(ACCUM_Y ? (__bfloat162float(*p1) + acc[nn][nm][2]) : acc[nn][nm][2]);
                }
                if (m1 < M) {
                    __nv_bfloat16* p0 = Y_out + static_cast<int64_t>(m1) * N + r0;
                    __nv_bfloat16* p1 = Y_out + static_cast<int64_t>(m1) * N + r1;
                    *p0 = __float2bfloat16_rn(ACCUM_Y ? (__bfloat162float(*p0) + acc[nn][nm][1]) : acc[nn][nm][1]);
                    *p1 = __float2bfloat16_rn(ACCUM_Y ? (__bfloat162float(*p1) + acc[nn][nm][3]) : acc[nn][nm][3]);
                }
            }
        }
    }
}

template <int CODE>
__global__ void __launch_bounds__(512, 1) fitq_a8_imma_prefill_optc_k128_relu2_a8_kernel(
    const uint32_t* __restrict__ A_q,
    const float* __restrict__ A_scale,
    const float* __restrict__ A_sum,
    const uint4* __restrict__ W_optc,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ w1_sign_out,
    const uint32_t* __restrict__ w2_sign_in,
    uint32_t* __restrict__ out_a8_q,
    float* __restrict__ out_a8_scale,
    float* __restrict__ out_a8_sum,
    int M, int N, int K, float clamp_scale)
{
    const int num_m_tiles = (M + 127) >> 7;
    const int num_n_tiles = N >> 7;
    const int linear_id   = blockIdx.x;
    int bm, bn;
    if (M >= 1024 && N >= 2048) {
        const int group_m       = 8;
        const int tiles_per_grp = group_m * num_n_tiles;
        const int grp_id        = linear_id / tiles_per_grp;
        const int first_m       = grp_id * group_m;
        const int rem_m         = num_m_tiles - first_m;
        const int width_m       = (rem_m < group_m) ? rem_m : group_m;
        const int in_grp        = linear_id - grp_id * tiles_per_grp;
        bm                      = first_m + (in_grp % width_m);
        bn                      = in_grp / width_m;
    } else {
        const int group_n       = 8;
        const int tiles_per_grp = group_n * num_m_tiles;
        const int grp_id        = linear_id / tiles_per_grp;
        const int first_n       = grp_id * group_n;
        const int rem_n         = num_n_tiles - first_n;
        const int width_n       = (rem_n < group_n) ? rem_n : group_n;
        const int in_grp        = linear_id - grp_id * tiles_per_grp;
        bn                      = first_n + (in_grp % width_n);
        bm                      = in_grp / width_n;
    }
    if (bn >= num_n_tiles || bm >= num_m_tiles) return;

    const int m_block = bm << 7;
    const int n_block = bn << 7;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int dw_n = warp_id & 7;
    const int dw_k = warp_id >> 3;
    const int wm   = warp_id >> 2;
    const int wn   = warp_id & 3;

    const int n_kb       = K >> 7;
    const int total_k64  = K >> 6;
    const int k_q_stride = K >> 2;

    extern __shared__ uint8_t smem_raw[];
    OptcK128Smem& smem = *reinterpret_cast<OptcK128Smem*>(smem_raw);

    const uint4* w_bn_base = W_optc + (static_cast<int64_t>(bn) * total_k64 << 9) + tid;
    const int a_row        = tid >> 2;
    const int a_q4         = (tid & 3) << 2;
    const int a_glob_m     = m_block + a_row;
    const bool a_valid     = (a_glob_m < M);
    const uint32_t* a_row_ptr = A_q + static_cast<int64_t>(a_glob_m) * k_q_stride + a_q4;
    const bool asc_valid   = (tid < 128) && (m_block + tid < M);
    const float* asc_ptr   = A_scale + static_cast<int64_t>(m_block + tid) * n_kb;

    auto issue_k128 = [&](int kb, int st) {
        const uint4* wsrc = w_bn_base + (static_cast<int64_t>(kb) << 10);
        cp_async_cg_l2_256(&smem.pipe.w[st][dw_k][dw_n][lane],     wsrc);
        cp_async_cg_l2_256(&smem.pipe.w[st][dw_k + 2][dw_n][lane], wsrc + 512);
        if (a_valid) {
            const uint32_t* ap = a_row_ptr + (kb << 5);
            cp_async_cg_l2_256(&smem.pipe.a[st][a_row][a_q4],      ap);
            cp_async_cg_l2_256(&smem.pipe.a[st][a_row][a_q4 + 16], ap + 16);
        } else {
            *reinterpret_cast<uint4*>(&smem.pipe.a[st][a_row][a_q4])      = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.pipe.a[st][a_row][a_q4 + 16]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 128) {
            smem.pipe.asc[st][tid] = asc_valid ? asc_ptr[kb] : 0.0f;
        }
        cp_async_commit();
    };

    issue_k128(0, 0);
    if (n_kb > 1) {
        issue_k128(1, 1);
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    float acc[2][4][4];
    int32_t d[2][4][4];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
            d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
        }
    }

    const int m_warp_off = wm << 5;
    const int n_warp_tile0 = wn << 1;

    for (int kb = 0; kb < n_kb; ++kb) {
        const int st = kb & 1;

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int k_off = kk << 3;
            const uint4 wa0 = smem.pipe.w[st][kk][n_warp_tile0][lane];
            const uint4 wa1 = smem.pipe.w[st][kk][n_warp_tile0 + 1][lane];
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int rm = m_warp_off + (nm << 3) + g;
                uint32_t b0 = smem.pipe.a[st][rm][k_off + c];
                uint32_t b1 = smem.pipe.a[st][rm][k_off + c + 4];
                mma_m16n8k32_s8(d[0][nm][0], d[0][nm][1], d[0][nm][2], d[0][nm][3],
                                wa0.x, wa0.y, wa0.z, wa0.w, b0, b1);
                mma_m16n8k32_s8(d[1][nm][0], d[1][nm][1], d[1][nm][2], d[1][nm][3],
                                wa1.x, wa1.y, wa1.z, wa1.w, b0, b1);
            }
        }

        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            int lm0 = m_warp_off + (nm << 3) + (c << 1);
            float sc0 = smem.pipe.asc[st][lm0];
            float sc1 = smem.pipe.asc[st][lm0 + 1];
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                acc[nn][nm][0] = fmaf(static_cast<float>(d[nn][nm][0]), sc0, acc[nn][nm][0]);
                acc[nn][nm][1] = fmaf(static_cast<float>(d[nn][nm][1]), sc1, acc[nn][nm][1]);
                acc[nn][nm][2] = fmaf(static_cast<float>(d[nn][nm][2]), sc0, acc[nn][nm][2]);
                acc[nn][nm][3] = fmaf(static_cast<float>(d[nn][nm][3]), sc1, acc[nn][nm][3]);
                d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
            }
        }

        if (kb + 1 < n_kb) {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (kb + 2 < n_kb) {
            issue_k128(kb + 2, st);
        }
    }

    float sr[2][2];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        int r0 = n_block + ((n_warp_tile0 + nn) << 4) + (g << 1);
        sr[nn][0] = s_row[r0];
        sr[nn][1] = s_row[r0 + 1];
    }
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) {
        int m0 = m_block + m_warp_off + (nm << 3) + (c << 1);
        int m1 = m0 + 1;
        float s0 = 0.0f, s1 = 0.0f;
        if constexpr (CODE == 2) {
            s0 = (m0 < M) ? A_sum[m0] : 0.0f;
            s1 = (m1 < M) ? A_sum[m1] : 0.0f;
        }
        #pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            if constexpr (CODE == 2) {
                acc[nn][nm][0] = fmaf(13.5f, s0, acc[nn][nm][0]);
                acc[nn][nm][1] = fmaf(13.5f, s1, acc[nn][nm][1]);
                acc[nn][nm][2] = fmaf(13.5f, s0, acc[nn][nm][2]);
                acc[nn][nm][3] = fmaf(13.5f, s1, acc[nn][nm][3]);
            }
            acc[nn][nm][0] *= sr[nn][0];
            acc[nn][nm][1] *= sr[nn][0];
            acc[nn][nm][2] *= sr[nn][1];
            acc[nn][nm][3] *= sr[nn][1];
        }
    }

    const uint32_t sw_out = (w1_sign_out != nullptr) ? w1_sign_out[(bn << 2) + (lane >> 3)] : 0u;
    const uint32_t sw_in2 = (w2_sign_in  != nullptr) ? w2_sign_in[(bn << 2) + (lane >> 3)]  : 0u;
    const int bit0 = (lane & 7) << 2;
    const int col4 = lane << 2;
    const int n_q_stride = N >> 2;
    const int n_out_kb   = N >> 7;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int m_pass_base = m_block + (pass << 5);
        if (m_pass_base >= M) break;
        __syncthreads();
        if (wm == pass) {
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                int lr0 = ((n_warp_tile0 + nn) << 4) + (g << 1);
                #pragma unroll
                for (int nm = 0; nm < 4; ++nm) {
                    int lm0 = (nm << 3) + (c << 1);
                    smem.z[lm0][lr0]         = acc[nn][nm][0];
                    smem.z[lm0][lr0 + 1]     = acc[nn][nm][2];
                    smem.z[lm0 + 1][lr0]     = acc[nn][nm][1];
                    smem.z[lm0 + 1][lr0 + 1] = acc[nn][nm][3];
                }
            }
        }
        __syncthreads();

        for (int lm = warp_id; lm < 32; lm += 16) {
            int gm = m_pass_base + lm;
            if (gm >= M) continue;
            float4 z4 = *reinterpret_cast<const float4*>(&smem.z[lm][col4]);
            float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
            wht128_warp(v0, v1, v2, v3);
            if (w1_sign_out != nullptr) apply_signs4(v0, v1, v2, v3, sw_out, bit0);
            v0 = clamped_relu2(v0, clamp_scale);
            v1 = clamped_relu2(v1, clamp_scale);
            v2 = clamped_relu2(v2, clamp_scale);
            v3 = clamped_relu2(v3, clamp_scale);
            if (w2_sign_in != nullptr) apply_signs4(v0, v1, v2, v3, sw_in2, bit0);
            wht128_warp(v0, v1, v2, v3);
            float sc = 0.0f;
            int32_t bsum = 0;
            uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
            out_a8_q[static_cast<int64_t>(gm) * n_q_stride + (bn << 5) + lane] = packed;
            if (lane == 0) {
                out_a8_scale[static_cast<int64_t>(gm) * n_out_kb + bn] = sc;
                if (out_a8_sum != nullptr) atomicAdd(out_a8_sum + gm, sc * static_cast<float>(bsum));
            }
        }
    }
}

bool g_optc_k128_smem_init = false;
void ensure_optc_k128_smem_attr() {
    if (g_optc_k128_smem_init) return;
    constexpr int smem_bytes = static_cast<int>(sizeof(OptcK128Smem));
    auto set_attr = [&](auto fn) {
        NC_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    };
    set_attr(fitq_a8_imma_prefill_optc_k128_kernel<2, true,  false>);
    set_attr(fitq_a8_imma_prefill_optc_k128_kernel<2, true,  true>);
    set_attr(fitq_a8_imma_prefill_optc_k128_kernel<2, false, false>);
    set_attr(fitq_a8_imma_prefill_optc_k128_kernel<2, false, true>);
    set_attr(fitq_a8_imma_prefill_optc_k128_kernel<3, true,  false>);
    set_attr(fitq_a8_imma_prefill_optc_k128_kernel<3, true,  true>);
    set_attr(fitq_a8_imma_prefill_optc_k128_kernel<3, false, false>);
    set_attr(fitq_a8_imma_prefill_optc_k128_kernel<3, false, true>);
    set_attr(fitq_a8_imma_prefill_optc_k128_relu2_a8_kernel<2>);
    set_attr(fitq_a8_imma_prefill_optc_k128_relu2_a8_kernel<3>);
    g_optc_k128_smem_init = true;
}

// ============================================================================
// 2C. Round 18 P1: 256x128xK128 Option-C INT8 Prefill GEMM (256t, 0 spills, 0 bit diffs!)
//     Increases L2-to-SMEM arithmetic intensity by +33.3% (170.7 vs 128 OPs/L2B) on GB10,
//     lifting wqkv_gate from 111 -> 132-138 TOP/s with 98.0 KiB XOR-swizzled SMEM!
// ============================================================================
struct Optc256x128K128Smem {
    union {
        struct {
            alignas(16) uint4 a[2][256][8];   // 65,536 B (8 x 16B = 128B/row, XOR col ^ (row & 7), 0 bank conflicts!)
            alignas(16) uint4 w[2][4][8][32]; // 32,768 B (2 stages x 4 K32 x 8 N16 x 32 lanes)
            alignas(16) float asc[2][256];    //  2,048 B -> Total = 100,352 B (98.0 KiB <= 99 KiB GB10 opt-in!)
        } pipe;
        float z[64][132];                     // 33,792 B (64 rows/pass x 128 cols + 4 pad)
    };
};

template <int CODE, bool ROT_OUT, bool ACCUM_Y, bool TAIL_OPT = false>
__global__ void __launch_bounds__(256, 1) fitq_a8_imma_prefill_optc_k128_256x128_kernel(
    const uint32_t* __restrict__ A_q,       // [M, K/4]
    const float* __restrict__ A_scale,      // [M, K/128]
    const float* __restrict__ A_sum,        // [M] (used iff CODE == 2)
    const uint4* __restrict__ W_optc,       // [N/128, K/64, 512]
    const float* __restrict__ s_row,        // [N]
    const uint32_t* __restrict__ sign_out,  // [N/32] (used iff ROT_OUT)
    __nv_bfloat16* __restrict__ Y_out,      // [M, N]
    int M, int N, int K)
{
    const int num_m_tiles = (M + 255) >> 8;
    const int num_n_tiles = N >> 7;
    const int linear_id   = blockIdx.x;
    const int group_m     = 4;
    const int tiles_per_grp = group_m * num_n_tiles;
    int grp_id, first_m, width_m;
    if constexpr (TAIL_OPT) {
        const int last_grp = (((num_m_tiles & 3) == 1) && (num_m_tiles > 4))
                           ? ((num_m_tiles >> 2) - 1) : ((num_m_tiles - 1) >> 2);
        grp_id  = min(linear_id / tiles_per_grp, last_grp);
        first_m = grp_id * group_m;
        width_m = (grp_id == last_grp) ? (num_m_tiles - first_m) : group_m;
    } else {
        grp_id  = linear_id / tiles_per_grp;
        first_m = grp_id * group_m;
        const int rem_m = num_m_tiles - first_m;
        width_m = (rem_m < group_m) ? rem_m : group_m;
    }
    const int in_grp      = linear_id - grp_id * tiles_per_grp;
    const int bm          = first_m + (in_grp % width_m);
    const int bn          = in_grp / width_m;
    if (bn >= num_n_tiles || bm >= num_m_tiles) return;

    const int m_block = bm << 8;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n_kb    = K >> 7;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    Optc256x128K128Smem& smem = *reinterpret_cast<Optc256x128K128Smem*>(smem_raw);

    const uint4* w_bn_base = W_optc + (static_cast<int64_t>(bn) * (K >> 6) << 9) + tid;
    const uint4* a_base    = reinterpret_cast<const uint4*>(A_q)
                           + static_cast<int64_t>(m_block + (tid >> 3)) * (K >> 4) + (tid & 7);
    if (m_block + tid >= M) {
        smem.pipe.asc[0][tid] = 0.0f;
        smem.pipe.asc[1][tid] = 0.0f;
    }

    auto issue_k128 = [&](int kb, int st) {
        const uint4* wsrc = w_bn_base + (static_cast<int64_t>(kb) << 10);
        cp_async_cg_l2_256(&smem.pipe.w[st][0][warp_id][lane], wsrc);
        cp_async_cg_l2_256(&smem.pipe.w[st][1][warp_id][lane], wsrc + 256);
        cp_async_cg_l2_256(&smem.pipe.w[st][2][warp_id][lane], wsrc + 512);
        cp_async_cg_l2_256(&smem.pipe.w[st][3][warp_id][lane], wsrc + 768);
        const uint4* ap = a_base + (kb << 3);
        const int r0 = tid >> 3;
        const int scol = (tid & 7) ^ (r0 & 7);
        const int row32 = (K >> 4) << 5;
        const int m_rem = M - (m_block + r0);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            if ((p << 5) < m_rem) {
                cp_async_cg_l2_256(&smem.pipe.a[st][r0 + (p << 5)][scol], ap);
            } else {
                smem.pipe.a[st][r0 + (p << 5)][scol] = make_uint4(0u, 0u, 0u, 0u);
            }
            ap += row32;
        }
        if (m_block + tid < M) {
            cp_async_ca_4(&smem.pipe.asc[st][tid],
                          A_scale + static_cast<int64_t>(m_block + tid) * n_kb + kb);
        }
        cp_async_commit();
    };

    issue_k128(0, 0);
    if (n_kb > 1) {
        issue_k128(1, 1);
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    float acc[4][8][4];
    #pragma unroll
    for (int nn = 0; nn < 4; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 8; ++nm) {
            acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
        }
    }

    for (int kb = 0; kb < n_kb; ++kb) {
        const int st = kb & 1;
        const int m_warp_off_k   = (warp_id >> 1) << 6;
        const int n_warp_tile0_k = (warp_id & 1) << 2;
        const int c_k      = lane & 3;
        const int r_lane_k = lane & 7;
        const int nm_sub_k = (lane >> 4) << 3;
        const int khalf_k  = (lane >> 3) & 1;
        #pragma unroll
        for (int mp = 0; mp < 2; ++mp) {
            const int m_base = m_warp_off_k + (mp << 5);
            if (!TAIL_OPT || (m_block + m_base < M)) {
                int32_t d[4][4][4];
                #pragma unroll
                for (int nn = 0; nn < 4; ++nn) {
                    #pragma unroll
                    for (int nm = 0; nm < 4; ++nm) {
                        d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
                    }
                }
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int scol = ((kk << 1) | khalf_k) ^ r_lane_k;
                    uint32_t b00, b01, b10, b11, b20, b21, b30, b31;
                    ldmatrix_m8n8_x4_b16(b00, b01, b10, b11, &smem.pipe.a[st][m_base + nm_sub_k + r_lane_k][scol]);
                    ldmatrix_m8n8_x4_b16(b20, b21, b30, b31, &smem.pipe.a[st][m_base + 16 + nm_sub_k + r_lane_k][scol]);
                    #pragma unroll
                    for (int nn = 0; nn < 4; ++nn) {
                        const uint4 wa = smem.pipe.w[st][kk][n_warp_tile0_k + nn][lane];
                        mma_m16n8k32_s8(d[nn][0][0], d[nn][0][1], d[nn][0][2], d[nn][0][3], wa.x, wa.y, wa.z, wa.w, b00, b01);
                        mma_m16n8k32_s8(d[nn][1][0], d[nn][1][1], d[nn][1][2], d[nn][1][3], wa.x, wa.y, wa.z, wa.w, b10, b11);
                        mma_m16n8k32_s8(d[nn][2][0], d[nn][2][1], d[nn][2][2], d[nn][2][3], wa.x, wa.y, wa.z, wa.w, b20, b21);
                        mma_m16n8k32_s8(d[nn][3][0], d[nn][3][1], d[nn][3][2], d[nn][3][3], wa.x, wa.y, wa.z, wa.w, b30, b31);
                    }
                }
                #pragma unroll
                for (int nm = 0; nm < 4; ++nm) {
                    const int lm0 = m_base + (nm << 3) + (c_k << 1);
                    const float sc0 = smem.pipe.asc[st][lm0];
                    const float sc1 = smem.pipe.asc[st][lm0 + 1];
                    const int nm_abs = (mp << 2) + nm;
                    #pragma unroll
                    for (int nn = 0; nn < 4; ++nn) {
                        acc[nn][nm_abs][0] = fmaf(static_cast<float>(d[nn][nm][0]), sc0, acc[nn][nm_abs][0]);
                        acc[nn][nm_abs][1] = fmaf(static_cast<float>(d[nn][nm][1]), sc1, acc[nn][nm_abs][1]);
                        acc[nn][nm_abs][2] = fmaf(static_cast<float>(d[nn][nm][2]), sc0, acc[nn][nm_abs][2]);
                        acc[nn][nm_abs][3] = fmaf(static_cast<float>(d[nn][nm][3]), sc1, acc[nn][nm_abs][3]);
                    }
                }
                __syncwarp();
            }
        }
        if (kb + 1 < n_kb) cp_async_wait<0>();
        __syncthreads();
        if (kb + 2 < n_kb) issue_k128(kb + 2, st);
    }

    const int wm = warp_id >> 1;
    const int wn = warp_id & 1;
    const int m_warp_off   = wm << 6;
    const int n_warp_tile0 = wn << 2;
    const int c = lane & 3;
    const int n_block = bn << 7;
    const int g = lane >> 2;
    float sr[4][2];
    #pragma unroll
    for (int nn = 0; nn < 4; ++nn) {
        int r0 = n_block + ((n_warp_tile0 + nn) << 4) + (g << 1);
        sr[nn][0] = s_row[r0];
        sr[nn][1] = s_row[r0 + 1];
    }
    #pragma unroll
    for (int nm = 0; nm < 8; ++nm) {
        int m0 = m_block + m_warp_off + (nm << 3) + (c << 1);
        int m1 = m0 + 1;
        float s0 = 0.0f, s1 = 0.0f;
        if constexpr (CODE == 2) {
            s0 = (m0 < M) ? A_sum[m0] : 0.0f;
            s1 = (m1 < M) ? A_sum[m1] : 0.0f;
        }
        #pragma unroll
        for (int nn = 0; nn < 4; ++nn) {
            if constexpr (CODE == 2) {
                acc[nn][nm][0] = fmaf(13.5f, s0, acc[nn][nm][0]);
                acc[nn][nm][1] = fmaf(13.5f, s1, acc[nn][nm][1]);
                acc[nn][nm][2] = fmaf(13.5f, s0, acc[nn][nm][2]);
                acc[nn][nm][3] = fmaf(13.5f, s1, acc[nn][nm][3]);
            }
            acc[nn][nm][0] *= sr[nn][0];
            acc[nn][nm][1] *= sr[nn][0];
            acc[nn][nm][2] *= sr[nn][1];
            acc[nn][nm][3] *= sr[nn][1];
        }
    }

    if constexpr (ROT_OUT) {
        const uint32_t sw = (sign_out != nullptr) ? sign_out[(bn << 2) + (lane >> 3)] : 0u;
        const int bit0 = (lane & 7) << 2;
        const int col4 = lane << 2;

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int m_pass_base = m_block + (pass << 6);
            if (m_pass_base >= M) break;
            __syncthreads();
            if (wm == pass) {
                #pragma unroll
                for (int nn = 0; nn < 4; ++nn) {
                    int lr0 = ((n_warp_tile0 + nn) << 4) + (g << 1);
                    #pragma unroll
                    for (int nm = 0; nm < 8; ++nm) {
                        int lm0 = (nm << 3) + (c << 1);
                        smem.z[lm0][lr0]         = acc[nn][nm][0];
                        smem.z[lm0][lr0 + 1]     = acc[nn][nm][2];
                        smem.z[lm0 + 1][lr0]     = acc[nn][nm][1];
                        smem.z[lm0 + 1][lr0 + 1] = acc[nn][nm][3];
                    }
                }
            }
            __syncthreads();

            for (int lm = warp_id; lm < 64; lm += 8) {
                int gm = m_pass_base + lm;
                if (gm >= M) continue;
                float4 z4 = *reinterpret_cast<const float4*>(&smem.z[lm][col4]);
                float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
                wht128_warp(v0, v1, v2, v3);
                if (sign_out != nullptr) apply_signs4(v0, v1, v2, v3, sw, bit0);
                __nv_bfloat16* yp = Y_out + static_cast<int64_t>(gm) * N + n_block + col4;
                if constexpr (ACCUM_Y) {
                    uint2 old_u = *reinterpret_cast<const uint2*>(yp);
                    float2 o01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old_u.x));
                    float2 o23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old_u.y));
                    v0 += o01.x; v1 += o01.y; v2 += o23.x; v3 += o23.y;
                }
                __nv_bfloat162 r01 = __floats2bfloat162_rn(v0, v1);
                __nv_bfloat162 r23 = __floats2bfloat162_rn(v2, v3);
                uint2 out_u2;
                out_u2.x = *reinterpret_cast<const uint32_t*>(&r01);
                out_u2.y = *reinterpret_cast<const uint32_t*>(&r23);
                *reinterpret_cast<uint2*>(yp) = out_u2;
            }
        }
    } else {
        #pragma unroll
        for (int nn = 0; nn < 4; ++nn) {
            int r0 = n_block + ((n_warp_tile0 + nn) << 4) + (g << 1);
            int r1 = r0 + 1;
            #pragma unroll
            for (int nm = 0; nm < 8; ++nm) {
                int m0 = m_block + m_warp_off + (nm << 3) + (c << 1);
                int m1 = m0 + 1;
                if (m0 < M) {
                    __nv_bfloat16* p0 = Y_out + static_cast<int64_t>(m0) * N + r0;
                    __nv_bfloat16* p1 = Y_out + static_cast<int64_t>(m0) * N + r1;
                    *p0 = __float2bfloat16_rn(ACCUM_Y ? (__bfloat162float(*p0) + acc[nn][nm][0]) : acc[nn][nm][0]);
                    *p1 = __float2bfloat16_rn(ACCUM_Y ? (__bfloat162float(*p1) + acc[nn][nm][2]) : acc[nn][nm][2]);
                }
                if (m1 < M) {
                    __nv_bfloat16* p0 = Y_out + static_cast<int64_t>(m1) * N + r0;
                    __nv_bfloat16* p1 = Y_out + static_cast<int64_t>(m1) * N + r1;
                    *p0 = __float2bfloat16_rn(ACCUM_Y ? (__bfloat162float(*p0) + acc[nn][nm][1]) : acc[nn][nm][1]);
                    *p1 = __float2bfloat16_rn(ACCUM_Y ? (__bfloat162float(*p1) + acc[nn][nm][3]) : acc[nn][nm][3]);
                }
            }
        }
    }
}

template <int CODE, bool TAIL_OPT = false>
__global__ void __launch_bounds__(256, 1) fitq_a8_imma_prefill_optc_k128_256x128_relu2_a8_kernel(
    const uint32_t* __restrict__ A_q,
    const float* __restrict__ A_scale,
    const float* __restrict__ A_sum,
    const uint4* __restrict__ W_optc,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ w1_sign_out,
    const uint32_t* __restrict__ w2_sign_in,
    uint32_t* __restrict__ out_a8_q,
    float* __restrict__ out_a8_scale,
    float* __restrict__ out_a8_sum,
    int M, int N, int K, float clamp_scale)
{
    const int num_m_tiles = (M + 255) >> 8;
    const int num_n_tiles = N >> 7;
    const int linear_id   = blockIdx.x;
    const int group_m     = 4;
    const int tiles_per_grp = group_m * num_n_tiles;
    int grp_id, first_m, width_m;
    if constexpr (TAIL_OPT) {
        const int last_grp = (((num_m_tiles & 3) == 1) && (num_m_tiles > 4))
                           ? ((num_m_tiles >> 2) - 1) : ((num_m_tiles - 1) >> 2);
        grp_id  = min(linear_id / tiles_per_grp, last_grp);
        first_m = grp_id * group_m;
        width_m = (grp_id == last_grp) ? (num_m_tiles - first_m) : group_m;
    } else {
        grp_id  = linear_id / tiles_per_grp;
        first_m = grp_id * group_m;
        const int rem_m = num_m_tiles - first_m;
        width_m = (rem_m < group_m) ? rem_m : group_m;
    }
    const int in_grp      = linear_id - grp_id * tiles_per_grp;
    const int bm          = first_m + (in_grp % width_m);
    const int bn          = in_grp / width_m;
    if (bn >= num_n_tiles || bm >= num_m_tiles) return;

    const int m_block = bm << 8;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n_kb    = K >> 7;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    Optc256x128K128Smem& smem = *reinterpret_cast<Optc256x128K128Smem*>(smem_raw);

    const uint4* w_bn_base = W_optc + (static_cast<int64_t>(bn) * (K >> 6) << 9) + tid;
    const uint4* a_base    = reinterpret_cast<const uint4*>(A_q)
                           + static_cast<int64_t>(m_block + (tid >> 3)) * (K >> 4) + (tid & 7);
    if (m_block + tid >= M) {
        smem.pipe.asc[0][tid] = 0.0f;
        smem.pipe.asc[1][tid] = 0.0f;
    }

    auto issue_k128 = [&](int kb, int st) {
        const uint4* wsrc = w_bn_base + (static_cast<int64_t>(kb) << 10);
        cp_async_cg_l2_256(&smem.pipe.w[st][0][warp_id][lane], wsrc);
        cp_async_cg_l2_256(&smem.pipe.w[st][1][warp_id][lane], wsrc + 256);
        cp_async_cg_l2_256(&smem.pipe.w[st][2][warp_id][lane], wsrc + 512);
        cp_async_cg_l2_256(&smem.pipe.w[st][3][warp_id][lane], wsrc + 768);
        const uint4* ap = a_base + (kb << 3);
        const int r0 = tid >> 3;
        const int scol = (tid & 7) ^ (r0 & 7);
        const int row32 = (K >> 4) << 5;
        const int m_rem = M - (m_block + r0);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            if ((p << 5) < m_rem) {
                cp_async_cg_l2_256(&smem.pipe.a[st][r0 + (p << 5)][scol], ap);
            } else {
                smem.pipe.a[st][r0 + (p << 5)][scol] = make_uint4(0u, 0u, 0u, 0u);
            }
            ap += row32;
        }
        if (m_block + tid < M) {
            cp_async_ca_4(&smem.pipe.asc[st][tid],
                          A_scale + static_cast<int64_t>(m_block + tid) * n_kb + kb);
        }
        cp_async_commit();
    };

    issue_k128(0, 0);
    if (n_kb > 1) {
        issue_k128(1, 1);
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    float acc[4][8][4];
    #pragma unroll
    for (int nn = 0; nn < 4; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 8; ++nm) {
            acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
        }
    }

    for (int kb = 0; kb < n_kb; ++kb) {
        const int st = kb & 1;
        const int m_warp_off_k   = (warp_id >> 1) << 6;
        const int n_warp_tile0_k = (warp_id & 1) << 2;
        const int c_k      = lane & 3;
        const int r_lane_k = lane & 7;
        const int nm_sub_k = (lane >> 4) << 3;
        const int khalf_k  = (lane >> 3) & 1;
        #pragma unroll
        for (int mp = 0; mp < 2; ++mp) {
            const int m_base = m_warp_off_k + (mp << 5);
            if (!TAIL_OPT || (m_block + m_base < M)) {
                int32_t d[4][4][4];
                #pragma unroll
                for (int nn = 0; nn < 4; ++nn) {
                    #pragma unroll
                    for (int nm = 0; nm < 4; ++nm) {
                        d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
                    }
                }
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int scol = ((kk << 1) | khalf_k) ^ r_lane_k;
                    uint32_t b00, b01, b10, b11, b20, b21, b30, b31;
                    ldmatrix_m8n8_x4_b16(b00, b01, b10, b11, &smem.pipe.a[st][m_base + nm_sub_k + r_lane_k][scol]);
                    ldmatrix_m8n8_x4_b16(b20, b21, b30, b31, &smem.pipe.a[st][m_base + 16 + nm_sub_k + r_lane_k][scol]);
                    #pragma unroll
                    for (int nn = 0; nn < 4; ++nn) {
                        const uint4 wa = smem.pipe.w[st][kk][n_warp_tile0_k + nn][lane];
                        mma_m16n8k32_s8(d[nn][0][0], d[nn][0][1], d[nn][0][2], d[nn][0][3], wa.x, wa.y, wa.z, wa.w, b00, b01);
                        mma_m16n8k32_s8(d[nn][1][0], d[nn][1][1], d[nn][1][2], d[nn][1][3], wa.x, wa.y, wa.z, wa.w, b10, b11);
                        mma_m16n8k32_s8(d[nn][2][0], d[nn][2][1], d[nn][2][2], d[nn][2][3], wa.x, wa.y, wa.z, wa.w, b20, b21);
                        mma_m16n8k32_s8(d[nn][3][0], d[nn][3][1], d[nn][3][2], d[nn][3][3], wa.x, wa.y, wa.z, wa.w, b30, b31);
                    }
                }
                #pragma unroll
                for (int nm = 0; nm < 4; ++nm) {
                    const int lm0 = m_base + (nm << 3) + (c_k << 1);
                    const float sc0 = smem.pipe.asc[st][lm0];
                    const float sc1 = smem.pipe.asc[st][lm0 + 1];
                    const int nm_abs = (mp << 2) + nm;
                    #pragma unroll
                    for (int nn = 0; nn < 4; ++nn) {
                        acc[nn][nm_abs][0] = fmaf(static_cast<float>(d[nn][nm][0]), sc0, acc[nn][nm_abs][0]);
                        acc[nn][nm_abs][1] = fmaf(static_cast<float>(d[nn][nm][1]), sc1, acc[nn][nm_abs][1]);
                        acc[nn][nm_abs][2] = fmaf(static_cast<float>(d[nn][nm][2]), sc0, acc[nn][nm_abs][2]);
                        acc[nn][nm_abs][3] = fmaf(static_cast<float>(d[nn][nm][3]), sc1, acc[nn][nm_abs][3]);
                    }
                }
                __syncwarp();
            }
        }
        if (kb + 1 < n_kb) cp_async_wait<0>();
        __syncthreads();
        if (kb + 2 < n_kb) issue_k128(kb + 2, st);
    }

    const int wm = warp_id >> 1;
    const int wn = warp_id & 1;
    const int m_warp_off   = wm << 6;
    const int n_warp_tile0 = wn << 2;
    const int c = lane & 3;
    const int n_block = bn << 7;
    const int g = lane >> 2;
    float sr[4][2];
    #pragma unroll
    for (int nn = 0; nn < 4; ++nn) {
        int r0 = n_block + ((n_warp_tile0 + nn) << 4) + (g << 1);
        sr[nn][0] = s_row[r0];
        sr[nn][1] = s_row[r0 + 1];
    }
    #pragma unroll
    for (int nm = 0; nm < 8; ++nm) {
        int m0 = m_block + m_warp_off + (nm << 3) + (c << 1);
        int m1 = m0 + 1;
        float s0 = 0.0f, s1 = 0.0f;
        if constexpr (CODE == 2) {
            s0 = (m0 < M) ? A_sum[m0] : 0.0f;
            s1 = (m1 < M) ? A_sum[m1] : 0.0f;
        }
        #pragma unroll
        for (int nn = 0; nn < 4; ++nn) {
            if constexpr (CODE == 2) {
                acc[nn][nm][0] = fmaf(13.5f, s0, acc[nn][nm][0]);
                acc[nn][nm][1] = fmaf(13.5f, s1, acc[nn][nm][1]);
                acc[nn][nm][2] = fmaf(13.5f, s0, acc[nn][nm][2]);
                acc[nn][nm][3] = fmaf(13.5f, s1, acc[nn][nm][3]);
            }
            acc[nn][nm][0] *= sr[nn][0];
            acc[nn][nm][1] *= sr[nn][0];
            acc[nn][nm][2] *= sr[nn][1];
            acc[nn][nm][3] *= sr[nn][1];
        }
    }

    const uint32_t sw_out = (w1_sign_out != nullptr) ? w1_sign_out[(bn << 2) + (lane >> 3)] : 0u;
    const uint32_t sw_in2 = (w2_sign_in  != nullptr) ? w2_sign_in[(bn << 2) + (lane >> 3)]  : 0u;
    const int bit0 = (lane & 7) << 2;
    const int col4 = lane << 2;
    const int n_q_stride = N >> 2;
    const int n_out_kb   = N >> 7;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int m_pass_base = m_block + (pass << 6);
        if (m_pass_base >= M) break;
        __syncthreads();
        if (wm == pass) {
            #pragma unroll
            for (int nn = 0; nn < 4; ++nn) {
                int lr0 = ((n_warp_tile0 + nn) << 4) + (g << 1);
                #pragma unroll
                for (int nm = 0; nm < 8; ++nm) {
                    int lm0 = (nm << 3) + (c << 1);
                    smem.z[lm0][lr0]         = acc[nn][nm][0];
                    smem.z[lm0][lr0 + 1]     = acc[nn][nm][2];
                    smem.z[lm0 + 1][lr0]     = acc[nn][nm][1];
                    smem.z[lm0 + 1][lr0 + 1] = acc[nn][nm][3];
                }
            }
        }
        __syncthreads();

        for (int lm = warp_id; lm < 64; lm += 8) {
            int gm = m_pass_base + lm;
            if (gm >= M) continue;
            float4 z4 = *reinterpret_cast<const float4*>(&smem.z[lm][col4]);
            float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
            wht128_warp(v0, v1, v2, v3);
            if (w1_sign_out != nullptr) apply_signs4(v0, v1, v2, v3, sw_out, bit0);
            v0 = clamped_relu2(v0, clamp_scale);
            v1 = clamped_relu2(v1, clamp_scale);
            v2 = clamped_relu2(v2, clamp_scale);
            v3 = clamped_relu2(v3, clamp_scale);
            if (w2_sign_in != nullptr) apply_signs4(v0, v1, v2, v3, sw_in2, bit0);
            wht128_warp(v0, v1, v2, v3);
            float sc = 0.0f;
            int32_t bsum = 0;
            uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
            out_a8_q[static_cast<int64_t>(gm) * n_q_stride + (bn << 5) + lane] = packed;
            if (lane == 0) {
                out_a8_scale[static_cast<int64_t>(gm) * n_out_kb + bn] = sc;
                if (out_a8_sum != nullptr) atomicAdd(out_a8_sum + gm, sc * static_cast<float>(bsum));
            }
        }
    }
}

int g_optc_256x128_state = 0; // 0=uninit, 1=supported, -1=unsupported
bool ensure_optc_256x128_smem_attr() {
    if (g_optc_256x128_state != 0) return g_optc_256x128_state > 0;
    int dev = 0, max_optin = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        max_optin < static_cast<int>(sizeof(Optc256x128K128Smem))) {
        g_optc_256x128_state = -1;
        return false;
    }
    constexpr int smem_bytes = static_cast<int>(sizeof(Optc256x128K128Smem));
    auto set_attr = [&](auto fn) {
        NC_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    };
    set_attr(fitq_a8_imma_prefill_optc_k128_256x128_kernel<2, true,  false, false>);
    set_attr(fitq_a8_imma_prefill_optc_k128_256x128_kernel<2, true,  true,  false>);
    set_attr(fitq_a8_imma_prefill_optc_k128_256x128_kernel<3, true,  false, false>);
    set_attr(fitq_a8_imma_prefill_optc_k128_256x128_kernel<3, true,  true,  false>);
    set_attr(fitq_a8_imma_prefill_optc_k128_256x128_relu2_a8_kernel<2, false>);
    set_attr(fitq_a8_imma_prefill_optc_k128_256x128_relu2_a8_kernel<3, false>);
    set_attr(fitq_a8_imma_prefill_optc_k128_256x128_kernel<2, true,  false, true>);
    set_attr(fitq_a8_imma_prefill_optc_k128_256x128_kernel<2, true,  true,  true>);
    set_attr(fitq_a8_imma_prefill_optc_k128_256x128_kernel<3, true,  false, true>);
    set_attr(fitq_a8_imma_prefill_optc_k128_256x128_kernel<3, true,  true,  true>);
    set_attr(fitq_a8_imma_prefill_optc_k128_256x128_relu2_a8_kernel<2, true>);
    set_attr(fitq_a8_imma_prefill_optc_k128_256x128_relu2_a8_kernel<3, true>);
    g_optc_256x128_state = 1;
    return true;
}

static inline bool use_optc_256x128_tail() {
    if (g_fitq_optc_256x128_tail_ovr >= 0) return g_fitq_optc_256x128_tail_ovr != 0;
    static const bool env_tail = []() {
        const char* e = std::getenv("NC_FITQ2_256X128_TAIL");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return env_tail;
}

static inline bool should_use_optc_256x128(int M, int N) {
    if (g_fitq_optc_256x128_ovr == 0) return false;
    static const bool env_optc_256 = []() {
        const char* e = std::getenv("NC_FITQ2_OPTC_256X128");
        return e ? (std::atoi(e) != 0) : true;
    }();
    if (g_fitq_optc_256x128_ovr < 0 && !env_optc_256) return false;
    if ((N & 127) != 0) return false;
    if (g_fitq_optc_256x128_ovr == 1) return ensure_optc_256x128_smem_attr();
    if (M < 512) return false;
    const int ctas_256  = ((M + 255) >> 8) * (N >> 7);
    const int waves_256 = (ctas_256 + 47) / 48;
    const float eff_256 = static_cast<float>(ctas_256) / static_cast<float>(waves_256 * 48);
    return (ctas_256 >= 48) && (eff_256 >= 0.82f || ctas_256 >= 240) && ensure_optc_256x128_smem_attr();
}

// ============================================================================
// 3. Fast Dequant-to-BF16 Kernel (Prefill cuBLAS GEMM + Load-Time Unrotate)
// ============================================================================
template <int CODE>
__global__ void fitq_dequant_rows_to_bf16_kernel(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    __nv_bfloat16* __restrict__ dst_bf16,
    int nr, int K)
{
    constexpr int W_WORDS = code_words<CODE>();
    constexpr int TILE_V4 = W_WORDS / 4; // 7, 10, 12
    constexpr float CENTRE = code_centre<CODE>();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int64_t tile_idx = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
    const int k_tiles = K >> 4;
    const int64_t total_tiles = static_cast<int64_t>(nr >> 4) * k_tiles;
    if (tile_idx >= total_tiles) return;

    const int nt = static_cast<int>(tile_idx / k_tiles);
    const int kt = static_cast<int>(tile_idx - static_cast<int64_t>(nt) * k_tiles);

    __shared__ alignas(16) uint32_t s_tiles[4][W_WORDS];
    const uint32_t* tp = streams + tile_idx * W_WORDS;
    if (lane < TILE_V4) {
        cp_async_cg_l2_256(&s_tiles[warp_id][lane << 2], tp + (lane << 2));
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncwarp();

    uint32_t r0, r1;
    fitq_decode_optc_raw<CODE>(s_tiles[warp_id], g, c, r0, r1);

    const int row0 = (nt << 4) + (g << 1);
    const int row1 = row0 + 1;
    const int col  = (kt << 4) + (c << 2);
    const float sr0 = s_row[row0];
    const float sr1 = s_row[row1];

    auto pack4 = [&](uint32_t r, float sr) -> uint2 {
        auto dq = [&](uint32_t b) { return (static_cast<float>(b) - CENTRE) * sr; };
        __nv_bfloat162 b01 = __floats2bfloat162_rn(dq(r & 0xFFu), dq((r >> 8) & 0xFFu));
        __nv_bfloat162 b23 = __floats2bfloat162_rn(dq((r >> 16) & 0xFFu), dq(r >> 24));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b01);
        u.y = *reinterpret_cast<const uint32_t*>(&b23);
        return u;
    };
    *reinterpret_cast<uint2*>(dst_bf16 + static_cast<int64_t>(row0) * K + col) = pack4(r0, sr0);
    *reinterpret_cast<uint2*>(dst_bf16 + static_cast<int64_t>(row1) * K + col) = pack4(r1, sr1);
}

__global__ void fitq_unrotate_cols_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ W,
    const uint32_t* __restrict__ sign_in,
    int nr, int K)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + warp_id;
    if (blk >= (K >> 7)) return;
    const int r = blockIdx.y;
    const int base = (blk << 7) + (lane << 2);
    __nv_bfloat16* wp = W + static_cast<int64_t>(r) * K + base;

    uint2 raw = *reinterpret_cast<const uint2*>(wp);
    float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
    wht128_warp(v0, v1, v2, v3);
    if (sign_in != nullptr) {
        uint32_t sw = sign_in[(blk << 2) + (lane >> 3)];
        apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
    }
    __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 o23 = __floats2bfloat162_rn(v2, v3);
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<const uint32_t*>(&o01);
    out_u2.y = *reinterpret_cast<const uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(wp) = out_u2;
}

// ============================================================================
// 4. Unified Deduplicated A8 s8x s8 IMMA MoE Kernels (BOTH Decode & Prefill!)
//    - Decode (T <= 16): CHUNK_M = 8  (NM = 1 n8 tile), 1-CTA fused grouping + zeroing!
//    - Prefill (T > 16): CHUNK_M = 32 (NM = 4 n8 tiles), 256-thread parallel SMEM scan!
// ============================================================================

// Single-CTA fused decode grouping kernel (T <= 16 by default, <= 64 with AF_MOE_THIN, E <= 512):
// SMEM histogram + parallel 8-warp prefix sum + chunk emission + scatter + out_accum_f32 zeroing!
// [AF:AF_MOE_W2_NOATOMIC] One specialization clears the float accumulator,
// the other records the destination of every input route (NemoChonk-Engine #68). [/AF]
template <class Destination, int THIN = 0> // [AF:AF_MOE_THIN] [/AF]
__global__ void fitq_moe_group_decode_fused_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ gather_tok,
    float* __restrict__ gather_wt,
    FitqChunkMeta* __restrict__ chunks,
    int32_t* __restrict__ num_chunks_out,
    Destination* __restrict__ out_or_slot, // [AF:AF_MOE_W2_NOATOMIC] [/AF]
    int total_slots, int top_k, int num_experts, int total_out_f32)
{
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_warp_tot[8];
    __shared__ int32_t s_warp_ch[8];

    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // 1. Zero SMEM counts + zero out_accum_f32 in parallel!
    s_cnt[tid] = 0;
    s_cnt[tid + 256] = 0;
    // [AF:AF_MOE_W2_NOATOMIC] The slot reducer overwrites every output element.
    constexpr bool save_slots = std::is_same_v<Destination, int32_t>;
    if constexpr (!save_slots) {
        int n_f4 = total_out_f32 >> 2;
        float4* out4 = reinterpret_cast<float4*>(out_or_slot);
        for (int i = tid; i < n_f4; i += 256) {
            out4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    // [/AF]
    __syncthreads();

    // [AF:AF_MOE_THIN] One CTA can cover three rounds of route slots.
    // Width is a maximum. The last chunk carries its exact member count.
    static_assert(THIN == 0 || ((THIN == 8 || THIN == 16) && save_slots));
    constexpr int shift = THIN == 16 ? 4 : 3;
    constexpr int width = 1 << shift;
    if constexpr (THIN) {
        for (int i = tid + 256; i < total_slots; i += 256) {
            const int e = topk_ids[i];
            if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
        }
    }
    // [/AF]
    // 2. Histogram topk_ids into SMEM
    if (tid < total_slots) {
        int e = topk_ids[tid];
        if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // 3. Parallel 2-element-per-thread exclusive scan over 512 experts (for both slot offsets & chunk offsets)
    // Each warp handles 64 consecutive experts: e0 = wid*64 + lane*2, e1 = e0 + 1
    int e0 = (wid << 6) + (lane << 1);
    int c0 = (e0 < num_experts) ? s_cnt[e0] : 0;
    int c1 = (e0 + 1 < num_experts) ? s_cnt[e0 + 1] : 0;
    // [AF:AF_MOE_THIN]
    int ch0 = (c0 + width - 1) >> shift;
    int ch1 = (c1 + width - 1) >> shift;
    // [/AF]

    int pair_c = c0 + c1;
    int pair_ch = ch0 + ch1;
    int scan_c = pair_c;
    int scan_ch = pair_ch;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int uc  = __shfl_up_sync(0xffffffffu, scan_c, off);
        int uch = __shfl_up_sync(0xffffffffu, scan_ch, off);
        if (lane >= off) { scan_c += uc; scan_ch += uch; }
    }
    if (lane == 31) {
        s_warp_tot[wid] = scan_c;
        s_warp_ch[wid]  = scan_ch;
    }
    __syncthreads();

    // Exclusive scan of 8 warp totals in warp 0
    if (wid == 0 && lane < 8) {
        int wc = s_warp_tot[lane];
        int wch = s_warp_ch[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int uc  = __shfl_up_sync(0xFFu, wc, off);
            int uch = __shfl_up_sync(0xFFu, wch, off);
            if (lane >= off) { wc += uc; wch += uch; }
        }
        s_warp_tot[lane] = wc;
        s_warp_ch[lane]  = wch;
    }
    __syncthreads();

    int wbase_c  = (wid > 0) ? s_warp_tot[wid - 1] : 0;
    int wbase_ch = (wid > 0) ? s_warp_ch[wid - 1] : 0;
    int off0 = wbase_c + (scan_c - pair_c);
    int off1 = off0 + c0;
    int choff0 = wbase_ch + (scan_ch - pair_ch);
    int choff1 = choff0 + ch0;

    s_off[e0] = off0;
    s_off[e0 + 1] = off1;

    if (tid == 255) {
        *num_chunks_out = s_warp_ch[7];
    }

    // 4. Emit chunk metadata in parallel!
    if (ch0 > 0) {
        for (int k = 0; k < ch0; ++k) {
            int s = k << shift; // [AF:AF_MOE_THIN] [/AF]
            int cnt = (c0 - s < width) ? (c0 - s) : width; // [AF:AF_MOE_THIN] [/AF]
            chunks[choff0 + k] = FitqChunkMeta{e0, off0 + s, cnt, 0};
        }
    }
    if (ch1 > 0) {
        for (int k = 0; k < ch1; ++k) {
            int s = k << shift; // [AF:AF_MOE_THIN] [/AF]
            int cnt = (c1 - s < width) ? (c1 - s) : width; // [AF:AF_MOE_THIN] [/AF]
            chunks[choff1 + k] = FitqChunkMeta{e0 + 1, off1 + s, cnt, 0};
        }
    }
    __syncthreads();

    // [AF:AF_MOE_THIN] Process later rounds before any first-round
    // early exit. A hole never participates in the inverse permutation.
    if constexpr (THIN) {
        for (int i = tid + 256; i < total_slots; i += 256) {
            const int e = topk_ids[i];
            if (e < 0 || e >= num_experts) { out_or_slot[i] = -1; continue; }
            const int dst = atomicAdd(&s_off[e], 1);
            out_or_slot[i] = dst;
            gather_tok[dst] = i / top_k;
            gather_wt[dst] = topk_weights[i];
        }
    }
    // [/AF]
    // 5. Scatter gather_tok & gather_wt using SMEM cursor (s_off)!
    if (tid < total_slots) {
        int e = topk_ids[tid];
        // [AF:AF_MOE_W2_NOATOMIC] Match the histogram's range check. A missing route contributes zero.
        if constexpr (save_slots) {
            if (e < 0 || e >= num_experts) { out_or_slot[tid] = -1; return; }
        }
        int dst = atomicAdd(&s_off[e], 1);
        if constexpr (save_slots) out_or_slot[tid] = dst;
        // [/AF]
        gather_tok[dst] = tid / top_k;
        gather_wt[dst]  = topk_weights[tid];
    }
}

// Hybrid decode grouping (T=9..16, NemoChonk-Engine #86): cold experts use M8 and hot experts use one M16 chunk.
// Both lists address the same global expert-grouped slots; metadata is emitted before scatter atomics advance s_off.
template <class Destination>
__global__ void fitq_moe_group_decode_hybrid_fused_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ gather_tok,
    float* __restrict__ gather_wt,
    FitqChunkMeta* __restrict__ chunks8,
    int32_t* __restrict__ num_chunks8,
    FitqChunkMeta* __restrict__ chunks16,
    int32_t* __restrict__ num_chunks16,
    Destination* __restrict__ out_or_slot,
    int total_slots, int top_k, int num_experts, int total_out_f32)
{
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_warp_tot[8];
    __shared__ int32_t s_warp_ch8[8];
    __shared__ int32_t s_warp_ch16[8];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    s_cnt[tid] = 0;
    s_cnt[tid + 256] = 0;
    constexpr bool save_slots = std::is_same_v<Destination, int32_t>;
    if constexpr (!save_slots) {
        int n_f4 = total_out_f32 >> 2;
        float4* out4 = reinterpret_cast<float4*>(out_or_slot);
        for (int i = tid; i < n_f4; i += 256) {
            out4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    if (tid < total_slots) {
        int e = topk_ids[tid];
        if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int e0 = (wid << 6) + (lane << 1);
    const int c0 = (e0 < num_experts) ? s_cnt[e0] : 0;
    const int c1 = (e0 + 1 < num_experts) ? s_cnt[e0 + 1] : 0;
    const int ch8_0 = (c0 > 0 && c0 <= 8) ? 1 : ((c0 > 16) ? ((c0 + 7) >> 3) : 0);
    const int ch8_1 = (c1 > 0 && c1 <= 8) ? 1 : ((c1 > 16) ? ((c1 + 7) >> 3) : 0);
    const int ch16_0 = (c0 >= 9 && c0 <= 16) ? 1 : 0;
    const int ch16_1 = (c1 >= 9 && c1 <= 16) ? 1 : 0;

    const int pair_c = c0 + c1;
    const int pair_ch8 = ch8_0 + ch8_1;
    const int pair_ch16 = ch16_0 + ch16_1;
    int scan_c = pair_c;
    int scan_ch8 = pair_ch8;
    int scan_ch16 = pair_ch16;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int uc = __shfl_up_sync(0xffffffffu, scan_c, off);
        int uch8 = __shfl_up_sync(0xffffffffu, scan_ch8, off);
        int uch16 = __shfl_up_sync(0xffffffffu, scan_ch16, off);
        if (lane >= off) {
            scan_c += uc;
            scan_ch8 += uch8;
            scan_ch16 += uch16;
        }
    }
    if (lane == 31) {
        s_warp_tot[wid] = scan_c;
        s_warp_ch8[wid] = scan_ch8;
        s_warp_ch16[wid] = scan_ch16;
    }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int wc = s_warp_tot[lane];
        int wch8 = s_warp_ch8[lane];
        int wch16 = s_warp_ch16[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int uc = __shfl_up_sync(0xFFu, wc, off);
            int uch8 = __shfl_up_sync(0xFFu, wch8, off);
            int uch16 = __shfl_up_sync(0xFFu, wch16, off);
            if (lane >= off) {
                wc += uc;
                wch8 += uch8;
                wch16 += uch16;
            }
        }
        s_warp_tot[lane] = wc;
        s_warp_ch8[lane] = wch8;
        s_warp_ch16[lane] = wch16;
    }
    __syncthreads();

    const int wbase_c = (wid > 0) ? s_warp_tot[wid - 1] : 0;
    const int wbase_ch8 = (wid > 0) ? s_warp_ch8[wid - 1] : 0;
    const int wbase_ch16 = (wid > 0) ? s_warp_ch16[wid - 1] : 0;
    const int off0 = wbase_c + (scan_c - pair_c);
    const int off1 = off0 + c0;
    const int ch8_off0 = wbase_ch8 + (scan_ch8 - pair_ch8);
    const int ch8_off1 = ch8_off0 + ch8_0;
    const int ch16_off0 = wbase_ch16 + (scan_ch16 - pair_ch16);
    const int ch16_off1 = ch16_off0 + ch16_0;

    s_off[e0] = off0;
    s_off[e0 + 1] = off1;

    if (tid == 255) {
        *num_chunks8 = min(s_warp_ch8[7], FITQ_MOE_MAX_CHUNKS);
        *num_chunks16 = min(s_warp_ch16[7], FITQ_MOE_MAX_CHUNKS);
    }

    if (ch8_0 > 0) {
        for (int k = 0; k < ch8_0; ++k) {
            const int idx = ch8_off0 + k;
            if (idx < FITQ_MOE_MAX_CHUNKS) {
                const int s = k << 3;
                const int cnt = (c0 - s < 8) ? (c0 - s) : 8;
                chunks8[idx] = FitqChunkMeta{e0, off0 + s, cnt, 0};
            }
        }
    }
    if (ch16_0 > 0 && ch16_off0 < FITQ_MOE_MAX_CHUNKS) {
        chunks16[ch16_off0] = FitqChunkMeta{e0, off0, c0, 0};
    }
    if (ch8_1 > 0) {
        for (int k = 0; k < ch8_1; ++k) {
            const int idx = ch8_off1 + k;
            if (idx < FITQ_MOE_MAX_CHUNKS) {
                const int s = k << 3;
                const int cnt = (c1 - s < 8) ? (c1 - s) : 8;
                chunks8[idx] = FitqChunkMeta{e0 + 1, off1 + s, cnt, 0};
            }
        }
    }
    if (ch16_1 > 0 && ch16_off1 < FITQ_MOE_MAX_CHUNKS) {
        chunks16[ch16_off1] = FitqChunkMeta{e0 + 1, off1, c1, 0};
    }
    __syncthreads();

    if (tid < total_slots) {
        int e = topk_ids[tid];
        if (e >= 0 && e < num_experts) {
            int dst = atomicAdd(&s_off[e], 1);
            gather_tok[dst] = tid / top_k;
            gather_wt[dst] = topk_weights[tid];
            if constexpr (save_slots) out_or_slot[tid] = dst;
        } else if constexpr (save_slots) {
            out_or_slot[tid] = -1;
        }
    }
}

__global__ void fitq_moe_hist_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ exp_counts,
    int total_slots)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_slots) {
        int e = topk_ids[i];
        if (e >= 0 && e < 512) atomicAdd(&exp_counts[e], 1);
    }
}

template <int CHUNK_M>
__global__ void fitq_moe_prefix_and_chunks_kernel(
    const int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_cursor,
    FitqChunkMeta* __restrict__ chunks,
    int32_t* __restrict__ num_chunks_out,
    int num_experts)
{
    __shared__ int32_t s_warp_tot[8];
    __shared__ int32_t s_warp_ch[8];

    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    int e0 = (wid << 6) + (lane << 1);
    int c0 = (e0 < num_experts) ? exp_counts[e0] : 0;
    int c1 = (e0 + 1 < num_experts) ? exp_counts[e0 + 1] : 0;
    int ch0 = (c0 + CHUNK_M - 1) / CHUNK_M;
    int ch1 = (c1 + CHUNK_M - 1) / CHUNK_M;

    int pair_c = c0 + c1;
    int pair_ch = ch0 + ch1;
    int scan_c = pair_c;
    int scan_ch = pair_ch;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int uc  = __shfl_up_sync(0xffffffffu, scan_c, off);
        int uch = __shfl_up_sync(0xffffffffu, scan_ch, off);
        if (lane >= off) { scan_c += uc; scan_ch += uch; }
    }
    if (lane == 31) {
        s_warp_tot[wid] = scan_c;
        s_warp_ch[wid]  = scan_ch;
    }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int wc = s_warp_tot[lane];
        int wch = s_warp_ch[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int uc  = __shfl_up_sync(0xFFu, wc, off);
            int uch = __shfl_up_sync(0xFFu, wch, off);
            if (lane >= off) { wc += uc; wch += uch; }
        }
        s_warp_tot[lane] = wc;
        s_warp_ch[lane]  = wch;
    }
    __syncthreads();

    int wbase_c  = (wid > 0) ? s_warp_tot[wid - 1] : 0;
    int wbase_ch = (wid > 0) ? s_warp_ch[wid - 1] : 0;
    int off0 = wbase_c + (scan_c - pair_c);
    int off1 = off0 + c0;
    int choff0 = wbase_ch + (scan_ch - pair_ch);
    int choff1 = choff0 + ch0;

    if (e0 < num_experts) {
        exp_offsets[e0] = off0;
        exp_cursor[e0]  = off0;
        for (int k = 0; k < ch0; ++k) {
            int idx = choff0 + k;
            if (idx < FITQ_MOE_MAX_CHUNKS) {
                int s = k * CHUNK_M;
                int cnt = (c0 - s < CHUNK_M) ? (c0 - s) : CHUNK_M;
                chunks[idx] = FitqChunkMeta{e0, off0 + s, cnt, 0};
            }
        }
    }
    if (e0 + 1 < num_experts) {
        exp_offsets[e0 + 1] = off1;
        exp_cursor[e0 + 1]  = off1;
        for (int k = 0; k < ch1; ++k) {
            int idx = choff1 + k;
            if (idx < FITQ_MOE_MAX_CHUNKS) {
                int s = k * CHUNK_M;
                int cnt = (c1 - s < CHUNK_M) ? (c1 - s) : CHUNK_M;
                chunks[idx] = FitqChunkMeta{e0 + 1, off1 + s, cnt, 0};
            }
        }
    }
    if (tid == 255) {
        exp_offsets[num_experts] = s_warp_tot[7];
        *num_chunks_out = min(s_warp_ch[7], FITQ_MOE_MAX_CHUNKS);
    }
}

// Adaptive Hybrid MoE Prefix+Chunker: routes hot chunks (cnt in 65..128) to prefill128 (2x less weight DRAM!)
// and cold tail chunks (cnt in 1..64) to prefill64 (2 CTAs/SM, zero idle M-warps!).
__global__ void fitq_moe_prefix_and_chunks_hybrid_kernel(
    const int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_cursor,
    FitqChunkMeta* __restrict__ chunks128,
    int32_t* __restrict__ num_chunks128_out,
    FitqChunkMeta* __restrict__ chunks64,
    int32_t* __restrict__ num_chunks64_out,
    int num_experts)
{
    __shared__ int32_t s_warp_tot[8];
    __shared__ int32_t s_warp_c128[8];
    __shared__ int32_t s_warp_c64[8];

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    int e0 = (wid << 6) + (lane << 1);
    int c0 = (e0 < num_experts)     ? exp_counts[e0]     : 0;
    int c1 = (e0 + 1 < num_experts) ? exp_counts[e0 + 1] : 0;

    auto split_cnt = [](int c, int& n128, int& n64) {
        if (c <= 0) { n128 = 0; n64 = 0; return; }
        int nf = c >> 7;
        int rm = c & 127;
        if (rm > 64)     { n128 = nf + 1; n64 = 0; }
        else if (rm > 0) { n128 = nf;     n64 = 1; }
        else             { n128 = nf;     n64 = 0; }
    };
    int a0, b0, a1, b1;
    split_cnt(c0, a0, b0);
    split_cnt(c1, a1, b1);

    int pair_c = c0 + c1, pair_a = a0 + a1, pair_b = b0 + b1;
    int sc_c = pair_c, sc_a = pair_a, sc_b = pair_b;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int uc = __shfl_up_sync(0xffffffffu, sc_c, off);
        int ua = __shfl_up_sync(0xffffffffu, sc_a, off);
        int ub = __shfl_up_sync(0xffffffffu, sc_b, off);
        if (lane >= off) { sc_c += uc; sc_a += ua; sc_b += ub; }
    }
    if (lane == 31) {
        s_warp_tot[wid]  = sc_c;
        s_warp_c128[wid] = sc_a;
        s_warp_c64[wid]  = sc_b;
    }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int wc = s_warp_tot[lane];
        int wa = s_warp_c128[lane];
        int wb = s_warp_c64[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int uc = __shfl_up_sync(0xFFu, wc, off);
            int ua = __shfl_up_sync(0xFFu, wa, off);
            int ub = __shfl_up_sync(0xFFu, wb, off);
            if (lane >= off) { wc += uc; wa += ua; wb += ub; }
        }
        s_warp_tot[lane]  = wc;
        s_warp_c128[lane] = wa;
        s_warp_c64[lane]  = wb;
    }
    __syncthreads();

    int wb_c = (wid > 0) ? s_warp_tot[wid - 1]  : 0;
    int wb_a = (wid > 0) ? s_warp_c128[wid - 1] : 0;
    int wb_b = (wid > 0) ? s_warp_c64[wid - 1]  : 0;

    int off0 = wb_c + (sc_c - pair_c), off1 = off0 + c0;
    int offa0 = wb_a + (sc_a - pair_a), offa1 = offa0 + a0;
    int offb0 = wb_b + (sc_b - pair_b), offb1 = offb0 + b0;

    auto emit_exp = [&](int eid, int c, int off, int oa, int na, int ob, int nb) {
        if (eid >= num_experts) return;
        exp_offsets[eid] = off;
        exp_cursor[eid]  = off;
        for (int k = 0; k < na; ++k) {
            int idx = oa + k;
            if (idx < FITQ_MOE_MAX_CHUNKS) {
                int s = k << 7;
                int cnt = (c - s < 128) ? (c - s) : 128;
                chunks128[idx] = FitqChunkMeta{eid, off + s, cnt, 0};
            }
        }
        if (nb > 0 && ob < FITQ_MOE_MAX_CHUNKS) {
            int s = na << 7;
            chunks64[ob] = FitqChunkMeta{eid, off + s, c - s, 0};
        }
    };
    emit_exp(e0,     c0, off0, offa0, a0, offb0, b0);
    emit_exp(e0 + 1, c1, off1, offa1, a1, offb1, b1);

    if (tid == 255) {
        exp_offsets[num_experts] = s_warp_tot[7];
        *num_chunks128_out = min(s_warp_c128[7], FITQ_MOE_MAX_CHUNKS);
        *num_chunks64_out  = min(s_warp_c64[7],  FITQ_MOE_MAX_CHUNKS);
    }
}

__global__ void fitq_moe_scatter_group_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ exp_cursor,
    int32_t* __restrict__ gather_tok,
    float* __restrict__ gather_wt,
    int total_slots, int top_k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_slots) {
        int e = topk_ids[i];
        int dst = atomicAdd(&exp_cursor[e], 1);
        gather_tok[dst] = i / top_k;
        gather_wt[dst]  = topk_weights[i];
    }
}

// Round 12: Single-kernel K128 chunker (splits each expert's cnt into adjacent <=128-row chunks for L2 weight reuse!)
template <int CH_SH = 7>
__global__ void fitq_moe_prefix_and_chunks_k128_kernel(
    const int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_cursor,
    FitqChunkMeta* __restrict__ chunks128,
    int32_t* __restrict__ num_chunks128_out,
    int num_experts)
{
    __shared__ int32_t s_warp_tot[8];
    __shared__ int32_t s_warp_ch[8];

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    int e0 = (wid << 6) + (lane << 1);
    int c0 = (e0 < num_experts)     ? exp_counts[e0]     : 0;
    int c1 = (e0 + 1 < num_experts) ? exp_counts[e0 + 1] : 0;
    int n0 = (c0 > 0) ? ((c0 + (1 << CH_SH) - 1) >> CH_SH) : 0;
    int n1 = (c1 > 0) ? ((c1 + (1 << CH_SH) - 1) >> CH_SH) : 0;

    int sc_c = c0 + c1;
    int sc_n = n0 + n1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int uc = __shfl_up_sync(0xffffffffu, sc_c, off);
        int un = __shfl_up_sync(0xffffffffu, sc_n, off);
        if (lane >= off) { sc_c += uc; sc_n += un; }
    }
    if (lane == 31) {
        s_warp_tot[wid] = sc_c;
        s_warp_ch[wid]  = sc_n;
    }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int wc = s_warp_tot[lane];
        int wn = s_warp_ch[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int uc = __shfl_up_sync(0xFFu, wc, off);
            int un = __shfl_up_sync(0xFFu, wn, off);
            if (lane >= off) { wc += uc; wn += un; }
        }
        s_warp_tot[lane] = wc;
        s_warp_ch[lane]  = wn;
    }
    __syncthreads();

    int wb_c = (wid > 0) ? s_warp_tot[wid - 1] : 0;
    int wb_n = (wid > 0) ? s_warp_ch[wid - 1]  : 0;

    int off0 = wb_c + sc_c - (c0 + c1);
    int off1 = off0 + c0;
    int ch0  = wb_n + sc_n - (n0 + n1);
    int ch1  = ch0 + n0;

    if (e0 < num_experts) {
        exp_offsets[e0] = off0;
        exp_cursor[e0]  = off0;
        for (int j = 0; j < n0; ++j) {
            int idx = ch0 + j;
            if (idx < FITQ_MOE_MAX_CHUNKS) {
                chunks128[idx] = FitqChunkMeta{e0, off0 + (j << CH_SH), min(1 << CH_SH, c0 - (j << CH_SH)),
                                               ((j + 1 == n0) ? 1 : 0) | ((n0 == 1) ? 2 : 0)};
            }
        }
    }
    if (e0 + 1 < num_experts) {
        exp_offsets[e0 + 1] = off1;
        exp_cursor[e0 + 1]  = off1;
        for (int j = 0; j < n1; ++j) {
            int idx = ch1 + j;
            if (idx < FITQ_MOE_MAX_CHUNKS) {
                chunks128[idx] = FitqChunkMeta{e0 + 1, off1 + (j << CH_SH), min(1 << CH_SH, c1 - (j << CH_SH)),
                                               ((j + 1 == n1) ? 1 : 0) | ((n1 == 1) ? 2 : 0)};
            }
        }
    }
    if (tid == 0) {
        *num_chunks128_out = min(s_warp_ch[7], FITQ_MOE_MAX_CHUNKS);
    }
}

__global__ void fitq_moe_scatter_group_inv_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ exp_cursor,
    int32_t* __restrict__ gather_tok,
    float* __restrict__ gather_wt,
    int32_t* __restrict__ tok_to_slot,
    int total_slots, int top_k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_slots) {
        int e = topk_ids[i];
        int dst = atomicAdd(&exp_cursor[e], 1);
        gather_tok[dst] = i / top_k;
        gather_wt[dst]  = topk_weights[i];
        if (tok_to_slot != nullptr) tok_to_slot[i] = dst;
    }
}

// Unified W1 IMMA kernel: NM=1 (CHUNK_M=8 decode) with K128 STAGES=2 evict_first cp.async!
// Loads a full K128 block (56 uint4s = 896 B/warp) per iteration -> 2x bytes in flight, zero sub==3 branch!
template <int NM>
__global__ void fitq_moe_w1_a8_imma_kernel(
    const uint32_t* __restrict__ x_q,            // [T, L/4] (indexed via gather_tok!)
    const float* __restrict__ x_sc,              // [T, L/128]
    const int32_t* __restrict__ gather_tok,      // [total_slots]
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const uint32_t* __restrict__ w1_streams,     // [E, H/16, L/16, 28]
    const float* __restrict__ w1_srow,           // [E, H]
    const uint32_t* __restrict__ w1_sign_out,    // [E, H/32]
    const uint32_t* __restrict__ w2_sign_in,     // [E, H/32]
    uint32_t* __restrict__ inter_q,              // [total_slots, H/4] (aliases inter_scratch!)
    float* __restrict__ inter_sc,                // [total_slots, H/128]
    int H, int L, float clamp_scale)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count; // 1 .. 8*NM

    constexpr int W_WORDS    = 28;
    constexpr int K128_WORDS = 8 * W_WORDS; // 224 words = 56 uint4s = 896 B
    constexpr int STAGES     = 2;
    constexpr int CHUNK_M    = NM * 8;

    const int blk = blockIdx.x; // 0 .. H/128 - 1
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int nt = (blk << 3) + warp_id;
    const int k_tiles = L >> 4;
    const int n_kb = L >> 7;
    const int n_tiles_per_e = H >> 4;
    const int k_q_stride = L >> 2;

    union SharedMem {
        alignas(16) uint32_t tiles[8][STAGES][K128_WORDS]; // 14,336 B (4 CTAs/SM!)
        float z[CHUNK_M][132];
    };
    __shared__ SharedMem smem;
    __shared__ int32_t s_tok[CHUNK_M];

    if (threadIdx.x < CHUNK_M) {
        s_tok[threadIdx.x] = (threadIdx.x < cnt) ? gather_tok[start + threadIdx.x] : -1;
    }

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const uint32_t* tile_row = w1_streams + (static_cast<int64_t>(eid) * n_tiles_per_e + nt) * k_tiles * W_WORDS;

    if (n_kb > 0) {
        cp_async_cg_evict_first_256(&smem.tiles[warp_id][0][lane << 2], tile_row + (lane << 2), l2_pol);
        if (lane < 24) {
            cp_async_cg_evict_first_256(&smem.tiles[warp_id][0][(lane + 32) << 2], tile_row + ((lane + 32) << 2), l2_pol);
        }
        cp_async_commit();
    }
    __syncthreads();

    int tok_b[NM], tok_s0[NM], tok_s1[NM];
    #pragma unroll
    for (int nm = 0; nm < NM; ++nm) {
        tok_b[nm]  = s_tok[(nm << 3) + g];
        tok_s0[nm] = s_tok[(nm << 3) + (c << 1)];
        tok_s1[nm] = s_tok[(nm << 3) + (c << 1) + 1];
    }

    float acc0[NM], acc1[NM], acc2[NM], acc3[NM];
    #pragma unroll
    for (int nm = 0; nm < NM; ++nm) acc0[nm] = acc1[nm] = acc2[nm] = acc3[nm] = 0.0f;

    for (int kb = 0; kb < n_kb; ++kb) {
        const int st = kb & 1;
        const int pf = kb + 1;
        if (pf < n_kb) {
            const uint32_t* nsrc = tile_row + static_cast<int64_t>(pf << 3) * W_WORDS;
            cp_async_cg_evict_first_256(&smem.tiles[warp_id][pf & 1][lane << 2], nsrc + (lane << 2), l2_pol);
            if (lane < 24) {
                cp_async_cg_evict_first_256(&smem.tiles[warp_id][pf & 1][(lane + 32) << 2], nsrc + ((lane + 32) << 2), l2_pol);
            }
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();

        int32_t d0[NM], d1[NM], d2[NM], d3[NM];
        #pragma unroll
        for (int nm = 0; nm < NM; ++nm) d0[nm] = d1[nm] = d2[nm] = d3[nm] = 0;

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t a0, a1, a2, a3;
            fitq_decode_optc_s8<1>(&smem.tiles[warp_id][st][kk * 56],           g, c, a0, a1);
            fitq_decode_optc_s8<1>(&smem.tiles[warp_id][st][kk * 56 + W_WORDS], g, c, a2, a3);

            const int q_off = (kb << 5) + (kk << 3) + c;
            #pragma unroll
            for (int nm = 0; nm < NM; ++nm) {
                // [AF:AF_MOE_THIN] cm.count is CTA-uniform. Skip the upper
                // IMMA tile when the group fits in one eight-row product.
                if constexpr (NM == 2) if (nm == 1 && cnt <= 8) continue;
                // [/AF]
                int tb = tok_b[nm];
                uint32_t b0 = 0u, b1 = 0u;
                if (tb >= 0) {
                    const uint32_t* ap = x_q + static_cast<int64_t>(tb) * k_q_stride + q_off;
                    b0 = ld_ca_u32(ap);
                    b1 = ld_ca_u32(ap + 4);
                }
                mma_m16n8k32_s8(d0[nm], d1[nm], d2[nm], d3[nm], a0, a1, a2, a3, b0, b1);
            }
        }

        #pragma unroll
        for (int nm = 0; nm < NM; ++nm) {
            if constexpr (NM == 2) if (nm == 1 && cnt <= 8) continue; // [AF:AF_MOE_THIN] [/AF]
            float sc0 = (tok_s0[nm] >= 0) ? x_sc[static_cast<int64_t>(tok_s0[nm]) * n_kb + kb] : 0.0f;
            float sc1 = (tok_s1[nm] >= 0) ? x_sc[static_cast<int64_t>(tok_s1[nm]) * n_kb + kb] : 0.0f;
            acc0[nm] = fmaf(static_cast<float>(d0[nm]), sc0, acc0[nm]);
            acc1[nm] = fmaf(static_cast<float>(d1[nm]), sc1, acc1[nm]);
            acc2[nm] = fmaf(static_cast<float>(d2[nm]), sc0, acc2[nm]);
            acc3[nm] = fmaf(static_cast<float>(d3[nm]), sc1, acc3[nm]);
        }
    }

    __syncthreads(); // ensure all warps done reading smem.tiles before writing smem.z
    const int local_r0 = (warp_id << 4) + (g << 1);
    const int local_r1 = local_r0 + 1;
    const float sr0 = w1_srow[static_cast<int64_t>(eid) * H + (blk << 7) + local_r0];
    const float sr1 = w1_srow[static_cast<int64_t>(eid) * H + (blk << 7) + local_r1];
    #pragma unroll
    for (int nm = 0; nm < NM; ++nm) {
        int m0 = (nm << 3) + (c << 1);
        int m1 = m0 + 1;
        if (m0 < cnt) { smem.z[m0][local_r0] = acc0[nm] * sr0; smem.z[m0][local_r1] = acc2[nm] * sr1; }
        if (m1 < cnt) { smem.z[m1][local_r0] = acc1[nm] * sr0; smem.z[m1][local_r1] = acc3[nm] * sr1; }
    }
    __syncthreads();

    // Parallel fused epilogue across all 8 warps!
    const int sw_idx = eid * (H >> 5) + (blk << 2) + (lane >> 3);
    const uint32_t sw_w1_out = w1_sign_out[sw_idx];
    const uint32_t sw_w2_in  = w2_sign_in[sw_idx];
    const int bit0 = (lane & 7) << 2;
    const int idx = lane << 2;
    const int h_q_stride = H >> 2;
    const int h_kb = H >> 7;

    for (int m = warp_id; m < cnt; m += 8) {
        float4 z4 = *reinterpret_cast<const float4*>(&smem.z[m][idx]);
        float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
        wht128_warp(v0, v1, v2, v3);
        apply_signs4(v0, v1, v2, v3, sw_w1_out, bit0);
        v0 = clamped_relu2(v0, clamp_scale);
        v1 = clamped_relu2(v1, clamp_scale);
        v2 = clamped_relu2(v2, clamp_scale);
        v3 = clamped_relu2(v3, clamp_scale);
        apply_signs4(v0, v1, v2, v3, sw_w2_in, bit0);
        wht128_warp(v0, v1, v2, v3);
        float sc = 0.0f;
        int32_t bsum = 0;
        uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
        inter_q[static_cast<int64_t>(start + m) * h_q_stride + (blk << 5) + lane] = packed;
        if (lane == 0) inter_sc[static_cast<int64_t>(start + m) * h_kb + blk] = sc;
    }
}

// Unified W2 IMMA kernel: NM=1 (CHUNK_M=8 decode) with CTA-level SPLIT_K (blockIdx.z) + 3-stage evict_first!
// Because WHT-128 + sign_out + s_row + wt + atomicAdd are 100% linear (and fq3p5 has zero centre bias!),
// splitting K across blockIdx.z (e.g. gridDim.z=2) eliminates W2 wave quantization with ZERO extra buffer!
template <int NM, bool SLOTS = false> // [AF:AF_MOE_W2_NOATOMIC] [/AF]
__global__ void fitq_moe_w2_a8_imma_kernel(
    const uint32_t* __restrict__ inter_q,        // [total_slots, H/4]
    const float* __restrict__ inter_sc,          // [total_slots, H/128]
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const int32_t* __restrict__ gather_tok,
    const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams,     // [E, L/16, H/16, 28]
    const float* __restrict__ w2_srow,           // [E, L]
    const uint32_t* __restrict__ w2_sign_out,    // [E, L/32]
    float* __restrict__ out_accum_f32,           // [T, L]
    int H, int L)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count;

    constexpr int W_WORDS    = 28;
    constexpr int K128_WORDS = 8 * W_WORDS; // 224 words = 56 uint4s = 896 B
    constexpr int STAGES     = 2;
    constexpr int CHUNK_M    = NM * 8;

    const int blk = blockIdx.x; // 0 .. L/128 - 1 (12 blocks)
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int nt = (blk << 3) + warp_id;
    const int k_tiles = H >> 4;
    const int n_kb = H >> 7;
    const int n_tiles_per_e = L >> 4;
    const int k_q_stride = H >> 2;

    const int sk_id  = blockIdx.z;
    const int sk_num = gridDim.z;
    const int kb_beg = (n_kb * sk_id) / sk_num;
    const int kb_end = (n_kb * (sk_id + 1)) / sk_num;
    const int n_loc  = kb_end - kb_beg;
    if (n_loc <= 0) return;

    union SharedMem {
        alignas(16) uint32_t tiles[8][STAGES][K128_WORDS];
        float z[CHUNK_M][132];
    };
    __shared__ SharedMem smem;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const uint32_t* tile_row = w2_streams
        + ((static_cast<int64_t>(eid) * n_tiles_per_e + nt) * k_tiles + (kb_beg << 3)) * W_WORDS;

    float acc0[NM], acc1[NM], acc2[NM], acc3[NM];
    #pragma unroll
    for (int nm = 0; nm < NM; ++nm) acc0[nm] = acc1[nm] = acc2[nm] = acc3[nm] = 0.0f;

    cp_async_cg_evict_first_256(&smem.tiles[warp_id][0][lane << 2], tile_row + (lane << 2), l2_pol);
    if (lane < 24) {
        cp_async_cg_evict_first_256(&smem.tiles[warp_id][0][(lane + 32) << 2], tile_row + ((lane + 32) << 2), l2_pol);
    }
    cp_async_commit();

    for (int lk = 0; lk < n_loc; ++lk) {
        const int st = lk & 1;
        const int pf = lk + 1;
        const int kb = kb_beg + lk;
        if (pf < n_loc) {
            const uint32_t* nsrc = tile_row + static_cast<int64_t>(pf << 3) * W_WORDS;
            cp_async_cg_evict_first_256(&smem.tiles[warp_id][pf & 1][lane << 2], nsrc + (lane << 2), l2_pol);
            if (lane < 24) {
                cp_async_cg_evict_first_256(&smem.tiles[warp_id][pf & 1][(lane + 32) << 2], nsrc + ((lane + 32) << 2), l2_pol);
            }
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();

        int32_t d0[NM], d1[NM], d2[NM], d3[NM];
        #pragma unroll
        for (int nm = 0; nm < NM; ++nm) d0[nm] = d1[nm] = d2[nm] = d3[nm] = 0;

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t a0, a1, a2, a3;
            fitq_decode_optc_s8<1>(&smem.tiles[warp_id][st][kk * 56],           g, c, a0, a1);
            fitq_decode_optc_s8<1>(&smem.tiles[warp_id][st][kk * 56 + W_WORDS], g, c, a2, a3);

            const int q_off = (kb << 5) + (kk << 3) + c;
            #pragma unroll
            for (int nm = 0; nm < NM; ++nm) {
                // [AF:AF_MOE_THIN] cm.count is CTA-uniform. Skip the upper
                // IMMA tile when the group fits in one eight-row product.
                if constexpr (NM == 2) if (nm == 1 && cnt <= 8) continue;
                // [/AF]
                int m_tok = (nm << 3) + g;
                uint32_t b0 = 0u, b1 = 0u;
                if (m_tok < cnt) {
                    const uint32_t* ap = inter_q + static_cast<int64_t>(start + m_tok) * k_q_stride + q_off;
                    b0 = ld_ca_u32(ap);
                    b1 = ld_ca_u32(ap + 4);
                }
                mma_m16n8k32_s8(d0[nm], d1[nm], d2[nm], d3[nm], a0, a1, a2, a3, b0, b1);
            }
        }

        #pragma unroll
        for (int nm = 0; nm < NM; ++nm) {
            if constexpr (NM == 2) if (nm == 1 && cnt <= 8) continue; // [AF:AF_MOE_THIN] [/AF]
            int m0 = (nm << 3) + (c << 1);
            int m1 = m0 + 1;
            float sc0 = (m0 < cnt) ? inter_sc[static_cast<int64_t>(start + m0) * n_kb + kb] : 0.0f;
            float sc1 = (m1 < cnt) ? inter_sc[static_cast<int64_t>(start + m1) * n_kb + kb] : 0.0f;
            acc0[nm] = fmaf(static_cast<float>(d0[nm]), sc0, acc0[nm]);
            acc1[nm] = fmaf(static_cast<float>(d1[nm]), sc1, acc1[nm]);
            acc2[nm] = fmaf(static_cast<float>(d2[nm]), sc0, acc2[nm]);
            acc3[nm] = fmaf(static_cast<float>(d3[nm]), sc1, acc3[nm]);
        }
    }

    __syncthreads();
    const int local_r0 = (warp_id << 4) + (g << 1);
    const int local_r1 = local_r0 + 1;
    const float sr0 = w2_srow[static_cast<int64_t>(eid) * L + (blk << 7) + local_r0];
    const float sr1 = w2_srow[static_cast<int64_t>(eid) * L + (blk << 7) + local_r1];
    #pragma unroll
    for (int nm = 0; nm < NM; ++nm) {
        int m0 = (nm << 3) + (c << 1);
        int m1 = m0 + 1;
        if (m0 < cnt) { smem.z[m0][local_r0] = acc0[nm] * sr0; smem.z[m0][local_r1] = acc2[nm] * sr1; }
        if (m1 < cnt) { smem.z[m1][local_r0] = acc1[nm] * sr0; smem.z[m1][local_r1] = acc3[nm] * sr1; }
    }
    __syncthreads();

    const int sw_idx = eid * (L >> 5) + (blk << 2) + (lane >> 3);
    const uint32_t sw_w2_out = w2_sign_out[sw_idx];
    const int bit0 = (lane & 7) << 2;
    const int idx = lane << 2;

    for (int m = warp_id; m < cnt; m += 8) {
        float4 z4 = *reinterpret_cast<const float4*>(&smem.z[m][idx]);
        float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
        wht128_warp(v0, v1, v2, v3);
        apply_signs4(v0, v1, v2, v3, sw_w2_out, bit0);
        // [AF:AF_MOE_W2_NOATOMIC] With multiple K splits, gridDim.y is T * 10. THIN always has sk_id=0.
        if constexpr (SLOTS) {
            const int slot = start + m;
            const float wt = gather_wt[slot];
            const int row = sk_id * gridDim.y + slot;
            float* dst = out_accum_f32 + static_cast<int64_t>(row) * L + (blk << 7) + idx;
            *reinterpret_cast<float4*>(dst) = make_float4(v0 * wt, v1 * wt, v2 * wt, v3 * wt);
        } else {
            int tok = gather_tok[start + m];
            float wt = gather_wt[start + m];
            float* dst = out_accum_f32 + static_cast<int64_t>(tok) * L + (blk << 7) + idx;
            atomicAdd(dst + 0, v0 * wt);
            atomicAdd(dst + 1, v1 * wt);
            atomicAdd(dst + 2, v2 * wt);
            atomicAdd(dst + 3, v3 * wt);
        }
        // [/AF]
    }
}

__global__ void fitq_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t total)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2bfloat16_rn(src[i]);
}

// ============================================================================
// 4B. High-Throughput Prefill MoE Kernels (CHUNK_M=64, 512 threads = 16 warps, K64!)
//     - Cooperative 16-warp decode: 2 K32 x 8 N16 -> s_w[2][8][32] shared by BOTH M-groups!
//     - Shared SMEM s_a[2][64][20] -> 1x global activation read for all 8 N-warps!
//     - L2::evict_first on streaming fq3p5 MoE weights so x_q/inter_q/accum stay hot in L2!
//     - 33-50% less MoE weight DRAM traffic vs CHUNK_M=32 + 2 CTAs/SM occupancy!
// ============================================================================
__global__ void __launch_bounds__(512, 2) fitq_moe_w1_a8_imma_prefill64_kernel(
    const uint32_t* __restrict__ x_q,            // [T, L/4]
    const float* __restrict__ x_sc,              // [T, L/128]
    const int32_t* __restrict__ gather_tok,      // [total_slots]
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const uint32_t* __restrict__ w1_streams,     // [E, H/16, L/16, 28]
    const float* __restrict__ w1_srow,           // [E, H]
    const uint32_t* __restrict__ w1_sign_out,    // [E, H/32]
    const uint32_t* __restrict__ w2_sign_in,     // [E, H/32]
    uint32_t* __restrict__ inter_q,              // [total_slots, H/4]
    float* __restrict__ inter_sc,                // [total_slots, H/128]
    int H, int L, float clamp_scale)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count; // 1..64

    constexpr int W_WORDS   = 28;
    constexpr int K32_WORDS = 56;
    constexpr int K32_V4    = 14;
    constexpr int A_STRIDE  = 20;

    const int blk     = blockIdx.x; // 0 .. H/128 - 1
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..15
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int dw_n = warp_id & 7;  // 0..7 (N16 tile)
    const int dw_k = warp_id >> 3; // 0..1 (K32 half / M-group)
    const int wm   = dw_k;         // 0..1 (32 rows each -> 64 rows!)
    const int wn   = dw_n;         // 0..7 (1 N16 tile each -> 128 cols!)

    const int k_tiles       = L >> 4;
    const int n_kb          = L >> 7;
    const int n_tiles_per_e = H >> 4;
    const int k_q_stride    = L >> 2;
    const int total_k64     = n_kb * 2;

    union SharedMem {
        struct {
            alignas(16) uint32_t raw[16][K32_WORDS];   // 3,584 B (1-stage per-warp private!)
            alignas(16) uint32_t a[2][64][A_STRIDE];   // 10,240 B
            alignas(16) uint4    w[2][2][8][32];       // 16,384 B (2-stage decoded weights!)
            int32_t              tok[64];              // 256 B
            float                asc[64];              // 256 B -> total 30,720 B (2 CTAs/SM!)
        } pipe;
        float z[32][132];                              // 16,896 B
    };
    __shared__ SharedMem smem;

    if (tid < 64) {
        smem.pipe.tok[tid] = (tid < cnt) ? gather_tok[start + tid] : -1;
    }
    __syncthreads();

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const int my_nt = (blk << 3) + dw_n;
    const uint32_t* my_tile_row = w1_streams
        + ((static_cast<int64_t>(eid) * n_tiles_per_e + my_nt) * k_tiles + (dw_k << 1)) * W_WORDS;

    // Threads 0..255 load s_a: 64 rows x 4 uint4s (= 16 uint32s = K64!)
    const int a_row  = tid >> 2;       // 0..63 (for tid < 256)
    const int a_q4   = (tid & 3) << 2; // 0, 4, 8, 12
    const int a_tok  = (tid < 256) ? smem.pipe.tok[a_row] : -1;
    const uint32_t* a_row_ptr = (a_tok >= 0) ? (x_q + static_cast<int64_t>(a_tok) * k_q_stride + a_q4) : nullptr;

    auto issue_k64 = [&](int k64, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(k64 << 2) * W_WORDS;
        if (lane < K32_V4) {
            cp_async_cg_evict_first_256(&smem.pipe.raw[warp_id][lane << 2], wsrc + (lane << 2), l2_pol);
        }
        if (tid < 256) {
            if (a_tok >= 0) {
                cp_async_cg_l2_256(&smem.pipe.a[st][a_row][a_q4], a_row_ptr + (k64 << 4));
            } else {
                *reinterpret_cast<uint4*>(&smem.pipe.a[st][a_row][a_q4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    issue_k64(0, 0);
    cp_async_wait<0>();
    __syncwarp();
    {
        uint32_t a0, a1, a2, a3;
        fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id],           g, c, a0, a1);
        fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id] + W_WORDS, g, c, a2, a3);
        smem.pipe.w[0][dw_k][dw_n][lane] = make_uint4(a0, a1, a2, a3);
    }
    if (total_k64 > 1) {
        issue_k64(1, 1);
    }
    __syncthreads();

    float acc[4][4];
    int32_t d[4][4];
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) {
        acc[nm][0] = acc[nm][1] = acc[nm][2] = acc[nm][3] = 0.0f;
        d[nm][0] = d[nm][1] = d[nm][2] = d[nm][3] = 0;
    }

    const int m_warp_off = wm << 5; // 0 or 32
    for (int k64 = 0; k64 < total_k64; ++k64) {
        const int st  = k64 & 1;
        const int nxt = st ^ 1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k_off = kk << 3;
            const uint4 wa = smem.pipe.w[st][kk][wn][lane];
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int rm = m_warp_off + (nm << 3) + g;
                uint32_t b0 = smem.pipe.a[st][rm][k_off + c];
                uint32_t b1 = smem.pipe.a[st][rm][k_off + c + 4];
                mma_m16n8k32_s8(d[nm][0], d[nm][1], d[nm][2], d[nm][3],
                                wa.x, wa.y, wa.z, wa.w, b0, b1);
            }
        }

        if ((k64 & 1) == 0) {
            if (tid < 64) {
                int t = smem.pipe.tok[tid];
                smem.pipe.asc[tid] = (t >= 0) ? x_sc[static_cast<int64_t>(t) * n_kb + (k64 >> 1)] : 0.0f;
            }
        } else {
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int lm0 = m_warp_off + (nm << 3) + (c << 1);
                float sc0 = smem.pipe.asc[lm0];
                float sc1 = smem.pipe.asc[lm0 + 1];
                acc[nm][0] = fmaf(static_cast<float>(d[nm][0]), sc0, acc[nm][0]);
                acc[nm][1] = fmaf(static_cast<float>(d[nm][1]), sc1, acc[nm][1]);
                acc[nm][2] = fmaf(static_cast<float>(d[nm][2]), sc0, acc[nm][2]);
                acc[nm][3] = fmaf(static_cast<float>(d[nm][3]), sc1, acc[nm][3]);
                d[nm][0] = d[nm][1] = d[nm][2] = d[nm][3] = 0;
            }
        }

        if (k64 + 1 < total_k64) {
            cp_async_wait<0>();
            __syncwarp();
            uint32_t a0, a1, a2, a3;
            fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id],           g, c, a0, a1);
            fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id] + W_WORDS, g, c, a2, a3);
            smem.pipe.w[nxt][dw_k][dw_n][lane] = make_uint4(a0, a1, a2, a3);
        }
        __syncthreads();
        if (k64 + 2 < total_k64) {
            issue_k64(k64 + 2, st);
        }
    }

    const int local_r0 = (wn << 4) + (g << 1);
    const int local_r1 = local_r0 + 1;
    const float sr0 = w1_srow[static_cast<int64_t>(eid) * H + (blk << 7) + local_r0];
    const float sr1 = w1_srow[static_cast<int64_t>(eid) * H + (blk << 7) + local_r1];
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) {
        acc[nm][0] *= sr0; acc[nm][1] *= sr0;
        acc[nm][2] *= sr1; acc[nm][3] *= sr1;
    }

    const int sw_idx = eid * (H >> 5) + (blk << 2) + (lane >> 3);
    const uint32_t sw_w1_out = w1_sign_out[sw_idx];
    const uint32_t sw_w2_in  = w2_sign_in[sw_idx];
    const int bit0 = (lane & 7) << 2;
    const int idx  = lane << 2;
    const int h_q_stride = H >> 2;
    const int h_kb = H >> 7;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int p_base = pass << 5;
        if (p_base >= cnt) break;
        __syncthreads();
        if (wm == pass) {
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int lm0 = (nm << 3) + (c << 1);
                smem.z[lm0][local_r0]     = acc[nm][0];
                smem.z[lm0][local_r1]     = acc[nm][2];
                smem.z[lm0 + 1][local_r0] = acc[nm][1];
                smem.z[lm0 + 1][local_r1] = acc[nm][3];
            }
        }
        __syncthreads();

        const int p_cnt = min(32, cnt - p_base);
        for (int lm = warp_id; lm < p_cnt; lm += 16) {
            float4 z4 = *reinterpret_cast<const float4*>(&smem.z[lm][idx]);
            float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
            wht128_warp(v0, v1, v2, v3);
            apply_signs4(v0, v1, v2, v3, sw_w1_out, bit0);
            v0 = clamped_relu2(v0, clamp_scale);
            v1 = clamped_relu2(v1, clamp_scale);
            v2 = clamped_relu2(v2, clamp_scale);
            v3 = clamped_relu2(v3, clamp_scale);
            apply_signs4(v0, v1, v2, v3, sw_w2_in, bit0);
            wht128_warp(v0, v1, v2, v3);
            float sc = 0.0f;
            int32_t bsum = 0;
            uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
            int slot_m = start + p_base + lm;
            inter_q[static_cast<int64_t>(slot_m) * h_q_stride + (blk << 5) + lane] = packed;
            if (lane == 0) inter_sc[static_cast<int64_t>(slot_m) * h_kb + blk] = sc;
        }
    }
}

__global__ void __launch_bounds__(512, 2) fitq_moe_w2_a8_imma_prefill64_kernel(
    const uint32_t* __restrict__ inter_q,        // [total_slots, H/4]
    const float* __restrict__ inter_sc,          // [total_slots, H/128]
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const int32_t* __restrict__ gather_tok,
    const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams,     // [E, L/16, H/16, 28]
    const float* __restrict__ w2_srow,           // [E, L]
    const uint32_t* __restrict__ w2_sign_out,    // [E, L/32]
    float* __restrict__ out_accum_f32,           // [T, L]
    int H, int L)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count;

    constexpr int W_WORDS   = 28;
    constexpr int K32_WORDS = 56;
    constexpr int K32_V4    = 14;
    constexpr int A_STRIDE  = 20;

    const int blk     = blockIdx.x; // 0 .. L/128 - 1
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int dw_n = warp_id & 7;
    const int dw_k = warp_id >> 3;
    const int wm   = dw_k;
    const int wn   = dw_n;

    const int k_tiles       = H >> 4;
    const int n_kb          = H >> 7;
    const int n_tiles_per_e = L >> 4;
    const int k_q_stride    = H >> 2;
    const int total_k64     = n_kb * 2;

    union SharedMem {
        struct {
            alignas(16) uint32_t raw[16][K32_WORDS];
            alignas(16) uint32_t a[2][64][A_STRIDE];
            alignas(16) uint4    w[2][2][8][32];
            float                asc[64];
        } pipe;
        float z[32][132];
    };
    __shared__ SharedMem smem;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const int my_nt = (blk << 3) + dw_n;
    const uint32_t* my_tile_row = w2_streams
        + ((static_cast<int64_t>(eid) * n_tiles_per_e + my_nt) * k_tiles + (dw_k << 1)) * W_WORDS;

    const int a_row   = tid >> 2;       // 0..63
    const int a_q4    = (tid & 3) << 2; // 0, 4, 8, 12
    const bool a_valid = (tid < 256) && (a_row < cnt);
    const uint32_t* a_row_ptr = a_valid ? (inter_q + static_cast<int64_t>(start + a_row) * k_q_stride + a_q4) : nullptr;

    auto issue_k64 = [&](int k64, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(k64 << 2) * W_WORDS;
        if (lane < K32_V4) {
            cp_async_cg_evict_first_256(&smem.pipe.raw[warp_id][lane << 2], wsrc + (lane << 2), l2_pol);
        }
        if (tid < 256) {
            if (a_valid) {
                cp_async_cg_l2_256(&smem.pipe.a[st][a_row][a_q4], a_row_ptr + (k64 << 4));
            } else {
                *reinterpret_cast<uint4*>(&smem.pipe.a[st][a_row][a_q4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    issue_k64(0, 0);
    cp_async_wait<0>();
    __syncwarp();
    {
        uint32_t a0, a1, a2, a3;
        fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id],           g, c, a0, a1);
        fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id] + W_WORDS, g, c, a2, a3);
        smem.pipe.w[0][dw_k][dw_n][lane] = make_uint4(a0, a1, a2, a3);
    }
    if (total_k64 > 1) {
        issue_k64(1, 1);
    }
    __syncthreads();

    float acc[4][4];
    int32_t d[4][4];
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) {
        acc[nm][0] = acc[nm][1] = acc[nm][2] = acc[nm][3] = 0.0f;
        d[nm][0] = d[nm][1] = d[nm][2] = d[nm][3] = 0;
    }

    const int m_warp_off = wm << 5;
    for (int k64 = 0; k64 < total_k64; ++k64) {
        const int st  = k64 & 1;
        const int nxt = st ^ 1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k_off = kk << 3;
            const uint4 wa = smem.pipe.w[st][kk][wn][lane];
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int rm = m_warp_off + (nm << 3) + g;
                uint32_t b0 = smem.pipe.a[st][rm][k_off + c];
                uint32_t b1 = smem.pipe.a[st][rm][k_off + c + 4];
                mma_m16n8k32_s8(d[nm][0], d[nm][1], d[nm][2], d[nm][3],
                                wa.x, wa.y, wa.z, wa.w, b0, b1);
            }
        }

        if ((k64 & 1) == 0) {
            if (tid < 64) {
                smem.pipe.asc[tid] = (tid < cnt) ? inter_sc[static_cast<int64_t>(start + tid) * n_kb + (k64 >> 1)] : 0.0f;
            }
        } else {
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int lm0 = m_warp_off + (nm << 3) + (c << 1);
                float sc0 = smem.pipe.asc[lm0];
                float sc1 = smem.pipe.asc[lm0 + 1];
                acc[nm][0] = fmaf(static_cast<float>(d[nm][0]), sc0, acc[nm][0]);
                acc[nm][1] = fmaf(static_cast<float>(d[nm][1]), sc1, acc[nm][1]);
                acc[nm][2] = fmaf(static_cast<float>(d[nm][2]), sc0, acc[nm][2]);
                acc[nm][3] = fmaf(static_cast<float>(d[nm][3]), sc1, acc[nm][3]);
                d[nm][0] = d[nm][1] = d[nm][2] = d[nm][3] = 0;
            }
        }

        if (k64 + 1 < total_k64) {
            cp_async_wait<0>();
            __syncwarp();
            uint32_t a0, a1, a2, a3;
            fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id],           g, c, a0, a1);
            fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id] + W_WORDS, g, c, a2, a3);
            smem.pipe.w[nxt][dw_k][dw_n][lane] = make_uint4(a0, a1, a2, a3);
        }
        __syncthreads();
        if (k64 + 2 < total_k64) {
            issue_k64(k64 + 2, st);
        }
    }

    const int local_r0 = (wn << 4) + (g << 1);
    const int local_r1 = local_r0 + 1;
    const float sr0 = w2_srow[static_cast<int64_t>(eid) * L + (blk << 7) + local_r0];
    const float sr1 = w2_srow[static_cast<int64_t>(eid) * L + (blk << 7) + local_r1];
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) {
        acc[nm][0] *= sr0; acc[nm][1] *= sr0;
        acc[nm][2] *= sr1; acc[nm][3] *= sr1;
    }

    const int sw_idx = eid * (L >> 5) + (blk << 2) + (lane >> 3);
    const uint32_t sw_w2_out = w2_sign_out[sw_idx];
    const int bit0 = (lane & 7) << 2;
    const int idx  = lane << 2;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int p_base = pass << 5;
        if (p_base >= cnt) break;
        __syncthreads();
        if (wm == pass) {
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int lm0 = (nm << 3) + (c << 1);
                smem.z[lm0][local_r0]     = acc[nm][0];
                smem.z[lm0][local_r1]     = acc[nm][2];
                smem.z[lm0 + 1][local_r0] = acc[nm][1];
                smem.z[lm0 + 1][local_r1] = acc[nm][3];
            }
        }
        __syncthreads();

        const int p_cnt = min(32, cnt - p_base);
        for (int lm = warp_id; lm < p_cnt; lm += 16) {
            float4 z4 = *reinterpret_cast<const float4*>(&smem.z[lm][idx]);
            float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
            wht128_warp(v0, v1, v2, v3);
            apply_signs4(v0, v1, v2, v3, sw_w2_out, bit0);
            int slot_m = start + p_base + lm;
            int tok = gather_tok[slot_m];
            float wt = gather_wt[slot_m];
            float* dst = out_accum_f32 + static_cast<int64_t>(tok) * L + (blk << 7) + idx;
            atomicAdd(dst + 0, v0 * wt);
            atomicAdd(dst + 1, v1 * wt);
            atomicAdd(dst + 2, v2 * wt);
            atomicAdd(dst + 3, v3 * wt);
        }
    }
}
// ============================================================================
// 4C. Adaptive Hybrid Prefill128 MoE Kernels (CHUNK_M=128 for hot chunks cnt in 65..128!)
//     - 4 M-warps (32 rows each) x 4 N-warps (2 N16 tiles each) -> 16 MMAs per 1 decode!
//     - Single __syncthreads() per K64, 2x fewer expert weight DRAM reads vs prefill64!
// ============================================================================
__global__ void __launch_bounds__(512, 1) fitq_moe_w1_a8_imma_prefill128_kernel(
    const uint32_t* __restrict__ x_q,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ gather_tok,
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const uint32_t* __restrict__ w1_streams,
    const float* __restrict__ w1_srow,
    const uint32_t* __restrict__ w1_sign_out,
    const uint32_t* __restrict__ w2_sign_in,
    uint32_t* __restrict__ inter_q,
    float* __restrict__ inter_sc,
    int H, int L, float clamp_scale)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count; // 65..128

    constexpr int W_WORDS   = 28;
    constexpr int K32_WORDS = 56;
    constexpr int K32_V4    = 14;
    constexpr int A_STRIDE  = 20;

    const int blk     = blockIdx.x; // 0 .. H/128 - 1
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..15
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int dw_n = warp_id & 7;
    const int dw_k = warp_id >> 3;
    const int wm   = warp_id >> 2; // 0..3 (32 rows each -> 128 rows!)
    const int wn   = warp_id & 3;  // 0..3 (2 N16 tiles each -> 128 cols!)

    const int k_tiles       = L >> 4;
    const int n_kb          = L >> 7;
    const int n_tiles_per_e = H >> 4;
    const int k_q_stride    = L >> 2;
    const int total_k64     = n_kb * 2;

    union SharedMem {
        struct {
            alignas(16) uint32_t raw[16][K32_WORDS];    // 3,584 B
            alignas(16) uint32_t a[2][128][A_STRIDE];   // 20,480 B
            alignas(16) uint4    w[2][2][8][32];        // 16,384 B
            int32_t              tok[128];              // 512 B
            float                asc[128];              // 512 B -> total 41,472 B (<= 48 KiB!)
        } pipe;
        float z[32][132];
    };
    __shared__ SharedMem smem;

    if (tid < 128) {
        smem.pipe.tok[tid] = (tid < cnt) ? gather_tok[start + tid] : -1;
    }
    __syncthreads();

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const int my_nt = (blk << 3) + dw_n;
    const uint32_t* my_tile_row = w1_streams
        + ((static_cast<int64_t>(eid) * n_tiles_per_e + my_nt) * k_tiles + (dw_k << 1)) * W_WORDS;

    const int a_row  = tid >> 2;       // 0..127
    const int a_q4   = (tid & 3) << 2; // 0, 4, 8, 12
    const int a_tok  = smem.pipe.tok[a_row];
    const uint32_t* a_row_ptr = (a_tok >= 0) ? (x_q + static_cast<int64_t>(a_tok) * k_q_stride + a_q4) : nullptr;

    auto issue_k64 = [&](int k64, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(k64 << 2) * W_WORDS;
        if (lane < K32_V4) {
            cp_async_cg_evict_first_256(&smem.pipe.raw[warp_id][lane << 2], wsrc + (lane << 2), l2_pol);
        }
        if (a_tok >= 0) {
            cp_async_cg_l2_256(&smem.pipe.a[st][a_row][a_q4], a_row_ptr + (k64 << 4));
        } else {
            *reinterpret_cast<uint4*>(&smem.pipe.a[st][a_row][a_q4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_commit();
    };

    issue_k64(0, 0);
    cp_async_wait<0>();
    __syncwarp();
    {
        uint32_t a0, a1, a2, a3;
        fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id],           g, c, a0, a1);
        fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id] + W_WORDS, g, c, a2, a3);
        smem.pipe.w[0][dw_k][dw_n][lane] = make_uint4(a0, a1, a2, a3);
    }
    if (total_k64 > 1) {
        issue_k64(1, 1);
    }
    __syncthreads();

    float acc[2][4][4];
    int32_t d[2][4][4];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
            d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
        }
    }

    const int m_warp_off = wm << 5;
    const int n_warp_tile0 = wn << 1;

    for (int k64 = 0; k64 < total_k64; ++k64) {
        const int st  = k64 & 1;
        const int nxt = st ^ 1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k_off = kk << 3;
            const uint4 wa0 = smem.pipe.w[st][kk][n_warp_tile0][lane];
            const uint4 wa1 = smem.pipe.w[st][kk][n_warp_tile0 + 1][lane];
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int rm = m_warp_off + (nm << 3) + g;
                uint32_t b0 = smem.pipe.a[st][rm][k_off + c];
                uint32_t b1 = smem.pipe.a[st][rm][k_off + c + 4];
                mma_m16n8k32_s8(d[0][nm][0], d[0][nm][1], d[0][nm][2], d[0][nm][3],
                                wa0.x, wa0.y, wa0.z, wa0.w, b0, b1);
                mma_m16n8k32_s8(d[1][nm][0], d[1][nm][1], d[1][nm][2], d[1][nm][3],
                                wa1.x, wa1.y, wa1.z, wa1.w, b0, b1);
            }
        }

        if ((k64 & 1) == 0) {
            if (tid < 128) {
                int t = smem.pipe.tok[tid];
                smem.pipe.asc[tid] = (t >= 0) ? x_sc[static_cast<int64_t>(t) * n_kb + (k64 >> 1)] : 0.0f;
            }
        } else {
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int lm0 = m_warp_off + (nm << 3) + (c << 1);
                float sc0 = smem.pipe.asc[lm0];
                float sc1 = smem.pipe.asc[lm0 + 1];
                #pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    acc[nn][nm][0] = fmaf(static_cast<float>(d[nn][nm][0]), sc0, acc[nn][nm][0]);
                    acc[nn][nm][1] = fmaf(static_cast<float>(d[nn][nm][1]), sc1, acc[nn][nm][1]);
                    acc[nn][nm][2] = fmaf(static_cast<float>(d[nn][nm][2]), sc0, acc[nn][nm][2]);
                    acc[nn][nm][3] = fmaf(static_cast<float>(d[nn][nm][3]), sc1, acc[nn][nm][3]);
                    d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
                }
            }
        }

        if (k64 + 1 < total_k64) {
            cp_async_wait<0>();
            __syncwarp();
            uint32_t a0, a1, a2, a3;
            fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id],           g, c, a0, a1);
            fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id] + W_WORDS, g, c, a2, a3);
            smem.pipe.w[nxt][dw_k][dw_n][lane] = make_uint4(a0, a1, a2, a3);
        }
        __syncthreads();
        if (k64 + 2 < total_k64) {
            issue_k64(k64 + 2, st);
        }
    }

    float sr[2][2];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        int r0 = (blk << 7) + ((n_warp_tile0 + nn) << 4) + (g << 1);
        sr[nn][0] = w1_srow[static_cast<int64_t>(eid) * H + r0];
        sr[nn][1] = w1_srow[static_cast<int64_t>(eid) * H + r0 + 1];
    }
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            acc[nn][nm][0] *= sr[nn][0]; acc[nn][nm][1] *= sr[nn][0];
            acc[nn][nm][2] *= sr[nn][1]; acc[nn][nm][3] *= sr[nn][1];
        }
    }

    const int sw_idx = eid * (H >> 5) + (blk << 2) + (lane >> 3);
    const uint32_t sw_w1_out = w1_sign_out[sw_idx];
    const uint32_t sw_w2_in  = w2_sign_in[sw_idx];
    const int bit0 = (lane & 7) << 2;
    const int idx  = lane << 2;
    const int h_q_stride = H >> 2;
    const int h_kb = H >> 7;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int p_base = pass << 5;
        if (p_base >= cnt) break;
        __syncthreads();
        if (wm == pass) {
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                int lr0 = ((n_warp_tile0 + nn) << 4) + (g << 1);
                #pragma unroll
                for (int nm = 0; nm < 4; ++nm) {
                    int lm0 = (nm << 3) + (c << 1);
                    smem.z[lm0][lr0]         = acc[nn][nm][0];
                    smem.z[lm0][lr0 + 1]     = acc[nn][nm][2];
                    smem.z[lm0 + 1][lr0]     = acc[nn][nm][1];
                    smem.z[lm0 + 1][lr0 + 1] = acc[nn][nm][3];
                }
            }
        }
        __syncthreads();

        const int p_cnt = min(32, cnt - p_base);
        for (int lm = warp_id; lm < p_cnt; lm += 16) {
            float4 z4 = *reinterpret_cast<const float4*>(&smem.z[lm][idx]);
            float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
            wht128_warp(v0, v1, v2, v3);
            apply_signs4(v0, v1, v2, v3, sw_w1_out, bit0);
            v0 = clamped_relu2(v0, clamp_scale);
            v1 = clamped_relu2(v1, clamp_scale);
            v2 = clamped_relu2(v2, clamp_scale);
            v3 = clamped_relu2(v3, clamp_scale);
            apply_signs4(v0, v1, v2, v3, sw_w2_in, bit0);
            wht128_warp(v0, v1, v2, v3);
            float sc = 0.0f;
            int32_t bsum = 0;
            uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
            int slot_m = start + p_base + lm;
            inter_q[static_cast<int64_t>(slot_m) * h_q_stride + (blk << 5) + lane] = packed;
            if (lane == 0) inter_sc[static_cast<int64_t>(slot_m) * h_kb + blk] = sc;
        }
    }
}

__global__ void __launch_bounds__(512, 1) fitq_moe_w2_a8_imma_prefill128_kernel(
    const uint32_t* __restrict__ inter_q,
    const float* __restrict__ inter_sc,
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const int32_t* __restrict__ gather_tok,
    const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams,
    const float* __restrict__ w2_srow,
    const uint32_t* __restrict__ w2_sign_out,
    float* __restrict__ out_accum_f32,
    int H, int L)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count;

    constexpr int W_WORDS   = 28;
    constexpr int K32_WORDS = 56;
    constexpr int K32_V4    = 14;
    constexpr int A_STRIDE  = 20;

    const int blk     = blockIdx.x; // 0 .. L/128 - 1
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int dw_n = warp_id & 7;
    const int dw_k = warp_id >> 3;
    const int wm   = warp_id >> 2;
    const int wn   = warp_id & 3;

    const int k_tiles       = H >> 4;
    const int n_kb          = H >> 7;
    const int n_tiles_per_e = L >> 4;
    const int k_q_stride    = H >> 2;
    const int total_k64     = n_kb * 2;

    union SharedMem {
        struct {
            alignas(16) uint32_t raw[16][K32_WORDS];
            alignas(16) uint32_t a[2][128][A_STRIDE];
            alignas(16) uint4    w[2][2][8][32];
            float                asc[128];
        } pipe;
        float z[32][132];
    };
    __shared__ SharedMem smem;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const int my_nt = (blk << 3) + dw_n;
    const uint32_t* my_tile_row = w2_streams
        + ((static_cast<int64_t>(eid) * n_tiles_per_e + my_nt) * k_tiles + (dw_k << 1)) * W_WORDS;

    const int a_row    = tid >> 2;       // 0..127
    const int a_q4     = (tid & 3) << 2; // 0, 4, 8, 12
    const bool a_valid = (a_row < cnt);
    const uint32_t* a_row_ptr = a_valid ? (inter_q + static_cast<int64_t>(start + a_row) * k_q_stride + a_q4) : nullptr;

    auto issue_k64 = [&](int k64, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(k64 << 2) * W_WORDS;
        if (lane < K32_V4) {
            cp_async_cg_evict_first_256(&smem.pipe.raw[warp_id][lane << 2], wsrc + (lane << 2), l2_pol);
        }
        if (a_valid) {
            cp_async_cg_l2_256(&smem.pipe.a[st][a_row][a_q4], a_row_ptr + (k64 << 4));
        } else {
            *reinterpret_cast<uint4*>(&smem.pipe.a[st][a_row][a_q4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_commit();
    };

    issue_k64(0, 0);
    cp_async_wait<0>();
    __syncwarp();
    {
        uint32_t a0, a1, a2, a3;
        fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id],           g, c, a0, a1);
        fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id] + W_WORDS, g, c, a2, a3);
        smem.pipe.w[0][dw_k][dw_n][lane] = make_uint4(a0, a1, a2, a3);
    }
    if (total_k64 > 1) {
        issue_k64(1, 1);
    }
    __syncthreads();

    float acc[2][4][4];
    int32_t d[2][4][4];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
            d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
        }
    }

    const int m_warp_off = wm << 5;
    const int n_warp_tile0 = wn << 1;

    for (int k64 = 0; k64 < total_k64; ++k64) {
        const int st  = k64 & 1;
        const int nxt = st ^ 1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k_off = kk << 3;
            const uint4 wa0 = smem.pipe.w[st][kk][n_warp_tile0][lane];
            const uint4 wa1 = smem.pipe.w[st][kk][n_warp_tile0 + 1][lane];
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int rm = m_warp_off + (nm << 3) + g;
                uint32_t b0 = smem.pipe.a[st][rm][k_off + c];
                uint32_t b1 = smem.pipe.a[st][rm][k_off + c + 4];
                mma_m16n8k32_s8(d[0][nm][0], d[0][nm][1], d[0][nm][2], d[0][nm][3],
                                wa0.x, wa0.y, wa0.z, wa0.w, b0, b1);
                mma_m16n8k32_s8(d[1][nm][0], d[1][nm][1], d[1][nm][2], d[1][nm][3],
                                wa1.x, wa1.y, wa1.z, wa1.w, b0, b1);
            }
        }

        if ((k64 & 1) == 0) {
            if (tid < 128) {
                smem.pipe.asc[tid] = (tid < cnt) ? inter_sc[static_cast<int64_t>(start + tid) * n_kb + (k64 >> 1)] : 0.0f;
            }
        } else {
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) {
                int lm0 = m_warp_off + (nm << 3) + (c << 1);
                float sc0 = smem.pipe.asc[lm0];
                float sc1 = smem.pipe.asc[lm0 + 1];
                #pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    acc[nn][nm][0] = fmaf(static_cast<float>(d[nn][nm][0]), sc0, acc[nn][nm][0]);
                    acc[nn][nm][1] = fmaf(static_cast<float>(d[nn][nm][1]), sc1, acc[nn][nm][1]);
                    acc[nn][nm][2] = fmaf(static_cast<float>(d[nn][nm][2]), sc0, acc[nn][nm][2]);
                    acc[nn][nm][3] = fmaf(static_cast<float>(d[nn][nm][3]), sc1, acc[nn][nm][3]);
                    d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
                }
            }
        }

        if (k64 + 1 < total_k64) {
            cp_async_wait<0>();
            __syncwarp();
            uint32_t a0, a1, a2, a3;
            fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id],           g, c, a0, a1);
            fitq_decode_optc_s8<1>(smem.pipe.raw[warp_id] + W_WORDS, g, c, a2, a3);
            smem.pipe.w[nxt][dw_k][dw_n][lane] = make_uint4(a0, a1, a2, a3);
        }
        __syncthreads();
        if (k64 + 2 < total_k64) {
            issue_k64(k64 + 2, st);
        }
    }

    float sr[2][2];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        int r0 = (blk << 7) + ((n_warp_tile0 + nn) << 4) + (g << 1);
        sr[nn][0] = w2_srow[static_cast<int64_t>(eid) * L + r0];
        sr[nn][1] = w2_srow[static_cast<int64_t>(eid) * L + r0 + 1];
    }
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            acc[nn][nm][0] *= sr[nn][0]; acc[nn][nm][1] *= sr[nn][0];
            acc[nn][nm][2] *= sr[nn][1]; acc[nn][nm][3] *= sr[nn][1];
        }
    }

    const int sw_idx = eid * (L >> 5) + (blk << 2) + (lane >> 3);
    const uint32_t sw_w2_out = w2_sign_out[sw_idx];
    const int bit0 = (lane & 7) << 2;
    const int idx  = lane << 2;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int p_base = pass << 5;
        if (p_base >= cnt) break;
        __syncthreads();
        if (wm == pass) {
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                int lr0 = ((n_warp_tile0 + nn) << 4) + (g << 1);
                #pragma unroll
                for (int nm = 0; nm < 4; ++nm) {
                    int lm0 = (nm << 3) + (c << 1);
                    smem.z[lm0][lr0]         = acc[nn][nm][0];
                    smem.z[lm0][lr0 + 1]     = acc[nn][nm][2];
                    smem.z[lm0 + 1][lr0]     = acc[nn][nm][1];
                    smem.z[lm0 + 1][lr0 + 1] = acc[nn][nm][3];
                }
            }
        }
        __syncthreads();

        const int p_cnt = min(32, cnt - p_base);
        for (int lm = warp_id; lm < p_cnt; lm += 16) {
            float4 z4 = *reinterpret_cast<const float4*>(&smem.z[lm][idx]);
            float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
            wht128_warp(v0, v1, v2, v3);
            apply_signs4(v0, v1, v2, v3, sw_w2_out, bit0);
            int slot_m = start + p_base + lm;
            int tok = gather_tok[slot_m];
            float wt = gather_wt[slot_m];
            float* dst = out_accum_f32 + static_cast<int64_t>(tok) * L + (blk << 7) + idx;
            atomicAdd(dst + 0, v0 * wt);
            atomicAdd(dst + 1, v1 * wt);
            atomicAdd(dst + 2, v2 * wt);
            atomicAdd(dst + 3, v3 * wt);
        }
    }
}

// ============================================================================
// 4D. Round 12 K128 Dynamic-SMEM (78.3 KiB, GB10 99 KiB opt-in) Prefill MoE Kernels
//     - 1 __syncthreads() per K128 (32 MMAs/warp -> 2x fewer barriers, 2x DRAM MLP!)
//     - Zero-once padding of a[0..1][cnt..127] before loop (eliminates ~9M SMEM store bank conflicts!)
//     - Warp-balanced A loading across all 512 threads (eliminates W2 warp skew & 4.12 barrier stall!)
//     - Warp-uniform interleaved 8-row active-fragment MMA skipping (0 predicated IMMAs, 0 spills!)
//     - 1-pass smem.z[128][132] epilogue (2 barriers instead of 8!)
//     - Zero-atomic coalesced o_grouped BF16 output + deterministic FP32 reduction (0 new RAM!)
// ============================================================================
struct FitqMoeK128PipeSmem {
    alignas(16) uint32_t raw[16][112];   // 7,168 B (4 fq3p5 tiles/warp = 112 uint32s)
    alignas(16) uint32_t a[2][128][36];  // 36,864 B (K128 = 32 uint32s, padded to 36 for 0 bank conflicts)
    alignas(16) uint4    w[2][4][8][32]; // 32,768 B (2 stages x 4 K32 x 8 N16 x 32 lanes)
    int32_t              tok[128];       // 512 B
    float                asc[2][128];    // 1,024 B -> Total = 78,336 B (<= 99 KiB opt-in!)
};
static constexpr size_t FITQ_MOE_K128_SMEM_BYTES =
    (sizeof(FitqMoeK128PipeSmem) > (128ULL * 132ULL * sizeof(float)))
        ? sizeof(FitqMoeK128PipeSmem)
        : (128ULL * 132ULL * sizeof(float));

template <int N_ACT, int ROW_SH = 5>
__device__ __forceinline__ void fitq_moe_mma_k128_block(
    int32_t (&d)[2][4][4],
    const uint4 (&w_stage)[4][8][32],
    const uint32_t (*a_stage)[36],
    int wm, int n_warp_tile0, int g, int c, int lane)
{
    if constexpr (N_ACT == 0) return;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const int k_off = kk << 3;
        const uint4 wa0 = w_stage[kk][n_warp_tile0][lane];
        const uint4 wa1 = w_stage[kk][n_warp_tile0 + 1][lane];
        #pragma unroll
        for (int nm = 0; nm < N_ACT; ++nm) {
            int rm = (nm << ROW_SH) + (wm << 3) + g;
            uint32_t b0 = a_stage[rm][k_off + c];
            uint32_t b1 = a_stage[rm][k_off + c + 4];
            mma_m16n8k32_s8(d[0][nm][0], d[0][nm][1], d[0][nm][2], d[0][nm][3],
                            wa0.x, wa0.y, wa0.z, wa0.w, b0, b1);
            mma_m16n8k32_s8(d[1][nm][0], d[1][nm][1], d[1][nm][2], d[1][nm][3],
                            wa1.x, wa1.y, wa1.z, wa1.w, b0, b1);
        }
    }
}

__global__ void __launch_bounds__(512, 1) fitq_moe_w1_a8_imma_prefill_k128_kernel(
    const uint32_t* __restrict__ x_q,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ gather_tok,
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const uint32_t* __restrict__ w1_streams,
    const float* __restrict__ w1_srow,
    const uint32_t* __restrict__ w1_sign_out,
    const uint32_t* __restrict__ w2_sign_in,
    uint32_t* __restrict__ inter_q,
    float* __restrict__ inter_sc,
    int H, int L, float clamp_scale)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count; // 1..128

    extern __shared__ uint8_t smem_raw[];
    FitqMoeK128PipeSmem& pipe = *reinterpret_cast<FitqMoeK128PipeSmem*>(smem_raw);
    float (*z_smem)[132] = reinterpret_cast<float (*)[132]>(smem_raw);

    constexpr int W_WORDS = 28;
    constexpr int K64_V4  = 28;

    const int blk     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int dw_n = warp_id & 7;
    const int dw_k = warp_id >> 3;
    const int wm   = warp_id >> 2;
    const int wn   = warp_id & 3;

    const int k_tiles       = L >> 4;
    const int n_kb          = L >> 7;
    const int n_tiles_per_e = H >> 4;
    const int k_q_stride    = L >> 2;

    if (tid < 128) {
        pipe.tok[tid] = (tid < cnt) ? gather_tok[start + tid] : -1;
    }
    for (int row = cnt + warp_id; row < 128; row += 16) {
        pipe.a[0][row][lane] = 0u;
        pipe.a[1][row][lane] = 0u;
    }
    __syncthreads();

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const int my_nt = (blk << 3) + dw_n;
    const uint32_t* my_tile_row = w1_streams
        + ((static_cast<int64_t>(eid) * n_tiles_per_e + my_nt) * k_tiles + (dw_k << 2)) * W_WORDS;

    const int n_a_loads = cnt << 3;
    int a_row0 = -1, a_q4_0 = 0, a_row1 = -1, a_q4_1 = 0;
    const uint32_t* a_ptr0 = nullptr;
    const uint32_t* a_ptr1 = nullptr;
    if (tid < n_a_loads) {
        a_row0 = tid >> 3;
        a_q4_0 = (tid & 7) << 2;
        a_ptr0 = x_q + static_cast<int64_t>(pipe.tok[a_row0]) * k_q_stride + a_q4_0;
    }
    if (tid + 512 < n_a_loads) {
        int idx = tid + 512;
        a_row1 = idx >> 3;
        a_q4_1 = (idx & 7) << 2;
        a_ptr1 = x_q + static_cast<int64_t>(pipe.tok[a_row1]) * k_q_stride + a_q4_1;
    }

    auto issue_k128 = [&](int kb, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(kb << 3) * W_WORDS;
        if (lane < K64_V4) {
            cp_async_cg_evict_first_256(&pipe.raw[warp_id][lane << 2], wsrc + (lane << 2), l2_pol);
        }
        if (a_ptr0 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row0][a_q4_0], a_ptr0 + (kb << 5));
        if (a_ptr1 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row1][a_q4_1], a_ptr1 + (kb << 5));
        cp_async_commit();
    };
    auto decode_k128_to_w = [&](int st) {
        uint32_t a0, a1, a2, a3;
        fitq_decode_optc_s8<1>(pipe.raw[warp_id],               g, c, a0, a1);
        fitq_decode_optc_s8<1>(pipe.raw[warp_id] + W_WORDS,     g, c, a2, a3);
        pipe.w[st][(dw_k << 1)    ][dw_n][lane] = make_uint4(a0, a1, a2, a3);
        fitq_decode_optc_s8<1>(pipe.raw[warp_id] + 2 * W_WORDS, g, c, a0, a1);
        fitq_decode_optc_s8<1>(pipe.raw[warp_id] + 3 * W_WORDS, g, c, a2, a3);
        pipe.w[st][(dw_k << 1) + 1][dw_n][lane] = make_uint4(a0, a1, a2, a3);
    };

    issue_k128(0, 0);
    if (tid < 128) {
        int tk = pipe.tok[tid];
        pipe.asc[0][tid] = (tk >= 0) ? x_sc[static_cast<int64_t>(tk) * n_kb + 0] : 0.0f;
    }
    cp_async_wait<0>();
    __syncwarp();
    decode_k128_to_w(0);
    if (n_kb > 1) {
        issue_k128(1, 1);
        if (tid < 128) {
            int tk = pipe.tok[tid];
            pipe.asc[1][tid] = (tk >= 0) ? x_sc[static_cast<int64_t>(tk) * n_kb + 1] : 0.0f;
        }
    }
    __syncthreads();

    float acc[2][4][4];
    int32_t d[2][4][4];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
            d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
        }
    }

    const int n_warp_tile0 = wn << 1;
    const int n_act = __shfl_sync(0xffffffffu,
        ((cnt > (wm << 3)) ? min(4, ((cnt - 1 - (wm << 3)) >> 5) + 1) : 0), 0);

    for (int kb = 0; kb < n_kb; ++kb) {
        const int st  = kb & 1;
        const int nxt = st ^ 1;

        if (n_act == 4)      fitq_moe_mma_k128_block<4>(d, pipe.w[st], pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 3) fitq_moe_mma_k128_block<3>(d, pipe.w[st], pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 2) fitq_moe_mma_k128_block<2>(d, pipe.w[st], pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 1) fitq_moe_mma_k128_block<1>(d, pipe.w[st], pipe.a[st], wm, n_warp_tile0, g, c, lane);

        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            if (nm >= n_act) break;
            int lm0 = (nm << 5) + (wm << 3) + (c << 1);
            float sc0 = pipe.asc[st][lm0];
            float sc1 = pipe.asc[st][lm0 + 1];
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                acc[nn][nm][0] = fmaf(static_cast<float>(d[nn][nm][0]), sc0, acc[nn][nm][0]);
                acc[nn][nm][1] = fmaf(static_cast<float>(d[nn][nm][1]), sc1, acc[nn][nm][1]);
                acc[nn][nm][2] = fmaf(static_cast<float>(d[nn][nm][2]), sc0, acc[nn][nm][2]);
                acc[nn][nm][3] = fmaf(static_cast<float>(d[nn][nm][3]), sc1, acc[nn][nm][3]);
                d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
            }
        }

        if (kb + 1 < n_kb) {
            cp_async_wait<0>();
            __syncwarp();
            decode_k128_to_w(nxt);
        }
        __syncthreads();
        if (kb + 2 < n_kb) {
            issue_k128(kb + 2, st);
            if (tid < 128) {
                int tk = pipe.tok[tid];
                pipe.asc[st][tid] = (tk >= 0) ? x_sc[static_cast<int64_t>(tk) * n_kb + (kb + 2)] : 0.0f;
            }
        }
    }

    float sr[2][2];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        int r0 = (blk << 7) + ((n_warp_tile0 + nn) << 4) + (g << 1);
        sr[nn][0] = w1_srow[static_cast<int64_t>(eid) * H + r0];
        sr[nn][1] = w1_srow[static_cast<int64_t>(eid) * H + r0 + 1];
    }
    __syncthreads();
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) {
        if (nm >= n_act) break;
        int lm0 = (nm << 5) + (wm << 3) + (c << 1);
        #pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            int lr0 = ((n_warp_tile0 + nn) << 4) + (g << 1);
            z_smem[lm0][lr0]         = acc[nn][nm][0] * sr[nn][0];
            z_smem[lm0][lr0 + 1]     = acc[nn][nm][2] * sr[nn][1];
            z_smem[lm0 + 1][lr0]     = acc[nn][nm][1] * sr[nn][0];
            z_smem[lm0 + 1][lr0 + 1] = acc[nn][nm][3] * sr[nn][1];
        }
    }
    __syncthreads();

    const int sw_idx = eid * (H >> 5) + (blk << 2) + (lane >> 3);
    const uint32_t sw_w1_out = w1_sign_out[sw_idx];
    const uint32_t sw_w2_in  = w2_sign_in[sw_idx];
    const int bit0 = (lane & 7) << 2;
    const int idx  = lane << 2;
    const int h_q_stride = H >> 2;
    const int h_kb = H >> 7;

    for (int lm = warp_id; lm < cnt; lm += 16) {
        float4 z4 = *reinterpret_cast<const float4*>(&z_smem[lm][idx]);
        float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
        wht128_warp(v0, v1, v2, v3);
        apply_signs4(v0, v1, v2, v3, sw_w1_out, bit0);
        v0 = clamped_relu2(v0, clamp_scale);
        v1 = clamped_relu2(v1, clamp_scale);
        v2 = clamped_relu2(v2, clamp_scale);
        v3 = clamped_relu2(v3, clamp_scale);
        apply_signs4(v0, v1, v2, v3, sw_w2_in, bit0);
        wht128_warp(v0, v1, v2, v3);
        float sc = 0.0f;
        int32_t bsum = 0;
        uint32_t packed = quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
        int slot_m = start + lm;
        inter_q[static_cast<int64_t>(slot_m) * h_q_stride + (blk << 5) + lane] = packed;
        if (lane == 0) inter_sc[static_cast<int64_t>(slot_m) * h_kb + blk] = sc;
    }
}

template <bool WRITE_OGROUPED>
__global__ void __launch_bounds__(512, 1) fitq_moe_w2_a8_imma_prefill_k128_kernel(
    const uint32_t* __restrict__ inter_q,
    const float* __restrict__ inter_sc,
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const int32_t* __restrict__ gather_tok,
    const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams,
    const float* __restrict__ w2_srow,
    const uint32_t* __restrict__ w2_sign_out,
    float* __restrict__ out_accum_f32,
    __nv_bfloat16* __restrict__ o_grouped_bf16,
    int H, int L)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count;

    extern __shared__ uint8_t smem_raw[];
    FitqMoeK128PipeSmem& pipe = *reinterpret_cast<FitqMoeK128PipeSmem*>(smem_raw);
    float (*z_smem)[132] = reinterpret_cast<float (*)[132]>(smem_raw);

    constexpr int W_WORDS = 28;
    constexpr int K64_V4  = 28;

    const int blk     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int dw_n = warp_id & 7;
    const int dw_k = warp_id >> 3;
    const int wm   = warp_id >> 2;
    const int wn   = warp_id & 3;

    const int k_tiles       = H >> 4;
    const int n_kb          = H >> 7;
    const int n_tiles_per_e = L >> 4;
    const int k_q_stride    = H >> 2;

    for (int row = cnt + warp_id; row < 128; row += 16) {
        pipe.a[0][row][lane] = 0u;
        pipe.a[1][row][lane] = 0u;
    }
    __syncthreads();

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const int my_nt = (blk << 3) + dw_n;
    const uint32_t* my_tile_row = w2_streams
        + ((static_cast<int64_t>(eid) * n_tiles_per_e + my_nt) * k_tiles + (dw_k << 2)) * W_WORDS;

    const int n_a_loads = cnt << 3;
    int a_row0 = -1, a_q4_0 = 0, a_row1 = -1, a_q4_1 = 0;
    const uint32_t* a_ptr0 = nullptr;
    const uint32_t* a_ptr1 = nullptr;
    if (tid < n_a_loads) {
        a_row0 = tid >> 3;
        a_q4_0 = (tid & 7) << 2;
        a_ptr0 = inter_q + static_cast<int64_t>(start + a_row0) * k_q_stride + a_q4_0;
    }
    if (tid + 512 < n_a_loads) {
        int idx = tid + 512;
        a_row1 = idx >> 3;
        a_q4_1 = (idx & 7) << 2;
        a_ptr1 = inter_q + static_cast<int64_t>(start + a_row1) * k_q_stride + a_q4_1;
    }

    auto issue_k128 = [&](int kb, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(kb << 3) * W_WORDS;
        if (lane < K64_V4) {
            cp_async_cg_evict_first_256(&pipe.raw[warp_id][lane << 2], wsrc + (lane << 2), l2_pol);
        }
        if (a_ptr0 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row0][a_q4_0], a_ptr0 + (kb << 5));
        if (a_ptr1 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row1][a_q4_1], a_ptr1 + (kb << 5));
        cp_async_commit();
    };
    auto decode_k128_to_w = [&](int st) {
        uint32_t a0, a1, a2, a3;
        fitq_decode_optc_s8<1>(pipe.raw[warp_id],               g, c, a0, a1);
        fitq_decode_optc_s8<1>(pipe.raw[warp_id] + W_WORDS,     g, c, a2, a3);
        pipe.w[st][(dw_k << 1)    ][dw_n][lane] = make_uint4(a0, a1, a2, a3);
        fitq_decode_optc_s8<1>(pipe.raw[warp_id] + 2 * W_WORDS, g, c, a0, a1);
        fitq_decode_optc_s8<1>(pipe.raw[warp_id] + 3 * W_WORDS, g, c, a2, a3);
        pipe.w[st][(dw_k << 1) + 1][dw_n][lane] = make_uint4(a0, a1, a2, a3);
    };

    issue_k128(0, 0);
    if (tid < 128) {
        pipe.asc[0][tid] = (tid < cnt) ? inter_sc[static_cast<int64_t>(start + tid) * n_kb + 0] : 0.0f;
    }
    cp_async_wait<0>();
    __syncwarp();
    decode_k128_to_w(0);
    if (n_kb > 1) {
        issue_k128(1, 1);
        if (tid < 128) {
            pipe.asc[1][tid] = (tid < cnt) ? inter_sc[static_cast<int64_t>(start + tid) * n_kb + 1] : 0.0f;
        }
    }
    __syncthreads();

    float acc[2][4][4];
    int32_t d[2][4][4];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
            d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
        }
    }

    const int n_warp_tile0 = wn << 1;
    const int n_act = __shfl_sync(0xffffffffu,
        ((cnt > (wm << 3)) ? min(4, ((cnt - 1 - (wm << 3)) >> 5) + 1) : 0), 0);

    for (int kb = 0; kb < n_kb; ++kb) {
        const int st  = kb & 1;
        const int nxt = st ^ 1;

        if (n_act == 4)      fitq_moe_mma_k128_block<4>(d, pipe.w[st], pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 3) fitq_moe_mma_k128_block<3>(d, pipe.w[st], pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 2) fitq_moe_mma_k128_block<2>(d, pipe.w[st], pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 1) fitq_moe_mma_k128_block<1>(d, pipe.w[st], pipe.a[st], wm, n_warp_tile0, g, c, lane);

        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            if (nm >= n_act) break;
            int lm0 = (nm << 5) + (wm << 3) + (c << 1);
            float sc0 = pipe.asc[st][lm0];
            float sc1 = pipe.asc[st][lm0 + 1];
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                acc[nn][nm][0] = fmaf(static_cast<float>(d[nn][nm][0]), sc0, acc[nn][nm][0]);
                acc[nn][nm][1] = fmaf(static_cast<float>(d[nn][nm][1]), sc1, acc[nn][nm][1]);
                acc[nn][nm][2] = fmaf(static_cast<float>(d[nn][nm][2]), sc0, acc[nn][nm][2]);
                acc[nn][nm][3] = fmaf(static_cast<float>(d[nn][nm][3]), sc1, acc[nn][nm][3]);
                d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
            }
        }

        if (kb + 1 < n_kb) {
            cp_async_wait<0>();
            __syncwarp();
            decode_k128_to_w(nxt);
        }
        __syncthreads();
        if (kb + 2 < n_kb) {
            issue_k128(kb + 2, st);
            if (tid < 128) {
                pipe.asc[st][tid] = (tid < cnt) ? inter_sc[static_cast<int64_t>(start + tid) * n_kb + (kb + 2)] : 0.0f;
            }
        }
    }

    float sr[2][2];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        int r0 = (blk << 7) + ((n_warp_tile0 + nn) << 4) + (g << 1);
        sr[nn][0] = w2_srow[static_cast<int64_t>(eid) * L + r0];
        sr[nn][1] = w2_srow[static_cast<int64_t>(eid) * L + r0 + 1];
    }
    __syncthreads();
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) {
        if (nm >= n_act) break;
        int lm0 = (nm << 5) + (wm << 3) + (c << 1);
        #pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            int lr0 = ((n_warp_tile0 + nn) << 4) + (g << 1);
            z_smem[lm0][lr0]         = acc[nn][nm][0] * sr[nn][0];
            z_smem[lm0][lr0 + 1]     = acc[nn][nm][2] * sr[nn][1];
            z_smem[lm0 + 1][lr0]     = acc[nn][nm][1] * sr[nn][0];
            z_smem[lm0 + 1][lr0 + 1] = acc[nn][nm][3] * sr[nn][1];
        }
    }
    __syncthreads();

    const int sw_idx = eid * (L >> 5) + (blk << 2) + (lane >> 3);
    const uint32_t sw_w2_out = w2_sign_out[sw_idx];
    const int bit0 = (lane & 7) << 2;
    const int idx  = lane << 2;

    for (int lm = warp_id; lm < cnt; lm += 16) {
        float4 z4 = *reinterpret_cast<const float4*>(&z_smem[lm][idx]);
        float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
        wht128_warp(v0, v1, v2, v3);
        apply_signs4(v0, v1, v2, v3, sw_w2_out, bit0);
        int slot_m = start + lm;
        float wt = gather_wt[slot_m];
        if constexpr (WRITE_OGROUPED) {
            __nv_bfloat162 r01 = __floats2bfloat162_rn(v0 * wt, v1 * wt);
            __nv_bfloat162 r23 = __floats2bfloat162_rn(v2 * wt, v3 * wt);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&r01);
            u.y = *reinterpret_cast<const uint32_t*>(&r23);
            *reinterpret_cast<uint2*>(o_grouped_bf16 + static_cast<int64_t>(slot_m) * L + (blk << 7) + idx) = u;
        } else {
            int tok = gather_tok[slot_m];
            float* dst = out_accum_f32 + static_cast<int64_t>(tok) * L + (blk << 7) + idx;
            atomicAdd(dst + 0, v0 * wt);
            atomicAdd(dst + 1, v1 * wt);
            atomicAdd(dst + 2, v2 * wt);
            atomicAdd(dst + 3, v3 * wt);
        }
    }
}

// ============================================================================
// Round 16 (TP=4): 64-row chunks, 256 threads, TWO CTAs per SM. The K128 kernels above own a whole SM, so the tensor
// cores idle through every prologue, epilogue and load stall; with two resident CTAs one computes while the other waits.
// ============================================================================
struct FitqMoeM64PipeSmem {
    alignas(16) uint32_t raw[2][8][224]; // 14,336 B (8 fq3p5 tiles/warp x 2 stages)
    alignas(16) uint32_t a[2][64][36];   // 18,432 B
    alignas(16) uint4    w[4][8][32];    // 16,384 B (one expanded K128 x N128 block)
    int32_t              tok[64];        //    256 B
    float                asc[2][64];     //    512 B -> 49,920 B (two CTAs fit in 100 KiB/SM)
};
static constexpr size_t FITQ_MOE_M64_SMEM_BYTES = sizeof(FitqMoeM64PipeSmem);
static_assert(FITQ_MOE_M64_SMEM_BYTES >= 64ULL * 132ULL * sizeof(float) && FITQ_MOE_M64_SMEM_BYTES <= 51200ULL,
              "MoE M64 smem must hold z[64][132] and allow two CTAs per SM");

template <bool USE_MAGIC>
__global__ void __launch_bounds__(256, 2) fitq_moe_w1_a8_imma_prefill_m64_kernel(
    const uint32_t* __restrict__ x_q,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ gather_tok,
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const uint32_t* __restrict__ w1_streams,
    const float* __restrict__ w1_srow,
    const uint32_t* __restrict__ w1_sign_out,
    const uint32_t* __restrict__ w2_sign_in,
    uint32_t* __restrict__ inter_q,
    float* __restrict__ inter_sc,
    int H, int L, float clamp_scale, int l2_mode)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count;
    const bool use_ef = (l2_mode == 0) ? true :
                        ((l2_mode == 3) ? ((cm.pad & 2) != 0) : ((cm.pad & 1) != 0)); // 1..128

    extern __shared__ uint8_t smem_raw[];
    FitqMoeM64PipeSmem& pipe = *reinterpret_cast<FitqMoeM64PipeSmem*>(smem_raw);
    float (*z_smem)[132] = reinterpret_cast<float (*)[132]>(smem_raw);

    constexpr int W_WORDS = 28;

    const int blk     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int wm   = warp_id >> 2; // 0..1: 8-row group inside each 16-row stripe
    const int wn   = warp_id & 3;

    const int k_tiles       = L >> 4;
    const int n_kb          = L >> 7;
    const int n_tiles_per_e = H >> 4;
    const int k_q_stride    = L >> 2;

    if (tid < 64) {
        pipe.tok[tid] = (tid < cnt) ? gather_tok[start + tid] : -1;
        pipe.asc[0][tid] = 0.0f;
        pipe.asc[1][tid] = 0.0f;
    }
    for (int row = cnt + warp_id; row < 64; row += 8) {
        pipe.a[0][row][lane] = 0u;
        pipe.a[1][row][lane] = 0u;
    }
    __syncthreads();

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const int my_nt = (blk << 3) + warp_id;
    const uint32_t* my_tile_row = w1_streams
        + ((static_cast<int64_t>(eid) * n_tiles_per_e + my_nt) * k_tiles) * W_WORDS;

    const int n_a_loads = cnt << 3;
    int a_row0 = -1, a_q4_0 = 0, a_row1 = -1, a_q4_1 = 0;
    const uint32_t* a_ptr0 = nullptr;
    const uint32_t* a_ptr1 = nullptr;
    if (tid < n_a_loads) {
        a_row0 = tid >> 3;
        a_q4_0 = (tid & 7) << 2;
        a_ptr0 = x_q + static_cast<int64_t>(pipe.tok[a_row0]) * k_q_stride + a_q4_0;
    }
    if (tid + 256 < n_a_loads) {
        int idx = tid + 256;
        a_row1 = idx >> 3;
        a_q4_1 = (idx & 7) << 2;
        a_ptr1 = x_q + static_cast<int64_t>(pipe.tok[a_row1]) * k_q_stride + a_q4_1;
    }

    const float* asc_ptr = (tid < cnt) ? (x_sc + static_cast<int64_t>(pipe.tok[tid]) * n_kb) : nullptr;
    auto issue_k128 = [&](int kb, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(kb << 3) * W_WORDS;
        uint32_t* wdst = pipe.raw[st][warp_id];
        if (use_ef) {
            cp_async_cg_evict_first_256(wdst + (lane << 2), wsrc + (lane << 2), l2_pol);
            if (lane < 24) cp_async_cg_evict_first_256(wdst + 128 + (lane << 2), wsrc + 128 + (lane << 2), l2_pol);
        } else {
            cp_async_cg_l2_256(wdst + (lane << 2), wsrc + (lane << 2));
            if (lane < 24) cp_async_cg_l2_256(wdst + 128 + (lane << 2), wsrc + 128 + (lane << 2));
        }
        if (a_ptr0 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row0][a_q4_0], a_ptr0 + (kb << 5));
        if (a_ptr1 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row1][a_q4_1], a_ptr1 + (kb << 5));
        if (asc_ptr != nullptr) cp_async_ca_4(&pipe.asc[st][tid], asc_ptr + kb);
        cp_async_commit();
    };
    auto decode_k128_to_w = [&](int st) {
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t* raw = pipe.raw[st][warp_id] + kk * (2 * W_WORDS);
            uint32_t a0, a1, a2, a3;
            fitq_decode_optc_s8<1>(raw,           g, c, a0, a1);
            fitq_decode_optc_s8<1>(raw + W_WORDS, g, c, a2, a3);
            pipe.w[kk][warp_id][lane] = make_uint4(a0, a1, a2, a3);
        }
    };

    issue_k128(0, 0);
    if (n_kb > 1) issue_k128(1, 1);

    constexpr int32_t D_INIT = USE_MAGIC ? 0x4B400000 : 0;
    constexpr float   MAGIC_F = 12582912.0f;

    float acc[2][4][4];
    int32_t d[2][4][4];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
            d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = D_INIT;
        }
    }

    const int n_warp_tile0 = wn << 1;
    const int n_act = __shfl_sync(0xffffffffu,
        ((cnt > (wm << 3)) ? min(4, ((cnt - 1 - (wm << 3)) >> 4) + 1) : 0), 0);

    for (int kb = 0; kb < n_kb; ++kb) {
        const int st  = kb & 1;
        // Stage st (this block) must have landed; the next block's group may stay in flight.
        if (kb + 1 < n_kb) cp_async_wait<1>();
        else               cp_async_wait<0>();
        __syncwarp();
        decode_k128_to_w(st);
        __syncthreads();

        if (n_act == 4)      fitq_moe_mma_k128_block<4, 4>(d, pipe.w, pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 3) fitq_moe_mma_k128_block<3, 4>(d, pipe.w, pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 2) fitq_moe_mma_k128_block<2, 4>(d, pipe.w, pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 1) fitq_moe_mma_k128_block<1, 4>(d, pipe.w, pipe.a[st], wm, n_warp_tile0, g, c, lane);

        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            if (nm >= n_act) break;
            int lm0 = (nm << 4) + (wm << 3) + (c << 1);
            float sc0 = pipe.asc[st][lm0];
            float sc1 = pipe.asc[st][lm0 + 1];
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                if constexpr (USE_MAGIC) {
                    acc[nn][nm][0] = fmaf(__fsub_rn(__int_as_float(d[nn][nm][0]), MAGIC_F), sc0, acc[nn][nm][0]);
                    acc[nn][nm][1] = fmaf(__fsub_rn(__int_as_float(d[nn][nm][1]), MAGIC_F), sc1, acc[nn][nm][1]);
                    acc[nn][nm][2] = fmaf(__fsub_rn(__int_as_float(d[nn][nm][2]), MAGIC_F), sc0, acc[nn][nm][2]);
                    acc[nn][nm][3] = fmaf(__fsub_rn(__int_as_float(d[nn][nm][3]), MAGIC_F), sc1, acc[nn][nm][3]);
                } else {
                    acc[nn][nm][0] = fmaf(static_cast<float>(d[nn][nm][0]), sc0, acc[nn][nm][0]);
                    acc[nn][nm][1] = fmaf(static_cast<float>(d[nn][nm][1]), sc1, acc[nn][nm][1]);
                    acc[nn][nm][2] = fmaf(static_cast<float>(d[nn][nm][2]), sc0, acc[nn][nm][2]);
                    acc[nn][nm][3] = fmaf(static_cast<float>(d[nn][nm][3]), sc1, acc[nn][nm][3]);
                }
                d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = D_INIT;
            }
        }

        __syncthreads();
        if (kb + 2 < n_kb) issue_k128(kb + 2, st);
    }

    float sr[2][2];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        int r0 = (blk << 7) + ((n_warp_tile0 + nn) << 4) + (g << 1);
        sr[nn][0] = w1_srow[static_cast<int64_t>(eid) * H + r0];
        sr[nn][1] = w1_srow[static_cast<int64_t>(eid) * H + r0 + 1];
    }
    __syncthreads();
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) {
        if (nm >= n_act) break;
        int lm0 = (nm << 4) + (wm << 3) + (c << 1);
        #pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            int lr0 = ((n_warp_tile0 + nn) << 4) + (g << 1);
            z_smem[lm0][lr0]         = acc[nn][nm][0] * sr[nn][0];
            z_smem[lm0][lr0 + 1]     = acc[nn][nm][2] * sr[nn][1];
            z_smem[lm0 + 1][lr0]     = acc[nn][nm][1] * sr[nn][0];
            z_smem[lm0 + 1][lr0 + 1] = acc[nn][nm][3] * sr[nn][1];
        }
    }
    __syncthreads();

    const int sw_idx = eid * (H >> 5) + (blk << 2) + (lane >> 3);
    const uint32_t sw_w1_out = w1_sign_out[sw_idx];
    const uint32_t sw_w2_in  = w2_sign_in[sw_idx];
    const int bit0 = (lane & 7) << 2;
    const int idx  = lane << 2;
    const int h_q_stride = H >> 2;
    const int h_kb = H >> 7;

    for (int lm = warp_id; lm < cnt; lm += 8) {
        float4 z4 = *reinterpret_cast<const float4*>(&z_smem[lm][idx]);
        float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
        wht128_warp(v0, v1, v2, v3);
        apply_signs4(v0, v1, v2, v3, sw_w1_out, bit0);
        v0 = clamped_relu2(v0, clamp_scale);
        v1 = clamped_relu2(v1, clamp_scale);
        v2 = clamped_relu2(v2, clamp_scale);
        v3 = clamped_relu2(v3, clamp_scale);
        apply_signs4(v0, v1, v2, v3, sw_w2_in, bit0);
        wht128_warp(v0, v1, v2, v3);
        float sc = 0.0f;
        int32_t bsum = 0;
        uint32_t packed = USE_MAGIC
            ? quant_block128_a8_warp_magic(v0, v1, v2, v3, sc, bsum)
            : quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
        int slot_m = start + lm;
        inter_q[static_cast<int64_t>(slot_m) * h_q_stride + (blk << 5) + lane] = packed;
        if (lane == 0) inter_sc[static_cast<int64_t>(slot_m) * h_kb + blk] = sc;
    }
}

template <bool WRITE_OGROUPED>
__global__ void __launch_bounds__(256, 2) fitq_moe_w2_a8_imma_prefill_m64_kernel(
    const uint32_t* __restrict__ inter_q,
    const float* __restrict__ inter_sc,
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const int32_t* __restrict__ gather_tok,
    const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams,
    const float* __restrict__ w2_srow,
    const uint32_t* __restrict__ w2_sign_out,
    float* __restrict__ out_accum_f32,
    __nv_bfloat16* __restrict__ o_grouped_bf16,
    int H, int L, int l2_mode)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count;
    const bool use_ef = (l2_mode == 0) ? true :
                        ((l2_mode == 2) ? ((cm.pad & 1) != 0) : ((cm.pad & 2) != 0));

    extern __shared__ uint8_t smem_raw[];
    FitqMoeM64PipeSmem& pipe = *reinterpret_cast<FitqMoeM64PipeSmem*>(smem_raw);
    float (*z_smem)[132] = reinterpret_cast<float (*)[132]>(smem_raw);

    constexpr int W_WORDS = 28;

    const int blk     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int wm   = warp_id >> 2; // 0..1: 8-row group inside each 16-row stripe
    const int wn   = warp_id & 3;

    const int k_tiles       = H >> 4;
    const int n_kb          = H >> 7;
    const int n_tiles_per_e = L >> 4;
    const int k_q_stride    = H >> 2;

    if (tid < 64) {
        pipe.asc[0][tid] = 0.0f;
        pipe.asc[1][tid] = 0.0f;
    }
    for (int row = cnt + warp_id; row < 64; row += 8) {
        pipe.a[0][row][lane] = 0u;
        pipe.a[1][row][lane] = 0u;
    }
    __syncthreads();

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const int my_nt = (blk << 3) + warp_id;
    const uint32_t* my_tile_row = w2_streams
        + ((static_cast<int64_t>(eid) * n_tiles_per_e + my_nt) * k_tiles) * W_WORDS;

    const int n_a_loads = cnt << 3;
    int a_row0 = -1, a_q4_0 = 0, a_row1 = -1, a_q4_1 = 0;
    const uint32_t* a_ptr0 = nullptr;
    const uint32_t* a_ptr1 = nullptr;
    if (tid < n_a_loads) {
        a_row0 = tid >> 3;
        a_q4_0 = (tid & 7) << 2;
        a_ptr0 = inter_q + static_cast<int64_t>(start + a_row0) * k_q_stride + a_q4_0;
    }
    if (tid + 256 < n_a_loads) {
        int idx = tid + 256;
        a_row1 = idx >> 3;
        a_q4_1 = (idx & 7) << 2;
        a_ptr1 = inter_q + static_cast<int64_t>(start + a_row1) * k_q_stride + a_q4_1;
    }

    const float* asc_ptr = (tid < cnt) ? (inter_sc + static_cast<int64_t>(start + tid) * n_kb) : nullptr;
    auto issue_k128 = [&](int kb, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(kb << 3) * W_WORDS;
        uint32_t* wdst = pipe.raw[st][warp_id];
        if (use_ef) {
            cp_async_cg_evict_first_256(wdst + (lane << 2), wsrc + (lane << 2), l2_pol);
            if (lane < 24) cp_async_cg_evict_first_256(wdst + 128 + (lane << 2), wsrc + 128 + (lane << 2), l2_pol);
        } else {
            cp_async_cg_l2_256(wdst + (lane << 2), wsrc + (lane << 2));
            if (lane < 24) cp_async_cg_l2_256(wdst + 128 + (lane << 2), wsrc + 128 + (lane << 2));
        }
        if (a_ptr0 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row0][a_q4_0], a_ptr0 + (kb << 5));
        if (a_ptr1 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row1][a_q4_1], a_ptr1 + (kb << 5));
        if (asc_ptr != nullptr) cp_async_ca_4(&pipe.asc[st][tid], asc_ptr + kb);
        cp_async_commit();
    };
    auto decode_k128_to_w = [&](int st) {
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t* raw = pipe.raw[st][warp_id] + kk * (2 * W_WORDS);
            uint32_t a0, a1, a2, a3;
            fitq_decode_optc_s8<1>(raw,           g, c, a0, a1);
            fitq_decode_optc_s8<1>(raw + W_WORDS, g, c, a2, a3);
            pipe.w[kk][warp_id][lane] = make_uint4(a0, a1, a2, a3);
        }
    };

    issue_k128(0, 0);
    if (n_kb > 1) issue_k128(1, 1);

    float acc[2][4][4];
    int32_t d[2][4][4];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
            d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
        }
    }

    const int n_warp_tile0 = wn << 1;
    const int n_act = __shfl_sync(0xffffffffu,
        ((cnt > (wm << 3)) ? min(4, ((cnt - 1 - (wm << 3)) >> 4) + 1) : 0), 0);

    for (int kb = 0; kb < n_kb; ++kb) {
        const int st  = kb & 1;
        // Stage st (this block) must have landed; the next block's group may stay in flight.
        if (kb + 1 < n_kb) cp_async_wait<1>();
        else               cp_async_wait<0>();
        __syncwarp();
        decode_k128_to_w(st);
        __syncthreads();

        if (n_act == 4)      fitq_moe_mma_k128_block<4, 4>(d, pipe.w, pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 3) fitq_moe_mma_k128_block<3, 4>(d, pipe.w, pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 2) fitq_moe_mma_k128_block<2, 4>(d, pipe.w, pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 1) fitq_moe_mma_k128_block<1, 4>(d, pipe.w, pipe.a[st], wm, n_warp_tile0, g, c, lane);

        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            if (nm >= n_act) break;
            int lm0 = (nm << 4) + (wm << 3) + (c << 1);
            float sc0 = pipe.asc[st][lm0];
            float sc1 = pipe.asc[st][lm0 + 1];
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                acc[nn][nm][0] = fmaf(static_cast<float>(d[nn][nm][0]), sc0, acc[nn][nm][0]);
                acc[nn][nm][1] = fmaf(static_cast<float>(d[nn][nm][1]), sc1, acc[nn][nm][1]);
                acc[nn][nm][2] = fmaf(static_cast<float>(d[nn][nm][2]), sc0, acc[nn][nm][2]);
                acc[nn][nm][3] = fmaf(static_cast<float>(d[nn][nm][3]), sc1, acc[nn][nm][3]);
                d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
            }
        }

        __syncthreads();
        if (kb + 2 < n_kb) issue_k128(kb + 2, st);
    }

    float sr[2][2];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        int r0 = (blk << 7) + ((n_warp_tile0 + nn) << 4) + (g << 1);
        sr[nn][0] = w2_srow[static_cast<int64_t>(eid) * L + r0];
        sr[nn][1] = w2_srow[static_cast<int64_t>(eid) * L + r0 + 1];
    }
    __syncthreads();
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) {
        if (nm >= n_act) break;
        int lm0 = (nm << 4) + (wm << 3) + (c << 1);
        #pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            int lr0 = ((n_warp_tile0 + nn) << 4) + (g << 1);
            z_smem[lm0][lr0]         = acc[nn][nm][0] * sr[nn][0];
            z_smem[lm0][lr0 + 1]     = acc[nn][nm][2] * sr[nn][1];
            z_smem[lm0 + 1][lr0]     = acc[nn][nm][1] * sr[nn][0];
            z_smem[lm0 + 1][lr0 + 1] = acc[nn][nm][3] * sr[nn][1];
        }
    }
    __syncthreads();

    const int sw_idx = eid * (L >> 5) + (blk << 2) + (lane >> 3);
    const uint32_t sw_w2_out = w2_sign_out[sw_idx];
    const int bit0 = (lane & 7) << 2;
    const int idx  = lane << 2;

    for (int lm = warp_id; lm < cnt; lm += 8) {
        float4 z4 = *reinterpret_cast<const float4*>(&z_smem[lm][idx]);
        float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
        wht128_warp(v0, v1, v2, v3);
        apply_signs4(v0, v1, v2, v3, sw_w2_out, bit0);
        int slot_m = start + lm;
        float wt = gather_wt[slot_m];
        if constexpr (WRITE_OGROUPED) {
            __nv_bfloat162 r01 = __floats2bfloat162_rn(v0 * wt, v1 * wt);
            __nv_bfloat162 r23 = __floats2bfloat162_rn(v2 * wt, v3 * wt);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&r01);
            u.y = *reinterpret_cast<const uint32_t*>(&r23);
            *reinterpret_cast<uint2*>(o_grouped_bf16 + static_cast<int64_t>(slot_m) * L + (blk << 7) + idx) = u;
        } else {
            int tok = gather_tok[slot_m];
            float* dst = out_accum_f32 + static_cast<int64_t>(tok) * L + (blk << 7) + idx;
            atomicAdd(dst + 0, v0 * wt);
            atomicAdd(dst + 1, v1 * wt);
            atomicAdd(dst + 2, v2 * wt);
            atomicAdd(dst + 3, v3 * wt);
        }
    }
}

__global__ void fitq_moe_reduce_og_bf16_kernel(
    const __nv_bfloat16* __restrict__ o_grouped,
    const int32_t* __restrict__ tok_to_slot,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int L)
{
    const int tok  = blockIdx.x;
    const int col4 = (threadIdx.x + blockIdx.y * blockDim.x) << 2;
    if (tok >= T || col4 >= L) return;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int32_t* sp = tok_to_slot + static_cast<int64_t>(tok) * 10;
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        uint2 u = *reinterpret_cast<const uint2*>(o_grouped + static_cast<int64_t>(sp[k]) * L + col4);
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        s0 += a.x; s1 += a.y; s2 += b.x; s3 += b.y;
    }
    __nv_bfloat162 r01 = __floats2bfloat162_rn(s0, s1);
    __nv_bfloat162 r23 = __floats2bfloat162_rn(s2, s3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&r01);
    u.y = *reinterpret_cast<const uint32_t*>(&r23);
    *reinterpret_cast<uint2*>(out_bf16 + static_cast<int64_t>(tok) * L + col4) = u;
}

// Round 24 Bet 3: Planar Pre-WHT Dense 10-bit MoE o_grouped (zero SMEM, zero shuffle, zero F2I/I2F!)
// Layout per slot (n_blks = L >> 7; at L=1536, n_blks=12 -> 1984 B/slot = 62 exact 32B sectors, -35.4% bytes):
//   [0 .. n_blks*128)                : lo plane  (uint32_t[32] per block, 128B)
//   [n_blks*128 .. n_blks*160)       : hi plane  (uint8_t[32] per block, 32B)
//   [n_blks*160 .. n_blks*164 + pad) : sc plane  (float[n_blks], padded to 32B boundary)
static __host__ __device__ __forceinline__ size_t fitq_og10_slot_bytes(int L) {
    return (static_cast<size_t>(L >> 7) * 164ULL + 31ULL) & ~31ULL;
}

__global__ void __launch_bounds__(256, 2) fitq_moe_w2_a8_imma_prefill_m64_og10_kernel(
    const uint32_t* __restrict__ inter_q,
    const float* __restrict__ inter_sc,
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams,
    const float* __restrict__ w2_srow,
    uint8_t* __restrict__ o_grouped_og10,
    int H, int L, int l2_mode)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count;
    const bool use_ef = (l2_mode == 0) ? true :
                        ((l2_mode == 2) ? ((cm.pad & 1) != 0) : ((cm.pad & 2) != 0));

    extern __shared__ uint8_t smem_raw[];
    FitqMoeM64PipeSmem& pipe = *reinterpret_cast<FitqMoeM64PipeSmem*>(smem_raw);
    float (*z_smem)[132] = reinterpret_cast<float (*)[132]>(smem_raw);

    constexpr int W_WORDS = 28;
    const int blk     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;
    const int wm      = warp_id >> 2;
    const int wn      = warp_id & 3;

    const int k_tiles       = H >> 4;
    const int n_kb          = H >> 7;
    const int n_tiles_per_e = L >> 4;
    const int k_q_stride    = H >> 2;

    if (tid < 64) {
        pipe.asc[0][tid] = 0.0f;
        pipe.asc[1][tid] = 0.0f;
    }
    for (int row = cnt + warp_id; row < 64; row += 8) {
        pipe.a[0][row][lane] = 0u;
        pipe.a[1][row][lane] = 0u;
    }
    __syncthreads();

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const int my_nt = (blk << 3) + warp_id;
    const uint32_t* my_tile_row = w2_streams
        + ((static_cast<int64_t>(eid) * n_tiles_per_e + my_nt) * k_tiles) * W_WORDS;

    const int n_a_loads = cnt << 3;
    int a_row0 = -1, a_q4_0 = 0, a_row1 = -1, a_q4_1 = 0;
    const uint32_t* a_ptr0 = nullptr;
    const uint32_t* a_ptr1 = nullptr;
    if (tid < n_a_loads) {
        a_row0 = tid >> 3;
        a_q4_0 = (tid & 7) << 2;
        a_ptr0 = inter_q + static_cast<int64_t>(start + a_row0) * k_q_stride + a_q4_0;
    }
    if (tid + 256 < n_a_loads) {
        int idx = tid + 256;
        a_row1 = idx >> 3;
        a_q4_1 = (idx & 7) << 2;
        a_ptr1 = inter_q + static_cast<int64_t>(start + a_row1) * k_q_stride + a_q4_1;
    }

    const float* asc_ptr = (tid < cnt) ? (inter_sc + static_cast<int64_t>(start + tid) * n_kb) : nullptr;
    auto issue_k128 = [&](int kb, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(kb << 3) * W_WORDS;
        uint32_t* wdst = pipe.raw[st][warp_id];
        if (use_ef) {
            cp_async_cg_evict_first_256(wdst + (lane << 2), wsrc + (lane << 2), l2_pol);
            if (lane < 24) cp_async_cg_evict_first_256(wdst + 128 + (lane << 2), wsrc + 128 + (lane << 2), l2_pol);
        } else {
            cp_async_cg_l2_256(wdst + (lane << 2), wsrc + (lane << 2));
            if (lane < 24) cp_async_cg_l2_256(wdst + 128 + (lane << 2), wsrc + 128 + (lane << 2));
        }
        if (a_ptr0 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row0][a_q4_0], a_ptr0 + (kb << 5));
        if (a_ptr1 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row1][a_q4_1], a_ptr1 + (kb << 5));
        if (asc_ptr != nullptr) cp_async_ca_4(&pipe.asc[st][tid], asc_ptr + kb);
        cp_async_commit();
    };
    auto decode_k128_to_w = [&](int st) {
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t* raw = pipe.raw[st][warp_id] + kk * (2 * W_WORDS);
            uint32_t a0, a1, a2, a3;
            fitq_decode_optc_s8<1>(raw,           g, c, a0, a1);
            fitq_decode_optc_s8<1>(raw + W_WORDS, g, c, a2, a3);
            pipe.w[kk][warp_id][lane] = make_uint4(a0, a1, a2, a3);
        }
    };

    issue_k128(0, 0);
    if (n_kb > 1) issue_k128(1, 1);

    float acc[2][4][4];
    int32_t d[2][4][4];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
            d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
        }
    }

    const int n_warp_tile0 = wn << 1;
    const int n_act = __shfl_sync(0xffffffffu,
        ((cnt > (wm << 3)) ? min(4, ((cnt - 1 - (wm << 3)) >> 4) + 1) : 0), 0);

    for (int kb = 0; kb < n_kb; ++kb) {
        const int st = kb & 1;
        if (kb + 1 < n_kb) cp_async_wait<1>();
        else               cp_async_wait<0>();
        __syncwarp();
        decode_k128_to_w(st);
        __syncthreads();

        if (n_act == 4)      fitq_moe_mma_k128_block<4, 4>(d, pipe.w, pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 3) fitq_moe_mma_k128_block<3, 4>(d, pipe.w, pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 2) fitq_moe_mma_k128_block<2, 4>(d, pipe.w, pipe.a[st], wm, n_warp_tile0, g, c, lane);
        else if (n_act == 1) fitq_moe_mma_k128_block<1, 4>(d, pipe.w, pipe.a[st], wm, n_warp_tile0, g, c, lane);

        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            if (nm >= n_act) break;
            int lm0 = (nm << 4) + (wm << 3) + (c << 1);
            float sc0 = pipe.asc[st][lm0];
            float sc1 = pipe.asc[st][lm0 + 1];
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                acc[nn][nm][0] = fmaf(static_cast<float>(d[nn][nm][0]), sc0, acc[nn][nm][0]);
                acc[nn][nm][1] = fmaf(static_cast<float>(d[nn][nm][1]), sc1, acc[nn][nm][1]);
                acc[nn][nm][2] = fmaf(static_cast<float>(d[nn][nm][2]), sc0, acc[nn][nm][2]);
                acc[nn][nm][3] = fmaf(static_cast<float>(d[nn][nm][3]), sc1, acc[nn][nm][3]);
                d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
            }
        }
        __syncthreads();
        if (kb + 2 < n_kb) issue_k128(kb + 2, st);
    }

    float sr[2][2];
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        int r0 = (blk << 7) + ((n_warp_tile0 + nn) << 4) + (g << 1);
        sr[nn][0] = w2_srow[static_cast<int64_t>(eid) * L + r0];
        sr[nn][1] = w2_srow[static_cast<int64_t>(eid) * L + r0 + 1];
    }
    __syncthreads();
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) {
        if (nm >= n_act) break;
        int lm0 = (nm << 4) + (wm << 3) + (c << 1);
        #pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            int lr0 = ((n_warp_tile0 + nn) << 4) + (g << 1);
            z_smem[lm0][lr0]         = acc[nn][nm][0] * sr[nn][0];
            z_smem[lm0][lr0 + 1]     = acc[nn][nm][2] * sr[nn][1];
            z_smem[lm0 + 1][lr0]     = acc[nn][nm][1] * sr[nn][0];
            z_smem[lm0 + 1][lr0 + 1] = acc[nn][nm][3] * sr[nn][1];
        }
    }
    __syncthreads();

    const int idx = lane << 2;
    const int n_blks = L >> 7;
    const size_t slot_b = fitq_og10_slot_bytes(L);
    const size_t lo_off = static_cast<size_t>(blk) << 7;
    const size_t hi_off = (static_cast<size_t>(n_blks) << 7) + (static_cast<size_t>(blk) << 5);
    const size_t sc_off = (static_cast<size_t>(n_blks) << 7) + (static_cast<size_t>(n_blks) << 5);

    for (int lm = warp_id; lm < cnt; lm += 8) {
        float4 z4 = *reinterpret_cast<const float4*>(&z_smem[lm][idx]);
        float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        bool has_nan = __any_sync(0xffffffffu, (v0 != v0) | (v1 != v1) | (v2 != v2) | (v3 != v3));
        int slot_m = start + lm;
        float wt = gather_wt[slot_m];
        float inv = (amax > 1e-30f) ? (511.0f / amax) : 0.0f;
        float sc  = has_nan ? __int_as_float(0x7fc00000) : ((amax * (1.0f / 511.0f)) * wt * INV_SQRT_128);

        uint32_t u0 = __float_as_uint(fmaf(v0, inv, 12582912.0f + 512.0f)) & 0x3FFu;
        uint32_t u1 = __float_as_uint(fmaf(v1, inv, 12582912.0f + 512.0f)) & 0x3FFu;
        uint32_t u2 = __float_as_uint(fmaf(v2, inv, 12582912.0f + 512.0f)) & 0x3FFu;
        uint32_t u3 = __float_as_uint(fmaf(v3, inv, 12582912.0f + 512.0f)) & 0x3FFu;
        uint32_t lo32 = u0 | (u1 << 10) | (u2 << 20) | ((u3 & 3u) << 30);
        uint8_t  hi8  = static_cast<uint8_t>(u3 >> 2);

        uint8_t* slot_base = o_grouped_og10 + static_cast<int64_t>(slot_m) * slot_b;
        reinterpret_cast<uint32_t*>(slot_base + lo_off)[lane] = lo32;
        (slot_base + hi_off)[lane] = hi8;
        if (lane == 0) reinterpret_cast<float*>(slot_base + sc_off)[blk] = sc;
    }
}

__global__ void __launch_bounds__(384, 4) fitq_moe_reduce_og10_bf16_kernel(
    const uint8_t* __restrict__ o_grouped_og10,
    const int32_t* __restrict__ tok_to_slot,
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ w2_sign_out,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int L)
{
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int n_warps = blockDim.x >> 5;
    const int lane    = tid & 31;
    const int n_blks  = L >> 7;

    __shared__ int32_t s_slot[10];
    __shared__ int32_t s_eid[10];
    if (tid < 10) {
        s_slot[tid] = tok_to_slot[static_cast<int64_t>(tok) * 10 + tid];
        s_eid[tid]  = topk_ids[static_cast<int64_t>(tok) * 10 + tid];
    }
    __syncthreads();

    const size_t slot_b     = fitq_og10_slot_bytes(L);
    const int sign_stride   = L >> 5;
    const int bit0          = (lane & 7) << 2;
    const size_t hi_plane   = static_cast<size_t>(n_blks) << 7;
    const size_t sc_plane   = hi_plane + (static_cast<size_t>(n_blks) << 5);

    for (int blk = warp_id; blk < n_blks; blk += n_warps) {
        const size_t lo_off   = (static_cast<size_t>(blk) << 7) + (static_cast<size_t>(lane) << 2);
        const size_t hi_off   = hi_plane + (static_cast<size_t>(blk) << 5) + static_cast<size_t>(lane);
        const size_t sc_off   = sc_plane + (static_cast<size_t>(blk) << 2);
        const int sign_off    = (blk << 2) + (lane >> 3);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < 10; k += 2) {
            const uint8_t* sb0 = o_grouped_og10 + static_cast<int64_t>(s_slot[k])     * slot_b;
            const uint8_t* sb1 = o_grouped_og10 + static_cast<int64_t>(s_slot[k + 1]) * slot_b;

            uint32_t lo0 = ld_cs_u32(reinterpret_cast<const uint32_t*>(sb0 + lo_off));
            uint8_t  hi0 = ld_cs_u8(sb0 + hi_off);
            float    sc0 = __uint_as_float(ld_cs_u32(reinterpret_cast<const uint32_t*>(sb0 + sc_off)));
            uint32_t sw0 = w2_sign_out[static_cast<int64_t>(s_eid[k]) * sign_stride + sign_off];

            uint32_t lo1 = ld_cs_u32(reinterpret_cast<const uint32_t*>(sb1 + lo_off));
            uint8_t  hi1 = ld_cs_u8(sb1 + hi_off);
            float    sc1 = __uint_as_float(ld_cs_u32(reinterpret_cast<const uint32_t*>(sb1 + sc_off)));
            uint32_t sw1 = w2_sign_out[static_cast<int64_t>(s_eid[k + 1]) * sign_stride + sign_off];

            float v0 = __fsub_rn(__uint_as_float(0x4B000000u | (lo0 & 0x3FFu)), 8389120.0f);
            float v1 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo0 >> 10) & 0x3FFu)), 8389120.0f);
            float v2 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo0 >> 20) & 0x3FFu)), 8389120.0f);
            float v3 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo0 >> 30) | (static_cast<uint32_t>(hi0) << 2))), 8389120.0f);
            wht128_warp_unscaled(v0, v1, v2, v3);
            apply_signs4(v0, v1, v2, v3, sw0, bit0);
            s0 = fmaf(v0, sc0, s0);
            s1 = fmaf(v1, sc0, s1);
            s2 = fmaf(v2, sc0, s2);
            s3 = fmaf(v3, sc0, s3);

            v0 = __fsub_rn(__uint_as_float(0x4B000000u | (lo1 & 0x3FFu)), 8389120.0f);
            v1 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo1 >> 10) & 0x3FFu)), 8389120.0f);
            v2 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo1 >> 20) & 0x3FFu)), 8389120.0f);
            v3 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo1 >> 30) | (static_cast<uint32_t>(hi1) << 2))), 8389120.0f);
            wht128_warp_unscaled(v0, v1, v2, v3);
            apply_signs4(v0, v1, v2, v3, sw1, bit0);
            s0 = fmaf(v0, sc1, s0);
            s1 = fmaf(v1, sc1, s1);
            s2 = fmaf(v2, sc1, s2);
            s3 = fmaf(v3, sc1, s3);
        }

        __nv_bfloat162 r01 = __floats2bfloat162_rn(s0, s1);
        __nv_bfloat162 r23 = __floats2bfloat162_rn(s2, s3);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&r01);
        u.y = *reinterpret_cast<const uint32_t*>(&r23);
        *reinterpret_cast<uint2*>(out_bf16 + static_cast<int64_t>(tok) * L + (blk << 7) + (lane << 2)) = u;
    }
}

// Round 27 Prefill Bet 4: Zero-barrier, zero-SMEM persistent 1-warp-per-token og10 reduce
// (block=1024 = 32 warps = 1 CTA/SM -> occupies <= persist_grid SMs, leaving 48-S SMs free for shared_w1+w2;
// L1-caches hi_plane 384B/slot & sc_plane 48B/slot across blk=0..11 while streaming lo_plane; 64 regs, 0 spills, 0 bit diffs).
__global__ void __launch_bounds__(1024, 1) fitq_moe_reduce_og10_1warp_persist_kernel(
    const uint8_t* __restrict__ o_grouped_og10,
    const int32_t* __restrict__ tok_to_slot,
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ w2_sign_out,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int L)
{
    constexpr int WARPS = 32;
    const int warp_id     = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int n_blks      = L >> 7;
    const size_t slot_b   = fitq_og10_slot_bytes(L);
    const int sign_stride = L >> 5;
    const int bit0        = (lane & 7) << 2;
    const size_t hi_plane = static_cast<size_t>(n_blks) << 7;
    const size_t sc_plane = hi_plane + (static_cast<size_t>(n_blks) << 5);
    const int stride_tok  = static_cast<int>(gridDim.x) * WARPS;

    for (int tok = static_cast<int>(blockIdx.x) * WARPS + warp_id; tok < T; tok += stride_tok) {
        int32_t my_slot = (lane < 10) ? tok_to_slot[static_cast<int64_t>(tok) * 10 + lane] : 0;
        int32_t my_eid  = (lane < 10) ? topk_ids[static_cast<int64_t>(tok) * 10 + lane] : 0;

        for (int blk = 0; blk < n_blks; ++blk) {
            const size_t lo_off = (static_cast<size_t>(blk) << 7) + (static_cast<size_t>(lane) << 2);
            const size_t hi_off = hi_plane + (static_cast<size_t>(blk) << 5) + static_cast<size_t>(lane);
            const size_t sc_off = sc_plane + (static_cast<size_t>(blk) << 2);
            const int sign_off  = (blk << 2) + (lane >> 3);

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll 1
            for (int k = 0; k < 10; k += 2) {
                int32_t sl0 = __shfl_sync(0xFFFFFFFFu, my_slot, k);
                int32_t sl1 = __shfl_sync(0xFFFFFFFFu, my_slot, k + 1);
                int32_t e0  = __shfl_sync(0xFFFFFFFFu, my_eid,  k);
                int32_t e1  = __shfl_sync(0xFFFFFFFFu, my_eid,  k + 1);
                const uint8_t* sb0 = o_grouped_og10 + static_cast<int64_t>(sl0) * slot_b;
                const uint8_t* sb1 = o_grouped_og10 + static_cast<int64_t>(sl1) * slot_b;

                uint32_t lo0 = ld_cs_u32(reinterpret_cast<const uint32_t*>(sb0 + lo_off));
                uint8_t  hi0 = sb0[hi_off];
                float    sc0 = *reinterpret_cast<const float*>(sb0 + sc_off);
                uint32_t sw0 = w2_sign_out[static_cast<int64_t>(e0) * sign_stride + sign_off];

                uint32_t lo1 = ld_cs_u32(reinterpret_cast<const uint32_t*>(sb1 + lo_off));
                uint8_t  hi1 = sb1[hi_off];
                float    sc1 = *reinterpret_cast<const float*>(sb1 + sc_off);
                uint32_t sw1 = w2_sign_out[static_cast<int64_t>(e1) * sign_stride + sign_off];

                float v0 = __fsub_rn(__uint_as_float(0x4B000000u | (lo0 & 0x3FFu)), 8389120.0f);
                float v1 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo0 >> 10) & 0x3FFu)), 8389120.0f);
                float v2 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo0 >> 20) & 0x3FFu)), 8389120.0f);
                float v3 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo0 >> 30) | (static_cast<uint32_t>(hi0) << 2))), 8389120.0f);
                wht128_warp_unscaled(v0, v1, v2, v3);
                apply_signs4(v0, v1, v2, v3, sw0, bit0);
                s0 = fmaf(v0, sc0, s0);
                s1 = fmaf(v1, sc0, s1);
                s2 = fmaf(v2, sc0, s2);
                s3 = fmaf(v3, sc0, s3);

                v0 = __fsub_rn(__uint_as_float(0x4B000000u | (lo1 & 0x3FFu)), 8389120.0f);
                v1 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo1 >> 10) & 0x3FFu)), 8389120.0f);
                v2 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo1 >> 20) & 0x3FFu)), 8389120.0f);
                v3 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo1 >> 30) | (static_cast<uint32_t>(hi1) << 2))), 8389120.0f);
                wht128_warp_unscaled(v0, v1, v2, v3);
                apply_signs4(v0, v1, v2, v3, sw1, bit0);
                s0 = fmaf(v0, sc1, s0);
                s1 = fmaf(v1, sc1, s1);
                s2 = fmaf(v2, sc1, s2);
                s3 = fmaf(v3, sc1, s3);
            }

            __nv_bfloat162 r01 = __floats2bfloat162_rn(s0, s1);
            __nv_bfloat162 r23 = __floats2bfloat162_rn(s2, s3);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&r01);
            u.y = *reinterpret_cast<const uint32_t*>(&r23);
            *reinterpret_cast<uint2*>(out_bf16 + static_cast<int64_t>(tok) * L + (blk << 7) + (lane << 2)) = u;
        }
    }
}

// ============================================================================
// Round 26 Bet 1 (FITQ2 TP=4): 1 N16 x 8 M8 Register-Direct 3-Stage 1-Barrier
// MoE M64 Kernels with XOR-Swizzled ldmatrix_m8n8_x4_b16 + 3-Load Coarse LDS!
// - Eliminates pipe.w (16 KiB SMEM + STS.128/LDS.128) & 1 of 2 barriers/kb.
// - Expands raw/a/asc from 2 -> 3 stages in 46,848 B (<= 51,200 B -> 2 CTAs/SM!).
// - XOR-swizzled uint4 a[3][64][8] cuts pipe.a LDS 4x via ldmatrix_m8n8_x4_b16.
// - Deduplicated 3-load coarse LDS + uint2 fine LDS + float2 asc cuts LDS further.
// ============================================================================
struct FitqMoeM64LdsmPipe3Smem {
    alignas(16) uint32_t raw[3][8][224]; // 21,504 B (8 fq3p5 tiles/warp x 3 stages)
    alignas(16) uint4    a[3][64][8];    // 24,576 B (XOR-swizzled col = c8 ^ (row & 7))
    float                asc[3][64];     //    768 B -> 46,848 B (2 CTAs/SM <= 100 KiB!)
};
static constexpr size_t FITQ_MOE_M64_LDSM_SMEM_BYTES = sizeof(FitqMoeM64LdsmPipe3Smem);
static_assert(FITQ_MOE_M64_LDSM_SMEM_BYTES >= 64ULL * 132ULL * sizeof(float) &&
              FITQ_MOE_M64_LDSM_SMEM_BYTES <= 51200ULL,
              "MoE M64 1x8 LDSM smem must hold z[64][132] and allow two CTAs per SM");

__device__ __forceinline__ void fitq_decode_optc_s8_fq3p5_m1(
    const uint32_t* __restrict__ s_tile, int g, int c,
    uint32_t& s0, uint32_t& s1)
{
    // Since s_1 = s_0 + 24 (< 32 bits), j1 == j0 when o0 < 8 else j1 == j0n,
    // deduplicating coarse LDS from 4 -> 2.75 avg loads/call and using uint2 for fine bits.
    const uint32_t k0 = c_fitq_k0[c];
    const int t0 = (g << 3) + c;
    int s_0 = (t0 + 1) * 6 - 24;
    if (s_0 < 0) s_0 += 384;
    const int j0  = s_0 >> 5;
    const int o0  = s_0 & 31;
    const int j0n = (j0 == 11) ? 0 : (j0 + 1);
    const uint32_t w0 = s_tile[j0];
    const uint32_t w1 = s_tile[j0n];
    const uint32_t x0 = __funnelshift_l(w1, w0, o0) >> 8;
    uint32_t x1;
    if (o0 < 8) {
        x1 = __funnelshift_l(w1, w0, o0 + 24) >> 8;
    } else {
        const int j1n = (j0n == 11) ? 0 : (j0n + 1);
        const uint32_t w2 = s_tile[j1n];
        x1 = __funnelshift_l(w2, w1, o0 - 8) >> 8;
    }
    const uint32_t q0 = swar_nib_sum(x0, k0);
    const uint32_t q1 = swar_nib_sum(x1, k0);
    const uint2 fu = *reinterpret_cast<const uint2*>(s_tile + 12 + (g << 1));
    const uint32_t f0 = (fu.x >> (c << 1)) & 0x03030303u;
    const uint32_t f1 = (fu.y >> (c << 1)) & 0x03030303u;
    s0 = (q0 + (f0 << 2) + 0x6B6B6B6Bu) ^ 0x80808080u;
    s1 = (q1 + (f1 << 2) + 0x6B6B6B6Bu) ^ 0x80808080u;
}

template <int N_ACT, bool USE_MAGIC>
__device__ __forceinline__ void fitq_moe_m64_1x8_ldsm_k128_step(
    float (&acc)[8][4],
    const uint32_t* __restrict__ raw_warp,
    const uint4 (*a_stage)[8],
    const float* __restrict__ asc_stage,
    int lane, int g, int c)
{
    constexpr int W_WORDS = 28;
    constexpr int32_t D_INIT  = USE_MAGIC ? 0x4B400000 : 0;
    constexpr float   MAGIC_F = 12582912.0f;

    const int r_lane = lane & 7;
    const int nm_sub = (lane >> 4) << 3;
    const int khalf  = (lane >> 3) & 1;

    int32_t d[N_ACT][4];
    #pragma unroll
    for (int nm = 0; nm < N_ACT; ++nm) {
        d[nm][0] = d[nm][1] = d[nm][2] = d[nm][3] = D_INIT;
    }

    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const uint32_t* raw = raw_warp + kk * (2 * W_WORDS);
        uint32_t a0, a1, a2, a3;
        fitq_decode_optc_s8_fq3p5_m1(raw,           g, c, a0, a1);
        fitq_decode_optc_s8_fq3p5_m1(raw + W_WORDS, g, c, a2, a3);
        const int scol = ((kk << 1) | khalf) ^ r_lane;
        #pragma unroll
        for (int nm = 0; nm < N_ACT; nm += 2) {
            uint32_t b00, b01, b10, b11;
            ldmatrix_m8n8_x4_b16(b00, b01, b10, b11, &a_stage[(nm << 3) + nm_sub + r_lane][scol]);
            mma_m16n8k32_s8(d[nm  ][0], d[nm  ][1], d[nm  ][2], d[nm  ][3], a0, a1, a2, a3, b00, b01);
            mma_m16n8k32_s8(d[nm+1][0], d[nm+1][1], d[nm+1][2], d[nm+1][3], a0, a1, a2, a3, b10, b11);
        }
    }

    #pragma unroll
    for (int nm = 0; nm < N_ACT; ++nm) {
        const int lm0 = (nm << 3) + (c << 1);
        const float2 sc2 = *reinterpret_cast<const float2*>(&asc_stage[lm0]);
        if constexpr (USE_MAGIC) {
            acc[nm][0] = fmaf(__fsub_rn(__int_as_float(d[nm][0]), MAGIC_F), sc2.x, acc[nm][0]);
            acc[nm][1] = fmaf(__fsub_rn(__int_as_float(d[nm][1]), MAGIC_F), sc2.y, acc[nm][1]);
            acc[nm][2] = fmaf(__fsub_rn(__int_as_float(d[nm][2]), MAGIC_F), sc2.x, acc[nm][2]);
            acc[nm][3] = fmaf(__fsub_rn(__int_as_float(d[nm][3]), MAGIC_F), sc2.y, acc[nm][3]);
        } else {
            acc[nm][0] = fmaf(static_cast<float>(d[nm][0]), sc2.x, acc[nm][0]);
            acc[nm][1] = fmaf(static_cast<float>(d[nm][1]), sc2.y, acc[nm][1]);
            acc[nm][2] = fmaf(static_cast<float>(d[nm][2]), sc2.x, acc[nm][2]);
            acc[nm][3] = fmaf(static_cast<float>(d[nm][3]), sc2.y, acc[nm][3]);
        }
    }
}

template <bool USE_MAGIC>
__global__ void __launch_bounds__(256, 2) fitq_moe_w1_a8_imma_prefill_m64_1x8_ldsm_kernel(
    const uint32_t* __restrict__ x_q,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ gather_tok,
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const uint32_t* __restrict__ w1_streams,
    const float* __restrict__ w1_srow,
    const uint32_t* __restrict__ w1_sign_out,
    const uint32_t* __restrict__ w2_sign_in,
    uint32_t* __restrict__ inter_q,
    float* __restrict__ inter_sc,
    int H, int L, float clamp_scale, int l2_mode)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count;
    const bool use_ef = (l2_mode == 0) ? true :
                        ((l2_mode == 3) ? ((cm.pad & 2) != 0) : ((cm.pad & 1) != 0));

    extern __shared__ uint8_t smem_raw[];
    FitqMoeM64LdsmPipe3Smem& pipe = *reinterpret_cast<FitqMoeM64LdsmPipe3Smem*>(smem_raw);
    float (*z_smem)[132] = reinterpret_cast<float (*)[132]>(smem_raw);
    int32_t* tok_smem = reinterpret_cast<int32_t*>(pipe.raw[0][0]);

    constexpr int W_WORDS = 28;
    const int blk     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int k_tiles       = L >> 4;
    const int n_kb          = L >> 7;
    const int n_tiles_per_e = H >> 4;
    const int k_q_stride    = L >> 2;

    if (tid < 64) {
        tok_smem[tid] = (tid < cnt) ? gather_tok[start + tid] : -1;
        pipe.asc[0][tid] = 0.0f;
        pipe.asc[1][tid] = 0.0f;
        pipe.asc[2][tid] = 0.0f;
    }
    if (lane < 8) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (int row = cnt + warp_id; row < 64; row += 8) {
            pipe.a[0][row][lane] = z4;
            pipe.a[1][row][lane] = z4;
            pipe.a[2][row][lane] = z4;
        }
    }
    __syncthreads();

    const int n_a_loads = cnt << 3;
    int a_row0 = -1, a_scol0 = 0, a_row1 = -1, a_scol1 = 0;
    const uint32_t* a_ptr0 = nullptr;
    const uint32_t* a_ptr1 = nullptr;
    if (tid < n_a_loads) {
        a_row0  = tid >> 3;
        int col = tid & 7;
        a_scol0 = col ^ (a_row0 & 7);
        a_ptr0  = x_q + static_cast<int64_t>(tok_smem[a_row0]) * k_q_stride + (col << 2);
    }
    if (tid + 256 < n_a_loads) {
        int idx = tid + 256;
        a_row1  = idx >> 3;
        int col = idx & 7;
        a_scol1 = col ^ (a_row1 & 7);
        a_ptr1  = x_q + static_cast<int64_t>(tok_smem[a_row1]) * k_q_stride + (col << 2);
    }
    const float* asc_ptr = (tid < cnt) ? (x_sc + static_cast<int64_t>(tok_smem[tid]) * n_kb) : nullptr;
    // Finish reading aliased tok_smem before issue_k128(0, 0) writes pipe.raw[0].
    __syncthreads();

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const int my_nt = (blk << 3) + warp_id;
    const uint32_t* my_tile_row = w1_streams
        + ((static_cast<int64_t>(eid) * n_tiles_per_e + my_nt) * k_tiles) * W_WORDS;

    auto issue_k128 = [&](int kb, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(kb << 3) * W_WORDS;
        uint32_t* wdst = pipe.raw[st][warp_id];
        if (use_ef) {
            cp_async_cg_evict_first_256(wdst + (lane << 2), wsrc + (lane << 2), l2_pol);
            if (lane < 24) cp_async_cg_evict_first_256(wdst + 128 + (lane << 2), wsrc + 128 + (lane << 2), l2_pol);
        } else {
            cp_async_cg_l2_256(wdst + (lane << 2), wsrc + (lane << 2));
            if (lane < 24) cp_async_cg_l2_256(wdst + 128 + (lane << 2), wsrc + 128 + (lane << 2));
        }
        if (a_ptr0 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row0][a_scol0], a_ptr0 + (kb << 5));
        if (a_ptr1 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row1][a_scol1], a_ptr1 + (kb << 5));
        if (asc_ptr != nullptr) cp_async_ca_4(&pipe.asc[st][tid], asc_ptr + kb);
        cp_async_commit();
    };

    issue_k128(0, 0);
    if (n_kb > 1) issue_k128(1, 1);

    float acc[8][4];
    #pragma unroll
    for (int nm = 0; nm < 8; ++nm) {
        acc[nm][0] = acc[nm][1] = acc[nm][2] = acc[nm][3] = 0.0f;
    }

    const int n_act_exact = (cnt + 7) >> 3;
    const int n_act_r = ((n_act_exact + 1) >> 1) << 1; // {2, 4, 6, 8}

    int st = 0, nxt2 = 2;
    for (int kb = 0; kb < n_kb; ++kb) {
        if (kb + 1 < n_kb) cp_async_wait<1>();
        else               cp_async_wait<0>();
        __syncthreads();
        if (kb + 2 < n_kb) issue_k128(kb + 2, nxt2);

        if (n_act_r == 8)      fitq_moe_m64_1x8_ldsm_k128_step<8, USE_MAGIC>(acc, pipe.raw[st][warp_id], pipe.a[st], pipe.asc[st], lane, g, c);
        else if (n_act_r == 6) fitq_moe_m64_1x8_ldsm_k128_step<6, USE_MAGIC>(acc, pipe.raw[st][warp_id], pipe.a[st], pipe.asc[st], lane, g, c);
        else if (n_act_r == 4) fitq_moe_m64_1x8_ldsm_k128_step<4, USE_MAGIC>(acc, pipe.raw[st][warp_id], pipe.a[st], pipe.asc[st], lane, g, c);
        else                   fitq_moe_m64_1x8_ldsm_k128_step<2, USE_MAGIC>(acc, pipe.raw[st][warp_id], pipe.a[st], pipe.asc[st], lane, g, c);

        st = (st == 2) ? 0 : (st + 1);
        nxt2 = (nxt2 == 2) ? 0 : (nxt2 + 1);
    }

    const int r0 = (blk << 7) + (warp_id << 4) + (g << 1);
    const float sr0 = w1_srow[static_cast<int64_t>(eid) * H + r0];
    const float sr1 = w1_srow[static_cast<int64_t>(eid) * H + r0 + 1];

    // Mandatory barrier before z_smem overwrites pipe.
    __syncthreads();
    const int lr0 = (warp_id << 4) + (g << 1);
    #pragma unroll
    for (int nm = 0; nm < 8; ++nm) {
        if (nm >= n_act_exact) break;
        const int lm0 = (nm << 3) + (c << 1);
        z_smem[lm0][lr0]         = acc[nm][0] * sr0;
        z_smem[lm0][lr0 + 1]     = acc[nm][2] * sr1;
        z_smem[lm0 + 1][lr0]     = acc[nm][1] * sr0;
        z_smem[lm0 + 1][lr0 + 1] = acc[nm][3] * sr1;
    }
    __syncthreads();

    const int sw_idx = eid * (H >> 5) + (blk << 2) + (lane >> 3);
    const uint32_t sw_w1_out = w1_sign_out[sw_idx];
    const uint32_t sw_w2_in  = w2_sign_in[sw_idx];
    const int bit0 = (lane & 7) << 2;
    const int idx  = lane << 2;
    const int h_q_stride = H >> 2;
    const int h_kb = H >> 7;

    for (int lm = warp_id; lm < cnt; lm += 8) {
        float4 z4 = *reinterpret_cast<const float4*>(&z_smem[lm][idx]);
        float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
        wht128_warp(v0, v1, v2, v3);
        apply_signs4(v0, v1, v2, v3, sw_w1_out, bit0);
        v0 = clamped_relu2(v0, clamp_scale);
        v1 = clamped_relu2(v1, clamp_scale);
        v2 = clamped_relu2(v2, clamp_scale);
        v3 = clamped_relu2(v3, clamp_scale);
        apply_signs4(v0, v1, v2, v3, sw_w2_in, bit0);
        wht128_warp(v0, v1, v2, v3);
        float sc = 0.0f;
        int32_t bsum = 0;
        uint32_t packed = USE_MAGIC
            ? quant_block128_a8_warp_magic(v0, v1, v2, v3, sc, bsum)
            : quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
        int slot_m = start + lm;
        inter_q[static_cast<int64_t>(slot_m) * h_q_stride + (blk << 5) + lane] = packed;
        if (lane == 0) inter_sc[static_cast<int64_t>(slot_m) * h_kb + blk] = sc;
    }
}

__global__ void __launch_bounds__(256, 2) fitq_moe_w2_a8_imma_prefill_m64_og10_1x8_ldsm_kernel(
    const uint32_t* __restrict__ inter_q,
    const float* __restrict__ inter_sc,
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams,
    const float* __restrict__ w2_srow,
    uint8_t* __restrict__ o_grouped_og10,
    int H, int L, int l2_mode)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count;
    const bool use_ef = (l2_mode == 0) ? true :
                        ((l2_mode == 2) ? ((cm.pad & 1) != 0) : ((cm.pad & 2) != 0));

    extern __shared__ uint8_t smem_raw[];
    FitqMoeM64LdsmPipe3Smem& pipe = *reinterpret_cast<FitqMoeM64LdsmPipe3Smem*>(smem_raw);
    float (*z_smem)[132] = reinterpret_cast<float (*)[132]>(smem_raw);

    constexpr int W_WORDS = 28;
    const int blk     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int k_tiles       = H >> 4;
    const int n_kb          = H >> 7;
    const int n_tiles_per_e = L >> 4;
    const int k_q_stride    = H >> 2;

    if (tid < 64) {
        pipe.asc[0][tid] = 0.0f;
        pipe.asc[1][tid] = 0.0f;
        pipe.asc[2][tid] = 0.0f;
    }
    if (lane < 8) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (int row = cnt + warp_id; row < 64; row += 8) {
            pipe.a[0][row][lane] = z4;
            pipe.a[1][row][lane] = z4;
            pipe.a[2][row][lane] = z4;
        }
    }
    __syncthreads();

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const int my_nt = (blk << 3) + warp_id;
    const uint32_t* my_tile_row = w2_streams
        + ((static_cast<int64_t>(eid) * n_tiles_per_e + my_nt) * k_tiles) * W_WORDS;

    const int n_a_loads = cnt << 3;
    int a_row0 = -1, a_scol0 = 0, a_row1 = -1, a_scol1 = 0;
    const uint32_t* a_ptr0 = nullptr;
    const uint32_t* a_ptr1 = nullptr;
    if (tid < n_a_loads) {
        a_row0  = tid >> 3;
        int col = tid & 7;
        a_scol0 = col ^ (a_row0 & 7);
        a_ptr0  = inter_q + static_cast<int64_t>(start + a_row0) * k_q_stride + (col << 2);
    }
    if (tid + 256 < n_a_loads) {
        int idx = tid + 256;
        a_row1  = idx >> 3;
        int col = idx & 7;
        a_scol1 = col ^ (a_row1 & 7);
        a_ptr1  = inter_q + static_cast<int64_t>(start + a_row1) * k_q_stride + (col << 2);
    }
    const float* asc_ptr = (tid < cnt) ? (inter_sc + static_cast<int64_t>(start + tid) * n_kb) : nullptr;

    auto issue_k128 = [&](int kb, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(kb << 3) * W_WORDS;
        uint32_t* wdst = pipe.raw[st][warp_id];
        if (use_ef) {
            cp_async_cg_evict_first_256(wdst + (lane << 2), wsrc + (lane << 2), l2_pol);
            if (lane < 24) cp_async_cg_evict_first_256(wdst + 128 + (lane << 2), wsrc + 128 + (lane << 2), l2_pol);
        } else {
            cp_async_cg_l2_256(wdst + (lane << 2), wsrc + (lane << 2));
            if (lane < 24) cp_async_cg_l2_256(wdst + 128 + (lane << 2), wsrc + 128 + (lane << 2));
        }
        if (a_ptr0 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row0][a_scol0], a_ptr0 + (kb << 5));
        if (a_ptr1 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row1][a_scol1], a_ptr1 + (kb << 5));
        if (asc_ptr != nullptr) cp_async_ca_4(&pipe.asc[st][tid], asc_ptr + kb);
        cp_async_commit();
    };

    issue_k128(0, 0);
    if (n_kb > 1) issue_k128(1, 1);

    float acc[8][4];
    #pragma unroll
    for (int nm = 0; nm < 8; ++nm) {
        acc[nm][0] = acc[nm][1] = acc[nm][2] = acc[nm][3] = 0.0f;
    }

    const int n_act_exact = (cnt + 7) >> 3;
    const int n_act_r = ((n_act_exact + 1) >> 1) << 1; // {2, 4, 6, 8}

    int st = 0, nxt2 = 2;
    for (int kb = 0; kb < n_kb; ++kb) {
        if (kb + 1 < n_kb) cp_async_wait<1>();
        else               cp_async_wait<0>();
        __syncthreads();
        if (kb + 2 < n_kb) issue_k128(kb + 2, nxt2);

        if (n_act_r == 8)      fitq_moe_m64_1x8_ldsm_k128_step<8, false>(acc, pipe.raw[st][warp_id], pipe.a[st], pipe.asc[st], lane, g, c);
        else if (n_act_r == 6) fitq_moe_m64_1x8_ldsm_k128_step<6, false>(acc, pipe.raw[st][warp_id], pipe.a[st], pipe.asc[st], lane, g, c);
        else if (n_act_r == 4) fitq_moe_m64_1x8_ldsm_k128_step<4, false>(acc, pipe.raw[st][warp_id], pipe.a[st], pipe.asc[st], lane, g, c);
        else                   fitq_moe_m64_1x8_ldsm_k128_step<2, false>(acc, pipe.raw[st][warp_id], pipe.a[st], pipe.asc[st], lane, g, c);

        st = (st == 2) ? 0 : (st + 1);
        nxt2 = (nxt2 == 2) ? 0 : (nxt2 + 1);
    }

    const int r0 = (blk << 7) + (warp_id << 4) + (g << 1);
    const float sr0 = w2_srow[static_cast<int64_t>(eid) * L + r0];
    const float sr1 = w2_srow[static_cast<int64_t>(eid) * L + r0 + 1];

    // Mandatory barrier before z_smem overwrites pipe.
    __syncthreads();
    const int lr0 = (warp_id << 4) + (g << 1);
    #pragma unroll
    for (int nm = 0; nm < 8; ++nm) {
        if (nm >= n_act_exact) break;
        const int lm0 = (nm << 3) + (c << 1);
        z_smem[lm0][lr0]         = acc[nm][0] * sr0;
        z_smem[lm0][lr0 + 1]     = acc[nm][2] * sr1;
        z_smem[lm0 + 1][lr0]     = acc[nm][1] * sr0;
        z_smem[lm0 + 1][lr0 + 1] = acc[nm][3] * sr1;
    }
    __syncthreads();

    const int idx = lane << 2;
    const int n_blks = L >> 7;
    const size_t slot_b = fitq_og10_slot_bytes(L);
    const size_t lo_off = static_cast<size_t>(blk) << 7;
    const size_t hi_off = (static_cast<size_t>(n_blks) << 7) + (static_cast<size_t>(blk) << 5);
    const size_t sc_off = (static_cast<size_t>(n_blks) << 7) + (static_cast<size_t>(n_blks) << 5);

    for (int lm = warp_id; lm < cnt; lm += 8) {
        float4 z4 = *reinterpret_cast<const float4*>(&z_smem[lm][idx]);
        float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        bool has_nan = __any_sync(0xffffffffu, (v0 != v0) | (v1 != v1) | (v2 != v2) | (v3 != v3));
        int slot_m = start + lm;
        float wt = gather_wt[slot_m];
        float inv = (amax > 1e-30f) ? (511.0f / amax) : 0.0f;
        float sc  = has_nan ? __int_as_float(0x7fc00000) : ((amax * (1.0f / 511.0f)) * wt * INV_SQRT_128);

        uint32_t u0 = __float_as_uint(fmaf(v0, inv, 12582912.0f + 512.0f)) & 0x3FFu;
        uint32_t u1 = __float_as_uint(fmaf(v1, inv, 12582912.0f + 512.0f)) & 0x3FFu;
        uint32_t u2 = __float_as_uint(fmaf(v2, inv, 12582912.0f + 512.0f)) & 0x3FFu;
        uint32_t u3 = __float_as_uint(fmaf(v3, inv, 12582912.0f + 512.0f)) & 0x3FFu;
        uint32_t lo32 = u0 | (u1 << 10) | (u2 << 20) | ((u3 & 3u) << 30);
        uint8_t  hi8  = static_cast<uint8_t>(u3 >> 2);

        uint8_t* slot_base = o_grouped_og10 + static_cast<int64_t>(slot_m) * slot_b;
        reinterpret_cast<uint32_t*>(slot_base + lo_off)[lane] = lo32;
        (slot_base + hi_off)[lane] = hi8;
        if (lane == 0) reinterpret_cast<float*>(slot_base + sc_off)[blk] = sc;
    }
}

template <bool WRITE_OGROUPED>
__global__ void __launch_bounds__(256, 2) fitq_moe_w2_a8_imma_prefill_m64_1x8_ldsm_kernel(
    const uint32_t* __restrict__ inter_q,
    const float* __restrict__ inter_sc,
    const FitqChunkMeta* __restrict__ chunks,
    const int32_t* __restrict__ d_num_chunks,
    const int32_t* __restrict__ gather_tok,
    const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams,
    const float* __restrict__ w2_srow,
    const uint32_t* __restrict__ w2_sign_out,
    float* __restrict__ out_accum_f32,
    __nv_bfloat16* __restrict__ o_grouped_bf16,
    int H, int L, int l2_mode)
{
    const int ch_idx = blockIdx.y;
    if (ch_idx >= d_num_chunks[0]) return;
    const FitqChunkMeta cm = chunks[ch_idx];
    const int eid   = cm.expert_id;
    const int start = cm.start;
    const int cnt   = cm.count;
    const bool use_ef = (l2_mode == 0) ? true :
                        ((l2_mode == 2) ? ((cm.pad & 1) != 0) : ((cm.pad & 2) != 0));

    extern __shared__ uint8_t smem_raw[];
    FitqMoeM64LdsmPipe3Smem& pipe = *reinterpret_cast<FitqMoeM64LdsmPipe3Smem*>(smem_raw);
    float (*z_smem)[132] = reinterpret_cast<float (*)[132]>(smem_raw);

    constexpr int W_WORDS = 28;
    const int blk     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int k_tiles       = H >> 4;
    const int n_kb          = H >> 7;
    const int n_tiles_per_e = L >> 4;
    const int k_q_stride    = H >> 2;

    if (tid < 64) {
        pipe.asc[0][tid] = 0.0f;
        pipe.asc[1][tid] = 0.0f;
        pipe.asc[2][tid] = 0.0f;
    }
    if (lane < 8) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (int row = cnt + warp_id; row < 64; row += 8) {
            pipe.a[0][row][lane] = z4;
            pipe.a[1][row][lane] = z4;
            pipe.a[2][row][lane] = z4;
        }
    }
    __syncthreads();

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const int my_nt = (blk << 3) + warp_id;
    const uint32_t* my_tile_row = w2_streams
        + ((static_cast<int64_t>(eid) * n_tiles_per_e + my_nt) * k_tiles) * W_WORDS;

    const int n_a_loads = cnt << 3;
    int a_row0 = -1, a_scol0 = 0, a_row1 = -1, a_scol1 = 0;
    const uint32_t* a_ptr0 = nullptr;
    const uint32_t* a_ptr1 = nullptr;
    if (tid < n_a_loads) {
        a_row0  = tid >> 3;
        int col = tid & 7;
        a_scol0 = col ^ (a_row0 & 7);
        a_ptr0  = inter_q + static_cast<int64_t>(start + a_row0) * k_q_stride + (col << 2);
    }
    if (tid + 256 < n_a_loads) {
        int idx = tid + 256;
        a_row1  = idx >> 3;
        int col = idx & 7;
        a_scol1 = col ^ (a_row1 & 7);
        a_ptr1  = inter_q + static_cast<int64_t>(start + a_row1) * k_q_stride + (col << 2);
    }
    const float* asc_ptr = (tid < cnt) ? (inter_sc + static_cast<int64_t>(start + tid) * n_kb) : nullptr;

    auto issue_k128 = [&](int kb, int st) {
        const uint32_t* wsrc = my_tile_row + static_cast<int64_t>(kb << 3) * W_WORDS;
        uint32_t* wdst = pipe.raw[st][warp_id];
        if (use_ef) {
            cp_async_cg_evict_first_256(wdst + (lane << 2), wsrc + (lane << 2), l2_pol);
            if (lane < 24) cp_async_cg_evict_first_256(wdst + 128 + (lane << 2), wsrc + 128 + (lane << 2), l2_pol);
        } else {
            cp_async_cg_l2_256(wdst + (lane << 2), wsrc + (lane << 2));
            if (lane < 24) cp_async_cg_l2_256(wdst + 128 + (lane << 2), wsrc + 128 + (lane << 2));
        }
        if (a_ptr0 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row0][a_scol0], a_ptr0 + (kb << 5));
        if (a_ptr1 != nullptr) cp_async_cg_l2_256(&pipe.a[st][a_row1][a_scol1], a_ptr1 + (kb << 5));
        if (asc_ptr != nullptr) cp_async_ca_4(&pipe.asc[st][tid], asc_ptr + kb);
        cp_async_commit();
    };

    issue_k128(0, 0);
    if (n_kb > 1) issue_k128(1, 1);

    float acc[8][4];
    #pragma unroll
    for (int nm = 0; nm < 8; ++nm) {
        acc[nm][0] = acc[nm][1] = acc[nm][2] = acc[nm][3] = 0.0f;
    }

    const int n_act_exact = (cnt + 7) >> 3;
    const int n_act_r = ((n_act_exact + 1) >> 1) << 1;

    int st = 0, nxt2 = 2;
    for (int kb = 0; kb < n_kb; ++kb) {
        if (kb + 1 < n_kb) cp_async_wait<1>();
        else               cp_async_wait<0>();
        __syncthreads();
        if (kb + 2 < n_kb) issue_k128(kb + 2, nxt2);

        if (n_act_r == 8)      fitq_moe_m64_1x8_ldsm_k128_step<8, false>(acc, pipe.raw[st][warp_id], pipe.a[st], pipe.asc[st], lane, g, c);
        else if (n_act_r == 6) fitq_moe_m64_1x8_ldsm_k128_step<6, false>(acc, pipe.raw[st][warp_id], pipe.a[st], pipe.asc[st], lane, g, c);
        else if (n_act_r == 4) fitq_moe_m64_1x8_ldsm_k128_step<4, false>(acc, pipe.raw[st][warp_id], pipe.a[st], pipe.asc[st], lane, g, c);
        else                   fitq_moe_m64_1x8_ldsm_k128_step<2, false>(acc, pipe.raw[st][warp_id], pipe.a[st], pipe.asc[st], lane, g, c);

        st = (st == 2) ? 0 : (st + 1);
        nxt2 = (nxt2 == 2) ? 0 : (nxt2 + 1);
    }

    const int r0 = (blk << 7) + (warp_id << 4) + (g << 1);
    const float sr0 = w2_srow[static_cast<int64_t>(eid) * L + r0];
    const float sr1 = w2_srow[static_cast<int64_t>(eid) * L + r0 + 1];

    __syncthreads();
    const int lr0 = (warp_id << 4) + (g << 1);
    #pragma unroll
    for (int nm = 0; nm < 8; ++nm) {
        if (nm >= n_act_exact) break;
        const int lm0 = (nm << 3) + (c << 1);
        z_smem[lm0][lr0]         = acc[nm][0] * sr0;
        z_smem[lm0][lr0 + 1]     = acc[nm][2] * sr1;
        z_smem[lm0 + 1][lr0]     = acc[nm][1] * sr0;
        z_smem[lm0 + 1][lr0 + 1] = acc[nm][3] * sr1;
    }
    __syncthreads();

    const int sw_idx = eid * (L >> 5) + (blk << 2) + (lane >> 3);
    const uint32_t sw_w2_out = w2_sign_out[sw_idx];
    const int bit0 = (lane & 7) << 2;
    const int idx  = lane << 2;

    for (int lm = warp_id; lm < cnt; lm += 8) {
        float4 z4 = *reinterpret_cast<const float4*>(&z_smem[lm][idx]);
        float v0 = z4.x, v1 = z4.y, v2 = z4.z, v3 = z4.w;
        wht128_warp(v0, v1, v2, v3);
        apply_signs4(v0, v1, v2, v3, sw_w2_out, bit0);
        int slot_m = start + lm;
        float wt = gather_wt[slot_m];
        if constexpr (WRITE_OGROUPED) {
            __nv_bfloat162 r01 = __floats2bfloat162_rn(v0 * wt, v1 * wt);
            __nv_bfloat162 r23 = __floats2bfloat162_rn(v2 * wt, v3 * wt);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&r01);
            u.y = *reinterpret_cast<const uint32_t*>(&r23);
            *reinterpret_cast<uint2*>(o_grouped_bf16 + static_cast<int64_t>(slot_m) * L + (blk << 7) + idx) = u;
        } else {
            int tok = gather_tok[slot_m];
            float* dst = out_accum_f32 + static_cast<int64_t>(tok) * L + (blk << 7) + idx;
            atomicAdd(dst + 0, v0 * wt);
            atomicAdd(dst + 1, v1 * wt);
            atomicAdd(dst + 2, v2 * wt);
            atomicAdd(dst + 3, v3 * wt);
        }
    }
}

static inline void ensure_moe_k128_smem_attr() {
    static bool s_init = false;
    if (!s_init) {
        int sm = static_cast<int>(FITQ_MOE_K128_SMEM_BYTES);
        cudaFuncSetAttribute(fitq_moe_w1_a8_imma_prefill_k128_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
        cudaFuncSetAttribute(fitq_moe_w2_a8_imma_prefill_k128_kernel<false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
        cudaFuncSetAttribute(fitq_moe_w2_a8_imma_prefill_k128_kernel<true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
        int sm64 = static_cast<int>(FITQ_MOE_M64_SMEM_BYTES);
        cudaFuncSetAttribute(fitq_moe_w1_a8_imma_prefill_m64_kernel<false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm64);
        cudaFuncSetAttribute(fitq_moe_w1_a8_imma_prefill_m64_kernel<true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm64);
        cudaFuncSetAttribute(fitq_moe_w2_a8_imma_prefill_m64_kernel<false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm64);
        cudaFuncSetAttribute(fitq_moe_w2_a8_imma_prefill_m64_kernel<true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm64);
        cudaFuncSetAttribute(fitq_moe_w2_a8_imma_prefill_m64_og10_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm64);
        int sm64_ldsm = static_cast<int>(FITQ_MOE_M64_LDSM_SMEM_BYTES);
        cudaFuncSetAttribute(fitq_moe_w1_a8_imma_prefill_m64_1x8_ldsm_kernel<false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm64_ldsm);
        cudaFuncSetAttribute(fitq_moe_w1_a8_imma_prefill_m64_1x8_ldsm_kernel<true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm64_ldsm);
        cudaFuncSetAttribute(fitq_moe_w2_a8_imma_prefill_m64_1x8_ldsm_kernel<false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm64_ldsm);
        cudaFuncSetAttribute(fitq_moe_w2_a8_imma_prefill_m64_1x8_ldsm_kernel<true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm64_ldsm);
        cudaFuncSetAttribute(fitq_moe_w2_a8_imma_prefill_m64_og10_1x8_ldsm_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm64_ldsm);
        s_init = true;
    }
}

// ============================================================================
// 5. Fast Gathered fq6 Rerank Kernel for PCA-256 Draft LM Head (rot_out == 1)
//    4 warps/CTA = 4 candidate vocab rows per CTA; each warp decodes ONLY the
//    single target row `sub = r & 15` across all K/16 tiles (zero wasted rows!).
// ============================================================================
__global__ void fitq_pca_rerank_fq6_kernel(
    const float* __restrict__ h_rot_f32,    // [B_d, K]
    const float* __restrict__ h_sum_f32,    // [B_d]
    const uint32_t* __restrict__ streams,   // [N/16, K/16, 48]
    const float* __restrict__ s_row,        // [N]
    const int32_t* __restrict__ short_ids,  // [B_d, K_short]
    float* __restrict__ short_logits,       // [B_d, K_short]
    int K_short, int K)
{
    const int b = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = (blockIdx.x << 2) + warp_id;
    if (j >= K_short) return;

    const int row = short_ids[b * K_short + j];
    const int nt  = row >> 4;
    const int sub = row & 15; // row inside 16x16 tile
    const int k_tiles = K >> 4;
    const uint32_t* tile_row = streams + static_cast<int64_t>(nt) * k_tiles * 48;
    const float* hb = h_rot_f32 + static_cast<int64_t>(b) * K;

    // 32 lanes = 8 kt-tiles in parallel (kt_sub = lane >> 2) x 4 lanes/tile (c = lane & 3).
    // Each 4-lane group loads 1 unique word/lane (q_idx, j_prev, f0, f1) -> 3x fewer LSU ops,
    // and unrolls 2x along kt to double DRAM memory-level parallelism!
    const int kt_sub = lane >> 2;
    const int c      = lane & 3;
    const int base4  = lane & ~3;
    const int q_idx  = sub;
    const int j_prev = (sub - 1) & 15;
    const int f_base = 16 + (sub << 1);
    const int my_off = (c == 0) ? q_idx : ((c == 1) ? j_prev : (f_base + (c - 2)));
    const int f_src  = base4 + 2 + (c >> 1);
    const int f_sh   = (c & 1) << 2;
    const uint32_t k0 = c_fitq_k0[c];
    const uint32_t k1 = c_fitq_k1[c];

    auto eval_tile = [&](uint32_t w_mine, const float4& h4, float& a) {
        uint32_t wc_curr = __shfl_sync(0xffffffffu, w_mine, base4);
        uint32_t wc_prev = __shfl_sync(0xffffffffu, w_mine, base4 + 1);
        uint32_t fw      = __shfl_sync(0xffffffffu, w_mine, f_src);
        uint32_t state = (c == 3) ? wc_curr
            : __funnelshift_l(wc_curr, wc_prev, (c + 1) << 3);
        uint32_t q = swar_nib_sum(state, k0) + swar_nib_sum(state, k1);
        uint32_t f = (fw >> f_sh) & 0x0F0F0F0Fu;
        uint32_t r = q * 3u + (f << 2);
        a = fmaf(static_cast<float>(r & 0xFFu),         h4.x,
            fmaf(static_cast<float>((r >> 8) & 0xFFu),  h4.y,
            fmaf(static_cast<float>((r >> 16) & 0xFFu), h4.z,
            fmaf(static_cast<float>(r >> 24),           h4.w, a))));
    };

    float acc = 0.0f;
    int kt = kt_sub;
    for (; kt + 8 < k_tiles; kt += 16) {
        const uint32_t* tp0 = tile_row + static_cast<int64_t>(kt) * 48;
        const uint32_t* tp1 = tp0 + 8 * 48;
        uint32_t w0 = ld_cs_u32(tp0 + my_off);
        uint32_t w1 = ld_cs_u32(tp1 + my_off);
        float4 h4_0 = *reinterpret_cast<const float4*>(hb + (kt << 4) + (c << 2));
        float4 h4_1 = *reinterpret_cast<const float4*>(hb + ((kt + 8) << 4) + (c << 2));
        eval_tile(w0, h4_0, acc);
        eval_tile(w1, h4_1, acc);
    }
    if (kt < k_tiles) {
        const uint32_t* tp0 = tile_row + static_cast<int64_t>(kt) * 48;
        uint32_t w0 = ld_cs_u32(tp0 + my_off);
        float4 h4_0 = *reinterpret_cast<const float4*>(hb + (kt << 4) + (c << 2));
        eval_tile(w0, h4_0, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        short_logits[b * K_short + j] = (acc - 120.0f * h_sum_f32[b]) * s_row[row];
    }
}

// 5B. Round 11 Bet #2: 0-ULP Row-Contiguous uint8_t Shadow for fq6 PCA-256 Rerank
//     Expands packed fq6 [N/16, K/16, 48] once at startup into row-contiguous uint8_t [N, K]
//     holding exact r_i in [0, 240], eliminating 5.3x-8.0x DRAM sector amplification and all
//     trellis ALU while preserving the exact per-lane FP32 accumulation tree (0.0 ULP!).
__global__ void fitq_build_fq6_u8_shadow_kernel(
    const uint32_t* __restrict__ streams, // [N/16, K/16, 48]
    uint8_t* __restrict__ dst_u8,         // [N, K]
    int N, int K)
{
    const int k_tiles = K >> 4;
    const int n_tiles = N >> 4;
    const int64_t tile_idx = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int64_t total_tiles = static_cast<int64_t>(n_tiles) * k_tiles;
    if (tile_idx >= total_tiles) return;

    const int nt = static_cast<int>(tile_idx / k_tiles);
    const int kt = static_cast<int>(tile_idx - static_cast<int64_t>(nt) * k_tiles);
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2; // 0..7
    const int c    = lane & 3;  // 0..3
    const uint32_t* tp = streams + tile_idx * 48;

    __shared__ uint32_t s_tile[4][48];
    const int warp_id = threadIdx.x >> 5;
    s_tile[warp_id][lane] = tp[lane];
    if (lane < 16) s_tile[warp_id][32 + lane] = tp[32 + lane];
    __syncwarp();

    uint32_t r0, r1;
    fitq_decode_optc_raw<3>(s_tile[warp_id], g, c, r0, r1);
    const int row0 = (nt << 4) + (g << 1);
    const int col4 = (kt << 2) + c; // uint32_t index along K/4
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(dst_u8);
    const int64_t k_u32 = K >> 2;
    out_u32[static_cast<int64_t>(row0) * k_u32 + col4]     = r0;
    out_u32[static_cast<int64_t>(row0 + 1) * k_u32 + col4] = r1;
}

__global__ void fitq_pca_rerank_u8_kernel(
    const float* __restrict__ h_rot_f32,    // [B_d, K]
    const float* __restrict__ h_sum_f32,    // [B_d]
    const uint8_t* __restrict__ u8_shadow,  // [N, K] row-contiguous r_i in [0, 240]
    const float* __restrict__ s_row,        // [N]
    const int32_t* __restrict__ short_ids,  // [B_d, K_short]
    float* __restrict__ short_logits,       // [B_d, K_short]
    int K_short, int K)
{
    const int b = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = (blockIdx.x << 2) + warp_id;
    if (j >= K_short) return;

    const int row = short_ids[b * K_short + j];
    const int k_u32 = K >> 2; // K / 4 (1408 for K=5632 -> 44 contiguous 128B warp steps!)
    const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(u8_shadow) + static_cast<int64_t>(row) * k_u32;
    const float* hb = h_rot_f32 + static_cast<int64_t>(b) * K;

    auto accum_u32 = [&](uint32_t r, const float4& h4, float& a) {
        a = fmaf(static_cast<float>(r & 0xFFu),         h4.x,
            fmaf(static_cast<float>((r >> 8) & 0xFFu),  h4.y,
            fmaf(static_cast<float>((r >> 16) & 0xFFu), h4.z,
            fmaf(static_cast<float>(r >> 24),           h4.w, a))));
    };

    float acc = 0.0f;
    int col = lane; // exact 1:1 with (kt_sub << 2) + c in fitq_pca_rerank_fq6_kernel -> 0 ULP!
    for (; col + 96 < k_u32; col += 128) {
        uint32_t r0 = ld_cs_u32(row_u32 + col);
        uint32_t r1 = ld_cs_u32(row_u32 + col + 32);
        uint32_t r2 = ld_cs_u32(row_u32 + col + 64);
        uint32_t r3 = ld_cs_u32(row_u32 + col + 96);
        float4 h0 = *reinterpret_cast<const float4*>(hb + (col << 2));
        float4 h1 = *reinterpret_cast<const float4*>(hb + ((col + 32) << 2));
        float4 h2 = *reinterpret_cast<const float4*>(hb + ((col + 64) << 2));
        float4 h3 = *reinterpret_cast<const float4*>(hb + ((col + 96) << 2));
        accum_u32(r0, h0, acc);
        accum_u32(r1, h1, acc);
        accum_u32(r2, h2, acc);
        accum_u32(r3, h3, acc);
    }
    for (; col < k_u32; col += 32) {
        uint32_t r0 = ld_cs_u32(row_u32 + col);
        float4 h0 = *reinterpret_cast<const float4*>(hb + (col << 2));
        accum_u32(r0, h0, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        short_logits[b * K_short + j] = (acc - 120.0f * h_sum_f32[b]) * s_row[row];
    }
}

// ============================================================================
// Dispatch Helpers
// ============================================================================
template <int CODE, bool F32_OUT, bool ACCUM_Y>
void dispatch_a8_imma_linear(
    const uint32_t* A_q, const float* A_scale, const float* A_sum,
    const LinearWeight& W, void* Z_out, int M, cudaStream_t stream)
{
    const uint32_t* st = static_cast<const uint32_t*>(W.data);
    const int grid = W.N >> 4;
    const bool use_nw8 = (grid <= 96) && ((W.K >> 7) >= 8);
    // [AF:AF_LMHEAD_M32] M > 16 only arrives here when af_lmhead_m32() is true
    if constexpr (CODE == 3 && F32_OUT && !ACCUM_Y) {
        if (M > 24) {
            fitq_a8_imma_splitk_kernel<CODE, 4, 4, F32_OUT, ACCUM_Y><<<grid, 128, 0, stream>>>(
                A_q, A_scale, A_sum, st, W.fitq_s_row, Z_out, M, W.N, W.K);
            return;
        }
        if (M > 16) {
            fitq_a8_imma_splitk_kernel<CODE, 4, 3, F32_OUT, ACCUM_Y><<<grid, 128, 0, stream>>>(
                A_q, A_scale, A_sum, st, W.fitq_s_row, Z_out, M, W.N, W.K);
            return;
        }
    }
    // [/AF]
    if (M <= 8) {
        if (use_nw8) {
            fitq_a8_imma_splitk_kernel<CODE, 8, 1, F32_OUT, ACCUM_Y><<<grid, 256, 0, stream>>>(
                A_q, A_scale, A_sum, st, W.fitq_s_row, Z_out, M, W.N, W.K);
        } else {
            fitq_a8_imma_splitk_kernel<CODE, 4, 1, F32_OUT, ACCUM_Y><<<grid, 128, 0, stream>>>(
                A_q, A_scale, A_sum, st, W.fitq_s_row, Z_out, M, W.N, W.K);
        }
    } else {
        if (use_nw8) {
            fitq_a8_imma_splitk_kernel<CODE, 8, 2, F32_OUT, ACCUM_Y><<<grid, 256, 0, stream>>>(
                A_q, A_scale, A_sum, st, W.fitq_s_row, Z_out, M, W.N, W.K);
        } else {
            fitq_a8_imma_splitk_kernel<CODE, 4, 2, F32_OUT, ACCUM_Y><<<grid, 128, 0, stream>>>(
                A_q, A_scale, A_sum, st, W.fitq_s_row, Z_out, M, W.N, W.K);
        }
    }
}

// [AF:AF_FITQ_SK2] Use the original table outside dedicated TP2 decode graphs.
int choose_decode_n128_split_k(int N, int K, int M) {
    return af_decode_n128_splits(N, K, M, AfDecodeDispatch::active() && af(AF_FITQ_SK2));
}
// [/AF]

template <int CODE, bool ACCUM_Y, bool GDP_WO = false> // [AF:AF_GDP_WO_PDL] [/AF]
void dispatch_a8_imma_decode_n128(
    const uint32_t* A_q, const float* A_scale, const float* A_sum,
    const LinearWeight& W, __nv_bfloat16* Y_out,
    float* sk_partial, int32_t* sk_arrive,
    int M, cudaStream_t stream)
{
    const uint32_t* st = static_cast<const uint32_t*>(W.data);
    const int n_blk   = W.N >> 7;
    const int split_k = choose_decode_n128_split_k(W.N, W.K, M);
    dim3 grid(n_blk, split_k);
    // [AF:AF_DENSE_PDL] Only AF_GDP_WO_PDL has an explicit producer trigger.
    // Its output, both split buffers and any old Y are first read after wait.
    if (GDP_WO || af_dense_pdl(af(AF_DENSE_PDL), M, W.N, W.K)) {
        cudaLaunchAttribute opt{};
        opt.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        opt.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(256);
        cfg.stream = stream;
        cfg.attrs = &opt;
        cfg.numAttrs = 1;
        auto launch = [&](auto tile) {
            constexpr int nm = decltype(tile)::value;
            NC_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fitq_a8_imma_decode_n128_kernel<CODE, nm, ACCUM_Y, true, GDP_WO>,
                A_q, A_scale, A_sum, st, W.fitq_s_row, W.fitq_sign_out, Y_out,
                sk_partial, sk_arrive, M, W.N, W.K));
        };
        if constexpr (GDP_WO) {
            if      (M <= 8)  launch(std::integral_constant<int, 1>{});
            else if (M <= 16) launch(std::integral_constant<int, 2>{});
            else if (M <= 24) launch(std::integral_constant<int, 3>{});
            else              launch(std::integral_constant<int, 4>{});
        } else launch(std::integral_constant<int, 1>{});
        return;
    }
    // [/AF]
    if (M <= 8) {
        fitq_a8_imma_decode_n128_kernel<CODE, 1, ACCUM_Y><<<grid, 256, 0, stream>>>(
            A_q, A_scale, A_sum, st, W.fitq_s_row, W.fitq_sign_out, Y_out,
            sk_partial, sk_arrive, M, W.N, W.K);
    } else if (M <= 16) {
        fitq_a8_imma_decode_n128_kernel<CODE, 2, ACCUM_Y><<<grid, 256, 0, stream>>>(
            A_q, A_scale, A_sum, st, W.fitq_s_row, W.fitq_sign_out, Y_out,
            sk_partial, sk_arrive, M, W.N, W.K);
    } else if (M <= 24) {
        fitq_a8_imma_decode_n128_kernel<CODE, 3, ACCUM_Y><<<grid, 256, 0, stream>>>(
            A_q, A_scale, A_sum, st, W.fitq_s_row, W.fitq_sign_out, Y_out,
            sk_partial, sk_arrive, M, W.N, W.K);
    } else {
        fitq_a8_imma_decode_n128_kernel<CODE, 4, ACCUM_Y><<<grid, 256, 0, stream>>>(
            A_q, A_scale, A_sum, st, W.fitq_s_row, W.fitq_sign_out, Y_out,
            sk_partial, sk_arrive, M, W.N, W.K);
    }
}

void dispatch_fitq_prequant_decode_bf16(
    const uint32_t* A_q, const float* A_scale, const float* A_sum,
    const LinearWeight& W, __nv_bfloat16* Y_out,
    FitqStreamWorkspace& ws, int mb, bool accumulate_y, cudaStream_t stream)
{
    const int code_i = static_cast<int>(W.fitq_code);
    const bool rot_out = (W.fitq_rot_out > 1);
    float* sk_partial = reinterpret_cast<float*>(ws.ztmp_bf16) + 16384;
    if (rot_out && (W.N >> 7) >= 1 && (W.N >> 7) <= 512) {
        if (code_i == 1) {
            if (accumulate_y) dispatch_a8_imma_decode_n128<1, true>(A_q, A_scale, A_sum, W, Y_out, sk_partial, ws.d_sk_arrive, mb, stream);
            else              dispatch_a8_imma_decode_n128<1, false>(A_q, A_scale, A_sum, W, Y_out, sk_partial, ws.d_sk_arrive, mb, stream);
        } else if (code_i == 2) {
            if (accumulate_y) dispatch_a8_imma_decode_n128<2, true>(A_q, A_scale, A_sum, W, Y_out, sk_partial, ws.d_sk_arrive, mb, stream);
            else              dispatch_a8_imma_decode_n128<2, false>(A_q, A_scale, A_sum, W, Y_out, sk_partial, ws.d_sk_arrive, mb, stream);
        } else {
            if (accumulate_y) dispatch_a8_imma_decode_n128<3, true>(A_q, A_scale, A_sum, W, Y_out, sk_partial, ws.d_sk_arrive, mb, stream);
            else              dispatch_a8_imma_decode_n128<3, false>(A_q, A_scale, A_sum, W, Y_out, sk_partial, ws.d_sk_arrive, mb, stream);
        }
        return;
    }
    void* z_dst = (rot_out && accumulate_y) ? static_cast<void*>(ws.ztmp_bf16) : static_cast<void*>(Y_out);
    const bool gemm_accum = (!rot_out) && accumulate_y;
    if (code_i == 1) {
        if (gemm_accum) dispatch_a8_imma_linear<1, false, true>(A_q, A_scale, A_sum, W, z_dst, mb, stream);
        else            dispatch_a8_imma_linear<1, false, false>(A_q, A_scale, A_sum, W, z_dst, mb, stream);
    } else if (code_i == 2) {
        if (gemm_accum) dispatch_a8_imma_linear<2, false, true>(A_q, A_scale, A_sum, W, z_dst, mb, stream);
        else            dispatch_a8_imma_linear<2, false, false>(A_q, A_scale, A_sum, W, z_dst, mb, stream);
    } else {
        if (gemm_accum) dispatch_a8_imma_linear<3, false, true>(A_q, A_scale, A_sum, W, z_dst, mb, stream);
        else            dispatch_a8_imma_linear<3, false, false>(A_q, A_scale, A_sum, W, z_dst, mb, stream);
    }
    if (rot_out) {
        dim3 g_out(((W.N >> 7) + 3) / 4, mb);
        if (accumulate_y) {
            fitq_rot_out_bf16_kernel<true><<<g_out, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(z_dst), W.N, W.fitq_sign_out, Y_out, W.N, W.N);
        } else {
            fitq_rot_out_bf16_kernel<false><<<g_out, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(z_dst), W.N, W.fitq_sign_out, Y_out, W.N, W.N);
        }
    }
}

void dispatch_fitq_prequant_prefill_bf16(
    const uint32_t* pf_aq, const float* pf_asc, const float* pf_asum,
    const LinearWeight& W, __nv_bfloat16* ym, int mb, bool accumulate_y, cudaStream_t stream,
    const uint4* override_optc = nullptr)
{
    const int code_i = static_cast<int>(W.fitq_code);
    const bool rot_out = (W.fitq_rot_out > 1);
    const int grid = ((mb + 127) >> 7) * (W.N >> 7);
    const uint4* w_optc = (override_optc != nullptr) ? override_optc : W.fitq_optc_shadow;
    if (w_optc != nullptr && (code_i == 2 || code_i == 3) && ((W.N & 127) == 0) && ((W.K & 127) == 0)) {
        if (rot_out && should_use_optc_256x128(mb, W.N)) {
            if (af_optc_bf16(pf_aq, pf_asc, pf_asum, W, w_optc, ym, mb, accumulate_y, stream)) return; // [AF:AF_OPTC_TILE] [/AF]
            const int g256 = ((mb + 255) >> 8) * (W.N >> 7);
            constexpr size_t smem_256 = sizeof(Optc256x128K128Smem);
            const bool t_opt = use_optc_256x128_tail();
            #define DISPATCH_OPTC_256(C, A) \
                do { if (t_opt) { \
                    fitq_a8_imma_prefill_optc_k128_256x128_kernel<C, true, A, true><<<g256, 256, smem_256, stream>>>( \
                        pf_aq, pf_asc, (C == 2) ? pf_asum : nullptr, w_optc, W.fitq_s_row, W.fitq_sign_out, ym, mb, W.N, W.K); \
                } else { \
                    fitq_a8_imma_prefill_optc_k128_256x128_kernel<C, true, A, false><<<g256, 256, smem_256, stream>>>( \
                        pf_aq, pf_asc, (C == 2) ? pf_asum : nullptr, w_optc, W.fitq_s_row, W.fitq_sign_out, ym, mb, W.N, W.K); \
                } } while (0)
            if (code_i == 2) {
                if (accumulate_y) DISPATCH_OPTC_256(2, true); else DISPATCH_OPTC_256(2, false);
            } else {
                if (accumulate_y) DISPATCH_OPTC_256(3, true); else DISPATCH_OPTC_256(3, false);
            }
            #undef DISPATCH_OPTC_256
            return;
        }
        ensure_optc_k128_smem_attr();
        constexpr size_t smem_b = sizeof(OptcK128Smem);
        #define DISPATCH_OPTC(C, R, A) \
            fitq_a8_imma_prefill_optc_k128_kernel<C, R, A><<<grid, 512, smem_b, stream>>>( \
                pf_aq, pf_asc, (C == 2) ? pf_asum : nullptr, w_optc, W.fitq_s_row, W.fitq_sign_out, ym, mb, W.N, W.K)
        if (code_i == 2) {
            if (rot_out) { if (accumulate_y) DISPATCH_OPTC(2, true,  true); else DISPATCH_OPTC(2, true,  false); }
            else         { if (accumulate_y) DISPATCH_OPTC(2, false, true); else DISPATCH_OPTC(2, false, false); }
        } else {
            if (rot_out) { if (accumulate_y) DISPATCH_OPTC(3, true,  true); else DISPATCH_OPTC(3, true,  false); }
            else         { if (accumulate_y) DISPATCH_OPTC(3, false, true); else DISPATCH_OPTC(3, false, false); }
        }
        #undef DISPATCH_OPTC
        return;
    }
    const uint32_t* st = static_cast<const uint32_t*>(W.data);
    #define DISPATCH_PF(C, R, A) \
        fitq_a8_imma_prefill_kernel<C, R, A><<<grid, 512, 0, stream>>>( \
            pf_aq, pf_asc, (C == 2) ? pf_asum : nullptr, st, W.fitq_s_row, W.fitq_sign_out, ym, mb, W.N, W.K)
    if (code_i == 1) {
        if (rot_out) { if (accumulate_y) DISPATCH_PF(1, true,  true); else DISPATCH_PF(1, true,  false); }
        else         { if (accumulate_y) DISPATCH_PF(1, false, true); else DISPATCH_PF(1, false, false); }
    } else if (code_i == 2) {
        if (rot_out) { if (accumulate_y) DISPATCH_PF(2, true,  true); else DISPATCH_PF(2, true,  false); }
        else         { if (accumulate_y) DISPATCH_PF(2, false, true); else DISPATCH_PF(2, false, false); }
    } else {
        if (rot_out) { if (accumulate_y) DISPATCH_PF(3, true,  true); else DISPATCH_PF(3, true,  false); }
        else         { if (accumulate_y) DISPATCH_PF(3, false, true); else DISPATCH_PF(3, false, false); }
    }
    #undef DISPATCH_PF
}

// [AF:AF_LMHEAD_M32] fq6 matrices without output rotation and with more than 96 N16 stripes: the target lm_head
static bool af_lmhead_m32(const LinearWeight& W) {
    return static_cast<int>(W.fitq_code) == 3 && W.fitq_rot_out <= 1 && (W.N >> 4) > 96 && af(AF_LMHEAD_M32) != 0;
}
// [/AF]

template <bool F32_OUT>
void launch_fitq_a8_decode_impl(
    const __nv_bfloat16* X,
    const LinearWeight& W,
    void* Y,
    int M,
    bool accumulate_y,
    cudaStream_t stream)
{
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    const int code_i = static_cast<int>(W.fitq_code);
    const bool rot_out = (W.fitq_rot_out > 1);
    const size_t y_elem_bytes = F32_OUT ? sizeof(float) : sizeof(__nv_bfloat16);

    // Process up to 32 rows in a SINGLE weight pass (NM=1..4) for rot_out BF16 decode; 16 rows for F32/non-rot
    const int row_step = (!F32_OUT && rot_out && (W.N >> 7) >= 1 && (W.N >> 7) <= 512) ? fitq_decode_max_m()
                       : ((F32_OUT && !accumulate_y && af_lmhead_m32(W)) ? 32 : 16); // [AF:AF_LMHEAD_M32] [/AF]
    for (int m0 = 0; m0 < M; m0 += row_step) {
        int mb = std::min(row_step, M - m0);
        const __nv_bfloat16* xm = X + static_cast<int64_t>(m0) * W.K;
        void* ym = static_cast<uint8_t*>(Y) + static_cast<int64_t>(m0) * W.N * y_elem_bytes;

        fitq_rot_quant_a8_decode_kernel<<<mb, 512, 0, stream>>>(
            xm, W.fitq_sign_in, ws.a8_q, ws.a8_scale, (code_i == 2) ? ws.a8_sum : nullptr, W.K);

        if constexpr (!F32_OUT) {
            dispatch_fitq_prequant_decode_bf16(
                ws.a8_q, ws.a8_scale, ws.a8_sum, W, static_cast<__nv_bfloat16*>(ym),
                ws, mb, accumulate_y, stream);
            continue;
        }

        // F32_OUT path (e.g. lm_head rot_out==1): Split-K N16/CTA (+ optional separate rot_out)
        void* z_dst = (rot_out && accumulate_y) ? static_cast<void*>(ws.ztmp_bf16) : ym;
        const bool gemm_accum = (!rot_out) && accumulate_y;

        if (code_i == 1) {
            if (gemm_accum) dispatch_a8_imma_linear<1, F32_OUT, true>(ws.a8_q, ws.a8_scale, ws.a8_sum, W, z_dst, mb, stream);
            else            dispatch_a8_imma_linear<1, F32_OUT, false>(ws.a8_q, ws.a8_scale, ws.a8_sum, W, z_dst, mb, stream);
        } else if (code_i == 2) {
            if (gemm_accum) dispatch_a8_imma_linear<2, F32_OUT, true>(ws.a8_q, ws.a8_scale, ws.a8_sum, W, z_dst, mb, stream);
            else            dispatch_a8_imma_linear<2, F32_OUT, false>(ws.a8_q, ws.a8_scale, ws.a8_sum, W, z_dst, mb, stream);
        } else {
            if (gemm_accum) dispatch_a8_imma_linear<3, F32_OUT, true>(ws.a8_q, ws.a8_scale, ws.a8_sum, W, z_dst, mb, stream);
            else            dispatch_a8_imma_linear<3, F32_OUT, false>(ws.a8_q, ws.a8_scale, ws.a8_sum, W, z_dst, mb, stream);
        }

        if (rot_out) {
            dim3 g_out(((W.N >> 7) + 3) / 4, mb);
            if (accumulate_y) {
                fitq_rot_out_f32_kernel<true><<<g_out, 128, 0, stream>>>(
                    static_cast<const float*>(z_dst), W.fitq_sign_out, static_cast<float*>(ym), W.N);
            } else {
                fitq_rot_out_f32_kernel<false><<<g_out, 128, 0, stream>>>(
                    static_cast<const float*>(z_dst), W.fitq_sign_out, static_cast<float*>(ym), W.N);
            }
        }
    }
}

void launch_fitq_dequant_rot_rows_impl(
    const LinearWeight& W,
    int n0, int nr,
    __nv_bfloat16* dst_bf16,
    cudaStream_t stream)
{
    const int k_tiles = W.K >> 4;
    const int64_t total_tiles = static_cast<int64_t>(nr >> 4) * k_tiles;
    const int grid = static_cast<int>((total_tiles + 3) / 4);
    const int code_i = static_cast<int>(W.fitq_code);
    const int w_words = fitq_tile_words(W.fitq_code);
    const uint32_t* streams = static_cast<const uint32_t*>(W.data)
        + static_cast<int64_t>(n0 >> 4) * k_tiles * w_words;
    const float* s_row = W.fitq_s_row + n0;

    if (code_i == 1)      fitq_dequant_rows_to_bf16_kernel<1><<<grid, 128, 0, stream>>>(streams, s_row, dst_bf16, nr, W.K);
    else if (code_i == 2) fitq_dequant_rows_to_bf16_kernel<2><<<grid, 128, 0, stream>>>(streams, s_row, dst_bf16, nr, W.K);
    else                  fitq_dequant_rows_to_bf16_kernel<3><<<grid, 128, 0, stream>>>(streams, s_row, dst_bf16, nr, W.K);
}

} // namespace

void warmup_fitq_workspace() {
    std::lock_guard<std::mutex> lk(g_fitq_ws_mu);
    ensure_fitq_workspaces_locked();
    ensure_optc_k128_smem_attr();
    ensure_optc_256x128_smem_attr();
}

// [AF:AF_FITQ_WS_LAZY]
void bind_fitq_workspace(cudaStream_t stream) { (void)get_fitq_ws(stream); }
int fitq_workspace_sets() {
    std::lock_guard<std::mutex> lk(g_fitq_ws_mu);
    int n = 0;
    for (const auto& w : g_fitq_ws) n += w.d_sk_arrive != nullptr;
    return n;
}
// [/AF]

void launch_fitq_expand_optc_s8(
    const LinearWeight& W,
    uint4* dst_optc,
    cudaStream_t stream)
{
    if (W.N <= 0 || W.K <= 0 || W.data == nullptr || dst_optc == nullptr) return;
    const uint32_t* st = static_cast<const uint32_t*>(W.data);
    dim3 grid(W.K >> 6, W.N >> 7);
    const int code_i = static_cast<int>(W.fitq_code);
    if (code_i == 1)      fitq_expand_optc_s8_kernel<1><<<grid, 512, 0, stream>>>(st, dst_optc, W.N, W.K);
    else if (code_i == 2) fitq_expand_optc_s8_kernel<2><<<grid, 512, 0, stream>>>(st, dst_optc, W.N, W.K);
    else                  fitq_expand_optc_s8_kernel<3><<<grid, 512, 0, stream>>>(st, dst_optc, W.N, W.K);
}

void launch_fitq_expand_optc_s8_kslice(
    const LinearWeight& W,
    uint4* dst_optc,
    int k_off, int k_slice,
    cudaStream_t stream)
{
    if (W.N <= 0 || k_slice <= 0 || W.data == nullptr || dst_optc == nullptr) return;
    const uint32_t* st = static_cast<const uint32_t*>(W.data);
    const int k64_off = k_off >> 6;
    const int k64_cnt = k_slice >> 6;
    dim3 grid(k64_cnt, W.N >> 7);
    const int code_i = static_cast<int>(W.fitq_code);
    if (code_i == 1)      fitq_expand_optc_s8_kslice_kernel<1><<<grid, 512, 0, stream>>>(st, dst_optc, W.N, W.K, k64_off, k64_cnt);
    else if (code_i == 2) fitq_expand_optc_s8_kslice_kernel<2><<<grid, 512, 0, stream>>>(st, dst_optc, W.N, W.K, k64_off, k64_cnt);
    else                  fitq_expand_optc_s8_kslice_kernel<3><<<grid, 512, 0, stream>>>(st, dst_optc, W.N, W.K, k64_off, k64_cnt);
}

static inline int choose_fitq_prefill_m_chunk(int M, size_t cap, int align) {
    static const bool env_mchunk_fix = []() {
        const char* e = std::getenv("NC_FITQ2_MCHUNK_FIX");
        return e ? (std::atoi(e) != 0) : true;
    }();
    if (!env_mchunk_fix) {
        int mc = static_cast<int>(std::min<size_t>(
            static_cast<size_t>(M), std::max<size_t>(static_cast<size_t>(align), cap)));
        return (mc >= align) ? ((mc / align) * align) : std::max(1, mc);
    }
    const size_t cap_al = (cap >= static_cast<size_t>(align))
        ? ((cap / static_cast<size_t>(align)) * static_cast<size_t>(align))
        : std::max<size_t>(1, cap);
    if (static_cast<size_t>(M) <= cap_al) return M;
    const size_t n_pass = (static_cast<size_t>(M) + cap_al - 1) / cap_al;
    size_t bal = (static_cast<size_t>(M) + n_pass - 1) / n_pass;
    const size_t bal_align = (cap_al >= 256) ? 256 : static_cast<size_t>(align);
    bal = ((bal + bal_align - 1) / bal_align) * bal_align;
    return static_cast<int>(std::min(cap_al, bal));
}

void launch_fitq_linear_preexpanded(
    const __nv_bfloat16* X,
    const LinearWeight& W,
    const uint4* W_optc,
    __nv_bfloat16* Y,
    int M,
    bool accumulate_y,
    cudaStream_t stream)
{
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;
    if (M <= fitq_decode_max_m()) {
        launch_fitq_a8_decode_impl<false>(X, W, Y, M, accumulate_y, stream);
        return;
    }
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    const int code_i = static_cast<int>(W.fitq_code);
    const size_t aq_cap_bytes = static_cast<size_t>(FITQ_PREFILL_XROT_ELEMS) * sizeof(__nv_bfloat16);
    int m_chunk = choose_fitq_prefill_m_chunk(M, aq_cap_bytes / static_cast<size_t>(W.K), 64);

    uint32_t* pf_aq   = reinterpret_cast<uint32_t*>(ws.xrot_bf16);
    float*    pf_asc  = reinterpret_cast<float*>(ws.ztmp_bf16);
    float*    pf_asum = pf_asc + static_cast<size_t>(m_chunk) * (W.K >> 7);

    for (int m0 = 0; m0 < M; m0 += m_chunk) {
        int mb = std::min(m_chunk, M - m0);
        const __nv_bfloat16* xm = X + static_cast<int64_t>(m0) * W.K;
        __nv_bfloat16* ym = Y + static_cast<int64_t>(m0) * W.N;
        fitq_rot_quant_a8_decode_kernel<<<mb, 512, 0, stream>>>(
            xm, W.fitq_sign_in, pf_aq, pf_asc, (code_i == 2) ? pf_asum : nullptr, W.K);
        dispatch_fitq_prequant_prefill_bf16(pf_aq, pf_asc, pf_asum, W, ym, mb, accumulate_y, stream, W_optc);
    }
}

void launch_fitq_linear_prequant(
    const uint32_t* A_q,
    const float* A_scale,
    const float* A_sum,
    const LinearWeight& W,
    const uint4* W_optc,
    __nv_bfloat16* Y,
    int M,
    bool accumulate_y,
    cudaStream_t stream)
{
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;
    dispatch_fitq_prequant_prefill_bf16(A_q, A_scale, A_sum, W, Y, M, accumulate_y, stream, W_optc);
}

void launch_fitq_dequant_unrotate_rows(
    const LinearWeight& W,
    int n0, int nr,
    __nv_bfloat16* dst_bf16,
    cudaStream_t stream)
{
    if (nr <= 0 || W.K <= 0) return;
    launch_fitq_dequant_rot_rows_impl(W, n0, nr, dst_bf16, stream);
    dim3 g_col(((W.K >> 7) + 3) / 4, nr);
    fitq_unrotate_cols_inplace_bf16_kernel<<<g_col, 128, 0, stream>>>(
        dst_bf16, W.fitq_sign_in, nr, W.K);
}

void launch_fitq_build_fq6_u8_shadow(
    const LinearWeight& W,
    uint8_t* dst_u8,
    cudaStream_t stream)
{
    if (W.N <= 0 || W.K <= 0 || W.data == nullptr || dst_u8 == nullptr) return;
    const int64_t total_tiles = static_cast<int64_t>(W.N >> 4) * static_cast<int64_t>(W.K >> 4);
    const int grid = static_cast<int>((total_tiles + 3) / 4);
    fitq_build_fq6_u8_shadow_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const uint32_t*>(W.data), dst_u8, W.N, W.K);
}

void launch_fitq_pca_rerank(
    const __nv_bfloat16* h_sub,
    const LinearWeight& lm_head,
    const int32_t* short_ids,
    float* short_logits,
    int B_d, int K_short,
    cudaStream_t stream)
{
    if (B_d <= 0 || K_short <= 0) return;
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    fitq_rot_in_decode_f32_kernel<<<B_d, 256, 0, stream>>>(
        h_sub, lm_head.fitq_sign_in, ws.xrot_f32, ws.xsum_f32, lm_head.K);
    dim3 grid((K_short + 3) / 4, B_d);
    if (lm_head.fitq_u8_shadow != nullptr) {
        fitq_pca_rerank_u8_kernel<<<grid, 128, 0, stream>>>(
            ws.xrot_f32, ws.xsum_f32,
            lm_head.fitq_u8_shadow, lm_head.fitq_s_row,
            short_ids, short_logits, K_short, lm_head.K);
    } else {
        fitq_pca_rerank_fq6_kernel<<<grid, 128, 0, stream>>>(
            ws.xrot_f32, ws.xsum_f32,
            static_cast<const uint32_t*>(lm_head.data), lm_head.fitq_s_row,
            short_ids, short_logits, K_short, lm_head.K);
    }
}

void launch_fitq_linear(
    const __nv_bfloat16* X,
    const LinearWeight& W,
    __nv_bfloat16* Y,
    __nv_bfloat16* scratch_w_bf16,
    size_t scratch_bytes,
    int M,
    bool accumulate_y,
    cudaStream_t stream)
{
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;

    if (M <= fitq_decode_max_m()) {
        launch_fitq_a8_decode_impl<false>(X, W, Y, M, accumulate_y, stream);
        return;
    }

    // Direct-from-FITQ2 A8 s8x s8 IMMA Prefill GEMM (zero BF16 weight dequant, fused WHT-128!)
    // Reuses pre-allocated ws.xrot_bf16 (22 MiB) for packed INT8 A_q and ws.ztmp_bf16 for A_scale/A_sum!
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    const int code_i = static_cast<int>(W.fitq_code);
    const size_t aq_cap_bytes = static_cast<size_t>(FITQ_PREFILL_XROT_ELEMS) * sizeof(__nv_bfloat16);
    int m_chunk = choose_fitq_prefill_m_chunk(M, aq_cap_bytes / static_cast<size_t>(W.K), 64);

    uint32_t* pf_aq    = reinterpret_cast<uint32_t*>(ws.xrot_bf16);
    float*    pf_asc   = reinterpret_cast<float*>(ws.ztmp_bf16);
    float*    pf_asum  = pf_asc + static_cast<size_t>(m_chunk) * (W.K >> 7);

    // Round 11 Bet #3 Stage 3C: If no permanent optc shadow is attached, transiently expand into
    // already-allocated scratch_w_bf16 (128 MiB) when M >= 1536 and weight fits (e.g. gdp.wqkv_gate = 82.5 MiB)!
    const uint4* optc_use = W.fitq_optc_shadow;
    const size_t optc_bytes = static_cast<size_t>(W.N) * static_cast<size_t>(W.K);
    static const int env_optc_min_t = []() {
        const char* e = std::getenv("NC_FITQ2_OPTC_MIN_T");
        return e ? std::atoi(e) : 1536;
    }();
    if (optc_use == nullptr && scratch_w_bf16 != nullptr && scratch_bytes >= optc_bytes &&
        M >= env_optc_min_t && (code_i == 2 || code_i == 3) && ((W.N & 127) == 0) && ((W.K & 127) == 0)) {
        uint4* tmp_optc = reinterpret_cast<uint4*>(scratch_w_bf16);
        launch_fitq_expand_optc_s8(W, tmp_optc, stream);
        optc_use = tmp_optc;
    }

    for (int m0 = 0; m0 < M; m0 += m_chunk) {
        int mb = std::min(m_chunk, M - m0);
        const __nv_bfloat16* xm = X + static_cast<int64_t>(m0) * W.K;
        __nv_bfloat16* ym = Y + static_cast<int64_t>(m0) * W.N;
        fitq_rot_quant_a8_decode_kernel<<<mb, 512, 0, stream>>>(
            xm, W.fitq_sign_in, pf_aq, pf_asc, (code_i == 2) ? pf_asum : nullptr, W.K);
        dispatch_fitq_prequant_prefill_bf16(pf_aq, pf_asc, pf_asum, W, ym, mb, accumulate_y, stream, optc_use);
    }
}

void launch_fitq_linear_f32_out(
    const __nv_bfloat16* X,
    const LinearWeight& W,
    float* Y_f32,
    int M,
    cudaStream_t stream)
{
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;
    launch_fitq_a8_decode_impl<true>(X, W, Y_f32, M, false, stream);
}

const float* af_moe_inter_scale(cudaStream_t stream) { return get_fitq_ws(stream).d_inter_scale; } // [AF:AF_MOE_M128] tests [/AF]

void get_fitq_a8_buffers(
    cudaStream_t stream,
    uint32_t*& a8_q,
    float*& a8_scale,
    float*& a8_sum,
    float*& a8_sum2)
{
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    a8_q     = ws.a8_q;
    a8_scale = ws.a8_scale;
    a8_sum   = ws.a8_sum;
    a8_sum2  = reinterpret_cast<float*>(ws.ztmp_bf16) + 32 * 256;
}

// [AF:AF_KVS_DECODE_32H]
void launch_fitq_decode_prequant_bf16(
    const LinearWeight& W,
    __nv_bfloat16* Y,
    int M,
    bool accumulate_y,
    cudaStream_t stream)
{
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    dispatch_fitq_prequant_decode_bf16(ws.a8_q, ws.a8_scale, ws.a8_sum, W, Y, ws, M, accumulate_y, stream);
}
// [/AF]

void launch_fitq_ffn_pair_prequant(
    const LinearWeight& W1,
    const LinearWeight& W2,
    __nv_bfloat16* Y,
    int M,
    float clamp_scale,
    cudaStream_t stream)
{
    if (M <= 0 || W1.N <= 0 || W1.K <= 0 || W2.N <= 0) return;
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    const int c1 = static_cast<int>(W1.fitq_code);
    const int c2 = static_cast<int>(W2.fitq_code);
    uint32_t* a8_q2   = reinterpret_cast<uint32_t*>(ws.xrot_bf16);
    float* a8_sc2     = reinterpret_cast<float*>(ws.ztmp_bf16);
    float* a8_sum2    = a8_sc2 + 32 * 256;
    float* sk_partial = a8_sc2 + 16384;

    const int n_blk1 = W1.N >> 7;
    const int sk1    = choose_decode_n128_split_k(W1.N, W1.K, M);
    dim3 g1(n_blk1, sk1);
    const uint32_t* st1 = static_cast<const uint32_t*>(W1.data);
    #define DISPATCH_W1_RELU2_PQ(C, NM) \
        fitq_a8_imma_decode_n128_relu2_a8_kernel<C, NM><<<g1, 256, 0, stream>>>( \
            ws.a8_q, ws.a8_scale, (C == 2) ? ws.a8_sum : nullptr, st1, W1.fitq_s_row, \
            W1.fitq_sign_out, W2.fitq_sign_in, a8_q2, a8_sc2, (c2 == 2) ? a8_sum2 : nullptr, \
            sk_partial, ws.d_sk_arrive, M, W1.N, W1.K, clamp_scale)
    if (M <= 8) {
        if (c1 == 1)      DISPATCH_W1_RELU2_PQ(1, 1);
        else if (c1 == 2) DISPATCH_W1_RELU2_PQ(2, 1);
        else              DISPATCH_W1_RELU2_PQ(3, 1);
    } else if (M <= 16) {
        if (c1 == 1)      DISPATCH_W1_RELU2_PQ(1, 2);
        else if (c1 == 2) DISPATCH_W1_RELU2_PQ(2, 2);
        else              DISPATCH_W1_RELU2_PQ(3, 2);
    } else if (M <= 24) {
        if (c1 == 1)      DISPATCH_W1_RELU2_PQ(1, 3);
        else if (c1 == 2) DISPATCH_W1_RELU2_PQ(2, 3);
        else              DISPATCH_W1_RELU2_PQ(3, 3);
    } else {
        if (c1 == 1)      DISPATCH_W1_RELU2_PQ(1, 4);
        else if (c1 == 2) DISPATCH_W1_RELU2_PQ(2, 4);
        else              DISPATCH_W1_RELU2_PQ(3, 4);
    }
    #undef DISPATCH_W1_RELU2_PQ
    if (c2 == 2 && af_strict()) af_strict_row_sums(a8_q2, a8_sc2, a8_sum2, M, W1.N, stream); // [AF:AF_STRICT_SUMS] [/AF]

    if (c2 == 1)      dispatch_a8_imma_decode_n128<1, false>(a8_q2, a8_sc2, a8_sum2, W2, Y, sk_partial, ws.d_sk_arrive, M, stream);
    else if (c2 == 2) dispatch_a8_imma_decode_n128<2, false>(a8_q2, a8_sc2, a8_sum2, W2, Y, sk_partial, ws.d_sk_arrive, M, stream);
    else              dispatch_a8_imma_decode_n128<3, false>(a8_q2, a8_sc2, a8_sum2, W2, Y, sk_partial, ws.d_sk_arrive, M, stream);
}

// [AF:SEQ_TRUNK] Body of launch_fitq_ffn_pair. When a8 is given, its W1 input set replaces X and the first quantiser pass.
struct FitqA8In { const uint32_t* aq; const float* asc; const float* asum; };
static void fitq_ffn_pair_impl(
    const __nv_bfloat16* X,
    const FitqA8In* a8,
    const LinearWeight& W1,
    const LinearWeight& W2,
    __nv_bfloat16* Y,
    int M,
    float clamp_scale,
    cudaStream_t stream,
    void* optc_scratch,
    size_t optc_scratch_bytes,
    const AfShared16* joined = nullptr) // [AF:AF_SHARED16_COMBINE] [/AF]
{   // [/AF]
    if (M <= 0 || W1.N <= 0 || W1.K <= 0 || W2.N <= 0) return;
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    const int c1 = static_cast<int>(W1.fitq_code);
    const int c2 = static_cast<int>(W2.fitq_code);
    uint32_t* a8_q2 = reinterpret_cast<uint32_t*>(ws.xrot_bf16);

    const int dec_max_m = fitq_decode_max_m();
    if (a8 == nullptr && M <= dec_max_m) {   // [AF:SEQ_TRUNK]
        float* a8_sc2     = reinterpret_cast<float*>(ws.ztmp_bf16);
        float* a8_sum2    = a8_sc2 + 32 * 256; // 32 rows x up to 32768 hidden / 128 (= 8192 floats)
        float* sk_partial = a8_sc2 + 16384;    // Disjoint from a8_sc2/a8_sum2!

        for (int m0 = 0; m0 < M; m0 += dec_max_m) {
            int mb = std::min(dec_max_m, M - m0);
            const __nv_bfloat16* xm = X + static_cast<int64_t>(m0) * W1.K;
            __nv_bfloat16* ym = Y + static_cast<int64_t>(m0) * W2.N;

            // 1. Rotate + quantize X -> ws.a8_* (and zero a8_sum2[0..mb) with zero extra memset!)
            fitq_rot_quant_a8_decode_kernel<<<mb, 512, 0, stream>>>(
                xm, W1.fitq_sign_in, ws.a8_q, ws.a8_scale, (c1 == 2) ? ws.a8_sum : nullptr, W1.K,
                (c2 == 2) ? a8_sum2 : nullptr);

            // 2. Fused W1 -> WHT-128 -> clamped_relu2 -> W2.sign_in -> WHT-128 -> INT8 A8 (CTA-level SPLIT_K!)
            const int n_blk1 = W1.N >> 7;
            const int sk1    = choose_decode_n128_split_k(W1.N, W1.K, mb);
            dim3 g1(n_blk1, sk1);
            const uint32_t* st1 = static_cast<const uint32_t*>(W1.data);
            #define DISPATCH_W1_RELU2(C, NM) \
                fitq_a8_imma_decode_n128_relu2_a8_kernel<C, NM><<<g1, 256, 0, stream>>>( \
                    ws.a8_q, ws.a8_scale, (C == 2) ? ws.a8_sum : nullptr, st1, W1.fitq_s_row, \
                    W1.fitq_sign_out, W2.fitq_sign_in, a8_q2, a8_sc2, (c2 == 2) ? a8_sum2 : nullptr, \
                    sk_partial, ws.d_sk_arrive, mb, W1.N, W1.K, clamp_scale)
            if (mb <= 8) {
                if (c1 == 1)      DISPATCH_W1_RELU2(1, 1);
                else if (c1 == 2) DISPATCH_W1_RELU2(2, 1);
                else              DISPATCH_W1_RELU2(3, 1);
            } else if (mb <= 16) {
                if (c1 == 1)      DISPATCH_W1_RELU2(1, 2);
                else if (c1 == 2) DISPATCH_W1_RELU2(2, 2);
                else              DISPATCH_W1_RELU2(3, 2);
            } else if (mb <= 24) {
                if (c1 == 1)      DISPATCH_W1_RELU2(1, 3);
                else if (c1 == 2) DISPATCH_W1_RELU2(2, 3);
                else              DISPATCH_W1_RELU2(3, 3);
            } else {
                if (c1 == 1)      DISPATCH_W1_RELU2(1, 4);
                else if (c1 == 2) DISPATCH_W1_RELU2(2, 4);
                else              DISPATCH_W1_RELU2(3, 4);
            }
            #undef DISPATCH_W1_RELU2
            if (c2 == 2 && af_strict()) af_strict_row_sums(a8_q2, a8_sc2, a8_sum2, mb, W1.N, stream); // [AF:AF_STRICT_SUMS] [/AF]

            // 3. W2 directly on pre-quantized (a8_q2, a8_sc2, a8_sum2) -> fused WHT-128 -> BF16 Y!
            if (c2 == 1)      dispatch_a8_imma_decode_n128<1, false>(a8_q2, a8_sc2, a8_sum2, W2, ym, sk_partial, ws.d_sk_arrive, mb, stream);
            else if (c2 == 2) dispatch_a8_imma_decode_n128<2, false>(a8_q2, a8_sc2, a8_sum2, W2, ym, sk_partial, ws.d_sk_arrive, mb, stream);
            else              dispatch_a8_imma_decode_n128<3, false>(a8_q2, a8_sc2, a8_sum2, W2, ym, sk_partial, ws.d_sk_arrive, mb, stream);
        }
        return;
    }

    // Prefill Fused FFN Pair (M > 16): eliminates clamped_relu2 + intermediate rot_quant_a8 + BF16 ffn_inter!
    // Round 11: Use 22 MiB ws.xrot_bf16 for a8_q1, 22 MiB ws.ztmp_bf16 for a8_q2, and 8 MiB ws.a8_q for scales/sums!
    // Lifts shared_expert (K=5632, N=3584) from m_chunk=1408 (3 weight passes!) to m_chunk=4096 (1 SINGLE PASS, 0 new RAM!)
    const size_t buf22_bytes = static_cast<size_t>(FITQ_PREFILL_XROT_ELEMS) * sizeof(__nv_bfloat16);
    const size_t cap1 = buf22_bytes / static_cast<size_t>(W1.K);
    const size_t cap2 = buf22_bytes / static_cast<size_t>(W1.N);
    const size_t sc_per_row = static_cast<size_t>((W1.K >> 7) + (W1.N >> 7) + 2);
    const size_t cap_sc = (static_cast<size_t>(FITQ_A8_MAX_ELEMS) / sizeof(float)) / std::max<size_t>(1, sc_per_row);
    int m_chunk = choose_fitq_prefill_m_chunk(M, std::min<size_t>({cap1, cap2, cap_sc, 4096ULL}), 128);

    uint32_t* pf_aq1   = reinterpret_cast<uint32_t*>(ws.xrot_bf16);
    uint32_t* pf_aq2   = reinterpret_cast<uint32_t*>(ws.ztmp_bf16);
    float*    pf_asc1  = reinterpret_cast<float*>(ws.a8_q);
    float*    pf_asc2  = pf_asc1  + static_cast<size_t>(m_chunk) * (W1.K >> 7);
    float*    pf_asum1 = pf_asc2  + static_cast<size_t>(m_chunk) * (W1.N >> 7);
    float*    pf_asum2 = pf_asum1 + static_cast<size_t>(m_chunk);
    const uint32_t* st1 = static_cast<const uint32_t*>(W1.data);

    // Round 11 Bet #3: Use resident optc shadows or expand ONCE into optc_scratch for M >= 1536!
    const uint4* w1_optc = W1.fitq_optc_shadow;
    const uint4* w2_optc = W2.fitq_optc_shadow;
    uint8_t* scr_cur = static_cast<uint8_t*>(optc_scratch);
    size_t   scr_rem = optc_scratch_bytes;
    if (M >= 1536 && scr_cur != nullptr) {
        if (w1_optc == nullptr && (c1 == 2 || c1 == 3) && ((W1.N & 127) == 0) && ((W1.K & 127) == 0)) {
            size_t b1 = (static_cast<size_t>(W1.N) * static_cast<size_t>(W1.K) + 255ULL) & ~255ULL;
            if (b1 <= scr_rem) {
                uint4* dst1 = reinterpret_cast<uint4*>(scr_cur);
                launch_fitq_expand_optc_s8(W1, dst1, stream);
                w1_optc = dst1;
                scr_cur += b1;
                scr_rem -= b1;
            }
        }
        if (w2_optc == nullptr && (c2 == 2 || c2 == 3) && ((W2.N & 127) == 0) && ((W2.K & 127) == 0)) {
            size_t b2 = (static_cast<size_t>(W2.N) * static_cast<size_t>(W2.K) + 255ULL) & ~255ULL;
            if (b2 <= scr_rem) {
                uint4* dst2 = reinterpret_cast<uint4*>(scr_cur);
                launch_fitq_expand_optc_s8(W2, dst2, stream);
                w2_optc = dst2;
            }
        }
    }

    for (int m0 = 0; m0 < M; m0 += m_chunk) {
        int mb = std::min(m_chunk, M - m0);
        const __nv_bfloat16* xm = X + static_cast<int64_t>(m0) * W1.K;
        __nv_bfloat16* ym = Y + static_cast<int64_t>(m0) * W2.N;

        if (a8 != nullptr) {   // [AF:SEQ_TRUNK] rows are already rotated and quantised for W1; clear what the quantiser would clear
            pf_aq1   = const_cast<uint32_t*>(a8->aq) + static_cast<size_t>(m0) * (W1.K >> 2);
            pf_asc1  = const_cast<float*>(a8->asc)   + static_cast<size_t>(m0) * (W1.K >> 7);
            pf_asum1 = const_cast<float*>(a8->asum)  + static_cast<size_t>(m0);
            if (c2 == 2) NC_CUDA_CHECK(cudaMemsetAsync(pf_asum2, 0, static_cast<size_t>(mb) * sizeof(float), stream));
        } else   // [/AF]
        fitq_rot_quant_a8_decode_kernel<<<mb, 512, 0, stream>>>(
            xm, W1.fitq_sign_in, pf_aq1, pf_asc1, (c1 == 2) ? pf_asum1 : nullptr, W1.K,
            (c2 == 2) ? pf_asum2 : nullptr);

        const int g1 = ((mb + 127) >> 7) * (W1.N >> 7);
        if (w1_optc != nullptr && (c1 == 2 || c1 == 3) && ((W1.N & 127) == 0) && ((W1.K & 127) == 0)) {
            if (should_use_optc_256x128(mb, W1.N) && af_optc_relu2(pf_aq1, pf_asc1, pf_asum1, W1, w1_optc, W2.fitq_sign_in, pf_aq2, pf_asc2, // [AF:AF_OPTC_TILE]
                                                                  (c2 == 2) ? pf_asum2 : nullptr, mb, clamp_scale, stream)) {
            } else // [/AF]
            if (should_use_optc_256x128(mb, W1.N)) {
                const int g256 = ((mb + 255) >> 8) * (W1.N >> 7);
                constexpr size_t smem_256 = sizeof(Optc256x128K128Smem);
                const bool t_opt = use_optc_256x128_tail();
                if (c1 == 2) {
                    if (t_opt) {
                        fitq_a8_imma_prefill_optc_k128_256x128_relu2_a8_kernel<2, true><<<g256, 256, smem_256, stream>>>(
                            pf_aq1, pf_asc1, pf_asum1, w1_optc, W1.fitq_s_row,
                            W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                            mb, W1.N, W1.K, clamp_scale);
                    } else {
                        fitq_a8_imma_prefill_optc_k128_256x128_relu2_a8_kernel<2, false><<<g256, 256, smem_256, stream>>>(
                            pf_aq1, pf_asc1, pf_asum1, w1_optc, W1.fitq_s_row,
                            W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                            mb, W1.N, W1.K, clamp_scale);
                    }
                } else {
                    if (t_opt) {
                        fitq_a8_imma_prefill_optc_k128_256x128_relu2_a8_kernel<3, true><<<g256, 256, smem_256, stream>>>(
                            pf_aq1, pf_asc1, nullptr, w1_optc, W1.fitq_s_row,
                            W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                            mb, W1.N, W1.K, clamp_scale);
                    } else {
                        fitq_a8_imma_prefill_optc_k128_256x128_relu2_a8_kernel<3, false><<<g256, 256, smem_256, stream>>>(
                            pf_aq1, pf_asc1, nullptr, w1_optc, W1.fitq_s_row,
                            W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                            mb, W1.N, W1.K, clamp_scale);
                    }
                }
            } else {
            ensure_optc_k128_smem_attr();
            constexpr size_t smem_b = sizeof(OptcK128Smem);
            if (c1 == 2) {
                fitq_a8_imma_prefill_optc_k128_relu2_a8_kernel<2><<<g1, 512, smem_b, stream>>>(
                    pf_aq1, pf_asc1, pf_asum1, w1_optc, W1.fitq_s_row,
                    W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                    mb, W1.N, W1.K, clamp_scale);
            } else {
                fitq_a8_imma_prefill_optc_k128_relu2_a8_kernel<3><<<g1, 512, smem_b, stream>>>(
                    pf_aq1, pf_asc1, nullptr, w1_optc, W1.fitq_s_row,
                    W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                    mb, W1.N, W1.K, clamp_scale);
            }
            }
        } else if (c1 == 1) {
            fitq_a8_imma_prefill_relu2_a8_kernel<1><<<g1, 512, 0, stream>>>(
                pf_aq1, pf_asc1, nullptr, st1, W1.fitq_s_row,
                W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                mb, W1.N, W1.K, clamp_scale);
        } else if (c1 == 2) {
            fitq_a8_imma_prefill_relu2_a8_kernel<2><<<g1, 512, 0, stream>>>(
                pf_aq1, pf_asc1, pf_asum1, st1, W1.fitq_s_row,
                W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                mb, W1.N, W1.K, clamp_scale);
        } else {
            fitq_a8_imma_prefill_relu2_a8_kernel<3><<<g1, 512, 0, stream>>>(
                pf_aq1, pf_asc1, nullptr, st1, W1.fitq_s_row,
                W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                mb, W1.N, W1.K, clamp_scale);
        }

        if (c2 == 2 && af_strict()) af_strict_row_sums(pf_aq2, pf_asc2, pf_asum2, mb, W1.N, stream); // [AF:AF_STRICT_SUMS] [/AF]
        // [AF:AF_SHARED16_COMBINE] The FFN used the caller's A8 inputs.
        // Its own first-operand scratch is free and fits the K slice.
        if (joined) {
            const auto& j = *joined;
            if (m0 == 0 && j.ready) NC_CUDA_CHECK(cudaStreamWaitEvent(stream, j.ready, 0));
            uint32_t* q = reinterpret_cast<uint32_t*>(ws.xrot_bf16);
            float* sc = reinterpret_cast<float*>(ws.a8_q);
            float* sum = j.up.fitq_code == FitqCode::FQ5 ? pf_asum2 - m_chunk : nullptr;
            fitq_rmsnorm_a8_kslice_kernel<<<mb, 512, 0, stream>>>(
                j.latent + size_t(m0) * j.up.K, j.norm, j.up.fitq_sign_in, q, sc, sum,
                j.up.K, j.offset >> 7, (j.offset + j.slice) >> 7, j.eps);
            af_shared16_launch({pf_aq2, pf_asc2, c2 == 2 ? pf_asum2 : nullptr, w2_optc,
                                W2.fitq_s_row, W2.fitq_sign_out, W2.K},
                               {q, sc, sum, j.expanded, j.up.fitq_s_row, j.up.fitq_sign_out, j.slice},
                               ym, mb, W2.N, stream);
            continue;
        }
        // [/AF]
        dispatch_fitq_prequant_prefill_bf16(pf_aq2, pf_asc2, pf_asum2, W2, ym, mb, false, stream, w2_optc);
    }
}

void launch_fitq_ffn_pair(
    const __nv_bfloat16* X,
    const LinearWeight& W1,
    const LinearWeight& W2,
    __nv_bfloat16* Y,
    int M,
    float clamp_scale,
    cudaStream_t stream,
    void* optc_scratch,
    size_t optc_scratch_bytes)
{
    fitq_ffn_pair_impl(X, nullptr, W1, W2, Y, M, clamp_scale, stream, optc_scratch, optc_scratch_bytes);
}

// [AF:SEQ_TRUNK] FFN pair on rows that already hold the A8 set of W1 (sign flips, WHT and INT8 quantiser of W1.fitq_sign_in).
void launch_fitq_ffn_pair_a8_prefill(
    const uint32_t* aq,
    const float* asc,
    const float* asum,
    const LinearWeight& W1,
    const LinearWeight& W2,
    __nv_bfloat16* Y,
    int M,
    float clamp_scale,
    cudaStream_t stream,
    void* optc_scratch,
    size_t optc_scratch_bytes)
{
    const FitqA8In a8{aq, asc, asum};
    fitq_ffn_pair_impl(nullptr, &a8, W1, W2, Y, M, clamp_scale, stream, optc_scratch, optc_scratch_bytes);
}

// [AF:AF_OWNER_FFN]
void launch_fitq_a8_rows(const __nv_bfloat16* X, const LinearWeight& W, uint32_t* aq, float* asc, float* asum, int M, cudaStream_t stream) {
    if (M > 0) fitq_rot_quant_a8_decode_kernel<<<M, 512, 0, stream>>>(X, W.fitq_sign_in, aq, asc, asum, W.K, nullptr);
}   // [/AF]

// [AF:AF_SHARED16_COMBINE]
bool af_shared16_prefill(const uint32_t* aq, const float* asc, const float* asum,
                         const LinearWeight& w1, const LinearWeight& w2, __nv_bfloat16* out,
                         int rows, float clamp, cudaStream_t stream, const AfShared16& j) {
    const auto supported = [](const LinearWeight& w) {
        return w.mode == WeightQuantMode::FITQ2 && w.fitq_rot_out > 1 && w.fitq_s_row &&
            (w.fitq_code == FitqCode::FQ5 || w.fitq_code == FitqCode::FQ6) &&
            w.K > 0 && w.K <= FITQ_MAX_DIM && w.N > 0 && w.N <= FITQ_MAX_DIM && ((w.K | w.N) & 127) == 0;
    };
    if (!af(AF_SHARED16_COMBINE) || rows < 128 || !aq || !asc || !asum || !out ||
        !supported(w1) || !supported(w2) || !supported(j.up) || !w2.fitq_optc_shadow ||
        w1.K != w2.N || w1.N != w2.K || w2.N != j.up.N || !j.expanded || !j.latent || !j.norm ||
        j.slice != j.up.K / 2 || (j.slice & 127) || j.slice > w1.K ||
        (j.offset != 0 && j.offset != j.slice)) return false;
    const FitqA8In a8{aq, asc, asum};
    fitq_ffn_pair_impl(nullptr, &a8, w1, w2, out, rows, clamp, stream, nullptr, 0, &j);
    return true;
}
// [/AF]

void launch_fitq_wide_write_read_rmsnorm_ffn_pair(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    int num_streams,
    float eps,
    const LinearWeight& W1,
    const LinearWeight& W2,
    __nv_bfloat16* Y,
    int M,
    float clamp_scale,
    cudaStream_t stream,
    void* optc_scratch,
    size_t optc_scratch_bytes,
    bool write_streams)
{
    if (M <= 0 || W1.N <= 0 || W1.K <= 0 || W2.N <= 0) return;
    if (af(AF_FFN_PIPE) != 0 && // [AF:AF_FFN_PIPE]
        af_ffn_pipe(AfFfn{wide_streams, update, write_logit, retention_logit, max_forget, read1_logit, norm1_weight, num_streams, eps, &W1, &W2, Y, clamp_scale, write_streams},
                    M, stream, optc_scratch, optc_scratch_bytes)) return; // [/AF]
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    const int c1 = static_cast<int>(W1.fitq_code);
    const int c2 = static_cast<int>(W2.fitq_code);
    const int D  = W1.K;

    const size_t buf22_bytes = static_cast<size_t>(FITQ_PREFILL_XROT_ELEMS) * sizeof(__nv_bfloat16);
    const size_t cap1 = buf22_bytes / static_cast<size_t>(W1.K);
    const size_t cap2 = buf22_bytes / static_cast<size_t>(W1.N);
    const size_t sc_per_row = static_cast<size_t>((W1.K >> 7) + (W1.N >> 7) + 2);
    const size_t cap_sc = (static_cast<size_t>(FITQ_A8_MAX_ELEMS) / sizeof(float)) / std::max<size_t>(1, sc_per_row);
    int m_chunk = choose_fitq_prefill_m_chunk(M, std::min<size_t>({cap1, cap2, cap_sc, 4096ULL}), 128);

    uint32_t* pf_aq1   = reinterpret_cast<uint32_t*>(ws.xrot_bf16);
    uint32_t* pf_aq2   = reinterpret_cast<uint32_t*>(ws.ztmp_bf16);
    float*    pf_asc1  = reinterpret_cast<float*>(ws.a8_q);
    float*    pf_asc2  = pf_asc1  + static_cast<size_t>(m_chunk) * (W1.K >> 7);
    float*    pf_asum1 = pf_asc2  + static_cast<size_t>(m_chunk) * (W1.N >> 7);
    float*    pf_asum2 = pf_asum1 + static_cast<size_t>(m_chunk);
    const uint32_t* st1 = static_cast<const uint32_t*>(W1.data);

    const uint4* w1_optc = W1.fitq_optc_shadow;
    const uint4* w2_optc = W2.fitq_optc_shadow;
    uint8_t* scr_cur = static_cast<uint8_t*>(optc_scratch);
    size_t   scr_rem = optc_scratch_bytes;
    if (M >= 1536 && scr_cur != nullptr) {
        if (w1_optc == nullptr && (c1 == 2 || c1 == 3) && ((W1.N & 127) == 0) && ((W1.K & 127) == 0)) {
            size_t b1 = (static_cast<size_t>(W1.N) * static_cast<size_t>(W1.K) + 255ULL) & ~255ULL;
            if (b1 <= scr_rem) {
                uint4* dst1 = reinterpret_cast<uint4*>(scr_cur);
                launch_fitq_expand_optc_s8(W1, dst1, stream);
                w1_optc = dst1;
                scr_cur += b1;
                scr_rem -= b1;
            }
        }
        if (w2_optc == nullptr && (c2 == 2 || c2 == 3) && ((W2.N & 127) == 0) && ((W2.K & 127) == 0)) {
            size_t b2 = (static_cast<size_t>(W2.N) * static_cast<size_t>(W2.K) + 255ULL) & ~255ULL;
            if (b2 <= scr_rem) {
                uint4* dst2 = reinterpret_cast<uint4*>(scr_cur);
                launch_fitq_expand_optc_s8(W2, dst2, stream);
                w2_optc = dst2;
            }
        }
    }

    for (int m0 = 0; m0 < M; m0 += m_chunk) {
        int mb = std::min(m_chunk, M - m0);
        __nv_bfloat16* wm       = wide_streams + static_cast<int64_t>(m0) * num_streams * D;
        const __nv_bfloat16* um = update + static_cast<int64_t>(m0) * D;
        __nv_bfloat16* ym       = Y + static_cast<int64_t>(m0) * W2.N;

        if (write_streams) {
            fitq_wide_write_read_rmsnorm_a8_kernel<true><<<mb, 512, 0, stream>>>(
                wm, um, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, W1.fitq_sign_in,
                pf_aq1, pf_asc1, (c1 == 2) ? pf_asum1 : nullptr, (c2 == 2) ? pf_asum2 : nullptr,
                D, num_streams, eps);
        } else {
            fitq_wide_write_read_rmsnorm_a8_kernel<false><<<mb, 512, 0, stream>>>(
                wm, um, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, W1.fitq_sign_in,
                pf_aq1, pf_asc1, (c1 == 2) ? pf_asum1 : nullptr, (c2 == 2) ? pf_asum2 : nullptr,
                D, num_streams, eps);
        }

        const int g1 = ((mb + 127) >> 7) * (W1.N >> 7);
        if (w1_optc != nullptr && (c1 == 2 || c1 == 3) && ((W1.N & 127) == 0) && ((W1.K & 127) == 0)) {
            if (should_use_optc_256x128(mb, W1.N) && af_optc_relu2(pf_aq1, pf_asc1, pf_asum1, W1, w1_optc, W2.fitq_sign_in, pf_aq2, pf_asc2, // [AF:AF_OPTC_TILE]
                                                                  (c2 == 2) ? pf_asum2 : nullptr, mb, clamp_scale, stream)) {
            } else // [/AF]
            if (should_use_optc_256x128(mb, W1.N)) {
                const int g256 = ((mb + 255) >> 8) * (W1.N >> 7);
                constexpr size_t smem_256 = sizeof(Optc256x128K128Smem);
                const bool t_opt = use_optc_256x128_tail();
                if (c1 == 2) {
                    if (t_opt) {
                        fitq_a8_imma_prefill_optc_k128_256x128_relu2_a8_kernel<2, true><<<g256, 256, smem_256, stream>>>(
                            pf_aq1, pf_asc1, pf_asum1, w1_optc, W1.fitq_s_row,
                            W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                            mb, W1.N, W1.K, clamp_scale);
                    } else {
                        fitq_a8_imma_prefill_optc_k128_256x128_relu2_a8_kernel<2, false><<<g256, 256, smem_256, stream>>>(
                            pf_aq1, pf_asc1, pf_asum1, w1_optc, W1.fitq_s_row,
                            W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                            mb, W1.N, W1.K, clamp_scale);
                    }
                } else {
                    if (t_opt) {
                        fitq_a8_imma_prefill_optc_k128_256x128_relu2_a8_kernel<3, true><<<g256, 256, smem_256, stream>>>(
                            pf_aq1, pf_asc1, nullptr, w1_optc, W1.fitq_s_row,
                            W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                            mb, W1.N, W1.K, clamp_scale);
                    } else {
                        fitq_a8_imma_prefill_optc_k128_256x128_relu2_a8_kernel<3, false><<<g256, 256, smem_256, stream>>>(
                            pf_aq1, pf_asc1, nullptr, w1_optc, W1.fitq_s_row,
                            W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                            mb, W1.N, W1.K, clamp_scale);
                    }
                }
            } else {
            ensure_optc_k128_smem_attr();
            constexpr size_t smem_b = sizeof(OptcK128Smem);
            if (c1 == 2) {
                fitq_a8_imma_prefill_optc_k128_relu2_a8_kernel<2><<<g1, 512, smem_b, stream>>>(
                    pf_aq1, pf_asc1, pf_asum1, w1_optc, W1.fitq_s_row,
                    W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                    mb, W1.N, W1.K, clamp_scale);
            } else {
                fitq_a8_imma_prefill_optc_k128_relu2_a8_kernel<3><<<g1, 512, smem_b, stream>>>(
                    pf_aq1, pf_asc1, nullptr, w1_optc, W1.fitq_s_row,
                    W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                    mb, W1.N, W1.K, clamp_scale);
            }
            }
        } else if (c1 == 1) {
            fitq_a8_imma_prefill_relu2_a8_kernel<1><<<g1, 512, 0, stream>>>(
                pf_aq1, pf_asc1, nullptr, st1, W1.fitq_s_row,
                W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                mb, W1.N, W1.K, clamp_scale);
        } else if (c1 == 2) {
            fitq_a8_imma_prefill_relu2_a8_kernel<2><<<g1, 512, 0, stream>>>(
                pf_aq1, pf_asc1, pf_asum1, st1, W1.fitq_s_row,
                W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                mb, W1.N, W1.K, clamp_scale);
        } else {
            fitq_a8_imma_prefill_relu2_a8_kernel<3><<<g1, 512, 0, stream>>>(
                pf_aq1, pf_asc1, nullptr, st1, W1.fitq_s_row,
                W1.fitq_sign_out, W2.fitq_sign_in, pf_aq2, pf_asc2, (c2 == 2) ? pf_asum2 : nullptr,
                mb, W1.N, W1.K, clamp_scale);
        }

        if (c2 == 2 && af_strict()) af_strict_row_sums(pf_aq2, pf_asc2, pf_asum2, mb, W1.N, stream); // [AF:AF_STRICT_SUMS] [/AF]
        dispatch_fitq_prequant_prefill_bf16(pf_aq2, pf_asc2, pf_asum2, W2, ym, mb, false, stream, w2_optc);
    }
}

void launch_fitq_get_pf_a8_ptrs(
    cudaStream_t stream,
    int K, int max_m,
    uint32_t*& out_aq,
    float*& out_asc,
    float*& out_asum,
    int& out_max_chunk)
{
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    const size_t aq_cap_bytes = static_cast<size_t>(FITQ_PREFILL_XROT_ELEMS) * sizeof(__nv_bfloat16);
    out_max_chunk = choose_fitq_prefill_m_chunk(max_m, aq_cap_bytes / static_cast<size_t>(K), 64);
    out_aq   = reinterpret_cast<uint32_t*>(ws.xrot_bf16);
    out_asc  = reinterpret_cast<float*>(ws.ztmp_bf16);
    out_asum = out_asc + static_cast<size_t>(out_max_chunk) * (K >> 7);
}

void launch_fitq_wide_write_dual_read_rmsnorm_a8(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* u1,
    const __nv_bfloat16* w1_logit,
    const __nv_bfloat16* ret1_logit,
    const __nv_bfloat16* u2,
    const __nv_bfloat16* extra_u2,
    const __nv_bfloat16* w2_logit,
    const __nv_bfloat16* ret2_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    const uint32_t* sign_in_a8,
    uint32_t* A_q,
    float* A_scale,
    float* A_sum,
    __nv_bfloat16* out1_bf16,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_normed,
    int M, int D, int num_streams, float eps,
    cudaStream_t stream)
{
    if (M <= 0 || D <= 0 || (D & 127) != 0 || D > 6144) return;
    const bool hu1 = (u1 != nullptr);
    const bool hex = (extra_u2 != nullptr);
    const bool dr1 = (read1_logit != nullptr && norm1_weight != nullptr && A_q != nullptr && A_scale != nullptr);
    const bool dr2 = (read2_logit != nullptr && norm2_weight != nullptr && out2_normed != nullptr);

    #define LAUNCH_FWDRA8(HU1, HEX, DR1, DR2) \
        fitq_wide_write_dual_read_rmsnorm_a8_kernel<HU1, HEX, DR1, DR2><<<M, 512, 0, stream>>>( \
            wide_streams, u1, w1_logit, ret1_logit, u2, extra_u2, w2_logit, ret2_logit, \
            max_forget, read1_logit, norm1_weight, sign_in_a8, A_q, A_scale, A_sum, out1_bf16, \
            read2_logit, norm2_weight, out2_normed, D, num_streams, eps)

    if (!hu1 && !hex) {
        if (dr1 && dr2)       LAUNCH_FWDRA8(false, false, true, true);
        else if (dr1)         LAUNCH_FWDRA8(false, false, true, false);
        else if (dr2)         LAUNCH_FWDRA8(false, false, false, true);
        else                  LAUNCH_FWDRA8(false, false, false, false);
    } else if (hu1 && !hex) {
        if (dr1 && dr2)       LAUNCH_FWDRA8(true, false, true, true);
        else if (dr1)         LAUNCH_FWDRA8(true, false, true, false);
        else if (dr2)         LAUNCH_FWDRA8(true, false, false, true);
        else                  LAUNCH_FWDRA8(true, false, false, false);
    } else if (!hu1 && hex) {
        if (dr1 && dr2)       LAUNCH_FWDRA8(false, true, true, true);
        else if (dr1)         LAUNCH_FWDRA8(false, true, true, false);
        else if (dr2)         LAUNCH_FWDRA8(false, true, false, true);
        else                  LAUNCH_FWDRA8(false, true, false, false);
    } else {
        if (dr1 && dr2)       LAUNCH_FWDRA8(true, true, true, true);
        else if (dr1)         LAUNCH_FWDRA8(true, true, true, false);
        else if (dr2)         LAUNCH_FWDRA8(true, true, false, true);
        else                  LAUNCH_FWDRA8(true, true, false, false);
    }
    #undef LAUNCH_FWDRA8
}

void launch_fitq_gdp_gated_rmsnorm_linear(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    int gate_stride,
    const __nv_bfloat16* norm_weight,
    int n_heads, int head_dim, float eps,
    const LinearWeight& W,
    __nv_bfloat16* Y,
    int M,
    cudaStream_t stream,
    void* optc_scratch,
    size_t optc_scratch_bytes)
{
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;
    if (head_dim != 64 || (n_heads * head_dim) != W.K) {
        // Safety fallback for unexpected geometry
        launch_gdp_gated_rmsnorm(x, gate, gate_stride, norm_weight, Y, M, n_heads, head_dim, eps, stream);
        return;
    }
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    const int code_i = static_cast<int>(W.fitq_code);

    const int dec_max_m = fitq_decode_max_m();
    if (M <= dec_max_m) {
        for (int m0 = 0; m0 < M; m0 += dec_max_m) {
            int mb = std::min(dec_max_m, M - m0);
            const __nv_bfloat16* xm = x + static_cast<int64_t>(m0) * W.K;
            const __nv_bfloat16* gm = gate + static_cast<int64_t>(m0) * gate_stride;
            __nv_bfloat16* ym = Y + static_cast<int64_t>(m0) * W.N;
            fitq_gdp_gated_rmsnorm_a8_kernel<<<mb, 512, 0, stream>>>(
                xm, gm, gate_stride, norm_weight, W.fitq_sign_in,
                ws.a8_q, ws.a8_scale, (code_i == 2) ? ws.a8_sum : nullptr, W.K, eps);
            dispatch_fitq_prequant_decode_bf16(
                ws.a8_q, ws.a8_scale, ws.a8_sum, W, ym, ws, mb, false, stream);
        }
        return;
    }

    const size_t aq_cap_bytes = static_cast<size_t>(FITQ_PREFILL_XROT_ELEMS) * sizeof(__nv_bfloat16);
    int m_chunk = choose_fitq_prefill_m_chunk(M, aq_cap_bytes / static_cast<size_t>(W.K), 64);
    uint32_t* pf_aq   = reinterpret_cast<uint32_t*>(ws.xrot_bf16);
    float*    pf_asc  = reinterpret_cast<float*>(ws.ztmp_bf16);
    float*    pf_asum = pf_asc + static_cast<size_t>(m_chunk) * (W.K >> 7);

    const uint4* optc_use = W.fitq_optc_shadow;
    const size_t optc_bytes = static_cast<size_t>(W.N) * static_cast<size_t>(W.K);
    if (optc_use == nullptr && optc_scratch != nullptr && optc_scratch_bytes >= optc_bytes &&
        M >= 1536 && (code_i == 2 || code_i == 3) && ((W.N & 127) == 0) && ((W.K & 127) == 0)) {
        uint4* tmp_optc = reinterpret_cast<uint4*>(optc_scratch);
        launch_fitq_expand_optc_s8(W, tmp_optc, stream);
        optc_use = tmp_optc;
    }

    for (int m0 = 0; m0 < M; m0 += m_chunk) {
        int mb = std::min(m_chunk, M - m0);
        const __nv_bfloat16* xm = x + static_cast<int64_t>(m0) * W.K;
        const __nv_bfloat16* gm = gate + static_cast<int64_t>(m0) * gate_stride;
        __nv_bfloat16* ym = Y + static_cast<int64_t>(m0) * W.N;
        fitq_gdp_gated_rmsnorm_a8_kernel<<<mb, 512, 0, stream>>>(
            xm, gm, gate_stride, norm_weight, W.fitq_sign_in,
            pf_aq, pf_asc, (code_i == 2) ? pf_asum : nullptr, W.K, eps);
        dispatch_fitq_prequant_prefill_bf16(pf_aq, pf_asc, pf_asum, W, ym, mb, false, stream, optc_use);
    }
}

// [AF:AF_GDP_DECODE_FUSE] The rows go to the same int8 buffers as in launch_fitq_gdp_gated_rmsnorm_linear, and the output projection stays
// arithmetically unchanged. Both grids reuse the same split scratch, so early WO must wait before using that storage.
bool launch_fitq_gdp_decode_fused(
    const __nv_bfloat16* qkvg, int stride, const __nv_bfloat16* conv_w, const __nv_bfloat16* beta,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* norm_w, float eps,
    const GdpRingLaneBatch* batch, int lanes, int layer, int heads, int conv_dim,
    __nv_bfloat16* attn_out, const LinearWeight& wo, __nv_bfloat16* out, int rows, cudaStream_t stream)
{
    if (!af(AF_GDP_DECODE_FUSE) || wo.mode != WeightQuantMode::FITQ2 || wo.K != heads * 64 ||
        !af_gdp_fuse_fits(lanes, rows, fitq_decode_max_m(), heads, conv_dim)) return false;
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    AfGdpFuse a{};
    a.qkvg = qkvg; a.conv_w = conv_w; a.beta = beta; a.A_log = A_log; a.dt_bias = dt_bias; a.norm_w = norm_w;
    a.sign_in = wo.fitq_sign_in; a.batch = batch; a.out = attn_out;
    a.aq = ws.a8_q; a.asc = ws.a8_scale; a.asum = wo.fitq_code == FitqCode::FQ5 ? ws.a8_sum : nullptr;
    a.part = reinterpret_cast<float*>(ws.ztmp_bf16) + 16384; a.arrive = ws.d_sk_arrive;
    a.stride = stride; a.heads = heads; a.layer = layer; a.eps = eps;
    // AF_GDP_WO_PDL pairs only adjacent same-stream grids in the TP2
    // decode graph. Keep the ordinary split count, row tiles and reduction.
    const bool eager = af_gdp_wo_pdl(af(AF_GDP_WO_PDL), rows, wo.N, wo.K, wo.fitq_rot_out,
                                      wo.fitq_code == FitqCode::FQ5 || wo.fitq_code == FitqCode::FQ3P5) &&
                       af_gdp_wo_split_matches(rows, choose_decode_n128_split_k(wo.N, wo.K, rows));
    af_gdp_fuse_launch(a, lanes, stream, eager);
    if (eager) {
        if (wo.fitq_code == FitqCode::FQ5)
            dispatch_a8_imma_decode_n128<2, false, true>(a.aq, a.asc, a.asum, wo, out, a.part, a.arrive, rows, stream);
        else
            dispatch_a8_imma_decode_n128<1, false, true>(a.aq, a.asc, a.asum, wo, out, a.part, a.arrive, rows, stream);
    } else {
        dispatch_fitq_prequant_decode_bf16(ws.a8_q, ws.a8_scale, ws.a8_sum, wo, out, ws, rows, false, stream);
    }
    return true;
}
// [/AF]

void launch_fitq_rmsnorm_linear(
    const __nv_bfloat16* x,
    const __nv_bfloat16* norm_weight,
    float eps,
    const LinearWeight& W,
    __nv_bfloat16* Y,
    int M,
    cudaStream_t stream,
    void* optc_scratch,
    size_t optc_scratch_bytes)
{
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    const int code_i = static_cast<int>(W.fitq_code);

    const int dec_max_m = fitq_decode_max_m();
    if (M <= dec_max_m) {
        for (int m0 = 0; m0 < M; m0 += dec_max_m) {
            int mb = std::min(dec_max_m, M - m0);
            const __nv_bfloat16* xm = x + static_cast<int64_t>(m0) * W.K;
            __nv_bfloat16* ym = Y + static_cast<int64_t>(m0) * W.N;
            fitq_rmsnorm_a8_kernel<<<mb, 512, 0, stream>>>(
                xm, norm_weight, W.fitq_sign_in,
                ws.a8_q, ws.a8_scale, (code_i == 2) ? ws.a8_sum : nullptr, W.K, eps);
            dispatch_fitq_prequant_decode_bf16(
                ws.a8_q, ws.a8_scale, ws.a8_sum, W, ym, ws, mb, false, stream);
        }
        return;
    }

    const size_t aq_cap_bytes = static_cast<size_t>(FITQ_PREFILL_XROT_ELEMS) * sizeof(__nv_bfloat16);
    int m_chunk = choose_fitq_prefill_m_chunk(M, aq_cap_bytes / static_cast<size_t>(W.K), 64);
    uint32_t* pf_aq   = reinterpret_cast<uint32_t*>(ws.xrot_bf16);
    float*    pf_asc  = reinterpret_cast<float*>(ws.ztmp_bf16);
    float*    pf_asum = pf_asc + static_cast<size_t>(m_chunk) * (W.K >> 7);

    const uint4* optc_use = W.fitq_optc_shadow;
    const size_t optc_bytes = static_cast<size_t>(W.N) * static_cast<size_t>(W.K);
    if (optc_use == nullptr && optc_scratch != nullptr && optc_scratch_bytes >= optc_bytes &&
        M >= 1536 && (code_i == 2 || code_i == 3) && ((W.N & 127) == 0) && ((W.K & 127) == 0)) {
        uint4* tmp_optc = reinterpret_cast<uint4*>(optc_scratch);
        launch_fitq_expand_optc_s8(W, tmp_optc, stream);
        optc_use = tmp_optc;
    }

    for (int m0 = 0; m0 < M; m0 += m_chunk) {
        int mb = std::min(m_chunk, M - m0);
        const __nv_bfloat16* xm = x + static_cast<int64_t>(m0) * W.K;
        __nv_bfloat16* ym = Y + static_cast<int64_t>(m0) * W.N;
        fitq_rmsnorm_a8_kernel<<<mb, 512, 0, stream>>>(
            xm, norm_weight, W.fitq_sign_in,
            pf_aq, pf_asc, (code_i == 2) ? pf_asum : nullptr, W.K, eps);
        dispatch_fitq_prequant_prefill_bf16(pf_aq, pf_asc, pf_asum, W, ym, mb, false, stream, optc_use);
    }
}

// [AF:AF_SPLIT_AR1_FUSED]
void launch_fitq_linear_decode_prequant(
    const LinearWeight& W,
    __nv_bfloat16* Y,
    int M,
    cudaStream_t stream)
{
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    dispatch_fitq_prequant_decode_bf16(
        ws.a8_q, ws.a8_scale, ws.a8_sum, W, Y, ws, M, false, stream);
}
// [/AF]

void launch_fitq_rmsnorm_linear_kslice_accum(
    const __nv_bfloat16* x,
    const __nv_bfloat16* norm_weight,
    float eps,
    const LinearWeight& W,
    const uint4* W_optc_kslice,
    __nv_bfloat16* Y_accum,
    int M,
    int k_off, int k_slice,
    cudaStream_t stream,
    bool accumulate_y)
{
    if (M <= 0 || W.N <= 0 || k_slice <= 0 || W_optc_kslice == nullptr) return;
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    const int code_i = static_cast<int>(W.fitq_code);
    const int k_blk_beg = k_off >> 7;
    const int k_blk_end = (k_off + k_slice) >> 7;

    const size_t aq_cap_bytes = static_cast<size_t>(FITQ_PREFILL_XROT_ELEMS) * sizeof(__nv_bfloat16);
    int m_chunk = choose_fitq_prefill_m_chunk(M, aq_cap_bytes / static_cast<size_t>(k_slice), 64);
    uint32_t* pf_aq   = reinterpret_cast<uint32_t*>(ws.xrot_bf16);
    float*    pf_asc  = reinterpret_cast<float*>(ws.ztmp_bf16);
    float*    pf_asum = pf_asc + static_cast<size_t>(m_chunk) * (k_slice >> 7);

    LinearWeight w_sub = W;
    w_sub.K = k_slice;
    w_sub.fitq_optc_shadow = const_cast<uint4*>(W_optc_kslice);

    for (int m0 = 0; m0 < M; m0 += m_chunk) {
        int mb = std::min(m_chunk, M - m0);
        const __nv_bfloat16* xm = x + static_cast<int64_t>(m0) * W.K;
        __nv_bfloat16* ym = Y_accum + static_cast<int64_t>(m0) * W.N;
        fitq_rmsnorm_a8_kslice_kernel<<<mb, 512, 0, stream>>>(
            xm, norm_weight, W.fitq_sign_in,
            pf_aq, pf_asc, (code_i == 2) ? pf_asum : nullptr,
            W.K, k_blk_beg, k_blk_end, eps);
        dispatch_fitq_prequant_prefill_bf16(pf_aq, pf_asc, pf_asum, w_sub, ym, mb, accumulate_y, stream, W_optc_kslice);
    }
}

void launch_fitq_dual_gate_down(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_gate_bf16,
    float* Y_gate_f32,
    int N_gate,
    const LinearWeight& W_down,
    __nv_bfloat16* Y_down_bf16,
    int M,
    cudaStream_t stream)
{
    if (M <= 0 || W_down.N <= 0 || W_down.K <= 0) return;
    FitqStreamWorkspace& ws = get_fitq_ws(stream);
    const int code_i = static_cast<int>(W_down.fitq_code);
    const int n_blk  = W_down.N >> 7;
    float* sk_partial = reinterpret_cast<float*>(ws.ztmp_bf16) + 8192;
    const uint32_t* st = static_cast<const uint32_t*>(W_down.data);

    for (int m0 = 0; m0 < M; m0 += 32) {
        int mb = std::min(32, M - m0);
        const int split_k = choose_decode_n128_split_k(W_down.N, W_down.K, mb);
        const int grid    = N_gate + n_blk * split_k;
        const __nv_bfloat16* xm = X + static_cast<int64_t>(m0) * W_down.K;
        float* yg = Y_gate_f32 + static_cast<int64_t>(m0) * N_gate;
        __nv_bfloat16* yd = Y_down_bf16 + static_cast<int64_t>(m0) * W_down.N;

        fitq_rot_quant_a8_decode_kernel<<<mb, 512, 0, stream>>>(
            xm, W_down.fitq_sign_in, ws.a8_q, ws.a8_scale, (code_i == 2) ? ws.a8_sum : nullptr, W_down.K);

        #define DISPATCH_DUAL_GD(C, NM) \
            fitq_dual_gate_down_kernel<C, NM><<<grid, 256, 0, stream>>>( \
                xm, W_gate_bf16, yg, N_gate, \
                ws.a8_q, ws.a8_scale, (C == 2) ? ws.a8_sum : nullptr, \
                st, W_down.fitq_s_row, W_down.fitq_sign_out, yd, \
                sk_partial, ws.d_sk_arrive, mb, W_down.N, W_down.K, split_k)
        if (mb <= 8) {
            if (code_i == 1)      DISPATCH_DUAL_GD(1, 1);
            else if (code_i == 2) DISPATCH_DUAL_GD(2, 1);
            else                  DISPATCH_DUAL_GD(3, 1);
        } else if (mb <= 16) {
            if (code_i == 1)      DISPATCH_DUAL_GD(1, 2);
            else if (code_i == 2) DISPATCH_DUAL_GD(2, 2);
            else                  DISPATCH_DUAL_GD(3, 2);
        } else if (mb <= 24) {
            if (code_i == 1)      DISPATCH_DUAL_GD(1, 3);
            else if (code_i == 2) DISPATCH_DUAL_GD(2, 3);
            else                  DISPATCH_DUAL_GD(3, 3);
        } else {
            if (code_i == 1)      DISPATCH_DUAL_GD(1, 4);
            else if (code_i == 2) DISPATCH_DUAL_GD(2, 4);
            else                  DISPATCH_DUAL_GD(3, 4);
        }
        #undef DISPATCH_DUAL_GD
    }
}

void set_fitq_moe_m64(bool enable) { g_fitq_moe_m64 = enable; }

void set_fitq_moe_m64_l2_mode(int mode) { g_fitq_moe_m64_l2_mode = mode; }

void set_fitq_moe_og10(bool enable) { g_fitq_moe_og10 = enable; }

void set_fitq_ws_max_rows(int max_rows) { g_fitq_ws_max_rows = std::max(4096, max_rows); }
void set_fitq_moe_inter_slim(bool enable) { g_fitq_moe_inter_slim = enable; }
bool fitq_moe_inter_slim() { return g_fitq_moe_inter_slim; }
void set_fitq_moe_wave_accum(bool enable) { g_fitq_moe_wave_accum = enable; }
bool fitq_moe_wave_accum() { return g_fitq_moe_wave_accum; }

void set_fitq_optc_256x128_override(int mode) { g_fitq_optc_256x128_ovr = mode; }
void set_fitq_optc_256x128_tail_override(int mode) { g_fitq_optc_256x128_tail_ovr = mode; }
void set_fitq_moe_m64_ldsm_override(int w1_mode, int w2_mode) {
    g_fitq_moe_m64_w1_ldsm_ovr = w1_mode;
    g_fitq_moe_m64_w2_ldsm_ovr = w2_mode;
}

void launch_moe_fitq2_reduce_og10(
    const void* o_grouped_scratch,
    const int32_t* tok_to_slot,
    const int32_t* topk_ids,
    const MoeRoutedWeights& experts,
    __nv_bfloat16* out_latent,
    int T,
    int persist_grid,
    cudaStream_t stream)
{
    if (T <= 0) return;
    const int L = experts.latent_dim;
    const uint8_t* og10_buf = static_cast<const uint8_t*>(o_grouped_scratch);
    // [AF:AF_MOE_PF_TURBO]
    if (T >= 256 && (af(AF_MOE_PF_TURBO) & 4) != 0) {
        af_launch_moe_reduce_og10_turbo(og10_buf, tok_to_slot, topk_ids, experts.fitq_w2_sign_out, out_latent, T, L, persist_grid, stream);
        return;
    }
    // [/AF]
    if (persist_grid > 0) {
        const int grid = std::max(1, std::min(persist_grid, (T + 31) / 32));
        fitq_moe_reduce_og10_1warp_persist_kernel<<<grid, 1024, 0, stream>>>(
            og10_buf, tok_to_slot, topk_ids, experts.fitq_w2_sign_out, out_latent, T, L);
    } else {
        const int blk_red = std::min(384, (L >> 7) * 32);
        fitq_moe_reduce_og10_bf16_kernel<<<T, blk_red, 0, stream>>>(
            og10_buf, tok_to_slot, topk_ids, experts.fitq_w2_sign_out, out_latent, T, L);
    }
}

void launch_moe_fitq2_latent(
    const __nv_bfloat16* x_latent,
    const int32_t* topk_ids,
    const float* topk_weights,
    const MoeRoutedWeights& experts,
    __nv_bfloat16* inter_scratch,
    float* out_accum_f32,
    __nv_bfloat16* out_latent,
    int T,
    float clamp_scale,
    cudaStream_t stream,
    __nv_bfloat16* x_grouped_scratch,
    __nv_bfloat16* o_grouped_scratch,
    int32_t* gather_idx_scratch,
    float* gather_wt_scratch,
    bool skip_f32_to_bf16,
    bool* out_deferred_og10)
{
    (void)x_grouped_scratch;
    (void)o_grouped_scratch;
    if (out_deferred_og10 != nullptr) *out_deferred_og10 = false;
    if (T <= 0) return;
    constexpr int TOP_K = 10;
    const int H = experts.hidden_dim;
    const int L = experts.latent_dim;
    const int total_slots = T * TOP_K;
    const int pf_turbo = (T >= 256) ? static_cast<int>(af(AF_MOE_PF_TURBO)) : 0; // [AF:AF_MOE_PF_TURBO] [/AF]
    FitqStreamWorkspace& ws = get_fitq_ws(stream);

    // [AF:AF_MOE_THIN] Choose the group width before rotating the inputs.
    // The combined prep also groups routes, which THIN would have to redo.
    const int thin = af_moe_thin_width(af(AF_MOE_THIN), AfDecodeDispatch::active(), af_strict(), T,
                                       experts.num_experts, H, L, FITQ_PREFILL_XROT_ELEMS * sizeof(__nv_bfloat16));
    // [/AF]
    // [AF:AF_MOE_COMBINE] src/af/moe_combine.cu. Decode graphs only: AfDecodeDispatch is never active while a prompt is read.
    const int af_splits = (H >= 2048 && T <= 6) ? 2 : 1;           // W2 split of the decode path below
    const bool af_combine = !thin && T <= 16 && af(AF_MOE_COMBINE) && AfDecodeDispatch::active() && !af_strict() &&
                            experts.fitq_w1_sign_in != nullptr && af_moe_combine_fits(T, H, L, experts.num_experts, af_splits);
    AfMoeCombine af_comb{};
    if (af_combine) {
        static_assert(sizeof(FitqChunkMeta) == sizeof(AfMoeChunk) && offsetof(FitqChunkMeta, count) == offsetof(AfMoeChunk, count));
        static_assert(FITQ_MOE_MAX_CHUNKS >= 16 * TOP_K && FITQ_PREFILL_XROT_ELEMS * sizeof(__nv_bfloat16) >= AF_MOE_COMBINE_PARTIAL_BYTES);
        af_comb = {x_latent, experts.fitq_w1_sign_in, topk_ids, topk_weights, ws.a8_q, ws.a8_scale,
                   gather_idx_scratch, gather_wt_scratch, reinterpret_cast<AfMoeChunk*>(ws.d_chunks), ws.d_num_chunks, ws.d_exp_cursor,
                   reinterpret_cast<const uint32_t*>(inter_scratch), ws.d_inter_scale,
                   experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                   reinterpret_cast<float*>(ws.xrot_bf16), ws.d_sk_arrive, out_accum_f32, skip_f32_to_bf16 ? nullptr : out_latent,
                   T, H, L, experts.num_experts};
        af_launch_moe_prep_combine(af_comb, stream);
    } else // [/AF]
    // 1. Rotate + dynamic block-128 INT8 quantize x_latent [T, L] once
    if (T <= 16) {
        fitq_rot_quant_a8_decode_kernel<<<T, 512, 0, stream>>>(
            x_latent, experts.fitq_w1_sign_in, ws.a8_q, ws.a8_scale, nullptr, L);
    } else if ((pf_turbo & 8) != 0) { // [AF:AF_MOE_PF_TURBO]
        af_launch_moe_rot_quant_a8_turbo(x_latent, experts.fitq_w1_sign_in, ws.a8_q, ws.a8_scale, T, L, stream);
    } else { // [/AF]
        dim3 g_in(((L >> 7) + 3) / 4, T);
        fitq_rot_quant_a8_batch_kernel<<<g_in, 128, 0, stream>>>(
            x_latent, experts.fitq_w1_sign_in, ws.a8_q, ws.a8_scale, L);
    }

    // 2. GPU-only deduplicated expert grouping + chunking (zero CPU sync, CUDA-graph safe!)
    uint32_t* inter_i8 = reinterpret_cast<uint32_t*>(inter_scratch); // Half the size of BF16 inter_scratch!
    const bool use_chunk32 = (T > 16);

    // [AF:AF_MOE_THIN] No separate sort or host readback. The decode
    // histogram compacts valid slots into contiguous runs per expert.
    // T>=9 has no K split. Each route writes one FP32 row, then the
    // original top-10 order is restored before the ordinary BF16 cast.
    if (thin) {
        static_assert(FITQ_MOE_MAX_CHUNKS >= 64 * TOP_K && FITQ_MOE_MAX_SLOTS >= 64 * TOP_K);
        static_assert(FITQ_A8_MAX_ELEMS >= 64 * FITQ_MAX_DIM);
        static_assert(FITQ_MOE_MAX_SLOTS * 32 >= 64 * TOP_K * (FITQ_MAX_DIM >> 7));
        // Both allocations are private to this stream. Neither is needed
        // for a prefill while this decode is in flight.
        int32_t* inverse = reinterpret_cast<int32_t*>(ws.d_chunks128);
        float* partial = reinterpret_cast<float*>(ws.xrot_bf16);
        auto launch = [&](auto rows) {
            constexpr int width = decltype(rows)::value;
            fitq_moe_group_decode_fused_kernel<int32_t, width><<<1, 256, 0, stream>>>(
                topk_ids, topk_weights, gather_idx_scratch, gather_wt_scratch,
                ws.d_chunks, ws.d_num_chunks, inverse, total_slots, TOP_K, experts.num_experts, T * L);
            const int bound = af_moe_thin_bound(total_slots, experts.num_experts, width);
            fitq_moe_w1_a8_imma_kernel<width / 8><<<dim3(H >> 7, bound), 256, 0, stream>>>(
                ws.a8_q, ws.a8_scale, gather_idx_scratch, ws.d_chunks, ws.d_num_chunks,
                experts.fitq_w1_streams, experts.fitq_w1_srow, experts.fitq_w1_sign_out, experts.fitq_w2_sign_in,
                inter_i8, ws.d_inter_scale, H, L, clamp_scale);
            fitq_moe_w2_a8_imma_kernel<width / 8, true><<<dim3(L >> 7, bound), 256, 0, stream>>>(
                inter_i8, ws.d_inter_scale, ws.d_chunks, ws.d_num_chunks, gather_idx_scratch, gather_wt_scratch,
                experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out, partial, H, L);
        };
        if (thin == 16) launch(std::integral_constant<int, 16>{});
        else launch(std::integral_constant<int, 8>{});
        af_moe_w2_reduce(partial, inverse, out_accum_f32, T, L, 1, stream);
    } else // [/AF]
    if (!use_chunk32) {
        // [AF:AF_MOE_W2_NOATOMIC] d_exp_cursor (512 entries) and xrot_bf16 are otherwise
        // idle in this stream's decode MoE. Neither is a shared arena allocation.
        static_assert(FITQ_MOE_MAX_CHUNKS >= 16 * TOP_K && 512 >= 16 * TOP_K);
        static_assert(FITQ_PREFILL_XROT_ELEMS * sizeof(__nv_bfloat16) >= (1U << 20));
        const int splits = (H >= 2048 && T <= 6) ? 2 : 1;
        const bool slots_on = af(AF_MOE_W2_NOATOMIC) && AfDecodeDispatch::active() && !af_strict() &&
            experts.num_experts <= 512 &&
            experts.num_experts > 0 && H > 0 && L > 0 && !((H | L) & 127) &&
            static_cast<size_t>(splits) * total_slots * L * sizeof(float) <= (1U << 20);
        // [AF:AF_MOE_HYBRID_M16] Hybrid M8/M16 decode chunks for T=9..16 (NemoChonk-Engine #86).
        const bool use_hybrid = !af_combine && !af_strict() && af(AF_MOE_HYBRID_M16) &&
            T >= 9 && T <= 16 && experts.num_experts <= 512 &&
            ((H & 127) == 0) && ((L & 127) == 0) && H > 0 && L > 0;
        if (use_hybrid) {
            if (slots_on) {
                fitq_moe_group_decode_hybrid_fused_kernel<<<1, 256, 0, stream>>>(
                    topk_ids, topk_weights, gather_idx_scratch, gather_wt_scratch,
                    ws.d_chunks, ws.d_num_chunks, ws.d_chunks128, ws.d_num_chunks128,
                    ws.d_exp_cursor, total_slots, TOP_K, experts.num_experts, T * L);
            } else {
                fitq_moe_group_decode_hybrid_fused_kernel<<<1, 256, 0, stream>>>(
                    topk_ids, topk_weights, gather_idx_scratch, gather_wt_scratch,
                    ws.d_chunks, ws.d_num_chunks, ws.d_chunks128, ws.d_num_chunks128,
                    out_accum_f32, total_slots, TOP_K, experts.num_experts, T * L);
            }
            const int max_c8  = std::min(FITQ_MOE_MAX_CHUNKS, total_slots);
            const int max_c16 = std::min(FITQ_MOE_MAX_CHUNKS, total_slots / 9);
            fitq_moe_w1_a8_imma_kernel<1><<<dim3(H >> 7, max_c8), 256, 0, stream>>>(
                ws.a8_q, ws.a8_scale, gather_idx_scratch, ws.d_chunks, ws.d_num_chunks,
                experts.fitq_w1_streams, experts.fitq_w1_srow,
                experts.fitq_w1_sign_out, experts.fitq_w2_sign_in,
                inter_i8, ws.d_inter_scale, H, L, clamp_scale);
            if (max_c16 > 0) {
                fitq_moe_w1_a8_imma_kernel<2><<<dim3(H >> 7, max_c16), 256, 0, stream>>>(
                    ws.a8_q, ws.a8_scale, gather_idx_scratch, ws.d_chunks128, ws.d_num_chunks128,
                    experts.fitq_w1_streams, experts.fitq_w1_srow,
                    experts.fitq_w1_sign_out, experts.fitq_w2_sign_in,
                    inter_i8, ws.d_inter_scale, H, L, clamp_scale);
            }
            if (slots_on) {
                float* partial = reinterpret_cast<float*>(ws.xrot_bf16);
                fitq_moe_w2_a8_imma_kernel<1, true><<<dim3(L >> 7, max_c8, 1), 256, 0, stream>>>(
                    inter_i8, ws.d_inter_scale, ws.d_chunks, ws.d_num_chunks,
                    gather_idx_scratch, gather_wt_scratch,
                    experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                    partial, H, L);
                if (max_c16 > 0) {
                    fitq_moe_w2_a8_imma_kernel<2, true><<<dim3(L >> 7, max_c16, 1), 256, 0, stream>>>(
                        inter_i8, ws.d_inter_scale, ws.d_chunks128, ws.d_num_chunks128,
                        gather_idx_scratch, gather_wt_scratch,
                        experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                        partial, H, L);
                }
                af_moe_w2_reduce(partial, ws.d_exp_cursor, out_accum_f32, T, L, 1, stream);
            } else {
                fitq_moe_w2_a8_imma_kernel<1, false><<<dim3(L >> 7, max_c8, 1), 256, 0, stream>>>(
                    inter_i8, ws.d_inter_scale, ws.d_chunks, ws.d_num_chunks,
                    gather_idx_scratch, gather_wt_scratch,
                    experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                    out_accum_f32, H, L);
                if (max_c16 > 0) {
                    fitq_moe_w2_a8_imma_kernel<2, false><<<dim3(L >> 7, max_c16, 1), 256, 0, stream>>>(
                        inter_i8, ws.d_inter_scale, ws.d_chunks128, ws.d_num_chunks128,
                        gather_idx_scratch, gather_wt_scratch,
                        experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                        out_accum_f32, H, L);
                }
            }
        } else {
        if (af_combine) {
            // [AF:AF_MOE_COMBINE] grouped by af_moe_prep_combine_kernel [/AF]
        } else if (slots_on) {
            fitq_moe_group_decode_fused_kernel<<<1, 256, 0, stream>>>(
                topk_ids, topk_weights, gather_idx_scratch, gather_wt_scratch,
                ws.d_chunks, ws.d_num_chunks, ws.d_exp_cursor,
                total_slots, TOP_K, experts.num_experts, T * L);
        } else // [/AF]
        fitq_moe_group_decode_fused_kernel<<<1, 256, 0, stream>>>(
            topk_ids, topk_weights, gather_idx_scratch, gather_wt_scratch,
            ws.d_chunks, ws.d_num_chunks, out_accum_f32,
            total_slots, TOP_K, experts.num_experts, T * L);

        // Upper bound on deduplicated active chunks for T <= 16: at most total_slots (e.g. 40 for T=4)
        const int max_chunks = std::min(FITQ_MOE_MAX_CHUNKS, total_slots);
        dim3 g_w1(H >> 7, max_chunks);
        fitq_moe_w1_a8_imma_kernel<1><<<g_w1, 256, 0, stream>>>(
            ws.a8_q, ws.a8_scale, gather_idx_scratch, ws.d_chunks, ws.d_num_chunks,
            experts.fitq_w1_streams, experts.fitq_w1_srow,
            experts.fitq_w1_sign_out, experts.fitq_w2_sign_in,
            inter_i8, ws.d_inter_scale, H, L, clamp_scale);

        // [AF:AF_MOE_W2_NOATOMIC] Keep the original split and the original strict-sums path.
        dim3 g_w2(L >> 7, max_chunks, splits);
        if (af_combine) { // [AF:AF_MOE_COMBINE] writes out_accum_f32 or out_latent, so there is no reduction and no conversion left
            af_launch_moe_w2_combine(af_comb, max_chunks, af_splits, stream);
            return;
        } // [/AF]
        if (slots_on) {
            float* partial = reinterpret_cast<float*>(ws.xrot_bf16);
            fitq_moe_w2_a8_imma_kernel<1, true><<<g_w2, 256, 0, stream>>>(
                inter_i8, ws.d_inter_scale, ws.d_chunks, ws.d_num_chunks,
                gather_idx_scratch, gather_wt_scratch,
                experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                partial, H, L);
            af_moe_w2_reduce(partial, ws.d_exp_cursor, out_accum_f32, T, L, splits, stream);
        } else // [/AF]
        // [AF:AF_STRICT_SUMS] the same kernel writes one row per slot, the rows of a token are added in the order of the list
        if (af_strict()) {
            const AfStrictSlots slots = af_strict_slots(total_slots, L, stream);
            fitq_moe_w2_a8_imma_kernel<1><<<g_w2, 256, 0, stream>>>(
                inter_i8, ws.d_inter_scale, ws.d_chunks, ws.d_num_chunks,
                slots.id, gather_wt_scratch,
                experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                slots.out, H, L);
            af_strict_reduce_slots(slots, gather_idx_scratch, total_slots, TOP_K, out_accum_f32, T, L, stream);
        } else // [/AF]
        fitq_moe_w2_a8_imma_kernel<1><<<g_w2, 256, 0, stream>>>(
            inter_i8, ws.d_inter_scale, ws.d_chunks, ws.d_num_chunks,
            gather_idx_scratch, gather_wt_scratch,
            experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
            out_accum_f32, H, L);
        } // !use_hybrid
    } else {
        static const bool env_moe_k128 = []() {
            const char* e = std::getenv("NC_FITQ2_MOE_K128");
            return e ? (std::atoi(e) != 0) : true;
        }();
        static const bool env_moe_og = []() {
            const char* e = std::getenv("NC_FITQ2_MOE_OGROUPED");
            return e ? (std::atoi(e) != 0) : true;
        }();
        const bool use_k128 = env_moe_k128 && ((H & 127) == 0) && ((L & 127) == 0);
        const bool use_og   = use_k128 && env_moe_og && (o_grouped_scratch != nullptr) && (x_grouped_scratch != nullptr);
        if (!use_og && af_strict()) { // [AF:AF_STRICT_SUMS] the paths below add experts in the order in which they finish
            throw std::runtime_error("AF_STRICT_SUMS needs the grouped expert output of prefill (NC_FITQ2_MOE_K128 and NC_FITQ2_MOE_OGROUPED at their defaults)");
        } // [/AF]

        if (use_k128) {
            ensure_moe_k128_smem_attr();
            NC_CUDA_CHECK(cudaMemsetAsync(ws.d_exp_counts, 0, 512 * sizeof(int32_t), stream));
            if ((pf_turbo & 8) != 0) { // [AF:AF_MOE_PF_TURBO]
                af_launch_moe_hist_turbo(topk_ids, ws.d_exp_counts, total_slots, stream);
            } else // [/AF]
            fitq_moe_hist_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                topk_ids, ws.d_exp_counts, total_slots);
            const bool m64 = g_fitq_moe_m64;
            // [AF:AF_MOE_M128] W1 and W2 share one chunk list, so both take 128 row tiles or neither does
            const AfMoeM128Plan af128 = (m64 && use_og && g_fitq_moe_og10) ? af_moe_m128_plan(T, H, L) : AfMoeM128Plan{};
            if ((pf_turbo & 8) != 0 && experts.num_experts <= 512) { // [AF:AF_MOE_PF_TURBO]
                af_launch_moe_prefix_chunks_lpt(
                    ws.d_exp_counts, ws.d_exp_offsets, ws.d_exp_cursor,
                    reinterpret_cast<AfMoeChunk*>(ws.d_chunks128), ws.d_num_chunks128,
                    experts.num_experts, (m64 && !af128) ? 6 : 7, FITQ_MOE_MAX_CHUNKS, stream);
            } else // [/AF]
            if (m64 && !af128) {
            // [/AF]
                fitq_moe_prefix_and_chunks_k128_kernel<6><<<1, 256, 0, stream>>>(
                    ws.d_exp_counts, ws.d_exp_offsets, ws.d_exp_cursor,
                    ws.d_chunks128, ws.d_num_chunks128, experts.num_experts);
            } else {
                fitq_moe_prefix_and_chunks_k128_kernel<7><<<1, 256, 0, stream>>>(
                    ws.d_exp_counts, ws.d_exp_offsets, ws.d_exp_cursor,
                    ws.d_chunks128, ws.d_num_chunks128, experts.num_experts);
            }
            // [AF:AF_MOE_CENSUS] Counts still belong to this launch. No device work in normal serving.
            if (T > 32 && af(AF_MOE_CENSUS))
                af_moe_census(ws.d_exp_counts, ws.d_num_chunks128, T, experts.num_experts,
                              H, L, m64 && !af128 ? 64 : 128, stream);
            // [/AF]
            // [AF:AF_MOE_WAVE_ACCUM] wave-accumulated FP32 W2 into out_accum_f32 (skips og10 / moe_o_grouped for all T > 32)
            const bool af_wave_accum = g_fitq_moe_wave_accum && T > 32 && m64 && use_og && g_fitq_moe_og10 && ((L & 127) == 0);
            if (g_fitq_moe_wave_accum && T > 32 && !af_wave_accum) {
                throw std::runtime_error("AF_MOE_WAVE_ACCUM requires M64+OG10 prefill MoE");
            }
            if (af_wave_accum && af_strict()) {
                throw std::runtime_error("AF_MOE_WAVE_ACCUM uses atomic float sums and cannot combine with AF_STRICT_SUMS=1");
            }
            int32_t* tok_to_slot = (use_og && !af_wave_accum) ? reinterpret_cast<int32_t*>(x_grouped_scratch) : nullptr;
            // [/AF]
            if ((pf_turbo & 8) != 0) { // [AF:AF_MOE_PF_TURBO]
                af_launch_moe_scatter_inv_turbo(
                    topk_ids, topk_weights, ws.d_exp_cursor,
                    gather_idx_scratch, gather_wt_scratch, tok_to_slot, total_slots, TOP_K, stream);
            } else // [/AF]
            fitq_moe_scatter_group_inv_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                topk_ids, topk_weights, ws.d_exp_cursor,
                gather_idx_scratch, gather_wt_scratch, tok_to_slot, total_slots, TOP_K);

            // [AF:AF_MOE_M128] [AF:AF_MOE_CHUNK_BOUND] every chunk holds at least one slot, so total_slots is a bound as well
            const int max_c_all = std::min(FITQ_MOE_MAX_CHUNKS, (total_slots >> ((m64 && !af128) ? 6 : 7)) + experts.num_experts);
            const int max_c128  = (af(AF_MOE_CHUNK_BOUND) != 0) ? std::min(max_c_all, total_slots) : max_c_all;
            // [/AF]
            static const bool env_m64_w1_ldsm = []() {
                const char* e = std::getenv("NC_FITQ2_MOE_M64_W1_LDSM");
                return e ? (std::atoi(e) != 0) : true;
            }();
            static const bool env_m64_w2_ldsm = []() {
                const char* e = std::getenv("NC_FITQ2_MOE_M64_W2_LDSM");
                return e ? (std::atoi(e) != 0) : true;
            }();
            const bool use_m64_w1_ldsm = (g_fitq_moe_m64_w1_ldsm_ovr >= 0) ? (g_fitq_moe_m64_w1_ldsm_ovr != 0) : env_m64_w1_ldsm;
            const bool use_m64_w2_ldsm = (g_fitq_moe_m64_w2_ldsm_ovr >= 0) ? (g_fitq_moe_m64_w2_ldsm_ovr != 0) : env_m64_w2_ldsm;
            dim3 g_w1(H >> 7, max_c128);
            // [AF:AF_MOE_M128] [AF:AF_MOE_EPI_FAST] [AF:AF_MOE_CHASE]
            static_assert(sizeof(FitqChunkMeta) == sizeof(AfMoeChunk) && offsetof(FitqChunkMeta, pad) == offsetof(AfMoeChunk, pad));
            const AfMoeArgs af_args{
                ws.a8_q, ws.a8_scale, gather_idx_scratch, gather_wt_scratch,
                reinterpret_cast<const AfMoeChunk*>(ws.d_chunks128), ws.d_num_chunks128,
                experts.fitq_w1_streams, experts.fitq_w1_srow, experts.fitq_w1_sign_out, experts.fitq_w2_sign_in,
                experts.fitq_w2_streams, experts.fitq_w2_srow, inter_i8, ws.d_inter_scale,
                reinterpret_cast<uint8_t*>(o_grouped_scratch), H, L, clamp_scale, g_fitq_moe_m64_l2_mode, max_c128};
            // d_chunks serves T <= 16 only, so it is free here
            const AfMoeChase af_chase = af_wave_accum ? AfMoeChase{} : af_moe_chase_plan(af128, total_slots, max_c128, ws.d_chunks, FITQ_MOE_MAX_CHUNKS * sizeof(FitqChunkMeta));
            const bool af_epi = m64 && !af128 && use_m64_w1_ldsm && af(AF_MOE_EPI_FAST) != 0;
            const bool af_inter_wave = !af_wave_accum && g_fitq_moe_inter_slim && total_slots > FITQ_MOE_MAX_SLOTS && !af_chase &&
                                       m64 && use_og && g_fitq_moe_og10 && ((L & 127) == 0);
            if (!af_wave_accum && g_fitq_moe_inter_slim && total_slots > FITQ_MOE_MAX_SLOTS && !af_chase && !af_inter_wave) {
                throw std::runtime_error("AF_ARENA_QB_SLIM requires M64+OG10 prefill MoE");
            }
            af_moe_note_path(T, af128, af_chase, af_epi, m64 && use_og && g_fitq_moe_og10);
            if (af_wave_accum) {
                NC_CUDA_CHECK(cudaMemsetAsync(out_accum_f32, 0, static_cast<size_t>(T) * L * sizeof(float), stream));
                af_launch_moe_inter_wave_accum(af_args, af128, pf_turbo, FITQ_MOE_MAX_SLOTS,
                                               experts.fitq_w2_sign_out, out_accum_f32, out_latent, T, stream);
                return;
            } else if (af_inter_wave) {
                af_launch_moe_inter_wave(af_args, af128, pf_turbo, FITQ_MOE_MAX_SLOTS, stream); // W1 and W2 in waves
            } else if (af_chase) {
                af_launch_moe_chase(af_args, af_chase, stream); // W1 and W2
            } else if (af128) {
                if (af128.w1 == 1 && (pf_turbo & 3) != 0) af_launch_moe_w1_m128_turbo(af_args, pf_turbo, stream); // [AF:AF_MOE_PF_TURBO]
                else af_launch_moe_w1_m128(af_args, af128.w1, stream); // [/AF]
            } else if (af_epi) {
                af_launch_moe_w1_m64(af_args, stream);
            } else
            // [/AF]
            if (m64) {
                static const bool env_w1_magic = []() {
                    const char* e = std::getenv("NC_FITQ2_MOE_W1_MAGIC");
                    return e ? (std::atoi(e) != 0) : true;
                }();
                if (use_m64_w1_ldsm) {
                    if (env_w1_magic) {
                        fitq_moe_w1_a8_imma_prefill_m64_1x8_ldsm_kernel<true><<<g_w1, 256, FITQ_MOE_M64_LDSM_SMEM_BYTES, stream>>>(
                            ws.a8_q, ws.a8_scale, gather_idx_scratch, ws.d_chunks128, ws.d_num_chunks128,
                            experts.fitq_w1_streams, experts.fitq_w1_srow,
                            experts.fitq_w1_sign_out, experts.fitq_w2_sign_in,
                            inter_i8, ws.d_inter_scale, H, L, clamp_scale, g_fitq_moe_m64_l2_mode);
                    } else {
                        fitq_moe_w1_a8_imma_prefill_m64_1x8_ldsm_kernel<false><<<g_w1, 256, FITQ_MOE_M64_LDSM_SMEM_BYTES, stream>>>(
                            ws.a8_q, ws.a8_scale, gather_idx_scratch, ws.d_chunks128, ws.d_num_chunks128,
                            experts.fitq_w1_streams, experts.fitq_w1_srow,
                            experts.fitq_w1_sign_out, experts.fitq_w2_sign_in,
                            inter_i8, ws.d_inter_scale, H, L, clamp_scale, g_fitq_moe_m64_l2_mode);
                    }
                } else if (env_w1_magic) {
                    fitq_moe_w1_a8_imma_prefill_m64_kernel<true><<<g_w1, 256, FITQ_MOE_M64_SMEM_BYTES, stream>>>(
                        ws.a8_q, ws.a8_scale, gather_idx_scratch, ws.d_chunks128, ws.d_num_chunks128,
                        experts.fitq_w1_streams, experts.fitq_w1_srow,
                        experts.fitq_w1_sign_out, experts.fitq_w2_sign_in,
                        inter_i8, ws.d_inter_scale, H, L, clamp_scale, g_fitq_moe_m64_l2_mode);
                } else {
                    fitq_moe_w1_a8_imma_prefill_m64_kernel<false><<<g_w1, 256, FITQ_MOE_M64_SMEM_BYTES, stream>>>(
                        ws.a8_q, ws.a8_scale, gather_idx_scratch, ws.d_chunks128, ws.d_num_chunks128,
                        experts.fitq_w1_streams, experts.fitq_w1_srow,
                        experts.fitq_w1_sign_out, experts.fitq_w2_sign_in,
                        inter_i8, ws.d_inter_scale, H, L, clamp_scale, g_fitq_moe_m64_l2_mode);
                }
            } else {
                fitq_moe_w1_a8_imma_prefill_k128_kernel<<<g_w1, 512, FITQ_MOE_K128_SMEM_BYTES, stream>>>(
                    ws.a8_q, ws.a8_scale, gather_idx_scratch, ws.d_chunks128, ws.d_num_chunks128,
                    experts.fitq_w1_streams, experts.fitq_w1_srow,
                    experts.fitq_w1_sign_out, experts.fitq_w2_sign_in,
                    inter_i8, ws.d_inter_scale, H, L, clamp_scale);
            }

            dim3 g_w2(L >> 7, max_c128);
            if (use_og) {
                if (m64 && g_fitq_moe_og10 && ((L & 127) == 0)) {
                    uint8_t* og10_buf = reinterpret_cast<uint8_t*>(o_grouped_scratch);
                    if (af_inter_wave) {
                        // [AF:AF_ARENA_QB_SLIM] W2 already ran per chunk wave above
                    } else if (af128) { // [AF:AF_MOE_M128] [AF:AF_MOE_CHASE]
                        if (!af_chase) {
                            if (af128.w2 == 1 && (pf_turbo & 3) != 0) af_launch_moe_w2_og10_m128_turbo(af_args, pf_turbo, stream); // [AF:AF_MOE_PF_TURBO]
                            else af_launch_moe_w2_og10_m128(af_args, af128.w2, stream); // [/AF]
                        }
                    } else if (use_m64_w2_ldsm) { // [/AF]
                        fitq_moe_w2_a8_imma_prefill_m64_og10_1x8_ldsm_kernel<<<g_w2, 256, FITQ_MOE_M64_LDSM_SMEM_BYTES, stream>>>(
                            inter_i8, ws.d_inter_scale, ws.d_chunks128, ws.d_num_chunks128,
                            gather_wt_scratch,
                            experts.fitq_w2_streams, experts.fitq_w2_srow,
                            og10_buf, H, L, g_fitq_moe_m64_l2_mode);
                    } else {
                        fitq_moe_w2_a8_imma_prefill_m64_og10_kernel<<<g_w2, 256, FITQ_MOE_M64_SMEM_BYTES, stream>>>(
                            inter_i8, ws.d_inter_scale, ws.d_chunks128, ws.d_num_chunks128,
                            gather_wt_scratch,
                            experts.fitq_w2_streams, experts.fitq_w2_srow,
                            og10_buf, H, L, g_fitq_moe_m64_l2_mode);
                    }
                    if (out_deferred_og10 != nullptr) {
                        *out_deferred_og10 = true;
                        return;
                    }
                    if ((pf_turbo & 4) != 0) { // [AF:AF_MOE_PF_TURBO]
                        af_launch_moe_reduce_og10_turbo(og10_buf, tok_to_slot, topk_ids, experts.fitq_w2_sign_out, out_latent, T, L, 0, stream);
                        return;
                    } // [/AF]
                    const int blk_red = std::min(384, (L >> 7) * 32);
                    fitq_moe_reduce_og10_bf16_kernel<<<T, blk_red, 0, stream>>>(
                        og10_buf, tok_to_slot, topk_ids, experts.fitq_w2_sign_out, out_latent, T, L);
                    return;
                }
                if (m64) {
                    if (use_m64_w2_ldsm) {
                        fitq_moe_w2_a8_imma_prefill_m64_1x8_ldsm_kernel<true><<<g_w2, 256, FITQ_MOE_M64_LDSM_SMEM_BYTES, stream>>>(
                            inter_i8, ws.d_inter_scale, ws.d_chunks128, ws.d_num_chunks128,
                            gather_idx_scratch, gather_wt_scratch,
                            experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                            out_accum_f32, o_grouped_scratch, H, L, g_fitq_moe_m64_l2_mode);
                    } else {
                        fitq_moe_w2_a8_imma_prefill_m64_kernel<true><<<g_w2, 256, FITQ_MOE_M64_SMEM_BYTES, stream>>>(
                            inter_i8, ws.d_inter_scale, ws.d_chunks128, ws.d_num_chunks128,
                            gather_idx_scratch, gather_wt_scratch,
                            experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                            out_accum_f32, o_grouped_scratch, H, L, g_fitq_moe_m64_l2_mode);
                    }
                } else {
                    fitq_moe_w2_a8_imma_prefill_k128_kernel<true><<<g_w2, 512, FITQ_MOE_K128_SMEM_BYTES, stream>>>(
                        inter_i8, ws.d_inter_scale, ws.d_chunks128, ws.d_num_chunks128,
                        gather_idx_scratch, gather_wt_scratch,
                        experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                        out_accum_f32, o_grouped_scratch, H, L);
                }
                const int n_vec = L >> 2;
                const int blk_t = std::min(512, n_vec);
                dim3 g_red(T, (n_vec + blk_t - 1) / blk_t);
                fitq_moe_reduce_og_bf16_kernel<<<g_red, blk_t, 0, stream>>>(
                    o_grouped_scratch, tok_to_slot, out_latent, T, L);
                return;
            } else {
                NC_CUDA_CHECK(cudaMemsetAsync(out_accum_f32, 0, static_cast<size_t>(T) * L * sizeof(float), stream));
                if (m64) {
                    if (use_m64_w2_ldsm) {
                        fitq_moe_w2_a8_imma_prefill_m64_1x8_ldsm_kernel<false><<<g_w2, 256, FITQ_MOE_M64_LDSM_SMEM_BYTES, stream>>>(
                            inter_i8, ws.d_inter_scale, ws.d_chunks128, ws.d_num_chunks128,
                            gather_idx_scratch, gather_wt_scratch,
                            experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                            out_accum_f32, nullptr, H, L, g_fitq_moe_m64_l2_mode);
                    } else {
                        fitq_moe_w2_a8_imma_prefill_m64_kernel<false><<<g_w2, 256, FITQ_MOE_M64_SMEM_BYTES, stream>>>(
                            inter_i8, ws.d_inter_scale, ws.d_chunks128, ws.d_num_chunks128,
                            gather_idx_scratch, gather_wt_scratch,
                            experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                            out_accum_f32, nullptr, H, L, g_fitq_moe_m64_l2_mode);
                    }
                } else {
                    fitq_moe_w2_a8_imma_prefill_k128_kernel<false><<<g_w2, 512, FITQ_MOE_K128_SMEM_BYTES, stream>>>(
                        inter_i8, ws.d_inter_scale, ws.d_chunks128, ws.d_num_chunks128,
                        gather_idx_scratch, gather_wt_scratch,
                        experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                        out_accum_f32, nullptr, H, L);
                }
            }
        } else {
            NC_CUDA_CHECK(cudaMemsetAsync(ws.d_exp_counts, 0, 512 * sizeof(int32_t), stream));
            fitq_moe_hist_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                topk_ids, ws.d_exp_counts, total_slots);
            fitq_moe_prefix_and_chunks_hybrid_kernel<<<1, 256, 0, stream>>>(
                ws.d_exp_counts, ws.d_exp_offsets, ws.d_exp_cursor,
                ws.d_chunks128, ws.d_num_chunks128,
                ws.d_chunks, ws.d_num_chunks, experts.num_experts);
            fitq_moe_scatter_group_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                topk_ids, topk_weights, ws.d_exp_cursor,
                gather_idx_scratch, gather_wt_scratch, total_slots, TOP_K);
            NC_CUDA_CHECK(cudaMemsetAsync(out_accum_f32, 0, static_cast<size_t>(T) * L * sizeof(float), stream));

            const int max_c128 = std::min(FITQ_MOE_MAX_CHUNKS, (total_slots + 64) / 65);
            const int max_c64  = std::min(FITQ_MOE_MAX_CHUNKS, experts.num_experts);

            if (max_c128 > 0) {
                dim3 g_w1_128(H >> 7, max_c128);
                fitq_moe_w1_a8_imma_prefill128_kernel<<<g_w1_128, 512, 0, stream>>>(
                    ws.a8_q, ws.a8_scale, gather_idx_scratch, ws.d_chunks128, ws.d_num_chunks128,
                    experts.fitq_w1_streams, experts.fitq_w1_srow,
                    experts.fitq_w1_sign_out, experts.fitq_w2_sign_in,
                    inter_i8, ws.d_inter_scale, H, L, clamp_scale);
            }
            dim3 g_w1_64(H >> 7, max_c64);
            fitq_moe_w1_a8_imma_prefill64_kernel<<<g_w1_64, 512, 0, stream>>>(
                ws.a8_q, ws.a8_scale, gather_idx_scratch, ws.d_chunks, ws.d_num_chunks,
                experts.fitq_w1_streams, experts.fitq_w1_srow,
                experts.fitq_w1_sign_out, experts.fitq_w2_sign_in,
                inter_i8, ws.d_inter_scale, H, L, clamp_scale);

            if (max_c128 > 0) {
                dim3 g_w2_128(L >> 7, max_c128);
                fitq_moe_w2_a8_imma_prefill128_kernel<<<g_w2_128, 512, 0, stream>>>(
                    inter_i8, ws.d_inter_scale, ws.d_chunks128, ws.d_num_chunks128,
                    gather_idx_scratch, gather_wt_scratch,
                    experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                    out_accum_f32, H, L);
            }
            dim3 g_w2_64(L >> 7, max_c64);
            fitq_moe_w2_a8_imma_prefill64_kernel<<<g_w2_64, 512, 0, stream>>>(
                inter_i8, ws.d_inter_scale, ws.d_chunks, ws.d_num_chunks,
                gather_idx_scratch, gather_wt_scratch,
                experts.fitq_w2_streams, experts.fitq_w2_srow, experts.fitq_w2_sign_out,
                out_accum_f32, H, L);
        }
    }

    if (!use_chunk32 && skip_f32_to_bf16) return;
    int64_t tot = static_cast<int64_t>(T) * L;
    fitq_f32_to_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
        out_accum_f32, out_latent, tot);
}

} // namespace nc
