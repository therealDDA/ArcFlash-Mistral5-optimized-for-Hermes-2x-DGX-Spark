#pragma once
// Device helpers shared by the ArcFlash routed expert kernels (src/af/moe_*.cu).
//
// Every arithmetic helper here is bit identical to its counterpart in src/kernels/fitq_kernels.cu. Floating point steps are
// written with __fadd_rn / __fmul_rn / __fmaf_rn on purpose: the PTX then carries the final operations and neither compiler
// stage may contract or reorder them.

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace nc {
namespace afm {

constexpr float INV_SQRT_128 = 0.08838834764831844296f;
constexpr float MAGIC_F32    = 12582912.0f;      // 1.5 * 2^23: adding it leaves an integer in the low mantissa bits
constexpr int32_t MAGIC_I32  = 0x4B400000;       // the same value as raw bits
constexpr int TILE_WORDS     = 28;               // one packed fq3p5 16x16 tile
constexpr int K128_WORDS     = 8 * TILE_WORDS;   // the 8 tiles of one N16 stripe in a K128 block (896 B)

// ---------------------------------------------------------------------------------------------------------------------
// memory
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t saddr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void cp16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(saddr(smem)), "l"(gmem) : "memory");
}
__device__ __forceinline__ uint64_t evict_first_policy() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
}
__device__ __forceinline__ void cp16_evict_first(void* smem, const void* gmem, uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(saddr(smem)), "l"(gmem), "l"(policy) : "memory");
}
__device__ __forceinline__ void cp4(void* smem, const void* gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(saddr(smem)), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

// Copies one N16 stripe of a K128 block: 56 pieces of 16 B, every lane one, lanes 0..23 a second.
__device__ __forceinline__ void cp_weights(uint32_t* dst, const uint32_t* src, int lane, bool evict_first, uint64_t policy) {
    if (evict_first) {
        cp16_evict_first(dst + (lane << 2), src + (lane << 2), policy);
        if (lane < 24) cp16_evict_first(dst + 128 + (lane << 2), src + 128 + (lane << 2), policy);
    } else {
        cp16(dst + (lane << 2), src + (lane << 2));
        if (lane < 24) cp16(dst + 128 + (lane << 2), src + 128 + (lane << 2));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// tensor cores
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr(smem)));
}
__device__ __forceinline__ void imma_m16n8k32(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ---------------------------------------------------------------------------------------------------------------------
// fq3p5 decoder: lane g * 4 + c decodes rows 2g and 2g+1, inputs 4c .. 4c+3 of one 16x16 tile, as s8x4
// ---------------------------------------------------------------------------------------------------------------------
static __device__ __constant__ uint32_t c_fq3p5_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};

__device__ __forceinline__ uint32_t nib_sum(uint32_t x, uint32_t k) {
    const uint32_t a = x * k;
    return a + ((a >> 4) & 0x0F0F0F0Fu) * 0xFFFFFFF1u;
}

// Same result as fitq_decode_optc_s8_fq3p5_m1. The two fine bits per weight are placed with one rotate and one mask
// ((f >> 2c) & 0x03030303) << 2  ==  rotl(f, 2 - 2c) & 0x0C0C0C0C.
__device__ __forceinline__ void decode_fq3p5(const uint32_t* __restrict__ tile, int g, int c, uint32_t& s0, uint32_t& s1) {
    const uint32_t k0 = c_fq3p5_k0[c];
    int bit = ((g << 3) + c + 1) * 6 - 24;
    if (bit < 0) bit += 384;
    const int j0  = bit >> 5;
    const int o0  = bit & 31;
    const int j1  = (j0 == 11) ? 0 : (j0 + 1);
    const uint32_t w0 = tile[j0];
    const uint32_t w1 = tile[j1];
    const uint32_t x0 = __funnelshift_l(w1, w0, o0) >> 8;
    uint32_t x1;                                              // 24 bits further on: same word pair when o0 < 8
    if (o0 < 8) {
        x1 = __funnelshift_l(w1, w0, o0 + 24) >> 8;
    } else {
        const int j2 = (j1 == 11) ? 0 : (j1 + 1);
        x1 = __funnelshift_l(tile[j2], w1, o0 - 8) >> 8;
    }
    const uint2 fine = *reinterpret_cast<const uint2*>(tile + 12 + (g << 1));
    const int rot = (2 - (c << 1)) & 31;
    const uint32_t f0 = __funnelshift_l(fine.x, fine.x, rot) & 0x0C0C0C0Cu;
    const uint32_t f1 = __funnelshift_l(fine.y, fine.y, rot) & 0x0C0C0C0Cu;
    s0 = (nib_sum(x0, k0) + f0 + 0x6B6B6B6Bu) ^ 0x80808080u;
    s1 = (nib_sum(x1, k0) + f1 + 0x6B6B6B6Bu) ^ 0x80808080u;
}

// ---------------------------------------------------------------------------------------------------------------------
// epilogue arithmetic
// ---------------------------------------------------------------------------------------------------------------------
// sg[s] = lane bit s ? -1 : +1
__device__ __forceinline__ void wht_signs(float (&sg)[5], int lane) {
    #pragma unroll
    for (int s = 0; s < 5; ++s) sg[s] = ((lane >> s) & 1) ? -1.0f : 1.0f;
}

// Unscaled 128 point Sylvester WHT over the 32 lanes of a warp. fma(v, -1, p) is exactly p - v and fma(v, 1, p) is exactly
// v + p, so this matches wht128_warp_unscaled with one instruction per value and stage instead of two.
__device__ __forceinline__ void wht128(float (&v)[4], const float (&sg)[5]) {
    const float a0 = __fadd_rn(v[0], v[1]), a1 = __fsub_rn(v[0], v[1]);
    const float a2 = __fadd_rn(v[2], v[3]), a3 = __fsub_rn(v[2], v[3]);
    v[0] = __fadd_rn(a0, a2);
    v[1] = __fadd_rn(a1, a3);
    v[2] = __fsub_rn(a0, a2);
    v[3] = __fsub_rn(a1, a3);
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        float p[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) p[j] = __shfl_xor_sync(0xffffffffu, v[j], 1 << s);
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmaf_rn(v[j], sg[s], p[j]);
    }
}

// clamped_relu2 as a select. The comparison keeps upstream's sense, so a NaN stays a NaN. x / clamp must stay a division:
// a precomputed reciprocal is a different operation in PTX and changes last bits.
__device__ __forceinline__ float relu2_clamped(float x, float clamp) {
    const float t = __fmul_rn(clamp, tanhf(x / clamp));
    const float r = __fmul_rn(t, t);
    return (x <= 0.0f) ? 0.0f : r;
}

__device__ __forceinline__ float warp_absmax(const float (&v)[4]) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    return m;
}

// quant_block128_a8_warp_magic without the block sum, which the prefill kernels never use.
__device__ __forceinline__ uint32_t quant_block128(const float (&v)[4], float& scale) {
    const float amax = fmaxf(warp_absmax(v), 1e-8f);
    const float inv  = 127.0f / amax;
    scale = amax * (1.0f / 127.0f);
    uint32_t u[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) u[j] = __float_as_uint(__fadd_rn(__fmul_rn(v[j], inv), MAGIC_F32));
    return __byte_perm(__byte_perm(u[0], u[1], 0x0040u), __byte_perm(u[2], u[3], 0x0040u), 0x5410u);   // low byte of each
}

// Per lane factors of the W1 epilogue, fixed for one N128 block.
struct W1Signs { float out[4], in[4]; };   // +-1/sqrt(128) after the first WHT, +-1 before the second

__device__ __forceinline__ void w1_signs(W1Signs& s, uint32_t sign_out_word, uint32_t sign_in_word, int bit0) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        s.out[j] = ((sign_out_word >> (bit0 + j)) & 1u) ? -INV_SQRT_128 : INV_SQRT_128;
        s.in[j]  = ((sign_in_word >> (bit0 + j)) & 1u) ? -1.0f : 1.0f;
    }
}

// One row of one N128 block: WHT, W1 output signs, clamped ReLU^2, W2 input signs, WHT, dynamic int8.
__device__ __forceinline__ uint32_t w1_epilogue_row(float (&v)[4], const float (&sg)[5], const W1Signs& s, float clamp, float& scale) {
    wht128(v, sg);
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(relu2_clamped(__fmul_rn(v[j], s.out[j]), clamp), s.in[j]);
    wht128(v, sg);
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], INV_SQRT_128);
    return quant_block128(v, scale);
}

// ---------------------------------------------------------------------------------------------------------------------
// planar 10 bit expert output: per slot n_blk x 128 B low planes, n_blk x 32 B high planes, n_blk scales
// ---------------------------------------------------------------------------------------------------------------------
__host__ __device__ __forceinline__ size_t og10_slot_bytes(int L) { return (static_cast<size_t>(L >> 7) * 164u + 31u) & ~static_cast<size_t>(31); }

// One row of one N128 block of the W2 output, still in the rotated domain. Text of the upstream og10 epilogue.
__device__ __forceinline__ void og10_store_row(uint8_t* slot_base, const float (&v)[4], float wt, int n_blk, int blk, int lane) {
    const float amax   = warp_absmax(v);
    const bool has_nan = __any_sync(0xffffffffu, (v[0] != v[0]) | (v[1] != v[1]) | (v[2] != v[2]) | (v[3] != v[3]));
    const float inv    = (amax > 1e-30f) ? (511.0f / amax) : 0.0f;
    const float sc     = has_nan ? __int_as_float(0x7fc00000) : ((amax * (1.0f / 511.0f)) * wt * INV_SQRT_128);
    uint32_t u[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) u[j] = __float_as_uint(fmaf(v[j], inv, MAGIC_F32 + 512.0f)) & 0x3FFu;
    const size_t hi = static_cast<size_t>(n_blk) << 7;
    reinterpret_cast<uint32_t*>(slot_base + (static_cast<size_t>(blk) << 7))[lane] = u[0] | (u[1] << 10) | (u[2] << 20) | ((u[3] & 3u) << 30);
    (slot_base + hi + (static_cast<size_t>(blk) << 5))[lane] = static_cast<uint8_t>(u[3] >> 2);
    if (lane == 0) reinterpret_cast<float*>(slot_base + hi + (static_cast<size_t>(n_blk) << 5))[blk] = sc;
}

} // namespace afm
} // namespace nc
