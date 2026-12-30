// ArcFlash: prefill MoE turbo kernels (AF_MOE_PF_TURBO, T >= 256, SAME_BITS).
//
// Four independently toggleable bitmask components, all bit-identical to the baseline M128N128 / og10 prefill MoE path:
//   bit 1 (KLOOP):  M128N128 K-loop with W2 magic i2f (replaces 128 I2FP/kb with FADD), issue(kb+1) before decode,
//                   streamed fq3p5 decode interleaved inside nm=0 IMMAs, branchless cnt==128 fast path, and vec4 scale loads
//                   when (K/128) % 4 == 0 (all W1 layers and 24/36 W2 layers).
//   bit 2 (EPI2):   M128N128 dual-row interleaved epilogue (2 rows/warp simultaneously, hoisted sign loads, warp-uniform
//                   bounds that eliminate divergent WARPSYNC/ENDCOLLECTIVE fallback loops).
//   bit 4 (REDUCE): software-pipelined 2-way interleaved WHT og10 reducer using fmaf butterflies and branchless sign XOR,
//                   prefetching the next expert pair (k+2, k+3) while transforming (k, k+1).
//   bit 8 (SETUP):  shared-memory warp-aggregated histogram, 32-bucket descending LPT chunk ordering (keeps per-expert chunks
//                   contiguous for L2 reuse while placing tiny chunks on the final wave), warp-aggregated scatter_inv, and
//                   fmaf WHT rot_quant without the unused block-sum reduction.

#include "af_moe.cuh"
#include "moe_tiles.cuh"
#include "nc_types.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <mutex>

namespace nc {
namespace {

using namespace afm;

// ---------------------------------------------------------------------------------------------------------------------
// Bit 1: Turbo M128N128 K-loop
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ int per_block(int v, int kb) {
    asm("" : "+r"(v) : "r"(kb));
    return v;
}

template <bool FULL, int NT, int NM>
__device__ __forceinline__ void mma_block_streamed(
    float (&acc)[NT][NM][4], const uint32_t (*raw)[K128_WORDS], const uint4 (*a)[8], const float* __restrict__ asc,
    int n_act, int lane, int g, int c, int kb)
{
    const int row8 = per_block(lane & 7, kb), half = (lane >> 4) << 3, khalf = (lane >> 3) & 1;
    Frag<NT> w;

    // nm == 0 (rows 0..15): always active (chunks are non-empty). Decode each (kk, t) pair on demand and fire its IMMAs
    // immediately so weight decoding overlaps with the tensor core pipe instead of stalling ahead of the first IMMA.
    {
        int32_t d[NT][2][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            #pragma unroll
            for (int i = 0; i < 2; ++i) d[t][i][0] = d[t][i][1] = d[t][i][2] = d[t][i][3] = MAGIC_I32;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t b[4];
            ldsm_x4(b[0], b[1], b[2], b[3], &a[half + row8][((kk << 1) | khalf) ^ row8]);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint32_t* tile = raw[t] + kk * (2 * TILE_WORDS);
                decode_fq3p5(tile, g, c, w[t][kk][0], w[t][kk][1]);
                decode_fq3p5(tile + TILE_WORDS, g, c, w[t][kk][2], w[t][kk][3]);
                imma_m16n8k32(d[t][0], w[t][kk], b[0], b[1]);
                imma_m16n8k32(d[t][1], w[t][kk], b[2], b[3]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 sc = *reinterpret_cast<const float2*>(&asc[(i << 3) + (c << 1)]);
            #pragma unroll
            for (int t = 0; t < NT; ++t)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float f = __fsub_rn(__int_as_float(d[t][i][j]), MAGIC_F32);
                    acc[t][i][j] = __fmaf_rn(f, (j & 1) ? sc.y : sc.x, acc[t][i][j]);
                }
        }
    }

    // nm == 2 .. NM - 2: all weights are live in w; when FULL == true there are zero branches so ptxas schedules LDSM,
    // IMMA, FADD and FFMA across adjacent nm pairs without draining the tensor core pipe.
    #pragma unroll
    for (int nm = 2; nm < NM; nm += 2) {
        if constexpr (!FULL) {
            if (nm >= n_act) break;
        }
        int32_t d[NT][2][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            #pragma unroll
            for (int i = 0; i < 2; ++i) d[t][i][0] = d[t][i][1] = d[t][i][2] = d[t][i][3] = MAGIC_I32;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t b[4];
            ldsm_x4(b[0], b[1], b[2], b[3], &a[(nm << 3) + half + row8][((kk << 1) | khalf) ^ row8]);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                imma_m16n8k32(d[t][0], w[t][kk], b[0], b[1]);
                imma_m16n8k32(d[t][1], w[t][kk], b[2], b[3]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 sc = *reinterpret_cast<const float2*>(&asc[((nm + i) << 3) + (c << 1)]);
            #pragma unroll
            for (int t = 0; t < NT; ++t)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float f = __fsub_rn(__int_as_float(d[t][i][j]), MAGIC_F32);
                    acc[t][nm + i][j] = __fmaf_rn(f, (j & 1) ? sc.y : sc.x, acc[t][nm + i][j]);
                }
        }
    }
}

template <Rows SRC, bool FULL>
__device__ __forceinline__ void run_k_loop_m128_turbo(
    Acc<M128N128>& acc, Pipe<M128N128>& pipe,
    const uint32_t* __restrict__ a_q, const float* __restrict__ a_sc, const int32_t* __restrict__ gather_tok,
    const uint32_t* __restrict__ streams, int eid, int start, int cnt, int blk, bool evict_first, int N, int K)
{
    constexpr int M = M128N128::M, NT = M128N128::NT, NW = M128N128::NW;
    constexpr bool W1 = (SRC == Rows::TOKENS);
    constexpr int ROW_STEP = 4 * NW;
    constexpr int A_PIECES = M / ROW_STEP;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int k_tiles = K >> 4, n_kb = K >> 7;
    const bool sc_vec4 = (n_kb & 3) == 0;

    if constexpr (W1) {
        pipe.tok[tid] = (FULL || tid < cnt) ? gather_tok[start + tid] * k_tiles : 0;
    }
    if constexpr (!FULL) {
        pipe.asc[0][tid] = 0.0f;
        pipe.asc[1][tid] = 0.0f;
        if (lane < 8) {
            const int zend = (cnt + 15) & ~15;
            for (int row = cnt + wid; row < zend; row += NW) {
                pipe.a[0][row][lane] = make_uint4(0u, 0u, 0u, 0u);
                pipe.a[1][row][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    const uint64_t  policy   = evict_first_policy();
    const uint32_t* w_row    = streams + ((static_cast<int64_t>(eid) * (N >> 4) + blk * (NW * NT) + wid) * k_tiles) * TILE_WORDS;
    const uint32_t  w_stride = static_cast<uint32_t>(NW * k_tiles * TILE_WORDS);
    const int       col      = tid & 7, row0 = tid >> 3;
    const uint32_t  sc_row   = W1 ? (static_cast<uint32_t>(pipe.tok[tid]) >> 3)
                                  : static_cast<uint32_t>(start + tid) * static_cast<uint32_t>(n_kb);

    auto issue_data = [&](int kb, int st) {
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            cp_weights(pipe.raw[st][wid][t], w_row + static_cast<uint32_t>(t) * w_stride + static_cast<uint32_t>((kb << 3) * TILE_WORDS), lane, evict_first, policy);
        #pragma unroll
        for (int i = 0; i < A_PIECES; ++i) {
            const int row = row0 + ROW_STEP * i;
            if (FULL || row < cnt) {
                const uint32_t off = (W1 ? static_cast<uint32_t>(pipe.tok[row])
                                         : static_cast<uint32_t>(start + row) * static_cast<uint32_t>(k_tiles))
                                     + static_cast<uint32_t>(col + (kb << 3));
                cp16(&pipe.a[st][row][col ^ (row0 & 7)], reinterpret_cast<const uint4*>(a_q) + off);
            }
        }
        if (!sc_vec4 && (FULL || tid < cnt)) cp4(&pipe.asc[st][tid], a_sc + (sc_row + static_cast<uint32_t>(kb)));
        cp_commit();
    };

    float4 sc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (n_kb > 0) {
        issue_data(0, 0);
        if (sc_vec4 && (FULL || tid < cnt)) {
            sc4 = *reinterpret_cast<const float4*>(a_sc + sc_row);
            pipe.asc[0][tid] = sc4.x;
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t)
        #pragma unroll
        for (int nm = 0; nm < M / 8; ++nm) acc[t][nm][0] = acc[t][nm][1] = acc[t][nm][2] = acc[t][nm][3] = 0.0f;

    const int n_act = FULL ? (M / 8) : ((cnt + 7) >> 3);
    for (int kb = 0; kb < n_kb; ++kb) {
        const int st = kb & 1, nx = st ^ 1;
        cp_wait<0>();
        __syncthreads();
        if (kb + 1 < n_kb) {
            issue_data(kb + 1, nx);
            if (sc_vec4 && ((kb + 1) & 3) == 0 && (FULL || tid < cnt)) {
                sc4 = *reinterpret_cast<const float4*>(a_sc + (sc_row + static_cast<uint32_t>(kb + 1)));
            }
        }
        mma_block_streamed<FULL>(acc, pipe.raw[st][wid], pipe.a[st], pipe.asc[st], n_act, lane, g, c, kb);
        if (sc_vec4 && kb + 1 < n_kb && (FULL || tid < cnt)) {
            const int l4 = (kb + 1) & 3;
            if (l4 != 0) { sc4.x = sc4.y; sc4.y = sc4.z; sc4.z = sc4.w; }
            pipe.asc[nx][tid] = sc4.x;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Bit 2: Dual-row interleaved epilogue for M128N128
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void wht128_rows2(float (&v)[2][4], const float (&sg)[5]) {
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float a0 = __fadd_rn(v[r][0], v[r][1]), a1 = __fsub_rn(v[r][0], v[r][1]);
        const float a2 = __fadd_rn(v[r][2], v[r][3]), a3 = __fsub_rn(v[r][2], v[r][3]);
        v[r][0] = __fadd_rn(a0, a2);
        v[r][1] = __fadd_rn(a1, a3);
        v[r][2] = __fsub_rn(a0, a2);
        v[r][3] = __fsub_rn(a1, a3);
    }
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        float p[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int j = 0; j < 4; ++j) p[r][j] = __shfl_xor_sync(0xffffffffu, v[r][j], 1 << s);
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[r][j] = __fmaf_rn(v[r][j], sg[s], p[r][j]);
    }
}

__device__ __forceinline__ void warp_absmax_rows2(const float (&v)[2][4], float (&m)[2]) {
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        m[r] = fmaxf(fmaxf(fabsf(v[r][0]), fabsf(v[r][1])), fmaxf(fabsf(v[r][2]), fabsf(v[r][3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m[0] = fmaxf(m[0], __shfl_xor_sync(0xffffffffu, m[0], off));
        m[1] = fmaxf(m[1], __shfl_xor_sync(0xffffffffu, m[1], off));
    }
}

__device__ __forceinline__ void w1_epilogue_rows2(
    float (&v)[2][4], const float (&sg)[5], const W1Signs& s, float clamp, uint32_t (&packed)[2], float (&scale)[2])
{
    wht128_rows2(v, sg);
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[r][j] = __fmul_rn(relu2_clamped(__fmul_rn(v[r][j], s.out[j]), clamp), s.in[j]);
    wht128_rows2(v, sg);
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[r][j] = __fmul_rn(v[r][j], INV_SQRT_128);
    float m[2];
    warp_absmax_rows2(v, m);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float amax = fmaxf(m[r], 1e-8f);
        const float inv  = 127.0f / amax;
        scale[r] = amax * (1.0f / 127.0f);
        uint32_t u[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) u[j] = __float_as_uint(__fadd_rn(__fmul_rn(v[r][j], inv), MAGIC_F32));
        packed[r] = __byte_perm(__byte_perm(u[0], u[1], 0x0040u), __byte_perm(u[2], u[3], 0x0040u), 0x5410u);
    }
}

__device__ __forceinline__ void og10_store_rows2(
    uint8_t* sb0, uint8_t* sb1, const float (&v)[2][4], float wt0, float wt1, int n_blk, int blk, int lane)
{
    float m[2];
    warp_absmax_rows2(v, m);
    const bool nan0 = __any_sync(0xffffffffu, (v[0][0] != v[0][0]) | (v[0][1] != v[0][1]) | (v[0][2] != v[0][2]) | (v[0][3] != v[0][3]));
    const bool nan1 = __any_sync(0xffffffffu, (v[1][0] != v[1][0]) | (v[1][1] != v[1][1]) | (v[1][2] != v[1][2]) | (v[1][3] != v[1][3]));
    const float inv0 = (m[0] > 1e-30f) ? (511.0f / m[0]) : 0.0f;
    const float inv1 = (m[1] > 1e-30f) ? (511.0f / m[1]) : 0.0f;
    const float sc0  = nan0 ? __int_as_float(0x7fc00000) : ((m[0] * (1.0f / 511.0f)) * wt0 * INV_SQRT_128);
    const float sc1  = nan1 ? __int_as_float(0x7fc00000) : ((m[1] * (1.0f / 511.0f)) * wt1 * INV_SQRT_128);
    uint32_t u0[4], u1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) u0[j] = __float_as_uint(fmaf(v[0][j], inv0, MAGIC_F32 + 512.0f)) & 0x3FFu;
    #pragma unroll
    for (int j = 0; j < 4; ++j) u1[j] = __float_as_uint(fmaf(v[1][j], inv1, MAGIC_F32 + 512.0f)) & 0x3FFu;
    const size_t hi = static_cast<size_t>(n_blk) << 7;
    const size_t lo_off = static_cast<size_t>(blk) << 7;
    const size_t hi_off = hi + (static_cast<size_t>(blk) << 5);
    const size_t sc_off = hi + (static_cast<size_t>(n_blk) << 5);
    reinterpret_cast<uint32_t*>(sb0 + lo_off)[lane] = u0[0] | (u0[1] << 10) | (u0[2] << 20) | ((u0[3] & 3u) << 30);
    reinterpret_cast<uint32_t*>(sb1 + lo_off)[lane] = u1[0] | (u1[1] << 10) | (u1[2] << 20) | ((u1[3] & 3u) << 30);
    (sb0 + hi_off)[lane] = static_cast<uint8_t>(u0[3] >> 2);
    (sb1 + hi_off)[lane] = static_cast<uint8_t>(u1[3] >> 2);
    if (lane == 0) {
        reinterpret_cast<float*>(sb0 + sc_off)[blk] = sc0;
        reinterpret_cast<float*>(sb1 + sc_off)[blk] = sc1;
    }
}

template <class BlockFn, class PairFn, class RowFn>
__device__ __forceinline__ void run_epilogue_m128_epi2(
    const Acc<M128N128>& acc, const float* __restrict__ srow, int eid, int cnt, int blk, int N,
    BlockFn&& block_fn, PairFn&& pair_fn, RowFn&& row_fn)
{
    extern __shared__ uint8_t smem_raw[];
    float (*z)[132] = reinterpret_cast<float (*)[132]>(smem_raw);
    constexpr int NW = M128N128::NW, NM = M128N128::M / 8, TPB = M128N128::NT;
    constexpr int PASS_NM = Z_ROWS / 8;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int n_act = (cnt + 7) >> 3;
    const int nb = blk;

    // Preload row scales and per-N128 block context once for both 64-row passes.
    float2 sr[TPB];
    #pragma unroll
    for (int q = 0; q < TPB; ++q) {
        const int n0 = ((wid + NW * q) << 4) + (g << 1);
        sr[q] = *reinterpret_cast<const float2*>(srow + (static_cast<int64_t>(eid) * N + (nb << 7) + n0));
    }
    auto ctx = block_fn(nb, lane);
    const int wid_u = __shfl_sync(0xffffffffu, wid, 0);

    #pragma unroll
    for (int p = 0; p < NM; p += PASS_NM) {
        const int row_base = p << 3;
        if (row_base >= cnt) break;
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < TPB; ++q) {
            const int n0 = ((wid + NW * q) << 4) + (g << 1);
            const float (&ac)[NM][4] = acc[q];
            #pragma unroll
            for (int i = 0; i < PASS_NM; ++i) {
                if (p + i >= n_act) break;
                const int m0 = (i << 3) + (c << 1);
                *reinterpret_cast<float2*>(&z[m0][n0])     = make_float2(ac[p + i][0] * sr[q].x, ac[p + i][2] * sr[q].y);
                *reinterpret_cast<float2*>(&z[m0 + 1][n0]) = make_float2(ac[p + i][1] * sr[q].x, ac[p + i][3] * sr[q].y);
            }
        }
        __syncthreads();
        const int r_end = __shfl_sync(0xffffffffu, min(Z_ROWS, cnt - row_base), 0);
        int row = wid_u;
        for (; row + NW < r_end; row += 2 * NW) {
            const float4 q0 = *reinterpret_cast<const float4*>(&z[row][lane << 2]);
            const float4 q1 = *reinterpret_cast<const float4*>(&z[row + NW][lane << 2]);
            float v[2][4] = {{q0.x, q0.y, q0.z, q0.w}, {q1.x, q1.y, q1.z, q1.w}};
            pair_fn(ctx, v, row_base + row, row_base + row + NW, nb, lane);
        }
        if (row < r_end) {
            const float4 q0 = *reinterpret_cast<const float4*>(&z[row][lane << 2]);
            float v[4] = {q0.x, q0.y, q0.z, q0.w};
            row_fn(ctx, v, row_base + row, nb, lane);
        }
    }
}

template <bool KLOOP, bool EPI2>
__global__ void __launch_bounds__(M128N128::NW * 32, M128N128::CTAS) af_moe_w1_m128_turbo_kernel(
    const uint32_t* __restrict__ x_q, const float* __restrict__ x_sc, const int32_t* __restrict__ gather_tok,
    const AfMoeChunk* __restrict__ chunks, const int32_t* __restrict__ num_chunks,
    const uint32_t* __restrict__ w1_streams, const float* __restrict__ w1_srow,
    const uint32_t* __restrict__ w1_sign_out, const uint32_t* __restrict__ w2_sign_in,
    uint32_t* __restrict__ inter_q, float* __restrict__ inter_sc,
    int H, int L, float clamp_scale, int l2_mode)
{
    const int ch = blockIdx.y;
    if (ch >= num_chunks[0]) return;
    const AfMoeChunk cm = chunks[ch];
    const bool evict_first = (l2_mode == 0) || ((cm.pad & (l2_mode == 3 ? 2 : 1)) != 0);
    extern __shared__ uint8_t smem_raw[];
    Acc<M128N128> acc;
    if constexpr (KLOOP) {
        if (cm.count == M128N128::M) {
            run_k_loop_m128_turbo<Rows::TOKENS, true>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
                x_q, x_sc, gather_tok, w1_streams, cm.expert_id, cm.start, cm.count, blockIdx.x, evict_first, H, L);
        } else {
            run_k_loop_m128_turbo<Rows::TOKENS, false>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
                x_q, x_sc, gather_tok, w1_streams, cm.expert_id, cm.start, cm.count, blockIdx.x, evict_first, H, L);
        }
    } else {
        run_k_loop<M128N128, Rows::TOKENS, true>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
            x_q, x_sc, gather_tok, w1_streams, cm.expert_id, cm.start, cm.count, blockIdx.x, evict_first, H, L);
    }

    float sg[5];
    wht_signs(sg, threadIdx.x & 31);
    const int2 es = reload_chunk(&chunks[ch]);
    auto mk_signs = [&](int nb, int lane) {
        const int word = es.x * (H >> 5) + (nb << 2) + (lane >> 3);
        W1Signs s;
        w1_signs(s, w1_sign_out[word], w2_sign_in[word], (lane & 7) << 2);
        return s;
    };
    auto one_row = [&](const W1Signs& s, float (&v)[4], int row, int nb, int lane) {
        const int64_t slot = static_cast<int64_t>(es.y) + row;
        float scale;
        const uint32_t packed = w1_epilogue_row(v, sg, s, clamp_scale, scale);
        inter_q[slot * (H >> 2) + (nb << 5) + lane] = packed;
        if (lane == 0) inter_sc[slot * (H >> 7) + nb] = scale;
    };
    if constexpr (EPI2) {
        run_epilogue_m128_epi2(acc, w1_srow, es.x, cm.count, blockIdx.x, H, mk_signs,
            [&](const W1Signs& s, float (&v)[2][4], int row0, int row1, int nb, int lane) {
                uint32_t packed[2];
                float scale[2];
                w1_epilogue_rows2(v, sg, s, clamp_scale, packed, scale);
                const int64_t s0 = static_cast<int64_t>(es.y) + row0;
                const int64_t s1 = static_cast<int64_t>(es.y) + row1;
                inter_q[s0 * (H >> 2) + (nb << 5) + lane] = packed[0];
                inter_q[s1 * (H >> 2) + (nb << 5) + lane] = packed[1];
                if (lane == 0) {
                    inter_sc[s0 * (H >> 7) + nb] = scale[0];
                    inter_sc[s1 * (H >> 7) + nb] = scale[1];
                }
            },
            one_row);
    } else {
        run_epilogue<M128N128>(acc, w1_srow, es.x, cm.count, blockIdx.x, H, mk_signs, one_row);
    }
}

template <bool KLOOP, bool EPI2>
__global__ void __launch_bounds__(M128N128::NW * 32, M128N128::CTAS) af_moe_w2_og10_m128_turbo_kernel(
    const uint32_t* __restrict__ inter_q, const float* __restrict__ inter_sc,
    const AfMoeChunk* __restrict__ chunks, const int32_t* __restrict__ num_chunks, const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams, const float* __restrict__ w2_srow, uint8_t* __restrict__ og10,
    int H, int L, int l2_mode)
{
    const int ch = blockIdx.y;
    if (ch >= num_chunks[0]) return;
    const AfMoeChunk cm = chunks[ch];
    const bool evict_first = (l2_mode == 0) || ((cm.pad & (l2_mode == 2 ? 1 : 2)) != 0);
    extern __shared__ uint8_t smem_raw[];
    Acc<M128N128> acc;
    if constexpr (KLOOP) {
        if (cm.count == M128N128::M) {
            run_k_loop_m128_turbo<Rows::SLOTS, true>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
                inter_q, inter_sc, nullptr, w2_streams, cm.expert_id, cm.start, cm.count, blockIdx.x, evict_first, L, H);
        } else {
            run_k_loop_m128_turbo<Rows::SLOTS, false>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
                inter_q, inter_sc, nullptr, w2_streams, cm.expert_id, cm.start, cm.count, blockIdx.x, evict_first, L, H);
        }
    } else {
        run_k_loop<M128N128, Rows::SLOTS, false>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
            inter_q, inter_sc, nullptr, w2_streams, cm.expert_id, cm.start, cm.count, blockIdx.x, evict_first, L, H);
    }

    const int2 es = reload_chunk(&chunks[ch]);
    const size_t slot_b = og10_slot_bytes(L);
    auto one_row = [&](int, float (&v)[4], int row, int nb, int lane) {
        const int64_t slot = static_cast<int64_t>(es.y) + row;
        og10_store_row(og10 + slot * slot_b, v, gather_wt[slot], L >> 7, nb, lane);
    };
    if constexpr (EPI2) {
        run_epilogue_m128_epi2(acc, w2_srow, es.x, cm.count, blockIdx.x, L,
            [&](int, int) { return 0; },
            [&](int, float (&v)[2][4], int row0, int row1, int nb, int lane) {
                const int64_t s0 = static_cast<int64_t>(es.y) + row0;
                const int64_t s1 = static_cast<int64_t>(es.y) + row1;
                const float wt0 = gather_wt[s0];
                const float wt1 = gather_wt[s1];
                og10_store_rows2(og10 + s0 * slot_b, og10 + s1 * slot_b, v, wt0, wt1, L >> 7, nb, lane);
            },
            one_row);
    } else {
        run_epilogue<M128N128>(acc, w2_srow, es.x, cm.count, blockIdx.x, L,
            [&](int, int) { return 0; }, one_row);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Bit 4: Software-pipelined 2-way WHT og10 reducer
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t ld_cs_u32_pf(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void apply_signs4_xor(float (&v)[4], uint32_t sw, int bit0) {
    const uint32_t b = sw >> bit0;
    v[0] = __uint_as_float(__float_as_uint(v[0]) ^ ((b & 1u) << 31));
    v[1] = __uint_as_float(__float_as_uint(v[1]) ^ ((b & 2u) << 30));
    v[2] = __uint_as_float(__float_as_uint(v[2]) ^ ((b & 4u) << 29));
    v[3] = __uint_as_float(__float_as_uint(v[3]) ^ ((b & 8u) << 28));
}

__global__ void __launch_bounds__(1024, 1) af_moe_reduce_og10_persist_turbo_kernel(
    const uint8_t* __restrict__ o_grouped_og10,
    const int32_t* __restrict__ tok_to_slot,
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ w2_sign_out,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int L)
{
    constexpr int WARPS = 32;
    const int warp_id     = __shfl_sync(0xffffffffu, threadIdx.x >> 5, 0);
    const int lane        = threadIdx.x & 31;
    const int n_blks      = L >> 7;
    const size_t slot_b   = og10_slot_bytes(L);
    const int sign_stride = L >> 5;
    const int bit0        = (lane & 7) << 2;
    const size_t hi_plane = static_cast<size_t>(n_blks) << 7;
    const size_t sc_plane = hi_plane + (static_cast<size_t>(n_blks) << 5);
    const int stride_tok  = static_cast<int>(gridDim.x) * WARPS;

    float sg[5];
    wht_signs(sg, lane);

    for (int tok = static_cast<int>(blockIdx.x) * WARPS + warp_id; tok < T; tok += stride_tok) {
        const int32_t my_slot = (lane < 10) ? tok_to_slot[static_cast<int64_t>(tok) * 10 + lane] : 0;
        const int32_t my_eid  = (lane < 10) ? topk_ids[static_cast<int64_t>(tok) * 10 + lane] : 0;

        for (int blk = 0; blk < n_blks; ++blk) {
            const size_t lo_off = (static_cast<size_t>(blk) << 7) + (static_cast<size_t>(lane) << 2);
            const size_t hi_off = hi_plane + (static_cast<size_t>(blk) << 5) + static_cast<size_t>(lane);
            const size_t sc_off = sc_plane + (static_cast<size_t>(blk) << 2);
            const int sign_off  = (blk << 2) + (lane >> 3);

            auto fetch_pair = [&](int k, uint32_t& lo0, uint8_t& hi0, float& sc0, uint32_t& sw0,
                                  uint32_t& lo1, uint8_t& hi1, float& sc1, uint32_t& sw1) {
                const int32_t sl0 = __shfl_sync(0xffffffffu, my_slot, k);
                const int32_t sl1 = __shfl_sync(0xffffffffu, my_slot, k + 1);
                const int32_t e0  = __shfl_sync(0xffffffffu, my_eid,  k);
                const int32_t e1  = __shfl_sync(0xffffffffu, my_eid,  k + 1);
                const uint8_t* sb0 = o_grouped_og10 + static_cast<int64_t>(sl0) * slot_b;
                const uint8_t* sb1 = o_grouped_og10 + static_cast<int64_t>(sl1) * slot_b;
                lo0 = ld_cs_u32_pf(reinterpret_cast<const uint32_t*>(sb0 + lo_off));
                hi0 = sb0[hi_off];
                sc0 = *reinterpret_cast<const float*>(sb0 + sc_off);
                sw0 = w2_sign_out[static_cast<int64_t>(e0) * sign_stride + sign_off];
                lo1 = ld_cs_u32_pf(reinterpret_cast<const uint32_t*>(sb1 + lo_off));
                hi1 = sb1[hi_off];
                sc1 = *reinterpret_cast<const float*>(sb1 + sc_off);
                sw1 = w2_sign_out[static_cast<int64_t>(e1) * sign_stride + sign_off];
            };

            uint32_t lo0, lo1, sw0, sw1;
            uint8_t  hi0, hi1;
            float    sc0, sc1;
            fetch_pair(0, lo0, hi0, sc0, sw0, lo1, hi1, sc1, sw1);

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll 1
            for (int k = 0; k < 10; k += 2) {
                uint32_t n_lo0 = 0, n_lo1 = 0, n_sw0 = 0, n_sw1 = 0;
                uint8_t  n_hi0 = 0, n_hi1 = 0;
                float    n_sc0 = 0.0f, n_sc1 = 0.0f;
                if (k + 2 < 10) fetch_pair(k + 2, n_lo0, n_hi0, n_sc0, n_sw0, n_lo1, n_hi1, n_sc1, n_sw1);

                float v[2][4];
                v[0][0] = __fsub_rn(__uint_as_float(0x4B000000u | (lo0 & 0x3FFu)), 8389120.0f);
                v[0][1] = __fsub_rn(__uint_as_float(0x4B000000u | ((lo0 >> 10) & 0x3FFu)), 8389120.0f);
                v[0][2] = __fsub_rn(__uint_as_float(0x4B000000u | ((lo0 >> 20) & 0x3FFu)), 8389120.0f);
                v[0][3] = __fsub_rn(__uint_as_float(0x4B000000u | ((lo0 >> 30) | (static_cast<uint32_t>(hi0) << 2))), 8389120.0f);

                v[1][0] = __fsub_rn(__uint_as_float(0x4B000000u | (lo1 & 0x3FFu)), 8389120.0f);
                v[1][1] = __fsub_rn(__uint_as_float(0x4B000000u | ((lo1 >> 10) & 0x3FFu)), 8389120.0f);
                v[1][2] = __fsub_rn(__uint_as_float(0x4B000000u | ((lo1 >> 20) & 0x3FFu)), 8389120.0f);
                v[1][3] = __fsub_rn(__uint_as_float(0x4B000000u | ((lo1 >> 30) | (static_cast<uint32_t>(hi1) << 2))), 8389120.0f);

                wht128_rows2(v, sg);
                apply_signs4_xor(v[0], sw0, bit0);
                apply_signs4_xor(v[1], sw1, bit0);

                s0 = fmaf(v[0][0], sc0, s0);
                s1 = fmaf(v[0][1], sc0, s1);
                s2 = fmaf(v[0][2], sc0, s2);
                s3 = fmaf(v[0][3], sc0, s3);

                s0 = fmaf(v[1][0], sc1, s0);
                s1 = fmaf(v[1][1], sc1, s1);
                s2 = fmaf(v[1][2], sc1, s2);
                s3 = fmaf(v[1][3], sc1, s3);

                lo0 = n_lo0; hi0 = n_hi0; sc0 = n_sc0; sw0 = n_sw0;
                lo1 = n_lo1; hi1 = n_hi1; sc1 = n_sc1; sw1 = n_sw1;
            }

            const __nv_bfloat162 r01 = __floats2bfloat162_rn(s0, s1);
            const __nv_bfloat162 r23 = __floats2bfloat162_rn(s2, s3);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&r01);
            u.y = *reinterpret_cast<const uint32_t*>(&r23);
            *reinterpret_cast<uint2*>(out_bf16 + static_cast<int64_t>(tok) * L + (blk << 7) + (lane << 2)) = u;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Bit 8: Fast rot_quant, shared-memory warp-aggregated hist, LPT chunk ordering, warp-aggregated scatter_inv
// ---------------------------------------------------------------------------------------------------------------------
__global__ void af_moe_rot_quant_a8_batch_turbo_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ sign_in,
    uint32_t* __restrict__ A_q,
    float* __restrict__ A_scale,
    int K)
{
    const int warp_id = __shfl_sync(0xffffffffu, threadIdx.x >> 5, 0);
    const int lane    = threadIdx.x & 31;
    const int blk     = blockIdx.x * 4 + warp_id;
    const int n_blks  = K >> 7;
    if (blk >= n_blks) return;
    const int m = blockIdx.y;

    const int base = (blk << 7) + (lane << 2);
    const uint2 raw = *reinterpret_cast<const uint2*>(X + static_cast<int64_t>(m) * K + base);
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float v[4] = {f01.x, f01.y, f23.x, f23.y};
    if (sign_in != nullptr) {
        const uint32_t sw = sign_in[(blk << 2) + (lane >> 3)];
        apply_signs4_xor(v, sw, (lane & 7) << 2);
    }
    float sg[5];
    wht_signs(sg, lane);
    wht128(v, sg);
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], INV_SQRT_128);

    const float amax = fmaxf(warp_absmax(v), 1e-8f);
    const float inv  = 127.0f / amax;
    const float sc   = amax * (1.0f / 127.0f);
    uint32_t u[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) u[j] = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(__fmul_rn(v[j], inv)))));
    const uint32_t packed = __byte_perm(__byte_perm(u[0], u[1], 0x0040u), __byte_perm(u[2], u[3], 0x0040u), 0x5410u);
    A_q[static_cast<int64_t>(m) * (K >> 2) + (blk << 5) + lane] = packed;
    if (lane == 0) A_scale[static_cast<int64_t>(m) * n_blks + blk] = sc;
}

__global__ void af_moe_hist_turbo_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ exp_counts,
    int total_slots)
{
    __shared__ int32_t s_cnt[512];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    s_cnt[tid] = 0;
    s_cnt[tid + 256] = 0;
    __syncthreads();

    const int stride = static_cast<int>(gridDim.x) * 256;
    const int n_aligned = (total_slots + 31) & ~31;
    for (int i = static_cast<int>(blockIdx.x) * 256 + tid; i < n_aligned; i += stride) {
        const int e = (i < total_slots) ? topk_ids[i] : -1;
        const bool ok = (e >= 0 && e < 512);
        const uint32_t act = __ballot_sync(0xffffffffu, ok);
        if (ok) {
            const uint32_t same = __match_any_sync(act, e);
            if (lane == __ffs(same) - 1) atomicAdd(&s_cnt[e], __popc(same));
        }
    }
    __syncthreads();

    const int c0 = s_cnt[tid];
    const int c1 = s_cnt[tid + 256];
    if (c0 > 0) atomicAdd(&exp_counts[tid], c0);
    if (c1 > 0) atomicAdd(&exp_counts[tid + 256], c1);
}

template <int CH_SH>
__global__ void af_moe_prefix_chunks_lpt_kernel(
    const int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_cursor,
    AfMoeChunk* __restrict__ chunks,
    int32_t* __restrict__ num_chunks_out,
    int num_experts,
    int max_chunks)
{
    __shared__ int32_t s_warp_tot[8];
    __shared__ int32_t s_bch[32];
    __shared__ int32_t s_boff[32];

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    if (tid < 32) s_bch[tid] = 0;

    const int e0 = (wid << 6) + (lane << 1);
    const int c0 = (e0 < num_experts)     ? exp_counts[e0]     : 0;
    const int c1 = (e0 + 1 < num_experts) ? exp_counts[e0 + 1] : 0;
    const int n0 = (c0 > 0) ? ((c0 + (1 << CH_SH) - 1) >> CH_SH) : 0;
    const int n1 = (c1 > 0) ? ((c1 + (1 << CH_SH) - 1) >> CH_SH) : 0;

    int sc_c = c0 + c1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int uc = __shfl_up_sync(0xffffffffu, sc_c, off);
        if (lane >= off) sc_c += uc;
    }
    if (lane == 31) s_warp_tot[wid] = sc_c;
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int wc = s_warp_tot[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int uc = __shfl_up_sync(0xFFu, wc, off);
            if (lane >= off) wc += uc;
        }
        s_warp_tot[lane] = wc;
    }
    __syncthreads();

    const int wb_c = (wid > 0) ? s_warp_tot[wid - 1] : 0;
    const int off0 = wb_c + sc_c - (c0 + c1);
    const int off1 = off0 + c0;

    // 32 descending size buckets (granularity = CHUNK_M / 4, e.g. 32 rows for CH_SH=7):
    // bucket 0 = heaviest experts, bucket 31 = smallest tail experts (1..31 rows).
    constexpr int BSH = CH_SH - 2;
    const int b0 = 31 - min(31, c0 >> BSH);
    const int b1 = 31 - min(31, c1 >> BSH);
    int loc0 = 0, loc1 = 0;
    if (n0 > 0) loc0 = atomicAdd(&s_bch[b0], n0);
    if (n1 > 0) loc1 = atomicAdd(&s_bch[b1], n1);
    __syncthreads();

    if (wid == 0) {
        const int bc = s_bch[lane];
        int ps = bc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, ps, off);
            if (lane >= off) ps += u;
        }
        s_boff[lane] = ps - bc;
        if (lane == 31) *num_chunks_out = min(ps, max_chunks);
    }
    __syncthreads();

    if (e0 < num_experts) {
        exp_offsets[e0] = off0;
        exp_cursor[e0]  = off0;
        if (n0 > 0) {
            const int base = s_boff[b0] + loc0;
            for (int j = 0; j < n0; ++j) {
                const int idx = base + j;
                if (idx < max_chunks) {
                    chunks[idx] = AfMoeChunk{e0, off0 + (j << CH_SH), min(1 << CH_SH, c0 - (j << CH_SH)),
                                             ((j + 1 == n0) ? 1 : 0) | ((n0 == 1) ? 2 : 0)};
                }
            }
        }
    }
    if (e0 + 1 < num_experts) {
        exp_offsets[e0 + 1] = off1;
        exp_cursor[e0 + 1]  = off1;
        if (n1 > 0) {
            const int base = s_boff[b1] + loc1;
            for (int j = 0; j < n1; ++j) {
                const int idx = base + j;
                if (idx < max_chunks) {
                    chunks[idx] = AfMoeChunk{e0 + 1, off1 + (j << CH_SH), min(1 << CH_SH, c1 - (j << CH_SH)),
                                             ((j + 1 == n1) ? 1 : 0) | ((n1 == 1) ? 2 : 0)};
                }
            }
        }
    }
}

__global__ void af_moe_scatter_inv_turbo_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ exp_cursor,
    int32_t* __restrict__ gather_tok,
    float* __restrict__ gather_wt,
    int32_t* __restrict__ tok_to_slot,
    int total_slots,
    int top_k)
{
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool valid = (i < total_slots);
    const uint32_t act = __ballot_sync(0xffffffffu, valid);
    if (!valid) return;

    const int e = topk_ids[i];
    const uint32_t same = __match_any_sync(act, e);
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(same) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(&exp_cursor[e], __popc(same));
    base = __shfl_sync(same, base, leader);
    const int dst = base + __popc(same & ((1u << lane) - 1u));
    gather_tok[dst] = i / top_k;
    gather_wt[dst]  = topk_weights[i];
    if (tok_to_slot != nullptr) tok_to_slot[i] = dst;
}

template <class F>
void set_smem_turbo(F* kernel, size_t bytes) {
    NC_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
}

template <bool KLOOP, bool EPI2>
void launch_w1_turbo(const AfMoeArgs& a, cudaStream_t stream) {
    static std::once_flag once;
    std::call_once(once, [] { set_smem_turbo(af_moe_w1_m128_turbo_kernel<KLOOP, EPI2>, sizeof(Pipe<M128N128>)); });
    const dim3 grid(a.H / (M128N128::NW * M128N128::NT * 16), a.grid_chunks);
    af_moe_w1_m128_turbo_kernel<KLOOP, EPI2><<<grid, M128N128::NW * 32, sizeof(Pipe<M128N128>), stream>>>(
        a.x_q, a.x_sc, a.gather_tok, a.chunks, a.num_chunks, a.w1_streams, a.w1_srow, a.w1_sign_out, a.w2_sign_in,
        a.inter_q, a.inter_sc, a.H, a.L, a.clamp_scale, a.l2_mode);
}

template <bool KLOOP, bool EPI2>
void launch_w2_turbo(const AfMoeArgs& a, cudaStream_t stream) {
    static std::once_flag once;
    std::call_once(once, [] { set_smem_turbo(af_moe_w2_og10_m128_turbo_kernel<KLOOP, EPI2>, sizeof(Pipe<M128N128>)); });
    const dim3 grid(a.L / (M128N128::NW * M128N128::NT * 16), a.grid_chunks);
    af_moe_w2_og10_m128_turbo_kernel<KLOOP, EPI2><<<grid, M128N128::NW * 32, sizeof(Pipe<M128N128>), stream>>>(
        a.inter_q, a.inter_sc, a.chunks, a.num_chunks, a.gather_wt, a.w2_streams, a.w2_srow, a.og10, a.H, a.L, a.l2_mode);
}

} // namespace

void af_launch_moe_w1_m128_turbo(const AfMoeArgs& a, int flags, cudaStream_t stream) {
    const int f = flags & 3;
    if (f == 3)      launch_w1_turbo<true, true>(a, stream);
    else if (f == 1) launch_w1_turbo<true, false>(a, stream);
    else if (f == 2) launch_w1_turbo<false, true>(a, stream);
    else             af_launch_moe_w1_m128(a, 1, stream);
}

void af_launch_moe_w2_og10_m128_turbo(const AfMoeArgs& a, int flags, cudaStream_t stream) {
    const int f = flags & 3;
    if (f == 3)      launch_w2_turbo<true, true>(a, stream);
    else if (f == 1) launch_w2_turbo<true, false>(a, stream);
    else if (f == 2) launch_w2_turbo<false, true>(a, stream);
    else             af_launch_moe_w2_og10_m128(a, 1, stream);
}

void af_launch_moe_reduce_og10_turbo(
    const uint8_t* og10_buf, const int32_t* tok_to_slot, const int32_t* topk_ids,
    const uint32_t* w2_sign_out, void* out_bf16, int T, int L, int persist_grid, cudaStream_t stream)
{
    if (T <= 0) return;
    const int max_grid = (T + 31) / 32;
    const int grid = persist_grid > 0 ? std::max(1, std::min(persist_grid, max_grid)) : std::max(1, std::min(48, max_grid));
    af_moe_reduce_og10_persist_turbo_kernel<<<grid, 1024, 0, stream>>>(
        og10_buf, tok_to_slot, topk_ids, w2_sign_out, static_cast<__nv_bfloat16*>(out_bf16), T, L);
}

void af_launch_moe_rot_quant_a8_turbo(
    const void* x_bf16, const uint32_t* sign_in, uint32_t* a_q, float* a_sc, int T, int L, cudaStream_t stream)
{
    const dim3 g(((L >> 7) + 3) / 4, T);
    af_moe_rot_quant_a8_batch_turbo_kernel<<<g, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), sign_in, a_q, a_sc, L);
}

void af_launch_moe_hist_turbo(const int32_t* topk_ids, int32_t* exp_counts, int total_slots, cudaStream_t stream) {
    const int grid = std::max(1, std::min(64, (total_slots + 255) / 256));
    af_moe_hist_turbo_kernel<<<grid, 256, 0, stream>>>(topk_ids, exp_counts, total_slots);
}

void af_launch_moe_prefix_chunks_lpt(
    const int32_t* exp_counts, int32_t* exp_offsets, int32_t* exp_cursor,
    AfMoeChunk* chunks, int32_t* num_chunks_out, int num_experts, int chunk_shift, int max_chunks, cudaStream_t stream)
{
    if (chunk_shift == 6) {
        af_moe_prefix_chunks_lpt_kernel<6><<<1, 256, 0, stream>>>(
            exp_counts, exp_offsets, exp_cursor, chunks, num_chunks_out, num_experts, max_chunks);
    } else {
        af_moe_prefix_chunks_lpt_kernel<7><<<1, 256, 0, stream>>>(
            exp_counts, exp_offsets, exp_cursor, chunks, num_chunks_out, num_experts, max_chunks);
    }
}

void af_launch_moe_scatter_inv_turbo(
    const int32_t* topk_ids, const float* topk_weights, int32_t* exp_cursor,
    int32_t* gather_tok, float* gather_wt, int32_t* tok_to_slot, int total_slots, int top_k, cudaStream_t stream)
{
    af_moe_scatter_inv_turbo_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
        topk_ids, topk_weights, exp_cursor, gather_tok, gather_wt, tok_to_slot, total_slots, top_k);
}

namespace {

template <bool KLOOP, bool EPI2>
__global__ void __launch_bounds__(M128N128::NW * 32, M128N128::CTAS) af_moe_w1_m128_turbo_wave_kernel(
    const uint32_t* __restrict__ x_q, const float* __restrict__ x_sc, const int32_t* __restrict__ gather_tok,
    const AfMoeChunk* __restrict__ chunks, const int32_t* __restrict__ num_chunks, int ch0,
    const uint32_t* __restrict__ w1_streams, const float* __restrict__ w1_srow,
    const uint32_t* __restrict__ w1_sign_out, const uint32_t* __restrict__ w2_sign_in,
    uint32_t* __restrict__ inter_q, float* __restrict__ inter_sc,
    int H, int L, float clamp_scale, int l2_mode)
{
    const int bi = static_cast<int>(blockIdx.y);
    if (ch0 + bi >= num_chunks[0]) return;
    const AfMoeChunk cm = chunks[bi];
    const bool evict_first = (l2_mode == 0) || ((cm.pad & (l2_mode == 3 ? 2 : 1)) != 0);
    extern __shared__ uint8_t smem_raw[];
    Acc<M128N128> acc;
    if constexpr (KLOOP) {
        if (cm.count == M128N128::M) {
            run_k_loop_m128_turbo<Rows::TOKENS, true>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
                x_q, x_sc, gather_tok, w1_streams, cm.expert_id, cm.start, cm.count, blockIdx.x, evict_first, H, L);
        } else {
            run_k_loop_m128_turbo<Rows::TOKENS, false>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
                x_q, x_sc, gather_tok, w1_streams, cm.expert_id, cm.start, cm.count, blockIdx.x, evict_first, H, L);
        }
    } else {
        run_k_loop<M128N128, Rows::TOKENS, true>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
            x_q, x_sc, gather_tok, w1_streams, cm.expert_id, cm.start, cm.count, blockIdx.x, evict_first, H, L);
    }

    float sg[5];
    wht_signs(sg, threadIdx.x & 31);
    const int2 es = reload_chunk(&chunks[blockIdx.y]);
    const int64_t wave_base = static_cast<int64_t>(blockIdx.y) * M128N128::M;
    auto mk_signs = [&](int nb, int lane) {
        const int word = es.x * (H >> 5) + (nb << 2) + (lane >> 3);
        W1Signs s;
        w1_signs(s, w1_sign_out[word], w2_sign_in[word], (lane & 7) << 2);
        return s;
    };
    auto one_row = [&](const W1Signs& s, float (&v)[4], int row, int nb, int lane) {
        const int64_t slot = wave_base + row;
        float scale;
        const uint32_t packed = w1_epilogue_row(v, sg, s, clamp_scale, scale);
        inter_q[slot * (H >> 2) + (nb << 5) + lane] = packed;
        if (lane == 0) inter_sc[slot * (H >> 7) + nb] = scale;
    };
    if constexpr (EPI2) {
        run_epilogue_m128_epi2(acc, w1_srow, es.x, cm.count, blockIdx.x, H, mk_signs,
            [&](const W1Signs& s, float (&v)[2][4], int row0, int row1, int nb, int lane) {
                uint32_t packed[2];
                float scale[2];
                w1_epilogue_rows2(v, sg, s, clamp_scale, packed, scale);
                const int64_t s0 = wave_base + row0;
                const int64_t s1 = wave_base + row1;
                inter_q[s0 * (H >> 2) + (nb << 5) + lane] = packed[0];
                inter_q[s1 * (H >> 2) + (nb << 5) + lane] = packed[1];
                if (lane == 0) {
                    inter_sc[s0 * (H >> 7) + nb] = scale[0];
                    inter_sc[s1 * (H >> 7) + nb] = scale[1];
                }
            },
            one_row);
    } else {
        run_epilogue<M128N128>(acc, w1_srow, es.x, cm.count, blockIdx.x, H, mk_signs, one_row);
    }
}

template <bool KLOOP, bool EPI2>
__global__ void __launch_bounds__(M128N128::NW * 32, M128N128::CTAS) af_moe_w2_og10_m128_turbo_wave_kernel(
    const uint32_t* __restrict__ inter_q, const float* __restrict__ inter_sc,
    const AfMoeChunk* __restrict__ chunks, const int32_t* __restrict__ num_chunks, int ch0,
    const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams, const float* __restrict__ w2_srow, uint8_t* __restrict__ og10,
    int H, int L, int l2_mode)
{
    const int bi = static_cast<int>(blockIdx.y);
    if (ch0 + bi >= num_chunks[0]) return;
    const AfMoeChunk cm = chunks[bi];
    const bool evict_first = (l2_mode == 0) || ((cm.pad & (l2_mode == 2 ? 1 : 2)) != 0);
    const int wave_start = bi * M128N128::M;
    extern __shared__ uint8_t smem_raw[];
    Acc<M128N128> acc;
    if constexpr (KLOOP) {
        if (cm.count == M128N128::M) {
            run_k_loop_m128_turbo<Rows::SLOTS, true>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
                inter_q, inter_sc, nullptr, w2_streams, cm.expert_id, wave_start, cm.count, blockIdx.x, evict_first, L, H);
        } else {
            run_k_loop_m128_turbo<Rows::SLOTS, false>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
                inter_q, inter_sc, nullptr, w2_streams, cm.expert_id, wave_start, cm.count, blockIdx.x, evict_first, L, H);
        }
    } else {
        run_k_loop<M128N128, Rows::SLOTS, false>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
            inter_q, inter_sc, nullptr, w2_streams, cm.expert_id, wave_start, cm.count, blockIdx.x, evict_first, L, H);
    }

    const int2 es = reload_chunk(&chunks[blockIdx.y]);
    const size_t slot_b = og10_slot_bytes(L);
    auto one_row = [&](int, float (&v)[4], int row, int nb, int lane) {
        const int64_t slot = static_cast<int64_t>(es.y) + row;
        og10_store_row(og10 + slot * slot_b, v, gather_wt[slot], L >> 7, nb, lane);
    };
    if constexpr (EPI2) {
        run_epilogue_m128_epi2(acc, w2_srow, es.x, cm.count, blockIdx.x, L,
            [&](int, int) { return 0; },
            [&](int, float (&v)[2][4], int row0, int row1, int nb, int lane) {
                const int64_t s0 = static_cast<int64_t>(es.y) + row0;
                const int64_t s1 = static_cast<int64_t>(es.y) + row1;
                const float wt0 = gather_wt[s0];
                const float wt1 = gather_wt[s1];
                og10_store_rows2(og10 + s0 * slot_b, og10 + s1 * slot_b, v, wt0, wt1, L >> 7, nb, lane);
            },
            one_row);
    } else {
        run_epilogue<M128N128>(acc, w2_srow, es.x, cm.count, blockIdx.x, L,
            [&](int, int) { return 0; }, one_row);
    }
}

template <bool KLOOP, bool EPI2>
void launch_w1_turbo_wave(const AfMoeArgs& a, int ch0, cudaStream_t stream) {
    static std::once_flag once;
    std::call_once(once, [] { set_smem_turbo(af_moe_w1_m128_turbo_wave_kernel<KLOOP, EPI2>, sizeof(Pipe<M128N128>)); });
    const dim3 grid(a.H / (M128N128::NW * M128N128::NT * 16), a.grid_chunks);
    af_moe_w1_m128_turbo_wave_kernel<KLOOP, EPI2><<<grid, M128N128::NW * 32, sizeof(Pipe<M128N128>), stream>>>(
        a.x_q, a.x_sc, a.gather_tok, a.chunks, a.num_chunks, ch0, a.w1_streams, a.w1_srow, a.w1_sign_out, a.w2_sign_in,
        a.inter_q, a.inter_sc, a.H, a.L, a.clamp_scale, a.l2_mode);
}

template <bool KLOOP, bool EPI2>
void launch_w2_turbo_wave(const AfMoeArgs& a, int ch0, cudaStream_t stream) {
    static std::once_flag once;
    std::call_once(once, [] { set_smem_turbo(af_moe_w2_og10_m128_turbo_wave_kernel<KLOOP, EPI2>, sizeof(Pipe<M128N128>)); });
    const dim3 grid(a.L / (M128N128::NW * M128N128::NT * 16), a.grid_chunks);
    af_moe_w2_og10_m128_turbo_wave_kernel<KLOOP, EPI2><<<grid, M128N128::NW * 32, sizeof(Pipe<M128N128>), stream>>>(
        a.inter_q, a.inter_sc, a.chunks, a.num_chunks, ch0, a.gather_wt, a.w2_streams, a.w2_srow, a.og10, a.H, a.L, a.l2_mode);
}

} // namespace

void af_launch_moe_w1_m128_turbo_wave(const AfMoeArgs& a, int ch0, int flags, cudaStream_t stream) {
    const int f = flags & 3;
    if (f == 3)      launch_w1_turbo_wave<true, true>(a, ch0, stream);
    else if (f == 1) launch_w1_turbo_wave<true, false>(a, ch0, stream);
    else             launch_w1_turbo_wave<false, true>(a, ch0, stream);
}

void af_launch_moe_w2_og10_m128_turbo_wave(const AfMoeArgs& a, int ch0, int flags, cudaStream_t stream) {
    const int f = flags & 3;
    if (f == 3)      launch_w2_turbo_wave<true, true>(a, ch0, stream);
    else if (f == 1) launch_w2_turbo_wave<true, false>(a, ch0, stream);
    else             launch_w2_turbo_wave<false, true>(a, ch0, stream);
}

namespace {

template <bool KLOOP, bool EPI2>
__global__ void __launch_bounds__(M128N128::NW * 32, M128N128::CTAS) af_moe_w2_f32accum_m128_turbo_wave_kernel(
    const uint32_t* __restrict__ inter_q, const float* __restrict__ inter_sc,
    const AfMoeChunk* __restrict__ chunks, const int32_t* __restrict__ num_chunks, int ch0,
    const int32_t* __restrict__ gather_tok, const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams, const float* __restrict__ w2_srow,
    const uint32_t* __restrict__ w2_sign_out, float* __restrict__ accum_f32,
    int H, int L, int l2_mode)
{
    const int bi = static_cast<int>(blockIdx.y);
    if (ch0 + bi >= num_chunks[0]) return;
    const AfMoeChunk cm = chunks[bi];
    const bool evict_first = (l2_mode == 0) || ((cm.pad & (l2_mode == 2 ? 1 : 2)) != 0);
    const int wave_start = bi * M128N128::M;
    extern __shared__ uint8_t smem_raw[];
    Acc<M128N128> acc;
    if constexpr (KLOOP) {
        if (cm.count == M128N128::M) {
            run_k_loop_m128_turbo<Rows::SLOTS, true>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
                inter_q, inter_sc, nullptr, w2_streams, cm.expert_id, wave_start, cm.count, blockIdx.x, evict_first, L, H);
        } else {
            run_k_loop_m128_turbo<Rows::SLOTS, false>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
                inter_q, inter_sc, nullptr, w2_streams, cm.expert_id, wave_start, cm.count, blockIdx.x, evict_first, L, H);
        }
    } else {
        run_k_loop<M128N128, Rows::SLOTS, false>(acc, *reinterpret_cast<Pipe<M128N128>*>(smem_raw),
            inter_q, inter_sc, nullptr, w2_streams, cm.expert_id, wave_start, cm.count, blockIdx.x, evict_first, L, H);
    }

    float sg[5];
    wht_signs(sg, threadIdx.x & 31);
    const int2 es = reload_chunk(&chunks[blockIdx.y]);
    auto mk_sign = [&](int nb, int lane) {
        return w2_sign_out[es.x * (L >> 5) + (nb << 2) + (lane >> 3)];
    };
    auto one_row = [&](uint32_t sw, float (&v)[4], int row, int nb, int lane) {
        const int64_t slot = static_cast<int64_t>(es.y) + row;
        wht128(v, sg);
        apply_signs4_xor(v, sw, (lane & 7) << 2);
        const float sc = __fmul_rn(gather_wt[slot], INV_SQRT_128);
        const int64_t tok = static_cast<int64_t>(gather_tok[slot]);
        float* dst = accum_f32 + tok * L + (nb << 7) + (lane << 2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) atomicAdd(dst + j, __fmul_rn(v[j], sc));
    };
    if constexpr (EPI2) {
        run_epilogue_m128_epi2(acc, w2_srow, es.x, cm.count, blockIdx.x, L, mk_sign,
            [&](uint32_t sw, float (&v)[2][4], int row0, int row1, int nb, int lane) {
                wht128_rows2(v, sg);
                const int bit0 = (lane & 7) << 2;
                apply_signs4_xor(v[0], sw, bit0);
                apply_signs4_xor(v[1], sw, bit0);
                const int64_t s0 = static_cast<int64_t>(es.y) + row0;
                const int64_t s1 = static_cast<int64_t>(es.y) + row1;
                const float sc0 = __fmul_rn(gather_wt[s0], INV_SQRT_128);
                const float sc1 = __fmul_rn(gather_wt[s1], INV_SQRT_128);
                const int64_t tok0 = static_cast<int64_t>(gather_tok[s0]);
                const int64_t tok1 = static_cast<int64_t>(gather_tok[s1]);
                float* d0 = accum_f32 + tok0 * L + (nb << 7) + (lane << 2);
                float* d1 = accum_f32 + tok1 * L + (nb << 7) + (lane << 2);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    atomicAdd(d0 + j, __fmul_rn(v[0][j], sc0));
                    atomicAdd(d1 + j, __fmul_rn(v[1][j], sc1));
                }
            },
            one_row);
    } else {
        run_epilogue<M128N128>(acc, w2_srow, es.x, cm.count, blockIdx.x, L, mk_sign, one_row);
    }
}

template <bool KLOOP, bool EPI2>
void launch_w2_f32accum_turbo_wave(const AfMoeArgs& a, int ch0, const uint32_t* w2_sign_out, float* accum_f32, cudaStream_t stream) {
    static std::once_flag once;
    std::call_once(once, [] { set_smem_turbo(af_moe_w2_f32accum_m128_turbo_wave_kernel<KLOOP, EPI2>, sizeof(Pipe<M128N128>)); });
    const dim3 grid(a.L / (M128N128::NW * M128N128::NT * 16), a.grid_chunks);
    af_moe_w2_f32accum_m128_turbo_wave_kernel<KLOOP, EPI2><<<grid, M128N128::NW * 32, sizeof(Pipe<M128N128>), stream>>>(
        a.inter_q, a.inter_sc, a.chunks, a.num_chunks, ch0, a.gather_tok, a.gather_wt,
        a.w2_streams, a.w2_srow, w2_sign_out, accum_f32, a.H, a.L, a.l2_mode);
}

} // namespace

void af_launch_moe_w2_f32accum_m128_turbo_wave(const AfMoeArgs& a, int ch0, int flags,
                                               const uint32_t* w2_sign_out, float* accum_f32, cudaStream_t stream) {
    const int f = flags & 3;
    if (f == 3)      launch_w2_f32accum_turbo_wave<true, true>(a, ch0, w2_sign_out, accum_f32, stream);
    else if (f == 1) launch_w2_f32accum_turbo_wave<true, false>(a, ch0, w2_sign_out, accum_f32, stream);
    else             launch_w2_f32accum_turbo_wave<false, true>(a, ch0, w2_sign_out, accum_f32, stream);
}

} // namespace nc
