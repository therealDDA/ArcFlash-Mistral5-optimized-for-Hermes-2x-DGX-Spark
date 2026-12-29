#pragma once
// AF_OPTC_TILE: K loop and epilogue of the 256 rows x N128 prefill tile for FITQ2 projections with int8 (OptC) weights.
//
// Same tile, same smem layout and same arithmetic as fitq_a8_imma_prefill_optc_k128_256x128_kernel. What changes is when things happen.
// Per K128 block a tile needs 4,096 tensor core clocks per SM (256 x 128 x 128 MAC at 1,024 per clock), 48 KiB of codes from L2 and 256 scales.
// Upstream lets all eight warps convert their sums at the same time, then waits, then issues 104 copies in one go in front of the next ldmatrix.
//
//   STAGGER  warps 4 to 7 share their sub-core with warps 0 to 3. They convert the last sums of a block after the barrier, while the other
//            warp of the sub-core already feeds the tensor core again
//   SPREAD   the copies for the next block are issued a few at a time between the products of this block instead of all at its start
//   SCREG    row scales: 16 B loads for four K128 blocks at a time instead of 256 loads of 4 B from 256 sectors per block
//   EPI2     epilogue in two passes of 128 rows instead of four of 64, two rows at once per warp
//   PIPE     instead of STAGGER, only with SPREAD: products in batches of 32 rows x 32 columns, the sums of a batch are converted between the
//            products of the next one. Costs a third more smem loads
//
//   FULL     AF_DENSE_PF_TURBO: complete 256-row tiles only. No clamped copies or conditional half tiles in the K loop.
//            Fix the activation stride at compile time, spread the copies between products, and fetch four scales per load.
//            Only the D=5632 and H=3584 specializations are launched. Both use the same EPI2 epilogue as max.
//
// Every product is an exact int32, every value accumulates its K128 blocks in ascending order with one fma each, and the epilogue
// repeats upstream's roundings, so the output is bit identical.

#include "moe_prims.cuh"

namespace nc {
namespace afo {

enum : int { STAGGER = 1, SPREAD = 2, SCREG = 4, EPI2 = 8, PIPE = 16,
             FULL_D = 64, FULL_H = 128, FULL = FULL_D | FULL_H,   // internal only, outside the AF_OPTC_TILE mask
             PROBE_LOAD = 256,       // bench only: copies and barriers without tensor core work
             PROBE_MMA = 512,        // bench only: copies of the first two blocks only, everything else as usual
             PROBE_SMEM = 1024 };    // bench only: with PROBE_MMA, loads from smem without the products

struct Smem {
    union {
        struct {
            alignas(16) uint4 a[2][256][8];      // int8 rows of a K128 block, 16 B column at col ^ (row & 7)
            alignas(16) uint4 w[2][4][8][32];    // [stage][K32][N16][lane], an m16 x k32 fragment per lane
            float asc[2][256];                   // row scales of the block
        } pipe;
        float z[128][132];                       // epilogue
    };
};
static_assert(sizeof(Smem) == 100352);

using Acc  = float[4][8][4];                     // [N16 of this warp][group of 8 rows][values], 64 columns x 64 rows per warp
using Sums = int32_t[4][4][4];

struct Ctx { int wid, lane, c, g, row8, half, khalf, m_off, n0; };

__device__ __forceinline__ Ctx make_ctx() {
    Ctx x;
    x.wid = threadIdx.x >> 5; x.lane = threadIdx.x & 31;
    x.c = x.lane & 3; x.g = x.lane >> 2; x.row8 = x.lane & 7;
    x.half = (x.lane >> 4) << 3; x.khalf = (x.lane >> 3) & 1;
    x.m_off = (x.wid >> 1) << 6; x.n0 = (x.wid & 1) << 2;
    return x;
}

// The same value, but the compiler sees it change with every block: it then does not keep the many addresses made from it in registers.
__device__ __forceinline__ int per_block(int v, int kb) {
    asm("" : "+r"(v) : "r"(kb));
    return v;
}

// Where the operands come from, and the copies of one K128 block in 13 pieces: 4 of the weights, 8 of the rows, 1 of the scales.
template <int F>
struct Source {
    const uint4* w;            // weights of this thread, 1024 uint4 per K128 block
    const uint4* a;            // codes of the first row of the tile, this thread's column
    const float* sc;           // scales of row tid
    uint32_t a_row;            // uint4 per row
    int row0, last;            // first of the eight rows this thread copies, last valid row of the tile
    int n_kb;
    uint4 q;                   // SCREG: scales of the coming blocks

    __device__ __forceinline__ void init(const uint32_t* A_q, const float* A_scale, const uint4* W, int bm, int bn, int M, int K) {
        const int tid = threadIdx.x, m_block = bm << 8;
        n_kb  = K >> 7;
        w     = W + (static_cast<int64_t>(bn) * (K >> 6) << 9) + tid;
        a_row = static_cast<uint32_t>(K >> 4);
        a     = reinterpret_cast<const uint4*>(A_q) + static_cast<int64_t>(m_block) * a_row + (tid & 7);
        row0  = tid >> 3;
        last  = (F & FULL) ? 255 : min(256, M - m_block) - 1;       // rows behind the end copy the last row, their products are never stored
        sc    = A_scale + static_cast<int64_t>(m_block + min(tid, last)) * n_kb;
    }
    __device__ __forceinline__ void piece_w(Smem& s, int st, int kb, int i) const {
        afm::cp16(&s.pipe.w[st][i][threadIdx.x >> 5][threadIdx.x & 31], w + (kb << 10) + (i << 8));
    }
    __device__ __forceinline__ void piece_a(Smem& s, int st, int kb, int p) const {
        const int r0 = (F & FULL) ? row0 : per_block(row0, kb);
        const int row = r0 + (p << 5);
        const uint32_t off = static_cast<uint32_t>((F & FULL) ? row : min(row, last)) * a_row + static_cast<uint32_t>(kb << 3);
        afm::cp16(&s.pipe.a[st][r0 + (p << 5)][(threadIdx.x & 7) ^ (r0 & 7)], a + off);
    }
    // SCREG: the load for four blocks starts with the block before it is needed, the store follows at the end of that block
    __device__ __forceinline__ void scales_begin(Smem& s, int st, int kb) {
        if constexpr ((F & SCREG) != 0) {
            if ((kb & 3) == 0) q = *reinterpret_cast<const uint4*>(sc + kb);
            else { q.x = q.y; q.y = q.z; q.z = q.w; }
        } else {
            afm::cp4(&s.pipe.asc[st][threadIdx.x], sc + kb);
        }
    }
    __device__ __forceinline__ void scales_end(Smem& s, int st) const {
        if constexpr ((F & SCREG) != 0) s.pipe.asc[st][threadIdx.x] = __uint_as_float(q.x);
    }
    // slot 0 .. 7 between the products of a block
    template <int SLOT>
    __device__ __forceinline__ void slot(Smem& s, int st, int kb) {
        if constexpr ((F & SPREAD) == 0) {
            if constexpr (SLOT == 0) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) piece_w(s, st, kb, i);
                #pragma unroll
                for (int p = 0; p < 8; ++p) piece_a(s, st, kb, p);
                scales_begin(s, st, kb);
                afm::cp_commit();
            }
        } else {
            if constexpr (SLOT == 0) { piece_w(s, st, kb, 0); piece_w(s, st, kb, 1); }
            if constexpr (SLOT == 1) { piece_w(s, st, kb, 2); piece_w(s, st, kb, 3); }
            if constexpr (SLOT == 2) { scales_begin(s, st, kb); piece_a(s, st, kb, 0); }
            if constexpr (SLOT == 3) { piece_a(s, st, kb, 1); piece_a(s, st, kb, 2); }
            if constexpr (SLOT == 4) { piece_a(s, st, kb, 3); piece_a(s, st, kb, 4); }
            if constexpr (SLOT == 5) { piece_a(s, st, kb, 5); piece_a(s, st, kb, 6); }
            if constexpr (SLOT == 6) { piece_a(s, st, kb, 7); afm::cp_commit(); }
        }
    }
    __device__ __forceinline__ void all(Smem& s, int st, int kb) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) piece_w(s, st, kb, i);
        #pragma unroll
        for (int p = 0; p < 8; ++p) piece_a(s, st, kb, p);
        scales_begin(s, st, kb);
        afm::cp_commit();
    }
};

template <int F>
__device__ __forceinline__ void imma(int32_t (&d)[4], const uint4& w, uint32_t b0, uint32_t b1) {
    if constexpr ((F & PROBE_SMEM) != 0) { d[0] += w.x ^ b0; d[1] += w.y ^ b1; d[2] += w.z; d[3] += w.w; }
    else {
        const uint32_t a[4] = {w.x, w.y, w.z, w.w};
        afm::imma_m16n8k32(d, a, b0, b1);
    }
}

// Products of rows m_off + 32 * mp .. + 31 with the 64 columns of the warp. The copies of block kb + 1 go to stage st ^ 1 in between.
// REAL is false for rows behind the end: only the copies happen. The branch around it also keeps ptxas from moving all loads of both halves
// in front of the first product, which takes more registers than there are.
template <int F, int MP, bool REAL>
__device__ __forceinline__ void half_products(Sums& d, Smem& s, const Ctx& x, Source<F>& src, int st, int kb, bool more) {
    if constexpr (REAL) {
        #pragma unroll
        for (int nn = 0; nn < 4; ++nn)
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) d[nn][nm][0] = d[nn][nm][1] = d[nn][nm][2] = d[nn][nm][3] = 0;
    }
    const int row8 = per_block(x.row8, kb);
    const auto k32 = [&](auto tag) {
        constexpr int kk = decltype(tag)::value;
        if (more) src.template slot<MP * 4 + kk>(s, st ^ 1, kb + 1);
        if constexpr (REAL && (F & PROBE_LOAD) == 0) {
            const int row = x.m_off + (MP << 5) + x.half + row8, col = ((kk << 1) | x.khalf) ^ row8;
            uint32_t b[8];
            afm::ldsm_x4(b[0], b[1], b[2], b[3], &s.pipe.a[st][row][col]);
            afm::ldsm_x4(b[4], b[5], b[6], b[7], &s.pipe.a[st][row + 16][col]);
            #pragma unroll
            for (int nn = 0; nn < 4; ++nn) {
                const uint4 w = s.pipe.w[st][kk][x.n0 + nn][x.lane];
                #pragma unroll
                for (int nm = 0; nm < 4; ++nm) imma<F>(d[nn][nm], w, b[2 * nm], b[2 * nm + 1]);
            }
        }
    };
    k32(std::integral_constant<int, 0>{});
    k32(std::integral_constant<int, 1>{});
    k32(std::integral_constant<int, 2>{});
    k32(std::integral_constant<int, 3>{});
}

__device__ __forceinline__ float2 scale_pair(const Smem& s, const Ctx& x, int st, int mp, int nm) {
    return *reinterpret_cast<const float2*>(&s.pipe.asc[st][x.m_off + (mp << 5) + (nm << 3) + (x.c << 1)]);
}
__device__ __forceinline__ void half_scales(float2 (&sc)[4], const Smem& s, const Ctx& x, int st, int mp) {
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm) sc[nm] = scale_pair(s, x, st, mp, nm);
}

__device__ __forceinline__ void half_convert(Acc& acc, const Sums& d, const float2 (&sc)[4], int mp) {
    #pragma unroll
    for (int nm = 0; nm < 4; ++nm)
        #pragma unroll
        for (int nn = 0; nn < 4; ++nn)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[nn][mp * 4 + nm][j] = __fmaf_rn(static_cast<float>(d[nn][nm][j]), (j & 1) ? sc[nm].y : sc[nm].x, acc[nn][mp * 4 + nm][j]);
}

// PIPE: batch b is rows m_off + 32 * (b >> 1) .. + 31 and columns of the N16 stripes n0 + 2 * (b & 1) .. + 1. Between its products the sums
// of the batch before it are converted. For b = 0 that is the last one of the previous block, whose scales are in `last`: another warp may
// already overwrite them in smem.
using Pair = int32_t[2][2][4][4];
template <int F, int B, bool REAL>
__device__ __forceinline__ void pipe_batch(Acc& acc, Pair& d, float2 (&last)[4], Smem& s, const Ctx& x, Source<F>& src, int st, int kb, bool more) {
    constexpr int bf = B & 1, P = (B + 3) & 3, pf = P & 1;
    if constexpr (REAL) {
        #pragma unroll
        for (int nn = 0; nn < 2; ++nn)
            #pragma unroll
            for (int nm = 0; nm < 4; ++nm) d[bf][nn][nm][0] = d[bf][nn][nm][1] = d[bf][nn][nm][2] = d[bf][nn][nm][3] = 0;
    }
    const int row8 = per_block(x.row8, kb);
    const auto step = [&](auto tk) {
        constexpr int kk = decltype(tk)::value;
        if constexpr ((kk & 1) == 0) if (more) src.template slot<B * 2 + (kk >> 1)>(s, st ^ 1, kb + 1);
        if constexpr (REAL && (F & PROBE_LOAD) == 0) {
            const int row = x.m_off + ((B >> 1) << 5) + x.half + row8, col = ((kk << 1) | x.khalf) ^ row8;
            uint32_t b[8];
            afm::ldsm_x4(b[0], b[1], b[2], b[3], &s.pipe.a[st][row][col]);
            afm::ldsm_x4(b[4], b[5], b[6], b[7], &s.pipe.a[st][row + 16][col]);
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                const uint4 w = s.pipe.w[st][kk][x.n0 + bf * 2 + nn][x.lane];
                #pragma unroll
                for (int nm = 0; nm < 4; ++nm) imma<F>(d[bf][nn][nm], w, b[2 * nm], b[2 * nm + 1]);
            }
        }
        const float2 sc = B == 0 ? last[kk] : scale_pair(s, x, st, P >> 1, kk);
        #pragma unroll
        for (int nn = 0; nn < 2; ++nn)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float& v = acc[pf * 2 + nn][(P >> 1) * 4 + kk][j];
                v = __fmaf_rn(static_cast<float>(d[pf][nn][kk][j]), (j & 1) ? sc.y : sc.x, v);
            }
    };
    step(std::integral_constant<int, 0>{});
    step(std::integral_constant<int, 1>{});
    step(std::integral_constant<int, 2>{});
    step(std::integral_constant<int, 3>{});
    if constexpr (B == 3) half_scales(last, s, x, st, 1);
}

// Leaves sum over K128 blocks of (products x row scale) in acc.
template <int F>
__device__ __forceinline__ void k_loop(Acc& acc, Smem& s, const Ctx& x, Source<F>& src) {
    static_assert((F & PIPE) == 0 || ((F & SPREAD) != 0 && (F & STAGGER) == 0));
    #pragma unroll
    for (int nn = 0; nn < 4; ++nn)
        #pragma unroll
        for (int nm = 0; nm < 8; ++nm) acc[nn][nm][0] = acc[nn][nm][1] = acc[nn][nm][2] = acc[nn][nm][3] = 0.0f;
    const int n_kb = src.n_kb, kb_copy = (F & PROBE_MMA) != 0 ? min(n_kb, 2) : n_kb;
    const bool real0 = (F & FULL) || x.m_off <= src.last;
    const bool real1 = (F & FULL) || x.m_off + 32 <= src.last;
    src.all(s, 0, 0);
    src.scales_end(s, 0);
    afm::cp_wait<0>();

    if constexpr ((F & PIPE) == 0) {
        __syncthreads();
        const bool late = (F & STAGGER) != 0 && x.wid >= 4;
        Sums d;
        float2 sc[4];
        for (int kb = 0; kb < n_kb; ++kb) {
            const int  st   = kb & 1;
            const bool more = kb + 1 < kb_copy;
            if constexpr ((F & STAGGER) != 0) if (late && real1 && kb > 0) half_convert(acc, d, sc, 1);
            if (real0) {
                half_products<F, 0, true>(d, s, x, src, st, kb, more);
                half_scales(sc, s, x, st, 0);
                half_convert(acc, d, sc, 0);
            } else half_products<F, 0, false>(d, s, x, src, st, kb, more);
            if (real1) {
                half_products<F, 1, true>(d, s, x, src, st, kb, more);
                half_scales(sc, s, x, st, 1);
                if (!late) half_convert(acc, d, sc, 1);
            } else half_products<F, 1, false>(d, s, x, src, st, kb, more);
            if (more) src.scales_end(s, st ^ 1);
            afm::cp_wait<0>();
            __syncthreads();
        }
        if (late && real1) half_convert(acc, d, sc, 1);
    } else {
        __syncthreads();
        Pair d;                                                                      // the first batch converts sums that are all zero
        float2 last[4];
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) last[nm] = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int f = 0; f < 2; ++f)
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn)
                #pragma unroll
                for (int nm = 0; nm < 4; ++nm) d[f][nn][nm][0] = d[f][nn][nm][1] = d[f][nn][nm][2] = d[f][nn][nm][3] = 0;
        for (int kb = 0; kb < n_kb; ++kb) {
            const int  st   = kb & 1;
            const bool more = kb + 1 < kb_copy;
            if (real0) pipe_batch<F, 0, true>(acc, d, last, s, x, src, st, kb, more); else pipe_batch<F, 0, false>(acc, d, last, s, x, src, st, kb, more);
            if (real0) pipe_batch<F, 1, true>(acc, d, last, s, x, src, st, kb, more); else pipe_batch<F, 1, false>(acc, d, last, s, x, src, st, kb, more);
            if (real1) pipe_batch<F, 2, true>(acc, d, last, s, x, src, st, kb, more); else pipe_batch<F, 2, false>(acc, d, last, s, x, src, st, kb, more);
            if (real1) pipe_batch<F, 3, true>(acc, d, last, s, x, src, st, kb, more); else pipe_batch<F, 3, false>(acc, d, last, s, x, src, st, kb, more);
            if (more) src.scales_end(s, st ^ 1);
            afm::cp_wait<0>();
            __syncthreads();
        }
        #pragma unroll
        for (int nm = 0; nm < 4; ++nm) {
            const float2 sc = last[nm];
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[2 + nn][4 + nm][j] = __fmaf_rn(static_cast<float>(d[1][nn][nm][j]), (j & 1) ? sc.y : sc.x, acc[2 + nn][4 + nm][j]);
        }
    }
}

// Zero point of the code, then the row scales of the weights. A_sum is null for codes without a zero point.
__device__ __forceinline__ void finish(Acc& acc, const Ctx& x, const float* __restrict__ A_sum, const float* __restrict__ s_row, int m_block, int n_block, int M) {
    #pragma unroll
    for (int nm = 0; nm < 8; ++nm) {
        const int m0 = m_block + x.m_off + (nm << 3) + (x.c << 1);
        const float s0 = (m0 < M) ? A_sum[m0] : 0.0f, s1 = (m0 + 1 < M) ? A_sum[m0 + 1] : 0.0f;
        #pragma unroll
        for (int nn = 0; nn < 4; ++nn)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[nn][nm][j] = __fmaf_rn(13.5f, (j & 1) ? s1 : s0, acc[nn][nm][j]);
    }
    #pragma unroll
    for (int nn = 0; nn < 4; ++nn) {
        const float2 sr = *reinterpret_cast<const float2*>(s_row + n_block + ((x.n0 + nn) << 4) + (x.g << 1));
        #pragma unroll
        for (int nm = 0; nm < 8; ++nm)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[nn][nm][j] = __fmul_rn(acc[nn][nm][j], j < 2 ? sr.x : sr.y);
    }
}

// Hands every row of the tile to row_fn(v, rows) in groups of R rows of one warp: v[r][4] are the values of lane, rows[r] < M or not.
template <int F, class RowFn>
__device__ __forceinline__ void epilogue(const Acc& acc, Smem& s, const Ctx& x, int m_block, int M, RowFn&& row_fn) {
    constexpr int PASS = (F & EPI2) != 0 ? 128 : 64, R = (F & EPI2) != 0 ? 2 : 1;
    const int wm = x.wid >> 1;
    for (int base = 0; base < 256; base += PASS) {
        if (m_block + base >= M) break;
        __syncthreads();                         // slower warps may still read the pipeline or the previous pass
        if ((wm << 6) >= base && (wm << 6) < base + PASS) {
            const int r0 = (wm << 6) - base + (x.c << 1), n = (x.n0 << 4) + (x.g << 1);
            #pragma unroll
            for (int nn = 0; nn < 4; ++nn)
                #pragma unroll
                for (int nm = 0; nm < 8; ++nm) {
                    *reinterpret_cast<float2*>(&s.z[r0 + (nm << 3)][n + (nn << 4)])     = make_float2(acc[nn][nm][0], acc[nn][nm][2]);
                    *reinterpret_cast<float2*>(&s.z[r0 + (nm << 3) + 1][n + (nn << 4)]) = make_float2(acc[nn][nm][1], acc[nn][nm][3]);
                }
        }
        __syncthreads();
        for (int row = x.wid; row < PASS && m_block + base + row < M; row += 8 * R) {
            float v[R][4];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float4 q = *reinterpret_cast<const float4*>(&s.z[row + 8 * r][x.lane << 2]);
                v[r][0] = q.x; v[r][1] = q.y; v[r][2] = q.z; v[r][3] = q.w;
            }
            row_fn(v, m_block + base + row);
        }
    }
}

template <int R>
__device__ __forceinline__ void wht128_rows(float (&v)[R][4], const float (&sg)[5]) {
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float a0 = __fadd_rn(v[r][0], v[r][1]), a1 = __fsub_rn(v[r][0], v[r][1]);
        const float a2 = __fadd_rn(v[r][2], v[r][3]), a3 = __fsub_rn(v[r][2], v[r][3]);
        v[r][0] = __fadd_rn(a0, a2); v[r][1] = __fadd_rn(a1, a3);
        v[r][2] = __fsub_rn(a0, a2); v[r][3] = __fsub_rn(a1, a3);
    }
    #pragma unroll
    for (int b = 0; b < 5; ++b) {
        float p[R][4];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int j = 0; j < 4; ++j) p[r][j] = __shfl_xor_sync(0xffffffffu, v[r][j], 1 << b);
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[r][j] = __fmaf_rn(v[r][j], sg[b], p[r][j]);
    }
}

// quant_block128_a8_warp for R rows, with the block sums. The sums stay below 2^15, so two rows share one reduction.
template <int R>
__device__ __forceinline__ void quant_rows(const float (&v)[R][4], uint32_t (&packed)[R], float (&scale)[R], int32_t (&bsum)[R]) {
    float m[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) m[r] = fmaxf(fmaxf(fabsf(v[r][0]), fabsf(v[r][1])), fmaxf(fabsf(v[r][2]), fabsf(v[r][3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        #pragma unroll
        for (int r = 0; r < R; ++r) m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], off));
    int32_t t = 0;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float amax = fmaxf(m[r], 1e-8f), inv = 127.0f / amax;
        scale[r] = amax * (1.0f / 127.0f);
        uint32_t u[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) u[j] = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(__fmul_rn(v[r][j], inv)))));
        packed[r] = __byte_perm(__byte_perm(u[0], u[1], 0x0040u), __byte_perm(u[2], u[3], 0x0040u), 0x5410u);
        int32_t dot;
        asm("dp4a.s32.s32 %0, %1, 0x01010101, 0;" : "=r"(dot) : "r"(packed[r]));
        t += (r & 1) ? static_cast<int32_t>(static_cast<uint32_t>(dot) << 16) : dot;
        if ((r & 1) || r == R - 1) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
            const int32_t lo = static_cast<int16_t>(t & 0xffff);
            bsum[r & ~1] = lo;
            if (r & 1) bsum[r] = (t - lo) >> 16;
            t = 0;
        }
    }
}

// Tile of a block: groups of `group` row tiles run through all columns together, so that they share the weights in L2.
__device__ __forceinline__ bool tile_of_block(int M, int N, int group, int& bm, int& bn) {
    const int nm = (M + 255) >> 8, nn = N >> 7, id = blockIdx.x;
    const int last  = (nm % group == 1 && nm > group) ? nm / group - 1 : (nm - 1) / group;   // a single tile at the end joins the last group
    const int grp   = min(id / (group * nn), last), first = grp * group;
    const int width = (grp == last) ? nm - first : group;
    const int in    = id - first * nn;
    bm = first + in % width;
    bn = in / width;
    return bn < nn && bm < nm;
}

// Projection with BF16 output: WHT of the output, output signs, rounding. accum: adds to Y, as the K slices of routed_up do. Upstream loads
// the old values of a row after its WHT and waits for them, here they are requested two steps ahead.
template <int F>
__global__ void __launch_bounds__(256, 1) af_optc_bf16_kernel(
    const uint32_t* __restrict__ A_q, const float* __restrict__ A_scale, const float* __restrict__ A_sum, const uint4* __restrict__ W_optc,
    const float* __restrict__ s_row, const uint32_t* __restrict__ sign_out, __nv_bfloat16* __restrict__ Y, int M, int N, int K, int group, bool accum)
{
    int bm, bn;
    if (!tile_of_block(M, N, group, bm, bn)) return;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    Smem& s = *reinterpret_cast<Smem*>(smem_raw);
    const Ctx x = make_ctx();
    Acc acc;
    {
        Source<F> src;
        const int depth = (F & FULL_D) ? 5632 : (F & FULL_H) ? 3584 : K;
        src.init(A_q, A_scale, W_optc, bm, bn, M, depth);
        k_loop<F>(acc, s, x, src);
    }
    finish(acc, x, A_sum, s_row, bm << 8, bn << 7, M);

    float sg[5], so[4];
    afm::wht_signs(sg, x.lane);
    const uint32_t word = sign_out ? sign_out[(bn << 2) + (x.lane >> 3)] >> ((x.lane & 7) << 2) : 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) so[j] = ((word >> j) & 1u) ? -afm::INV_SQRT_128 : afm::INV_SQRT_128;
    constexpr int ROWS = (F & EPI2) != 0 ? 2 : 1;                               // rows per step of the epilogue
    const int end = min(M, (bm + 1) << 8);
    const auto at = [&](int row) { return reinterpret_cast<uint2*>(Y + static_cast<int64_t>(row) * N + (bn << 7) + (x.lane << 2)); };
    uint2 old[3][ROWS];                                                          // of this step and the next two
    const auto request = [&](uint2 (&o)[ROWS], int row) {
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) if (row + 8 * r < end) o[r] = *at(row + 8 * r);
    };
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) old[i][r] = make_uint2(0u, 0u);
    if (accum) { request(old[1], (bm << 8) + x.wid); request(old[2], (bm << 8) + x.wid + 8 * ROWS); }
    epilogue<F>(acc, s, x, bm << 8, M, [&](auto& v, int row) {
        constexpr int R = sizeof(v) / sizeof(v[0]);
        if (accum) {
            #pragma unroll
            for (int r = 0; r < R; ++r) { old[0][r] = old[1][r]; old[1][r] = old[2][r]; }
            request(old[2], row + 16 * R);
        }
        wht128_rows<R>(v, sg);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[r][j] = __fmul_rn(v[r][j], so[j]);
            if (accum) {
                const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old[0][r].x));
                const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old[0][r].y));
                v[r][0] = __fadd_rn(v[r][0], a.x); v[r][1] = __fadd_rn(v[r][1], a.y);
                v[r][2] = __fadd_rn(v[r][2], b.x); v[r][3] = __fadd_rn(v[r][3], b.y);
            }
            const __nv_bfloat162 lo = __floats2bfloat162_rn(v[r][0], v[r][1]), hi = __floats2bfloat162_rn(v[r][2], v[r][3]);
            if (row + 8 * r < M) *at(row + 8 * r) = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        }
    });
}

// First matrix of an FFN pair: WHT, output signs, clamped ReLU^2, input signs of the second matrix, WHT, dynamic int8.
template <int F>
__global__ void __launch_bounds__(256, 1) af_optc_relu2_kernel(
    const uint32_t* __restrict__ A_q, const float* __restrict__ A_scale, const float* __restrict__ A_sum, const uint4* __restrict__ W_optc,
    const float* __restrict__ s_row, const uint32_t* __restrict__ sign_out, const uint32_t* __restrict__ sign_in2,
    uint32_t* __restrict__ out_q, float* __restrict__ out_scale, float* __restrict__ out_sum, int M, int N, int K, float clamp, int group)
{
    int bm, bn;
    if (!tile_of_block(M, N, group, bm, bn)) return;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    Smem& s = *reinterpret_cast<Smem*>(smem_raw);
    const Ctx x = make_ctx();
    Acc acc;
    {
        Source<F> src;
        src.init(A_q, A_scale, W_optc, bm, bn, M, K);
        k_loop<F>(acc, s, x, src);
    }
    finish(acc, x, A_sum, s_row, bm << 8, bn << 7, M);

    float sg[5];
    afm::wht_signs(sg, x.lane);
    afm::W1Signs so;
    afm::w1_signs(so, sign_out ? sign_out[(bn << 2) + (x.lane >> 3)] : 0u, sign_in2 ? sign_in2[(bn << 2) + (x.lane >> 3)] : 0u, (x.lane & 7) << 2);
    epilogue<F>(acc, s, x, bm << 8, M, [&](auto& v, int row) {
        constexpr int R = sizeof(v) / sizeof(v[0]);
        wht128_rows<R>(v, sg);
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[r][j] = __fmul_rn(afm::relu2_clamped(__fmul_rn(v[r][j], so.out[j]), clamp), so.in[j]);
        wht128_rows<R>(v, sg);
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[r][j] = __fmul_rn(v[r][j], afm::INV_SQRT_128);
        uint32_t packed[R];
        float    scale[R];
        int32_t  bsum[R];
        quant_rows<R>(v, packed, scale, bsum);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int gm = row + 8 * r;
            if (gm >= M) break;
            out_q[static_cast<int64_t>(gm) * (N >> 2) + (bn << 5) + x.lane] = packed[r];
            if (x.lane == 0) {
                out_scale[static_cast<int64_t>(gm) * (N >> 7) + bn] = scale[r];
                if (out_sum != nullptr) atomicAdd(out_sum + gm, scale[r] * static_cast<float>(bsum[r]));
            }
        }
    });
}

} // namespace afo
} // namespace nc
