#pragma once
// Tile shapes, K loop and epilogue shared by the ArcFlash expert kernels (moe_tiles.cu, moe_chase.cu).

#include "af_moe.cuh"
#include "moe_prims.cuh"

namespace nc {
namespace afm {

// Tile shapes. M rows per tile, NT N16 stripes per warp, NW warps, ST pipeline stages, CTAS per SM.
struct M64N128  { static constexpr int M = 64,  NT = 1, NW = 8, ST = 3, CTAS = 2; };
struct M128N128 { static constexpr int M = 128, NT = 2, NW = 4, ST = 2, CTAS = 2; };
struct M128N256 { static constexpr int M = 128, NT = 2, NW = 8, ST = 3, CTAS = 1; };

constexpr int Z_ROWS = 64;                                  // rows per epilogue pass

// Shared memory during the K loop.
template <class S>
struct Pipe {
    alignas(16) uint32_t raw[S::ST][S::NW][S::NT][K128_WORDS]; // packed weights
    alignas(16) uint4    a[S::ST][S::M][8];                    // int8 rows of one K128 block, 16 B column at col ^ (row & 7)
    float                asc[S::ST][S::M];                     // K128 scales of the rows
    int32_t              tok[S::M];                            // W1: source row * (K / 16), an offset in 16 B units
};
template <class S> constexpr size_t smem_limit() { return (S::CTAS == 2 ? 49u : 99u) * 1024u; } // 100 KiB per SM, 1 KiB reserved per CTA
template <class S> constexpr bool shape_ok() {
    return sizeof(Pipe<S>) <= smem_limit<S>() && sizeof(Pipe<S>) >= Z_ROWS * 132 * sizeof(float) && S::M % (4 * S::NW) == 0 &&
           (S::NW * S::NT) % 8 == 0;
}
static_assert(shape_ok<M64N128>() && shape_ok<M128N128>() && shape_ok<M128N256>());
static_assert(sizeof(Pipe<M64N128>) == 47104 && sizeof(Pipe<M128N128>) == 48640 && sizeof(Pipe<M128N256>) == 94208);

template <class S> using Acc = float[S::NT][S::M / 8][4];   // four values per stripe and group of 8 rows

// One K128 block of the stripes of a warp, decoded: w[stripe][K32 block][4 words of the m16 x k32 fragment]
template <int NT> using Frag = uint32_t[NT][4][4];

template <int NT>
__device__ __forceinline__ void decode_block(Frag<NT>& w, const uint32_t (*raw)[K128_WORDS], int g, int c) {
    #pragma unroll
    for (int t = 0; t < NT; ++t)
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t* tile = raw[t] + kk * (2 * TILE_WORDS);
            decode_fq3p5(tile, g, c, w[t][kk][0], w[t][kk][1]);
            decode_fq3p5(tile + TILE_WORDS, g, c, w[t][kk][2], w[t][kk][3]);
        }
}

// acc += scale * (weights x rows) for the first n_act groups of 8 rows, in steps of 16 rows. I2F_MAGIC starts the integer sums at
// the bit pattern of 1.5 * 2^23, so the conversion is one subtraction. |sum| <= 128 * 127 * 21 < 2^22 keeps both forms exact.
template <bool I2F_MAGIC, int NT, int NM>
__device__ __forceinline__ void mma_block(float (&acc)[NT][NM][4], const Frag<NT>& w, const uint4 (*a)[8], const float* __restrict__ asc,
                                          int n_act, int lane, int c) {
    const int row8 = lane & 7, half = (lane >> 4) << 3, khalf = (lane >> 3) & 1;
    #pragma unroll
    for (int nm = 0; nm < NM; nm += 2) {
        if (nm >= n_act) break;
        int32_t d[NT][2][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            #pragma unroll
            for (int i = 0; i < 2; ++i) d[t][i][0] = d[t][i][1] = d[t][i][2] = d[t][i][3] = I2F_MAGIC ? MAGIC_I32 : 0;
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
                    const float f = I2F_MAGIC ? __fsub_rn(__int_as_float(d[t][i][j]), MAGIC_F32) : static_cast<float>(d[t][i][j]);
                    acc[t][nm + i][j] = __fmaf_rn(f, (j & 1) ? sc.y : sc.x, acc[t][nm + i][j]);
                }
        }
    }
}

// Where the rows of a tile come from.
//   TOKENS  W1: row i is source row gather_tok[start + i] of a_q, scales in a_sc[row][K / 128]
//   SLOTS   W2: row i is row start + i of a_q, scales in a_sc[row][K / 128]
//   RING    W2 of the chained launch: like SLOTS, but a_sc is the slot's own [K / 128][M] table, read with cp.async.cg so that no
//           scale of an earlier user of the slot can come out of L1
enum class Rows { TOKENS, SLOTS, RING };

// Runs the whole K loop of tile blk of expert eid and leaves the unscaled products in acc.
template <class S, Rows SRC, bool I2F_MAGIC>
__device__ __forceinline__ void run_k_loop(
    Acc<S>& acc, Pipe<S>& pipe,
    const uint32_t* __restrict__ a_q, const float* __restrict__ a_sc, const int32_t* __restrict__ gather_tok,
    const uint32_t* __restrict__ streams, int eid, int start, int cnt, int blk, bool evict_first, int N, int K)
{
    constexpr int  M = S::M, NT = S::NT, NW = S::NW, ST = S::ST;
    constexpr bool W1 = SRC == Rows::TOKENS;
    constexpr int ROW_STEP = 4 * NW;                 // threads / 8
    constexpr int A_PIECES = M / ROW_STEP;           // 16 B activation pieces per thread and K128 block
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int k_tiles = K >> 4, n_kb = K >> 7;

    // Rows cnt .. ceil16(cnt) - 1 are multiplied but never loaded, and their products are dropped. They are cleared in every stage so
    // that nothing reads shared memory that nobody wrote. Rows above are not read.
    if (tid < M) {
        if constexpr (W1) pipe.tok[tid] = (tid < cnt) ? gather_tok[start + tid] * k_tiles : 0;
        #pragma unroll
        for (int s = 0; s < ST; ++s) pipe.asc[s][tid] = 0.0f;
    }
    if (lane < 8) {
        const int zend = (cnt + 15) & ~15;
        for (int row = cnt + wid; row < zend; row += NW)
            #pragma unroll
            for (int s = 0; s < ST; ++s) pipe.a[s][row][lane] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // Stripe t of this warp is N16 index blk * NW * NT + wid + NW * t of the expert.
    const uint64_t  policy   = evict_first_policy();
    const uint32_t* w_row    = streams + ((static_cast<int64_t>(eid) * (N >> 4) + blk * (NW * NT) + wid) * k_tiles) * TILE_WORDS;
    const int64_t   w_stride = static_cast<int64_t>(NW * k_tiles) * TILE_WORDS;
    const int       col      = tid & 7, row0 = tid >> 3;

    auto issue = [&](int kb, int st) {
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            cp_weights(pipe.raw[st][wid][t], w_row + t * w_stride + static_cast<int64_t>(kb << 3) * TILE_WORDS, lane, evict_first, policy);
        #pragma unroll
        for (int i = 0; i < A_PIECES; ++i) {
            const int row = row0 + ROW_STEP * i;
            if (row < cnt) {
                // offsets in 16 B units: at most 327,680 slots x 224, far below 2^32
                const uint32_t off = (W1 ? static_cast<uint32_t>(pipe.tok[row]) : static_cast<uint32_t>(start + row) * static_cast<uint32_t>(k_tiles))
                                     + static_cast<uint32_t>(col + (kb << 3));
                cp16(&pipe.a[st][row][col ^ (row0 & 7)], reinterpret_cast<const uint4*>(a_q) + off);
            }
        }
        if constexpr (SRC == Rows::RING) {
            if (tid < M / 4 && (tid << 2) < cnt) cp16(&pipe.asc[st][tid << 2], a_sc + (kb * M + (tid << 2)));
        } else if (tid < cnt) {
            const uint32_t sc_row = W1 ? (static_cast<uint32_t>(pipe.tok[tid]) >> 3) : static_cast<uint32_t>(start + tid) * static_cast<uint32_t>(n_kb);
            cp4(&pipe.asc[st][tid], a_sc + (sc_row + static_cast<uint32_t>(kb)));
        }
        cp_commit();
    };

    #pragma unroll
    for (int s = 0; s < ST - 1; ++s) if (s < n_kb) issue(s, s);

    #pragma unroll
    for (int t = 0; t < NT; ++t)
        #pragma unroll
        for (int nm = 0; nm < M / 8; ++nm) acc[t][nm][0] = acc[t][nm][1] = acc[t][nm][2] = acc[t][nm][3] = 0.0f;

    const int n_act = (cnt + 7) >> 3;
    int st = 0, nx = ST - 1;
    for (int kb = 0; kb < n_kb; ++kb) {
        if constexpr (ST == 2) { st = kb & 1; nx = st ^ 1; }
        if (kb + ST - 2 < n_kb) cp_wait<ST - 2>();
        else                    cp_wait<0>();
        // cp.async completion covers the calling thread only. The warp barrier publishes the weights, which are copied and read by
        // the same warp. The CTA barrier publishes the activations and also ends every read of stage nx (last used in block kb - 1),
        // so the next issue may overwrite it.
        __syncwarp();
        Frag<NT> w;
        decode_block(w, pipe.raw[st][wid], g, c);
        __syncthreads();
        if (kb + ST - 1 < n_kb) issue(kb + ST - 1, nx);
        mma_block<I2F_MAGIC>(acc, w, pipe.a[st], pipe.asc[st], n_act, lane, c);
        if constexpr (ST != 2) {
            st = (st == ST - 1) ? 0 : st + 1;
            nx = (nx == ST - 1) ? 0 : nx + 1;
        }
    }
}

// Reads the expert and first slot of a chunk again. Keeping them live over the K loop costs registers the M128 shapes do not have.
__device__ __forceinline__ int2 reload_chunk(const AfMoeChunk* chunk) {
    int2 v;
    asm volatile("ld.global.v2.s32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(chunk));
    return v;
}

// Hands every finished row of 128 values to row_fn(values, row of the tile, N128 block). The products of one N128 block and 64 rows
// go through z, which aliases the pipeline; the other accumulators wait in registers.
template <class S, class BlockFn, class RowFn>
__device__ __forceinline__ void run_epilogue(const Acc<S>& acc, const float* __restrict__ srow, int eid, int cnt, int blk, int N,
                                             BlockFn&& block_fn, RowFn&& row_fn) {
    extern __shared__ uint8_t smem_raw[];
    float (*z)[132] = reinterpret_cast<float (*)[132]>(smem_raw);
    constexpr int NW = S::NW, NM = S::M / 8;
    constexpr int NB  = NW * S::NT / 8;    // N128 blocks per CTA
    constexpr int TPB = S::NT / NB;        // stripes of this warp per N128 block
    constexpr int PASS_NM = Z_ROWS / 8;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int n_act = (cnt + 7) >> 3;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int nb = blk * NB + b;
        #pragma unroll
        for (int p = 0; p < NM; p += PASS_NM) {
            const int row_base = p << 3;
            if (row_base >= cnt) break;
            __syncthreads();               // slower warps may still read the pipeline or the previous pass
            #pragma unroll
            for (int q = 0; q < TPB; ++q) {
                const int n0 = ((wid + NW * q) << 4) + (g << 1);
                const float2 sr = *reinterpret_cast<const float2*>(srow + (static_cast<int64_t>(eid) * N + (nb << 7) + n0));
                const float (&ac)[NM][4] = acc[b * TPB + q];
                #pragma unroll
                for (int i = 0; i < PASS_NM; ++i) {
                    if (p + i >= n_act) break;
                    const int m0 = (i << 3) + (c << 1);
                    *reinterpret_cast<float2*>(&z[m0][n0])     = make_float2(ac[p + i][0] * sr.x, ac[p + i][2] * sr.y);
                    *reinterpret_cast<float2*>(&z[m0 + 1][n0]) = make_float2(ac[p + i][1] * sr.x, ac[p + i][3] * sr.y);
                }
            }
            __syncthreads();
            auto ctx = block_fn(nb, lane);
            for (int row = wid; row < Z_ROWS && row_base + row < cnt; row += NW) {
                const float4 q = *reinterpret_cast<const float4*>(&z[row][lane << 2]);
                float v[4] = {q.x, q.y, q.z, q.w};
                row_fn(ctx, v, row_base + row, nb, lane);
            }
        }
    }
}

} // namespace afm
} // namespace nc
