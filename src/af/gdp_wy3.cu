// [AF:AF_GDP_WY3] GDP preparation and scan of prefill chunks, second generation. Bit for bit the results of launch_gdp_fused_conv_wy()
// (src/kernels/gdp_kernels.cu) for finite inputs: every value that reaches an output goes through the same float operations in the same order.
// What differs is where values lie and who waits for whom. A NaN or an infinity reaches fewer rows here, because products with tiles that are
// zero by construction are left out and 0 x NaN is NaN in the parent: with one in row 13 of a chunk its rows 0..7 stay finite.
//
//   parent                                              here
//   256 pairs of launches per 16,384 rows, each one     mode 1: the same pairs, only the kernels differ
//   drains the GPU before the next starts               mode 2: one launch scans macro m and prepares macro m + 1
//                                                       mode 3: one launch, prep blocks feed scan blocks through a ring in the L2 cache
//   scan: 48 KB per chunk through shared memory twice,  the right factors of all products go from the L2 straight into registers, because each
//   four barriers per chunk, every factor converted     value is needed by one thread only. The left ones lie in shared memory as TF32, ordered
//   to TF32 at each use                                 so that a thread takes the four of one mma with one load. Two barriers per chunk
//   prep: inverse of a 48 x 48 triangle in 162 serial   one lane per column, all rows in registers, no shuffles: 1,128 multiply-adds
//   steps with a shuffle each                           in one warp, which never wait for each other for more than one step
//
// The layouts below fit mma.m16n8k8.tf32: lane l = 4 g + r holds a0 (row g, k r), a1 (row g + 8, k r), a2 (row g, k r + 4), a3 (row g + 8, k r + 4)
// of the left factor, b0 (k r, col g), b1 (k r + 4, col g) of the right one, and c0 (row g, col 2 r), c1 (row g, col 2 r + 1), c2, c3 (row g + 8).
#include "af_gdp_wy3.cuh"
#include "af_knobs.h"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cstring>

namespace nc {
namespace {

constexpr int KD = 128, VD = 64, HS = 3, B = 16, M = 48;
constexpr int KP = 132, VP = 72;            // padded rows in shared memory, against bank conflicts
constexpr int WY3_HEADS = 20, MAX_RING = 9;

// One prepared chunk of one head. All factors as TF32 bits, U_bar as FP32.
struct Slot {
    uint4  wq[8][8][32];    // right factors [n8][k16][lane]: rows 0..47 of W, then the 16 decayed queries. {k r, r + 4, r + 8, r + 12}
    uint4  km[18][3][32];   // right factors [n8][k16][lane]: the 128 rows of K_end^T, then the 16 rows of M_attn
    float2 ub[6][8][32];    // U_bar^T [m8][v8][lane]: lane (g, r) has row g, columns 2 r and 2 r + 1
    float  g_end, pad[63];
};
static_assert(sizeof(Slot) == 72960, "slot layout");

struct Ctl {                // counters of mode 3. They only grow, so nothing has to be reset between launches
    alignas(256) uint32_t start;                    // blocks that have started
    alignas(256) uint32_t task;                     // chunks handed out to prep blocks
    alignas(256) uint32_t done[WY3_HEADS][2];       // chunks that a scan block does not need any more
    alignas(256) uint32_t ready[WY3_HEADS][16];     // sequence number of the chunk that lies in a slot
};

struct Args {
    const __nv_bfloat16 *qkv, *conv_w, *conv_state, *db, *A_log, *dt_bias;
    float* ssm;
    __nv_bfloat16* out;
    Slot* slots;
    Ctl* ctl;
    int64_t rs;             // row stride of qkv
    int T, ring;
    int s0, s1;             // chunks to scan
    int p0, p1;             // chunks to prepare (modes 1 and 2)
    int n_scan;             // scan blocks, the others prepare
    uint32_t start_base, task_base, seq_base;       // values of the counters at the start of this launch
    float dlb;
};

__host__ __device__ constexpr int l_off(int p) {                        // floats in front of column p of L, which starts at row (p + 1) & ~3
    const int a = (p + 1) >> 2;
    return 144 + 192 * (a - 1) - 8 * a * (a - 1) + ((p + 1) & 3) * (48 - 4 * a);
}
static_assert(l_off(0) == 0 && l_off(1) == 48 && l_off(3) == 144 && l_off(46) == 1196, "packed columns");

struct PrepSmem {
    float K[M][KP];                                 // normalised keys, then the scaled ones as TF32, then W
    union { float Q[B][KP]; uint4 X[3][6][32]; };   // queries, then the inverse as left factor [m16][k8][lane]
    float4 L[300];                                  // strictly lower triangle by columns
    uint32_t V[M][VP / 2];                          // pairs of BF16 values
    float gamma[B], beta[M];
};
template <int VT> struct ScanSmem {
    uint4 S[VT][16][32];                            // left factor [v16][k8][lane]
    uint4 U[VT][6][32];
};
// [AF:AF_WY3_PF_TURBO] Keep the last three Q products of warps 6 and 7
// across the barrier. One plane per scalar gives consecutive lanes consecutive banks.
struct TurboScan : ScanSmem<4> {
    volatile float q[3][4][64];
};
struct TurboSmem {
    union { PrepSmem p; TurboScan s; };
    int word, next;
};
static_assert(sizeof(TurboSmem) <= 48 * 1024, "two blocks per SM");
// [/AF]
template <int VT> struct Smem {
    union { PrepSmem p; ScanSmem<VT> s; };
    int word, next;
};
static_assert(sizeof(Smem<4>) <= 48 * 1024, "two blocks per SM");

// ---- arithmetic, the same expressions as in gdp_kernels.cu ------------------------------------------------------------------------------
__device__ __forceinline__ float siluf_fast(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoidf_fast(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ uint32_t tf(float x) {
    uint32_t o;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(o) : "f"(x));
    return o;
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma(float* c, uint4 a, uint32_t b0, uint32_t b1) { mma(c, a.x, a.y, a.z, a.w, b0, b1); }
__device__ __forceinline__ float2 bf2(uint32_t w) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w)); }

// ---- flags between blocks ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p) { uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_release(uint32_t* p, uint32_t v) { asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void rest() { asm volatile("nanosleep.u32 100;" ::: "memory"); }
__device__ __forceinline__ uint64_t now_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// CUDA does not promise that the blocks of an ordinary launch run at the same time. Mode 3 needs n_scan + 1 of them at once, which holds as long as
// everything else on the GPU ends without it. If that is ever wrong, the launch stops after 10 s and the next CUDA call of the rank reports the
// error, where both ranks would otherwise stand still until somebody ends them.
constexpr uint64_t WAIT_LIMIT_NS = 10000000000ull;
template <class Done> __device__ __forceinline__ void wait_until(Done done) {
    uint64_t t0 = 0;
    for (uint32_t n = 1; !done(); ++n) {
        rest();
        if ((n & 1023u) != 0) continue;             // so that ordinary waits never read the timer
        const uint64_t t = now_ns();
        if (t0 == 0) t0 = t;
        else if (t - t0 > WAIT_LIMIT_NS) __trap();
    }
}

// ---- inverse of I + L -------------------------------------------------------------------------------------------------------------------
// The parent computes X[i][j] as -(((0 + L[i][j]) + L[i][j+1] X[j+1][j]) + ...) with one fused multiply-add per term. Here lane j has column j,
// x[i] is that sum. Starting with x[j] = -1 and zeros above gives the factor 1 for the diagonal and adds zeros for the rows above it.
template <int P, int Q> __device__ __forceinline__ void inv_rows(float* x, float piv, const float4* L) {
    constexpr int A = (P + 1) >> 2;
    constexpr int AT = l_off(P) / 4 + Q - A;
    const float4 l = L[AT];
    if constexpr (4 * Q + 0 > P) x[4 * Q + 0] = fmaf(l.x, piv, x[4 * Q + 0]);
    if constexpr (4 * Q + 1 > P) x[4 * Q + 1] = fmaf(l.y, piv, x[4 * Q + 1]);
    if constexpr (4 * Q + 2 > P) x[4 * Q + 2] = fmaf(l.z, piv, x[4 * Q + 2]);
    if constexpr (4 * Q + 3 > P) x[4 * Q + 3] = fmaf(l.w, piv, x[4 * Q + 3]);
    if constexpr (Q < 11) inv_rows<P, Q + 1>(x, piv, L);
}
template <int P, int END> __device__ __forceinline__ void inv_steps(float* x, const float4* L) {
    if constexpr (P < END) {
        inv_rows<P, ((P + 1) >> 2)>(x, -x[P], L);
        inv_steps<P + 1, END>(x, L);
    }
}

// ---- preparation of 16 rows of one head -------------------------------------------------------------------------------------------------
// `ticket`: when not null thread 0 takes the number of its next chunk while the last products run.
template <int H>
__device__ __forceinline__ void prep_chunk(const Args& a, PrepSmem& s, const int head, const int c, Slot* slot, uint32_t* ticket) {
    constexpr int K_OFF = H * KD, V_OFF = H * (KD + HS * KD), DB_DIM = H * (1 + HS);
    constexpr float Q_SCALE = 0.08838834764831845f, L2_EPS = 1e-6f;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, r = lane & 3;
    const int t0 = c * B, n = min(B, a.T - t0);

    // 1. Loads first. Warps 0..7 convolve queries (role 0) and keys, warps 0..5 the values too, warp 6 has the decay and warp 7 beta.
    const int role = warp & 3, beg = (warp >> 2) * 8;
    const int ch4 = (role == 0 ? head * KD : K_OFF + (head * HS + role - 1) * KD) + lane * 4;
    const int vr = warp % 3, vbeg = (warp / 3) * 8;
    const int ch2 = V_OFF + (head * HS + vr) * VD + lane * 2;
    uint2 xq[11];
    uint32_t xv[11];
    {
        const __nv_bfloat16* p = a.qkv + static_cast<int64_t>(t0 + beg) * a.rs + ch4;
        if (t0 + beg >= 3) {
            #pragma unroll
            for (int i = 0; i < 3; ++i) xq[i] = beg < n ? *reinterpret_cast<const uint2*>(p + (i - 3) * a.rs) : make_uint2(0u, 0u);
        } else {
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                const __nv_bfloat16* h = a.conv_state + static_cast<int64_t>(ch4) * 3 + i;
                const __nv_bfloat162 u = __halves2bfloat162(h[0], h[3]), v = __halves2bfloat162(h[6], h[9]);
                xq[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&u), *reinterpret_cast<const uint32_t*>(&v));
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) xq[3 + i] = beg + i < n ? *reinterpret_cast<const uint2*>(p + i * a.rs) : make_uint2(0u, 0u);
    }
    uint2 cv[2] = {};
    if (warp < 6) {
        const __nv_bfloat16* p = a.qkv + static_cast<int64_t>(t0 + vbeg) * a.rs + ch2;
        if (t0 + vbeg >= 3) {
            #pragma unroll
            for (int i = 0; i < 3; ++i) xv[i] = vbeg < n ? *reinterpret_cast<const uint32_t*>(p + (i - 3) * a.rs) : 0u;
        } else {
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                const __nv_bfloat16* h = a.conv_state + static_cast<int64_t>(ch2) * 3 + i;
                const __nv_bfloat162 u = __halves2bfloat162(h[0], h[3]);
                xv[i] = *reinterpret_cast<const uint32_t*>(&u);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) xv[3 + i] = vbeg + i < n ? *reinterpret_cast<const uint32_t*>(p + i * a.rs) : 0u;
        const uint2* w = reinterpret_cast<const uint2*>(a.conv_w + static_cast<int64_t>(ch2) * 4);
        cv[0] = w[0]; cv[1] = w[1];
    } else if (warp == 6) {
        const float a_neg_exp = -expf(__bfloat162float(a.A_log[head]));
        const float dt_b      = __bfloat162float(a.dt_bias[head]);
        if (lane < B) {
            float term = 0.0f;
            if (lane < n) {
                float d_raw = __bfloat162float(a.db[static_cast<int64_t>(t0 + lane) * DB_DIM + head]) + dt_b;
                float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
                term = (a.dlb > -1e8f) ? fmaxf(a_neg_exp * sp, a.dlb) : sp;
            }
            s.gamma[lane] = term;
        }
        __syncwarp();
        if (lane == 0) {
            float t[B], acc = 0.0f;
            #pragma unroll
            for (int tau = 0; tau < B; ++tau) t[tau] = s.gamma[tau];
            if (a.dlb > -1e8f) {
                #pragma unroll
                for (int tau = 0; tau < B; ++tau) { if (tau < n) acc += t[tau]; s.gamma[tau] = acc; }
            } else {
                #pragma unroll
                for (int tau = 0; tau < B; ++tau) { if (tau < n) acc += a_neg_exp * t[tau]; s.gamma[tau] = acc; }
            }
            slot->g_end = expf(acc);
        }
    } else {
        for (int bi = lane; bi < M; bi += 32) {
            const int tau = bi / 3, hr = bi - tau * 3;
            s.beta[bi] = tau < n ? sigmoidf_fast(__bfloat162float(a.db[static_cast<int64_t>(t0 + tau) * DB_DIM + H + head * HS + hr])) : 0.0f;
        }
    }

    // 2. Convolution over four rows, SiLU, BF16, then queries and keys to unit length
    auto conv = [](float s0, float s1, float s2, float x, const float* w) -> __nv_bfloat16 {
        const float y = fmaf(s0, w[0], fmaf(s1, w[1], fmaf(s2, w[2], x * w[3])));
        return __float2bfloat16(siluf_fast(y));
    };
    {
        const uint2* cw = reinterpret_cast<const uint2*>(a.conv_w + static_cast<int64_t>(ch4) * 4);
        float w[4][4], f[11][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) { const uint2 u = cw[j]; const float2 lo = bf2(u.x), hi = bf2(u.y); w[j][0] = lo.x; w[j][1] = lo.y; w[j][2] = hi.x; w[j][3] = hi.y; }
        #pragma unroll
        for (int i = 0; i < 3; ++i) { const float2 lo = bf2(xq[i].x), hi = bf2(xq[i].y); f[i][0] = lo.x; f[i][1] = lo.y; f[i][2] = hi.x; f[i][3] = hi.y; }
        float* dst = role == 0 ? &s.Q[beg][lane * 4] : &s.K[beg * 3 + role - 1][lane * 4];
        const int step = role == 0 ? KP : 3 * KP;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 lo = bf2(xq[3 + i].x), hi = bf2(xq[3 + i].y);
            f[i + 3][0] = lo.x; f[i + 3][1] = lo.y; f[i + 3][2] = hi.x; f[i + 3][3] = hi.y;
            float v0 = __bfloat162float(conv(f[i][0], f[i + 1][0], f[i + 2][0], f[i + 3][0], w[0]));
            float v1 = __bfloat162float(conv(f[i][1], f[i + 1][1], f[i + 2][1], f[i + 3][1], w[1]));
            float v2 = __bfloat162float(conv(f[i][2], f[i + 1][2], f[i + 2][2], f[i + 3][2], w[2]));
            float v3 = __bfloat162float(conv(f[i][3], f[i + 1][3], f[i + 2][3], f[i + 3][3], w[3]));
            const float ss = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            float inv = rsqrtf(ss + L2_EPS);
            if (role == 0) inv *= Q_SCALE;
            v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
            *reinterpret_cast<float4*>(dst + i * step) = beg + i < n ? make_float4(v0, v1, v2, v3) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    if (warp < 6) {
        float w[2][4], f[11][2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) { const float2 lo = bf2(cv[j].x), hi = bf2(cv[j].y); w[j][0] = lo.x; w[j][1] = lo.y; w[j][2] = hi.x; w[j][3] = hi.y; }
        #pragma unroll
        for (int i = 0; i < 11; ++i) { const float2 x = bf2(xv[i]); f[i][0] = x.x; f[i][1] = x.y; }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat162 v = __halves2bfloat162(conv(f[i][0], f[i + 1][0], f[i + 2][0], f[i + 3][0], w[0]), conv(f[i][1], f[i + 1][1], f[i + 2][1], f[i + 3][1], w[1]));
            s.V[(vbeg + i) * 3 + vr][lane] = vbeg + i < n ? *reinterpret_cast<const uint32_t*>(&v) : 0u;
        }
    }
    __syncthreads();

    // 3. Q K^T (M_attn) and the lower tiles of K K^T (L). Tiles that share the left factor stay in one warp: 3 of Q in warps 0 and 1, else 2.
    {
        static constexpr int8_t M0[8] = {0, 0, 0, 16, 16, 32, 32, 32}, N0[8] = {0, 24, 0, 0, 16, 0, 16, 32};
        const bool q = warp < 2;
        const int m0 = M0[warp], n0 = N0[warp];
        const float* pa = q ? &s.Q[g][r] : &s.K[m0 + g][r];
        const float* pb = &s.K[n0 + g][r];
        float e[3][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t a0 = tf(pa[8 * ks]), a1 = tf(pa[8 * KP + 8 * ks]), a2 = tf(pa[8 * ks + 4]), a3 = tf(pa[8 * KP + 8 * ks + 4]);
            mma(e[0], a0, a1, a2, a3, tf(pb[8 * ks]), tf(pb[8 * ks + 4]));
            mma(e[1], a0, a1, a2, a3, tf(pb[8 * KP + 8 * ks]), tf(pb[8 * KP + 8 * ks + 4]));
            if (q) mma(e[2], a0, a1, a2, a3, tf(pb[16 * KP + 8 * ks]), tf(pb[16 * KP + 8 * ks + 4]));
        }
        if (q) {
            const float g_r0 = s.gamma[g], g_r1 = s.gamma[g + 8];
            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int col0 = n0 + 8 * t + 2 * r, col1 = col0 + 1;
                const float g_c0 = s.gamma[col0 / 3], g_c1 = s.gamma[col1 / 3];
                const float m00 = (col0 <= 3 * g + 2) ? (e[t][0] * expf(g_r0 - g_c0)) : 0.0f;
                const float m01 = (col1 <= 3 * g + 2) ? (e[t][1] * expf(g_r0 - g_c1)) : 0.0f;
                const float m10 = (col0 <= 3 * (g + 8) + 2) ? (e[t][2] * expf(g_r1 - g_c0)) : 0.0f;
                const float m11 = (col1 <= 3 * (g + 8) + 2) ? (e[t][3] * expf(g_r1 - g_c1)) : 0.0f;
                // right factor of the scan: k = col, n = row
                uint32_t* d0 = reinterpret_cast<uint32_t*>(&slot->km[16][col0 >> 4][g * 4 + (col0 & 3)]) + ((col0 >> 2) & 3);
                uint32_t* d1 = reinterpret_cast<uint32_t*>(&slot->km[17][col0 >> 4][g * 4 + (col0 & 3)]) + ((col0 >> 2) & 3);
                d0[0] = tf(m00); d0[4] = tf(m01);           // col1 is odd: next lane, same word
                d1[0] = tf(m10); d1[4] = tf(m11);
            }
        } else {
            float* L = reinterpret_cast<float*>(s.L);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int row = m0 + g + (k >> 1) * 8, col = n0 + 8 * t + 2 * r + (k & 1);
                    const float gc = s.gamma[col / 3];
                    const int at = row - ((col + 1) & ~3);          // up to three places in front of a column are padding, never used
                    if (at >= 0) L[l_off(col) + at] = row > col ? s.beta[row] * expf(s.gamma[row / 3] - gc) * e[t][k] : 0.0f;
                }
            }
        }
    }
    // The right factors K_end^T (two of 16 tiles per warp) and Q_dec (an eighth per warp) go out as TF32
    {
        const float g_last = s.gamma[B - 1];
        #pragma unroll
        for (int q = 0; q < 3; ++q) {
            float sc[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) sc[j] = expf(g_last - s.gamma[(16 * q + r + 4 * j) / 3]);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const float* k = &s.K[16 * q + r][(warp * 2 + t) * 8 + g];
                slot->km[warp * 2 + t][q][lane] = make_uint4(tf(k[0] * sc[0]), tf(k[4 * KP] * sc[1]), tf(k[8 * KP] * sc[2]), tf(k[12 * KP] * sc[3]));
            }
        }
        const int n8 = warp >> 2;
        const float dec = expf(s.gamma[n8 * 8 + g]);
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int k16 = (warp & 3) * 2 + t;
            const float* k = &s.Q[n8 * 8 + g][k16 * 16 + r];
            slot->wq[6 + n8][k16][lane] = make_uint4(tf(k[0] * dec), tf(k[4] * dec), tf(k[8] * dec), tf(k[12] * dec));
        }
    }
    __syncthreads();

    // 4. Warps 0 and 1 invert I + L, the others scale the keys and convert them in place
    if (warp < 2) {
        float x[M];
        const int col = tid;                        // 48 and more: idle lanes of warp 1, they compute zeros
        #pragma unroll
        for (int i = 0; i < M; ++i) x[i] = i == col ? -1.0f : 0.0f;
        if (warp == 0) inv_steps<0, M - 1>(x, s.L);
        else           inv_steps<32, M - 1>(x, s.L);
        #pragma unroll
        for (int i = 0; i < M; ++i) x[i] = i < col ? 0.0f : -x[i];
        if (col < M) {
            #pragma unroll
            for (int mt = 0; mt < 3; ++mt) {
                #pragma unroll
                for (int gg = 0; gg < 8; ++gg)
                    reinterpret_cast<uint2*>(&s.X[mt][col >> 3][gg * 4 + (col & 3)])[(col >> 2) & 1] = make_uint2(tf(x[16 * mt + gg]), tf(x[16 * mt + gg + 8]));
            }
        }
    } else {
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int i = (warp - 2) * 8 + ri;
            const float sc = s.beta[i] * expf(s.gamma[i / 3]);
            const float4 kv = *reinterpret_cast<const float4*>(&s.K[i][lane * 4]);
            *reinterpret_cast<uint4*>(&s.K[i][lane * 4]) = make_uint4(tf(kv.x * sc), tf(kv.y * sc), tf(kv.z * sc), tf(kv.w * sc));
        }
    }
    __syncthreads();
    if (ticket != nullptr && tid == 0) *ticket = atomicAdd(&a.ctl->task, 1u);

    // 5. W = X K~ and U_bar = X V~. Each warp has 16 columns of W and 8 of U_bar with all 48 rows. X is lower triangular, so the products of
    //    its zero tiles are left out: they add zeros, as long as K~ and V~ are finite.
    {
        const uint32_t* kb = reinterpret_cast<const uint32_t*>(&s.K[r][warp * 16 + g]);
        float w[3][2][4] = {}, u[3][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 6; ++ks) {
            const uint32_t b00 = kb[8 * ks * KP], b01 = kb[(8 * ks + 4) * KP], b10 = kb[8 * ks * KP + 8], b11 = kb[(8 * ks + 4) * KP + 8];
            const int i0 = 8 * ks + r, i1 = i0 + 4;
            const __nv_bfloat16 v0 = reinterpret_cast<const __nv_bfloat16*>(s.V[i0])[warp * 8 + g], v1 = reinterpret_cast<const __nv_bfloat16*>(s.V[i1])[warp * 8 + g];
            const uint32_t v0t = tf(__bfloat162float(v0) * s.beta[i0]), v1t = tf(__bfloat162float(v1) * s.beta[i1]);
            #pragma unroll
            for (int mt = ks / 2; mt < 3; ++mt) {
                const uint4 x = s.X[mt][ks][lane];
                mma(w[mt][0], x, b00, b01);
                mma(w[mt][1], x, b10, b11);
                mma(u[mt], x, v0t, v1t);
            }
        }
        // The 16 columns of K~ that this warp has just used take its part of W, ordered as the scan reads it, then U_bar
        __syncwarp();
        uint32_t* st = reinterpret_cast<uint32_t*>(&s.K[0][warp * 16]);
        #pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = ((2 * r) & 3) * 4 + ni * 2 + (r >> 1);
                uint32_t* d = st + (16 * mt + g) * KP + col;
                d[0] = tf(w[mt][ni][0]); d[4] = tf(w[mt][ni][1]);
                d[8 * KP] = tf(w[mt][ni][2]); d[8 * KP + 4] = tf(w[mt][ni][3]);
            }
        }
        __syncwarp();
        #pragma unroll
        for (int nt = 0; nt < 6; ++nt) slot->wq[nt][warp][lane] = *reinterpret_cast<const uint4*>(st + (8 * nt + g) * KP + 4 * r);
        __syncwarp();
        #pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            float* d = reinterpret_cast<float*>(st) + (16 * mt + 2 * r) * KP + g;       // row: 8 (m / 8) + v, column: m % 8
            d[0] = u[mt][0]; d[KP] = u[mt][1]; d[8 * KP] = u[mt][2]; d[9 * KP] = u[mt][3];
        }
        __syncwarp();
        #pragma unroll
        for (int nt = 0; nt < 6; ++nt) slot->ub[nt][warp][lane] = *reinterpret_cast<const float2*>(st + (8 * nt + g) * KP + 2 * r);
    }
}

// ---- scan of one head, 16 VT of its 64 value columns ------------------------------------------------------------------------------------
// Two outputs of one mma tile (rows g and g + 8, k = 2 r and 2 r + 1 of k block `line`) as left factor
__device__ __forceinline__ void put_left(uint4* line, int g, int r, const float* c) {
    uint2* p = reinterpret_cast<uint2*>(line + g * 4 + ((2 * r) & 3)) + (r >> 1);
    p[0] = make_uint2(tf(c[0]), tf(c[2]));
    p[2] = make_uint2(tf(c[1]), tf(c[3]));
}

template <int H, int VT, bool PIPE, bool TURBO = false, class Storage>
__device__ __forceinline__ void scan_chain(const Args& a, Storage& s, int& next, const int head, const int part) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, r = lane & 3;
    static_assert(!TURBO || (PIPE && VT == 4));
    const int v_base = part * VT * 16;
    uint32_t* ready = a.ctl->ready[head];
    auto seq = [&](int c) { return a.seq_base + static_cast<uint32_t>(c - a.s0) + 1u; };
    auto wait_for = [&](int c) { const uint32_t *flag = &ready[TURBO ? (c & 3) : c % a.ring], want = seq(c); wait_until([=] { return ld_acquire(flag) == want; }); };

    // The state stays in registers as FP32: 16 of the 128 key columns per warp. Shared memory has it as TF32.
    float st[VT][2][4];
    float* gst = a.ssm + (static_cast<int64_t>(head) * VD + v_base) * KD;
    #pragma unroll
    for (int mt = 0; mt < VT; ++mt) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const float* p = gst + (mt * 16 + g) * KD + (warp * 2 + ni) * 8 + 2 * r;
            const float2 lo = *reinterpret_cast<const float2*>(p), hi = *reinterpret_cast<const float2*>(p + 8 * KD);
            st[mt][ni][0] = lo.x; st[mt][ni][1] = lo.y; st[mt][ni][2] = hi.x; st[mt][ni][3] = hi.y;
            put_left(s.S[mt][warp * 2 + ni], g, r, st[mt][ni]);
        }
    }
    uint4 wq[8];
    auto load_first = [&](int c) {
        const Slot* sl = a.slots + head * (TURBO ? 4 : a.ring) + (TURBO ? (c & 3) : c % a.ring);
        #pragma unroll
        for (int q = 0; q < 8; ++q) wq[q] = __ldcg(&sl->wq[warp][q][lane]);
    };
    if (PIPE && tid == 0) wait_for(a.s0);
    __syncthreads();
    load_first(a.s0);

    for (int c = a.s0; c < a.s1; ++c) {
        const Slot* sl = a.slots + head * (TURBO ? 4 : a.ring) + (TURBO ? (c & 3) : c % a.ring);
        const bool more = c + 1 < a.s1;

        // Phase 1: S W^T (warps 0..5) and S Q_dec^T (warps 6 and 7). The four-slot scan
        // polls once before the products, then consumes each W/Q fragment across all four tiles.
        if (TURBO && tid == 0) next = more && ld_acquire(&ready[(c + 1) & 3]) == seq(c + 1);
        constexpr int rows = TURBO ? 4 : 2;
        float o[VT][4] = {};
        #pragma unroll
        for (int two = 0; two < VT; two += rows) {
            float2 ub[2 * rows] = {};
            if (warp < 6) {
                #pragma unroll
                for (int j = 0; j < 2 * rows; ++j) ub[j] = __ldcg(&sl->ub[warp][v_base / 8 + 2 * two + j][lane]);
            }
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const uint4 b = wq[ks >> 1];
                #pragma unroll
                for (int mt = two; mt < two + rows; ++mt) mma(o[mt], s.S[mt][ks][lane], (ks & 1) ? b.z : b.x, (ks & 1) ? b.w : b.y);
            }
            if (warp < 6) {
                #pragma unroll
                for (int mt = two; mt < two + rows; ++mt) {
                    const float2 u0 = ub[2 * (mt - two)], u1 = ub[2 * (mt - two) + 1];
                    const float u[4] = {u0.x - o[mt][0], u0.y - o[mt][1], u1.x - o[mt][2], u1.y - o[mt][3]};
                    put_left(s.U[mt][warp], g, r, u);
                }
            }
        }
        if constexpr (TURBO) {
            if (warp >= 6) {
                #pragma unroll
                for (int mt = 1; mt < VT; ++mt)
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) s.q[mt - 1][k][tid - 192] = o[mt][k];
            }
        }
        // Second set of right factors, on its way while the block gathers
        uint4 kb[2][3], mb[3] = {};
        #pragma unroll
        for (int q = 0; q < 3; ++q) {
            kb[0][q] = __ldcg(&sl->km[warp * 2][q][lane]);
            kb[1][q] = __ldcg(&sl->km[warp * 2 + 1][q][lane]);
            if (warp >= 6) mb[q] = __ldcg(&sl->km[10 + warp][q][lane]);
        }
        const float g_end = __ldcg(&sl->g_end);
        if (PIPE && !TURBO && tid == 0) next = more && ld_acquire(&ready[(c + 1) % a.ring]) == seq(c + 1);    // as long on its way as the loads above
        __syncthreads();
        const bool early = more && (!PIPE || next != 0);

        // All readers of this slot have crossed the barrier. The four-slot kernel has one
        // consumer per head. Publish its credit while the other warps update the state.
        // Mirror the final sequence so a later V32 launch can use both counters.
        if (TURBO && tid == 0) {
            st_release(&a.ctl->done[head][part], seq(c));
            if (!more) st_release(&a.ctl->done[head][1], seq(c));
        }

        // Phase 2: S = g S + U K_end (all warps) and the output S Q_dec^T + U M_attn^T (warps 6 and 7)
        const int tau0 = c * B + (warp - 6) * 8 + 2 * r;
        __nv_bfloat16* row = a.out + static_cast<int64_t>(tau0) * (H * VD) + head * VD + v_base + g;
        constexpr int batch = TURBO ? 1 : 2;
        #pragma unroll
        for (int two = 0; two < VT; two += batch) {
            float o2[batch][4] = {};
            #pragma unroll
            for (int mt = two; mt < two + batch; ++mt) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) { st[mt][0][k] = g_end * st[mt][0][k]; st[mt][1][k] = g_end * st[mt][1][k]; }
            }
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                const uint4 b0 = kb[0][ks >> 1], b1 = kb[1][ks >> 1], bm = mb[ks >> 1];
                const bool out_tile = warp == 7 || (warp == 6 && ks < 3);   // M_attn is zero behind the row's own keys: rows 0..7 end at key 23
                #pragma unroll
                for (int mt = two; mt < two + batch; ++mt) {
                    const uint4 u = s.U[mt][ks][lane];
                    mma(st[mt][0], u, (ks & 1) ? b0.z : b0.x, (ks & 1) ? b0.w : b0.y);
                    mma(st[mt][1], u, (ks & 1) ? b1.z : b1.x, (ks & 1) ? b1.w : b1.y);
                    if (!TURBO && out_tile) mma(o2[mt - two], u, (ks & 1) ? bm.z : bm.x, (ks & 1) ? bm.w : bm.y);
                }
            }
            #pragma unroll
            for (int mt = two; mt < two + batch; ++mt) {
                put_left(s.S[mt][warp * 2], g, r, st[mt][0]);
                put_left(s.S[mt][warp * 2 + 1], g, r, st[mt][1]);
            }
            if (warp >= 6) {
                if constexpr (TURBO) {
                    // Run the triangular product separately. This keeps warp predicates
                    // out of the state MMAs and preserves both accumulation orders.
                    if (two > 0) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) o[two][k] = s.q[two - 1][k][tid - 192];
                    }
                    #pragma unroll
                    for (int ks = 0; ks < 6; ++ks) {
                        if (ks == 3 && warp == 6) break;
                        const uint4 bm = mb[ks >> 1];
                        mma(o2[0], s.U[two][ks][lane], (ks & 1) ? bm.z : bm.x, (ks & 1) ? bm.w : bm.y);
                    }
                }
                #pragma unroll
                for (int mt = two; mt < two + batch; ++mt) {
                    if (tau0 < a.T) {
                        row[mt * 16]     = __float2bfloat16(o[mt][0] + o2[mt - two][0]);
                        row[mt * 16 + 8] = __float2bfloat16(o[mt][2] + o2[mt - two][2]);
                    }
                    if (tau0 + 1 < a.T) {
                        row[H * VD + mt * 16]     = __float2bfloat16(o[mt][1] + o2[mt - two][1]);
                        row[H * VD + mt * 16 + 8] = __float2bfloat16(o[mt][3] + o2[mt - two][3]);
                    }
                }
            }
        }
        if (early) load_first(c + 1);
        if (PIPE && tid == 0) {
            // Everything of chunk c was loaded before the barrier above
            if constexpr (!TURBO) {
                st_release(&a.ctl->done[head][part], seq(c));
                if (VT == 4) st_release(&a.ctl->done[head][1], seq(c));
            }
            if (more && !early) wait_for(c + 1);
        }
        __syncthreads();
        if (more && !early) load_first(c + 1);
    }

    #pragma unroll
    for (int mt = 0; mt < VT; ++mt) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            float* p = gst + (mt * 16 + g) * KD + (warp * 2 + ni) * 8 + 2 * r;
            *reinterpret_cast<float2*>(p)          = make_float2(st[mt][ni][0], st[mt][ni][1]);
            *reinterpret_cast<float2*>(p + 8 * KD) = make_float2(st[mt][ni][2], st[mt][ni][3]);
        }
    }
}

// Modes 1 and 2: blocks 0 .. n_scan - 1 scan chunks s0 .. s1 - 1, the others prepare one chunk of one head each. No block waits for another.
template <int H, int VT>
__launch_bounds__(256, 2)
__global__ void gdp_wy3_macro_kernel(const Args a) {
    __shared__ Smem<VT> s;
    const int b = blockIdx.x;
    if (b < a.n_scan) {
        scan_chain<H, VT, false>(a, s.s, s.next, b % H, b / H);
        return;
    }
    const int i = b - a.n_scan, c = a.p0 + i / H, head = i % H;
    if (c < a.p1) prep_chunk<H>(a, s.p, head, c, a.slots + head * a.ring + c % a.ring, nullptr);
}

// Mode 3: the first n_scan blocks that start become scan blocks, the others prepare chunks in order until none is left. A slot of the ring is used
// again when the scan has left it. Everything goes on as soon as n_scan + 1 blocks are resident, whatever else runs on the GPU.
template <int H, int VT>
__launch_bounds__(256, 2)
__global__ void gdp_wy3_pipe_kernel(const Args a) {
    __shared__ Smem<VT> s;
    const int tid = threadIdx.x;
    if (tid == 0) s.word = static_cast<int>(atomicAdd(&a.ctl->start, 1u) - a.start_base);
    __syncthreads();
    const int me = s.word;
    if (me < a.n_scan) {
        scan_chain<H, VT, true>(a, s.s, s.next, me % H, me / H);
        return;
    }
    const int tasks = (a.s1 - a.s0) * H;
    uint32_t ticket = 0;
    __syncthreads();                                // `word` is written again below
    if (tid == 0) ticket = atomicAdd(&a.ctl->task, 1u);
    for (;;) {
        if (tid == 0) {
            const int k = static_cast<int>(ticket - a.task_base);
            if (k < tasks) {
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    const uint32_t *flag = &a.ctl->done[k % H][part], base = a.seq_base;
                    const int need = k / H - a.ring;
                    wait_until([=] { return static_cast<int>(ld_acquire(flag) - base) > need; });
                }
            }
            s.word = k;
        }
        __syncthreads();
        const int k = s.word;
        if (k >= tasks) break;
        const int c = a.s0 + k / H, head = k % H, at = c % a.ring;
        prep_chunk<H>(a, s.p, head, c, a.slots + head * a.ring + at, &ticket);
        __syncthreads();
        if (tid == 0) st_release(&a.ctl->ready[head][at], a.seq_base + static_cast<uint32_t>(c - a.s0) + 1u);
    }
}

__launch_bounds__(256, 2)
__global__ void gdp_wy3_turbo_kernel(const Args a) {
    constexpr int H = WY3_HEADS;
    __shared__ TurboSmem s;
    const int tid = threadIdx.x;
    if (tid == 0) s.word = static_cast<int>(atomicAdd(&a.ctl->start, 1u) - a.start_base);
    __syncthreads();
    const int me = s.word;
    if (me < a.n_scan) {
        scan_chain<H, 4, true, true>(a, s.s, s.next, me % H, me / H);
        return;
    }
    const int tasks = (a.s1 - a.s0) * H;
    uint32_t ticket = 0;
    __syncthreads();                                // `word` is written again below
    if (tid == 0) ticket = atomicAdd(&a.ctl->task, 1u);
    for (;;) {
        if (tid == 0) {
            const int k = static_cast<int>(ticket - a.task_base);
            if (k < tasks) {
                const uint32_t *flag = &a.ctl->done[k % H][0], base = a.seq_base;
                const int need = k / H - 4;
                wait_until([=] { return static_cast<int>(ld_acquire(flag) - base) > need; });
            }
            s.word = k;
        }
        __syncthreads();
        const int k = s.word;
        if (k >= tasks) break;
        const int c = a.s0 + k / H, head = k % H, at = c & 3;
        prep_chunk<H>(a, s.p, head, c, a.slots + head * 4 + at, &ticket);
        __syncthreads();
        if (tid == 0) st_release(&a.ctl->ready[head][at], a.seq_base + static_cast<uint32_t>(c - a.s0) + 1u);
    }
}

struct State {
    int sms = 0;
    Ctl* ctl = nullptr;
    uint32_t start = 0, task = 0, seq = 0;
};
State g_wy3;
int   g_part = 0, g_sms_for_test = 0;

template <int H, int VT>
void launch(Args a, int mode, int macro, int seg_rows, int free_blocks, int max_ring, cudaStream_t stream) {
    const int sms = g_sms_for_test > 0 ? g_sms_for_test : g_wy3.sms;
    const int chunks = (a.T + B - 1) / B, n_scan = H * 4 / VT, room = 2 * sms - free_blocks - n_scan;
    if (mode == 3 && 2 * sms < n_scan + 8) mode = 2;            // two blocks per SM: all scan blocks and a few others have to be resident at once
    if (mode == 3) {
        a.n_scan = n_scan;
        a.ring   = macro > 0 ? macro : std::min(max_ring, 6);
        const auto kernel = VT == 4 && a.ring == 4 && af(AF_WY3_PF_TURBO)
            ? gdp_wy3_turbo_kernel : gdp_wy3_pipe_kernel<H, VT>;
        const int seg = seg_rows > 0 ? std::max(1, seg_rows / B) : chunks;
        for (int c = 0; c < chunks; c += seg) {
            a.s0 = c; a.s1 = std::min(chunks, c + seg);
            // A rest that is shorter than half a segment goes with the last one
            if (chunks - a.s1 < seg / 2) a.s1 = chunks;
            const int tasks = (a.s1 - a.s0) * H, workers = std::min(std::max(room, 8), tasks);
            a.start_base = g_wy3.start; a.task_base = g_wy3.task; a.seq_base = g_wy3.seq;
            // The counters below may only move when the ones on the GPU will. The result of this launch and not cudaGetLastError(), which would also
            // find errors that somebody else has made and ignored
            void* args[] = {&a};
            NC_CUDA_CHECK(cudaLaunchKernel(kernel, dim3(n_scan + workers), dim3(256), args, 0, stream));
            g_wy3.start += static_cast<uint32_t>(n_scan + workers);
            g_wy3.task  += static_cast<uint32_t>(tasks + workers);      // every worker ends with one number past the last chunk
            g_wy3.seq   += static_cast<uint32_t>(a.s1 - a.s0);
            if (a.s1 == chunks) break;
        }
        return;
    }
    if (mode == 2) {
        if (macro <= 0) macro = std::max(1, room / H);
        macro  = std::min(macro, max_ring / 2);
        a.ring = 2 * macro;
        for (int c = 0; c < chunks + macro; c += macro) {               // prepares c .. c + macro - 1, scans the macro before
            a.p0 = std::min(c, chunks); a.p1 = std::min(c + macro, chunks);
            a.s0 = c - macro; a.s1 = std::min(c, chunks);
            a.n_scan = c > 0 ? n_scan : 0;
            gdp_wy3_macro_kernel<H, VT><<<a.n_scan + (a.p1 - a.p0) * H, 256, 0, stream>>>(a);
        }
        return;
    }
    if (macro <= 0) macro = 4;
    macro = std::min(macro, max_ring);
    a.ring = macro;
    for (int c = 0; c < chunks; c += macro) {
        a.p0 = a.s0 = c; a.p1 = a.s1 = std::min(c + macro, chunks);
        a.n_scan = 0;
        if (g_part != 2) gdp_wy3_macro_kernel<H, VT><<<(a.p1 - a.p0) * H, 256, 0, stream>>>(a);
        a.n_scan = n_scan;
        if (g_part != 1) gdp_wy3_macro_kernel<H, VT><<<n_scan, 256, 0, stream>>>(a);
    }
}

} // namespace

void set_gdp_wy_part_for_bench(int part) { g_part = part; }
int  gdp_wy_part_for_bench() { return g_part; }
void set_gdp_wy3_sms_for_test(int sms) { g_sms_for_test = sms; }

bool af_gdp_wy3(const __nv_bfloat16* qkv_in, int in_row_stride, const __nv_bfloat16* conv_w, const __nv_bfloat16* conv_state,
                const __nv_bfloat16* decay_beta, const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, float* ssm_state,
                __nv_bfloat16* out, int T, cudaStream_t stream, int n_heads, float decay_lower_bound, void* slab, size_t slab_bytes) {
    const int mode = static_cast<int>(af(AF_GDP_WY3));
    if (mode == 0 || n_heads != WY3_HEADS || T < B) return false;
    // The counters of mode 3 are host state, a captured launch would repeat old ones. Prefill does not run in graphs.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return false;
    const int max_ring = std::min<int>(MAX_RING, static_cast<int>(slab_bytes / (sizeof(Slot) * WY3_HEADS)));
    if (max_ring < 2) return false;
    if (g_wy3.sms == 0) {
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        NC_CUDA_CHECK(cudaMalloc(&g_wy3.ctl, sizeof(Ctl)));
        NC_CUDA_CHECK(cudaMemsetAsync(g_wy3.ctl, 0, sizeof(Ctl), stream));
        g_wy3.sms = prop.multiProcessorCount;
        cudaFuncSetAttribute(gdp_wy3_macro_kernel<WY3_HEADS, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gdp_wy3_macro_kernel<WY3_HEADS, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gdp_wy3_pipe_kernel<WY3_HEADS, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gdp_wy3_turbo_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gdp_wy3_pipe_kernel<WY3_HEADS, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    Args a{};
    a.qkv = qkv_in; a.conv_w = conv_w; a.conv_state = conv_state; a.db = decay_beta; a.A_log = A_log; a.dt_bias = dt_bias;
    a.ssm = ssm_state; a.out = out; a.slots = static_cast<Slot*>(slab); a.ctl = g_wy3.ctl; a.rs = in_row_stride; a.T = T; a.dlb = decay_lower_bound;
    const int macro = std::min(static_cast<int>(af(AF_GDP_WY3_RING)), max_ring), seg = static_cast<int>(af(AF_GDP_WY3_SEG)), spare = static_cast<int>(af(AF_GDP_WY3_FREE));
    if (af(AF_GDP_WY3_V32) != 0) launch<WY3_HEADS, 2>(a, mode, macro, seg, spare, max_ring, stream);
    else                         launch<WY3_HEADS, 4>(a, mode, macro, seg, spare, max_ring, stream);
    return true;
}

} // namespace nc
// [/AF]
