// AF_SMQA_V3, AF_SMQA_SEG, AF_SMQA_PF and AF_DSA_PIPE: prefill kernels of the sparse attention and of its index.
//
// What limits sparse_mqa_fp8_attn_tc_v2_kernel, counted for 16384 rows of 2048 selected keys:
//   - tensor cores: 16.8 M multiplies per row, 4.5 ms at 512 per clock and SM. Not the limit.
//   - before every tile of 32 keys each warp loads eight positions and eight page numbers one after the other, every load behind a branch
//     on the result of the one before. The first one misses the caches, because the list of a row (8 KB) is read once. The warp can not
//     do anything else meanwhile. AF_SMQA_V3 reads and translates the whole list of the row up front.
//   - every row reads 1.08 MB of keys and values, 17.7 GB per chunk, from a history of 77 MB at 128K. The L2 holds 24 MB, so most of it
//     comes from memory. AF_SMQA_SEG cuts the list of a row into segments and runs segment s of a few hundred rows before segment s + 1 of
//     any of them. The scorer appends positions while it walks the history, so equal places in the lists of neighbouring rows
//     are near each other in the history, and a group of rows reads each key from memory about once. The partial sums go through
//     memory as FP32, therefore every bit stays.

#include "af_smqa_prefill.cuh"
#include "af_knobs.h"
#include "nc_kernels.cuh"
#include "nc_types.h"

#include <cfloat>
#include <cuda_fp16.h>

namespace nc {

namespace {

constexpr int ROW_B = SPARSE_MQA_FP8_ROW_BYTES;      // 528: K 256, V 256, two scales of K, two of V
constexpr int HD = 256, NH = 16, QKV_W = NH * HD + 2 * HD, BK = 32, TOPK = 2048;
constexpr uint32_t NONE = 0xFFFFFFFFu;

__device__ __forceinline__ uint32_t fp8x2_to_f16x2(uint32_t raw2) {
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(static_cast<uint16_t>(raw2)));
    return out;
}
__device__ __forceinline__ void mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_fp8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int L2>
__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool ok) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int      n = ok ? 16 : 0;   // 0 = fill with zeros
    if constexpr (L2 == 256) asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(n));
    else                     asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n"); }

__device__ __forceinline__ float wmax(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ float wsum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ uint32_t page_of(const uint32_t* table, int logical) { return table ? table[logical] : static_cast<uint32_t>(logical); }

__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release(uint32_t* p, uint32_t v) { asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ float4 ld_l2(const float4* p) {      // written by another SM: do not look into the L1
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v;
}

// ---- AF_SMQA_V3 -----------------------------------------------------------------------------------------------------------------------

constexpr int STATE_B = NH * HD * 4 + NH * 2 * 4;    // sums [16][256], largest exponent and sum of weights per head
constexpr int RING_EXTRA = 128;                      // a slot is taken again a whole group of rows after its last use

struct Seg {
    uint8_t*  state;                                 // [ring] STATE_B
    uint32_t* done;                                  // [ring] segments finished in this slot since the launch
    uint32_t* ticket;                                // order in which blocks take their work, whatever the order of their start
    int rows, tiles, count, ring;                    // rows per group, tiles per segment, segments per row, slots
};

// NW = 4: the split of the work of v2. NW = 8: twice the warps, each with half of the chain of multiplies and half of the heads.
// 48.5 KB of static shared memory, so two blocks fit into an SM like before.
template <int NW, bool SEG>
__global__ void __launch_bounds__(NW * 32, 2) af_smqa_v3_kernel(
    const __nv_bfloat16* __restrict__ qkv, const uint8_t* __restrict__ kv_cache, const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out, int T, int start_pos, const uint32_t* __restrict__ page_table, int ahead, Seg sg)
{
    constexpr int NT = NW * 32, HPW = NH / NW, RPW = BK / NW, GPW = 8 / NW, KS = 8 * GPW, HALVES = 8 / NW;   // GPW: halves of the head dim per warp
    constexpr float SCALE_LOG2 = 0.0625f * 1.4426950408889634f;

    __align__(16) __shared__ uint8_t  s_KV[2][BK][ROW_B];        // 33,792 B
    __align__(16) __shared__ uint32_t s_row[TOPK];               //  8,192 B  row in the pool of every selected key, NONE without one
    __align__(16) __shared__ float    s_G[2][NH][BK];            //  4,096 B  Q K^T per half of the head dim, XOR layout
    __align__(16) __shared__ __half   s_P[2][NH][BK];            //  2,048 B  weights times relative scale of V, XOR layout
    __shared__ float s_rel[2][BK], s_alpha[NH], s_l[NH], s_qmax[NW], s_vs_max[2];
    __shared__ uint32_t s_item;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, r = lane & 3;

    int t = blockIdx.x, seg = 0;
    if constexpr (SEG) {
        if (tid == 0) s_item = atomicAdd(sg.ticket, 1u);
        __syncthreads();
        const int b = static_cast<int>(s_item), group = b / (sg.rows * sg.count), t0 = group * sg.rows;
        const int nr = min(sg.rows, T - t0), k = b - t0 * sg.count;
        seg = k / nr;
        t = t0 + k - seg * nr;
    }
    const int max_pos = start_pos + t, n_sel = min(max_pos + 1, TOPK), tiles = (n_sel + BK - 1) / BK;
    const int kt0 = SEG ? min(seg * sg.tiles, tiles) : 0, kt1 = SEG ? min(kt0 + sg.tiles, tiles) : tiles;
    const bool last = !SEG || seg == sg.count - 1;
    const bool listed = max_pos >= TOPK;                         // below that every earlier position is selected
    const int n = (kt1 - kt0) * BK, k0 = kt0 * BK;
    const int32_t* sel = topk_indices + static_cast<int64_t>(t) * TOPK + k0;

    // The list of selected positions and the query are on the way at the same time
    for (int i = tid * 4; i < n; i += NT * 4) cp16<128>(&s_row[i], sel + i, listed);
    cp_commit();
    constexpr int QW = NH * HD / 2 / NT;
    uint32_t qw[QW];
    const uint32_t* q_src = reinterpret_cast<const uint32_t*>(qkv + static_cast<int64_t>(t) * QKV_W);
    #pragma unroll
    for (int i = 0; i < QW; ++i) qw[i] = q_src[i * NT + tid];
    auto lo = [](uint32_t w) { return __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(w & 0xffffu))); };
    auto hi = [](uint32_t w) { return __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(w >> 16))); };
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < QW; ++i) amax = fmaxf(amax, fmaxf(fabsf(lo(qw[i])), fabsf(hi(qw[i]))));
    amax = wmax(amax);
    if (lane == 0) s_qmax[warp] = amax;
    cp_wait_all();
    __syncthreads();

    float q_amax = s_qmax[0];
    #pragma unroll
    for (int w = 1; w < NW; ++w) q_amax = fmaxf(q_amax, s_qmax[w]);
    const float q_scale = fmaxf(q_amax * (1.0f / 256.0f), 1e-6f);
    const float inv_q_scale = 1.0f / q_scale;
    const float qk_scale = q_scale * SCALE_LOG2;
    __half2* s_Q = reinterpret_cast<__half2*>(&s_KV[1][0][0]);   // [16][128] pairs, only until the fragments are in registers
    #pragma unroll
    for (int i = 0; i < QW; ++i) s_Q[i * NT + tid] = __halves2half2(__float2half(lo(qw[i]) * inv_q_scale), __float2half(hi(qw[i]) * inv_q_scale));

    // Positions to rows of the pool, eight at a time so that the loads of the page table overlap
    for (int i = tid; i < n; i += NT * 8) {
        uint32_t pg[8];
        int pos[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = i + j * NT;
            const bool in = k < n && k0 + k < n_sel;
            const int p = !in ? -1 : listed ? static_cast<int>(s_row[k]) : k0 + k;
            pos[j] = p >= 0 && p <= max_pos ? p : -1;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) pg[j] = page_of(page_table, max(pos[j], 0) >> 8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = i + j * NT;
            if (k < n) s_row[k] = pos[j] < 0 ? NONE : (pg[j] << 8) + static_cast<uint32_t>(pos[j] & 255);
        }
    }
    __syncthreads();

    auto issue = [&](int st, int kt) {
        const uint32_t* rows = &s_row[(kt - kt0) * BK];
        #pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int k = warp * RPW + i;
            const uint32_t u = rows[k];
            const bool ok = u != NONE;
            cp16<256>(&s_KV[st][k][lane * 16], kv_cache + static_cast<size_t>(ok ? u : 0u) * ROW_B + lane * 16, ok);
        }
        if (lane < RPW) {
            const int k = warp * RPW + lane;
            const uint32_t u = rows[k];
            const bool ok = u != NONE;
            cp16<128>(&s_KV[st][k][512], kv_cache + static_cast<size_t>(ok ? u : 0u) * ROW_B + 512, ok);
        }
        // Start the way from memory to L2 for a later tile. Four lines cover 512 of the 528 bytes, the scales come with the next row or late
        if (ahead > 0 && kt + ahead < kt1) {
            const uint32_t u = s_row[(kt + ahead - kt0) * BK + ((tid >> 2) & 31)];
            if (u != NONE && tid < 128) asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(kv_cache + static_cast<size_t>(u) * ROW_B + r * 128));
        }
        cp_commit();
    };
    if (n > 0) issue(0, kt0);

    const int d_half = NW == 8 ? (warp & 1) * HD / 2 : 0;
    uint32_t q_frag[KS][4];
    #pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(s_Q) + g * (HD / 2) + (d_half + ks * 16) / 2 + r;
        q_frag[ks][0] = q0[0];
        q_frag[ks][1] = q0[8 * HD / 2];
        q_frag[ks][2] = q0[4];
        q_frag[ks][3] = q0[8 * HD / 2 + 4];
    }

    float m_i[HPW], l_i[HPW], o_acc[HALVES][4][4];
    #pragma unroll
    for (int i = 0; i < HPW; ++i) { m_i[i] = -FLT_MAX; l_i[i] = 0.0f; }
    #pragma unroll
    for (int h = 0; h < HALVES; ++h)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { o_acc[h][j][0] = 0.0f; o_acc[h][j][1] = 0.0f; o_acc[h][j][2] = 0.0f; o_acc[h][j][3] = 0.0f; }

    const int slot = SEG ? t % sg.ring : 0;
    const uint32_t turn = SEG ? static_cast<uint32_t>(t / sg.ring * sg.count + seg) : 0u;
    float4* st_acc = SEG ? reinterpret_cast<float4*>(sg.state + static_cast<size_t>(slot) * STATE_B) : nullptr;
    float*  st_ml  = SEG ? reinterpret_cast<float*>(st_acc + NH * HD / 4) : nullptr;
    if constexpr (SEG) {
        if (turn != 0) {                                         // the segment before, or for the first one the last user of the slot
            if (tid == 0) while (ld_acquire(sg.done + slot) != turn) {}
            __syncthreads();
            if (seg > 0) {
                #pragma unroll
                for (int h = 0; h < HALVES; ++h)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float4 v = ld_l2(st_acc + (h * 4 + j) * NT + tid);
                        o_acc[h][j][0] = v.x; o_acc[h][j][1] = v.y; o_acc[h][j][2] = v.z; o_acc[h][j][3] = v.w;
                    }
                #pragma unroll
                for (int i = 0; i < HPW; i += 2) {
                    const float4 v = ld_l2(reinterpret_cast<const float4*>(st_ml) + (warp * HPW + i) / 2);
                    m_i[i] = v.x; l_i[i] = v.y; m_i[i + 1] = v.z; l_i[i + 1] = v.w;
                }
            }
        }
    }

    const int k_tile = NW == 8 ? (warp >> 1) * 8 : warp * 8;
    for (int kt = kt0; kt < kt1; ++kt) {
        const int cur = (kt - kt0) & 1;
        cp_wait_all();
        __syncthreads();                                         // this tile is complete, and nobody reads the other buffer any more
        if (kt + 1 < kt1) issue(cur ^ 1, kt + 1);

        // Phase 1: Q[16, 256] K[32, 256]^T, one sum per half of the head dim because each half has its own scale
        const uint8_t* k_ptr = s_KV[cur][k_tile + g];
        float acc[GPW][4];
        #pragma unroll
        for (int h = 0; h < GPW; ++h) { acc[h][0] = 0.0f; acc[h][1] = 0.0f; acc[h][2] = 0.0f; acc[h][3] = 0.0f; }
        #pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_ptr + d_half + ks * 16) + r;
            mma_f16(acc[ks >> 3], q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], fp8x2_to_f16x2(kp[0]), fp8x2_to_f16x2(kp[4]));
        }
        const int kc = (k_tile + 2 * r) ^ ((g & 3) << 3);
        #pragma unroll
        for (int h = 0; h < GPW; ++h) {
            const int half = NW == 8 ? (warp & 1) : h;
            *reinterpret_cast<float2*>(&s_G[half][g    ][kc]) = make_float2(acc[h][0], acc[h][1]);
            *reinterpret_cast<float2*>(&s_G[half][g + 8][kc]) = make_float2(acc[h][2], acc[h][3]);
        }
        const uint32_t* rows = &s_row[(kt - kt0) * BK];
        if (warp < 2) {
            const float vs = rows[lane] != NONE ? reinterpret_cast<const float*>(s_KV[cur][lane] + 520)[warp] : 0.0f;
            const float vmax = wmax(vs);
            const float inv = (vmax > 0.0f) ? (1.0f / vmax) : 0.0f;
            s_rel[warp][lane] = vs * inv;
            if (lane == 0) s_vs_max[warp] = vmax;
        }
        __syncthreads();

        // Phase 2: running softmax
        const float ks0 = reinterpret_cast<const float*>(s_KV[cur][lane] + 512)[0] * qk_scale;
        const float ks1 = reinterpret_cast<const float*>(s_KV[cur][lane] + 512)[1] * qk_scale;
        const bool  ok  = rows[lane] != NONE;
        const float rel0 = s_rel[0][lane], rel1 = s_rel[1][lane];
        #pragma unroll
        for (int i = 0; i < HPW; ++i) {
            const int h = warp * HPW + i, c = lane ^ ((h & 3) << 3), pc = lane ^ (((h >> 1) & 3) << 3);
            const float score = ok ? fmaf(s_G[0][h][c], ks0, s_G[1][h][c] * ks1) : -FLT_MAX;
            const float tile_max = wmax(score);
            const float m_new = fmaxf(m_i[i], tile_max);
            const float alpha = (m_i[i] == -FLT_MAX) ? 0.0f : exp2f(m_i[i] - m_new);
            const float p     = (score == -FLT_MAX) ? 0.0f : exp2f(score - m_new);
            const float tile_l = wsum(p);
            l_i[i] = l_i[i] * alpha + tile_l;
            m_i[i] = m_new;
            if (lane == 0) s_alpha[h] = alpha;
            s_P[0][h][pc] = __float2half(p * rel0);
            s_P[1][h][pc] = __float2half(p * rel1);
        }
        __syncthreads();

        // Phase 3: O = alpha O + vs_max (P V)
        const int v_half = warp / (NW / 2);
        const float vs_max = s_vs_max[v_half], alpha0 = s_alpha[g], alpha1 = s_alpha[g + 8];
        uint32_t pa[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c0 = (ks * 16 + 2 * r) ^ (((g >> 1) & 3) << 3), c1 = c0 ^ 8;
            pa[ks][0] = *reinterpret_cast<const uint32_t*>(&s_P[v_half][g    ][c0]);
            pa[ks][1] = *reinterpret_cast<const uint32_t*>(&s_P[v_half][g + 8][c0]);
            pa[ks][2] = *reinterpret_cast<const uint32_t*>(&s_P[v_half][g    ][c1]);
            pa[ks][3] = *reinterpret_cast<const uint32_t*>(&s_P[v_half][g + 8][c1]);
        }
        #pragma unroll
        for (int half = 0; half < HALVES; ++half) {
            const int vc = 256 + (warp * HALVES + half) * 32 + (g << 2);
            float pv[4][4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) { pv[j][0] = 0.0f; pv[j][1] = 0.0f; pv[j][2] = 0.0f; pv[j][3] = 0.0f; }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t r0 = *reinterpret_cast<const uint32_t*>(&s_KV[cur][ks * 16 + 2 * r    ][vc]);
                const uint32_t r1 = *reinterpret_cast<const uint32_t*>(&s_KV[cur][ks * 16 + 2 * r + 1][vc]);
                const uint32_t r2 = *reinterpret_cast<const uint32_t*>(&s_KV[cur][ks * 16 + 2 * r + 8][vc]);
                const uint32_t r3 = *reinterpret_cast<const uint32_t*>(&s_KV[cur][ks * 16 + 2 * r + 9][vc]);
                constexpr uint32_t PICK[4] = {0x0040u, 0x0051u, 0x0062u, 0x0073u};
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma_f16(pv[j], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], fp8x2_to_f16x2(__byte_perm(r0, r1, PICK[j])), fp8x2_to_f16x2(__byte_perm(r2, r3, PICK[j])));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o_acc[half][j][0] = fmaf(pv[j][0], vs_max, o_acc[half][j][0] * alpha0);
                o_acc[half][j][1] = fmaf(pv[j][1], vs_max, o_acc[half][j][1] * alpha0);
                o_acc[half][j][2] = fmaf(pv[j][2], vs_max, o_acc[half][j][2] * alpha1);
                o_acc[half][j][3] = fmaf(pv[j][3], vs_max, o_acc[half][j][3] * alpha1);
            }
        }
    }

    if (last) {
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < HPW; ++i) s_l[warp * HPW + i] = l_i[i];
        }
        __syncthreads();
        const float inv_l0 = (s_l[g    ] > 0.0f) ? (1.0f / s_l[g    ]) : 0.0f;
        const float inv_l1 = (s_l[g + 8] > 0.0f) ? (1.0f / s_l[g + 8]) : 0.0f;
        __nv_bfloat16* o_row = out + static_cast<int64_t>(t) * (NH * HD) + g * HD;
        #pragma unroll
        for (int half = 0; half < HALVES; ++half) {
            const int col = (warp * HALVES + half) * 32 + 8 * r;
            auto put = [&](int row, int e, float inv_l) {        // four neighbouring columns
                const __nv_bfloat162 a = __floats2bfloat162_rn(o_acc[half][0][e] * inv_l, o_acc[half][1][e] * inv_l);
                const __nv_bfloat162 b = __floats2bfloat162_rn(o_acc[half][2][e] * inv_l, o_acc[half][3][e] * inv_l);
                *reinterpret_cast<uint2*>(o_row + row * HD + col + (e & 1) * 4) =
                    make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
            };
            put(0, 0, inv_l0); put(0, 1, inv_l0); put(8, 2, inv_l1); put(8, 3, inv_l1);
        }
    } else {
        #pragma unroll
        for (int h = 0; h < HALVES; ++h)
            #pragma unroll
            for (int j = 0; j < 4; ++j) st_acc[(h * 4 + j) * NT + tid] = make_float4(o_acc[h][j][0], o_acc[h][j][1], o_acc[h][j][2], o_acc[h][j][3]);
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < HPW; i += 2) reinterpret_cast<float4*>(st_ml)[(warp * HPW + i) / 2] = make_float4(m_i[i], l_i[i], m_i[i + 1], l_i[i + 1]);
        }
    }
    if constexpr (SEG) {
        __syncthreads();
        if (tid == 0) st_release(sg.done + slot, turn + 1);
    }
}

// ---- AF_DSA_PIPE ----------------------------------------------------------------------------------------------------------------------
//
// dsa_prefill_persist_compact_kernel needs 8,700 cycles per tile of 64 keys and pair of blocks (bench of December 28, with AF_DSA_KHOIST).
// Its FP8 multiplies take 4,096 of them, at 1,024 multiplies per clock and SM. The rest:
//   - after the multiplies of a tile each group of four lanes asks an atomic counter for its place in the list, waits, asks for the next row
//     and waits again. Here the answer is used one tile later, while the next multiplies run.
//   - 16 load units per SM: a 4 byte load of a warp takes them two clocks, the 128 loads of Q per tile and warp 4,096 in total. Here Q lies in
//     the order of the operands and comes 16 bytes at a time, with half the clocks and a quarter of the instructions.
//   - two barriers per tile, now one: keys and scales go to registers right after it.

struct Cand { float score; uint32_t key; };

__device__ __forceinline__ uint32_t to_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return u ^ (-static_cast<int32_t>(u >> 31) | 0x80000000u);
}

constexpr int BQ = 32, DH = 8, KT = 64;
constexpr int DSA_SMEM = BQ * DH * 128 + 2 * KT * 128 + 2 * KT * 4;

__device__ __forceinline__ int af_dsa_pos(int start_pos, int q, int row_gap) { // [AF:AF_QP_DSA_BATCH]
    return start_pos + q + ((q >> 7) * row_gap);
} // [/AF]

__global__ void __launch_bounds__(256, 2) af_dsa_pipe_kernel(
    const uint8_t* __restrict__ q_fp8, const float* __restrict__ weights, const uint8_t* __restrict__ idx, const float* __restrict__ d_tau,
    Cand* __restrict__ cand, uint32_t* __restrict__ eq_keys, uint32_t* __restrict__ gt_cnt, uint32_t* __restrict__ eq_cnt, int cap,
    int T, int start_pos, int topk, int k_parts, const uint32_t* __restrict__ page_table, int row_gap)
{
    extern __shared__ __align__(16) uint8_t smem[];
    uint32_t* s_Q   = reinterpret_cast<uint32_t*>(smem);         // [32 rows][8 heads][2 pairs of 32 byte steps][4 lanes]{a, a + 16 bytes, the same of the next step}
    uint8_t*  s_K   = smem + BQ * DH * 128;                      // [2][64][128], 16 byte pieces swapped by key & 7
    float*    s_ksc = reinterpret_cast<float*>(s_K + 2 * KT * 128);

    const int t_base = blockIdx.x * BQ;
    if (t_base >= T) return;
    const int t_last = min(t_base + BQ, T) - 1;
    const int max_valid = af_dsa_pos(start_pos, t_last, row_gap) + 1; // [AF:AF_QP_DSA_BATCH] [/AF]
    if (max_valid <= topk) return;
    const int all_tiles = (max_valid + KT - 1) / KT, per_part = (all_tiles + k_parts - 1) / k_parts;
    const int tile0 = blockIdx.y * per_part, tile1 = min(tile0 + per_part, all_tiles);
    if (tile0 >= all_tiles) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wq = warp >> 2, wk = warp & 3, g = lane >> 2, r = lane & 3;

    // Word w of piece c (16 bytes) of a vector: step c / 2, first or second operand c & 1, lane w & 3
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int i = it * 256 + tid, vec = i >> 3, c = i & 7, tq = vec / DH;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (t_base + tq < T) v = *reinterpret_cast<const uint4*>(q_fp8 + (static_cast<int64_t>(t_base) * DH + vec) * 128 + c * 16);
        uint32_t* d = s_Q + vec * 32 + ((c >> 2) ^ (tq & 1)) * 16 + ((c >> 1) & 1) * 2 + (c & 1);
        d[0] = v.x; d[4] = v.y; d[8] = v.z; d[12] = v.w;
    }

    const int q0 = t_base + wq * 16 + g, q1 = q0 + 8;
    const int pos0 = af_dsa_pos(start_pos, q0, row_gap), pos1 = af_dsa_pos(start_pos, q1, row_gap); // [AF:AF_QP_DSA_BATCH] [/AF]
    const int lim0 = (q0 < T && pos0 + 1 > topk) ? pos0 : -1;
    const int lim1 = (q1 < T && pos1 + 1 > topk) ? pos1 : -1;
    const float tau0 = (q0 < T) ? d_tau[q0] : FLT_MAX, tau1 = (q1 < T) ? d_tau[q1] : FLT_MAX;
    float w0[DH], w1[DH];
    #pragma unroll
    for (int h = 0; h < DH; ++h) {
        w0[h] = (q0 < T) ? weights[static_cast<int64_t>(q0) * DH + h] : 0.0f;
        w1[h] = (q1 < T) ? weights[static_cast<int64_t>(q1) * DH + h] : 0.0f;
    }

    auto issue = [&](int st, int tile) {
        const int j0 = tile * KT, off = j0 & 255;
        const uint8_t* page = idx + static_cast<size_t>(page_of(page_table, j0 >> 8)) * INDEXER_PAGE_BYTES;
        const int c = tid & 7;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int k = pass * 32 + (tid >> 3);
            cp16<256>(s_K + (st << 13) + (k << 7) + ((c ^ (k & 7)) << 4), page + static_cast<size_t>(off + k) * 128 + (c << 4), j0 + k < max_valid);
        }
        if (tid < 16) cp16<128>(s_ksc + st * KT + tid * 4, page + INDEXER_PAGE_K_BYTES + static_cast<size_t>(off + tid * 4) * 4, true);
        cp_commit();
    };
    issue(0, tile0);

    // Entries that wait for their place in the list
    Cand* const row0 = cand + static_cast<size_t>(q0) * cap;
    Cand* const row1 = cand + static_cast<size_t>(q1) * cap;
    float old0[4], old1[4];
    uint32_t old_mask = 0u, old_off = 0u, old_base0 = 0u, old_base1 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { old0[i] = 0.0f; old1[i] = 0.0f; }
    const int kc = wk * 16 + 2 * r;                              // this lane scores keys kc, kc + 1, kc + 8, kc + 9 of a tile
    auto flush = [&](int tile) {                                 // entries of the tile before `tile`
        const uint32_t b0 = __shfl_sync(0xffffffffu, old_base0, 0, 4) + (old_off & 0xffu), b1 = __shfl_sync(0xffffffffu, old_base1, 0, 4) + (old_off >> 8);
        const uint32_t key = static_cast<uint32_t>((tile - 1) * KT + kc);
        if (old_mask == 0u) return;
        uint32_t p0 = b0, p1 = b1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t k = key + (i & 1) + (i >> 1) * 8;
            if (old_mask & (1u << i))  { if (p0 < static_cast<uint32_t>(cap)) row0[p0] = Cand{old0[i], k}; ++p0; }
            if (old_mask & (16u << i)) { if (p1 < static_cast<uint32_t>(cap)) row1[p1] = Cand{old1[i], k}; ++p1; }
        }
    };

    for (int tile = tile0; tile < tile1; ++tile) {
        const int cur = (tile - tile0) & 1;
        cp_wait_all();
        __syncthreads();                                         // everybody has read the other buffer, in the registers of the tile before
        if (tile + 1 < tile1) issue(cur ^ 1, tile + 1);

        uint32_t kf[2][4][2];
        float ksc[4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint8_t* kp = s_K + (cur << 13) + ((wk * 16 + nt * 8 + g) << 7) + 4 * r;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                kf[nt][ks][0] = *reinterpret_cast<const uint32_t*>(kp + (((ks * 2    ) ^ g) << 4));
                kf[nt][ks][1] = *reinterpret_cast<const uint32_t*>(kp + (((ks * 2 + 1) ^ g) << 4));
            }
            const float2 s = *reinterpret_cast<const float2*>(s_ksc + cur * KT + kc + nt * 8);
            ksc[nt * 2] = s.x; ksc[nt * 2 + 1] = s.y;
        }

        float tot[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) { tot[nt][0] = 0.0f; tot[nt][1] = 0.0f; tot[nt][2] = 0.0f; tot[nt][3] = 0.0f; }
        const uint32_t* qp = s_Q + (wq * 16 + g) * DH * 32 + r * 4;
        #pragma unroll
        for (int h = 0; h < DH; ++h) {
            float d[2][4];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) { d[nt][0] = 0.0f; d[nt][1] = 0.0f; d[nt][2] = 0.0f; d[nt][3] = 0.0f; }
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const uint32_t* at = qp + h * 32 + (pair ^ (g & 1)) * 16;
                const uint4 a = *reinterpret_cast<const uint4*>(at), b = *reinterpret_cast<const uint4*>(at + 8 * DH * 32);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_fp8(d[nt], a.x, b.x, a.y, b.y, kf[nt][pair * 2    ][0], kf[nt][pair * 2    ][1]);
                    mma_fp8(d[nt], a.z, b.z, a.w, b.w, kf[nt][pair * 2 + 1][0], kf[nt][pair * 2 + 1][1]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                tot[nt][0] = fmaf(w0[h], fmaxf(0.0f, d[nt][0]), tot[nt][0]);
                tot[nt][1] = fmaf(w0[h], fmaxf(0.0f, d[nt][1]), tot[nt][1]);
                tot[nt][2] = fmaf(w1[h], fmaxf(0.0f, d[nt][2]), tot[nt][2]);
                tot[nt][3] = fmaf(w1[h], fmaxf(0.0f, d[nt][3]), tot[nt][3]);
            }
        }

        flush(tile);

        const int j0 = tile * KT + kc;
        uint32_t gt = 0u, eq = 0u;                               // bits 0 to 3 row q0, 4 to 7 row q1
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = j0 + (i & 1) + (i >> 1) * 8;
            old0[i] = tot[i >> 1][i & 1] * ksc[i];
            old1[i] = tot[i >> 1][2 + (i & 1)] * ksc[i];
            if (j <= lim0) { gt |= old0[i] > tau0 ? 1u << i : 0u;  eq |= old0[i] == tau0 ? 1u << i : 0u; }
            if (j <= lim1) { gt |= old1[i] > tau1 ? 16u << i : 0u; eq |= old1[i] == tau1 ? 16u << i : 0u; }
        }
        // Counts of the lanes 0 to r of this group of four, both rows in one word
        const uint32_t mine = static_cast<uint32_t>(__popc(gt & 15u) + (__popc(gt >> 4) << 8));
        uint32_t upto = mine;
        uint32_t v = __shfl_up_sync(0xffffffffu, upto, 1, 4); upto += r >= 1 ? v : 0u;
        v = __shfl_up_sync(0xffffffffu, upto, 2, 4); upto += r >= 2 ? v : 0u;
        const uint32_t sum = __shfl_sync(0xffffffffu, upto, 3, 4);
        old_mask = gt; old_off = upto - mine;
        if (r == 0) {
            if (sum & 0xffu) old_base0 = atomicAdd(&gt_cnt[q0], sum & 0xffu);
            if (sum >> 8)    old_base1 = atomicAdd(&gt_cnt[q1], sum >> 8);
        }
        // Scores equal to the threshold: the sample behind it and its ties, a few per row and history
        if (eq != 0u) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (!(eq & (1u << i))) continue;
                const int q = i < 4 ? q0 : q1;
                if (*const_cast<const volatile uint32_t*>(&eq_cnt[q]) >= static_cast<uint32_t>(topk)) continue;
                const uint32_t p = atomicAdd(&eq_cnt[q], 1u);
                if (p < static_cast<uint32_t>(topk)) eq_keys[static_cast<size_t>(q) * topk + p] = static_cast<uint32_t>(j0 + (i & 1) + ((i >> 1) & 1) * 8);
            }
        }
    }
    flush(tile1);
}

// dsa_prefill_certify_topk_kernel: the same decisions, with one read of the scores and a parallel search of the 256 bins
template <int MAX>
__global__ void __launch_bounds__(256) af_dsa_certify_kernel(
    const Cand* __restrict__ cand, const uint32_t* __restrict__ eq_keys, const uint32_t* __restrict__ gt_cnt, const uint32_t* __restrict__ eq_cnt, int cap,
    int32_t* __restrict__ topk_indices, int32_t* __restrict__ repair_ids, uint32_t* __restrict__ repair_cnt, int T, int start_pos, int topk, int row_gap)
{
    const int q = blockIdx.x, tid = threadIdx.x, lane = tid & 31, len = af_dsa_pos(start_pos, q, row_gap) + 1; // [AF:AF_QP_DSA_BATCH] [/AF]
    if (q >= T) return;
    int32_t* dst = topk_indices + static_cast<int64_t>(q) * topk;
    if (len <= topk) {
        for (int i = tid; i < topk; i += 256) dst[i] = (i < len) ? i : -1;
        return;
    }
    const uint32_t gt = gt_cnt[q], eq = eq_cnt[q], K = static_cast<uint32_t>(topk);
    if (gt > static_cast<uint32_t>(cap) || gt + eq < K) {
        if (tid == 0) repair_ids[atomicAdd(repair_cnt, 1u)] = q;
        return;
    }
    const Cand* row = cand + static_cast<size_t>(q) * cap;
    if (gt < K) {
        for (uint32_t i = tid; i < gt; i += 256) dst[i] = static_cast<int32_t>(row[i].key);
        const uint32_t* re = eq_keys + static_cast<size_t>(q) * topk;
        for (uint32_t i = tid; i < K - gt; i += 256) dst[gt + i] = static_cast<int32_t>(re[i]);
        return;
    }

    __shared__ uint32_t hist[256], s_all[8], s_any[8], s_prefix, s_rem, s_written;
    uint32_t ord[MAX];                                           // 0 is below every score
    #pragma unroll
    for (int b = 0; b < MAX; b += 8) {
        #pragma unroll
        for (int i = b; i < b + 8; ++i) ord[i] = 0u;
        if (static_cast<uint32_t>(b * 256) >= gt) continue;      // most rows have 5,000 entries, not 12,288
        #pragma unroll
        for (int i = b; i < b + 8; ++i) {
            const uint32_t at = static_cast<uint32_t>(i * 256 + tid);
            const float s = row[at < gt ? at : 0u].score;
            ord[i] = at < gt ? to_ord(s) : 0u;
        }
    }
    // Entries lie above the threshold of the sample and share their first bits. Start behind those, and with fewer collisions
    uint32_t all = ~0u, any = 0u;
    #pragma unroll
    for (int b = 0; b < MAX; b += 8) {
        if (static_cast<uint32_t>(b * 256) >= gt) continue;
        #pragma unroll
        for (int i = b; i < b + 8; ++i) if (static_cast<uint32_t>(i * 256 + tid) < gt) { all &= ord[i]; any |= ord[i]; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { all &= __shfl_xor_sync(0xffffffffu, all, off); any |= __shfl_xor_sync(0xffffffffu, any, off); }
    if (lane == 0) { s_all[tid >> 5] = all; s_any[tid >> 5] = any; }
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < 8; ++w) { all &= s_all[w]; any |= s_any[w]; }
    int open = 32 - __clz(all ^ any);                            // low bits of the K-th score that are not known yet
    if (tid == 0) { s_prefix = open == 32 ? 0u : all >> open << open; s_rem = K; s_written = 0u; }

    while (open > 0) {
        const int shift = max(open - 8, 0);
        hist[tid] = 0u;
        __syncthreads();
        // The last digit may overlap bits that are known already. Entries that differ there were counted before, so compare all known bits
        const uint32_t mask = open == 32 ? 0u : ~((1u << open) - 1u), pfx = s_prefix & mask;
        #pragma unroll
        for (int b = 0; b < MAX; b += 8) {
            if (static_cast<uint32_t>(b * 256) >= gt) continue;
            #pragma unroll
            for (int i = b; i < b + 8; ++i)
                if (static_cast<uint32_t>(i * 256 + tid) < gt && (ord[i] & mask) == pfx) atomicAdd(&hist[(ord[i] >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (tid < 32) {                                          // lane 0 holds the eight highest bins
            uint32_t ls = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) ls += hist[255 - lane * 8 - k];
            uint32_t upto = ls;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) { const uint32_t v = __shfl_up_sync(0xffffffffu, upto, off); if (lane >= off) upto += v; }
            const uint32_t rem = s_rem;
            __syncwarp();
            if (upto - ls < rem && upto >= rem) {
                uint32_t left = rem - (upto - ls), bin = 0u;
                for (int k = 0; k < 8; ++k) {
                    const uint32_t c = hist[255 - lane * 8 - k];
                    if (c >= left) { bin = static_cast<uint32_t>(255 - lane * 8 - k); break; }
                    left -= c;
                }
                s_prefix = pfx | (bin << shift);
                s_rem = left;
            }
        }
        __syncthreads();
        open = shift;
    }
    __syncthreads();

    const uint32_t thresh = s_prefix, below = (1u << lane) - 1u;
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {                       // above the threshold first, then as many equal ones as fit
        #pragma unroll
        for (int b = 0; b < MAX; b += 8) {
            if (static_cast<uint32_t>(b * 256) >= gt) continue;
            #pragma unroll
            for (int i = b; i < b + 8; ++i) {
                const uint32_t at = static_cast<uint32_t>(i * 256 + tid);
                const bool take = at < gt && (pass == 0 ? ord[i] > thresh : ord[i] == thresh);
                const uint32_t m = __ballot_sync(0xffffffffu, take);
                if (m == 0u) continue;
                uint32_t base = 0u;
                if (lane == 0) base = atomicAdd(&s_written, static_cast<uint32_t>(__popc(m)));
                base = __shfl_sync(0xffffffffu, base, 0);
                const uint32_t p = base + static_cast<uint32_t>(__popc(m & below));
                if (take && p < K) dst[p] = static_cast<int32_t>(row[at].key);
            }
        }
        __syncthreads();
    }
}

} // namespace

size_t af_smqa_seg_bytes(int rows) { return static_cast<size_t>(rows + RING_EXTRA) * (STATE_B + 4) + 256; }

// Every segment reads the query again and moves 16 KB of sums per row out and back. Measured with 16,384 rows on one GX10: four segments
// cost 2.0 ms without a history and save 8.5 ms at 64K and 11 ms at 128K. With groups of 384 rows 6 to 16 segments were no faster than four.
// The limit is an estimate from a simulated cache: up to 20 MB (37,878 positions) whole rows stay in the 24 MB of the L2. Nothing between 8.7
// and 43 MB of history was measured, and nothing past 78 MB.
int af_smqa_auto_tiles(int start_pos, int T) {
    return (static_cast<int64_t>(start_pos) + T) * ROW_B <= 20'000'000 ? TOPK / BK : 16;
}

bool launch_af_smqa_prefill(
    const __nv_bfloat16* qkv, const uint8_t* kv_cache, const int32_t* topk_indices, __nv_bfloat16* out, int T, int start_pos, int topk,
    const uint32_t* page_table, void* scratch, size_t scratch_bytes, cudaStream_t stream)
{
    const int mode = static_cast<int>(af(AF_SMQA_V3));
    if (mode == 0 || topk != TOPK || T <= 0) return false;
    const int ahead = static_cast<int>(af(AF_SMQA_PF));
    static const bool carveout = [] {
        for (const void* f : {reinterpret_cast<const void*>(af_smqa_v3_kernel<4, false>), reinterpret_cast<const void*>(af_smqa_v3_kernel<4, true>),
                              reinterpret_cast<const void*>(af_smqa_v3_kernel<8, false>), reinterpret_cast<const void*>(af_smqa_v3_kernel<8, true>)})
            NC_CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        return true;
    }();
    (void)carveout;

    constexpr int TILES = TOPK / BK;
    int tiles = static_cast<int>(af(AF_SMQA_SEG)), rows = static_cast<int>(af(AF_SMQA_SEG_ROWS));
    if (tiles < 0) tiles = af_smqa_auto_tiles(start_pos, T);
    if (tiles == 0 || tiles >= TILES || T < 2 * rows || scratch == nullptr || scratch_bytes < af_smqa_seg_bytes(rows)) {
        if (mode == 1) af_smqa_v3_kernel<4, false><<<T, 128, 0, stream>>>(qkv, kv_cache, topk_indices, out, T, start_pos, page_table, ahead, Seg{});
        else           af_smqa_v3_kernel<8, false><<<T, 256, 0, stream>>>(qkv, kv_cache, topk_indices, out, T, start_pos, page_table, ahead, Seg{});
        return true;
    }
    Seg sg{};
    sg.rows = rows; sg.tiles = tiles; sg.count = (TILES + tiles - 1) / tiles; sg.ring = rows + RING_EXTRA;
    sg.state  = static_cast<uint8_t*>(scratch);
    sg.done   = reinterpret_cast<uint32_t*>(sg.state + static_cast<size_t>(sg.ring) * STATE_B);
    sg.ticket = sg.done + sg.ring;
    NC_CUDA_CHECK(cudaMemsetAsync(sg.done, 0, (static_cast<size_t>(sg.ring) + 1) * 4, stream));
    if (mode == 1) af_smqa_v3_kernel<4, true><<<T * sg.count, 128, 0, stream>>>(qkv, kv_cache, topk_indices, out, T, start_pos, page_table, ahead, sg);
    else           af_smqa_v3_kernel<8, true><<<T * sg.count, 256, 0, stream>>>(qkv, kv_cache, topk_indices, out, T, start_pos, page_table, ahead, sg);
    return true;
}

void launch_af_dsa_pipe(
    const uint8_t* q_fp8, const float* weights, const uint8_t* idx_k_cache, const AfDsaCands& c, int T_macro, int start_pos, int topk, int q_tiles, int k_parts,
    const uint32_t* page_table, cudaStream_t stream, int row_gap)
{
    static const bool ready = [] {
        const void* f = reinterpret_cast<const void*>(af_dsa_pipe_kernel);
        NC_CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, DSA_SMEM));
        NC_CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        return true;
    }();
    (void)ready;
    af_dsa_pipe_kernel<<<dim3(q_tiles, k_parts), 256, DSA_SMEM, stream>>>(
        q_fp8, weights, idx_k_cache, c.tau, static_cast<Cand*>(c.cand), c.eq_keys, c.gt_cnt, c.eq_cnt, c.cap, T_macro, start_pos, topk, k_parts, page_table, row_gap);
}

void launch_af_dsa_certify(const AfDsaCands& c, int32_t* topk_indices, int32_t* repair_ids, uint32_t* repair_cnt, int T_macro, int start_pos, int topk, cudaStream_t stream, int row_gap) {
    af_dsa_certify_kernel<48><<<T_macro, 256, 0, stream>>>(
        static_cast<const Cand*>(c.cand), c.eq_keys, c.gt_cnt, c.eq_cnt, c.cap, topk_indices, repair_ids, repair_cnt, T_macro, start_pos, topk, row_gap);
}

} // namespace nc
