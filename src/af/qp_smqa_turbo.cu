// AF_QP_SMQA_TURBO: SAME_BITS 32-head query-parallel SMQA prefill kernel with upfront index/page translation,
// register-resident query fragments, 4-stage cp.async KV pipeline, and L2-fitted key-list segmentation.
#include "af_qp_smqa.cuh"
#include "af_knobs.h"
#include "af_seq_plan.h"
#include "nc_types.h"

#include <algorithm>
#include <cfloat>
#include <cuda_fp16.h>
#include <mutex>

namespace nc {
namespace {

constexpr int N_HEADS   = 32;
constexpr int HEAD_DIM  = 256;
constexpr int BK        = 16;
constexpr int TOPK_MAX  = 2048;
constexpr int ROW_B     = SPARSE_MQA_FP8_ROW_BYTES; // 528
constexpr uint32_t NONE = 0xFFFFFFFFu;

// Saved state between segments of a 32-head row: o_acc [32][256] + (m_i, l_i) [32][2] = 33,024 B.
constexpr int QP_STATE_B    = N_HEADS * HEAD_DIM * 4 + N_HEADS * 2 * 4;
constexpr int QP_RING_EXTRA = 128;
constexpr int QP_SEG_ROWS   = 768; // 8 full 96-CTA waves on GB10 (28.22 MiB <= 48 MiB cand_buf)
constexpr int QP_SEG_TILES  = 32;  // 32 * 16 = 512 keys/segment (4 segments across 2048 keys)

struct QpSeg {
    uint8_t*  state;
    uint32_t* done;
    uint32_t* ticket;
    int rows, tiles, count, ring;
};

__device__ __forceinline__ uint32_t cvt_fp8x2_f16x2(uint16_t raw2) {
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(raw2));
    return out;
}

__device__ __forceinline__ void mma_16x8x16_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int L2>
__device__ __forceinline__ void qp_cp16(void* smem, const void* gmem, bool ok) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int      n = ok ? 16 : 0;
    if constexpr (L2 == 256) {
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(n));
    } else {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(n));
    }
}

__device__ __forceinline__ void qp_cp_commit() {
    asm volatile("cp.async.commit_group;\n");
}

template <int N_WAIT>
__device__ __forceinline__ void qp_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

__device__ __forceinline__ float qp_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float qp_halfwarp_max(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float qp_halfwarp_sum(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ uint32_t qp_page_of(const uint32_t* table, int logical) {
    return table ? table[logical] : static_cast<uint32_t>(logical);
}

__device__ __forceinline__ uint32_t qp_ld_acquire(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void qp_st_release(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ float4 qp_ld_l2(const float4* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float2 qp_ld_l2_f2(const float2* p) {
    float2 v;
    asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];"
                 : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory");
    return v;
}

template <bool SEG>
__global__ void __launch_bounds__(256, 2) af_qp_smqa_turbo_kernel(
    const __nv_bfloat16* __restrict__ qkv_owned,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices_owned,
    __nv_bfloat16* __restrict__ out_owned,
    int T_own, int T_full, int start_pos, int topk,
    int rank, int n_full_macros, int q_tail,
    const uint32_t* __restrict__ page_table,
    QpSeg sg)
{
    constexpr float SCALE_LOG2 = 0.0625f * 1.4426950408889634f;

    __align__(16) __shared__ uint8_t  s_KV[4][BK][ROW_B];        // 33,792 B (s_KV[2..3] aliases s_Q before loop; s_KV[0..1] aliases s_O after)
    __align__(16) __shared__ uint32_t s_row[TOPK_MAX];           //  8,192 B
    __shared__ float  s_S0[N_HEADS][16], s_S1[N_HEADS][16];      //  4,096 B
    __align__(16) __shared__ __half s_P0[N_HEADS][16];           //  1,024 B
    __align__(16) __shared__ __half s_P1[N_HEADS][16];           //  1,024 B
    __shared__ float  s_vs0_rel[BK], s_vs1_rel[BK], s_alpha[N_HEADS], s_l[N_HEADS], s_qmax[8], s_vs_max[2][2];
    __shared__ uint32_t s_item;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, r = lane & 3;

    int t = blockIdx.x, seg = 0;
    if constexpr (SEG) {
        if (tid == 0) s_item = atomicAdd(sg.ticket, 1u);
        __syncthreads();
        const int b = static_cast<int>(s_item), group = b / (sg.rows * sg.count), t0 = group * sg.rows;
        const int nr = min(sg.rows, T_own - t0), k = b - t0 * sg.count;
        seg = k / nr;
        t = t0 + k - seg * nr;
    }
    if (t >= T_own) return;

    const int slot = SEG ? (t % sg.ring) : 0;
    const uint32_t turn = SEG ? static_cast<uint32_t>((t / sg.ring) * sg.count + seg) : 0u;
    const bool last = !SEG || (seg == sg.count - 1);

    const int gt = seq_owned_to_global_row(t, rank, 2, n_full_macros, q_tail);
    auto out8 = [&](int idx) {
        constexpr int half_vecs = QpSmqa::q / 8;
        return reinterpret_cast<uint4*>(out_owned) + ((idx / half_vecs) * T_own + t) * half_vecs + idx % half_vecs;
    };
    if (gt >= T_full) {
        if constexpr (SEG) {
            if (turn != 0) {
                if (tid == 0) while (qp_ld_acquire(sg.done + slot) != turn) {}
                __syncthreads();
            }
            if (last) {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                for (int idx = tid; idx < (N_HEADS * HEAD_DIM) / 8; idx += 256) *out8(idx) = z;
            }
            __syncthreads();
            if (tid == 0) qp_st_release(sg.done + slot, turn + 1);
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (int idx = tid; idx < (N_HEADS * HEAD_DIM) / 8; idx += 256) *out8(idx) = z;
        }
        return;
    }

    const int max_valid_pos = start_pos + gt;
    const int eff_topk = min(max_valid_pos + 1, topk);
    const int all_tiles = (eff_topk + BK - 1) >> 4;
    const int kt0 = SEG ? min(seg * sg.tiles, all_tiles) : 0;
    const int kt1 = SEG ? min(kt0 + sg.tiles, all_tiles) : all_tiles;
    const int nb  = kt1 - kt0;
    const int n   = nb * BK;
    const int k0  = kt0 * BK;
    const bool listed = (max_valid_pos >= topk);

    // Stream selected positions into s_row while loading Q via 4 coalesced 128-bit vector reads.
    const int32_t* sel = topk_indices_owned + static_cast<int64_t>(t) * topk + k0;
    if (listed && n > 0) {
        for (int i = tid * 4; i < n; i += 256 * 4) qp_cp16<128>(&s_row[i], sel + i, true);
        qp_cp_commit();
    }

    const __nv_bfloat16* primary = qkv_owned + static_cast<int64_t>(t) * QpSmqa::qkv;
    const __nv_bfloat16* other   = qkv_owned + static_cast<int64_t>(T_own) * QpSmqa::qkv + static_cast<int64_t>(t) * QpSmqa::q;
    const uint4* q_half0 = reinterpret_cast<const uint4*>(rank == 0 ? primary : other);
    const uint4* q_half1 = reinterpret_cast<const uint4*>(rank == 1 ? primary : other);

    uint4 qv[4];
    qv[0] = q_half0[tid];
    qv[1] = q_half0[tid + 256];
    qv[2] = q_half1[tid];
    qv[3] = q_half1[tid + 256];

    float local_amax = 0.0f;
    #pragma unroll
    for (int vi = 0; vi < 4; ++vi) {
        const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qv[vi]);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            local_amax = fmaxf(local_amax, fabsf(__bfloat162float(qb[e])));
        }
    }
    local_amax = qp_warp_max(local_amax);
    if (lane == 0) s_qmax[warp] = local_amax;
    if (listed && n > 0) qp_cp_wait<0>();
    __syncthreads();

    float q_amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) q_amax = fmaxf(q_amax, s_qmax[w]);
    const float q_scale = fmaxf(q_amax * (1.0f / 256.0f), 1e-6f);
    const float inv_q_scale = 1.0f / q_scale;
    const float qk_scale = q_scale * SCALE_LOG2;

    // Stage FP16 Q into s_KV[2..3] (16,896 B, disjoint from s_KV[0..1]) and translate s_row 8-wide in parallel.
    __half (*s_Q)[264] = reinterpret_cast<__half (*)[264]>(&s_KV[2][0][0]);
    #pragma unroll
    for (int vi = 0; vi < 4; ++vi) {
        const int half_id = vi >> 1;
        const int elem0   = ((vi & 1) * 256 + tid) << 3;
        const int h       = half_id * 16 + (elem0 >> 8);
        const int d0      = elem0 & 255;
        const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qv[vi]);
        __half h8[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) h8[e] = __float2half(__bfloat162float(qb[e]) * inv_q_scale);
        *reinterpret_cast<uint4*>(&s_Q[h][d0]) = *reinterpret_cast<const uint4*>(h8);
    }

    for (int i = tid; i < n; i += 256 * 8) {
        uint32_t pg[8];
        int pos[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = i + m * 256;
            const bool in = (k < n) && (k0 + k < eff_topk);
            const int p = !in ? -1 : (listed ? static_cast<int>(s_row[k]) : (k0 + k));
            pos[m] = (p >= 0 && p <= max_valid_pos) ? p : -1;
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            pg[m] = (pos[m] >= 0) ? qp_page_of(page_table, pos[m] >> 8) : 0u;
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = i + m * 256;
            if (k < n) s_row[k] = (pos[m] < 0) ? NONE : ((pg[m] << 8) | static_cast<uint32_t>(pos[m] & 255));
        }
    }
    __syncthreads();

    auto issue_kv = [&](int st, int j_rel) {
        const uint32_t* rows = &s_row[j_rel * BK];
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int k_local = warp * 2 + ri;
            const uint32_t u  = rows[k_local];
            const bool ok     = (u != NONE);
            const uint8_t* src_row = kv_cache + static_cast<size_t>(ok ? u : 0u) * ROW_B;
            qp_cp16<256>(&s_KV[st][k_local][lane * 16], src_row + lane * 16, ok);
        }
        if (lane < 2) {
            const int k_local = warp * 2 + lane;
            const uint32_t u  = rows[k_local];
            const bool ok     = (u != NONE);
            const uint8_t* src_row = kv_cache + static_cast<size_t>(ok ? u : 0u) * ROW_B;
            qp_cp16<128>(&s_KV[st][k_local][512], src_row + 512, ok);
        }
    };

    // Launch first two KV tiles into s_KV[0..1] while loading q_frag from s_KV[2..3] and reloading prior segment state.
    if (nb > 0) {
        issue_kv(0, 0);
        qp_cp_commit();
        if (nb > 1) {
            issue_kv(1, 1);
            qp_cp_commit();
        }
    }

    const int wn = warp >> 1, wk = warp & 1, sub = lane >> 4, kl = lane & 15, v_group = warp >> 2;
    const int v_col4 = 256 + warp * 32 + 4 * g;
    const int h_q = wn * 8 + g;

    uint32_t q_frag[8][2];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int d_q = wk * 128 + ks * 16;
        q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&s_Q[h_q][d_q + 2 * r]);
        q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&s_Q[h_q][d_q + 2 * r + 8]);
    }

    float m_i[2] = {-FLT_MAX, -FLT_MAX}, l_i[2] = {0.0f, 0.0f};
    float o_acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            o_acc[mt][nt][0] = o_acc[mt][nt][1] = o_acc[mt][nt][2] = o_acc[mt][nt][3] = 0.0f;

    float4* st_acc = SEG ? reinterpret_cast<float4*>(sg.state + static_cast<size_t>(slot) * QP_STATE_B) : nullptr;
    float*  st_ml  = SEG ? reinterpret_cast<float*>(st_acc + (N_HEADS * HEAD_DIM) / 4) : nullptr;
    if constexpr (SEG) {
        if (turn != 0) {
            if (tid == 0) while (qp_ld_acquire(sg.done + slot) != turn) {}
            __syncthreads();
            if (seg > 0) {
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const float4 v = qp_ld_l2(st_acc + (mt * 4 + nt) * 256 + tid);
                        o_acc[mt][nt][0] = v.x;
                        o_acc[mt][nt][1] = v.y;
                        o_acc[mt][nt][2] = v.z;
                        o_acc[mt][nt][3] = v.w;
                    }
                }
                const int h0 = warp * 4 + sub, h1 = h0 + 2;
                const float2 ml0 = qp_ld_l2_f2(reinterpret_cast<const float2*>(st_ml) + h0);
                const float2 ml1 = qp_ld_l2_f2(reinterpret_cast<const float2*>(st_ml) + h1);
                m_i[0] = ml0.x; l_i[0] = ml0.y;
                m_i[1] = ml1.x; l_i[1] = ml1.y;
            }
        }
    }

    if (nb > 1) qp_cp_wait<1>();
    else if (nb == 1) qp_cp_wait<0>();
    __syncthreads();

    for (int j = 0; j <= nb && nb > 0; ++j) {
        if (j + 2 < nb) {
            issue_kv((j + 2) & 3, j + 2);
            qp_cp_commit();
        }
        const int cur  = j & 3;
        const int prev = (j - 1) & 3;
        if (j < nb) {
            const int kr0 = g, kr1 = g + 8;
            const uint8_t* k0_ptr = s_KV[cur][kr0] + wk * 128;
            const uint8_t* k1_ptr = s_KV[cur][kr1] + wk * 128;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};

            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int d_off = ks * 16;
                mma_16x8x16_f16(acc[0], acc[1], acc[2], acc[3],
                    cvt_fp8x2_f16x2(*reinterpret_cast<const uint16_t*>(k0_ptr + d_off + 2 * r)),
                    cvt_fp8x2_f16x2(*reinterpret_cast<const uint16_t*>(k1_ptr + d_off + 2 * r)),
                    cvt_fp8x2_f16x2(*reinterpret_cast<const uint16_t*>(k0_ptr + d_off + 2 * r + 8)),
                    cvt_fp8x2_f16x2(*reinterpret_cast<const uint16_t*>(k1_ptr + d_off + 2 * r + 8)),
                    q_frag[ks][0],
                    q_frag[ks][1]);
            }

            const float ks0 = reinterpret_cast<const float*>(s_KV[cur][kr0] + 512)[wk] * qk_scale;
            const float ks1 = reinterpret_cast<const float*>(s_KV[cur][kr1] + 512)[wk] * qk_scale;
            float (*s_S_dst)[16] = (wk == 0) ? s_S0 : s_S1;
            const int h0 = wn * 8 + 2 * r;
            const int sx = (r & 1) << 3;
            s_S_dst[h0    ][kr0 ^ sx] = acc[0] * ks0;
            s_S_dst[h0 + 1][kr0 ^ sx] = acc[1] * ks0;
            s_S_dst[h0    ][kr1 ^ sx] = acc[2] * ks1;
            s_S_dst[h0 + 1][kr1 ^ sx] = acc[3] * ks1;

            if (warp == 0) {
                const bool ok_kl = (s_row[j * BK + kl] != NONE);
                const float vs = (sub == 0)
                    ? (ok_kl ? *reinterpret_cast<const float*>(s_KV[cur][kl] + 520) : 0.f)
                    : (ok_kl ? *reinterpret_cast<const float*>(s_KV[cur][kl] + 524) : 0.f);
                const float vmax = qp_halfwarp_max(vs);
                const float rel = (vmax > 0.f) ? (vs / vmax) : 0.f;
                if (sub == 0) { s_vs0_rel[kl] = rel; if (kl == 0) s_vs_max[j & 1][0] = vmax; }
                else          { s_vs1_rel[kl] = rel; if (kl == 0) s_vs_max[j & 1][1] = vmax; }
            }
        }
        if (j > 0) {
            const __half (*s_P)[16] = (v_group == 0) ? s_P0 : s_P1;
            const float vs_max = s_vs_max[(j - 1) & 1][v_group];

            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s_KV[prev][2 * r    ][v_col4]);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s_KV[prev][2 * r + 1][v_col4]);
            const uint32_t w2 = *reinterpret_cast<const uint32_t*>(&s_KV[prev][8 + 2 * r][v_col4]);
            const uint32_t w3 = *reinterpret_cast<const uint32_t*>(&s_KV[prev][8 + 2 * r + 1][v_col4]);

            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const uint32_t sel_b = (mt == 0) ? 0x5140u : 0x7362u;
                const uint32_t p_lo  = __byte_perm(w0, w1, sel_b);
                const uint32_t p_hi  = __byte_perm(w2, w3, sel_b);
                const uint32_t a0 = cvt_fp8x2_f16x2(static_cast<uint16_t>(p_lo));
                const uint32_t a1 = cvt_fp8x2_f16x2(static_cast<uint16_t>(p_lo >> 16));
                const uint32_t a2 = cvt_fp8x2_f16x2(static_cast<uint16_t>(p_hi));
                const uint32_t a3 = cvt_fp8x2_f16x2(static_cast<uint16_t>(p_hi >> 16));
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int h_p = nt * 8 + g;
                    const int px  = (h_p & 4) << 1;
                    float pv0 = 0.f, pv1 = 0.f, pv2 = 0.f, pv3 = 0.f;
                    mma_16x8x16_f16(pv0, pv1, pv2, pv3, a0, a1, a2, a3,
                        *reinterpret_cast<const uint32_t*>(&s_P[h_p][(2 * r) ^ px]),
                        *reinterpret_cast<const uint32_t*>(&s_P[h_p][(2 * r + 8) ^ px]));
                    const float alpha0 = s_alpha[nt * 8 + 2 * r], alpha1 = s_alpha[nt * 8 + 2 * r + 1];
                    o_acc[mt][nt][0] = fmaf(pv0, vs_max, o_acc[mt][nt][0] * alpha0);
                    o_acc[mt][nt][1] = fmaf(pv1, vs_max, o_acc[mt][nt][1] * alpha1);
                    o_acc[mt][nt][2] = fmaf(pv2, vs_max, o_acc[mt][nt][2] * alpha0);
                    o_acc[mt][nt][3] = fmaf(pv3, vs_max, o_acc[mt][nt][3] * alpha1);
                }
            }
        }
        __syncthreads();
        if (j == nb) break;

        const bool v_ok = (s_row[j * BK + kl] != NONE);
        const float rel0 = s_vs0_rel[kl], rel1 = s_vs1_rel[kl];
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int h = warp * 4 + hi * 2 + sub;
            const int kl_s = kl ^ (((h >> 1) & 1) << 3);
            const float score = v_ok ? (s_S0[h][kl_s] + s_S1[h][kl_s]) : -FLT_MAX;
            const float m_new = fmaxf(m_i[hi], qp_halfwarp_max(score));
            const float alpha = (m_i[hi] == -FLT_MAX) ? 0.f : exp2f(m_i[hi] - m_new);
            const float p = (score == -FLT_MAX) ? 0.f : exp2f(score - m_new);
            l_i[hi] = l_i[hi] * alpha + qp_halfwarp_sum(p);
            m_i[hi] = m_new;
            if (kl == 0) s_alpha[h] = alpha;
            const int kl_p = kl ^ ((h & 4) << 1);
            s_P0[h][kl_p] = __float2half(p * rel0);
            s_P1[h][kl_p] = __float2half(p * rel1);
        }
        if (j + 2 < nb) qp_cp_wait<1>();
        else if (j + 1 < nb) qp_cp_wait<0>();
        __syncthreads();
    }

    if (last) {
        if (kl == 0) {
            s_l[warp * 4 + 0 + sub] = l_i[0];
            s_l[warp * 4 + 2 + sub] = l_i[1];
        }
        __syncthreads();
        __nv_bfloat16 (*s_O)[264] = reinterpret_cast<__nv_bfloat16 (*)[264]>(&s_KV[0][0][0]);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int h0 = nt * 8 + 2 * r, h1 = h0 + 1;
            const float inv_l0 = (s_l[h0] > 0.f) ? (1.f / s_l[h0]) : 0.f;
            const float inv_l1 = (s_l[h1] > 0.f) ? (1.f / s_l[h1]) : 0.f;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int d0 = warp * 32 + 4 * g + 2 * mt;
                *reinterpret_cast<__nv_bfloat162*>(&s_O[h0][d0]) =
                    __halves2bfloat162(__float2bfloat16(o_acc[mt][nt][0] * inv_l0), __float2bfloat16(o_acc[mt][nt][2] * inv_l0));
                *reinterpret_cast<__nv_bfloat162*>(&s_O[h1][d0]) =
                    __halves2bfloat162(__float2bfloat16(o_acc[mt][nt][1] * inv_l1), __float2bfloat16(o_acc[mt][nt][3] * inv_l1));
            }
        }
        __syncthreads();
        for (int idx = tid; idx < (N_HEADS * HEAD_DIM) / 8; idx += 256) {
            const int h = idx >> 5, c8 = (idx & 31) << 3;
            *out8(idx) = *reinterpret_cast<const uint4*>(&s_O[h][c8]);
        }
    } else if constexpr (SEG) {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                st_acc[(mt * 4 + nt) * 256 + tid] =
                    make_float4(o_acc[mt][nt][0], o_acc[mt][nt][1], o_acc[mt][nt][2], o_acc[mt][nt][3]);
            }
        }
        if (kl == 0) {
            const int h0 = warp * 4 + sub, h1 = h0 + 2;
            *reinterpret_cast<float2*>(&st_ml[h0 * 2]) = make_float2(m_i[0], l_i[0]);
            *reinterpret_cast<float2*>(&st_ml[h1 * 2]) = make_float2(m_i[1], l_i[1]);
        }
    }
    if constexpr (SEG) {
        __syncthreads();
        if (tid == 0) qp_st_release(sg.done + slot, turn + 1);
    }
}

} // namespace

size_t af_qp_smqa_turbo_seg_bytes(int rows) {
    return static_cast<size_t>(rows + QP_RING_EXTRA) * (QP_STATE_B + sizeof(uint32_t)) + 256;
}

// Segment into 4 passes of 512 keys once the midpoint KV footprint of the chunk exceeds the 24 MB GB10 L2 cache.
int af_qp_smqa_turbo_auto_tiles(int start_pos, int T) {
    return (static_cast<int64_t>(start_pos) + T / 2) * ROW_B <= 24'000'000 ? (TOPK_MAX / BK) : QP_SEG_TILES;
}

bool launch_af_qp_smqa_turbo(
    const __nv_bfloat16* inputs, const uint8_t* kv_cache, const int32_t* topk_indices,
    __nv_bfloat16* output, int T, int start, int topk, int rank, const uint32_t* kv_pages,
    void* scratch, size_t scratch_bytes, cudaStream_t stream)
{
    const int mode = static_cast<int>(af(AF_QP_SMQA_TURBO));
    if (mode <= 0 || T <= 0 || topk <= 0 || topk > TOPK_MAX || (topk & (BK - 1)) != 0) return false;

    static const bool carveout = [] {
        for (const void* f : {reinterpret_cast<const void*>(af_qp_smqa_turbo_kernel<false>),
                              reinterpret_cast<const void*>(af_qp_smqa_turbo_kernel<true>)}) {
            NC_CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        }
        return true;
    }();
    (void)carveout;

    const SeqPart sp(T, SEQ_TRUNK_WORLD);
    constexpr int ALL_TILES = TOPK_MAX / BK;
    int tiles = ALL_TILES;
    int rows  = QP_SEG_ROWS;
    if (topk == TOPK_MAX && mode != 2) {
        if (mode == 3) {
            tiles = QP_SEG_TILES;
            rows  = std::min(QP_SEG_ROWS, std::max(32, sp.n_owned / 2));
        } else {
            tiles = af_qp_smqa_turbo_auto_tiles(start, T);
        }
    }

    const int min_owned = (mode == 3) ? 64 : (2 * rows);
    const size_t need_bytes = af_qp_smqa_turbo_seg_bytes(rows);
    if (tiles < ALL_TILES && sp.n_owned >= min_owned && scratch == nullptr) {
        // Multi-GPU-in-one-process test harnesses (gpuemu fake_mesh) run rank > 0 on dev > 0 while g_dsa_pf lives on dev 0.
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev > 0 && dev < 16) {
            static std::mutex s_mu;
            static void*  s_buf[16] = {};
            static size_t s_cap[16] = {};
            std::lock_guard<std::mutex> lk(s_mu);
            const size_t alloc_b = std::max(need_bytes, af_qp_smqa_turbo_seg_bytes(QP_SEG_ROWS));
            if (s_cap[dev] < alloc_b) {
                if (s_buf[dev]) NC_CUDA_CHECK(cudaFree(s_buf[dev]));
                NC_CUDA_CHECK(cudaMalloc(&s_buf[dev], alloc_b));
                s_cap[dev] = alloc_b;
            }
            scratch = s_buf[dev];
            scratch_bytes = s_cap[dev];
        }
    }
    if (tiles >= ALL_TILES || sp.n_owned < min_owned || scratch == nullptr || scratch_bytes < need_bytes) {
        af_qp_smqa_turbo_kernel<false><<<sp.n_owned, 256, 0, stream>>>(
            inputs, kv_cache, topk_indices, output, sp.n_owned, T, start, topk, rank, sp.n_full, sp.q_tail, kv_pages, QpSeg{});
        return true;
    }

    QpSeg sg{};
    sg.rows   = rows;
    sg.tiles  = tiles;
    sg.count  = (ALL_TILES + tiles - 1) / tiles;
    sg.ring   = rows + QP_RING_EXTRA;
    sg.state  = static_cast<uint8_t*>(scratch);
    sg.done   = reinterpret_cast<uint32_t*>(sg.state + static_cast<size_t>(sg.ring) * QP_STATE_B);
    sg.ticket = sg.done + sg.ring;
    NC_CUDA_CHECK(cudaMemsetAsync(sg.done, 0, (static_cast<size_t>(sg.ring) + 1) * sizeof(uint32_t), stream));
    af_qp_smqa_turbo_kernel<true><<<sp.n_owned * sg.count, 256, 0, stream>>>(
        inputs, kv_cache, topk_indices, output, sp.n_owned, T, start, topk, rank, sp.n_full, sp.q_tail, kv_pages, sg);
    return true;
}

} // namespace nc
