// AF_DSA_WIDE8 / AF_DSA_SHARED8: tensor core DSA scorer for the 8 head index of Mistral 5 Flash.
//
// The scalar kernel (dsa_indexer_score_lanes_dev_kernel<8>) reads the whole index once per query row. Here a block loads up to 8
// query rows and streams tiles of 32 keys past them, so a lane with 4 rows reads its index once instead of 4 times.
//
// Work split: the tiles of all lanes form one queue, block x of N takes the x-th part of it. The grid is a constant, which keeps the
// kernel graph safe, and a batch with one long and several short lanes or with fewer lanes than captured still uses every SM.

#include "af_dsa_wide8.cuh"
#include "nc_types.h"

#include <cuda_runtime.h>

namespace nc {

namespace {

constexpr int MAX_Q      = 8;    // query rows per pass, 8 lines each
static_assert(AF_DSA_WIDE8_MAX_ROWS <= MAX_Q, "a lane has to fit into one pass");
constexpr int TILE       = 32;   // keys per tile. Divides the 256 token page, so a tile never crosses a page
constexpr int PLAN_LANES = SmqaLaneBatch::MAX_LANES;

__device__ __forceinline__ void mma_16x8x32(float& c0, float& c1, float& c2, float& c3,
                                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int L2>
__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool ok) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int      n = ok ? 16 : 0;   // 0 = fill with zeros
    if constexpr (L2 == 256) {
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(n));
    } else {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(n));
    }
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

// Keys below position v that this block's table holds
__device__ __forceinline__ int n_keys(int v, int split_rank) {
    if (split_rank < 0) return v;
    const int rest = (v & 511) - (split_rank << 8);
    return ((v >> 9) << 8) + min(256, max(0, rest));
}

struct SharePlan {
    int32_t leader[PLAN_LANES];        // lane that scores the shared tiles for this lane, itself if alone
    int32_t shared_tiles[PLAN_LANES];  // tiles [0, n) of the lane are scored in the pass of the leader
};
// One plan is enough: scorers run in stream order, like the arena behind the top-k kernels.
__device__ SharePlan g_share_plan;

__device__ __forceinline__ bool scored(const SmqaLaneBatch& b, int l, int topk) {
    return b.rows[l] > 0 && b.start_pos[l] + b.rows[l] > topk;
}

// Finds lanes whose page tables start with the same physical pages. Equal pages are the same memory, so scoring them once is exact.
__global__ void af_dsa_share_plan_kernel(const SmqaLaneBatch* __restrict__ d_batch, int topk, AfDsaKeys keys) {
    const SmqaLaneBatch& batch = *d_batch;
    const int L = min(batch.num_lanes, PLAN_LANES);
    __shared__ int s_first;
    __shared__ int s_leader[PLAN_LANES], s_pages[PLAN_LANES], s_rows[PLAN_LANES], s_members[PLAN_LANES];
    const int tid = threadIdx.x;
    if (tid < PLAN_LANES) {
        s_leader[tid]  = tid;
        s_pages[tid]   = 0;
        s_members[tid] = 1;
        s_rows[tid]    = (tid < L) ? batch.rows[tid] : 0;
    }
    __syncthreads();
    for (int l = 1; l < L; ++l) {
        if (!scored(batch, l, topk) || batch.page_table[l] == nullptr) continue;
        const uint32_t* tl = batch.page_table[l] + keys.table_delta;
        const int full_l = n_keys(batch.start_pos[l], keys.split_rank) >> 8;
        int best = -1, best_pages = 0, best_gain = 0;
        for (int g = 0; g < l; ++g) {
            // s_leader and s_rows only change behind the barrier at the end of the outer loop, all threads see the same values
            if (s_leader[g] != g || !scored(batch, g, topk) || batch.page_table[g] == nullptr) continue;
            if (batch.idx_cache[g] != batch.idx_cache[l] || s_rows[g] + batch.rows[l] > MAX_Q) continue;
            const uint32_t* tg = batch.page_table[g] + keys.table_delta;
            int n = min(full_l, n_keys(batch.start_pos[g], keys.split_rank) >> 8);
            if (s_members[g] > 1) n = min(n, s_pages[g]);
            if (n <= 0 || tl[0] != tg[0]) continue;
            __syncthreads();
            if (tid == 0) s_first = n;
            __syncthreads();
            for (int p = tid; p < n; p += blockDim.x) {
                if (tl[p] != tg[p]) { atomicMin(&s_first, p); break; }
            }
            __syncthreads();
            const int same = s_first;
            __syncthreads();
            // Pages read less than before: this lane saves `same`, the earlier members lose what the group prefix shrinks by
            const int gain = s_members[g] * same - (s_members[g] - 1) * ((s_members[g] > 1) ? s_pages[g] : 0);
            if (gain > best_gain) { best_gain = gain; best_pages = same; best = g; }
        }
        __syncthreads();
        if (tid == 0 && best >= 0) {
            s_leader[l]     = best;
            s_pages[best]   = best_pages;
            s_rows[best]   += batch.rows[l];
            s_members[best] += 1;
        }
        __syncthreads();
    }
    if (tid < PLAN_LANES) {
        g_share_plan.leader[tid]       = s_leader[tid];
        g_share_plan.shared_tiles[tid] = s_pages[s_leader[tid]] * (256 / TILE);
    }
}

template <bool SHARED>
__global__ void __launch_bounds__(128) af_dsa_wide8_kernel(
    const uint8_t* __restrict__ q_fp8, const float* __restrict__ weights, const SmqaLaneBatch* __restrict__ d_batch,
    int cache_layer_idx, float* __restrict__ scores, int topk, AfDsaKeys keys)
{
    const SmqaLaneBatch& batch = *d_batch;
    const int L = SHARED ? min(batch.num_lanes, PLAN_LANES) : batch.num_lanes;
    const int split = keys.split_rank;

    auto lane_tiles = [&](int l) { return scored(batch, l, topk) ? (n_keys(batch.start_pos[l] + batch.rows[l], split) + TILE - 1) / TILE : 0; };
    auto own_from   = [&](int l) { return SHARED ? g_share_plan.shared_tiles[l] : 0; };
    int total = 0;
    for (int l = 0; l < L; ++l) {
        const int n = lane_tiles(l);
        if (n > 0) total += n - ((SHARED && g_share_plan.leader[l] != l) ? own_from(l) : 0);
    }
    const int q_beg = static_cast<int>(static_cast<int64_t>(total) * blockIdx.x / gridDim.x);
    const int q_end = static_cast<int>(static_cast<int64_t>(total) * (blockIdx.x + 1) / gridDim.x);
    if (q_beg >= q_end) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, r = lane & 3;          // MMA fragment: query lines g and g + 8, key g on input, keys 2r and 2r + 1 on output
    const int c16 = tid & 7, sw_g = g << 4, k_warp = warp * 8;

    // 16 byte cells are XOR swizzled with the line number, so the 8 lines of a fragment hit 32 different banks
    __align__(16) __shared__ uint8_t s_Q[MAX_Q * 8][128];
    __align__(16) __shared__ uint8_t s_K[2][TILE][128];
    __align__(16) __shared__ float   s_ksc[2][TILE];
    __shared__ float s_W[MAX_Q * 8];
    __shared__ int   s_row[MAX_Q], s_lim[MAX_Q];    // row number and last key of each query row, -1 = nothing to score
    __shared__ int   s_nq, s_max;

    const size_t layer_off = static_cast<size_t>(cache_layer_idx) *
        (static_cast<size_t>((batch.kv_layer_stride_rows + INDEXER_PAGE_TOKENS - 1) & ~(INDEXER_PAGE_TOKENS - 1)) * INDEXER_FP8_ROW_BYTES);

    int cum = 0;
    for (int part = 0; part < 2 * L; ++part) {
        // part 2l: tiles that lane l scores for its group. part 2l + 1: tiles of lane l alone.
        const int  l     = part >> 1;
        const bool alone = (part & 1) != 0;
        const int  n_l   = lane_tiles(l);
        if (n_l == 0) continue;
        const int from = own_from(l);
        if (!alone && (from == 0 || g_share_plan.leader[l] != l)) continue;
        const int t0  = alone ? from : 0;
        const int len = (alone ? n_l : from) - t0;
        const int t_beg = t0 + max(q_beg - cum, 0), t_end = t0 + min(q_end - cum, len);
        cum += len;
        if (t_beg >= t_end) continue;

        __syncthreads();
        if (tid == 0) {
            int n = 0, mx = 0;
            for (int m = alone ? l : 0; m < (alone ? l + 1 : L); ++m) {
                if (!alone && (g_share_plan.leader[m] != l || !scored(batch, m, topk))) continue;
                for (int t = 0; t < batch.rows[m] && n < MAX_Q; ++t, ++n) {
                    const int v = batch.start_pos[m] + t + 1;
                    s_row[n] = batch.row0[m] + t;
                    s_lim[n] = (v > topk) ? n_keys(v, split) - 1 : -1;
                    mx = max(mx, s_lim[n] + 1);
                }
            }
            s_nq  = n;
            s_max = mx;
        }
        __syncthreads();
        const int nq = s_nq, max_key = s_max;
        for (int i = tid; i < ((nq + 1) & ~1) * 64; i += 128) {
            const int line = i >> 3, q = line >> 3, h = line & 7;
            uint4* dst = reinterpret_cast<uint4*>(&s_Q[line][((i & 7) ^ h) << 4]);
            const bool on = q < nq;
            *dst = on ? *reinterpret_cast<const uint4*>(q_fp8 + (static_cast<int64_t>(s_row[q]) * 8 + h) * 128 + ((i & 7) << 4))
                      : make_uint4(0u, 0u, 0u, 0u);
            if ((i & 7) == 0) s_W[line] = on ? weights[static_cast<int64_t>(s_row[q]) * 8 + h] : 0.0f;
        }

        const uint8_t*  idx = batch.idx_cache[l] + layer_off;
        const uint32_t* pt  = batch.page_table[l];
        auto load = [&](int stage, int tile) {
            const int j0 = tile * TILE, lp = j0 >> 8, off = j0 & 255;
            const uint32_t page = pt ? pt[lp + keys.table_delta] : static_cast<uint32_t>(lp);
            const uint8_t* pg = idx + static_cast<size_t>(page) * INDEXER_PAGE_BYTES;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int ki = pass * 16 + (tid >> 3);
                cp16<256>(&s_K[stage][ki][(c16 ^ (ki & 7)) << 4], pg + static_cast<size_t>(off + ki) * 128 + (c16 << 4), j0 + ki < max_key);
            }
            if (tid < 8) {
                cp16<128>(reinterpret_cast<uint8_t*>(&s_ksc[stage][0]) + (tid << 4),
                          pg + INDEXER_PAGE_K_BYTES + static_cast<size_t>(off) * 4 + (tid << 4), true);
            }
            cp_commit();
        };

        load(0, t_beg);
        const int stride = batch.score_stride;
        for (int tile = t_beg, cur = 0; tile < t_end; ++tile, cur ^= 1) {
            if (tile + 1 < t_end) {
                load(cur ^ 1, tile + 1);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            const uint8_t* k = &s_K[cur][k_warp + g][0];
            for (int q = 0; q < nq; q += 2) {
                const uint8_t* a_lo = &s_Q[q * 8 + g][0];
                const uint8_t* a_hi = &s_Q[q * 8 + 8 + g][0];
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int o0 = (ks * 32 + 4 * r) ^ sw_g, o1 = (ks * 32 + 16 + 4 * r) ^ sw_g;
                    mma_16x8x32(d0, d1, d2, d3,
                                *reinterpret_cast<const uint32_t*>(a_lo + o0), *reinterpret_cast<const uint32_t*>(a_hi + o0),
                                *reinterpret_cast<const uint32_t*>(a_lo + o1), *reinterpret_cast<const uint32_t*>(a_hi + o1),
                                *reinterpret_cast<const uint32_t*>(k + o0), *reinterpret_cast<const uint32_t*>(k + o1));
                }
                const float w_lo = s_W[q * 8 + g], w_hi = s_W[q * 8 + 8 + g];
                float v[4] = {w_lo * fmaxf(0.0f, d0), w_lo * fmaxf(0.0f, d1), w_hi * fmaxf(0.0f, d2), w_hi * fmaxf(0.0f, d3)};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v[i] += __shfl_xor_sync(0xffffffffu, v[i], 4);
                    v[i] += __shfl_xor_sync(0xffffffffu, v[i], 8);
                    v[i] += __shfl_xor_sync(0xffffffffu, v[i], 16);
                }
                if (g == 0) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int qi = q + (i >> 1), kc = k_warp + 2 * r + (i & 1), j = tile * TILE + kc;
                        if (qi < nq && j <= s_lim[qi]) scores[static_cast<int64_t>(s_row[qi]) * stride + j] = v[i] * s_ksc[cur][kc];
                    }
                }
            }
            __syncthreads();
        }
    }
}

} // namespace

void launch_af_dsa_wide8(
    const uint8_t* q_fp8, const float* weights, const SmqaLaneBatch* d_batch,
    int num_lanes, int cache_layer_idx, float* scores, int topk, int sm_count, bool shared,
    cudaStream_t stream, AfDsaKeys keys)
{
    if (num_lanes <= 0) return;
    const int blocks = 2 * (sm_count > 0 ? sm_count : 48);
    if (shared && num_lanes > 1) {
        af_dsa_share_plan_kernel<<<1, 256, 0, stream>>>(d_batch, topk, keys);
        af_dsa_wide8_kernel<true><<<blocks, 128, 0, stream>>>(q_fp8, weights, d_batch, cache_layer_idx, scores, topk, keys);
    } else {
        af_dsa_wide8_kernel<false><<<blocks, 128, 0, stream>>>(q_fp8, weights, d_batch, cache_layer_idx, scores, topk, keys);
    }
}

} // namespace nc
