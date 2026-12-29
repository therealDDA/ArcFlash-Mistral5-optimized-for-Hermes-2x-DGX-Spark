// AF_KV_SPLIT_DECODE=1: attention of up to 32 decode rows over a history that is split between two ranks (include/af_kv_split.h).
// One SMQA layer takes two messages instead of a copy of the history:
//
//   own index rows -> scores -> local top 2048 --.
//   queries of the own 16 heads ------------------+-> message 1 -> exact global top 2048, each rank keeps the part it owns
//   all 32 heads over the own K/V rows -> partial softmax states -> those of the peer's heads in message 2 -> merge
//
// The scorer, the top-K selection and the arithmetic of the attention are those of the replicated decode path. The state of the
// peer's heads travels as (m, l, o): the largest score, the sum of exp(score - m) and the sum of exp(score - m) * V in F32. The merge
// treats it like one more part of the split-K attention, so the result differs from the replicated one only by the order of the sums.
#include "af_kvs_decode.cuh"
#include "af_dsa_wide8.cuh"
#include "af_knobs.h"
#include "af_kvs_rdma.cuh"
#include "af_rdma_order.h"
#include "nc_engine.h"

#include <algorithm>
#include <cfloat>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace nc {

static_assert(KVS_QP_ROWS <= 48, "waiting kernels run one block per row, all of them must be resident");
static_assert(sizeof(SmqaLaneBatch) <= 4000, "the batch is passed by value");

namespace {

constexpr int Q_U4 = static_cast<int>(KVS_QP_Q_ROW >> 4);   // 512

// ---- Helpers, same as in src/kernels/sparse_mqa_kernels.cu ------------------------------------------------------------------------
__device__ __forceinline__ uint32_t kvs_ord(float f) {      // order preserving, 0x80000000 for a score of 0
    const uint32_t u = __float_as_uint(f);
    return u ^ (static_cast<uint32_t>(-static_cast<int32_t>(u >> 31)) | 0x80000000u);
}
__device__ __forceinline__ uint32_t fp8x2_to_f16x2(uint16_t raw) {
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(raw));
    return out;
}
__device__ __forceinline__ void mma_16x8x16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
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
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
// Histogram increment with one atomic per distinct bin of the warp
__device__ __forceinline__ void hist_add(uint32_t* hist, uint32_t bin, bool on) {
    const uint32_t active = __ballot_sync(0xffffffffu, on);
    if (!on) return;
    const uint32_t same = __match_any_sync(active, bin);
    if ((threadIdx.x & 31) == static_cast<uint32_t>(__ffs(same) - 1)) atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(same)));
}
// Bit mask of the threads of a warp with `on` set, and how many of them come before this thread
struct WarpPick { uint32_t mask, before; };
__device__ __forceinline__ WarpPick warp_pick(bool on) {
    const uint32_t mask = __ballot_sync(0xffffffffu, on);
    return {mask, static_cast<uint32_t>(__popc(mask & ((1u << (threadIdx.x & 31)) - 1u)))};
}

// ---- Rows -------------------------------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(1) af_kvs_put_batch_kernel(SmqaLaneBatch batch, SmqaLaneBatch* __restrict__ out) { *out = batch; }

// rd_delta: distance from bank W of a slot, which the lane batches carry, to its bank R
template<bool BULK>
__global__ void __launch_bounds__(32) af_kvs_rows_kernel(
    const SmqaLaneBatch* __restrict__ d_batch, KvsRows* __restrict__ out, int rows, int rd_delta, int rank, int long_ctx)
{
    const SmqaLaneBatch& b = *d_batch;
    SmqaLaneBatch& o = out->local;
    const int g = threadIdx.x;
    int lane = -1;
    if (g < rows) {
        for (int l = 0; l < b.num_lanes && lane < 0; ++l) {
            if (g >= b.row0[l] && g < b.row0[l] + b.rows[l]) lane = l;
        }
    }
    const int V = lane < 0 ? 0 : b.start_pos[lane] + (g - b.row0[lane]) + 1;
    const int n = kvs_n_local(V, rank);
    o.row0[g]       = g;
    o.rows[g]       = (long_ctx != 0 && V > KVS_TOPK) ? 1 : 0;
    o.start_pos[g]  = n - 1;
    o.kv_cache[g]   = lane < 0 ? nullptr : b.kv_cache[lane];
    o.idx_cache[g]  = lane < 0 ? nullptr : b.idx_cache[lane];
    o.page_table[g] = lane < 0 ? nullptr : b.page_table[lane] + rd_delta;
    out->len[g]     = V;
    out->n_local[g] = n;
    // Exclusive starts come from the prior row's inclusive end. All 32
    // lanes participate, including unused ones, contributing zero.
    if constexpr (BULK) {
        int units = kvs_bulk_units(V);
        #pragma unroll
        for (int delta = 1; delta < 32; delta <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffu, units, delta);
            if (g >= delta) units += prev;
        }
        out->ordinal_end[g] = static_cast<uint16_t>(units);
    }
    uint32_t h = (static_cast<uint32_t>(V) + 0x9E3779B9u * static_cast<uint32_t>(g + 1)) * 0x85EBCA77u;
    h ^= h >> 15; h *= 0xC2B2AE3Du; h ^= h >> 13;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) h ^= __shfl_xor_sync(0xffffffffu, h, off);
    if (g == 0) {
        o.num_lanes            = rows;
        o.max_rows             = 1;
        o.total_rows           = rows;
        o.score_stride         = b.score_stride;
        o.kv_layer_stride_rows = b.kv_layer_stride_rows;
        out->hash              = h;
    }
}

// AF_KV_SPLIT_CHECK: bank W of every lane against its bank R
__global__ void __launch_bounds__(256) af_kvs_check_batch_kernel(
    const SmqaLaneBatch* __restrict__ d_batch, int rd_delta, int rank, uint32_t dump, int layer, uint32_t* __restrict__ h_err)
{
    const SmqaLaneBatch& b = *d_batch;
    const int l = blockIdx.x;
    if (l >= b.num_lanes || b.rows[l] <= 0) return;
    const uint32_t *w = b.page_table[l], *r = w + rd_delta;
    const int pages = kvs_pages(b.start_pos[l] + b.rows[l]);
    for (int lp = threadIdx.x; lp < pages; lp += 256) {
        const uint32_t p = r[lp >> 1];
        if (p >= dump || w[lp] != kvs_write_entry(p, dump, lp, rank)) {
            h_err[1] = static_cast<uint32_t>(layer); h_err[2] = static_cast<uint32_t>(lp); h_err[3] = p;
            h_err[0] = KVS_ERR_TABLE;
        }
    }
}

// ---- Message headers: which message, layer and rows this is -------------------------------------------------------------------------

constexpr uint32_t kvs_tag(int message, int layer, bool long_ctx) {
    return (static_cast<uint32_t>(message) << 24) | (long_ctx ? 1u << 16 : 0u) | static_cast<uint32_t>(layer);
}
__device__ __forceinline__ void kvs_put_header(uint8_t* msg, uint32_t tag, int rows, const KvsRows* r, uint64_t s) {
    *reinterpret_cast<uint4*>(msg) = make_uint4(tag, static_cast<uint32_t>(rows), r->hash, static_cast<uint32_t>(s));
}
__device__ __forceinline__ void kvs_check_header(const uint8_t* msg, uint32_t tag, int rows, const KvsRows* r, uint64_t s, uint32_t* h_err) {
    const uint4 h = kvs_ld_cv16(msg);
    if (h.x == tag && h.y == static_cast<uint32_t>(rows) && h.z == r->hash && h.w == static_cast<uint32_t>(s)) return;
    h_err[1] = h.x; h_err[2] = tag; h_err[3] = h.y;
    h_err[0] = KVS_ERR_PEER_ROWS;
}

// ---- Message 1 ----------------------------------------------------------------------------------------------------------------------

template<bool BULK>
__device__ __forceinline__ size_t query_bytes(const KvsRows* rows, int count, int long_ctx) {
    if constexpr (BULK) return kvs_bulk_bytes(count, rows->ordinal_end[count - 1]);
    return kvs_qp_bytes_1(count, long_ctx != 0);
}
template<bool BULK>
__device__ __forceinline__ int ordinal_start(const KvsRows* rows, int r) {
    if constexpr (BULK) return r == 0 ? 0 : int(rows->ordinal_end[r - 1]) * KVS_BULK_UNIT;
    return r * KVS_TOPK;
}
inline bool bulk_mode(const RdmaDevChannel& ch, int rows, bool long_ctx) {
    return af(AF_KV_BULK_PREFIX) && kvs_bulk_eligible(rows, long_ctx, ch.num_rails, ch.dual_rail_bytes);
}

// One block per row. topk[row]: local rows of the local top-K list, -1 = no entry
template<bool BULK>
__global__ void __launch_bounds__(256) af_kvs_post_queries_kernel(
    RdmaDevChannel ch, const __nv_bfloat16* __restrict__ qkv, const KvsRows* __restrict__ rows,
    const float* __restrict__ scores, const int32_t* __restrict__ topk, uint32_t* __restrict__ own_ord, int R, int long_ctx, uint32_t tag)
{
    const uint64_t s = kvs_next_seq(ch);
    uint8_t* msg = ch.src[kvs_slot(s)][ch.rank];
    const int row = blockIdx.x, tid = threadIdx.x;
    if (row == 0 && tid == 0) kvs_put_header(msg, tag, R, rows, s);

    const uint4* q  = reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(row) * ((KVS_HEADS + 2) * KVS_HEAD_DIM));
    uint4*       dq = reinterpret_cast<uint4*>(msg + KVS_QP_HEADER) + static_cast<size_t>(row) * Q_U4;
    for (int i = tid; i < Q_U4; i += 256) dq[i] = q[i];

    if (long_ctx) {
        const bool      on = rows->local.rows[row] != 0;
        const float*    sc = scores + static_cast<size_t>(row) * rows->local.score_stride;
        const int32_t*  tk = topk + static_cast<size_t>(row) * KVS_TOPK;
        uint32_t*       keep = own_ord + static_cast<size_t>(row) * KVS_TOPK;
        const size_t first = BULK ? ordinal_start<BULK>(rows, row) : static_cast<size_t>(row) * KVS_TOPK;
        const int count = BULK ? ordinal_start<BULK>(rows, row + 1) - int(first) : KVS_TOPK;
        uint32_t* d = reinterpret_cast<uint32_t*>(msg + KVS_QP_HEADER + static_cast<size_t>(R) * KVS_QP_Q_ROW) + first;
        for (int i = tid; i < KVS_TOPK; i += 256) {
            const int j = on ? tk[i] : -1;
            const uint32_t o = j >= 0 ? max(kvs_ord(sc[j]), 1u) : 0u;
            keep[i] = o;
            if (i < count) d[i] = o;
        }
    }
    kvs_post_grid(ch, s, static_cast<uint32_t>(query_bytes<BULK>(rows, R, long_ctx)), RDMA_OP_ALLREDUCE);
}

// Waits for the peer's message 1, keeps its queries and picks this rank's part of the global top K. One block per row.
//
// Both ranks hold both ordinal lists, so both find the same threshold: the K-th largest ordinal of the two lists together. Everything
// above it is selected. The places that are left go to rows on the threshold as kvs_ties_of_rank0() says. A list holds at least as many
// rows on the threshold as its rank can get: if the local selection dropped some of them, the list is full.
//
// The part this rank keeps stays in the order of its list, and of the rows on the threshold the first ones are kept. The result therefore
// depends on the lists only and not on the order in which threads finish (AF_STRICT_SUMS puts the lists themselves into a fixed order).
template<bool BULK>
__global__ void __launch_bounds__(256) af_kvs_select_kernel(
    RdmaDevChannel ch, const KvsRows* __restrict__ rows, const uint32_t* __restrict__ own_ord, const int32_t* __restrict__ topk,
    int32_t* __restrict__ sel, int32_t* __restrict__ n_sel, uint4* __restrict__ q_peer, int R, int long_ctx, uint32_t tag,
    uint32_t* __restrict__ h_err)
{
    const uint64_t s = kvs_next_seq(ch);
    kvs_wait_grid(ch, s, query_bytes<BULK>(rows, R, long_ctx));
    const uint8_t* msg = ch.src[kvs_slot(s)][ch.rank ^ 1];
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (row == 0 && tid == 0) kvs_check_header(msg, tag, R, rows, s, h_err);
    const uint8_t* q = msg + KVS_QP_HEADER + static_cast<size_t>(row) * KVS_QP_Q_ROW;
    for (int i = tid; i < Q_U4; i += 256) q_peer[static_cast<size_t>(row) * Q_U4 + i] = kvs_ld_cv16(q + static_cast<size_t>(i) * 16);

    if (long_ctx && rows->local.rows[row] != 0) {
        __align__(16) __shared__ uint32_t s_ord[2 * KVS_TOPK];   // own list, then the peer's
        __shared__ uint32_t s_hist[256], s_warp[8], s_prefix, s_rem, s_eq[2], s_run[2][KVS_TOPK / 32];
        const uint4*   own  = reinterpret_cast<const uint4*>(own_ord + static_cast<size_t>(row) * KVS_TOPK);
        const size_t off = BULK ? size_t(ordinal_start<BULK>(rows, row)) * 4 : static_cast<size_t>(row) * KVS_QP_O_ROW;
        const int vectors = BULK ? (ordinal_start<BULK>(rows, row + 1) - ordinal_start<BULK>(rows, row)) / 4 : KVS_TOPK / 4;
        const uint8_t* peer = msg + KVS_QP_HEADER + static_cast<size_t>(R) * KVS_QP_Q_ROW + off;
        uint4* so = reinterpret_cast<uint4*>(s_ord);
        for (int i = tid; i < KVS_TOPK / 4; i += 256) {
            so[i]                = own[i];
            // Zero is the normal sentinel for an absent ordinal. Do not
            // touch stale words beyond this row in a reused ring slot.
            so[KVS_TOPK / 4 + i] = i < vectors ? kvs_ld_cv16(peer + static_cast<size_t>(i) * 16) : uint4{};
        }
        if (tid == 0) { s_prefix = 0u; s_rem = KVS_TOPK; s_eq[0] = s_eq[1] = 0u; }
        __syncthreads();

        // Radix search from the top byte down. `rem` is the rank of the K-th entry among those that share the prefix.
        for (int shift = 24; shift >= 0; shift -= 8) {
            s_hist[tid] = 0u;
            const uint32_t prefix = s_prefix, rem = s_rem;
            const uint32_t mask = shift == 24 ? 0u : ~((1u << (shift + 8)) - 1u);
            __syncthreads();
            for (int i = tid; i < 2 * KVS_TOPK; i += 256) {
                const uint32_t o = s_ord[i];
                hist_add(s_hist, (o >> shift) & 255u, o != 0u && (o & mask) == prefix);
            }
            __syncthreads();
            // Thread t takes bin 255 - t. up = entries in its bin and in all higher ones.
            const uint32_t c = s_hist[255 - tid];
            uint32_t up = c;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, up, off);
                if (lane >= off) up += v;
            }
            if (lane == 31) s_warp[warp] = up;
            __syncthreads();
            for (int w = 0; w < warp; ++w) up += s_warp[w];
            if (up >= rem && up - c < rem) {
                s_prefix = prefix | (static_cast<uint32_t>(255 - tid) << shift);
                s_rem    = rem - (up - c);
            }
            __syncthreads();
        }
        const uint32_t threshold = s_prefix, need = s_rem;       // need = places for rows on the threshold

        uint32_t e_own = 0u, e_peer = 0u;
        for (int i = tid; i < KVS_TOPK; i += 256) {
            e_own  += s_ord[i] == threshold;
            e_peer += s_ord[KVS_TOPK + i] == threshold;
        }
        if (e_own)  atomicAdd(&s_eq[0], e_own);
        if (e_peer) atomicAdd(&s_eq[1], e_peer);
        __syncthreads();
        const uint32_t t0   = kvs_ties_of_rank0(need, s_eq[ch.rank], s_eq[ch.rank ^ 1]);
        const uint32_t ties = ch.rank == 0 ? t0 : need - t0;

        // Entries i of a warp and a round are 32 neighbours: run r = i / 32. First the number of picks per run, then every warp adds up
        // the runs before its own.
        for (int i = tid; i < KVS_TOPK; i += 256) {
            const WarpPick hi = warp_pick(s_ord[i] > threshold), eq = warp_pick(s_ord[i] == threshold);
            if (lane == 0) { s_run[0][i >> 5] = __popc(hi.mask); s_run[1][i >> 5] = __popc(eq.mask); }
        }
        __syncthreads();
        const int32_t* tk  = topk + static_cast<size_t>(row) * KVS_TOPK;
        int32_t*       dst = sel + static_cast<size_t>(row) * KVS_TOPK;
        uint32_t above = 0u;
        for (int r = 0; r < KVS_TOPK / 32; ++r) above += s_run[0][r];
        uint32_t p_hi = 0u, p_eq = above;
        for (int i = tid, r = 0; i < KVS_TOPK; i += 256) {
            for (; r < (i >> 5); ++r) { p_hi += s_run[0][r]; p_eq += s_run[1][r]; }
            const uint32_t o = s_ord[i];
            const WarpPick hi = warp_pick(o > threshold), eq = warp_pick(o == threshold);
            if (o > threshold) dst[p_hi + hi.before] = tk[i];
            else if (o == threshold && p_eq + eq.before < above + ties) dst[p_eq + eq.before] = tk[i];
        }
        if (tid == 0) n_sel[row] = static_cast<int32_t>(above + ties);
    }
    kvs_finish_grid(ch, s);
}

// AF_KVS_DECODE_32H bit 4: same global top-K selection with extra CTAs (blockIdx.x >= R) prefetching smqa.wo during Message 1 wait.
__global__ void __launch_bounds__(256) af_kvs_select_pf_kernel(
    RdmaDevChannel ch, const KvsRows* __restrict__ rows, const uint32_t* __restrict__ own_ord, const int32_t* __restrict__ topk,
    int32_t* __restrict__ sel, int32_t* __restrict__ n_sel, uint4* __restrict__ q_peer, int R, int long_ctx, uint32_t tag,
    uint32_t* __restrict__ h_err, RdmaPfPlan pf)
{
    const uint64_t s = kvs_next_seq(ch);
    if (static_cast<int>(blockIdx.x) >= R) {
        kvs_prefetch_plan_cta(pf, blockIdx.x - static_cast<unsigned>(R), ch.ready, s);
        kvs_finish_grid(ch, s);
        return;
    }
    kvs_wait_grid(ch, s, kvs_qp_bytes_1(R, long_ctx != 0));
    const uint8_t* msg = ch.src[kvs_slot(s)][ch.rank ^ 1];
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (row == 0 && tid == 0) kvs_check_header(msg, tag, R, rows, s, h_err);
    const uint8_t* q = msg + KVS_QP_HEADER + static_cast<size_t>(row) * KVS_QP_Q_ROW;
    for (int i = tid; i < Q_U4; i += 256) q_peer[static_cast<size_t>(row) * Q_U4 + i] = kvs_ld_cv16(q + static_cast<size_t>(i) * 16);

    if (long_ctx && rows->local.rows[row] != 0) {
        __align__(16) __shared__ uint32_t s_ord[2 * KVS_TOPK];
        __shared__ uint32_t s_hist[256], s_warp[8], s_prefix, s_rem, s_eq[2], s_run[2][KVS_TOPK / 32];
        const uint4*   own  = reinterpret_cast<const uint4*>(own_ord + static_cast<size_t>(row) * KVS_TOPK);
        const uint8_t* peer = msg + KVS_QP_HEADER + static_cast<size_t>(R) * KVS_QP_Q_ROW + static_cast<size_t>(row) * KVS_QP_O_ROW;
        uint4* so = reinterpret_cast<uint4*>(s_ord);
        for (int i = tid; i < KVS_TOPK / 4; i += 256) {
            so[i]                = own[i];
            so[KVS_TOPK / 4 + i] = kvs_ld_cv16(peer + static_cast<size_t>(i) * 16);
        }
        if (tid == 0) { s_prefix = 0u; s_rem = KVS_TOPK; s_eq[0] = s_eq[1] = 0u; }
        __syncthreads();

        for (int shift = 24; shift >= 0; shift -= 8) {
            s_hist[tid] = 0u;
            const uint32_t prefix = s_prefix, rem = s_rem;
            const uint32_t mask = shift == 24 ? 0u : ~((1u << (shift + 8)) - 1u);
            __syncthreads();
            for (int i = tid; i < 2 * KVS_TOPK; i += 256) {
                const uint32_t o = s_ord[i];
                hist_add(s_hist, (o >> shift) & 255u, o != 0u && (o & mask) == prefix);
            }
            __syncthreads();
            const uint32_t c = s_hist[255 - tid];
            uint32_t up = c;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, up, off);
                if (lane >= off) up += v;
            }
            if (lane == 31) s_warp[warp] = up;
            __syncthreads();
            for (int w = 0; w < warp; ++w) up += s_warp[w];
            if (up >= rem && up - c < rem) {
                s_prefix = prefix | (static_cast<uint32_t>(255 - tid) << shift);
                s_rem    = rem - (up - c);
            }
            __syncthreads();
        }
        const uint32_t threshold = s_prefix, need = s_rem;

        uint32_t e_own = 0u, e_peer = 0u;
        for (int i = tid; i < KVS_TOPK; i += 256) {
            e_own  += s_ord[i] == threshold;
            e_peer += s_ord[KVS_TOPK + i] == threshold;
        }
        if (e_own)  atomicAdd(&s_eq[0], e_own);
        if (e_peer) atomicAdd(&s_eq[1], e_peer);
        __syncthreads();
        const uint32_t t0   = kvs_ties_of_rank0(need, s_eq[ch.rank], s_eq[ch.rank ^ 1]);
        const uint32_t ties = ch.rank == 0 ? t0 : need - t0;

        for (int i = tid; i < KVS_TOPK; i += 256) {
            const WarpPick hi = warp_pick(s_ord[i] > threshold), eq = warp_pick(s_ord[i] == threshold);
            if (lane == 0) { s_run[0][i >> 5] = __popc(hi.mask); s_run[1][i >> 5] = __popc(eq.mask); }
        }
        __syncthreads();
        const int32_t* tk  = topk + static_cast<size_t>(row) * KVS_TOPK;
        int32_t*       dst = sel + static_cast<size_t>(row) * KVS_TOPK;
        uint32_t above = 0u;
        for (int r = 0; r < KVS_TOPK / 32; ++r) above += s_run[0][r];
        uint32_t p_hi = 0u, p_eq = above;
        for (int i = tid, r = 0; i < KVS_TOPK; i += 256) {
            for (; r < (i >> 5); ++r) { p_hi += s_run[0][r]; p_eq += s_run[1][r]; }
            const uint32_t o = s_ord[i];
            const WarpPick hi = warp_pick(o > threshold), eq = warp_pick(o == threshold);
            if (o > threshold) dst[p_hi + hi.before] = tk[i];
            else if (o == threshold && p_eq + eq.before < above + ties) dst[p_eq + eq.before] = tk[i];
        }
        if (tid == 0) n_sel[row] = static_cast<int32_t>(above + ties);
    }
    kvs_finish_grid(ch, s);
}

// ---- Attention ----------------------------------------------------------------------------------------------------------------------

// Split-K attention of 16 heads over own rows, after sparse_mqa_fp8_attn_lanes_dev_tc_splitk_kernel<16>. Grid (ns, rows, 2): z = 0 are
// the own heads, z = 1 the heads of the peer. Part z * ns + x of a row gets the x-th share of the selected rows. The bounds ask for few
// enough registers to have four blocks per SM, which is what the shared memory allows. Without them the compiler takes 143, room for three.
__global__ void __launch_bounds__(128, 4) af_kvs_attn_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ q_peer, const KvsRows* __restrict__ rows,
    const uint8_t* __restrict__ kv_layer, const int32_t* __restrict__ sel, const int32_t* __restrict__ n_sel,
    float* __restrict__ o_part, float* __restrict__ m_part, float* __restrict__ l_part)
{
    constexpr int   BK         = 32;
    constexpr float SCALE_LOG2 = 0.0625f * 1.4426950408889634f;
    constexpr float LN2        = 0.6931471805599453f;
    const int ns = gridDim.x, sp = blockIdx.x, row = blockIdx.y, grp = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, r = lane & 3;
    const size_t part = (static_cast<size_t>(row) * (2 * ns) + grp * ns + sp) * KVS_HEADS;

    const bool listed = rows->local.rows[row] != 0;                // otherwise every own row counts
    const int  n_own  = rows->n_local[row], n = listed ? n_sel[row] : n_own;
    const int  tiles  = (n + BK - 1) / BK, per = (tiles + ns - 1) / ns;
    const int  t_beg  = sp * per, t_end = min(t_beg + per, tiles);
    if (t_beg >= t_end) {
        if (tid < KVS_HEADS) { m_part[part + tid] = -FLT_MAX; l_part[part + tid] = 0.0f; }
        return;
    }

    __align__(16) __shared__ uint8_t s_KV[2][BK][SPARSE_MQA_FP8_ROW_BYTES];   // 33,792 B
    __align__(16) __shared__ __half  s_Q[KVS_HEADS][264];                     //  8,448 B
    __align__(16) __shared__ __half  s_P[2][KVS_HEADS][40];                   //  2,560 B, for the two halves of V
    __shared__ float   s_S[KVS_HEADS][BK];
    __shared__ uint8_t s_valid[2][BK];
    __shared__ float   s_vrel[2][BK], s_alpha[KVS_HEADS], s_qmax[4], s_vmax[2];

    const __nv_bfloat16* q = grp == 0 ? qkv + static_cast<size_t>(row) * ((KVS_HEADS + 2) * KVS_HEAD_DIM)
                                      : q_peer + static_cast<size_t>(row) * (KVS_HEADS * KVS_HEAD_DIM);
    float amax = 0.0f;
    for (int i = tid; i < KVS_HEADS * KVS_HEAD_DIM; i += 128) amax = fmaxf(amax, fabsf(__bfloat162float(q[i])));
    amax = warp_max(amax);
    if (lane == 0) s_qmax[warp] = amax;
    __syncthreads();
    const float q_scale  = fmaxf(fmaxf(fmaxf(s_qmax[0], s_qmax[1]), fmaxf(s_qmax[2], s_qmax[3])) * (1.0f / 256.0f), 1e-6f);
    const float inv_q    = 1.0f / q_scale;
    const float qk_scale = q_scale * SCALE_LOG2;
    for (int i = tid; i < KVS_HEADS * KVS_HEAD_DIM; i += 128) s_Q[i >> 8][i & 255] = __float2half(__bfloat162float(q[i]) * inv_q);

    const uint32_t* table = rows->local.page_table[row];
    const int32_t*  list  = sel + static_cast<size_t>(row) * KVS_TOPK;
    auto load = [&](int stage, int k0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int  k  = warp * 8 + i;
            const int  j  = k0 + k < n ? (listed ? list[k0 + k] : k0 + k) : -1;
            const bool ok = j >= 0 && j < n_own;
            if (lane == 0) s_valid[stage][k] = ok ? 1 : 0;
            const uint8_t* src = ok ? kv_layer + static_cast<size_t>(table[j >> 8]) * KV_PAGE_BYTES + static_cast<size_t>(j & 255) * SPARSE_MQA_FP8_ROW_BYTES
                                    : kv_layer;
            cp16<256>(&s_KV[stage][k][lane * 16], src + lane * 16, ok);
            if (lane == 0) cp16<128>(&s_KV[stage][k][512], src + 512, ok);
        }
        cp_commit();
    };

    float m_i[4], l_i[4], o_acc[8][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { m_i[i] = -FLT_MAX; l_i[i] = 0.0f; }
    #pragma unroll
    for (int t = 0; t < 8; ++t) { o_acc[t][0] = o_acc[t][1] = o_acc[t][2] = o_acc[t][3] = 0.0f; }

    load(0, t_beg * BK);
    for (int ti = t_beg; ti < t_end; ++ti) {
        const int cur = (ti - t_beg) & 1;
        if (ti + 1 < t_end) {
            load(cur ^ 1, (ti + 1) * BK);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        // Q x K, one accumulator per half of K because each half has its own scale
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const int k_off = warp * 8;
        const uint8_t* k_row = s_KV[cur][k_off + g];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int d0 = half * 128 + ks * 16 + 2 * r;
                mma_16x8x16(acc[half],
                            *reinterpret_cast<const uint32_t*>(&s_Q[g][d0]),     *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0]),
                            *reinterpret_cast<const uint32_t*>(&s_Q[g][d0 + 8]), *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0 + 8]),
                            fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(k_row + d0)),
                            fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(k_row + d0 + 8)));
            }
        }
        const int kc0 = k_off + 2 * r, kc1 = kc0 + 1;
        const float* sc0 = reinterpret_cast<const float*>(s_KV[cur][kc0] + 512);
        const float* sc1 = reinterpret_cast<const float*>(s_KV[cur][kc1] + 512);
        const float a0 = sc0[0] * qk_scale, a1 = sc0[1] * qk_scale, b0 = sc1[0] * qk_scale, b1 = sc1[1] * qk_scale;
        const bool v0 = s_valid[cur][kc0] != 0, v1 = s_valid[cur][kc1] != 0;
        s_S[g][kc0]     = v0 ? fmaf(acc[0][0], a0, acc[1][0] * a1) : -FLT_MAX;
        s_S[g][kc1]     = v1 ? fmaf(acc[0][1], b0, acc[1][1] * b1) : -FLT_MAX;
        s_S[g + 8][kc0] = v0 ? fmaf(acc[0][2], a0, acc[1][2] * a1) : -FLT_MAX;
        s_S[g + 8][kc1] = v1 ? fmaf(acc[0][3], b0, acc[1][3] * b1) : -FLT_MAX;

        // Scales of V relative to the largest one of the tile, so that P * scale fits F16
        if (warp < 2) {
            const float vs = s_valid[cur][lane] ? *reinterpret_cast<const float*>(s_KV[cur][lane] + 520 + 4 * warp) : 0.0f;
            const float vm = warp_max(vs);
            s_vrel[warp][lane] = vm > 0.0f ? vs / vm : 0.0f;
            if (lane == 0) s_vmax[warp] = vm;
        }
        __syncthreads();

        const float rel0 = s_vrel[0][lane], rel1 = s_vrel[1][lane];
        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const int   h     = warp * 4 + hi;
            const float score = s_S[h][lane];
            const float m_new = fmaxf(m_i[hi], warp_max(score));
            const float alpha = m_i[hi] == -FLT_MAX ? 0.0f : exp2f(m_i[hi] - m_new);
            const float p     = score == -FLT_MAX ? 0.0f : exp2f(score - m_new);
            l_i[hi] = l_i[hi] * alpha + warp_sum(p);
            m_i[hi] = m_new;
            if (lane == 0) s_alpha[h] = alpha;
            s_P[0][h][lane] = __float2half(p * rel0);
            s_P[1][h][lane] = __float2half(p * rel1);
        }
        __syncthreads();

        // P x V: 64 columns of V per warp
        const int   vg = warp >> 1;
        const float vm = s_vmax[vg], alpha0 = s_alpha[g], alpha1 = s_alpha[g + 8];
        uint32_t pa[2][4];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            pa[half][0] = *reinterpret_cast<const uint32_t*>(&s_P[vg][g    ][16 * half + 2 * r    ]);
            pa[half][1] = *reinterpret_cast<const uint32_t*>(&s_P[vg][g + 8][16 * half + 2 * r    ]);
            pa[half][2] = *reinterpret_cast<const uint32_t*>(&s_P[vg][g    ][16 * half + 2 * r + 8]);
            pa[half][3] = *reinterpret_cast<const uint32_t*>(&s_P[vg][g + 8][16 * half + 2 * r + 8]);
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int vc = 256 + warp * 64 + g + nt * 8;
            float pv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int k = 16 * half + 2 * r;
                const uint16_t vp0 = static_cast<uint16_t>(s_KV[cur][k    ][vc] | (static_cast<uint16_t>(s_KV[cur][k + 1][vc]) << 8));
                const uint16_t vp1 = static_cast<uint16_t>(s_KV[cur][k + 8][vc] | (static_cast<uint16_t>(s_KV[cur][k + 9][vc]) << 8));
                mma_16x8x16(pv, pa[half][0], pa[half][1], pa[half][2], pa[half][3], fp8x2_to_f16x2(vp0), fp8x2_to_f16x2(vp1));
            }
            o_acc[nt][0] = fmaf(pv[0], vm, o_acc[nt][0] * alpha0);
            o_acc[nt][1] = fmaf(pv[1], vm, o_acc[nt][1] * alpha0);
            o_acc[nt][2] = fmaf(pv[2], vm, o_acc[nt][2] * alpha1);
            o_acc[nt][3] = fmaf(pv[3], vm, o_acc[nt][3] * alpha1);
        }
        __syncthreads();
    }

    if (lane == 0) {
        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            m_part[part + warp * 4 + hi] = m_i[hi] == -FLT_MAX ? -FLT_MAX : m_i[hi] * LN2;
            l_part[part + warp * 4 + hi] = l_i[hi];
        }
    }
    float* o0 = o_part + (part + g) * KVS_HEAD_DIM;
    float* o1 = o0 + 8 * KVS_HEAD_DIM;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = warp * 64 + nt * 8 + 2 * r;
        *reinterpret_cast<float2*>(o0 + col) = make_float2(o_acc[nt][0], o_acc[nt][1]);
        *reinterpret_cast<float2*>(o1 + col) = make_float2(o_acc[nt][2], o_acc[nt][3]);
    }
}

// AF_KVS_DECODE_32H bit 1: single-pass 32-head split-K attention over own K/V rows (grid: (ns, R, 1), 256 threads = 8 warps, 2 CTAs/SM).
// Warps 0..3 compute own 16 heads (grp = 0) and warps 4..7 compute peer 16 heads (grp = 1) from one shared double-buffered s_KV[2][32][528].
// Half 1 of Q stays in registers (32 uint32/thread) and s_P aliases into dead K bytes s_KV[cur][H][0..127] after the QxK barrier (47,080 B static SMEM).
__global__ void __launch_bounds__(256, 2) af_kvs_attn_32h_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ q_peer, const KvsRows* __restrict__ rows,
    const uint8_t* __restrict__ kv_layer, const int32_t* __restrict__ sel, const int32_t* __restrict__ n_sel,
    float* __restrict__ o_part, float* __restrict__ m_part, float* __restrict__ l_part)
{
    constexpr int   BK         = 32;
    constexpr float SCALE_LOG2 = 0.0625f * 1.4426950408889634f;
    constexpr float LN2        = 0.6931471805599453f;
    const int ns = gridDim.x, sp = blockIdx.x, row = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int grp = warp >> 2, w = warp & 3, ltid = tid & 127;
    const int g = lane >> 2, r = lane & 3;
    const size_t part = (static_cast<size_t>(row) * (2 * ns) + grp * ns + sp) * KVS_HEADS;

    const bool listed = rows->local.rows[row] != 0;
    const int  n_own  = rows->n_local[row], n = listed ? n_sel[row] : n_own;
    const int  tiles  = (n + BK - 1) / BK, per = (tiles + ns - 1) / ns;
    const int  t_beg  = sp * per, t_end = min(t_beg + per, tiles);
    if (t_beg >= t_end) {
        if (ltid < KVS_HEADS) { m_part[part + ltid] = -FLT_MAX; l_part[part + ltid] = 0.0f; }
        return;
    }

    __align__(16) __shared__ uint8_t s_KV[2][BK][SPARSE_MQA_FP8_ROW_BYTES];   // 33,792 B; dead K [0..127] aliases s_P after QxK barrier
    __align__(16) __shared__ __half  s_Q0[2][KVS_HEADS][136];                 //  8,704 B
    __shared__ float   s_S[2][KVS_HEADS][BK];                                 //  4,096 B
    __shared__ uint8_t s_valid[2][BK];                                        //     64 B
    __shared__ float   s_vrel[2][BK], s_alpha[2][KVS_HEADS], s_qmax[2][4], s_vmax[2];

    const __nv_bfloat16* q = grp == 0 ? qkv + static_cast<size_t>(row) * ((KVS_HEADS + 2) * KVS_HEAD_DIM)
                                      : q_peer + static_cast<size_t>(row) * (KVS_HEADS * KVS_HEAD_DIM);
    float amax = 0.0f;
    for (int i = ltid; i < KVS_HEADS * KVS_HEAD_DIM; i += 128) amax = fmaxf(amax, fabsf(__bfloat162float(q[i])));
    amax = warp_max(amax);
    if (lane == 0) s_qmax[grp][w] = amax;
    __syncthreads();
    const float q_scale  = fmaxf(fmaxf(fmaxf(s_qmax[grp][0], s_qmax[grp][1]), fmaxf(s_qmax[grp][2], s_qmax[grp][3])) * (1.0f / 256.0f), 1e-6f);
    const float inv_q    = 1.0f / q_scale;
    const float qk_scale = q_scale * SCALE_LOG2;
    for (int i = ltid; i < KVS_HEADS * 128; i += 128) {
        const int h = i >> 7, d = i & 127;
        s_Q0[grp][h][d] = __float2half(__bfloat162float(q[h * KVS_HEAD_DIM + d]) * inv_q);
    }
    uint32_t q1[8][4];
    auto pack_q2 = [&](int h, int d) -> uint32_t {
        const __half h0 = __float2half(__bfloat162float(q[h * KVS_HEAD_DIM + d    ]) * inv_q);
        const __half h1 = __float2half(__bfloat162float(q[h * KVS_HEAD_DIM + d + 1]) * inv_q);
        const __half2 h2 = __halves2half2(h0, h1);
        return *reinterpret_cast<const uint32_t*>(&h2);
    };
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int d0 = 128 + ks * 16 + 2 * r;
        q1[ks][0] = pack_q2(g,     d0);
        q1[ks][1] = pack_q2(g + 8, d0);
        q1[ks][2] = pack_q2(g,     d0 + 8);
        q1[ks][3] = pack_q2(g + 8, d0 + 8);
    }

    const uint32_t* table = rows->local.page_table[row];
    const int32_t*  list  = sel + static_cast<size_t>(row) * KVS_TOPK;
    auto load = [&](int stage, int k0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int  k  = warp * 4 + i;
            const int  j  = k0 + k < n ? (listed ? list[k0 + k] : k0 + k) : -1;
            const bool ok = j >= 0 && j < n_own;
            if (lane == 0) s_valid[stage][k] = ok ? 1 : 0;
            const uint8_t* src = ok ? kv_layer + static_cast<size_t>(table[j >> 8]) * KV_PAGE_BYTES + static_cast<size_t>(j & 255) * SPARSE_MQA_FP8_ROW_BYTES
                                    : kv_layer;
            cp16<256>(&s_KV[stage][k][lane * 16], src + lane * 16, ok);
            if (lane == 0) cp16<128>(&s_KV[stage][k][512], src + 512, ok);
        }
        cp_commit();
    };
    auto s_P = [&](int stage, int vg, int h) -> __half* {
        return reinterpret_cast<__half*>(&s_KV[stage][grp * KVS_HEADS + h][vg * 64]);
    };

    float m_i[4], l_i[4], o_acc[8][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { m_i[i] = -FLT_MAX; l_i[i] = 0.0f; }
    #pragma unroll
    for (int t = 0; t < 8; ++t) { o_acc[t][0] = o_acc[t][1] = o_acc[t][2] = o_acc[t][3] = 0.0f; }

    load(0, t_beg * BK);
    for (int ti = t_beg; ti < t_end; ++ti) {
        const int cur = (ti - t_beg) & 1;
        if (ti + 1 < t_end) {
            load(cur ^ 1, (ti + 1) * BK);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const int k_off = w * 8;
        const uint8_t* k_row = s_KV[cur][k_off + g];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d0 = ks * 16 + 2 * r;
            mma_16x8x16(acc[0],
                        *reinterpret_cast<const uint32_t*>(&s_Q0[grp][g][d0]),     *reinterpret_cast<const uint32_t*>(&s_Q0[grp][g + 8][d0]),
                        *reinterpret_cast<const uint32_t*>(&s_Q0[grp][g][d0 + 8]), *reinterpret_cast<const uint32_t*>(&s_Q0[grp][g + 8][d0 + 8]),
                        fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(k_row + d0)),
                        fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(k_row + d0 + 8)));
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d0 = 128 + ks * 16 + 2 * r;
            mma_16x8x16(acc[1],
                        q1[ks][0], q1[ks][1], q1[ks][2], q1[ks][3],
                        fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(k_row + d0)),
                        fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(k_row + d0 + 8)));
        }
        const int kc0 = k_off + 2 * r, kc1 = kc0 + 1;
        const float* sc0 = reinterpret_cast<const float*>(s_KV[cur][kc0] + 512);
        const float* sc1 = reinterpret_cast<const float*>(s_KV[cur][kc1] + 512);
        const float a0 = sc0[0] * qk_scale, a1 = sc0[1] * qk_scale, b0 = sc1[0] * qk_scale, b1 = sc1[1] * qk_scale;
        const bool v0 = s_valid[cur][kc0] != 0, v1 = s_valid[cur][kc1] != 0;
        s_S[grp][g][kc0]     = v0 ? fmaf(acc[0][0], a0, acc[1][0] * a1) : -FLT_MAX;
        s_S[grp][g][kc1]     = v1 ? fmaf(acc[0][1], b0, acc[1][1] * b1) : -FLT_MAX;
        s_S[grp][g + 8][kc0] = v0 ? fmaf(acc[0][2], a0, acc[1][2] * a1) : -FLT_MAX;
        s_S[grp][g + 8][kc1] = v1 ? fmaf(acc[0][3], b0, acc[1][3] * b1) : -FLT_MAX;

        if (warp < 2) {
            const float vs = s_valid[cur][lane] ? *reinterpret_cast<const float*>(s_KV[cur][lane] + 520 + 4 * warp) : 0.0f;
            const float vm = warp_max(vs);
            s_vrel[warp][lane] = vm > 0.0f ? vs / vm : 0.0f;
            if (lane == 0) s_vmax[warp] = vm;
        }
        __syncthreads();

        const float rel0 = s_vrel[0][lane], rel1 = s_vrel[1][lane];
        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const int   h     = w * 4 + hi;
            const float score = s_S[grp][h][lane];
            const float m_new = fmaxf(m_i[hi], warp_max(score));
            const float alpha = m_i[hi] == -FLT_MAX ? 0.0f : exp2f(m_i[hi] - m_new);
            const float p     = score == -FLT_MAX ? 0.0f : exp2f(score - m_new);
            l_i[hi] = l_i[hi] * alpha + warp_sum(p);
            m_i[hi] = m_new;
            if (lane == 0) s_alpha[grp][h] = alpha;
            s_P(cur, 0, h)[lane] = __float2half(p * rel0);
            s_P(cur, 1, h)[lane] = __float2half(p * rel1);
        }
        __syncthreads();

        const int   vg = w >> 1;
        const float vm = s_vmax[vg], alpha0 = s_alpha[grp][g], alpha1 = s_alpha[grp][g + 8];
        uint32_t pa[2][4];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            pa[half][0] = *reinterpret_cast<const uint32_t*>(&s_P(cur, vg, g    )[16 * half + 2 * r    ]);
            pa[half][1] = *reinterpret_cast<const uint32_t*>(&s_P(cur, vg, g + 8)[16 * half + 2 * r    ]);
            pa[half][2] = *reinterpret_cast<const uint32_t*>(&s_P(cur, vg, g    )[16 * half + 2 * r + 8]);
            pa[half][3] = *reinterpret_cast<const uint32_t*>(&s_P(cur, vg, g + 8)[16 * half + 2 * r + 8]);
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int vc = 256 + w * 64 + g + nt * 8;
            float pv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int k = 16 * half + 2 * r;
                const uint16_t vp0 = static_cast<uint16_t>(s_KV[cur][k    ][vc] | (static_cast<uint16_t>(s_KV[cur][k + 1][vc]) << 8));
                const uint16_t vp1 = static_cast<uint16_t>(s_KV[cur][k + 8][vc] | (static_cast<uint16_t>(s_KV[cur][k + 9][vc]) << 8));
                mma_16x8x16(pv, pa[half][0], pa[half][1], pa[half][2], pa[half][3], fp8x2_to_f16x2(vp0), fp8x2_to_f16x2(vp1));
            }
            o_acc[nt][0] = fmaf(pv[0], vm, o_acc[nt][0] * alpha0);
            o_acc[nt][1] = fmaf(pv[1], vm, o_acc[nt][1] * alpha0);
            o_acc[nt][2] = fmaf(pv[2], vm, o_acc[nt][2] * alpha1);
            o_acc[nt][3] = fmaf(pv[3], vm, o_acc[nt][3] * alpha1);
        }
        __syncthreads();
    }

    if (lane == 0) {
        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            m_part[part + w * 4 + hi] = m_i[hi] == -FLT_MAX ? -FLT_MAX : m_i[hi] * LN2;
            l_part[part + w * 4 + hi] = l_i[hi];
        }
    }
    float* o0 = o_part + (part + g) * KVS_HEAD_DIM;
    float* o1 = o0 + 8 * KVS_HEAD_DIM;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = w * 64 + nt * 8 + 2 * r;
        *reinterpret_cast<float2*>(o0 + col) = make_float2(o_acc[nt][0], o_acc[nt][1]);
        *reinterpret_cast<float2*>(o1 + col) = make_float2(o_acc[nt][2], o_acc[nt][3]);
    }
}

// ---- Message 2 ----------------------------------------------------------------------------------------------------------------------

// Weights that bring parts [0, NS) of one head to the common maximum mg. A part without rows has l = 0 and gets weight 0, its o is never
// read. Returns the sum of l at that maximum.
template <int NS>
__device__ __forceinline__ float kvs_weights(const float* m, const float* l, float mg, float w[NS]) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < NS; ++i) {
        w[i] = l[i * KVS_HEADS] > 0.0f ? expf(m[i * KVS_HEADS] - mg) : 0.0f;
        sum += l[i * KVS_HEADS] * w[i];
    }
    return sum;
}
template <int NS>
__device__ __forceinline__ float kvs_max_part(const float* m) {
    float mg = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < NS; ++i) mg = fmaxf(mg, m[i * KVS_HEADS]);
    return mg;
}
template <int NS>
__device__ __forceinline__ float4 kvs_sum4(const float* o, const float w[NS]) {
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < NS; ++i) {
        if (w[i] <= 0.0f) continue;
        const float4 p = *reinterpret_cast<const float4*>(o + static_cast<size_t>(i) * KVS_HEADS * KVS_HEAD_DIM);
        v.x = fmaf(p.x, w[i], v.x); v.y = fmaf(p.y, w[i], v.y); v.z = fmaf(p.z, w[i], v.z); v.w = fmaf(p.w, w[i], v.w);
    }
    return v;
}

// One block per row, 16 threads per head. Folds the parts of the peer's heads into one state per head.
template <int NS>
__global__ void __launch_bounds__(256) af_kvs_post_states_kernel(
    RdmaDevChannel ch, const KvsRows* __restrict__ rows, const float* __restrict__ o_part, const float* __restrict__ m_part,
    const float* __restrict__ l_part, int R, uint32_t tag)
{
    const uint64_t s = kvs_next_seq(ch);
    uint8_t* msg = ch.src[kvs_slot(s)][ch.rank];
    const int row = blockIdx.x, h = threadIdx.x >> 4, c = threadIdx.x & 15;
    if (row == 0 && threadIdx.x == 0) kvs_put_header(msg, tag, R, rows, s);
    const size_t part = (static_cast<size_t>(row) * (2 * NS) + NS) * KVS_HEADS + h;
    float w[NS];
    const float mg = kvs_max_part<NS>(m_part + part);
    const float lg = kvs_weights<NS>(m_part + part, l_part + part, mg, w);
    if (c == 0) reinterpret_cast<float2*>(msg + KVS_QP_HEADER + static_cast<size_t>(row) * KVS_QP_ML_ROW)[h] = make_float2(mg, lg);
    float* out = reinterpret_cast<float*>(msg + KVS_QP_HEADER + static_cast<size_t>(R) * KVS_QP_ML_ROW + static_cast<size_t>(row) * KVS_QP_V_ROW)
               + static_cast<size_t>(h) * KVS_HEAD_DIM;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = c * 16 + i * 4;
        *reinterpret_cast<float4*>(out + col) = kvs_sum4<NS>(o_part + part * KVS_HEAD_DIM + col, w);
    }
    kvs_post_grid(ch, s, static_cast<uint32_t>(kvs_qp_bytes_2(R)), RDMA_OP_ALLREDUCE);
}

// Waits for the peer's part of the own heads and merges it with the own parts
template <int NS>
__global__ void __launch_bounds__(256) af_kvs_merge_kernel(
    RdmaDevChannel ch, const KvsRows* __restrict__ rows, const float* __restrict__ o_part, const float* __restrict__ m_part,
    const float* __restrict__ l_part, __nv_bfloat16* __restrict__ out, int R, uint32_t tag, uint32_t* __restrict__ h_err)
{
    const uint64_t s = kvs_next_seq(ch);
    kvs_wait_grid(ch, s, kvs_qp_bytes_2(R));
    const uint8_t* msg = ch.src[kvs_slot(s)][ch.rank ^ 1];
    const int row = blockIdx.x, h = threadIdx.x >> 4, c = threadIdx.x & 15;
    if (row == 0 && threadIdx.x == 0) kvs_check_header(msg, tag, R, rows, s, h_err);

    const uint4 two = kvs_ld_cv16(msg + KVS_QP_HEADER + static_cast<size_t>(row) * KVS_QP_ML_ROW + static_cast<size_t>(h >> 1) * 16);
    const float mp = __uint_as_float((h & 1) ? two.z : two.x), lp = __uint_as_float((h & 1) ? two.w : two.y);
    const size_t part = static_cast<size_t>(row) * (2 * NS) * KVS_HEADS + h;
    float w[NS];
    const float mg   = fmaxf(kvs_max_part<NS>(m_part + part), mp);
    const float lo   = kvs_weights<NS>(m_part + part, l_part + part, mg, w);
    const float wp   = lp > 0.0f ? expf(mp - mg) : 0.0f;
    const float sum  = lo + lp * wp;
    const float norm = sum > 0.0f ? 1.0f / sum : 0.0f;

    const uint8_t* op = msg + KVS_QP_HEADER + static_cast<size_t>(R) * KVS_QP_ML_ROW + static_cast<size_t>(row) * KVS_QP_V_ROW
                      + static_cast<size_t>(h) * KVS_HEAD_DIM * 4;
    __nv_bfloat16* dst = out + (static_cast<size_t>(row) * KVS_HEADS + h) * KVS_HEAD_DIM;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = c * 16 + i * 4;
        float4 v = kvs_sum4<NS>(o_part + part * KVS_HEAD_DIM + col, w);
        if (wp > 0.0f) {
            const uint4 p = kvs_ld_cv16(op + static_cast<size_t>(col) * 4);
            v.x = fmaf(__uint_as_float(p.x), wp, v.x); v.y = fmaf(__uint_as_float(p.y), wp, v.y);
            v.z = fmaf(__uint_as_float(p.z), wp, v.z); v.w = fmaf(__uint_as_float(p.w), wp, v.w);
        }
        *reinterpret_cast<__nv_bfloat162*>(dst + col)     = __floats2bfloat162_rn(v.x * norm, v.y * norm);
        *reinterpret_cast<__nv_bfloat162*>(dst + col + 2) = __floats2bfloat162_rn(v.z * norm, v.w * norm);
    }
    kvs_finish_grid(ch, s);
}

// ---- AF_KVS_DECODE_32H bits 2 & 4: fused FITQ2 smqa.wo A8 epilogue and Split-KV Message 2 wait L2 prefetch -------------------------

constexpr float KVS_INV_SQRT_128 = 0.08838834764831844296f;

__device__ __forceinline__ int32_t kvs_dp4a_s8_ones(uint32_t a_s8x4, int32_t acc) {
    int32_t out;
    asm("dp4a.s32.s32 %0, %1, 0x01010101, %2;" : "=r"(out) : "r"(a_s8x4), "r"(acc));
    return out;
}
__device__ __forceinline__ void kvs_apply_signs4(float& v0, float& v1, float& v2, float& v3, uint32_t sign_word, int bit0) {
    const uint32_t bits = (sign_word >> bit0) & 0xFu;
    if (bits & 1u) v0 = -v0;
    if (bits & 2u) v1 = -v1;
    if (bits & 4u) v2 = -v2;
    if (bits & 8u) v3 = -v3;
}
__device__ __forceinline__ void kvs_wht128_warp(float& v0, float& v1, float& v2, float& v3) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    v0 *= KVS_INV_SQRT_128;
    v1 *= KVS_INV_SQRT_128;
    v2 *= KVS_INV_SQRT_128;
    v3 *= KVS_INV_SQRT_128;
}
__device__ __forceinline__ uint32_t kvs_quant_block128_a8_warp(
    float v0, float v1, float v2, float v3, float& out_scale, int32_t& out_block_sum)
{
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    amax = fmaxf(amax, 1e-8f);
    const float inv = 127.0f / amax;
    out_scale = amax * (1.0f / 127.0f);
    auto q8 = [&](float x) -> uint32_t {
        int qi = __float2int_rn(x * inv);
        qi = max(-127, min(127, qi));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    const uint32_t packed = q8(v0) | (q8(v1) << 8) | (q8(v2) << 16) | (q8(v3) << 24);
    int32_t s = kvs_dp4a_s8_ones(packed, 0);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    out_block_sum = s;
    return packed;
}

template <int NS, bool DO_WO_A8, bool DO_PF>
__global__ void __launch_bounds__(256) af_kvs_merge_ex_kernel(
    RdmaDevChannel ch, const KvsRows* __restrict__ rows, const float* __restrict__ o_part, const float* __restrict__ m_part,
    const float* __restrict__ l_part, __nv_bfloat16* __restrict__ out, int R, uint32_t tag, uint32_t* __restrict__ h_err,
    RdmaPfPlan pf, RdmaFitqA8Out a8)
{
    constexpr int D_WO = KVS_HEADS * KVS_HEAD_DIM;   // 4096 = 32 blocks of 128
    const uint64_t s = kvs_next_seq(ch);
    if constexpr (DO_PF) {
        if (static_cast<int>(blockIdx.x) >= R) {
            kvs_prefetch_plan_cta(pf, blockIdx.x - static_cast<unsigned>(R), ch.ready, s);
            kvs_finish_grid(ch, s);
            return;
        }
    }
    kvs_wait_grid(ch, s, kvs_qp_bytes_2(R));
    const uint8_t* msg = ch.src[kvs_slot(s)][ch.rank ^ 1];
    const int row = blockIdx.x, h = threadIdx.x >> 4, c = threadIdx.x & 15;
    if (row == 0 && threadIdx.x == 0) kvs_check_header(msg, tag, R, rows, s, h_err);

    const uint4 two = kvs_ld_cv16(msg + KVS_QP_HEADER + static_cast<size_t>(row) * KVS_QP_ML_ROW + static_cast<size_t>(h >> 1) * 16);
    const float mp = __uint_as_float((h & 1) ? two.z : two.x), lp = __uint_as_float((h & 1) ? two.w : two.y);
    const size_t part = static_cast<size_t>(row) * (2 * NS) * KVS_HEADS + h;
    float w[NS];
    const float mg   = fmaxf(kvs_max_part<NS>(m_part + part), mp);
    const float lo   = kvs_weights<NS>(m_part + part, l_part + part, mg, w);
    const float wp   = lp > 0.0f ? expf(mp - mg) : 0.0f;
    const float sum  = lo + lp * wp;
    const float norm = sum > 0.0f ? 1.0f / sum : 0.0f;

    __shared__ alignas(16) __nv_bfloat16 s_out[DO_WO_A8 ? D_WO : 8];
    __shared__ float s_wsum[DO_WO_A8 ? 16 : 1];

    const uint8_t* op = msg + KVS_QP_HEADER + static_cast<size_t>(R) * KVS_QP_ML_ROW + static_cast<size_t>(row) * KVS_QP_V_ROW
                      + static_cast<size_t>(h) * KVS_HEAD_DIM * 4;
    __nv_bfloat16* dst = out != nullptr ? out + (static_cast<size_t>(row) * KVS_HEADS + h) * KVS_HEAD_DIM : nullptr;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = c * 16 + i * 4;
        float4 v = kvs_sum4<NS>(o_part + part * KVS_HEAD_DIM + col, w);
        if (wp > 0.0f) {
            const uint4 p = kvs_ld_cv16(op + static_cast<size_t>(col) * 4);
            v.x = fmaf(__uint_as_float(p.x), wp, v.x); v.y = fmaf(__uint_as_float(p.y), wp, v.y);
            v.z = fmaf(__uint_as_float(p.z), wp, v.z); v.w = fmaf(__uint_as_float(p.w), wp, v.w);
        }
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x * norm, v.y * norm);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z * norm, v.w * norm);
        if constexpr (DO_WO_A8) {
            *reinterpret_cast<__nv_bfloat162*>(&s_out[h * KVS_HEAD_DIM + col    ]) = b01;
            *reinterpret_cast<__nv_bfloat162*>(&s_out[h * KVS_HEAD_DIM + col + 2]) = b23;
        }
        if (dst != nullptr) {
            *reinterpret_cast<__nv_bfloat162*>(dst + col    ) = b01;
            *reinterpret_cast<__nv_bfloat162*>(dst + col + 2) = b23;
        }
    }

    if constexpr (DO_WO_A8) {
        __syncthreads();
        const int warp_id = threadIdx.x >> 5;   // 0..7
        const int lane    = threadIdx.x & 31;
        uint32_t* qm  = a8.a8_q + static_cast<int64_t>(row) * (D_WO >> 2);
        float*    scm = a8.a8_scale + static_cast<int64_t>(row) * (D_WO >> 7);
        // Exact 16-warp standalone reduction order (fitq_rot_quant_a8_decode_kernel):
        //   s_wsum[w]     accumulates blk = w,     then blk = w + 16
        //   s_wsum[w + 8] accumulates blk = w + 8, then blk = w + 24
        float sum_lo = 0.0f, sum_hi = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int blk  = warp_id + (pass << 3);
            const int base = (blk << 7) + (lane << 2);
            const uint2 raw = *reinterpret_cast<const uint2*>(s_out + base);
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
            if (a8.sign_in != nullptr) {
                const uint32_t sw = a8.sign_in[(blk << 2) + (lane >> 3)];
                kvs_apply_signs4(v0, v1, v2, v3, sw, (lane & 7) << 2);
            }
            kvs_wht128_warp(v0, v1, v2, v3);
            float sc = 0.0f;
            int32_t bsum = 0;
            const uint32_t packed = kvs_quant_block128_a8_warp(v0, v1, v2, v3, sc, bsum);
            qm[(blk << 5) + lane] = packed;
            if (lane == 0) {
                scm[blk] = sc;
                if (pass & 1) sum_hi = fmaf(sc, static_cast<float>(bsum), sum_hi);
                else          sum_lo = fmaf(sc, static_cast<float>(bsum), sum_lo);
            }
        }
        if (lane == 0) {
            s_wsum[warp_id]     = sum_lo;
            s_wsum[warp_id + 8] = sum_hi;
        }
        __syncthreads();
        if (threadIdx.x == 0 && a8.a8_sum != nullptr) {
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) tot += s_wsum[i];
            a8.a8_sum[row] = tot;
        }
    }
    kvs_finish_grid(ch, s);
}

void build_wo_pf_plans(const LinearWeight& wo, int pf_ctas, uint32_t pf_kib, RdmaPfPlan& pl_sel, RdmaPfPlan& pl_mrg) {
    if (wo.data == nullptr || pf_ctas <= 0 || pf_kib == 0u) return;
    const uint32_t max_lines = pf_kib << 3;
    const uint8_t* base = static_cast<const uint8_t*>(wo.data);
    const size_t bytes = wo.data_bytes();
    const int raw_bands = (wo.mode == WeightQuantMode::FITQ2) ? (wo.N >> 4) : 1;
    uint32_t bands = 1u, bl = static_cast<uint32_t>(bytes >> 7);
    if (raw_bands > 0 && (bytes / static_cast<size_t>(raw_bands)) % 128 == 0 && (reinterpret_cast<uintptr_t>(base) & 127u) == 0u) {
        bands = static_cast<uint32_t>(raw_bands);
        bl    = static_cast<uint32_t>((bytes / static_cast<size_t>(raw_bands)) >> 7);
    }
    if (bl == 0u) return;

    pl_mrg.ctas      = pf_ctas;
    pl_mrg.max_lines = max_lines;
    pl_mrg.seg[0]    = {base, bands, bl};
    pl_mrg.n_seg     = 1;
    if (wo.mode == WeightQuantMode::FITQ2 && wo.fitq_s_row != nullptr && (reinterpret_cast<uintptr_t>(wo.fitq_s_row) & 127u) == 0u) {
        const uint32_t sl = static_cast<uint32_t>((static_cast<size_t>(wo.N) * sizeof(float)) >> 7);
        if (sl > 0u) pl_mrg.seg[pl_mrg.n_seg++] = {reinterpret_cast<const uint8_t*>(wo.fitq_s_row), 1u, sl};
    } else if (wo.scale != nullptr && (reinterpret_cast<uintptr_t>(wo.scale) & 127u) == 0u) {
        const uint32_t sl = static_cast<uint32_t>(wo.scale_bytes() >> 7);
        if (sl > 0u) pl_mrg.seg[pl_mrg.n_seg++] = {reinterpret_cast<const uint8_t*>(wo.scale), 1u, sl};
    }

    const uint32_t skip_per_band = (max_lines + bands - 1u) / bands;
    pl_sel.ctas = pf_ctas;
    if (bl > skip_per_band) {
        const uint32_t rem_bl = bl - skip_per_band;
        pl_sel.max_lines = std::min<uint32_t>(max_lines, bands * rem_bl);
        pl_sel.seg[0]    = {base + (static_cast<size_t>(skip_per_band) << 7), bands, bl};
        pl_sel.n_seg     = 1;
    } else {
        pl_sel.max_lines = std::min<uint32_t>(max_lines, bands * bl);
        pl_sel.seg[0]    = {base, bands, bl};
        pl_sel.n_seg     = 1;
    }
}

template <int NS>
void launch_states_and_merge(
    const RdmaDevChannel& ch, const KvsDecode& q, __nv_bfloat16* out, int R, uint32_t tag, uint32_t* h_err,
    bool do_wo_a8, const RdmaFitqA8Out& a8, const RdmaPfPlan& pf, cudaStream_t stream)
{
    RdmaUse use(ch, "split KV partial attention", stream);
    af_kvs_post_states_kernel<NS><<<R, 256, 0, stream>>>(ch, q.rows, q.o_part, q.m_part, q.l_part, R, tag);
    if (!do_wo_a8 && pf.ctas <= 0) {
        af_kvs_merge_kernel<NS><<<R, 256, 0, stream>>>(ch, q.rows, q.o_part, q.m_part, q.l_part, out, R, tag, h_err);
    } else if (do_wo_a8 && pf.ctas > 0) {
        af_kvs_merge_ex_kernel<NS, true, true><<<R + pf.ctas, 256, 0, stream>>>(
            ch, q.rows, q.o_part, q.m_part, q.l_part, out, R, tag, h_err, pf, a8);
    } else if (do_wo_a8) {
        af_kvs_merge_ex_kernel<NS, true, false><<<R, 256, 0, stream>>>(
            ch, q.rows, q.o_part, q.m_part, q.l_part, out, R, tag, h_err, pf, a8);
    } else {
        af_kvs_merge_ex_kernel<NS, false, true><<<R + pf.ctas, 256, 0, stream>>>(
            ch, q.rows, q.o_part, q.m_part, q.l_part, out, R, tag, h_err, pf, a8);
    }
}

// Parts per head group. Two groups give 12 and 8 blocks per row, as many as the replicated path uses for one and for several lanes.
constexpr int NS_ONE_LANE = 6, NS_LANES = 4;
static_assert(2 * NS_ONE_LANE <= KVS_QP_MAX_SPLITS && 2 * NS_LANES <= KVS_QP_MAX_SPLITS, "the partial softmax buffers are too small");

} // namespace

// ---- Engine members -------------------------------------------------------------------------------------------------------------------

void NemoChonkEngine::kvs_qp_attach() {
    KvsDecode& q = kvs_.qp;
    const DsaDecodeParts p = dsa_decode_parts();
    q.o_part = p.o; q.m_part = p.m; q.l_part = p.l; q.sm_count = p.sm_count;
    const size_t list = static_cast<size_t>(KVS_QP_ROWS) * KVS_TOPK * 4, queries = KVS_QP_ROWS * KVS_QP_Q_ROW;
    const size_t rows = (sizeof(KvsRows) + 255) & ~size_t(255), batch = (sizeof(SmqaLaneBatch) + 255) & ~size_t(255);
    const size_t bytes = rows + batch + 2 * list + queries + KVS_QP_ROWS * sizeof(int32_t);
    NC_CUDA_CHECK(cudaMalloc(&q.block, bytes));
    NC_CUDA_CHECK(cudaMemset(q.block, 0, bytes));
    uint8_t* b = static_cast<uint8_t*>(q.block);
    q.rows    = reinterpret_cast<KvsRows*>(b);        b += rows;
    q.batch   = reinterpret_cast<SmqaLaneBatch*>(b);  b += batch;
    q.own_ord = reinterpret_cast<uint32_t*>(b);       b += list;
    q.sel     = reinterpret_cast<int32_t*>(b);        b += list;
    q.q_peer  = reinterpret_cast<uint4*>(b);          b += queries;
    q.n_sel   = reinterpret_cast<int32_t*>(b);
    NC_CUDA_CHECK(cudaFuncSetAttribute(af_kvs_attn_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    NC_CUDA_CHECK(cudaFuncSetAttribute(af_kvs_attn_32h_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
}

void NemoChonkEngine::kvs_qp_begin(const SmqaLaneBatch* d_batch, int num_lanes, int total_rows, bool long_ctx) {
    if (!kvs_.on) return;
    const int rank = tp_.rank();
    if (kvs_.cfg.decode == 0) kvs_fatal(rank, "a decode graph was started with AF_KV_SPLIT_DECODE=0");
    if (kvs_.qp.block == nullptr) kvs_fatal(rank, "the decode buffers were not allocated at startup");
    if (num_lanes < 1 || num_lanes > SmqaLaneBatch::MAX_LANES || total_rows < 1 || total_rows > KVS_QP_ROWS) {
        kvs_fatal(rank, "query parallel decode takes 1 to 32 rows (lanes, rows)", num_lanes, total_rows);
    }
    if (kvs_.ready_layer >= 0) kvs_fatal(rank, "a gather started ahead was not used (layer, slot)", kvs_.ready_layer, kvs_.ready_slot);
    const int rd_delta = static_cast<int>(kv_pool_.slot_bundles_dev(0) - kv_pool_.slot_table_dev(0));
    if (bulk_mode(tp_.rdma_dev(), total_rows, long_ctx))
        af_kvs_rows_kernel<true><<<1, 32, 0, main_stream_>>>(d_batch, kvs_.qp.rows, total_rows, rd_delta, rank, 1);
    else
        af_kvs_rows_kernel<false><<<1, 32, 0, main_stream_>>>(d_batch, kvs_.qp.rows, total_rows, rd_delta, rank, long_ctx ? 1 : 0);
    if (kvs_.cfg.check) {
        af_kvs_check_batch_kernel<<<num_lanes, 256, 0, main_stream_>>>(
            d_batch, rd_delta, rank, static_cast<uint32_t>(kvs_.dev.capacity), 0, kvs_.dev.h_err);
    }
    NC_CUDA_CHECK(cudaGetLastError());
}

bool NemoChonkEngine::kvs_qp_layer(
    int layer, const SmqaLaneBatch* d_batch, int num_lanes, int max_rows, int total_rows, bool long_ctx,
    const LinearWeight* wo, bool* wo_a8_done)
{
    if (wo_a8_done != nullptr) *wo_a8_done = false;
    if (!kvs_.on) return false;
    const auto& cfg = weights_.cfg;
    const KvsDevice& d = kvs_.dev;
    const KvsDecode& q = kvs_.qp;
    const RdmaDevChannel& ch = tp_.rdma_dev();
    const cudaStream_t st = main_stream_;
    const int R = total_rows, lng = long_ctx ? 1 : 0;
    const int mode32 = static_cast<int>(af(AF_KVS_DECODE_32H));
    const int kv_rank = af(AF_KV_OWNER_WRITES) ? d.rank : -1;
    if (kvs_.cfg.check) {   // whatever reads the dump page gets NaN
        NC_CUDA_CHECK(cudaMemsetAsync(d.kv_layer(layer) + static_cast<size_t>(d.capacity) * KV_PAGE_BYTES, 0xFF, KV_PAGE_BYTES, st));
        NC_CUDA_CHECK(cudaMemsetAsync(d.idx_layer(layer) + static_cast<size_t>(d.capacity) * INDEXER_PAGE_BYTES, 0xFF, INDEXER_PAGE_BYTES, st));
    }

    if (long_ctx) {
        launch_dsa_indexer_prep_and_cache_lanes_dev(
            scratch_.idx_q_raw, scratch_.idx_k_norm, scratch_.idx_kw_raw + cfg.dsa_head_dim, cfg.dsa_kw_dim(),
            scratch_.idx_q_fp8, scratch_.idx_weights, d_batch, num_lanes, max_rows, layer, st, cfg.dsa_n_heads, kv_rank);
        if (af(AF_DSA_WIDE8) && max_rows <= AF_DSA_WIDE8_MAX_ROWS) {
            AfDsaKeys keys;
            keys.split_rank  = d.rank;
            keys.table_delta = static_cast<int>(kv_pool_.slot_bundles_dev(0) - kv_pool_.slot_table_dev(0));
            launch_af_dsa_wide8(scratch_.idx_q_fp8, scratch_.idx_weights, d_batch, num_lanes, layer, scratch_.idx_scores, KVS_TOPK,
                                q.sm_count, af(AF_DSA_SHARED8) != 0, st, keys);
        } else {
            launch_dsa_decode_score8(scratch_.idx_q_fp8, scratch_.idx_weights, &q.rows->local, R, 1, layer, scratch_.idx_scores, 0, st);
        }
        launch_dsa_decode_select(scratch_.idx_scores, &q.rows->local, R, 1, scratch_.idx_topk, KVS_TOPK, st);
    }

    RdmaPfPlan pl_sel{}, pl_mrg{};
    if ((mode32 & KVS_DEC32H_L2PF) != 0 && wo != nullptr && wo->data != nullptr && pf_plan_kib_ > 0u) {
        const int ctas = pf_plan_ctas_ > 0 ? pf_plan_ctas_ : 16;
        build_wo_pf_plans(*wo, ctas, pf_plan_kib_, pl_sel, pl_mrg);
    }

    // Everything before this point ran next to the exchange that the caller may have left open. The remaining writers run behind the
    // flight of message 1.
    kvs_wait_open_collective();
    {
        const bool bulk = bulk_mode(ch, R, long_ctx);
        const uint32_t tag = kvs_tag(1, layer, long_ctx) | (bulk ? 1u << 17 : 0u);
        RdmaUse use(ch, "split KV queries", st);
        if (bulk)
            af_kvs_post_queries_kernel<true><<<R, 256, 0, st>>>(ch, scratch_.smqa_qkv, q.rows, scratch_.idx_scores, scratch_.idx_topk, q.own_ord, R, lng, tag);
        else
            af_kvs_post_queries_kernel<false><<<R, 256, 0, st>>>(ch, scratch_.smqa_qkv, q.rows, scratch_.idx_scores, scratch_.idx_topk, q.own_ord, R, lng, tag);
        if (!long_ctx) launch_dsa_indexer_cache_k_only_lanes_dev(scratch_.idx_k_norm, d_batch, num_lanes, max_rows, layer, st, kv_rank);
        launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(
            scratch_.smqa_qkv, (KVS_HEADS + 2) * KVS_HEAD_DIM, KVS_HEADS * KVS_HEAD_DIM, d_batch, num_lanes, max_rows, layer, st, kv_rank);
        if (bulk) {
            af_kvs_select_kernel<true><<<R, 256, 0, st>>>(ch, q.rows, q.own_ord, scratch_.idx_topk, q.sel, q.n_sel, q.q_peer, R, lng, tag, d.h_err);
        } else if (pl_sel.ctas > 0) {
            af_kvs_select_pf_kernel<<<R + pl_sel.ctas, 256, 0, st>>>(
                ch, q.rows, q.own_ord, scratch_.idx_topk, q.sel, q.n_sel, q.q_peer, R, lng, tag, d.h_err, pl_sel);
        } else {
            af_kvs_select_kernel<false><<<R, 256, 0, st>>>(ch, q.rows, q.own_ord, scratch_.idx_topk, q.sel, q.n_sel, q.q_peer, R, lng, tag, d.h_err);
        }
    }

    const int ns = num_lanes == 1 ? NS_ONE_LANE : NS_LANES;
    if ((mode32 & KVS_DEC32H_ATTN) != 0) {
        af_kvs_attn_32h_kernel<<<dim3(ns, R, 1), 256, 0, st>>>(
            scratch_.smqa_qkv, reinterpret_cast<const __nv_bfloat16*>(q.q_peer), q.rows, d.kv_layer(layer), q.sel, q.n_sel, q.o_part, q.m_part, q.l_part);
    } else {
        af_kvs_attn_kernel<<<dim3(ns, R, 2), 128, 0, st>>>(
            scratch_.smqa_qkv, reinterpret_cast<const __nv_bfloat16*>(q.q_peer), q.rows, d.kv_layer(layer), q.sel, q.n_sel, q.o_part, q.m_part, q.l_part);
    }

    static const int dec_max_m = []() {
        const char* e = std::getenv("NC_FITQ2_DECODE_M32");
        return (e && std::atoi(e) == 0) ? 16 : 32;
    }();
    const int wo_row_step = (wo != nullptr && wo->fitq_rot_out > 1 && (wo->N >> 7) >= 1 && (wo->N >> 7) <= 512) ? dec_max_m : 16;
    const bool do_wo_a8 = (mode32 & KVS_DEC32H_WO_A8) != 0 && wo != nullptr && wo_a8_done != nullptr &&
                          wo->mode == WeightQuantMode::FITQ2 && wo->K == KVS_HEADS * KVS_HEAD_DIM && wo->N > 0 && R <= wo_row_step;
    RdmaFitqA8Out a8{};
    if (do_wo_a8) {
        uint32_t* a8_q = nullptr;
        float *a8_sc = nullptr, *a8_sum = nullptr, *a8_sum2 = nullptr;
        get_fitq_a8_buffers(st, a8_q, a8_sc, a8_sum, a8_sum2);
        a8.sign_in  = wo->fitq_sign_in;
        a8.a8_q     = a8_q;
        a8.a8_scale = a8_sc;
        a8.a8_sum   = (wo->fitq_code == FitqCode::FQ5) ? a8_sum : nullptr;
        *wo_a8_done = true;
    }
    __nv_bfloat16* attn_out = do_wo_a8 ? nullptr : scratch_.smqa_attn_out;
    if (num_lanes == 1) launch_states_and_merge<NS_ONE_LANE>(ch, q, attn_out, R, kvs_tag(2, layer, long_ctx), d.h_err, do_wo_a8, a8, pl_mrg, st);
    else                launch_states_and_merge<NS_LANES>(ch, q, attn_out, R, kvs_tag(2, layer, long_ctx), d.h_err, do_wo_a8, a8, pl_mrg, st);
    NC_CUDA_CHECK(cudaGetLastError());
    return true;
}

bool NemoChonkEngine::kvs_qp_lanes(int layer, const SpecLane* lanes, int num_lanes, int total_rows) {
    if (!kvs_qp_takes(total_rows) || num_lanes > SmqaLaneBatch::MAX_LANES) return false;
    kvs_stop_on_error(kvs_.dev);
    SmqaLaneBatch b{};
    b.num_lanes  = num_lanes;
    b.total_rows = total_rows;
    int longest = 0, own = 0;
    for (int l = 0; l < num_lanes; ++l) {
        const auto& s = slots_[lanes[l].slot_id];
        const int V = lanes[l].start_pos + lanes[l].rows;
        b.row0[l]       = lanes[l].row0;
        b.rows[l]       = lanes[l].rows;
        b.start_pos[l]  = lanes[l].start_pos;
        b.kv_cache[l]   = s.smqa_kv_cache;
        b.idx_cache[l]  = s.smqa_idx_cache;
        b.page_table[l] = s.smqa_page_table;
        b.max_rows      = std::max(b.max_rows, lanes[l].rows);
        b.kv_layer_stride_rows = s.kv_layer_stride_rows;
        longest = std::max(longest, V);
        own     = std::max(own, kvs_n_local(V, tp_.rank()));
    }
    b.score_stride = (own + 31) & ~31;
    if (static_cast<int64_t>(b.score_stride) * total_rows > static_cast<int64_t>(scratch_.max_score_rows) * weights_.rt.max_seq_len) {
        kvs_fatal(tp_.rank(), "the score buffer is too small (own rows, query rows)", own, total_rows);
    }
    af_kvs_put_batch_kernel<<<1, 1, 0, main_stream_>>>(b, kvs_.qp.batch);
    const bool long_ctx = longest > KVS_TOPK;
    kvs_qp_begin(kvs_.qp.batch, num_lanes, total_rows, long_ctx);
    return kvs_qp_layer(layer, kvs_.qp.batch, num_lanes, b.max_rows, total_rows, long_ctx);
}

} // namespace nc
