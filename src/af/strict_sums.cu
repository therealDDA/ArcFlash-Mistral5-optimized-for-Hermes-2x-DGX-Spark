// AF_STRICT_SUMS: kernels that put results into one fixed order (include/af_strict_sums.cuh says why and where).
//
// Sums are written with __fadd_rn / __fmul_rn, so that no compiler stage contracts or reorders them.

#include "af_strict_sums.cuh"
#include "af_knobs.h"
#include "nc_rdma.h"
#include "nc_types.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace nc {

namespace {

constexpr int MAX_BLOCKS = 1024;   // 128 wide blocks of a feed forward row (Flash has 88 per rank)
constexpr int MAX_TOPK   = 2048;   // a power of two, the sort below needs one

enum Stat { LISTS, TIES, RESCANS, WRONG, SUMS, N_STATS };

// ---------------------------------------------------------------------------------------------------------------------
// sums
// ---------------------------------------------------------------------------------------------------------------------
__global__ void af_strict_row_sum_kernel(const uint32_t* __restrict__ a8_q, const float* __restrict__ a8_scale, float* __restrict__ a8_sum, int N, uint32_t* stats) {
    const int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, blocks = N >> 7;
    const uint32_t* q  = a8_q + static_cast<int64_t>(m) * (N >> 2);
    const float*    sc = a8_scale + static_cast<int64_t>(m) * blocks;
    __shared__ float s_part[MAX_BLOCKS];
    for (int b = warp; b < blocks; b += 8) {
        const uint32_t w = q[(b << 5) + lane];
        int v = static_cast<int8_t>(w) + static_cast<int8_t>(w >> 8) + static_cast<int8_t>(w >> 16) + static_cast<int8_t>(w >> 24);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_part[b] = __fmul_rn(sc[b], static_cast<float>(v));
    }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f, size = 0.0f;
        for (int b = 0; b < blocks; ++b) { sum = __fadd_rn(sum, s_part[b]); size = __fadd_rn(size, fabsf(s_part[b])); }
        // Each addition rounds by 2^-24 of `size` at most, in either order. Values that are not finite have no such limit
        const float room = __fmul_rn(size, static_cast<float>(blocks) * 1.1920929e-7f);
        if (size <= 3.4e38f && !(fabsf(a8_sum[m] - sum) <= room)) atomicAdd(stats + SUMS, 1u);
        else a8_sum[m] = sum;
    }
}

__global__ void af_strict_slots_kernel(int32_t* __restrict__ id, float* __restrict__ out, int L) {
    const int p = blockIdx.x;
    float* row = out + static_cast<int64_t>(p) * L;
    for (int i = threadIdx.x; i < L; i += blockDim.x) row[i] = 0.0f;
    if (threadIdx.x == 0) id[p] = p;
}

__global__ void af_strict_reduce_slots_kernel(const float* __restrict__ slots, const int32_t* __restrict__ gather_tok, int total_slots, int top_k,
                                              float* __restrict__ out_accum, int L) {
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ int s_slot[AF_STRICT_MAX_SLOTS];
    __shared__ int s_n;
    if (tid == 0) {
        int n = 0;
        for (int p = 0; p < total_slots; ++p) {
            if ((gather_tok != nullptr ? gather_tok[p] : p / top_k) == t) s_slot[n++] = p;
        }
        s_n = n;
    }
    __syncthreads();
    const int n = s_n;
    for (int i = tid; i < L; i += blockDim.x) {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) sum = __fadd_rn(sum, slots[static_cast<int64_t>(s_slot[k]) * L + i]);
        out_accum[static_cast<int64_t>(t) * L + i] = sum;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// DSA top-k lists
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t ord_of(float f) {   // float_to_ord of sparse_mqa_kernels.cu, larger score, larger number, but -0 is 0:
    uint32_t u = __float_as_uint(f);                    // some of the kernels before this one compare floats
    if (u == 0x80000000u) u = 0u;
    return u ^ (-static_cast<int32_t>(u >> 31) | 0x80000000u);
}

struct Cand { float score; uint32_t key; };             // DsaCand of sparse_mqa_kernels.cu

// Everything a list may be chosen from, in any order
struct DenseRow {
    const float* score;
    uint32_t     n;
    __device__ __forceinline__ uint32_t size() const { return n; }
    __device__ __forceinline__ void get(uint32_t i, uint32_t& key, uint32_t& ord) const { key = i; ord = ord_of(score[i]); }
};
struct CandRow {                                         // candidates above tau, then the positions with score tau, below all of them
    const Cand*     cand;
    const uint32_t* eq;
    uint32_t        n_gt, n_eq;
    __device__ __forceinline__ uint32_t size() const { return n_gt + n_eq; }
    __device__ __forceinline__ void get(uint32_t i, uint32_t& key, uint32_t& ord) const {
        if (i < n_gt) { key = cand[i].key; ord = ord_of(cand[i].score); } else { key = eq[i - n_gt]; ord = 0u; }
    }
};

struct ListSmem {
    int32_t  list[MAX_TOPK];
    uint32_t edge, found, above, above_found, at_edge, n;
};

__device__ __forceinline__ void sort_list(int32_t* s) {  // bitonic, 256 threads, starts and ends with a barrier
    for (int k = 2; k <= MAX_TOPK; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            __syncthreads();
            for (int i = threadIdx.x; i < MAX_TOPK; i += blockDim.x) {
                const int o = i ^ j;
                if (o < i) continue;
                const int32_t a = s[i], b = s[o];
                if ((a > b) == ((i & k) == 0)) { s[i] = b; s[o] = a; }
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ bool in_list(const int32_t* s, int n, uint32_t key) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (s[mid] < static_cast<int32_t>(key)) lo = mid + 1; else hi = mid;
    }
    return lo < n && s[lo] == static_cast<int32_t>(key);
}

template <class Row>
__device__ void order_list(const Row& row, int32_t* __restrict__ dst, int topk, ListSmem& s, uint32_t* stats) {
    const uint32_t tid = threadIdx.x, n = row.size(), k = static_cast<uint32_t>(topk);
    uint32_t key, ord;
    for (int i = tid; i < MAX_TOPK; i += blockDim.x) s.list[i] = (i < topk) ? dst[i] : INT_MAX;
    if (tid == 0) { s.edge = UINT_MAX; s.found = s.above = s.above_found = s.at_edge = 0u; }
    sort_list(s.list);

    uint32_t low = UINT_MAX, found = 0u;                 // the lowest score in the list
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        row.get(i, key, ord);
        if (in_list(s.list, topk, key)) { low = min(low, ord); ++found; }
    }
    atomicMin(&s.edge, low);
    atomicAdd(&s.found, found);
    __syncthreads();
    const uint32_t edge = s.edge;
    uint32_t above = 0u, above_found = 0u, at_edge = 0u;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        row.get(i, key, ord);
        if (ord > edge) { ++above; if (in_list(s.list, topk, key)) ++above_found; }
        else if (ord == edge) ++at_edge;
    }
    atomicAdd(&s.above, above);
    atomicAdd(&s.above_found, above_found);
    atomicAdd(&s.at_edge, at_edge);
    __syncthreads();

    // Correct: topk different positions of this row, and none with a higher score is missing
    const bool ok = s.found == k && s.above_found == s.above;
    if (tid == 0) atomicAdd(stats + (ok ? LISTS : WRONG), 1u);
    if (!ok) return;
    const uint32_t need = k - s.above;
    if (s.at_edge != need) {
        if (tid == 0) atomicAdd(stats + TIES, 1u);
        uint32_t last = 0u;                              // position of the tie number `need`, counted from the lowest position. 21 bits:
                                                         // MAX_SEQ_LEN is at most 2^20
        for (int bit = 20; bit >= 0; --bit) {
            if (tid == 0) s.n = 0u;
            __syncthreads();
            uint32_t c = 0u;
            for (uint32_t i = tid; i < n; i += blockDim.x) {
                row.get(i, key, ord);
                if (ord == edge && key < last + (1u << bit)) ++c;
            }
            atomicAdd(&s.n, c);
            __syncthreads();
            if (s.n < need) last += 1u << bit;
            __syncthreads();
        }
        if (tid == 0) s.n = 0u;
        for (int i = tid; i < MAX_TOPK; i += blockDim.x) s.list[i] = INT_MAX;
        __syncthreads();
        for (uint32_t i = tid; i < n; i += blockDim.x) {
            row.get(i, key, ord);
            if (ord > edge || (ord == edge && key <= last)) {
                const uint32_t at = atomicAdd(&s.n, 1u);
                if (at < k) s.list[at] = static_cast<int32_t>(key);
            }
        }
        sort_list(s.list);
    }
    for (int i = tid; i < topk; i += blockDim.x) dst[i] = s.list[i];
}

__global__ void af_strict_topk_dense_kernel(const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_indices, int start_pos, int topk,
                                            uint32_t* stats, int row_gap) {
    __shared__ ListSmem s;
    const int t = blockIdx.x, len = start_pos + t + ((t >> 7) * row_gap) + 1; // [AF:AF_QP_DSA_BATCH] [/AF]
    if (len <= topk) return;
    order_list(DenseRow{scores + static_cast<int64_t>(t) * stride, static_cast<uint32_t>(len)}, topk_indices + static_cast<int64_t>(t) * topk, topk, s, stats);
}

__global__ void af_strict_topk_lanes_kernel(const float* __restrict__ scores, const SmqaLaneBatch* __restrict__ d_batch, int32_t* __restrict__ topk_indices,
                                            int topk, uint32_t* stats) {
    __shared__ ListSmem s;
    const SmqaLaneBatch& batch = *d_batch;
    const int t = blockIdx.x, l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    const int g_row = batch.row0[l] + t, len = batch.start_pos[l] + t + 1;
    if (len <= topk) return;
    order_list(DenseRow{scores + static_cast<int64_t>(g_row) * batch.score_stride, static_cast<uint32_t>(len)},
               topk_indices + static_cast<int64_t>(g_row) * topk, topk, s, stats);
}

// The candidate buffers hold every position that can be chosen. Upstream stops storing positions with score tau at topk of them
__device__ __forceinline__ bool complete(uint32_t gt, uint32_t eq, int cap, int topk) {
    const uint32_t k = static_cast<uint32_t>(topk);
    return gt >= k ? gt <= static_cast<uint32_t>(cap) : (gt + eq >= k && eq < k);
}

__global__ void af_strict_topk_cands_kernel(AfStrictCands c, int32_t* __restrict__ topk_indices, int start_pos, int topk, uint32_t* stats, int row_gap) {
    __shared__ ListSmem s;
    const int t = blockIdx.x;
    const uint32_t gt = c.gt_cnt[t], eq = c.eq_cnt[t];
    if (start_pos + t + ((t >> 7) * row_gap) + 1 <= topk || !complete(gt, eq, c.cand_cap, topk)) return; // [AF:AF_QP_DSA_BATCH] [/AF]
    const CandRow row{static_cast<const Cand*>(c.cand) + static_cast<int64_t>(t) * c.cand_cap, c.eq_keys + static_cast<int64_t>(t) * topk,
                      gt, gt < static_cast<uint32_t>(topk) ? eq : 0u};
    order_list(row, topk_indices + static_cast<int64_t>(t) * topk, topk, s, stats);
}

// Scores a whole row and selects from it, for the rows the kernel above leaves out. The formula is dsa_prefill_repair_overflow_kernel's.
template <int H>
__global__ void af_strict_topk_rescan_kernel(AfStrictCands c, const uint8_t* __restrict__ q_fp8, const float* __restrict__ weights,
                                             const uint8_t* __restrict__ idx_k_cache, const uint32_t* __restrict__ page_table,
                                             int32_t* __restrict__ topk_indices, int start_pos, int topk, uint32_t* stats, int row_gap) {
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, len = start_pos + t + ((t >> 7) * row_gap) + 1; // [AF:AF_QP_DSA_BATCH] [/AF]
    if (len <= topk || complete(c.gt_cnt[t], c.eq_cnt[t], c.cand_cap, topk)) return;
    int32_t* dst = topk_indices + static_cast<int64_t>(t) * topk;

    __shared__ float    s_q[H][128];
    __shared__ float    s_w[H];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_ord[8];
    __shared__ uint32_t s_edge, s_left;
    for (int i = tid; i < H * 128; i += blockDim.x) {
        __nv_fp8_e4m3 v;
        v.__x = q_fp8[static_cast<int64_t>(t) * H * 128 + i];
        s_q[i >> 7][i & 127] = static_cast<float>(v);
    }
    if (tid < H) s_w[tid] = weights[static_cast<int64_t>(t) * H + tid];
    if (tid == 0) { s_edge = 0u; s_left = static_cast<uint32_t>(topk); atomicAdd(stats + RESCANS, 1u); }
    __syncthreads();

    auto score = [&](int j) -> uint32_t {                // the whole warp, the result is valid in lane 0
        const uint32_t page = page_table ? page_table[j >> 8] : static_cast<uint32_t>(j >> 8);
        const uint8_t* base = idx_k_cache + static_cast<size_t>(page) * INDEXER_PAGE_BYTES;
        const uint32_t pack = *reinterpret_cast<const uint32_t*>(base + static_cast<size_t>(j & 255) * 128 + lane * 4);
        float kv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { __nv_fp8_e4m3 v; v.__x = static_cast<uint8_t>(pack >> (8 * i)); kv[i] = static_cast<float>(v); }
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < H; ++h) {
            const float* q = s_q[h] + lane * 4;
            float dot = __fmul_rn(q[3], kv[3]);
            dot = __fmaf_rn(q[2], kv[2], dot);
            dot = __fmaf_rn(q[1], kv[1], dot);
            dot = __fmaf_rn(q[0], kv[0], dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, off));
            total = __fmaf_rn(s_w[h], fmaxf(0.0f, dot), total);
        }
        return ord_of(__fmul_rn(total, reinterpret_cast<const float*>(base + INDEXER_PAGE_K_BYTES)[j & 255]));
    };

    for (int shift = 24; shift >= 0; shift -= 8) {       // score at the edge, eight bits at a time
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t pre = s_edge, mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
        for (int j = warp; j < len; j += 8) {
            const uint32_t o = score(j);
            if (lane == 0 && (o & mask) == pre) atomicAdd(&s_hist[(o >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t left = s_left, b = 255u;
            while (b > 0u && s_hist[b] < left) left -= s_hist[b--];
            s_edge = pre | (b << shift);
            s_left = left;                               // how many of this bucket belong to the list
        }
        __syncthreads();
    }
    const uint32_t edge = s_edge;
    uint32_t left = s_left;
    int      n    = 0;
    for (int j0 = 0; j0 < len; j0 += 8) {
        if (j0 + warp < len) {
            const uint32_t o = score(j0 + warp);
            if (lane == 0) s_ord[warp] = o;
        } else if (lane == 0) {
            s_ord[warp] = 0u;
        }
        __syncthreads();
        if (tid == 0) {
            for (int w = 0; w < 8; ++w) {
                const uint32_t o = s_ord[w];
                if (o < edge || (o == edge && left == 0u) || n >= topk) continue;
                if (o == edge) --left;
                dst[n++] = j0 + w;
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// draft candidates
// ---------------------------------------------------------------------------------------------------------------------
__global__ void af_strict_draft_pairs_kernel(const float* __restrict__ logits, int cols, int col0, int max_k, const DraftLaneDesc* __restrict__ descs,
                                             const float* __restrict__ tile_max, RdmaSparsePair* __restrict__ pairs, int32_t* __restrict__ cnts,
                                             int32_t* __restrict__ prop_slots) {
    const int b = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const DraftLaneDesc d = descs[b];
    const bool drawn = d.greedy == 0 && d.temperature > 1e-6f && d.prop_slot >= 0;
    if (tid == 0) prop_slots[b] = drawn ? d.prop_slot : -1;
    if (!drawn) { if (tid == 0) cnts[b] = 0; return; }
    const double cutoff = (d.min_p > 0.0f)               // the formula of the upstream kernel
        ? static_cast<double>(tile_max[b * PARALLEL_VERIFY_TILES]) + static_cast<double>(d.temperature) * log(static_cast<double>(d.min_p)) : -1e300;
    const float*    row = logits + static_cast<int64_t>(b) * cols;
    RdmaSparsePair* dst = pairs + static_cast<int64_t>(b) * max_k;
    __shared__ uint32_t s_bits[8];
    int n = 0;
    for (int c0 = 0; c0 < cols; c0 += 256) {
        const int      c    = c0 + tid;
        const bool     in   = c < cols && static_cast<double>(row[c]) >= cutoff;
        const uint32_t bits = __ballot_sync(0xffffffffu, in);
        if (lane == 0) s_bits[warp] = bits;
        __syncthreads();
        int at = n + __popc(bits & ((1u << lane) - 1u));
        for (int w = 0; w < 8; ++w) {
            const int k = __popc(s_bits[w]);
            if (w < warp) at += k;
            n += k;
        }
        if (in && at < max_k) dst[at] = RdmaSparsePair{col0 + c, row[c]};
        __syncthreads();
    }
    if (tid == 0) cnts[b] = n;
}

// ---------------------------------------------------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------------------------------------------------
std::mutex g_mu;

// Page locked host memory: it starts at zero without a stream operation, and the host reads it without one.
uint32_t* stats_mem() {
    static uint32_t* p = nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    if (p == nullptr) {
        NC_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&p), N_STATS * sizeof(uint32_t)));
        for (int i = 0; i < N_STATS; ++i) p[i] = 0u;
    }
    return p;
}

// One set per stream, because work on two streams runs side by side. Never freed: captured graphs keep the addresses.
AfStrictSlots slot_mem(cudaStream_t stream, int L) {
    static std::map<cudaStream_t, AfStrictSlots> all;
    std::lock_guard<std::mutex> lk(g_mu);
    AfStrictSlots& e = all[stream];
    if (e.L < L) {
        AfStrictSlots n;
        NC_CUDA_CHECK(cudaMalloc(&n.id, AF_STRICT_MAX_SLOTS * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&n.out, static_cast<size_t>(AF_STRICT_MAX_SLOTS) * L * sizeof(float)));
        n.L = L;
        e = n;
    }
    return e;
}

void check_topk(int topk) {
    if (topk > MAX_TOPK) throw std::runtime_error("AF_STRICT_SUMS: DSA lists of more than 2048 positions are not supported");
}

} // namespace

bool af_strict() { return af(AF_STRICT_SUMS) != 0; }

void af_strict_prepare(cudaStream_t stream, int latent_dim) {
    stats_mem();
    slot_mem(stream, latent_dim);
}

void af_strict_row_sums(const uint32_t* a8_q, const float* a8_scale, float* a8_sum, int M, int N, cudaStream_t stream) {
    if (M <= 0) return;
    if ((N >> 7) > MAX_BLOCKS || (N & 127) != 0) throw std::runtime_error("AF_STRICT_SUMS: feed forward width " + std::to_string(N) + " is not supported");
    af_strict_row_sum_kernel<<<M, 256, 0, stream>>>(a8_q, a8_scale, a8_sum, N, stats_mem());
}

AfStrictSlots af_strict_slots(int total_slots, int L, cudaStream_t stream) {
    if (total_slots > AF_STRICT_MAX_SLOTS) throw std::runtime_error("AF_STRICT_SUMS: more than 32 rows in a decode batch of experts");
    const AfStrictSlots s = slot_mem(stream, L);
    af_strict_slots_kernel<<<total_slots, 256, 0, stream>>>(s.id, s.out, L);
    return s;
}

void af_strict_reduce_slots(const AfStrictSlots& slots, const int32_t* gather_tok, int total_slots, int top_k, float* out_accum, int T, int L,
                            cudaStream_t stream) {
    af_strict_reduce_slots_kernel<<<T, 256, 0, stream>>>(slots.out, gather_tok, total_slots, top_k, out_accum, L);
}

void af_strict_topk_dense(const float* scores, int stride, int32_t* topk_indices, int T, int start_pos, int topk, cudaStream_t stream, int row_gap) {
    check_topk(topk);
    if (T > 0 && start_pos + (T - 1) + (((T - 1) >> 7) * row_gap) + 1 > topk)
        af_strict_topk_dense_kernel<<<T, 256, 0, stream>>>(scores, stride, topk_indices, start_pos, topk, stats_mem(), row_gap);
}

void af_strict_topk_lanes(const float* scores, const SmqaLaneBatch* d_batch, int num_lanes, int max_rows, int32_t* topk_indices, int topk,
                          cudaStream_t stream) {
    check_topk(topk);
    af_strict_topk_lanes_kernel<<<dim3(max_rows, num_lanes), 256, 0, stream>>>(scores, d_batch, topk_indices, topk, stats_mem());
}

void af_strict_topk_cands(const AfStrictCands& c, const uint8_t* q_fp8, const float* weights, const uint8_t* idx_k_cache,
                          const uint32_t* page_table, int n_heads, int32_t* topk_indices, int T, int start_pos, int topk, cudaStream_t stream, int row_gap) {
    check_topk(topk);
    if (T <= 0 || start_pos + (T - 1) + (((T - 1) >> 7) * row_gap) + 1 <= topk) return;
    af_strict_topk_cands_kernel<<<T, 256, 0, stream>>>(c, topk_indices, start_pos, topk, stats_mem(), row_gap);
    if (n_heads == 8) {
        af_strict_topk_rescan_kernel<8><<<T, 256, 0, stream>>>(c, q_fp8, weights, idx_k_cache, page_table, topk_indices, start_pos, topk, stats_mem(), row_gap);
    } else {
        af_strict_topk_rescan_kernel<4><<<T, 256, 0, stream>>>(c, q_fp8, weights, idx_k_cache, page_table, topk_indices, start_pos, topk, stats_mem(), row_gap);
    }
}

void af_strict_draft_pairs(const float* logits, int B, int cols, int col0, int max_k, const DraftLaneDesc* descs, const float* tile_max,
                           RdmaSparsePair* pairs, int32_t* cnts, int32_t* prop_slots, cudaStream_t stream) {
    if (B > 0) af_strict_draft_pairs_kernel<<<B, 256, 0, stream>>>(logits, cols, col0, max_k, descs, tile_max, pairs, cnts, prop_slots);
}

AfStrictStats af_strict_stats() {
    const volatile uint32_t* p = stats_mem();
    return {p[LISTS], p[TIES], p[RESCANS], p[WRONG], p[SUMS]};
}

void af_strict_report(int rank) {
    if (!af_strict()) return;
    static uint32_t last = 0;
    const AfStrictStats s = af_strict_stats();
    const uint32_t now = s.lists + s.rescans + s.wrong + s.sums;
    if (now == last) return;
    last = now;
    std::fprintf(stderr, "[af] strict, rank %d: %u top-k lists in order, %u of them with ties at the edge, %u scored again, %u WRONG%s\n", rank, s.lists, s.ties,
                 s.rescans, s.wrong, s.wrong != 0 ? " (not a correct top-k, left as they were, this run need not repeat)" : "");
    if (s.sums != 0) std::fprintf(stderr, "[af] strict, rank %d: %u row sums of the feed forward layers are WRONG (no order of the additions gives them, left as they were)\n", rank, s.sums);
}

double af_strict_ms(double measured, double nominal) { return af_strict() ? nominal : measured; }

} // namespace nc
