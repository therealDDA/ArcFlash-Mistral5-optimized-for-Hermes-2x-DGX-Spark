// AF_MOE_COMBINE: the routed experts of a decode step (at most 16 rows) in three launches.
//
//   prep   block 0 groups the top-10 routes by expert, blocks 1 .. T rotate and quantize one row each. Neither reads what the
//          other writes, so they need no order and share a launch.
//   W1     upstream's kernel, launched by launch_moe_fitq2_latent.
//   W2     upstream's product. Every block stores its weighted slot rows, and the block that arrives last for an N128 column
//          range adds the ten rows of every token and writes the result, as BF16 when the caller wants BF16.
//
// The W2 epilogue takes the idea of SHARED16_COMBINE in the DeepSeek edition (patch 0260: the sum over the routes belongs to the
// epilogue of the last projection, not to a launch of its own). The shared expert itself cannot join here: its output has the model
// width, the routed one is still latent and has the all-reduce, a norm and the up projection ahead of it. The residual all-reduce
// already adds both.
//
// Every value, and the order of every sum, is the one of AF_MOE_W2_NOATOMIC (src/af/moe_w2_reduce.cu), so the two knobs give the
// same bits. No block waits for another one: a block that is not the last leaves.
#include "af_moe.cuh"
#include "moe_prims.cuh"

namespace nc {
namespace {

using namespace afm;

constexpr int TOP_K = 10;

// Text of fitq_moe_group_decode_fused_kernel with recorded slots, 256 threads.
__device__ __forceinline__ void group_routes(const AfMoeCombine& a) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_warp_tot[8];
    __shared__ int32_t s_warp_ch[8];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int total_slots = a.T * TOP_K;

    s_cnt[tid] = 0;
    s_cnt[tid + 256] = 0;
    __syncthreads();
    const int e = (tid < total_slots) ? a.topk_ids[tid] : -1;
    const bool routed = e >= 0 && e < a.num_experts;
    if (routed) atomicAdd(&s_cnt[e], 1);
    __syncthreads();

    // Every thread owns two experts. Exclusive scan over the slots and over the chunks of 8 rows.
    const int e0 = (wid << 6) + (lane << 1);
    const int c0 = s_cnt[e0], c1 = s_cnt[e0 + 1];
    const int ch0 = (c0 + 7) >> 3, ch1 = (c1 + 7) >> 3;
    int scan_c = c0 + c1, scan_ch = ch0 + ch1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int uc = __shfl_up_sync(0xffffffffu, scan_c, off), uch = __shfl_up_sync(0xffffffffu, scan_ch, off);
        if (lane >= off) { scan_c += uc; scan_ch += uch; }
    }
    if (lane == 31) { s_warp_tot[wid] = scan_c; s_warp_ch[wid] = scan_ch; }
    __syncthreads();
    int base_c = 0, base_ch = 0, all_ch = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wid) { base_c += s_warp_tot[w]; base_ch += s_warp_ch[w]; }
        all_ch += s_warp_ch[w];
    }
    const int off0 = base_c + scan_c - (c0 + c1), off1 = off0 + c0;
    const int chunk0 = base_ch + scan_ch - (ch0 + ch1), chunk1 = chunk0 + ch0;
    s_off[e0] = off0;
    s_off[e0 + 1] = off1;
    if (tid == 0) *a.num_chunks = all_ch;
    for (int k = 0; k < ch0; ++k) a.chunks[chunk0 + k] = AfMoeChunk{e0, off0 + (k << 3), min(c0 - (k << 3), 8), 0};
    for (int k = 0; k < ch1; ++k) a.chunks[chunk1 + k] = AfMoeChunk{e0 + 1, off1 + (k << 3), min(c1 - (k << 3), 8), 0};
    __syncthreads();

    if (tid >= total_slots) return;
    if (!routed) { a.slot[tid] = -1; return; }       // a missing route contributes zero
    const int dst = atomicAdd(&s_off[e], 1);
    a.slot[tid] = dst;
    a.gather_tok[dst] = tid / TOP_K;
    a.gather_wt[dst]  = a.topk_weights[tid];
}

// quant_block128_a8_warp without the block sum. afm::quant_block128 differs from it for a NaN, which upstream's decode turns into 0.
__device__ __forceinline__ uint32_t quant_block128_f2i(const float (&v)[4], float& scale) {
    const float amax = fmaxf(warp_absmax(v), 1e-8f);
    const float inv  = 127.0f / amax;
    scale = amax * (1.0f / 127.0f);
    uint32_t packed = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = max(-127, min(127, __float2int_rn(__fmul_rn(v[j], inv))));
        packed |= (static_cast<uint32_t>(q) & 0xFFu) << (8 * j);
    }
    return packed;
}

// fitq_rot_quant_a8_decode_kernel for one row, without the activation sums (the experts have 3.5 bit weights, which need none).
__device__ __forceinline__ void rotate_quantize(const AfMoeCombine& a, int m) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n_blk = a.L >> 7;
    float sg[5];
    wht_signs(sg, lane);
    for (int blk = warp; blk < n_blk; blk += 16) {
        const uint2 raw = *reinterpret_cast<const uint2*>(a.x + static_cast<int64_t>(m) * a.L + (blk << 7) + (lane << 2));
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const uint32_t sign = a.w1_sign_in[(blk << 2) + (lane >> 3)] >> ((lane & 7) << 2);
        float v[4] = {lo.x, lo.y, hi.x, hi.y};
        #pragma unroll
        for (int j = 0; j < 4; ++j) if ((sign >> j) & 1u) v[j] = -v[j];
        wht128(v, sg);
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], INV_SQRT_128);
        float scale;
        a.x_q[static_cast<int64_t>(m) * (a.L >> 2) + (blk << 5) + lane] = quant_block128_f2i(v, scale);
        if (lane == 0) a.x_sc[static_cast<int64_t>(m) * n_blk + blk] = scale;
    }
}

__global__ void af_moe_prep_combine_kernel(const AfMoeCombine a) {
    if (blockIdx.x != 0) {
        rotate_quantize(a, blockIdx.x - 1);
        return;
    }
    if (threadIdx.x < 256) group_routes(a);
}

__device__ __forceinline__ float4 ld_cg_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

// 128 columns of one token, one warp. A null partial writes zeros.
template <bool BF16>
__device__ __forceinline__ void store_row(const AfMoeCombine& a, int t, int col, const float (&v)[4]) {
    const int64_t at = static_cast<int64_t>(t) * a.L + col;
    if constexpr (BF16) {
        __nv_bfloat162 r[2] = {__floats2bfloat162_rn(v[0], v[1]), __floats2bfloat162_rn(v[2], v[3])};
        *reinterpret_cast<uint2*>(a.out_bf16 + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&r[0]), *reinterpret_cast<const uint32_t*>(&r[1]));
    } else {
        *reinterpret_cast<float4*>(a.out_f32 + at) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

// Grid (L / 128, bound of the chunks, K splits). fitq_moe_w2_a8_imma_kernel<1, true> up to the stores into `partial`.
template <bool BF16>
__global__ void af_moe_w2_combine_kernel(const AfMoeCombine a) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int blk = blockIdx.x, split = blockIdx.z, splits = gridDim.z;
    const int col = (blk << 7) + (lane << 2);
    const int n_chunks = *a.num_chunks;
    if (static_cast<int>(blockIdx.y) >= n_chunks) {
        if (n_chunks == 0 && blockIdx.y == 0 && split == 0) {      // no valid route at all: nobody arrives
            const float zero[4] = {};
            for (int t = warp; t < a.T; t += 8) store_row<BF16>(a, t, col, zero);
        }
        return;
    }
    const AfMoeChunk cm = a.chunks[blockIdx.y];
    const int H = a.H, L = a.L, n_kb = H >> 7;
    const int g = lane >> 2, c = lane & 3;
    const int kb0 = n_kb * split / splits, n_loc = n_kb * (split + 1) / splits - kb0;

    union Smem {
        alignas(16) uint32_t tiles[8][2][K128_WORDS];
        float z[8][132];
        int last;                                                  // after the epilogue
    };
    __shared__ Smem sm;

    const uint64_t policy = evict_first_policy();
    const uint32_t* src = a.w2_streams + ((static_cast<int64_t>(cm.expert_id) * (L >> 4) + (blk << 3) + warp) * (H >> 4) + (kb0 << 3)) * TILE_WORDS;
    const int m0 = c << 1, m1 = m0 + 1;
    float acc[4] = {};
    cp_weights(sm.tiles[warp][0], src, lane, true, policy);
    cp_commit();
    for (int lk = 0; lk < n_loc; ++lk) {
        if (lk + 1 < n_loc) {
            cp_weights(sm.tiles[warp][(lk + 1) & 1], src + static_cast<int64_t>(lk + 1) * K128_WORDS, lane, true, policy);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncwarp();
        const uint32_t* tile = sm.tiles[warp][lk & 1];
        const int kb = kb0 + lk;
        int32_t d[4] = {};
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t w[4], b0 = 0u, b1 = 0u;
            decode_fq3p5(tile + kk * 56, g, c, w[0], w[1]);
            decode_fq3p5(tile + kk * 56 + TILE_WORDS, g, c, w[2], w[3]);
            if (g < cm.count) {
                const uint32_t* q = a.inter_q + static_cast<int64_t>(cm.start + g) * (H >> 2) + (kb << 5) + (kk << 3) + c;
                b0 = q[0];
                b1 = q[4];
            }
            imma_m16n8k32(d, w, b0, b1);
        }
        const float sc0 = (m0 < cm.count) ? a.inter_sc[static_cast<int64_t>(cm.start + m0) * n_kb + kb] : 0.0f;
        const float sc1 = (m1 < cm.count) ? a.inter_sc[static_cast<int64_t>(cm.start + m1) * n_kb + kb] : 0.0f;
        acc[0] = __fmaf_rn(static_cast<float>(d[0]), sc0, acc[0]);
        acc[1] = __fmaf_rn(static_cast<float>(d[1]), sc1, acc[1]);
        acc[2] = __fmaf_rn(static_cast<float>(d[2]), sc0, acc[2]);
        acc[3] = __fmaf_rn(static_cast<float>(d[3]), sc1, acc[3]);
    }

    __syncthreads();                                               // the tiles become the plane of the epilogue
    const int r0 = (warp << 4) + (g << 1);
    const float* srow = a.w2_srow + static_cast<int64_t>(cm.expert_id) * L + (blk << 7) + r0;
    const float sr0 = srow[0], sr1 = srow[1];
    if (m0 < cm.count) { sm.z[m0][r0] = __fmul_rn(acc[0], sr0); sm.z[m0][r0 + 1] = __fmul_rn(acc[2], sr1); }
    if (m1 < cm.count) { sm.z[m1][r0] = __fmul_rn(acc[1], sr0); sm.z[m1][r0 + 1] = __fmul_rn(acc[3], sr1); }
    __syncthreads();

    const int slots = a.T * TOP_K;
    if (warp < cm.count) {                                         // at most 8 rows, one per warp
        const float4 z = *reinterpret_cast<const float4*>(&sm.z[warp][lane << 2]);
        float v[4] = {z.x, z.y, z.z, z.w}, sg[5];
        wht_signs(sg, lane);
        wht128(v, sg);
        const uint32_t sign = a.w2_sign_out[cm.expert_id * (L >> 5) + (blk << 2) + (lane >> 3)] >> ((lane & 7) << 2);
        const float wt = a.gather_wt[cm.start + warp];
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], ((sign >> j) & 1u) ? -INV_SQRT_128 : INV_SQRT_128), wt);
        *reinterpret_cast<float4*>(a.partial + static_cast<int64_t>(split * slots + cm.start + warp) * L + col) = make_float4(v[0], v[1], v[2], v[3]);
    }

    // The counter of these 128 columns is zero between launches: the last block of a launch resets it.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        sm.last = atomicAdd(a.arrive + blk, 1) + 1 == n_chunks * splits;
        if (sm.last) a.arrive[blk] = 0;
        __threadfence();
    }
    __syncthreads();
    if (!sm.last) return;

    for (int t = warp; t < a.T; t += 8) {                          // af_reduce_w2_slots
        const int my_slot = lane < TOP_K ? a.slot[t * TOP_K + lane] : -1;
        float s[4] = {};
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            const int from = __shfl_sync(0xffffffffu, my_slot, k);
            if (from < 0) continue;
            for (int z = 0; z < splits; ++z) {
                const float4 v = ld_cg_f4(reinterpret_cast<const float4*>(a.partial + static_cast<int64_t>(z * slots + from) * L + col));
                s[0] = __fadd_rn(s[0], v.x);
                s[1] = __fadd_rn(s[1], v.y);
                s[2] = __fadd_rn(s[2], v.z);
                s[3] = __fadd_rn(s[3], v.w);
            }
        }
        store_row<BF16>(a, t, col, s);
    }
}

} // namespace

bool af_moe_combine_fits(int T, int H, int L, int num_experts, int splits) {
    return T > 0 && T <= 16 && num_experts > 0 && num_experts <= 512 && H > 0 && L > 0 && ((H | L) & 127) == 0 &&
           (H >> 7) >= splits && (L >> 7) <= AF_MOE_COMBINE_COUNTERS &&
           static_cast<size_t>(splits) * T * TOP_K * L * sizeof(float) <= AF_MOE_COMBINE_PARTIAL_BYTES;
}

void af_launch_moe_prep_combine(const AfMoeCombine& a, cudaStream_t stream) {
    af_moe_prep_combine_kernel<<<a.T + 1, 512, 0, stream>>>(a);
}

void af_launch_moe_w2_combine(const AfMoeCombine& a, int grid_chunks, int splits, cudaStream_t stream) {
    const dim3 grid(a.L >> 7, grid_chunks, splits);
    if (a.out_bf16 != nullptr) af_moe_w2_combine_kernel<true><<<grid, 256, 0, stream>>>(a);
    else                       af_moe_w2_combine_kernel<false><<<grid, 256, 0, stream>>>(a);
}

} // namespace nc
