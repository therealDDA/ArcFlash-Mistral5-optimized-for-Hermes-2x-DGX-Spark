// AF_WIN3_PIPE: the window between two mixers as a pipeline of two streams. AF_FFN_PIPE: the same for the pass in front of an FFN pair.
//
// The window writes the wide residual, reads it twice, quantizes the rows of the next projection and multiplies them. Per GDP layer and
// 16,384 rows the first half moves about 1.9 GB and is bound by DRAM, the multiplication is bound by the tensor cores and the L2 cache.
// Upstream runs them one after the other, so each one leaves idle what the other one needs. Here a helper stream computes the wide pass of
// the next rows on a few SMs while the caller's stream multiplies the current ones. The number of blocks of the pass is fixed (the value of
// the knob), and each block takes many rows: with one block per row, as upstream has it, the pass would take every SM that a tile leaves.
//
// No buffer is added for the rows: the one of the quantized rows is cut into two or more slots, a pass waits until the projection has read its
// slot. The small BF16 projection behind the wide pass runs on the helper stream too, and get_cached_cublas_handle() gives every stream that
// calls cuBLAS its own handle and 32 MiB of workspace. The engine has two calling streams, so that is 64 MiB.
//
// The bits are upstream's. Wide pass and 5 bit projection treat every row alone, so a step may end at any row. The BF16 projection is a cuBLAS
// GEMM, which promises the same bits only for the same call: its result for a row can change with the number of rows. So it keeps upstream's
// tiles, also where a step ends inside one. With tiles of its own bench_layers on a GX10 found 180 words of a GDP window and 302 of an SMQA
// window (16,384 rows) changed in the last place, as many for every number of blocks and rows per step.

#include "af_knobs.h"
#include "af_win3.cuh"
#include "nc_kernels.cuh"

#include <algorithm>
#include <map>
#include <mutex>

namespace nc {
namespace {

using bf16 = __nv_bfloat16;

// wht128_warp, apply_signs4 and quant_block128_a8_warp of src/kernels/fitq_kernels.cu
constexpr float INV_SQRT_128 = 0.08838834764831844296f;

__device__ __forceinline__ void signs4(float& v0, float& v1, float& v2, float& v3, uint32_t word, int bit0) {
    const uint32_t bits = (word >> bit0) & 0xFu;
    if (bits & 1u) v0 = -v0;
    if (bits & 2u) v1 = -v1;
    if (bits & 4u) v2 = -v2;
    if (bits & 8u) v3 = -v3;
}
__device__ __forceinline__ void wht128(float& v0, float& v1, float& v2, float& v3, int lane) {
    const float a0 = __fadd_rn(v0, v1), a1 = __fsub_rn(v0, v1), a2 = __fadd_rn(v2, v3), a3 = __fsub_rn(v2, v3);
    v0 = __fadd_rn(a0, a2); v2 = __fsub_rn(a0, a2); v1 = __fadd_rn(a1, a3); v3 = __fsub_rn(a1, a3);
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float s = (lane & mask) ? -1.0f : 1.0f;
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, mask), p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, mask), p3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        v0 = __fmaf_rn(v0, s, p0); v1 = __fmaf_rn(v1, s, p1); v2 = __fmaf_rn(v2, s, p2); v3 = __fmaf_rn(v3, s, p3);
    }
    v0 = __fmul_rn(v0, INV_SQRT_128); v1 = __fmul_rn(v1, INV_SQRT_128); v2 = __fmul_rn(v2, INV_SQRT_128); v3 = __fmul_rn(v3, INV_SQRT_128);
}
__device__ __forceinline__ uint32_t quant128(float v0, float v1, float v2, float v3, float& scale, int32_t& sum) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    amax = fmaxf(amax, 1e-8f);
    const float inv = 127.0f / amax;
    scale = amax * (1.0f / 127.0f);
    const auto q8 = [&](float x) { return static_cast<uint32_t>(max(-127, min(127, __float2int_rn(__fmul_rn(x, inv))))) & 0xFFu; };
    const uint32_t packed = q8(v0) | (q8(v1) << 8) | (q8(v2) << 16) | (q8(v3) << 24);
    int32_t s;
    asm("dp4a.s32.s32 %0, %1, 0x01010101, 0;" : "=r"(s) : "r"(packed));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    sum = s;
    return packed;
}
__device__ __forceinline__ float2 lo2(uint2 v) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)); }
__device__ __forceinline__ float2 hi2(uint2 v) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)); }
__device__ __forceinline__ uint2  pack(__nv_bfloat162 a, __nv_bfloat162 b) { return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b)); }

// fitq_wide_write_dual_read_rmsnorm_a8_kernel for rows blockIdx.x, blockIdx.x + gridDim.x, ... The first read always goes to int8.
// With one update and one read it is fitq_wide_write_read_rmsnorm_a8_kernel<WRITE>. The expressions with sums of products are upstream's text, because the compiler fuses them.
template <bool HAS_U1, bool HAS_EXTRA, bool DO_READ2, bool WRITE = true>
__global__ void af_win3_rows_kernel(bf16* __restrict__ wide_streams, const bf16* __restrict__ u1, const bf16* __restrict__ w1_logit, const bf16* __restrict__ ret1_logit,
                                    const bf16* __restrict__ u2, const bf16* __restrict__ extra_u2, const bf16* __restrict__ w2_logit, const bf16* __restrict__ ret2_logit,
                                    float max_forget, const bf16* __restrict__ read1_logit, const bf16* __restrict__ norm1_weight, const uint32_t* __restrict__ sign_in,
                                    uint32_t* __restrict__ A_q, float* __restrict__ A_scale, float* __restrict__ A_sum, bf16* __restrict__ out1_bf16,
                                    const bf16* __restrict__ read2_logit, const bf16* __restrict__ norm2_weight, bf16* __restrict__ out2_normed, int M, int D, int num_streams, float eps)
{
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, n_blks = D >> 7;
    __shared__ float s_w1[4], s_ret1[4], s_w2[4], s_ret2[4], s_r1[4], s_r2[4], s_red[16];
    __shared__ __align__(8) bf16 s_mix1[6144];
    __shared__ __align__(8) bf16 s_mix2[DO_READ2 ? 6144 : 4];

    if (threadIdx.x < num_streams) {
        const int s = threadIdx.x;
        if constexpr (HAS_U1) {
            const float wl = __bfloat162float(w1_logit[s]), rl = __bfloat162float(ret1_logit[s]);
            s_w1[s]   = (1.0f / (1.0f + expf(-wl))) * 2.0f;
            s_ret1[s] = 1.0f - max_forget * (1.0f / (1.0f + expf(rl)));
        }
        const float wl = __bfloat162float(w2_logit[s]), rl = __bfloat162float(ret2_logit[s]);
        s_w2[s]   = (1.0f / (1.0f + expf(-wl))) * 2.0f;
        s_ret2[s] = 1.0f - max_forget * (1.0f / (1.0f + expf(rl)));
        const float r1 = __bfloat162float(read1_logit[s]);
        s_r1[s] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-r1))));
        if constexpr (DO_READ2) {
            const float r2 = __bfloat162float(read2_logit[s]);
            s_r2[s] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-r2))));
        }
    }

    for (int m = blockIdx.x; m < M; m += gridDim.x) {
        __syncthreads();                                     // the first time for the factors, later for s_red
        const int64_t row = static_cast<int64_t>(m) * D;
        bf16* row_streams = wide_streams + row * num_streams;
        float ss1 = 0.0f, ss2 = 0.0f;
        for (int blk = warp_id; blk < n_blks; blk += 16) {
            const int base = (blk << 7) + (lane << 2);
            float2 u101, u123;
            if constexpr (HAS_U1) {
                const uint2 r1 = *reinterpret_cast<const uint2*>(u1 + row + base);
                u101 = lo2(r1); u123 = hi2(r1);
            }
            const uint2 r2 = *reinterpret_cast<const uint2*>(u2 + row + base);
            float2 u201 = lo2(r2), u223 = hi2(r2);
            if constexpr (HAS_EXTRA) {
                const uint2 re = *reinterpret_cast<const uint2*>(extra_u2 + row + base);
                const float2 e01 = lo2(re), e23 = hi2(re);
                u201.x += e01.x; u201.y += e01.y; u223.x += e23.x; u223.y += e23.y;
            }
            float m10 = 0.0f, m11 = 0.0f, m12 = 0.0f, m13 = 0.0f, m20 = 0.0f, m21 = 0.0f, m22 = 0.0f, m23 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (s < num_streams) {
                    uint2* sp = reinterpret_cast<uint2*>(row_streams + static_cast<int64_t>(s) * D + base);
                    const uint2 sr = *sp;
                    float2 x01 = lo2(sr), x23 = hi2(sr);
                    __nv_bfloat162 b01, b23;
                    if constexpr (HAS_U1) {
                        const float ws1 = s_w1[s], rt1 = s_ret1[s];
                        b01 = __floats2bfloat162_rn(fmaf(u101.x, ws1, x01.x * rt1), fmaf(u101.y, ws1, x01.y * rt1));
                        b23 = __floats2bfloat162_rn(fmaf(u123.x, ws1, x23.x * rt1), fmaf(u123.y, ws1, x23.y * rt1));
                        x01 = __bfloat1622float2(b01);
                        x23 = __bfloat1622float2(b23);
                    }
                    const float ws2 = s_w2[s], rt2 = s_ret2[s];
                    b01 = __floats2bfloat162_rn(fmaf(u201.x, ws2, x01.x * rt2), fmaf(u201.y, ws2, x01.y * rt2));
                    b23 = __floats2bfloat162_rn(fmaf(u223.x, ws2, x23.x * rt2), fmaf(u223.y, ws2, x23.y * rt2));
                    if constexpr (WRITE) *sp = pack(b01, b23);
                    const float2 xf01 = __bfloat1622float2(b01), xf23 = __bfloat1622float2(b23);
                    const float r1 = s_r1[s];
                    m10 = fmaf(r1, xf01.x, m10); m11 = fmaf(r1, xf01.y, m11);
                    m12 = fmaf(r1, xf23.x, m12); m13 = fmaf(r1, xf23.y, m13);
                    if constexpr (DO_READ2) {
                        const float rr2 = s_r2[s];
                        m20 = fmaf(rr2, xf01.x, m20); m21 = fmaf(rr2, xf01.y, m21);
                        m22 = fmaf(rr2, xf23.x, m22); m23 = fmaf(rr2, xf23.y, m23);
                    }
                }
            }
            {
                const __nv_bfloat162 mb01 = __floats2bfloat162_rn(m10, m11), mb23 = __floats2bfloat162_rn(m12, m13);
                *reinterpret_cast<uint2*>(s_mix1 + base) = pack(mb01, mb23);
                const float2 mf01 = __bfloat1622float2(mb01), mf23 = __bfloat1622float2(mb23);
                ss1 += mf01.x * mf01.x + mf01.y * mf01.y + mf23.x * mf23.x + mf23.y * mf23.y;
            }
            if constexpr (DO_READ2) {
                const __nv_bfloat162 mb01 = __floats2bfloat162_rn(m20, m21), mb23 = __floats2bfloat162_rn(m22, m23);
                *reinterpret_cast<uint2*>(s_mix2 + base) = pack(mb01, mb23);
                const float2 mf01 = __bfloat1622float2(mb01), mf23 = __bfloat1622float2(mb23);
                ss2 += mf01.x * mf01.x + mf01.y * mf01.y + mf23.x * mf23.x + mf23.y * mf23.y;
            }
        }

        const auto inv_rms = [&](float ss) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if (lane == 0) s_red[warp_id] = ss;
            __syncthreads();
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) tot += s_red[i];
            __syncthreads();
            return rsqrtf(tot / static_cast<float>(D) + eps);
        };
        const float inv_rms1 = inv_rms(ss1);
        const float inv_rms2 = DO_READ2 ? inv_rms(ss2) : 0.0f;

        float w_sum = 0.0f;
        for (int blk = warp_id; blk < n_blks; blk += 16) {
            const int base = (blk << 7) + (lane << 2);
            {
                const uint2 mr = *reinterpret_cast<const uint2*>(s_mix1 + base), wr = *reinterpret_cast<const uint2*>(norm1_weight + base);
                const float2 mf01 = lo2(mr), mf23 = hi2(mr), wf01 = lo2(wr), wf23 = hi2(wr);
                const __nv_bfloat162 nb01 = __floats2bfloat162_rn(mf01.x * inv_rms1 * wf01.x, mf01.y * inv_rms1 * wf01.y);
                const __nv_bfloat162 nb23 = __floats2bfloat162_rn(mf23.x * inv_rms1 * wf23.x, mf23.y * inv_rms1 * wf23.y);
                if (out1_bf16 != nullptr) *reinterpret_cast<uint2*>(out1_bf16 + row + base) = pack(nb01, nb23);
                const float2 nf01 = __bfloat1622float2(nb01), nf23 = __bfloat1622float2(nb23);
                float v0 = nf01.x, v1 = nf01.y, v2 = nf23.x, v3 = nf23.y;
                if (sign_in != nullptr) signs4(v0, v1, v2, v3, sign_in[(blk << 2) + (lane >> 3)], (lane & 7) << 2);
                wht128(v0, v1, v2, v3, lane);
                float sc = 0.0f;
                int32_t bsum = 0;
                A_q[static_cast<int64_t>(m) * (D >> 2) + (blk << 5) + lane] = quant128(v0, v1, v2, v3, sc, bsum);
                if (lane == 0) {
                    A_scale[static_cast<int64_t>(m) * n_blks + blk] = sc;
                    w_sum = fmaf(sc, static_cast<float>(bsum), w_sum);
                }
            }
            if constexpr (DO_READ2) {
                const uint2 mr = *reinterpret_cast<const uint2*>(s_mix2 + base), wr = *reinterpret_cast<const uint2*>(norm2_weight + base);
                const float2 mf01 = lo2(mr), mf23 = hi2(mr), wf01 = lo2(wr), wf23 = hi2(wr);
                const __nv_bfloat162 nb01 = __floats2bfloat162_rn(mf01.x * inv_rms2 * wf01.x, mf01.y * inv_rms2 * wf01.y);
                const __nv_bfloat162 nb23 = __floats2bfloat162_rn(mf23.x * inv_rms2 * wf23.x, mf23.y * inv_rms2 * wf23.y);
                *reinterpret_cast<uint2*>(out2_normed + row + base) = pack(nb01, nb23);
            }
        }
        if (A_sum != nullptr) {
            if (lane == 0) s_red[warp_id] = w_sum;
            __syncthreads();
            if (threadIdx.x == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) tot += s_red[i];
                A_sum[m] = tot;
            }
        }
    }
}

constexpr int MAX_SLOTS = 8;
struct Helper {
    cudaStream_t s = nullptr;
    cudaEvent_t start = nullptr, passed[MAX_SLOTS] = {}, multiplied[MAX_SLOTS] = {};
};
Helper& helper_of(cudaStream_t st) {                          // one helper per calling stream, for the life of the process
    static std::mutex mu;
    static std::map<cudaStream_t, Helper> all;
    std::lock_guard<std::mutex> lock(mu);
    Helper& h = all[st];
    if (h.s == nullptr) {
        int least = 0, greatest = 0;
        NC_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        NC_CUDA_CHECK(cudaStreamCreateWithPriority(&h.s, cudaStreamNonBlocking, greatest));    // its few blocks have to start at once
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&h.start, cudaEventDisableTiming));
        for (int i = 0; i < MAX_SLOTS; ++i) {
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&h.passed[i], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&h.multiplied[i], cudaEventDisableTiming));
        }
    }
    return h;
}

// Slots of the int8 rows: pass(first row, rows, slot, whole GPU, stream) fills one, multiply(first row, rows, slot) reads it on `st`.
template <class Pass, class Multiply>
void pipeline(cudaStream_t st, int rows, int step, int slots, const Pass& pass, const Multiply& multiply) {
    Helper& h = helper_of(st);
    for (int u = 0, r0 = 0; r0 < rows; ++u, r0 += step) {
        const int n = std::min(step, rows - r0), slot = u % slots;
        if (u == 0) {                                         // nothing runs beside the first rows, so they get every SM
            pass(r0, n, slot, true, st);
            NC_CUDA_CHECK(cudaEventRecord(h.start, st));
            NC_CUDA_CHECK(cudaStreamWaitEvent(h.s, h.start, 0));
        } else {
            if (u >= slots) NC_CUDA_CHECK(cudaStreamWaitEvent(h.s, h.multiplied[slot], 0));
            pass(r0, n, slot, false, h.s);
            NC_CUDA_CHECK(cudaEventRecord(h.passed[slot], h.s));
            NC_CUDA_CHECK(cudaStreamWaitEvent(st, h.passed[slot], 0));
        }
        multiply(r0, n, slot);
        NC_CUDA_CHECK(cudaEventRecord(h.multiplied[slot], st));
    }
}
int even_steps(int rows, int unit) {                          // no short rest where it can be avoided
    const int units = (rows + unit - 1) / unit;
    return std::min(unit, (((rows + units - 1) / units) + 255) & ~255);
}

} // namespace

bool af_win3_pipe(const AfWin3& a, int rows, int max_tile, cublasLtHandle_t lt, cudaStream_t st) {
    const int knob = static_cast<int>(af(AF_WIN3_PIPE)), unit = static_cast<int>(af(AF_WIN3_ROWS)) & ~255;
    const LinearWeight& W = *a.main;
    const int D = W.K, code = static_cast<int>(W.fitq_code);
    if (knob == 0 || W.N <= 0 || rows <= unit || W.mode != WeightQuantMode::FITQ2 || D <= 0 || (D & 127) != 0 || D > 6144 || a.streams > 4 || a.rd1 == nullptr || a.n1 == nullptr ||
        a.u2 == nullptr || a.tile == nullptr || a.aux->mode != WeightQuantMode::BF16) return false;     // other modes would need a workspace of the helper stream
    uint32_t* aq = nullptr; float *asc = nullptr, *asum = nullptr;
    int big = 0, cap = 0;
    launch_fitq_get_pf_a8_ptrs(st, D, rows, aq, asc, asum, big);                        // rows of one pass of upstream
    launch_fitq_get_pf_a8_ptrs(st, D, 1 << 20, aq, asc, asum, cap);                     // capacity of the buffer, and the pointers for it
    const int tile = std::min(max_tile, big);
    const int slots = std::min(cap / unit, MAX_SLOTS);
    if (slots < 2) return false;
    // The knob holds for the 15,360 columns of a GDP layer. The pass costs the same in front of any matrix, so a narrower one, which is done
    // sooner, gets more blocks for it. 64 blocks of 512 threads are enough to keep DRAM busy.
    const int blocks = std::max(knob, std::min(64, (knob * 15360 + W.N - 1) / W.N));
    const bool read2 = a.rd2 != nullptr && a.n2 != nullptr && a.o2 != nullptr;

    const auto pass = [&](int r0, int n, int slot, bool whole_gpu, cudaStream_t s) {
        for (int r = r0, end; r < r0 + n; r = end) {
            const int t0 = r - r % big % tile, t1 = std::min({t0 + tile, r - r % big + big, rows});      // upstream's tile around row r
            end = std::min(r0 + n, t1);
            const int kb = end - r, row = slot * unit + r - r0;
            const size_t gd = static_cast<size_t>(r) * D, gt = static_cast<size_t>(t0);
            bf16* wide = a.wide + gd * a.streams;
            bf16* tile_rows = a.keep_rows ? a.tile + gt * D : a.tile;
            bf16* out1 = tile_rows + static_cast<size_t>(r - t0) * D;
            bf16* out2 = a.o2 ? a.o2 + gd : nullptr;
            const bf16 *u1 = a.u1 ? a.u1 + gd : nullptr, *ext = a.ext ? a.ext + gd : nullptr;
            uint32_t* q = aq + static_cast<size_t>(row) * (D >> 2);
            float *sc = asc + static_cast<size_t>(row) * (D >> 7), *sum = code == 2 ? asum + row : nullptr;
            if (whole_gpu) {
                launch_fitq_wide_write_dual_read_rmsnorm_a8(wide, u1, a.w1, a.ret1, a.u2 + gd, ext, a.w2, a.ret2, a.forget, a.rd1, a.n1, W.fitq_sign_in,
                                                            q, sc, sum, out1, a.rd2, a.n2, out2, kb, D, a.streams, a.eps, s);
            } else {
                const auto go = [&](auto kernel) {
                    kernel<<<std::min(blocks, kb), 512, 0, s>>>(wide, u1, a.w1, a.ret1, a.u2 + gd, ext, a.w2, a.ret2, a.forget, a.rd1, a.n1, W.fitq_sign_in,
                                                                q, sc, sum, out1, a.rd2, a.n2, out2, kb, D, a.streams, a.eps);
                };
                if (u1 && ext)  read2 ? go(af_win3_rows_kernel<true, true, true>)   : go(af_win3_rows_kernel<true, true, false>);
                else if (u1)    read2 ? go(af_win3_rows_kernel<true, false, true>)  : go(af_win3_rows_kernel<true, false, false>);
                else if (ext)   read2 ? go(af_win3_rows_kernel<false, true, true>)  : go(af_win3_rows_kernel<false, true, false>);
                else            read2 ? go(af_win3_rows_kernel<false, false, true>) : go(af_win3_rows_kernel<false, false, false>);
            }
            // The rows of a tile that began in the step before are there: a pass runs behind the one before it
            if (end == t1) launch_linear(lt, tile_rows, *a.aux, a.y_aux + gt * a.aux->N, nullptr, 0, t1 - t0, false, s);
        }
    };

    pipeline(st, rows, even_steps(rows, unit), slots, pass, [&](int r0, int n, int slot) {
        const size_t row = static_cast<size_t>(slot) * unit;
        launch_fitq_linear_prequant(aq + row * (D >> 2), asc + row * (D >> 7), code == 2 ? asum + row : nullptr, W, a.optc, a.y_main + static_cast<size_t>(r0) * W.N, n, false, st);
    });
    return true;
}

bool af_ffn_pipe(const AfFfn& a, int rows, cudaStream_t st, void* optc_scratch, size_t optc_scratch_bytes) {
    const int blocks = static_cast<int>(af(AF_FFN_PIPE)), unit = static_cast<int>(af(AF_WIN3_ROWS)) & ~255;
    LinearWeight W1 = *a.w1, W2 = *a.w2;
    const int D = W1.K;
    if (blocks == 0 || rows <= unit || W1.mode != WeightQuantMode::FITQ2 || W2.mode != WeightQuantMode::FITQ2 || (D & 127) != 0 || D > 6144 || a.streams > 4) return false;
    // int8 rows: the buffer of the first matrix, which the pair does not touch when it gets its rows from outside. Their scales go to the end
    // of the buffer whose beginning the pair uses for the scales and sums of one step.
    uint32_t *aq = nullptr, *small = nullptr; float *unused = nullptr, *asc = nullptr, *asum = nullptr;
    int cap = 0;
    launch_fitq_get_pf_a8_ptrs(st, D, 1 << 20, aq, asc, asum, cap);
    const int slots = std::min(cap / unit, MAX_SLOTS);
    if (slots < 2) return false;
    get_fitq_a8_buffers(st, small, unused, unused, unused);
    constexpr size_t SMALL_FLOATS = 4096ULL * 2048 / sizeof(float);                       // FITQ_A8_MAX_ELEMS bytes
    const size_t mine = static_cast<size_t>(slots) * unit * ((D >> 7) + 1), theirs = static_cast<size_t>(unit) * ((D >> 7) + (W1.N >> 7) + 2);
    if (mine + theirs > SMALL_FLOATS) return false;
    asc  = reinterpret_cast<float*>(small) + ((SMALL_FLOATS - mine) & ~size_t(63));
    asum = asc + static_cast<size_t>(slots) * unit * (D >> 7);

    // The pair would expand its matrices for every step, so that happens here, by upstream's rule
    uint8_t* free_at = static_cast<uint8_t*>(optc_scratch);
    size_t   left = free_at != nullptr && rows >= 1536 ? optc_scratch_bytes : 0;
    for (LinearWeight* w : {&W1, &W2}) {
        const int code = static_cast<int>(w->fitq_code);
        const size_t bytes = (static_cast<size_t>(w->N) * w->K + 255) & ~size_t(255);
        if (w->fitq_optc_shadow != nullptr || (code != 2 && code != 3) || (w->N & 127) != 0 || (w->K & 127) != 0 || bytes > left) continue;
        w->fitq_optc_shadow = reinterpret_cast<uint4*>(free_at);
        launch_fitq_expand_optc_s8(*w, w->fitq_optc_shadow, st);
        free_at += bytes; left -= bytes;
    }
    pipeline(st, rows, even_steps(rows, unit), slots, [&](int r0, int n, int slot, bool whole_gpu, cudaStream_t s) {
        const size_t gd = static_cast<size_t>(r0) * D, row = static_cast<size_t>(slot) * unit;
        const auto go = [&](auto kernel) {
            kernel<<<whole_gpu ? n : std::min(blocks, n), 512, 0, s>>>(a.wide + gd * a.streams, nullptr, nullptr, nullptr, a.u + gd, nullptr, a.w, a.ret, a.forget, a.rd, a.norm, W1.fitq_sign_in,
                aq + row * (D >> 2), asc + row * (D >> 7), static_cast<int>(W1.fitq_code) == 2 ? asum + row : nullptr, nullptr, nullptr, nullptr, nullptr, n, D, a.streams, a.eps);
        };
        a.write ? go(af_win3_rows_kernel<false, false, false, true>) : go(af_win3_rows_kernel<false, false, false, false>);
    }, [&](int r0, int n, int slot) {
        const size_t row = static_cast<size_t>(slot) * unit;
        launch_fitq_ffn_pair_a8_prefill(aq + row * (D >> 2), asc + row * (D >> 7), asum + row, W1, W2, a.y + static_cast<size_t>(r0) * W2.N, n, a.clamp, st);
    });
    return true;
}

} // namespace nc
