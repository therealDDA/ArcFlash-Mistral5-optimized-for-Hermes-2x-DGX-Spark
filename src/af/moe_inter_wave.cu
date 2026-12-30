// ArcFlash: chunk-wave W1 -> W2 execution for FITQ2 routed experts (AF_ARENA_QB_SLIM).
//
// In the full-buffer path, W1 writes all T * 10 slots into moe_inter (1,120 MiB at T = 32,768) and d_inter_scale (40 MiB/stream)
// before W2 starts. Here the chunk list is processed in waves of at most max_wave_slots / M chunks (320 M128 chunks or 640 M64
// chunks = 40,960 slots = 140 MiB of moe_inter and 5 MiB of d_inter_scale). Within each wave, W1 writes chunk `blockIdx.y` to
// wave slot `blockIdx.y * M + row` and W2 reads it back before writing og10 to the original grouped slot `cm.start + row`.
//
// Every expert weight tile is still read once by W1 and once by W2, with no spin-wait, no atomics and no fences. All arithmetic
// and reduction order match moe_tiles.cu and fitq_kernels.cu bit for bit (SAME_BITS).

#include "af_moe.cuh"
#include "moe_tiles.cuh"
#include "nc_types.h"

#include <algorithm>
#include <mutex>

namespace nc {
namespace {

using namespace afm;

template <class S>
__global__ void __launch_bounds__(S::NW * 32, S::CTAS) af_moe_w1_wave_kernel(
    const uint32_t* __restrict__ x_q, const float* __restrict__ x_sc, const int32_t* __restrict__ gather_tok,
    const AfMoeChunk* __restrict__ chunks, const int32_t* __restrict__ num_chunks, int ch0,
    const uint32_t* __restrict__ w1_streams, const float* __restrict__ w1_srow,
    const uint32_t* __restrict__ w1_sign_out, const uint32_t* __restrict__ w2_sign_in,
    uint32_t* __restrict__ inter_q, float* __restrict__ inter_sc,
    int H, int L, float clamp_scale, int l2_mode)
{
    const int bi = static_cast<int>(blockIdx.y);
    if (ch0 + bi >= num_chunks[0]) return;
    const AfMoeChunk cm = chunks[bi];
    const bool evict_first = (l2_mode == 0) || ((cm.pad & (l2_mode == 3 ? 2 : 1)) != 0);
    extern __shared__ uint8_t smem_raw[];
    Acc<S> acc;
    run_k_loop<S, Rows::TOKENS, true>(acc, *reinterpret_cast<Pipe<S>*>(smem_raw), x_q, x_sc, gather_tok, w1_streams,
                                      cm.expert_id, cm.start, cm.count, blockIdx.x, evict_first, H, L);

    float sg[5];
    wht_signs(sg, threadIdx.x & 31);
    const int2 es = reload_chunk(&chunks[blockIdx.y]);
    const int64_t wave_base = static_cast<int64_t>(blockIdx.y) * S::M;
    run_epilogue<S>(acc, w1_srow, es.x, cm.count, blockIdx.x, H,
        [&](int nb, int lane) {
            const int word = es.x * (H >> 5) + (nb << 2) + (lane >> 3);
            W1Signs s;
            w1_signs(s, w1_sign_out[word], w2_sign_in[word], (lane & 7) << 2);
            return s;
        },
        [&](const W1Signs& s, float (&v)[4], int row, int nb, int lane) {
            const int64_t slot = wave_base + row;
            float scale;
            const uint32_t packed = w1_epilogue_row(v, sg, s, clamp_scale, scale);
            inter_q[slot * (H >> 2) + (nb << 5) + lane] = packed;
            if (lane == 0) inter_sc[slot * (H >> 7) + nb] = scale;
        });
}

template <class S>
__global__ void __launch_bounds__(S::NW * 32, S::CTAS) af_moe_w2_og10_wave_kernel(
    const uint32_t* __restrict__ inter_q, const float* __restrict__ inter_sc,
    const AfMoeChunk* __restrict__ chunks, const int32_t* __restrict__ num_chunks, int ch0,
    const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams, const float* __restrict__ w2_srow, uint8_t* __restrict__ og10,
    int H, int L, int l2_mode)
{
    const int bi = static_cast<int>(blockIdx.y);
    if (ch0 + bi >= num_chunks[0]) return;
    const AfMoeChunk cm = chunks[bi];
    const bool evict_first = (l2_mode == 0) || ((cm.pad & (l2_mode == 2 ? 1 : 2)) != 0);
    extern __shared__ uint8_t smem_raw[];
    Acc<S> acc;
    run_k_loop<S, Rows::SLOTS, false>(acc, *reinterpret_cast<Pipe<S>*>(smem_raw), inter_q, inter_sc, nullptr, w2_streams,
                                      cm.expert_id, bi * S::M, cm.count, blockIdx.x, evict_first, L, H);

    const int2 es = reload_chunk(&chunks[blockIdx.y]);
    run_epilogue<S>(acc, w2_srow, es.x, cm.count, blockIdx.x, L,
        [&](int, int) { return 0; },
        [&](int, float (&v)[4], int row, int nb, int lane) {
            const int64_t slot = static_cast<int64_t>(es.y) + row;
            og10_store_row(og10 + slot * og10_slot_bytes(L), v, gather_wt[slot], L >> 7, nb, lane);
        });
}

template <class F>
void set_smem_wave(F* kernel, size_t bytes) {
    NC_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
}

template <class S>
void launch_w1_wave(const AfMoeArgs& a, int ch0, cudaStream_t stream) {
    static std::once_flag once;
    std::call_once(once, [] { set_smem_wave(af_moe_w1_wave_kernel<S>, sizeof(Pipe<S>)); });
    const dim3 grid(a.H / (S::NW * S::NT * 16), a.grid_chunks);
    af_moe_w1_wave_kernel<S><<<grid, S::NW * 32, sizeof(Pipe<S>), stream>>>(
        a.x_q, a.x_sc, a.gather_tok, a.chunks, a.num_chunks, ch0, a.w1_streams, a.w1_srow, a.w1_sign_out, a.w2_sign_in,
        a.inter_q, a.inter_sc, a.H, a.L, a.clamp_scale, a.l2_mode);
}

template <class S>
void launch_w2_wave(const AfMoeArgs& a, int ch0, cudaStream_t stream) {
    static std::once_flag once;
    std::call_once(once, [] { set_smem_wave(af_moe_w2_og10_wave_kernel<S>, sizeof(Pipe<S>)); });
    const dim3 grid(a.L / (S::NW * S::NT * 16), a.grid_chunks);
    af_moe_w2_og10_wave_kernel<S><<<grid, S::NW * 32, sizeof(Pipe<S>), stream>>>(
        a.inter_q, a.inter_sc, a.chunks, a.num_chunks, ch0, a.gather_wt, a.w2_streams, a.w2_srow, a.og10, a.H, a.L, a.l2_mode);
}

// AF_MOE_WAVE_ACCUM: W2 wave kernel applying inverse WHT + w2_sign_out + gather_wt * INV_SQRT_128 and accumulating directly in FP32.
template <class S>
__global__ void __launch_bounds__(S::NW * 32, S::CTAS) af_moe_w2_f32accum_wave_kernel(
    const uint32_t* __restrict__ inter_q, const float* __restrict__ inter_sc,
    const AfMoeChunk* __restrict__ chunks, const int32_t* __restrict__ num_chunks, int ch0,
    const int32_t* __restrict__ gather_tok, const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams, const float* __restrict__ w2_srow,
    const uint32_t* __restrict__ w2_sign_out, float* __restrict__ accum_f32,
    int H, int L, int l2_mode)
{
    const int bi = static_cast<int>(blockIdx.y);
    if (ch0 + bi >= num_chunks[0]) return;
    const AfMoeChunk cm = chunks[bi];
    const bool evict_first = (l2_mode == 0) || ((cm.pad & (l2_mode == 2 ? 1 : 2)) != 0);
    extern __shared__ uint8_t smem_raw[];
    Acc<S> acc;
    run_k_loop<S, Rows::SLOTS, false>(acc, *reinterpret_cast<Pipe<S>*>(smem_raw), inter_q, inter_sc, nullptr, w2_streams,
                                      cm.expert_id, bi * S::M, cm.count, blockIdx.x, evict_first, L, H);

    float sg[5];
    wht_signs(sg, threadIdx.x & 31);
    const int2 es = reload_chunk(&chunks[blockIdx.y]);
    run_epilogue<S>(acc, w2_srow, es.x, cm.count, blockIdx.x, L,
        [&](int nb, int lane) {
            return w2_sign_out[es.x * (L >> 5) + (nb << 2) + (lane >> 3)];
        },
        [&](uint32_t sw, float (&v)[4], int row, int nb, int lane) {
            const int64_t slot = static_cast<int64_t>(es.y) + row;
            wht128(v, sg);
            const uint32_t b = sw >> ((lane & 7) << 2);
            const float sc = __fmul_rn(gather_wt[slot], INV_SQRT_128);
            const int64_t tok = static_cast<int64_t>(gather_tok[slot]);
            float* dst = accum_f32 + tok * L + (nb << 7) + (lane << 2);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float vj = __uint_as_float(__float_as_uint(v[j]) ^ (((b >> j) & 1u) << 31));
                atomicAdd(dst + j, __fmul_rn(vj, sc));
            }
        });
}

__global__ void af_moe_f32_to_bf16_vec4_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n_vec4)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    const __nv_bfloat162 r01 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 r23 = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&r01);
    u.y = *reinterpret_cast<const uint32_t*>(&r23);
    reinterpret_cast<uint2*>(dst)[i] = u;
}

template <class S>
void launch_w2_f32accum_wave(const AfMoeArgs& a, int ch0, const uint32_t* w2_sign_out, float* accum_f32, cudaStream_t stream) {
    static std::once_flag once;
    std::call_once(once, [] { set_smem_wave(af_moe_w2_f32accum_wave_kernel<S>, sizeof(Pipe<S>)); });
    const dim3 grid(a.L / (S::NW * S::NT * 16), a.grid_chunks);
    af_moe_w2_f32accum_wave_kernel<S><<<grid, S::NW * 32, sizeof(Pipe<S>), stream>>>(
        a.inter_q, a.inter_sc, a.chunks, a.num_chunks, ch0, a.gather_tok, a.gather_wt,
        a.w2_streams, a.w2_srow, w2_sign_out, accum_f32, a.H, a.L, a.l2_mode);
}

} // namespace

void af_launch_moe_inter_wave(const AfMoeArgs& a, const AfMoeM128Plan& af128, int pf_turbo, int max_wave_slots, cudaStream_t stream) {
    const int M = af128 ? 128 : 64;
    const int wave_chunks = std::max(1, max_wave_slots / M);
    for (int ch0 = 0; ch0 < a.grid_chunks; ch0 += wave_chunks) {
        AfMoeArgs w = a;
        w.chunks = a.chunks + ch0;
        w.grid_chunks = std::min(wave_chunks, a.grid_chunks - ch0);
        if (af128) {
            if (af128.w1 == 1 && (pf_turbo & 3) != 0) af_launch_moe_w1_m128_turbo_wave(w, ch0, pf_turbo, stream);
            else if (af128.w1 == 2)                  launch_w1_wave<M128N256>(w, ch0, stream);
            else                                     launch_w1_wave<M128N128>(w, ch0, stream);
            if (af128.w2 == 1 && (pf_turbo & 3) != 0) af_launch_moe_w2_og10_m128_turbo_wave(w, ch0, pf_turbo, stream);
            else if (af128.w2 == 2)                  launch_w2_wave<M128N256>(w, ch0, stream);
            else                                     launch_w2_wave<M128N128>(w, ch0, stream);
        } else {
            launch_w1_wave<M64N128>(w, ch0, stream);
            launch_w2_wave<M64N128>(w, ch0, stream);
        }
    }
}

void af_launch_moe_inter_wave_accum(const AfMoeArgs& a, const AfMoeM128Plan& af128, int pf_turbo, int max_wave_slots,
                                    const uint32_t* w2_sign_out, float* accum_f32, __nv_bfloat16* out_latent,
                                    int T, cudaStream_t stream) {
    const int M = af128 ? 128 : 64;
    const int wave_chunks = std::max(1, max_wave_slots / M);
    for (int ch0 = 0; ch0 < a.grid_chunks; ch0 += wave_chunks) {
        AfMoeArgs w = a;
        w.chunks = a.chunks + ch0;
        w.grid_chunks = std::min(wave_chunks, a.grid_chunks - ch0);
        if (af128) {
            if (af128.w1 == 1 && (pf_turbo & 3) != 0) af_launch_moe_w1_m128_turbo_wave(w, ch0, pf_turbo, stream);
            else if (af128.w1 == 2)                  launch_w1_wave<M128N256>(w, ch0, stream);
            else                                     launch_w1_wave<M128N128>(w, ch0, stream);
            if (af128.w2 == 1 && (pf_turbo & 3) != 0) af_launch_moe_w2_f32accum_m128_turbo_wave(w, ch0, pf_turbo, w2_sign_out, accum_f32, stream);
            else if (af128.w2 == 2)                  launch_w2_f32accum_wave<M128N256>(w, ch0, w2_sign_out, accum_f32, stream);
            else                                     launch_w2_f32accum_wave<M128N128>(w, ch0, w2_sign_out, accum_f32, stream);
        } else {
            launch_w1_wave<M64N128>(w, ch0, stream);
            launch_w2_f32accum_wave<M64N128>(w, ch0, w2_sign_out, accum_f32, stream);
        }
    }
    const int64_t n_vec4 = (static_cast<int64_t>(T) * a.L) >> 2;
    if (n_vec4 > 0) {
        af_moe_f32_to_bf16_vec4_kernel<<<static_cast<int>((n_vec4 + 255) / 256), 256, 0, stream>>>(
            accum_f32, out_latent, n_vec4);
    }
}

} // namespace nc
