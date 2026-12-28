// ArcFlash: expert kernels W1 and W2 (og10 output) for the FITQ2 fq3p5 MoE prefill path, one template for every tile shape.
//
// The upstream M64 kernels decode every weight once per 64 rows, so decoding, shared memory loads and the weight traffic
// from L2 cost more than the tensor core work itself. The M128 shapes spend registers instead: each warp owns two N16
// stripes, decodes both once per K128 block straight into registers and applies them to up to 128 rows. Every activation
// fragment is loaded by one ldmatrix and used by two IMMAs.
//
//   AF_MOE_M128=1, 4w2t: 128 rows x N128 per CTA, 4 warps, 2 pipeline stages, 48,640 B of shared memory, 2 CTAs per SM
//   AF_MOE_M128=2, 8w2t: 128 rows x N256 per CTA, 8 warps, 3 pipeline stages, 94,208 B of shared memory, 1 CTA per SM
//   AF_MOE_EPI_FAST=1:    64 rows x N128 per CTA, 8 warps, 3 pipeline stages, 47,104 B: upstream's W1 tile with this file's
//                        decoder and epilogue, for batches below AF_MOE_M128_MIN_T
//
// Output is bit identical to fitq_moe_w1_a8_imma_prefill_m64_1x8_ldsm_kernel and fitq_moe_w2_a8_imma_prefill_m64_og10_1x8_ldsm_kernel:
// the int32 dot products are exact, and every value still accumulates its K128 blocks in ascending order with one fma each,
// whatever the tile shape is.

#include "af_knobs.h"
#include "moe_tiles.cuh"
#include "nc_types.h"

#include <atomic>
#include <cstdio>
#include <mutex>

namespace nc {
namespace {

using namespace afm;

template <class S>
__global__ void __launch_bounds__(S::NW * 32, S::CTAS) af_moe_w1_kernel(
    const uint32_t* __restrict__ x_q, const float* __restrict__ x_sc, const int32_t* __restrict__ gather_tok,
    const AfMoeChunk* __restrict__ chunks, const int32_t* __restrict__ num_chunks,
    const uint32_t* __restrict__ w1_streams, const float* __restrict__ w1_srow,
    const uint32_t* __restrict__ w1_sign_out, const uint32_t* __restrict__ w2_sign_in,
    uint32_t* __restrict__ inter_q, float* __restrict__ inter_sc,
    int H, int L, float clamp_scale, int l2_mode)
{
    const int ch = blockIdx.y;
    if (ch >= num_chunks[0]) return;
    const AfMoeChunk cm = chunks[ch];
    const bool evict_first = (l2_mode == 0) || ((cm.pad & (l2_mode == 3 ? 2 : 1)) != 0);
    extern __shared__ uint8_t smem_raw[];
    Acc<S> acc;
    run_k_loop<S, Rows::TOKENS, true>(acc, *reinterpret_cast<Pipe<S>*>(smem_raw), x_q, x_sc, gather_tok, w1_streams,
                                    cm.expert_id, cm.start, cm.count, blockIdx.x, evict_first, H, L);

    float sg[5];
    wht_signs(sg, threadIdx.x & 31);
    const int2 es = reload_chunk(&chunks[ch]);
    run_epilogue<S>(acc, w1_srow, es.x, cm.count, blockIdx.x, H,
        [&](int nb, int lane) {
            const int word = es.x * (H >> 5) + (nb << 2) + (lane >> 3);
            W1Signs s;
            w1_signs(s, w1_sign_out[word], w2_sign_in[word], (lane & 7) << 2);
            return s;
        },
        [&](const W1Signs& s, float (&v)[4], int row, int nb, int lane) {
            const int64_t slot = static_cast<int64_t>(es.y) + row;
            float scale;
            const uint32_t packed = w1_epilogue_row(v, sg, s, clamp_scale, scale);
            inter_q[slot * (H >> 2) + (nb << 5) + lane] = packed;
            if (lane == 0) inter_sc[slot * (H >> 7) + nb] = scale;
        });
}

template <class S>
__global__ void __launch_bounds__(S::NW * 32, S::CTAS) af_moe_w2_og10_kernel(
    const uint32_t* __restrict__ inter_q, const float* __restrict__ inter_sc,
    const AfMoeChunk* __restrict__ chunks, const int32_t* __restrict__ num_chunks, const float* __restrict__ gather_wt,
    const uint32_t* __restrict__ w2_streams, const float* __restrict__ w2_srow, uint8_t* __restrict__ og10,
    int H, int L, int l2_mode)
{
    const int ch = blockIdx.y;
    if (ch >= num_chunks[0]) return;
    const AfMoeChunk cm = chunks[ch];
    const bool evict_first = (l2_mode == 0) || ((cm.pad & (l2_mode == 2 ? 1 : 2)) != 0);
    extern __shared__ uint8_t smem_raw[];
    Acc<S> acc;
    run_k_loop<S, Rows::SLOTS, false>(acc, *reinterpret_cast<Pipe<S>*>(smem_raw), inter_q, inter_sc, nullptr, w2_streams,
                                    cm.expert_id, cm.start, cm.count, blockIdx.x, evict_first, L, H);

    const int2 es = reload_chunk(&chunks[ch]);
    run_epilogue<S>(acc, w2_srow, es.x, cm.count, blockIdx.x, L,
        [&](int, int) { return 0; },
        [&](int, float (&v)[4], int row, int nb, int lane) {
            const int64_t slot = static_cast<int64_t>(es.y) + row;
            og10_store_row(og10 + slot * og10_slot_bytes(L), v, gather_wt[slot], L >> 7, nb, lane);
        });
}

template <class F>
void set_smem(F* kernel, size_t bytes) {
    NC_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
}

template <class S>
void launch_w1(const AfMoeArgs& a, cudaStream_t stream) {
    static std::once_flag once;
    std::call_once(once, [] { set_smem(af_moe_w1_kernel<S>, sizeof(Pipe<S>)); });
    const dim3 grid(a.H / (S::NW * S::NT * 16), a.grid_chunks);
    af_moe_w1_kernel<S><<<grid, S::NW * 32, sizeof(Pipe<S>), stream>>>(
        a.x_q, a.x_sc, a.gather_tok, a.chunks, a.num_chunks, a.w1_streams, a.w1_srow, a.w1_sign_out, a.w2_sign_in,
        a.inter_q, a.inter_sc, a.H, a.L, a.clamp_scale, a.l2_mode);
}

template <class S>
void launch_w2(const AfMoeArgs& a, cudaStream_t stream) {
    static std::once_flag once;
    std::call_once(once, [] { set_smem(af_moe_w2_og10_kernel<S>, sizeof(Pipe<S>)); });
    const dim3 grid(a.L / (S::NW * S::NT * 16), a.grid_chunks);
    af_moe_w2_og10_kernel<S><<<grid, S::NW * 32, sizeof(Pipe<S>), stream>>>(
        a.inter_q, a.inter_sc, a.chunks, a.num_chunks, a.gather_wt, a.w2_streams, a.w2_srow, a.og10, a.H, a.L, a.l2_mode);
}

} // namespace

AfMoeM128Plan af_moe_m128_plan(int T, int H, int L) {
    AfMoeM128Plan p;
    const int mode = static_cast<int>(af(AF_MOE_M128));
    if (mode == 0 || T < af(AF_MOE_M128_MIN_T) || (H & 127) != 0 || (L & 127) != 0) return p;
    const int o1 = static_cast<int>(af(AF_MOE_M128_W1)), o2 = static_cast<int>(af(AF_MOE_M128_W2));
    p.w1 = o1 > 0 ? o1 : mode;
    p.w2 = o2 > 0 ? o2 : mode;
    if ((H & 255) != 0) p.w1 = 1;    // mode 2 covers 256 output columns per CTA
    if ((L & 255) != 0) p.w2 = 1;
    return p;
}

void af_moe_note_path(int T, const AfMoeM128Plan& tiles, const AfMoeChase& chase, bool epi_fast, bool og10_m64) {
    const int want_m128 = static_cast<int>(af(AF_MOE_M128)), want_chase = static_cast<int>(af(AF_MOE_CHASE));
    if ((want_m128 | want_chase | static_cast<int>(af(AF_MOE_EPI_FAST))) == 0 || af(AF_LOG_KNOBS) == 0) return;
    static std::atomic<uint32_t> seen{0};
    const auto first = [](int bit) { const uint32_t b = 1u << bit; return (seen.load(std::memory_order_relaxed) & b) == 0 && (seen.fetch_or(b) & b) == 0; };
    static const char* const kTile[3] = {"upstream", "4w2t", "8w2t"};
    if (chase) {
        if (first(chase.mode)) std::fprintf(stderr, "[af] experts at T=%d: W1 and W2 chained, %s, %d tiles per block, lag %d, ring %d\n",
                                            T, kTile[chase.mode], chase.quota, chase.lag, chase.ring);
        return;
    }
    if (tiles) {
        if (first(3 + (tiles.w1 - 1) * 2 + tiles.w2 - 1)) std::fprintf(stderr, "[af] experts at T=%d: W1 %s, W2 %s\n", T, kTile[tiles.w1], kTile[tiles.w2]);
        if (want_chase != 0 && first(8)) std::fprintf(stderr, "[af] AF_MOE_CHASE not used at T=%d: the ring needs %d slots\n", T, static_cast<int>(af(AF_MOE_CHASE_RING)) * 128);
        return;
    }
    if (epi_fast && first(9)) std::fprintf(stderr, "[af] experts at T=%d: W1 64 rows with the fast epilogue, W2 upstream\n", T);
    if (want_m128 != 0 && T >= af(AF_MOE_M128_MIN_T) && first(10))
        std::fprintf(stderr, "[af] AF_MOE_M128 has no effect at T=%d: %s\n", T,
                     og10_m64 ? "expert widths are not multiples of 128" : "it needs upstream's M64 tiles with og10 output (NC_FITQ2_MOE_M64, _OG10, _OGROUPED, _K128)");
    if (want_m128 == 0 && want_chase != 0 && first(11)) std::fprintf(stderr, "[af] AF_MOE_CHASE has no effect without AF_MOE_M128\n");
}

void af_launch_moe_w1_m128(const AfMoeArgs& a, int mode, cudaStream_t stream) {
    if (mode == 2) launch_w1<M128N256>(a, stream);
    else           launch_w1<M128N128>(a, stream);
}

void af_launch_moe_w2_og10_m128(const AfMoeArgs& a, int mode, cudaStream_t stream) {
    if (mode == 2) launch_w2<M128N256>(a, stream);
    else           launch_w2<M128N128>(a, stream);
}

void af_launch_moe_w1_m64(const AfMoeArgs& a, cudaStream_t stream) { launch_w1<M64N128>(a, stream); }

} // namespace nc
