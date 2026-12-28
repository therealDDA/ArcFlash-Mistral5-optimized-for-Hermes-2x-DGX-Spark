// ArcFlash: W1 and W2 of the routed experts in one launch (AF_MOE_CHASE).
//
// The separate launches write the whole W1 output of a chunk of the prompt (0.6 GB per layer at 16K rows) before W2 reads it back, so
// all of it goes to DRAM and returns. Here W2 follows W1 at a distance of `lag` expert chunks and the product lives in a ring of
// `ring` chunk slots (473 KB each), which stays inside the L2 cache. The tiles, the arithmetic and the og10 output are those of
// moe_tiles.cu, so the result is bit identical.
//
// Queue. A block takes tickets from an atomic counter; af_moe_ticket() (include/af_moe_chase.h) maps a ticket to a tile. Every
// dependency of a ticket is a smaller ticket, and a ticket is only ever held by a running block. The smallest unfinished ticket
// therefore never waits, whatever else occupies the GPU and in whatever order blocks start: the launch cannot deadlock and does not
// need its blocks to be resident together. A block ends after `quota` tiles, so other streams get their turn as with a plain launch.
//
// Ordering, in terms of the PTX memory model:
//   release  all threads finish their stores and loads of ring memory, fence; bar.sync; thread 0: fence, atomic add on `done`
//   acquire  thread 0: ld.relaxed.gpu on `done` until complete, fence; bar.sync; all threads: fence, then access ring memory
// (every fence is fence.acq_rel.gpu; the same shape as rdma_post_grid and rdma_wait_grid in rdma_collectives.cu)
// The barrier carries causality order from every thread to thread 0 and back, the fence plus strong write is a release pattern, the
// strong read plus fence an acquire pattern. The fences of the other threads are not needed for that argument, they make each
// thread's own accesses complete at GPU scope without relying on the barrier to forward them. The atomic adds of one counter form a
// chain of read-modify-writes, so whoever reads the full count has synchronised with every block that contributed to it.
//   write to read   W2(c) acquires done1[c] == B1: it sees all of W1(c).
//   read to write   W1(c) acquires done2[c - ring] == B2: every read of the old content happened before, so none can see the new one.
// All ring reads are cp.async.cg (L2 only), and each acquire fence also invalidates L1, so a line of an earlier user of a slot
// cannot be hit. cp.async reads are complete before the release, because the K loop waits for every group.

#include "af_knobs.h"
#include "af_moe_chase.h"
#include "moe_tiles.cuh"
#include "nc_types.h"

#include <algorithm>
#include <mutex>

namespace nc {
namespace {

using namespace afm;

template <class S>
struct ChaseSmem {
    Pipe<S>  pipe;                      // must stay first: the epilogue buffer aliases offset 0
    int32_t  matrix, chunk, blk, pad;   // current tile, outside the aliased part
};
static_assert(sizeof(ChaseSmem<M128N128>) <= smem_limit<M128N128>() && sizeof(ChaseSmem<M128N256>) <= smem_limit<M128N256>());

__device__ __forceinline__ uint32_t load_relaxed(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void fence_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

template <class S>
__global__ void __launch_bounds__(S::NW * 32, S::CTAS) af_moe_chase_kernel(
    const uint32_t* __restrict__ x_q, const float* __restrict__ x_sc, const int32_t* __restrict__ gather_tok, const float* __restrict__ gather_wt,
    const AfMoeChunk* __restrict__ chunks, const int32_t* __restrict__ num_chunks,
    const uint32_t* __restrict__ w1_streams, const float* __restrict__ w1_srow,
    const uint32_t* __restrict__ w1_sign_out, const uint32_t* __restrict__ w2_sign_in,
    const uint32_t* __restrict__ w2_streams, const float* __restrict__ w2_srow,
    uint32_t* ring_q,                    // [ring, M, H/4]
    float* ring_sc,                      // [ring, H/128, M]
    uint8_t* __restrict__ og10,
    uint32_t* state,                     // af_moe_chase_state_words(max_chunks), zero at launch
    int H, int L, float clamp_scale, int l2_mode, int max_chunks, int lag, int ring, int quota)
{
    constexpr int M = S::M;
    extern __shared__ uint8_t smem_raw[];
    ChaseSmem<S>& sm = *reinterpret_cast<ChaseSmem<S>*>(smem_raw);
    volatile int32_t* tile = &sm.matrix; // read again where needed instead of keeping it live over the K loop
    const int b1 = H / (S::NW * S::NT * 16), b2 = L / (S::NW * S::NT * 16);
    const int tid = threadIdx.x, lane = tid & 31;
    uint32_t* done1 = state + AF_MOE_CHASE_HEAD_WORDS;
    uint32_t* done2 = done1 + max_chunks;

    for (int n = 0; n < quota; ++n) {
        if (tid == 0) {
            const AfMoeTicket t = af_moe_ticket(atomicAdd(state, 1u), num_chunks[0], lag, b1, b2);
            if (t.matrix == 1 && t.chunk >= ring) {
                while (load_relaxed(done2 + t.chunk - ring) != static_cast<uint32_t>(b2)) {}
            } else if (t.matrix == 2) {
                while (load_relaxed(done1 + t.chunk) != static_cast<uint32_t>(b1)) {}
            }
            fence_gpu();
            tile[0] = t.matrix;
            tile[1] = t.chunk;
            tile[2] = t.blk;
        }
        __syncthreads();
        if (tile[0] == 0) return;
        fence_gpu();
        Acc<S> acc;
        if (tile[0] == 1) {
            {
                const AfMoeChunk cm = chunks[tile[1]];
                const bool evict_first = (l2_mode == 0) || ((cm.pad & (l2_mode == 3 ? 2 : 1)) != 0);
                run_k_loop<S, Rows::TOKENS, true>(acc, sm.pipe, x_q, x_sc, gather_tok, w1_streams, cm.expert_id, cm.start, cm.count, tile[2],
                                                  evict_first, H, L);
            }
            const int ch = tile[1], blk = tile[2], eid = chunks[ch].expert_id, cnt = chunks[ch].count, slot = ch % ring;
            float sg[5];
            wht_signs(sg, lane);
            uint32_t* out_q  = ring_q + static_cast<int64_t>(slot * M) * (H >> 2);
            float*    out_sc = ring_sc + static_cast<int64_t>(slot * M) * (H >> 7);
            run_epilogue<S>(acc, w1_srow, eid, cnt, blk, H,
                [&](int nb, int) {
                    // W2 loads scales in groups of four rows; clear the ones without a row
                    const int row = (cnt & ~3) + tid;
                    if (tid < 4 && row >= cnt && (cnt & 3) != 0) out_sc[nb * M + row] = 0.0f;
                    const int word = eid * (H >> 5) + (nb << 2) + (lane >> 3);
                    W1Signs s;
                    w1_signs(s, w1_sign_out[word], w2_sign_in[word], (lane & 7) << 2);
                    return s;
                },
                [&](const W1Signs& s, float (&v)[4], int row, int nb, int) {
                    float scale;
                    const uint32_t packed = w1_epilogue_row(v, sg, s, clamp_scale, scale);
                    out_q[static_cast<int64_t>(row) * (H >> 2) + (nb << 5) + lane] = packed;
                    if (lane == 0) out_sc[nb * M + row] = scale;
                });
        } else {
            {
                const AfMoeChunk cm = chunks[tile[1]];
                const bool evict_first = (l2_mode == 0) || ((cm.pad & (l2_mode == 2 ? 1 : 2)) != 0);
                const int  first_row = (tile[1] % ring) * M;
                run_k_loop<S, Rows::RING, false>(acc, sm.pipe, ring_q, ring_sc + static_cast<int64_t>(first_row) * (H >> 7), nullptr, w2_streams,
                                                 cm.expert_id, first_row, cm.count, tile[2], evict_first, L, H);
            }
            const int ch = tile[1], blk = tile[2], start = chunks[ch].start, cnt = chunks[ch].count;
            run_epilogue<S>(acc, w2_srow, chunks[ch].expert_id, cnt, blk, L,
                [&](int, int) { return 0; },
                [&](int, float (&v)[4], int row, int nb, int) {
                    const int64_t slot = static_cast<int64_t>(start) + row;
                    og10_store_row(og10 + slot * og10_slot_bytes(L), v, gather_wt[slot], L >> 7, nb, lane);
                });
        }
        fence_gpu();
        __syncthreads();
        if (tid == 0) {
            fence_gpu();
            atomicAdd((tile[0] == 1 ? done1 : done2) + tile[1], 1u);
        }
    }
}

template <class S>
void launch_chase(const AfMoeArgs& a, const AfMoeChase& c, cudaStream_t stream) {
    static std::once_flag once;
    constexpr size_t smem = sizeof(ChaseSmem<S>);
    std::call_once(once, [] {
        NC_CUDA_CHECK(cudaFuncSetAttribute(af_moe_chase_kernel<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(ChaseSmem<S>))));
    });
    constexpr int N = S::NW * S::NT * 16;
    const int max_tickets = a.grid_chunks * (a.H / N + a.L / N);
    // Every block takes `quota` tiles unless the queue is empty, so this many blocks always drain it.
    const int blocks = (max_tickets + c.quota - 1) / c.quota;
    NC_CUDA_CHECK(cudaMemsetAsync(c.state, 0, af_moe_chase_state_words(a.grid_chunks) * sizeof(uint32_t), stream));
    af_moe_chase_kernel<S><<<blocks, S::NW * 32, smem, stream>>>(
        a.x_q, a.x_sc, a.gather_tok, a.gather_wt, a.chunks, a.num_chunks, a.w1_streams, a.w1_srow, a.w1_sign_out, a.w2_sign_in,
        a.w2_streams, a.w2_srow, a.inter_q, a.inter_sc, a.og10, c.state, a.H, a.L, a.clamp_scale, a.l2_mode,
        a.grid_chunks, c.lag, c.ring, c.quota);
}

} // namespace

AfMoeChase af_moe_chase_plan(const AfMoeM128Plan& tiles, int total_slots, int max_chunks, void* state, size_t state_bytes) {
    AfMoeChase c;
    const int quota = static_cast<int>(af(AF_MOE_CHASE));
    if (quota == 0 || !tiles || state == nullptr || state_bytes < af_moe_chase_state_words(max_chunks) * sizeof(uint32_t)) return c;
    c.ring = static_cast<int>(af(AF_MOE_CHASE_RING));
    c.lag  = std::min(static_cast<int>(af(AF_MOE_CHASE_LAG)), c.ring - 1);
    if (total_slots < c.ring * 128) return c;   // the ring lives in the per slot buffers, which are smaller than that
    c.quota = quota;
    c.mode  = std::min(tiles.w1, tiles.w2);     // one block size for both matrices
    c.state = static_cast<uint32_t*>(state);
    return c;
}

void af_launch_moe_chase(const AfMoeArgs& a, const AfMoeChase& c, cudaStream_t stream) {
    if (c.mode == 2) launch_chase<M128N256>(a, c, stream);
    else             launch_chase<M128N128>(a, c, stream);
}

} // namespace nc
