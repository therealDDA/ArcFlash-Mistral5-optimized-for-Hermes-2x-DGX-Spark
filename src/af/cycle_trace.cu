// Timestamps use one device timebase across SMs and streams. No inter-stream waits
// are inserted. The emulator reports host nanoseconds for the same PTX instruction.
#include "af_cycle_trace.cuh"
#include "nc_kernels.cuh"

namespace nc::afcycle {
namespace {

__device__ __forceinline__ uint64_t now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void stamp(uint64_t* dst) {
    *dst = now_ns();
}

__global__ void snapshot(Layer* dst, const int32_t* ids, int rows) {
    if (threadIdx.x == 0) {
        dst->t[ROUTED] = now_ns();
        dst->rows = rows;
    }
    for (int i = threadIdx.x; i < rows * TOP; i += blockDim.x)
        dst->ids[i] = static_cast<uint16_t>(ids[i]);
}

__global__ void start(Frame* frame, int depth, int width) {
    // A shallower step must never inherit a wave from a previous replay.
    if (!depth) {
        for (int i = 1; i < DEPTH; ++i) frame->wave[i].width = 0;
        frame->t[DRAFT_END] = 0;  // unsplit graph
    }
    frame->wave[depth].width = width;
    frame->wave[depth].begin = now_ns();
}

__global__ void done(Wave* wave, int width, const DraftLaneDesc* desc, const DraftRowStats* stats) {
    if (threadIdx.x == 0) wave->end = now_ns();
    const int i = threadIdx.x;
    if (i >= width) return;
    const int slot = desc[i].prop_slot, b = desc[i].logical_lane;
    if (b < 0 || b >= LANES) return;
    // Negative prop_slot for a greedy, copy or empty lane. No stats were written.
    if (slot < 0) wave->lane[b] = {-1.0f, -1.0f, 0.0f, 0.0f};
    else wave->lane[b] = {stats[slot].p_max, stats[slot].top12_gap, stats[slot].log_q_sampled, stats[slot].entropy};
}

} // namespace

void mark(uint64_t* dst, cudaStream_t stream) { stamp<<<1, 1, 0, stream>>>(dst); }
void routes(Layer* dst, const int32_t* ids, int rows, cudaStream_t stream) {
    if (rows > 0 && rows <= ROWS) snapshot<<<1, 128, 0, stream>>>(dst, ids, rows);
}
void wave_start(Frame* frame, int depth, int width, cudaStream_t stream) {
    start<<<1, 1, 0, stream>>>(frame, depth, width);
}
void wave_end(Frame* frame, int depth, int width, const DraftLaneDesc* desc, const DraftRowStats* stats, cudaStream_t stream) {
    done<<<1, 32, 0, stream>>>(frame->wave + depth, width, desc, stats);
}

} // namespace nc::afcycle
