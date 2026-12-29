#pragma once
// RDMA channel primitives for kernels in src/af. They follow the protocol of src/kernels/rdma_collectives.cu, where the originals
// sit in an anonymous namespace. Keep both in step: slot = seq % 4, one doorbell per message, ch.seq advances only at the end of a
// collective, so message k of a collective uses rdma_next_seq + k.

#include "nc_rdma.h"

namespace nc {
namespace {

__device__ __forceinline__ uint64_t kvs_ld_acq_sys(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t kvs_ld_acq_gpu(const unsigned long long* p) {
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t kvs_next_seq(const RdmaDevChannel& ch) {
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ch.seq) : "memory");
    return v + 1ull;
}
__device__ __forceinline__ int kvs_slot(uint64_t s) { return static_cast<int>(s % RDMA_SLOTS); }

// Extra CTAs (blockIdx.x >= R) warm L2 with band-interleaved weight lines while row CTAs wait on the NIC, exiting once ch.ready == s.
__device__ __forceinline__ void kvs_prefetch_plan_cta(
    const RdmaPfPlan& pl, unsigned cta, const unsigned long long* ready_ptr, uint64_t s)
{
    if (kvs_ld_acq_gpu(ready_ptr) == s) return;
    uint32_t left = pl.max_lines;
    const uint32_t w      = cta * blockDim.x + threadIdx.x;
    const uint32_t stride = static_cast<uint32_t>(pl.ctas) * blockDim.x;
    uint32_t iter = 0u;
    #pragma unroll
    for (int k = 0; k < RdmaPfPlan::MAX_SEG; ++k) {
        if (k >= pl.n_seg || left == 0u) return;
        const uint8_t* p = pl.seg[k].ptr;
        const uint32_t bands = pl.seg[k].bands, bl = pl.seg[k].band_lines;
        const uint32_t n = min(bands * bl, left);
        for (uint32_t i = w; i < n; i += stride, ++iter) {
            if ((iter & 3u) == 3u && kvs_ld_acq_gpu(ready_ptr) == s) return;
            const uint32_t band = i % bands, ln = i / bands;
            const uint8_t* addr = p + ((static_cast<size_t>(band) * bl + ln) << 7);
            asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
        }
        left -= n;
    }
}

// Uncached load, never hoisted above the arrival fence
__device__ __forceinline__ uint4 kvs_ld_cv16(const void* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

// Start of a kernel that reads the peer's message s: returns in every block once the message has arrived on all rails that carry it.
// Block 0 watches the flags and tells the others through ch.ready. All blocks must fit on the GPU at the same time.
__device__ __forceinline__ void kvs_wait_grid(const RdmaDevChannel& ch, uint64_t s, size_t nbytes) {
    if (threadIdx.x == 0) {
        if (blockIdx.x == 0) {
            const int slot = kvs_slot(s), peer = ch.rank ^ 1;
            while (kvs_ld_acq_sys(&ch.post[slot]->seq) != s) {}
            while (kvs_ld_acq_sys(&ch.wait[slot][peer][0]->seq) != s) {}
            if (ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes) while (kvs_ld_acq_sys(&ch.wait[slot][peer][1]->seq) != s) {}
            if (gridDim.x > 1) asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ch.ready), "l"(s) : "memory");
        } else {
            uint64_t v;
            do { asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ch.ready) : "memory"); } while (v != s);
        }
    }
    __syncthreads();
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

// End of a pack kernel: every block fences its writes to the staging slab, the last block rings the doorbell of message s.
__device__ __forceinline__ void kvs_post_grid(const RdmaDevChannel& ch, uint64_t s, uint32_t nbytes, uint32_t op) {
    __syncthreads();
    if (threadIdx.x != 0) return;
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    bool last = gridDim.x == 1;
    if (!last && atomicAdd(ch.arrive, 1u) == gridDim.x - 1u) { atomicExch(ch.arrive, 0u); last = true; }
    if (last) {
        RdmaFlag* f = ch.post[kvs_slot(s)];
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(&f->nbytes), "r"(nbytes) : "memory");
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(&f->op), "r"(op) : "memory");
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&f->seq), "l"(s) : "memory");
    }
}

// End of the last unpack kernel of a collective: closes it by advancing ch.seq to s.
__device__ __forceinline__ void kvs_finish_grid(const RdmaDevChannel& ch, uint64_t s) {
    __syncthreads();
    if (threadIdx.x != 0) return;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    bool last = gridDim.x == 1;
    if (!last && atomicAdd(ch.depart, 1u) == gridDim.x - 1u) { atomicExch(ch.depart, 0u); last = true; }
    if (last) asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ch.seq), "l"(s) : "memory");
}

} // namespace
} // namespace nc
