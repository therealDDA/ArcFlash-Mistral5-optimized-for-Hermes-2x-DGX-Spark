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
__device__ __forceinline__ uint64_t kvs_next_seq(const RdmaDevChannel& ch) {
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ch.seq) : "memory");
    return v + 1ull;
}
__device__ __forceinline__ int kvs_slot(uint64_t s) { return static_cast<int>(s % RDMA_SLOTS); }

// Uncached load, never hoisted above the arrival fence
__device__ __forceinline__ uint4 kvs_ld_cv16(const void* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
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
