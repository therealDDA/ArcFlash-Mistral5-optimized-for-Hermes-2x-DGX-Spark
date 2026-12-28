// AF_DSA_AG_PACK: DSA top-k all-gather with 16 + b bits per position instead of 32 (b = 1 below 128K positions, 8 at 4M).
// A row is a plane of topk uint16 followed by a plane of topk * b / 8 bytes. Eight positions make one 16-byte vector in the
// first plane and exactly b bytes in the second one, which is the work item of one thread.

#include "af_rdma_order.h"
#include "af_trunk.h"

namespace nc {
namespace {

// RDMA channel primitives. They follow the protocol of src/kernels/rdma_collectives.cu, where the originals sit in an
// anonymous namespace: slot = seq % 4, one doorbell per message, ch.seq advances only at the end of a collective.
__device__ __forceinline__ uint64_t dsa_ld_acq_sys(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t dsa_next_seq(const RdmaDevChannel& ch) {
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ch.seq) : "memory");
    return v + 1ull;
}
__device__ __forceinline__ int dsa_slot(uint64_t s) { return static_cast<int>(s % RDMA_SLOTS); }

__device__ __forceinline__ uint4 dsa_ld_cv16(const void* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

// B bytes as a little endian number
template <int B>
__device__ __forceinline__ uint64_t dsa_ld_cv_bytes(const uint8_t* p) {
    if constexpr (B == 1) {
        uint32_t v;
        asm volatile("ld.global.cv.u8 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
        return v;
    } else if constexpr (B == 2) {
        uint16_t v;
        asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
        return v;
    } else if constexpr (B == 4) {
        uint32_t v;
        asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
        return v;
    } else {
        uint64_t v;
        asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
        return v;
    }
}
template <int B>
__device__ __forceinline__ void dsa_st_bytes(uint8_t* p, uint64_t v) {
    if constexpr (B == 1)      *p = static_cast<uint8_t>(v);
    else if constexpr (B == 2) *reinterpret_cast<uint16_t*>(p) = static_cast<uint16_t>(v);
    else if constexpr (B == 4) *reinterpret_cast<uint32_t*>(p) = static_cast<uint32_t>(v);
    else                       *reinterpret_cast<uint64_t*>(p) = v;
}

template <int B> // high bits per position
__global__ void __launch_bounds__(256) af_dsa_pack_kernel(
    RdmaDevChannel ch, const int32_t* __restrict__ rows, int n_rows, int topk, uint32_t row_bytes, uint32_t nbytes, uint32_t seq_off)
{
    const uint64_t s       = dsa_next_seq(ch) + seq_off;
    uint8_t* dst           = ch.src[dsa_slot(s)][ch.rank];
    for (int r = blockIdx.x; r < n_rows; r += gridDim.x) {
        const int4* src = reinterpret_cast<const int4*>(rows + static_cast<size_t>(r) * topk);
        uint8_t* lo     = dst + static_cast<size_t>(r) * row_bytes;
        uint8_t* hi     = lo + static_cast<size_t>(topk) * 2;
        for (int v = threadIdx.x; v < (topk >> 3); v += 256) {
            const int4 a = src[2 * v], b = src[2 * v + 1];
            // -1 has all bits set, so it turns into the code with all bits set
            const uint32_t p[8] = { (uint32_t)a.x, (uint32_t)a.y, (uint32_t)a.z, (uint32_t)a.w,
                                    (uint32_t)b.x, (uint32_t)b.y, (uint32_t)b.z, (uint32_t)b.w };
            reinterpret_cast<uint4*>(lo)[v] = make_uint4(
                (p[0] & 0xffffu) | (p[1] << 16), (p[2] & 0xffffu) | (p[3] << 16),
                (p[4] & 0xffffu) | (p[5] << 16), (p[6] & 0xffffu) | (p[7] << 16));
            if constexpr (B > 0) {
                uint64_t h = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) h |= static_cast<uint64_t>((p[i] >> 16) & ((1u << B) - 1u)) << (i * B);
                dsa_st_bytes<B>(hi + static_cast<size_t>(v) * B, h);
            }
        }
    }

    __syncthreads();
    if (threadIdx.x != 0) return;
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    bool last = gridDim.x == 1;
    if (!last && atomicAdd(ch.arrive, 1u) == gridDim.x - 1u) { atomicExch(ch.arrive, 0u); last = true; }
    if (last) {
        RdmaFlag* f = ch.post[dsa_slot(s)];
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(&f->nbytes), "r"(nbytes) : "memory");
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(&f->op), "r"((uint32_t)RDMA_OP_ALLREDUCE) : "memory");
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&f->seq), "l"(s) : "memory");
    }
}

// Own message handed to the NIC and message of the peer complete. One warp, like the wait kernel of the upstream pipelines.
__global__ void __launch_bounds__(32) af_dsa_wait_kernel(RdmaDevChannel ch, uint32_t seq_off, int dual_rail) {
    const uint64_t s = dsa_next_seq(ch) + seq_off;
    const int slot   = dsa_slot(s);
    const int lane   = threadIdx.x;
    if (lane < ch.world) {
        if (lane == ch.rank) {
            while (dsa_ld_acq_sys(&ch.post[slot]->seq) != s) {}
        } else {
            while (dsa_ld_acq_sys(&ch.wait[slot][lane][0]->seq) != s) {}
            if (dual_rail) while (dsa_ld_acq_sys(&ch.wait[slot][lane][1]->seq) != s) {}
        }
    }
    __syncwarp();
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

template <int B>
__global__ void __launch_bounds__(256) af_dsa_unpack_kernel(
    RdmaDevChannel ch, int32_t* __restrict__ rows, int n_rows, int topk, uint32_t row_bytes, int sentinel,
    uint32_t seq_off, int finish)
{
    const uint64_t s       = dsa_next_seq(ch) + seq_off;
    const uint8_t* src     = ch.src[dsa_slot(s)][ch.rank ^ 1];
    const uint32_t ones    = 0xffffffffu >> (16 - B); // code of -1
    for (int r = blockIdx.x; r < n_rows; r += gridDim.x) {
        const uint8_t* lo = src + static_cast<size_t>(r) * row_bytes;
        const uint8_t* hi = lo + static_cast<size_t>(topk) * 2;
        int4* dst         = reinterpret_cast<int4*>(rows + static_cast<size_t>(r) * topk);
        for (int v = threadIdx.x; v < (topk >> 3); v += 256) {
            const uint4 l = dsa_ld_cv16(lo + static_cast<size_t>(v) * 16);
            uint64_t h = 0;
            if constexpr (B > 0) h = dsa_ld_cv_bytes<B>(hi + static_cast<size_t>(v) * B);
            auto pos = [&](uint32_t low, int i) -> int32_t {
                uint32_t p = low;
                if constexpr (B > 0) p |= (static_cast<uint32_t>(h >> (i * B)) & ((1u << B) - 1u)) << 16;
                return (sentinel && p == ones) ? -1 : static_cast<int32_t>(p);
            };
            dst[2 * v]     = make_int4(pos(l.x & 0xffffu, 0), pos(l.x >> 16, 1), pos(l.y & 0xffffu, 2), pos(l.y >> 16, 3));
            dst[2 * v + 1] = make_int4(pos(l.z & 0xffffu, 4), pos(l.z >> 16, 5), pos(l.w & 0xffffu, 6), pos(l.w >> 16, 7));
        }
    }

    if (!finish) return;
    __syncthreads();
    if (threadIdx.x != 0) return;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    bool last = gridDim.x == 1;
    if (!last && atomicAdd(ch.depart, 1u) == gridDim.x - 1u) { atomicExch(ch.depart, 0u); last = true; }
    if (last) asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ch.seq), "l"(s) : "memory");
}

template <int B>
void dsa_ag_round(const RdmaDevChannel& ch, int32_t* idx, int topk, const DsaSpRound& rd, int sentinel, cudaStream_t stream) {
    const uint32_t row_bytes = static_cast<uint32_t>(af_dsa_row_bytes(topk, B));
    const int msg_rows     = af_dsa_msg_rows(rd.xfer_rows, row_bytes, ch.cap);
    const int n            = (rd.xfer_rows + msg_rows - 1) / msg_rows;
    const uint32_t nbytes  = static_cast<uint32_t>(msg_rows) * row_bytes;
    const int dual         = (ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes) ? 1 : 0;
    const int grid         = std::min(msg_rows, 64);
    auto rows_of = [&](int rank, int m) { return std::clamp(rd.row_len[rank] - m * msg_rows, 0, msg_rows); };
    auto ptr_of  = [&](int rank, int m) { return idx + static_cast<size_t>(rd.row_off[rank] + m * msg_rows) * topk; };
    auto pack    = [&](int m) {
        af_dsa_pack_kernel<B><<<grid, 256, 0, stream>>>(ch, ptr_of(ch.rank, m), rows_of(ch.rank, m), topk, row_bytes, nbytes, m);
    };
    pack(0);
    for (int m = 0; m < n; ++m) {
        if (m + 1 < n) pack(m + 1); // two messages in flight are safe with four slots, three are not
        af_dsa_wait_kernel<<<1, 32, 0, stream>>>(ch, m, dual);
        af_dsa_unpack_kernel<B><<<grid, 256, 0, stream>>>(
            ch, ptr_of(ch.rank ^ 1, m), rows_of(ch.rank ^ 1, m), topk, row_bytes, sentinel, m, m + 1 == n);
    }
}

} // namespace

void launch_af_dsa_topk_allgather_packed(
    const RdmaDevChannel& ch, int32_t* idx_topk_long, int topk, const DsaSpRound& round, int64_t end_pos, cudaStream_t stream)
{
    if (round.xfer_rows <= 0 || topk <= 0) return;
    RdmaUse use(ch, "dsa_topk_allgather_packed", stream);
    const int bits     = af_dsa_high_bits(end_pos);
    const int sentinel = af_dsa_has_sentinel(end_pos, bits) ? 1 : 0;
    switch (bits) {
        case 0: dsa_ag_round<0>(ch, idx_topk_long, topk, round, sentinel, stream); break;
        case 1: dsa_ag_round<1>(ch, idx_topk_long, topk, round, sentinel, stream); break;
        case 2: dsa_ag_round<2>(ch, idx_topk_long, topk, round, sentinel, stream); break;
        case 4: dsa_ag_round<4>(ch, idx_topk_long, topk, round, sentinel, stream); break;
        case 8: dsa_ag_round<8>(ch, idx_topk_long, topk, round, sentinel, stream); break;
        default: break; // the caller keeps the upstream format above 24 bits
    }
}

} // namespace nc
