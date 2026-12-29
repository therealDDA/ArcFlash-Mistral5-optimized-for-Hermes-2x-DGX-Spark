#pragma once
// [AF:AF_CATCHUP_GRAPH] Flash TP2 never uses the Nano shared-prefix plans.
// Borrow plans 0..2 for the draft and 3 for commit, on host and device.
// They must be disjoint: the next draft can be staged before commit runs.
#include "nc_kernels.cuh"
#include <cstdlib>
#include <cstring>
#include <new>

namespace nc::afcu {

constexpr int LANES = 8, ROWS = 32, COPIES = 24;
inline int bucket(int n) {
    int cap = 2;
    while (cap < n) cap *= 2;
    return cap;
}

// The descriptor list keeps the original destination layouts, including
// noncontiguous single-lane gather maps and compact copy waves.
struct Draft {
    struct Copy { uint32_t* dst; int offset, words; };
    Copy copy[COPIES];
    const __nv_bfloat16* hidden[LANES];
    int count, used;
    uint32_t data[2944]; // C1 includes six full SmqaLaneBatch records
};
static_assert(sizeof(Draft) <= 3 * sizeof(DsaSharedPlan));

void launch_prep(const Draft* in, __nv_bfloat16* hidden, int dim, int width,
                 SparseDraftArena arena, int props, cudaStream_t stream);

class Stage {
    Draft* host_;
    Draft* dev_;
    cudaStream_t stream_;
public:
    Stage(bool enabled, DsaSharedPlan* host, DsaSharedPlan* dev, cudaStream_t stream)
        : host_(enabled ? new (host) Draft : nullptr), dev_(reinterpret_cast<Draft*>(dev)), stream_(stream) {
        if (host_) host_->count = host_->used = 0;
    }
    void upload(void* dst, const void* src, size_t bytes) {
        if (!host_) {
            NC_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_));
            return;
        }
        if (bytes % 4 || host_->count >= COPIES || host_->used + bytes / 4 > sizeof(host_->data) / 4) std::abort();
        host_->copy[host_->count++] = {static_cast<uint32_t*>(dst), host_->used, int(bytes / 4)};
        std::memcpy(host_->data + host_->used, src, bytes);
        host_->used += int(bytes / 4);
    }
    void gather(int row, __nv_bfloat16* dst, const __nv_bfloat16* src, size_t bytes) {
        if (host_) host_->hidden[row] = src;
        else NC_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream_));
    }
    void flush() {
        if (host_) NC_CUDA_CHECK(cudaMemcpyAsync(dev_, host_, offsetof(Draft, data) + host_->used * 4,
                                                 cudaMemcpyHostToDevice, stream_));
    }
    void capture(__nv_bfloat16* hidden, int dim, int width, SparseDraftArena arena, int props) const {
        if (host_) launch_prep(dev_, hidden, dim, width, arena, props, stream_);
    }
};

// Only integers cross the socket. Source -1-s means slot s before this commit.
struct Command {
    int lanes, rows, repairs;
    struct Commit { int slot, accepted, last; } commit[LANES];
    struct Repair { int slot, row0, count, pos; } repair[LANES];
    int token[ROWS], src[ROWS];
};

struct Post {
    int lanes, rows, repairs, stride;
    struct Commit { __nv_bfloat16 *slot, *session; const __nv_bfloat16* last; } commit[LANES];
    struct Repair {
        uint8_t *kv, *idx;
        const uint32_t* table;
        int row0, count, pos;
    } repair[LANES];
    const __nv_bfloat16* prev[ROWS];
    int token[ROWS];
};
static_assert(sizeof(Post) < 1536 && sizeof(Post) <= sizeof(DsaSharedPlan));
static_assert(sizeof(Draft) + sizeof(Post) < 16384);

void launch_post(const Post* in, int cap, int dim, int* tokens, __nv_bfloat16* prev,
                 SmqaLaneBatch* batch, cudaStream_t stream);
} // namespace nc::afcu
