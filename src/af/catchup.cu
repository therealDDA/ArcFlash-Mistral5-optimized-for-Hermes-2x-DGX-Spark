// [AF:AF_CATCHUP_GRAPH] Rank-local, stream-ordered decode staging.
#include "af_catchup.cuh"

namespace nc::afcu {

__device__ inline void copy_hidden(__nv_bfloat16* dst, const __nv_bfloat16* src, int dim) {
    for (int i = threadIdx.x; i < dim / 8; i += blockDim.x)
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
}

__global__ void prep_kernel(const Draft* in, __nv_bfloat16* hidden, int dim, int width,
                            uint32_t* bitsets, int* counts, int props) {
    const int b = blockIdx.x;
    if (b < in->count) {
        const auto c = in->copy[b];
        for (int i = threadIdx.x; i < c.words; i += blockDim.x)
            c.dst[i] = in->data[c.offset + i];
    }
    if (b < width) copy_hidden(hidden + b * dim, in->hidden[b], dim);
    if (b < props && !threadIdx.x) counts[b] = 0;
    for (int i = b * blockDim.x + threadIdx.x; i < props * SPARSE_BITSET_U32; i += gridDim.x * blockDim.x)
        bitsets[i] = 0;
}

void launch_prep(const Draft* in, __nv_bfloat16* hidden, int dim, int width,
                 SparseDraftArena arena, int props, cudaStream_t stream) {
    const int blocks = props * 4 < COPIES ? COPIES : props * 4;
    prep_kernel<<<blocks, 256, 0, stream>>>(in, hidden, dim, width, arena.bitsets, arena.counts, props);
}

// Padded activations are initialized but never stored. The two _lanes_dev
// writers test num_lanes and rows before consulting the bank-W page table.
__global__ void gather_kernel(const Post* in, int dim, int* tokens, __nv_bfloat16* prev, SmqaLaneBatch* batch) {
    const int r = blockIdx.x;
    if (r == 0 && threadIdx.x == 0) {
        batch->num_lanes = in->repairs;
        batch->total_rows = in->rows;
        batch->max_rows = gridDim.x;
        batch->score_stride = 0;
        batch->kv_layer_stride_rows = in->stride;
    }
    if (r < in->repairs && threadIdx.x == 0) {
        const auto& ln = in->repair[r];
        batch->row0[r] = ln.row0;
        batch->rows[r] = ln.count;
        batch->start_pos[r] = ln.pos;
        batch->kv_cache[r] = ln.kv;
        batch->idx_cache[r] = ln.idx;
        batch->page_table[r] = ln.table;
    }
    const int src = r < in->rows ? r : 0;
    if (!threadIdx.x) tokens[r] = in->token[src];
    copy_hidden(prev + r * dim, in->prev[src], dim);
}

__global__ void commit_kernel(const Post* in, int dim) {
    const int b = blockIdx.x;
    if (b >= in->lanes) return;
    const auto& c = in->commit[b];
    copy_hidden(c.slot, c.last, dim);
    if (c.session) copy_hidden(c.session, c.last, dim);
}

void launch_post(const Post* in, int cap, int dim, int* tokens, __nv_bfloat16* prev,
                 SmqaLaneBatch* batch, cudaStream_t stream) {
    // Different CTAs can touch the same slot. A block barrier cannot replace
    // the dependency between these two nodes for a copy or K0 lane.
    if (cap) gather_kernel<<<cap, 256, 0, stream>>>(in, dim, tokens, prev, batch);
    commit_kernel<<<LANES, 256, 0, stream>>>(in, dim);
}
} // namespace nc::afcu
