// Kernels of the session tier. They sit in a file of their own, because the scheduler tests replace them by host functions.
#include "af_session_pages.h"

#include "nc_types.h"

#include <algorithm>

namespace nc {
namespace {

struct PageList { uint32_t id[SESS_PAGES_MAX]; };

template <bool GATHER>
__global__ void session_pages_kernel(uint8_t* __restrict__ kv_base, uint8_t* __restrict__ idx_base, uint8_t* __restrict__ buf,
                                     size_t stride, PageList pages, int n, int layer_pages, int num_layers)
{
    constexpr uint32_t KV_U4 = KV_PAGE_BYTES / 16, IDX_U4 = INDEXER_PAGE_BYTES / 16, LAYER_U4 = KV_U4 + IDX_U4;
    const uint32_t page_u4 = static_cast<uint32_t>(num_layers) * LAYER_U4;
    const uint32_t total   = static_cast<uint32_t>(n) * page_u4;  // 64 pages of 13 layers are 8.8M
    const uint32_t step    = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += step) {
        const uint32_t p = i / page_u4, in_page = i - p * page_u4;
        const uint32_t layer = in_page / LAYER_U4, at = in_page - layer * LAYER_U4;
        const size_t phys = static_cast<size_t>(layer) * static_cast<size_t>(layer_pages) + pages.id[p];
        uint4* pool = at < KV_U4 ? reinterpret_cast<uint4*>(kv_base + phys * KV_PAGE_BYTES) + at
                                 : reinterpret_cast<uint4*>(idx_base + phys * INDEXER_PAGE_BYTES) + (at - KV_U4);
        uint4* rec = reinterpret_cast<uint4*>(buf + static_cast<size_t>(p) * stride) + in_page;
        if constexpr (GATHER) *rec = *pool;
        else *pool = *rec;
    }
}

template <bool GATHER>
void launch(uint8_t* kv, uint8_t* idx, int layer_pages, int num_layers, const uint32_t* phys, int n, uint8_t* buf, size_t stride, cudaStream_t s) {
    for (int at = 0; at < n; at += SESS_PAGES_MAX) {
        PageList list{};
        const int k = std::min(SESS_PAGES_MAX, n - at);
        std::copy(phys + at, phys + at + k, list.id);
        // A third of the grid of the page copy: this runs beside the model and should not take all of the memory bandwidth
        session_pages_kernel<GATHER><<<64, 256, 0, s>>>(kv, idx, buf + static_cast<size_t>(at) * stride, stride, list, k, layer_pages, num_layers);
    }
}

} // namespace

void launch_kv_pages_gather(const uint8_t* kv, const uint8_t* idx, int layer_pages, int num_layers, const uint32_t* phys, int n, uint8_t* buf,
                            size_t stride, cudaStream_t s) {
    launch<true>(const_cast<uint8_t*>(kv), const_cast<uint8_t*>(idx), layer_pages, num_layers, phys, n, buf, stride, s);
}

void launch_kv_pages_scatter(uint8_t* kv, uint8_t* idx, int layer_pages, int num_layers, const uint32_t* phys, int n, const uint8_t* buf,
                             size_t stride, cudaStream_t s) {
    launch<false>(kv, idx, layer_pages, num_layers, phys, n, const_cast<uint8_t*>(buf), stride, s);
}

} // namespace nc
