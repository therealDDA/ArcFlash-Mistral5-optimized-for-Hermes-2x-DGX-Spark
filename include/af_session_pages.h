#pragma once
// Whole KV pages to and from a contiguous buffer. A record holds, for each layer in turn, the KV page and then the index page of
// one physical page, the bytes that launch_kv_idx_copy_page() copies.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace nc {

constexpr int SESS_PAGES_MAX = 64;  // per launch

// `buf` is device accessible and 16 byte aligned, record i starts at buf + i * stride. `layer_pages` is the number of physical
// pages from one layer to the next, which is one more than the capacity with split KV.
void launch_kv_pages_gather(const uint8_t* kv_base, const uint8_t* idx_base, int layer_pages, int num_layers, const uint32_t* phys, int n,
                            uint8_t* buf, size_t stride, cudaStream_t stream);
void launch_kv_pages_scatter(uint8_t* kv_base, uint8_t* idx_base, int layer_pages, int num_layers, const uint32_t* phys, int n,
                             const uint8_t* buf, size_t stride, cudaStream_t stream);

} // namespace nc
