// Diagnostic readback only. Keep this off during timings. A stream sync here changes overlap.
#include "af_moe.cuh"
#include "af_moe_census.h"
#include "nc_types.h"

#include <atomic>
#include <cstdio>

namespace nc {

void af_moe_census(const int32_t* counts, const int32_t* chunks, int rows, int experts,
                   int hidden, int latent, int tile, cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    NC_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusNone) return;

    int32_t histogram[512], n;
    NC_CUDA_CHECK(cudaMemcpyAsync(histogram, counts, sizeof(histogram), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(&n, chunks, sizeof(n), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    const AfMoeCounts c = af_moe_counts(histogram, rows, experts, tile, n);
    static std::atomic<unsigned long long> ordinal{0};
    std::fprintf(stderr, "[af-moe-census] v=1 i=%llu t=%d e=%d h=%d l=%d tile=%d active=%d peak=%d slots=%lld "
                         "c64=%lld c128=%lld observed=%d ok=%d\n",
                 ordinal.fetch_add(1, std::memory_order_relaxed), rows, experts, hidden, latent, tile, c.active, c.peak,
                 static_cast<long long>(c.slots), static_cast<long long>(c.c64), static_cast<long long>(c.c128),
                 n, int(c.valid));
}

} // namespace nc
