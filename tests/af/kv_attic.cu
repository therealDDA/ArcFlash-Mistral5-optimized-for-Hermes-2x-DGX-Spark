// Optional single-rank hardware check. Requires a free spark-attic loan,
// AF_KV_ATTIC=1 and an explicit --verify. Never starts a service.
#include "af_kv_attic.h"
#include "af_knobs.h"
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

namespace {
__global__ void pattern(uint32_t* dst, size_t count, uint32_t salt, bool verify, unsigned* bad) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        const uint32_t word = uint32_t(i) * 2654435761u ^ salt;
        if (!verify) dst[i] = word;
        else if (dst[i] != word) {
            atomicExch(bad, 1u);
            return;
        }
    }
}
bool good(cudaError_t rc) {
    if (rc == cudaSuccess) return true;
    std::fprintf(stderr, "CUDA check failed with %s\n", cudaGetErrorString(rc));
    return false;
}
struct Flag {
    unsigned* p = nullptr;
    ~Flag() { if (p) cudaFree(p); }
};
} // namespace

int main(int argc, char** argv) {
    if (argc != 2 || std::strcmp(argv[1], "--verify") || af(AF_KV_ATTIC) != 1) {
        std::puts("Skipped. Set AF_KV_ATTIC=1 and pass --verify on an idle rank with a free loan.");
        return 0;
    }
    Flag bad;
    if (!good(cudaMalloc(&bad.p, sizeof(unsigned)))) return 1;
    auto loan = nc::af_attic_borrow();
    if (!loan) return 1;
    // Exercise a non-slice-aligned logical end as well as the seam.
    const size_t bytes = nc::AF_ATTIC_LOAN + nc::AF_ATTIC_SLICE + 65536;
    auto* data = reinterpret_cast<uint32_t*>(loan->map(bytes));
    if (!data || loan->saved() != nc::af_attic_saved(bytes)) return 1;
    for (int pass = 0; pass != 2; ++pass) {
        if (!good(cudaMemset(bad.p, 0, sizeof(unsigned)))) return 1;
        const uint32_t salt = pass ? 0x5aa555aaU : 0xa55aaa55U;
        pattern<<<1024, 256>>>(data, bytes / sizeof(uint32_t), salt, false, bad.p);
        if (!good(cudaGetLastError())) return 1;
        pattern<<<1024, 256>>>(data, bytes / sizeof(uint32_t), salt, true, bad.p);
        unsigned failed = 1;
        if (!good(cudaGetLastError()) ||
            !good(cudaMemcpy(&failed, bad.p, sizeof failed, cudaMemcpyDeviceToHost)) || failed) return 1;
    }
    std::printf("KV loan verified twice across %zu bytes including both sides of the seam\n", bytes);
    return 0;
}
