#include "af_upload_ring.h"

#include <cstring>

#include "nc_types.h"

namespace nc {

AfUploadRing::~AfUploadRing() {
    if (!base_) return;
    for (cudaEvent_t e : ev_) cudaEventDestroy(e);
    cudaFreeHost(base_);
}

void AfUploadRing::upload(void* d_dst, const void* h_src, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return;
    if (!base_) {
        NC_CUDA_CHECK(cudaHostAlloc(&base_, SEGS * SEG_BYTES, cudaHostAllocDefault));
        for (cudaEvent_t& e : ev_) NC_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    cur_.put(
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stream)), bytes,
        [&](int seg) { NC_CUDA_CHECK(cudaEventRecord(ev_[seg], prev_stream_)); },
        [&](int seg) {
            if (cudaEventQuery(ev_[seg]) == cudaSuccess) return;
            ++waits_;
            NC_CUDA_CHECK(cudaEventSynchronize(ev_[seg]));
        },
        [&](size_t at, size_t from, size_t n) {
            uint8_t* staged = static_cast<uint8_t*>(base_) + at;
            std::memcpy(staged, static_cast<const uint8_t*>(h_src) + from, n);
            NC_CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(d_dst) + from, staged, n, cudaMemcpyHostToDevice, stream));
            prev_stream_ = stream;
        });
}

} // namespace nc
