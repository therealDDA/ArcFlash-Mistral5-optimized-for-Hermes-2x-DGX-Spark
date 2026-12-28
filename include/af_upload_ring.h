#pragma once
// Ordered host to device uploads (AF_ORDERED_UPLOAD). The bytes are copied into pinned staging before upload() returns, and the
// copy to the device runs in stream order. The source can therefore be reused or freed at once, and the destination changes only
// after the work that was queued before the call.
//
// A plain cudaMemcpy gives neither: it does not wait for a cudaStreamNonBlocking stream, so it overwrites device scratch that
// queued kernels still have to read (upstream issue 38).

#include <cstddef>
#include <cuda_runtime.h>

#include "af_upload_cursor.h"

namespace nc {

// One ring per rank. Only the thread that issues the GPU work may use it. Never call upload() while a graph is captured.
class AfUploadRing {
public:
    static constexpr int    SEGS = 8;
    static constexpr size_t SEG_BYTES = size_t(1) << 20;  // a 16K token chunk takes 64 KiB

    AfUploadRing() = default;
    ~AfUploadRing();
    AfUploadRing(const AfUploadRing&) = delete;
    AfUploadRing& operator=(const AfUploadRing&) = delete;

    void upload(void* d_dst, const void* h_src, size_t bytes, cudaStream_t stream);
    long waits() const { return waits_; }  // times the staging area had wrapped before the GPU was done with it

private:
    void* base_ = nullptr;
    cudaEvent_t ev_[SEGS] = {};
    UploadCursor<SEGS, SEG_BYTES> cur_;
    cudaStream_t prev_stream_ = nullptr;  // stream of the last copy
    long waits_ = 0;
};

} // namespace nc
