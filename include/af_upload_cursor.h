#pragma once
// Segment bookkeeping of the upload ring (include/af_upload_ring.h). Host only, so that the rules can be tested without CUDA.
//
// The staging area is SEGS segments used round robin. Copies are packed into the current segment. A segment may be written
// again only after an event that was recorded behind its last copy has completed.

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace nc {

template <int SEGS, size_t SEG_BYTES, size_t ALIGN = 64>
class UploadCursor {
public:
    // fence(seg): record an event behind the last copy taken from seg.   wait(seg): block until that event has completed.
    // emit(offset_in_staging, offset_in_source, bytes): fill the staging bytes and enqueue the copy.
    // `stream` is any value that identifies the queue of the copies. A segment never mixes two queues, because one event can
    // only vouch for one of them.
    template <class Fence, class Wait, class Emit>
    void put(uint64_t stream, size_t bytes, Fence&& fence, Wait&& wait, Emit&& emit) {
        if (stream != stream_ && off_ > 0) leave(fence, wait);
        stream_ = stream;
        size_t done = 0;
        while (done < bytes) {
            if (off_ >= SEG_BYTES) leave(fence, wait);
            const size_t n = std::min(bytes - done, SEG_BYTES - off_);
            emit(static_cast<size_t>(seg_) * SEG_BYTES + off_, done, n);
            done += n;
            off_ = (off_ + n + ALIGN - 1) & ~(ALIGN - 1);
        }
    }
    int segment() const { return seg_; }

private:
    template <class Fence, class Wait>
    void leave(Fence&& fence, Wait&& wait) {
        fence(seg_);
        fenced_[seg_] = true;
        seg_ = (seg_ + 1) % SEGS;
        off_ = 0;
        if (fenced_[seg_]) { wait(seg_); fenced_[seg_] = false; }
    }
    bool     fenced_[SEGS] = {};
    int      seg_ = 0;
    size_t   off_ = 0;
    uint64_t stream_ = 0;
};

} // namespace nc
