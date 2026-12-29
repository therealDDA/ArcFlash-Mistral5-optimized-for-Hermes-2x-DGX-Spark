#include "af_tensor_pages.h"

#include <algorithm>
#include <cstdio>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <unistd.h>

namespace nc {

size_t af_strided_bytes(size_t rows, size_t pitch, size_t width) {
    if (!rows || !width || width > pitch) return 0;
    if (rows - 1 > (SIZE_MAX - width) / pitch) return 0;
    return (rows - 1) * pitch + width;
}

AfFileRange af_page_range(AfFileMapping file, uintptr_t ptr, size_t bytes, size_t page) {
    if (!page || !file.base || file.base % page || ptr < file.base || !bytes ||
        file.fd < 0 || file.bytes > UINTPTR_MAX - file.base) return {};
    const size_t first = ptr - file.base;
    if (first >= file.bytes || bytes > file.bytes - first) return {};
    const size_t begin = first - first % page;
    const size_t end = first + bytes;
    // A last partial page must never extend the advice into another file.
    const size_t pad = end % page ? std::min(page - end % page, file.bytes - end) : 0;
    return {file.base + begin, begin, end + pad - begin, file.fd};
}

AfTensorPages::AfTensorPages(bool enabled, bool evict) : evict_(evict) {
    if (!enabled) return;
    const long n = sysconf(_SC_PAGESIZE);
    if (n > 0) page_ = static_cast<size_t>(n);
    else std::fprintf(stderr, "[af-pages] page size unavailable, keeping the original loader policy\n");
}

void AfTensorPages::add(int fd, void* base, size_t bytes) {
    if (!enabled()) return;
    const AfFileMapping file{reinterpret_cast<uintptr_t>(base), bytes, fd};
    auto at = std::lower_bound(files_.begin(), files_.end(), file.base,
        [](const AfFileMapping& f, uintptr_t addr) { return f.base < addr; });
    files_.insert(at, file);
}

AfTensorPages::Read AfTensorPages::read(const void* ptr, size_t bytes) const {
    if (!enabled() || !bytes) return {nullptr, {}};
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    auto next = std::upper_bound(files_.begin(), files_.end(), addr,
        [](uintptr_t p, const AfFileMapping& f) { return p < f.base; });
    const auto r = next == files_.begin() ? AfFileRange{} : af_page_range(*--next, addr, bytes, page_);
    if (!r.bytes) {
        invalid_.fetch_add(1, std::memory_order_relaxed);
        return {nullptr, {}};
    }
    ranges_.fetch_add(1, std::memory_order_relaxed);
    bytes_.fetch_add(r.bytes, std::memory_order_relaxed);
    auto* start = reinterpret_cast<void*>(r.addr);
#ifdef MADV_POPULATE_READ
    if (madvise(start, r.bytes, MADV_POPULATE_READ) != 0)
#endif
    {
        fallback_.fetch_add(1, std::memory_order_relaxed);
        if (madvise(start, r.bytes, MADV_WILLNEED) != 0) errors_.fetch_add(1, std::memory_order_relaxed);
    }
    return {evict_ ? this : nullptr, r};
}

void AfTensorPages::release(AfFileRange r) const {
    // Drop the private PTEs first. The kernel may retain pages shared with
    // another reader. Never truncate, write or unmap the source here.
    const bool pte = madvise(reinterpret_cast<void*>(r.addr), r.bytes, MADV_DONTNEED) == 0;
    const bool cache = posix_fadvise(r.fd, static_cast<off_t>(r.offset), static_cast<off_t>(r.bytes),
                                    POSIX_FADV_DONTNEED) == 0;
    if (pte && cache) dropped_.fetch_add(1, std::memory_order_relaxed);
    else errors_.fetch_add(1, std::memory_order_relaxed);
}

AfTensorPages::Counts AfTensorPages::counts() const {
    return {ranges_.load(), bytes_.load(), fallback_.load(), dropped_.load(), invalid_.load(), errors_.load()};
}

void AfTensorPages::report() const {
    if (!enabled()) return;
    const auto c = counts();
    std::fprintf(stderr, "[af-pages] ranges=%zu advised_bytes=%zu willneed=%zu drop_hints=%zu invalid=%zu errors=%zu\n",
                 c.ranges, c.bytes, c.fallback, c.dropped, c.invalid, c.errors);
}

} // namespace nc
