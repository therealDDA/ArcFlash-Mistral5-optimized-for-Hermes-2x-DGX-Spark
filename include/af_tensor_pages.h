#pragma once

// Host-side page hints for mapped checkpoint ranges. Based on the read then
// release policy in KaguyaGames' NemoChonk-Engine #61. Hints are best effort.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nc {

struct AfFileMapping {
    uintptr_t base;
    size_t bytes;
    int fd;
};

struct AfFileRange {
    uintptr_t addr = 0;
    size_t offset = 0;
    size_t bytes = 0;
    int fd = -1;
};

// Cover all accesses to a row-strided slice from the first through the last
// byte, without touching the row after it. Zero means empty or invalid.
size_t af_strided_bytes(size_t rows, size_t pitch, size_t width);
AfFileRange af_page_range(AfFileMapping file, uintptr_t ptr, size_t bytes, size_t page);

class AfTensorPages {
public:
    class Read {
    public:
        Read(const Read&) = delete;
        Read& operator=(const Read&) = delete;
        Read(Read&& src) noexcept : owner_(src.owner_), range_(src.range_) { src.owner_ = nullptr; }
        ~Read() { if (owner_) owner_->release(range_); }

    private:
        friend class AfTensorPages;
        Read(const AfTensorPages* owner, AfFileRange range) : owner_(owner), range_(range) {}
        const AfTensorPages* owner_;
        AfFileRange range_;
    };

    explicit AfTensorPages(bool enabled, bool evict);
    bool enabled() const { return page_ != 0; }
    bool evicting() const { return enabled() && evict_; }
    // Register each mapping once while indexing. Then several threads may
    // read simultaneously. All Read objects must end before unmapping.
    void add(int fd, void* base, size_t bytes);
    [[nodiscard]] Read read(const void* ptr, size_t bytes) const;
    void report() const;
    struct Counts {
        size_t ranges, bytes, fallback, dropped, invalid, errors;
    };
    Counts counts() const;

private:
    void release(AfFileRange range) const;

    std::vector<AfFileMapping> files_;
    size_t page_ = 0;
    bool evict_;
    mutable std::atomic<size_t> ranges_{0}, bytes_{0}, fallback_{0}, dropped_{0}, invalid_{0}, errors_{0};
};

} // namespace nc
