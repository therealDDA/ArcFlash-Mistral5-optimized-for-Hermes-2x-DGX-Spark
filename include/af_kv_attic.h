#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace nc {

// spark-attic v0.1.9 lends whole 2 MiB slices. Only the KV allocation
// moves. Indices, page tables and the definition of a page do not change.
constexpr uint64_t AF_ATTIC_SLICE = 2ULL << 20;
constexpr uint64_t AF_ATTIC_LOAN = 2044ULL << 20;
constexpr uint64_t af_attic_aligned(uint64_t kv) {
    return (kv <= AF_ATTIC_LOAN || kv > UINT64_MAX - (AF_ATTIC_SLICE - 1)) ? 0 :
        (kv + AF_ATTIC_SLICE - 1) & ~(AF_ATTIC_SLICE - 1);
}
constexpr uint64_t af_attic_saved(uint64_t kv) {
    return af_attic_aligned(kv) ? AF_ATTIC_LOAN - (af_attic_aligned(kv) - kv) : 0;
}

struct AfAttic {
    virtual ~AfAttic() = default;
    virtual uint8_t* map(size_t bytes) = 0;
    virtual uint64_t saved() const = 0;
};
using AfAtticPtr = std::unique_ptr<AfAttic>;

// Import first, before either rank is given credit by memory admission.
// The rest of the address space is backed only when the pool is allocated.
AfAtticPtr af_attic_borrow();

} // namespace nc
