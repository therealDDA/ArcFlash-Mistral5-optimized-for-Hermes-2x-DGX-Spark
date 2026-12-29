#pragma once

#include "af_kv_attic.h"
#include <cstdio>
#include <string_view>
#include <unistd.h>

namespace nc::attic {

// One connection owns exactly one loan. Caller keeps the connection
// until after unmapping and closes the allocation descriptor after import.
int request(int sock, std::string_view key);
int borrow(int& connection);

struct Fd {
    int value = -1;
    Fd() = default;
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() { if (value >= 0) close(value); }
};

// Same state machine with the real driver and the fault-injecting host test.
// No cudaFree on VMM addresses and no fallback after a requested loan.
template<class Driver>
class Mapping final : public AfAttic {
    using Word = unsigned long long;
    Driver driver_;
    Fd connection_;
    Word base_ = 0, loan_ = 0, tail_ = 0;
    size_t bytes_ = 0;
    uint64_t saved_ = 0;
    bool imported_ = false, reserved_ = false, front_ = false, created_ = false, back_ = false;

    bool boundaries(size_t n) {
        const size_t offset[] = {0, AF_ATTIC_LOAN - 4, AF_ATTIC_LOAN, n - 4};
        const uint32_t tag[] = {0xa7c01101, 0xa7c02202, 0xa7c03303, 0xa7c04404};
        // Write all four before reading any. An alias across the seam
        // must not pass just because its previous sentinel was overwritten.
        for (int i = 0; i < 4; ++i)
            if (!driver_.write(base_ + offset[i], tag[i])) return false;
        for (int i = 0; i < 4; ++i) {
            uint32_t got = 0;
            if (!driver_.read(base_ + offset[i], got) || got != tag[i]) return false;
        }
        return true;
    }

public:
    // acquire returns a descriptor and stores the open connection in sock.
    template<class Acquire>
    bool prepare(Acquire acquire) {
        if (connection_.value >= 0 || !driver_.init()) return false;
        Fd fd;
        fd.value = acquire(connection_.value);
        if (fd.value < 0 || connection_.value < 0) return false;
        imported_ = driver_.import(loan_, fd.value);
        return imported_;
    }
    uint8_t* map(size_t n) override {
        if (!imported_ || reserved_ || n < AF_ATTIC_LOAN + 8 || n % sizeof(uint32_t)) return nullptr;
        bytes_ = af_attic_aligned(n);
        if (!bytes_ || !driver_.reserve(base_, bytes_)) return nullptr;
        reserved_ = true;
        if (!driver_.map(base_, AF_ATTIC_LOAN, loan_)) return nullptr;
        front_ = true;
        if (!driver_.release(loan_)) return nullptr;
        imported_ = false;
        if (!driver_.create(tail_, bytes_ - AF_ATTIC_LOAN)) return nullptr;
        created_ = true;
        if (!driver_.map(base_ + AF_ATTIC_LOAN, bytes_ - AF_ATTIC_LOAN, tail_)) return nullptr;
        back_ = true;
        if (!driver_.release(tail_)) return nullptr;
        created_ = false;
        if (!driver_.access(base_, bytes_) || !boundaries(n)) return nullptr;
        saved_ = af_attic_saved(n);
        return reinterpret_cast<uint8_t*>(base_);
    }
    uint64_t saved() const override { return saved_; }
    ~Mapping() override {
        if (back_) driver_.unmap(base_ + AF_ATTIC_LOAN, bytes_ - AF_ATTIC_LOAN);
        if (created_) driver_.release(tail_);
        if (front_) driver_.unmap(base_, AF_ATTIC_LOAN);
        if (imported_) driver_.release(loan_);
        if (reserved_) driver_.unreserve(base_, bytes_);
        // connection_ closes after the final unmap, including on partial failure.
    }
};

} // namespace nc::attic
