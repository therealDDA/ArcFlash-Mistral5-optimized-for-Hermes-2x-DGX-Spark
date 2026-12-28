#pragma once
// SHA-256 (FIPS 180-4). Uses the ARMv8 instructions when the CPU has them, else portable code. Host only.

#include <array>
#include <cstddef>
#include <cstdint>

namespace nc {

class Sha256 {
public:
    Sha256() { reset(); }
    void reset();
    void update(const void* data, size_t n);
    std::array<uint8_t, 32> digest();  // finishes the message; call reset() before reusing the object

    static bool accelerated();
    static void force_portable(bool on);  // for tests

private:
    uint32_t h_[8];
    uint64_t total_ = 0;
    size_t   fill_  = 0;
    uint8_t  buf_[64];
};

// 128-bit key of an image: size and pixels. Never {0, 0}, and the second word is never 0.
struct ImageDigest {
    uint64_t lo = 0, hi = 0;
};
ImageDigest image_digest(int height, int width, const float* rgb, size_t n_floats);

} // namespace nc
