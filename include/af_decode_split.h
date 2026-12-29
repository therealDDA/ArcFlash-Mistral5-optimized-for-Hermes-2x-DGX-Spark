#pragma once

// Split counts for the rotated-output N128 FITQ2 decode kernels. The optional
// two-way case follows hackenschere's NemoChonk-Engine #63.
#include <algorithm>

namespace nc {

inline int af_decode_n128_splits(int n, int k, int rows, bool sk2) {
    const int columns = n >> 7, blocks = k >> 7;
    if (columns <= 0 || columns > 512 || blocks < 4) return 1;
    int count = 1;
    if (rows <= 8) {
        if (columns <= 8) count = 4;
        else if (columns <= 16 || (columns >= 64 && columns <= 96)) count = 2;
    } else {
        if (columns <= 8) count = 6;
        else if (columns <= 16) count = 4;
        else if (columns <= 32) count = sk2 ? 2 : 3;
        else if (columns <= 48) count = 2;
    }
    // Every split needs at least two complete K blocks.
    return std::min(count, blocks / 2);
}

} // namespace nc
