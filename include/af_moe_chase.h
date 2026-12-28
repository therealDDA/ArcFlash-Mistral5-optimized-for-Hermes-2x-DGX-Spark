#pragma once
// Tile order of the chained W1 / W2 launch (AF_MOE_CHASE). Plain C++, shared by the kernel, the launcher and the host test.
//
// All tiles of both matrices sit in one queue. With C chunks, B1 tiles of W1 and B2 tiles of W2 per chunk, step s of the queue
// holds the W1 tiles of chunk s and then the W2 tiles of chunk s - lag. The product of W1 lives in a ring of chunk slots:
//     W2 of chunk c starts after all B1 tiles of W1 of chunk c          (its input exists)
//     W1 of chunk c starts after all B2 tiles of W2 of chunk c - ring   (its slot is free again)
// Blocks take tickets in increasing order while they run. With lag < ring both conditions refer to smaller tickets only, so the
// smallest unfinished ticket never waits and the queue drains with any number of resident blocks, even one.

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define AF_HD __host__ __device__ __forceinline__
#else
#define AF_HD inline
#endif

namespace nc {

struct AfMoeTicket {
    int32_t matrix;   // 1 or 2, 0 = past the end of the queue
    int32_t chunk;
    int32_t blk;      // tile of that matrix, 0 .. B1 - 1 or 0 .. B2 - 1
};

AF_HD AfMoeTicket af_moe_ticket(int64_t t, int chunks, int lag, int b1, int b2) {
    const int     head = chunks < lag ? chunks : lag;       // chunks whose W1 runs before the first W2 tile
    const int64_t n_a  = static_cast<int64_t>(head) * b1;
    if (t < n_a) return {1, static_cast<int32_t>(t / b1), static_cast<int32_t>(t % b1)};
    t -= n_a;
    const int     step = b1 + b2;
    const int64_t n_b  = static_cast<int64_t>(chunks - head) * step;
    if (t < n_b) {
        const int32_t s = static_cast<int32_t>(t / step), v = static_cast<int32_t>(t % step);
        if (v < b1) return {1, head + s, v};
        return {2, s, v - b1};
    }
    t -= n_b;
    if (t < static_cast<int64_t>(head) * b2) return {2, chunks - head + static_cast<int32_t>(t / b2), static_cast<int32_t>(t % b2)};
    return {0, 0, 0};
}

// Device control block in 32 bit words: the ticket counter alone in its first 128 B, then the finished tiles of W1 and of W2 per chunk.
constexpr int AF_MOE_CHASE_HEAD_WORDS = 32;
AF_HD size_t af_moe_chase_state_words(int max_chunks) { return AF_MOE_CHASE_HEAD_WORDS + 2 * static_cast<size_t>(max_chunks); }

} // namespace nc
