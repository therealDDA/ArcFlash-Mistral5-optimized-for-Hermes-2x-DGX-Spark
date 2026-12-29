#pragma once
// Boot-only encoder for the output-major FITQ tiles in fitq_kernels.cu.
// The CPU test runs the same search serially, the GPU uses one warp per tile.
#include <cstdint>

#ifdef __CUDACC__
#define AF_FQ_INLINE __host__ __device__ __forceinline__
#else
#define AF_FQ_INLINE inline
#endif

namespace nc::fq3p5 {

AF_FQ_INLINE uint32_t k0(int c) {
    constexpr uint32_t k[] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    return k[c];
}

AF_FQ_INLINE uint32_t nib(uint32_t x) {
    return (x & 0x0f0f0f0fu) + ((x >> 4) & 0x0f0f0f0fu);
}

// Four raw FQ5 bytes, before subtracting 114.5. t = physical row * 4 + c.
AF_FQ_INLINE uint32_t source(const uint32_t* tile, int t) {
    constexpr uint32_t k1[] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const int r = t / 4, c = t % 4, shift = 8 * (3 - c);
    uint32_t x = tile[r] >> shift;
    if (shift) x |= tile[(r + 15) % 16] << (32 - shift);
    const uint32_t coarse = nib(x * k0(c)) + ((x * k1[c]) & 0x0f0f0f0fu);
    const uint32_t* w = tile + 16 + (r / 2) * 3;
    uint32_t f;
    if (!(r & 1)) f = w[c / 2] >> (3 * (c & 1));
    else if (c < 2) f = w[2] >> (3 * c);
    else if (c == 2) f = ((w[0] >> 6) & 0x03030303u) | ((w[1] >> 4) & 0x04040404u);
    else f = ((w[1] >> 7) & 0x01010101u) | ((w[2] >> 5) & 0x06060606u);
    return 4 * coarse + 7 * (f & 0x07070707u);
}

// The loader has folded the units into s_row. Start near their ratio
// (0.14546 / 0.03302), then fit an independent least-squares scale per row.
// In doubled FQ5 units one FQ3P5 step is approximately nine.
constexpr int step = 9;
AF_FQ_INLINE int target(uint32_t raw, int j) {
    return 2 * int((raw >> (8 * j)) & 255) - 229;
}

AF_FQ_INLINE uint32_t nearest(uint32_t raw, uint32_t coarse, uint32_t& fine) {
    uint32_t cost = 0;
    fine = 0;
    for (int j = 0; j < 4; ++j) {
        int d = target(raw, j) - step * (int((coarse >> (8 * j)) & 255) - 21);
        int f = (d + 2 * step) / (4 * step);
        f = f < 0 ? 0 : (f > 3 ? 3 : f);
        fine |= uint32_t(f) << (8 * j);
        d -= 4 * step * f;
        cost += d * d;
    }
    return cost;
}

AF_FQ_INLINE uint32_t coarse_at(uint32_t window, int t) {
    return nib((window & 0xffffffu) * k0(t & 3));
}

struct Tile {
    uint32_t raw[64];
    uint8_t path[64][4]; // predecessor (2 high bits) and appended symbol
    uint8_t symbol[64];
};

// Dynamic indexing of a four-entry register array otherwise creates a
// per-thread local-memory frame on sm_121a.
AF_FQ_INLINE uint32_t parent(const uint32_t (&v)[4], int p) {
    return p < 2 ? (p ? v[1] : v[0]) : (p == 2 ? v[2] : v[3]);
}

// Four survivors, each offering all 64 extensions of its 18-bit history.
// Re-score the first three quartets against the actual tail at closure.
// Costs are normalized at each step. Low bits break ties deterministically.
AF_FQ_INLINE void search(Tile& tile, int lane) {
#ifdef __CUDA_ARCH__
    constexpr int lanes = 32;
#else
    constexpr int lanes = 1;
#endif
    uint32_t history[4] = {}, prefix[4] = {}, cost[4] = {};
    uint32_t prefix_cost[4] = {};
    for (int t = 0; t < 64; ++t) {
        uint32_t keys[256 / lanes];
        for (int i = 0; i < 256 / lanes; ++i) {
            int id = lanes * i + lane, p = id >> 6;
            uint32_t x = (history[p] << 6) | (id & 63);
            uint32_t fine;
            uint32_t loss = cost[p] + nearest(tile.raw[t], coarse_at(x, t), fine);
            if (t == 63) {
                // Max residual after clipping fine values is 229 + 9*9.
                // Add the same bound to every path before subtracting.
                constexpr uint32_t bound = 3 * 4 * 310 * 310;
                loss += bound - prefix_cost[p];
                for (int j = 0; j < 3; ++j) {
                    x = (x << 6) | ((prefix[p] >> (12 - 6 * j)) & 63);
                    loss += nearest(tile.raw[j], coarse_at(x, j), fine);
                }
            }
            keys[i] = (t == 0 && p) ? 0xffffffffu : (loss << 8) | id;
        }
        uint32_t next[4], first[4], scores[4];
        uint32_t first_cost[4];
        for (int b = 0; b < 4; ++b) {
            uint32_t best = 0xffffffffu;
            for (auto k : keys) best = k < best ? k : best;
#ifdef __CUDA_ARCH__
            best = __reduce_min_sync(0xffffffffu, best);
#endif
            for (auto& k : keys) if (k == best) k = 0xffffffffu;
            int id = best & 255, p = id >> 6;
            if (lane == 0) tile.path[t][b] = uint8_t(id);
            next[b] = (parent(history, p) << 6) | (id & 63);
            scores[b] = best >> 8;
            first[b] = t < 3 ? next[b] : parent(prefix, p);
            first_cost[b] = t < 3 ? parent(prefix_cost, p) + (scores[b] - parent(cost, p)) : parent(prefix_cost, p);
        }
        for (int b = 0; b < 4; ++b) {
            history[b] = next[b];
            cost[b] = scores[b] - scores[0];
            prefix[b] = first[b];
            prefix_cost[b] = first_cost[b];
        }
    }
    if (lane == 0) {
        int b = 0;
        for (int t = 63; t >= 0; --t) {
            const int id = tile.path[t][b];
            tile.symbol[t] = id & 63;
            b = id >> 6;
        }
    }
}

// MSB-first circular coarse stream. Fine planes hold one row per word.
AF_FQ_INLINE uint32_t pack(const Tile& tile, int w) {
    if (w < 12) {
        const int t = w * 32 / 6;
        uint64_t bits = 0;
        for (int i = 0; i < 6; ++i) bits = (bits << 6) | tile.symbol[(t + i) & 63];
        return uint32_t(bits >> (4 - (w * 32 % 6)));
    }
    uint32_t word = 0;
    for (int c = 0; c < 4; ++c) {
        const int t = (w - 12) * 4 + c;
        uint32_t x = 0, fine;
        for (int i = 0; i < 4; ++i) x = (x << 6) | tile.symbol[(t + 61 + i) & 63];
        nearest(tile.raw[t], coarse_at(x, t), fine);
        word |= fine << (2 * c);
    }
    return word;
}

AF_FQ_INLINE uint32_t decode(const uint32_t* tile, int t) {
    int s = ((t + 61) & 63) * 6, w = s / 32, off = s % 32;
    uint32_t x = tile[w] << off;
    if (off) x |= tile[(w + 1) % 12] >> (32 - off);
    return coarse_at(x >> 8, t) + 4 * ((tile[12 + t / 4] >> (2 * (t & 3))) & 0x03030303u);
}

AF_FQ_INLINE void moments(uint32_t raw, uint32_t q, int& xy, int& yy) {
    for (int j = 0; j < 4; ++j) {
        int y = int((q >> (8 * j)) & 255) - 21;
        xy += target(raw, j) * y;
        yy += y * y;
    }
}

AF_FQ_INLINE float fitted(float original, int xy, int yy) {
    return yy ? original * (0.5f * xy / yy) : 0.f;
}

} // namespace nc::fq3p5
#undef AF_FQ_INLINE
