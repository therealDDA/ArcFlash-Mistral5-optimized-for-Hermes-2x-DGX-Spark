#pragma once
// Row ownership of the sequence-parallel prefill collectives (rdma_collectives.cu) for any world size.
//
// A chunk of T rows is cut into macros of world x 128 rows. Inside a full macro, rank r owns rows [r*128, r*128 + 128).
// The remainder (fewer than world x 128 rows) is split into world equal parts of q_tail = ceil(rem / world) rows, so the
// last ranks may own padding rows with a global row >= T (kernels zero them and never read or write past T).
//
//   world 4: macro 512, the geometry upstream hard coded for four Sparks      world 2: macro 256
//
// Every rank keeps its rows compactly, in ascending global order, as "owned" rows 0 .. n_owned-1. Splitting a chunk at a
// multiple of the macro gives the same ownership as the unsplit chunk, which is what the unit loops of the trunk rely on.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define AF_SEQ_HD __host__ __device__ __forceinline__
#else
#define AF_SEQ_HD inline
#endif

namespace nc {

constexpr int SEQ_QUARTER_ROWS = 128;   // rows per rank and full macro; 128 x 5632 BF16 = 1.375 MiB fits one RDMA slot
static_assert(SEQ_QUARTER_ROWS == 1 << 7, "seq_owned_to_global_row uses shifts");

// Global row of owned row `oi`. Shared by the kernels and the host side.
AF_SEQ_HD int seq_owned_to_global_row(int oi, int rank, int world, int n_full_macros, int q_tail) {
    const int full_owned = n_full_macros * SEQ_QUARTER_ROWS;
    const int macro      = world * SEQ_QUARTER_ROWS;
    if (oi < full_owned) return (oi >> 7) * macro + rank * SEQ_QUARTER_ROWS + (oi & 127);
    return n_full_macros * macro + rank * q_tail + (oi - full_owned);
}

struct SeqPart {
    int T = 0, world = 1;
    int macro   = SEQ_QUARTER_ROWS;     // rows per full macro
    int n_full  = 0;                    // full macros
    int q_tail  = 0;                    // owned rows per rank in the tail macro, 0 = no tail
    int n_owned = 0;                    // owned rows per rank including tail padding, equal on all ranks

    SeqPart() = default;
    SeqPart(int rows, int n_ranks) : T(rows > 0 ? rows : 0), world(n_ranks > 0 ? n_ranks : 1) {
        macro   = world * SEQ_QUARTER_ROWS;
        n_full  = T / macro;
        const int rem = T % macro;
        q_tail  = (rem + world - 1) / world;
        n_owned = n_full * SEQ_QUARTER_ROWS + q_tail;
    }

    int n_macros() const { return n_full + (q_tail > 0 ? 1 : 0); }
    int row_base(int m) const { return m * macro; }                                // first global row of macro m
    int own_base(int m) const { return m * SEQ_QUARTER_ROWS; }                     // first owned row of macro m
    int q_rows(int m) const { return m < n_full ? SEQ_QUARTER_ROWS : q_tail; }     // owned rows per rank in macro m
    int global_row(int oi, int rank) const { return seq_owned_to_global_row(oi, rank, world, n_full, q_tail); }
    // Owned rows that are real (global row < T) are always a prefix.
    int n_valid(int rank) const {
        int v = T - n_full * macro - rank * q_tail;
        v = v < 0 ? 0 : (v > q_tail ? q_tail : v);
        return n_full * SEQ_QUARTER_ROWS + v;
    }
    static int owned_rows(int rows, int n_ranks) { return SeqPart(rows, n_ranks).n_owned; }
};

// `total` rows cut into messages of at most `step` rows. Computed on demand: there is no chunk table to overflow.
struct SeqChunks {
    int total = 0, step = 1;
    SeqChunks(int rows, int max_rows) : total(rows > 0 ? rows : 0), step(max_rows > 0 ? max_rows : 1) {}
    int count() const { return (total + step - 1) / step; }
    int base(int c) const { return c * step; }
    int rows(int c) const { const int r = total - c * step; return r < step ? r : step; }
};

} // namespace nc
