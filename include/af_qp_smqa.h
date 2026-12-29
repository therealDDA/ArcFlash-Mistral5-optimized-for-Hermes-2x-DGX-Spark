#pragma once
// TP2 sequence-parallel SMQA. One rank owns 128 query rows per macro and
// needs two independent 16-head projections for those rows. Host-only plan.
#include "af_seq_plan.h"

namespace nc {

struct QpSmqa {
    static constexpr int heads = 32, head_dim = 256;
    static constexpr int q = heads * head_dim / 2, qkv = q + 2 * head_dim;
    static constexpr int index_dim = 128, topk = 2048;

    // Each projection writes contiguous rows in its native TP2 width.
    // The unchanged BF16 allocation for B full rows has room for 2*ceil(T/2)
    // half rows, even when T is odd, because B is a multiple of 256.
    static size_t other_q(int owned) { return size_t(owned) * qkv; }
    static size_t output(int owned, int half) { return size_t(owned) * q * half; }
    static size_t partial(int owned, int half, int d) { return size_t(owned) * d * half; }

    // S8 images of local WQKV, other WQ, other WO in the normally larger
    // next-GDP slot. Primary WO and index Q use the ordinary mixer slot.
    static size_t wq_offset(int d) { return SeqSlots::align(size_t(qkv) * d); }
    static size_t wo_offset(int d) { return wq_offset(d) + SeqSlots::align(size_t(q) * d); }
    static size_t bytes(int d) { return wo_offset(d) + SeqSlots::align(size_t(q) * d); }

    struct Span {
        int owned;   // first compact query row to score
        int pos;     // first absolute position
        int rows;    // no dense query or padded tail
    };
    static Span sparse(const SeqPart& sp, int rank, int m, int start) {
        const int oi = sp.own_base(m), g = sp.global_row(oi, rank);
        const int n = sp.n_valid(rank) - oi;
        const int real = n < sp.q_rows(m) ? n : sp.q_rows(m);
        const int dense = topk - (start + g);
        const int skip = dense < 0 ? 0 : (dense > real ? real : dense);
        return {oi + skip, start + g + skip, real - skip};
    }

    // The local A8 all-gather takes 256-row macros. The sequence trunk
    // specifies 512-row pairs and folds any partial last pair into a stripe.
    static int stripe_macros(int pairs) { return pairs * 2; }
};

} // namespace nc
