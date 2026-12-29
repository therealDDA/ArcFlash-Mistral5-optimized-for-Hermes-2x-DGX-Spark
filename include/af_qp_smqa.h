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

    // [AF:AF_QP_DSA_BATCH] Up to four consecutive full 128-row TP2 macros (512 owned rows = DSA_MACRO_ROWS)
    // share one strided DSA pass. Each 128-row sub-block skips the peer's 128 global positions (`gap == 128`).
    static constexpr int dsa_batch_macros = 4;
    static constexpr int dsa_dense_cap    = 12288;

    struct Batch {
        int owned;   // first compact query row to score
        int pos;     // first absolute position
        int rows;    // compact query rows in this pass (0 when all dense)
        int gap;     // extra global-position stride per 128-row sub-block (0 or 128)
        int macros;  // number of SeqPart macros consumed (>= 1)
    };

    static constexpr int row_pos(int start_pos, int q, int gap) {
        return start_pos + q + ((q >> 7) * gap);
    }

    static Batch sparse_batch(const SeqPart& sp, int rank, int m, int start,
                              int max_macros = dsa_batch_macros, int dense_cap = dsa_dense_cap) {
        const Span first = sparse(sp, rank, m, start);
        if (first.rows == 0) return {first.owned, first.pos, 0, 0, 1};
        if (max_macros <= 1 || m >= sp.n_full || first.rows != SEQ_QUARTER_ROWS) {
            return {first.owned, first.pos, first.rows, 0, 1};
        }
        const bool first_dense = (first.pos + first.rows) <= dense_cap;
        int k = 1;
        while (k < max_macros && (m + k) < sp.n_full) {
            const Span next = sparse(sp, rank, m + k, start);
            if (next.rows != SEQ_QUARTER_ROWS) break;
            if (first_dense && (next.pos + next.rows) > dense_cap) break;
            ++k;
        }
        return {first.owned, first.pos, k * SEQ_QUARTER_ROWS, k > 1 ? SEQ_QUARTER_ROWS : 0, k};
    }
    // [/AF]

    // The local A8 all-gather takes 256-row macros. The sequence trunk
    // specifies 512-row pairs and folds any partial last pair into a stripe.
    static int stripe_macros(int pairs) { return pairs * 2; }
};

} // namespace nc
