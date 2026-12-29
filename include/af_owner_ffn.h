#pragma once
// Shared expert on the row owner (AF_OWNER_FFN, two-rank sequence trunk only). Host-only plan, no CUDA.
//
// Without it both ranks run their half of the shared expert and of routed_up on all rows and reduce-scatter the BF16 result.
// With it a rank also holds the other half of shared_w1 and shared_w2, and computes both partial results for its own rows:
//   mixer_out        reduce-scatter as before, the FFN input stays on the owner (AF_QP_LOCAL_FFN skips the AF_QP_SMQA exchange)
//   expert latents   reduce-scatter instead of all-reduce
//   FFN output       two local partials, no wire. They stay apart, because the sum of rank 0 and rank 1 is rounded to BF16
// Every row goes through the same kernels with the same operands in the same order as without the setting.

#include "af_seq_plan.h"

namespace nc {

struct OwnerFfn {
    // The FFN reads contiguous rows, so the owned rows of a unit are packed at the first row of the unit in the A8 set. The
    // unit's own reduction then overwrites them, after the FFN has read them, and touches no row of a later unit.
    // First row of macro m of the whole chunk:
    static int a8_row(int m, int unit_rows, int n_units) {
        const int row = m * SEQ_TRUNK_WORLD * SEQ_QUARTER_ROWS;
        const int u   = row / unit_rows < n_units ? row / unit_rows : n_units - 1;   // the last unit may be longer
        return u * unit_rows + (row - u * unit_rows) / SEQ_TRUNK_WORLD;
    }

    // Local QP stripes start on a full macro. Concatenate their owned rows within each
    // FFN unit, leaving space after the last row for the next mixer's full-width gather.
    static int stripe_a8_row(const SeqStripes& plan, int stripe) {
        const int macro = plan.stripe_base(stripe) / (SEQ_TRUNK_WORLD * SEQ_QUARTER_ROWS);
        return a8_row(macro, plan.per_unit * plan.stripe, plan.n_units());
    }

    // shared_out holds both partials, `half` is the rank that would have computed it. max_batch is a multiple of 256, so
    // the owned rows of any chunk, padding included, fit into one half.
    static size_t partial(int max_batch, int half, int d) { return size_t(max_batch / SEQ_TRUNK_WORLD) * size_t(half) * size_t(d); }

    // INT8 expansions of one block inside moe_inter, which is free once the experts are done. The local shared_w2 and the
    // local half of routed_up keep their places in the dequant scratch.
    struct Slots {
        size_t w1 = 0, peer_w1 = 0, peer_w2 = 0, peer_up = 0, end = 0;
        Slots() = default;
        Slots(size_t w1_bytes, size_t w2_bytes, size_t up_half_bytes) {
            peer_w1 = SeqSlots::align(w1_bytes);
            peer_w2 = peer_w1 + SeqSlots::align(w1_bytes);
            peer_up = peer_w2 + SeqSlots::align(w2_bytes);
            end     = peer_up + SeqSlots::align(up_half_bytes);
        }
    };

    // Resident bytes of the other half of one matrix [n, k] beyond its packed codes: row scales and both sign vectors.
    static constexpr uint64_t side_bytes(uint64_t n, uint64_t k) { return n * 4 + (n + k) / 8; }
};

} // namespace nc
