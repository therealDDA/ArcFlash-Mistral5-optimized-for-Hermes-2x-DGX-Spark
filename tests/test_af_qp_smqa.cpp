// Bounds and row order for the native TP2 SMQA launch.
#include "af_qp_smqa.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

using namespace nc;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

int main() {
    SeqTrunkWire wire;
    wire.enabled = 1;
    auto qp = wire;
    qp.enabled |= 2;
    CHECK(sizeof(wire) == 32 && qp.qp_smqa() && !wire.qp_smqa());
    CHECK(seq_first_difference(qp, wire).find("AF_QP_SMQA") != std::string::npos);
    CHECK(seq_first_difference(wire, qp).find("AF_QP_SMQA") != std::string::npos);
    CHECK(seq_first_difference(qp, qp).empty());

    constexpr size_t MiB = 1 << 20;
    constexpr int d = 5632;
    const SeqSlots slots(22 * MiB, 77 * MiB / 4, 33 * MiB / 8, 33 * MiB / 4, 165 * MiB / 2);
    CHECK(slots.down >= size_t(d) * QpSmqa::q && slots.down >= size_t(d) * 1024);
    CHECK(slots.next == 253 * MiB / 8);
    CHECK(slots.next + QpSmqa::wq_offset(d) == 451 * MiB / 8);
    CHECK(slots.next + QpSmqa::wo_offset(d) == 627 * MiB / 8);
    CHECK(slots.next + QpSmqa::bytes(d) == 803 * MiB / 8);
    CHECK(slots.next + QpSmqa::bytes(d) <= slots.end && slots.end <= 128 * MiB);

    for (int T = SEQ_MIN_ROWS; T <= SEQ_MAX_BATCH; ++T) {
        SeqPart sp(T, 2);
        const int n = sp.n_owned, b = (T + 255) & ~255;
        CHECK(QpSmqa::other_q(n) == size_t(n) * 4608);
        CHECK(QpSmqa::other_q(n) + size_t(n) * 4096 <= size_t(b) * 4608);
        CHECK(QpSmqa::output(n, 1) + size_t(n) * 4096 <= size_t(b) * 4096);
        CHECK(QpSmqa::partial(n, 1, d) + size_t(n) * d <= size_t(b) * d);
        for (int pairs : {1, 2, 3, 4, 7, 16, 64}) {
            SeqStripes stripes(T, pairs, 2);
            int cursor = 0;
            for (int s = 0; s < stripes.n_stripes(); ++s) {
                CHECK(cursor == stripes.stripe_base(s) / 2);
                cursor += SeqPart::owned_rows(stripes.stripe_rows(s), 2);
                // Interior events fire after whole macros. The final event
                // must include the tail folded into the preceding stripe.
                if (s + 1 < stripes.n_stripes()) CHECK(cursor == (s + 1) * QpSmqa::stripe_macros(pairs) * 128);
            }
            CHECK(cursor == n);
        }
        for (int start : {0, 1, 127, 257, 2047, 2048, 32768, 1015808}) {
            int total = 0;
            for (int rank = 0; rank < 2; ++rank) for (int m = 0; m < sp.n_macros(); ++m) {
                const auto span = QpSmqa::sparse(sp, rank, m, start);
                const int rows = m < T / 256 ? 128 : (T % 256 + 1) / 2;
                const int first = m * 256 + rank * rows;
                const int end = std::min(T, first + rows);
                const int begin = std::max(first, 2048 - start);
                CHECK(span.rows == std::max(0, end - begin));
                CHECK(span.owned + span.rows <= sp.n_valid(rank));
                if (span.rows) {
                    CHECK(span.owned == m * 128 + (begin - first));
                    CHECK(span.pos == start + begin);
                }
                total += span.rows;
            }
            CHECK(total == T - std::max(0, 2048 - start));
        }
    }

    // [AF:AF_QP_DSA_BATCH] Verify batched 512-row spans match unbatched (owned, pos) pairs
    // row for row, preserve BQ=32/64 tile contiguity, stay <= 512 rows, and never cross dense_cap.
    for (int T : {2048, 2049, 2303, 2304, 4096, 16384, 26624, 32767, 32768}) {
        const SeqPart sp(T, 2);
        for (int start : {0, 1, 127, 257, 2047, 2048, 11776, 12032, 12288, 26624, 32768, 98304, 1015808}) {
            for (int rank = 0; rank < 2; ++rank) {
                int unbatched_calls = 0, batched_calls = 0;
                int m_u = 0, m_b = 0;
                while (m_b < sp.n_macros()) {
                    const auto b = QpSmqa::sparse_batch(sp, rank, m_b, start);
                    CHECK(b.macros >= 1 && b.macros <= QpSmqa::dsa_batch_macros);
                    CHECK(m_b + b.macros <= sp.n_macros());
                    CHECK(b.rows <= QpSmqa::dsa_batch_macros * SEQ_QUARTER_ROWS);
                    if (b.rows) {
                        ++batched_calls;
                        const int max_valid = QpSmqa::row_pos(b.pos, b.rows - 1, b.gap) + 1;
                        if (b.gap != 0) {
                            CHECK(b.gap == SEQ_QUARTER_ROWS && (b.rows % SEQ_QUARTER_ROWS) == 0);
                            // Every 32-row (8H) and 64-row (4H) query tile stays inside one 128-row sub-block.
                            for (int bq : {32, 64}) {
                                for (int t0 = 0; t0 < b.rows; t0 += bq) {
                                    CHECK(QpSmqa::row_pos(b.pos, t0 + bq - 1, b.gap) ==
                                          QpSmqa::row_pos(b.pos, t0, b.gap) + (bq - 1));
                                }
                            }
                            if (b.pos + SEQ_QUARTER_ROWS <= QpSmqa::dsa_dense_cap) {
                                CHECK(max_valid <= QpSmqa::dsa_dense_cap);
                            }
                        }
                    }
                    // Compare row-for-row against the consumed single macros.
                    int cursor = 0;
                    for (int k = 0; k < b.macros; ++k) {
                        const auto s = QpSmqa::sparse(sp, rank, m_b + k, start);
                        if (s.rows) ++unbatched_calls;
                        for (int r = 0; r < s.rows; ++r) {
                            CHECK(cursor < b.rows);
                            CHECK(b.owned + cursor == s.owned + r);
                            CHECK(QpSmqa::row_pos(b.pos, cursor, b.gap) == s.pos + r);
                            ++cursor;
                        }
                    }
                    CHECK(cursor == b.rows);
                    m_b += b.macros;
                    m_u = m_b;
                }
                CHECK(m_u == sp.n_macros());
                if (start >= 32768 && (T % 1024) == 0) {
                    CHECK(batched_calls * 4 == unbatched_calls);
                }
            }
        }
    }
    // Quantify exact 128K cold prefill call reduction (12 SMQA layers, 26,624 and 32,768 chunks).
    for (int chunk : {26624, 32768}) {
        int u_calls = 0, b_calls = 0;
        for (int start = 0; start < 131072; start += chunk) {
            const int T = std::min(chunk, 131072 - start);
            const SeqPart sp(T, 2);
            for (int m = 0; m < sp.n_macros(); ++m) {
                if (QpSmqa::sparse(sp, 0, m, start).rows) ++u_calls;
            }
            for (int m = 0; m < sp.n_macros(); ) {
                const auto b = QpSmqa::sparse_batch(sp, 0, m, start);
                if (b.rows) ++b_calls;
                m += b.macros;
            }
        }
        CHECK(b_calls * 4 <= u_calls + 24);
        std::printf("128K chunk=%d (12 SMQA layers, rank 0): %d -> %d DSA macro passes (%.2fx fewer)\n",
                    chunk, u_calls * 12, b_calls * 12, double(u_calls) / double(b_calls));
    }
    std::puts("TP2 SMQA tag agreement, scratch, stripes, DSA positions, batching and tails passed");
}
