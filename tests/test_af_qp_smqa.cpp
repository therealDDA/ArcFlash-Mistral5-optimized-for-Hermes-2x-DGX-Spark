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
    std::puts("TP2 SMQA tag agreement, scratch, stripes, DSA positions and tails passed");
}
