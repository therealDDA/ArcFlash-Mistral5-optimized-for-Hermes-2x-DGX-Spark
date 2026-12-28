// Host test of the AF_MOE_CHASE queue: every tile exactly once, every dependency has a smaller ticket, and the queue drains with any
// number of running blocks. Shows as well that lag == ring deadlocks, so the simulation can tell the difference.
#include "af_moe_chase.h"

#include <cstdio>
#include <random>
#include <vector>

using namespace nc;

static int g_bad = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_bad; std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// Runs the protocol with `resident` blocks, each taking up to `quota` tiles, and a random choice of the block that acts next.
// Returns the number of finished tiles, or -1 when nobody can move.
static long simulate(int chunks, int lag, int ring, int b1, int b2, int resident, int quota, int blocks, std::mt19937& rng) {
    struct Block { int left; bool has; AfMoeTicket t; };
    std::vector<int> done1(chunks, 0), done2(chunks, 0), slot_owner(ring, -1);
    std::vector<Block> run;
    long next = 0, finished = 0;
    int started = 0;
    for (;;) {
        while (static_cast<int>(run.size()) < resident && started < blocks) { run.push_back({quota, false, {}}); ++started; }
        if (run.empty()) return finished;
        for (auto& b : run) if (!b.has) { b.t = af_moe_ticket(next++, chunks, lag, b1, b2); b.has = true; }
        std::vector<int> ready;
        for (int i = 0; i < static_cast<int>(run.size()); ++i) {
            const auto& t = run[i].t;
            if (t.matrix == 0 || (t.matrix == 1 && (t.chunk < ring || done2[t.chunk - ring] == b2)) || (t.matrix == 2 && done1[t.chunk] == b1)) ready.push_back(i);
        }
        if (ready.empty()) return -1;
        const int i = ready[rng() % ready.size()];
        const AfMoeTicket t = run[i].t;
        run[i].has = false;
        if (t.matrix == 1) {
            int& owner = slot_owner[t.chunk % ring];
            CHECK(owner == t.chunk || owner < 0 || done2[owner] == b2, "slot of chunk %d overwritten by %d", owner, t.chunk);
            owner = t.chunk;
            ++done1[t.chunk];
        } else if (t.matrix == 2) {
            CHECK(slot_owner[t.chunk % ring] == t.chunk, "chunk %d reads the slot of %d", t.chunk, slot_owner[t.chunk % ring]);
            ++done2[t.chunk];
        }
        if (t.matrix != 0) ++finished;
        if (t.matrix == 0 || --run[i].left == 0) run.erase(run.begin() + i);
    }
}

int main() {
    std::mt19937 rng(5);
    const int shapes[][2] = {{14, 6}, {28, 12}, {1, 1}, {2, 1}, {1, 3}};
    for (const auto& s : shapes) {
        const int b1 = s[0], b2 = s[1];
        for (int chunks = 0; chunks <= 23; ++chunks) for (int ring = 1; ring <= 9; ++ring) for (int lag = 0; lag < ring; ++lag) {
            const int64_t total = static_cast<int64_t>(chunks) * (b1 + b2);
            std::vector<int64_t> last1(chunks, -1), last2(chunks, -1), first1(chunks, -1), first2(chunks, -1);
            std::vector<int> seen(static_cast<size_t>(total), 0);
            for (int64_t t = 0; t < total; ++t) {
                const AfMoeTicket k = af_moe_ticket(t, chunks, lag, b1, b2);
                const bool ok = (k.matrix == 1 || k.matrix == 2) && k.chunk >= 0 && k.chunk < chunks && k.blk >= 0 && k.blk < (k.matrix == 1 ? b1 : b2);
                CHECK(ok, "bad ticket %ld", static_cast<long>(t));
                if (!ok) continue;
                ++seen[k.chunk * (b1 + b2) + (k.matrix == 1 ? 0 : b1) + k.blk];
                auto& first = k.matrix == 1 ? first1 : first2;
                if (first[k.chunk] < 0) first[k.chunk] = t;
                (k.matrix == 1 ? last1 : last2)[k.chunk] = t;
            }
            for (int v : seen) CHECK(v == 1, "tile seen %d times", v);
            for (int c = 0; c < chunks; ++c) {
                CHECK(last1[c] < first2[c], "W2 of chunk %d before its W1", c);
                if (c >= ring) CHECK(last2[c - ring] < first1[c], "W1 of chunk %d before its slot is free", c);
            }
            for (int64_t t = total; t < total + 3; ++t) CHECK(af_moe_ticket(t, chunks, lag, b1, b2).matrix == 0, "ticket past the end");
            const int quota = 1 + static_cast<int>(rng() % 5), resident = 1 + static_cast<int>(rng() % 50);
            const int blocks = static_cast<int>((total + b1 + b2 + quota - 1) / quota);
            const long n = simulate(chunks, lag, ring, b1, b2, resident, quota, blocks, rng);
            CHECK(n == total, "C %d lag %d ring %d resident %d quota %d: %ld of %ld tiles", chunks, lag, ring, resident, quota, n, static_cast<long>(total));
        }
    }
    CHECK(simulate(20, 4, 4, 14, 6, 14, 1000000, 14, rng) == -1, "lag == ring must hang with 14 blocks");
    // largest launch: 8,192 chunks
    const AfMoeTicket e = af_moe_ticket(8192LL * 40 - 1, 8192, 63, 28, 12);
    CHECK(e.matrix == 2 && e.chunk == 8191 && e.blk == 11, "last ticket");
    std::printf("test_af_moe_chase: %s\n", g_bad ? "FAILED" : "ok");
    return g_bad ? 1 : 0;
}
