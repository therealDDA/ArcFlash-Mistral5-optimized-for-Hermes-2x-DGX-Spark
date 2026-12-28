// Host test for the staging rules of the upload ring. A small model of two GPU queues delays every copy as long as it can; each
// copy must still read the bytes that were staged for it.
#include "af_upload_cursor.h"

#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

constexpr int SEGS = 4;
constexpr size_t SEG = 1024;

struct Copy { size_t at, n; std::vector<uint8_t> want; };
struct Fence { int seg; long id; };
struct Item { bool is_fence; Copy c; Fence f; };

int main() {
    std::mt19937 rng(7);
    long total_waits = 0, copies = 0;
    for (int round = 0; round < 200; ++round) {
        UploadCursor<SEGS, SEG> cur;
        std::vector<uint8_t> staging(SEGS * SEG);
        std::deque<Item> q[2];
        long fence_no = 0, done_fence[SEGS] = {}, last_fence[SEGS] = {};
        int last_stream = 0;
        auto run_one = [&](int s) {
            Item it = q[s].front();
            q[s].pop_front();
            if (it.is_fence) { done_fence[it.f.seg] = it.f.id; return; }
            CHECK(std::memcmp(staging.data() + it.c.at, it.c.want.data(), it.c.n) == 0);
        };
        for (int i = 0; i < 300; ++i) {
            const int s = (rng() % 8 == 0) ? 1 : 0;
            const size_t n = (rng() % 20 == 0) ? 1 + rng() % (3 * SEG) : 1 + rng() % 200;
            std::vector<uint8_t> src(n);
            for (auto& b : src) b = static_cast<uint8_t>(rng());
            size_t covered = 0;
            cur.put(static_cast<uint64_t>(s) + 1, n,
                [&](int seg) { last_fence[seg] = ++fence_no; q[last_stream].push_back({true, {}, {seg, fence_no}}); },
                [&](int seg) {
                    if (done_fence[seg] >= last_fence[seg]) return;
                    ++total_waits;
                    for (int k = 0; k < 2 && done_fence[seg] < last_fence[seg]; ++k) {
                        while (!q[k].empty() && done_fence[seg] < last_fence[seg]) run_one(k);
                    }
                    CHECK(done_fence[seg] >= last_fence[seg]);
                },
                [&](size_t at, size_t from, size_t m) {
                    CHECK(at % 64 == 0 && at + m <= staging.size() && at / SEG == (at + m - 1) / SEG && from == covered);
                    std::memcpy(staging.data() + at, src.data() + from, m);
                    q[s].push_back({false, {at, m, std::vector<uint8_t>(src.begin() + from, src.begin() + from + m)}, {}});
                    covered += m;
                    last_stream = s;
                    ++copies;
                });
            CHECK(covered == n);
        }
        while (!q[0].empty()) run_one(0);
        while (!q[1].empty()) run_one(1);
    }
    CHECK(total_waits > 0);  // the scenario must wrap, otherwise it proves nothing
    std::printf("upload cursor: %ld copies, %ld waits\n", copies, total_waits);
    if (fails == 0) std::printf("test_af_upload_cursor: all checks passed\n");
    return fails ? 1 : 0;
}
