// Invariants for diagnostic code. No GPU or model needed.
#include "af_cycle_trace.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <random>
#include <set>
#include <string>

using namespace nc::afcycle;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static void reference() {
    std::mt19937 rng(7001);
    for (int n = 0; n < 2000; ++n) {
        int b = 1 + rng() % LANES;
        const int e = (n & 1) ? EXPERTS : 16;
        Lane lanes[LANES] = {};
        Layer x{};
        std::set<int> full, useful, prefix[DEPTH + 1];
        int hits[EXPERTS] = {};
        std::array<int, EXPERTS> id;
        for (int j = 0; j < e; ++j) id[j] = j;
        for (int j = 0; j < b; ++j) {
            Lane& l = lanes[j];
            l.proposed = std::min<int>(rng() % (DEPTH + 1), ROWS - x.rows - (b - j));
            l.accepted = rng() % (l.proposed + 1);
            for (int d = 0; d <= l.proposed; ++d) {
                std::shuffle(id.begin(), id.begin() + e, rng);
                for (int k = 0; k < TOP; ++k) {
                    x.ids[x.rows * TOP + k] = static_cast<uint16_t>(id[k]);
                    ++hits[id[k]];
                    full.insert(id[k]);
                    if (d <= l.accepted) useful.insert(id[k]);
                    for (int a = d; a <= DEPTH; ++a) prefix[a].insert(id[k]);
                }
                ++x.rows;
            }
        }
        Counts c;
        CHECK(count(x, lanes, b, x.rows, e, c));
        CHECK(int(full.size()) == c.unique);
        CHECK(int(useful.size()) == c.useful);
        int chunks = 0, seen = 0;
        for (int i = 0; i < e; ++i) chunks += hits[i] > 0 ? (x.rows > 16 ? 1 : (hits[i] + 7) / 8) : 0;
        CHECK(c.chunks == chunks);
        for (int d = 0; d <= DEPTH; ++d) {
            seen += c.added[d];
            CHECK(int(prefix[d].size()) == seen);
        }
        if (b >= 2 && b <= 4) {
            uint64_t first[SIGNATURES] = {};
            bool legal = true;
            for (int l = 0; l < b; ++l) legal &= lanes[l].proposed <= 4;
            CHECK(count(x, lanes, b, x.rows, e, c, first, 73) == legal);
            if (legal) {
                for (int nmask = 0; nmask < 8; ++nmask) {
                    std::set<int> expected;
                    int cap[4] = {}, row = 0;
                    for (int l = 0; l < b; ++l) {
                        cap[l] = rng() % (lanes[l].proposed + 1);
                        for (int d = 0; d <= cap[l]; ++d)
                            for (int k = 0; k < TOP; ++k) expected.insert(x.ids[(row+d)*TOP+k]);
                        row += lanes[l].proposed + 1;
                    }
                    uint64_t bytes = c.added[0] * 73;
                    for (int k = 1; k < SIGNATURES; ++k) if (first[k]) {
                        int sig = k;
                        for (int l = 0; l < b; ++l, sig /= 5)
                            if (sig % 5 && sig % 5 <= cap[l]) { bytes += first[k]; break; }
                    }
                    CHECK(bytes == expected.size() * 73 && first[0] == 0);
                }
            }
        }
        CHECK(!count(x, lanes, b, x.rows + 1, e, c));
        x.ids[1] = x.ids[0];
        CHECK(!count(x, lanes, b, x.rows, e, c));
        x.ids[1] = e;
        CHECK(!count(x, lanes, b, x.rows, e, c));
    }
}

static void frame() {
    Frame f{};
    Shape shape{};
    shape.blocks = 2;
    shape.experts = 512;
    shape.sparse[1] = true;
    for (int b = 0; b < 2; ++b) {
        shape.hidden[b] = 128 * (b + 1);
        shape.latent[b] = 1536;
        Layer& x = f.layer[b];
        x.rows = 3;
        f.route_rows[b] = 3;
        f.routed[b] = 44 + b * 10;
        f.split[b] = b;
        for (int i = 0; i < 30; ++i) x.ids[i] = b ? i % 10 : i;
        for (int i = 0; i < N_POINTS; ++i) x.t[i] = 41 + b * 10 + i;
    }
    f.layer[1].t[JOINED] = 53; // split path can reach JOINED before ROUTED
    f.wave[0] = {10, 12, 15, 2, {}};
    f.wave[0].lane[1] = {0.15f, 0.12f, -2.1203f, 2.54f};
    f.t[DRAFT_END] = 32;
    f.t[TRUNK] = 40;
    f.t[HEAD] = 65;
    f.t[VERIFY] = 70;
    f.t[END] = 80;
    Trace trace;
    CHECK(!trace.pending());
    CHECK(!trace.begin(1, 6));
    trace.setup(2, shape, &f, &f, nullptr);
    Step* s = trace.begin(2, 7);
    s->lane[0] = {91, 1, 0, 0, 'm', false, {0.5f}, 4, {0.7f}, 0, 1.0f, 0.01f};
    s->lane[1] = {84, 0, 0, 0, 'z', false, {}, 6, {}, 0, 1.0f, 0.01f};
    trace.finish(s, 3, 2, 0, 1000, 2000, 2050);
    CHECK(s->valid && s->detailed && s->host_us == 1000 && s->post_us == 50 && s->gap_us == -1);
    const int64_t unit = 128 * 1536 * 7 / 8;
    CHECK(s->stream_bytes == unit * 50 && s->useful_bytes == unit * 40 && s->added[1] == unit * 10);
    CHECK(s->blocks_ns[0] == 10 && s->blocks_ns[1] == 14);
    CHECK(s->exposed_ns[0] == 1 && s->join_tail_ns[1] == 1);
    CHECK(s->unsplit_join_ns[1] == 0);
    Step broken = *s;
    f.split[1] = 0;
    CHECK(!summarize(f, shape, broken, true));
    f.split[1] = 1;
    f.routed[1] = 43;
    CHECK(!summarize(f, shape, broken, false));
    f.routed[1] = 54;
    Timing slots[2]{};
    Trace peer;
    peer.setup(2, shape, &f, nullptr, slots);
    CHECK(!peer.begin(2, 7) && !trace.peer_slot(2, 7));
    CHECK((peer.peer_slot(2, 7) == slots));
    slots[0] = f;
    f.t[HEAD] = 20; // corrupt or stale timestamps
    Step invalid = *s;
    CHECK(!summarize(f, shape, invalid, false));
    Step* fallback = trace.begin(1, 0);
    fallback->lane[0] = {131, 2, 1, 7, 'c', true, {}, 1, {}, 1, 0.8f, 0.02f};
    trace.finish(fallback, 3, 1, 2, 2060, 2110, 2150);
    CHECK(!fallback->valid && fallback->gap_us == 10);
    CHECK(!trace.begin(9, 0));
    FILE* fp = std::tmpfile();
    if (!fp) { CHECK(false); return; }
    trace.flush(fp);
    peer.flush(fp);
    peer.flush(fp); // a fallback-only interval must advance its local batch id as well
    CHECK(!peer.pending());
    CHECK(!trace.pending());
    std::rewind(fp);
    char buf[4096] = {};
    size_t n = std::fread(buf, 1, sizeof(buf), fp);
    std::string log(buf, n);
    CHECK(log.find("prior=4/0.7/0/0/0/0,6/0/0/0/0/0") != std::string::npos);
    CHECK(log.find("first=1/1720320") != std::string::npos);
    CHECK(log.find("unused=1/0.15/0.12/-2.1203/2.54") != std::string::npos);
    CHECK(log.find("verify=1/0.8/0.02") != std::string::npos);
    CHECK(log.find("catch=2") != std::string::npos);
    CHECK(log.find("steps=2 dropped=1") != std::string::npos);
    CHECK(log.find("routes=30/30,10/10") != std::string::npos);
    CHECK(log.find("routed_ns=4/0,14/1") != std::string::npos);
    CHECK(log.find("i=0 f=1 b=2 r=3") != std::string::npos);
    CHECK(log.find("i=1 f=0 b=1") != std::string::npos);
    CHECK(log.find("[af-cycle-peer] id=1 f=1 b=2 r=3 graph=7 valid=1") != std::string::npos);
    CHECK(log.find("[af-cycle-peer-batch] v=2 id=2 steps=0 dropped=0 mode=2 fused=0") != std::string::npos);
    CHECK(log.find("graph=0 valid=0") != std::string::npos);
    CHECK(log.find("lanes=c/131/2/1/7/1") != std::string::npos);
    std::fclose(fp);
    for (int i = 0; i < CAPACITY; ++i) CHECK(trace.begin(1, 0) != nullptr);
    CHECK(!trace.begin(1, 0));
}

int main() {
    reference();
    frame();
    std::printf("cycle trace: %d failures, frame %zu B, host history %zu B\n", fails, sizeof(Frame), CAPACITY * sizeof(Step));
    return fails != 0;
}
