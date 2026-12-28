// Host tests of the command ring: order, wrap around, reading while it is written, the signal.
#include "af_knobs.h"
#include "af_op_ring.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace nc;

static int g_failed = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x); ++g_failed; } } while (0)

struct Line { unsigned long long seq, t; unsigned op; int a, b, c; bool end; };

static std::vector<Line> read_ring(const std::string& text, int& declared) {
    std::vector<Line> out;
    declared = -1;
    for (size_t at = 0; at < text.size();) {
        const size_t end = text.find('\n', at);
        const std::string s = text.substr(at, end - at);
        Line l{};
        int rank = 0;
        unsigned long long now = 0;
        if (std::sscanf(s.c_str(), "[af-ring] rank %d begin, %d records, now %llu", &rank, &declared, &now) == 3) {}
        else if (std::sscanf(s.c_str(), "[af-ring] %llu %llu op=%u a=%d b=%d c=%d", &l.seq, &l.t, &l.op, &l.a, &l.b, &l.c) == 6) out.push_back(l);
        else if (s.find(" end") != std::string::npos && std::sscanf(s.c_str(), "[af-ring] %llu %llu op=%u", &l.seq, &l.t, &l.op) == 3) { l.end = true; out.push_back(l); }
        at = end + 1;
    }
    return out;
}

int main() {
    int n = 0;
    af_ring_op(1, 2, 3, 4);                       // before the start: nothing is kept
    CHECK(read_ring(af_ring_text(), n).empty() && n == 0);
    af_ring_start(1);                             // knob is off
    af_ring_op(1, 2, 3, 4);
    CHECK(read_ring(af_ring_text(), n).empty());

    af_set(AfKnob::AF_OP_RING, 1);
    // stderr into a pipe, to see what the signal prints
    int fd[2];
    CHECK(pipe(fd) == 0);
    const int keep = dup(2);
    dup2(fd[1], 2);
    af_ring_start(1);
    af_ring_start(1);                             // twice is harmless

    af_ring_op_end();                             // nothing open yet
    af_ring_op(8, -1, 16384, 0);
    af_ring_op_end();
    af_ring_op_end();
    af_ring_op(80, 1, 2, 3);
    auto r = read_ring(af_ring_text(), n);
    CHECK(n == 3 && r.size() == 3);
    CHECK(r[0].seq == 1 && r[0].op == 8 && r[0].a == -1 && r[0].b == 16384 && !r[0].end);
    CHECK(r[1].seq == 1 && r[1].op == 8 && r[1].end && r[1].t >= r[0].t);
    CHECK(r[2].seq == 2 && r[2].op == 80 && !r[2].end);

    std::raise(SIGUSR2);
    std::string got;
    char buf[4096];
    while (got.find("[af-ring] rank 1 end") == std::string::npos) {
        const ssize_t k = read(fd[0], buf, sizeof(buf));
        if (k <= 0) break;
        got.append(buf, static_cast<size_t>(k));
    }
    CHECK(read_ring(got, n).size() == 3);
    dup2(keep, 2);

    // A reader during writes sees only whole records in order
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        for (int i = 0; !stop; ++i) { af_ring_op(static_cast<uint32_t>(i & 63), i, i ^ 0x5a5a, ~i); if (i % 200 == 0) std::this_thread::yield(); }
    });
    int reads = 0;
    for (; reads < 3000; ++reads) {
        const auto v = read_ring(af_ring_text(), n);
        for (size_t i = 0; i < v.size(); ++i) {
            if (v[i].seq <= 2) continue;
            if (v[i].b != (v[i].a ^ 0x5a5a) || v[i].c != ~v[i].a || v[i].op != static_cast<unsigned>(v[i].a & 63)) { CHECK(!"torn record"); break; }
            if (i > 0 && v[i].seq <= v[i - 1].seq) { CHECK(!"out of order"); break; }
        }
        if (g_failed) break;
    }
    stop = true;
    writer.join();
    CHECK(static_cast<int>(read_ring(af_ring_text(), n).size()) == AF_RING_RECORDS && n == AF_RING_RECORDS);
    std::printf("test_af_op_ring: %s\n", g_failed ? "FAILED" : "all passed");
    return g_failed ? 1 : 0;
}
