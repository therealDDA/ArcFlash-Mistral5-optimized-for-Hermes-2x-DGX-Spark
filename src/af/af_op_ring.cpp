#include "af_op_ring.h"

#include "af_knobs.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <sys/eventfd.h>
#include <thread>
#include <unistd.h>

namespace nc {
namespace {

constexpr uint32_t kEnd = 0x80000000u;

// One writer, one reader that may come at any time: `stamp` is 0 while the record is being written.
struct Record {
    std::atomic<uint64_t> stamp{0};          // number of the record + 1
    std::atomic<uint64_t> seq{0}, t_ns{0};
    std::atomic<uint32_t> op{0};
    std::atomic<int32_t>  a{0}, b{0}, c{0};
};
Record                g_ring[AF_RING_RECORDS];
std::atomic<uint64_t> g_written{0};
std::atomic<bool>     g_on{false};
uint64_t              g_seq = 0;             // the rest belongs to the writer
uint32_t              g_open_op = 0;
bool                  g_open = false;
int                   g_rank = 0;
int                   g_fd = -1;

uint64_t wall_ns() {
    timespec t{};
    clock_gettime(CLOCK_REALTIME, &t);
    return static_cast<uint64_t>(t.tv_sec) * 1000000000ull + static_cast<uint64_t>(t.tv_nsec);
}

void put(uint32_t op, int32_t a, int32_t b, int32_t c) {
    const uint64_t n = g_written.load(std::memory_order_relaxed);
    Record& r = g_ring[n % AF_RING_RECORDS];
    r.stamp.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    r.seq.store(g_seq, std::memory_order_relaxed);
    r.t_ns.store(wall_ns(), std::memory_order_relaxed);
    r.op.store(op, std::memory_order_relaxed);
    r.a.store(a, std::memory_order_relaxed);
    r.b.store(b, std::memory_order_relaxed);
    r.c.store(c, std::memory_order_relaxed);
    r.stamp.store(n + 1, std::memory_order_release);
    g_written.store(n + 1, std::memory_order_release);
}

extern "C" void af_ring_signal(int) {
    const int saved = errno;
    const uint64_t one = 1;
    const ssize_t r = write(g_fd, &one, sizeof(one));
    (void)r;
    errno = saved;
}

} // namespace

void af_ring_start(int rank) {
    if (af(AF_OP_RING) == 0 || g_on.load()) return;
    g_rank = rank;
    g_fd = eventfd(0, EFD_CLOEXEC);
    if (g_fd < 0) {
        std::perror("[af] AF_OP_RING");
        return;
    }
    std::thread([] {
        uint64_t v = 0;
        while (true) {
            if (read(g_fd, &v, sizeof(v)) != static_cast<ssize_t>(sizeof(v))) {
                if (errno == EINTR) continue;
                return;
            }
            const std::string text = af_ring_text();
            std::fwrite(text.data(), 1, text.size(), stderr);
            std::fflush(stderr);
        }
    }).detach();
    struct sigaction sa {};
    sa.sa_handler = af_ring_signal;
    sa.sa_flags = SA_RESTART;
    sigaction(SIGUSR2, &sa, nullptr);
    g_on.store(true);
}

void af_ring_op(uint32_t op, int32_t a, int32_t b, int32_t c) {
    if (!g_on.load(std::memory_order_relaxed)) return;
    ++g_seq;
    g_open_op = op;
    g_open = true;
    put(op, a, b, c);
}

void af_ring_op_end() {
    if (!g_on.load(std::memory_order_relaxed) || !g_open) return;
    g_open = false;
    put(g_open_op | kEnd, 0, 0, 0);
}

std::string af_ring_text() {
    const uint64_t last = g_written.load(std::memory_order_acquire);
    const uint64_t first = last > AF_RING_RECORDS ? last - AF_RING_RECORDS : 0;
    std::string body;
    int n = 0;
    char line[160];
    for (uint64_t i = first; i < last; ++i) {
        const Record& r = g_ring[i % AF_RING_RECORDS];
        if (r.stamp.load(std::memory_order_acquire) != i + 1) continue;
        const auto seq = static_cast<unsigned long long>(r.seq.load(std::memory_order_relaxed));
        const auto t = static_cast<unsigned long long>(r.t_ns.load(std::memory_order_relaxed));
        const uint32_t op = r.op.load(std::memory_order_relaxed);
        const int32_t a = r.a.load(std::memory_order_relaxed), b = r.b.load(std::memory_order_relaxed), c = r.c.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (r.stamp.load(std::memory_order_relaxed) != i + 1) continue;       // overwritten in the meantime
        if (op & kEnd) std::snprintf(line, sizeof(line), "[af-ring] %llu %llu op=%u end\n", seq, t, op & ~kEnd);
        else std::snprintf(line, sizeof(line), "[af-ring] %llu %llu op=%u a=%d b=%d c=%d\n", seq, t, op, a, b, c);
        body += line;
        ++n;
    }
    std::snprintf(line, sizeof(line), "[af-ring] rank %d begin, %d records, now %llu\n", g_rank, n, static_cast<unsigned long long>(wall_ns()));
    std::string out = line + body;
    std::snprintf(line, sizeof(line), "[af-ring] rank %d end\n", g_rank);
    return out + line;
}

} // namespace nc
