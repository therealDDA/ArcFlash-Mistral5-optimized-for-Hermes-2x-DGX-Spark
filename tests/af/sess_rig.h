#pragma once
// Two ranks of the session tier without an engine: a device made of host memory with streams that run late, a small pool with
// prefix entries, and the ordered command channel between the ranks. Used in one process and across two.

#include "af_session_tier.h"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace sesstest {

using namespace nc;

constexpr int P = 16;                // tokens per page
constexpr int PAGES = 64, ENTRIES = 6;

inline SessShape rig_shape(int rank, int world, uint64_t ssm = 9000) {
    SessShape s;
    s.rank = rank; s.world = world; s.split = world - 1; s.page_tokens = P; s.page_bytes = 5000;
    s.conv = 3000; s.ssm = ssm; s.hidden = 100;
    return s;
}

// Contents that rank `rank` computes for something named `seed`
inline void make_bytes(uint8_t* p, size_t n, uint64_t seed, int rank, int what) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(rank) * 77 + static_cast<uint64_t>(what) * 1000003 + 1;
    for (size_t i = 0; i < n; ++i) {
        if (i % 8 == 0) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; }
        p[i] = static_cast<uint8_t>(x >> (8 * (i % 8)));
    }
}

// Work runs in order on a thread of its own, after a delay
class Stream {
public:
    struct Event { std::mutex mu; std::condition_variable cv; uint64_t recorded = 0, done = 0; };
    Stream() : t_([this] { run(); }) {}
    ~Stream() { { std::lock_guard<std::mutex> lk(mu_); stop_ = true; } cv_.notify_all(); t_.join(); }
    void add(std::function<void()> f) { { std::lock_guard<std::mutex> lk(mu_); q_.push_back(std::move(f)); ++in_; } cv_.notify_all(); }
    void record(Event& e) {
        uint64_t n;
        { std::lock_guard<std::mutex> lk(e.mu); n = ++e.recorded; }
        add([&e, n] { { std::lock_guard<std::mutex> lk(e.mu); e.done = std::max(e.done, n); } e.cv.notify_all(); });
    }
    void wait_for(Event& e) {  // the most recent record at the time of the call, like cudaStreamWaitEvent
        uint64_t n;
        { std::lock_guard<std::mutex> lk(e.mu); n = e.recorded; }
        add([&e, n] { std::unique_lock<std::mutex> lk(e.mu); e.cv.wait(lk, [&] { return e.done >= n; }); });
    }
    static void host_wait(Event& e) {
        std::unique_lock<std::mutex> lk(e.mu);
        const uint64_t n = e.recorded;
        e.cv.wait(lk, [&] { return e.done >= n; });
    }
    void drain() { std::unique_lock<std::mutex> lk(mu_); idle_.wait(lk, [&] { return out_ == in_; }); }
    std::atomic<int> delay_us{0};
private:
    void run() {
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
                if (q_.empty()) return;
                f = std::move(q_.front());
                q_.pop_front();
            }
            if (const int d = delay_us) std::this_thread::sleep_for(std::chrono::microseconds(d));
            f();
            { std::lock_guard<std::mutex> lk(mu_); ++out_; }
            idle_.notify_all();
        }
    }
    std::mutex mu_;
    std::condition_variable cv_, idle_;
    std::deque<std::function<void()>> q_;
    uint64_t in_ = 0, out_ = 0;
    bool stop_ = false;
    std::thread t_;
};

class RigGpu : public TierGpu {
public:
    explicit RigGpu(const SessShape& s) : shape(s), pages(static_cast<size_t>(PAGES) * s.page_bytes), conv(ENTRIES * s.conv), ssm(ENTRIES * s.ssm), hidden(ENTRIES * s.hidden) {}
    ~RigGpu() override { main.drain(); lane[0].drain(); lane[1].drain(); std::free(host_); }
    SessShape shape;
    std::vector<uint8_t> pages, conv, ssm, hidden;
    Stream::Event ready[TIER_TICKETS], fences[2][TIER_BUFFERS], tail[2];
    Stream lane[2], main;  // destroyed first: main, then the lanes
    std::atomic<int> gathers{0}, scatters{0};
    bool ignore_ready = false;  // to show that the tests notice a missing wait
    std::atomic<bool> lost{false};
    bool sound() const override { return !lost; }

    uint8_t* page(uint32_t p) { return pages.data() + static_cast<size_t>(p) * shape.page_bytes; }
    uint8_t* section(int entry, int s, size_t& n) {
        auto& v = s == SEC_CONV ? conv : s == SEC_SSM ? ssm : hidden;
        n = v.size() / ENTRIES;
        return v.data() + static_cast<size_t>(entry) * n;
    }

    static inline int no_memory = -1;  // this rank gets none
    uint8_t* alloc_host(size_t n) override { void* p = nullptr; if (no_memory == shape.rank || posix_memalign(&p, SESS_BLOCK, n)) return nullptr; host_ = p; std::memset(p, 0xEE, n); return static_cast<uint8_t*>(p); }
    void mark(int t) override { main.record(ready[t]); }
    void join(Lane l) override { lane[l].record(tail[l]); main.wait_for(tail[l]); }
    void begin(Lane l, int t) override { if (!ignore_ready) lane[l].wait_for(ready[t]); }
    void gather(Lane l, const uint32_t* phys, int n, uint8_t* dst, size_t stride) override {
        ++gathers;
        std::vector<uint32_t> v(phys, phys + n);
        lane[l].add([this, v, dst, stride] { for (size_t i = 0; i < v.size(); ++i) std::memcpy(dst + i * stride, page(v[i]), shape.page_bytes); });
    }
    void scatter(Lane l, const uint8_t* src, size_t stride, const uint32_t* phys, int n) override {
        ++scatters;
        std::vector<uint32_t> v(phys, phys + n);
        lane[l].add([this, v, src, stride] { for (size_t i = 0; i < v.size(); ++i) std::memcpy(page(v[i]), src + i * stride, shape.page_bytes); });
    }
    void state(Lane l, int entry, SessSection s, uint64_t off, uint8_t* h, size_t n, bool to_host) override {
        size_t len;
        uint8_t* d = section(entry, s, len) + off;
        lane[l].add([=] { if (to_host) std::memcpy(h, d, n); else std::memcpy(d, h, n); });
    }
    void fence(Lane l, int b) override { lane[l].record(fences[l][b]); }
    void wait(Lane l, int b) override { Stream::host_wait(fences[l][b]); }
private:
    void* host_ = nullptr;
};

// What the ranks do in the order of the command channel
struct Cmd {
    enum Op : int { FILL, SAVE, PERSIST, RESTORE, CANCEL, CHECK, TRASH, SYNC, QUIT } op = SYNC;
    uint64_t job = 0;
    int entry = 0, len = 0;
    CkptRef ref;
    uint64_t seed = 0;
    std::vector<uint32_t> phys;
    std::vector<uint8_t>  skip;
    std::vector<uint64_t> seeds;
    std::vector<uint8_t> pack() const {
        ByteOut o;
        o.pod(static_cast<int>(op)); o.pod(job); o.pod(entry); o.pod(len); o.pod(ref.id); o.pod(ref.gen); o.pod(seed); o.vec(phys); o.vec(skip); o.vec(seeds);
        return o.b;
    }
    static Cmd unpack(const std::vector<uint8_t>& b) {
        ByteIn in(b.data(), b.size());
        Cmd c;
        c.op = static_cast<Op>(in.pod<int>()); c.job = in.pod<uint64_t>(); c.entry = in.pod<int>(); c.len = in.pod<int>();
        c.ref.id = in.pod<Key16>(); c.ref.gen = in.pod<uint64_t>(); c.seed = in.pod<uint64_t>();
        c.phys = in.vec<uint32_t>(); c.skip = in.vec<uint8_t>(); c.seeds = in.vec<uint64_t>();
        return c;
    }
};

class RigRank {
public:
    RigRank(TierConfig cfg, std::function<void()> wake) : gpu(cfg.shape), tier(cfg, gpu, std::move(wake)), rank(cfg.shape.rank) { tier.start(); }
    RigGpu gpu;
    SessionTier tier;
    int rank;
    std::atomic<int> errors{0};
    std::string first_error;

    // Device work of a command, and on rank 1 the tier's part of it
    void run(const Cmd& c) {
        auto shape = gpu.shape;
        const int r = rank;
        if (c.op == Cmd::PERSIST && r != 0) tier.follow_persist(c.job, c.entry, c.len, c.phys);
        if (c.op == Cmd::RESTORE && r != 0) tier.follow_restore(c.job, c.ref, c.entry, c.phys, c.skip);
        if (c.op == Cmd::CANCEL) tier.cancel(c.job);
        if (c.op == Cmd::SYNC) gpu.main.drain();
        if (c.op == Cmd::FILL) gpu.main.add([this, c, shape, r] { for (size_t i = 0; i < c.phys.size(); ++i) make_bytes(gpu.page(c.phys[i]), shape.page_bytes, c.seeds[i], r, 9); });
        if (c.op == Cmd::TRASH) gpu.main.add([this, c, shape] {
            for (uint32_t p : c.phys) std::memset(gpu.page(p), 0xDD, shape.page_bytes);
            if (c.entry >= 0) for (int s = SEC_CONV; s <= SEC_HIDDEN; ++s) { size_t n; uint8_t* d = gpu.section(c.entry, s, n); std::memset(d, 0xDD, n); }
        });
        if (c.op == Cmd::SAVE) gpu.main.add([this, c, r] { for (int s = SEC_CONV; s <= SEC_HIDDEN; ++s) { size_t n; uint8_t* d = gpu.section(c.entry, s, n); make_bytes(d, n, c.seed, r, s); } });
        if (c.op == Cmd::CHECK) gpu.main.add([this, c, shape, r] {
            std::vector<uint8_t> want;
            for (size_t i = 0; i < c.phys.size(); ++i) {
                want.resize(shape.page_bytes);
                make_bytes(want.data(), want.size(), c.seeds[i], r, 9);
                if (std::memcmp(want.data(), gpu.page(c.phys[i]), want.size()) != 0) wrong("page " + std::to_string(i) + " of " + std::to_string(c.phys.size()));
            }
            if (c.entry >= 0) for (int s = SEC_CONV; s <= SEC_HIDDEN; ++s) {
                size_t n;
                const uint8_t* d = gpu.section(c.entry, s, n);
                want.resize(n);
                make_bytes(want.data(), n, c.seed, r, s);
                if (std::memcmp(want.data(), d, n) != 0) wrong("state " + std::to_string(s));
            }
        });
    }
private:
    void wrong(const std::string& what) { if (errors++ == 0) first_error = "rank " + std::to_string(rank) + ": wrong bytes in " + what; }
};

} // namespace sesstest
