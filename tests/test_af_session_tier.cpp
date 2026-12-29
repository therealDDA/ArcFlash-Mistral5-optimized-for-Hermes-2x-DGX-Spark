// The session tier with two ranks: byte equality after a restore, on a device whose work runs late, under cancels, damaged and
// missing files, a full disk, eviction, a lost connection, power loss at every step, and SIGKILL of either process at every step.
#include "af_crc32c.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <random>
#include <set>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define private public  // one test ends the pause after a failure
#include "af_session_tier.h"
#undef private
#include "af/sess_rig.h"
#include "af/sess_testfs.h"

using namespace nc;
using namespace sesstest;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d %s  ", __FILE__, __LINE__, #c); std::printf(" " __VA_ARGS__); std::printf("\n"); std::fflush(stdout); if (++fails > 20) std::_Exit(1); } } while (0)
// What the rest of a test cannot do without, for example an entry: a failure must not end in a crash that hides it
#define NEED(c) do { CHECK(c); if (!(c)) return; } while (0)

static int listen_local(int& port) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0 || listen(fd, 8) != 0) std::abort();
    socklen_t n = sizeof(a);
    getsockname(fd, reinterpret_cast<sockaddr*>(&a), &n);
    port = ntohs(a.sin_port);
    return fd;
}

static TierConfig config(int rank, int world, const std::string& dir, SessFs* fs, int fd, int port) {
    TierConfig c;
    c.dir = dir;
    c.shape = rig_shape(rank, world);
    c.page_capacity = PAGES;
    c.budget = 1ull << 40;
    c.lanes = 3;
    c.staging = 32u << 20;
    c.listen_fd = fd;
    c.host = "127.0.0.1";
    c.port = port;
    c.connect_ms = 10000;
    c.fs = fs;
    c.identity = [rank](std::string& common, std::string& own) { common = "P=16\n"; own = "rank " + std::to_string(rank); return std::string(); };
    return c;
}

// The scheduler's side of the rig: a pool, entries, and what must be in them
class Driver {
public:
    struct Entry { std::vector<int32_t> t; std::vector<uint32_t> pages; std::vector<uint64_t> seeds; uint64_t state = 0; uint64_t job = 0; bool loading = false; };
    struct Known { std::vector<int32_t> t; std::vector<uint64_t> seeds; uint64_t state; };

    Driver(TierConfig c, std::function<void(const Cmd&)> to_peer) : peer(std::move(to_peer)), entries(ENTRIES), refs(PAGES, 0), uid(PAGES, 0) {
        me = std::make_unique<RigRank>(c, [this] {
            std::function<void()> f;
            { std::lock_guard<std::mutex> lk(mu); f = on_event; }
            if (f) f();
            { std::lock_guard<std::mutex> lk(mu); woken = true; }
            cv.notify_all();
        });
        for (int i = PAGES; i-- > 0;) free_pages.push_back(static_cast<uint32_t>(i));
    }
    ~Driver() { me.reset(); }  // its threads use what is declared below
    std::unique_ptr<RigRank> me;
    std::function<void(const Cmd&)> peer;
    std::vector<Entry> entries;
    std::vector<uint32_t> refs, free_pages;
    std::vector<uint64_t> uid;
    uint64_t next_uid = 0;
    bool exact = true;  // page contents differ from one computation to the next, as low order bits do
    std::map<Key16, Known> stored;     // STORED events, by checkpoint id
    std::map<uint64_t, Known> writing;
    std::map<uint64_t, int> restoring;
    int n_stored = 0, n_not_stored = 0, n_restored = 0, n_failed = 0, off = 0;
    std::mutex mu;
    std::condition_variable cv;
    bool woken = false;

    void both(const Cmd& c) { me->run(c); if (peer) peer(c); }
    bool wait_ready(int ms = 10000) { return wait([&] { return me->tier.ready() || off; }, ms) && !off; }
    bool wait(std::function<bool()> done, int ms = 20000) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
        for (;;) {
            events();
            if (done()) return true;
            std::unique_lock<std::mutex> lk(mu);
            if (!cv.wait_until(lk, std::min(end, std::chrono::steady_clock::now() + std::chrono::milliseconds(20)), [&] { return woken; }) && std::chrono::steady_clock::now() > end) return false;
            woken = false;
        }
    }
    // A read posts its last event before it is gone, a write after that
    bool settle() { const bool ok = wait([&] { return (me->tier.idle() && writing.empty()) || off; }); events(); return ok; }
    std::function<void()> on_event;  // on the thread that posts it

    void events() {
        for (const TierEvent& e : me->tier.poll()) {
            if (e.type == TierEvent::OFF) { ++off; for (int i = 0; i < ENTRIES; ++i) if (entries[i].job) abandon(i); }
            for (int i = 0; i < ENTRIES; ++i) {
                Entry& x = entries[i];
                if (x.job == 0 || x.job != e.job) continue;
                if (e.type == TierEvent::COPIED && !x.loading) x.job = 0;
                if (e.type == TierEvent::NOT_RESTORED) { x.job = 0; ++n_failed; clear(i, true); }
                if (e.type == TierEvent::RESTORED) {
                    x.job = 0;
                    x.loading = false;
                    ++n_restored;
                    CHECK(e.data && e.data->tokens == x.t);
                    check(i);
                }
            }
            const auto w = writing.find(e.job);
            if (w != writing.end() && (e.type == TierEvent::STORED || e.type == TierEvent::NOT_STORED)) {
                if (e.type == TierEvent::STORED) { ++n_stored; if (e.err == TierErr::NONE) stored[id_of(w->second.t)] = w->second; }
                else ++n_not_stored;
                writing.erase(w);
            }
        }
    }
    static Key16 id_of(const std::vector<int32_t>& t) {
        std::vector<Key16> k;
        extend_page_keys(t.data(), static_cast<int>(t.size()), {}, P, k);
        return checkpoint_key(t.data(), static_cast<int>(t.size()), {}, P, k);
    }
    uint64_t seed_of(const Key16& k) { return k.a ^ (exact ? ++next_uid * 0x1000193 : 0); }
    void check(int i) {
        if (i < 0) return;
        Cmd c;
        c.op = Cmd::CHECK; c.entry = i; c.phys = entries[i].pages; c.seeds = entries[i].seeds; c.seed = entries[i].state;
        both(c);
    }
    bool room(int n) {
        for (int i = 0; i < ENTRIES && static_cast<int>(free_pages.size()) < n; ++i) if (!entries[i].t.empty() && entries[i].job == 0) clear(i, true);
        return static_cast<int>(free_pages.size()) >= n;
    }
    uint32_t page() { const uint32_t p = free_pages.back(); free_pages.pop_back(); refs[p] = 1; uid[p] = ++next_uid; return p; }
    int free_entry() {
        for (int i = 0; i < ENTRIES; ++i) if (entries[i].t.empty()) return i;
        for (int k = 0; k < ENTRIES; ++k) { const int i = turn++ % ENTRIES; if (entries[i].job == 0) { clear(i, true); return i; } }
        return -1;
    }
    // Pages without a user get other contents at once, on both ranks
    void clear(int i, bool trash) {
        if (i < 0) return;
        Entry& x = entries[i];
        Cmd c;
        c.op = Cmd::TRASH; c.entry = i;
        for (uint32_t p : x.pages) if (--refs[p] == 0) { free_pages.push_back(p); c.phys.push_back(p); }
        if (trash) both(c);
        x = Entry{};
    }
    void abandon(int i) {
        if (i < 0) return;
        Entry& x = entries[i];
        if (x.job == 0) return;
        Cmd c;
        c.op = Cmd::CANCEL; c.job = x.job;
        both(c);
        x.job = 0;
        if (x.loading) clear(i, true);
    }
    // Computes a prefix, on top of entry `base` if it can, and publishes it
    int compute(const std::vector<int32_t>& t, int base = -1) {
        const int n = sealed_pages(static_cast<int>(t.size()), P);
        const int e = [&] { if (base >= 0) entries[base].job += 1ull << 40; const int f = free_entry(); if (base >= 0) entries[base].job -= 1ull << 40; return f; }();
        if (e < 0) return -1;
        Entry x;
        if (base >= 0) for (int i = 0; i < sealed_pages(static_cast<int>(entries[base].t.size()), P); ++i) { x.pages.push_back(entries[base].pages[i]); x.seeds.push_back(entries[base].seeds[i]); ++refs[x.pages.back()]; }
        const int fresh = n + 1 - static_cast<int>(x.pages.size());
        if (!room(fresh)) { for (uint32_t p : x.pages) if (--refs[p] == 0) free_pages.push_back(p); return -1; }
        std::vector<Key16> keys;
        extend_page_keys(t.data(), static_cast<int>(t.size()), {}, P, keys);
        Cmd c;
        c.op = Cmd::FILL;
        for (int i = static_cast<int>(x.pages.size()); i <= n; ++i) {
            x.pages.push_back(page());
            x.seeds.push_back(seed_of(i < n ? keys[i] : id_of(t)));
            c.phys.push_back(x.pages.back());
            c.seeds.push_back(x.seeds.back());
        }
        both(c);
        x.t = t;
        x.state = seed_of(id_of(t)) ^ 5;
        entries[e] = x;
        Cmd s;
        s.op = Cmd::SAVE; s.entry = e; s.seed = x.state;
        both(s);
        return e;
    }
    bool persist(int i, int kind = 5) {
        if (i < 0) return false;
        Entry& x = entries[i];
        SessionTier::Persist p;
        p.entry = i; p.tokens = x.t; p.kind = static_cast<uint8_t>(kind); p.mtp_valid = 1; p.phys = x.pages;
        for (uint32_t q : x.pages) p.uids.push_back(uid[q]);
        const uint64_t j = me->tier.persist(std::move(p));
        if (j == 0) return false;
        x.job = j;
        writing[j] = {x.t, x.seeds, x.state};
        Cmd c;
        c.op = Cmd::PERSIST; c.job = j; c.entry = i; c.len = static_cast<int>(x.t.size()); c.phys = x.pages;
        if (peer) peer(c);
        return true;
    }
    // Starts to read the longest stored prefix of `t`. Returns its entry, -1 if there is none, -2 if there is no room
    int restore(const std::vector<int32_t>& t, int over = 0) {
        std::vector<Key16> keys;
        extend_page_keys(t.data(), static_cast<int>(t.size()), {}, P, keys);
        SessionTier::Hit h;
        if (!me->tier.find(keys, t.data(), static_cast<int>(t.size()), {}, over, h)) return -1;
        if (!me->tier.can_restore()) return -2;
        const int e = free_entry();
        if (e < 0) return -2;
        Entry x;
        x.t.assign(t.begin(), t.begin() + h.len);
        auto known = stored.find(h.ref.id);
        if (known == stored.end()) for (const auto& w : writing) if (id_of(w.second.t) == h.ref.id) known = stored.emplace(h.ref.id, w.second).first;  // its event is on the way
        CHECK(known != stored.end() || !exact);
        if (known != stored.end()) { x.seeds = known->second.seeds; x.state = known->second.state; CHECK(known->second.t == x.t); }
        else {
            for (int i = 0; i < sealed_pages(h.len, P); ++i) x.seeds.push_back(keys[i].a);
            x.seeds.push_back(h.ref.id.a);
            x.state = h.ref.id.a ^ 5;
        }
        const std::vector<int64_t> have = me->tier.resident(h.ref, uid, refs);
        const int n = sealed_pages(h.len, P);
        if (static_cast<int>(have.size()) != n) return -2;
        std::vector<uint8_t> skip(n + 1, 0);
        int need = 1;
        for (int i = 0; i < n; ++i) { if (have[i] >= 0) { ++refs[have[i]]; skip[i] = 1; } else ++need; }
        if (!room(need)) { for (int i = 0; i < n; ++i) if (have[i] >= 0 && --refs[have[i]] == 0) free_pages.push_back(static_cast<uint32_t>(have[i])); return -2; }
        std::vector<uint64_t> uids;
        for (int i = 0; i <= n; ++i) { x.pages.push_back(skip[i] ? static_cast<uint32_t>(have[i]) : page()); uids.push_back(uid[x.pages.back()]); }
        shared += n + 1 - need;
        x.loading = true;
        x.job = me->tier.restore(h.ref, e, x.pages, skip, uids);
        entries[e] = x;
        if (x.job == 0) { clear(e, false); return -2; }
        Cmd c;
        c.op = Cmd::RESTORE; c.job = x.job; c.ref = h.ref; c.entry = e; c.phys = x.pages; c.skip = skip;
        if (peer) peer(c);
        return e;
    }
    int turn = 0, shared = 0;
};

// Rank 1 on a thread, fed through a queue, which stands for the command channel
class Follower {
public:
    explicit Follower(TierConfig c) : r(c, nullptr), t([this] { run(); }) {}
    ~Follower() { quit(); }
    void quit() { if (t.joinable()) { Cmd c; c.op = Cmd::QUIT; push(c); t.join(); } }
    void push(const Cmd& c) { { std::lock_guard<std::mutex> lk(mu); q.push_back(c); } cv.notify_all(); }
    void drain() { std::unique_lock<std::mutex> lk(mu); idle.wait(lk, [&] { return q.empty() && !busy; }); }
    RigRank r;
    std::atomic<int> delay_us{0};
private:
    void run() {
        for (;;) {
            Cmd c;
            { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return !q.empty(); }); c = q.front(); q.pop_front(); busy = true; }
            if (delay_us) std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
            if (c.op != Cmd::QUIT) r.run(c);
            { std::lock_guard<std::mutex> lk(mu); busy = false; }
            idle.notify_all();
            if (c.op == Cmd::QUIT) return;
        }
    }
    std::mutex mu;
    std::condition_variable cv, idle;
    std::deque<Cmd> q;
    bool busy = false;
    std::thread t;
};

struct Pair {
    std::unique_ptr<MemFs> fs[2];
    std::unique_ptr<Follower> f;
    std::unique_ptr<Driver> d;
    int fd = -1, world;
    std::function<void(TierConfig&)> tweak;
    explicit Pair(int w = 2) : world(w) { for (auto& x : fs) { x = std::make_unique<MemFs>(); x->mkdir("/s"); } }
    ~Pair() { stop(); }
    void start() {
        stop();
        int port = 0;
        if (world > 1) fd = listen_local(port);
        TierConfig a = config(0, world, "/s", fs[0].get(), fd, port), b = config(1, world, "/s", fs[1].get(), -1, port);
        if (tweak) { tweak(a); tweak(b); }
        if (world > 1) f = std::make_unique<Follower>(b);
        d = std::make_unique<Driver>(a, world > 1 ? std::function<void(const Cmd&)>([this](const Cmd& c) { f->push(c); }) : nullptr);
    }
    // Everything queued has run and no byte was wrong
    void verify() {
        if (f) f->drain();
        d->me->gpu.main.drain();
        if (f) f->r.gpu.main.drain();
        for (RigRank* r : {d->me.get(), f ? &f->r : nullptr}) {
            if (r == nullptr) continue;
            if (r->errors) std::printf("%s (%d errors)\n", r->first_error.c_str(), r->errors.load());
            CHECK(r->errors == 0);
        }
    }
    void stop() { if (d) d->me->tier.stop(); if (f) { f->quit(); f->r.tier.stop(); } d.reset(); f.reset(); if (fd >= 0) close(fd); fd = -1; }
    void restart() {
        auto known = d->stored;
        stop();
        start();
        d->stored = known;
        CHECK(d->wait_ready());
    }
    // Both ranks have this many files, in a moment: rank 1 hears about deletions last
    bool tidy(int want) { return d->wait([&] { return files(0) == want && (world < 2 || files(1) == want); }, 2000); }
    int files(int rank) { int n = 0; for (const auto& x : fs[rank]->files()) n += x.find("/seg/") != std::string::npos || x.find("/ckpt/") != std::string::npos || x.find("/tmp/") != std::string::npos; return n; }
};

static std::vector<int32_t> prompt(unsigned seed, int len) {
    std::mt19937 rng(seed);
    std::vector<int32_t> t;
    for (int i = 0; i < len; ++i) t.push_back(static_cast<int32_t>(rng() % 9999));
    return t;
}
static std::vector<int32_t> plus(std::vector<int32_t> t, unsigned seed, int n) { const auto m = prompt(seed, n); t.insert(t.end(), m.begin(), m.end()); return t; }

static void basic(int world) {
    Pair p(world);
    p.start();
    CHECK(p.d->wait_ready());
    p.d->me->gpu.main.delay_us = 2000;
    if (p.f) p.f->r.gpu.main.delay_us = 4000;
    const auto a = prompt(1, 100), b = plus(a, 2, 60), c = prompt(3, 40);
    const int ea = p.d->compute(a);
    CHECK(p.d->persist(ea));
    const int eb = p.d->compute(b, ea);
    CHECK(p.d->persist(eb));
    CHECK(p.d->persist(p.d->compute(c)));
    CHECK(p.d->settle());
    CHECK(p.d->n_stored == 3);
    TierStats s = p.d->me->tier.stats();
    CHECK(s.checkpoints == 3 && s.segments == 3);          // b shares the pages of a
    CHECK(p.tidy(6));
    CHECK(p.d->persist(ea) && p.d->settle() && p.d->me->tier.stats().writes == 3);  // already there

    // From RAM pages that are still there
    p.d->clear(ea, true);
    const int back = p.d->restore(plus(a, 9, 5));
    CHECK(back >= 0 && p.d->shared == 6);
    CHECK(p.d->settle() && p.d->n_restored == 1);
    p.verify();
    // After everything is gone
    for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
    CHECK(p.d->restore(plus(b, 7, 30)) >= 0 && p.d->settle() && p.d->n_restored == 2);
    // The restored pages are known, so a longer turn stores only what is new
    const int e = [&] { for (int i = 0; i < ENTRIES; ++i) if (p.d->entries[i].t == b) return i; return -1; }();
    CHECK(e >= 0);
    CHECK(p.d->persist(p.d->compute(plus(b, 11, 40), e)) && p.d->settle());
    CHECK(p.d->me->tier.stats().segments == 4);
    p.verify();
    // After a restart, and a prompt that differs in the last token finds nothing or something shorter
    p.restart();
    auto near = b;
    near.back() ^= 1;
    CHECK(p.d->restore(near) >= 0 && p.d->settle());
    CHECK(p.d->n_restored == 1);
    auto other = a;
    other[0] ^= 1;
    CHECK(p.d->restore(other) == -1);
    p.verify();
    CHECK(p.d->me->tier.stats().checkpoints == 4);
}

// The scheduler may look at the tier once after the last event of a write and then sleep. It has to see that the next write can begin.
static void next_write() {
    for (int world = 1; world <= 2; ++world) {
        Pair p(world);
        p.tweak = [](TierConfig& c) { c.max_writes = 1; };
        p.start();
        CHECK(p.d->wait_ready());
        std::atomic<int> ends{0}, busy{0};
        SessionTier& t = p.d->me->tier;
        const std::function<void()> look = [&] {
            { std::lock_guard<std::mutex> lk(t.event_mu_); if (t.events_.empty() || t.events_.back().type != TierEvent::STORED) return; }
            ++ends;
            if (!t.can_persist()) ++busy;
        };
        { std::lock_guard<std::mutex> lk(p.d->mu); p.d->on_event = look; }
        for (int i = 0; i < 3; ++i) {
            const int e = p.d->compute(prompt(40 + i, 100));
            CHECK(p.d->persist(e));
            for (int k = 0; k < 20000 && ends <= i; ++k) usleep(500);  // without looking at the events, so that the last one stays
            CHECK(p.d->settle());
        }
        p.verify();
        CHECK(ends == 3 && busy == 0, "%d of %d writes ended without room for the next one", busy.load(), ends.load());
    }
}

// Two prefixes with the same beginning are read at the same time, and the first read is given up. The second must not count on its pages.
static void two_reads() {
    for (int world = 1; world <= 2; ++world) {
        Pair p(world);
        p.start();
        CHECK(p.d->wait_ready());
        const auto a = prompt(1, 100), b = plus(a, 2, 60);
        const int ea = p.d->compute(a);
        CHECK(p.d->persist(ea) && p.d->settle());
        CHECK(p.d->persist(p.d->compute(b, ea)) && p.d->settle());
        for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
        p.d->me->gpu.lane[TierGpu::READ].delay_us = 20000;
        const int before = p.d->shared, first = p.d->restore(a), second = p.d->restore(b);
        CHECK(first >= 0 && second >= 0 && p.d->shared == before, "%d pages are shared before they were read", p.d->shared - before);
        p.d->abandon(first);
        CHECK(p.d->settle() && p.d->n_restored == 1);
        p.verify();
    }
}

// Rank 1 copies late: the pages belong to the job until both ranks are through with them
static void late_rank() {
    for (int slow = 0; slow < 2; ++slow) {
        Pair p;
        p.start();
        CHECK(p.d->wait_ready());
        auto& g = slow ? p.f->r.gpu : p.d->me->gpu;
        g.lane[TierGpu::WRITE].delay_us = 20000;
        const auto a = prompt(1, 100);
        const int e = p.d->compute(a);
        NEED(e >= 0);
        CHECK(p.d->persist(e));
        CHECK(p.d->wait([&] { return p.d->entries[e].job == 0; }));
        p.d->clear(e, true);
        CHECK(p.d->settle() && p.d->n_stored == 1);
        CHECK(p.d->restore(a) >= 0 && p.d->settle() && p.d->n_restored == 1);
        p.verify();
    }
}

// The same text in the same page, but computed again. Low order bits can differ, so it is not the page that is stored.
static void recomputed() {
    Pair p;
    p.start();
    CHECK(p.d->wait_ready());
    const auto a = prompt(1, 100), b = plus(a, 2, 5);
    CHECK(p.d->persist(p.d->compute(a)) && p.d->settle());
    const std::vector<uint32_t> where = p.d->entries[0].pages;
    p.d->clear(0, true);
    p.d->clear(p.d->compute(prompt(2, 100)), true);  // the free list is a stack
    const int e = p.d->compute(b);
    NEED(e >= 0);
    CHECK(p.d->entries[e].pages == where);
    CHECK(p.d->persist(e) && p.d->settle());
    CHECK(p.d->me->tier.stats().segments == 2);
    for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
    CHECK(p.d->restore(b) >= 0 && p.d->settle());
    CHECK(p.d->restore(a) >= 0 && p.d->settle() && p.d->n_restored == 2 && p.d->shared == 0);
    p.verify();
}

// One conversation that fills the budget by itself. Its old turns go, and the pages they share with the new one stay.
static void one_long_session(int turns, uint64_t budget) {
    Pair p;
    p.tweak = [budget](TierConfig& c) { c.budget = budget; };
    p.start();
    CHECK(p.d->wait_ready());
    auto t = prompt(1, 200);
    int e = p.d->compute(t);
    for (int turn = 0; turn < turns; ++turn) {
        CHECK(p.d->persist(e) && p.d->settle());
        t = plus(t, 100 + turn, 20);
        const int next = p.d->compute(t, e);
        p.d->clear(e, true);
        e = next;
    }
    CHECK(p.d->n_stored == turns && p.d->n_not_stored == 0);
    const auto s = p.d->me->tier.stats();
    CHECK(s.evicted > 5 && s.bytes <= budget && p.tidy(static_cast<int>(s.checkpoints + s.segments)));
    for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
    CHECK(p.d->restore(t) >= 0 && p.d->settle() && p.d->n_restored == 1);
    p.verify();
}

// Damages the contents of a file. It may have been damaged before: then it can be too short, and its header can say anything.
static bool damage(std::vector<uint8_t>& d, bool seg, int how, std::mt19937& rng) {
    if (how == 1) { d.resize(d.size() / 2); return true; }
    // One bit of the header, or of the data. Padding does not count.
    uint64_t at = rng() % SESS_BLOCK;
    if (how == 3 && seg) {
        at = SESS_BLOCK + rng() % 5000;
    } else if (how == 3) {
        CkptHeader h;
        if (d.size() < sizeof(h)) return false;
        std::memcpy(&h, d.data(), sizeof(h));
        const auto sec = h.sec[SEC_REFS + rng() % 5];
        if (sec.len == 0) return false;
        at = sec.off + rng() % sec.len;
    }
    if (at >= d.size()) return false;
    d[at] ^= static_cast<uint8_t>(1u << (rng() % 8));
    return true;
}
static std::vector<std::string> files_of(const MemFs& fs, const std::string& kind) {
    std::vector<std::string> v;
    for (const auto& f : fs.files()) if (f.find(kind) != std::string::npos) v.push_back(f);
    return v;
}
// Rank 0 has settled when it has told rank 1 what to delete, and rank 1 does that on a thread of its own. So a file that was listed can be
// gone a moment later. Then it is another one's turn.
static bool damage(MemFs& fs, const std::string& kind, int how, std::mt19937& rng) {
    for (;;) {
        const std::vector<std::string> v = files_of(fs, kind);
        if (v.empty()) return false;
        const std::string f = v[rng() % v.size()];
        bool done = true;
        if (how == 0 ? fs.remove(f) : fs.edit(f, [&](std::vector<uint8_t>& d) { done = damage(d, f.find("/seg/") != std::string::npos, how, rng); })) return done;
    }
}

// One rank cannot read its part. The answer has to be the same on both, whichever rank it is.
static void asymmetric() {
    std::mt19937 rng(5);
    for (int rank = 0; rank < 2; ++rank) {
        for (const char* kind : {"/seg/", "/ckpt/"}) {
            for (int how = 0; how < 4; ++how) {
                Pair p;
                p.start();
                CHECK(p.d->wait_ready());
                const auto a = prompt(1, 100);
                CHECK(p.d->persist(p.d->compute(a)) && p.d->settle());
                for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
                CHECK(damage(*p.fs[rank], kind, how, rng));
                CHECK(p.d->restore(a) >= 0);
                CHECK(p.d->settle());
                CHECK(p.d->n_failed == 1 && p.d->n_restored == 0);
                CHECK(p.d->restore(a) == -1);                      // it is not offered again
                CHECK(p.d->free_pages.size() == PAGES);
                CHECK(p.tidy(0));  // and deleted on both ranks
                CHECK(p.d->persist(p.d->compute(a)) && p.d->settle() && p.d->n_stored == 2);  // it can be stored again
                for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
                CHECK(p.d->restore(a) >= 0 && p.d->settle() && p.d->n_restored == 1);
                p.verify();
            }
        }
        // An error that passes does not delete anything
        Pair p;
        p.start();
        CHECK(p.d->wait_ready());
        const auto a = prompt(1, 100);
        CHECK(p.d->persist(p.d->compute(a)) && p.d->settle());
        for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
        std::atomic<int> n{0};
        p.fs[rank]->fault = [&](const std::string& op, const std::string&) { return op == "read" && ++n == 4 ? ENOMEM : 0; };
        CHECK(p.d->restore(a) >= 0 && p.d->settle() && p.d->n_failed == 1);
        CHECK(p.d->restore(a) >= 0 && p.d->settle() && p.d->n_restored == 1);
        p.verify();
    }
}

// One rank has lost the other: its GPU went on with garbage. Nothing that was copied after that may be named on either rank.
static void lost_peer() {
    for (int rank = 0; rank < 2; ++rank) {
        Pair p;
        p.start();
        CHECK(p.d->wait_ready());
        const auto a = prompt(1, 100), b = prompt(2, 100);
        CHECK(p.d->persist(p.d->compute(a)) && p.d->settle() && p.d->n_stored == 1);
        const int before = p.files(0);
        (rank ? p.f->r : *p.d->me).gpu.lost = true;
        CHECK(p.d->persist(p.d->compute(b)) && p.d->settle() && p.d->n_stored == 1 && p.d->n_not_stored == 1);
        CHECK(p.tidy(before));
        p.verify();
        p.restart();
        CHECK(p.d->restore(b) == -1 && p.d->restore(a) >= 0 && p.d->settle() && p.d->n_restored == 1);
        p.verify();
    }
}

static void full_disk() {
    for (int rank = 0; rank < 2; ++rank) {
        for (uint64_t room : {0ull, 4000ull, 30000ull, 60000ull, 70000ull}) {
            Pair p;
            p.tweak = [](TierConfig& c) { c.floor = 8192; };  // the manifest needs a little
            p.start();
            CHECK(p.d->wait_ready());
            const auto a = prompt(1, 100);
            CHECK(p.d->persist(p.d->compute(a)) && p.d->settle());
            p.fs[rank]->capacity = p.fs[rank]->used() + room;
            const auto b = prompt(2, 100);
            CHECK(p.d->persist(p.d->compute(b)) && p.d->settle());
            CHECK(p.d->off == 0);
            // Either the old one had to go for the new one, or the new one was not stored. Nothing half written stays.
            const auto s = p.d->me->tier.stats();
            CHECK(p.tidy(static_cast<int>(s.checkpoints + s.segments)));
            CHECK(s.checkpoints == 1);
            for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
            CHECK((p.d->restore(a) >= 0) != (p.d->restore(b) >= 0));
            CHECK(p.d->settle() && p.d->n_restored == 1);
            p.verify();
        }
        // The space runs out while files are being written, which the plan cannot foresee
        for (const char* op : {"reserve", "write", "sync", "rename", "second rename"}) {
            Pair p;
            p.start();
            CHECK(p.d->wait_ready());
            const auto a = prompt(1, 100);
            CHECK(p.d->persist(p.d->compute(a)) && p.d->settle());
            std::atomic<int> n{0};
            p.fs[rank]->fault = [op = std::string(op), &n](const std::string& o, const std::string& path) {
                if (path.find("MANIFEST") != std::string::npos) return 0;
                return o == op || (op == "second rename" && o == "rename" && ++n == 2) ? ENOSPC : 0;
            };
            CHECK(p.d->persist(p.d->compute(prompt(2, 100))) && p.d->settle());
            CHECK(p.d->n_not_stored == 1 && p.d->off == 0 && !p.d->me->tier.can_persist());  // it waits before the next attempt
            CHECK(p.tidy(2));
            p.fs[rank]->fault = nullptr;
            for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
            CHECK(p.d->restore(a) >= 0 && p.d->settle() && p.d->n_restored == 1);
            p.verify();
        }
        // Without a manifest nothing can be stored safely, so the tier ends and leaves the engine alone
        Pair p;
        p.start();
        CHECK(p.d->wait_ready());
        p.fs[rank]->fault = [](const std::string& o, const std::string& path) { return o == "sync" && path.find("MANIFEST") != std::string::npos ? EIO : 0; };
        CHECK(p.d->persist(p.d->compute(prompt(2, 100))));
        CHECK(p.d->wait([&] { return p.d->off > 0; }));
        CHECK(!p.d->me->tier.ready());
        for (auto& e : p.d->entries) CHECK(e.job == 0);
        p.verify();
    }
}

// Cancelled jobs give their pages back at once, and whatever is written there next stays
static void cancels() {
    for (int round = 0; round < 40; ++round) {
        Pair p;
        p.start();
        CHECK(p.d->wait_ready());
        std::mt19937 rng(round);
        p.d->me->gpu.main.delay_us = rng() % 1500;
        p.f->r.gpu.main.delay_us = rng() % 1500;
        p.f->delay_us = rng() % 800;
        for (auto* g : {&p.d->me->gpu, &p.f->r.gpu}) for (auto& l : g->lane) l.delay_us = rng() % 700;
        for (auto& fs : p.fs) fs->fault = [slow = rng() % 2000](const std::string& o, const std::string&) {
            if (o == "read") std::this_thread::sleep_for(std::chrono::microseconds(slow));
            return 0;
        };
        const auto a = prompt(1, 400), b = prompt(2, 350);
        CHECK(p.d->persist(p.d->compute(a)) && p.d->settle());
        for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
        const int e = p.d->restore(a);
        NEED(e >= 0);
        std::this_thread::sleep_for(std::chrono::microseconds(rng() % 9000));
        p.d->events();
        p.d->abandon(e);
        if (p.d->entries[e].t.empty()) CHECK(p.d->free_pages.size() == PAGES);
        const int f = p.d->compute(b);  // into the same pages
        CHECK(f >= 0);
        p.d->check(f);
        CHECK(p.d->persist(f));
        std::this_thread::sleep_for(std::chrono::microseconds(rng() % 9000));
        p.d->events();
        p.d->abandon(f);
        p.d->clear(f, true);  // a gather that still ran would store the new contents
        CHECK(p.d->settle());
        CHECK(p.d->off == 0);
        for (const auto& t : {a, b}) if (p.d->stored.count(Driver::id_of(t))) CHECK(p.d->restore(t) >= 0 && p.d->settle());
        p.verify();
        for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
        CHECK(p.d->free_pages.size() == PAGES);
    }
}

// The wait for the main stream is what keeps late work of the pages' last owner out of a restore
static void ordering() {
    for (bool broken : {false, true}) {
        Pair p;
        p.start();
        CHECK(p.d->wait_ready());
        p.d->me->gpu.ignore_ready = broken;
        const auto a = prompt(1, 100);
        CHECK(p.d->persist(p.d->compute(a)) && p.d->settle());
        p.d->me->gpu.main.delay_us = 30000;
        for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
        CHECK(p.d->restore(a) >= 0 && p.d->settle());
        p.d->me->gpu.main.drain();
        CHECK((p.d->me->errors > 0) == broken);
    }
}

static void dead_connection() {
    for (int when = 0; when < 3; ++when) {
        Pair p;
        p.start();
        CHECK(p.d->wait_ready());
        const auto a = prompt(1, 400);
        CHECK(p.d->persist(p.d->compute(a)) && (when == 0 || p.d->settle()));
        if (when == 2) { for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true); CHECK(p.d->restore(a) >= 0); }
        p.f->r.tier.stop();
        CHECK(p.d->wait([&] { return p.d->off > 0; }));
        for (auto& e : p.d->entries) CHECK(e.job == 0);
        CHECK(p.d->restore(a) == -1 && !p.d->me->tier.can_persist());
        p.verify();
        const int e = p.d->compute(prompt(5, 300));  // the engine goes on
        CHECK(e >= 0);
        p.d->check(e);
        p.verify();
    }
}

static void refusals() {
    // The ranks do not agree, or one has no usable directory: both turn off with a reason
    for (int what = 0; what < 4; ++what) {
        Pair p;
        p.tweak = [what](TierConfig& c) {
            const int r = c.shape.rank;
            if (what == 0) c.identity = [r](std::string& a, std::string& b) { a = "P=" + std::to_string(16 + r) + "\n"; b = ""; return std::string(); };
            if (what == 1 && r == 1) c.identity = [](std::string&, std::string&) { return std::string("no model"); };
            if (what == 2 && r == 1) c.dir = "/missing/dir";
            if (what == 3 && r == 0) c.dir = "/missing/dir";
        };
        if (what >= 2) p.fs[what == 2 ? 1 : 0]->off = true;
        p.start();
        CHECK(!p.d->wait_ready());
        CHECK(p.d->off == 1);
        for (int i = 0; i < 100 && p.f->r.tier.ready(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(!p.f->r.tier.ready());
        CHECK(p.d->compute(prompt(1, 50)) >= 0);
        p.verify();
    }
    {   // Without pinned memory the caller hears at once that nothing will come
        Pair p(1);
        RigGpu::no_memory = 0;
        p.start();
        RigGpu::no_memory = -1;
        CHECK(!p.d->wait_ready(1000) && p.d->off == 1);
        CHECK(p.d->compute(prompt(1, 50)) >= 0);
        p.verify();
    }
    {   // The same on rank 1. Rank 0 is told and does not wait for the end of its patience
        Pair p;
        RigGpu::no_memory = 1;
        p.start();
        RigGpu::no_memory = -1;
        CHECK(!p.d->wait_ready(3000) && p.d->off == 1);
        CHECK(p.d->compute(prompt(1, 50)) >= 0);
        p.verify();
    }
    // Strangers that connect first are ignored
    int port;
    const int fd = listen_local(port);
    MemFs a, b;
    a.mkdir("/s");
    b.mkdir("/s");
    std::vector<int> strangers;
    for (int i = 0; i < 3; ++i) {
        const int s = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in to{};
        to.sin_family = AF_INET;
        to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        to.sin_port = htons(static_cast<uint16_t>(port));
        CHECK(connect(s, reinterpret_cast<sockaddr*>(&to), sizeof(to)) == 0);
        const std::string junk = i == 0 ? "" : std::string(100, 'x');
        if (!junk.empty()) CHECK(::send(s, junk.data(), junk.size(), 0) > 0);
        if (i == 0) close(s);
        else strangers.push_back(s);
    }
    {
        Follower f(config(1, 2, "/s", &b, -1, port));
        Driver d(config(0, 2, "/s", &a, fd, port), [&](const Cmd& c) { f.push(c); });
        CHECK(d.wait_ready());
    }
    for (int s : strangers) close(s);
    close(fd);
}

static int connect_local(int port) {
    const int s = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    to.sin_port = htons(static_cast<uint16_t>(port));
    CHECK(connect(s, reinterpret_cast<sockaddr*>(&to), sizeof(to)) == 0);
    return s;
}
// A message as the tier sends it
static std::vector<uint8_t> message(uint32_t type, const std::vector<uint8_t>& body, uint32_t len) {
    struct { uint32_t magic, type; uint64_t job; uint32_t len, crc; } h{0x31544641, type, 0, len, 0};
    h.crc = crc32c(body.data(), body.size(), crc32c(&h, 20));
    std::vector<uint8_t> m(24 + body.size());
    std::memcpy(m.data(), &h, 24);
    if (!body.empty()) std::memcpy(m.data() + 24, body.data(), body.size());
    return m;
}
static std::string drain_socket(int s, int ms) {
    std::string got;
    char buf[4096];
    for (;;) {
        struct pollfd f = {s, POLLIN, 0};
        if (poll(&f, 1, ms) <= 0) return got;
        const ssize_t n = recv(s, buf, sizeof(buf), 0);
        if (n <= 0) return got;
        got.append(buf, static_cast<size_t>(n));
    }
}

// Anybody on the network can connect to rank 0, and the messages are not encrypted. Neither what a rank is started with nor what users
// wrote may be in them, and nobody can keep the tier from starting by talking slowly.
static void strangers() {
    const std::string secret = "NC_SOMETHING=do-not-tell";
    auto tell = [&](TierConfig& c) { c.identity = [secret](std::string& a, std::string& b) { a = "P=16\n"; b = secret; return std::string(); }; };
    {   // One that speaks the protocol but has other settings
        int port;
        const int fd = listen_local(port);
        MemFs a;
        a.mkdir("/s");
        TierConfig c = config(0, 2, "/s", &a, fd, port);
        tell(c);
        Driver d(c, nullptr);
        ByteOut o;
        o.str("P=17\n");
        o.str("mine");
        o.str("");
        const int s = connect_local(port);
        const auto m = message(1, o.b, static_cast<uint32_t>(o.b.size()));
        CHECK(::send(s, m.data(), m.size(), 0) == static_cast<ssize_t>(m.size()));
        const std::string got = drain_socket(s, 3000);
        CHECK(got.size() > 24 && got.find("do-not-tell") == std::string::npos && got.find("NC_SOMETHING") == std::string::npos, "%zu bytes", got.size());
        close(s);
        d.me->tier.stop();
        close(fd);
    }
    {   // One that stands in the place of rank 0
        int port;
        const int fd = listen_local(port);
        MemFs b;
        b.mkdir("/s");
        TierConfig c = config(1, 2, "/s", &b, -1, port);
        tell(c);
        Follower f(c);
        const int s = accept(fd, nullptr, nullptr);
        const std::string got = drain_socket(s, 1000);
        CHECK(got.size() > 24 && got.find("do-not-tell") == std::string::npos, "%zu bytes", got.size());
        close(s);
        close(fd);
    }
    {   // One that sends a long message byte by byte
        int port;
        const int fd = listen_local(port);
        const int s = connect_local(port);
        const auto m = message(1, {}, 1u << 20);
        CHECK(::send(s, m.data(), m.size(), 0) == static_cast<ssize_t>(m.size()));
        std::atomic<bool> end{false};
        std::thread drip([&] { while (!end && ::send(s, "x", 1, MSG_NOSIGNAL) == 1) std::this_thread::sleep_for(std::chrono::milliseconds(20)); });
        MemFs a, b;
        a.mkdir("/s");
        b.mkdir("/s");
        {
            Follower f(config(1, 2, "/s", &b, -1, port));
            Driver d(config(0, 2, "/s", &a, fd, port), [&](const Cmd& c) { f.push(c); });
            CHECK(d.wait_ready(9000));
        }
        end = true;
        drip.join();
        close(s);
        close(fd);
    }
    {   // After a restart the ranks agree on what stays. Only rank 0 knows the text
        Pair p;
        p.start();
        CHECK(p.d->wait_ready());
        std::vector<int32_t> a = prompt(1, 40);
        const int32_t mark[3] = {0x5EC2E7, 0x5EC2E8, 0x5EC2E9};
        std::copy(mark, mark + 3, a.end() - 3);
        CHECK(p.d->persist(p.d->compute(a)) && p.d->settle());
        p.restart();
        CHECK(p.d->me->tier.stats().checkpoints == 1);
        p.stop();
        for (int r = 0; r < 2; ++r) {
            int with = 0;
            for (const auto& n : p.fs[r]->files()) {
                const auto& v = *p.fs[r]->contents(n);
                with += std::search(v.begin(), v.end(), reinterpret_cast<const uint8_t*>(mark), reinterpret_cast<const uint8_t*>(mark + 3)) != v.end();
            }
            CHECK((with > 0) == (r == 0), "rank %d has the text in %d files", r, with);
        }
    }
}

// Holds the files of one kind back at their last step, or keeps files from being deleted, without the lock of the file system
struct GateFs : MemFs {
    std::atomic<bool> hold{false}, waits{false}, keep{false};
    std::atomic<int> tries{0}, unlinked{0};  // deletions of these files that have passed the gate, and that are done
    int unlink(const std::string& path) override {
        if (path.find("/seg/") == std::string::npos && path.find("/ckpt/") == std::string::npos) return MemFs::unlink(path);
        while (keep) { waits = true; std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        ++tries;
        const int e = MemFs::unlink(path);
        ++unlinked;
        return e;
    }
    int rename(const std::string& a, const std::string& b) override {
        while (hold && b.find("/ckpt/") != std::string::npos) { waits = true; std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        return MemFs::rename(a, b);
    }
};

// While a checkpoint is being written, a read finds a segment damaged that this checkpoint shares. It must not be stored.
static void damaged_meanwhile() {
    for (int rank = 0; rank < 2; ++rank) {
        Pair p;
        auto* gate = new GateFs;
        gate->mkdir("/s");
        p.fs[0].reset(gate);
        p.start();
        CHECK(p.d->wait_ready());
        const auto a = prompt(1, 100), b = plus(a, 2, 60);
        const int ea = p.d->compute(a);
        CHECK(p.d->persist(ea) && p.d->settle() && p.tidy(2));
        for (const auto& n : p.fs[rank]->files()) if (n.find("/seg/") != std::string::npos) CHECK(p.fs[rank]->edit(n, [](std::vector<uint8_t>& d) { d[SESS_BLOCK + 77] ^= 1; }));
        const int eb = p.d->compute(b, ea);
        NEED(eb >= 0);
        gate->hold = true;
        CHECK(p.d->persist(eb));
        CHECK(p.d->wait([&] { return p.d->entries[eb].job == 0 && gate->waits; }));  // copied, and not yet stored
        for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
        CHECK(p.d->restore(a) >= 0);
        CHECK(p.d->wait([&] { return p.d->n_failed == 1; }), "%d restored", p.d->n_restored);
        gate->hold = false;
        CHECK(p.d->settle());
        CHECK(p.d->n_stored == 1 && p.d->n_not_stored == 1, "%d stored, %d not", p.d->n_stored, p.d->n_not_stored);
        CHECK(p.d->me->tier.stats().checkpoints == 0 && p.d->me->tier.stats().segments == 0);
        CHECK(p.tidy(0));
        // Later it is stored with files of its own
        { std::lock_guard<std::mutex> lk(p.d->me->tier.mu_); p.d->me->tier.failures_ = 0; }
        CHECK(p.d->persist(p.d->compute(b)) && p.d->settle());
        for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
        CHECK(p.d->restore(b) >= 0 && p.d->settle() && p.d->n_restored == 1);
        p.verify();
    }
}

// The text of `b` turns out to be damaged while it is being written. The stored prefixes it goes on from go too. `c` begins like it, but goes
// on with another text: it stays, and nothing new may use the pages it has in common with them.
static void forgotten() {
    for (int world = 1; world <= 2; ++world) {
        for (int dedup = 1; dedup <= 2; ++dedup) {
            Pair p(world);
            auto* gate = new GateFs;
            gate->mkdir("/s");
            p.fs[0].reset(gate);
            p.tweak = [=](TierConfig& c) { c.dedup = dedup; };
            p.start();
            CHECK(p.d->wait_ready());
            const auto h = prompt(1, 50), a = plus(h, 2, 50), b = plus(a, 3, 60), c = plus(h, 4, 60);
            const int eh = p.d->compute(h);
            CHECK(p.d->persist(eh) && p.d->settle());
            const int ea = p.d->compute(a, eh);
            CHECK(p.d->persist(ea) && p.d->settle());
            CHECK(p.d->persist(p.d->compute(c, eh)) && p.d->settle() && p.tidy(6));
            const int eb = p.d->compute(b, ea);
            NEED(eb >= 0);
            gate->hold = true;
            CHECK(p.d->persist(eb));
            CHECK(p.d->wait([&] { return p.d->entries[eb].job == 0 && gate->waits; }));  // copied, and not yet stored
            CHECK(p.d->me->tier.forget(plus(b, 5, 7), {}).size() == 2);
            for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
            CHECK(p.d->restore(b) == -1);
            gate->hold = false;
            CHECK(p.d->settle());
            CHECK(p.d->n_stored == 3 && p.d->n_not_stored == 1, "%d stored, %d not", p.d->n_stored, p.d->n_not_stored);
            TierStats s = p.d->me->tier.stats();
            CHECK(s.checkpoints == 1 && s.segments == 2 && s.write_failures == 0);
            CHECK(p.tidy(3));
            CHECK(p.d->restore(c) >= 0 && p.d->settle() && p.d->n_restored == 1);
            // The same text again, with pages of its own
            CHECK(p.d->persist(p.d->compute(a)) && p.d->settle());
            CHECK(p.d->me->tier.stats().segments == 3 && p.tidy(5));
            for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
            CHECK(p.d->restore(a) >= 0 && p.d->settle() && p.d->n_restored == 2);
            CHECK(p.d->me->tier.index_.check().empty());
            p.verify();
            // The last thing before the end
            CHECK(p.d->me->tier.forget(a, {}).size() == 1);
            p.restart();
            CHECK(p.d->restore(a) == -1 && p.d->restore(c) >= 0 && p.d->settle() && p.tidy(3));
            p.verify();
        }
    }
}

// What the soak does to the files, in the orders that a run by the clock seldom meets. While `keep` is set nothing may return: the end of a
// Pair waits for the thread that is held.
static void damaging() {
    std::mt19937 rng;
    // Rank 1 deletes the file after damage() has listed and picked it, and before it changes it
    for (const char* kind : {"/seg/", "/ckpt/"}) {
        for (int how = 0; how < 4; ++how) {
            for (int others = 0; others < 2; ++others) {
                Pair p;
                auto* gate = new GateFs;
                gate->mkdir("/s");
                p.fs[1].reset(gate);
                p.start();
                CHECK(p.d->wait_ready());
                const auto a = prompt(1, 100), b = prompt(2, 100);
                CHECK(p.d->persist(p.d->compute(a)) && p.d->settle() && p.tidy(2));
                const std::vector<std::string> doomed = files_of(*gate, kind);
                NEED(doomed.size() == 1);
                if (others) CHECK(p.d->persist(p.d->compute(b)) && p.d->settle());
                CHECK(p.tidy(2 + 2 * others));
                // The names are random, so look for a seed that picks this one first
                const std::vector<std::string> all = files_of(*gate, kind);
                NEED(static_cast<int>(all.size()) == 1 + others);
                unsigned seed = 0;
                while (seed < 1000 && all[std::mt19937(seed)() % all.size()] != doomed[0]) ++seed;
                rng.seed(seed);
                std::vector<std::string> tried;
                gate->keep = true;
                CHECK(p.d->me->tier.forget(a, {}).size() == 1);
                CHECK(p.d->settle() && p.files(0) == 2 * others && p.files(1) == 2 + 2 * others);  // rank 0 is through, rank 1 is not
                gate->before_edit = [&](const std::string& f) {
                    tried.push_back(f);
                    gate->keep = false;
                    CHECK(p.d->wait([&] { return p.files(1) == 2 * others; }));
                };
                CHECK(damage(*gate, kind, how, rng) == (others > 0));
                gate->keep = false;  // also if damage() did not ask
                gate->before_edit = nullptr;
                CHECK(static_cast<int>(tried.size()) == 1 + others && tried[0] == doomed[0], "%zu tried", tried.size());  // the one that is gone, then the other one
                for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
                CHECK(p.d->restore(a) == -1);
                if (others) CHECK(p.d->restore(b) >= 0 && p.d->settle() && p.d->n_failed == 1 && p.d->n_restored == 0);  // it did hit the other one
                CHECK(p.tidy(0));
                p.verify();
            }
        }
    }
    // Rank 1 wants to delete the file while it is being changed: that has to wait for the end of the change
    for (const char* kind : {"/seg/", "/ckpt/"}) {
        Pair p;
        auto* gate = new GateFs;
        gate->mkdir("/s");
        p.fs[1].reset(gate);
        p.start();
        CHECK(p.d->wait_ready());
        const auto a = prompt(1, 100);
        CHECK(p.d->persist(p.d->compute(a)) && p.d->settle() && p.tidy(2));
        const std::vector<std::string> v = files_of(*gate, kind);
        NEED(v.size() == 1);
        gate->keep = true;
        CHECK(p.d->me->tier.forget(a, {}).size() == 1);
        CHECK(p.d->wait([&] { return gate->waits.load(); }) && gate->tries == 0);
        CHECK(gate->edit(v[0], [&](std::vector<uint8_t>& d) {
            gate->keep = false;
            for (int ms = 0; ms < 20000 && gate->tries == 0; ++ms) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            CHECK(gate->tries == 1);
            for (int ms = 0; ms < 100 && gate->unlinked == 0; ++ms) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            CHECK(gate->unlinked == 0, "a file was deleted during a change");
            d.resize(d.size() / 2);
        }));
        gate->keep = false;
        CHECK(p.tidy(0));
        p.verify();
    }
    // A file that is cut again and again, and one whose damaged header says where to damage it next
    for (int rank = 0; rank < 2; ++rank) {
        Pair p;
        p.start();
        CHECK(p.d->wait_ready());
        CHECK(p.d->persist(p.d->compute(prompt(1, 100))) && p.d->settle());
        p.stop();
        MemFs& fs = *p.fs[rank];
        for (const std::string kind : {"/seg/", "/ckpt/"}) {
            const std::vector<std::string> v = files_of(fs, kind);
            NEED(v.size() == 1);
            const std::string name = v[0];
            const std::vector<uint8_t> whole = *fs.contents(name);
            for (unsigned seed = 0; seed < 1500; ++seed) {
                rng.seed(seed);
                CHECK(fs.edit(name, [&](std::vector<uint8_t>& d) { d = whole; }));
                CHECK(damage(fs, kind, 1 + static_cast<int>(seed % 3), rng) && *fs.contents(name) != whole);
                for (int n = 0; n < 4; ++n) damage(fs, kind, 1 + static_cast<int>(rng() % 3), rng);
                CHECK(fs.contents(name)->size() <= whole.size());
            }
        }
    }
}

// Random work with small budgets, damaged files and cancels. Every restore is compared byte for byte.
static void soak(int seconds, unsigned seed) {
    std::mt19937 rng(seed);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(seconds), latest = end + std::chrono::seconds(10 * seconds);
    int restored = 0, failed = 0, stored = 0, rounds = 0, shared = 0;
    uint64_t evicted = 0;
    // How much a round restores depends on the load of the host, so a slow one gets more rounds
    const auto enough = [&] { return restored > 5 && stored > 20 && evicted > 0; };
    for (auto now = end - std::chrono::seconds(seconds); now < end || (!enough() && now < latest); now = std::chrono::steady_clock::now()) {
        ++rounds;
        Pair p(rng() % 4 ? 2 : 1);
        const int dedup = static_cast<int>(rng() % 2);
        const uint64_t budget = 200000 + rng() % 600000;
        p.tweak = [=](TierConfig& c) { c.dedup = dedup; c.budget = budget; c.lanes = 1 + static_cast<int>(seed % 4); };
        p.start();
        CHECK(p.d->wait_ready());
        std::vector<std::vector<int32_t>> talks;
        for (int step = 0; step < 150; ++step) {
            if (step % 20 == 0) {
                p.d->me->gpu.main.delay_us = rng() % 300;
                if (p.f) { p.f->r.gpu.main.delay_us = rng() % 300; p.f->delay_us = rng() % 200; }
            }
            const int act = static_cast<int>(rng() % 20);
            if (act < 9 || talks.empty()) {
                // A turn of a new or an old conversation, from RAM, from disk or from nothing
                std::vector<int32_t> t = talks.empty() || rng() % 4 == 0 ? prompt(rng(), 1 + rng() % 150) : talks[rng() % talks.size()];
                if (t.size() > 500) continue;
                int base = -1;
                for (int i = 0; i < ENTRIES; ++i) {
                    const auto& e = p.d->entries[i];
                    if (!e.t.empty() && !e.loading && e.t.size() <= t.size() && std::equal(e.t.begin(), e.t.end(), t.begin()) && (base < 0 || e.t.size() > p.d->entries[base].t.size())) base = i;
                }
                const auto next = plus(t, rng(), 1 + rng() % 70);
                if (base >= 0) p.d->check(base);
                const int e = p.d->compute(next, base);
                if (e < 0) continue;
                p.d->check(e);
                p.d->persist(e, rng() % 6);
                talks.push_back(next);
                if (talks.size() > 12) talks.erase(talks.begin());
            } else if (act < 14) {
                p.d->restore(plus(talks[rng() % talks.size()], rng(), 3), rng() % 40);
            } else if (act < 15) {
                p.d->abandon(rng() % ENTRIES);
            } else if (act < 17) {
                const int i = rng() % ENTRIES;
                if (p.d->entries[i].job == 0 && !p.d->entries[i].t.empty()) p.d->clear(i, true);
            } else if (act < 18) {
                std::this_thread::sleep_for(std::chrono::microseconds(rng() % 5000));
            } else if (act == 18 && rng() % 3 == 0) {
                p.d->settle();  // no file is being written, but rank 1 may still delete some
                damage(*p.fs[p.world > 1 ? rng() % 2 : 0], rng() % 2 ? "/seg/" : "/ckpt/", rng() % 4, rng);
            } else if (act == 19 && rng() % 5 == 0) {
                CHECK(p.d->settle());
                p.verify();
                restored += p.d->n_restored; failed += p.d->n_failed; stored += p.d->n_stored; shared += p.d->shared;
                p.restart();
            } else if (act == 19) {
                p.d->me->tier.forget(talks[rng() % talks.size()], {});
            }
            p.d->events();
            CHECK(p.d->off == 0);
        }
        CHECK(p.d->settle());
        p.verify();
        restored += p.d->n_restored; failed += p.d->n_failed; stored += p.d->n_stored; shared += p.d->shared;
        const auto s = p.d->me->tier.stats();
        evicted += s.evicted;
        CHECK(s.bytes <= budget);
        // A file that was removed on purpose may still be listed
        for (int r = 0; r < p.world; ++r) CHECK(p.d->wait([&] { return p.files(r) <= static_cast<int>(s.checkpoints + s.segments); }, 2000));
        for (int i = 0; i < ENTRIES; ++i) p.d->clear(i, true);
        CHECK(p.d->free_pages.size() == PAGES);
        p.verify();
    }
    std::printf("soak %u: %d rounds, %d stored, %d restored (%d shared pages), %d failed on purpose, %llu evicted\n", seed, rounds, stored, restored, shared, failed, (unsigned long long)evicted);
    CHECK(enough());
}

// The scripted workload of the crash tests. Contents depend on the text only, so that another process can check them.
static void crash_script(Driver& d) {
    d.exact = false;
    if (!d.wait_ready()) return;
    const auto a = prompt(1, 100), b = plus(a, 2, 60), c = prompt(3, 40);
    const int ea = d.compute(a);
    d.persist(ea);
    d.persist(d.compute(b, ea));
    d.settle();
    d.persist(d.compute(c), 1);
    d.persist(d.compute(plus(c, 4, 50)));  // deletes the intermediate one before it
    d.settle();
}
// Whatever is there after the crash is right, and the store works
static int crash_check(Driver& d) {
    d.exact = false;
    CHECK(d.wait_ready());
    int found = 0;
    const auto a = prompt(1, 100), b = plus(a, 2, 60), c = prompt(3, 40);
    for (const auto& t : {a, b, c, plus(c, 4, 50)}) {
        if (d.restore(t) < 0) continue;
        ++found;
        CHECK(d.settle());
    }
    CHECK(d.n_restored == found && d.n_failed == 0);
    const auto x = prompt(8, 70);
    CHECK(d.persist(d.compute(x)) && d.settle());
    for (int i = 0; i < ENTRIES; ++i) d.clear(i, true);
    CHECK(d.restore(x) >= 0 && d.settle() && d.n_restored == found + 1);
    return found;
}

static void power_loss(int stride) {
    std::mt19937 rng(11);
    int cases = 0, with_data = 0;
    for (int victim = 0; victim < 2; ++victim) {
        for (uint64_t at = 1;; at += static_cast<uint64_t>(stride)) {
            Pair p;
            p.fs[victim]->power_off_at = at;
            p.start();
            crash_script(*p.d);
            const bool hit = p.fs[victim]->off;
            p.stop();
            for (int r = 0; r < 2; ++r) p.fs[r] = p.fs[r]->crash(rng, r == victim ? 0.5 : 1.0);
            p.start();
            with_data += crash_check(*p.d) > 0;
            p.verify();
            const auto s = p.d->me->tier.stats();
            CHECK(p.tidy(static_cast<int>(s.checkpoints + s.segments)));
            ++cases;
            if (!hit) { CHECK(s.checkpoints == 4); break; }
        }
    }
    CHECK(with_data > cases / 4);
    std::printf("power loss: %d cases, %d with something left\n", cases, with_data);
}

// --- two processes ---

class KillFs : public PosixFs {
public:
    explicit KillFs(uint64_t at) : at_(at) {}
    uint64_t steps() const { return n_; }
    int write(int fd, const void* p, size_t n, uint64_t off) override {
        if (n_ + 1 == at_) PosixFs::write(fd, p, n / 2 / 4096 * 4096, off);  // torn
        step();
        return PosixFs::write(fd, p, n, off);
    }
    int sync(int fd) override { step(); return PosixFs::sync(fd); }
    int sync_dir(const std::string& d) override { step(); return PosixFs::sync_dir(d); }
    int rename(const std::string& a, const std::string& b) override { step(); return PosixFs::rename(a, b); }
    int unlink(const std::string& p) override { if (size(p) >= 0) step(); return PosixFs::unlink(p); }
    int reserve(int fd, uint64_t n) override { step(); return PosixFs::reserve(fd, n); }
private:
    void step() { if (++n_ == at_) raise(SIGKILL); }
    std::atomic<uint64_t> n_{0};
    uint64_t at_;
};

static bool write_all(int fd, const void* p, size_t n) { const char* c = static_cast<const char*>(p); while (n > 0) { const ssize_t k = write(fd, c, n); if (k <= 0) return false; c += k; n -= k; } return true; }
static bool read_all(int fd, void* p, size_t n) { char* c = static_cast<char*>(p); while (n > 0) { const ssize_t k = read(fd, c, n); if (k <= 0) return false; c += k; n -= k; } return true; }

// Runs both ranks as processes. Returns the exit codes, or -signal.
static void run_ranks(const std::string& dir, int victim, uint64_t kill_at, bool check, int code[2]) {
    int port, cmd[2], ack[2];
    const int fd = listen_local(port);
    if (pipe(cmd) != 0 || pipe(ack) != 0) std::abort();
    std::fflush(stdout);
    pid_t pid[2];
    for (int r = 0; r < 2; ++r) {
        pid[r] = fork();
        if (pid[r] != 0) continue;
        signal(SIGPIPE, SIG_IGN);
        fails = 0;
        KillFs fs(r == victim ? kill_at : 0);
        const TierConfig c = config(r, 2, dir + "/host" + std::to_string(r), &fs, r == 0 ? fd : -1, port);
        int bad = 0;
        if (r == 1) {
            close(fd); close(cmd[1]); close(ack[0]);
            RigRank me(c, nullptr);
            for (;;) {
                uint32_t n;
                if (!read_all(cmd[0], &n, 4)) break;  // rank 0 is dead
                std::vector<uint8_t> b(n);
                if (!read_all(cmd[0], b.data(), n)) break;
                const Cmd x = Cmd::unpack(b);
                if (x.op == Cmd::QUIT) break;
                me.run(x);
                if (x.op == Cmd::SYNC) { const int e = me.errors; write_all(ack[1], &e, 4); }
            }
            me.gpu.main.drain();
            bad = me.errors;
            if (bad) std::printf("%s\n", me.first_error.c_str());
            me.tier.stop();
        } else {
            close(cmd[0]); close(ack[1]);
            Driver d(c, [&](const Cmd& x) { const auto b = x.pack(); const uint32_t n = static_cast<uint32_t>(b.size()); write_all(cmd[1], &n, 4); write_all(cmd[1], b.data(), n); });
            if (check) { const int found = crash_check(d); std::printf("%d", found); } else crash_script(d);
            Cmd s;
            s.op = Cmd::SYNC;
            d.both(s);
            int peer_errors = 0;
            const bool peer_there = read_all(ack[0], &peer_errors, 4);
            CHECK(!check || (peer_there && peer_errors == 0));
            CHECK(d.me->errors == 0);
            s.op = Cmd::QUIT;
            d.peer(s);
            d.me->tier.stop();
            bad = fails;
        }
        std::fflush(stdout);
        std::_Exit(bad ? 3 : r == victim && fs.steps() < kill_at ? 7 : 0);  // 7: ran to the end, there is no such step
    }
    close(fd); close(cmd[0]); close(cmd[1]); close(ack[0]); close(ack[1]);
    for (int r = 0; r < 2; ++r) { int st = 0; waitpid(pid[r], &st, 0); code[r] = WIFSIGNALED(st) ? -WTERMSIG(st) : WEXITSTATUS(st); }
}

static void remove_tree(const std::string& d) {  // only what the test made
    PosixFs fs;
    std::vector<std::string> names;
    if (fs.list(d, names) != 0) return;
    for (const auto& n : names) { const std::string p = d + "/" + n; if (fs.size(p) >= 0) fs.unlink(p); else { remove_tree(p); } }
    fs.rmdir(d);
}

static void kill_everywhere(int stride) {
    char tmp[] = "/tmp/af_tier_XXXXXX";
    CHECK(mkdtemp(tmp) != nullptr);
    int cases = 0;
    for (int victim = 0; victim < 2; ++victim) {
        for (uint64_t at = 1;; at += static_cast<uint64_t>(stride)) {
            const std::string dir = std::string(tmp) + "/run";
            PosixFs fs;
            fs.mkdir(dir);
            fs.mkdir(dir + "/host0");
            fs.mkdir(dir + "/host1");
            int code[2];
            run_ranks(dir, victim, at, false, code);
            const bool end = code[victim] == 7;
            CHECK(end || code[victim] == -SIGKILL);
            CHECK(code[1 - victim] == 0);  // the other rank survives without its peer
            run_ranks(dir, -1, 0, true, code);
            CHECK(code[0] == 0 && code[1] == 0);
            if (code[0] || code[1]) std::printf("rank %d killed at step %llu: %d %d\n", victim, (unsigned long long)at, code[0], code[1]);
            remove_tree(dir);
            ++cases;
            if (end) break;
        }
        std::printf(" ");
    }
    remove_tree(tmp);
    std::printf("\nkill: %d cases\n", cases);
}

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    const int scale = argc > 2 ? std::atoi(argv[2]) : 1;
    if (only != "loud" && std::freopen("/dev/null", "w", stderr) == nullptr) return 1;
    auto part = [&](const char* name, const std::function<void()>& f) {
        if (!only.empty() && only != "loud" && only != name) return;
        const auto t = std::chrono::steady_clock::now();
        f();
        std::printf("%-12s %.1f s%s\n", name, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(), fails ? " FAILED" : "");
        std::fflush(stdout);
    };
    // At scale 1 a crash comes at every 5th step, at scale 2 at every step, which takes minutes
    part("kill", [&] { kill_everywhere(scale > 1 ? 1 : 5); });  // first, because it forks
    part("one rank", [] { basic(1); });
    part("two ranks", [] { basic(2); });
    part("next write", next_write);
    part("two reads", two_reads);
    part("late rank", late_rank);
    part("recomputed", recomputed);
    part("long session", [] { one_long_session(20, 600000); one_long_session(10, 300000); });  // the second one has room for one turn
    part("asymmetric", asymmetric);
    part("lost peer", lost_peer);
    part("full disk", full_disk);
    part("cancels", cancels);
    part("ordering", ordering);
    part("connection", dead_connection);
    part("refusals", refusals);
    part("strangers", strangers);
    part("damaged meanwhile", damaged_meanwhile);
    part("forgotten", forgotten);
    part("damaging", damaging);
    part("power loss", [&] { power_loss(scale > 1 ? 1 : 5); });
    part("soak", [&] { for (unsigned s = 1; s <= 3; ++s) soak(2 * scale, s); });
    std::printf(fails ? "test_af_session_tier: %d FAILED\n" : "test_af_session_tier: ok\n", fails);
    return fails != 0;
}
