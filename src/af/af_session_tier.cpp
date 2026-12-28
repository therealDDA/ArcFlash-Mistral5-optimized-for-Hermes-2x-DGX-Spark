#include "af_session_tier.h"

#include "af_cpu.h"
#include "af_crc32c.h"
#include "af_knobs.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#include <sys/syscall.h>
#endif

namespace nc {
namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t MSG_MAGIC = 0x31544641;  // "AFT1"
enum Msg : uint32_t {
    MSG_HELLO = 1,   // 1 -> 0: common text, digest of the own text, "" or why this rank cannot take part
    MSG_WELCOME,     // 0 -> 1: "" or a reason, and without one the digest of rank 0's own text
    MSG_INVENTORY,   // 1 -> 0: "" or a reason, what is on disk
    MSG_KEEP,        // 0 -> 1: what may stay
    MSG_READY,       // 1 -> 0: "" or a reason, free bytes
    MSG_PLAN,        // 0 -> 1: files of a persist job
    MSG_SKIP,        // 0 -> 1: a persist job writes nothing
    MSG_COPIED,      // 1 -> 0: a persist job no longer needs its pages
    MSG_DONE,        // 1 -> 0: result of a job, free bytes, damaged files
    MSG_DROP,        // 0 -> 1: checkpoints and segments to delete
};
struct MsgHead { uint32_t magic, type; uint64_t job; uint32_t len, crc; };

void say(const char* fmt, ...) {
    char line[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "[session] %s\n", line);
    std::fflush(stderr);
}

TierErr from_errno(int e) {
    if (e == 0) return TierErr::NONE;
    e = e < 0 ? -e : e;
    if (e == ENOSPC || e == EDQUOT) return TierErr::FULL;
    // Reading again will not help. EMFILE, ENOMEM and the like pass.
    if (e == EIO || e == ENOENT || e == EINVAL || e == ELOOP) return TierErr::DAMAGED;
    return TierErr::IO;
}

int64_t unix_now() { return static_cast<int64_t>(std::time(nullptr)); }

} // namespace

const char* tier_err_name(TierErr e) {
    static const char* n[] = {"none", "cancelled", "skipped", "I/O error", "damaged file", "disk full", "connection lost", "off"};
    return n[static_cast<int>(e)];
}

struct SessionTier::Job {
    uint64_t id = 0;
    TierGpu::Lane lane = TierGpu::WRITE;
    int ticket = 0, entry = 0, len = 0;
    std::vector<uint32_t> phys;
    std::vector<uint64_t> uids;
    // Persist on rank 0
    Persist what;
    std::vector<Key16> keys;
    // Restore
    CkptRef ref;
    std::vector<uint8_t> skip;
    std::vector<SegRef> refs;
    Clock::time_point since = Clock::now();
    // Guarded by the lane's gate
    bool closed = false, begun = false;
    // Guarded by SessionTier::mu_
    bool own_copied = false, peer_copied = false, peer_done = false, copied_posted = false;
    TierErr peer_err = TierErr::NONE;
    std::vector<Key16> bad_segs;  // of both ranks
    bool bad_ckpt = false;
    bool unwanted = false;        // forget() came while it was being written

    std::mutex mu;  // the fields below
    std::condition_variable cv;
    int tasks = 0, copies = 0;  // I/O tasks, and those of them that still wait for a copy from the device
    TierErr err = TierErr::NONE;
    void fail(TierErr e) { std::lock_guard<std::mutex> lk(mu); if (err == TierErr::NONE) err = e; }
    bool failed() { std::lock_guard<std::mutex> lk(mu); return err != TierErr::NONE; }
};

struct SessionTier::OutFile {
    SessFs& fs;
    std::string name;
    bool seg = true;
    int fd = -1;
    bool named = false;
    std::unique_ptr<uint8_t, void (*)(void*)> block{nullptr, std::free};
    OutFile(SessFs& f) : fs(f) {
        void* p = nullptr;
        if (posix_memalign(&p, SESS_BLOCK, SESS_BLOCK) == 0) { std::memset(p, 0, SESS_BLOCK); block.reset(static_cast<uint8_t*>(p)); }
    }
    SegHeader&  sh() { return *reinterpret_cast<SegHeader*>(block.get()); }
    CkptHeader& ch() { return *reinterpret_cast<CkptHeader*>(block.get()); }
};

// A segment that several tasks read
struct SessionTier::InSeg {
    SessFs& fs;
    Key16 id;
    std::mutex mu;
    bool loaded = false;
    TierErr err = TierErr::NONE;
    int fd = -1;
    std::unique_ptr<uint8_t, void (*)(void*)> block{nullptr, std::free};
    InSeg(SessFs& f, const Key16& k) : fs(f), id(k) {}
    ~InSeg() { if (fd >= 0) fs.close(fd); }
    const SegHeader& head() const { return *reinterpret_cast<const SegHeader*>(block.get()); }
    TierErr load(SessionStore& st) {
        std::lock_guard<std::mutex> lk(mu);
        if (loaded) return err;
        loaded = true;
        void* p = nullptr;
        if (posix_memalign(&p, SESS_BLOCK, SESS_BLOCK) != 0) return err = TierErr::IO;
        block.reset(static_cast<uint8_t*>(p));
        fd = fs.open(st.seg_path(id), SessFs::READ, true);
        if (fd < 0) return err = from_errno(fd);
        const int64_t n = fs.read(fd, p, SESS_BLOCK, 0);
        if (n < 0) return err = from_errno(static_cast<int>(n));
        if (n != SESS_BLOCK || !st.check(head(), id).empty()) return err = TierErr::DAMAGED;
        return TierErr::NONE;
    }
};

// ---- start and stop ----

SessionTier::SessionTier(const TierConfig& cfg, TierGpu& gpu, std::function<void()> wake)
    : cfg_(cfg), gpu_(gpu), wake_(std::move(wake)), index_(cfg.shape.page_tokens) {
    cfg_.lanes        = std::max(1, std::min(cfg_.lanes, 32));
    cfg_.max_writes   = std::max(1, std::min(cfg_.max_writes, TIER_TICKETS / 2));
    cfg_.max_restores = std::max(1, std::min(cfg_.max_restores, TIER_TICKETS / 2));
    if (cfg_.fs == nullptr) cfg_.fs = &posix_;
    store_ = std::make_unique<SessionStore>(*cfg_.fs, cfg_.shape);
    home_.resize(static_cast<size_t>(std::max(0, cfg_.page_capacity)));
}

SessionTier::~SessionTier() { stop(); }

void SessionTier::start() {
    const size_t stride = cfg_.shape.stride();
    const size_t size   = std::max<size_t>({static_cast<size_t>(sess_round(8u << 20)), stride, SESS_PIECE});
    const int n = static_cast<int>(std::max<size_t>(2, std::min<size_t>(TIER_BUFFERS, cfg_.staging / 2 / size)));
    pages_per_buf_ = std::min<size_t>(SESS_SEG_PAGES, size / stride);
    uint8_t* mem = gpu_.alloc_host(2 * static_cast<size_t>(n) * size);
    if (mem == nullptr) {
        if (cfg_.shape.rank == 0) return turn_off("no pinned memory");
        no_memory_ = true;  // tell rank 0, which would wait for a long time
        threads_.emplace_back([this] { begin_thread(); run_net(); });
        return;
    }
    for (int l = 0; l < 2; ++l) {
        buf_[l].base = mem + static_cast<size_t>(l * n) * size;
        buf_[l].size = size;
        for (int i = n - 1; i >= 0; --i) buf_[l].free.push_back(i);
    }
    for (int i = 0; i < cfg_.lanes; ++i) io_threads_.emplace_back([this] { begin_thread(); run_io(); });
    threads_.emplace_back([this] { begin_thread(); run_net(); });
    threads_.emplace_back([this] { begin_thread(); run_writer(); });
    threads_.emplace_back([this] { begin_thread(); run_reader(); });
}

void SessionTier::stop() {
    if (stop_.exchange(true)) return;
    ready_ = false;
    if (sock_ >= 0) ::shutdown(sock_, SHUT_RDWR);
    { std::lock_guard<std::mutex> lk(mu_); }
    cv_.notify_all();
    { std::lock_guard<std::mutex> lk(io_mu_); }
    buf_cv_.notify_all();
    for (auto& t : threads_) t.join();
    { std::lock_guard<std::mutex> lk(io_mu_); io_stop_ = true; }
    io_cv_.notify_all();
    for (auto& t : io_threads_) t.join();
    threads_.clear();
    io_threads_.clear();
    if (sock_ >= 0) ::close(sock_);
    sock_ = -1;
    store_->close();
}

void SessionTier::begin_thread() {
    gpu_.attach();
#if defined(__linux__)
    setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 10);
    if (cfg_.cpus.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    int count = 0;
    const int proxy = af_proxy_cpu();  // busy with RDMA all the time
    for (const char* p = cfg_.cpus.c_str(); *p != 0;) {
        char* e = nullptr;
        const long a = std::strtol(p, &e, 10);
        if (e == p) { count = 0; break; }
        long b = a;
        p = e;
        if (*p == '-') { b = std::strtol(p + 1, &e, 10); if (e == p + 1) { count = 0; break; } p = e; }
        for (long c = std::max(0L, a); c <= b && c < CPU_SETSIZE; ++c) {
            if (c == proxy) continue;
            CPU_SET(static_cast<int>(c), &set);
            ++count;
        }
        if (*p == ',') ++p;
        else if (*p != 0) { count = 0; break; }
    }
    static std::atomic<bool> told{false};
    if ((count == 0 || pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) && !told.exchange(true))
        say("AF_SESSION_CPUS=%s is not a usable CPU list and is ignored", cfg_.cpus.c_str());
#endif
}

void SessionTier::turn_off(const std::string& why) {
    if (off_.exchange(true)) return;
    ready_ = false;
    if (!stop_) say("off: %s", why.c_str());
    if (sock_ >= 0) ::shutdown(sock_, SHUT_RDWR);  // the other rank turns off as well
    { std::lock_guard<std::mutex> lk(mu_); }
    cv_.notify_all();
    post({TierEvent::OFF, 0, TierErr::OFF, nullptr});
}

void SessionTier::post(TierEvent e) {
    { std::lock_guard<std::mutex> lk(event_mu_); events_.push_back(std::move(e)); }
    if (wake_ && !stop_) wake_();
}

std::vector<TierEvent> SessionTier::poll() {
    std::lock_guard<std::mutex> lk(event_mu_);
    std::vector<TierEvent> v;
    v.swap(events_);
    return v;
}

void SessionTier::update_epoch() { epoch_.fetch_add(1, std::memory_order_acq_rel); }

// ---- connection ----

bool SessionTier::send(uint32_t type, uint64_t job, const std::vector<uint8_t>& body) {
    if (cfg_.shape.world < 2) return true;
    MsgHead h{MSG_MAGIC, type, job, static_cast<uint32_t>(body.size()), 0};
    h.crc = crc32c(body.data(), body.size(), crc32c(&h, offsetof(MsgHead, crc)));
    std::vector<uint8_t> all(sizeof(h) + body.size());
    std::memcpy(all.data(), &h, sizeof(h));
    if (!body.empty()) std::memcpy(all.data() + sizeof(h), body.data(), body.size());
    bool ok = sock_ >= 0;
    {
        std::lock_guard<std::mutex> lk(send_mu_);
        for (size_t at = 0; ok && at < all.size();) {
            const ssize_t n = ::send(sock_, all.data() + at, all.size() - at, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) ok = false;  // includes the send timeout
            else at += static_cast<size_t>(n);
        }
    }
    if (!ok) turn_off("the connection to the other rank is lost");
    return ok;
}

bool SessionTier::receive(uint32_t& type, uint64_t& job, std::vector<uint8_t>& body, int timeout_ms) {
    const auto end = Clock::now() + std::chrono::milliseconds(timeout_ms);
    auto read_n = [&](uint8_t* p, size_t n) {
        while (n > 0) {
            if (stop_ || off_) return false;
            if (timeout_ms > 0 && Clock::now() > end) return false;  // also for one that sends a byte now and then
            struct pollfd f = {sock_, POLLIN, 0};
            const int r = ::poll(&f, 1, 200);
            if (r < 0 && errno != EINTR) return false;
            if (r <= 0) continue;
            const ssize_t k = ::recv(sock_, p, n, 0);
            if (k < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            if (k <= 0) return false;
            p += k;
            n -= static_cast<size_t>(k);
        }
        return true;
    };
    MsgHead h{};
    if (!read_n(reinterpret_cast<uint8_t*>(&h), sizeof(h)) || h.magic != MSG_MAGIC || h.len > max_msg_) return false;
    body.resize(h.len);
    if (h.len > 0 && !read_n(body.data(), h.len)) return false;
    if (h.crc != crc32c(body.data(), body.size(), crc32c(&h, offsetof(MsgHead, crc)))) return false;
    type = h.type;
    job  = h.job;
    return true;
}

namespace {

void tune_socket(int fd) {
    const int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#if defined(TCP_KEEPIDLE)
    const int idle = 10, every = 5, count = 3;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &every, sizeof(every));
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &count, sizeof(count));
#endif
    const struct timeval tv = {30, 0};
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

int connect_to(const std::string& host, int port) {
    struct addrinfo hints {}, *res = nullptr;
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0) return -1;
    int fd = -1;
    for (struct addrinfo* a = res; a != nullptr && fd < 0; a = a->ai_next) {
        fd = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd >= 0) ::fcntl(fd, F_SETFD, FD_CLOEXEC);
        if (fd >= 0 && ::connect(fd, a->ai_addr, a->ai_addrlen) != 0) { ::close(fd); fd = -1; }
    }
    freeaddrinfo(res);
    return fd;
}

void put_inventory(ByteOut& o, const Inventory& v) {
    o.pod(static_cast<uint32_t>(v.segs.size()));
    for (const auto& s : v.segs) put_meta(o, s);
    o.pod(static_cast<uint32_t>(v.ckpts.size()));
    for (const auto& c : v.ckpts) put_meta(o, c);
}

Inventory get_inventory(ByteIn& in) {
    Inventory v;
    for (uint32_t n = in.pod<uint32_t>(); n > 0 && in.ok; --n) v.segs.push_back(get_seg(in));
    for (uint32_t n = in.pod<uint32_t>(); n > 0 && in.ok; --n) v.ckpts.push_back(get_ckpt(in));
    return v;
}

} // namespace

std::string SessionTier::open_store(const std::string& common, const std::string& own0, const std::string& own1, Inventory& found) {
    const Identity id = make_identity(common, own0, own1);
    const std::string why = store_->open(cfg_.dir, id, found);
    if (!why.empty()) return why;
    others_ = SessionStore::trim_others(*cfg_.fs, cfg_.dir, id, cfg_.shape.rank, cfg_.budget / 2);
    return "";
}

std::string SessionTier::bring_up() {
    std::string common, own, why = no_memory_ ? "no pinned memory" : "";
    if (why.empty() && cfg_.identity) why = cfg_.identity(common, own);
    own = text_digest(own);  // the connection is open to anybody who can reach the port, and the text has environment variables in it
    Inventory mine;
    uint32_t type = 0;
    uint64_t job = 0;
    std::vector<uint8_t> body;
    const auto end = Clock::now() + std::chrono::milliseconds(cfg_.connect_ms);
    const std::string lost = "rank " + std::to_string(1 - cfg_.shape.rank) + " did not answer. Is AF_SESSION_DISK=1 set there too?";

    max_msg_ = 1u << 20;  // anybody on the network can connect
    if (cfg_.shape.world < 2) {
        if (why.empty()) why = open_store(common, own, "", mine);
        if (!why.empty()) return why;
        mine = vote_inventory(mine, nullptr);
        if (const int e = store_->keep(mine)) return std::string("cannot write the manifest: ") + std::strerror(-e);
    } else if (cfg_.shape.rank == 0) {
        std::string peer_own;
        // A client that has left again between poll() and accept() must not make this thread wait
        ::fcntl(cfg_.listen_fd, F_SETFL, ::fcntl(cfg_.listen_fd, F_GETFL) | O_NONBLOCK);
        for (;;) {
            if (stop_ || Clock::now() > end) return lost;
            struct pollfd f = {cfg_.listen_fd, POLLIN, 0};
            if (::poll(&f, 1, 200) <= 0) continue;
            sock_ = ::accept(cfg_.listen_fd, nullptr, nullptr);
            if (sock_ < 0) continue;
            tune_socket(sock_);
            ::fcntl(sock_, F_SETFD, FD_CLOEXEC);
            ::fcntl(sock_, F_SETFL, ::fcntl(sock_, F_GETFL) & ~O_NONBLOCK);  // some systems hand the listener's flag on
            if (receive(type, job, body, 5000) && type == MSG_HELLO) break;
            ::close(sock_);  // not one of us
            sock_ = -1;
        }
        max_msg_ = 256u << 20;
        ByteIn in(body.data(), body.size());
        const std::string peer_common = in.str();
        peer_own = in.str();
        const std::string peer_why = in.str();
        if (why.empty() && !peer_why.empty()) why = "rank 1: " + peer_why;
        if (why.empty() && peer_common != common) why = "the ranks differ: " + first_difference(common, peer_common);
        if (why.empty()) why = open_store(common, own, peer_own, mine);
        ByteOut o;
        o.str(why);
        o.str(why.empty() ? own : "");
        if (!send(MSG_WELCOME, 0, o.b) || !why.empty()) return why.empty() ? lost : why;
        if (!receive(type, job, body, cfg_.connect_ms) || type != MSG_INVENTORY) return lost;
        ByteIn inv(body.data(), body.size());
        why = inv.str();
        if (!why.empty()) return "rank 1: " + why;
        const Inventory theirs = get_inventory(inv);
        others_ = std::max(others_, inv.pod<uint64_t>());
        if (!inv.ok) return lost;
        mine = vote_inventory(mine, &theirs);
        Inventory lean = mine;  // rank 1 needs no text
        for (auto& c : lean.ckpts) { c.tail.clear(); c.spans.clear(); }
        ByteOut k;
        put_inventory(k, lean);
        if (!send(MSG_KEEP, 0, k.b)) return lost;
        if (const int e = store_->keep(mine)) return std::string("cannot write the manifest: ") + std::strerror(-e);
        if (!receive(type, job, body, cfg_.connect_ms) || type != MSG_READY) return lost;
        ByteIn r(body.data(), body.size());
        why = r.str();
        peer_free_ = r.pod<int64_t>();
        if (!why.empty()) return "rank 1: " + why;
    } else {
        while (sock_ < 0) {
            if (stop_ || Clock::now() > end) return lost;
            sock_ = connect_to(cfg_.host, cfg_.port);
            if (sock_ < 0) std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        tune_socket(sock_);
        ByteOut hello;
        hello.str(common);
        hello.str(own);
        hello.str(why);
        if (!send(MSG_HELLO, 0, hello.b) || !receive(type, job, body, cfg_.connect_ms) || type != MSG_WELCOME) return why.empty() ? lost : why;
        max_msg_ = 256u << 20;
        ByteIn w(body.data(), body.size());
        const std::string refused = w.str(), own0 = w.str();
        if (!refused.empty()) return refused;
        why = open_store(common, own0, own, mine);
        ByteOut o;
        o.str(why);
        put_inventory(o, mine);
        o.pod(others_);
        if (!send(MSG_INVENTORY, 0, o.b) || !why.empty()) return why.empty() ? lost : why;
        if (!receive(type, job, body, cfg_.connect_ms) || type != MSG_KEEP) return lost;
        ByteIn k(body.data(), body.size());
        mine = get_inventory(k);
        if (!k.ok) return lost;
        if (const int e = store_->keep(mine)) why = std::string("cannot write the manifest: ") + std::strerror(-e);
        ByteOut r;
        r.str(why);
        r.pod(store_->free_bytes());
        if (!send(MSG_READY, 0, r.b) || !why.empty()) return why.empty() ? lost : why;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (cfg_.shape.rank == 0) index_.load(mine);
    }
    say("ready: %zu checkpoints in %zu segments at %s", mine.ckpts.size(), mine.segs.size(), store_->dir().c_str());
    return "";
}

void SessionTier::run_net() {
    const std::string why = bring_up();
    if (stop_) return;
    if (!why.empty()) {
        turn_off(why);
        return;
    }
    ready_.store(true, std::memory_order_release);
    update_epoch();
    { std::lock_guard<std::mutex> lk(mu_); }
    cv_.notify_all();
    post({TierEvent::READY, 0, TierErr::NONE, nullptr});
    if (cfg_.shape.world < 2) return;
    uint32_t type;
    uint64_t job;
    std::vector<uint8_t> body;
    while (!stop_ && receive(type, job, body, 0)) handle(type, job, body);
    if (!stop_) turn_off("the other rank has stopped or closed the connection");
}

void SessionTier::handle(uint32_t type, uint64_t id, const std::vector<uint8_t>& body) {
    ByteIn in(body.data(), body.size());
    if (type == MSG_PLAN || type == MSG_SKIP) {
        Plan p;
        p.skip = type == MSG_SKIP;
        if (!p.skip) {
            p.ckpt    = get_ckpt(in);
            p.n_spans = in.pod<uint32_t>();
            for (uint32_t n = in.pod<uint32_t>(); n > 0 && in.ok; --n) p.fresh.push_back(get_seg(in));
            if (!in.ok) return turn_off("a damaged message from the other rank");
        }
        { std::lock_guard<std::mutex> lk(mu_); plans_[id] = std::move(p); }
        cv_.notify_all();
    } else if (type == MSG_DROP) {
        const std::vector<Key16> segs = in.vec<Key16>();
        const std::vector<CkptRef> ckpts = in.vec<CkptRef>();
        if (store_->forget(ckpts, segs) != 0 && store_->broken()) return turn_off("cannot write the manifest");
        store_->unlink(ckpts, segs);
    } else if (type == MSG_COPIED || type == MSG_DONE) {
        const JobPtr j = job(id);
        if (type == MSG_COPIED) {
            if (j) { { std::lock_guard<std::mutex> lk(mu_); j->peer_copied = true; } copied(j); }
            return;
        }
        const TierErr err = static_cast<TierErr>(in.pod<int32_t>());
        const int64_t free = in.pod<int64_t>();
        const bool bad_ckpt = in.pod<uint8_t>() != 0;
        const std::vector<Key16> bad = in.vec<Key16>();
        std::lock_guard<std::mutex> lk(mu_);
        peer_free_ = free;
        if (j) {
            j->peer_err  = err;
            j->bad_ckpt |= bad_ckpt;
            j->bad_segs.insert(j->bad_segs.end(), bad.begin(), bad.end());
            j->peer_done = true;
        }
        cv_.notify_all();
    }
}

// ---- jobs ----

SessionTier::JobPtr SessionTier::new_job(uint64_t id, TierGpu::Lane lane) {
    auto j = std::make_shared<Job>();
    j->id     = id;
    j->lane   = lane;
    j->ticket = static_cast<int>(id % TIER_TICKETS);
    gpu_.mark(j->ticket);
    return j;
}

SessionTier::JobPtr SessionTier::job(uint64_t id) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = jobs_.find(id);
    return it == jobs_.end() ? nullptr : it->second;
}

void SessionTier::queue(const JobPtr& j) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        jobs_[j->id] = j;
        if (j->lane == TierGpu::READ) { reads_.push_back(j); ++reading_; }
        else writes_.push_back(j);
    }
    cv_.notify_all();
}

void SessionTier::finish(const JobPtr& j) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        jobs_.erase(j->id);
        plans_.erase(j->id);
        if (j->lane == TierGpu::READ) --reading_;
    }
    cv_.notify_all();
}

bool SessionTier::idle() const { std::lock_guard<std::mutex> lk(mu_); return jobs_.empty() && drops_.empty(); }

bool SessionTier::can_persist() const {
    if (!ready() || store_->broken()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (static_cast<int>(jobs_.size()) - reading_ >= cfg_.max_writes) return false;
    return failures_ == 0 || Clock::now() >= quiet_until_;
}

bool SessionTier::can_restore() const {
    if (!ready()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    // Cancelled jobs count until both ranks are through with them. So one that hangs in a dying disk is the last one.
    return reading_ < cfg_.max_restores;
}

TierStats SessionTier::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    TierStats s   = stats_;
    s.checkpoints = index_.checkpoints();
    s.segments    = index_.segments();
    s.bytes       = index_.bytes();
    s.jobs        = static_cast<int>(jobs_.size());
    s.ready       = ready();
    return s;
}

uint64_t SessionTier::persist(Persist&& what) {
    if (!can_persist() || what.tokens.empty() || what.phys.size() != what.uids.size() ||
        static_cast<int>(what.phys.size()) != sealed_pages(static_cast<int>(what.tokens.size()), cfg_.shape.page_tokens) + 1) return 0;
    const JobPtr j = new_job(++next_job_, TierGpu::WRITE);
    j->entry = what.entry;
    j->len   = static_cast<int>(what.tokens.size());
    j->phys  = what.phys;
    j->what  = std::move(what);
    queue(j);
    return j->id;
}

void SessionTier::follow_persist(uint64_t id, int entry, int len, std::vector<uint32_t> phys) {
    const JobPtr j = new_job(id, TierGpu::WRITE);
    j->entry = entry;
    j->len   = len;
    j->phys  = std::move(phys);
    queue(j);
}

uint64_t SessionTier::restore(const CkptRef& ref, int entry, const std::vector<uint32_t>& phys, const std::vector<uint8_t>& skip,
                              const std::vector<uint64_t>& uids) {
    if (!can_restore()) return 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const CkptMeta* c = index_.get(ref);
        if (c == nullptr || static_cast<int>(phys.size()) != sealed_pages(c->len, cfg_.shape.page_tokens) + 1) return 0;
        index_.hold(ref);
    }
    const JobPtr j = new_job(++next_job_, TierGpu::READ);
    j->entry = entry;
    j->ref   = ref;
    j->phys  = phys;
    j->skip  = skip;
    j->uids  = uids;
    queue(j);
    return j->id;
}

void SessionTier::follow_restore(uint64_t id, const CkptRef& ref, int entry, std::vector<uint32_t> phys, std::vector<uint8_t> skip) {
    const JobPtr j = new_job(id, TierGpu::READ);
    j->entry = entry;
    j->ref   = ref;
    j->phys  = std::move(phys);
    j->skip  = std::move(skip);
    queue(j);
}

void SessionTier::cancel(uint64_t id) {
    const JobPtr j = job(id);
    if (!j) return;
    {
        std::lock_guard<std::mutex> lk(gate_[j->lane]);
        if (!j->closed && j->begun) gpu_.join(j->lane);
        j->closed = true;
    }
    j->fail(TierErr::CANCELLED);
}

template <typename F> bool SessionTier::on_gpu(Job& j, F&& f) {
    std::lock_guard<std::mutex> lk(gate_[j.lane]);
    if (j.closed) return false;
    if (!j.begun) gpu_.begin(j.lane, j.ticket);
    j.begun = true;
    f();
    return true;
}

// ---- lookup ----

bool SessionTier::find(const std::vector<Key16>& keys, const int32_t* tokens, int n, const std::vector<SessSpan>& spans, int longer_than, Hit& out) const {
    if (!ready()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    const CkptMeta* c = index_.find(keys, tokens, n, spans, longer_than);
    if (c == nullptr) return false;
    out = {c->ref, c->len};
    return true;
}

std::vector<int64_t> SessionTier::resident(const CkptRef& ref, const std::vector<uint64_t>& page_uid, const std::vector<uint32_t>& refcount) const {
    std::vector<int64_t> v;
    std::lock_guard<std::mutex> lk(mu_);
    const CkptMeta* c = index_.get(ref);
    if (c == nullptr) return v;
    for (const auto& r : c->refs) {  // the map is in the order of the pages of a segment, and a long prefix has thousands
        auto it = page_of_.lower_bound({r.seg, r.first});
        for (uint32_t i = 0; i < r.count; ++i) {
            const bool here = it != page_of_.end() && it->first.first == r.seg && it->first.second == r.first + i;
            const bool ok = here && refcount[it->second] > 0 && home_[it->second].uid == page_uid[it->second];
            v.push_back(ok ? static_cast<int64_t>(it->second) : -1);
            if (here) ++it;
        }
    }
    return v;
}

std::vector<CkptRef> SessionTier::forget(const std::vector<int32_t>& tokens, const std::vector<SessSpan>& spans) {
    const int n = static_cast<int>(tokens.size());
    std::vector<Key16> keys;
    extend_page_keys(tokens.data(), n, spans, cfg_.shape.page_tokens, keys);
    Drop d;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& kv : jobs_) {
            const Persist& w = kv.second->what;  // empty for a read
            if (!w.tokens.empty() && w.tokens.size() <= tokens.size() && w.spans.size() <= spans.size() &&
                std::equal(w.tokens.begin(), w.tokens.end(), tokens.begin()) && std::equal(w.spans.begin(), w.spans.end(), spans.begin())) kv.second->unwanted = true;
        }
        d.ckpts = index_.prefixes(keys, tokens.data(), n, spans);
        if (d.ckpts.empty()) return {};
        std::vector<Key16> pages_in;
        for (const auto& c : d.ckpts) for (const auto& r : index_.get(c)->refs) pages_in.push_back(r.seg);
        index_.remove(d.ckpts, d.segs);
        for (const auto& s : pages_in) index_.condemn(s);  // other checkpoints may still have pages in them
        drops_.push_back(d);
    }
    cv_.notify_all();
    update_epoch();
    say("%zu stored prefixes of a damaged text are deleted", d.ckpts.size());
    return d.ckpts;
}

// The caller holds mu_
void SessionTier::remember_pages(const std::vector<uint32_t>& phys, const std::vector<uint64_t>& uids, const std::vector<SegRef>& refs) {
    if (cfg_.dedup == 0) return;
    size_t p = 0;
    for (const auto& r : refs) {
        for (uint32_t i = 0; i < r.count && p < phys.size(); ++i, ++p) {
            if (phys[p] >= home_.size()) continue;
            Home& h = home_[phys[p]];
            const auto old = page_of_.find({h.at.seg, h.at.first});
            if (old != page_of_.end() && old->second == phys[p]) page_of_.erase(old);
            h = {uids[p], {r.seg, r.first + i, 1}};
            page_of_[{r.seg, r.first + i}] = phys[p];
        }
    }
}

// ---- I/O threads and staging ----

void SessionTier::run_io() {
    for (;;) {
        std::function<void()> t;
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            io_cv_.wait(lk, [&] { return io_stop_ || !tasks_[0].empty() || !tasks_[1].empty(); });
            auto& q = tasks_[TierGpu::READ].empty() ? tasks_[TierGpu::WRITE] : tasks_[TierGpu::READ];
            if (q.empty()) return;
            t = std::move(q.front());
            q.pop_front();
        }
        t();
    }
}

int SessionTier::take(TierGpu::Lane lane) {
    std::unique_lock<std::mutex> lk(io_mu_);
    buf_cv_.wait(lk, [&] { return !buf_[lane].free.empty(); });  // tasks always give theirs back
    const int b = buf_[lane].free.back();
    buf_[lane].free.pop_back();
    return b;
}

void SessionTier::give(TierGpu::Lane lane, int b) {
    { std::lock_guard<std::mutex> lk(io_mu_); buf_[lane].free.push_back(b); }
    buf_cv_.notify_all();
}

void SessionTier::submit(const JobPtr& j, std::function<TierErr()> work) {
    { std::lock_guard<std::mutex> lk(j->mu); ++j->tasks; }
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        tasks_[j->lane].push_back([j, work = std::move(work)] {
            const TierErr e = work();
            std::lock_guard<std::mutex> l(j->mu);
            if (e != TierErr::NONE && j->err == TierErr::NONE) j->err = e;
            --j->tasks;
            j->cv.notify_all();
        });
    }
    io_cv_.notify_one();
}

void SessionTier::wait_tasks(Job& j) {
    std::unique_lock<std::mutex> lk(j.mu);
    j.cv.wait(lk, [&] { return j.tasks == 0; });
}

// Before a batch of a write: gives way to restores, and keeps to AF_SESSION_WRITE_MIBS
void SessionTier::pace(uint64_t bytes) {
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_for(lk, std::chrono::seconds(2), [&] { return stop_ || off_ || reading_ == 0; });
    }
    const int64_t mibs = af(AF_SESSION_WRITE_MIBS);
    if (mibs <= 0) return;
    const auto now = Clock::now();
    next_write_ = std::max(next_write_, now);
    if (next_write_ > now) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_until(lk, next_write_, [&] { return stop_ || off_; });
    }
    next_write_ += std::chrono::microseconds(static_cast<int64_t>(static_cast<double>(bytes) / (static_cast<double>(mibs) * 1.048576)));
}

// ---- persist ----

void SessionTier::run_writer() {
    for (;;) {
        JobPtr j;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !writes_.empty() || !drops_.empty(); });
            if (!drops_.empty()) {  // also before the end, or the next start finds them again
                const Drop d = drops_.front();
                lk.unlock();
                drop(d.ckpts, d.segs);
                lk.lock();
                drops_.pop_front();
                continue;
            }
            if (stop_) return;
            j = writes_.front();
            writes_.pop_front();
        }
        if (cfg_.shape.rank != 0) { follow_plan(j); finish(j); continue; }
        const TierErr err = do_persist(j);
        finish(j);  // before the event, after which the scheduler may sleep: it has to see that there is room for the next write
        post({err == TierErr::NONE || err == TierErr::SKIPPED ? TierEvent::STORED : TierEvent::NOT_STORED, j->id, err, nullptr});
    }
}

void SessionTier::copied(const JobPtr& j) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (j->copied_posted || !j->own_copied || !j->peer_copied) return;
        j->copied_posted = true;
    }
    post({TierEvent::COPIED, j->id, TierErr::NONE, nullptr});
}

void SessionTier::drop(const std::vector<CkptRef>& ckpts, const std::vector<Key16>& segs) {
    if (ckpts.empty() && segs.empty()) return;
    // The manifest of rank 0 first. If the power goes after it, the vote at the next start removes the rest.
    if (store_->forget(ckpts, segs) != 0 && store_->broken()) return turn_off("cannot write the manifest");
    ByteOut o;
    o.vec(segs);
    o.vec(ckpts);
    send(MSG_DROP, 0, o.b);
    store_->unlink(ckpts, segs);
}

// Names the files, finds pages that are stored already and makes room for the rest
TierErr SessionTier::make_plan(Job& j, Plan& p) {
    const int P = cfg_.shape.page_tokens, n = sealed_pages(j.len, P);
    const Persist& w = j.what;
    extend_page_keys(w.tokens.data(), j.len, w.spans, P, j.keys);
    CkptMeta& c = p.ckpt;
    c.ref      = {checkpoint_key(w.tokens.data(), j.len, w.spans, P, j.keys), random_key16().a};
    c.len      = j.len;
    c.kind     = w.kind;
    c.mtp_valid = w.mtp_valid;
    c.mode_tag = w.mode_tag;
    if (n > 0) c.last_key = j.keys.back();
    c.tail.assign(w.tokens.begin() + n * P, w.tokens.end());
    c.spans    = tail_spans(w.spans, n * P, j.len);
    c.used     = unix_now();
    p.n_spans  = static_cast<uint32_t>(w.spans.size());

    const int64_t own_free = store_->free_bytes();
    std::vector<CkptRef> victims;
    std::vector<Key16> gone;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (index_.has(c.ref.id)) return TierErr::SKIPPED;
        const int64_t free = std::min(own_free, peer_free_);
        for (int i = 0; i < n; ++i) {
            const uint32_t phys = w.phys[static_cast<size_t>(i)];
            SegRef at;
            bool found = false;
            if (cfg_.dedup > 0 && phys < home_.size() && home_[phys].uid == w.uids[static_cast<size_t>(i)]) {
                const SegMeta* s = index_.segment(home_[phys].at.seg);
                at    = home_[phys].at;
                found = s != nullptr && s->keys[at.first] == j.keys[static_cast<size_t>(i)];
            }
            if (!found && cfg_.dedup > 1) found = index_.page(j.keys[static_cast<size_t>(i)], at);
            if (!found) {
                if (c.refs.empty() || p.fresh.empty() || c.refs.back().seg != p.fresh.back().id || p.fresh.back().keys.size() == SESS_SEG_PAGES) {
                    p.fresh.push_back({random_key16(), i, {}, 0});
                }
                at = {p.fresh.back().id, static_cast<uint32_t>(p.fresh.back().keys.size()), 1};
                p.fresh.back().keys.push_back(j.keys[static_cast<size_t>(i)]);
            }
            if (!c.refs.empty() && c.refs.back().seg == at.seg && c.refs.back().first + c.refs.back().count == at.first) ++c.refs.back().count;
            else c.refs.push_back({at.seg, at.first, 1});
        }
        CkptHeader h{};
        uint64_t need = layout_checkpoint(cfg_.shape, j.len, p.n_spans, c.refs.size(), h);
        if (need == 0) return TierErr::SKIPPED;
        for (auto& s : p.fresh) need += s.bytes = seg_file_bytes(cfg_.shape, static_cast<int>(s.keys.size()));
        index_.hold_segments(c.refs);
        const uint64_t budget = cfg_.budget > others_ ? cfg_.budget - others_ : 0;
        const int64_t  room   = static_cast<int64_t>(index_.bytes()) + free - static_cast<int64_t>(cfg_.floor);  // gives way to other programs
        if (!index_.pick_victims(need, std::min<uint64_t>(budget, static_cast<uint64_t>(std::max<int64_t>(0, room))), victims)) {
            index_.release_segments(c.refs, gone);  // nothing was removed, so none is unused
            return TierErr::FULL;
        }
        if (!victims.empty()) {
            index_.remove(victims, gone);
            stats_.evicted += victims.size();
        }
    }
    if (!victims.empty()) update_epoch();
    drop(victims, gone);
    p.skip = false;
    return TierErr::NONE;
}

TierErr SessionTier::do_persist(const JobPtr& j) {
    Plan p;
    TierErr err = j->failed() ? TierErr::CANCELLED : (off_ || store_->broken()) ? TierErr::OFF : make_plan(*j, p);
    if (err != TierErr::NONE) {
        send(MSG_SKIP, j->id, {});
        // Rank 1 has not touched the pages and will not
        { std::lock_guard<std::mutex> lk(mu_); j->own_copied = j->peer_copied = true; }
        copied(j);
    } else {
        ByteOut o;
        CkptMeta lean = p.ckpt;  // rank 1 needs no text
        lean.tail.clear();
        lean.spans.clear();
        put_meta(o, lean);
        o.pod(p.n_spans);
        o.pod(static_cast<uint32_t>(p.fresh.size()));
        for (const auto& s : p.fresh) put_meta(o, s);
        send(MSG_PLAN, j->id, o.b);

        err = write_files(j, p.ckpt, p.fresh, p.n_spans);
        bool peer_ok = true;
        if (cfg_.shape.world > 1) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || off_ || j->peer_done; });
            peer_ok = j->peer_done && j->peer_err == TierErr::NONE;
            if (err == TierErr::NONE && !peer_ok) err = j->peer_done ? j->peer_err : TierErr::LINK;
        }
        std::vector<CkptRef> old;
        std::vector<Key16> unused, gone;
        // In the meantime forget() may have come, or a restore may have found one of the shared segments damaged. The caller holds mu_.
        const auto verdict = [&] {
            if (j->unwanted) return TierErr::CANCELLED;
            const bool intact = std::all_of(p.ckpt.refs.begin(), p.ckpt.refs.end(), [&](const SegRef& r) {
                return index_.segment(r.seg) != nullptr || std::any_of(p.fresh.begin(), p.fresh.end(), [&](const SegMeta& s) { return s.id == r.seg; });
            });
            return intact ? TierErr::NONE : TierErr::DAMAGED;
        };
        if (err == TierErr::NONE) { std::lock_guard<std::mutex> lk(mu_); err = verdict(); }
        if (err == TierErr::NONE && store_->commit(p.ckpt.ref) != 0) err = TierErr::IO;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (err == TierErr::NONE) err = verdict();  // during the commit, which is taken back below
            if (err == TierErr::NONE) {
                p.ckpt.committed = true;
                index_.add(p.fresh, p.ckpt);
                remember_pages(j->what.phys, j->what.uids, p.ckpt.refs);
                old = index_.superseded(j->keys, j->what.tokens.data(), j->len, j->what.spans);
                index_.remove(old, gone);  // under the same lock, or a restore could begin to read one of them
                ++stats_.writes;
                stats_.write_bytes += p.ckpt.bytes;
                for (const auto& s : p.fresh) stats_.write_bytes += s.bytes;
                failures_ = 0;
            }
            index_.release_segments(p.ckpt.refs, unused);
        }
        if (err == TierErr::NONE) {
            update_epoch();
            drop(old, gone);
        } else if (!stop_ && !off_) {
            std::vector<Key16> segs;
            for (const auto& s : p.fresh) segs.push_back(s.id);
            segs.insert(segs.end(), unused.begin(), unused.end());
            drop({p.ckpt.ref}, segs);
        }
    }
    if (store_->broken() && !off_) turn_off("cannot write the manifest");
    if (err != TierErr::NONE && err != TierErr::SKIPPED && err != TierErr::CANCELLED) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.write_failures;
        ++failures_;
        const int wait = std::min(600, 15 << std::min(failures_, 6));
        quiet_until_ = Clock::now() + std::chrono::seconds(wait);
        if (!stop_ && !off_) say("a checkpoint of %d tokens was not stored (%s). Next attempt in %d s", j->len, tier_err_name(err), wait);
    }
    return err;
}

void SessionTier::follow_plan(const JobPtr& j) {
    Plan p;
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || off_ || plans_.count(j->id) != 0; });
        const auto it = plans_.find(j->id);
        if (it == plans_.end() || it->second.skip) return;
        p = std::move(it->second);
    }
    if (p.ckpt.len != j->len) j->fail(TierErr::IO);
    const TierErr err = write_files(j, p.ckpt, p.fresh, p.n_spans);
    ByteOut o;
    o.pod(static_cast<int32_t>(err));
    o.pod(store_->free_bytes());
    o.pod(uint8_t{0});
    o.vec(std::vector<Key16>());
    if (!stop_) send(MSG_DONE, j->id, o.b);
    if (store_->broken()) turn_off("cannot write the manifest");
}

// Writes and names all files of a checkpoint and lists them in this rank's manifest. Leaves nothing behind on failure.
TierErr SessionTier::write_files(const JobPtr& j, CkptMeta& c, std::vector<SegMeta>& fresh, uint32_t n_spans) {
    static constexpr auto W = TierGpu::WRITE;
    const SessShape& shape = cfg_.shape;
    const size_t stride = shape.stride();
    std::vector<std::shared_ptr<OutFile>> files;
    auto stopped = [&] { return stop_ || off_ || j->failed(); };

    auto open_file = [&](const std::string& name, bool seg, uint64_t bytes) -> std::shared_ptr<OutFile> {
        auto f = std::make_shared<OutFile>(store_->fs());
        f->name = name;
        f->seg  = seg;
        files.push_back(f);
        const int e = f->block ? store_->create(name, bytes, f->fd) : -ENOMEM;
        if (e != 0) { j->fail(e == -ENOSPC || e == -EDQUOT ? TierErr::FULL : TierErr::IO); return nullptr; }
        return f;
    };
    // Launches a copy into a staging buffer and hands the buffer to an I/O thread, which waits for the copy
    auto copy_out = [&](const std::shared_ptr<OutFile>& f, uint64_t off, size_t bytes, std::function<void(uint8_t*)> launch, std::function<void(uint8_t*)> check) {
        pace(bytes);
        const int b = take(W);
        uint8_t* mem = buffer(W, b);
        if (stopped() || !on_gpu(*j, [&] { launch(mem); gpu_.fence(W, b); })) { give(W, b); j->fail(TierErr::CANCELLED); return false; }
        { std::lock_guard<std::mutex> lk(j->mu); ++j->copies; }
        Job* job = j.get();
        submit(j, [this, job, f, b, mem, off, bytes, check] {
            gpu_.wait(W, b);
            { std::lock_guard<std::mutex> lk(job->mu); --job->copies; job->cv.notify_all(); }
            int e = 0;
            if (!job->failed()) { check(mem); e = f->fs.write(f->fd, mem, bytes, off); }
            give(W, b);
            return e == 0 ? TierErr::NONE : e == -ENOSPC || e == -EDQUOT ? TierErr::FULL : TierErr::IO;
        });
        // One copy at a time, so that the tier takes little memory bandwidth from the model
        std::unique_lock<std::mutex> lk(j->mu);
        j->cv.wait(lk, [&] { return j->copies == 0; });
        return true;
    };

    for (auto& s : fresh) {
        const int n = static_cast<int>(s.keys.size());
        s.bytes = seg_file_bytes(shape, n);
        if (stopped()) { j->fail(TierErr::CANCELLED); break; }
        if (s.first_page < 0 || s.first_page + n >= static_cast<int>(j->phys.size())) { j->fail(TierErr::IO); break; }
        const auto f = open_file(SessionStore::seg_name(s.id), true, s.bytes);
        if (!f) break;
        SegHeader& h = f->sh();
        h.id = s.id;
        h.first_page = s.first_page;
        h.n_pages = n;
        std::copy(s.keys.begin(), s.keys.end(), h.keys);
        for (int at = 0; at < n;) {
            const int k = std::min(n - at, static_cast<int>(pages_per_buf_));
            const uint32_t* phys = j->phys.data() + s.first_page + at;
            if (!copy_out(f, SESS_BLOCK + static_cast<uint64_t>(at) * stride, k * stride,
                          [&](uint8_t* m) { gpu_.gather(W, phys, k, m, stride); },
                          [f, k, at, stride, n_b = shape.page_bytes](uint8_t* m) {
                              for (int i = 0; i < k; ++i) {
                                  std::memset(m + i * stride + n_b, 0, stride - n_b);
                                  f->sh().crc[at + i] = crc32c(m + i * stride, n_b);
                              }
                          })) break;
            at += k;
        }
    }

    std::shared_ptr<OutFile> ck;
    if (!stopped()) {
        auto probe = std::make_unique<CkptHeader>();
        c.bytes = layout_checkpoint(shape, j->len, n_spans, c.refs.size(), *probe);
        ck = open_file(SessionStore::ckpt_name(c.ref), false, c.bytes);
        if (ck) {
            CkptHeader& h = ck->ch();
            std::memcpy(h.sec, probe->sec, sizeof(h.sec));
            h.ref = c.ref; h.len = c.len; h.kind = c.kind; h.mtp_valid = c.mtp_valid; h.mode_tag = c.mode_tag;
            for (int s = 0; s < SEC_COUNT && !stopped(); ++s) {
                const auto sec = h.sec[s];
                const void* host = s == SEC_TOKENS ? static_cast<const void*>(j->what.tokens.data()) : s == SEC_SPANS ? static_cast<const void*>(j->what.spans.data())
                                 : s == SEC_REFS ? static_cast<const void*>(c.refs.data()) : nullptr;
                for (uint64_t at = 0; at < sec.len; at += SESS_PIECE) {
                    const size_t n = static_cast<size_t>(std::min<uint64_t>(SESS_PIECE, sec.len - at));
                    const uint32_t slot = sec.first_crc + static_cast<uint32_t>(at / SESS_PIECE);
                    if (!copy_out(ck, sec.off + at, sess_round(n),
                                  [&](uint8_t* m) {
                                      if (host != nullptr) return;
                                      if (s == SEC_TAIL) gpu_.gather(W, &j->phys.back(), 1, m, stride);
                                      else gpu_.state(W, j->entry, static_cast<SessSection>(s), at, m, n, true);
                                  },
                                  [ck, slot, n, from = host == nullptr ? nullptr : static_cast<const uint8_t*>(host) + at](uint8_t* m) {
                                      if (from != nullptr) std::memcpy(m, from, n);
                                      std::memset(m + n, 0, sess_round(n) - n);
                                      ck->ch().crc[slot] = crc32c(m, n);
                                  })) break;
                }
            }
        }
    }

    // All copies have completed, so the pages and the entry are free
    bool closed;
    { std::lock_guard<std::mutex> lk(gate_[W]); closed = j->closed; j->closed = true; }
    if (!closed) {
        { std::lock_guard<std::mutex> lk(mu_); j->own_copied = true; if (shape.world < 2) j->peer_copied = true; }
        if (shape.rank == 0) copied(j);
        else send(MSG_COPIED, j->id, {});
    }
    wait_tasks(*j);
    if (!gpu_.sound()) j->fail(TierErr::LINK);

    bool segs = false;
    for (auto& f : files) {
        if (j->failed()) break;
        if (f->seg) store_->seal(f->sh());
        else store_->seal(f->ch());
        int e = f->fs.write(f->fd, f->block.get(), SESS_BLOCK, 0);
        if (e == 0) {
            const int fd = f->fd;
            f->fd = -1;
            e = store_->finish(fd, f->name, f->seg);
            f->named = e == 0;
        }
        if (e != 0) j->fail(e == -ENOSPC || e == -EDQUOT ? TierErr::FULL : TierErr::IO);
        segs |= f->seg;
    }
    if (!j->failed()) if (store_->sync_names(segs, true) != 0) j->fail(TierErr::IO);
    if (!j->failed()) if (const int e = store_->add(fresh, c)) j->fail(e == -ENOSPC ? TierErr::FULL : TierErr::IO);
    if (j->failed()) {
        for (auto& f : files) {
            if (!f->named) store_->discard(f->fd, f->name);
            else store_->fs().unlink(store_->dir() + (f->seg ? "/seg/" : "/ckpt/") + f->name);
        }
    }
    std::lock_guard<std::mutex> lk(j->mu);
    return j->err;
}

// ---- restore ----

void SessionTier::run_reader() {
    for (;;) {
        JobPtr j;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !reads_.empty(); });
            if (stop_) return;
            j = reads_.front();
            reads_.pop_front();
        }
        do_restore(j);
        finish(j);
    }
}

void SessionTier::do_restore(const JobPtr& j) {
    auto out = std::make_shared<TierRestored>();
    TierErr err = off_ ? TierErr::OFF : read_files(j, *out);
    wait_tasks(*j);
    { std::lock_guard<std::mutex> lk(j->mu); if (j->err != TierErr::NONE) err = j->err; }  // the first one says what is wrong

    if (cfg_.shape.rank != 0) {
        ByteOut o;
        o.pod(static_cast<int32_t>(err));
        o.pod(store_->free_bytes());
        std::vector<Key16> bad;
        bool bad_ckpt;
        { std::lock_guard<std::mutex> lk(mu_); bad = j->bad_segs; bad_ckpt = j->bad_ckpt; }
        o.pod(static_cast<uint8_t>(bad_ckpt));
        o.vec(bad);
        if (!stop_) send(MSG_DONE, j->id, o.b);
        return;
    }

    // One verdict for both ranks. Either of them may be the one that failed.
    std::vector<CkptRef> victims;
    std::vector<Key16> gone;
    {
        std::unique_lock<std::mutex> lk(mu_);
        if (cfg_.shape.world > 1) {
            cv_.wait(lk, [&] { return stop_ || off_ || j->peer_done; });
            if (err == TierErr::NONE || (err != TierErr::DAMAGED && j->peer_err == TierErr::DAMAGED)) err = j->peer_done ? j->peer_err : TierErr::LINK;
        }
        index_.release(j->ref);
        if (j->bad_ckpt) victims.push_back(j->ref);
        for (const auto& s : j->bad_segs) for (const auto& u : index_.users(s)) victims.push_back(u);
        std::sort(victims.begin(), victims.end());
        victims.erase(std::unique(victims.begin(), victims.end()), victims.end());
        index_.remove(victims, gone);
        for (const auto& s : j->bad_segs) index_.condemn(s);  // one that a checkpoint in the making holds is still there
        bool cancelled;
        { std::lock_guard<std::mutex> l(gate_[TierGpu::READ]); cancelled = j->closed; j->closed = true; }
        if (cancelled) err = TierErr::CANCELLED;
        if (err == TierErr::NONE) {
            remember_pages(j->phys, j->uids, j->refs);
            index_.touch(j->ref, unix_now());
            ++stats_.restores;
            stats_.restored_tokens += out->tokens.size();
            stats_.restore_ms += std::chrono::duration<double, std::milli>(Clock::now() - j->since).count();
        } else if (err != TierErr::CANCELLED) {
            ++stats_.restore_failures;
        }
    }
    // The request does not wait for the clean-up below
    post({err == TierErr::NONE ? TierEvent::RESTORED : TierEvent::NOT_RESTORED, j->id, err, err == TierErr::NONE ? out : nullptr});
    if (err != TierErr::NONE && err != TierErr::CANCELLED && !stop_ && !off_) say("a stored prefix could not be read (%s), the prompt is computed instead", tier_err_name(err));
    if (!victims.empty()) {
        update_epoch();
        say("%zu stored prefixes with damaged files are deleted", victims.size());
        drop(victims, gone);
    } else if (err == TierErr::NONE && !store_->broken()) {
        store_->touch(j->ref, unix_now());
    }
}

TierErr SessionTier::read_files(const JobPtr& j, TierRestored& out) {
    static constexpr auto R = TierGpu::READ;
    const SessShape& shape = cfg_.shape;
    const size_t stride = shape.stride();
    SessFs& fs = store_->fs();
    auto bad_file = [&](TierErr e) {
        if (e == TierErr::DAMAGED) { std::lock_guard<std::mutex> lk(mu_); j->bad_ckpt = true; }
        return e;
    };
    auto stopped = [&] { return stop_ || off_ || j->failed(); };
    if (stopped()) return TierErr::CANCELLED;

    struct File {
        SessFs& fs;
        int fd;
        File(SessFs& f, const std::string& path) : fs(f), fd(f.open(path, SessFs::READ, true)) {}
        File(const File&) = delete;
        ~File() { if (fd >= 0) fs.close(fd); }
    };
    const auto ck = std::make_shared<File>(fs, store_->ckpt_path(j->ref));
    if (ck->fd < 0) return bad_file(from_errno(ck->fd));

    // The parts that stay on the host, on this thread
    auto h = std::make_shared<CkptHeader>();
    std::vector<uint8_t> host[3];
    TierErr err = TierErr::NONE;
    {
        const int b = take(R);
        uint8_t* m = buffer(R, b);
        const int64_t got = fs.read(ck->fd, m, SESS_BLOCK, 0);
        std::memcpy(h.get(), m, SESS_BLOCK);
        if (got < 0) err = from_errno(static_cast<int>(got));
        else if (got != SESS_BLOCK || !store_->check(*h, j->ref).empty()) err = TierErr::DAMAGED;
        for (int s = SEC_TOKENS; s <= SEC_REFS && err == TierErr::NONE; ++s) {
            const auto sec = h->sec[s];
            host[s].resize(sec.len);
            for (uint64_t at = 0; at < sec.len && err == TierErr::NONE; at += SESS_PIECE) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(SESS_PIECE, sec.len - at));
                const int64_t k = fs.read(ck->fd, m, sess_round(n), sec.off + at);
                if (k < 0) err = from_errno(static_cast<int>(k));
                else if (static_cast<size_t>(k) < n || crc32c(m, n) != h->crc[sec.first_crc + at / SESS_PIECE]) err = TierErr::DAMAGED;
                else std::memcpy(host[s].data() + at, m, n);
            }
        }
        give(R, b);
    }
    if (err != TierErr::NONE) return bad_file(err);

    j->refs.resize(host[SEC_REFS].size() / sizeof(SegRef));
    if (!j->refs.empty()) std::memcpy(j->refs.data(), host[SEC_REFS].data(), host[SEC_REFS].size());
    const int n_pages = sealed_pages(h->len, shape.page_tokens);
    uint64_t total = 0;
    for (const auto& r : j->refs) { total += r.count; if (r.count == 0 || r.first + uint64_t{r.count} > SESS_SEG_PAGES) return bad_file(TierErr::DAMAGED); }
    if (total != static_cast<uint64_t>(n_pages) || j->phys.size() != total + 1 || j->skip.size() != j->phys.size()) return bad_file(TierErr::DAMAGED);

    auto keys = std::make_shared<std::vector<Key16>>();  // what the pages must be, known on rank 0
    if (shape.rank == 0) {
        out.tokens.resize(static_cast<size_t>(h->len));
        std::memcpy(out.tokens.data(), host[SEC_TOKENS].data(), host[SEC_TOKENS].size());
        out.spans.resize(host[SEC_SPANS].size() / sizeof(SessSpan));
        if (!out.spans.empty()) std::memcpy(out.spans.data(), host[SEC_SPANS].data(), host[SEC_SPANS].size());
        out.kind      = static_cast<uint8_t>(h->kind);
        out.mtp_valid = h->mtp_valid != 0;
        out.mode_tag  = h->mode_tag;
        extend_page_keys(out.tokens.data(), h->len, out.spans, shape.page_tokens, *keys);
        if (checkpoint_key(out.tokens.data(), h->len, out.spans, shape.page_tokens, *keys) != j->ref.id) return bad_file(TierErr::DAMAGED);
    }

    // The rest goes to the device, one buffer per task
    int page = 0;
    for (const auto& r : j->refs) {
        auto seg = std::make_shared<InSeg>(fs, r.seg);
        for (uint32_t at = 0; at < r.count && !stopped();) {
            if (j->skip[static_cast<size_t>(page) + at]) { ++at; continue; }
            uint32_t k = 1;
            while (k < pages_per_buf_ && at + k < r.count && !j->skip[static_cast<size_t>(page) + at + k]) ++k;
            const int b = take(R);
            const int first = page + static_cast<int>(at);
            const uint32_t slot = r.first + at;
            Job* job = j.get();
            submit(j, [this, job, seg, keys, b, first, slot, k, stride] {
                uint8_t* m = buffer(R, b);
                TierErr e = job->failed() ? TierErr::CANCELLED : seg->load(*store_);
                if (e == TierErr::NONE && slot + k > static_cast<uint32_t>(seg->head().n_pages)) e = TierErr::DAMAGED;
                if (e == TierErr::NONE) {
                    const int64_t got = seg->fs.read(seg->fd, m, k * stride, SESS_BLOCK + static_cast<uint64_t>(slot) * stride);
                    if (got < 0) e = from_errno(static_cast<int>(got));
                    else if (static_cast<size_t>(got) != k * stride) e = TierErr::DAMAGED;
                }
                for (uint32_t i = 0; i < k && e == TierErr::NONE; ++i) {
                    if (crc32c(m + i * stride, cfg_.shape.page_bytes) != seg->head().crc[slot + i]) e = TierErr::DAMAGED;
                    if (!keys->empty() && (*keys)[static_cast<size_t>(first) + i] != seg->head().keys[slot + i]) e = TierErr::DAMAGED;
                }
                if (e == TierErr::DAMAGED) { std::lock_guard<std::mutex> lk(mu_); job->bad_segs.push_back(seg->id); }
                if (e == TierErr::NONE && !on_gpu(*job, [&] { gpu_.scatter(R, m, stride, job->phys.data() + first, static_cast<int>(k)); gpu_.fence(R, b); })) e = TierErr::CANCELLED;
                if (e == TierErr::NONE) gpu_.wait(R, b);
                give(R, b);
                return e;
            });
            at += k;
        }
        page += static_cast<int>(r.count);
    }
    for (int s = SEC_CONV; s < SEC_COUNT; ++s) {
        const auto sec = h->sec[s];
        for (uint64_t at = 0; at < sec.len && !stopped(); at += SESS_PIECE) {
            const int b = take(R);
            Job* job = j.get();
            submit(j, [this, job, ck, h, b, s, at, sec, stride] {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(SESS_PIECE, sec.len - at));
                uint8_t* m = buffer(R, b);
                TierErr e = job->failed() ? TierErr::CANCELLED : TierErr::NONE;
                if (e == TierErr::NONE) {
                    const int64_t got = ck->fs.read(ck->fd, m, sess_round(n), sec.off + at);
                    if (got < 0) e = from_errno(static_cast<int>(got));
                    else if (static_cast<size_t>(got) < n || crc32c(m, n) != h->crc[sec.first_crc + at / SESS_PIECE]) e = TierErr::DAMAGED;
                }
                if (e == TierErr::DAMAGED) { std::lock_guard<std::mutex> lk(mu_); job->bad_ckpt = true; }
                if (e == TierErr::NONE && !on_gpu(*job, [&] {
                        if (s == SEC_TAIL) gpu_.scatter(R, m, stride, &job->phys.back(), 1);
                        else gpu_.state(R, job->entry, static_cast<SessSection>(s), at, m, n, false);
                        gpu_.fence(R, b);
                    })) e = TierErr::CANCELLED;
                if (e == TierErr::NONE) gpu_.wait(R, b);
                give(R, b);
                return e;
            });
        }
    }
    return stopped() ? TierErr::CANCELLED : TierErr::NONE;
}

} // namespace nc
