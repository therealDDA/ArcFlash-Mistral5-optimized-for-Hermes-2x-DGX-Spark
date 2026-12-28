// Host test for the peer failure path: PeerWatch (process pairs over real TCP sockets), RdmaGuard (fake clock) and af_cpu.
#include "af_cpu.h"
#include "af_peer.h"
#include "af_rdma_guard.h"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sched.h>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void nap(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

struct Bye { uint32_t op, a[6]; };
static bool is_bye(const void* p) { Bye b; std::memcpy(&b, p, sizeof(b)); return b.op == 99; }

static void tcp_pair(int fd[2]) {
    int l = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family      = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t n = sizeof(a);
    if (bind(l, reinterpret_cast<sockaddr*>(&a), n) != 0 || listen(l, 1) != 0) { std::perror("listen"); std::exit(1); }
    getsockname(l, reinterpret_cast<sockaddr*>(&a), &n);
    fd[1] = socket(AF_INET, SOCK_STREAM, 0);
    if (connect(fd[1], reinterpret_cast<sockaddr*>(&a), n) != 0) { std::perror("connect"); std::exit(1); }
    fd[0] = accept(l, nullptr, nullptr);
    close(l);
}

// Runs one function per rank in its own process. Returns exit codes (128 + signal) and seconds until both have ended.
// What they print on stderr goes to a file, where a report of a sanitizer counts as a failure.
struct Result { int code[2]; double sec[2]; };
static Result run_pair(const std::function<void(int fd)>& r0, const std::function<void(int fd)>& r1, double limit = 20.0) {
    int fd[2];
    tcp_pair(fd);
    std::fflush(stdout);
    std::FILE* err = std::tmpfile();
    if (err == nullptr) { std::perror("tmpfile"); std::exit(1); }
    pid_t pid[2];
    const double t0 = now_s();
    for (int r = 0; r < 2; ++r) {
        pid[r] = fork();
        if (pid[r] == 0) {
            close(fd[1 - r]);
            if (dup2(fileno(err), 2) < 0) _exit(99);
            (r == 0 ? r0 : r1)(fd[r]);
            std::exit(0);
        }
    }
    close(fd[0]);
    close(fd[1]);
    Result res{{-1, -1}, {0, 0}};
    for (int left = 2; left > 0;) {
        for (int r = 0; r < 2; ++r) {
            int st = 0;
            if (res.code[r] >= 0 || waitpid(pid[r], &st, WNOHANG) != pid[r]) continue;
            res.code[r] = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
            res.sec[r]  = now_s() - t0;
            --left;
        }
        if (now_s() - t0 > limit) { for (int r = 0; r < 2; ++r) if (res.code[r] < 0) kill(pid[r], SIGKILL); limit = 1e9; }
        nap(2);
    }
    std::rewind(err);
    char line[1000];
    for (int show = 0; std::fgets(line, sizeof(line), err) != nullptr;) {
        if (std::strstr(line, "Sanitizer") != nullptr) { ++fails; show = 40; }
        if (show-- > 0) std::fputs(line, stdout);
    }
    std::fclose(err);
    return res;
}

static PeerWatch::Config cfg(int rank, int fd, int exit_ms = 3000) {
    PeerWatch::Config c;
    c.rank    = rank;
    c.fds     = {fd};
    c.exit_ms = exit_ms;
    if (rank != 0) { c.bye_bytes = sizeof(Bye); c.is_bye = is_bye; }
    af_tcp_keepalive(fd);
    return c;
}

static void test_peer_watch() {
    PeerWatch& w = PeerWatch::get();
    CHECK(!w.fail("not running"));
    CHECK(!af_peer_failed());

    // The peer is killed while this rank sits in a call that only release_gpu can end, as a synchronise on a spinning kernel
    // would. Callbacks must run before the release, and the idle wait after it.
    Result r = run_pair(
        [&](int fd) {
            static std::atomic<int> step{0};
            auto c = cfg(0, fd);
            c.release_gpu   = [] { step = step == 1 ? 2 : 90; };
            c.wait_gpu_idle = [] { while (step < 2) usleep(100); if (step == 2) step = 3; };
            w.on_failure([](const std::string&) { step = step == 0 && af_peer_failed() ? 1 : 91; });
            w.start(c);
            std::atexit([] { std::printf("FAIL atexit ran\n"); });
            while (step < 3) usleep(100);
            if (step != 3) _exit(98);
            PeerWatch::park();
        },
        [&](int) { nap(200); raise(SIGKILL); });
    CHECK(r.code[0] == AF_EXIT_PEER_LOST && r.code[1] == 128 + SIGKILL);
    CHECK(r.sec[0] < 1.0);

    // The same for the worker side
    r = run_pair([&](int) { nap(200); raise(SIGKILL); }, [&](int fd) { w.start(cfg(1, fd)); PeerWatch::park(); });
    CHECK(r.code[1] == AF_EXIT_PEER_LOST && r.sec[1] < 1.0);

    // Neither the callback nor the GPU comes back: the deadline ends the process
    r = run_pair(
        [&](int fd) {
            auto c = cfg(0, fd, 500);
            c.wait_gpu_idle = [] { PeerWatch::park(); };
            w.start(c);
            PeerWatch::park();
        },
        [&](int fd) {
            auto c = cfg(1, fd, 700);
            w.on_failure([](const std::string&) { PeerWatch::park(); });
            w.start(c);
            nap(200);
            w.fail("link error");                        // reaches the other rank through the socket shutdown
            PeerWatch::park();
        });
    CHECK(r.code[0] == AF_EXIT_PEER_LOST && r.code[1] == AF_EXIT_PEER_LOST);
    CHECK(r.sec[0] > 0.65 && r.sec[0] < 1.2 && r.sec[1] > 0.85 && r.sec[1] < 1.7);

    // Orderly shutdown. The farewell is still unread when rank 0 hangs up, and rank 1 keeps working for a while.
    size_t before_bye = 200000;
    const auto bye_and_leave = [&](int fd) {
        w.start(cfg(0, fd));
        nap(100);
        std::vector<char> junk(before_bye, 1);
        Bye b{99, {}};
        w.expect_close();
        if (write(fd, junk.data(), junk.size()) < 0 || write(fd, &b, sizeof(b)) < 0) _exit(97);
        if (w.fail("too late to matter") || af_peer_failed()) _exit(89);
        w.stop();
        close(fd);
    };
    r = run_pair(bye_and_leave, [&](int fd) { w.start(cfg(1, fd)); nap(1500); if (af_peer_failed()) _exit(96); w.stop(); });
    CHECK(r.code[0] == 0 && r.code[1] == 0);
    // ... and here it has been read, but expect_close() follows only just after
    r = run_pair(bye_and_leave, [&](int fd) {
        w.start(cfg(1, fd));
        char b[4096];
        while (read(fd, b, sizeof(b)) > 0) {}
        nap(50);
        w.expect_close();
        nap(300);
        w.stop();
    });
    CHECK(r.code[0] == 0 && r.code[1] == 0);

    // A failed check calls exit(3) in the middle of the work: the code survives, the other rank reports a lost peer. The exit
    // handlers of the CUDA runtime would wait for kernels that wait for the peer.
    r = run_pair([&](int fd) { w.start(cfg(0, fd)); PeerWatch::park(); },
                 [&](int fd) { std::atexit([] { PeerWatch::park(); }); w.start(cfg(1, fd)); nap(100); std::exit(3); });
    CHECK(r.code[0] == AF_EXIT_PEER_LOST && r.code[1] == 3 && r.sec[1] < 1.0);

    // Rank 1 works through a long queue of small commands while rank 0 has said goodbye and left. The watch thread looks for the
    // farewell in the same socket that the main thread reads in tiny pieces, and the rest of the queue takes longer than any
    // grace period.
    r = run_pair(
        [&](int fd) {
            w.start(cfg(0, fd));
            std::vector<Bye> q(10000, Bye{1, {}});
            q.push_back(Bye{99, {}});
            w.expect_close();
            const char* p = reinterpret_cast<const char*>(q.data());
            for (size_t n = 0; n < q.size() * sizeof(Bye);) { ssize_t k = write(fd, p + n, q.size() * sizeof(Bye) - n); if (k <= 0) _exit(88); n += static_cast<size_t>(k); }
            w.stop();
            close(fd);
        },
        [&](int fd) {
            w.start(cfg(1, fd));
            Bye b;
            do {
                for (size_t o = 0; o < sizeof(b); o += 4) {
                    if (recv(fd, reinterpret_cast<char*>(&b) + o, 4, MSG_WAITALL) != 4) _exit(87);
                    for (const double t = now_s(); now_s() - t < 20e-6;) {}
                }
            } while (b.op != 99);
            w.expect_close();
            if (af_peer_failed()) _exit(86);
            w.stop();
        });
    CHECK(r.code[0] == 0 && r.code[1] == 0 && r.sec[1] > 1.4);

    // The orderly shutdown itself hangs after the peer has left: close_ms ends it, on both sides
    r = run_pair(
        [&](int fd) { auto c = cfg(0, fd); c.close_ms = 1500; w.start(c); w.expect_close(); PeerWatch::park(); },
        [&](int fd) { w.start(cfg(1, fd)); nap(100); w.expect_close(); w.stop(); });
    CHECK(r.code[0] == AF_EXIT_PEER_LOST && r.code[1] == 0 && r.sec[0] > 1.5 && r.sec[0] < 4.5);
    before_bye = 1000;                                   // fits into the receive buffer, so the hangup itself arrives
    r = run_pair(bye_and_leave, [&](int fd) { auto c = cfg(1, fd); c.close_ms = 1500; w.start(c); PeerWatch::park(); });
    CHECK(r.code[0] == 0 && r.code[1] == AF_EXIT_PEER_LOST && r.sec[1] > 1.5 && r.sec[1] < 4.5);

    // Meaningless tokens make some thread crash as soon as the kernels are released: still the same exit code
    for (int sig : {SIGSEGV, SIGABRT}) {
        r = run_pair(
            [&](int fd) {
                static std::atomic<bool> go{false};
                auto c = cfg(0, fd);
                c.release_gpu   = [] { go = true; };
                c.wait_gpu_idle = [] { PeerWatch::park(); };
                w.start(c);
                while (!go) usleep(100);
                raise(sig);
            },
            [&](int) { nap(100); raise(SIGKILL); });
        CHECK(r.code[0] == AF_EXIT_PEER_LOST && r.sec[0] < 1.0);
    }

    // stderr is a pipe that nobody reads any more
    r = run_pair(
        [&](int fd) {
            int p[2];
            if (pipe2(p, O_NONBLOCK) != 0) _exit(85);
            char junk[4096] = {};
            while (write(p[1], junk, sizeof(junk)) > 0) {}
            fcntl(p[1], F_SETFL, 0);
            dup2(p[1], 2);
            w.start(cfg(0, fd));
            PeerWatch::park();
        },
        [&](int) { nap(100); raise(SIGKILL); });
    CHECK(r.code[0] == AF_EXIT_PEER_LOST && r.sec[0] < 1.0);

    // A callback lives as long as its object. One that runs right now holds up the destructor.
    r = run_pair(
        [&](int fd) {
            static std::atomic<int> step{0};
            { OnPeerFailure never([](const std::string&) { _exit(84); }); }
            w.start(cfg(0, fd));
            {
                OnPeerFailure h([](const std::string&) { step = 1; nap(200); step = 2; });
                while (step == 0) usleep(100);
            }
            if (step != 2) _exit(83);
            PeerWatch::park();
        },
        [&](int) { nap(100); raise(SIGKILL); });
    CHECK(r.code[0] == AF_EXIT_PEER_LOST && r.sec[0] > 0.3 && r.sec[0] < 1.5);

    // Slow but healthy: rank 1 stops reading while rank 0 has megabytes to send
    r = run_pair(
        [&](int fd) {
            w.start(cfg(0, fd));
            std::vector<char> big(24u << 20, 2);
            for (size_t n = 0; n < big.size();) { ssize_t k = send(fd, big.data() + n, big.size() - n, MSG_NOSIGNAL); if (k <= 0) _exit(95); n += static_cast<size_t>(k); }
            if (af_peer_failed()) _exit(94);
            w.expect_close();
            char c;
            if (read(fd, &c, 1) != 1) _exit(93);
            w.stop();
            close(fd);
        },
        [&](int fd) {
            w.start(cfg(1, fd));
            nap(3500);
            std::vector<char> b(1 << 20);
            for (size_t n = 0; n < (24u << 20);) { ssize_t k = read(fd, b.data(), b.size()); if (k <= 0) _exit(92); n += static_cast<size_t>(k); }
            if (af_peer_failed()) _exit(91);
            w.expect_close();
            if (write(fd, "x", 1) != 1) _exit(90);
            while (read(fd, b.data(), 1) > 0) {}         // rank 0 closes first
            w.stop();
        });
    CHECK(r.code[0] == 0 && r.code[1] == 0);
    if (r.code[0] != 0 || r.code[1] != 0) std::printf("  slow reader: exit codes %d %d\n", r.code[0], r.code[1]);

    // A second start in the same process works (engine re-init)
    int fd[2];
    tcp_pair(fd);
    af_tcp_keepalive(fd[0]);
    int on = 0, idle = 0, intvl = 0, cnt = 0;
    socklen_t sl = sizeof(int);
    getsockopt(fd[0], SOL_SOCKET, SO_KEEPALIVE, &on, &sl);
    getsockopt(fd[0], IPPROTO_TCP, TCP_KEEPIDLE, &idle, &sl);
    getsockopt(fd[0], IPPROTO_TCP, TCP_KEEPINTVL, &intvl, &sl);
    getsockopt(fd[0], IPPROTO_TCP, TCP_KEEPCNT, &cnt, &sl);
    CHECK(on != 0 && idle + intvl * cnt >= 45 && idle + intvl * cnt <= 90);  // an idle engine survives a short link outage
    w.start(cfg(0, fd[0]));
    w.expect_close();
    w.stop();
    close(fd[0]);
    close(fd[1]);
    CHECK(!af_peer_failed());
}

// Two guards that write into each other's words, driven by a fake clock
struct Side {
    RdmaGuard::Post post[4]{};
    uint64_t        wait[4][4][2]{}, tx[2]{}, probe[4]{}, reply[4]{};
    RdmaGuard       g;
    uint64_t        next = 1;
    void init(int rank, int world, RdmaGuard::Limits l = {}) {
        RdmaGuard::View v;
        v.world = world; v.rank = rank; v.rails = 2; v.dual_rail_bytes = 32768;
        for (int s = 0; s < 4; ++s) {
            v.post[s] = &post[s];
            for (int p = 0; p < 4; ++p) for (int r = 0; r < 2; ++r) v.wait[s][p][r] = &wait[s][p][r];
        }
        for (int b = 0; b < 2; ++b) v.tx_done[b] = &tx[b];
        for (int p = 0; p < 4; ++p) { v.probe[p] = &probe[p]; v.reply[p] = &reply[p]; }
        g.init(v, l);
    }
    void do_post(uint32_t nbytes, uint32_t op) { post[next % 4] = {next, nbytes, op}; ++next; }
};

static void test_guard() {
    using V = RdmaGuard::Verdict;
    Side a, b;
    bool a_deaf = false, link_a = true;
    auto send = [&](Side& to, int from) {
        return [&to, from, &link_a](int, int rail, bool is_reply, uint64_t w) {
            if (!link_a) return false;
            if (rail == 0) (is_reply ? to.reply : to.probe)[from] = w;
            return true;
        };
    };
    auto run = [&](int64_t from, int64_t to, V stop) {   // ticks both sides every 10 ms; returns the time of the verdict
        for (int64_t t = from; t < to; t += 10) {
            if (!a_deaf) b.g.tick(t, b.next, send(a, 1));
            V v = a.g.tick(t, a.next, send(b, 0));
            if (v == stop) return t;
            if (v != V::OK) return static_cast<int64_t>(-1000 - static_cast<int>(v));
        }
        return static_cast<int64_t>(-1);
    };
    // Which flags are expected
    a.init(0, 2); b.init(1, 2);
    CHECK(a.g.first_missing(1) == 0);
    a.do_post(11264, 0);
    int peer = -1, rail = -1;
    CHECK(a.g.first_missing(2, &peer, &rail) == 1 && peer == 1 && rail == 0);
    a.wait[1][1][0] = 1;
    CHECK(a.g.first_missing(2) == 0);
    a.do_post(65536, 0);
    a.wait[2][1][0] = 2;
    CHECK(a.g.first_missing(3, &peer, &rail) == 2 && rail == 1);
    a.wait[2][1][1] = 2;
    a.do_post(65536, 0x100);                             // forced to one rail
    a.wait[3][1][0] = 3;
    a.do_post(65536, 3);                                 // broadcast: the acknowledgement uses rail 0 only
    a.wait[0][1][0] = 4;
    CHECK(a.g.first_missing(5) == 0);
    a.wait[1][1][0] = 9;                                 // a peer that is ahead is not missing
    a.do_post(100, 5);
    CHECK(a.g.first_missing(6) == 0);
    Side w3;                                             // rank 3 of 4 in a gather waits for rank 0 only
    w3.init(3, 4);
    w3.do_post(65536, 1);
    CHECK(w3.g.first_missing(2, &peer) == 1 && peer == 0);
    w3.wait[1][0][0] = 1;
    CHECK(w3.g.first_missing(2) == 0);

    // Idle for an hour, everything arrived
    a = Side(); b = Side(); a.init(0, 2); b.init(1, 2);
    a.do_post(64, 0); a.wait[1][1][0] = 1; b.do_post(64, 0); b.wait[1][0][0] = 1;
    a.g.set_limits({}, 1); b.g.set_limits({}, 1);
    CHECK(run(0, 3600000, V::STALLED) == -1);
    // During the self tests every rank has to go on. The limit counts from the last collective, also when that one was quick.
    a = Side(); b = Side(); a.init(0, 2, {1000, 20000, 20000}); b.init(1, 2, {1000, 0, 0});
    CHECK(run(0, 19000, V::STALLED) == -1);
    a.do_post(64, 0); a.wait[1][1][0] = 1; b.do_post(64, 0); b.wait[1][0][0] = 1;
    int64_t t = run(19000, 60000, V::STALLED);
    CHECK(t >= 39000 && t < 39100);

    // The peer needs 170 s before it posts: no failure. Then the next one never comes: STALLED at 180 s, not earlier.
    a = Side(); b = Side(); a.init(0, 2); b.init(1, 2);
    a.do_post(64, 0);
    CHECK(run(0, 170000, V::STALLED) == -1);
    a.wait[1][1][0] = 1; b.do_post(64, 0); b.wait[1][0][0] = 1;
    CHECK(run(170000, 170500, V::STALLED) == -1);
    a.do_post(64, 0);
    t = run(170500, 400000, V::STALLED);
    CHECK(t >= 350500 && t < 351600);
    // The self tests took two collectives. After that the peer loads weights for an hour before its first one: no failure.
    // Once it has posted, the limit counts again.
    a = Side(); b = Side(); a.init(0, 2); b.init(1, 2);
    for (int s = 1; s <= 2; ++s) { a.do_post(64, 0); b.do_post(64, 0); a.wait[s][1][0] = b.wait[s][0][0] = static_cast<uint64_t>(s); }
    a.g.set_limits({}, 2); b.g.set_limits({}, 2);
    a.do_post(64, 0);
    CHECK(run(0, 3600000, V::STALLED) == -1);
    b.do_post(64, 0); a.wait[3][1][0] = b.wait[3][0][0] = 3;
    CHECK(run(3600000, 3601000, V::STALLED) == -1);
    a.do_post(64, 0);
    t = run(3601000, 4000000, V::STALLED);
    CHECK(t >= 3781000 && t < 3782100);
    // stall_ms = 0: a live peer may take for ever
    a = Side(); b = Side(); a.init(0, 2, {1000, 30000, 0}); b.init(1, 2);
    a.do_post(64, 0);
    CHECK(run(0, 3600000, V::STALLED) == -1);

    // The peer has posted, but the flag is not there: LOST 10 s after it says so
    a = Side(); b = Side(); a.init(0, 2); b.init(1, 2);
    a.do_post(64, 0); b.do_post(64, 0); b.wait[1][0][0] = 1;
    t = run(0, 60000, V::LOST);
    CHECK(t > 10000 && t < 13000);
    CHECK(a.g.status().find("has posted 1") != std::string::npos);
    // ... unless the flag arrives late, as after a link flap
    a = Side(); b = Side(); a.init(0, 2); b.init(1, 2);
    a.do_post(64, 0); b.do_post(64, 0); b.wait[1][0][0] = 1;
    CHECK(run(0, 9000, V::LOST) == -1);
    a.wait[1][1][0] = 1;
    CHECK(run(9000, 60000, V::LOST) == -1);

    // The proxy of the peer does not run at all, first for good, then for 25 s only (SIGSTOP and SIGCONT)
    a = Side(); b = Side(); a.init(0, 2); b.init(1, 2);
    a.do_post(64, 0);
    a_deaf = true;
    t = run(0, 60000, V::SILENT);
    CHECK(t >= 30000 && t < 31100);
    a = Side(); b = Side(); a.init(0, 2); b.init(1, 2);
    a.do_post(64, 0);
    CHECK(run(0, 25000, V::SILENT) == -1);
    a_deaf = false;
    CHECK(run(25000, 60000, V::SILENT) == -1);
    // This process is the one that is stopped, at any point between two probes, for longer than every limit. The peer is slow
    // but answers. Afterwards the limits count as usual.
    for (int64_t at = 3000; at < 4500; at += 70) {
        a = Side(); b = Side(); a.init(0, 2); b.init(1, 2);
        a.do_post(64, 0);
        CHECK(run(0, at, V::SILENT) == -1);
        CHECK(run(at + 400000, at + 500000, V::SILENT) == -1);
        a_deaf = true;
        t = run(at + 500000, at + 600000, V::SILENT) - at;
        CHECK(t >= 529000 && t < 531100);
        a_deaf = false;
    }
    // Short limits do not shorten the time that a network card needs to repeat a lost packet
    a = Side(); b = Side(); a.init(0, 2, {10, 100, 1000}); b.init(1, 2);
    a.do_post(64, 0); b.do_post(64, 0); b.wait[1][0][0] = 1;
    CHECK(run(0, 900, V::LOST) == -1);
    a = Side(); b = Side(); a.init(0, 2, {10, 100, 0}); b.init(1, 2);
    a.do_post(64, 0); b.do_post(64, 0); b.wait[1][0][0] = 1;
    t = run(0, 60000, V::LOST);
    CHECK(t >= 5000 && t < 5200);
    // The number of a probe starts again from zero after 2^22 of them, which is 48 days, here in the middle of the second wait
    a = Side(); b = Side(); a.init(0, 2, {1000, 30000, 0}); b.init(1, 2);
    a.do_post(64, 0);
    for (int64_t k = 0; k < (1 << 22) + 10000; ++k) {
        if (k == (1 << 22) - 10000) { b.do_post(64, 0); a.wait[1][1][0] = b.wait[1][0][0] = 1; a.do_post(64, 0); }
        b.g.tick(k * 1000, b.next, send(a, 1));
        if (a.g.tick(k * 1000, a.next, send(b, 0)) != V::OK) { std::printf("  after %lld s: %s\n", static_cast<long long>(k), a.g.status().c_str()); CHECK(false); break; }
    }
    // Full send queue: probes cannot leave, which is no answer either
    a = Side(); b = Side(); a.init(0, 2); b.init(1, 2);
    a.do_post(64, 0);
    link_a = false;
    t = run(0, 60000, V::SILENT);
    CHECK(t >= 30000 && t < 31100);
    link_a = true;

    // Ghost peer: every collective a kernel can wait for is offered, in one phase or the other
    for (uint64_t n : {1ull, 2ull, 4ull, 5ull, 9ull, 1002ull}) {
        a = Side(); a.init(0, 2);
        a.g.release(n, false);
        for (uint64_t s = n > 3 ? n - 3 : 1; s <= n; ++s) CHECK(a.wait[s % 4][1][0] == s && a.wait[s % 4][1][1] == s);
        CHECK(a.wait[0][0][0] == 0 && a.tx[0] > n + 100 && a.tx[1] > n + 100);
        a.g.release(n, true);
        CHECK(a.wait[n % 4][1][0] == (n > 4 ? n - 4 : n));
        for (uint64_t s = n > 3 ? n - 3 : 1; s < n; ++s) CHECK(a.wait[s % 4][1][0] == s);
        a.post[n % 4].seq = n; a.post[(n + 1) % 4].seq = n + 1;
        CHECK(a.g.follow(n) == n + 2);
    }
}

static void test_cpu() {
    int failed = 0;
    std::vector<char> extra(10000);
    const size_t n = af_lock_hot_pages({{extra.data(), extra.size()}}, &failed);
    std::printf("  locked %.1f MiB, %d ranges refused; %s\n", static_cast<double>(n) / 1048576.0, failed, af_describe_cpu(0).c_str());
    CHECK(n > 0 || failed > 0);
    CHECK(n < (64u << 20));
    cpu_set_t before, after;
    sched_getaffinity(0, sizeof(before), &before);
    int cpu = 0;
    while (!CPU_ISSET(cpu, &before)) ++cpu;
    CHECK(!af_cpu_fence(-1));
    if (CPU_COUNT(&before) > 1) {
        CHECK(af_cpu_fence(cpu));
        std::thread([&] { sched_getaffinity(0, sizeof(after), &after); }).join();
        CHECK(!CPU_ISSET(cpu, &after) && CPU_COUNT(&after) == CPU_COUNT(&before) - 1);
        CHECK(!af_cpu_fence(cpu));                       // already outside
        std::thread([&] {                                // the proxy may still pin itself there
            cpu_set_t one; CPU_ZERO(&one); CPU_SET(cpu, &one);
            CHECK(sched_setaffinity(0, sizeof(one), &one) == 0);
            CHECK(!af_cpu_fence(cpu));                   // never empties a mask
        }).join();
    }
    CHECK(af_proxy_cpu() == 5 || std::getenv("NC_RDMA_PROXY_CPU") != nullptr);
}

int main() {
    test_guard();
    test_peer_watch();
    test_cpu();
    std::printf("test_af_peer: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
