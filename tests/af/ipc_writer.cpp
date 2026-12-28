// The client connections of the server (class AsyncIpcWriter in src/main.cpp) when the other rank is lost: what clients read,
// and data races between the GPU thread, the writer thread and the peer watch. Built by tests/af/rdma_fault_host.mk; functions
// of the engine that main.cpp refers to stay unresolved, nothing here calls them.
#define main nemochonk_main
#include "../../src/main.cpp"
#undef main

#include <sys/ioctl.h>

namespace {

int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

const std::string TOK = "{\"token\":17}\n", DONE = "{\"done\":true}\n", LOST = "{\"error\":\"lost\"}\n";

std::string read_to_end(int fd) {
    std::string s;
    char b[65536];
    for (ssize_t n; (n = recv(fd, b, sizeof(b), 0)) > 0;) s.append(b, static_cast<size_t>(n));
    close(fd);
    return s;
}
bool ends_with(const std::string& s, const std::string& e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; }

// The writer thread is asleep in epoll_wait() whenever fail_all() has to act alone: conns are filled without waking it.
void test_last_line() {
    AsyncIpcWriter w;
    int open_[2], done_[2], full[2], late[2];
    for (int* p : {open_, done_, full, late}) if (socketpair(AF_UNIX, SOCK_STREAM, 0, p) != 0) { std::perror("socketpair"); std::exit(2); }
    auto a = w.register_conn(open_[0]), b = w.register_conn(done_[0]), c = w.register_conn(full[0]);
    usleep(100000);
    w.enqueue(a, TOK.data(), TOK.size(), false);
    {   // an answer that is complete, but the writer thread has not sent it yet
        std::lock_guard<std::mutex> l(b->mu);
        b->buf.append(TOK + DONE);
        b->eof_after_flush = true;
    }
    std::string big;                                         // a client that reads slowly: only a part fits into the socket
    while (big.size() < (3u << 20)) big += TOK;
    w.enqueue(c, big.data(), big.size(), false);
    usleep(100000);
    w.fail_all(LOST);
    int n = 0;
    CHECK(ioctl(done_[1], FIONREAD, &n) == 0 && n == static_cast<int>(TOK.size() + DONE.size()));     // without the writer thread
    CHECK(!w.enqueue(a, TOK.data(), TOK.size(), false));     // tokens after the failure are refused
    CHECK(!w.enqueue(a, DONE.data(), DONE.size(), true));
    CHECK(!w.enqueue(c, TOK.data(), TOK.size(), false));
    auto d = w.register_conn(late[0]);
    CHECK(!w.enqueue(d, TOK.data(), TOK.size(), false));
    usleep(200000);                                          // the writer thread closes what is dead or finished
    CHECK(read_to_end(open_[1]) == TOK + LOST);
    CHECK(read_to_end(done_[1]) == TOK + DONE);
    const std::string got = read_to_end(full[1]);
    CHECK(!got.empty() && got.size() < big.size() && big.compare(0, got.size(), got) == 0);
    CHECK(read_to_end(late[1]).empty());
}

// Requests come and go while the failure strikes. Every client reads whole lines in order, then DONE or LOST or nothing more,
// and never one byte of another connection although file descriptor numbers are used again all the time.
void test_race(int round) {
    AsyncIpcWriter w;
    std::atomic<bool> stop{false};
    std::atomic<int>  bad{0}, answered{0}, lost{0};
    std::vector<std::thread> th;
    for (int k = 0; k < 4; ++k) th.emplace_back([&, k] {
        for (int i = 0; !stop; ++i) {
            int p[2];
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, p) != 0) { ++bad; return; }
            const std::string tag = "{\"t\":" + std::to_string(k * 1000000 + i) + "}\n";
            auto conn = w.register_conn(p[0]);
            std::thread gpu([&, conn] { bool ok = true; for (int j = 0; j < 20 && ok; ++j) ok = w.enqueue(conn, tag.data(), tag.size(), false); if (ok) w.enqueue(conn, DONE.data(), DONE.size(), true); });
            if (i % 7 == 6) { char x[10]; ssize_t r = recv(p[1], x, sizeof(x), 0); (void)r; close(p[1]); gpu.join(); continue; }    // client hangs up
            std::string s = read_to_end(p[1]);
            gpu.join();
            const bool d = ends_with(s, DONE), l = ends_with(s, LOST);
            if (d) s.resize(s.size() - DONE.size());
            if (l) s.resize(s.size() - LOST.size());
            answered += d; lost += l;
            const size_t n = s.size() / tag.size();
            std::string want;
            for (size_t j = 0; j < n; ++j) want += tag;
            if (s != want || n > 20 || (d && n != 20)) ++bad;
            if (!d && !l && n > 0) ++bad;                    // cut off without a word
        }
    });
    while (answered < 5 && bad == 0) usleep(500);
    usleep(static_cast<useconds_t>(1370 * round));
    w.fail_all(LOST);
    usleep(20000);
    stop = true;
    for (auto& t : th) t.join();
    CHECK(bad == 0);
    if (bad != 0) std::printf("  round %d: %d bad, %d answered, %d lost\n", round, (int)bad, (int)answered, (int)lost);
}

} // namespace

int main() {
    test_last_line();
    for (int i = 0; i < 20; ++i) test_race(i);
    std::printf("ipc_writer: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
