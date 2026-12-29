// CPU only. No CUDA library, local service, key file or device is used.
#include "af_attic_detail.h"

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/socket.h>

using namespace nc;
using namespace nc::attic;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static int descriptors() {
    auto* dir = opendir("/proc/self/fd");
    CHECK(dir);
    int n = 0;
    while (readdir(dir)) ++n;
    closedir(dir);
    return n;
}

static void protocol() {
    // Enqueue one response in an isolated socketpair. The second end also
    // checks exactly one request was sent. Every descriptor is synthetic.
    const std::string size = std::to_string(AF_ATTIC_LOAN);
    const std::string allow = "{\"ok\":true,\"size\":" + size + "}";
    const std::string want = "{\"op\":\"alloc\",\"size\":" + size + ",\"key\":\"mock\"}";
    const int before = descriptors();
    for (const auto& body : std::array<std::string, 6>{allow, "{\"ok\":false}", "{\"ok\":true,\"size\":1}",
                                                        allow + "!", allow + std::string(512, 'x'), ""}) {
        for (size_t count : {0u, 1u, 2u, 7u}) {
            int p[2];
            CHECK(socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, p) == 0);
            iovec io{const_cast<char*>(body.data()), body.size()};
            msghdr m{};
            m.msg_iov = &io; m.msg_iovlen = 1;
            const int fake = open("/dev/null", O_RDONLY | O_CLOEXEC);
            CHECK(fake >= 0);
            alignas(cmsghdr) unsigned char control[CMSG_SPACE(7 * sizeof(int))]{};
            if (count) {
                m.msg_control = control; m.msg_controllen = CMSG_SPACE(count * sizeof(int));
                auto* c = CMSG_FIRSTHDR(&m);
                c->cmsg_level = SOL_SOCKET; c->cmsg_type = SCM_RIGHTS;
                c->cmsg_len = CMSG_LEN(count * sizeof(int));
                for (size_t i = 0; i < count; ++i)
                    std::memcpy(CMSG_DATA(c) + i * sizeof(int), &fake, sizeof fake);
            }
            CHECK(sendmsg(p[1], &m, MSG_NOSIGNAL) == ssize_t(body.size()));
            close(fake);
            const int fd = request(p[0], "mock");
            CHECK((fd >= 0) == (count == 1 && body == allow));
            if (fd >= 0) {
                CHECK(fcntl(fd, F_GETFD) == FD_CLOEXEC);
                close(fd);
            }
            char sent[256]{};
            CHECK(recv(p[1], sent, sizeof sent, MSG_DONTWAIT) == ssize_t(want.size()));
            CHECK(want == sent);
            close(p[0]); close(p[1]);
            CHECK(descriptors() == before);
        }
    }
    int p[2];
    CHECK(socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK, 0, p) == 0);
    for (const auto& bad : std::array<std::string, 7>{"", "a\nb", "\"", "\\", "\177", std::string(128, 'a'), std::string("a\0b", 3)})
        CHECK(request(p[0], bad) == -1);
    char c;
    CHECK(recv(p[1], &c, 1, MSG_DONTWAIT) == -1 && errno == EAGAIN);
    close(p[1]);
    CHECK(request(p[0], "mock") == -1);  // no SIGPIPE when the peer exits
    close(p[0]);
    CHECK(descriptors() == before);
    std::puts("attic: 24 reply/descriptor combinations, 7 invalid requests, closed peer, no leaked descriptors");
}

using Word = unsigned long long;
constexpr Word base = 0x4000000000ULL;
struct State {
    int step = 0, fail = -1, socket = -1, fd = -1;
    bool imported = false, created = false, first = false, second = false, reserved = false;
    bool bad_read = false, alias = false;
    size_t bytes = 0;
    std::map<Word, uint32_t> cells;
};
static State s;
static bool alive(int fd) { return fd >= 0 && fcntl(fd, F_GETFD) >= 0; }
static bool next() { return ++s.step != s.fail; }

struct FakeDriver {
    bool init() { return next(); }
    bool import(Word& h, int fd) {
        CHECK(alive(fd) && alive(s.socket) && fd == s.fd && fd != s.socket);
        h = 1;
        return s.imported = next();
    }
    bool reserve(Word& a, size_t n) {
        CHECK(!alive(s.fd) && alive(s.socket) && n == af_attic_aligned(s.bytes));
        a = base;
        return s.reserved = next();
    }
    bool map(Word a, size_t n, Word h) {
        CHECK(s.reserved);
        if (h == 1) {
            CHECK(a == base && n == AF_ATTIC_LOAN && s.imported);
            return s.first = next();
        }
        CHECK(a == base + AF_ATTIC_LOAN && n == af_attic_aligned(s.bytes) - AF_ATTIC_LOAN && h == 2 && s.created);
        return s.second = next();
    }
    bool release(Word h) {
        CHECK(alive(s.socket) && (h == 1 ? s.imported : h == 2 && s.created));
        if (!next()) return false;
        (h == 1 ? s.imported : s.created) = false;
        return true;
    }
    bool create(Word& h, size_t n) {
        CHECK(s.first && !s.imported && n == af_attic_aligned(s.bytes) - AF_ATTIC_LOAN);
        h = 2;
        return s.created = next();
    }
    bool access(Word a, size_t n) {
        CHECK(a == base && n == af_attic_aligned(s.bytes) && s.first && s.second && !s.created);
        return next();
    }
    static Word cell(Word a) {
        CHECK(a >= base && a < base + s.bytes && a % 4 == 0);
        return s.alias && a == base + AF_ATTIC_LOAN ? a - 4 : a;
    }
    bool write(Word a, uint32_t v) { s.cells[cell(a)] = v; return next(); }
    bool read(Word a, uint32_t& v) {
        v = s.cells.at(cell(a)) ^ uint32_t(s.bad_read);
        return next();
    }
    void unmap(Word a, size_t n) {
        CHECK(alive(s.socket) && s.reserved);
        if (a == base) { CHECK(n == AF_ATTIC_LOAN && !s.second && s.first); s.first = false; }
        else { CHECK(a == base + AF_ATTIC_LOAN && n == af_attic_aligned(s.bytes) - AF_ATTIC_LOAN && s.second); s.second = false; }
    }
    void unreserve(Word a, size_t n) {
        CHECK(alive(s.socket) && a == base && n == af_attic_aligned(s.bytes));
        CHECK(!s.first && !s.second && !s.created && !s.imported);
        s.reserved = false;
    }
};

static int run(size_t n, bool ok, int fail = -1, bool alias = false, bool bad = false) {
    const int before = descriptors();
    s = {};
    s.fail = fail; s.bytes = n; s.alias = alias; s.bad_read = bad;
    {
        Mapping<FakeDriver> loan;
        bool ready = loan.prepare([](int& sock) {
            sock = s.socket = open("/dev/null", O_RDONLY | O_CLOEXEC);
            return s.fd = next() ? open("/dev/null", O_RDONLY | O_CLOEXEC) : -1;
        });
        auto* ptr = ready ? loan.map(n) : nullptr;
        CHECK((ptr != nullptr) == ok);
        if (ok) {
            CHECK(ptr == reinterpret_cast<uint8_t*>(base));
            CHECK(loan.saved() == af_attic_saved(n) && loan.map(n) == nullptr);
            CHECK(s.cells.count(base) && s.cells.count(base + AF_ATTIC_LOAN - 4) &&
                  s.cells.count(base + AF_ATTIC_LOAN) && s.cells.count(base + n - 4));
        } else CHECK(!loan.saved());
    }
    CHECK(!s.reserved && !s.imported && !s.created && !s.first && !s.second);
    CHECK(!alive(s.socket) && !alive(s.fd) && descriptors() == before);
    return s.step;
}

int main() {
    protocol();
    const size_t n = 13ULL * 8193 * 256 * 528;
    CHECK(af_attic_saved(n) == 2142949376);
    const int steps = run(n, true);
    for (int i = 1; i <= steps; ++i) run(n, false, i);
    run(n, false, -1, true);
    run(n, false, -1, false, true);
    for (size_t small : std::array<size_t, 6>{0, AF_ATTIC_LOAN - 4, AF_ATTIC_LOAN, AF_ATTIC_LOAN + 4, n + 1, SIZE_MAX - 3})
        run(small, false);
    run(AF_ATTIC_LOAN + 8, true);
    run(AF_ATTIC_LOAN + AF_ATTIC_SLICE, true);
    for (uint64_t i = 1; i <= AF_ATTIC_SLICE; ++i) {
        const uint64_t kv = AF_ATTIC_LOAN + i;
        CHECK(kv - af_attic_saved(kv) == AF_ATTIC_SLICE);
        CHECK(af_attic_aligned(kv) == AF_ATTIC_LOAN + AF_ATTIC_SLICE);
    }
    std::printf("attic: %d failure points, seam alias, bad read, geometry, 2097152 rounding checks, no live mappings\n", steps);
}
