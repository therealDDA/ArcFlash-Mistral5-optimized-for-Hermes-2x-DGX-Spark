// Host tests of the comparison of both ranks: text, difference, exchange over real sockets, one side missing.
#include "af_knobs.h"
#include "af_pair.h"
#include "nc_config.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

using namespace nc;

static int g_failed = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x); ++g_failed; } } while (0)

static bool has(const std::string& s, const std::string& what) { return s.find(what) != std::string::npos; }

static void test_text() {
    setenv("NC_TP_RANK", "1", 1);
    setenv("NCCL_IB_HCA", "one,two", 1);
    setenv("NC_KV_POOL_PAGES", "16384", 1);
    setenv("NC_API_KEY", "do-not-print-me", 1);
    setenv("HOME_ADDRESS", "private", 1);
    RuntimeConfig rt;
    rt.pca_sidecar_path = "/some/folder/pca.bin";
    const std::string t = af_pair_text(rt);
    CHECK(has(t, "NC_KV_POOL_PAGES=16384\n"));
    CHECK(has(t, "--pca-sidecar=pca.bin\n"));
    CHECK(has(t, "AF_LOG_KNOBS=1\n"));                               // resolved value, although the variable is not set
    CHECK(!has(t, "NC_TP_RANK") && !has(t, "NCCL_IB_HCA"));          // differ by design
    CHECK(has(t, "NC_API_KEY=hash ") && !has(t, "do-not-print-me"));
    CHECK(!has(t, "HOME_ADDRESS") && !has(t, "/some/folder"));
    CHECK(has(t, "engine file=") && !has(t, "engine file=unknown"));
    CHECK(t == af_pair_text(rt));
    setenv("NC_API_KEY", "another", 1);
    CHECK(af_pair_diff(t, af_pair_text(rt)).size() == 1);
    unsetenv("NC_API_KEY");
}

static void test_diff() {
    CHECK(af_pair_diff("A=1\nB=2\n", "A=1\nB=2\n").empty());
    const auto d = af_pair_diff("A=1\nB=2\nC=x=y\n", "B=3\nC=x=y\nD=4\n");
    CHECK(d.size() == 3);
    CHECK(d[0] == "rank 0: A=1 | rank 1: A is not set");
    CHECK(d[1] == "rank 0: B=2 | rank 1: B=3");
    CHECK(d[2] == "rank 0: D is not set | rank 1: D=4");
}

static void exchange(const std::string& a, const std::string& b, bool& ok0, bool& ok1, std::string& r0, std::string& r1) {
    int s[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, s) == 0);
    std::thread worker([&] { ok1 = af_pair_exchange(1, {s[1]}, b, 5000, r1); });
    ok0 = af_pair_exchange(0, {s[0]}, a, 5000, r0);
    worker.join();
    char c;
    CHECK(recv(s[0], &c, 1, MSG_DONTWAIT) < 0 && recv(s[1], &c, 1, MSG_DONTWAIT) < 0);      // nothing left over for the next protocol step
    close(s[0]);
    close(s[1]);
}

static void test_exchange() {
    bool ok0 = false, ok1 = false;
    std::string r0, r1;
    std::string big;
    for (int i = 0; i < 9000; ++i) big += "NAME_" + std::to_string(i) + "=" + std::to_string(i * 7) + "\n";     // more than a socket buffer
    exchange(big, big, ok0, ok1, r0, r1);
    CHECK(ok0 && ok1 && r0.empty() && r1.empty());
    exchange("A=1\n", "A=2\n", ok0, ok1, r0, r1);
    CHECK(!ok0 && !ok1 && r0 == "rank 0: A=1 | rank 1: A=2\n" && r1 == r0);

    // The other side sends nothing, for example because its knob is off
    int s[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, s) == 0);
    std::string r;
    CHECK(!af_pair_exchange(0, {s[0]}, "A=1\n", 100, r) && has(r, "rank 1 did not take part"));
    // or something else
    int q[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, q) == 0);
    CHECK(send(q[1], "something else entirely", 23, 0) == 23);
    r.clear();
    CHECK(!af_pair_exchange(0, {q[0]}, "A=1\n", 100, r) && has(r, "did not take part"));
    for (int fd : {s[0], s[1], q[0], q[1]}) close(fd);
    CHECK(af_pair_check(0, {-1}));                                   // knob off: no socket is touched
}

int main() {
    test_text();
    test_diff();
    test_exchange();
    std::printf("test_af_pair: %s\n", g_failed ? "FAILED" : "all passed");
    return g_failed ? 1 : 0;
}
