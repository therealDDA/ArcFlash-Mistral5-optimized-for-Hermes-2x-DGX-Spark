// Host test of include/af_burst.h and of the block time in include/af_pf_quantum.h
#include "af_burst.h"
#include "af_pf_quantum.h"

#include <cmath>
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace nc;
    AfBurst b;
    CHECK(!b.has(0) && !b.has(1));
    // Requests 1 to 4 arrive while nothing runs, 5 comes with the first token
    b.round(0, 1);
    b.begin(4);
    CHECK(!b.has(0) && b.has(1) && b.has(4) && !b.has(5));
    CHECK(b.fits(1000, 400));
    b.held(400);
    b.round(1, 6);                      // late arrivals do not join
    CHECK(b.has(4) && !b.has(5) && !b.has(6));
    b.held(400);
    CHECK(!b.fits(1000, 400) && b.fits(1000, 200) && b.held_ms() == 800);

    // All replies end. 7 and 8 arrive after that, 5 and 6 had arrived beside a reply
    b.decoded(300);
    b.round(0, 7);
    CHECK(!b.has(4) && !b.has(7));
    b.begin(8);
    CHECK(!b.has(7) && !b.has(8));      // 500 ms of decoding are still owed
    b.round(2, 8);
    b.decoded(499);
    b.round(0, 9);
    b.begin(9);
    CHECK(!b.has(9));
    b.round(1, 9);
    b.decoded(1);
    b.round(0, 10);
    b.begin(11);
    CHECK(!b.has(9) && b.has(10) && b.has(11) && b.held_ms() == 0);

    // An empty engine owes nothing
    b.held(5000);
    b.round(1, 11);
    b.round(0, 11);
    b.empty();
    b.round(0, 12);
    b.begin(12);
    CHECK(!b.has(11) && b.has(12));

    AfBlockMs t;
    CHECK(t.at(1024) == 8.0 && t.at(10) == 0.5 && AfBlockMs::upstream(2048) == 16.0);
    t.set(10.4, 983);
    CHECK(t.at(983) == 10.4 && t.at(300) == 10.4 && std::fabs(t.at(983 + 1024) - 18.4) < 1e-9);
    std::printf(fails ? "af burst: %d failures\n" : "af burst: ok\n", fails);
    return fails ? 1 : 0;
}
