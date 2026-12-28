// Host test for the startup line of the ArcFlash knobs.
#include "af_knobs.h"
#include "af_log.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace nc;
    setenv("AF_NEUTRAL", "1", 1);
    CHECK(af_load_env() == 0);
    const std::string head = "[af] rank 1 digest=";
    const std::string off = af_start_line(1);
    CHECK(off.rfind(head, 0) == 0);
    CHECK(off.size() == head.size() + 16);  // nothing differs from upstream, so only the digest follows
    CHECK(af_start_line(0).substr(head.size()) == off.substr(head.size()));
    CHECK(af_set(AfKnob::AF_LOG_KNOBS, 1));
    const std::string logged = af_start_line(1);
    CHECK(logged.size() == off.size() && logged != off);  // part of the digest, not worth listing
    for (int i = 0; i < static_cast<int>(AfKnob::COUNT_); ++i) {
        const auto& k = af_info(static_cast<AfKnob>(i));
        if (std::string(k.name) == "AF_LOG_KNOBS" || k.lo == k.hi) continue;
        const int64_t v = k.off == k.lo ? k.hi : k.lo;
        CHECK(af_set(static_cast<AfKnob>(i), v));
        CHECK(af_start_line(1).substr(head.size() + 16) == " " + std::string(k.name) + "=" + std::to_string(v));
        CHECK(af_set(static_cast<AfKnob>(i), k.off));
    }
    std::printf(fails ? "FAILED\n" : "af_log OK\n");
    return fails ? 1 : 0;
}
