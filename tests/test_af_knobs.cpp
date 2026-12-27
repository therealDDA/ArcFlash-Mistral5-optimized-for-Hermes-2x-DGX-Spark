// Host test for the ArcFlash knob registry.
#include "af_knobs.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace nc;
    unsetenv("AF_NEUTRAL");
    unsetenv("AF_LOG_KNOBS");
    CHECK(af(AF_LOG_KNOBS) == af_info(AfKnob::AF_LOG_KNOBS).def);
    const uint64_t d0 = af_digest();
    setenv("AF_LOG_KNOBS", "0", 1);
    CHECK(af_load_env() == 0);
    CHECK(af(AF_LOG_KNOBS) == 0);
    CHECK(af_digest() != d0);
    std::string rep;
    setenv("AF_LOG_KNOBS", "7", 1);
    CHECK(af_load_env(&rep) == 1 && rep.find("outside") != std::string::npos);
    CHECK(af(AF_LOG_KNOBS) == af_info(AfKnob::AF_LOG_KNOBS).def);
    setenv("AF_LOG_KNOBS", "1x", 1);
    rep.clear();
    CHECK(af_load_env(&rep) == 1 && rep.find("not an integer") != std::string::npos);
    unsetenv("AF_LOG_KNOBS");
    setenv("AF_NO_SUCH_KNOB", "1", 1);
    rep.clear();
    CHECK(af_load_env(&rep) == 1 && rep.find("AF_NO_SUCH_KNOB") != std::string::npos);
    unsetenv("AF_NO_SUCH_KNOB");
    setenv("AF_NEUTRAL", "1", 1);
    CHECK(af_load_env() == 0);
    for (int i = 0; i < static_cast<int>(AfKnob::COUNT_); ++i) {
        CHECK(af_get(static_cast<AfKnob>(i)) == af_info(static_cast<AfKnob>(i)).off);
        CHECK(af_find(af_info(static_cast<AfKnob>(i)).name) == i);
    }
    CHECK(af_find("AF_NOPE") == -1);
    CHECK(!af_set(AfKnob::AF_LOG_KNOBS, 99));
    CHECK(af_set(AfKnob::AF_LOG_KNOBS, 1) && af(AF_LOG_KNOBS) == 1);
    std::printf(fails ? "af knobs: %d failures\n" : "af knobs: ok\n", fails);
    return fails ? 1 : 0;
}
