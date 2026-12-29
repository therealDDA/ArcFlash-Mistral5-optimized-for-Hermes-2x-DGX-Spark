// Host test for the ArcFlash knob registry.
#include "af_knobs.h"

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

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
    setenv("AF_E2E_TAP", "/tmp/tap", 1);                    // set on rank 0 only, and the ranks compare their digests
    CHECK(af_load_env() == 0 && af_str(AF_E2E_TAP) == "/tmp/tap" && af_digest() == d0);
    CHECK(af_dump().find("AF_E2E_TAP=/tmp/tap\n") != std::string::npos);
    unsetenv("AF_E2E_TAP");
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

    // Numeric mode tag: one bit per PREFILL_NUM knob, none in upstream's mode
    CHECK(af_prefill_num_bits() == 0);
    uint32_t seen = 0;
    for (int i = 0; i < static_cast<int>(AfKnob::COUNT_); ++i) {
        const auto k = static_cast<AfKnob>(i);
        const int64_t was = af_get(k);
        CHECK(af_set(k, af_info(k).off == af_info(k).hi ? af_info(k).lo : af_info(k).hi));
        const uint32_t bits = af_prefill_num_bits();
        if (k == AfKnob::AF_QP_SMQA) CHECK(bits == (1u << 12));
        const bool one = bits != 0 && (bits & (bits - 1)) == 0 && (bits & seen) == 0 && bits < (1u << AF_PREFILL_TAG_BITS);
        CHECK(af_info(k).numerics == AfNum::PREFILL_NUM ? one : bits == 0);
        seen |= bits;
        af_set(k, was);
    }

    // Every old tag stays bit-identical with QP off. Replacing either
    // setting must clear stale bits without touching the quantization fields.
    for (uint32_t legacy = 0; legacy != 4096; ++legacy) {
        const uint32_t upstream = (legacy * 0x58f3u) & 0xff1ffu;
        const uint32_t old = (legacy << 20) | upstream;
        CHECK(af_prefill_mode_tag(upstream, legacy) == old);
        const uint32_t qp = af_prefill_mode_tag(old, legacy | 4096u);
        CHECK(qp == (old | (1u << 9)));
        CHECK(af_prefill_mode_tag(qp, legacy) == old);
        CHECK(af_prefill_mode_tag(qp, 0) == upstream);
    }

    // Rules: every one names knobs that exist, can apply, and is silent for the defaults
    unsetenv("AF_NEUTRAL");
    CHECK(af_load_env() == 0 && af_rule_refusal().empty());
    int n_rules = 0;
    const AfRule* rules = af_rules(n_rules);
    CHECK(n_rules > 0);
    for (int i = 0; i < n_rules; ++i) {
        std::string unknown;
        af_rule_applies(rules[i].when, &unknown);
        CHECK(unknown.empty());
        std::vector<std::string> set;
        std::istringstream words(rules[i].when);
        for (std::string w; words >> w;) {
            const size_t eq = w.find('=');
            const bool   differs = w[eq - 1] == '!';
            set.push_back(w.substr(0, eq - (differs ? 1 : 0)));
            setenv(set.back().c_str(), differs ? "1" : w.substr(eq + 1).c_str(), 1);   // every "differs from" is a "differs from 0"
            CHECK(!differs || w.substr(eq + 1) == "0");
        }
        CHECK(af_load_env() == 0 && af_rule_applies(rules[i].when) && !af_rule_refusal().empty());
        for (const std::string& n : set) unsetenv(n.c_str());
    }
    CHECK(af_load_env() == 0 && af_rule_refusal().empty());
    std::string unknown;
    CHECK(!af_rule_applies("AF_LOG_KNOBS=1 AF_NOPE=1", &unknown) && unknown == "AF_NOPE");
    CHECK(af_rule_applies("AF_KV_SPLIT=2", nullptr, [](AfKnob k) { return k == AfKnob::AF_KV_SPLIT ? 2 : af_get(k); }));
    CHECK(af_rule_applies("AF_LOG_KNOBS=1") && !af_rule_applies("AF_LOG_KNOBS!=1") && !af_rule_applies("AF_LOG_KNOBS=1 AF_KV_SPLIT!=0"));
    std::printf(fails ? "af knobs: %d failures\n" : "af knobs: ok\n", fails);
    return fails ? 1 : 0;
}
