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
    const auto& draft = af_info(AfKnob::AF_MTP_MXFP4);
    CHECK(draft.klass == AfClass::BOOT && draft.numerics == AfNum::DECODE_NUM);
    CHECK(draft.def == 0 && draft.off == 0 && draft.lo == 0 && draft.hi == 1);
    const auto& shadow = af_info(AfKnob::AF_DECODE_FQ3P5_SHADOW);
    CHECK(shadow.klass == AfClass::BOOT && shadow.numerics == AfNum::DECODE_NUM);
    CHECK(shadow.def == 0 && shadow.off == 0 && shadow.lo == 0 && shadow.hi == 2);
    const auto& owner = af_info(AfKnob::AF_OWNER_FFN);
    CHECK(owner.klass == AfClass::BOOT && owner.numerics == AfNum::SAME_BITS);
    CHECK(owner.def == 0 && owner.off == 0 && owner.lo == 0 && owner.hi == 1);
    const auto& wo = af_info(AfKnob::AF_GDP_WO_PDL);
    CHECK(wo.klass == AfClass::GRAPH && wo.numerics == AfNum::SAME_BITS);
    CHECK(wo.def == 0 && wo.off == 0 && wo.lo == 0 && wo.hi == 1);
    const auto& local = af_info(AfKnob::AF_QP_LOCAL_FFN);
    CHECK(local.klass == AfClass::BOOT && local.numerics == AfNum::SAME_BITS);
    CHECK(local.def == 0 && local.off == 0 && local.lo == 0 && local.hi == 1);
    const auto& dense = af_info(AfKnob::AF_DENSE_PF_TURBO);
    CHECK(dense.klass == AfClass::RUNTIME && dense.numerics == AfNum::SAME_BITS);
    CHECK(dense.def == 0 && dense.off == 0 && dense.lo == 0 && dense.hi == 1);
    const auto& wy = af_info(AfKnob::AF_WY3_PF_TURBO);
    CHECK(wy.klass == AfClass::RUNTIME && wy.numerics == AfNum::SAME_BITS);
    CHECK(wy.def == 0 && wy.off == 0 && wy.lo == 0 && wy.hi == 1);
    const auto& qpt = af_info(AfKnob::AF_QP_SMQA_TURBO);
    CHECK(qpt.klass == AfClass::RUNTIME && qpt.numerics == AfNum::SAME_BITS);
    CHECK(qpt.def == 0 && qpt.off == 0 && qpt.lo == 0 && qpt.hi == 3);
    const auto& wacc = af_info(AfKnob::AF_MOE_WAVE_ACCUM);
    CHECK(wacc.klass == AfClass::BOOT && wacc.numerics == AfNum::PREFILL_NUM);
    CHECK(wacc.def == 0 && wacc.off == 0 && wacc.lo == 0 && wacc.hi == 1);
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
    setenv("AF_MTP_TRACE_OUT", "/tmp/trace", 1);            // the same for the training records
    CHECK(af_load_env() == 0 && af_str(AF_MTP_TRACE_OUT) == "/tmp/trace" && af_digest() == d0);
    CHECK(af_dump().find("AF_MTP_TRACE_OUT=/tmp/trace\n") != std::string::npos);
    unsetenv("AF_MTP_TRACE_OUT");
    unsetenv("AF_E2E_TAP");
    CHECK(af_load_env() == 0 && af_str(AF_MTP_TRACE_OUT).empty() && af_str(AF_MTP_ADAPTER).empty() && af(AF_MTP_TRACE_MAX) == 100000);
    setenv("AF_MTP_ADAPTER", "/model/a.bin", 1);            // both ranks need it
    CHECK(af_load_env() == 0 && af_digest() != d0);
    unsetenv("AF_MTP_ADAPTER");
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

    // Numeric mode tag: one bit per PREFILL_NUM knob (first AF_PREFILL_TAG_BITS), none in upstream's mode;
    // extra BOOT PREFILL_NUM knobs past the 14-bit budget leave the 32-bit mode tag untouched and isolate via af_session_numerics.
    CHECK(af_prefill_num_bits() == 0);
    uint32_t seen = 0;
    int prefill_n = 0;
    for (int i = 0; i < static_cast<int>(AfKnob::COUNT_); ++i) {
        const auto k = static_cast<AfKnob>(i);
        const int64_t was = af_get(k);
        CHECK(af_set(k, af_info(k).off == af_info(k).hi ? af_info(k).lo : af_info(k).hi));
        const uint32_t bits = af_prefill_num_bits();
        if (k == AfKnob::AF_QP_SMQA) CHECK(bits == (1u << 12));
        if (k == AfKnob::AF_OWNER_FFN) CHECK(bits == 0);
        if (af_info(k).numerics == AfNum::PREFILL_NUM) {
            if (prefill_n < AF_PREFILL_TAG_BITS) {
                const bool one = bits != 0 && (bits & (bits - 1)) == 0 && (bits & seen) == 0 && bits < (1u << AF_PREFILL_TAG_BITS);
                CHECK(one);
                seen |= bits;
            } else {
                CHECK(af_info(k).klass == AfClass::BOOT && bits == 0);
            }
            ++prefill_n;
        } else {
            CHECK(bits == 0);
        }
        af_set(k, was);
    }

    // Every lower-12 tag stays bit-identical with QP off. Toggling QP
    // uses free bit 10 (af_mode_tag) without touching upstream bits 0..8 or 12..20.
    for (uint32_t legacy = 0; legacy != 4096; ++legacy) {
        const uint32_t upstream = (legacy * 0x58f3u) & ~AF_TAG_MASK;
        const uint32_t old = af_mode_tag(upstream, legacy);
        const uint32_t qp = af_mode_tag(old, legacy | 4096u);
        CHECK(qp == (old | (1u << 10)));
        CHECK(af_mode_tag(qp, legacy) == old);
        CHECK(af_mode_tag(qp, 0) == upstream);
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
            int other = 1;                                                             // the first number that the rule does not leave out
            while (differs && (" " + std::string(rules[i].when) + " ").find(" " + set.back() + "!=" + std::to_string(other) + " ") != std::string::npos) ++other;
            setenv(set.back().c_str(), differs ? std::to_string(other).c_str() : w.substr(eq + 1).c_str(), 1);
        }
        CHECK(af_load_env() == 0 && af_rule_applies(rules[i].when) && !af_rule_refusal().empty());
        for (const std::string& n : set) unsetenv(n.c_str());
    }
    CHECK(af_load_env() == 0 && af_rule_refusal().empty());
    std::string unknown;
    CHECK(!af_rule_applies("AF_LOG_KNOBS=1 AF_NOPE=1", &unknown) && unknown == "AF_NOPE");
    for (int v = 0, kernels = 0; v < 64; ++v) {      // AF_OPTC_TILE: the switch in src/af/optc_tiles.cu has ten cases, each with 4 or 8 row tiles per group
        const bool known = [](int f) { for (int k : {1, 2, 3, 4, 8, 11, 15, 18, 26, 30}) if (f == k) return true; return false; }(v & 31);
        kernels += known;
        CHECK(af_rule_refusal([v](AfKnob k) { return k == AfKnob::AF_OPTC_TILE ? v : af_get(k); }).empty() == (v == 0 || known));
        CHECK(v < 63 || kernels == 20);
    }
    CHECK(af_rule_applies("AF_KV_SPLIT=2", nullptr, [](AfKnob k) { return k == AfKnob::AF_KV_SPLIT ? 2 : af_get(k); }));
    CHECK(af_rule_applies("AF_LOG_KNOBS=1") && !af_rule_applies("AF_LOG_KNOBS!=1") && !af_rule_applies("AF_LOG_KNOBS=1 AF_KV_SPLIT!=0"));
    std::printf(fails ? "af knobs: %d failures\n" : "af knobs: ok\n", fails);
    return fails ? 1 : 0;
}
