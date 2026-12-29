// Host test for the two identities of a stored prefix: the numeric mode tag in memory, and the knobs in the name of the session files.
#include "af_knobs.h"
#include "af_session_key.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

constexpr int COUNT = static_cast<int>(AfKnob::COUNT_);
static AfKnob knob(int i) { return static_cast<AfKnob>(i); }
static int64_t not_off(AfKnob k) { const auto& f = af_info(k); return f.off == f.hi ? f.lo : f.hi; }
static bool single(uint32_t v) { return v != 0 && (v & (v - 1)) == 0; }

// The fields of upstream's tag, as in NemoChonkEngine::init()
constexpr uint32_t UPSTREAM = 0x001FF1FFu;
static uint32_t upstream(uint32_t mx8, uint32_t fuse, uint32_t qmma, uint32_t gdp, uint32_t trunk, uint32_t lm_head) {
    return (mx8 & 0xF) | ((fuse & 0xF) << 4) | (qmma << 8) | ((gdp & 7) << 12) | ((trunk & 7) << 15) | ((lm_head & 7) << 18);
}
static_assert((AF_TAG_MASK & UPSTREAM) == 0 && (AF_TAG_MASK | UPSTREAM) == 0xFFFFFFFFu, "every bit has one owner");

static void tag() {
    CHECK(af_prefill_num_bits() == 0);
    std::vector<uint32_t> own;                          // the bit of every PREFILL_NUM knob, in registry order
    for (int i = 0; i < COUNT; ++i) {
        const AfKnob k = knob(i);
        CHECK(af_set(k, not_off(k)));
        const uint32_t bits = af_prefill_num_bits(), t = af_mode_tag(0, bits);
        af_set(k, af_info(k).off);
        if (af_info(k).numerics != AfNum::PREFILL_NUM) { CHECK(bits == 0 && t == 0); continue; }
        CHECK(single(t) && (t & UPSTREAM) == 0);
        for (uint32_t o : own) CHECK(o != t);
        own.push_back(t);
    }
    CHECK(!own.empty() && static_cast<int>(own.size()) <= AF_PREFILL_TAG_BITS);
    // Session files keep the tag, so the bits of these stay where they are. A new knob belongs behind the last one.
    const char* names[] = {"AF_PF_CURSOR_TP2", "AF_PF_QUANTUM_FRAC", "AF_PF_BURST_HOLD_MS", "AF_PF_SHORT_SHARE", "AF_PF_SHORT_MS", "AF_BALANCED_CHUNKS",
                           "AF_TP2_SEQ_TRUNK", "AF_TURN_CKPT_MIN", "AF_PREFILL_YIELD", "AF_STRICT_SUMS", "AF_PF_PACK", "AF_GDP_SCAN_BF16"};
    int n = 0;
    for (const char* name : names) {
        const int id = af_find(name);
        CHECK(id >= 0);
        if (id < 0) continue;
        const AfKnob k = knob(id);
        af_set(k, not_off(k));
        CHECK(af_mode_tag(0, af_prefill_num_bits()) == (n < 11 ? 0x00200000u << n : 0x00000200u << (n - 11)));
        af_set(k, af_info(k).off);
        ++n;
    }
    // All bits that there is room for, a knob or not
    uint32_t seen = 0;
    for (int b = 0; b < AF_PREFILL_TAG_BITS; ++b) {
        const uint32_t t = af_mode_tag(0, 1u << b);
        CHECK(single(t) && (t & (UPSTREAM | seen)) == 0);
        seen |= t;
    }
    CHECK(seen == AF_TAG_MASK);

    // Upstream's part stays as it is with and without knobs, for every value that it can have
    const uint32_t all = (1u << AF_PREFILL_TAG_BITS) - 1u;
    long wrong = 0;
    for (uint32_t s = 0; s < 512; ++s) {
        for (uint32_t f = 0; f < 512; ++f) {
            const uint32_t u = upstream(s, s >> 4, s >> 8, f, f >> 3, f >> 6);
            wrong += af_mode_tag(u, 0) != u || af_mode_tag(u, all) != (u | AF_TAG_MASK) || af_mode_tag(af_mode_tag(u, all), 0) != u;
        }
    }
    CHECK(wrong == 0);
    // FITQ2 and MXFP8 LM heads (5 and 1) differ in the bit that a twelfth knob had taken
    CHECK(upstream(0, 0, 0, 5, 5, 5) == 0x0016D000u && af_mode_tag(0x0016D000u, 0) == 0x0016D000u);
    CHECK(af_mode_tag(upstream(0, 0, 0, 5, 5, 5), all) != af_mode_tag(upstream(0, 0, 0, 5, 5, 1), all));
}

// AF_GDP_WY3 computes upstream's bits. Where it takes every chunk, AF_GDP_SCAN_BF16 has no effect and no bit.
static void wy3() {
    af_set(AfKnob::AF_GDP_SCAN_BF16, 1);
    const uint32_t bf16 = af_prefill_num_bits();
    CHECK(single(bf16) && af_prefill_num_bits(20) == bf16 && !af_gdp_wy3_takes(20, 4096));
    for (int mode = 1; mode <= af_info(AfKnob::AF_GDP_WY3).hi; ++mode) {
        af_set(AfKnob::AF_GDP_WY3, mode);
        CHECK(af_gdp_wy3_takes(20, 16) && af_gdp_wy3_takes(20, 32) && !af_gdp_wy3_takes(20, 15));
        CHECK(af_prefill_num_bits(20) == 0);
        for (int heads : {0, 1, 5, 10, 24, 40}) CHECK(!af_gdp_wy3_takes(heads, 4096) && af_prefill_num_bits(heads) == bf16);
        af_set(AfKnob::AF_PF_PACK, 8192);               // the others keep theirs
        CHECK(single(af_prefill_num_bits(20)) && af_prefill_num_bits(10) == (af_prefill_num_bits(20) | bf16));
        af_set(AfKnob::AF_PF_PACK, 0);
    }
    af_set(AfKnob::AF_GDP_SCAN_BF16, 0);
    CHECK(af_prefill_num_bits(20) == 0 && af_prefill_num_bits(10) == 0);
    af_set(AfKnob::AF_GDP_WY3, 0);
}

static std::string lines() {
    IdentityText t;
    for (int i = 0; i < COUNT; ++i) if (af_session_knob(knob(i))) t.add(af_info(knob(i)).name, af_get(knob(i)));
    return t.text();
}

static void session() {
    // No knob at its off value leaves a trace, so a build without it has the same name
    CHECK(lines().empty());
    std::map<uint64_t, std::string> seen{{af_session_numerics(0), ""}};
    int n = 0;
    for (int i = 0; i < COUNT; ++i) {
        const AfKnob k = knob(i);
        const auto& f = af_info(k);
        const bool counts = f.numerics == AfNum::PREFILL_NUM || f.numerics == AfNum::DECODE_NUM || (f.numerics == AfNum::FIX && f.lo == 0 && f.hi == 1);
        for (int64_t v = f.lo; v <= f.hi && v < f.lo + 300; ++v) {
            af_set(k, v);
            const bool here = counts && v != f.off;
            const std::string want = here ? std::string(f.name) + "=" + std::to_string(v) + "\n" : "";
            CHECK(lines() == want);
            // Every setting has a digest of its own, neighbours in the registry too
            const auto got = seen.emplace(af_session_numerics(0), want);
            CHECK(got.first->second == want);
            n += here;
        }
        af_set(k, f.off);
    }
    CHECK(n > 1000 && static_cast<int>(seen.size()) == n + 1);
    CHECK(af_session_numerics(0) != af_session_numerics(0x200) && af_session_numerics(0) != af_session_numerics(0x00200000));
    af_set(AfKnob::AF_MULTI_MIXED, 2);
    const uint64_t mixed = af_session_numerics(0);
    af_set(AfKnob::AF_MULTI_MIXED, 0);
    af_set(AfKnob::AF_MULTI_K0, 1);                     // the next knob in the registry, one less
    CHECK(af_session_numerics(0) != mixed);
    af_set(AfKnob::AF_MULTI_K0, 0);

    // The defaults: only the fixes that are on
    unsetenv("AF_NEUTRAL");
    CHECK(af_load_env() == 0);
    std::string fixes;
    for (int i = 0; i < COUNT; ++i) {
        const auto& f = af_info(knob(i));
        CHECK(f.def == f.off || f.numerics == AfNum::FIX || f.numerics == AfNum::SAME_BITS);
        if (f.numerics == AfNum::FIX && f.lo == 0 && f.hi == 1 && f.def == 1) fixes += std::string(f.name) + "=1\n";
    }
    CHECK(!fixes.empty() && lines() == fixes);
}

int main() {
    setenv("AF_NEUTRAL", "1", 1);
    CHECK(af_load_env() == 0);
    tag();
    wy3();
    session();
    std::printf(fails ? "test_af_mode_tag: %d FAILED\n" : "test_af_mode_tag: ok\n", fails);
    return fails != 0;
}
