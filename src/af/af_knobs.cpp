#include "af_knobs.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>

extern char** environ;

namespace nc {
namespace {


constexpr AfClass BOOT = AfClass::BOOT, GRAPH = AfClass::GRAPH, RUNTIME = AfClass::RUNTIME;
constexpr AfNum SAME_BITS = AfNum::SAME_BITS, PREFILL_NUM = AfNum::PREFILL_NUM, DECODE_NUM = AfNum::DECODE_NUM, FIX = AfNum::FIX;

[[maybe_unused]] constexpr auto kUseAll = std::make_pair(std::make_pair(BOOT, std::make_pair(GRAPH, RUNTIME)),
    std::make_pair(SAME_BITS, std::make_pair(PREFILL_NUM, std::make_pair(DECODE_NUM, FIX))));

constexpr AfKnobInfo kInfo[] = {
#define AF_KNOB(name, klass, numerics, off, def, lo, hi, help) {#name, klass, numerics, off, def, lo, hi, help},
#include "af_knobs.def"
};
constexpr AfStrKnobInfo kStrInfo[] = {
#define AF_SKNOB(name, klass, def, help) {#name, klass, def, help},
#include "af_knobs.def"
    {"", BOOT, "", ""},
};
constexpr AfRule kRules[] = {
#define AF_RULE(when, message) {when, message},
#include "af_knobs.def"
};
constexpr int kCount    = static_cast<int>(AfKnob::COUNT_);
constexpr int kStrCount = static_cast<int>(AfStrKnob::COUNT_);

constexpr bool ranges_ok() {
    for (const auto& i : kInfo) {
        if (i.lo > i.hi || i.off < i.lo || i.off > i.hi || i.def < i.lo || i.def > i.hi) return false;
    }
    return true;
}
static_assert(ranges_ok(), "af_knobs.def: off and default must lie inside [min, max]");
constexpr int prefill_num_knobs() {
    int n = 0;
    for (const auto& i : kInfo) n += i.numerics == PREFILL_NUM;
    return n;
}
static_assert(prefill_num_knobs() <= AF_PREFILL_TAG_BITS, "the numeric mode tag has no bit left for another PREFILL_NUM knob");

std::atomic<int64_t> g_val[kCount];
std::string          g_str[kStrCount + 1];
std::once_flag       g_once;
std::mutex           g_mu;

bool parse_i64(const char* s, int64_t& out) {
    if (s == nullptr || *s == '\0') return false;
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(s, &end, 0);
    if (errno != 0 || end == s || *end != '\0') return false;
    out = static_cast<int64_t>(v);
    return true;
}

int load_locked(std::string* report) {
    int problems = 0;
    auto note = [&](const std::string& line) {
        ++problems;
        if (report != nullptr) { *report += line; *report += '\n'; }
    };
    int64_t neutral = 0;
    if (const char* n = std::getenv("AF_NEUTRAL")) {
        if (!parse_i64(n, neutral)) { neutral = 0; note(std::string("AF_NEUTRAL: not an integer: ") + n); }
    }
    for (int i = 0; i < kCount; ++i) {
        int64_t v = neutral ? kInfo[i].off : kInfo[i].def;
        if (const char* e = std::getenv(kInfo[i].name)) {
            int64_t p = 0;
            if (!parse_i64(e, p)) {
                note(std::string(kInfo[i].name) + ": not an integer: '" + e + "'");
            } else if (p < kInfo[i].lo || p > kInfo[i].hi) {
                note(std::string(kInfo[i].name) + "=" + e + " is outside [" + std::to_string(kInfo[i].lo) + ", " +
                     std::to_string(kInfo[i].hi) + "]");
            } else {
                v = p;
            }
        }
        g_val[i].store(v, std::memory_order_relaxed);
    }
    for (int i = 0; i < kStrCount; ++i) {
        const char* e = std::getenv(kStrInfo[i].name);
        g_str[i] = (e != nullptr) ? e : kStrInfo[i].def;
    }
    for (char** p = environ; p != nullptr && *p != nullptr; ++p) {
        if (std::strncmp(*p, "AF_", 3) != 0) continue;
        const char* eq = std::strchr(*p, '=');
        const std::string name(*p, eq != nullptr ? static_cast<size_t>(eq - *p) : std::strlen(*p));
        if (name == "AF_NEUTRAL") continue;
        bool known = af_find(name) >= 0;
        for (int i = 0; !known && i < kStrCount; ++i) known = (name == kStrInfo[i].name);
        if (!known) note(name + ": unknown knob");
    }
    return problems;
}

void ensure_loaded() {
    std::call_once(g_once, [] {
        std::string report;
        std::lock_guard<std::mutex> lk(g_mu);
        if (load_locked(&report) > 0) std::fprintf(stderr, "[af] knob problems:\n%s", report.c_str());
    });
}

} // namespace

const AfKnobInfo& af_info(AfKnob k) { return kInfo[static_cast<int>(k)]; }
const AfStrKnobInfo& af_str_info(AfStrKnob k) { return kStrInfo[static_cast<int>(k)]; }

int af_find(const std::string& name) {
    for (int i = 0; i < kCount; ++i) if (name == kInfo[i].name) return i;
    return -1;
}

int64_t af_get(AfKnob k) {
    ensure_loaded();
    return g_val[static_cast<int>(k)].load(std::memory_order_relaxed);
}

const std::string& af_get_str(AfStrKnob k) {
    ensure_loaded();
    return g_str[static_cast<int>(k)];
}

bool af_set(AfKnob k, int64_t value) {
    ensure_loaded();
    const auto& i = af_info(k);
    if (value < i.lo || value > i.hi) return false;
    g_val[static_cast<int>(k)].store(value, std::memory_order_relaxed);
    return true;
}

int af_load_env(std::string* report) {
    ensure_loaded();
    std::lock_guard<std::mutex> lk(g_mu);
    return load_locked(report);
}

const AfRule* af_rules(int& count) {
    count = static_cast<int>(sizeof(kRules) / sizeof(kRules[0]));
    return kRules;
}

bool af_rule_applies(const char* when, std::string* unknown, const AfValueOf& value) {
    const std::string all = when;
    for (size_t at = 0; at < all.size();) {
        const size_t end = std::min(all.find(' ', at), all.size()), eq = all.find('=', at);
        if (eq >= end) { if (unknown) *unknown = all.substr(at, end - at); return false; }
        const bool        differs = eq > at && all[eq - 1] == '!';
        const std::string name    = all.substr(at, eq - at - (differs ? 1 : 0)), want = all.substr(eq + 1, end - eq - 1);
        bool same = false, known = false;
        if (const int id = af_find(name); id >= 0) {
            int64_t v = 0;
            known = parse_i64(want.c_str(), v);
            same  = known && (value ? value(static_cast<AfKnob>(id)) : af_get(static_cast<AfKnob>(id))) == v;
        }
        for (int i = 0; i < kStrCount && !known; ++i) {
            if (name == kStrInfo[i].name) { known = true; same = af_get_str(static_cast<AfStrKnob>(i)) == want; }
        }
        if (!known) { if (unknown) *unknown = name; return false; }
        if (same == differs) return false;
        at = end + 1;
    }
    return true;
}

std::string af_rule_refusal(const AfValueOf& value) {
    for (const AfRule& r : kRules) if (af_rule_applies(r.when, nullptr, value)) return r.message;
    return {};
}

uint32_t af_prefill_num_bits(int gdp_heads) {
    const bool no_bf16 = af_gdp_wy3_takes(gdp_heads, 32);   // the engine sends chunks of 32 rows and more to these kernels
    uint32_t bits = 0;
    for (int i = 0, n = 0; i < kCount; ++i) {
        if (kInfo[i].numerics != PREFILL_NUM) continue;
        const auto k = static_cast<AfKnob>(i);
        const bool on = af_get(k) != kInfo[i].off && !(no_bf16 && k == AfKnob::AF_GDP_SCAN_BF16);
        bits |= (on ? 1u : 0u) << n++;
    }
    return bits;
}

bool af_session_knob(AfKnob key) {
    const auto& k = af_info(key);
    if (af_get(key) == k.off) return false;
    return k.numerics == PREFILL_NUM || k.numerics == DECODE_NUM || (k.numerics == FIX && k.lo == 0 && k.hi == 1);
}

uint64_t af_session_numerics(uint32_t mode_tag) {
    uint64_t h = 0xcbf29ce484222325ull;
    const auto add = [&h](uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
    add(mode_tag);
    for (int i = 0; i < kCount; ++i) {
        const auto k = static_cast<AfKnob>(i);
        if (!af_session_knob(k)) continue;
        add(static_cast<uint64_t>(i));  // apart from the value, or one knob at 2 would look like the next one at 1
        add(static_cast<uint64_t>(af_get(k)));
    }
    return h;
}

std::string af_dump(bool only_changed) {
    ensure_loaded();
    std::string out;
    for (int i = 0; i < kCount; ++i) {
        const int64_t v = g_val[i].load(std::memory_order_relaxed);
        if (only_changed && v == kInfo[i].off) continue;
        out += std::string(kInfo[i].name) + "=" + std::to_string(v) + "\n";
    }
    for (int i = 0; i < kStrCount; ++i) {
        if (only_changed && g_str[i] == kStrInfo[i].def) continue;
        out += std::string(kStrInfo[i].name) + "=" + g_str[i] + "\n";
    }
    return out;
}

uint64_t af_digest() {
    uint64_t h = 1469598103934665603ull;
    std::string text = af_dump(false);
    // The tap file belongs to rank 0 alone, and the ranks compare their digests after a change at run time (kPerRank in af_pair.cpp too)
    const std::string tap = "AF_E2E_TAP=" + af_str(AF_E2E_TAP) + "\n";
    text.erase(text.rfind(tap), tap.size());
    for (unsigned char c : text) { h ^= c; h *= 1099511628211ull; }
    return h;
}

} // namespace nc
