#pragma once
// ArcFlash knob access. Values come from the environment once, before first use, and live in atomics so that RUNTIME knobs
// can be switched at idle. Use af(AF_NAME) for integers and af_str(AF_NAME) for strings.

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>

namespace nc {

enum class AfClass : uint8_t { BOOT, GRAPH, RUNTIME };
enum class AfNum : uint8_t { SAME_BITS, PREFILL_NUM, DECODE_NUM, FIX };

enum class AfKnob : int {
#define AF_KNOB(name, klass, numerics, off, def, lo, hi, help) name,
#include "af_knobs.def"
    COUNT_
};

enum class AfStrKnob : int {
#define AF_SKNOB(name, klass, def, help) name,
#include "af_knobs.def"
    COUNT_
};

struct AfKnobInfo {
    const char* name;
    AfClass     klass;
    AfNum       numerics;
    int64_t     off, def, lo, hi;
    const char* help;
};

struct AfStrKnobInfo {
    const char* name;
    AfClass     klass;
    const char* def;
    const char* help;
};

const AfKnobInfo&    af_info(AfKnob k);
const AfStrKnobInfo& af_str_info(AfStrKnob k);
int                  af_find(const std::string& name);  // index into AfKnob or -1

// Relaxed load of the current value. Loads the environment on first use.
int64_t            af_get(AfKnob k);
const std::string& af_get_str(AfStrKnob k);

// Set a value by index. Returns false when the value is out of range. Callers are responsible for the class rules.
bool af_set(AfKnob k, int64_t value);

// Reads the environment. Returns the number of problems (unparsable or out of range values, unknown AF_ names) and
// appends one line per problem to `report`. A bad value keeps the default. Safe to call more than once.
int af_load_env(std::string* report = nullptr);

// Canonical "NAME=value" lines for every knob, in registry order, plus the FNV-1a 64 digest of that text. Equal settings
// give both ranks the same digest, so it leaves AF_E2E_TAP out, a file of rank 0.
std::string af_dump(bool only_changed = false);
uint64_t    af_digest();

// One bit per PREFILL_NUM knob, set while it differs from its off value. The engine puts them into the numeric mode tag of every stored
// prefix. A prompt may still mix the paths that one setting allows (a chunk of an idle engine and one beside running replies), so the tag
// names the setting and not a path.
constexpr int AF_PREFILL_TAG_BITS = 13;
uint32_t af_prefill_num_bits();

// Keep the original twelve settings at bits 20..31. Bits 12..19 contain upstream quantization fields, so adding
// another setting must not shift the old ones down. Bit 9 is unused between the QMMA flag and the quantization fields.
constexpr uint32_t af_prefill_mode_tag(uint32_t base, uint32_t bits) {
    return (base & 0x000ffdffu) | ((bits & 0xfffu) << 20) | (((bits >> 12) & 1u) << 9);
}

// The AF_RULE lines of the registry. arcflash/lib/af_config.py applies the same ones before it starts anything.
struct AfRule { const char* when; const char* message; };
const AfRule* af_rules(int& count);
using AfValueOf = std::function<int64_t(AfKnob)>;                                 // values to judge, the current ones when empty
bool          af_rule_applies(const char* when, std::string* unknown = nullptr, const AfValueOf& value = {});  // all conditions hold
std::string   af_rule_refusal(const AfValueOf& value = {});                       // message of the first rule that applies, or ""

} // namespace nc

#define af(NAME) (::nc::af_get(::nc::AfKnob::NAME))
#define af_str(NAME) (::nc::af_get_str(::nc::AfStrKnob::NAME))
