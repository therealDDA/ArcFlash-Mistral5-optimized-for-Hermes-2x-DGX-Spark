#pragma once
// ArcFlash knob access. Values come from the environment once, before first use, and live in atomics so that RUNTIME knobs
// can be switched at idle. Use af(AF_NAME) for integers and af_str(AF_NAME) for strings.

#include <atomic>
#include <cstdint>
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

// Canonical "NAME=value" lines for every knob, in registry order, plus the FNV-1a 64 digest of that text.
std::string af_dump(bool only_changed = false);
uint64_t    af_digest();

} // namespace nc

#define af(NAME) (::nc::af_get(::nc::AfKnob::NAME))
#define af_str(NAME) (::nc::af_get_str(::nc::AfStrKnob::NAME))
