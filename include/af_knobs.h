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

// The prefill chunks that AF_GDP_WY3 takes. Its launcher and the numeric mode tag both ask here.
constexpr int AF_GDP_WY3_HEADS = 20, AF_GDP_WY3_ROWS = 16;
inline bool af_gdp_wy3_takes(int heads, int rows) { return af_get(AfKnob::AF_GDP_WY3) != 0 && heads == AF_GDP_WY3_HEADS && rows >= AF_GDP_WY3_ROWS; }

// One bit per PREFILL_NUM knob in the order of the registry, set while it differs from its off value. The engine puts them into the numeric
// mode tag of every stored prefix. A prompt may still mix the paths that one setting allows (a chunk of an idle engine and one beside
// running replies), so the tag names the setting and not a path. A new PREFILL_NUM knob belongs behind the last one in the registry: the bits
// of those after it would move, and session files keep the tag.
// With the GDP heads of a rank given, AF_GDP_SCAN_BF16 has no bit where AF_GDP_WY3 takes every chunk that it could run on.
constexpr int AF_PREFILL_TAG_BITS = 14;
uint32_t af_prefill_num_bits(int gdp_heads = 0);

// Upstream's tag holds switches of the prefill in bits 0 to 8 and the weight formats of GDP, trunk and LM head in bits 12 to 20. The knobs
// get the others: 21 to 31, then 9 to 11. Without a knob the tag is upstream's.
constexpr uint32_t AF_TAG_MASK = 0xFFE00E00u;
static_assert(AF_PREFILL_TAG_BITS <= 14, "the numeric mode tag has 14 free bits");
constexpr uint32_t af_mode_tag(uint32_t upstream, uint32_t bits) { return (upstream & ~AF_TAG_MASK) | (bits << 21) | ((bits >> 11) << 9); }

// Is this knob part of the identity of session files now? Those that change stored bytes are, PREFILL_NUM, DECODE_NUM and the fixes that are
// switches, but not at their off value, which is upstream's behaviour. So a new knob that is off leaves the files of earlier builds usable.
bool af_session_knob(AfKnob k);
// Digest of the numeric mode tag and of those knobs, to see inside one process whether stored bytes still fit
uint64_t af_session_numerics(uint32_t mode_tag);

// The AF_RULE lines of the registry. arcflash/lib/af_config.py applies the same ones before it starts anything.
struct AfRule { const char* when; const char* message; };
const AfRule* af_rules(int& count);
using AfValueOf = std::function<int64_t(AfKnob)>;                                 // values to judge, the current ones when empty
bool          af_rule_applies(const char* when, std::string* unknown = nullptr, const AfValueOf& value = {});  // all conditions hold
std::string   af_rule_refusal(const AfValueOf& value = {});                       // message of the first rule that applies, or ""

} // namespace nc

#define af(NAME) (::nc::af_get(::nc::AfKnob::NAME))
#define af_str(NAME) (::nc::af_get_str(::nc::AfStrKnob::NAME))
