#pragma once
// Shared helpers of the ArcFlash memory code. Host only, no CUDA calls.

#include "af_knobs.h"

#include <cstdint>
#include <cstdlib>
#include <string>

namespace nc {

// Value of an integer knob that another part of ArcFlash owns, or `absent` when this build does not have it.
inline int64_t af_opt(const char* name, int64_t absent) {
    const int i = af_find(name);
    return i < 0 ? absent : af_get(static_cast<AfKnob>(i));
}

// On/off switch of upstream, read the way upstream reads it.
inline bool nc_env_on(const char* name, bool def) {
    const char* e = std::getenv(name);
    return e ? std::atoi(e) != 0 : def;
}

// MemAvailable of /proc/meminfo in bytes, 0 when it cannot be read.
uint64_t af_mem_available();

} // namespace nc
