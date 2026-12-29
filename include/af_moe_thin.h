#pragma once

#include <cstddef>

namespace nc {

// Flash TP2 has ten routes per token. The two prefill
// workspaces used for partials and the inverse map are idle on this arm.
// Keep the existing graph, prompt and strict-sums boundaries explicit.
constexpr int af_moe_thin_width(int mode, bool decode, bool strict, int t, int experts, int h, int l,
                                size_t workspace) {
    if (!decode || strict || (mode != 1 && mode != 2) || t < 9 || t > 64 ||
        experts < 10 || experts > 512 || h < 128 || h > 22528 || l < 128 || l > 22528 ||
        ((h | l) & 127) != 0 || size_t(t) * 10 * l * sizeof(float) > workspace) return 0;
    return mode == 1 ? 16 : 8;
}

// A first group costs one route. Every extra group for that expert costs
// another full width, even when duplicate IDs are present.
constexpr int af_moe_thin_bound(int slots, int experts, int width) {
    return slots <= experts ? slots : experts + (slots - experts) / width;
}

} // namespace nc
