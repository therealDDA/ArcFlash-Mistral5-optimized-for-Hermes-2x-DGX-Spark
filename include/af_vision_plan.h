#pragma once
// Work buffers of the vision tower as offsets into one block (AF_VISION_COMPACT, AF_VISION_ARENA_ALIAS). Host only, no CUDA calls.
// tools/memplan.py has the same formulas in vision_work() and vision_upstream(), tests/test_af_memplan.py compares them.

#include <algorithm>
#include <cstdint>

namespace nc {

constexpr int      AF_VIS_MAX_SIDE    = 1540;                  // VisionConfig::max_image_size
constexpr int      AF_VIS_LAYERS      = 30;
// One encoder layer in BF16: wqkv, wo, w13, w2 and two norms
constexpr uint64_t AF_VIS_LAYER_BYTES = (6144ULL + 2048 + 12288 + 6144) * 2048 * 2 + 2 * 2048 * 2;
constexpr int      AF_VIS_SLOTS       = 2;                     // layer slots of AF_VISION_RESIDENCY cached and stream
constexpr int      AF_VIS_STAGES      = 4;                     // pinned staging buffers of the same modes
constexpr uint64_t AF_VIS_STAGE_BYTES = 8ULL << 20;
constexpr uint64_t AF_VIS_SLOT_ALIGN  = 4096;

constexpr uint64_t af_vis_slot_bytes() { return (AF_VIS_LAYER_BYTES + AF_VIS_SLOT_ALIGN - 1) / AF_VIS_SLOT_ALIGN * AF_VIS_SLOT_ALIGN; }

struct AfVisionDims {
    int hidden = 2048, ff = 6144, patch = 14, merge = 2, text = 5632;
    int split  = 6000;                                         // the encoder runs the MLP in two parts above this number of patches
};

// Rows of the first MLP part, cut at (n / 2) & ~31, so that the second part is the larger one
constexpr int af_vis_split(int n_p, int split = 6000) { return n_p > split ? ((n_p / 2) & ~31) : n_p; }
constexpr int af_vis_mlp_rows(int n_p, int split = 6000) { return n_p <= split ? n_p : std::max(split, n_p - af_vis_split(n_p, split)); }

struct AfVisionLayout {
    uint64_t rgb = 0, patches = 0, x = 0, norm = 0, qkv = 0, attn_o = 0, r = 0, w13 = 0, ff = 0, merged = 0, proj2048 = 0, proj_text = 0;
    uint64_t total = 0;
};

// compact: the input image, qkv, the gate and up rows of the MLP and the merged patches are never needed at the same time and share one
// region, and the second half of a split MLP reuses the rows of the first half.
inline AfVisionLayout af_vision_layout(int height, int width, bool compact, const AfVisionDims& d = {}) {
    const auto     u = [](int v) { return static_cast<uint64_t>(v); };
    const int      h_p = height / d.patch, w_p = width / d.patch, n_p = h_p * w_p;
    const uint64_t D = u(d.hidden), FF = u(d.ff), PATCH = 3 * u(d.patch) * u(d.patch);
    const uint64_t P = u(n_p), M = u(h_p / d.merge) * u(w_p / d.merge), MM = u(d.merge) * u(d.merge);
    AfVisionLayout l;
    uint64_t top = 0;
    const auto put = [&top](uint64_t& off, uint64_t bytes) { off = top; top += (bytes + 255) & ~255ULL; };
    put(l.x, P * D * 2);
    put(l.norm, P * D * 2);
    put(l.attn_o, P * D * 2);
    put(l.r, P * D * 2);
    const uint64_t rows = compact ? u(af_vis_mlp_rows(n_p, d.split)) : P;
    put(l.ff, rows * FF * 2);
    const uint64_t shared = top;
    uint64_t end = top;
    const auto next = [&] { end = std::max(end, top); if (compact) top = shared; };
    put(l.rgb, 3 * u(height) * u(width) * 4);
    put(l.patches, P * PATCH * 2);
    next();
    put(l.qkv, P * 3 * D * 2);
    next();
    put(l.w13, rows * 2 * FF * 2);
    next();
    put(l.merged, M * D * MM * 2);
    put(l.proj2048, M * D * 2);
    put(l.proj_text, M * u(d.text) * 2);
    l.total = std::max(end, top);
    return l;
}

// Sum of the separate allocations of ensure_vision_arena()
inline uint64_t af_vision_upstream_bytes(int height, int width, int text_dim = 5632) {
    constexpr uint64_t D = 2048, FF = 6144, PATCH = 3 * 14 * 14;
    const uint64_t P = static_cast<uint64_t>((height / 14) * (width / 14)), M = static_cast<uint64_t>((height / 28) * (width / 28));
    return 3ULL * static_cast<uint64_t>(height) * static_cast<uint64_t>(width) * 4 + P * 2 * (PATCH + 4 * D + 3 * D + 3 * FF)
           + M * 2 * (5 * D + static_cast<uint64_t>(text_dim));
}

} // namespace nc
