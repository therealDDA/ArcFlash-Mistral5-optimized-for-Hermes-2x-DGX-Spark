#pragma once

#include <sys/stat.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace nc {

struct OverlayTensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_size = 0;
};

struct OverlayApplyStats {
    size_t overridden = 0;
    size_t qscales_invalidated = 0;
};

// Resolve either a direct .safetensors file path or an overlay directory containing
// overlay.safetensors (as distributed by Nu0p/NemoChonk-Nano-95B-A7B-Preview-Abliterated).
inline std::string resolve_weight_overlay_path(const std::string& path) {
    if (path.empty()) return "";
    struct stat st{};
    if (stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        std::string p = path;
        while (p.size() > 1 && p.back() == '/') p.pop_back();
        return p + "/overlay.safetensors";
    }
    return path;
}

// Validate and apply overlay tensor entries onto base_tensors.
// Fails closed (leaves base_tensors unmodified) if any overlay tensor is missing from
// the base checkpoint or disagrees on dtype, shape, or byte size.
// If an overlay replaces "<prefix>.weight" without also supplying "<prefix>.qscale_weight",
// any stale base "<prefix>.qscale_weight" is erased so the loader recomputes fresh scales.
template <typename TensorMap>
inline bool validate_and_apply_weight_overlay(
    TensorMap& base_tensors,
    const TensorMap& overlay_tensors,
    const std::string& overlay_label,
    OverlayApplyStats* out_stats = nullptr)
{
    if (overlay_tensors.empty()) {
        std::fprintf(stderr, "[loader] Weight overlay %s contains no tensors.\n",
                     overlay_label.c_str());
        return false;
    }

    for (const auto& kv : overlay_tensors) {
        const auto& name = kv.first;
        const auto& ov   = kv.second;
        auto it = base_tensors.find(name);
        if (it == base_tensors.end()) {
            std::fprintf(stderr,
                         "[loader] Weight overlay %s: tensor '%s' not found in base checkpoint "
                         "(wrong base model?)\n",
                         overlay_label.c_str(), name.c_str());
            return false;
        }
        const auto& base = it->second;
        if (ov.dtype != base.dtype || ov.shape != base.shape || ov.data_size != base.data_size) {
            std::fprintf(stderr,
                         "[loader] Weight overlay %s: tensor '%s' metadata mismatch "
                         "(overlay dtype=%s bytes=%llu vs base dtype=%s bytes=%llu)\n",
                         overlay_label.c_str(), name.c_str(),
                         ov.dtype.c_str(), static_cast<unsigned long long>(ov.data_size),
                         base.dtype.c_str(), static_cast<unsigned long long>(base.data_size));
            return false;
        }
    }

    OverlayApplyStats stats{};
    for (const auto& kv : overlay_tensors) {
        base_tensors[kv.first] = kv.second;
        stats.overridden++;
    }

    const std::string kWeightSuffix = ".weight";
    for (const auto& kv : overlay_tensors) {
        const auto& name = kv.first;
        if (name.size() > kWeightSuffix.size() &&
            name.compare(name.size() - kWeightSuffix.size(), kWeightSuffix.size(), kWeightSuffix) == 0) {
            std::string qname = name.substr(0, name.size() - kWeightSuffix.size()) + ".qscale_weight";
            if (overlay_tensors.find(qname) == overlay_tensors.end()) {
                if (base_tensors.erase(qname) > 0) {
                    stats.qscales_invalidated++;
                }
            }
        }
    }

    if (out_stats) *out_stats = stats;
    return true;
}

} // namespace nc
