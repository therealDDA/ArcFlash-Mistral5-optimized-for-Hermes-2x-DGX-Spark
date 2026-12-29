#pragma once

// The same short-row launchers also handle small prompt chunks. Keep decode
// numerics out of prompt construction, including packed prompts. The engine
// captures all participating streams from one host thread. CUDA graph replay
// uses the launch choices already recorded in the graph.
namespace nc {

class AfDecodeDispatch {
public:
    explicit AfDecodeDispatch(bool enabled) : saved_(enabled_) { enabled_ = enabled; }
    ~AfDecodeDispatch() { enabled_ = saved_; }
    AfDecodeDispatch(const AfDecodeDispatch&) = delete;
    AfDecodeDispatch& operator=(const AfDecodeDispatch&) = delete;
    static bool active() { return enabled_; }

private:
    inline static thread_local bool enabled_ = false;
    bool saved_;
};

// Only the N128 short-row GEMMs called immediately after the same-stream
// quantizer, fused W1, or strict row sum are valid secondary grids.
inline bool af_dense_pdl(bool enabled, int m, int n, int k) {
    return enabled && AfDecodeDispatch::active() && 1 <= m && m <= 8 &&
           128 <= n && n <= 65536 && n % 128 == 0 && k >= 128 && k % 128 == 0;
}

} // namespace nc
