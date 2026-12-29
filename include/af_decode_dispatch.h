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

} // namespace nc
