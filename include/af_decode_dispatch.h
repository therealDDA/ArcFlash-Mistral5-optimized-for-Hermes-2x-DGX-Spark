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

// Flash output weights have 10 K128 groups. The pre-wait loads use a
// compile-time extent, so a changed split policy must fall back.
constexpr int AF_GDP_WO_K = 1280;
constexpr int AF_GDP_WO_N = 5632;
template<int NM> inline constexpr int af_gdp_wo_splits = NM == 1 ? 1 : 2;

// Only the two fixed Flash WO layouts. The caller has already validated
// the fused GDP geometry and must launch these two grids consecutively.
inline bool af_gdp_wo_pdl(bool enabled, int m, int n, int k, int rot, bool supported_code) {
    return enabled && AfDecodeDispatch::active() && 1 <= m && m <= 32 &&
           n == AF_GDP_WO_N && k == AF_GDP_WO_K && rot == 128 && supported_code;
}

inline bool af_gdp_wo_split_matches(int m, int splits) {
    return splits == (m <= 8 ? af_gdp_wo_splits<1> : af_gdp_wo_splits<2>);
}

} // namespace nc
