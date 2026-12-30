#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

namespace nc {

inline constexpr int GPU_DECODE_BUCKETS = 16;

inline int decode_batch_bucket(int b) {
    if (b <= 1) return 0;
    if (b >= GPU_DECODE_BUCKETS) return GPU_DECODE_BUCKETS - 1;
    return b - 1;
}

inline uint64_t elapsed_us(
    std::chrono::steady_clock::time_point t0,
    std::chrono::steady_clock::time_point t1) {
    const auto delta = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    return delta > 0 ? static_cast<uint64_t>(delta) : 0;
}

inline void add_us(std::atomic<uint64_t>& dst, uint64_t delta_us) {
    dst.fetch_add(delta_us, std::memory_order_relaxed);
}

// Host wall time enclosing scheduler phases, not CUDA-event kernel time.
// graph_capture_us_total is a subset of those phases, not an additive bucket.
struct ScopedCaptureTimer {
    ScopedCaptureTimer(
        std::atomic<uint64_t>& graph_capture_us_total,
        std::atomic<uint64_t>& graph_capture_count_total)
        : graph_capture_us_total_(graph_capture_us_total),
          graph_capture_count_total_(graph_capture_count_total),
          t0_(std::chrono::steady_clock::now()) {}

    ScopedCaptureTimer(const ScopedCaptureTimer&) = delete;
    ScopedCaptureTimer& operator=(const ScopedCaptureTimer&) = delete;

    ~ScopedCaptureTimer() {
        add_us(graph_capture_us_total_, elapsed_us(t0_, std::chrono::steady_clock::now()));
        graph_capture_count_total_.fetch_add(1, std::memory_order_relaxed);
    }

private:
    std::atomic<uint64_t>& graph_capture_us_total_;
    std::atomic<uint64_t>& graph_capture_count_total_;
    std::chrono::steady_clock::time_point t0_;
};

struct TimeAccountingRollup {
    uint64_t gpu_prefill_us_total = 0;
    uint64_t gpu_decode_us_by_b[GPU_DECODE_BUCKETS] = {};
    uint64_t gpu_idle_us_total = 0;
    uint64_t gpu_overhead_us_total = 0;
    uint64_t graph_capture_us_total = 0;
    uint64_t graph_capture_count_total = 0;

    uint64_t total_decode_us() const {
        uint64_t total = 0;
        for (int i = 0; i < GPU_DECODE_BUCKETS; ++i) total += gpu_decode_us_by_b[i];
        return total;
    }

    uint64_t accounted_us() const {
        return gpu_prefill_us_total + total_decode_us() + gpu_idle_us_total + gpu_overhead_us_total;
    }

    static uint64_t counter_delta(uint64_t cur, uint64_t prev) {
        return cur >= prev ? cur - prev : 0;
    }
};

} // namespace nc
