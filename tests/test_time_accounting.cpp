#include "nc_time_accounting.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <thread>

int main() {
    int failed = 0;
    auto expect_u64 = [&](const char* name, uint64_t got, uint64_t want) {
        if (got == want) return;
        std::printf("FAIL %s: got %llu, want %llu\n",
                    name, static_cast<unsigned long long>(got),
                    static_cast<unsigned long long>(want));
        ++failed;
    };
    auto expect_true = [&](const char* name, bool ok) {
        if (ok) return;
        std::printf("FAIL %s\n", name);
        ++failed;
    };

    expect_u64("bucket negative", nc::decode_batch_bucket(-4), 0);
    expect_u64("bucket zero", nc::decode_batch_bucket(0), 0);
    expect_u64("bucket one", nc::decode_batch_bucket(1), 0);
    for (int b = 2; b <= 15; ++b) {
        expect_u64("bucket 2..15", nc::decode_batch_bucket(b), static_cast<uint64_t>(b - 1));
    }
    expect_u64("bucket sixteen", nc::decode_batch_bucket(16), 15);
    expect_u64("bucket large", nc::decode_batch_bucket(1000), 15);
    expect_u64("bucket count", nc::GPU_DECODE_BUCKETS, 16);

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::time_point{} + std::chrono::microseconds(1000);
    expect_u64("elapsed positive", nc::elapsed_us(t0, t0 + std::chrono::microseconds(123)), 123);
    expect_u64("elapsed negative clamp", nc::elapsed_us(t0, t0 - std::chrono::microseconds(1)), 0);
    expect_u64("elapsed equal", nc::elapsed_us(t0, t0), 0);

    std::atomic<uint64_t> added{0};
    nc::add_us(added, 17);
    nc::add_us(added, 25);
    expect_u64("add_us", added.load(std::memory_order_relaxed), 42);

    std::atomic<uint64_t> capture_us{0};
    std::atomic<uint64_t> capture_count{0};
    {
        nc::ScopedCaptureTimer timer(capture_us, capture_count);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        expect_u64("capture count inside", capture_count.load(std::memory_order_relaxed), 0);
    }
    expect_u64("capture count RAII", capture_count.load(std::memory_order_relaxed), 1);
    expect_true("capture elapsed RAII", capture_us.load(std::memory_order_relaxed) > 0);

    expect_u64("counter delta normal", nc::TimeAccountingRollup::counter_delta(100, 40), 60);
    expect_u64("counter delta equal", nc::TimeAccountingRollup::counter_delta(40, 40), 0);
    expect_u64("counter delta restart", nc::TimeAccountingRollup::counter_delta(3, 40), 0);
    expect_u64("counter delta rollover guard",
               nc::TimeAccountingRollup::counter_delta(3, std::numeric_limits<uint64_t>::max() - 2), 0);
    expect_u64("counter delta max",
               nc::TimeAccountingRollup::counter_delta(std::numeric_limits<uint64_t>::max(), 0),
               std::numeric_limits<uint64_t>::max());

    nc::TimeAccountingRollup rollup;
    rollup.gpu_prefill_us_total = 100;
    for (int i = 0; i < nc::GPU_DECODE_BUCKETS; ++i) {
        rollup.gpu_decode_us_by_b[i] = static_cast<uint64_t>(i + 1);
    }
    rollup.gpu_idle_us_total = 200;
    rollup.gpu_overhead_us_total = 300;
    expect_u64("total decode", rollup.total_decode_us(), 136);
    expect_u64("partition sum", rollup.accounted_us(), 100 + 136 + 200 + 300);

    const uint64_t accounted_before_capture = rollup.accounted_us();
    rollup.graph_capture_us_total = 50;
    rollup.graph_capture_count_total = 2;
    expect_u64("graph capture non-additive", rollup.accounted_us(), accounted_before_capture);
    expect_u64("graph capture count", rollup.graph_capture_count_total, 2);
    expect_true("graph capture subset",
                rollup.graph_capture_us_total <= rollup.gpu_prefill_us_total + rollup.total_decode_us());

    return failed == 0 ? 0 : 1;
}
