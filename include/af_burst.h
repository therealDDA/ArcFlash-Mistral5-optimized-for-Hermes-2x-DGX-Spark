#pragma once
// Which short prompts may hold the running replies back (AF_PF_BURST_HOLD_MS). Host only, tested by tests/test_af_burst.cpp.
//
// A burst is the set of short prompts that arrived after the last reply had ended and before the next one began. It is fixed by request
// numbers in the scheduler round that sends the first token, so a request that comes later never belongs to it. While one of its prompts
// waits in a slot, no decode step runs, and the prompt runs as on an idle engine. All these rounds of one burst together stay inside the
// limit: a prompt starts only if it is expected to end in time. The next burst counts only when the replies have been decoded for as long as
// they stood still, or when the engine was empty in between.

#include <algorithm>
#include <cstdint>

namespace nc {

class AfBurst {
public:
    // The engine holds no session
    void empty() { owed_ms_ = 0.0; close(); }
    // Start of a scheduler round. running = replies that have begun, newest = number of the last request that has arrived
    void round(int running, uint64_t newest) {
        if (running > 0) beside_ = newest;
        else close();
    }
    // A reply has begun and none ran before it
    void begin(uint64_t newest) {
        close();
        if (owed_ms_ <= 0.0) { first_ = beside_ + 1; last_ = newest; }
    }
    bool has(uint64_t id) const { return id >= first_ && id <= last_; }
    bool fits(double limit_ms, double expected_ms) const { return held_ms_ + expected_ms <= limit_ms; }
    void held(double ms) { held_ms_ += ms; owed_ms_ += ms; }
    void decoded(double ms) { owed_ms_ = std::max(0.0, owed_ms_ - ms); }
    double held_ms() const { return held_ms_; }

private:
    void close() { first_ = 1; last_ = 0; held_ms_ = 0.0; }
    uint64_t beside_ = 0;             // the last request that arrived beside a running reply
    uint64_t first_ = 1, last_ = 0;   // the burst, none while first > last
    double   held_ms_ = 0.0;          // time without decoding for this burst
    double   owed_ms_ = 0.0;          // decode time that the replies have to get before the next one
};

} // namespace nc
