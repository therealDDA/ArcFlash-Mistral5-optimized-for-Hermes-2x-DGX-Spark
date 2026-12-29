#pragma once
// Commands on the engine's local socket: one line {"af":"NAME", ...}, one line back. They serve benchmarks and the launcher.
//
//   {"af":"knobs"}                        every knob that differs from its off value, digest and epoch
//   {"af":"knobs","set":{"AF_X":1}}       changes RUNTIME knobs on both ranks once no request is active (AF_ALLOW_RUNTIME_KNOBS=1)
//   {"af":"clear_prefixes"}               forgets every stored prefix, same condition
//   {"af":"score","ids":[...]}            negative log likelihood of every prompt token after the first (AF_SCORE=1)
//                                         "top":true adds the first choice, "gap":true adds its logit minus the target logit
//   {"af":"drain","seconds":30}           waits until no request is active, see af_try_drain
// "seconds" limits the wait of every command. A reply is {"ok":true,...} or {"ok":false,"error":"..."}.
// The HTTP server never forwards such a line: it builds its own JSON from checked fields.
//
// This file is host only. The engine side is src/af/af_admin_engine.cu.

#include "af_knobs.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace nc {

// Commands from rank 0 to its workers that belong to this file. The numbers continue TpOp in nc_tp.h.
constexpr uint32_t AF_OP_KNOBS = 80;   // a = count, b = epoch, payload AfKnobWire[], answered with the digest of the worker (8 bytes)

struct AfKnobWire {
    int32_t id = 0;     // index into AfKnob
    int32_t pad = 0;
    int64_t value = 0;
};
static_assert(sizeof(AfKnobWire) == 16, "wire format between the ranks");

struct AfCommand {
    std::string name;
    std::vector<std::pair<std::string, std::string>> set;   // values as written, quotes removed
    bool has_set = false;
    std::vector<int> ids;
    double seconds = 0;                                     // 0 = not given
    bool top = false;                                       // score: also return the most likely token of every row
    bool gap = false;                                       // score: distance below that choice in nats, before temperature
    std::string error;                                      // why the line cannot be used, empty if it can
};

bool        af_is_command(const std::string& line);
AfCommand   af_parse_command(const std::string& line);
std::string af_json_str(const std::string& s);              // with quotes
std::string af_error_reply(const std::string& why);

// Checks a request against the registry: known integer knob, class RUNTIME, value inside its range, buffers in place. All or nothing.
// Returns the reason for a refusal or "".
std::string af_check_set(const std::vector<std::pair<std::string, std::string>>& set, std::vector<AfKnobWire>& out);
// Applies checked values on this rank. Returns true when one of them can change stored prefixes (any class but SAME_BITS).
bool        af_apply_set(const AfKnobWire* w, size_t n);

uint32_t af_epoch();                 // number of knob changes since the start
void     af_set_epoch(uint32_t e);

// Hands work from a socket thread to the scheduler thread, which looks at it only while no request is active.
class AfAdminQueue {
public:
    struct Job {
        enum Kind { KNOBS, CLEAR } kind = CLEAR;
        std::vector<AfKnobWire> set;
        std::string reply;           // filled in by the scheduler thread
    };
    bool pending() const { return waiting_.load(std::memory_order_acquire) > 0; }
    // Socket thread: queues the job, calls wake() and waits. A job that has not started in time is withdrawn, so it can never take
    // effect after its sender was told that it did not.
    std::string submit(Job job, double seconds, const std::function<void()>& wake);
    // Scheduler thread: runs every waiting job.
    void run(const std::function<void(Job&)>& work);
    // Scheduler thread, when it ends: answers every waiting job and every later one with `reply`. Nobody else would.
    void close(const std::string& reply);

private:
    enum State { QUEUED, RUNNING, DONE };
    struct Entry { Job job; State state = QUEUED; };
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Entry>> q_;
    std::atomic<int> waiting_{0};
    std::string closed_;             // reply after close(), empty while the scheduler runs
};

// Progress of rank 0 for the health reply: counted once per command to the workers. Every prefill chunk, decode step and page
// operation is at least one command.
void     af_progress();
uint64_t af_progress_count();
int64_t  af_idle_ms();               // time since the last one, or since the start

// Calls engine.af_drain(seconds) when this engine has it: refuses new requests and returns true once none is active. Without it the
// wait is the same, but new requests are still accepted. `refusing` tells which one ran.
template <class E>
auto af_try_drain(E& e, double seconds, bool& refusing, int) -> decltype(static_cast<bool>(e.af_drain(seconds))) {
    refusing = true;
    return e.af_drain(seconds);
}
template <class E>
bool af_try_drain(E& e, double seconds, bool& refusing, long) {
    refusing = false;
    return e.af_wait_idle(seconds);
}

// Where a score request collects its rows. nll[i] belongs to prompt token i + 1 and stays NaN when the token was never computed,
// for example because a stored prefix covered it.
struct AfScoreSink {
    std::vector<float> nll;
    std::vector<int32_t> top;
    std::vector<float> gap;                                 // empty unless the caller asked for it
};
std::string af_score_reply(const AfScoreSink& s, int cached, double ms, bool with_top);

} // namespace nc
