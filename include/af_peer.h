#pragma once
// What a rank does when the other rank of a tensor parallel run dies, hangs up or stops answering (AF_PEER_WATCH).
//
// Upstream waits forever: GPU kernels spin on arrival flags that nobody will write, and both the synchronising host thread
// and the process stay behind with about 100 GB. PeerWatch owns one thread that notices the loss (TCP hangup, dead link,
// a report from the RDMA proxy, a failed control message) and then ends the process in this order:
//   1. failed() turns true and the control sockets are shut down, so the other rank notices as well
//   2. on_failure callbacks run (main.cpp closes the client connections here, before any wrong token can be produced)
//   3. release_gpu lets the waiting kernels run to their end with meaningless data
//   4. wait_gpu_idle, then _exit(AF_EXIT_PEER_LOST). A deadline (AF_PEER_EXIT_MS) covers steps 1 to 4.
// Host code only, no CUDA here. Nothing in this file runs on the decode or prefill path while both ranks are healthy.

#include <atomic>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace nc {

// EX_TEMPFAIL. A launcher should start both ranks again when it sees this code.
constexpr int AF_EXIT_PEER_LOST = 75;

class PeerWatch {
public:
    struct Config {
        int                         rank = 0;
        std::vector<int>            fds;                 // connected control sockets, one per peer; must outlive stop()
        int                         exit_ms = 3000;      // 0: no deadline
        unsigned                    ack_ms = 180000;     // control data unacknowledged for this long: peer lost; 0: never
        std::function<void()>       release_gpu;         // must not block
        std::function<void()>       wait_gpu_idle;       // may block, runs on its own thread
        size_t                      bye_bytes = 0;       // size of the farewell message of an orderly shutdown
        bool (*is_bye)(const void*) = nullptr;           // checks the last bye_bytes still unread on a socket that hung up
    };

    static PeerWatch& get();

    bool start(Config cfg);                              // false: no file descriptors left
    void expect_close();                                 // orderly shutdown has begun: a hangup is no failure any more
    void stop();                                         // joins the thread; call before closing the sockets

    // Reports a failure from any thread and returns at once. Only the first report counts. Returns false, and does nothing,
    // when the watch is not running (AF_PEER_WATCH=0 or a single rank) or an orderly shutdown has begun.
    bool fail(const std::string& why);

    // cb runs once, before the GPU is released. It should return within milliseconds; AF_PEER_EXIT_MS bounds it.
    void on_failure(std::function<void(const std::string& why)> cb);

    // For a host thread that must not continue after a failure. The process ends while it sleeps.
    [[noreturn]] static void park();

    static bool failed() { return failed_.load(std::memory_order_acquire); }

private:
    PeerWatch();
    ~PeerWatch() = delete;                               // lives until the process ends
    struct Impl;
    Impl* impl_;
    static std::atomic<bool> failed_;
};

// True once the peer is lost. Results that the GPU delivers after that are meaningless: test this after the synchronise and
// before anything durable is written (session files).
inline bool af_peer_failed() { return PeerWatch::failed(); }

// Keepalive that notices a silent peer host after about 11 s instead of 2 hours.
void af_tcp_keepalive(int fd);

} // namespace nc
