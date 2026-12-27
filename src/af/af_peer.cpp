#include "af_peer.h"

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace nc {

using Clock = std::chrono::steady_clock;

std::atomic<bool> PeerWatch::failed_{false};

struct PeerWatch::Impl {
    enum class State { OFF, RUNNING, CLOSING, FAILED };

    std::mutex              mu;
    std::condition_variable cv;                          // executor finished
    State                   state = State::OFF;
    bool                    quit = false, release_only = false, done = false, hooked = false;
    int                     exit_code = AF_EXIT_PEER_LOST;
    Clock::time_point       t_fail;
    std::string             why;
    Config                  cfg;
    std::vector<std::function<void(const std::string&)>> callbacks;
    std::thread             th;
    int                     wake[2] = {-1, -1};

    void poke() const {
        const char c = 1;
        ssize_t r = write(wake[1], &c, 1);
        (void)r;
    }

    // Unread bytes that end with the farewell message: the peer finished in order and this rank is only slow to read.
    bool said_bye(int fd) const {
        if (cfg.is_bye == nullptr || cfg.bye_bytes == 0) return false;
        int n = 0;
        if (ioctl(fd, FIONREAD, &n) != 0 || n < static_cast<int>(cfg.bye_bytes) || n > (64 << 20)) return false;
        std::vector<uint8_t> b(static_cast<size_t>(n));
        if (recv(fd, b.data(), b.size(), MSG_PEEK | MSG_DONTWAIT) != static_cast<ssize_t>(n)) return false;
        return cfg.is_bye(b.data() + b.size() - cfg.bye_bytes);
    }

    // The host of the peer went away while control data was in flight. Keepalive does not cover that case and the kernel
    // retries for 15 minutes. A healthy peer that does not read can look the same once its buffer is full, because some kernels
    // then drop data without an acknowledgement, so the limit must not be short. RDMA probes notice a dead link much earlier.
    bool link_dead(int fd, unsigned& ms) const {
        tcp_info ti{};
        socklen_t len = sizeof(ti);
        if (getsockopt(fd, IPPROTO_TCP, TCP_INFO, &ti, &len) != 0) return false;
        ms = ti.tcpi_last_ack_recv;
        return cfg.ack_ms > 0 && ti.tcpi_unacked > 0 && ti.tcpi_retransmits >= 3 && ti.tcpi_last_ack_recv > cfg.ack_ms;
    }

    void run() {
        std::vector<pollfd> p;
        p.push_back({wake[0], POLLIN, 0});
        for (int fd : cfg.fds) p.push_back({fd, POLLRDHUP, 0});
        while (true) {
            poll(p.data(), p.size(), 1000);
            if (p[0].revents != 0) {
                char b[16];
                while (read(wake[0], b, sizeof(b)) > 0) {}
            }
            State st;
            {
                std::unique_lock<std::mutex> l(mu);
                if (quit) return;
                if (release_only) {
                    release_only = false;
                    l.unlock();
                    if (cfg.release_gpu) cfg.release_gpu();
                    l.lock();
                }
                st = state;
            }
            if (st == State::FAILED) finish();           // does not return
            for (size_t i = 1; i < p.size(); ++i) {
                if (p[i].fd < 0) continue;
                unsigned ms = 0;
                if ((p[i].revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL)) != 0) {
                    int err = 0;
                    socklen_t len = sizeof(err);
                    getsockopt(p[i].fd, SOL_SOCKET, SO_ERROR, &err, &len);
                    const int fd = p[i].fd;
                    p[i].fd = -1;                        // poll() ignores it from now on
                    if (said_bye(fd)) { expect_close(); continue; }
                    // The farewell may have been read a moment ago by a thread that has not called expect_close() yet.
                    std::this_thread::sleep_for(std::chrono::milliseconds(cfg.is_bye != nullptr ? 100 : 0));
                    report(err != 0 ? std::string("control connection to the peer failed: ") + std::strerror(err)
                                    : std::string("the peer closed the control connection"), true);
                } else if (st == State::RUNNING && link_dead(p[i].fd, ms)) {
                    p[i].fd = -1;
                    report("the peer host has not acknowledged control data for " + std::to_string(ms) + " ms", true);
                }
            }
        }
    }

    void expect_close() {
        std::lock_guard<std::mutex> l(mu);
        if (state == State::RUNNING) state = State::CLOSING;
    }

    bool report(const std::string& w, bool hangup, int code = AF_EXIT_PEER_LOST) {
        std::lock_guard<std::mutex> l(mu);
        if (state == State::OFF) return false;
        if (state == State::FAILED) return true;
        if (state == State::CLOSING) {                   // the main thread is on its way out, only make sure it gets there
            if (!hangup) release_only = true;
        } else {
            state     = State::FAILED;
            why       = w;
            exit_code = code;
            t_fail    = Clock::now();
            failed_.store(true, std::memory_order_release);
        }
        poke();
        return true;
    }

    // Runs on the watch thread, which only keeps the deadline. The work happens on a second thread because every step of it
    // can block.
    [[noreturn]] void finish() {
        const long deadline = cfg.exit_ms;
        std::fprintf(stderr, "[af] Rank %d: lost the other rank (%s). Ending this process with exit code %d.\n",
                     cfg.rank, why.c_str(), exit_code);
        std::thread([this]() {
            for (int fd : cfg.fds) ::shutdown(fd, SHUT_RDWR);
            std::vector<std::function<void(const std::string&)>> cbs;
            { std::lock_guard<std::mutex> l(mu); cbs = callbacks; }
            for (auto& cb : cbs) cb(why);
            if (cfg.release_gpu) cfg.release_gpu();
            if (cfg.wait_gpu_idle) cfg.wait_gpu_idle();
            std::lock_guard<std::mutex> l(mu);
            done = true;
            cv.notify_all();
        }).detach();
        bool idle = true;
        {
            std::unique_lock<std::mutex> l(mu);
            auto is_done = [this]() { return done; };
            if (deadline > 0) idle = cv.wait_until(l, t_fail + std::chrono::milliseconds(deadline), is_done);
            else              cv.wait(l, is_done);
        }
        const long ms = static_cast<long>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t_fail).count());
        std::fprintf(stderr, "[af] Rank %d: %s after %ld ms, exit %d.\n", cfg.rank,
                     idle ? "GPU idle" : "GPU still busy at the deadline", ms, exit_code);
        _exit(exit_code);
    }

    // exit() while the ranks still work together: a failed CUDA check, for example. The runtime's own exit handlers would wait
    // for kernels that wait for the peer, so go through the failure path and keep the exit code.
    static void at_exit(int status, void*) {
        Impl* m = PeerWatch::get().impl_;
        State st;
        { std::lock_guard<std::mutex> l(m->mu); st = m->state; }
        if (st == State::OFF || st == State::CLOSING) return;
        m->report("this rank called exit(" + std::to_string(status) + ")", false, status != 0 ? status : AF_EXIT_PEER_LOST);
        park();
    }
};

PeerWatch::PeerWatch() : impl_(new Impl()) {}

PeerWatch& PeerWatch::get() {
    static PeerWatch* w = new PeerWatch();
    return *w;
}

void PeerWatch::start(Config cfg) {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> l(m.mu);
    if (m.state != Impl::State::OFF) return;
    if (m.wake[0] < 0 && pipe2(m.wake, O_NONBLOCK | O_CLOEXEC) != 0) {
        std::fprintf(stderr, "[af] peer watch disabled: pipe2 failed (%s)\n", std::strerror(errno));
        return;
    }
    m.cfg   = std::move(cfg);
    m.state = Impl::State::RUNNING;
    m.quit  = false;
    if (!m.hooked) m.hooked = (on_exit(Impl::at_exit, nullptr) == 0);
    m.th = std::thread([&m]() { m.run(); });
}

void PeerWatch::expect_close() { impl_->expect_close(); }

void PeerWatch::stop() {
    Impl& m = *impl_;
    {
        std::lock_guard<std::mutex> l(m.mu);
        if (m.state == Impl::State::OFF) return;
        if (m.state != Impl::State::FAILED) {
            m.state = Impl::State::OFF;
            m.quit  = true;
        }
        m.poke();
    }
    if (failed()) park();                                // the watch thread ends the process
    m.th.join();
}

bool PeerWatch::fail(const std::string& why) { return impl_->report(why, false); }

void PeerWatch::on_failure(std::function<void(const std::string& why)> cb) {
    std::lock_guard<std::mutex> l(impl_->mu);
    impl_->callbacks.push_back(std::move(cb));
}

void PeerWatch::park() {
    while (true) pause();
}

void af_tcp_keepalive(int fd) {
    int one = 1, idle = 5, intvl = 2, cnt = 3;
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
}

} // namespace nc
