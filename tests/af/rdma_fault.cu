// Failure behaviour of a two rank run: what happens when the other rank dies, stops, hangs or is only slow, or when the
// network between them loses something. Each case starts two real processes that use the real TpCommunicator and RdmaMesh the
// way the engine does (rank 0 sends a command and launches collectives, rank 1 follows) and checks every result.
//
//   tools/gpuemu/run.sh -t tests/af/rdma_fault.cu                      all cases on the CPU emulator, no hardware
//   tools/gpuemu/run.sh -t tests/af/rdma_fault.cu -- kill_ slow_       cases whose name contains one of the words
//   rdma_fault --chaos 20 [seed]                                       kill a random rank at a random moment, 20 times
//   rdma_fault --selftest FIRST LAST [FAULT]                           lose the flag of collective FIRST to LAST, of either rank
//   rdma_fault --rank 0|1 --master ADDR [--port P] CASE                one rank on a real machine, no model needed
//
// Cases that need a fault inside the network are left out on hardware (they use gpuemu_rdma_fault). Exit code 0: all passed.
#include "af_peer.h"
#include "nc_tp.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" __attribute__((weak)) void gpuemu_rdma_fault(const char* spec); // only in libgpuemu.so

using namespace nc;

namespace {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(4); } } while (0)

constexpr int WRONG_RESULT = 90, SILENT_LOSS = 91; // exit codes of a rank: must never appear

int64_t now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void sleep_ms(int64_t ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// Shared by the parent and both ranks
struct Board {
    std::atomic<int64_t> fault_ms;       // when the fault happened
    std::atomic<int64_t> notice_ms[2];   // when each rank noticed it (on_failure callback)
    std::atomic<int>     steps[2];       // steps finished with a verified result
    std::atomic<int>     rdma[2];        // the mesh was in use
    std::atomic<int>     ready[2];       // init() is over
};
Board* g_board = nullptr;

enum Point { IDLE, BEFORE, BETWEEN, FLYING };                 // idle: before the command; before: no collective of the step launched
enum What { NOTHING, KILL, EXIT3, STOP, SLEEP, WIRE, LINGER, SLEEP_STOP };   // SLEEP_STOP: the other rank is stopped meanwhile
struct Case {
    const char* name;
    const char* text;
    int   who;                                                // rank that misbehaves
    What  what;
    Point point;
    int64_t ms;                                               // SLEEP, STOP, LINGER: how long (STOP 0: for good)
    const char* wire;                                         // WIRE: fault, %d is the number of the collective
    int   expect[2];                                          // exit codes, -SIGKILL for a killed rank, HANG
    int64_t within_ms;                                        // from the fault to the end of the last process
    std::vector<std::pair<const char*, const char*>> env;
    bool  both = false;                                       // WIRE: both ranks
    int   rdma = 1;                                           // expected use of the mesh
    int   at = 3;                                             // step in which it happens
    int   env_rank = -1;                                      // env is for this rank only
};
constexpr int HANG = 1000, LOST = AF_EXIT_PEER_LOST, DEAD = -SIGKILL;

const std::vector<Case>& cases() {
    // Limits are short so that the suite runs in minutes: silent 3 s, stall 8 s (production: 30 s and 180 s). The start-up self
    // tests get long limits because the emulator compiles kernels while they run.
    static const std::vector<Case> c = {
        {"healthy", "nothing happens", 0, NOTHING, IDLE, 0, nullptr, {0, 0}, 0, {}},
        {"kill_worker_idle", "rank 1 dies between two requests", 1, KILL, IDLE, 0, nullptr, {LOST, DEAD}, 5000, {}},
        {"kill_master_idle", "rank 0 dies between two requests", 0, KILL, IDLE, 0, nullptr, {DEAD, LOST}, 5000, {}},
        {"kill_worker_before", "rank 1 dies before its first collective, rank 0 waits for it on the GPU", 1, KILL, BEFORE, 0, nullptr, {LOST, DEAD}, 5000, {}},
        {"kill_master_before", "rank 0 dies after the command, rank 1 waits for it on the GPU", 0, KILL, BEFORE, 0, nullptr, {DEAD, LOST}, 5000, {}},
        {"kill_worker_flying", "rank 1 dies while large collectives are on the wire", 1, KILL, FLYING, 0, nullptr, {LOST, DEAD}, 5000, {}},
        {"kill_master_flying", "rank 0 dies while large collectives are on the wire", 0, KILL, FLYING, 0, nullptr, {DEAD, LOST}, 5000, {}},
        {"exit_worker_between", "rank 1 calls exit(3) with kernels of its own waiting", 1, EXIT3, BETWEEN, 0, nullptr, {LOST, 3}, 6000, {}},
        {"exit_master_between", "rank 0 calls exit(3) with kernels of its own waiting", 0, EXIT3, BETWEEN, 0, nullptr, {3, LOST}, 6000, {}},
        {"stop_worker", "rank 1 is stopped for good, its sockets stay open", 1, STOP, BEFORE, 0, nullptr, {LOST, LOST}, 9000, {}},
        {"stop_worker_short", "rank 1 is stopped for 1.5 s, less than the silent limit", 1, STOP, BEFORE, 1500, nullptr, {0, 0}, 0, {}},
        {"stop_waiting", "rank 0 is stopped for 4 s while it waits for rank 1, which is healthy and takes 6 s", 1, SLEEP_STOP, BEFORE, 6000, nullptr, {0, 0}, 0, {}},
        {"slow_worker", "rank 1 needs 6 s for host work before a collective, twice the silent limit", 1, SLEEP, BEFORE, 6000, nullptr, {0, 0}, 0, {}},
        {"slow_master", "rank 0 needs 6 s for host work before a collective", 0, SLEEP, BEFORE, 6000, nullptr, {0, 0}, 0, {}},
        {"slow_between", "rank 1 pauses 6 s with half of its collectives launched", 1, SLEEP, BETWEEN, 6000, nullptr, {0, 0}, 0, {}},
        {"slow_start", "rank 1 needs 12 s before its first collective (weights), 1.5 times the stall limit", 1, SLEEP, BEFORE, 12000, nullptr, {0, 0}, 0, {}, false, 1, 0},
        {"idle_long", "no request for 10 s, longer than every limit", 0, SLEEP, IDLE, 10000, nullptr, {0, 0}, 0, {}},
        {"hung_worker", "the host thread of rank 1 hangs, its proxy still answers", 1, SLEEP, BEFORE, 600000, nullptr, {LOST, LOST}, 13000, {}},
        {"late_reader", "rank 0 shuts down and leaves while rank 1 has not read the message yet", 1, LINGER, IDLE, 1500, nullptr, {0, 0}, 0, {}},
        {"hung_shutdown", "rank 0 shuts down and leaves while the host thread of rank 1 hangs", 1, LINGER, IDLE, 600000, nullptr, {0, LOST}, 13000, {}},
        {"wire_drop", "one arrival flag of rail 1 never arrives", 1, WIRE, BEFORE, 0, "drop@%d/1", {LOST, LOST}, 9000, {}},
        {"wire_error", "one write fails with a remote access error", 1, WIRE, BEFORE, 0, "err@%d", {LOST, LOST}, 6000, {}},
        {"wire_cut", "the cable is pulled", 1, WIRE, BEFORE, 0, "cut@%d", {LOST, LOST}, 7000, {}, true},
        {"wire_cut_short", "the link is down for 300 ms, less than the retry time of the NIC", 1, WIRE, BEFORE, 0, "cut@%d=300", {0, 0}, 0, {}, true},
        {"wire_slow", "one message is 2.5 s late", 1, WIRE, BEFORE, 0, "delay@%d=2500", {0, 0}, 0, {}},
        {"selftest_drop", "a flag is lost during the start-up self tests: both ranks go on with NCCL", 1, NOTHING, IDLE, 0, nullptr, {0, 0}, 0, {{"EMU_RDMA_FAULT", "r0:drop@5"}, {"AF_RDMA_SELFTEST_MS", "20000"}, {"AF_RDMA_SILENT_MS", "30000"}}, false, 0},
        {"nccl_kill", "without the mesh: the deadline ends rank 0 although NCCL kernels still wait", 1, KILL, BEFORE, 0, nullptr, {LOST, DEAD}, 6000, {{"NC_RDMA_MESH", "0"}}, false, 0},
        {"off_one_rank", "rank 1 has AF_PEER_WATCH=0 and needs 6 s: rank 0 must not take it for dead", 1, SLEEP, BEFORE, 6000, nullptr, {0, 0}, 0, {{"AF_PEER_WATCH", "0"}}, false, 1, 3, 1},
        {"off_kill", "AF_PEER_WATCH=0: rank 0 waits for ever, as upstream", 1, KILL, BEFORE, 0, nullptr, {HANG, DEAD}, 0, {{"AF_PEER_WATCH", "0"}}},
    };
    return c;
}

// ---- one rank ----------------------------------------------------------------------------------------------------------

struct Rank {
    TpCommunicator tp;
    const Case&    c;
    int            rank, steps, at;                          // `at`: step in which the case strikes
    cudaStream_t   s = nullptr;
    struct Buf { size_t n; bool f32; void* d; std::vector<uint8_t> h; int times; };
    std::vector<Buf> bufs;

    Rank(const Case& c_, int r, int steps_, int at_) : c(c_), rank(r), steps(steps_), at(at_) {}

    static float value(int r, int step, size_t i) { return static_cast<float>((i * 7 + static_cast<size_t>(step) * 3 + static_cast<size_t>(r) * 11) % 64); }

    void strike(int step, Point p) {
        if (step != at || p != c.point || (c.who != rank && !c.both)) return;
        if (c.what == NOTHING || c.what == LINGER) return;
        if (c.what == WIRE) {
            unsigned long long seq = 0;                      // the last finished collective; +2 is the first one on both rails
            CK(cudaMemcpy(&seq, tp.rdma_dev().seq, sizeof(seq), cudaMemcpyDeviceToHost));
            char b[64];
            std::snprintf(b, sizeof(b), c.wire, static_cast<int>(seq + 2));
            gpuemu_rdma_fault(b);
        }
        if (p == FLYING) sleep_ms(3);
        if (c.who == rank) g_board->fault_ms = now_ms();
        switch (c.what) {
            case KILL:  raise(SIGKILL); break;
            case EXIT3: std::exit(3);
            case STOP:  raise(SIGSTOP); break;
            case SLEEP: case SLEEP_STOP: sleep_ms(c.ms); break;
            default: break;
        }
    }

    void step(int t) {
        for (auto& b : bufs) {
            if (b.f32) { auto* h = reinterpret_cast<float*>(b.h.data()); for (size_t i = 0; i < b.n; ++i) h[i] = value(rank, t, i); }
            else       { auto* h = reinterpret_cast<__nv_bfloat16*>(b.h.data()); for (size_t i = 0; i < b.n; ++i) h[i] = __float2bfloat16(value(rank, t, i)); }
            CK(cudaMemcpyAsync(b.d, b.h.data(), b.h.size(), cudaMemcpyHostToDevice, s));
        }
        CK(cudaStreamSynchronize(s));
        strike(t, BEFORE);
        reduce(bufs[0]); reduce(bufs[1]); reduce(bufs[0]);
        strike(t, BETWEEN);
        reduce(bufs[2]); reduce(bufs[3]); reduce(bufs[2]); reduce(bufs[1]);
        strike(t, FLYING);
        for (auto& b : bufs) CK(cudaMemcpyAsync(b.h.data(), b.d, b.h.size(), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        size_t bad = 0;
        for (auto& b : bufs) {
            const float mul = b.times == 2 ? 2.0f : 1.0f;
            for (size_t i = 0; i < b.n; ++i) {
                const float want = (value(0, t, i) + value(1, t, i)) * mul;
                const float got  = b.f32 ? reinterpret_cast<float*>(b.h.data())[i] : __bfloat162float(reinterpret_cast<__nv_bfloat16*>(b.h.data())[i]);
                bad += got != want;
            }
        }
        if (af_peer_failed()) PeerWatch::park();             // the rule for every user of a result
        if (bad != 0) {
            std::printf("rank %d step %d: %zu wrong values and no failure reported\n", rank, t, bad);
            std::fflush(stdout);
            _exit(WRONG_RESULT);
        }
    }
    void reduce(Buf& b) {
        if (b.f32) tp.allreduce_f32_inplace(static_cast<float*>(b.d), b.n, s);
        else       tp.allreduce_bf16_inplace(b.d, b.n, s);
    }

    int run(const std::string& addr, int port) {
        CK(cudaSetDevice(0));
        if (!tp.init(2, rank, addr, port)) { std::printf("rank %d: init failed\n", rank); return 5; }
        PeerWatch::get().on_failure([this](const std::string&) { g_board->notice_ms[rank] = now_ms(); });
        g_board->rdma[rank]  = tp.rdma_active();
        g_board->ready[rank] = 1;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        // One rail, two rails, reduce-scatter + all-gather, f32. The first three are reduced twice.
        for (auto [n, f32, times] : {std::tuple<size_t, bool, int>{11264, false, 2}, {40000, false, 2}, {400000, false, 2}, {1000, true, 1}}) {
            Buf b{n, f32, nullptr, std::vector<uint8_t>(n * (f32 ? 4 : 2)), times};
            CK(cudaMalloc(&b.d, b.h.size()));
            bufs.push_back(std::move(b));
        }
        if (rank == 0) {
            for (int t = 0; t < steps; ++t) {
                strike(t, IDLE);
                TpCmdHeader h;
                h.op = static_cast<uint32_t>(TpOp::FORWARD_TRUNK_RANGE); h.a = t; h.payload_bytes = 1000;
                std::vector<uint8_t> pay(1000, static_cast<uint8_t>(t));
                tp.send_cmd(h, pay.data());                  // result ignored, as in most places of the engine
                step(t);
                int32_t echo = -1;
                if (t % 4 == 3 && (!tp.recv_from_worker(1, &echo, sizeof(echo)) || echo != t)) return SILENT_LOSS;
                g_board->steps[0] = t + 1;
            }
            PeerWatch::get().expect_close();
            TpCmdHeader h;
            h.op = static_cast<uint32_t>(TpOp::SHUTDOWN);
            tp.send_cmd(h);
        } else {
            TpCmdHeader h;
            std::vector<uint8_t> pay;
            while (true) {
                if (c.what == LINGER && g_board->steps[1] == steps) { g_board->fault_ms = now_ms(); sleep_ms(c.ms); }
                if (g_board->steps[1] == at) strike(at, IDLE);
                if (!tp.recv_cmd(h, pay)) return SILENT_LOSS;
                if (h.op == static_cast<uint32_t>(TpOp::SHUTDOWN)) { PeerWatch::get().expect_close(); break; }
                if (pay.size() != 1000 || pay[999] != static_cast<uint8_t>(h.a)) return WRONG_RESULT;
                step(h.a);
                const int32_t echo = h.a;
                if (h.a % 4 == 3) tp.send_to_master(&echo, sizeof(echo));
                g_board->steps[1] = h.a + 1;
            }
        }
        for (auto& b : bufs) cudaFree(b.d);
        cudaStreamDestroy(s);
        tp.shutdown();
        return 0;
    }
};

// ---- the parent --------------------------------------------------------------------------------------------------------

pid_t spawn(const Case& c, int rank, int port, int steps, int at, const std::string& log) {
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid != 0) return pid;
    if (!freopen((log + ".r" + std::to_string(rank)).c_str(), "w", stdout)) _exit(6);
    dup2(fileno(stdout), 2);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("NC_RDMA_PROXY_CPU", "-1", 0);
    setenv("AF_RDMA_SILENT_MS", "3000", 0);
    setenv("AF_RDMA_STALL_MS", "8000", 0);
    setenv("AF_RDMA_SELFTEST_MS", "100000", 0);
    for (auto& e : c.env) if ((std::strcmp(e.first, "EMU_RDMA_FAULT") != 0 || rank == c.who) && (c.env_rank < 0 || rank == c.env_rank)) setenv(e.first, e.second, 1);
    int rc;
    {
        static Rank* r = new Rank(c, rank, steps, at);       // not destroyed: exit() must work with everything still in place
        rc = r->run("127.0.0.1", port);
    }
    std::exit(rc);
}

std::string code(int c) { return c == HANG ? "still running" : c < 0 ? std::string("signal ") + std::to_string(-c) : "exit " + std::to_string(c); }

int decode(int st) { return WIFSIGNALED(st) ? -WTERMSIG(st) : WEXITSTATUS(st); }

void tail(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return;
    std::vector<std::string> l;
    char b[400];
    while (std::fgets(b, sizeof(b), f)) l.push_back(b);
    std::fclose(f);
    for (size_t i = l.size() > 12 ? l.size() - 12 : 0; i < l.size(); ++i) std::printf("      %s", l[i].c_str());
}

struct Outcome { int code[2] = {HANG, HANG}; int64_t end_ms[2] = {0, 0}; };

// Waits for both ranks. After `kill_ms` without an end the rest is killed and counts as hanging.
Outcome wait_both(pid_t pid[2], const Case* c, int64_t hang_ms, int64_t limit_ms) {
    Outcome o;
    const int64_t t0 = now_ms();
    int left = 2;
    bool resumed = false, stopped = false;
    while (left > 0) {
        for (int r = 0; r < 2; ++r) {
            int st = 0;
            if (o.end_ms[r] == 0 && waitpid(pid[r], &st, WNOHANG) == pid[r]) { o.code[r] = decode(st); o.end_ms[r] = now_ms(); --left; }
        }
        const int64_t t = now_ms(), fault = g_board->fault_ms;
        if (c && c->what == STOP && fault != 0 && !resumed) {
            // Wake it after the pause, or once the other rank has gone to see that it then notices the loss as well.
            if (c->ms > 0 ? t - fault >= c->ms : o.end_ms[1 - c->who] != 0) { kill(pid[c->who], SIGCONT); resumed = true; }
        }
        if (c && c->what == SLEEP_STOP && fault != 0) {
            const int other = 1 - c->who;
            if (!stopped && t - fault >= 1000) { kill(pid[other], SIGSTOP); stopped = true; }
            if (!resumed && t - fault >= 5000) { kill(pid[other], SIGCONT); resumed = true; }
        }
        if ((fault != 0 && hang_ms > 0 && t - fault > hang_ms) || t - t0 > limit_ms) {
            for (int r = 0; r < 2; ++r) if (o.end_ms[r] == 0) { kill(pid[r], SIGKILL); waitpid(pid[r], nullptr, 0); o.end_ms[r] = t; --left; }
            break;
        }
        sleep_ms(1);
    }
    return o;
}

void clear_board() {
    g_board->fault_ms = 0;
    for (int r = 0; r < 2; ++r) { g_board->notice_ms[r] = 0; g_board->steps[r] = 0; g_board->rdma[r] = 0; g_board->ready[r] = 0; }
}

bool has_line(const std::string& path, const char* what) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return false;
    char b[400];
    bool hit = false;
    while (!hit && std::fgets(b, sizeof(b), f)) hit = std::strstr(b, what) != nullptr;
    std::fclose(f);
    return hit;
}

// A sanitizer that found something in rank r, or a rank that was lost with the mesh in use but did not get its GPU idle: then
// the deadline ended it, not the release of the kernels.
bool bad_log(const std::string& log, int code, bool mesh) {
    if (has_line(log, "Sanitizer") || has_line(log, "runtime error")) { std::printf("       a sanitizer reports a problem in %s\n", log.c_str()); return true; }
    if (code == LOST && mesh && !has_line(log, ": GPU idle after")) { std::printf("       kernels were still waiting at the deadline, %s\n", log.c_str()); return true; }
    return false;
}

bool run_case(const Case& c, int port, const std::string& dir) {
    constexpr int STEPS = 8;
    clear_board();
    const std::string log = dir + "/" + c.name;
    const int64_t t0 = now_ms();
    pid_t pid[2] = {spawn(c, 0, port, STEPS, c.at, log), spawn(c, 1, port, STEPS, c.at, log)};
    const bool healthy = c.expect[0] == 0 && c.expect[1] == 0;
    const Outcome o = wait_both(pid, &c, healthy ? 0 : c.within_ms > 0 ? 3 * c.within_ms : 15000, 400000);
    const int64_t fault = g_board->fault_ms, last = std::max(o.end_ms[0], o.end_ms[1]);

    bool ok = o.code[0] == c.expect[0] && o.code[1] == c.expect[1];
    if (healthy) ok = ok && g_board->steps[0] == STEPS && g_board->steps[1] == STEPS && g_board->notice_ms[0] == 0 && g_board->notice_ms[1] == 0;
    if (c.what != NOTHING && c.what != LINGER) ok = ok && fault != 0;
    if (c.within_ms > 0) ok = ok && last - fault <= c.within_ms;
    ok = ok && g_board->rdma[0] == c.rdma && g_board->rdma[1] == c.rdma;
    for (int r = 0; r < 2; ++r) ok = !bad_log(log + ".r" + std::to_string(r), o.code[r], c.rdma != 0) && ok;

    std::printf("[%s] %-20s %s\n", ok ? "PASS" : "FAIL", c.name, c.text);
    std::printf("       rank 0: %s, rank 1: %s", code(o.code[0]).c_str(), code(o.code[1]).c_str());
    if (healthy) std::printf(", %d and %d steps correct, %s", (int)g_board->steps[0], (int)g_board->steps[1],
                             g_board->notice_ms[0] != 0 || g_board->notice_ms[1] != 0 ? "FALSE ALARM" : "no alarm");
    else {
        for (int r = 0; r < 2; ++r) if (g_board->notice_ms[r] != 0) std::printf(", rank %d noticed after %lld ms", r, (long long)(g_board->notice_ms[r] - fault));
        std::printf(", both gone after %lld ms", (long long)(last - fault));
        if (c.within_ms > 0) std::printf(" (limit %lld)", (long long)c.within_ms);
    }
    std::printf(", case took %.1f s\n", static_cast<double>(now_ms() - t0) / 1000.0);
    if (!ok) for (int r = 0; r < 2; ++r) { std::printf("    log of rank %d\n", r); tail(log + ".r" + std::to_string(r)); }
    std::fflush(stdout);
    return ok;
}

// Kill one rank at any moment after the ranks have found each other: NCCL, bootstrap votes, self tests or work.
bool chaos(int n, unsigned seed, int port, const std::string& dir) {
    static const Case none{"chaos", "", 0, NOTHING, IDLE, 0, nullptr, {0, 0}, 0, {}};
    std::srand(seed);
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        clear_board();
        const std::string log = dir + "/chaos" + std::to_string(i);
        const int who = std::rand() % 2;
        const int64_t when = std::rand() % 12000;            // about half before the end of init()
        pid_t pid[2] = {spawn(none, 0, port + i, 1000000, -1, log), spawn(none, 1, port + i, 1000000, -1, log)};
        while (!has_line(log + ".r0", "accepted worker")) sleep_ms(5);
        const int64_t t0 = now_ms();
        while (now_ms() - t0 < when) sleep_ms(1);
        const bool in_init = g_board->ready[1 - who] == 0;
        const int  step    = g_board->steps[1 - who];
        kill(pid[who], SIGKILL);
        g_board->fault_ms = now_ms();
        const Outcome o = wait_both(pid, nullptr, 20000, 400000);
        const int64_t took = o.end_ms[1 - who] - g_board->fault_ms;
        // Before the ranks are connected the survivor fails with an ordinary error of init().
        const int  code1 = o.code[1 - who];
        const bool ok    = (code1 == LOST || (in_init && code1 == 5)) && took <= 6000 && !bad_log(log + ".r" + std::to_string(1 - who), code1, !in_init);
        bad += !ok;
        std::printf("[%s] chaos %d: rank %d killed after %lld ms (%s %d), rank %d: %s after %lld ms\n", ok ? "PASS" : "FAIL", i, who, (long long)when,
                    in_init ? "during init, step" : "step", step, 1 - who, code(code1).c_str(), (long long)took);
        if (!ok) tail(log + ".r" + std::to_string(1 - who));
        std::fflush(stdout);
    }
    return bad == 0;
}

// A message is lost at any place in the start-up self tests. Both ranks must agree: go on with NCCL, or end with exit code 75
// when it happened after the last vote. The other rank may be waiting for a message that nobody is going to send.
bool selftest(int first, int last, const char* what, int port, const std::string& dir) {
    setenv("AF_RDMA_SELFTEST_MS", "20000", 0);
    int bad = 0, n = 0;
    for (int s = first; s <= last; ++s) for (int who = 0; who < 2; ++who) {
        const std::string fault = std::string(what) + "@" + std::to_string(s);
        const Case c{"selftest", "", who, NOTHING, IDLE, 0, nullptr, {0, 0}, 0, {{"EMU_RDMA_FAULT", fault.c_str()}}};
        clear_board();
        const std::string log = dir + "/selftest" + std::to_string(s) + "_" + std::to_string(who);
        const int64_t t0 = now_ms();
        pid_t pid[2] = {spawn(c, 0, port + n, 8, -1, log), spawn(c, 1, port + n, 8, -1, log)};
        ++n;
        const Outcome o = wait_both(pid, nullptr, 0, 200000);
        const bool same = g_board->rdma[0] == g_board->rdma[1];
        const bool ok   = same && o.code[0] == o.code[1] && ((o.code[0] == 0 && g_board->steps[0] == 8 && g_board->steps[1] == 8) || o.code[0] == LOST) &&
                          !bad_log(log + ".r0", o.code[0], false) && !bad_log(log + ".r1", o.code[1], false);
        bad += !ok;
        std::printf("[%s] %s of rank %d: rank 0 %s, rank 1 %s, %s, %.1f s\n", ok ? "PASS" : "FAIL", fault.c_str(), who, code(o.code[0]).c_str(), code(o.code[1]).c_str(),
                    g_board->rdma[0] ? "mesh in use" : "without the mesh", static_cast<double>(now_ms() - t0) / 1000.0);
        if (!ok) for (int r = 0; r < 2; ++r) { std::printf("    log of rank %d\n", r); tail(log + ".r" + std::to_string(r)); }
        std::fflush(stdout);
    }
    return bad == 0;
}

} // namespace

int main(int argc, char** argv) {
    int rank = -1, port = 21000 + static_cast<int>(getpid() % 20000), n_chaos = 0, first = 0, last = 0;
    const char* fault = "drop";
    unsigned seed = 1;
    std::string addr;
    std::vector<std::string> words;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--rank" && i + 1 < argc) rank = std::atoi(argv[++i]);
        else if (a == "--master" && i + 1 < argc) addr = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--chaos" && i + 1 < argc) { n_chaos = std::atoi(argv[++i]); if (i + 1 < argc) seed = static_cast<unsigned>(std::atoi(argv[++i])); }
        else if (a == "--selftest" && i + 2 < argc) { first = std::atoi(argv[++i]); last = std::atoi(argv[++i]); if (i + 1 < argc) fault = argv[++i]; }
        else if (a == "--list") { for (auto& c : cases()) std::printf("%-20s %s\n", c.name, c.text); return 0; }
        else words.push_back(a);
    }
    g_board = static_cast<Board*>(mmap(nullptr, sizeof(Board), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    clear_board();

    if (rank >= 0) {                                         // one rank by hand
        for (auto& c : cases()) {
            if (words.empty() || words[0] != c.name) continue;
            if (c.what == WIRE && !gpuemu_rdma_fault) { std::printf("%s needs the emulator\n", c.name); return 2; }
            for (auto& e : c.env) setenv(e.first, e.second, 1);
            static Rank* r = new Rank(c, rank, 200, 100);
            const int rc = r->run(addr, port);
            std::printf("rank %d: %d steps correct, exit %d\n", rank, (int)g_board->steps[rank], rc);
            std::exit(rc);
        }
        std::printf("unknown case, try --list\n");
        return 2;
    }

    char dir[] = "/tmp/rdma_fault.XXXXXX";
    if (!mkdtemp(dir)) { std::perror("mkdtemp"); return 2; }
    int failed = 0, ran = 0;
    if (n_chaos > 0) failed += !chaos(n_chaos, seed, port, dir), ++ran;
    else if (first > 0) failed += !selftest(first, last, fault, port, dir), ++ran;
    else for (auto& c : cases()) {
        bool sel = words.empty();
        for (auto& w : words) sel = sel || std::strstr(c.name, w.c_str()) != nullptr;
        if (!sel) continue;
        if ((c.what == WIRE || std::strcmp(c.name, "selftest_drop") == 0) && !gpuemu_rdma_fault) { std::printf("[SKIP] %s needs the emulator\n", c.name); continue; }
        failed += !run_case(c, port + ran++, dir);
    }
    std::printf("\n=== %s (%d of %d cases failed), logs in %s ===\n", failed || ran == 0 ? "FAILED" : "ALL PASSED", failed, ran, dir);
    return failed || ran == 0 ? 1 : 0;
}
