// The CUDA side of the RDMA channel owner (src/af/rdma_order.cu) on the CPU emulator. No kernels and no peer: a host function of a
// few hundred microseconds stands for a collective and notes when two of them run at the same time.
//
//   make -f tests/af/sched.mk build/sched/rdma_order && EMU_STREAMS=async EMU_HOME=tools/gpuemu build/sched/rdma_order
#include "af_rdma_order.h"
#include "nc_rdma.h"
#include "nc_types.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static std::atomic<int> g_open{0}, g_overlaps{0}, g_ran{0};
static std::mutex g_mu;
static std::string g_err;

static void body(void*) {
    if (g_open.fetch_add(1) != 0) g_overlaps.fetch_add(1);
    usleep(300);
    g_open.fetch_sub(1);
    g_ran.fetch_add(1);
}
static void collective(const RdmaDevChannel& ch, cudaStream_t s, const char* name, RdmaOrder::Part part = RdmaOrder::WHOLE) {
    RdmaUse use(ch, name, s, part);
    NC_CUDA_CHECK(cudaLaunchHostFunc(s, body, nullptr));
}
static size_t edges(cudaGraph_t g) {
    size_t n = 0, sum = 0;
    NC_CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &n));
    std::vector<cudaGraphNode_t> v(n);
    NC_CUDA_CHECK(cudaGraphGetNodes(g, v.data(), &n));
    for (auto x : v) { size_t k = 0; NC_CUDA_CHECK(cudaGraphNodeGetDependencies(x, nullptr, nullptr, &k)); sum += k; }
    return sum;
}

int main() {
    // Only in this mode do the streams run beside each other and beside this thread. In the others the wait for `go` below never ends
    if (const char* e = std::getenv("EMU_STREAMS"); e == nullptr || std::string(e) != "async") { std::printf("needs EMU_STREAMS=async\n"); return 2; }
    cudaStream_t s[3];
    for (auto& x : s) NC_CUDA_CHECK(cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking));
    cudaEvent_t ev;
    NC_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    auto sync = [&] { for (auto x : s) NC_CUDA_CHECK(cudaStreamSynchronize(x)); };
    RdmaDevChannel ch;
    NC_CUDA_CHECK(cudaMalloc(&ch.seq, sizeof(unsigned long long)));
    NC_CUDA_CHECK(cudaMemset(ch.seq, 0, sizeof(unsigned long long)));
    rdma_order_on_error([](const std::string& t) { std::lock_guard<std::mutex> l(g_mu); if (g_err.empty()) g_err = t; });
    auto error = [&] { sync(); std::lock_guard<std::mutex> l(g_mu); std::string t; t.swap(g_err); return t; };
    auto has = [](const std::string& t, const char* part) { return t.find(part) != std::string::npos; };
    auto mix = [&] { for (int i = 0; i < 40; ++i) collective(ch, s[(i * 7 + i / 3) % 3], "mix"); sync(); };

    // Without an owner the streams run side by side
    mix();
    CHECK(g_overlaps.exchange(0) > 0);
    // With one they take turns
    rdma_order_adopt(ch);
    mix();
    CHECK(g_overlaps.exchange(0) == 0 && g_ran.load() == 80);
    // A knob value of 0 is upstream, and the KV split turns the order on again
    rdma_order_set(ch, false, false);
    mix();
    CHECK(g_overlaps.exchange(0) > 0);
    rdma_order_require(ch);
    mix();
    CHECK(g_overlaps.exchange(0) == 0);
    CHECK(error().empty());

    // Inside a capture. Callers that order their streams with events get the graph they always got; a missing event is added.
    for (int own = 0; own < 2; ++own) for (int events = 0; events < 2; ++events) {
        rdma_order_set(ch, own != 0, false);
        NC_CUDA_CHECK(cudaStreamBeginCapture(s[0], cudaStreamCaptureModeThreadLocal));
        for (int layer = 0; layer < 3; ++layer) {
            collective(ch, s[0], "post", RdmaOrder::POST);
            NC_CUDA_CHECK(cudaEventRecord(ev, s[0]));
            NC_CUDA_CHECK(cudaStreamWaitEvent(s[1], ev, 0));
            collective(ch, s[1], "receive", RdmaOrder::RECEIVE);
            NC_CUDA_CHECK(cudaEventRecord(ev, s[1]));
            NC_CUDA_CHECK(cudaLaunchHostFunc(s[0], [](void*) {}, nullptr));            // work that belongs to no collective
            if (events != 0) NC_CUDA_CHECK(cudaStreamWaitEvent(s[0], ev, 0));
            collective(ch, s[0], "gather");
            NC_CUDA_CHECK(cudaStreamWaitEvent(s[0], ev, 0));
        }
        cudaGraph_t g;
        cudaGraphExec_t x;
        NC_CUDA_CHECK(cudaStreamEndCapture(s[0], &g));
        static size_t upstream = 0;
        if (own == 0 && events != 0) upstream = edges(g);
        if (own != 0 && events != 0) CHECK(edges(g) == upstream);
        NC_CUDA_CHECK(cudaGraphInstantiate(&x, g, 0));
        g_overlaps = 0;
        for (int i = 0; i < 5; ++i) { rdma_graph_launch(ch, "graph", x, s[0]); if (own != 0) collective(ch, s[2], "eager"); }
        sync();
        CHECK((g_overlaps.exchange(0) == 0) == (own != 0 || events != 0));
        NC_CUDA_CHECK(cudaGraphExecDestroy(x));
        NC_CUDA_CHECK(cudaGraphDestroy(g));
    }
    CHECK(error().empty());

    // AF_RDMA_ORDER=2. First with the order: silent. Then the check alone, which has to name both collectives.
    rdma_order_set(ch, true, true);
    mix();
    collective(ch, s[0], "post", RdmaOrder::POST);
    collective(ch, s[1], "receive", RdmaOrder::RECEIVE);
    collective(ch, s[2], "next");
    CHECK(error().empty());
    rdma_order_set(ch, false, true);
    static std::atomic<bool> go;
    go = false;
    {
        RdmaUse use(ch, "shortcut_allgather", s[2]);
        NC_CUDA_CHECK(cudaLaunchHostFunc(s[2], [](void*) { while (!go) usleep(50); }, nullptr));
    }
    usleep(20000);                                                 // it is open now
    { RdmaUse use(ch, "kvs_history_gather", s[0]); }
    NC_CUDA_CHECK(cudaStreamSynchronize(s[0]));
    go = true;
    std::string e = error();
    CHECK(has(e, "kvs_history_gather opens while shortcut_allgather is still open"));
    // A launcher that does not ask the owner moves ch.seq behind its back
    rdma_order_set(ch, true, true);
    collective(ch, s[0], "first");
    collective(ch, s[0], "second");
    CHECK(error().empty());
    NC_CUDA_CHECK(cudaMemsetAsync(ch.seq, 1, 1, s[0]));
    collective(ch, s[0], "third");
    e = error();
    CHECK(has(e, "ch.seq went from 0 to 1 between the end of second and the start of third"));
    // Between the halves of an exchange no order helps, so the launch itself fails
    collective(ch, s[0], "post", RdmaOrder::POST);
    collective(ch, s[0], "gather");
    CHECK(has(error(), "gather opens while post is posted but not received"));

    rdma_order_drop(ch);
    collective(ch, s[0], "after the mesh is gone");
    CHECK(error().empty());
    if (fails == 0) std::printf("rdma_order: all tests passed\n");
    return fails ? 1 : 0;
}
