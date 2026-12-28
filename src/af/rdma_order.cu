// CUDA side of the RDMA channel owner (include/af_rdma_order.h): events between streams, the same inside graph captures, and the
// check of AF_RDMA_ORDER=2, which runs in host functions on the streams of the collectives.
#include "af_knobs.h"
#include "af_rdma_order.h"
#include "nc_rdma.h"
#include "nc_types.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace nc {
namespace {

constexpr int MARKS = 256;           // host functions that can wait on streams at the same time

std::atomic<void (*)(const std::string&)> g_on_error{nullptr};

void fail(int rank, const std::string& text) {
    if (auto* fn = g_on_error.load()) return fn(text);
    std::fprintf(stderr, "[rdma] Fatal on rank %d: two collectives on one channel: %s.\n", rank, text.c_str());
    std::fflush(nullptr);
    std::abort();
}

} // namespace

struct RdmaOwner {
    RdmaDevChannel ch;
    bool           order = true, check = false;

    RdmaOrder   now;                             // launches outside of captures
    cudaEvent_t now_end = nullptr;               // end of the last one

    RdmaOrder                    graph;          // launches in the capture graph_id
    cudaEvent_t                  graph_end = nullptr;
    unsigned long long           graph_id = 0;
    std::vector<cudaGraphNode_t> graph_last;     // the nodes that end the last one

    // AF_RDMA_ORDER=2
    std::mutex          mu;
    RdmaRunCheck        run;
    unsigned long long* seen = nullptr;          // pinned, ch.seq at each mark
    unsigned long long  marks = 0;
};

namespace {

std::mutex                              g_mu;
std::vector<std::unique_ptr<RdmaOwner>> g_owners;

RdmaOwner* owner_of(const RdmaDevChannel& ch) {
    if (ch.seq == nullptr) return nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    for (auto& o : g_owners) if (o->ch.seq == ch.seq) return o.get();
    return nullptr;
}

struct Mark { RdmaOwner* o; const char* name; unsigned long long* seq; bool begin; };

void mark(RdmaOwner& o, const char* name, bool begin, cudaStream_t stream) {
    if (o.seen == nullptr) NC_CUDA_CHECK(cudaHostAlloc(&o.seen, MARKS * sizeof(unsigned long long), cudaHostAllocDefault));
    auto* m = new Mark{&o, name, &o.seen[o.marks++ % MARKS], begin};
    NC_CUDA_CHECK(cudaMemcpyAsync(m->seq, o.ch.seq, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaLaunchHostFunc(stream, [](void* p) {
        std::unique_ptr<Mark> k(static_cast<Mark*>(p));
        std::string err;
        {
            std::lock_guard<std::mutex> lk(k->o->mu);
            err = k->begin ? k->o->run.begin(k->name, *k->seq) : k->o->run.end(k->name, *k->seq);
        }
        if (!err.empty()) fail(k->o->ch.rank, err);
    }, m));
}

// The nodes on which the next node of `stream` will depend. Returns false when the stream takes no part in a capture.
bool capture_front(cudaStream_t stream, unsigned long long& id, std::vector<cudaGraphNode_t>& nodes) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* dep = nullptr;
    const cudaGraphEdgeData* edge = nullptr;
    size_t n = 0;
    NC_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, &id, nullptr, &dep, &edge, &n));
    if (status != cudaStreamCaptureStatusActive) return false;
    nodes.assign(dep, dep + n);
    return true;
}

// Whether all of `last` run before anything that depends on `front`. If so, no edge is added and the graph stays as upstream builds it.
bool behind(const std::vector<cudaGraphNode_t>& last, std::vector<cudaGraphNode_t> front) {
    std::unordered_set<cudaGraphNode_t> want(last.begin(), last.end()), seen(front.begin(), front.end());
    std::vector<cudaGraphNode_t> dep;
    std::vector<cudaGraphEdgeData> edge;
    while (!front.empty() && !want.empty()) {
        const cudaGraphNode_t n = front.back();
        front.pop_back();
        want.erase(n);
        size_t k = 0;
        NC_CUDA_CHECK(cudaGraphNodeGetDependencies(n, nullptr, nullptr, &k));
        if (k == 0) continue;
        dep.resize(k);
        edge.resize(k);
        NC_CUDA_CHECK(cudaGraphNodeGetDependencies(n, dep.data(), edge.data(), &k));
        for (size_t i = 0; i < k; ++i) if (seen.insert(dep[i]).second) front.push_back(dep[i]);
    }
    return want.empty();
}

} // namespace

void rdma_order_adopt(const RdmaDevChannel& ch) {
    auto o = std::make_unique<RdmaOwner>();
    o->ch    = ch;
    o->order = af(AF_RDMA_ORDER) >= 1;
    o->check = af(AF_RDMA_ORDER) >= 2;
    for (cudaEvent_t* e : {&o->now_end, &o->graph_end}) NC_CUDA_CHECK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    std::lock_guard<std::mutex> lk(g_mu);
    g_owners.push_back(std::move(o));
}

// The device is idle here
void rdma_order_drop(const RdmaDevChannel& ch) {
    RdmaOwner* o = owner_of(ch);
    if (o == nullptr) return;
    for (cudaEvent_t e : {o->now_end, o->graph_end}) cudaEventDestroy(e);
    if (o->seen != nullptr) cudaFreeHost(o->seen);
    std::lock_guard<std::mutex> lk(g_mu);
    g_owners.erase(std::remove_if(g_owners.begin(), g_owners.end(), [&](const auto& x) { return x.get() == o; }), g_owners.end());
}

void rdma_order_set(const RdmaDevChannel& ch, bool order, bool check) {
    if (RdmaOwner* o = owner_of(ch)) { o->order = order; o->check = check; }
}

void rdma_order_require(const RdmaDevChannel& ch) {
    if (RdmaOwner* o = owner_of(ch)) o->order = true;
}

void rdma_order_on_error(void (*fn)(const std::string&)) { g_on_error.store(fn); }

RdmaUse::RdmaUse(const RdmaDevChannel& ch, const char* name, cudaStream_t stream, RdmaOrder::Part part)
    : owner_(owner_of(ch)), stream_(stream), name_(name), part_(part)
{
    if (owner_ != nullptr && !owner_->order && !owner_->check) owner_ = nullptr;
    if (owner_ == nullptr) return;
    RdmaOwner& o = *owner_;
    std::string err;
    unsigned long long id = 0;
    std::vector<cudaGraphNode_t> front;
    capture_ = capture_front(stream, id, front);
    if (capture_) {
        if (id != o.graph_id) { o.graph = RdmaOrder{}; o.graph_id = id; }
        if (o.graph.open(stream, name, part, err) && o.order && !behind(o.graph_last, front)) NC_CUDA_CHECK(cudaStreamWaitEvent(stream, o.graph_end, 0));
    } else {
        const bool outer = o.now.open(stream, name, part, err);
        if (outer && o.order) NC_CUDA_CHECK(cudaStreamWaitEvent(stream, o.now_end, 0));
        if (o.check && part != RdmaOrder::RECEIVE && o.now.outermost()) mark(o, name, /*begin=*/true, stream);
    }
    if (!err.empty()) fail(o.ch.rank, err);
}

RdmaUse::~RdmaUse() {
    if (owner_ == nullptr) return;
    RdmaOwner& o = *owner_;
    if (capture_) {
        if (!o.graph.close()) return;
        unsigned long long id = 0;
        capture_front(stream_, id, o.graph_last);
        NC_CUDA_CHECK(cudaEventRecord(o.graph_end, stream_));
        return;
    }
    if (!o.now.close()) return;
    if (o.check && part_ != RdmaOrder::POST) mark(o, name_, /*begin=*/false, stream_);
    NC_CUDA_CHECK(cudaEventRecord(o.now_end, stream_));
}

void rdma_graph_launch(const RdmaDevChannel& ch, const char* name, cudaGraphExec_t graph, cudaStream_t stream) {
    RdmaUse use(ch, name, stream);
    NC_CUDA_CHECK(cudaGraphLaunch(graph, stream));
}

} // namespace nc
