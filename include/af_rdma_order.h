#pragma once
// [AF:RDMA_ORDER] The owner of an RDMA channel: at most one collective is open at a time, whatever stream it runs on.
//
// Message k of a collective is number ch.seq + 1 + k, and ch.seq moves only when the collective ends. Two collectives that are open
// at the same time on two streams therefore use the same numbers, slots and doorbells: wrong data, or both ranks wait for ever.
// Every launcher that posts messages opens with
//
//     RdmaUse use(ch, "name", stream);
//
// and the owner makes its stream wait for the end of the collective launched before it, if that one ran on another stream. The order
// on the channel is then the order of the launches, which both ranks share. Events of the callers stay as they are: they order
// the data, this orders the channel. An exchange in two halves uses POST and RECEIVE, and nothing may be launched between them.
//
// AF_RDMA_ORDER=0: no owner (upstream; the KV split turns it on again), 1: order, 2: also check while the streams run that no second
// collective opens and that no kernel moved ch.seq without the owner; the process ends with the names of both collectives.
#include <string>

struct CUstream_st;
struct CUgraphExec_st;

namespace nc {

struct RdmaDevChannel;

// The rules, without CUDA. One object for the launches of the process, one for each graph capture.
class RdmaOrder {
public:
    enum Part { WHOLE, POST, RECEIVE };

    // Before the kernels of `name` are launched on `stream`. True: `stream` must first wait for the end of the launch before it.
    // `err` receives a text if no order can help, because the launch lies inside another collective.
    bool open(const void* stream, const char* name, Part part, std::string& err);
    // After its kernels. True: the end of this launch has to be marked on its stream. False inside a launcher that uses another one.
    bool close() { return --depth_ == 0; }

    bool outermost() const { return depth_ == 1; }

private:
    const void* stream_ = nullptr;   // of the last launch
    const char* name_   = "";
    int         depth_  = 0;
    bool        half_   = false;     // posted and not yet received
};

// What AF_RDMA_ORDER=2 sees while the streams run, in the order in which they get there. Each call returns an error text or "".
class RdmaRunCheck {
public:
    std::string begin(const char* name, unsigned long long seq);
    std::string end(const char* name, unsigned long long seq);

private:
    const char*        open_ = nullptr;
    const char*        last_ = nullptr;   // nullptr: nothing ended yet, so the number is unknown
    unsigned long long seq_  = 0;         // ch.seq when `last_` ended
};

struct RdmaOwner;

// A channel has an owner from RdmaMesh::init to RdmaMesh::shutdown. Channels made by hand in the kernel tests have none.
void rdma_order_adopt(const RdmaDevChannel& ch);
void rdma_order_drop(const RdmaDevChannel& ch);
void rdma_order_set(const RdmaDevChannel& ch, bool order, bool check);
void rdma_order_require(const RdmaDevChannel& ch);   // at least AF_RDMA_ORDER=1
// Instead of ending the process. For tests.
void rdma_order_on_error(void (*fn)(const std::string& text));

class RdmaUse {
public:
    RdmaUse(const RdmaDevChannel& ch, const char* name, CUstream_st* stream, RdmaOrder::Part part = RdmaOrder::WHOLE);
    ~RdmaUse();
    RdmaUse(const RdmaUse&) = delete;
    RdmaUse& operator=(const RdmaUse&) = delete;

private:
    RdmaOwner*      owner_;
    CUstream_st*    stream_;
    const char*     name_;
    RdmaOrder::Part part_;
    bool            capture_ = false;
};

// cudaGraphLaunch of a graph whose kernels use the channel
void rdma_graph_launch(const RdmaDevChannel& ch, const char* name, CUgraphExec_st* graph, CUstream_st* stream);

} // namespace nc
