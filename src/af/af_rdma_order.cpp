// Rules of the RDMA channel owner (include/af_rdma_order.h). Host only, tested by tests/test_af_rdma_order.cpp.
#include "af_rdma_order.h"

namespace nc {

bool RdmaOrder::open(const void* stream, const char* name, Part part, std::string& err) {
    if (depth_ > 0) {                               // a launcher that is built from other launchers
        if (stream != stream_) err = std::string(name) + " opens on another stream inside " + name_;
        ++depth_;
        return false;
    }
    if (half_ && part != RECEIVE) err = std::string(name) + " opens while " + name_ + " is posted but not received";
    if (!half_ && part == RECEIVE) err = std::string(name) + " receives, but nothing was posted before it";
    const bool wait = stream_ != nullptr && stream != stream_;
    stream_ = stream;
    name_   = name;
    half_   = part == POST;
    depth_  = 1;
    return wait;
}

std::string RdmaRunCheck::begin(const char* name, unsigned long long seq) {
    std::string err;
    if (open_ != nullptr) {
        err = std::string(name) + " opens while " + open_ + " is still open";
    } else if (last_ != nullptr && seq != seq_) {
        err = "ch.seq went from " + std::to_string(seq_) + " to " + std::to_string(seq) + " between the end of " + last_ + " and the start of " + name +
              ": a launcher does not use RdmaUse";
    }
    open_ = name;
    return err;
}

std::string RdmaRunCheck::end(const char* name, unsigned long long seq) {
    std::string err;
    if (open_ == nullptr) err = std::string(name) + " ends, but no collective is open";
    open_ = nullptr;
    last_ = name;
    seq_  = seq;
    return err;
}

} // namespace nc
