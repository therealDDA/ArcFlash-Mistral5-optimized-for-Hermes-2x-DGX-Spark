// internal: what emu_blas.cpp needs from the fake runtime
#pragma once
#include "emu_internal.h"
#include <cuda_runtime_api.h>

struct Op {
    enum { WAITING, RUNNING, DONE } state = WAITING;
    std::vector<std::shared_ptr<Op>> deps, waiters; int ndep = 0;
    std::function<void()> fn; std::shared_ptr<emu::Grid> grid;
    const char* what = ""; int dev = 0; u64 t0 = 0, t1 = 0;
    std::shared_ptr<emu::OrderOp> ord;                                   // EMU_ORDER
};
namespace emu {
// Runs fn in stream order, or records it as a graph node while the stream is captured.
void submit_host_op(cudaStream_t s, std::function<void()> fn, const char* what);
bool check_span(const void* p, size_t n, const char* what);
}
