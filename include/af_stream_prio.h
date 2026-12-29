#pragma once
// Priority level of every stream the engine creates at start (AF_RDMA_PRIO). Host only, tested by tests/test_af_stream_prio.cpp.
//
//   0  main and RDMA on the greatest level, the MoE stream on the least one, as upstream
//   1  main one level below the RDMA stream
//   2  main stays, the projections of the next mixer leave it in the two-rank prefill trunk: GDP ones run on a stream of their own one level
//      below main, SMQA ones on the MoE stream
// Streams that are created later follow by themselves: GDP preparation (AF_GDP_PIPE2) copies the level of main, the session files use the least.

#include <string>

namespace nc {

struct StreamPrio {
    int         mode = 0;                                // the AF_RDMA_PRIO value that is in force
    int         main = 0, moe = 0, rdma = 0, proj = 0;   // proj counts only in mode 2
    std::string why;                                     // why mode is not the wanted value
};

// Lower numbers run first. least and greatest come from cudaDeviceGetStreamPriorityRange, both 0 when the device has no levels or
// NC_STREAM_PRIO=0 leaves them unused.
inline StreamPrio plan_stream_prio(int want, int least, int greatest, int ranks, bool seq_trunk) {
    StreamPrio p;
    p.main = p.rdma = greatest;
    p.moe  = least;
    if (want == 0) return p;
    const int below = greatest + 1;
    if (greatest >= least)            p.why = "stream priorities are off (NC_STREAM_PRIO=0, or the device has none)";
    else if (below >= least)          p.why = "the device has no level between the greatest and the least one";
    else if (ranks < 2)               p.why = "a single rank sends nothing over RDMA";
    else if (want == 2 && !seq_trunk) p.why = "only the prefill trunk of AF_TP2_SEQ_TRUNK=1 can move its projections";
    if (!p.why.empty()) return p;
    p.mode = want;
    if (want == 1) p.main = below;
    if (want == 2) p.proj = below;
    return p;
}

} // namespace nc
