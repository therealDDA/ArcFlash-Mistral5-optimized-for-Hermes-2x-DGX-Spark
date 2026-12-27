// AF_FITQ_WS_LAZY: which streams get a FITQ2 workspace. The sets live in one process wide table, so each mode needs its own process.
//   tools/gpuemu/run.sh -t tests/af/fitq_ws.cu -- lazy        and        -- upstream

#include "af_knobs.h"
#include "af_mem.h"
#include "nc_kernels.cuh"

#include <cstdio>
#include <cstring>
#include <stdexcept>

using namespace nc;

int main(int argc, char** argv) {
    const bool lazy = argc < 2 || std::strcmp(argv[1], "upstream") != 0;
    int bad = 0;
    const auto check = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what); bad += !ok; };
    af_set(AfKnob::AF_FITQ_WS_LAZY, lazy ? 1 : 0);
    cudaStream_t s[5];
    for (auto& x : s) if (cudaStreamCreate(&x) != cudaSuccess) return 2;
    warmup_fitq_workspace();
    check(fitq_workspace_sets() == (lazy ? 0 : 4), "sets after the warm-up");
    bind_fitq_workspace(s[0]);
    bind_fitq_workspace(s[1]);
    bind_fitq_workspace(s[0]);
    check(fitq_workspace_sets() == (lazy ? 2 : 4), "sets for two streams");
    bind_fitq_workspace(s[2]);
    bind_fitq_workspace(s[3]);
    check(fitq_workspace_sets() == 4, "sets for four streams");
    bool threw = false;
    try { bind_fitq_workspace(s[4]); } catch (const std::runtime_error&) { threw = true; }
    check(threw == lazy, lazy ? "a fifth stream is refused" : "a fifth stream shares set 0, as upstream");
    std::printf(bad ? "%d checks failed\n" : "all workspace checks passed\n", bad);
    return bad != 0;
}
