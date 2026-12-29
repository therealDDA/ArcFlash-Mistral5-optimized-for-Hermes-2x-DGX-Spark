// Host test for include/af_stream_prio.h: the level of every stream for each AF_RDMA_PRIO value and device range.
#include "af_knobs.h"
#include "af_stream_prio.h"

#include <cstdio>

using namespace nc;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { g_fail++; std::printf("  FAIL %s:%d %s ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

int main() {
    const AfKnobInfo& k = af_info(AfKnob::AF_RDMA_PRIO);
    CHECK(k.klass == AfClass::BOOT && k.numerics == AfNum::SAME_BITS && k.off == 0 && k.def == 0 && k.lo == 0 && k.hi == 2, "registry");

    // The knob at 0 is upstream on every device, and says nothing.
    for (int greatest = -8; greatest <= 0; ++greatest) for (int ranks : {1, 2, 4}) for (bool trunk : {false, true}) {
        const StreamPrio p = plan_stream_prio(0, 0, greatest, ranks, trunk);
        CHECK(p.mode == 0 && p.main == greatest && p.rdma == greatest && p.moe == 0 && p.why.empty(), "greatest %d", greatest);
    }
    // GB10 reports 0 to -5 (boot log). Whatever the range, a value that is in force keeps RDMA above the moved work and that above the experts.
    for (int want : {1, 2}) for (int greatest = -8; greatest <= 0; ++greatest) for (int ranks : {1, 2}) for (bool trunk : {false, true}) {
        const StreamPrio p = plan_stream_prio(want, 0, greatest, ranks, trunk);
        const bool can = greatest <= -2 && ranks == 2 && (want == 1 || trunk);
        CHECK((p.mode == want) == can && p.why.empty() == can, "want %d greatest %d ranks %d trunk %d: '%s'", want, greatest, ranks, trunk, p.why.c_str());
        CHECK(p.rdma == greatest && p.moe == 0, "want %d greatest %d", want, greatest);
        if (!can) { CHECK(p.mode == 0 && p.main == greatest, "a value that is not in force changes nothing"); continue; }
        const int moved = want == 1 ? p.main : p.proj;
        CHECK(moved == greatest + 1 && moved < p.moe && (want == 1 || p.main == greatest), "want %d greatest %d", want, greatest);
    }
    const StreamPrio gb10 = plan_stream_prio(1, 0, -5, 2, true);
    CHECK(gb10.main == -4 && gb10.rdma == -5 && gb10.moe == 0, "GB10");
    std::printf(g_fail ? "test_af_stream_prio: %d FAILED\n" : "test_af_stream_prio: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
