// Host test of include/af_pf_quantum.h
#include "af_pf_quantum.h"

#include <cmath>
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace nc;
    CHECK(std::fabs(af_pf_quantum_ms(50, 75.0) - 37.5) < 1e-9);
    CHECK(af_pf_quantum_ms(50, 20.0) == 16.0);
    CHECK(af_pf_quantum_ms(200, 75.0) == 80.0);
    CHECK(af_pf_quantum_ms(50, 0.0) == 25.0);
    double e = 0.0;
    for (int i = 0; i < 50; ++i) e = af_pf_step_ema(e, 60.0);
    CHECK(std::fabs(e - 60.0) < 1e-6);
    e = af_pf_step_ema(e, 2000.0);        // a step that captured a graph
    CHECK(e < 100.0);
    for (int i = 0; i < 20; ++i) e = af_pf_step_ema(e, 60.0);
    CHECK(std::fabs(e - 60.0) < 1.0);
    CHECK(af_pf_step_ema(0.0, 3000.0) == 200.0);
    CHECK(af_pf_short_ms(80, 500.0, 50.0) == 200.0 && af_pf_short_ms(80, 125.0, 50.0) == 125.0);
    CHECK(af_pf_short_ms(5, 125.0, 40.0) == 16.0 && af_pf_short_ms(95, 500.0, 91.0) == 500.0);
    CHECK(af_pf_short_ms(50, 125.0, 0.0) == 50.0);
    std::printf(fails ? "af pf quantum: %d failures\n" : "af pf quantum: ok\n", fails);
    return fails ? 1 : 0;
}
