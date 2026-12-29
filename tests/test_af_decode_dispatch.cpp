#include "af_decode_dispatch.h"
#include "af_decode_split.h"

#include <cstdio>
#include <cstdlib>
#include <thread>
#include <initializer_list>

using nc::AfDecodeDispatch;
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

int main() {
    REQUIRE(!AfDecodeDispatch::active());
    {
        AfDecodeDispatch decode(true);
        REQUIRE(AfDecodeDispatch::active());
        {
            AfDecodeDispatch inner(false);
            REQUIRE(!AfDecodeDispatch::active());
        }
        REQUIRE(AfDecodeDispatch::active());
        std::thread other([] {
            REQUIRE(!AfDecodeDispatch::active());
            AfDecodeDispatch scope(true);
            REQUIRE(AfDecodeDispatch::active());
        });
        other.join();
        REQUIRE(AfDecodeDispatch::active());
    }
    REQUIRE(!AfDecodeDispatch::active());
    int cases = 0, active = 0;
    for (bool enable : {false, true})
        for (bool graph : {false, true}) {
            AfDecodeDispatch guard(graph);
            for (int m = -1; m <= 33; ++m) {
                const bool use = enable && graph && m >= 1 && m <= 32;
                if (use) {
                    for (bool sk2 : {false, true}) {
                        const int ordinary = nc::af_decode_n128_splits(5632, 1280, m, sk2);
                        REQUIRE(nc::af_gdp_wo_split_matches(m, ordinary));
                        REQUIRE(!nc::af_gdp_wo_split_matches(m, ordinary + 1));
                    }
                }
                REQUIRE(nc::af_gdp_wo_pdl(enable, m, 5632, 1280, 128, true) == use);
                REQUIRE(!nc::af_gdp_wo_pdl(enable, m, 5632, 1280, 128, false));
                REQUIRE(!nc::af_gdp_wo_pdl(enable, m, 5632, 1280, 1, true));
                REQUIRE(!nc::af_gdp_wo_pdl(enable, m, 5632, 2560, 128, true));
                REQUIRE(!nc::af_gdp_wo_pdl(enable, m, 2816, 1280, 128, true));
            }
            for (int m = -1; m <= 33; ++m)
                for (int n : {-128, 0, 64, 127, 128, 256, 1024, 2816, 3584, 5632, 65536, 65664})
                    for (int k : {-128, 0, 64, 128, 256, 768, 1024, 4095, 5632}) {
                        const bool expect = enable && graph && m > 0 && m < 9 &&
                            n > 0 && n / 128 <= 512 && !(n & 127) && k > 0 && !(k & 127);
                        const bool use = nc::af_dense_pdl(enable, m, n, k);
                        REQUIRE(use == expect);
                        ++cases; active += use;
                    }
        }
    REQUIRE(!AfDecodeDispatch::active());
    std::printf("decode dispatch: nested, thread and restore passed, PDL %d/%d geometries enabled\n", active, cases);
}
