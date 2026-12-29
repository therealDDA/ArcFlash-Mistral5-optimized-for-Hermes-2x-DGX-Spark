#include "af_decode_dispatch.h"

#include <cstdio>
#include <cstdlib>
#include <thread>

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
    std::puts("decode dispatch: nested, separate thread and restore passed");
}
