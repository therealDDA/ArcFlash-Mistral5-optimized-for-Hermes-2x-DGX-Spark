// Host test for the test tap: record layout, prefix hashes and which rows are stored completely.
#include "af_tap.h"

#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace nc;
    char path[] = "/tmp/af_tapXXXXXX";
    const int fd = mkstemp(path);
    CHECK(fd >= 0);
    setenv("AF_E2E_TAP", path, 1);
    CHECK(af_tap_on());
    constexpr int D = 512;
    const int toks[5] = {1, 7, 9, 9, 3};
    std::vector<uint16_t> h(static_cast<size_t>(4) * D);
    for (size_t i = 0; i < h.size(); ++i) h[i] = static_cast<uint16_t>(i);
    af_tap_rows(2, false, toks, 2, h.data(), 3, D);      // prompt rows for the prefixes of 2, 3 and 4 tokens
    af_tap_rows(0, true, toks, 4, h.data() + D, 2, D);   // decode rows for the prefixes of 4 and 5 tokens
    AfTapRecord r[5];
    std::vector<uint16_t> v[5];
    std::FILE* f = std::fopen(path, "rb");
    for (int i = 0; i < 5; ++i) {
        CHECK(std::fread(&r[i], sizeof(r[i]), 1, f) == 1);
        CHECK(r[i].magic == 0x50415441u && r[i].values <= D);
        v[i].resize(static_cast<size_t>(r[i].values));
        CHECK(std::fread(v[i].data(), 2, v[i].size(), f) == v[i].size());
    }
    CHECK(std::fgetc(f) == EOF);
    std::fclose(f);
    close(fd);
    unlink(path);
    const int len[5] = {2, 3, 4, 4, 5}, vals[5] = {256, 256, D, D, D};
    for (int i = 0; i < 5; ++i) CHECK(r[i].tokens == len[i] && r[i].token == toks[len[i] - 1] && r[i].values == vals[i] && r[i].decode == (i > 2));
    CHECK(v[1][3] == D + 6 && v[2][3] == 2 * D + 3);
    CHECK(r[2].prefix_hash == r[3].prefix_hash && r[1].prefix_hash != r[2].prefix_hash);   // same prefix, prefill and decode
    CHECK(r[2].row_hash != r[3].row_hash && r[1].row_hash == r[3].row_hash);
    std::printf(fails ? "af tap: %d failures\n" : "af tap: ok\n", fails);
    return fails ? 1 : 0;
}
