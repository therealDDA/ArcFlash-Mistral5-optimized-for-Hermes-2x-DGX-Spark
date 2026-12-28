// Host test for the daemon's request reader.
#include "af_line_reader.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

struct Source {
    std::string data;
    size_t pos = 0, piece = 1;
    int eintr = 0;
    ssize_t operator()(char* buf, size_t n) {
        if (eintr > 0) { --eintr; errno = EINTR; return -1; }
        n = std::min({n, piece, data.size() - pos});
        std::memcpy(buf, data.data() + pos, n);
        pos += n;
        return static_cast<ssize_t>(n);
    }
};

int main() {
    std::string msg(7 << 20, '7');
    msg += "\n";
    Source src;
    src.data = msg;
    src.piece = 8192;
    src.eintr = 2;
    std::string out;
    size_t searched = nc::read_request_line(src, out);
    CHECK(out == msg);
    CHECK(searched == msg.size());
    // Upstream searches the whole buffer after every read
    size_t upstream = 0;
    for (size_t have = 8192; have < msg.size(); have += 8192) upstream += have;
    CHECK(upstream > 400 * searched);

    Source eof;
    eof.data = "no newline";
    out.clear();
    nc::read_request_line(eof, out);
    CHECK(out == "no newline");
    Source tail;
    tail.data = "one\ntwo";
    tail.piece = 100;
    out.clear();
    nc::read_request_line(tail, out);
    CHECK(out == "one\ntwo");
    Source none;
    out.clear();
    nc::read_request_line(none, out);
    CHECK(out.empty());
    std::printf("%s test_af_line_reader\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
