// Host test for the rules of the RDMA channel owner (src/af/af_rdma_order.cpp). The CUDA side is tested by tests/af/rdma_order.cpp.
#include "af_rdma_order.h"

#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

// Streams as a list of steps. A collective runs from its first to its last step, a step may wait for the end of an earlier collective.
struct Step { int coll; bool first, last; int after; };      // after: collective that must have ended, -1 none
struct Launch { int stream; int steps; };

// Launches with or without the owner, then runs the streams in a random order. Returns the text of the first overlap that AF_RDMA_ORDER=2 sees.
static std::string run(const std::vector<Launch>& plan, bool order, unsigned seed) {
    std::map<int, std::vector<Step>> streams;
    RdmaOrder o;
    std::string err;
    static const char* const names[] = {"c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"};
    for (size_t i = 0; i < plan.size(); ++i) {
        const void* id = reinterpret_cast<const void*>(static_cast<size_t>(plan[i].stream + 1));
        const bool wait = o.open(id, names[i % 8], RdmaOrder::WHOLE, err);
        for (int k = 0; k < plan[i].steps; ++k) {
            streams[plan[i].stream].push_back({static_cast<int>(i), k == 0, k == plan[i].steps - 1, order && wait && k == 0 ? static_cast<int>(i) - 1 : -1});
        }
        CHECK(o.close());
    }
    CHECK(err.empty());
    std::mt19937 rng(seed);
    std::map<int, size_t> pos;
    std::vector<bool> ended(plan.size(), false);
    RdmaRunCheck check;
    unsigned long long seq = 40;
    for (;;) {
        std::vector<int> ready;
        bool left = false;
        for (auto& [s, steps] : streams) {
            if (pos[s] == steps.size()) continue;
            left = true;
            const int a = steps[pos[s]].after;
            if (a < 0 || ended[static_cast<size_t>(a)]) ready.push_back(s);
        }
        if (!left) return "";
        CHECK(!ready.empty());                               // the owner never makes streams wait for each other in a circle
        if (ready.empty()) return "deadlock";
        const int s = ready[rng() % ready.size()];
        const Step t = streams[s][pos[s]++];
        std::string e;
        if (t.first) e = check.begin(names[t.coll % 8], seq);
        if (t.last) {
            ++seq;
            const std::string f = check.end(names[t.coll % 8], seq);
            if (e.empty()) e = f;
            ended[static_cast<size_t>(t.coll)] = true;
        }
        if (!e.empty()) return e;
    }
}

int main() {
    int a = 0, b = 0;                                        // two streams
    std::string err;

    // Same stream: nothing to do. Another stream: wait for the end of the launch before it.
    {
        RdmaOrder o;
        CHECK(!o.open(&a, "x", RdmaOrder::WHOLE, err) && o.close());
        CHECK(!o.open(&a, "y", RdmaOrder::WHOLE, err) && o.close());
        CHECK(o.open(&b, "z", RdmaOrder::WHOLE, err) && o.close());
        CHECK(!o.open(&b, "z", RdmaOrder::WHOLE, err) && o.close());
        CHECK(o.open(&a, "x", RdmaOrder::WHOLE, err) && o.close());
        CHECK(err.empty());
    }
    // A launcher built from others is one collective for the outside
    {
        RdmaOrder o;
        CHECK(!o.open(&a, "outer", RdmaOrder::WHOLE, err) && o.outermost());
        CHECK(!o.open(&a, "inner", RdmaOrder::WHOLE, err) && !o.outermost() && err.empty());
        CHECK(!o.close());
        CHECK(o.close());
        o.open(&a, "outer", RdmaOrder::WHOLE, err);
        o.open(&b, "inner", RdmaOrder::WHOLE, err);
        CHECK(has(err, "inner") && has(err, "outer"));
        err.clear();
    }
    // The exchange in two halves may change the stream in the middle, but lets nothing in
    {
        RdmaOrder o;
        CHECK(!o.open(&a, "post", RdmaOrder::POST, err) && o.close());
        CHECK(o.open(&b, "receive", RdmaOrder::RECEIVE, err) && o.close());
        CHECK(o.open(&a, "next", RdmaOrder::WHOLE, err) && o.close());
        CHECK(err.empty());
        o.open(&a, "post", RdmaOrder::POST, err); o.close();
        o.open(&a, "gather", RdmaOrder::WHOLE, err); o.close();
        CHECK(has(err, "gather opens while post is posted"));
        err.clear();
        RdmaOrder p;
        p.open(&a, "receive", RdmaOrder::RECEIVE, err); p.close();
        CHECK(has(err, "nothing was posted"));
        err.clear();
    }
    // The check on the running streams
    {
        RdmaRunCheck c;
        CHECK(c.begin("shortcut", 10).empty());
        const std::string e = c.begin("gather", 10);
        CHECK(has(e, "gather opens while shortcut is still open"));
        RdmaRunCheck d;
        CHECK(d.begin("x", 7).empty() && d.end("x", 9).empty() && d.begin("y", 9).empty() && d.end("y", 10).empty());
        CHECK(has(d.begin("z", 12), "ch.seq went from 10 to 12 between the end of y and the start of z"));
    }

    // The sequence trunk against the history gather of the KV split: all-gather on the RDMA stream (1), gather on the main stream (0), next
    // reduction on the RDMA stream. Without the owner some orders of the streams overlap, with it none.
    const std::vector<Launch> trunk = {{1, 2}, {0, 4}, {1, 3}, {1, 2}, {0, 4}, {1, 3}};
    int overlaps = 0;
    for (unsigned seed = 0; seed < 200; ++seed) {
        if (!run(trunk, false, seed).empty()) ++overlaps;
        CHECK(run(trunk, true, seed).empty());
    }
    CHECK(overlaps > 100);
    // Any plan on three streams
    std::mt19937 rng(5);
    for (int i = 0; i < 500; ++i) {
        std::vector<Launch> plan(2 + rng() % 12);
        for (auto& l : plan) l = {static_cast<int>(rng() % 3), 1 + static_cast<int>(rng() % 4)};
        CHECK(run(plan, true, rng()).empty());
    }

    if (fails == 0) std::printf("af_rdma_order: all tests passed\n");
    return fails ? 1 : 0;
}
