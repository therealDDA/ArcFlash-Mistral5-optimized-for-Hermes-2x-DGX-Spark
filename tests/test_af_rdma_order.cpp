// Host test for the rules of the RDMA channel owner (src/af/af_rdma_order.cpp). The CUDA side is tested by tests/af/rdma_order.cpp.
#include "af_rdma_order.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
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

// The functions of a source file that launch a kernel with the channel among its arguments, true = with RdmaUse. A function reaches from a
// line that starts in column 0 to a closing brace in column 0.
static std::map<std::string, bool> channel_users(std::string t) {
    for (size_t i = 0; i + 1 < t.size(); ++i) {                       // blank out comments and strings
        const bool line = t[i] == '/' && t[i + 1] == '/', block = t[i] == '/' && t[i + 1] == '*', text = t[i] == '"' && (i == 0 || t[i - 1] != '\'');
        if (!line && !block && !text) continue;
        const size_t from = i++;
        if (line)  while (i < t.size() && t[i] != '\n') ++i;
        if (block) { i = t.find("*/", i + 1); i = i == std::string::npos ? t.size() : i + 2; }
        if (text)  { while (i < t.size() && t[i] != '"' && t[i] != '\n') i += t[i] == '\\' ? 2 : 1; ++i; }
        for (size_t k = from; k < std::min(i, t.size()); ++k) if (t[k] != '\n') t[k] = ' ';
        --i;
    }
    const auto word = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
    std::map<std::string, bool> out;
    for (size_t at = t.find(">>>"); at != std::string::npos; at = t.find(">>>", at + 3)) {
        size_t a = at + 3;
        while (a < t.size() && std::isspace(static_cast<unsigned char>(t[a]))) ++a;
        if (a >= t.size() || t[a] != '(') continue;
        size_t b = a + 1;
        for (int depth = 1; b < t.size() && depth > 0; ++b) depth += t[b] == '(' ? 1 : t[b] == ')' ? -1 : 0;
        const std::string args = t.substr(a, b - a);
        bool uses = args.find("rdma_dev()") != std::string::npos;
        for (size_t i = args.find("ch"); i != std::string::npos && !uses; i = args.find("ch", i + 2)) uses = !word(args[i - 1]) && (args[i + 2] == ',' || args[i + 2] == ')');
        if (!uses) continue;
        size_t head = t.rfind('\n', at);
        while (head != std::string::npos && head > 0 && !word(t[head + 1])) head = t.rfind('\n', head - 1);
        head = head == std::string::npos ? 0 : head + 1;
        const std::string body = t.substr(head, t.find("\n}", at) - head);
        out[body.substr(0, body.find('\n'))] = body.find("RdmaUse") != std::string::npos;
    }
    return out;
}

static void every_launcher_has_the_owner() {
    const auto probe = channel_users("void a(const Ch& ch) {\n    RdmaUse use(ch, \"a\", s);\n    k<<<1, 2, 0, s>>>(ch, x);\n}\n// k<<<1>>>(ch)\n"
                                     "int b() {\n    k<<<f(1), 2, 0, s>>>(\n        x, g(y), ch);\n}\nvoid c() {\n    k<<<1>>>(ch.seq, much);\n}\n");
    CHECK(probe.size() == 2 && probe.count("int b() {") == 1 && !probe.at("int b() {") && probe.at("void a(const Ch& ch) {"));
    if (!std::filesystem::is_directory("src")) { std::printf("no src folder here, launchers not checked\n"); return; }
    size_t users = 0;
    for (const auto& f : std::filesystem::recursive_directory_iterator("src")) {
        const std::string e = f.path().extension().string();
        if (e != ".cu" && e != ".cuh" && e != ".cpp") continue;
        std::ostringstream text;
        text << std::ifstream(f.path()).rdbuf();
        for (const auto& [head, owned] : channel_users(text.str())) {
            ++users;
            if (owned || has(head, "launch_test_rdma_pipe_reduce_wide(")) continue;    // the second one runs in tests/test_kernels.cu only
            if (has(head, "dsa_ag_round(")) continue;                                  // part of launch_rdma_dsa_topk_allgather_packed
            if (has(head, "struct ReduceWideA8 {")) continue;                          // helper of launch_rdma_reduce_scatter_wide_residual / allgather_wide_residual_a8 (both hold RdmaUse)
            std::printf("FAIL %s launches a kernel with the RDMA channel and has no RdmaUse (include/af_rdma_order.h): %s\n", f.path().c_str(), head.c_str());
            ++fails;
        }
    }
    CHECK(users >= 30);
}

int main() {
    every_launcher_has_the_owner();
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
