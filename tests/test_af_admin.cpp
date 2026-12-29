// Host tests of the socket commands: parser, checks against the registry, the queue between socket and scheduler thread, replies.
#include "af_admin.h"
#include "af_knobs.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>

using namespace nc;

static int g_failed = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x); ++g_failed; } } while (0)

static bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

static void test_parse() {
    CHECK(af_is_command("{\"af\":\"knobs\"}\n"));
    CHECK(af_is_command(" { \"af\" : \"knobs\"}"));
    CHECK(!af_is_command("{\"prompt_ids\":[1,2],\"af\":\"knobs\"}"));     // only a line that starts with it
    CHECK(!af_is_command("{\"health\":true}"));
    CHECK(!af_is_command(""));
    CHECK(!af_is_command("{"));
    CHECK(!af_is_command("{\"af"));

    AfCommand c = af_parse_command("{\"af\":\"knobs\",\"set\":{\"AF_X\":1,\"AF_Y\":\"-2\",\"AF_Z\":true},\"seconds\":2.5}\n");
    CHECK(c.error.empty() && c.name == "knobs" && c.has_set && c.set.size() == 3 && c.seconds == 2.5);
    CHECK(c.set[0].first == "AF_X" && c.set[0].second == "1" && c.set[1].second == "-2" && c.set[2].second == "true");
    c = af_parse_command("{\"af\":\"knobs\",\"set\":{}}");
    CHECK(c.error.empty() && c.has_set && c.set.empty());
    c = af_parse_command("{\"af\":\"score\",\"ids\":[1, 2,130999],\"top\":true}");
    CHECK(c.error.empty() && c.ids.size() == 3 && c.ids[2] == 130999 && c.top && !c.gap);
    c = af_parse_command("{\"af\":\"score\",\"ids\":[1,2],\"gap\":true}");
    CHECK(c.error.empty() && !c.top && c.gap);
    c = af_parse_command("{\"af\":\"score\",\"gap\":1,\"top\":true,\"ids\":[1,2]}");
    CHECK(c.error.empty() && c.top && c.gap);
    c = af_parse_command("{\"af\":\"score\",\"ids\":[1,2],\"gap\":false}");
    CHECK(c.error.empty() && !c.top && !c.gap);
    c = af_parse_command("{\"af\":\"score\",\"ids\":[]}");
    CHECK(c.error.empty() && c.ids.empty());
    c = af_parse_command("{\"af\":\"a \\\"b\\\" \\\\ c\"}");
    CHECK(c.error.empty() && c.name == "a \"b\" \\ c");

    for (const char* bad : {"{\"af\":\"score\",\"ids\":[1,]}", "{\"af\":\"score\",\"ids\":[1.5]}", "{\"af\":\"score\",\"ids\":[99999999999]}",
                            "{\"af\":\"score\",\"ids\":[1", "{\"af\":\"knobs\",\"set\":{\"A\":}}", "{\"af\":\"knobs\",\"set\":[1]}",
                            "{\"af\":\"knobs\"", "{\"af\":\"knobs\"} x", "{\"af\":\"knobs\",\"sett\":{}}", "{\"af\":\"drain\",\"seconds\":0}",
                            "{\"af\":\"drain\",\"seconds\":\"soon\"}", "{\"af\":\"drain\",\"seconds\":-1}", "{\"af\":\"knobs", "{\"af\":}"}) {
        if (af_parse_command(bad).error.empty()) { std::printf("FAIL accepted %s\n", bad); ++g_failed; }
    }
    // Every prefix of a valid line is refused and none reads past its end
    const std::string full = "{\"af\":\"knobs\",\"set\":{\"AF_X\":1},\"ids\":[1,-2],\"seconds\":1}";
    for (size_t n = 0; n < full.size(); ++n) CHECK(!af_parse_command(full.substr(0, n)).error.empty());
}

static void test_set() {
    std::vector<AfKnobWire> w;
    CHECK(af_check_set({}, w) == "set is empty");
    CHECK(has(af_check_set({{"AF_NOT_THERE", "1"}}, w), "not a knob"));
    CHECK(has(af_check_set({{"NC_MAX_SLOTS", "1"}}, w), "not a knob"));
    CHECK(has(af_check_set({{"AF_LOG_KNOBS", "0"}}, w), "restart"));
    CHECK(has(af_check_set({{"AF_HEALTH", "7"}}, w), "outside"));
    CHECK(has(af_check_set({{"AF_HEALTH", "x"}}, w), "whole number"));
    CHECK(has(af_check_set({{"AF_HEALTH", ""}}, w), "whole number"));
    CHECK(has(af_check_set({{"AF_HEALTH", "1"}, {"AF_HEALTH", "0"}}, w), "twice"));
    CHECK(af_check_set({{"AF_HEALTH", "1"}}, w).empty() && w.size() == 1 && w[0].value == 1);

    const uint64_t before = af_digest();
    CHECK(!af_apply_set(w.data(), w.size()));     // SAME_BITS: stored prefixes stay valid
    CHECK(af(AF_HEALTH) == 1 && af_digest() != before);
    CHECK(af_check_set({{"AF_HEALTH", "false"}}, w).empty());
    af_apply_set(w.data(), w.size());
    CHECK(af(AF_HEALTH) == 0 && af_digest() == before);
    AfKnobWire bad;
    bad.id = 1 << 20;
    CHECK(!af_apply_set(&bad, 1) && af_digest() == before);

    // Knobs that need buffers from the start. The names belong to other branches, so this part runs only where they exist.
    const int early = af_find("AF_MOE_EARLY"), arena = af_find("AF_SCRATCH_ARENA");
    if (early >= 0 && arena >= 0 && af_get(static_cast<AfKnob>(early)) == 0) {
        const int64_t was = af_get(static_cast<AfKnob>(arena));
        af_set(static_cast<AfKnob>(arena), 1);
        CHECK(has(af_check_set({{"AF_MOE_EARLY", "1"}}, w), "AF_SCRATCH_ARENA=2"));
        CHECK(af_check_set({{"AF_MOE_EARLY", "0"}}, w).empty());
        af_set(static_cast<AfKnob>(arena), 2);
        CHECK(af_check_set({{"AF_MOE_EARLY", "1"}}, w).empty());
        af_set(static_cast<AfKnob>(arena), 0);
        CHECK(af_check_set({{"AF_MOE_EARLY", "1"}}, w).empty());
        af_set(static_cast<AfKnob>(arena), was);
    }
    // A combination that no start accepts is refused here too (AF_RULE in af_knobs.def)
    af_set(AfKnob::AF_SESSION_DISK, 1);
    CHECK(has(af_check_set({{"AF_KV_TXN", "0"}}, w), "needs the fixes") && af(AF_KV_TXN) == 1);
    af_set(AfKnob::AF_SESSION_DISK, 0);
    CHECK(af_check_set({{"AF_KV_TXN", "0"}}, w).empty());
    // Both branches of the registry rule: every RUNTIME knob is accepted with its present value, every other one refused
    for (int i = 0; i < static_cast<int>(AfKnob::COUNT_); ++i) {
        const auto k = static_cast<AfKnob>(i);
        const std::string why = af_check_set({{af_info(k).name, std::to_string(af_get(k))}}, w);
        CHECK(why.empty() == (af_info(k).klass == AfClass::RUNTIME));
    }
}

static void test_queue() {
    AfAdminQueue q;
    int ran = 0;
    std::atomic<bool> stop{false};
    std::thread sched([&] {
        while (!stop) {
            if (q.pending()) q.run([&](AfAdminQueue::Job& j) { ++ran; j.reply = "done " + std::to_string(j.set.size()); });
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
    std::vector<std::thread> clients;
    std::atomic<int> good{0};
    for (int i = 0; i < 8; ++i) clients.emplace_back([&, i] {
        AfAdminQueue::Job j;
        j.set.resize(static_cast<size_t>(i));
        if (q.submit(std::move(j), 10, [] {}) == "done " + std::to_string(i)) ++good;
    });
    for (auto& t : clients) t.join();
    stop = true;
    sched.join();
    CHECK(good == 8 && ran == 8 && !q.pending());

    // Nobody runs it: withdrawn after the time, and a later run does not find it
    int woken = 0;
    CHECK(has(q.submit({}, 0.05, [&] { ++woken; }), "nothing was changed"));
    CHECK(woken == 1 && !q.pending());
    q.run([&](AfAdminQueue::Job&) { ++ran; });
    CHECK(ran == 8);

    // It has begun when the time ends: the caller waits for the result instead of reporting a change that did happen as failed
    std::thread slow([&] {
        while (!q.pending()) std::this_thread::yield();
        q.run([&](AfAdminQueue::Job& j) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); j.reply = "late"; });
    });
    CHECK(q.submit({}, 0.1, [] {}) == "late");
    slow.join();

    // The scheduler ends: who waits gets the answer at once, and so does everybody who comes later
    const auto t0 = std::chrono::steady_clock::now();
    std::thread end([&] {
        while (!q.pending()) std::this_thread::yield();
        q.close("closed");
    });
    CHECK(q.submit({}, 30, [] {}) == "closed" && !q.pending());
    end.join();
    CHECK(q.submit({}, 30, [] {}) == "closed" && !q.pending());
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(20));
}

struct WithDrain {
    bool af_drain(double s) { return s > 1; }
    bool af_wait_idle(double) { return false; }
};
struct WithoutDrain {
    bool af_wait_idle(double) { return true; }
};

static void test_drain_hook() {
    bool refusing = false;
    WithDrain a;
    CHECK(af_try_drain(a, 2, refusing, 0) && refusing);
    CHECK(!af_try_drain(a, 1, refusing, 0) && refusing);
    WithoutDrain b;
    CHECK(af_try_drain(b, 1, refusing, 0) && !refusing);
}

static void test_replies() {
    CHECK(af_json_str("a\"b\\\n") == "\"a\\\"b\\\\\\u000a\"");
    AfScoreSink s;
    s.nll = {1.0f, 2.0f, 0.5f};
    s.top = {4, 5, 6};
    std::string r = af_score_reply(s, 0, 12.5, false);
    const std::string base = "{\"ok\":true,\"digits\":9,\"scored\":3,\"mean_nll\":1.16666667,\"prefill_ms\":12.500,\"nll\":[1,2,0.5]";
    CHECK(r == base + "}\n");
    const float next = std::nextafter(2.0f, 3.0f);
    AfScoreSink close = s;
    close.nll[1] = next;
    const std::string q = af_score_reply(close, 0, 12.5, false);
    CHECK(q != r && has(q, "\"digits\":9") && std::strtof(q.c_str() + q.find("\"nll\":[1,") + 9, nullptr) == next);
    r = af_score_reply(s, 0, 12.5, true);
    CHECK(r == base + ",\"top\":[4,5,6]}\n");
    s.gap = {0, next, 0.125f};
    const std::string gaps = ",\"gap\":[0,2.00000024,0.125]}\n";
    CHECK(af_score_reply(s, 0, 12.5, false) == base + gaps);
    CHECK(af_score_reply(s, 0, 12.5, true) == base + ",\"top\":[4,5,6]" + gaps);
    s.gap[1] = -1;
    CHECK(has(af_score_reply(s, 0, 12.5, false), "\"ok\":false"));
    s.gap[1] = std::numeric_limits<float>::quiet_NaN();
    CHECK(has(af_score_reply(s, 0, 12.5, false), "\"ok\":false"));
    s.gap.pop_back();
    CHECK(has(af_score_reply(s, 0, 12.5, false), "wrong number"));
    s.nll[1] = std::numeric_limits<float>::quiet_NaN();
    r = af_score_reply(s, 2, 12.5, true);
    CHECK(has(r, "\"ok\":false") && has(r, "1 of 3") && has(r, "2 prompt tokens came from a stored prefix"));
}

static void test_progress() {
    af_progress();
    CHECK(af_progress_count() == 0);              // off: not counted
    af_set(AfKnob::AF_HEALTH, 1);
    const int64_t before = af_idle_ms();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(af_idle_ms() >= before + 15);
    af_progress();
    CHECK(af_progress_count() == 1 && af_idle_ms() < 15);
    af_set(AfKnob::AF_HEALTH, 0);
    CHECK(af_epoch() == 0);
    af_set_epoch(3);
    CHECK(af_epoch() == 3);
}

int main() {
    test_parse();
    test_set();
    test_queue();
    test_drain_hook();
    test_replies();
    test_progress();
    std::printf("test_af_admin: %s\n", g_failed ? "FAILED" : "all passed");
    return g_failed ? 1 : 0;
}
