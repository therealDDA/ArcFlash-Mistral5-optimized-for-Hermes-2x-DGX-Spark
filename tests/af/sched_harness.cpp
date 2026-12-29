// Scheduler tests on a toy model (see toy_engine.h and sched.mk).
//
//   sched_harness                 every case, first with its fix switched off, then with it on
//   sched_harness -k name         only cases whose name contains `name`
//   sched_harness --one name      one case in this process, knobs and EMU_STREAMS from the environment
//
// Each case runs in a process of its own. With the fix off the case has to fail in the way the table says. A case that passes with
// the fix off would prove nothing, so that is an error too.
#include "toy_engine.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define private public
#include "nc_engine.h"
#include "af_session_disk.h"
#undef private
#include "af_knobs.h"
#include "af_depth_alloc.h"
#include <fcntl.h>

using namespace nc;

// ---------------------------------------------------------------------------------------------------------------------
// test bench
// ---------------------------------------------------------------------------------------------------------------------
static int g_fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fails; std::printf("  FAIL line %d: %s  ", __LINE__, #c); std::printf(" " __VA_ARGS__); std::printf("\n"); } } while (0)

struct Reply {
    std::vector<int> toks;
    GenerationStats st;
    bool done = false;
    long t_submit = 0, t_first = 0, t_done = 0;  // toy.work
    long s_first = 0;                            // decode steps before the first token
};
struct Ask {
    std::vector<int> prompt;
    int max_tokens = 24;
    bool greedy = false;
    std::vector<ToyImage> images;
    ToyThink think;
    std::vector<int> stop = {2};
    std::vector<int> prediction;
    int suffix = 0;
    std::function<bool()> cancelled;
    int token_us = 0;  // the scheduler takes this much longer for each token of the reply
    std::function<void()> hook;      // runs on the scheduler thread with token number `hook_at` of the reply
    size_t hook_at = 1;
};

struct Bench {
    std::unique_ptr<NemoChonkEngine> e = std::make_unique<NemoChonkEngine>();
    std::atomic<bool> stop{false};
    std::thread sched;
    std::mutex m;
    std::condition_variable cv;
    explicit Bench(int slots, int max_seq = 16384, int max_batch = 4096) {
        RuntimeConfig rt;
        rt.max_slots = slots;
        rt.max_seq_len = max_seq;
        rt.max_batch_tokens = max_batch;
        rt.mtp_steps = 4;
        if (const char* d = getenv("TOY_MODEL_DIR")) rt.model_dir = d;
        e->init(rt);
    }
    void start() { sched = std::thread([this] { cudaSetDevice(0); e->run_concurrent_scheduler(stop); }); }
    ConcurrentRequest request(const Ask& a, std::shared_ptr<Reply> r) {
        ConcurrentRequest q;
        q.prompt_ids = a.prompt;
        q.prediction_ids = a.prediction;
        q.params.max_tokens = a.max_tokens;
        q.params.greedy = a.greedy;
        q.params.temperature = a.greedy ? 0.0f : 1.0f;
        q.params.stop_token_ids = a.stop;
        q.cache_before_suffix = a.suffix;
        q.cancelled = a.cancelled;
        q.think_budget.init(a.think.budget, a.think.open, a.think.close, a.think.inside);
        for (const auto& im : a.images) { ImageInput i; i.height = im.height; i.width = im.width; i.rgb_chw = im.rgb; q.images.push_back(i); }
        q.on_token = [r, us = a.token_us, hook = a.hook, hook_at = a.hook_at](int t) {
            if (r->toks.empty()) { r->t_first = toy.work; r->s_first = toy.fused_steps + toy.eager_steps; }
            r->toks.push_back(t);
            if (hook && r->toks.size() == hook_at) hook();
            if (us) usleep(us);
            return true;
        };
        q.on_done = [this, r](const GenerationStats& s) {
            std::lock_guard<std::mutex> l(m);
            r->st = s; r->t_done = toy.work; r->done = true;
            cv.notify_all();
        };
        return q;
    }
    std::shared_ptr<Reply> submit(const Ask& a) {
        auto r = std::make_shared<Reply>();
        r->t_submit = toy.work;
        e->enqueue_request(request(a, r));
        return r;
    }
    bool wait(const std::vector<std::shared_ptr<Reply>>& rs, double seconds = 60) {
        std::unique_lock<std::mutex> l(m);
        const bool ok = cv.wait_for(l, std::chrono::duration<double>(seconds), [&] { for (auto& r : rs) if (!r->done) return false; return true; });
        if (!ok) {
            std::printf("  HANG: not every request finished within %.0f s\n", seconds);
            std::fflush(stdout);
            std::_Exit(4);
        }
        return ok;
    }
    void finish(bool check_prefixes = true) {
        stop = true;
        { std::lock_guard<std::mutex> l(e->queue_mu_); e->queue_cv_.notify_all(); }
        sched.join();
        cudaSetDevice(0);
        toy_shutdown(*e);
        CHECK(e->kv_pool_.verify_invariants());
        std::vector<uint32_t> refs(e->kv_pool_.page_capacity, 0);
        for (const auto& gp : e->global_prefixes_) for (uint32_t p : gp.pages) ++refs[p];
        for (const auto& sp : e->kv_pool_.slot_pages) for (uint32_t p : sp) ++refs[p];
        CHECK(refs == e->kv_pool_.refcount, "page reference counts do not match their owners");
        if (check_prefixes) CHECK(toy_check_prefixes(*e) == 0, "a stored prefix is wrong");
        CHECK(toy.kv_bad == 0, "%ld KV rows of another position", toy.kv_bad.load());
        CHECK(toy.kv_oob == 0, "%ld KV rows outside the slot's pages", toy.kv_oob.load());
        CHECK(toy.mtp_bad == 0, "%ld wrong drafter rows", toy.mtp_bad.load());
        CHECK(toy.hidden_bad == 0, "%ld drafter starts from another position", toy.hidden_bad.load());
        CHECK(toy.rank_diff == 0, "%ld steps differ between the ranks", toy.rank_diff.load());
    }
    // may_end_early: the pool may run out, so the reply can be a beginning of the right one or an error
    void expect(const Ask& a, const Reply& r, bool may_end_early = false) {
        auto want = toy_oracle(a.prompt, a.max_tokens, a.images, a.think, a.stop);
        if (may_end_early && r.toks.size() < want.size()) want.resize(r.toks.size());
        else CHECK(r.st.error.empty(), "%s", r.st.error.c_str());
        size_t i = 0;
        while (i < want.size() && i < r.toks.size() && want[i] == r.toks[i]) ++i;
        CHECK(want == r.toks, "reply to a prompt of %zu tokens: %zu tokens, expected %zu, first difference at %zu", a.prompt.size(),
              r.toks.size(), want.size(), i);
    }
};

static std::vector<int> text(int seed, int n) {
    std::mt19937 rng(seed);
    std::vector<int> v(n);
    for (int& t : v) t = toy_word(static_cast<int>(rng() % 800));
    return v;
}
static std::vector<int> operator+(std::vector<int> a, const std::vector<int>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }

// ---------------------------------------------------------------------------------------------------------------------
// cases
// ---------------------------------------------------------------------------------------------------------------------
struct Case {
    const char* name;
    const char* off;      // environment that switches the fix off
    const char* env;      // environment of both runs
    const char* defect;   // what the off run shows
    std::function<void()> run;
};
static std::vector<Case>& cases();

// Eight prompts, four slots, everything mixed: the whole scheduler has to give the same text as the sequential model.
static void mixed_load() {
    Bench b(4);
    std::vector<Ask> asks;
    std::mt19937 rng(5);
    const std::vector<int> shared = text(1000, 3000);
    for (int i = 0; i < 16; ++i) {
        Ask a;
        const int kind = i % 4;
        a.prompt = kind == 0 ? text(i, 1 + rng() % 200) : kind == 1 ? shared + text(i, 1 + rng() % 600) : text(i, 300 + rng() % 7000);
        a.max_tokens = 1 + rng() % 90;
        a.greedy = i % 5 == 0;
        asks.push_back(a);
    }
    b.start();
    std::vector<std::shared_ptr<Reply>> rs;
    for (size_t i = 0; i < asks.size(); ++i) {
        rs.push_back(b.submit(asks[i]));
        if (i % 5 == 4) b.wait({rs[i - 2]});
    }
    b.wait(rs);
    b.finish();
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    std::printf("  fused steps %ld, eager steps %ld\n", toy.fused_steps.load(), toy.eager_steps.load());
    CHECK(toy.fused_steps > 0 && toy.eager_steps > 0);
}

// Upstream issue 38: two prompts are prefilled chunk by chunk in turn, and nothing waits between the chunks.
static void issue38() {
    Bench b(4);
    std::vector<Ask> asks(4);
    for (int i = 0; i < 4; ++i) { asks[i].prompt = text(50 + i, 3600 + 700 * i); asks[i].max_tokens = 8; }
    std::vector<std::shared_ptr<Reply>> rs;
    for (auto& a : asks) rs.push_back(b.submit(a));
    b.start();
    b.wait(rs);
    b.finish();
    for (int i = 0; i < 4; ++i) b.expect(asks[i], *rs[i]);
}

// When a whole draft is accepted, the drafter needs one more row. It is queued behind the step, and the next fused step writes its
// first tokens into the same pinned buffer at once.
static void catchup_upload() {
    Bench b(4);
    std::vector<Ask> asks(4);
    for (int i = 0; i < 4; ++i) { asks[i].prompt = text(80 + i, 40 + i); asks[i].max_tokens = 100 + 60 * i; asks[i].stop = {-1}; }
    std::vector<std::shared_ptr<Reply>> rs;
    for (auto& a : asks) rs.push_back(b.submit(a));
    b.start();
    b.wait(rs);
    b.finish();
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
}

// A pool that is too small for the load, without the admission check. Growth fails in the middle, and must leave no trace.
static void tight_pool() {
    Bench b(4);
    std::vector<Ask> asks;
    std::mt19937 rng(9);
    for (int i = 0; i < 12; ++i) {
        Ask a;
        a.prompt = text(200 + i, 200 + rng() % 5000);
        a.max_tokens = 20 + rng() % 400;
        a.greedy = i % 3 == 0;
        a.stop = {-1};
        asks.push_back(a);
    }
    b.start();
    std::vector<std::shared_ptr<Reply>> rs;
    for (size_t i = 0; i < asks.size(); ++i) {
        rs.push_back(b.submit(asks[i]));
        if (i >= 6) b.wait({rs[i - 6]});
    }
    b.wait(rs);
    b.finish();
    int whole = 0;
    for (size_t i = 0; i < asks.size(); ++i) {
        b.expect(asks[i], *rs[i], true);
        whole += static_cast<int>(rs[i]->toks.size()) == asks[i].max_tokens;
    }
    std::printf("  %d of %zu replies are complete\n", whole, asks.size());
    CHECK(whole >= 6);
}

// Replies that outgrow the pool while they are decoded. The lane without a page must not write.
static void decode_without_pages() {
    Bench b(4);
    std::vector<Ask> asks(4);
    for (int i = 0; i < 4; ++i) { asks[i].prompt = text(300 + i, 700); asks[i].max_tokens = 2500; asks[i].stop = {-1}; }
    std::vector<std::shared_ptr<Reply>> rs;
    for (auto& a : asks) rs.push_back(b.submit(a));
    b.start();
    b.wait(rs);
    b.finish();
    int whole = 0;
    for (int i = 0; i < 4; ++i) { b.expect(asks[i], *rs[i], true); whole += rs[i]->toks.size() == 2500; }
    std::printf("  %d of 4 replies are complete\n", whole);
    CHECK(whole >= 1);
}

// The matched prefix owns the whole pool, and the copy of its last page needs one more.
static void restore_evicts_source() {
    Bench b(2);
    Ask first;
    first.prompt = text(400, 3700);
    first.max_tokens = 250;
    first.stop = {-1};
    b.start();
    auto r1 = b.submit(first);
    b.wait({r1});
    for (const auto& gp : b.e->global_prefixes_) if (gp.len > 0) std::printf("  stored: %d tokens, %zu pages\n", gp.len, gp.pages.size());
    std::printf("  %d pages free\n", b.e->kv_pool_.free_page_count());
    Ask next;
    next.prompt = first.prompt + r1->toks + text(401, 20);
    next.max_tokens = 20;
    auto r2 = b.submit(next);
    b.wait({r2});
    b.finish();
    b.expect(first, *r1);
    b.expect(next, *r2);
    std::printf("  %d tokens cached\n", r2->st.cached_tokens);
}

// A prompt that has to wait for pages must not cost the stored prefixes that cannot help it.
static void exhaustion_keeps_prefixes() {
    Bench b(3);
    Ask sys, big, again;
    sys.prompt = text(500, 1000);
    sys.max_tokens = 1;
    Ask hold;                                     // keeps the pages of sys.prompt and most of the pool
    hold.prompt = sys.prompt + text(501, 5000);
    hold.max_tokens = 700;
    hold.stop = {-1};
    big.prompt = text(502, 7000);
    big.max_tokens = 4;
    again.prompt = sys.prompt + text(503, 100);
    again.max_tokens = 4;
    b.start();
    auto r0 = b.submit(sys);
    b.wait({r0});
    auto r1 = b.submit(hold);
    while (r1->t_first == 0) std::this_thread::yield();
    auto r2 = b.submit(big);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    auto r3 = b.submit(again);
    b.wait({r1, r2, r3});
    b.finish();
    b.expect(hold, *r1);
    b.expect(again, *r3);
    CHECK(r3->st.cached_tokens >= 1000, "only %d tokens of a stored prefix were found", r3->st.cached_tokens);
}

// More prompts than the pool can hold at once.
static void over_admission() {
    Bench b(4);
    std::vector<Ask> asks(6);
    for (int i = 0; i < 6; ++i) { asks[i].prompt = text(600 + i, 7000); asks[i].max_tokens = 12; }
    std::vector<std::shared_ptr<Reply>> rs;
    for (auto& a : asks) rs.push_back(b.submit(a));
    b.start();
    b.wait(rs, 20);
    b.finish();
    for (int i = 0; i < 6; ++i) b.expect(asks[i], *rs[i]);
}

// Prompts that can never run end with an error instead of blocking the server.
static void impossible_prompts() {
    Bench b(2);
    Ask window, pool, ok;
    window.prompt = text(700, 16383);
    pool.prompt = text(701, 9000);
    ok.prompt = text(702, 500);
    b.start();
    auto r1 = b.submit(window), r2 = b.submit(pool), r3 = b.submit(ok);
    b.wait({r1, r2, r3}, 20);
    b.finish();
    b.expect(ok, *r3);
    CHECK(r1->toks.empty() && r1->st.error.rfind("context_length_exceeded", 0) == 0, "%s", r1->st.error.c_str());
    CHECK(r2->toks.empty() && r2->st.error.rfind("context_exceeds_pool", 0) == 0, "%s", r2->st.error.c_str());
}

// The user edits the last message: everything up to the last [INST] has to be found again.
static void turn_checkpoint() {
    Bench b(2);
    const std::vector<int> head = text(800, 3000) + std::vector<int>{3};
    Ask a, c;
    a.prompt = head + text(801, 300);
    c.prompt = head + text(802, 280);
    b.start();
    auto r1 = b.submit(a);
    b.wait({r1});
    auto r2 = b.submit(c);
    b.wait({r2});
    b.finish();
    b.expect(a, *r1);
    b.expect(c, *r2);
    CHECK(r2->st.cached_tokens == 3001, "found %d tokens, expected 3001", r2->st.cached_tokens);
}

// A direct answer ends its prompt with two tokens that the next turn does not contain.
static void transient_suffix() {
    Bench b(2);
    const std::vector<int> suffix = {34, 35};
    std::vector<int> hist = text(810, 2000);
    b.start();
    int cached = 0;
    for (int turn = 0; turn < 4; ++turn) {
        Ask a;
        a.prompt = hist + suffix;
        a.suffix = 2;
        a.max_tokens = 30;
        a.stop = {-1};
        auto r = b.submit(a);
        b.wait({r});
        b.expect(a, *r);
        if (turn > 0) CHECK(r->st.cached_tokens == cached, "turn %d found %d tokens, expected %d", turn, r->st.cached_tokens, cached);
        cached = static_cast<int>(hist.size());
        hist = hist + r->toks + text(820 + turn, 150);
    }
    b.finish();
}

// Share the stable text of a direct answer as well as the opening of a
// long user turn. Editing that turn must stop reuse at [INST], earlier than
// the two transient tokens. The whole prompt spans several 512-row chunks.
static void long_direct_turn() {
    Bench b(2, 8192, 512);
    const auto base = text(840, 332) + std::vector<int>{3};
    const auto stable = base + text(841, 1230);
    Ask first, edit, more;
    first.prompt = stable + std::vector<int>{34, 35};
    first.suffix = 2;
    edit.prompt = base + text(842, 201);
    more.prompt = stable + text(843, 60);
    b.start();
    auto r = b.submit(first);
    b.wait({r});
    auto e = b.submit(edit);
    auto m = b.submit(more);
    b.wait({e, m});
    b.finish();
    b.expect(first, *r);
    b.expect(edit, *e);
    b.expect(more, *m);
    CHECK(e->st.cached_tokens == int(base.size()), "edited turn found %d, expected 333", e->st.cached_tokens);
    CHECK(m->st.cached_tokens == int(stable.size()), "follow-up found %d, expected 1563", m->st.cached_tokens);
}

// With a larger per-lane packed limit, two short prompts would normally
// skip a non-page-aligned [INST] stop and go straight to the last row.
static void packed_edited_turn() {
    Bench b(2);
    const auto head = text(844, 304) + std::vector<int>{3};
    Ask first, other, edit;
    first.prompt = head + text(845, 54);
    other.prompt = text(846, 301) + std::vector<int>{3} + text(847, 63);
    edit.prompt = head + text(848, 39);
    auto f = b.submit(first);
    auto o = b.submit(other);
    b.start();
    b.wait({f, o});
    auto e = b.submit(edit);
    b.wait({e});
    b.finish();
    b.expect(first, *f);
    b.expect(other, *o);
    b.expect(edit, *e);
    CHECK(e->st.cached_tokens == int(head.size()), "packed edit found %d, expected 305", e->st.cached_tokens);
}

// Follow-ups have to draft from the first step, whatever the last step of the reply before looked like.
static void stopped_reply_drafts() {
    Bench b(2);
    b.start();
    int followups = 0;
    for (int i = 0; i < 12; ++i) {
        Ask a, c;
        a.prompt = text(900 + i, 100);
        a.max_tokens = 5 + i;
        a.greedy = i % 2 == 0;
        a.stop = {-1};
        auto r = b.submit(a);
        b.wait({r});
        c.prompt = a.prompt + r->toks + text(950 + i, 50);
        c.max_tokens = 40;
        c.stop = {-1};
        auto r2 = b.submit(c);
        b.wait({r2});
        b.expect(a, *r);
        b.expect(c, *r2);
        CHECK(r2->st.cached_tokens >= static_cast<int>(a.prompt.size() + r->toks.size()) - 1, "found %d", r2->st.cached_tokens);
        CHECK(r2->st.mtp_drafted > 0, "the follow-up to a reply of %d tokens did not draft", a.max_tokens);
        ++followups;
    }
    b.finish();
    CHECK(followups == 12);
}

// Two images whose floats differ only in the signs of two odd pixels have the same 64-bit hash.
static void image_hash() {
    Bench b(2);
    ToyImage x;
    x.height = x.width = 56;
    x.rgb.resize(3 * 56 * 56);
    for (size_t i = 0; i < x.rgb.size(); ++i) x.rgb[i] = 0.25f + static_cast<float>(i % 97) / 200.0f;
    ToyImage y = x;
    y.rgb[101] = -y.rgb[101];
    y.rgb[2001] = -y.rgb[2001];
    const std::vector<int> head = text(1000, 300), img(4, TOY_IMG), tail = text(1001, 60);
    Ask a, c;
    a.prompt = c.prompt = head + img + tail;
    a.images = {x};
    c.images = {y};
    b.start();
    auto r1 = b.submit(a);
    b.wait({r1});
    auto r2 = b.submit(c);
    b.wait({r2});
    auto r3 = b.submit(a);
    b.wait({r3});
    b.finish();
    b.expect(a, *r1);
    b.expect(c, *r2);
    b.expect(a, *r3);
    CHECK(r2->st.cached_tokens < 304, "the second image was taken for the first one");
    CHECK(r3->st.cached_tokens >= 304, "a repeated image was not found, %d tokens cached", r3->st.cached_tokens);
}

// A client that leaves during a long prefill.
static void cancel_prefill() {
    Bench b(2);
    Ask a;
    a.prompt = text(1100, 15000);
    const long quit_at = 5000L * toy_blocks();
    a.cancelled = [quit_at] { return toy.prefill_rows.load() > quit_at; };
    b.start();
    auto r1 = b.submit(a);
    b.wait({r1});
    const long done = toy.prefill_rows.load();
    CHECK(done <= 9000L * toy_blocks(), "%ld rows were computed after the client had left at %ld", done / toy_blocks(), quit_at / toy_blocks());
    CHECK(r1->toks.empty());
    a.cancelled = nullptr;
    auto r2 = b.submit(a);
    b.wait({r2});
    b.finish();
    b.expect(a, *r2);
    CHECK(r2->st.cached_tokens >= 4096, "the finished chunks were lost, %d tokens cached", r2->st.cached_tokens);
}

// The thinking budget closes the reasoning in the middle of an accepted draft.
static void think_budget() {
    Bench b(3);
    std::vector<Ask> asks;
    for (int i = 0; i < 12; ++i) {
        Ask a;
        a.prompt = text(1200 + i, 60);
        a.max_tokens = 80;
        a.greedy = i % 2 == 0;
        a.stop = {-1};
        a.think.budget = 6 + i;
        a.think.open = 34;
        a.think.close = 35;
        a.think.inside = true;
        asks.push_back(a);
    }
    std::vector<std::shared_ptr<Reply>> rs;
    b.start();
    for (auto& a : asks) { rs.push_back(b.submit(a)); if (rs.size() % 3 == 0) b.wait(rs); }
    b.wait(rs);
    b.finish();
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
}

// With AF_PREFILL_ORDER a short prompt does not wait for the chunks of a long one in turn.
static void prefill_order() {
    Bench b(4);
    std::vector<Ask> asks(4);
    for (int i = 0; i < 4; ++i) { asks[i].prompt = text(1300 + i, i == 3 ? 1500 : 12000 + 500 * i); asks[i].max_tokens = 4; }
    std::vector<std::shared_ptr<Reply>> rs;
    for (auto& a : asks) rs.push_back(b.submit(a));
    b.start();
    b.wait(rs);
    b.finish();
    for (int i = 0; i < 4; ++i) b.expect(asks[i], *rs[i]);
    const long limit = 1600L * toy_blocks();
    CHECK(rs[3]->t_first <= limit, "the short prompt got its first token after %ld rows of work", rs[3]->t_first / toy_blocks());
    long sum = 0;
    for (int i = 0; i < 3; ++i) sum += rs[i]->t_first / toy_blocks();
    std::printf("  mean rows of work before the first token of a long prompt: %ld\n", sum / 3);
}

// Four replies outgrow the pool. With AF_PARK they take turns and all of them end.
static void park() {
    Bench b(4);
    std::vector<Ask> asks(4);
    for (int i = 0; i < 4; ++i) { asks[i].prompt = text(1400 + i, 700); asks[i].max_tokens = 2500; asks[i].stop = {-1}; }
    asks[1].think = {900, 34, 35, true};
    asks[2].greedy = true;
    std::vector<std::shared_ptr<Reply>> rs;
    for (auto& a : asks) rs.push_back(b.submit(a));
    b.start();
    b.wait(rs);
    b.finish();
    for (int i = 0; i < 4; ++i) {
        b.expect(asks[i], *rs[i]);
        CHECK(rs[i]->st.generated_tokens == static_cast<int>(rs[i]->toks.size()) && rs[i]->st.prompt_tokens == 700);
    }
}

// Submits `late` from another thread when `block` of the first big prefill chunk runs, and holds that block until then.
struct Interrupt {
    std::atomic<bool> hit{false}, sent{false};
    std::thread t;
    Interrupt(Bench& b, int block, std::vector<Ask> late, std::vector<std::shared_ptr<Reply>>& out) {
        toy_on_block = [this, block](int, int, int rows, int at) {
            if (rows <= 2048 || at != block || hit.exchange(true)) return;
            while (!sent) std::this_thread::yield();
        };
        t = std::thread([&b, this, late, &out] {
            while (!hit) std::this_thread::yield();
            for (const auto& a : late) out.push_back(b.submit(a));
            sent = true;
        });
    }
    ~Interrupt() { t.join(); toy_on_block = nullptr; }
};

// A short request arrives while an idle 16K chunk runs.
static void prefill_yield() {
    Bench b(4, 32768, 16384);
    Ask big, small;
    big.prompt = text(1500, 16000);
    big.max_tokens = 30;
    small.prompt = text(1501, 300);
    small.max_tokens = 2;  // the toy has only a few blocks left to put decode steps between
    small.stop = {-1};
    std::vector<std::shared_ptr<Reply>> late;
    b.start();
    std::shared_ptr<Reply> r;
    {
        Interrupt i(b, 3, {small}, late);
        r = b.submit(big);
        i.t.join();
        i.t = std::thread([] {});
        b.wait({r, late[0]});
    }
    b.finish();
    b.expect(big, *r);
    b.expect(small, *late[0]);
    const long waited = late[0]->t_first - late[0]->t_submit;
    std::printf("  first token of the short request after %ld rows x blocks, the whole chunk is %ld\n", waited, 16000L * toy_blocks());
    CHECK(waited <= 16000L * 6 + 300L * toy_blocks());
    CHECK(late[0]->t_done < r->t_first, "the short reply waited for the long prompt");
}

// Several short prompts, packed and single, and long ones arrive while a chunk is paused.
static void prefill_yield_mix() {
    Bench b(6, 32768, 16384);
    Ask big;
    big.prompt = text(1600, 20000);
    big.max_tokens = 60;
    std::vector<Ask> more;
    for (int i = 0; i < 9; ++i) {
        Ask a;
        a.prompt = text(1610 + i, i % 3 == 0 ? 2040 : i % 3 == 1 ? 90 + i : (i == 2 ? 5000 : 200));
        a.max_tokens = 10 + 13 * i;
        a.greedy = i % 2 == 0;
        more.push_back(a);
    }
    std::vector<std::shared_ptr<Reply>> late;
    b.start();
    std::shared_ptr<Reply> r;
    {
        Interrupt i(b, 1, more, late);
        r = b.submit(big);
        i.t.join();
        i.t = std::thread([] {});
        auto all = late;
        all.push_back(r);
        b.wait(all);
    }
    b.finish();
    b.expect(big, *r);
    for (size_t i = 0; i < more.size(); ++i) b.expect(more[i], *late[i]);
}

// The client leaves while its chunk is paused.
static void prefill_yield_cancel() {
    Bench b(4, 32768, 16384);
    Ask big, small;
    big.prompt = text(1700, 12000);
    small.prompt = text(1701, 300);
    small.max_tokens = 60;
    std::atomic<bool> gone{false};
    big.cancelled = [&] { return gone.load(); };
    std::vector<std::shared_ptr<Reply>> late;
    b.start();
    std::shared_ptr<Reply> r;
    {
        Interrupt i(b, 2, {small}, late);
        r = b.submit(big);
        while (!i.hit) std::this_thread::yield();
        gone = true;
        i.t.join();
        i.t = std::thread([] {});
        b.wait({r, late[0]});
    }
    const long rows = toy.prefill_rows;
    big.cancelled = nullptr;
    auto again = b.submit(big);
    b.wait({again});
    b.finish();
    CHECK(r->toks.empty() && rows <= 12000L * 8, "%ld rows x blocks were computed", rows);
    b.expect(small, *late[0]);
    b.expect(big, *again);
}

static std::string admin(Bench& b, const char* rest) { return b.e->af_admin(std::string("{\"af\":") + rest + "}"); }
static bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

// A command waits while a reply runs, and the engine stops. Nobody would run the command any more, so it has to be answered at once.
static void admin_at_stop() {
    Bench b(2);
    Ask a;
    a.prompt = text(1800, 300);
    a.max_tokens = 4000;
    a.stop = {-1};
    b.start();
    auto r = b.submit(a);
    while (r->t_first == 0) std::this_thread::yield();
    const auto t0 = std::chrono::steady_clock::now();
    std::string early, late;
    std::thread t([&] { early = admin(b, "\"clear_prefixes\",\"seconds\":60"); });
    while (!b.e->af_admin_.pending()) std::this_thread::yield();
    b.finish();
    t.join();
    late = admin(b, "\"clear_prefixes\",\"seconds\":60");
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(has(early, "shutting_down") && has(late, "shutting_down"), "%s%s", early.c_str(), late.c_str());
    CHECK(s < 30, "the commands were answered after %.0f s", s);
}

// The pool holds one of two long replies, so one is requeued until the other has ended. A command that waits for an idle engine must not
// come between: the requeued reply has begun.
static void admin_while_parked() {
    Bench b(2);
    std::vector<Ask> asks(2);
    for (int i = 0; i < 2; ++i) { asks[i].prompt = text(1810 + i, 700); asks[i].max_tokens = 2500; asks[i].stop = {-1}; }
    b.start();
    std::vector<std::shared_ptr<Reply>> rs;
    for (auto& a : asks) rs.push_back(b.submit(a));
    while (rs[0]->t_first == 0 || rs[1]->t_first == 0) std::this_thread::yield();
    const std::string said = admin(b, "\"clear_prefixes\",\"seconds\":60");
    { std::lock_guard<std::mutex> l(b.m); CHECK(rs[0]->done && rs[1]->done, "the command ran in the middle of a reply"); }
    b.wait(rs);
    b.finish();
    CHECK(has(said, "\"ok\":true"), "%s", said.c_str());
    for (int i = 0; i < 2; ++i) b.expect(asks[i], *rs[i]);
}

// An idle engine captures graphs one by one. A command goes between two of them.
static void admin_beside_prewarm() {
    Bench b(2);
    std::atomic<int> steps{0};
    toy_on_idle = [&] { std::this_thread::sleep_for(std::chrono::milliseconds(5)); return ++steps < 1000; };
    b.start();
    while (steps < 3) std::this_thread::yield();
    const std::string said = admin(b, "\"clear_prefixes\",\"seconds\":60");
    const int at = steps;
    CHECK(has(said, "\"ok\":true") && at < 200, "%s after %d graphs", said.c_str(), at);
    toy_on_idle = nullptr;
    b.finish();
}

// Short prompts that are scored and one that is not, packed into one prefill step. With TOY_BATCH=128 the longer one is read in two parts, so
// its last rows have to land behind the first ones.
static void score_packed() {
    Bench b(4, 16384, getenv("TOY_BATCH") ? atoi(getenv("TOY_BATCH")) : 4096);
    std::vector<std::string> said(2);
    std::vector<std::thread> ts;
    for (int i = 0; i < 2; ++i) ts.emplace_back([&b, &said, i] {
        std::string ids;
        for (int t : text(1820 + i, 120 + 40 * i)) ids += (ids.empty() ? "" : ",") + std::to_string(t);
        said[static_cast<size_t>(i)] = admin(b, ("\"score\",\"ids\":[" + ids + (i ? "],\"gap\":true" : "]")).c_str());
    });
    Ask a;
    a.prompt = text(1830, 90);
    auto r = b.submit(a);
    while (b.e->pending_requests_.load() < 3) std::this_thread::yield();
    b.start();
    for (auto& t : ts) t.join();
    b.wait({r});
    b.finish();
    b.expect(a, *r);
    for (const auto& s : said) CHECK(has(s, "\"ok\":true"), "%s", s.c_str());
    std::string gaps = ",\"gap\":[0";                                           // the toy gives every row its position
    for (int i = 1; i < 159; ++i) gaps += "," + std::to_string(i);
    CHECK(!has(said[0], "gap") && has(said[1], (gaps + "]}\n").c_str()), "%s\n%s", said[0].c_str(), said[1].c_str());
    CHECK(toy.scored == 119 + 159 && toy.score_bad == 0, "%ld rows, %ld wrong", toy.scored.load(), toy.score_bad.load());
}

// A lane whose reasoning budget is used up writes the closing token alone. The others keep drafting in the same fused step.
static void plain_lanes() {
    Bench b(4);
    std::vector<Ask> asks(8);
    for (int i = 0; i < 8; ++i) {
        asks[i].prompt = text(1840 + i, 60 + i); asks[i].max_tokens = 40; asks[i].stop = {-1};
        if (i % 2) asks[i].think = {6 + i, 34, 35, true};
    }
    std::vector<std::shared_ptr<Reply>> rs;
    for (auto& a : asks) rs.push_back(b.submit(a));
    b.start();
    b.wait(rs);
    b.finish();
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    std::printf("  %ld lanes without a draft in %ld fused steps\n", toy.plain_lanes.load(), toy.fused_steps.load());
    CHECK(toy.plain_lanes > 0);
}

// Eight clients whose lanes the host allocator plans, because greedy lanes stay out of the fused graph (AF_MULTI_MIXED without bit 4) and one of them
// keeps the sampled lanes out, too. The drafter of the toy hits three times in four. The prices of these cases (10 ms for a pass, 1 ms for an expert)
// are chosen to show the trap with it: a draft pays from 0.59 on when all lanes have one and from 0.66 on for a lane alone. So drafts pay all the time,
// but after a few misses nothing can show it any more without the retry. With the 20 and 0.69 ms that max uses a draft of this toy pays from 0.47 on, its
// lanes never stop, and the retry changes nothing. The numbers printed here say nothing about the real model.
// TOY_GREEDY: number of greedy clients.
static void alloc_retry() {
    const char* e = std::getenv("TOY_GREEDY");
    const int greedy = e ? std::atoi(e) : 8;
    Bench b(8);
    std::vector<Ask> asks(8);
    for (int i = 0; i < 8; ++i) { asks[i].prompt = text(1860 + i, 60 + i); asks[i].max_tokens = 400; asks[i].stop = {-1}; asks[i].greedy = i < greedy; }
    std::vector<std::shared_ptr<Reply>> rs;
    for (auto& a : asks) rs.push_back(b.submit(a));
    b.start();
    b.wait(rs);
    b.finish();
    long steps = 0, drafts = 0, hits = 0;
    for (int i = 0; i < 8; ++i) {
        b.expect(asks[i], *rs[i]);
        steps += rs[i]->st.mtp_cycles; drafts += rs[i]->st.mtp_drafted; hits += rs[i]->st.mtp_accepted;
    }
    std::printf("  %ld steps of a lane, %ld drafts, %ld of them hit\n", steps, drafts, hits);
    CHECK(drafts * 4 > steps, "the lanes stopped drafting");
}

// Hard text, and the two places in engine.cu that feed DepthRetry, which the host test of the header does not compile. The drafter never hits
// (TOY_MISS), and half of the clients send a prediction that is right in every other stretch, so some steps copy their draft. The prices are those of
// max, with which such a copy pays. The cycle trace names the draft of every lane in every step, and a DepthRetry of the test's own follows them: a
// draft has to come when it is due and not before.
static void alloc_retry_steps() {
    const int n = 7;                                    // AF_ALLOC_RETRY of the case
    Bench b(8);
    static afcycle::Frame frame;
    b.e->af_cycle_.setup(1, {}, nullptr, &frame, nullptr);
    std::vector<Ask> asks(8);
    for (int i = 0; i < 8; ++i) {
        asks[i].prompt = text(1880 + i, 60 + i); asks[i].max_tokens = 1200; asks[i].stop = {-1}; asks[i].greedy = true;
        if (i % 2) {
            asks[i].prediction = toy_oracle(asks[i].prompt, asks[i].max_tokens, {}, {}, asks[i].stop);
            for (size_t t = 0; t < asks[i].prediction.size(); ++t) if (t / 40 % 2) asks[i].prediction[t] = 50;
        }
    }
    std::vector<std::shared_ptr<Reply>> rs;
    for (auto& a : asks) rs.push_back(b.submit(a));
    b.start();
    b.wait(rs);
    b.finish();
    for (int i = 0; i < 8; ++i) b.expect(asks[i], *rs[i]);
    DepthRetry want[8];
    long steps = 0, tries = 0, copies = 0, early = 0, late = 0;
    for (const auto& s : b.e->af_cycle_.steps_) {       // the slots keep their last content after the flush
        for (int l = 0; l < s.b; ++l) {
            const auto& x = s.lane[l];
            const bool due = want[x.slot].due(n);
            if (x.kind == 'c') { ++copies; continue; }
            want[x.slot].note(n, x.proposed, x.accepted);
            if (s.b < 5) continue;                      // these always get a draft
            ++steps;
            tries += x.kind == 'g';
            early += x.kind == 'g' && !due && x.prior[0] < 0.4f;    // while the others copy, the allocator drafts by itself down to 0.4032
            late  += x.kind == 'z' && due;
        }
    }
    std::printf("  %ld steps of a lane with 5 or more lanes and no copy, %ld drafts, %ld copies, %ld drafts too early, %ld too late\n", steps, tries, copies, early, late);
    CHECK(copies > 200, "nothing to tell a copy from a step without a draft");
    CHECK(early == 0 && late == 0);
    CHECK(tries >= 8 * 8 && tries * 30 < steps, "consistently hard text pays too much, or there is no retry");
}

// With the sequence trunk an idle chunk runs whole, also with AF_PREFILL_YIELD. TOY_SEQ=0: without that trunk.
static void yield_beside_seq() {
    Bench b(2, 32768, 16384);
    const char* seq = std::getenv("TOY_SEQ");
    b.e->seq_trunk_.ready_ = seq == nullptr || std::atoi(seq) != 0;
    b.e->seq_wire_.max_batch = 16384;
    Ask a;
    a.prompt = text(1850, 20000);
    b.start();
    auto r = b.submit(a);
    b.wait({r});
    b.finish();
    b.e->seq_trunk_.ready_ = false;
    b.expect(a, *r);
    CHECK(toy.split_chunks == 0, "%ld groups", toy.split_chunks.load());
}

// Lengths of the chunks an idle engine cuts a prompt into. No chunk may be needed in addition to the ones of the plan without the knob.
static std::vector<int> chunks_of(const std::vector<int>& prompt) {
    Bench b(2, 32768, 4096);
    std::mutex m;
    std::vector<int> len;
    toy_on_block = [&](int, int, int rows, int block) { if (block == 0) { std::lock_guard<std::mutex> l(m); len.push_back(rows); } };
    Ask a;
    a.prompt = prompt;
    a.max_tokens = 1;
    b.start();
    auto r = b.submit(a);
    b.wait({r});
    b.finish();
    toy_on_block = nullptr;
    b.expect(a, *r);
    std::printf("  %zu tokens:", prompt.size());
    for (int n : len) std::printf(" %d", n);
    std::printf("\n");
    return len;
}
static void balanced_chunks() {
    const auto c = chunks_of(text(2100, 4 * 4096 + 33));
    CHECK(c.size() == 5 && *std::min_element(c.begin(), c.end()) >= 3000, "short chunk");
}
// [INST] after 9000 tokens: the prefill stops behind it, and the part in front of it is spread evenly
static void balanced_turn() {
    const auto c = chunks_of(text(2101, 9000) + std::vector<int>{3} + text(2102, 40));
    CHECK(c.size() == 4 && c[0] + c[1] + c[2] == 9001 && *std::min_element(c.begin(), c.begin() + 3) >= 2500, "chunks up to the turn boundary");
}

// ---------------------------------------------------------------------------------------------------------------------
// Several short prompts at once. AF_STRICT_SUMS=1 gives every pass and every decode step its nominal time (7.68 ms per block for 983 rows,
// 40 ms per step), so the number of steps before a reply starts is the same in every run.
// ---------------------------------------------------------------------------------------------------------------------
static std::vector<Ask> shorts(int seed, int n, int max_tokens = 24, int len = 983) {
    std::vector<Ask> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) { v[i].prompt = text(seed + i, len); v[i].max_tokens = max_tokens; v[i].stop = {-1}; }
    return v;
}
static std::vector<std::shared_ptr<Reply>> submit_all(Bench& b, const std::vector<Ask>& asks) {
    std::vector<std::shared_ptr<Reply>> rs;
    for (const auto& a : asks) rs.push_back(b.submit(a));
    return rs;
}
static void print_starts(const char* what, const std::vector<std::shared_ptr<Reply>>& rs) {
    std::printf("  %s, decode steps before each start:", what);
    for (const auto& r : rs) std::printf(" %ld", r->s_first);
    std::printf("\n");
}

// Eight prompts wait when an idle engine looks. All are read before the first reply goes on, or as many as fit into the limit.
static void burst_from_idle() {
    Bench b(8);
    const auto asks = shorts(2200, 8);
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    print_starts("eight prompts", rs);
    const char* e = std::getenv("TOY_HELD");
    const int held = e ? std::atoi(e) : 7;
    for (int i = 0; i < 8; ++i) CHECK((rs[i]->s_first == 0) == (i <= held), "reply %d started after %ld steps", i, rs[i]->s_first);
    CHECK(b.e->af_held_rounds_ == held, "%ld rounds without a decode step", b.e->af_held_rounds_);
}

// Prompts that arrive one after the other while the replies stand still do not belong to the burst, however long the limit is.
static void burst_stream() {
    Bench b(8);
    auto asks = shorts(2210, 8);
    std::vector<std::shared_ptr<Reply>> rs(asks.size());
    for (size_t i = 1; i + 2 < asks.size(); ++i) asks[i].hook = [&b, &rs, &asks, i] { rs[i + 2] = b.submit(asks[i + 2]); };
    for (size_t i = 0; i < 3; ++i) rs[i] = b.submit(asks[i]);
    b.start();
    for (size_t i = 0; i < asks.size(); ++i) b.wait({rs[i]});
    b.finish();
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    print_starts("three prompts and five late ones", rs);
    CHECK(rs[2]->s_first == 0 && rs[3]->s_first > 0 && rs[7]->s_first > rs[3]->s_first);
    CHECK(b.e->af_held_rounds_ == 2, "%ld rounds without a decode step", b.e->af_held_rounds_);
}

// A reply runs when the prompts arrive: it never stands still.
static void burst_beside_reply() {
    Bench b(8);
    Ask old;
    old.prompt = text(2220, 300);
    old.max_tokens = 400;
    old.stop = {-1};
    const auto asks = shorts(2221, 5);
    std::vector<std::shared_ptr<Reply>> rs;
    old.hook = [&] { rs = submit_all(b, asks); };
    old.hook_at = 5;
    b.start();
    auto r0 = b.submit(old);
    b.wait({r0});
    b.wait(rs);
    b.finish();
    b.expect(old, *r0);
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    print_starts("five prompts beside a reply", rs);
    CHECK(b.e->af_held_rounds_ == 0, "%ld rounds without a decode step", b.e->af_held_rounds_);
    for (size_t i = 1; i < rs.size(); ++i) CHECK(rs[i]->s_first > rs[i - 1]->s_first, "no step between two starts");
}

// AF_PF_SHORT_SHARE: the prompts beside the reply take fewer steps each, and at least one, so the reply goes on.
static void short_share() {
    Bench b(8);
    Ask old;
    old.prompt = text(2300, 300);
    old.max_tokens = 400;
    old.stop = {-1};
    const auto asks = shorts(2301, 5);
    std::vector<std::shared_ptr<Reply>> rs;
    old.hook = [&] { rs = submit_all(b, asks); };
    old.hook_at = 5;
    b.start();
    auto r0 = b.submit(old);
    b.wait({r0});
    b.wait(rs);
    b.finish();
    b.expect(old, *r0);
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    print_starts("five prompts beside a reply", rs);
    const long most = std::atol(std::getenv("TOY_STEPS"));
    for (size_t i = 1; i < rs.size(); ++i) {
        const long d = rs[i]->s_first - rs[i - 1]->s_first;
        CHECK(d >= 1 && d <= most, "%ld steps for a prompt", d);
    }
}

// A long prompt beside two replies takes the same number of steps with and without the larger share, its last rows included. The cases
// share_long_off and share_long_on run it both ways (a second engine in one process would find the toy's old state).
static void share_long_prompt() {
    Bench b(4);
    auto olds = shorts(2310, 2, 1500, 100);
    Ask big;
    big.prompt = text(2312, 15000);
    big.max_tokens = 2;
    std::shared_ptr<Reply> r;
    long at = 0;
    olds[1].hook = [&] { at = toy.fused_steps + toy.eager_steps; r = b.submit(big); };
    olds[1].hook_at = 5;
    const auto rs = submit_all(b, olds);
    b.start();
    b.wait(rs);
    b.wait({r});
    b.finish();
    for (int i = 0; i < 2; ++i) b.expect(olds[i], *rs[i]);
    b.expect(big, *r);
    CHECK(r->t_first < rs[0]->t_done && r->t_first < rs[1]->t_done, "the replies ended too early");
    CHECK(r->s_first - at == std::atol(std::getenv("TOY_STEPS")), "%ld steps", r->s_first - at);
    CHECK(b.e->af_short_rounds_ == 0, "%ld rounds with the larger share", b.e->af_short_rounds_);
}

// The pool has room for two of three prompts that were admitted together. While the third one waits for pages the share stays as it was, and
// it is larger only while the second and later the third prompt are read.
static void share_no_pages() {
    Bench b(4);
    auto asks = shorts(2320, 3, 250, 769);      // four pages each, their replies included
    asks[2].prompt = text(2323, 2000);
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    print_starts("two prompts and one without pages", rs);
    CHECK(rs[2]->s_first - rs[1]->s_first >= 20, "there was room for all three");
    CHECK(b.e->af_short_rounds_ > 0 && b.e->af_short_rounds_ <= 12, "%ld rounds with the larger share", b.e->af_short_rounds_);
}

// Two bursts while a long prompt is read, so the engine is never empty. The replies of the first one get one or two steps, which is less
// than the time they stood still, so the second burst has to do without.
static void burst_again() {
    Bench b(8);
    Ask big;
    big.prompt = text(2230, 15900);
    big.max_tokens = 4;
    const auto one = shorts(2231, 4, 2), two = shorts(2241, 3, 2);
    std::vector<std::shared_ptr<Reply>> r1, r2;
    std::atomic<bool> hit{false}, sent{false};
    toy_on_block = [&](int, int pos, int rows, int block) {
        if (rows <= 2048 || pos < 8192 || block != 1 || hit.exchange(true)) return;
        while (!sent) std::this_thread::yield();
    };
    r1 = submit_all(b, one);
    auto r = b.submit(big);
    b.start();
    while (!hit) std::this_thread::yield();
    const long first = b.e->af_held_rounds_;
    { std::lock_guard<std::mutex> l(b.m); for (const auto& x : r1) CHECK(x->done, "the first burst should be over"); }
    r2 = submit_all(b, two);
    sent = true;
    b.wait({r});
    b.wait(r1);
    b.wait(r2);
    b.finish();
    toy_on_block = nullptr;
    b.expect(big, *r);
    for (size_t i = 0; i < one.size(); ++i) b.expect(one[i], *r1[i]);
    for (size_t i = 0; i < two.size(); ++i) b.expect(two[i], *r2[i]);
    print_starts("first burst", r1);
    print_starts("second burst", r2);
    CHECK(first == 3 && b.e->af_held_rounds_ == 3, "%ld and %ld rounds without a decode step", first, b.e->af_held_rounds_ - first);
}

// Two bursts with an idle engine in between. The replies of the first one get only a few steps, but nobody is left to whom the engine
// owes decode time, so the second burst is read at once as well.
static void burst_after_idle() {
    Bench b(8);
    const auto one = shorts(2280, 4, 2), two = shorts(2290, 4, 2);
    const auto r1 = submit_all(b, one);
    b.start();
    b.wait(r1);
    for (bool idle = false; !idle; usleep(1000)) { std::lock_guard<std::mutex> l(b.e->queue_mu_); idle = b.e->active_sessions_ == 0; }
    usleep(100000);  // the scheduler waits for requests now
    const long first = b.e->af_held_rounds_;
    std::atomic<bool> hit{false}, sent{false};
    toy_on_block = [&](int, int, int, int) { if (!hit.exchange(true)) while (!sent) std::this_thread::yield(); };
    const auto r2 = submit_all(b, two);
    sent = true;
    b.wait(r2);
    b.finish();
    toy_on_block = nullptr;
    for (size_t i = 0; i < one.size(); ++i) { b.expect(one[i], *r1[i]); b.expect(two[i], *r2[i]); }
    print_starts("first burst", r1);
    print_starts("second burst", r2);
    CHECK(first == 3 && b.e->af_held_rounds_ - first == 3, "%ld and %ld rounds without a decode step", first, b.e->af_held_rounds_ - first);
}

// The clock instead of nominal times. Every prompt has a turn boundary and takes two passes of at least 0.1 s each, 0.24 s in all, far more than
// the estimate before the first measurement and also more than the time of one pass. The limit has room for one prompt, not for two.
static void burst_limit_clock() {
    Bench b(8);
    toy_slow_us = 5000;
    toy_on_block = [](int, int, int, int block) { if (block == 0) usleep(100000); };
    std::vector<Ask> asks(6);
    for (int i = 0; i < 6; ++i) { asks[i].prompt = text(2500 + i, 699) + std::vector<int>{3} + text(2510 + i, 283); asks[i].max_tokens = 4; asks[i].stop = {-1}; }
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    toy_on_block = nullptr;
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    print_starts("six prompts of two passes", rs);
    int held = -1;
    for (const auto& r : rs) held += r->s_first == 0;
    CHECK(held <= 1, "the first reply stood still for %d prompts", held);
}

// The engine is told to stop while the replies stand still.
static void burst_stop() {
    Bench b(8);
    auto asks = shorts(2520, 6);
    asks[2].hook = [&b] { b.stop = true; };
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait({rs[0], rs[1], rs[2]}, 20);
    b.finish();
    CHECK(b.e->af_held_rounds_ == 2, "%ld rounds without a decode step", b.e->af_held_rounds_);
    for (int i = 0; i < 6; ++i) CHECK(rs[i]->done && rs[i]->toks.size() == (i < 3 ? 1u : 0u), "request %d", i);
}

// A prompt with a picture arrives in the middle of a burst, and short prompts arrive while a long chunk is paused.
static void burst_picture() {
    Bench b(6);
    auto asks = shorts(2530, 5, 60);
    ToyImage x;
    x.height = x.width = 56;
    x.rgb.resize(3 * 56 * 56);
    for (size_t i = 0; i < x.rgb.size(); ++i) x.rgb[i] = 0.25f + static_cast<float>(i % 89) / 200.0f;
    asks[2].prompt = text(2540, 500) + std::vector<int>(4, TOY_IMG) + text(2541, 60);
    asks[2].images = {x};
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    print_starts("five prompts, the third one with a picture", rs);
    CHECK(rs[4]->s_first == 0);
}

// The pool has room for two of three prompts. The third one waits for pages, and the replies go on. When one of them has ended there is room,
// and then the other one stands still for the two chunks of the third prompt. Held back all the time it would be hundreds of rounds.
static void burst_no_pages() {
    Bench b(4);
    auto asks = shorts(2250, 3, 30);
    asks[2].prompt = text(2253, 2000);
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    print_starts("two prompts and one without pages", rs);
    CHECK(rs[1]->s_first == 0 && rs[2]->s_first >= 8);
    CHECK(b.e->af_held_rounds_ <= 3, "%ld rounds without a decode step", b.e->af_held_rounds_);
}

// The clients of the last two prompts leave when the first reply starts.
static void burst_leaves() {
    Bench b(8);
    auto asks = shorts(2260, 4);
    std::atomic<bool> gone{false};
    asks[0].hook = [&] { gone = true; };
    asks[2].cancelled = asks[3].cancelled = [&] { return gone.load(); };
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    b.expect(asks[0], *rs[0]);
    b.expect(asks[1], *rs[1]);
    CHECK(rs[1]->s_first == 0 && rs[2]->toks.empty() && rs[3]->toks.empty() && rs[2]->st.error == "cancelled");
    CHECK(b.e->af_held_rounds_ == 1, "%ld rounds without a decode step", b.e->af_held_rounds_);
}

// The chunks of single prompts in the order in which they start: "prompt:first row+rows"
struct Chunks {
    std::mutex m;
    std::string order;
    std::map<int, char> name;  // slot
    Chunks() {
        toy_on_block = [this](int slot, int pos, int rows, int block) {
            if (block != 0) return;
            std::lock_guard<std::mutex> l(m);
            const char c = name.emplace(slot, static_cast<char>('A' + name.size())).first->second;
            order += (order.empty() ? "" : " ") + std::string(1, c) + ":" + std::to_string(pos) + "+" + std::to_string(rows);
        };
    }
    ~Chunks() { toy_on_block = nullptr; }
};

// A long prompt has waited so long that AF_PREFILL_ORDER puts it in front of everything (1,500 tokens per second of waiting). A short prompt
// beside it runs after the chunk that is under way: the larger share is there for the short one, not for the rest of the long one.
static void share_behind_long() {
    Chunks c;
    Bench b(4);
    auto olds = shorts(2330, 2, 400, 100);
    Ask big, small;
    big.prompt = text(2332, 9000);
    small.prompt = text(2333, 983);
    big.max_tokens = small.max_tokens = 4;
    std::shared_ptr<Reply> r1, r2;
    size_t at = 0;
    olds[0].hook = [&] { r1 = b.submit(big); };
    olds[0].hook_at = 5;
    olds[1].hook = [&] {
        usleep(6000000);  // worth 9,000 tokens
        std::lock_guard<std::mutex> l(c.m);
        at = c.order.size();
        r2 = b.submit(small);
    };
    olds[1].hook_at = 20;
    const auto rs = submit_all(b, olds);
    b.start();
    b.wait(rs);
    b.wait({r1, r2});
    b.finish();
    for (int i = 0; i < 2; ++i) b.expect(olds[i], *rs[i]);
    b.expect(big, *r1);
    b.expect(small, *r2);
    std::string late = c.order.substr(at);
    std::printf("  chunks before it: %s, then:%s\n", c.order.substr(0, at).c_str(), late.c_str());
    const size_t first = late.find("+983");
    CHECK(at > 0 && first != std::string::npos && std::count(late.begin(), late.begin() + first, '+') <= 1);
    CHECK(std::count(late.begin(), late.end(), '+') >= 4, "the long prompt was too far");
}

// Short prompts in two of four slots, a new one for each that has started. The long prompt in the third slot still gets its turns.
static void share_stream() {
    Chunks c;
    Bench b(4);
    auto old = shorts(2340, 1, 3000, 100)[0];
    Ask big;
    big.prompt = text(2341, 5000);
    big.max_tokens = 4;
    auto asks = shorts(2342, 30, 1, 600);
    std::shared_ptr<Reply> r;
    std::vector<std::shared_ptr<Reply>> rs(asks.size());
    for (size_t i = 0; i + 2 < asks.size(); ++i) asks[i].hook = [&b, &rs, &asks, i] { rs[i + 2] = b.submit(asks[i + 2]); };
    old.hook = [&] { r = b.submit(big); rs[0] = b.submit(asks[0]); rs[1] = b.submit(asks[1]); };
    old.hook_at = 5;
    b.start();
    auto r0 = b.submit(old);
    b.wait({r0});
    b.wait({r});
    b.wait(rs);
    b.finish();
    b.expect(old, *r0);
    b.expect(big, *r);
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    int chunks = 0, between = 0, most = 0;
    for (size_t p = c.order.find('+', c.order.find("+600") + 1); p != std::string::npos; p = c.order.find('+', p + 1)) {
        if (c.order.compare(p, 4, "+600") == 0) { ++between; continue; }
        if (chunks++ > 0) most = std::max(most, between);
        between = 0;
    }
    std::printf("  %d chunks of the long prompt, up to %d short prompts between two of them\n", chunks, most);
    CHECK(r->t_first < r0->t_done && chunks >= 2 && most >= 1 && most <= 8, "%s", c.order.c_str());
}

// Two direct answers beside a reply. The first prompt is complete but for its last two tokens when the second one would get its turn.
static void tail_direct() {
    Chunks c;
    Bench b(4);
    Ask old;
    old.prompt = text(2400, 300);
    old.max_tokens = 300;
    old.stop = {-1};
    auto asks = shorts(2401, 2);
    for (auto& a : asks) a.suffix = 2;
    std::vector<std::shared_ptr<Reply>> rs;
    old.hook = [&] { rs = submit_all(b, asks); };
    old.hook_at = 5;
    b.start();
    auto r0 = b.submit(old);
    b.wait({r0});
    b.wait(rs);
    b.finish();
    b.expect(old, *r0);
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    print_starts("two direct answers beside a reply", rs);
    CHECK(c.order == "A:0+300 B:0+981 B:981+2 C:0+981 C:981+2", "%s", c.order.c_str());
}

// Four prompts with a system prompt of 700 tokens on an idle engine: the first client does not wait for the first parts of all others.
static void tail_turn() {
    Chunks c;
    Bench b(4);
    std::vector<Ask> asks(4);
    for (int i = 0; i < 4; ++i) { asks[i].prompt = text(2410 + i, 699) + std::vector<int>{3} + text(2420 + i, 283); asks[i].max_tokens = 4; asks[i].stop = {-1}; }
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    CHECK(c.order.rfind("A:0+700 A:700+283 B:0+700 B:700+283 ", 0) == 0, "%s", c.order.c_str());
}

// A long prompt that is cut at a turn does not get a second chunk for it: without the cut the chunk would not have finished it either.
static void tail_long() {
    Chunks c;
    Bench b(4);
    std::vector<Ask> asks(2);
    asks[0].prompt = text(2430, 3999) + std::vector<int>{3} + text(2431, 5000);
    asks[1].prompt = text(2432, 983);
    for (auto& a : asks) a.max_tokens = 4;
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    CHECK(c.order.rfind("A:0+4000 B:0+983 ", 0) == 0, "%s", c.order.c_str());
}

// Eight direct answers to 200 tokens. With AF_TURN_CKPT_MIN=257 they are packed as in the original engine, two at a time (512 rows).
static void direct_packed() {
    Chunks c;
    Bench b(8);
    auto asks = shorts(2440, 8, 24, 200);
    for (auto& a : asks) a.suffix = 2;
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    CHECK(c.order.empty(), "single prompts: %s", c.order.c_str());
}

// Prompts for the packed path, single ones, one of two cursor chunks and a long one. The long one is not read while the replies stand still:
// its chunks have the size of the cursor beside replies, not the one of an idle engine.
static void burst_sizes() {
    Bench b(8);
    std::vector<Ask> asks;
    for (int n : {983, 90, 1500, 200, 600, 120, 2040, 9000}) {
        Ask a;
        a.prompt = text(2270 + n, n);
        a.max_tokens = n == 983 ? 400 : 40;  // the first reply runs until the long prompt is done
        a.stop = {-1};
        asks.push_back(a);
    }
    std::atomic<int> widest{0};
    toy_on_block = [&](int, int, int rows, int) { if (rows > widest) widest = rows; };
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    toy_on_block = nullptr;
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    print_starts("eight prompts of different lengths", rs);
    // The toy counts a packed prefill as one step
    for (int i = 0; i < 7; ++i) CHECK(rs[i]->s_first == 1);
    CHECK(rs[7]->s_first > 1 && widest == 2040, "a chunk of %d rows", widest.load());
}

// One row of one request is hit by a NaN. That request ends with an error, its neighbours do not notice, nothing damaged stays stored
// (toy_check_prefixes() in finish()), and the same request runs again afterwards.
struct Nan { Ask ask; size_t good; bool fails = true; };  // `good`: tokens of the right reply that still come out
static void run_nan(Bench& b, const std::vector<Ask>& beside, const Nan& hit, std::function<bool(int, int)> where) {
    toy_on_nan = std::move(where);
    std::vector<std::shared_ptr<Reply>> rs;
    for (const Ask& a : beside) rs.push_back(b.submit(a));
    auto bad = b.submit(hit.ask);
    if (!b.sched.joinable()) b.start();  // the first group arrives at once
    rs.push_back(bad);
    b.wait(rs);
    for (size_t i = 0; i < beside.size(); ++i) b.expect(beside[i], *rs[i]);
    auto want = toy_oracle(hit.ask.prompt, hit.ask.max_tokens, {}, {}, hit.ask.stop);
    CHECK(hit.good <= want.size());
    want.resize(hit.good);
    CHECK(bad->toks == want, "%zu tokens, expected %zu", bad->toks.size(), want.size());
    CHECK((bad->st.error.rfind("numeric_fault", 0) == 0) == hit.fails, "error '%s'", bad->st.error.c_str());
    toy_on_nan = nullptr;
    auto again = b.submit(hit.ask);  // the damage was in the memory, not in the text
    b.wait({again});
    b.expect(hit.ask, *again);
    if (hit.fails) CHECK(again->st.cached_tokens == 0, "%d tokens of a damaged request were still stored", again->st.cached_tokens);
}
static Ask nan_ask(int seed, int len, int max_tokens, bool greedy = false) {
    Ask a;
    a.prompt = text(seed, len);
    a.max_tokens = max_tokens;
    a.greedy = greedy;
    a.stop = {-1};
    return a;
}
static std::function<bool(int, int)> row_at(int tok, size_t pos) {
    return [=](int t, int p) { return t == tok && p == static_cast<int>(pos); };
}
// The row that reads token `i` of the reply
static std::function<bool(int, int)> reply_row(const Ask& a, size_t i) {
    return row_at(toy_oracle(a.prompt, a.max_tokens, {}, {}, a.stop)[i], a.prompt.size() + i);
}
// In a decode step: beside three other lanes, alone, and in a step with greedy lanes only, which has a verifier of its own
static void nan_decode() {
    Bench b(4);
    for (int i = 0; i < 3; ++i) {
        const bool greedy = i == 2;
        std::vector<Ask> beside;
        for (int n = 0; n < 3 && i != 1; ++n) beside.push_back(nan_ask(2310 + 10 * i + n, 70 + 140 * n, 80, greedy));
        const Ask a = nan_ask(2300 + i, 300 + i, 60, greedy);
        run_nan(b, beside, {a, 21u + i}, reply_row(a, 20 + i));
    }
    b.finish();
    std::printf("  fused steps %ld, eager steps %ld\n", toy.fused_steps.load(), toy.eager_steps.load());
    const char* multi = std::getenv("NC_FLASH_V7_FUSED_MULTI");
    CHECK((toy.fused_steps > 0) == (multi == nullptr) && toy.eager_steps > 0);
}
// The row behind the first token: a short prompt in a packed batch, and the last chunk of a long prompt
static void nan_first_token() {
    Bench b(4);
    const Ask s = nan_ask(2400, 90, 20), l = nan_ask(2401, 5000, 20);
    run_nan(b, {nan_ask(2410, 100, 30), nan_ask(2411, 60, 30)}, {s, 0}, row_at(s.prompt.back(), s.prompt.size() - 1));
    run_nan(b, {nan_ask(2412, 100, 30), nan_ask(2413, 60, 30)}, {l, 0}, row_at(l.prompt.back(), l.prompt.size() - 1));
    b.finish();
}
// Rows that do no harm to the reply: the row of a draft that is rejected, and the last row of a complete reply, which is committed when
// the last token was a draft. It must not get into the stored prefix.
static void nan_harmless() {
    Bench b(4);
    int rejected = 0;
    for (int i = 0; i < 6; ++i) {
        const Ask a = nan_ask(2500 + i, 120 + i, 40), c = nan_ask(2520 + i, 130 + i, 40);
        const auto want = toy_oracle(a.prompt, a.max_tokens, {}, {}, a.stop);
        size_t j = 10;
        while (j + 1 < want.size() && want[j + 1] == toy_guess(want[j])) ++j;
        if (j + 1 < want.size()) {
            ++rejected;
            run_nan(b, {nan_ask(2540 + i, 80, 40)}, {a, 40, false}, row_at(toy_guess(want[j]), a.prompt.size() + j + 1));
        }
        run_nan(b, {}, {c, 40, false}, reply_row(c, 39));
    }
    CHECK(rejected > 2);
    b.finish();
}
// One of eight prompts that wait for an idle engine is hit while the replies of the burst stand still. The others start as if it were whole.
static void nan_burst() {
    Bench b(8);
    for (int len : {90, 983}) {
        std::vector<Ask> beside;
        for (int n = 0; n < 7; ++n) beside.push_back(nan_ask(2600 + len + n, len + 10 * n, 24));
        const Ask a = nan_ask(2590 + len, len, 24);
        const long held = b.e->af_held_rounds_;
        run_nan(b, beside, {a, 0}, row_at(a.prompt.back(), a.prompt.size() - 1));
        std::printf("  prompts of %d tokens, %ld rounds without a decode step\n", len, b.e->af_held_rounds_ - held);
        if (len > 256) CHECK(b.e->af_held_rounds_ > held, "nothing was held");
    }
    b.finish();
}

#include "sched_pack.h"
#include "sched_session.h"

static std::vector<Case>& cases() {
    static std::vector<Case> c = {
        {"mixed_load", nullptr, "", "", mixed_load},
        {"issue38_token_upload", "AF_ORDERED_UPLOAD=0", "", "a prompt is computed from another prompt's tokens", issue38},
        {"catchup_upload", "AF_ORDERED_UPLOAD=0", "", "the drafter caches the tokens of the next step", catchup_upload},
        {"tight_pool", "AF_KV_TXN=0 AF_COW_STRICT=0", "NC_KV_POOL_PAGES=40 AF_ADMIT_PAGES=0", "stale page table entries, writes without a page", tight_pool},
        {"decode_without_pages", "AF_KV_TXN=0 AF_COW_STRICT=0", "NC_KV_POOL_PAGES=24 AF_ADMIT_PAGES=0", "a lane without a page decodes", decode_without_pages},
        {"restore_evicts_source", "AF_KV_TXN=0 AF_COW_STRICT=0 AF_ADMIT_PAGES=0", "NC_KV_POOL_PAGES=16", "the restored prefix is evicted while it is restored", restore_evicts_source},
        {"exhaustion_keeps_prefixes", "AF_KV_TXN=0 AF_COW_STRICT=0 AF_ADMIT_PAGES=0", "NC_KV_POOL_PAGES=32 AF_ADMIT_BYPASS=2", "every stored prefix is evicted for nothing", exhaustion_keeps_prefixes},
        {"over_admission", "AF_ADMIT_PAGES=0 AF_KV_TXN=0 AF_COW_STRICT=0", "NC_KV_POOL_PAGES=64", "half prefilled prompts block each other for ever", over_admission},
        {"impossible_prompts", "AF_ADMIT_PAGES=0 AF_KV_TXN=0", "NC_KV_POOL_PAGES=30", "a prompt that can never run blocks the server", impossible_prompts},
        {"turn_checkpoint", "AF_TURN_CKPT=0", "", "nothing is stored at the last [INST]", turn_checkpoint},
        {"turn_exact_long", "AF_TURN_EXACT=0", "AF_TURN_EXACT=1", "a long direct answer omits its earlier turn checkpoint", long_direct_turn},
        {"turn_exact_pack", "AF_TURN_EXACT=0", "AF_TURN_EXACT=1 NC_PACKED_MAX_LANE_LEN=512", "packing skips a turn checkpoint", packed_edited_turn},
        {"transient_suffix", "AF_TURN_CKPT=0", "", "every stored prefix contains the transient tokens", transient_suffix},
        {"stopped_reply_drafts", "AF_STOP_CATCHUP=0", "", "the turn after a reply runs without the drafter", stopped_reply_drafts},
        {"image_hash", "AF_IMG_SHA=0", "", "a prompt gets the cached state of another image", image_hash},
        {"cancel_prefill", "AF_CANCEL_PROBE=0", "", "the prompt of a client that has left is computed to its end", cancel_prefill},
        {"think_budget", "AF_THINK_COMMIT_FIX=0", "", "tokens that were never sent stay in the context", think_budget},
        {"mixed_load_all_on", nullptr, "AF_PREFILL_YIELD=3 AF_PREFILL_ORDER=1 AF_PARK=1 AF_ADMIT_BYPASS=2 AF_ADMIT_OUT=16 NC_KV_POOL_PAGES=80", "", mixed_load},
        {"park", "AF_PARK=0", "AF_PARK=1 AF_ADMIT_OUT=64 NC_KV_POOL_PAGES=24", "replies are cut off when the pool runs out", park},
        {"prefill_yield", "AF_PREFILL_YIELD=0", "AF_PREFILL_YIELD=2", "a short request waits for a whole 16K chunk", prefill_yield},
        {"prefill_yield_mix", nullptr, "AF_PREFILL_YIELD=1", "", prefill_yield_mix},
        {"prefill_yield_cancel", nullptr, "AF_PREFILL_YIELD=2", "", prefill_yield_cancel},
        {"prefill_order", "AF_PREFILL_ORDER=0", "AF_PREFILL_ORDER=1", "", prefill_order},
        {"yield_beside_seq", "TOY_SEQ=0", "AF_PREFILL_YIELD=2", "the chunk is cut", yield_beside_seq},
        {"balanced_chunks", "AF_BALANCED_CHUNKS=0", "AF_BALANCED_CHUNKS=1", "a full chunk is followed by a short one", balanced_chunks},
        {"balanced_beside_cursor", "AF_BALANCED_CHUNKS=0", "AF_BALANCED_CHUNKS=1 AF_PF_CURSOR_TP2=1", "a full chunk is followed by a short one", balanced_chunks},
        {"balanced_turn", "AF_BALANCED_CHUNKS=0", "AF_BALANCED_CHUNKS=1", "a short chunk in front of the turn boundary", balanced_turn},
        {"balanced_turn_cursor", "AF_BALANCED_CHUNKS=0", "AF_BALANCED_CHUNKS=1 AF_PF_CURSOR_TP2=1", "a short chunk in front of the turn boundary", balanced_turn},
        {"plain_lanes", "AF_MULTI_K0=0", "AF_MULTI_K0=1", "one lane without a draft sends the batch to the eager path", plain_lanes},
#define RETRY "TOY_SURVIVAL=1 AF_ALLOC_TP2_CAL=1 AF_ALLOC_DENSE_US=10000 AF_ALLOC_EXP_US=1000 AF_ALLOC_RETRY=7"
        {"alloc_retry", "AF_ALLOC_RETRY=0", RETRY, "greedy lanes stop drafting for the rest of their replies", alloc_retry},
        {"alloc_retry_one_greedy", "AF_ALLOC_RETRY=0", RETRY " TOY_GREEDY=1 AF_MULTI_B8_TP2=1 AF_MULTI_MIXED=3 AF_MULTI_K0=1", "one greedy client makes seven sampled ones stop, too", alloc_retry},
        {"alloc_retry_steps", "AF_ALLOC_RETRY=0", RETRY " TOY_MISS=1 AF_ALLOC_DENSE_US=20000 AF_ALLOC_EXP_US=690", "no lane ever tries again", alloc_retry_steps},
#undef RETRY
#define HOLD "AF_STRICT_SUMS=1 AF_PF_BURST_HOLD_MS="
        {"burst_from_idle", "AF_PF_BURST_HOLD_MS=0", HOLD "4000", "the first reply runs and every other prompt waits for it slice by slice", burst_from_idle},
        {"burst_from_idle_v2", "AF_PF_BURST_HOLD_MS=0", HOLD "4000 AF_PF_CURSOR_TP2=1", "the same with the other cursor", burst_from_idle},
        {"burst_limit", "AF_PF_BURST_HOLD_MS=4000", HOLD "200 TOY_HELD=3", "the replies stand still for longer than 200 ms", burst_from_idle},
        {"burst_limit_small", "AF_PF_BURST_HOLD_MS=200", HOLD "50 TOY_HELD=0", "a limit below the time of one prompt holds nothing", burst_from_idle},
        {"burst_stream", nullptr, HOLD "60000", "", burst_stream},
        {"burst_beside_reply", nullptr, HOLD "4000", "", burst_beside_reply},
        {"burst_again", nullptr, HOLD "4000", "", burst_again},
        {"burst_after_idle", nullptr, HOLD "4000", "", burst_after_idle},
        {"burst_limit_clock", nullptr, "AF_PF_BURST_HOLD_MS=450 AF_TURN_TAIL=1", "", burst_limit_clock},
        {"burst_stop", nullptr, HOLD "4000", "", burst_stop},
        {"burst_picture", nullptr, HOLD "4000", "", burst_picture},
        {"burst_yield_mix", nullptr, HOLD "4000 AF_PREFILL_YIELD=1", "", prefill_yield_mix},
        {"burst_no_pages", nullptr, HOLD "60000 AF_ADMIT_PAGES=0 NC_KV_POOL_PAGES=12", "", burst_no_pages},
        {"burst_leaves", nullptr, HOLD "4000", "", burst_leaves},
        {"burst_sizes", "AF_PF_BURST_HOLD_MS=0", HOLD "4000", "", burst_sizes},
#define SHARE "AF_STRICT_SUMS=1 AF_PF_SHORT_SHARE=80 "
        {"short_share", "AF_PF_SHORT_SHARE=0", SHARE "TOY_STEPS=1", "a prompt takes four slices of one or two blocks", short_share},
        {"short_share_v2", "AF_PF_SHORT_SHARE=0", SHARE "AF_PF_CURSOR_TP2=1 TOY_STEPS=2", "a prompt takes five slices", short_share},
        {"short_share_ms", "AF_PF_SHORT_MS=16", SHARE "AF_PF_SHORT_MS=30 TOY_STEPS=3", "slices are not longer than AF_PF_SHORT_MS", short_share},
        {"share_long_off", nullptr, "AF_STRICT_SUMS=1 TOY_STEPS=58", "", share_long_prompt},
        {"share_long_on", nullptr, SHARE "TOY_STEPS=58", "", share_long_prompt},
        {"share_long_v2_off", nullptr, "AF_STRICT_SUMS=1 AF_PF_CURSOR_TP2=1 TOY_STEPS=47", "", share_long_prompt},
        {"share_long_v2_on", nullptr, SHARE "AF_PF_CURSOR_TP2=1 TOY_STEPS=47", "", share_long_prompt},
        {"share_behind_long", "AF_PF_SHORT_SHARE=0", "AF_PF_SHORT_SHARE=80 AF_PREFILL_ORDER=1", "the short prompt waits for the whole long one", share_behind_long},
        {"share_stream", nullptr, SHARE, "", share_stream},
        {"share_stream_v2", nullptr, SHARE "AF_PF_CURSOR_TP2=1", "", share_stream},
        {"share_no_pages", nullptr, SHARE "AF_ADMIT_PAGES=0 NC_KV_POOL_PAGES=12", "", share_no_pages},
#undef SHARE
#define TAIL "AF_STRICT_SUMS=1 AF_TURN_TAIL=1"
        {"tail_direct", "AF_TURN_TAIL=0", TAIL, "two tokens wait for the whole prompt of another client", tail_direct},
        {"tail_direct_v2", nullptr, TAIL " AF_PF_CURSOR_TP2=1", "", tail_direct},  // this cursor lets 256 tokens or less pass anyway
        {"tail_turn", "AF_TURN_TAIL=0", TAIL, "the first parts of all prompts come before the first reply", tail_turn},
        {"tail_long", nullptr, TAIL, "", tail_long},
#undef TAIL
        {"direct_packed", "AF_TURN_CKPT_MIN=1", "AF_TURN_CKPT_MIN=257", "every prompt is read alone, and again for its last two tokens", direct_packed},
#define STARTS "AF_PF_BURST_HOLD_MS=300 AF_PF_SHORT_SHARE=80 AF_TURN_TAIL=1 AF_TURN_CKPT_MIN=257 AF_PREFILL_ORDER=1 "
        {"mixed_load_starts", nullptr, STARTS, "", mixed_load},
        {"mixed_load_starts_v2", nullptr, STARTS "AF_PF_CURSOR_TP2=1 AF_PREFILL_YIELD=3 AF_PARK=1 AF_ADMIT_BYPASS=2 AF_ADMIT_OUT=16 NC_KV_POOL_PAGES=80", "", mixed_load},
        {"tight_pool_starts", nullptr, STARTS "NC_KV_POOL_PAGES=40 AF_ADMIT_PAGES=0", "", tight_pool},
        {"park_starts", nullptr, STARTS "AF_PARK=1 AF_ADMIT_OUT=64 NC_KV_POOL_PAGES=24", "", park},
#undef STARTS
        {"admin_at_stop", nullptr, "AF_ALLOW_RUNTIME_KNOBS=1", "", admin_at_stop},
        {"admin_while_parked", nullptr, "AF_ALLOW_RUNTIME_KNOBS=1 AF_PARK=1 AF_ADMIT_OUT=64 NC_KV_POOL_PAGES=16", "", admin_while_parked},
        {"admin_beside_prewarm", nullptr, "AF_ALLOW_RUNTIME_KNOBS=1", "", admin_beside_prewarm},
        {"score_packed", nullptr, "AF_SCORE=1", "", score_packed},
        {"score_parts", nullptr, "AF_SCORE=1 TOY_BATCH=128", "", score_packed},
        {"nan_decode", "TOY_GUARD=0", "", "the reply goes on with token 0 and the damaged state is stored", nan_decode},
        {"nan_decode_eager", "TOY_GUARD=0", "NC_FLASH_V7_FUSED_MULTI=0 NC_FLASH_V6_COND_GRAPH=0", "the same without the fused graphs", nan_decode},
        {"nan_first_token", "TOY_GUARD=0", "", "the reply starts with token 0 and the damaged prompt is stored", nan_first_token},
        {"nan_harmless", "TOY_GUARD=0", "", "the damaged last row of a complete reply is stored", nan_harmless},
        {"nan_burst", "TOY_GUARD=0", HOLD "4000", "the reply starts with token 0 and the damaged prompt is stored", nan_burst},
        {"nan_burst_max", nullptr, HOLD "4000 AF_PF_SHORT_SHARE=80 AF_TURN_TAIL=1 AF_PREFILL_ORDER=1 AF_PF_CURSOR_TP2=1", "", nan_burst},
#define PACK_HOLD HOLD "60000 NC_PACKED_PREFILL=0 AF_PF_SHORT_SHARE=80 AF_PF_CURSOR_TP2=1 AF_TURN_TAIL=1 "
        {"nan_burst_pack", nullptr, HOLD "4000 AF_PF_PACK=4096 NC_PACKED_PREFILL=0", "", nan_burst},
        {"nan_burst_pack_max", nullptr, HOLD "4000 AF_PF_PACK=4096 AF_PF_SHORT_SHARE=80 AF_TURN_TAIL=1 AF_PREFILL_ORDER=1 AF_PF_CURSOR_TP2=1", "", nan_burst},
        {"pf_pack_damage", "TOY_GUARD=0", PACK_HOLD "AF_PF_PACK=8192 AF_HEALTH=1", "an interior row of one packed lane was damaged", pack_damage},
        {"pf_pack_turns", nullptr, PACK_HOLD "AF_PF_PACK=8192 NC_PREFIX_GLOBAL_LRU=48", "", pack_turns},
        {"pf_pack_restore", nullptr, PACK_HOLD "AF_PF_PACK=8192", "", pack_restore},
        {"pf_pack_full", nullptr, PACK_HOLD "AF_PF_PACK=8192", "", pack_limit<8192>},
        {"pf_pack_half", nullptr, PACK_HOLD "AF_PF_PACK=4096", "", pack_limit<4096>},
        {"pf_pack_short", nullptr, PACK_HOLD "AF_PF_PACK=4095", "", pack_limit<4095>},
        {"pf_pack_fallback", nullptr, PACK_HOLD "AF_PF_PACK=1", "", pack_limit<1>},
        {"pf_pack_off", nullptr, PACK_HOLD "AF_PF_PACK=0 AF_HEALTH=1", "", pack_limit<0>},
        {"pf_pack_crosstalk8", nullptr, PACK_HOLD "AF_PF_PACK=4096 AF_PREFILL_ORDER=1", "", pack_crosstalk<8>},
        {"pf_pack_crosstalk24", nullptr, PACK_HOLD "AF_PF_PACK=8192 AF_PREFILL_ORDER=1", "", pack_crosstalk<24>},
        {"pf_pack_cancel", nullptr, PACK_HOLD "AF_PF_PACK=8192 NC_PREFIX_GLOBAL_LRU=48", "", pack_cancel},
        {"pf_pack_budget", nullptr, HOLD "200 AF_PF_PACK=8192 NC_PACKED_PREFILL=0", "", pack_budget},
        {"pf_pack_credit", nullptr, HOLD "500 AF_PF_PACK=4096 AF_TURN_TAIL=1 AF_PF_CURSOR_TP2=1 AF_HEALTH=1", "", pack_credit},
        {"pf_pack_reclaim", nullptr, PACK_HOLD "AF_PF_PACK=4096 NC_KV_POOL_PAGES=24 AF_ADMIT_OUT=16", "", pack_reclaim},
        {"pf_pack_pressure", nullptr, PACK_HOLD "AF_PF_PACK=4096 NC_KV_POOL_PAGES=20 AF_ADMIT_OUT=16 AF_PARK=1", "", pack_pressure},
#define PACK_BENCH HOLD "4000 AF_PF_SHORT_SHARE=80 AF_PF_CURSOR_TP2=1 AF_PREFILL_ORDER=1 AF_TURN_CKPT_MIN=257 AF_TURN_TAIL=1 AF_PF_PACK="
        {"pf_pack_c4", nullptr, PACK_BENCH "4096", "", pack_bench<4, 4096, 0>},
        {"pf_pack_c8", nullptr, PACK_BENCH "4096", "", pack_bench<8, 4096, 0>},
        {"pf_pack_c8_wide", nullptr, PACK_BENCH "8192", "", pack_bench<8, 8192, 0>},
        {"pf_pack_direct", nullptr, PACK_BENCH "8192", "", pack_bench<8, 8192, 1>},
        {"pf_pack_system", nullptr, PACK_BENCH "8192", "", pack_bench<8, 8192, 2>},
        {"pf_pack_short_direct", nullptr, PACK_BENCH "8192", "", pack_bench<8, 8192, 3>},
        {"pf_pack_late", nullptr, PACK_BENCH "8192", "", pack_late},
#undef PACK_BENCH
#undef PACK_HOLD
        {"nan_decode_max", nullptr, HOLD "4000 AF_PF_SHORT_SHARE=80 AF_TURN_TAIL=1 AF_PREFILL_ORDER=1 AF_PF_CURSOR_TP2=1", "", nan_decode},
#undef HOLD
#define DISK "AF_SESSION_DISK=1 AF_SESSION_DISK_FLOOR_GIB=0 AF_SESSION_DISK_GIB=1 AF_SESSION_STAGING_MIB=32 "
        {"-disk_first_life", nullptr, DISK, "", disk_first_life},
        {"disk_restart", "AF_SESSION_DISK=0", DISK, "every conversation starts from zero after a restart", disk_restart},
        {"disk_other_knob", nullptr, DISK, "", disk_other_settings<false>},
        {"disk_other_tag", nullptr, DISK, "", disk_other_settings<true>},
        {"disk_idle", nullptr, DISK "AF_SESSION_MIN_GAIN=1", "", disk_idle},
        {"nan_disk", "TOY_GUARD=0", DISK, "the reply starts from a damaged prefix", nan_disk},
        {"disk_shared", nullptr, DISK, "", disk_shared},
        {"-disk_killed_in_prompt", nullptr, DISK, "", disk_killed_in_prompt},
        {"disk_long_prompt", "AF_SESSION_CKPT_EVERY=0", DISK "AF_SESSION_CKPT_EVERY=4096", "a long prompt starts from zero after a crash", disk_long_prompt},
        {"disk_damaged_0", nullptr, DISK "TOY_RANK=0", "", disk_damaged},
        {"disk_damaged_1", nullptr, DISK "TOY_RANK=1", "", disk_damaged},
        {"disk_hangs_0", "AF_SESSION_RESTORE_MS=60000", DISK "TOY_RANK=0 AF_SESSION_RESTORE_MS=300", "requests wait for a disk that hangs", disk_hangs},
        {"disk_hangs_1", "AF_SESSION_RESTORE_MS=60000", DISK "TOY_RANK=1 AF_SESSION_RESTORE_MS=300", "requests wait for a disk that hangs", disk_hangs},
        {"disk_cancel", nullptr, DISK, "", disk_cancel},
        {"disk_cancel_copy", nullptr, DISK, "", disk_cancel_copy},
        {"disk_admin_clear", nullptr, DISK "AF_ALLOW_RUNTIME_KNOBS=1", "", disk_admin<Admin::CLEAR>},
        {"-disk_cleared_while_written", nullptr, DISK "AF_ALLOW_RUNTIME_KNOBS=1 NC_KV_POOL_PAGES=64 AF_SESSION_DEDUP=0", "", disk_cleared_while_written},
        {"disk_clear_writing", nullptr, DISK "AF_ALLOW_RUNTIME_KNOBS=1 NC_KV_POOL_PAGES=64", "", disk_clear_writing},
        {"disk_admin_knob", nullptr, DISK "AF_ALLOW_RUNTIME_KNOBS=1", "", disk_admin<Admin::KNOB>},
        {"disk_admin_tag", nullptr, DISK "AF_ALLOW_RUNTIME_KNOBS=1", "", disk_admin<Admin::TAG>},
        {"disk_write_errors_0", nullptr, DISK "TOY_RANK=0", "", disk_write_errors},
        {"disk_write_errors_1", nullptr, DISK "TOY_RANK=1", "", disk_write_errors},
        {"disk_rotation_4", "AF_SESSION_DISK=0", DISK "TOY_CLIENTS=4 NC_KV_POOL_PAGES=60 NC_PREFIX_GLOBAL_LRU=12", "a client that returns starts from zero", disk_rotation},
        {"disk_rotation_8", "AF_SESSION_DISK=0", DISK "TOY_CLIENTS=8 NC_KV_POOL_PAGES=256 NC_PREFIX_GLOBAL_LRU=12", "a client that returns starts from zero", disk_rotation},
        {"disk_full_pool", nullptr, DISK "NC_KV_POOL_PAGES=64 AF_SESSION_RESTORE_MS=300", "", disk_full_pool},
        {"disk_behind_cold", nullptr, DISK "NC_KV_POOL_PAGES=64 AF_SESSION_RESTORE_MS=300", "", disk_behind_cold},
        {"disk_passed", nullptr, DISK "NC_KV_POOL_PAGES=32 AF_SESSION_RESTORE_MS=2000", "", disk_passed},
        {"disk_evicted_unwritten", nullptr, DISK "AF_SESSION_MAX_WRITES=1", "", disk_evicted_unwritten},
        {"-disk_first_eight", nullptr, DISK "NC_PREFIX_GLOBAL_LRU=24", "", disk_first_eight},
        {"disk_eight_slots", nullptr, DISK "NC_KV_POOL_PAGES=64 AF_SESSION_RESTORE_MS=300 NC_PREFIX_GLOBAL_LRU=24", "", disk_eight_slots},
        {"disk_queue", nullptr, DISK "NC_KV_POOL_PAGES=256 AF_SESSION_RESTORE_MS=600 NC_PREFIX_GLOBAL_LRU=24", "", disk_queue},
        {"disk_queue_of_one", nullptr, DISK "NC_KV_POOL_PAGES=256 AF_SESSION_RESTORE_MS=2000 AF_SESSION_MAX_RESTORES=1 NC_PREFIX_GLOBAL_LRU=24", "", disk_queue},
        {"disk_mixed_load", nullptr, DISK "AF_SESSION_KEEP=all AF_SESSION_DISK_MIN=300 AF_SESSION_MIN_GAIN=300 NC_KV_POOL_PAGES=80 AF_PARK=1 AF_ADMIT_OUT=16", "", mixed_load},
        {"disk_soak_1", nullptr, DISK "AF_SESSION_DISK_MIN=300 AF_SESSION_MIN_GAIN=300 NC_KV_POOL_PAGES=64 AF_PARK=1 AF_ADMIT_OUT=32 TOY_SEED=1", "", disk_soak},
        {"disk_soak_2", nullptr, DISK "AF_SESSION_KEEP=all AF_SESSION_DEDUP=2 AF_SESSION_DISK_MIN=300 AF_SESSION_MIN_GAIN=300 NC_KV_POOL_PAGES=48 NC_PREFIX_GLOBAL_LRU=12 TOY_SEED=2", "", disk_soak},
        {"disk_soak_3", nullptr, DISK "AF_SESSION_DISK_MIN=300 AF_SESSION_MIN_GAIN=300 AF_SESSION_RESTORE_MS=300 NC_KV_POOL_PAGES=80 NC_PREFIX_GLOBAL_LRU=16 AF_PARK=1 AF_ADMIT_OUT=16 AF_ADMIT_BYPASS=2 TOY_SLOTS=8 TOY_CLIENTS=14 TOY_SEED=3", "", disk_soak},
#undef DISK
    };
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------
static void set_env(const char* list) {
    std::string s = list ? list : "";
    for (size_t p = 0; p < s.size();) {
        size_t q = s.find(' ', p);
        if (q == std::string::npos) q = s.size();
        const std::string kv = s.substr(p, q - p);
        const size_t eq = kv.find('=');
        if (eq != std::string::npos) setenv(kv.substr(0, eq).c_str(), kv.c_str() + eq + 1, 1);
        p = q + 1;
    }
}

int main(int argc, char** argv) {
    std::string only, one;
    bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "-k") && i + 1 < argc) only = argv[++i];
        else if (!std::strcmp(argv[i], "--one") && i + 1 < argc) one = argv[++i];
        else if (!std::strcmp(argv[i], "-v")) verbose = true;
    }
    if (!one.empty()) {
        std::set_terminate([] {
            try { std::rethrow_exception(std::current_exception()); }
            catch (const std::exception& e) { std::printf("  EXCEPTION %s\n", e.what()); }
            catch (...) { std::printf("  EXCEPTION\n"); }
            std::fflush(stdout);
            std::_Exit(5);
        });
        for (auto& c : cases()) {
            if (one != c.name) continue;
            c.run();
            std::fflush(stdout);
            std::_Exit(g_fails ? 3 : 0);
        }
        return 2;
    }
    int bad = 0, n = 0;
    auto spawn = [&](const Case& c, const char* extra, const char* streams, const char* slow, std::string& out) {
        int fd[2];
        if (pipe(fd)) std::abort();
        std::fflush(stdout);
        // Session files go to the container's own disk, a new directory for each run
        char dir[] = "/tmp/af_sched.XXXXXX";
        const bool disk = std::strstr(c.env, "AF_SESSION_DISK=1") != nullptr;
        if (disk) {
            if (!mkdtemp(dir)) std::abort();
            mkdir((std::string(dir) + "/files").c_str(), 0700);
            mkdir((std::string(dir) + "/model").c_str(), 0700);
            std::ofstream(std::string(dir) + "/model/params.json") << "{}";
        }
        const pid_t pid = fork();
        if (pid == 0) {
            if (disk) {
                setenv("AF_SESSION_DIR", (std::string(dir) + "/files").c_str(), 1);
                setenv("TOY_MODEL_DIR", (std::string(dir) + "/model").c_str(), 1);
            }
            dup2(fd[1], 1); dup2(fd[1], 2);
            close(fd[0]); close(fd[1]);
            setenv("EMU_STREAMS", streams, 1);
            setenv("TOY_SLOW_US", slow, 1);
            set_env(c.env);
            set_env(extra);
            alarm(120);
            execl("/proc/self/exe", argv[0], "--one", c.name, static_cast<char*>(nullptr));
            _exit(127);
        }
        close(fd[1]);
        char buf[4096];
        ssize_t k;
        while ((k = read(fd[0], buf, sizeof buf)) > 0) out.append(buf, static_cast<size_t>(k));
        close(fd[0]);
        int st = 0;
        waitpid(pid, &st, 0);
        if (disk) std::filesystem::remove_all(dir);
        return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
    };
    for (auto& c : cases()) {
        if (c.name[0] == '-') continue;  // a part of another case
        if (!only.empty() && std::string(c.name).find(only) == std::string::npos) continue;
        for (int off = c.off ? 1 : 0; off >= 0; --off) {
            for (auto mode : {std::pair<const char*, const char*>{"lazy", "0"}, {"async", "40"}}) {
                if (off && !std::strcmp(mode.first, "async")) continue;  // one failing run is enough
                std::string out;
                const auto t0 = std::chrono::steady_clock::now();
                const int rc = spawn(c, off ? c.off : "", mode.first, mode.second, out);
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                const bool ok = off ? (rc == 3 || rc == 4) : rc == 0;
                ++n;
                bad += !ok;
                std::printf("%-6s %-26s %-6s %-30s rc=%d  %.1f s  %s\n", ok ? "ok" : "WRONG", c.name, mode.first, off ? c.off : "fix on", rc, s,
                            off ? c.defect : "");
                if (!ok || verbose) {
                    size_t p = 0;
                    int lines = 0;
                    while (p < out.size() && lines < (verbose ? 60 : 25)) {
                        const size_t q = out.find('\n', p);
                        const std::string l = out.substr(p, q == std::string::npos ? q : q - p);
                        if (l.rfind("  ", 0) == 0 || l.rfind("[gpuemu]", 0) == 0 || l.rfind("[toy]", 0) == 0 || verbose) { std::printf("       %s\n", l.c_str()); ++lines; }
                        if (q == std::string::npos) break;
                        p = q + 1;
                    }
                }
                std::fflush(stdout);
            }
        }
    }
    std::printf("%d runs, %d unexpected\n", n, bad);
    return bad ? 1 : 0;
}
