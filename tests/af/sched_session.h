// Cases for stored prefixes on disk (AF_SESSION_DISK=1). Part of sched_harness.cpp, which gives every case an empty directory.
// The first life of the engine is a process of its own, as after a restart.
#pragma once

static const std::string& disk_dir() { static const std::string d = getenv("AF_SESSION_DIR") ? getenv("AF_SESSION_DIR") : ""; return d; }
static TierStats disk_stats(Bench& b) { return b.e->af_disk_ ? b.e->af_disk_->tier->stats() : TierStats{}; }

// Ends the session threads of both ranks. Before this they may still call toy_on_disk.
static void close_disk(Bench& b) { b.e->af_disk_.reset(); toy_rank1()->af_disk_.reset(); toy_on_disk = nullptr; }

// The threads have read the headers of all files. Faults that are meant for later begin after this.
static void wait_ready(Bench& b) {
    for (int k = 0; k < 1000 && b.e->af_disk_ && !b.e->af_disk_->tier->ready(); ++k) usleep(10000);
    CHECK(!b.e->af_disk_ || b.e->af_disk_->tier->ready());
}

static void first_life(const char* name) {
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) { execl("/proc/self/exe", "sched_harness", "--one", name, static_cast<char*>(nullptr)); _exit(127); }
    int st = 0;
    waitpid(pid, &st, 0);
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0, "the first life ended with status %d", st);
}

// Conversations: the prompt of the next turn is the last prompt, the reply and new text
struct Talk {
    std::vector<int> prompt;
    std::shared_ptr<Reply> r;
    Ask ask(int max_tokens = 40) const { Ask a; a.prompt = prompt; a.max_tokens = max_tokens; return a; }
    void next(int seed, int n, int max_tokens = 40) { prompt = prompt + toy_oracle(prompt, max_tokens) + text(seed, n); }
};
static std::vector<Talk> four_talks() {
    std::vector<Talk> t(4);
    for (int i = 0; i < 4; ++i) t[i].prompt = text(2000 + i, 2300 + 800 * i);
    return t;
}
static void turn(Bench& b, std::vector<Talk>& t, bool together) {
    std::vector<std::shared_ptr<Reply>> rs;
    for (auto& x : t) { x.r = b.submit(x.ask()); rs.push_back(x.r); if (!together) b.wait({x.r}); }
    b.wait(rs);
}

static void disk_first_life() {
    Bench b(4);
    b.start();
    auto t = four_talks();
    turn(b, t, false);
    b.finish();
    for (auto& x : t) b.expect(x.ask(), *x.r);
    const TierStats s = disk_stats(b);
    CHECK(s.writes >= 4 && s.write_failures == 0, "%llu written, %llu failed", (unsigned long long)s.writes, (unsigned long long)s.write_failures);
}

// A new process finds what the last one stored, on both ranks, and the text goes on as if nothing had happened.
static void disk_restart() {
    if (disk_dir().size()) first_life("-disk_first_life");
    setenv("NC_API_KEY", "another one", 1);  // the files do not depend on settings of the HTTP server, and a secret is not looked at
    setenv("NC_MAX_OUTPUT_TOKENS", "99", 1);
    auto t = four_talks();
    std::vector<int> had;
    for (int i = 0; i < 4; ++i) { had.push_back(static_cast<int>(t[i].prompt.size())); t[i].next(2100 + i, 200 + 50 * i); }
    Bench b(4);
    b.start();
    turn(b, t, true);
    const TierStats s = disk_stats(b);
    b.finish();
    for (int i = 0; i < 4; ++i) {
        b.expect(t[i].ask(), *t[i].r);
        CHECK(t[i].r->st.cached_tokens >= had[i], "conversation %d found %d of %d tokens", i, t[i].r->st.cached_tokens, had[i]);
    }
    CHECK(s.restores == 4 && s.restore_failures == 0, "%llu read, %llu failed", (unsigned long long)s.restores, (unsigned long long)s.restore_failures);
}

// The files were written with other numerics, so a new process must not even read them. Either a knob differs that has a line of its own in the
// identity but no bit in the mode tag, or only upstream's part of the tag does, as with another format of the LM head.
template <bool TAG> static void disk_other_settings() {
    first_life("-disk_first_life");
    if (TAG) setenv("TOY_TAG", std::to_string(5 << 18).c_str(), 1);
    else     af_set(AfKnob::AF_ALLOC_EXP_US, 691);
    auto t = four_talks();
    for (int i = 0; i < 4; ++i) t[i].next(2100 + i, 200 + 50 * i);
    Bench b(4);
    CHECK((b.e->prefill_numeric_mode_tag_ != 0) == TAG && af_session_knob(AfKnob::AF_ALLOC_EXP_US) == !TAG);
    b.start();
    turn(b, t, true);
    const TierStats s = disk_stats(b);
    b.finish();
    CHECK(s.restores == 0, "%llu read from the folder of other settings", (unsigned long long)s.restores);
    for (auto& x : t) {
        b.expect(x.ask(), *x.r);
        CHECK(x.r->st.cached_tokens == 0, "%d tokens found", x.r->st.cached_tokens);
    }
}

// Nothing comes after the last request, and its prefixes still go to disk soon.
static void disk_idle() {
    Bench b(2);
    b.start();
    wait_ready(b);
    for (int i = 0; i < 6; ++i) {
        Ask a;
        a.prompt = text(2240 + i, 2000 + 700 * i);
        a.max_tokens = i % 2 ? 1 : 30;
        const auto r = b.submit(a);
        b.wait({r});
        for (int k = 0; k < 200 && disk_stats(b).writes < static_cast<uint64_t>(i) + 1; ++k) usleep(10000);
        CHECK(disk_stats(b).writes >= static_cast<uint64_t>(i) + 1, "%llu written after request %d", (unsigned long long)disk_stats(b).writes, i);
        usleep(20000);
        const auto wanted = [&] { std::lock_guard<std::mutex> l(b.e->queue_mu_); int n = 0; for (auto& e : b.e->global_prefixes_) n += e.len > 0 && e.af_disk == DiskCopy::WANTED; return n; }();
        CHECK(wanted == 0, "%d prefixes wait although nothing is written, request %d", wanted, i);
        b.expect(a, *r);
    }
    b.finish();
}

// A NaN in the middle of a prompt: the reply is wrong, no committed row shows why, and the prefix goes to disk. The next turn starts from it,
// and now a row does. The files must go as well, or the same turn starts from them when it is sent again, for ever.
static void nan_disk() {
    Bench b(2);
    b.start();
    wait_ready(b);
    const Ask a = nan_ask(2600, 2600, 20);
    toy_on_nan = [](int, int pos) { return pos == 1000; };
    const auto first = b.submit(a);
    b.wait({first});
    CHECK(first->st.error.empty() && first->toks != toy_oracle(a.prompt, a.max_tokens, {}, {}, a.stop), "the damage shows already");
    for (int k = 0; k < 400 && (disk_stats(b).writes == 0 || disk_stats(b).jobs > 0); ++k) usleep(10000);
    CHECK(disk_stats(b).checkpoints > 0);
    Ask next = a;
    next.prompt = a.prompt + first->toks + text(2601, 300);
    const int last = static_cast<int>(next.prompt.size()) + 5;
    toy_on_nan = [=](int, int pos) { return pos == last; };
    const auto bad = b.submit(next);
    b.wait({bad});
    CHECK(bad->st.error.rfind("numeric_fault", 0) == 0 && bad->st.cached_tokens > 1000, "error '%s', %d tokens from the first turn", bad->st.error.c_str(), bad->st.cached_tokens);
    toy_on_nan = nullptr;
    const auto again = b.submit(next);
    b.wait({again});
    b.expect(next, *again);
    CHECK(again->st.cached_tokens == 0, "%d tokens of a damaged text were still stored", again->st.cached_tokens);
    b.finish();
}

// Three requests need the same prefix at the same time, a fourth one can start at once.
static void disk_shared() {
    first_life("-disk_first_life");
    auto t = four_talks();
    const int had = static_cast<int>(t[3].prompt.size());
    std::vector<Talk> c(4, t[3]);
    for (int i = 0; i < 3; ++i) c[i].next(2200 + i, 100 + i);
    c[3].prompt = text(2203, 500);
    Bench b(4);
    b.start();
    turn(b, c, true);
    const TierStats s = disk_stats(b);
    b.finish();
    for (auto& x : c) b.expect(x.ask(), *x.r);
    for (int i = 0; i < 3; ++i) CHECK(c[i].r->st.cached_tokens >= had, "request %d found %d tokens", i, c[i].r->st.cached_tokens);
    CHECK(s.restores == 1, "%llu read", (unsigned long long)s.restores);
}

// The engine is killed in the middle of a long prompt. AF_SESSION_CKPT_EVERY keeps what was computed until then.
static Ask long_prompt() { Ask a; a.prompt = text(2250, 14000); a.max_tokens = 20; return a; }
static void disk_killed_in_prompt() {
    Bench b(2);
    toy_slow_us = 40000;  // four chunks of about 1.3 s
    b.start();
    const auto r = b.submit(long_prompt());
    for (int k = 0; k < 400 && disk_stats(b).writes == 0; ++k) usleep(10000);
    std::printf("  killed after %llu prefixes were written, %zu tokens generated\n", (unsigned long long)disk_stats(b).writes, r->toks.size());
    CHECK(r->toks.empty());
    std::fflush(stdout);
    std::_Exit(g_fails ? 3 : 0);
}
static void disk_long_prompt() {
    first_life("-disk_killed_in_prompt");
    Bench b(2);
    b.start();
    const Ask a = long_prompt();
    const auto r = b.submit(a);
    b.wait({r});
    b.finish();
    b.expect(a, *r);
    CHECK(r->st.cached_tokens >= 4096, "%d tokens found", r->st.cached_tokens);
}

// --- damage ---
static std::vector<std::string> files_in(const std::string& dir) {
    std::vector<std::string> v;
    PosixFs().list(dir, v);
    for (auto& f : v) f = dir + "/" + f;
    return v;
}
static std::string rank_dir(int rank) {
    const auto id = files_in(disk_dir() + "/v1");
    CHECK(id.size() == 1, "%zu identities", id.size());
    return id.empty() ? "" : id[0] + "/rank" + std::to_string(rank);
}
static std::string pread_str(const std::string& path, uint64_t off, size_t n) {
    std::string s(n, '\0');
    const int fd = open(path.c_str(), O_RDONLY);
    const ssize_t k = fd < 0 ? -1 : pread(fd, s.data(), n, static_cast<off_t>(off));
    if (fd >= 0) close(fd);
    s.resize(k < 0 ? 0 : static_cast<size_t>(k));
    return s;
}
static void flip_byte(const std::string& path, uint64_t off) {
    std::string s = pread_str(path, off, 1);
    const int fd = open(path.c_str(), O_WRONLY);
    s[0] = static_cast<char>(s[0] ^ 0x10);
    CHECK(fd >= 0 && pwrite(fd, s.data(), 1, static_cast<off_t>(off)) == 1, "%s", path.c_str());
    close(fd);
}
// The checkpoint file and the first segment of the prefix of `len` tokens
static bool find_prefix(int rank, int len, std::string& ckpt, std::string& seg) {
    for (const auto& f : files_in(rank_dir(rank) + "/ckpt")) {
        const std::string b = pread_str(f, 0, sizeof(CkptHeader));
        if (b.size() != sizeof(CkptHeader)) continue;
        const CkptHeader& h = *reinterpret_cast<const CkptHeader*>(b.data());
        if (h.len != len) continue;
        const std::string r = pread_str(f, h.sec[SEC_REFS].off, sizeof(SegRef));
        ckpt = f;
        seg = rank_dir(rank) + "/seg/" + SessionStore::seg_name(reinterpret_cast<const SegRef*>(r.data())->seg);
        return true;
    }
    return false;
}

// One rank has a damaged page, a damaged checkpoint or lacks a file. Both ranks have to compute the prompt instead.
static void disk_damaged() {
    first_life("-disk_first_life");
    const int rank = atoi(getenv("TOY_RANK"));
    auto t = four_talks();
    std::string ckpt, seg;
    for (int i = 0; i < 3; ++i) {
        CHECK(find_prefix(rank, static_cast<int>(t[i].prompt.size()), ckpt, seg), "conversation %d is not on disk", i);
        if (i == 0) flip_byte(seg, 4096 + 700001);
        if (i == 1) flip_byte(ckpt, static_cast<uint64_t>(PosixFs().size(ckpt)) - 300000);
        if (i == 2) unlink(seg.c_str());
    }
    const int had = static_cast<int>(t[3].prompt.size());
    for (int i = 0; i < 4; ++i) t[i].next(2300 + i, 300);
    Bench b(4);
    b.start();
    turn(b, t, true);
    const TierStats s = disk_stats(b);
    b.finish();
    for (auto& x : t) b.expect(x.ask(), *x.r);
    for (int i = 0; i < 3; ++i) CHECK(t[i].r->st.cached_tokens == 0, "conversation %d used %d damaged tokens", i, t[i].r->st.cached_tokens);
    CHECK(t[3].r->st.cached_tokens >= had);
    CHECK(s.restores == 1 && s.restore_failures == 2, "%llu read, %llu failed", (unsigned long long)s.restores, (unsigned long long)s.restore_failures);
}

// The disk of one rank hangs. The request is computed after AF_SESSION_RESTORE_MS, and nothing reuses its pages too early.
static void disk_hangs() {
    first_life("-disk_first_life");
    const int rank = atoi(getenv("TOY_RANK"));
    auto t = four_talks();
    std::atomic<bool> slow{false};
    std::atomic<int> hung{0};
    toy_on_disk = [&](bool write, int r, const std::string& path) {
        if (!slow || write || r != rank || path.find("/seg/") == std::string::npos) return 0;
        ++hung;
        for (int i = 0; i < 400 && slow; ++i) usleep(10000);
        return 0;
    };
    Bench b(4);
    b.start();
    wait_ready(b);
    slow = true;
    const auto t0 = std::chrono::steady_clock::now();
    t.resize(2);
    for (int i = 0; i < 2; ++i) t[i].next(2400 + i, 300);
    turn(b, t, true);
    const double s1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const TierStats s = disk_stats(b);
    std::vector<Talk> more(3);  // use the pages again while the reads still hang
    for (int i = 0; i < 3; ++i) more[i].prompt = text(2410 + i, 3000);
    turn(b, more, true);
    CHECK(slow && hung > 0, "%d reads hung", hung.load());
    slow = false;
    usleep(100000);  // now they return, and must not touch pages that belong to others
    for (int i = 0; i < 3; ++i) { b.expect(more[i].ask(), *more[i].r); more[i].next(2420 + i, 200); }
    turn(b, more, true);
    b.finish();
    close_disk(b);
    for (auto& x : t) { b.expect(x.ask(), *x.r); CHECK(x.r->st.cached_tokens == 0); }
    for (auto& x : more) { b.expect(x.ask(), *x.r); CHECK(x.r->st.cached_tokens >= 3000); }
    CHECK(s.restores == 0);
    CHECK(s1 < 2.0, "the requests waited %.1f s for the disk", s1);
}

// The client leaves while its prefix is read.
static void disk_cancel() {
    first_life("-disk_first_life");
    auto t = four_talks();
    std::atomic<int> reads{0};
    std::atomic<bool> slow{false};
    toy_on_disk = [&](bool write, int, const std::string& path) {
        if (slow && !write && path.find("/seg/") != std::string::npos) { ++reads; usleep(150000); }
        return 0;
    };
    Bench b(4);
    b.start();
    wait_ready(b);
    slow = true;
    t.resize(2);
    for (int i = 0; i < 2; ++i) t[i].next(2500 + i, 300);
    std::atomic<bool> gone{false};
    Ask a = t[0].ask();
    a.cancelled = [&] { return gone.load(); };
    const auto left = b.submit(a);
    while (reads == 0) usleep(1000);
    gone = true;
    b.wait({left});
    CHECK(left->toks.empty() && left->st.error == "cancelled", "%s", left->st.error.c_str());
    turn(b, t, true);
    b.finish();
    close_disk(b);
    for (auto& x : t) { b.expect(x.ask(), *x.r); CHECK(x.r->st.cached_tokens > 0); }
}

// The client leaves while the GPU puts its prefix into the pool. The next requests get the same pages, and their rows have to come last.
static void disk_cancel_copy() {
    first_life("-disk_first_life");
    auto t = four_talks();
    Bench b(4);
    b.start();
    toy_slow_scatter_us = 150000;
    t[2].next(2520, 300);
    std::atomic<bool> gone{false};
    Ask a = t[2].ask();
    a.cancelled = [&] { return gone.load(); };
    const auto left = b.submit(a);
    while (toy_scatters < 2) usleep(100);
    gone = true;
    b.wait({left});
    CHECK(left->toks.empty() && left->st.error == "cancelled", "%s", left->st.error.c_str());
    std::vector<Talk> more(3);
    for (int i = 0; i < 3; ++i) more[i].prompt = text(2530 + i, 3000);
    turn(b, more, true);
    for (int i = 0; i < 3; ++i) { b.expect(more[i].ask(), *more[i].r); more[i].next(2540 + i, 200); }
    turn(b, more, true);
    toy_slow_scatter_us = 0;
    b.finish();
    for (auto& x : more) { b.expect(x.ask(), *x.r); CHECK(x.r->st.cached_tokens >= 3000); }
}

// An admin command runs while a prefix is being read. The bytes on disk were computed with the settings that the engine started with, so
// after a change nobody may use them, also when the read ends just before the command, and nothing with the new settings goes beside them.
// A command clears too when its knobs change no bits and the mode tag is another one after it. No knob does that alone, so TAG sets one
// behind the engine's back.
enum class Admin { CLEAR, KNOB, TAG };
template <Admin WHAT> static void disk_admin() {
    constexpr bool KNOB = WHAT != Admin::CLEAR;
    first_life("-disk_first_life");
    auto t = four_talks();
    const int had = static_cast<int>(t[2].prompt.size());
    Bench b(4);
    const uint32_t tag = b.e->prefill_numeric_mode_tag_;
    b.start();
    std::atomic<bool> hold{false}, held{false};
    Ask first;  // keeps the scheduler busy until the read has ended and the command waits
    first.prompt = text(2549, 300);
    first.max_tokens = 100000;
    first.stop = {-1};
    const auto left = std::make_shared<Reply>();
    auto q = b.request(first, left);
    q.on_token = [&](int) {
        left->t_first = 1;
        if (!hold) return true;
        held = true;
        for (int k = 0; k < 500 && (disk_stats(b).restores == 0 || !b.e->af_admin_.pending()); ++k) usleep(10000);
        usleep(50000);
        return false;  // its client has gone
    };
    b.e->enqueue_request(std::move(q));
    while (left->t_first == 0) usleep(100);
    toy_slow_scatter_us = 100000;
    t[2].next(2550, 300);
    const auto r = b.submit(t[2].ask());
    while (toy_scatters < 2) usleep(100);
    hold = true;
    while (!held) usleep(100);
    if (WHAT == Admin::TAG) af_set(AfKnob::AF_GDP_SCAN_BF16, 1);
    const std::string said = admin(b, WHAT == Admin::TAG ? "\"knobs\",\"set\":{\"AF_GDP_WY3\":3}" :
                                      KNOB ? "\"knobs\",\"set\":{\"AF_ALLOC_EXP_US\":691}" : "\"clear_prefixes\"");
    CHECK(has(said, "\"ok\":true"), "%s", said.c_str());
    for (auto* e : {b.e.get(), toy_rank1()}) {
        CHECK((e->prefill_numeric_mode_tag_ != tag) == (WHAT == Admin::TAG), "tag %08x, was %08x", e->prefill_numeric_mode_tag_, tag);
    }
    b.wait({left, r});
    b.expect(t[2].ask(), *r);
    CHECK(KNOB ? r->st.cached_tokens == 0 : r->st.cached_tokens >= had, "%d tokens found", r->st.cached_tokens);
    toy_slow_scatter_us = 0;
    t[2].next(2551, 1500);  // more than AF_SESSION_MIN_GAIN, so it would go to disk
    turn(b, t, true);
    b.finish();
    for (auto& x : t) b.expect(x.ask(), *x.r);
    const auto writes = disk_stats(b).writes;
    CHECK((writes == 0) == KNOB, "%llu prefixes written", static_cast<unsigned long long>(writes));
    for (auto& e : b.e->global_prefixes_) {
        CHECK(e.len == 0 || e.numeric_mode_tag == b.e->prefill_numeric_mode_tag_, "%d tokens with tag %08x keep their pages", e.len, e.numeric_mode_tag);
    }
}

// An admin command clears a prefix while it is copied out, and other requests get its pages at once. What goes to disk under its name must
// not have their rows.
static Ask cleared_prompt() { Ask a; a.prompt = text(2560, 9000); a.max_tokens = 40; return a; }
static void disk_cleared_while_written() {
    Bench b(4);
    b.start();
    wait_ready(b);
    toy_slow_gather_us = 60000;
    const auto r = b.submit(cleared_prompt());
    b.wait({r});
    while (toy_gathers < 3) usleep(100);
    const int before = toy_gathers;
    const std::string said = admin(b, "\"clear_prefixes\"");
    CHECK(has(said, "\"ok\":true"), "%s", said.c_str());
    std::vector<Talk> more(4);
    for (int i = 0; i < 4; ++i) more[i].prompt = text(2570 + i, 3000);
    turn(b, more, true);
    toy_slow_gather_us = 0;
    b.finish();
    std::printf("  cleared after %d copies\n", before);
    b.expect(cleared_prompt(), *r);
    for (auto& x : more) b.expect(x.ask(), *x.r);
}
static void disk_clear_writing() {
    first_life("-disk_cleared_while_written");
    Bench b(4);
    b.start();
    wait_ready(b);
    Talk t;
    t.prompt = cleared_prompt().prompt;
    t.next(2580, 200);
    const auto r = b.submit(t.ask());
    b.wait({r});
    b.finish();
    b.expect(t.ask(), *r);
}

// Writes fail on one rank, now with a full disk and now with an I/O error. No text changes, and nothing half written is used.
static void disk_write_errors() {
    const int rank = atoi(getenv("TOY_RANK"));
    std::atomic<int> n{0};
    toy_on_disk = [&](bool write, int r, const std::string& path) {
        if (!write || r != rank || path.find("/tmp/") == std::string::npos) return 0;
        return ++n == 7 ? EIO : 0;
    };
    Bench b(4);
    b.start();
    auto t = four_talks();
    turn(b, t, false);
    for (int k = 0; k < 300 && disk_stats(b).write_failures == 0; ++k) usleep(10000);
    const TierStats s = disk_stats(b);
    CHECK(s.write_failures == 1, "%llu failures", (unsigned long long)s.write_failures);
    for (int i = 0; i < 4; ++i) t[i].next(2600 + i, 300);
    std::vector<Ask> asked;
    for (auto& x : t) asked.push_back(x.ask());
    turn(b, t, true);
    b.finish();
    close_disk(b);
    for (int i = 0; i < 4; ++i) b.expect(asked[i], *t[i].r);
    for (int r = 0; r < 2; ++r) CHECK(files_in(rank_dir(r) + "/tmp").empty(), "rank %d left files in tmp/", r);
    CHECK(files_in(rank_dir(0) + "/ckpt").size() == files_in(rank_dir(1) + "/ckpt").size());
}

// Clients take turns and each edits the end of its last message. RAM holds a part of them. The rest has to come from disk.
static void disk_rotation() {
    const int clients = atoi(getenv("TOY_CLIENTS")), rounds = 4;
    Bench b(4);
    b.start();
    std::vector<std::vector<int>> stable(clients);
    for (int c = 0; c < clients; ++c) stable[c] = text(3000 + c, 4000);
    long asked = 0, cached = 0, best = 0;
    for (int round = 0; round < rounds; ++round) {
        for (int c = 0; c < clients; ++c) {
            // The transcript so far, then a last message that changes in the next round
            Ask a;
            a.prompt = stable[c];
            a.prompt.push_back(3);  // [INST]
            a.prompt = a.prompt + text(3100 + 100 * round + c, 150);
            a.max_tokens = 30;
            const auto r = b.submit(a);
            b.wait({r});
            b.expect(a, *r);
            // With no pause at all, prefixes leave a pool this small before they are written. The idle engine has to write them by itself.
            int waiting = 1;
            for (int k = 0; k < 12000 && waiting > 0; ++k) {  // a minute, for a disk with other users
                usleep(5000);
                std::lock_guard<std::mutex> l(b.e->queue_mu_);
                waiting = 0;
                for (const auto& e : b.e->global_prefixes_) waiting += e.af_disk == DiskCopy::WANTED || e.af_disk == DiskCopy::WRITING;
            }
            const TierStats d = disk_stats(b);
            CHECK(waiting == 0, "%d prefixes are not written by an idle engine. %d jobs, %llu writes, %llu failed", waiting, d.jobs, (unsigned long long)d.writes,
                  (unsigned long long)d.write_failures);
            if (round > 0) { asked += static_cast<long>(a.prompt.size()); cached += r->st.cached_tokens; best += static_cast<long>(stable[c].size()); }
        }
    }
    const TierStats s = disk_stats(b);
    CHECK(s.write_failures == 0, "%llu failed", (unsigned long long)s.write_failures);
    b.finish();
    std::printf("  %d clients, %d entries and %d pages in RAM: %ld of %ld prompt tokens came from a stored prefix, at best %ld. Disk: %llu checkpoints, "
                "%.0f MB per rank, %llu read, %llu failed, %d left RAM too early\n", clients, static_cast<int>(b.e->global_prefixes_.size()), b.e->kv_pool_.page_capacity, cached,
                asked, best, (unsigned long long)s.checkpoints, s.bytes / 1e6, (unsigned long long)s.restores, (unsigned long long)s.restore_failures, b.e->af_disk_ ? b.e->af_disk_->missed.load() : 0);
    CHECK(cached >= best * 9 / 10);
}

// A long reply holds the pool for much longer than AF_SESSION_RESTORE_MS. A request whose prefix is on disk waits for pages in line, as
// any other does, and still gets its prefix. A small request that came later does not pass it.
static void disk_full_pool() {
    first_life("-disk_first_life");
    auto t = four_talks();
    const int had = static_cast<int>(t[3].prompt.size());
    t[3].next(2700, 200);
    Bench b(8);
    b.start();
    wait_ready(b);
    Ask hold, small;
    hold.prompt = text(2701, 9000);
    hold.max_tokens = 5000;
    hold.stop = {-1};
    hold.token_us = 300;
    small.prompt = text(2702, 300);
    small.max_tokens = 8;
    const auto h = b.submit(hold);
    while (h->t_first == 0) usleep(100);
    const auto x = b.submit(t[3].ask()), s = b.submit(small);
    b.wait({h, x, s});
    const TierStats st = disk_stats(b);
    b.finish();
    b.expect(hold, *h);
    b.expect(t[3].ask(), *x);
    b.expect(small, *s);
    CHECK(x->st.cached_tokens >= had, "%d of %d tokens found, %llu read", x->st.cached_tokens, had, (unsigned long long)st.restores);
    CHECK(s->t_first >= h->t_done, "a later request passed one that waits for pages: %ld, the pool was free at %ld, the first one began at %ld",
          s->t_first, h->t_done, x->t_first);
}

// A cold request at the head waits for pages. One behind it, whose prefix is on disk, must not take them, and loses nothing by it.
static void disk_behind_cold() {
    first_life("-disk_first_life");
    auto t = four_talks();
    const int had = static_cast<int>(t[3].prompt.size());
    t[3].next(2710, 200);
    Bench b(8);
    b.start();
    wait_ready(b);
    Ask hold, head;
    hold.prompt = text(2711, 6000);
    hold.max_tokens = 2500;
    hold.stop = {-1};
    hold.token_us = 200;
    head.prompt = text(2712, 13000);
    head.max_tokens = 200;
    head.stop = {-1};
    head.token_us = 200;
    const auto a = b.submit(hold);
    while (a->t_first == 0) usleep(100);
    const auto h = b.submit(head), x = b.submit(t[3].ask());
    b.wait({a, h, x});
    const TierStats st = disk_stats(b);
    b.finish();
    b.expect(hold, *a);
    b.expect(head, *h);
    b.expect(t[3].ask(), *x);
    CHECK(x->st.cached_tokens >= had, "%d of %d tokens found, %llu read", x->st.cached_tokens, had, (unsigned long long)st.restores);
    CHECK(st.restores == 1 && x->t_first >= h->t_first, "%llu read", (unsigned long long)st.restores);
}

// A prefix has been read and waits for the only slot, when a request that needs the same pages comes to the head of the queue, as a parked
// reply does. Neither may block the other, and neither loses its prefix.
static void disk_passed() {
    const std::string pool = getenv("NC_KV_POOL_PAGES");
    setenv("NC_KV_POOL_PAGES", "256", 1);
    first_life("-disk_first_life");
    setenv("NC_KV_POOL_PAGES", pool.c_str(), 1);
    auto t = four_talks();
    const int had[2] = {static_cast<int>(t[2].prompt.size()), static_cast<int>(t[3].prompt.size())};
    for (int i = 2; i < 4; ++i) t[i].next(2730 + i, 200);
    Bench b(1);
    b.start();
    wait_ready(b);
    Ask hold;
    hold.prompt = text(2735, 300);
    hold.max_tokens = 2000;
    hold.stop = {-1};
    hold.token_us = 2000;
    std::atomic<bool> gone{false};
    hold.cancelled = [&] { return gone.load(); };
    const auto h = b.submit(hold);
    while (h->t_first == 0) usleep(100);
    const auto y = b.submit(t[3].ask());
    for (int k = 0; k < 1000 && disk_stats(b).restores == 0; ++k) usleep(1000);
    CHECK(disk_stats(b).restores == 1);
    auto x = std::make_shared<Reply>();
    {
        ConcurrentRequest q = b.request(t[2].ask(), x);
        b.e->af_disk_prepare(q);
        std::lock_guard<std::mutex> l(b.e->queue_mu_);
        q.af_q.id = ++b.e->af_request_seq_;
        b.e->pending_queue_.push_front(std::move(q));
        b.e->pending_requests_ = 2;
    }
    usleep(50000);
    gone = true;
    b.wait({h, x, y});
    b.finish();
    b.expect(t[2].ask(), *x);
    b.expect(t[3].ask(), *y);
    CHECK(x->st.cached_tokens >= had[0] && y->st.cached_tokens >= had[1], "%d of %d and %d of %d", x->st.cached_tokens, had[0], y->st.cached_tokens, had[1]);
}

// The end of a prompt waits to be written, so the end of the reply 30 tokens later does not need a file. Then the first one leaves RAM
// before its turn comes, and the second one has to go to disk instead.
static void disk_evicted_unwritten() {
    std::atomic<bool> hold{false};
    toy_on_disk = [&](bool write, int r, const std::string&) {
        for (int k = 0; k < 1000 && write && r == 0 && hold; ++k) usleep(10000);
        return 0;
    };
    Bench b(2);
    b.start();
    wait_ready(b);
    hold = true;
    Ask first, a;
    first.prompt = text(2720, 1500);
    a.prompt = text(2721, 2000);
    a.max_tokens = 30;
    a.stop = {-1};
    const auto r0 = b.submit(first);
    b.wait({r0});
    const auto r = b.submit(a);
    b.wait({r});
    int longer = 0;
    {
        std::lock_guard<std::mutex> l(b.e->queue_mu_);  // the scheduler is idle
        for (auto& e : b.e->global_prefixes_) if (e.len > 2000) { longer = e.len; CHECK(e.af_disk == DiskCopy::NO); }
        for (auto& e : b.e->global_prefixes_) if (e.len == 2000) { CHECK(e.af_disk == DiskCopy::WANTED); b.e->clear_global_prefix_entry(e); break; }
    }
    hold = false;
    b.finish();
    std::string ckpt, seg;
    CHECK(longer > 2000 && find_prefix(0, longer, ckpt, seg), "%d tokens", longer);
    CHECK(b.e->af_disk_->missed == 0);
    close_disk(b);
}

// Eight conversations come back at the same time after a restart, and the pool holds about three of them. Small requests keep coming.
static std::vector<Talk> eight_talks() {
    std::vector<Talk> t(8);
    for (int i = 0; i < 8; ++i) t[i].prompt = text(2800 + i, 3000 + 400 * i);
    return t;
}
static void disk_first_eight() {
    Bench b(4);
    b.start();
    wait_ready(b);
    auto t = eight_talks();
    for (size_t i = 0; i < t.size(); ++i) {  // the toy computes faster than it writes, so the next one waits
        b.wait({b.submit(t[i].ask())});
        for (int k = 0; k < 500 && disk_stats(b).writes < i + 1; ++k) usleep(10000);
    }
    b.finish();
    const TierStats s = disk_stats(b);
    CHECK(s.writes >= 8 && s.write_failures == 0, "%llu written, %llu failed", (unsigned long long)s.writes, (unsigned long long)s.write_failures);
}
static void disk_eight_slots() {
    first_life("-disk_first_eight");
    auto t = eight_talks();
    std::vector<int> had;
    for (int i = 0; i < 8; ++i) { had.push_back(static_cast<int>(t[i].prompt.size())); t[i].next(2810 + i, 100 + 30 * i); }
    Bench b(8);
    b.start();
    wait_ready(b);
    std::vector<std::shared_ptr<Reply>> rs;
    std::vector<Ask> asked;
    for (auto& x : t) { asked.push_back(x.ask(300)); asked.back().token_us = 500; asked.back().stop = {-1}; rs.push_back(b.submit(asked.back())); }
    const auto big = rs;
    std::mt19937 rng(28);
    const auto all_big = [&] { std::lock_guard<std::mutex> l(b.m); for (auto& r : big) if (!r->done) return false; return true; };
    int small = 0;
    for (; small < 400 && !all_big(); ++small) {
        Ask a;
        a.prompt = text(2900 + small, 50 + static_cast<int>(rng() % 900));
        a.max_tokens = 10 + static_cast<int>(rng() % 40);
        asked.push_back(a);
        rs.push_back(b.submit(a));
        while (!all_big() && b.e->pending_requests_ > 6) usleep(1000);
    }
    b.wait(rs);
    const TierStats s = disk_stats(b);
    b.finish();
    for (size_t i = 0; i < rs.size(); ++i) b.expect(asked[i], *rs[i]);
    for (int i = 0; i < 8; ++i) CHECK(rs[i]->st.cached_tokens >= had[i], "conversation %d found %d of %d tokens", i, rs[i]->st.cached_tokens, had[i]);
    std::printf("  %d small requests came meanwhile. %llu read, %llu failed\n", small, (unsigned long long)s.restores, (unsigned long long)s.restore_failures);
    CHECK(s.restores == 8, "%llu read", (unsigned long long)s.restores);
}

// Eight long prefixes come from a slow disk one after the other. All of that takes longer than AF_SESSION_RESTORE_MS, no single one does.
// After each read the store syncs its manifest, which is slow too. The next read cannot begin before that.
static void disk_queue() {
    first_life("-disk_first_eight");
    auto t = eight_talks();
    std::vector<int> had;
    for (int i = 0; i < 8; ++i) { had.push_back(static_cast<int>(t[i].prompt.size())); t[i].next(2850 + i, 100); }
    std::atomic<bool> slow{false};
    toy_on_disk = [&](bool write, int r, const std::string& path) {
        if (slow && !write && r == 0 && path.find("/ckpt/") != std::string::npos) usleep(20000);
        if (slow && write && r == 0 && path.find("MANIFEST") != std::string::npos) usleep(60000);
        return 0;
    };
    Bench b(8);
    b.start();
    wait_ready(b);
    slow = true;
    const auto t0 = std::chrono::steady_clock::now();
    turn(b, t, true);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    b.finish();
    close_disk(b);
    std::printf("  %.1f s\n", s);
    for (int i = 0; i < 8; ++i) {
        b.expect(t[i].ask(), *t[i].r);
        CHECK(t[i].r->st.cached_tokens >= had[i], "conversation %d found %d of %d tokens", i, t[i].r->st.cached_tokens, had[i]);
    }
    CHECK(s > 0.8, "the disk was not slow enough for this test: %.1f s", s);
}

// Everything at once in a pool that is too small: persists, restores, evictions, clients that leave, a slow disk that sometimes fails.
static void disk_soak() {
    Bench b(getenv("TOY_SLOTS") ? atoi(getenv("TOY_SLOTS")) : 4);
    std::mt19937 rng(static_cast<unsigned>(atoi(getenv("TOY_SEED"))));
    std::atomic<unsigned> ops{0};
    toy_on_disk = [&](bool write, int r, const std::string&) {
        const unsigned k = ++ops * 2654435761u;
        if ((k >> 8) % 7 == 0) usleep((k >> 12) % 6000);
        return (k >> 4) % 211 == 0 ? (write && r == 0 ? ENOSPC : EIO) : 0;
    };
    b.start();
    std::vector<Talk> t(getenv("TOY_CLIENTS") ? static_cast<size_t>(atoi(getenv("TOY_CLIENTS"))) : 7);
    for (size_t i = 0; i < t.size(); ++i) t[i].prompt = (i % 3 == 0 ? text(4000, 1500) : std::vector<int>{}) + text(4001 + static_cast<int>(i), 300 + rng() % 3500);
    struct Sent { Ask a; std::shared_ptr<Reply> r; bool leaves; std::shared_ptr<std::atomic<bool>> gone; };
    std::vector<Sent> all;
    // How much goes to disk depends on the load of the host, so a slow one gets more rounds
    const auto enough = [&] { const TierStats s = disk_stats(b); return s.writes > 5 && s.restores > 0; };
    for (int round = 0; round < 8 || (round < 40 && !enough()); ++round) {
        if (b.e->af_disk_) { std::lock_guard<std::mutex> l(b.e->af_disk_->tier->mu_); b.e->af_disk_->tier->failures_ = 0; }  // no pause after a failure
        std::vector<std::shared_ptr<Reply>> now;
        for (auto& x : t) {
            if (rng() % 4 == 0) continue;
            Sent s;
            s.a = x.ask(8 + static_cast<int>(rng() % 60));
            s.leaves = rng() % 6 == 0;
            s.gone = std::make_shared<std::atomic<bool>>(false);
            s.a.cancelled = [g = s.gone] { return g->load(); };
            s.r = b.submit(s.a);
            now.push_back(s.r);
            all.push_back(s);
            if (rng() % 3 == 0) usleep(rng() % 20000);
        }
        for (auto& s : all) if (s.leaves) *s.gone = true;
        b.wait(now);
        for (auto& x : t) {
            if (x.prompt.size() > 6000) x.prompt.resize(1500);
            x.next(5000 + static_cast<int>(rng() % 100000), 20 + rng() % 500, 8 + static_cast<int>(rng() % 60));
        }
    }
    const TierStats s = disk_stats(b);
    b.finish();
    close_disk(b);
    int early = 0;
    for (auto& x : all) {
        if (x.leaves && x.r->st.error == "cancelled") { ++early; continue; }
        b.expect(x.a, *x.r, true);
    }
    std::printf("  %zu requests, %d left early. %llu prefixes written, %llu failed. %llu read, %llu failed\n", all.size(), early, (unsigned long long)s.writes,
                (unsigned long long)s.write_failures, (unsigned long long)s.restores, (unsigned long long)s.restore_failures);
    CHECK(s.writes > 5 && s.restores > 0);
}
