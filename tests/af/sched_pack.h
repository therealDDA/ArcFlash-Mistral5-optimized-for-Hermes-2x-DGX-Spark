// Included from the real two-rank scheduler harness. Every enabled case checks actual use of the new path.
static void pack_damage() {
    Bench b(8, 16384, 8192);
    std::vector<Ask> asks;
    for (int n : {90, 31, 32, 255, 256, 257, 511, 983}) asks.push_back(nan_ask(3100 + n, n, 12, n % 2));
    // Reserved token IDs are outside text() and the toy sampler. Hit first, middle and last packed slots,
    // including an interior row that is healthy again when only the last row is inspected.
    asks[1].prompt[0] = 967;
    asks[4].prompt[127] = 968;
    asks[7].prompt.back() = 969;
    toy_on_nan = [](int tok, int pos) {
        return (tok == 967 && !pos) || (tok == 968 && pos == 127) || (tok == 969 && pos == 982);
    };
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    toy_on_nan = nullptr;
    for (int i = 0; i < 8; ++i) {
        if (i != 1 && i != 4 && i != 7) { b.expect(asks[i], *rs[i]); continue; }
        CHECK(rs[i]->toks.empty() && rs[i]->st.error.rfind("numeric_fault", 0) == 0, "victim %d: %s", i, rs[i]->st.error.c_str());
        auto retry = b.submit(asks[i]);
        b.wait({retry});
        b.expect(asks[i], *retry);
        CHECK(!retry->st.cached_tokens, "victim %d retained %d rows", i, retry->st.cached_tokens);
    }
    b.finish();
    CHECK(b.e->af_packed_passes_ == 1 && b.e->af_packed_lanes_ == 7);
    CHECK(b.e->af_packed_faults_ == 3, "%ld damaged packed lanes", b.e->af_packed_faults_);
}

// Reconstruct the session key from the registry without the appended knob.
static uint64_t session_without_pack() {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < static_cast<int>(AfKnob::COUNT_); ++i) {
        const auto k = static_cast<AfKnob>(i);
        if (k == AfKnob::AF_PF_PACK) continue;
        const auto& info = af_info(k);
        if (info.numerics == AfNum::PREFILL_NUM || info.numerics == AfNum::DECODE_NUM ||
            (info.numerics == AfNum::FIX && info.lo == 0 && info.hi == 1))
            h = (h ^ static_cast<uint64_t>(af_get(k) + i + 1)) * 0x100000001b3ull;
    }
    return h;
}

// One or more full-cap packs. The 2049 lane and the first request must both stay outside them.
template<int cap> static void pack_limit() {
    Bench b(8, 16384, 8192);
    CHECK((af_session_numerics() == session_without_pack()) == (cap == 0), "cap %d, wrong disk identity", cap);
    CHECK(bool(af_prefill_num_bits() & (1u << (AF_PREFILL_TAG_BITS - 1))) == (cap != 0), "cap %d, wrong tag", cap);
    std::vector<Ask> asks;
    for (int n : {257, 2048, 2048, 2048, 2048, 2047, 2048, 2049})
        asks.push_back(nan_ask(3200 + static_cast<int>(asks.size()), n, 12));
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    for (int i = 0; i < 8; ++i) b.expect(asks[i], *rs[i]);
    const int passes = cap == 8192 ? 2 : cap == 4096 ? 3 : cap == 4095 ? 1 : 0;
    CHECK(b.e->af_packed_passes_ == passes, "cap %d: %ld passes", cap, b.e->af_packed_passes_);
    CHECK(b.e->af_packed_lanes_ == (passes > 1 ? 6 : 2 * passes), "cap %d: %ld lanes", cap, b.e->af_packed_lanes_);
}

// Cross the page and stable cuts at different rows of the same pass. A checkpoint is reused from an
// unaligned last page after the grouped pass. The ordinary MTP boundary must leave all other hidden rows intact.
static void pack_turns() {
    Bench b(8, 16384, 8192);
    std::vector<Ask> asks{nan_ask(3300, 300, 20)};
    for (int i = 1; i <= 7; ++i) {
        auto a = nan_ask(3300 + i, 590 + 17 * i, 20, i % 2);
        a.prompt[255 + i] = 3;
        a.suffix = 2;
        asks.push_back(a);
    }
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    for (int i = 0; i < 8; ++i) b.expect(asks[i], *rs[i]);
    Ask other = asks[7];
    other.prompt.back() = 901;
    other.prompt[other.prompt.size() - 2] = 902;
    auto r = b.submit(other);
    b.wait({r});
    b.expect(other, *r);
    b.finish();
    CHECK(r->st.cached_tokens == static_cast<int>(other.prompt.size()) - 2, "restored %d", r->st.cached_tokens);
    CHECK(b.e->af_packed_passes_ == 3 && b.e->af_packed_lanes_ == 21, "%ld passes %ld lanes",
          b.e->af_packed_passes_, b.e->af_packed_lanes_);
}

// Start the burst with independent extensions of the same partial page, including a single-row extension.
static void pack_restore() {
    Bench b(8, 16384, 8192);
    const Ask seed = nan_ask(3400, 311, 1);
    std::vector<Ask> asks{seed, nan_ask(3401, 371, 12)};
    for (int n : {1, 2, 31, 32, 257, 1492}) {
        Ask a = nan_ask(3401 + n, n, 12);
        a.prompt = seed.prompt + a.prompt;
        asks.push_back(a);
    }
    auto first = b.submit(seed);
    b.start();
    b.wait({first});
    b.expect(seed, *first);
    // Hold the first block until the wave has arrived, as in burst_after_idle().
    std::atomic<bool> hit{false}, sent{false};
    toy_on_block = [&](int, int, int, int) { if (!hit.exchange(true)) while (!sent) std::this_thread::yield(); };
    const auto rs = submit_all(b, std::vector<Ask>(asks.begin() + 1, asks.end()));
    sent = true;
    b.wait(rs);
    b.finish();
    toy_on_block = nullptr;
    for (int i = 1; i < 8; ++i) {
        b.expect(asks[i], *rs[i - 1]);
        if (i > 1) CHECK(rs[i - 1]->st.cached_tokens == 311, "extension %d hit %d", i, rs[i - 1]->st.cached_tokens);
    }
    CHECK(b.e->af_packed_passes_ && b.e->af_packed_lanes_ == 6, "%ld lanes", b.e->af_packed_lanes_);
}

// Reproduce the request counts, lengths, direct-answer cut and reply length of bench/suites.py::crosstalk.
// The toy oracle checks the whole reply, every stored prefix, both MTP states and both ranks on each wave.
template<int clients> static void pack_crosstalk() {
    constexpr int lengths[] = {25, 1500, 60, 3000, 150, 2100, 400, 900};
    Bench b(8, 16384, 8192);
    for (int wave = 0; wave < 3; ++wave) {
        std::vector<Ask> asks;
        for (int j = 0; j < clients; ++j) {
            Ask a = nan_ask(3500 + 32 * wave + j, lengths[j % 8], 32, j % 2);
            a.suffix = 2;
            asks.push_back(std::move(a));
        }
        const auto rs = submit_all(b, asks);
        if (!wave) b.start();
        b.wait(rs);
        for (int j = 0; j < clients; ++j) b.expect(asks[j], *rs[j]);
    }
    b.finish();
    std::printf("  %d clients, %d checked replies, %ld passes, %ld packed lanes\n",
                clients, 3 * clients, b.e->af_packed_passes_, b.e->af_packed_lanes_);
    CHECK(b.e->af_packed_passes_ > 0 && b.e->af_packed_lanes_ >= 2 && !b.e->af_packed_faults_);
}

// A client goes away in the middle of a held chunk. Save its own exact turn, not another lane's last row.
static void pack_cancel() {
    Bench b(8, 16384, 8192);
    auto asks = shorts(3600, 8, 12);
    auto& a = asks[3];
    a.prompt[407] = 3;
    std::atomic<bool> gone{false};
    a.cancelled = [&] { return gone.load(); };
    toy_on_block = [&](int, int pos, int rows, int block) { if (!pos && rows == 408 && block == 1) gone = true; };
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    for (int i = 0; i < 8; ++i) if (i != 3) b.expect(asks[i], *rs[i]);
    CHECK(gone && rs[3]->toks.empty() && rs[3]->st.error == "cancelled");
    a.cancelled = nullptr;
    auto retry = b.submit(a);
    b.wait({retry});
    b.finish();
    toy_on_block = nullptr;
    b.expect(a, *retry);
    CHECK(retry->st.cached_tokens == 408, "restored %d", retry->st.cached_tokens);
    CHECK(b.e->af_packed_passes_ == 1 && b.e->af_packed_lanes_ == 7);
}

// The existing 200 ms hold admits three 983-token prompts after the first. Grouping must not multiply that allowance.
static void pack_budget() {
    Bench b(8, 16384, 8192);
    const auto asks = shorts(3650, 8);
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    for (int i = 0; i < 8; ++i) {
        b.expect(asks[i], *rs[i]);
        CHECK((rs[i]->s_first == 0) == (i <= 3), "request %d started after %ld steps", i, rs[i]->s_first);
    }
    CHECK(b.e->af_packed_passes_ == 1 && b.e->af_packed_lanes_ == 3 && b.e->af_held_rounds_ == 1);
}

// Fewer pages than all requests need simultaneously. Slots are reused while writing. All reference counts
// and pre-existing prefixes must remain valid even when the packer can reserve no group.
static void pack_pressure() {
    Bench b(8, 16384, 8192);
    auto asks = shorts(3700, 24, 15, 525);
    for (size_t i = 0; i < asks.size(); ++i) if (i % 3 == 1) asks[i].suffix = 2;
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    for (size_t i = 0; i < asks.size(); ++i) b.expect(asks[i], *rs[i]);
    CHECK(b.e->af_packed_passes_ > 0 && !b.e->af_packed_faults_);
}

// max's hold, share, order and checkpoints, with upstream's small batch left on.
// A short direct-answer request must keep the old, pre-hold batch. Each other
// case exercises the new trunk before checking the complete replies.
template<int clients, int cap, int kind> static void pack_bench() {
    Bench b(8, 16384, 8192);
    auto asks = shorts(3800 + kind * 20, clients, 20, kind == 3 ? 200 : 983);
    for (auto& q : asks) {
        if (kind == 1 || kind == 3) q.suffix = 2;
        if (kind == 2) q.prompt[599] = 3;
    }
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    for (int i = 0; i < clients; ++i) {
        b.expect(asks[i], *rs[i]);
        // The harness counts upstream's small speculative prefill as a step.
        CHECK(rs[i]->s_first == (kind == 3 ? 1 : 0), "client %d started after %ld steps", i, rs[i]->s_first);
    }
    CHECK(!b.e->af_packed_faults_);
    const int passes = kind == 3 ? 0 : (kind ? 2 : 1) * (cap == 4096 && clients == 8 && kind != 2 ? 2 : 1);
    const int lanes = kind == 3 ? 0 : (clients - 1) * (kind ? 2 : 1);
    CHECK(b.e->af_packed_passes_ == passes && b.e->af_packed_lanes_ == lanes,
          "expected %d passes and %d lanes, got %ld and %ld", passes, lanes, b.e->af_packed_passes_, b.e->af_packed_lanes_);
}

// The first token callback of a held request adds another request. It belongs to a later epoch.
static void pack_late() {
    Bench b(8, 16384, 8192);
    auto asks = shorts(3950, 8);
    std::vector<std::shared_ptr<Reply>> rs(asks.size());
    for (int i = 1; i <= 3; ++i) asks[i].hook = [&, i] { rs[i + 4] = b.submit(asks[i + 4]); };
    for (int i = 0; i < 5; ++i) rs[i] = b.submit(asks[i]);
    b.start();
    for (size_t i = 0; i < asks.size(); ++i) b.wait({rs[i]});
    b.finish();
    for (int i = 0; i < 8; ++i) {
        b.expect(asks[i], *rs[i]);
        CHECK((rs[i]->s_first == 0) == (i < 5), "late membership at %d", i);
    }
    CHECK(b.e->af_packed_passes_ == 1 && b.e->af_packed_lanes_ == 4);
}
