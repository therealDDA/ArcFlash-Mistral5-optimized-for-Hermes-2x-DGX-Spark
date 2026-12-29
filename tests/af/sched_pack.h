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
    CHECK(b.e->af_packed_passes_.load() == 1 && b.e->af_packed_lanes_.load() == 7);
    CHECK(b.e->af_packed_faults_.load() == 3, "%ld damaged packed lanes", b.e->af_packed_faults_.load());
    CHECK(b.e->af_health_fields().find("\"af_packed_passes\":1,\"af_packed_lanes\":7,\"af_packed_faults\":3") != std::string::npos);
}

// Reconstruct the session key from the registry without the appended knob. Like every knob at its off value it must leave no trace.
static uint64_t session_without_pack(uint32_t tag) {
    uint64_t h = (0xcbf29ce484222325ull ^ tag) * 0x100000001b3ull;
    for (int i = 0; i < static_cast<int>(AfKnob::COUNT_); ++i) {
        const auto k = static_cast<AfKnob>(i);
        const auto& info = af_info(k);
        if (k == AfKnob::AF_PF_PACK || af_get(k) == info.off) continue;
        if (info.numerics == AfNum::PREFILL_NUM || info.numerics == AfNum::DECODE_NUM ||
            (info.numerics == AfNum::FIX && info.lo == 0 && info.hi == 1))
            for (int64_t v : {static_cast<int64_t>(i), af_get(k)}) h = (h ^ static_cast<uint64_t>(v)) * 0x100000001b3ull;
    }
    return h;
}

// One or more full-cap packs. The 2049 lane and the first request must both stay outside them.
template<int cap> static void pack_limit() {
    Bench b(8, 16384, 8192);
    const uint32_t tag = b.e->prefill_numeric_mode_tag_;
    CHECK(af_session_knob(AfKnob::AF_PF_PACK) == (cap != 0), "cap %d, wrong lines in the disk identity", cap);
    CHECK((af_session_numerics(tag) == session_without_pack(tag)) == (cap == 0), "cap %d, wrong disk identity", cap);
    uint32_t pack_bit = 0;
    for (int i = 0, b = 0; i < static_cast<int>(AfKnob::COUNT_); ++i) {
        const auto k = static_cast<AfKnob>(i);
        if (af_info(k).numerics != AfNum::PREFILL_NUM) continue;
        if (k == AfKnob::AF_PF_PACK) { pack_bit = 1u << b; break; }
        ++b;
    }
    CHECK(pack_bit != 0 && bool(af_prefill_num_bits() & pack_bit) == (cap != 0), "cap %d, wrong bits", cap);
    CHECK(bool(tag & af_mode_tag(0, pack_bit)) == (cap != 0), "cap %d, wrong tag %08x", cap, tag);
    std::vector<Ask> asks;
    for (int n : {257, 2048, 2048, 2048, 2048, 2047, 2048, 2049})
        asks.push_back(nan_ask(3200 + static_cast<int>(asks.size()), n, 12));
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    for (int i = 0; i < 8; ++i) b.expect(asks[i], *rs[i]);
    const int passes = cap == 8192 ? 2 : cap == 4096 ? 3 : cap == 4095 ? 1 : 0;
    CHECK(b.e->af_packed_passes_.load() == passes, "cap %d: %ld passes", cap, b.e->af_packed_passes_.load());
    CHECK(b.e->af_packed_lanes_.load() == (passes > 1 ? 6 : 2 * passes), "cap %d: %ld lanes", cap, b.e->af_packed_lanes_.load());
    if (cap == 0) {
        const auto h = b.e->af_health_fields();
        CHECK(!h.empty() && h.find("af_packed_") == std::string::npos);
    }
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
    CHECK(b.e->af_packed_passes_.load() == 3 && b.e->af_packed_lanes_.load() == 21, "%ld passes %ld lanes",
          b.e->af_packed_passes_.load(), b.e->af_packed_lanes_.load());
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
    CHECK(b.e->af_packed_passes_.load() && b.e->af_packed_lanes_.load() == 6, "%ld lanes", b.e->af_packed_lanes_.load());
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
                clients, 3 * clients, b.e->af_packed_passes_.load(), b.e->af_packed_lanes_.load());
    CHECK(b.e->af_packed_passes_.load() > 0 && b.e->af_packed_lanes_.load() >= 2 && !b.e->af_packed_faults_.load());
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
    CHECK(b.e->af_packed_passes_.load() == 1 && b.e->af_packed_lanes_.load() == 7);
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
    CHECK(b.e->af_packed_passes_.load() == 1 && b.e->af_packed_lanes_.load() == 3 && b.e->af_held_rounds_ == 1);
}

// At 500 ms there is room for seven 981-row pieces and seven small tails, but not seven more whole
// prompts. The cap also forces the rest of the first group and the start of the next one to share a pass.
static void pack_credit() {
    Bench b(8, 16384, 8192);
    auto asks = shorts(3660, 8, 20, 983);
    for (auto& a : asks) a.suffix = 2;
    const auto rs = submit_all(b, asks);
    b.start();
    b.wait(rs);
    b.finish();
    print_starts("packed cuts", rs);
    for (int i = 0; i < 8; ++i) {
        b.expect(asks[i], *rs[i]);
        CHECK(rs[i]->s_first == 0, "client %d started after %ld steps", i, rs[i]->s_first);
    }
    const auto h = b.e->af_health_fields();
    CHECK(h.find("\"af_packed_passes\":3,\"af_packed_lanes\":14,\"af_packed_faults\":0") != std::string::npos, "%s", h.c_str());
    CHECK(b.e->af_held_rounds_ == 3);
}

// A cold stored prefix owns ten of the 24 pages. Four live prompts need 16, so a pass with the last
// three can only run if planning counts reclaimable pages and the normal allocator actually evicts.
static void pack_reclaim() {
    Bench b(4, 16384, 8192);
    const auto seed = shorts(3670, 1, 1, 2531).front();
    auto asks = shorts(3671, 4, 12, 983);
    int free = -1;
    asks[0].hook = [&] { free = b.e->kv_pool_.free_page_count(); };
    std::atomic<bool> sent{false};
    toy_on_block = [&](int, int, int rows, int) {
        if (rows == 983) while (!sent) std::this_thread::yield();
    };
    const auto first = b.submit(seed);
    b.start();
    b.wait({first});
    b.expect(seed, *first);
    const auto rs = submit_all(b, asks);
    sent = true;
    b.wait(rs);
    b.finish();
    toy_on_block = nullptr;
    for (int i = 0; i < 4; ++i) b.expect(asks[i], *rs[i]);
    CHECK(free >= 0 && free < 12, "%d free for the three held prompts", free);
    CHECK(b.e->af_packed_passes_.load() == 1 && b.e->af_packed_lanes_.load() == 3, "%ld lanes", b.e->af_packed_lanes_.load());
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
    CHECK(b.e->af_packed_passes_.load() > 0 && !b.e->af_packed_faults_.load());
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
    CHECK(!b.e->af_packed_faults_.load());
    const int passes = kind == 3 ? 0 : (kind ? 2 : 1) * (cap == 4096 && clients == 8 && kind != 2 ? 2 : 1);
    const int lanes = kind == 3 ? 0 : (clients - 1) * (kind ? 2 : 1);
    CHECK(b.e->af_packed_passes_.load() == passes && b.e->af_packed_lanes_.load() == lanes,
          "expected %d passes and %d lanes, got %ld and %ld", passes, lanes, b.e->af_packed_passes_.load(), b.e->af_packed_lanes_.load());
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
    CHECK(b.e->af_packed_passes_.load() == 1 && b.e->af_packed_lanes_.load() == 4);
}
