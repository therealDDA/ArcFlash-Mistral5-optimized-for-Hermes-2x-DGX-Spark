#include "af_pf_pack.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace nc;

#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "pack check failed at %d: %s\n", __LINE__, #ok); std::abort(); } } while (false)
struct Lane { int slot_id, row0, rows, start_pos; };
struct Wire { int32_t slot_id, row0, rows, start_pos; };
struct Header { int a = 0, b = 0, c = 0, d = 52, e = 0; uint32_t payload_bytes = 0; };
using Packet = AfPackWire<Wire>;
using Plan = AfPfPlan<Lane>;
static constexpr AfPackLimits lim{8192, 2048, 32, 52};

static int roundtrips() {
    int tests = 0;
    for (int n = 2; n <= 8; ++n) {
        std::array<int, 8> order{3, 17, 2, 0, 9, 5, 31, 1};
        std::sort(order.begin(), order.begin() + n);
        do {
            Plan plan;
            for (int i = 0; i < n; ++i) CHECK(plan.append(lim, order[i], i * 9, 1024));
            Header h;
            h.a = order[0];
            h.b = plan.rows;
            CHECK(plan.valid(lim, h.a, h.b));
            if (n == 8) CHECK(plan.rows == AF_PACK_ROWS && !plan.append(lim, 11, 0, 1));
            Packet w{};
            plan.encode(h, w);
            CHECK(h.e == 32 && h.payload_bytes == 4 + 16u * n);
            // Unaligned receive storage. No native pointer to a Wire can be formed from it.
            uint8_t raw[1 + sizeof(Packet)]{};
            std::memcpy(raw + 1, &w, h.payload_bytes);
            Plan recv;
            CHECK(recv.decode<Wire>(lim, h, raw + 1, h.payload_bytes));
            CHECK(recv.n == n && recv.valid(lim, h.a, h.b));
            for (int i = 0; i < n; ++i) {
                const auto& x = recv.lane[i];
                CHECK(x.slot_id == order[i] && x.start_pos == i * 9 && x.row0 == i * 1024);
                CHECK(recv.interior(x.slot_id, x.start_pos, x.row0, 1023));
                CHECK(!recv.interior(x.slot_id, x.start_pos, x.row0 + 1, 1023));
                CHECK(!recv.interior(x.slot_id, x.start_pos + 1, x.row0, 1023));
                CHECK(!recv.interior(x.slot_id, x.start_pos, x.row0, 1024));
            }
            ++tests;
        } while (std::next_permutation(order.begin(), order.begin() + n));
    }
    return tests;
}

static void malformed() {
    Plan p;
    CHECK(p.append(lim, 7, 1, 31));
    CHECK(!p.valid(lim, 7, 31));
    CHECK(!p.append(lim, 7, 1, 32));
    CHECK(p.append(lim, 0, 2016, 32));
    CHECK(p.append(lim, 9, 2047, 1));
    Header h;
    h.a = 7;
    h.b = 64;
    Packet w{};
    p.encode(h, w);
    Plan received;
    const auto bad = [&](const auto& pkt, const Header& header) {
        CHECK(!received.decode<Wire>(lim, header, &pkt, header.payload_bytes));
        CHECK(!received.n);
    };
    CHECK(!received.decode<Wire>(lim, h, nullptr, h.payload_bytes));
    CHECK(!received.decode<Wire>(lim, h, &w, h.payload_bytes + 1));
    for (int i = 0; i <= 145; ++i) {
        Header k = h;
        k.payload_bytes = i;
        if (k.payload_bytes != h.payload_bytes) bad(w, k);
    }
    for (int bit = 0; bit < 31; ++bit) { auto k = h; k.e ^= (1 << bit); bad(w, k); }
    for (int v : {-1, 0, 1, 2, 31, 32, 63, 65, 2049, INT_MIN, INT_MAX}) {
        auto k = h; k.b = v; bad(w, k);
        k = h; k.a = v; bad(w, k);
        k = h; k.d = v; bad(w, k);
        if (v) { k = h; k.c = v; bad(w, k); }
        auto z = w; z.lane[1].rows = v; if (v != 32) bad(z, h);
        z = w; z.lane[1].row0 = v; if (v != 31) bad(z, h);
        z = w; z.lane[0].start_pos = v; if (v != 1) bad(z, h);
        if (v < 0 || v >= 32) { z = w; z.lane[2].slot_id = v; bad(z, h); }
    }
    auto z = w; z.lane[1].slot_id = 7; bad(z, h);
    z = w; z.lane[2].start_pos = 2048; bad(z, h);
    z = w; z.pos = 0; bad(z, h);
    for (int cap : {0, 1, 63, 64, 65}) {
        auto local = lim;
        local.rows = cap;
        CHECK(received.decode<Wire>(local, h, &w, h.payload_bytes) == (cap >= 64));
    }
    CHECK(!received.interior(9, 2047, 63, 0));
    CHECK(!received.interior(17, 0, 0, 7));
}

static int cuts() {
    int n = 0;
    for (int end : {1, 31, 32, 33, 255, 256, 257, 512, 983, 1023, 1024, 2047, 2048, 2049}) {
        for (int pos : {0, 1, 30, 31, 255, 256, 257, end - 1, end}) {
            for (int a : {-1, 0, 1, pos, pos+1, end-1, end, end+1})
            for (int b : {-1, pos, 7, 32, 257, end-2, end})
            for (int c : {-1, pos, 5, 31, 256, end-1, end})
            for (bool turns : {false, true}) {
                const auto cut = af_pack_piece(pos, end, 8192, 2048, a, b, c, turns);
                ++n;
                if (pos >= end || end > 2048) { CHECK(!cut.rows); continue; }
                int target = end;
                for (int v : {a, turns ? b : -1, turns ? c : -1}) if (v > pos && v < target) target = v;
                CHECK(cut.rows == target - pos && cut.next_last == (target < end));
                CHECK(cut.tail == (turns && target < end && (target == b || target == c)));
            }
        }
    }
    CHECK(!af_pack_piece(1, 2050, 2048, 2048, 10, 20, 30, true).rows);
    CHECK(!af_pack_piece(0, 1024, 1023, 2048, 10, 20, 30, true).rows);
    CHECK(!af_pack_piece(0, 1025, 1025, 1024, 10, 20, 30, true).rows);
    return n;
}

static void held() {
    AfHeldPack<Lane> h;
    auto room = [](int free) { return [=](int want) { return want <= free; }; };
    auto first = af_pack_piece(1, 512, 8192, 2048, -1, 256, -1, true);
    // Aligned cut, one new page and one publication copy. A refusal must leave the plan untouched.
    CHECK(!h.add(lim, 1, 1, 512, first, 256, 2, room(1), 400, 800));
    CHECK(h.pages == 0 && h.plan.n == 0 && h.ms == 0);
    CHECK(h.add(lim, 1, 1, 512, first, 256, 2, room(2), 400, 800));
    CHECK(h.pages == 2 && h.ms == 400 && h.plan.n == 1 && h.plan.rows == 255);
    CHECK(h.credit_ms[0] == 400.0 * 255 / 511);
    auto next = af_pack_piece(0, 257, 8192, 2048, -1, -1, -1, false);
    for (double cost : {400.01, -1., std::numeric_limits<double>::quiet_NaN()})
        CHECK(!h.add(lim, 2, 0, 257, next, 256, 1, room(4), cost, 800));
    CHECK(!h.add(lim, 2, 0, 257, next, 256, 1, room(3), 400, 800));  // growth plus partial-page clone
    CHECK(!h.add(lim, 1, 0, 257, next, 256, 1, room(4), 400, 800));
    CHECK(h.pages == 2 && h.ms == 400 && h.plan.n == 1 && h.plan.rows == 255);
    CHECK(h.add(lim, 2, 0, 257, next, 256, 1, room(4), 400, 800));
    CHECK(h.pages == 4 && h.ms == 800 && h.plan.n == 2 && h.plan.rows == 512);
    CHECK(h.credit_ms[0] == 400.0 * 255 / 511 && h.credit_ms[1] == 400);
    CHECK(h.piece[0].tail && h.piece[0].next_last && !h.piece[1].tail && !h.piece[1].next_last);
}

int main() {
    malformed();
    held();
    std::printf("prefill pack: %d permutations, %d cut combinations, wire and hold controls passed\n", roundtrips(), cuts());
}
