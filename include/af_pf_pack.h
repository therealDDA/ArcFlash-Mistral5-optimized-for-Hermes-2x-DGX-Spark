#pragma once
// Short held prompts. Host only so the scheduler and wire checks can be exhaustively tested without a GPU.
#include "nc_prefill_chunk.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace nc {

constexpr int AF_PACK_LANES = 8;
constexpr int AF_PACK_ROWS  = 8192;
constexpr int AF_PACK_SHORT = 2048;  // also the limit of the unfused GDP convolution temporary
constexpr int AF_PACK_RANGE = 32;    // FORWARD_TRUNK_RANGE e, no other options legal
constexpr int AF_PACK_LOCAL = 8;     // FORWARD_MTP_CACHE_ONLY d, e is the first local hidden row

struct AfPackLimits {
    int rows, end, slots, blocks;
    bool fits(int slot, int start, int n) const {
        const int stop = std::min(end, AF_PACK_SHORT);
        return slot >= 0 && slot < slots && start >= 0 && start < stop && n > 0 && n <= stop - start;
    }
};

struct AfPackPiece {
    int rows = 0;
    bool next_last = false;
    bool tail = false;
};

// Only whole, short, idle pieces. A long prompt cannot join simply because its next cut is close.
// All remaining rows fit the single-request chunk. Thus no balance or lookahead path applies.
inline AfPackPiece af_pack_piece(int pos, int prompt, int chunk, int limit, int forced, int stable, int turn, bool turns) {
    if (pos < 0 || pos >= prompt || prompt > std::min(limit, AF_PACK_SHORT) || prompt - pos > chunk) return {};
    const int target = turns && stable > pos ? std::min(stable, prompt) : prompt;
    const int n = turns ? next_prefill_chunk_len(pos, target, chunk, turn) : prompt - pos;
    const int end = forced > pos ? std::min(pos + n, forced) : pos + n;
    return {end - pos, end < prompt && target - end <= chunk, turns && end < prompt && (end == stable || end == turn)};
}

// Identical layout to a position word followed by n TpLaneWire records. Decode by copy, never by an unaligned cast.
template<class Wire>
struct AfPackWire {
    int32_t pos;
    Wire lane[AF_PACK_LANES];
    static constexpr size_t bytes(int n) {
        static_assert(std::is_trivially_copyable<Wire>::value && sizeof(Wire) == 4 * sizeof(int32_t));
        static_assert(offsetof(AfPackWire, lane) == sizeof(int32_t));
        return sizeof(int32_t) + static_cast<size_t>(n) * sizeof(Wire);
    }
};

template<class Lane>
struct AfPfPlan {
    int n = 0;
    int rows = 0;
    Lane lane[AF_PACK_LANES]{};

    int find(int slot) const {
        for (int i = 0; i < n; ++i) if (lane[i].slot_id == slot) return i;
        return -1;
    }
    bool fits(AfPackLimits lim, int slot, int pos, int count) const {
        return n < AF_PACK_LANES && lim.rows > 0 && lim.fits(slot, pos, count) && find(slot) < 0 &&
               count <= std::min(lim.rows, AF_PACK_ROWS) - rows;
    }
    bool append(AfPackLimits lim, int slot, int pos, int count) {
        if (!fits(lim, slot, pos, count)) return false;
        lane[n++] = Lane{slot, rows, count, pos};
        rows += count;
        return true;
    }
    bool valid(AfPackLimits lim, int leader, int total) const {
        if (n < 2 || n > AF_PACK_LANES || rows != total || lane[0].slot_id != leader) return false;
        AfPfPlan copy;
        for (int i = 0; i < n; ++i) {
            const auto& x = lane[i];
            if (x.row0 != copy.rows || !copy.append(lim, x.slot_id, x.start_pos, x.rows)) return false;
        }
        return copy.rows == rows;
    }
    template<class Header, class Wire>
    void encode(Header& h, AfPackWire<Wire>& w) const {
        h.e = AF_PACK_RANGE;
        h.payload_bytes = static_cast<uint32_t>(w.bytes(n));
        w.pos = lane[0].start_pos;
        for (int i = 0; i < n; ++i) {
            const auto& x = lane[i];
            w.lane[i] = Wire{x.slot_id, x.row0, x.rows, x.start_pos};
        }
    }
    template<class Wire, class Header>
    bool decode(AfPackLimits lim, const Header& h, const void* buf, size_t len) {
        AfPackWire<Wire> w{};
        if (!buf || h.e != AF_PACK_RANGE || h.c != 0 || h.d != lim.blocks || lim.blocks <= 0 ||
            len != h.payload_bytes || len < w.bytes(2) || len > w.bytes(AF_PACK_LANES) ||
            (len - sizeof(int32_t)) % sizeof(Wire) != 0) return false;
        std::memcpy(&w, buf, len);
        AfPfPlan tmp;
        if (w.pos != w.lane[0].start_pos || w.lane[0].slot_id != h.a) return false;
        const int count = static_cast<int>((len - sizeof(int32_t)) / sizeof(Wire));
        for (int i = 0; i < count; ++i) {
            const auto& x = w.lane[i];
            if (x.row0 != tmp.rows || !tmp.append(lim, x.slot_id, x.start_pos, x.rows)) return false;
        }
        if (tmp.rows != h.b) return false;
        *this = tmp;
        return true;
    }

    // The cross-chunk token used the previous hidden of this same session. The remaining rows must now use
    // [row0, row0 + rows - 1) of the just-finished trunk, with one position left for the next boundary.
    bool interior(int slot, int pos, int row0, int count) const {
        const int k = find(slot);
        return k >= 0 && count > 0 && lane[k].rows - 1 == count && lane[k].row0 == row0 && lane[k].start_pos == pos;
    }
};

// One admission-order prefix of the already held burst. Don't touch another slot's page table until the
// complete group fits. Publication can copy a page even when a cut lands exactly at a page boundary.
template<class Lane>
struct AfHeldPack {
    AfPfPlan<Lane> plan;
    AfPackPiece piece[AF_PACK_LANES]{};
    double credit_ms[AF_PACK_LANES]{};
    int pages = 0;
    double ms = 0;
    template<class Enough>
    bool add(AfPackLimits lim, int slot, int pos, int prompt, AfPackPiece cut, int page_tokens, int owned,
             Enough enough, double cost, double remaining) {
        if (page_tokens <= 0 || prompt > lim.end || prompt > AF_PACK_SHORT || prompt <= pos || pos < 0 ||
            owned < 0 || !(cost >= 0 && ms + cost <= remaining) || cut.rows < 1 || cut.rows > prompt - pos) return false;
        const int want = 1 + (prompt + 1) / page_tokens;
        const int extra = std::max(0, want - owned) + 1;
        if (!plan.fits(lim, slot, pos, cut.rows) || !enough(pages + extra)) return false;
        plan.append(lim, slot, pos, cut.rows);
        piece[plan.n - 1] = cut;
        // Admission reserves the rest of this lane. Credit just the fraction that actually ran.
        credit_ms[plan.n - 1] = cost * cut.rows / (prompt - pos);
        pages += extra;
        ms += cost;
        return true;
    }
};

} // namespace nc
