#include "af_scratch_arena.h"

#include <algorithm>
#include <cstring>

namespace nc {
namespace {

constexpr uint32_t BASE = AF_AR_BASE, KVS = AF_AR_KVS, EARLY = AF_AR_EARLY, SEQ = AF_AR_SEQ, VIS = AF_AR_VIS, PAUSE = AF_AR_PAUSE,
                   SLIM = AF_AR_SLIM, SEQSLIM = AF_AR_SEQSLIM, WACC = AF_AR_WACC;
constexpr uint32_t PLAIN = AF_AR_PLAIN, PERSIST = AF_AR_PERSIST, EXT = AF_AR_EXT, EXCL = AF_AR_EXCL, SEQFULL = AF_AR_SEQFULL,
                   PAUSED = AF_AR_PAUSED, SLIM4K = AF_AR_SLIM4K, WACCFULL = AF_AR_WACCFULL, WACC32 = AF_AR_WACC32;
static_assert((BASE | KVS | EARLY | SEQ | VIS | PAUSE | SLIM | SEQSLIM | WACC) == AF_AR_ALL && PLAIN == 0, "arena features");

constexpr AfArenaBufDef kBufs[] = {
#define AF_ABUF(name, row_bytes, rows, fixed_bytes, feature, flags, help) {#name, row_bytes, rows, fixed_bytes, feature, flags, help},
#include "af_arena.def"
};
constexpr AfArenaPhaseDef kPhases[] = {
#define AF_APHASE(name, feature, next, uses, help) {#name, feature, next, uses, help},
#include "af_arena.def"
};
static_assert(AF_BUF_COUNT <= 64, "the arena uses one 64 bit mask per phase");
static_assert((PERSIST | EXT | EXCL | SEQFULL | PAUSED | SLIM4K | WACCFULL | WACC32) == 255, "arena flags");

std::vector<std::string> split(const char* s) {
    std::vector<std::string> out;
    std::string cur;
    for (; *s != '\0'; ++s) {
        if (*s == ' ') { if (!cur.empty()) out.push_back(cur); cur.clear(); }
        else cur += *s;
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

inline uint64_t bit(int i) { return 1ULL << i; }
inline uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

std::string item_list(const AfArenaProblem& p, uint64_t mask) {
    std::string s;
    for (size_t i = 0; i < p.items.size(); ++i) {
        if (mask & bit(static_cast<int>(i))) { if (!s.empty()) s += ' '; s += p.items[i].name; }
    }
    return s;
}

// Bytes of a and b that must not overlap. Both 0 = no constraint.
struct PairSize { uint64_t a = 0, b = 0; };

PairSize pair_size(const AfArenaItem& a, const AfArenaItem& b, bool together) {
    if (together) return {a.full, b.full};
    if ((a.flags | b.flags) & AF_AR_EXCL) return {};
    return {(a.flags & AF_AR_PERSIST) ? a.full : a.small, (b.flags & AF_AR_PERSIST) ? b.full : b.small};
}

} // namespace

const AfArenaBufDef&   af_arena_buf(int i) { return kBufs[i]; }
const AfArenaPhaseDef& af_arena_phase(int i) { return kPhases[i]; }

int af_arena_find_buf(const std::string& name) {
    for (int i = 0; i < AF_BUF_COUNT; ++i) if (name == kBufs[i].name) return i;
    return -1;
}
int af_arena_find_phase(const std::string& name) {
    for (int i = 0; i < AF_PHASE_COUNT; ++i) if (name == kPhases[i].name) return i;
    return -1;
}

bool af_arena_liveness(const AfArenaProblem& p, AfArenaPlan& plan, std::string& err) {
    const int n = static_cast<int>(p.items.size()), m = static_cast<int>(p.stages.size());
    if (n > 64) { err = "more than 64 arena items"; return false; }
    uint64_t persist = 0;
    for (int i = 0; i < n; ++i) if (p.items[i].flags & AF_AR_PERSIST) persist |= bit(i);
    plan.live_in.assign(m, 0);
    plan.occupied.assign(m, 0);
    auto live_out = [&](int s) {
        uint64_t o = 0;
        for (int q : p.stages[s].next) o |= plan.live_in[q];
        return o;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (int s = m - 1; s >= 0; --s) {
            const auto& st = p.stages[s];
            const uint64_t in = st.reads | (live_out(s) & ~(st.writes | st.scratch));
            if (in != plan.live_in[s]) { plan.live_in[s] = in; changed = true; }
        }
    }
    for (int s = 0; s < m; ++s) {
        const auto& st = p.stages[s];
        const uint64_t out = live_out(s);
        if (const uint64_t bad = out & st.scratch) {
            err = "phase " + st.name + " leaves undefined content that is read later: " + item_list(p, bad);
            return false;
        }
        if (st.boundary) {
            if (const uint64_t bad = plan.live_in[s] & ~persist) {
                err = "content is read before any phase writes it (seen at " + st.name + "): " + item_list(p, bad);
                return false;
            }
        }
        plan.occupied[s] = plan.live_in[s] | out | st.writes | st.scratch | st.reads;
    }
    plan.floor = 0;
    plan.floor_stage = -1;
    for (int s = 0; s < m; ++s) {
        uint64_t sum = 0;
        for (int i = 0; i < n; ++i) if (plan.occupied[s] & bit(i)) sum += p.items[i].full;
        if (sum > plan.floor) { plan.floor = sum; plan.floor_stage = s; }
    }
    return true;
}

bool af_arena_solve(const AfArenaProblem& p, AfArenaPlan& plan, std::string& err, int iters) {
    if (!af_arena_liveness(p, plan, err)) return false;
    const int n = static_cast<int>(p.items.size());
    std::vector<PairSize> ps(static_cast<size_t>(n) * n);
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            bool together = false;
            for (uint64_t o : plan.occupied) together |= (o & bit(a)) && (o & bit(b));
            ps[static_cast<size_t>(a) * n + b] = pair_size(p.items[a], p.items[b], together);
        }
    }
    std::vector<uint64_t> cand;
    // First fit in the given order. Returns false as soon as the result cannot be better than `limit` (0 = no limit).
    auto place = [&](const std::vector<int>& order, uint64_t limit, std::vector<uint64_t>& off, uint64_t& top) {
        top = 0;
        for (int k = 0; k < n; ++k) {
            const int x = order[k];
            cand.assign(1, 0);
            for (int j = 0; j < k; ++j) {
                const PairSize& s = ps[static_cast<size_t>(order[j]) * n + x];
                if (s.a != 0 && s.b != 0) cand.push_back(align_up(off[order[j]] + s.a, AF_ARENA_ALIGN));
            }
            std::sort(cand.begin(), cand.end());
            for (uint64_t c : cand) {
                bool ok = true;
                for (int j = 0; j < k && ok; ++j) {
                    const PairSize& s = ps[static_cast<size_t>(order[j]) * n + x];
                    if (s.a == 0 || s.b == 0) continue;
                    ok = c >= off[order[j]] + s.a || off[order[j]] >= c + s.b;
                }
                if (ok) { off[x] = c; break; }  // the last candidate lies above everything, so one always fits
            }
            top = std::max(top, off[x] + p.items[x].full);
            if (limit != 0 && top >= limit) return false;
        }
        return true;
    };
    std::vector<int> cur(n);
    for (int i = 0; i < n; ++i) cur[i] = i;
    std::stable_sort(cur.begin(), cur.end(), [&](int a, int b) { return p.items[a].full > p.items[b].full; });
    std::vector<uint64_t> best(n, 0), off(n, 0);
    uint64_t top = 0, t2 = 0;
    place(cur, 0, best, top);
    const uint64_t goal = align_up(plan.floor, AF_ARENA_ALIGN);
    uint32_t s = 12345;
    auto next = [&] { s = (s * 1103515245u + 12345u) & 0x7FFFFFFFu; return static_cast<int>((s >> 8) % static_cast<uint32_t>(n)); };
    for (int it = 0; it < iters && n > 1 && top > goal; ++it) {
        const int i = next(), j = next();
        if (i == j) continue;
        std::swap(cur[i], cur[j]);
        if (place(cur, top + 1, off, t2)) { best = off; top = t2; }
        else std::swap(cur[i], cur[j]);
    }
    plan.off   = best;
    plan.total = align_up(top, AF_ARENA_ALIGN);
    return true;
}

bool af_arena_verify(const AfArenaProblem& p, const AfArenaPlan& plan, std::string& err) {
    const int n = static_cast<int>(p.items.size()), m = static_cast<int>(p.stages.size());
    if (static_cast<int>(plan.off.size()) != n) { err = "no placement"; return false; }
    auto clash = [&](int a, uint64_t sa, int b, uint64_t sb) {
        return sa != 0 && sb != 0 && plan.off[a] < plan.off[b] + sb && plan.off[b] < plan.off[a] + sa;
    };
    auto say = [&](const std::string& where, int a, int b) {
        err = "arena overlap (" + where + "): " + p.items[a].name + " at " + std::to_string(plan.off[a]) + " and " + p.items[b].name +
              " at " + std::to_string(plan.off[b]);
        return false;
    };
    for (int i = 0; i < n; ++i) {
        if (plan.off[i] % 256 != 0) { err = p.items[i].name + " is not aligned"; return false; }
        if (plan.off[i] + p.items[i].full > plan.total) { err = p.items[i].name + " runs past the end of the arena"; return false; }
        if (p.items[i].small > p.items[i].full) { err = p.items[i].name + " has a decode window larger than the buffer"; return false; }
    }
    // Rule 1: inside every stage. `needed` = content that some path after stage s reads before it is rewritten.
    std::vector<char> seen(m);
    std::vector<int>  todo;
    for (int s = 0; s < m; ++s) {
        const uint64_t touched = p.stages[s].reads | p.stages[s].writes | p.stages[s].scratch;
        uint64_t needed = 0;
        for (int x = 0; x < n; ++x) {
            std::fill(seen.begin(), seen.end(), 0);
            todo.assign(p.stages[s].next.begin(), p.stages[s].next.end());
            while (!todo.empty()) {
                const int q = todo.back();
                todo.pop_back();
                if (seen[q]) continue;
                seen[q] = 1;
                if (p.stages[q].reads & bit(x)) { needed |= bit(x); break; }
                if ((p.stages[q].writes | p.stages[q].scratch) & bit(x)) continue;
                for (int r : p.stages[q].next) todo.push_back(r);
            }
        }
        for (int a = 0; a < n; ++a) {
            if (!(touched & bit(a))) continue;
            for (int b = 0; b < n; ++b) {
                if (a == b || !((touched | needed) & bit(b))) continue;
                if (clash(a, p.items[a].full, b, p.items[b].full)) return say("phase " + p.stages[s].name, a, b);
            }
        }
    }
    // Rule 2: the first rows of every pair, and persistent buffers in full against the first rows of everything else.
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            if (a == b || ((p.items[a].flags | p.items[b].flags) & AF_AR_EXCL)) continue;
            if (clash(a, p.items[a].small, b, p.items[b].small)) return say("decode window", a, b);
            if ((p.items[a].flags & AF_AR_PERSIST) && clash(a, p.items[a].full, b, p.items[b].small)) return say("persistent buffer", a, b);
        }
    }
    return true;
}

uint32_t af_arena_features(int mode, int64_t kv_split, bool moe_early, bool seq_trunk, bool prefill_yield, bool vision, bool slim, bool seq_slim, bool wave_accum) {
    return (kv_split == 2 ? KVS : 0) | (moe_early || mode == 2 ? EARLY : 0) | (seq_trunk ? SEQ : 0) | (prefill_yield || mode == 2 ? PAUSE : 0) |
           (vision ? VIS : 0) | (slim ? SLIM : 0) | (seq_slim && seq_trunk ? SEQSLIM : 0) | (slim && wave_accum ? WACC : 0);
}

AfPhase af_arena_seq_phase(bool gdp, AfBlockFfn ffn, bool last_block, bool mixer_launched, bool hist_early) {
    if (!mixer_launched) {
        if (!gdp) return hist_early ? AfPhase::QSH : AfPhase::QSA;
        return hist_early && ffn == AfBlockFfn::NONE ? AfPhase::QMH : AfPhase::QM;
    }
    if (last_block) return AfPhase::QL;
    if (ffn == AfBlockFfn::NONE) return hist_early ? AfPhase::QNH : AfPhase::QN;
    return ffn == AfBlockFfn::DENSE ? AfPhase::QD : gdp ? AfPhase::QB : AfPhase::QBS;
}

AfPhase af_arena_seq_phase(bool gdp, AfBlockFfn ffn, bool first_block, bool last_block, int step, bool hist_early, bool seq_slim) {
    if (!seq_slim) return af_arena_seq_phase(gdp, ffn, last_block, step > 0, hist_early);
    if (step == 0) {
        if (!gdp) return hist_early ? AfPhase::QSH : AfPhase::QSA;
        if (hist_early && ffn == AfBlockFfn::NONE) return AfPhase::QMH;
        return first_block ? AfPhase::QM0 : AfPhase::QM;
    }
    if (last_block) return AfPhase::QL;
    if (ffn == AfBlockFfn::NONE) return hist_early ? AfPhase::QNH : AfPhase::QN;
    if (step == 2) return ffn == AfBlockFfn::DENSE ? AfPhase::QD2 : AfPhase::QB2;
    return ffn == AfBlockFfn::DENSE ? AfPhase::QD1 : gdp ? AfPhase::QB1 : AfPhase::QBS1;
}

// ---- AfScratchArena ----

void AfScratchArena::number() {
    const bool seq_slim = (feat_ & (AF_AR_SEQ | AF_AR_SEQSLIM)) == (AF_AR_SEQ | AF_AR_SEQSLIM);
    int k = 0;
    for (int i = 0; i < AF_BUF_COUNT; ++i) item_[i] = (kBufs[i].feature & ~feat_) == 0 ? k++ : -1;
    k = 0;
    for (int i = 0; i < AF_PHASE_COUNT; ++i) {
        const bool replaced = seq_slim && (i == static_cast<int>(AfPhase::QB) || i == static_cast<int>(AfPhase::QBS) || i == static_cast<int>(AfPhase::QD));
        stage_[i] = (!replaced && (kPhases[i].feature & ~feat_) == 0) ? k++ : -1;
    }
}

void AfScratchArena::configure(int max_batch, uint32_t features, uint64_t guard) {
    for (auto& e : e_) e = Entry{};
    batch_ = max_batch;
    feat_  = features;
    guard_ = guard;
    base_  = nullptr;
    prob_  = AfArenaProblem{};
    plan_  = AfArenaPlan{};
    notes_.clear();
    number();
}

bool AfScratchArena::add(AfBuf b, void** dst, uint64_t row_bytes, uint64_t bytes, std::string& err) {
    const AfArenaBufDef& d = kBufs[static_cast<int>(b)];
    Entry& e = e_[static_cast<int>(b)];
    if (item_of(b) < 0) { err = std::string(d.name) + ": registered, but its feature is off"; return false; }
    if (e.present) { err = std::string(d.name) + ": registered twice"; return false; }
    if (d.flags & AF_AR_EXT) {
        e.full = e.small = bytes;
    } else {
        const bool seq_slim = (feat_ & (AF_AR_SEQ | AF_AR_SEQSLIM)) == (AF_AR_SEQ | AF_AR_SEQSLIM);
        if (seq_slim && b == AfBuf::normed_a) {
            const uint64_t a8_row = af_arena_a8_row_bytes(row_bytes / 2);
            e.row   = row_bytes;
            e.full  = std::max<uint64_t>(a8_row * static_cast<uint64_t>(batch_), row_bytes * static_cast<uint64_t>(std::min(batch_, AF_ARENA_SLIM_ROWS)));
            e.small = row_bytes * static_cast<uint64_t>(std::min(batch_, small_rows()));
        } else {
            int rows = 0;
            if ((d.flags & AF_AR_WACC32) && (feat_ & AF_AR_WACC)) {
                rows = std::min(AF_ARENA_WACC_OG_ROWS, batch_);
            } else if ((d.flags & AF_AR_WACCFULL) && (feat_ & AF_AR_WACC)) {
                rows = batch_;
            } else if (seq_slim && b == AfBuf::wide_streams) {
                rows = std::max(batch_ / 2, std::min(batch_, 2048));
            } else if (seq_slim && (b == AfBuf::normed_b || b == AfBuf::routed_out || b == AfBuf::moe_router_logits)) {
                rows = std::max(batch_ / 2, std::min(batch_, AF_ARENA_SLIM_ROWS));
            } else if (seq_slim && b == AfBuf::shared_out) {
                rows = std::min(batch_, AF_ARENA_SHARED_ROWS);
            } else if ((d.flags & AF_AR_SLIM4K) && (feat_ & AF_AR_SLIM)) {
                rows = std::min(AF_ARENA_SLIM_ROWS, batch_);
            } else if ((d.flags & AF_AR_SEQFULL) && (feat_ & AF_AR_SEQ)) {
                rows = (feat_ & AF_AR_SLIM) ? std::max(batch_ / 2, std::min(d.rows, batch_)) : batch_;
            } else {
                rows = d.rows == 0 ? batch_ : std::min(d.rows, batch_);
            }
            e.row   = row_bytes;
            e.full  = std::max<uint64_t>(row_bytes * static_cast<uint64_t>(rows), d.fixed_bytes);
            e.small = std::max<uint64_t>(row_bytes * static_cast<uint64_t>(std::min(rows, small_rows())), d.fixed_bytes);
        }
        if (row_bytes == 0 || e.full > std::max<uint64_t>(bytes, d.fixed_bytes)) {
            err = std::string(d.name) + ": the table needs " + std::to_string(e.full) + " bytes, upstream allocates " + std::to_string(bytes);
            return false;
        }
        if (row_bytes != d.row_bytes) {
            notes_ += (notes_.empty() ? "" : " ") + std::string(d.name) + "=" + std::to_string(row_bytes) + "(" + std::to_string(d.row_bytes) + ")";
        }
    }
    if (e.full == 0) { err = std::string(d.name) + ": size 0"; return false; }
    e.dst     = dst;
    e.present = true;
    return true;
}

bool AfScratchArena::build(AfArenaProblem& p, std::string& err) const {
    p = AfArenaProblem{};
    for (int i = 0; i < AF_BUF_COUNT; ++i) {
        if (item_[i] < 0) continue;
        if (!e_[i].present) { err = std::string(kBufs[i].name) + " is in the arena table but was not registered"; return false; }
        AfArenaItem it;
        it.name  = kBufs[i].name;
        it.full  = e_[i].full + guard_;
        it.small = e_[i].small + guard_;
        it.flags = kBufs[i].flags & (AF_AR_PERSIST | AF_AR_EXCL);
        if ((kBufs[i].flags & AF_AR_PAUSED) && (feat_ & AF_AR_PAUSE)) it.flags |= AF_AR_PERSIST;
        p.items.push_back(it);
    }
    const bool seq_slim = (feat_ & (AF_AR_SEQ | AF_AR_SEQSLIM)) == (AF_AR_SEQ | AF_AR_SEQSLIM);
    for (int i = 0; i < AF_PHASE_COUNT; ++i) {
        if (stage_[i] < 0) continue;
        AfArenaStage st;
        st.name     = kPhases[i].name;
        st.boundary = i == static_cast<int>(AfPhase::IDLE) || i == static_cast<int>(AfPhase::YIELD) ||
                      i == static_cast<int>(AfPhase::HOLD);
        if (seq_slim && i == static_cast<int>(AfPhase::QE)) {
            if (stage_[static_cast<int>(AfPhase::QM0)] >= 0) st.next.push_back(stage_[static_cast<int>(AfPhase::QM0)]);
        } else {
            for (const auto& t : split(kPhases[i].next)) {
                int q = af_arena_find_phase(t);
                if (q < 0) { err = st.name + ": unknown successor " + t; return false; }
                if (stage_[q] >= 0) st.next.push_back(stage_[q]);
            }
        }
        auto add_use = [&](int b, char mode, const std::string& tok) -> bool {
            if (item_[b] < 0) return true;
            if ((feat_ & AF_AR_SLIM) && (kPhases[i].feature & AF_AR_SEQ)) {
                if (b == static_cast<int>(AfBuf::normed_ffn) || b == static_cast<int>(AfBuf::ffn_inter)) return true;
                if (b == static_cast<int>(AfBuf::moe_accum_f32) && !(feat_ & AF_AR_WACC)) return true;
                if (b == static_cast<int>(AfBuf::moe_o_grouped) && (feat_ & AF_AR_WACC)) return true;
            }
            if (seq_slim && ((i == static_cast<int>(AfPhase::QM) && (b == static_cast<int>(AfBuf::normed_a) || b == static_cast<int>(AfBuf::gdp_qkv_conv))) ||
                             (i == static_cast<int>(AfPhase::QMH) && b == static_cast<int>(AfBuf::gdp_qkv_conv)))) {
                return true;
            }
            const uint64_t m = bit(item_[b]);
            if ((st.reads | st.writes | st.scratch) & m) { err = st.name + ": " + tok + " is listed twice"; return false; }
            switch (mode) {
                case 'r': case 't': st.reads |= m; break;
                case 'w': st.writes |= m; break;
                case 's': st.scratch |= m; break;
                default: err = st.name + ": bad use " + tok; return false;
            }
            return true;
        };
        if (seq_slim && i == static_cast<int>(AfPhase::QE)) {
            if (!add_use(static_cast<int>(AfBuf::wide_streams), 'w', "w:wide_streams")) return false;
            if (!add_use(static_cast<int>(AfBuf::final_hidden), 'w', "w:final_hidden")) return false;
        } else {
            for (const auto& t : split(kPhases[i].uses)) {
                const int b = t.size() > 2 && t[1] == ':' ? af_arena_find_buf(t.substr(2)) : -1;
                if (b < 0) { err = st.name + ": bad use " + t; return false; }
                if (!add_use(b, t[0], t)) return false;
            }
            if (seq_slim) {
                if (i == static_cast<int>(AfPhase::QR) || i == static_cast<int>(AfPhase::QN) || i == static_cast<int>(AfPhase::QNH)) {
                    if (!add_use(static_cast<int>(AfBuf::routed_out), 'w', "w:routed_out")) return false;
                } else if (i == static_cast<int>(AfPhase::QSA) || i == static_cast<int>(AfPhase::QSH)) {
                    if (!add_use(static_cast<int>(AfBuf::routed_out), 'r', "r:routed_out")) return false;
                }
            }
        }
        p.stages.push_back(st);
    }
    return true;
}

bool AfScratchArena::plan(std::string& err) {
    return build(prob_, err) && af_arena_solve(prob_, plan_, err) && af_arena_verify(prob_, plan_, err);
}

bool AfScratchArena::analyse(std::string& err) { return build(prob_, err) && af_arena_liveness(prob_, plan_, err); }

bool AfScratchArena::clear_of_held(int rows, std::string& err) const {
    const int h = static_cast<int>(AfBuf::wide_streams);
    if (item_[h] < 0) return true;
    const uint64_t lo = plan_.off[static_cast<size_t>(item_[h])], hi = lo + e_[h].full;
    for (int i = 0; i < AF_BUF_COUNT; ++i) {
        if (i == h || item_[i] < 0) continue;
        const uint64_t off = plan_.off[static_cast<size_t>(item_[i])];
        const uint64_t n   = e_[i].row == 0 ? e_[i].full : std::min(e_[i].full, std::max(e_[i].small, e_[i].row * static_cast<uint64_t>(rows)));
        if (off < hi && lo < off + n) {
            err = std::string(kBufs[i].name) + " overlaps the streams of a held chunk within " + std::to_string(rows) + " rows";
            return false;
        }
    }
    return true;
}

std::vector<AfRange> AfScratchArena::dead_ranges(AfPhase ph) const {
    using Span = std::pair<uint8_t*, uint8_t*>;
    const uint64_t live = plan_.live_in[stage_of(ph)];
    std::vector<Span> all, keep;
    for (int i = 0; i < AF_BUF_COUNT; ++i) {
        if (item_[i] < 0 || e_[i].ptr == nullptr) continue;
        uint8_t* p = static_cast<uint8_t*>(e_[i].ptr);
        all.push_back({p, p + e_[i].full});
        if (live & bit(item_[i])) keep.push_back(all.back());
    }
    if (base_ != nullptr) all.assign(1, {static_cast<uint8_t*>(base_), static_cast<uint8_t*>(base_) + plan_.total});
    std::sort(all.begin(), all.end());
    std::sort(keep.begin(), keep.end());
    std::vector<AfRange> out;
    uint8_t* at = nullptr;  // everything below is done
    size_t k = 0;
    for (const Span& a : all) {
        uint8_t* p = std::max(at, a.first);
        while (p < a.second) {
            while (k < keep.size() && keep[k].second <= p) ++k;
            uint8_t* e = k < keep.size() ? std::min(a.second, std::max(p, keep[k].first)) : a.second;
            if (e > p) out.push_back({p, static_cast<uint64_t>(e - p), -1});
            p = k < keep.size() && e < a.second ? std::min(a.second, keep[k].second) : a.second;
        }
        at = std::max(at, a.second);
    }
    return out;
}

std::vector<AfRange> AfScratchArena::idle_ranges(AfPhase ph) const {
    std::vector<AfRange> out = dead_ranges(ph), rest;
    const uint64_t used = plan_.occupied[static_cast<size_t>(stage_of(ph))];
    for (int i = 0; i < AF_BUF_COUNT; ++i) {
        if (item_[i] < 0 || e_[i].ptr == nullptr || !(used & bit(item_[i]))) continue;
        uint8_t *p = static_cast<uint8_t*>(e_[i].ptr), *q = p + e_[i].full + guard_;
        rest.clear();
        for (const AfRange& r : out) {
            uint8_t* const end = r.p + r.n;
            if (r.p < p) rest.push_back({r.p, static_cast<uint64_t>(std::min(end, p) - r.p), -1});
            if (end > q) { uint8_t* const at = std::max(r.p, q); rest.push_back({at, static_cast<uint64_t>(end - at), -1}); }
        }
        out.swap(rest);
    }
    return out;
}

std::vector<AfRange> AfScratchArena::guards(AfPhase ph) const {
    std::vector<AfRange> out;
    if (guard_ == 0) return out;
    const uint64_t used = plan_.occupied[stage_of(ph)];
    for (int i = 0; i < AF_BUF_COUNT; ++i) {
        if (item_[i] >= 0 && e_[i].ptr != nullptr && (used & bit(item_[i]))) out.push_back({static_cast<uint8_t*>(e_[i].ptr) + e_[i].full, guard_, i});
    }
    return out;
}

bool AfScratchArena::follows(AfPhase from, AfPhase to) const {
    const auto& next = prob_.stages[stage_of(from)].next;
    return std::find(next.begin(), next.end(), stage_of(to)) != next.end();
}

void AfScratchArena::bind(void* base) {
    base_ = base;
    for (int i = 0; i < AF_BUF_COUNT; ++i) {
        if (!e_[i].present || item_[i] < 0) continue;
        e_[i].ptr = static_cast<uint8_t*>(base) + plan_.off[item_[i]];
        if (e_[i].dst != nullptr) *e_[i].dst = e_[i].ptr;
    }
}

void AfScratchArena::track(AfBuf b, void* ptr, uint64_t bytes) {
    Entry& e  = e_[static_cast<int>(b)];
    e.ptr     = ptr;
    e.full    = e.small = bytes;
    e.present = true;
}

} // namespace nc
