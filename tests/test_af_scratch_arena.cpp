// Host test for the scratch arena planner, its liveness pass and its independent checker.
//   test_af_scratch_arena                run the tests
//   test_af_scratch_arena --dump         print one line per layout for tests/test_af_memplan.py
#include "af_scratch_arena.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); if (++fails > 20) return 1; } } while (0)

namespace {

constexpr int64_t kMaxSeq = 1048576;
constexpr uint64_t kVision = 931649000;  // any size, the real one comes from the vision code

uint64_t ext_bytes(int i) {
    const std::string n = af_arena_buf(i).name;
    if (n == "idx_scores") return 32ULL * kMaxSeq * 4;
    if (n == "kvs_hist") return af_hist_bytes(kMaxSeq);
    if (n == "vision_work") return kVision;
    return 0;
}

// Registers the table's own sizes. `dst` may be null.
bool fill(AfScratchArena& a, int B, uint32_t feat, uint64_t guard, void** dst, std::string& err) {
    a.configure(B, feat, guard);
    for (int i = 0; i < AF_BUF_COUNT; ++i) {
        const auto& d = af_arena_buf(i);
        if (d.feature & ~feat) continue;
        const uint64_t bytes = (d.flags & AF_AR_EXT) ? ext_bytes(i) : std::max<uint64_t>(d.row_bytes * B, d.fixed_bytes);
        if (!a.add(static_cast<AfBuf>(i), dst ? &dst[i] : nullptr, d.row_bytes, bytes, err)) return false;
    }
    return true;
}

struct Rng {
    uint32_t s;
    uint32_t operator()() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
    int below(int n) { return static_cast<int>((*this)() % static_cast<uint32_t>(n)); }
};

// Runs a random walk through the stages on a memory of 256 KiB granules that store who wrote them last. Everything inside one stage is
// concurrent, so content that is read must be intact at the start and after all writes of the stage.
bool simulate(const AfArenaProblem& p, const AfArenaPlan& plan, int steps, uint32_t seed, std::string& err) {
    constexpr uint64_t G = 256 << 10;
    const int n = static_cast<int>(p.items.size());
    std::vector<uint32_t> mem((plan.total + G - 1) / G + 1, 0);  // offsets are multiples of 1 MiB
    std::vector<uint32_t> want(n, 0);  // tag the item must hold, 0 = undefined
    uint32_t tag = 1;
    Rng rng{seed | 1};
    auto paint = [&](int i, uint64_t bytes, uint32_t t) { for (uint64_t g = plan.off[i] / G; g * G < plan.off[i] + bytes; ++g) mem[g] = t; };
    auto intact = [&](int i, uint64_t bytes, uint32_t t) {
        for (uint64_t g = plan.off[i] / G; g * G < plan.off[i] + bytes; ++g) if (mem[g] != t) return false;
        return true;
    };
    int s = 0;
    for (size_t i = 0; i < p.stages.size(); ++i) if (p.stages[i].boundary) { s = static_cast<int>(i); break; }
    // The walk starts between two commands. Persistent items hold a value there.
    for (int i = 0; i < n; ++i) if (p.items[i].flags & AF_AR_PERSIST) { want[i] = ++tag; paint(i, p.items[i].full, tag); }
    for (int k = 0; k < steps; ++k) {
        const auto& st = p.stages[s];
        for (int i = 0; i < n; ++i) {
            if (!((st.reads >> i) & 1)) continue;
            if (want[i] == 0) { err = st.name + " reads undefined " + p.items[i].name; return false; }
            if (!intact(i, p.items[i].full, want[i])) { err = st.name + ": " + p.items[i].name + " was overwritten"; return false; }
        }
        std::vector<int> wr;
        for (int i = 0; i < n; ++i) if (((st.writes | st.scratch) >> i) & 1) wr.push_back(i);
        for (size_t i = wr.size(); i > 1; --i) std::swap(wr[i - 1], wr[rng.below(static_cast<int>(i))]);
        for (int i : wr) { want[i] = ++tag; paint(i, p.items[i].full, tag); }
        for (int i = 0; i < n; ++i) {
            if ((((st.reads | st.writes | st.scratch) >> i) & 1) && !intact(i, p.items[i].full, want[i])) {
                err = st.name + ": " + p.items[i].name + " was overwritten inside the phase";
                return false;
            }
        }
        for (int i = 0; i < n; ++i) if ((st.scratch >> i) & 1) want[i] = 0;
        if (st.boundary && rng.below(2)) {  // a decode step of another slot: first rows of everything at once
            std::vector<uint32_t> t(n);
            std::vector<char> held(n);     // persistent items that hold a finished chunk (they do not while a cursor is paused)
            for (int i = 0; i < n; ++i) held[i] = (p.items[i].flags & AF_AR_PERSIST) && want[i] != 0 && intact(i, p.items[i].full, want[i]);
            for (int i = 0; i < n; ++i) {
                if (p.items[i].flags & (AF_AR_PERSIST | AF_AR_EXCL)) continue;
                want[i] = 0;
                t[i] = ++tag;
                paint(i, p.items[i].small, t[i]);
            }
            for (int i = 0; i < n; ++i) {
                if (p.items[i].flags & AF_AR_EXCL) continue;
                const bool per = p.items[i].flags & AF_AR_PERSIST;
                if (per ? (held[i] && !intact(i, p.items[i].full, want[i])) : !intact(i, p.items[i].small, t[i])) {
                    err = "decode step: " + p.items[i].name + " was overwritten";
                    return false;
                }
            }
        }
        if (st.next.empty()) { err = st.name + " has no successor"; return false; }
        s = st.next[rng.below(static_cast<int>(st.next.size()))];
    }
    return true;
}

// Random problem whose content is always defined before it is read.
AfArenaProblem random_problem(Rng& rng) {
    constexpr uint64_t MiB = 1 << 20;
    AfArenaProblem p;
    const int n = 2 + rng.below(18), m = 3 + rng.below(12);
    for (int i = 0; i < n; ++i) {
        AfArenaItem it;
        it.name  = "b" + std::to_string(i);
        it.full  = (1 + rng.below(40)) * MiB / (1 + rng.below(3)) + rng.below(4096);
        it.small = rng.below(4) == 0 ? it.full : std::max<uint64_t>(1, it.full / (1 + rng.below(16)));
        if (rng.below(12) == 0) it.flags |= AF_AR_PERSIST;
        else if (rng.below(12) == 0) it.flags |= AF_AR_EXCL;
        p.items.push_back(it);
    }
    for (int s = 0; s < m; ++s) {
        AfArenaStage st;
        st.name     = "s" + std::to_string(s);
        st.boundary = s == 0;
        for (int i = 0; i < n && s > 1; ++i) {
            const int r = rng.below(10);
            if (r < 2) st.reads |= 1ULL << i;
            else if (r < 4) st.writes |= 1ULL << i;
            else if (r == 4) st.scratch |= 1ULL << i;
        }
        const int k = 1 + rng.below(3);
        if (s == 0) st.next = {1};
        else for (int q = 0; q < k; ++q) st.next.push_back(rng.below(m) == 0 ? 0 : 1 + rng.below(m - 1));
        if (s + 1 < m) st.next.push_back(s + 1); else st.next.push_back(0);
        std::sort(st.next.begin(), st.next.end());
        st.next.erase(std::unique(st.next.begin(), st.next.end()), st.next.end());
        p.stages.push_back(st);
    }
    // Stage 1 defines what later stages need. A scratch use of live content becomes a write.
    AfArenaPlan plan;
    std::string err;
    p.stages[0].boundary = false;
    while (!af_arena_liveness(p, plan, err)) {
        for (size_t s = 0; s < p.stages.size(); ++s) {
            uint64_t out = 0;
            for (int q : p.stages[s].next) out |= plan.live_in[q];
            p.stages[s].writes |= p.stages[s].scratch & out;
            p.stages[s].scratch &= ~out;
        }
    }
    p.stages[1].writes = plan.live_in[1];
    p.stages[0].boundary = true;
    return p;
}

const int kBatches[] = {2048, 4096, 8192, 16384, 24576, 32768};

int dump() {
    for (uint64_t guard : {uint64_t(0), AF_ARENA_GUARD}) {
        for (int B : kBatches) {
            for (uint32_t f = 0; f <= AF_AR_ALL; ++f) {
                AfScratchArena a;
                std::string err;
                if (!fill(a, B, f, guard, nullptr, err) || !a.plan(err)) { std::printf("ERROR %s\n", err.c_str()); return 1; }
                std::printf("%d %u %llu %llu %llu", B, f, static_cast<unsigned long long>(guard),
                            static_cast<unsigned long long>(a.total()), static_cast<unsigned long long>(a.result().floor));
                for (uint64_t o : a.result().off) std::printf(" %llu", static_cast<unsigned long long>(o));
                std::printf("\n");
            }
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--dump") == 0) return dump();
    std::string err;

    // Every layout of the real table: planned, checked by the second algorithm, and executed by random walks.
    for (uint64_t guard : {uint64_t(0), AF_ARENA_GUARD}) {
        for (int B : kBatches) {
            for (uint32_t f = 0; f <= AF_AR_ALL; ++f) {
                AfScratchArena a;
                void* dst[AF_BUF_COUNT] = {};
                const bool ok = fill(a, B, f, guard, dst, err) && a.plan(err);
                if (!ok) std::printf("B=%d features=%u: %s\n", B, f, err.c_str());
                CHECK(ok);
                CHECK(a.size_notes().empty());
                CHECK(a.total() >= a.result().floor && a.total() % AF_ARENA_ALIGN == 0);
                if (f & AF_AR_PAUSE) CHECK(a.clear_of_held(4096, err));  // Scratch::cursor_max_t with AF_PF_CURSOR_TP2
                AfArenaProblem p;
                CHECK(a.build(p, err));
                for (uint32_t seed = 1; seed <= 2; ++seed) {
                    const bool sim = simulate(p, a.result(), 400, seed * 7919 + f, err);
                    if (!sim) std::printf("B=%d features=%u: %s\n", B, f, err.c_str());
                    CHECK(sim);
                }
                uint64_t sum = 0;
                for (const auto& it : p.items) sum += it.full;
                CHECK(a.total() < sum || B <= a.small_rows());  // with B inside the window nothing may overlap
                a.bind(reinterpret_cast<void*>(uintptr_t(1) << 40));
                for (int i = 0; i < AF_BUF_COUNT; ++i) {
                    const auto b = static_cast<AfBuf>(i);
                    CHECK((dst[i] != nullptr) == a.active(b));
                    if (dst[i]) CHECK(dst[i] == a.ptr(b) && reinterpret_cast<uintptr_t>(dst[i]) - (uintptr_t(1) << 40) + a.bytes(b) <= a.total());
                }
            }
        }
    }

    // Every phase of the table can be reached and every buffer is used.
    {
        AfScratchArena a;
        AfArenaProblem p;
        CHECK(fill(a, 16384, AF_AR_ALL, 0, nullptr, err) && a.build(p, err));
        std::vector<char> hit(p.stages.size(), 0);
        std::vector<int> todo = {a.stage_of(AfPhase::IDLE), a.stage_of(AfPhase::YIELD), a.stage_of(AfPhase::HOLD)};
        uint64_t used = 0;
        while (!todo.empty()) {
            const int s = todo.back();
            todo.pop_back();
            if (hit[s]) continue;
            hit[s] = 1;
            used |= p.stages[s].reads | p.stages[s].writes | p.stages[s].scratch;
            for (int q : p.stages[s].next) todo.push_back(q);
        }
        for (size_t s = 0; s < hit.size(); ++s) { if (!hit[s]) std::printf("unreachable phase %s\n", p.stages[s].name.c_str()); CHECK(hit[s]); }
        CHECK(used == (AF_BUF_COUNT == 64 ? ~0ULL : (1ULL << AF_BUF_COUNT) - 1));
    }

    // Damaged tables and placements are rejected.
    {
        AfScratchArena a;
        AfArenaProblem p;
        AfArenaPlan plan;
        CHECK(fill(a, 16384, AF_AR_KVS, 0, nullptr, err) && a.build(p, err));
        const int w3g = a.stage_of(AfPhase::W3G), nb = a.item_of(AfBuf::normed_b), emb = a.stage_of(AfPhase::EMB);
        AfArenaProblem q = p;
        q.stages[emb].writes &= ~(1ULL << nb);  // the first block would read normed_b that nobody wrote
        CHECK(!af_arena_solve(q, plan, err) && err.find("normed_b") != std::string::npos);
        q = p;
        q.stages[w3g].writes &= ~(1ULL << nb);  // the next MoE block needs it
        q.stages[w3g].scratch |= 1ULL << nb;
        CHECK(!af_arena_solve(q, plan, err) && err.find("undefined") != std::string::npos);
        CHECK(af_arena_solve(p, plan, err) && af_arena_verify(p, plan, err));
        int caught = 0, moved = 0;
        for (size_t i = 0; i < p.items.size(); ++i) {
            for (size_t j = 0; j < p.items.size(); ++j) {
                if (i == j || plan.off[i] == plan.off[j]) continue;
                AfArenaPlan bad = plan;
                bad.off[i] = plan.off[j];  // on top of another buffer: at least the first rows collide
                bad.total += 1ULL << 40;
                ++moved;
                if (!af_arena_verify(p, bad, err)) ++caught;
            }
        }
        CHECK(moved > 500 && caught == moved);
        AfArenaPlan cut = plan;
        cut.total -= AF_ARENA_ALIGN;
        CHECK(!af_arena_verify(p, cut, err));

        // Forget one use at a time. Whenever the resulting layout is wrong for the true uses, both the checker and the walk notice.
        int wrong = 0, agreed = 0;
        for (size_t s = 0; s < p.stages.size(); ++s) {
            for (size_t i = 0; i < p.items.size(); ++i) {
                if (!((p.stages[s].reads >> i) & 1)) continue;
                q = p;
                q.stages[s].reads &= ~(1ULL << i);
                if (!af_arena_solve(q, plan, err, 200) || af_arena_verify(p, plan, err)) continue;
                ++wrong;
                bool seen = false;
                for (uint32_t seed = 1; seed < 30 && !seen; ++seed) seen = !simulate(p, plan, 1000, seed * 31 + s, err);
                agreed += seen;
            }
        }
        std::printf("forgotten uses: %d wrong layouts, %d seen by the walk\n", wrong, agreed);
        CHECK(wrong >= 5 && agreed == wrong);
    }
    {
        AfScratchArena a;
        a.configure(16384, 0, 0);
        CHECK(!a.add(AfBuf::kvs_hist, nullptr, 0, 1 << 20, err));                     // feature off
        CHECK(a.add(AfBuf::normed_a, nullptr, 11264, 16384ULL * 11264, err));
        CHECK(!a.add(AfBuf::normed_a, nullptr, 11264, 16384ULL * 11264, err));        // twice
        CHECK(!a.add(AfBuf::normed_b, nullptr, 11264, 16383ULL * 11264, err));        // smaller than the table needs
        CHECK(!a.plan(err) && err.find("not registered") != std::string::npos);
        CHECK(a.add(AfBuf::normed_b, nullptr, 1024, 16384ULL * 1024, err) && a.size_notes() == "normed_b=1024(11264)");
    }

    // Debug modes: dead ranges are exactly the registered bytes outside the live buffers, for the arena and for separate, overlapping buffers.
    for (int separate = 0; separate < 2; ++separate) {
        AfScratchArena a;
        const uint32_t feat = separate ? 0u : uint32_t(AF_AR_KVS | AF_AR_EARLY);
        CHECK(fill(a, 4096, feat, separate ? 0 : AF_ARENA_GUARD, nullptr, err));
        uint8_t* const base = reinterpret_cast<uint8_t*>(uintptr_t(1) << 40);
        Rng rng{77};
        if (separate) {
            AfScratchArena sizes = a;
            a.configure(4096, 0, 0);
            for (int i = 0; i < AF_BUF_COUNT; ++i) {
                const auto b = static_cast<AfBuf>(i);
                if (sizes.active(b)) a.track(b, base + uint64_t(rng.below(2000)) * 256 * 1024, sizes.bytes(b));
            }
            CHECK(a.analyse(err));
        } else {
            CHECK(a.plan(err));
            a.bind(base);
        }
        for (int ph = 0; ph < AF_PHASE_COUNT; ++ph) {
            const AfPhase phase = static_cast<AfPhase>(ph);
            if (a.stage_of(phase) < 0) continue;
            const uint64_t live = a.result().live_in[a.stage_of(phase)], used = a.result().occupied[a.stage_of(phase)];
            const auto dead = a.dead_ranges(phase), idle = a.idle_ranges(phase);
            auto in = [](const uint8_t* x, const uint8_t* p, uint64_t n) { return x >= p && x < p + n; };
            for (size_t k = 0; k < dead.size(); ++k) CHECK(dead[k].n > 0 && (k == 0 || dead[k].p >= dead[k - 1].p + dead[k - 1].n));
            for (int t = 0; t < 4000; ++t) {
                const uint8_t* x = base + (uint64_t(rng()) % (900ULL << 20));
                bool reg = !separate && in(x, base, a.total()), keep = false, is_dead = false, busy = false, is_idle = false;
                for (int i = 0; i < AF_BUF_COUNT; ++i) {
                    const auto b = static_cast<AfBuf>(i);
                    if (a.active(b) && ((used >> a.item_of(b)) & 1)) busy |= in(x, static_cast<uint8_t*>(a.ptr(b)), a.bytes(b) + a.guard());
                    if (!a.active(b) || !in(x, static_cast<uint8_t*>(a.ptr(b)), a.bytes(b))) continue;
                    reg = true;
                    keep |= (live >> a.item_of(b)) & 1;
                }
                for (const auto& r : dead) is_dead |= in(x, r.p, r.n);
                CHECK(is_dead == (reg && !keep));
                for (const auto& r : idle) is_idle |= in(x, r.p, r.n);
                CHECK(is_idle == (is_dead && !busy));
            }
            const auto g = a.guards(phase);
            CHECK(static_cast<int>(g.size()) == (separate ? 0 : __builtin_popcountll(used)));
            for (const auto& r : g) {
                for (int i = 0; i < AF_BUF_COUNT; ++i) {  // no buffer in use may lie on a guard
                    const auto b = static_cast<AfBuf>(i);
                    if (!a.active(b) || !((used >> a.item_of(b)) & 1)) continue;
                    const uint8_t* q = static_cast<uint8_t*>(a.ptr(b));
                    CHECK(q + a.bytes(b) <= r.p || q >= r.p + r.n);
                }
            }
        }
        CHECK(a.follows(AfPhase::YIELD, AfPhase::EMB) && a.follows(AfPhase::YIELD, AfPhase::QE) == (a.stage_of(AfPhase::QE) >= 0));  // go on, or the request was cancelled
        CHECK(a.follows(AfPhase::MGN, AfPhase::W1) && !a.follows(AfPhase::MGN, AfPhase::W2) && a.follows(AfPhase::W3L, AfPhase::IDLE));
    }
    CHECK(af_arena_features(1, 0, false, false, false, false) == AF_AR_BASE);
    CHECK(af_arena_features(1, 2, true, true, true, true) == (AF_AR_ALL & ~(AF_AR_SLIM | AF_AR_SEQSLIM | AF_AR_WACC)));
    CHECK(af_arena_features(1, 2, true, true, true, true, true) == (AF_AR_ALL & ~(AF_AR_SEQSLIM | AF_AR_WACC)));
    CHECK(af_arena_features(1, 2, true, true, true, true, true, true) == (AF_AR_ALL & ~AF_AR_WACC));
    CHECK(af_arena_features(1, 2, true, true, true, true, true, true, true) == AF_AR_ALL);
    CHECK(af_arena_features(1, 2, true, false, true, true, true, true, false) == (AF_AR_ALL & ~(AF_AR_SEQ | AF_AR_SEQSLIM | AF_AR_WACC)));
    CHECK(af_arena_features(1, 2, true, true, true, true, false, false, true) == (AF_AR_ALL & ~(AF_AR_SLIM | AF_AR_SEQSLIM | AF_AR_WACC)));
    CHECK(af_arena_features(2, 0, false, false, false, false) == (AF_AR_EARLY | AF_AR_PAUSE));

    // AF_ARENA_QB_SLIM + AF_ARENA_SEQ_SLIM + AF_MOE_WAVE_ACCUM: verify individual and combined arena compaction.
    for (int B : {16384, 24576, 26624, 32768}) {
        AfScratchArena base, slim, seq_slim, wacc, both;
        CHECK(fill(base, B, AF_AR_SEQ, 0, nullptr, err) && base.plan(err));
        CHECK(fill(slim, B, AF_AR_SEQ | AF_AR_SLIM, 0, nullptr, err) && slim.plan(err));
        CHECK(fill(seq_slim, B, AF_AR_SEQ | AF_AR_SLIM | AF_AR_SEQSLIM, 0, nullptr, err) && seq_slim.plan(err));
        CHECK(fill(wacc, B, AF_AR_SEQ | AF_AR_SLIM | AF_AR_WACC, 0, nullptr, err) && wacc.plan(err));
        CHECK(fill(both, B, AF_AR_SEQ | AF_AR_SLIM | AF_AR_SEQSLIM | AF_AR_WACC, 0, nullptr, err) && both.plan(err));
        CHECK(slim.bytes(AfBuf::moe_inter) == 4096ULL * 35840);
        CHECK(slim.bytes(AfBuf::gdp_norm_out) == 4096ULL * 2560);
        CHECK(slim.bytes(AfBuf::moe_latent_n) == static_cast<uint64_t>(B / 2) * 3072);
        CHECK(wacc.bytes(AfBuf::moe_o_grouped) == 983040ULL);
        CHECK(wacc.bytes(AfBuf::moe_accum_f32) == static_cast<uint64_t>(B) * 6144ULL);
        CHECK(slim.result().floor - wacc.result().floor == static_cast<uint64_t>(B) * (19840ULL - 6144ULL));
        CHECK(wacc.total() + (200ULL << 20) <= slim.total());
        CHECK(both.total() + (140ULL << 20) <= seq_slim.total());
        if (B >= 24576) {
            CHECK(base.total() > slim.total() + (B == 32768 ? (1100ULL << 20) : (800ULL << 20)));
            CHECK(seq_slim.bytes(AfBuf::normed_a) == static_cast<uint64_t>(B) * af_arena_a8_row_bytes(5632));
            CHECK(seq_slim.bytes(AfBuf::wide_streams) == static_cast<uint64_t>(B / 2) * 33792);
            CHECK(seq_slim.bytes(AfBuf::normed_b) == static_cast<uint64_t>(B / 2) * 11264);
            CHECK(seq_slim.bytes(AfBuf::routed_out) == static_cast<uint64_t>(B / 2) * 11264);
            CHECK(seq_slim.bytes(AfBuf::shared_out) == static_cast<uint64_t>(AF_ARENA_SHARED_ROWS) * 11264);
            CHECK(seq_slim.bytes(AfBuf::moe_router_logits) == static_cast<uint64_t>(B / 2) * 2048);
            CHECK(slim.total() >= seq_slim.total() + (B == 32768 ? (1050ULL << 20) : (800ULL << 20)));
            uint8_t* const dummy = reinterpret_cast<uint8_t*>(uintptr_t(1) << 40);
            seq_slim.bind(dummy);
            const uint64_t qb2_live = seq_slim.result().live_in[seq_slim.stage_of(AfPhase::QB2)];
            CHECK((qb2_live & (1ULL << seq_slim.item_of(AfBuf::mixer_out))) == 0);
            CHECK((qb2_live & (1ULL << seq_slim.item_of(AfBuf::moe_o_grouped))) == 0);
            CHECK((qb2_live & (1ULL << seq_slim.item_of(AfBuf::moe_latent_in))) == 0);
            CHECK(!seq_slim.dead_ranges(AfPhase::QB2).empty());
        }
    }

    // Every block pattern the sequence trunk accepts walks through its phases, with and without a history that is gathered early.
    for (uint32_t feat : {uint32_t(AF_AR_SEQ), AF_AR_SEQ | AF_AR_KVS, AF_AR_SEQ | AF_AR_SLIM | AF_AR_SEQSLIM, uint32_t(AF_AR_ALL)}) {
        AfScratchArena a;
        CHECK(fill(a, 32768, feat, 0, nullptr, err) && a.plan(err));
        Rng rng{77};
        const bool kvs = (feat & AF_AR_KVS) != 0;
        const bool seq_slim = (feat & AF_AR_SEQSLIM) != 0;
        for (int t = 0; t < 2000; ++t) {
            std::vector<std::pair<bool, AfBlockFfn>> blocks{{true, AfBlockFfn::DENSE}};  // mixer is GDP, FFN. SMQA only behind a block without FFN
            for (int n = rng.below(12); n > 0; --n) {
                const int k = rng.below(3);
                if (k == 0) { blocks.push_back({true, AfBlockFfn::NONE}); blocks.push_back({false, AfBlockFfn::MOE}); }
                else blocks.push_back({true, k == 1 ? AfBlockFfn::MOE : AfBlockFfn::DENSE});
            }
            blocks.push_back({true, AfBlockFfn::DENSE});
            AfPhase at = AfPhase::QE;
            bool walk = true;
            const auto step = [&](AfPhase to) {
                const bool ok = a.stage_of(at) >= 0 && a.stage_of(to) >= 0 && a.follows(at, to);
                if (!ok && walk) std::printf("%s to %s\n", af_arena_phase(static_cast<int>(at)).name, af_arena_phase(static_cast<int>(to)).name);
                walk = walk && ok;
                at   = to;
            };
            bool hist = false;
            for (size_t i = 0; i < blocks.size(); ++i) {
                const auto [gdp, ffn] = blocks[i];
                const bool first = i == 0, last = i + 1 == blocks.size();
                const bool early = ffn == AfBlockFfn::NONE ? kvs && rng.below(2) == 0 : !gdp && hist;
                step(af_arena_seq_phase(gdp, ffn, first, last, 0, early, seq_slim));
                if (!gdp) step(AfPhase::QSB);
                step(af_arena_seq_phase(gdp, ffn, first, last, 1, early, seq_slim));
                if (seq_slim && !last && ffn != AfBlockFfn::NONE) step(af_arena_seq_phase(gdp, ffn, first, last, 2, early, seq_slim));
                hist = early;
            }
            step(AfPhase::IDLE);
            CHECK(walk);
        }
    }

    // Property test with random tables.
    {
        Rng rng{20261227};
        int walked = 0;
        for (int t = 0; t < 10000; ++t) {
            const AfArenaProblem p = random_problem(rng);
            AfArenaPlan plan;
            const bool ok = af_arena_solve(p, plan, err, 60) && af_arena_verify(p, plan, err) && plan.total >= plan.floor &&
                            simulate(p, plan, 60, 1 + t, err);
            if (!ok) std::printf("random table %d: %s\n", t, err.c_str());
            CHECK(ok);
            ++walked;
        }
        CHECK(walked == 10000);
    }

    static_assert(af_hist_bytes(1048576) == 2049ULL * 168960 && af_hist_bytes(1048577) == 2050ULL * 168960, "one page of slack");
    std::printf(fails ? "af scratch arena: %d failures\n" : "af scratch arena: ok\n", fails);
    return fails ? 1 : 0;
}
