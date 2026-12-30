#pragma once
// ArcFlash scratch arena: one allocation for the phase bound scratch buffers of the engine. Host code only, no CUDA calls.
// The table (buffers, phases, uses) is include/af_arena.def. Lifetimes are derived from it, never written by hand.
// tools/memplan.py contains the same planner and must return the same offsets (tests/test_af_memplan.py compares them).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nc {

// Any two buffers are disjoint on their first AF_ARENA_SMALL_ROWS rows, whatever the phase. Covers decode graphs (up to 32 rows),
// packed prefill (up to 512) and every prefill chunk below 1024 rows, which use other stream orders than the phase table.
constexpr int      AF_ARENA_SMALL_ROWS = 1024;
constexpr int      AF_ARENA_PAUSE_ROWS = 2048;         // the same window with AF_AR_PAUSE. Longer chunks beside a held one: clear_of_held()
constexpr int      AF_ARENA_SLIM_ROWS    = 4096;         // AF_ARENA_QB_SLIM: moe_inter wave cap (40,960 slots = 140 MiB) and gdp_norm_out cap (10 MiB)
constexpr int      AF_ARENA_SHARED_ROWS  = 9216;         // AF_ARENA_SEQ_SLIM: 2-unit ring cap for shared_out (2 x 4608 rows = 99 MiB)
constexpr int      AF_ARENA_WACC_OG_ROWS = 32;           // AF_MOE_WAVE_ACCUM: decode-only moe_o_grouped cap (983,040 B floor)
constexpr uint64_t af_arena_a8_row_bytes(uint64_t dim) { return dim + (dim >> 7) * 4 + 4; }
constexpr uint64_t AF_ARENA_ALIGN        = 1ULL << 20;
constexpr uint64_t AF_ARENA_GUARD        = 64ULL << 10;  // AF_SCRATCH_CANARY: guard bytes behind every buffer
constexpr int      AF_ARENA_ITERS        = 3000;
// The chunk sizes the phase table covers. With any other MAX_BATCH the engine keeps upstream's buffers, and so must the memory plan.
constexpr bool     af_arena_rows_ok(int max_batch) { return max_batch >= 2048 && max_batch <= 32768 && max_batch % 256 == 0; }

enum AfArenaFeature : uint32_t { AF_AR_BASE = 0, AF_AR_KVS = 1, AF_AR_EARLY = 2, AF_AR_SEQ = 4, AF_AR_VIS = 8, AF_AR_PAUSE = 16, AF_AR_SLIM = 32, AF_AR_SEQSLIM = 64, AF_AR_WACC = 128, AF_AR_ALL = 255 };
enum AfArenaFlag : uint32_t { AF_AR_PLAIN = 0, AF_AR_PERSIST = 1, AF_AR_EXT = 2, AF_AR_EXCL = 4, AF_AR_SEQFULL = 8, AF_AR_PAUSED = 16, AF_AR_SLIM4K = 32, AF_AR_WACCFULL = 64, AF_AR_WACC32 = 128 };

enum class AfBuf : int {
#define AF_ABUF(name, row_bytes, rows, fixed_bytes, feature, flags, help) name,
#include "af_arena.def"
    COUNT_
};
enum class AfPhase : int {
#define AF_APHASE(name, feature, next, uses, help) name,
#include "af_arena.def"
    COUNT_
};
constexpr int AF_BUF_COUNT   = static_cast<int>(AfBuf::COUNT_);
constexpr int AF_PHASE_COUNT = static_cast<int>(AfPhase::COUNT_);

struct AfArenaBufDef {
    const char* name;
    uint64_t    row_bytes;
    int         rows;         // 0 = MAX_BATCH
    uint64_t    fixed_bytes;
    uint32_t    feature, flags;
    const char* help;
};
struct AfArenaPhaseDef {
    const char* name;
    uint32_t    feature;
    const char* next;
    const char* uses;
    const char* help;
};
const AfArenaBufDef&   af_arena_buf(int i);
const AfArenaPhaseDef& af_arena_phase(int i);
int                    af_arena_find_buf(const std::string& name);    // -1 when unknown
int                    af_arena_find_phase(const std::string& name);  // -1 when unknown

// ---- generic placement problem (also used by the property tests with random tables) ----
struct AfArenaItem {
    std::string name;
    uint64_t    full  = 0;  // bytes used by a full chunk
    uint64_t    small = 0;  // bytes used by the first rows (the decode window)
    uint32_t    flags = 0;  // AF_AR_PERSIST, AF_AR_EXCL
};
struct AfArenaStage {
    std::string      name;
    uint64_t         reads = 0, writes = 0, scratch = 0;  // one bit per item. An update is a read without a write bit
    std::vector<int> next;
    bool             boundary = false;  // between two commands: only persistent items may be live
};
struct AfArenaProblem {
    std::vector<AfArenaItem>  items;   // at most 64
    std::vector<AfArenaStage> stages;
};
struct AfArenaPlan {
    std::vector<uint64_t> off;       // per item
    std::vector<uint64_t> live_in;   // per stage: items whose content is needed when it starts
    std::vector<uint64_t> occupied;  // per stage: items that hold or may receive data during it
    uint64_t              total = 0;
    uint64_t              floor = 0;       // largest sum of occupied items of one stage, no placement can be smaller
    int                   floor_stage = -1;
};

// Backward liveness pass. Fails when content is used that no earlier stage defines, or when a scratch use destroys live content.
bool af_arena_liveness(const AfArenaProblem& p, AfArenaPlan& plan, std::string& err);
// Deterministic placement: size descending first fit, then up to `iters` pair swaps from a fixed LCG. Stops at the lower bound.
bool af_arena_solve(const AfArenaProblem& p, AfArenaPlan& plan, std::string& err, int iters = AF_ARENA_ITERS);
// Independent check of a placement. Finds the content that is still needed by a forward search from every stage instead of the
// backward pass, and compares every pair directly. Uses only plan.off and plan.total.
bool af_arena_verify(const AfArenaProblem& p, const AfArenaPlan& plan, std::string& err);

// Feature bits for the given settings. mode = AF_SCRATCH_ARENA: 1 = what is on at startup, 2 = also what may be switched on later
// (AF_MOE_EARLY and AF_PREFILL_YIELD are RUNTIME knobs, but the placement is fixed at startup).
uint32_t af_arena_features(int mode, int64_t kv_split, bool moe_early, bool seq_trunk, bool prefill_yield, bool vision, bool slim = false, bool seq_slim = false, bool wave_accum = false);

// Phase of a block of the two-rank sequence trunk (AF_TP2_SEQ_TRUNK). mixer_launched = false: before the block starts any work,
// true: right behind the launch of its mixer. hist_early: the history of the next SMQA block is gathered beside this GDP mixer.
enum class AfBlockFfn { NONE, DENSE, MOE };
AfPhase af_arena_seq_phase(bool gdp, AfBlockFfn ffn, bool last_block, bool mixer_launched, bool hist_early);
// Extended phase selector for AF_ARENA_SEQ_SLIM: step 0 = before mixer, 1 = after mixer (before latent_/a_last), 2 = after latent_/a_last (QB2/QD2).
AfPhase af_arena_seq_phase(bool gdp, AfBlockFfn ffn, bool first_block, bool last_block, int step, bool hist_early, bool seq_slim);

struct AfRange {
    uint8_t* p = nullptr;
    uint64_t n = 0;
    int      item = -1;  // guard ranges: the buffer in front of it
};

// ---- the engine's arena ----
class AfScratchArena {
public:
    // guard: extra bytes behind every buffer (AF_ARENA_GUARD with the canary, otherwise 0)
    void configure(int max_batch, uint32_t features, uint64_t guard);

    // Registers one buffer. `dst` receives the pointer in bind(). `bytes` is what upstream would allocate, `row_bytes` its row size
    // (0 for EXT buffers, whose size is `bytes`). Row limits come from the table.
    bool add(AfBuf b, void** dst, uint64_t row_bytes, uint64_t bytes, std::string& err);

    bool plan(std::string& err);         // solve plus verify. Fails when an active buffer was not registered
    void bind(void* base);               // sets every registered pointer
    void track(AfBuf b, void* ptr, uint64_t bytes);  // records a separate allocation (arena off), for the poison mode

    bool analyse(std::string& err);      // liveness only, for tracked allocations. plan() includes it
    // After plan(): no other buffer touches wide_streams with the rows of a chunk of up to `rows`, so such chunks can run beside a held one
    bool clear_of_held(int rows, std::string& err) const;

    // ---- debug modes, after plan() + bind() or track() + analyse() ----
    // Registered bytes that no phase needs any more when `ph` starts: poison them. Overlap with a live buffer is left out.
    std::vector<AfRange> dead_ranges(AfPhase ph) const;
    std::vector<AfRange> idle_ranges(AfPhase ph) const; // the part of dead_ranges() outside every buffer (and guard) in use during `ph`
    std::vector<AfRange> guards(AfPhase ph) const;      // guard bytes behind the buffers in use during `ph`
    bool boundary(AfPhase ph) const { return prob_.stages[static_cast<size_t>(stage_of(ph))].boundary; }  // other commands run here
    bool follows(AfPhase from, AfPhase to) const;       // may `to` come directly after `from`?

    // Problem for the static table with the registered sizes.
    bool build(AfArenaProblem& p, std::string& err) const;

    bool     active(AfBuf b) const { return e_[static_cast<int>(b)].present; }
    uint64_t bytes(AfBuf b) const { return e_[static_cast<int>(b)].full; }     // without guard
    void*    ptr(AfBuf b) const { return e_[static_cast<int>(b)].ptr; }
    uint64_t row_bytes(AfBuf b) const { return e_[static_cast<int>(b)].row; }
    uint64_t total() const { return plan_.total; }
    uint64_t guard() const { return guard_; }
    int      small_rows() const { return (feat_ & AF_AR_PAUSE) ? AF_ARENA_PAUSE_ROWS : AF_ARENA_SMALL_ROWS; }
    uint32_t features() const { return feat_; }
    void*    base() const { return base_; }
    const AfArenaPlan& result() const { return plan_; }
    std::string size_notes() const { return notes_; }  // buffers whose row size differs from the table

    // Stage index of a phase in the built problem, -1 when its feature is off. Item index of a buffer, -1 when absent.
    int stage_of(AfPhase ph) const { return stage_[static_cast<int>(ph)]; }
    int item_of(AfBuf b) const { return item_[static_cast<int>(b)]; }

private:
    struct Entry { void** dst = nullptr; void* ptr = nullptr; uint64_t row = 0, full = 0, small = 0; bool present = false; };
    void number();
    Entry       e_[AF_BUF_COUNT];
    int         stage_[AF_PHASE_COUNT] = {};
    int         item_[AF_BUF_COUNT]    = {};
    int         batch_ = 0;
    uint32_t    feat_  = 0;
    uint64_t    guard_ = 0;
    void*       base_  = nullptr;
    AfArenaProblem prob_;
    AfArenaPlan plan_;
    std::string notes_;
};

// Bytes of the gather scratch of the split KV cache (AF_KV_SPLIT=2) for sequences up to `tokens`: one K/V page and one index page per
// 512 tokens, plus one page of each so that both parts can be aligned to their pool. Same rule as kvs_scratch_bytes().
constexpr uint64_t AF_KV_PAGE_BYTES  = 256ULL * 528;  // 256 rows of one layer
constexpr uint64_t AF_IDX_PAGE_BYTES = 256ULL * 132;
constexpr uint64_t af_hist_bytes(int64_t tokens) {
    return (static_cast<uint64_t>((tokens + 511) / 512) + 1) * (AF_KV_PAGE_BYTES + AF_IDX_PAGE_BYTES);
}

} // namespace nc
