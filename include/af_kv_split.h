#pragma once
// AF_KV_SPLIT=2 for two ranks: every rank stores the FP8 K/V rows and the DSA index rows of its own positions only, so the same
// memory holds twice as many tokens. Ownership alternates every 256 tokens.
//
//   bundle    512 consecutive tokens of one sequence. Unit of the allocator, of refcounts, of prefix sharing and of COW.
//             Bundle ids are identical on both ranks. One bundle is one physical 256 row page per layer on each rank.
//   bank R    per slot: bundle number (= local page, local row >> 8) -> physical page
//   bank W    per slot: logical 256 token page -> physical page if this rank owns it, otherwise the dump page. Writers only.
//   union U   per lane, rebuilt for every layer: logical page -> own pool page or a scratch page that holds the peer's copy.
//
// This header has no CUDA dependency, so host tests can include it. Launchers are in af_kv_split.cuh.

#include <cstddef>
#include <cstdint>
#include <string>

#if defined(__CUDACC__)
#define KVS_HD __host__ __device__ __forceinline__
#else
#define KVS_HD inline
#endif

namespace nc {

constexpr int KVS_WORLD         = 2;
constexpr int KVS_PAGE_TOKENS   = 256;                         // interleave, equal to KV_PAGE_TOKENS
constexpr int KVS_BUNDLE_TOKENS = KVS_WORLD * KVS_PAGE_TOKENS;

// ---- Coordinates. p = global position, j = local row on rank r. global(., r) is increasing, so p < V is j < n_local(V, r). ----
KVS_HD int kvs_owner(int p) { return (p >> 8) & 1; }
KVS_HD int kvs_local(int p) { return ((p >> 9) << 8) | (p & 255); }
KVS_HD int kvs_global(int j, int r) { return ((j >> 8) << 9) | (r << 8) | (j & 255); }
KVS_HD int kvs_n_local(int V, int r) {
    const int rest = (V & 511) - (r << 8);
    return ((V >> 9) << 8) + (rest < 0 ? 0 : (rest > 256 ? 256 : rest));
}
// Pages and bundles that hold the positions [0, n)
KVS_HD int kvs_pages(int n)   { return (n >> 8) + ((n & 255) != 0); }
KVS_HD int kvs_bundles(int n) { return (n >> 9) + ((n & 511) != 0); }

// ---- Physical layout ----------------------------------------------------------------------------------------------------------
// Pool pages of layer l start at page l * layer_pages. Page `capacity` of every layer is the dump page: writers send peer rows there
// and nothing reads it. Kernels address memory as base + size_t(entry) * page_bytes, so a table entry is a page number relative to
// the base pointer that is passed next to the table.
//
// KvsView gives the numbering for a union table. The peer pages may lie before or after the pool, so the view picks the lower of the
// two as its base. The K/V buffer and the index buffer have one view each. When both views number the pages in the same way, one
// union table serves both.
struct KvsView {
    uint8_t* base     = nullptr;   // pass as the layer pointer of kernels that use the union table (no layer offset is added)
    uint32_t pool0    = 0;         // number of pool page 0 of layer 0
    uint32_t scratch0 = 0;         // number of the first scratch page

    KVS_HD bool same_numbering(const KvsView& o) const { return pool0 == o.pool0 && scratch0 == o.scratch0; }
};

// First address >= buf whose distance to `pool` is a multiple of page_bytes. The distance may be negative.
inline uint8_t* kvs_align_scratch(const uint8_t* pool, uint8_t* buf, size_t page_bytes) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(pool), b = reinterpret_cast<uintptr_t>(buf);
    const uintptr_t rem = (b >= p) ? (b - p) % page_bytes : (page_bytes - (p - b) % page_bytes) % page_bytes;
    return buf + (rem == 0 ? 0 : page_bytes - rem);
}

// Builds the view of one buffer. Returns false when the distance is not a whole number of pages or does not fit 32 bits.
inline bool kvs_make_view(uint8_t* pool, uint8_t* scratch, size_t page_bytes, size_t pool_pages, size_t scratch_pages, KvsView& v) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(pool), s = reinterpret_cast<uintptr_t>(scratch);
    const uintptr_t dist = (s >= p) ? s - p : p - s;
    if (pool == nullptr || scratch == nullptr || dist % page_bytes != 0) return false;
    const size_t pages = dist / page_bytes;
    if (pages + pool_pages + scratch_pages > UINT32_MAX) return false;
    v.base     = (s >= p) ? pool : scratch;
    v.pool0    = (s >= p) ? 0u : static_cast<uint32_t>(pages);
    v.scratch0 = (s >= p) ? static_cast<uint32_t>(pages) : 0u;
    return true;
}

// Entry of a union table for logical page lp. `r_page` is bank R at lp >> 1.
KVS_HD uint32_t kvs_union_entry(const KvsView& v, uint32_t layer_first_page, uint32_t scratch_off, uint32_t r_page, int lp, int rank) {
    return (lp & 1) == rank ? v.pool0 + layer_first_page + r_page : v.scratch0 + scratch_off + static_cast<uint32_t>(lp >> 1);
}
// Entry of bank W for logical page lp, relative to the layer base like every page table of the engine
KVS_HD uint32_t kvs_write_entry(uint32_t r_page, uint32_t dump, int lp, int rank) { return (lp & 1) == rank ? r_page : dump; }

// ---- Query parallel decode (AF_KV_SPLIT_DECODE=1) ------------------------------------------------------------------------------
// The history stays where it is. Every rank sends the queries of its own heads to the peer, attends with all heads over its own rows
// and sends the partial softmax state of the peer's heads back. A row of global length V > KVS_TOPK first needs the exact global top
// KVS_TOPK: every rank sends the score ordinals of its local top KVS_TOPK (0 = no entry), which contains its part of the global one.
constexpr int KVS_TOPK     = 2048;
constexpr int KVS_HEADS    = 16;     // query heads per rank
constexpr int KVS_HEAD_DIM = 256;
constexpr int KVS_QP_ROWS  = 32;     // query rows of one layer call, over all lanes

// Rows whose score equals the KVS_TOPK-th largest one fill the places above it. The ranks hold e0 and e1 of them and `need` places are
// left, need <= e0 + e1. Returns the share of rank 0, rank 1 takes the rest. Halves, unless one rank has fewer: a run of equal scores
// (all zero, for example) then costs both ranks the same.
KVS_HD uint32_t kvs_ties_of_rank0(uint32_t need, uint32_t e0, uint32_t e1) {
    const uint32_t half = need - need / 2, least = need > e1 ? need - e1 : 0u;
    const uint32_t t = half > least ? half : least;
    return t < e0 ? t : e0;
}

// Message 1: [header][Q: rows * 8 KiB, BF16][ordinals: rows * 8 KiB, only when a row is longer than KVS_TOPK]
// Message 2: [header][{m, l} of every head: rows * 128 B][unnormalized output: rows * 16 KiB, F32]
// The sizes depend on values that both hosts know, so both ranks pick the same number of rails.
constexpr size_t KVS_QP_HEADER = 64;
constexpr size_t KVS_QP_Q_ROW  = static_cast<size_t>(KVS_HEADS) * KVS_HEAD_DIM * 2;
constexpr size_t KVS_QP_O_ROW  = static_cast<size_t>(KVS_TOPK) * 4;
constexpr size_t KVS_QP_ML_ROW = static_cast<size_t>(KVS_HEADS) * 8;
constexpr size_t KVS_QP_V_ROW  = static_cast<size_t>(KVS_HEADS) * KVS_HEAD_DIM * 4;
KVS_HD size_t kvs_qp_bytes_1(int rows, bool long_ctx) {
    return KVS_QP_HEADER + static_cast<size_t>(rows) * (KVS_QP_Q_ROW + (long_ctx ? KVS_QP_O_ROW : 0));
}
KVS_HD size_t kvs_qp_bytes_2(int rows) { return KVS_QP_HEADER + static_cast<size_t>(rows) * (KVS_QP_ML_ROW + KVS_QP_V_ROW); }

// AF_KV_BULK_PREFIX. Row lengths come from the graph, so layout and the
// byte count of message one have to be computable on the GPU. Rank zero
// owns the first half of each bundle and can never have fewer valid rows.
// When a local list is short, dsa_decode_reduce_hist_kernel places all
// valid positions before its -1 padding. A global short row uses no list.
constexpr int KVS_BULK_UNIT = 16;  // 16 ordinals per 64-byte line
// The mesh first agrees on the rail threshold. Zero means disabled.
// The engine also checks the layout version, including on a reused mesh.
constexpr uint32_t KVS_BULK_VERSION = 3;
inline bool kvs_bulk_agree(uint32_t ours, uint32_t peer, int common_rails) {
    return ours == peer || (common_rails == 1 && ours != 0 && peer != 0);
}
KVS_HD int kvs_bulk_units(int length) {
    if (length <= KVS_TOPK) return 0;
    const int owned = kvs_n_local(length, 0);
    return ((owned < KVS_TOPK ? owned : KVS_TOPK) + KVS_BULK_UNIT - 1) / KVS_BULK_UNIT;
}
KVS_HD size_t kvs_bulk_bytes(int rows, int units) {
    return kvs_qp_bytes_1(rows, false) + static_cast<size_t>(units) * KVS_BULK_UNIT * sizeof(uint32_t);
}
// A graph must keep its rail count even when lengths change between
// replays. If the two extremes straddle the threshold, retain fixed rows.
inline bool kvs_bulk_eligible(int rows, bool long_ctx, int rails, uint32_t dual) {
    return long_ctx && rows >= 1 && rows <= KVS_QP_ROWS &&
        (rails < 2 || kvs_qp_bytes_1(rows, false) >= dual || kvs_qp_bytes_1(rows, true) < dual);
}

// ---- Where the peer's pages are kept while a layer needs them -------------------------------------------------------------------
enum KvsScratch : int {
    KVS_SCRATCH_OWN   = 0,   // behind the last layer of the pool
    KVS_SCRATCH_MOE   = 1,   // inside moe_o_grouped, which is idle from the block before an SMQA layer to the end of its attention
    KVS_SCRATCH_BOUND = 2    // a buffer supplied by the caller (the scratch arena)
};
constexpr size_t KVS_MOE_SKIP_BYTES = 2ull << 20;   // the head of moe_o_grouped stays with the MoE of decode steps (at most 32 rows)

// Bytes of a buffer that can hold `pages` K/V pages and `pages` index pages at any alignment
inline size_t kvs_scratch_bytes(int pages, size_t kv_page_bytes, size_t idx_page_bytes) {
    return static_cast<size_t>(pages + 1) * (kv_page_bytes + idx_page_bytes);
}

// ---- Configuration, agreement of both ranks and startup refusals ------------------------------------------------------------------
struct KvsConfig {
    int32_t split        = 0;     // AF_KV_SPLIT
    int32_t decode       = 0;     // AF_KV_SPLIT_DECODE: 1 = query parallel graphs, 0 = history gather in the eager path
    int32_t prelaunch    = 1;     // AF_KV_SPLIT_PRELAUNCH
    int32_t scratch      = 0;     // KvsScratch
    int32_t check        = 0;     // AF_KV_SPLIT_CHECK
    int32_t union_tokens = 0;     // longest sequence the scratch pages cover
    int32_t pool_pages   = 0;     // NC_KV_POOL_PAGES, 256 token pages over both ranks (0 = not set)
    int32_t slots        = 0;
    int32_t max_seq_len  = 0;
    int32_t max_batch    = 0;
    int32_t batched      = 1;     // NC_USE_BATCHED_SMQA: one gather for all lanes of a step, or one per lane

    int bundles() const { return pool_pages / KVS_WORLD; }
    int scratch_pages() const { return kvs_bundles(union_tokens); }
};

// What the engine found out about the model and the platform
struct KvsFacts {
    int    world          = 1;
    bool   rdma_active    = false;
    size_t rdma_cap       = 0;
    bool   paged          = false;
    bool   fitq2          = false;
    int    dsa_heads      = 0;
    int    dsa_topk       = 0;
    int    local_heads    = 0;
    int    smqa_layers    = 0;
    bool   decode_split_k = true;   // NC_DECODE_ATTN_SPLITK
};

struct KvsWire {
    uint32_t  magic   = 0x3253564Bu;   // "KVS2"
    uint32_t  version = 2;
    KvsConfig cfg;
};

// The settings of this process: AF_ knobs, NC_KV_POOL_PAGES and NC_USE_BATCHED_SMQA
KvsConfig kvs_config(int max_seq_len, int max_slots, int max_batch);
// Name of the first setting that differs, or an empty string. Two engines with the split off always agree.
std::string kvs_first_difference(const KvsWire& a, const KvsWire& b);

// Why the split cannot run, or an empty string. Always empty with the split off.
std::string kvs_refusal(const KvsConfig& c, const KvsFacts& f);

} // namespace nc
