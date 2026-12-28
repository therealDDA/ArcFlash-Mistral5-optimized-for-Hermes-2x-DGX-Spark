#pragma once
// AF_KV_SPLIT=2, device side: page table expansion, union tables and the history gather over RDMA. Concepts are in af_kv_split.h, the
// query parallel decode path is in af_kvs_decode.cuh.

#include "af_kv_split.h"
#include "nc_rdma.h"

#include <atomic>
#include <cuda_runtime.h>

namespace nc {

constexpr int KVS_MAX_LANES = 32;   // SmqaLaneBatch::MAX_LANES

// The lanes of one attention layer call. Passed to kernels by value.
struct KvsLanes {
    int             n = 0;                       // lanes
    int             bundles = 0;                 // sum of hist[]: bundles to exchange
    int             scratch_used = 0;            // sum of the scratch pages of all lanes
    const uint32_t* r_table[KVS_MAX_LANES];      // bank R of the lane's slot
    int             pages[KVS_MAX_LANES];        // logical pages that hold [0, start + rows)
    int             hist[KVS_MAX_LANES];         // bundles that hold [0, start)
    int             scratch_off[KVS_MAX_LANES];  // first scratch page of the lane
    int             list_off[KVS_MAX_LANES];     // first entry of the lane in the exchange list

    // Appends a lane with history [0, start) and new rows [start, start + rows)
    void add(const uint32_t* r, int start, int rows) {
        r_table[n]     = r;
        pages[n]       = kvs_pages(start + rows);
        hist[n]        = kvs_bundles(start);
        scratch_off[n] = scratch_used;
        list_off[n]    = bundles;
        scratch_used += kvs_bundles(start + rows);
        bundles += hist[n];
        ++n;
    }
};

// Everything the kernels need, fixed after startup
struct KvsDevice {
    int       rank = 0, layers = 0, capacity = 0;   // capacity = bundles, also the number of the dump page
    int       table_stride  = 0;                    // logical 256 token pages per slot
    int       scratch_pages = 0;
    uint8_t*  kv_pool = nullptr;                    // [layers * (capacity + 1)] K/V pages
    uint8_t*  idx_pool = nullptr;
    uint8_t*  kv_scratch = nullptr;                 // [scratch_pages] K/V pages of the peer
    uint8_t*  idx_scratch = nullptr;
    KvsView   kv_view, idx_view;
    uint32_t* u_kv  = nullptr;                      // [KVS_MAX_LANES][table_stride] union tables of the current layer
    uint32_t* u_idx = nullptr;                      // same pointer as u_kv when both views number the pages alike
    uint32_t* list_src = nullptr;                   // [scratch_pages] physical page of the k-th exchanged bundle
    uint32_t* list_dst = nullptr;                   // [scratch_pages] scratch page that receives the peer's half of it
    uint32_t* h_err    = nullptr;                   // pinned [4]: set by kernels when the ranks disagree (KvsError)

    int      layer_pages() const { return capacity + 1; }
    uint8_t* kv_layer(int l) const;
    uint8_t* idx_layer(int l) const;
};

// h_err[0]: 0 = fine, otherwise one of these. h_err[1..3]: see kvs_stop_on_error().
enum KvsError : uint32_t { KVS_ERR_NONE = 0, KVS_ERR_PEER_LIST = 1, KVS_ERR_TABLE = 2, KVS_ERR_PEER_ROWS = 3 };

[[noreturn]] void kvs_fatal(int rank, const char* what, long long a = 0, long long b = 0, long long c = 0);
// Errors are written by the GPU some time after the launch. Every gather, every eager decode layer, every scheduler round of rank 0 and
// every command of the worker look at them, so a disagreement of the ranks stops the engine within one step instead of producing
// plausible but wrong text.
void kvs_stop_on_error(const KvsDevice& d);

// Largest number of page pairs in one message of `cap` bytes, after the 16 byte trailer
int kvs_pages_per_message(size_t cap);

// Bank R [from, total) of one slot -> bank W [2 from, 2 total)
void launch_kvs_expand_write_table(const uint32_t* r_table, uint32_t* w_table, int from, int total, int rank, uint32_t dump, cudaStream_t stream);

// Builds the union tables of `lanes` for one layer and copies the peer's half of all history bundles into the scratch pages.
// Both ranks must call it with the same lanes, and no other collective may be open on the channel. Returns the number of messages.
int launch_kvs_history_gather(const RdmaDevChannel& ch, const KvsDevice& d, int layer, const KvsLanes& lanes, cudaStream_t stream);

// AF_KV_SPLIT_CHECK: compares bank W with bank R, then fills the dump page of the layer with NaN keys and values.
void launch_kvs_check_tables(const KvsDevice& d, int layer, const KvsLanes& lanes, const uint32_t* const* w_tables, cudaStream_t stream);

// Which table a kernel gets:
//   - Readers of own rows use bank R (KvPagePool::slot_bundles_dev) with the pool layer pointer, local rows and kvs_n_local(). Writers
//     use bank W (slot_table_dev, also in SmqaLaneBatch::page_table) with global positions.
//   - Both flash emitters record dec_unpack_ev_ behind the MoE projection exchange and set KvsState::open_ev. The mixer calls
//     kvs_wait_open_collective() before its first exchange on main_stream_.

// For other paths that call run_sparse_mqa_layer:
//   - The gather runs in line on main_stream_, so no collective may be open on another stream at that moment. A path whose collectives all
//     run on rdma_stream_ and may still be open calls kvs_gather_on_rdma_stream() with the arguments of the layer right before it. The
//     sequence parallel trunk needs this: the shortcut all-gather of the attention block is open while its mixer runs.
//   - A path with a collective open on moe_stream_ sets KvsState::open_ev to an event behind its last kernel instead.
//   - A scratch arena calls kvs_use_caller_scratch() before the pool is allocated and passes its buffer to kvs_attach(). AF_KV_SPLIT_SCRATCH
//     = moe must not reach an arena, because the history would then lie in a buffer that the arena counts as free.

// Buffers of the query parallel decode path, allocated at startup (about 0.8 MiB). One layer uses them at a time, on main_stream_.
struct SmqaLaneBatch;
struct KvsRows;
struct KvsDecode {
    KvsRows*       rows    = nullptr;             // the rows of the current graph or layer call
    SmqaLaneBatch* batch   = nullptr;             // lane batch of the eager path. Graphs bring their own
    uint32_t*      own_ord = nullptr;             // [KVS_QP_ROWS, KVS_TOPK] score ordinals of the local top-K list, 0 = no entry
    int32_t*       sel     = nullptr;             // [KVS_QP_ROWS, KVS_TOPK] own part of the global top K, local rows
    int32_t*       n_sel   = nullptr;             // [KVS_QP_ROWS]
    uint4*         q_peer  = nullptr;             // [KVS_QP_ROWS, KVS_HEADS * KVS_HEAD_DIM] BF16 queries of the peer's heads
    float*         o_part  = nullptr;             // partial softmax states, shared with the replicated path (DsaDecodeParts)
    float*         m_part  = nullptr;
    float*         l_part  = nullptr;
    int            sm_count = 48;
    void*          block   = nullptr;
};

// State of the split inside the engine
struct KvsState {
    bool        on = false;
    KvsConfig   cfg;
    KvsDevice   dev;
    KvsDecode   qp;
    cudaEvent_t go_ev = nullptr, done_ev = nullptr;
    // One gather that was started ahead of its layer
    int         ready_layer = -1, ready_slot = -1, ready_start = 0, ready_rows = 0;
    // Set by a caller that has a collective open on another stream: the next gather first waits for this event
    cudaEvent_t open_ev = nullptr;
    void*       d_tables = nullptr;                // union tables and exchange lists
    // Counters since startup, read by the metrics thread
    std::atomic<uint64_t> gathers{0}, gathers_ahead{0}, messages{0}, bundles{0};
};

// Pointers and tables for one single lane attention layer. Kernels get kv with pt_kv and idx with pt_idx.
struct KvsLayer {
    uint8_t*        kv;
    uint8_t*        idx;
    const uint32_t* pt_kv;
    const uint32_t* pt_idx;
};

} // namespace nc
