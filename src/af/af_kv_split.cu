// AF_KV_SPLIT=2: kernels and launchers of the token split KV cache, plus the engine members that use them.
// Concepts: include/af_kv_split.h. Protocol of the gather: src/af/af_kvs_rdma.cuh.
#include "af_kv_split.cuh"
#include "af_kvs_rdma.cuh"
#include "af_knobs.h"
#include "af_peer.h"
#include "af_rdma_order.h"
#include "af_smqa_prefill.cuh"
#include "nc_engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <optional>

namespace nc {

static_assert(KVS_PAGE_TOKENS == KV_PAGE_TOKENS && KVS_PAGE_TOKENS == INDEXER_PAGE_TOKENS, "the interleave must be one KV page");
static_assert(KVS_MAX_LANES == SmqaLaneBatch::MAX_LANES, "lane limits differ");

namespace {

constexpr size_t KVS_KV_U4    = KV_PAGE_BYTES >> 4;               // 8,448
constexpr size_t KVS_IDX_U4   = static_cast<size_t>(INDEXER_PAGE_BYTES) >> 4;   // 2,112
constexpr size_t KVS_PAIR_U4  = KVS_KV_U4 + KVS_IDX_U4;           // one K/V page plus one index page: 168,960 B
constexpr size_t KVS_TRAILER  = 16;                               // {layer and count, first entry, hash of the bundle ids, total}

// ---- Page tables ----------------------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(256) af_kvs_expand_w_kernel(
    const uint32_t* __restrict__ r_table, uint32_t* __restrict__ w_table, int from, int total, int rank, uint32_t dump)
{
    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int i = from + static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); i < total; i += stride) {
        const uint32_t r = r_table[i];
        w_table[2 * i]     = kvs_write_entry(r, dump, 2 * i, rank);
        w_table[2 * i + 1] = kvs_write_entry(r, dump, 2 * i + 1, rank);
    }
}

// One block per lane. Pages past the end of the lane map to the dump page of the layer: kernels that work on whole tiles may look
// those entries up, and every entry must stay inside the buffers.
__global__ void __launch_bounds__(256) af_kvs_union_table_kernel(
    KvsLanes ln, uint32_t* __restrict__ u_kv, uint32_t* __restrict__ u_idx, int stride,
    KvsView kv, KvsView idx, uint32_t layer_first_page, uint32_t dump, int rank,
    uint32_t* __restrict__ list_src, uint32_t* __restrict__ list_dst)
{
    const int l = blockIdx.x, tid = threadIdx.x;
    const uint32_t* r = ln.r_table[l];
    const uint32_t off = static_cast<uint32_t>(ln.scratch_off[l]);
    uint32_t* ukv  = u_kv + static_cast<size_t>(l) * stride;
    uint32_t* uidx = u_idx + static_cast<size_t>(l) * stride;
    for (int lp = tid; lp < stride; lp += 256) {
        uint32_t a, b;
        if (lp < ln.pages[l]) {
            const uint32_t rp = r[lp >> 1];
            a = kvs_union_entry(kv, layer_first_page, off, rp, lp, rank);
            b = kvs_union_entry(idx, layer_first_page, off, rp, lp, rank);
        } else {
            a = kv.pool0 + layer_first_page + dump;
            b = idx.pool0 + layer_first_page + dump;
        }
        ukv[lp] = a;
        if (u_idx != u_kv) uidx[lp] = b;
    }
    const int lo = ln.list_off[l];
    for (int i = tid; i < ln.hist[l]; i += 256) {
        list_src[lo + i] = r[i];
        list_dst[lo + i] = off + static_cast<uint32_t>(i);
    }
}

// ---- History gather: message = [n K/V pages][n index pages][trailer] ----------------------------------------------------------------

__device__ __forceinline__ uint4 kvs_trailer(const uint32_t* list_src, int layer, int c0, int n, int total) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; ++i) h = (h ^ list_src[c0 + i]) * 16777619u;
    return make_uint4((static_cast<uint32_t>(layer) << 16) | static_cast<uint32_t>(n), static_cast<uint32_t>(c0), h, static_cast<uint32_t>(total));
}

__global__ void __launch_bounds__(256) af_kvs_hist_pack_kernel(
    RdmaDevChannel ch, const uint8_t* __restrict__ kv_layer, const uint8_t* __restrict__ idx_layer,
    const uint32_t* __restrict__ list_src, int layer, int c0, int n, int total, uint32_t seq_off)
{
    const uint64_t s = kvs_next_seq(ch) + seq_off;
    uint4* out = reinterpret_cast<uint4*>(ch.src[kvs_slot(s)][ch.rank]);
    const size_t tid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x, st = static_cast<size_t>(gridDim.x) * 256;
    const size_t nk = static_cast<size_t>(n) * KVS_KV_U4, ni = static_cast<size_t>(n) * KVS_IDX_U4;
    for (size_t i = tid; i < nk; i += st) {
        const size_t p = i / KVS_KV_U4;
        out[i] = reinterpret_cast<const uint4*>(kv_layer + static_cast<size_t>(list_src[c0 + p]) * KV_PAGE_BYTES)[i - p * KVS_KV_U4];
    }
    for (size_t i = tid; i < ni; i += st) {
        const size_t p = i / KVS_IDX_U4;
        out[nk + i] = reinterpret_cast<const uint4*>(idx_layer + static_cast<size_t>(list_src[c0 + p]) * INDEXER_PAGE_BYTES)[i - p * KVS_IDX_U4];
    }
    if (tid == 0) out[nk + ni] = kvs_trailer(list_src, layer, c0, n, total);
    kvs_post_grid(ch, s, static_cast<uint32_t>((nk + ni) * 16 + KVS_TRAILER), RDMA_OP_ALLREDUCE);
}

// Waits on one block, so that the rest of the GPU stays free for the other streams
__global__ void __launch_bounds__(32) af_kvs_wait_kernel(RdmaDevChannel ch, uint32_t seq_off, int dual_rail) {
    const uint64_t s = kvs_next_seq(ch) + seq_off;
    const int slot = kvs_slot(s), lane = threadIdx.x;
    if (lane < ch.world) {
        if (lane == ch.rank) {
            while (kvs_ld_acq_sys(&ch.post[slot]->seq) != s) {}
        } else {
            while (kvs_ld_acq_sys(&ch.wait[slot][lane][0]->seq) != s) {}
            if (dual_rail) while (kvs_ld_acq_sys(&ch.wait[slot][lane][1]->seq) != s) {}
        }
    }
    __syncwarp();
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__global__ void __launch_bounds__(256) af_kvs_hist_unpack_kernel(
    RdmaDevChannel ch, uint8_t* __restrict__ kv_scratch, uint8_t* __restrict__ idx_scratch,
    const uint32_t* __restrict__ list_src, const uint32_t* __restrict__ list_dst, int layer, int c0, int n, int total,
    uint32_t seq_off, int finish, uint32_t* __restrict__ h_err)
{
    const uint64_t s = kvs_next_seq(ch) + seq_off;
    const uint8_t* in = ch.src[kvs_slot(s)][ch.rank ^ 1];
    const size_t tid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x, st = static_cast<size_t>(gridDim.x) * 256;
    const size_t nk = static_cast<size_t>(n) * KVS_KV_U4, ni = static_cast<size_t>(n) * KVS_IDX_U4;
    for (size_t i = tid; i < nk; i += st) {
        const size_t p = i / KVS_KV_U4;
        reinterpret_cast<uint4*>(kv_scratch + static_cast<size_t>(list_dst[c0 + p]) * KV_PAGE_BYTES)[i - p * KVS_KV_U4] = kvs_ld_cv16(in + i * 16);
    }
    for (size_t i = tid; i < ni; i += st) {
        const size_t p = i / KVS_IDX_U4;
        reinterpret_cast<uint4*>(idx_scratch + static_cast<size_t>(list_dst[c0 + p]) * INDEXER_PAGE_BYTES)[i - p * KVS_IDX_U4] =
            kvs_ld_cv16(in + (nk + i) * 16);
    }
    if (tid == 0) {
        const uint4 got = kvs_ld_cv16(in + (nk + ni) * 16), want = kvs_trailer(list_src, layer, c0, n, total);
        if (got.x != want.x || got.y != want.y || got.z != want.z || got.w != want.w) {
            h_err[1] = static_cast<uint32_t>(layer); h_err[2] = static_cast<uint32_t>(c0); h_err[3] = got.x;
            h_err[0] = KVS_ERR_PEER_LIST;
        }
    }
    if (finish) kvs_finish_grid(ch, s);
}

// ---- AF_KV_SPLIT_CHECK ----------------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(256) af_kvs_check_table_kernel(
    const uint32_t* __restrict__ r_table, const uint32_t* __restrict__ w_table, int pages, int rank, uint32_t dump, int layer,
    uint32_t* __restrict__ h_err)
{
    for (int lp = threadIdx.x; lp < pages; lp += 256) {
        const uint32_t r = r_table[lp >> 1];
        if (r >= dump || w_table[lp] != kvs_write_entry(r, dump, lp, rank)) {
            h_err[1] = static_cast<uint32_t>(layer); h_err[2] = static_cast<uint32_t>(lp); h_err[3] = r;
            h_err[0] = KVS_ERR_TABLE;
        }
    }
}

} // namespace

uint8_t* KvsDevice::kv_layer(int l) const { return kv_pool + static_cast<size_t>(l) * layer_pages() * KV_PAGE_BYTES; }
uint8_t* KvsDevice::idx_layer(int l) const { return idx_pool + static_cast<size_t>(l) * layer_pages() * INDEXER_PAGE_BYTES; }

int kvs_pages_per_message(size_t cap) {
    return cap <= KVS_TRAILER ? 0 : static_cast<int>((cap - KVS_TRAILER) / (KVS_PAIR_U4 * 16));
}

void launch_kvs_expand_write_table(const uint32_t* r_table, uint32_t* w_table, int from, int total, int rank, uint32_t dump, cudaStream_t stream) {
    if (from >= total) return;
    af_kvs_expand_w_kernel<<<std::min(8, (total - from + 255) / 256), 256, 0, stream>>>(r_table, w_table, from, total, rank, dump);
    NC_CUDA_CHECK(cudaGetLastError());
}

int launch_kvs_history_gather(const RdmaDevChannel& ch, const KvsDevice& d, int layer, const KvsLanes& lanes, cudaStream_t stream) {
    // The first chunk of a prompt has no history. Nothing is sent then, so main_stream_ must not wait for a collective of another stream
    std::optional<RdmaUse> use;
    if (lanes.bundles > 0) use.emplace(ch, "kvs_history_gather", stream);
    af_kvs_union_table_kernel<<<lanes.n, 256, 0, stream>>>(
        lanes, d.u_kv, d.u_idx, d.table_stride, d.kv_view, d.idx_view, static_cast<uint32_t>(layer) * static_cast<uint32_t>(d.layer_pages()),
        static_cast<uint32_t>(d.capacity), d.rank, d.list_src, d.list_dst);

    const int total = lanes.bundles, per = kvs_pages_per_message(ch.cap), msgs = (total + per - 1) / per;
    auto pages = [&](int m) { return std::min(per, total - m * per); };
    auto grid  = [&](int m) { return std::min(64, 6 * pages(m)); };
    auto pack  = [&](int m) {
        af_kvs_hist_pack_kernel<<<grid(m), 256, 0, stream>>>(
            ch, d.kv_layer(layer), d.idx_layer(layer), d.list_src, layer, m * per, pages(m), total, static_cast<uint32_t>(m));
    };
    // At most two messages are in flight, and the last one is posted after all earlier ones are unpacked. That leaves the slots of the
    // next collective free on both sides (same rule as launch_rdma_smqa_kv_idx_allgather).
    for (int m = 0; m < std::min(2, msgs - 1); ++m) pack(m);
    if (msgs == 1) pack(0);
    for (int m = 0; m < msgs; ++m) {
        const size_t nbytes = static_cast<size_t>(pages(m)) * KVS_PAIR_U4 * 16 + KVS_TRAILER;
        af_kvs_wait_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(m), (ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes) ? 1 : 0);
        af_kvs_hist_unpack_kernel<<<grid(m), 256, 0, stream>>>(
            ch, d.kv_scratch, d.idx_scratch, d.list_src, d.list_dst, layer, m * per, pages(m), total, static_cast<uint32_t>(m),
            (m == msgs - 1) ? 1 : 0, d.h_err);
        if (m + 2 < msgs - 1) pack(m + 2);
        else if (m == msgs - 2) pack(msgs - 1);
    }
    NC_CUDA_CHECK(cudaGetLastError());
    return msgs;
}

void launch_kvs_check_tables(const KvsDevice& d, int layer, const KvsLanes& lanes, const uint32_t* const* w_tables, cudaStream_t stream) {
    for (int l = 0; l < lanes.n; ++l) {
        af_kvs_check_table_kernel<<<1, 256, 0, stream>>>(
            lanes.r_table[l], w_tables[l], lanes.pages[l], d.rank, static_cast<uint32_t>(d.capacity), layer, d.h_err);
    }
    // 0xFF is NaN in FP8 E4M3 and in the FP32 scales
    NC_CUDA_CHECK(cudaMemsetAsync(d.kv_layer(layer) + static_cast<size_t>(d.capacity) * KV_PAGE_BYTES, 0xFF, KV_PAGE_BYTES, stream));
    NC_CUDA_CHECK(cudaMemsetAsync(d.idx_layer(layer) + static_cast<size_t>(d.capacity) * INDEXER_PAGE_BYTES, 0xFF, INDEXER_PAGE_BYTES, stream));
}

// ---- Engine members -------------------------------------------------------------------------------------------------------------

namespace {

int kvs_env(const char* name, int def) {
    const char* e = std::getenv(name);
    return e ? std::atoi(e) : def;
}

} // namespace

[[noreturn]] void kvs_fatal(int rank, const char* what, long long a, long long b, long long c) {
    std::fprintf(stderr, "[kv-split] Fatal on rank %d: %s (%lld, %lld, %lld)\n", rank, what, a, b, c);
    std::fflush(stderr);
    std::abort();
}

void kvs_stop_on_error(const KvsDevice& d) {
    const volatile uint32_t* e = d.h_err;
    if (e == nullptr || e[0] == KVS_ERR_NONE) return;
    if (af_peer_failed()) PeerWatch::park();   // the kernels ran on without the peer: PeerWatch has named the reason and ends the process
    kvs_fatal(d.rank, e[0] == KVS_ERR_PEER_LIST ? "the ranks gathered different bundles (layer, first entry, peer header)"
                    : e[0] == KVS_ERR_PEER_ROWS ? "the ranks decoded different rows (peer message and layer, own message and layer, peer row count)"
                                                : "page tables are inconsistent (layer, page, bundle)", e[1], e[2], e[3]);
}

bool NemoChonkEngine::kvs_configure(const RuntimeConfig& rt) {
    const auto& cfg = weights_.cfg;
    KvsWire mine;
    mine.cfg = kvs_config(rt.max_seq_len, rt.max_slots, rt.max_batch_tokens);
    const KvsConfig& c = mine.cfg;
    if (c.split == KVS_WORLD && af(AF_KV_BULK_PREFIX)) mine.version = KVS_BULK_VERSION;

    // Always exchanged between two ranks, also with the split off: a knob that did not reach the worker must not go unnoticed.
    if (tp_.active() && tp_.world() == KVS_WORLD) {
        KvsWire peer;
        const bool ok = tp_.is_master()
            ? (tp_.recv_from_worker(1, &peer, sizeof(peer)) && tp_.send_to_worker(1, &mine, sizeof(mine)))
            : (tp_.send_to_master(&mine, sizeof(mine)) && tp_.recv_from_master(&peer, sizeof(peer)));
        if (!ok) {
            std::fprintf(stderr, "[kv-split] Could not compare settings with the other rank.\n");
            return false;
        }
        const std::string diff = kvs_first_difference(mine, peer);
        if (!diff.empty()) {
            std::fprintf(stderr, "[kv-split] Refusing to start: %s differs between the two ranks.\n", diff.c_str());
            return false;
        }
    }

    KvsFacts f;
    f.world          = rt.tp_world;
    f.rdma_active    = tp_.rdma_active();
    f.rdma_cap       = f.rdma_active ? tp_.rdma_dev().cap : 0;
    f.paged          = paged_kv_enabled_;
    f.fitq2          = weights_.lm_head.mode == WeightQuantMode::FITQ2;
    f.dsa_heads      = cfg.dsa_n_heads;
    f.dsa_topk       = cfg.dsa_topk;
    f.local_heads    = cfg.local_attn_heads(rt.tp_world);
    f.smqa_layers    = cfg.n_smqa_total_layers();
    f.decode_split_k = kvs_env("NC_DECODE_ATTN_SPLITK", 1) != 0;
    const std::string why = kvs_refusal(c, f);
    if (!why.empty()) {
        std::fprintf(stderr, "[kv-split] Refusing to start: %s.\n", why.c_str());
        return false;
    }
    if (c.split == 0) return true;

    kvs_.on  = true;
    kvs_.cfg = c;
    rdma_order_require(tp_.rdma_dev());   // the gather and the collectives of the prefill trunks run on different streams
    kv_pool_.split_rank    = tp_.rank();
    kv_pool_.scratch_pages = c.scratch == KVS_SCRATCH_OWN ? c.scratch_pages() : 0;
    return true;
}

void NemoChonkEngine::kvs_use_caller_scratch() {
    if (!kvs_.on) return;
    kvs_.cfg.scratch = KVS_SCRATCH_BOUND;
    kv_pool_.scratch_pages = 0;
}

size_t NemoChonkEngine::kvs_scratch_need() const {
    return kvs_.on ? kvs_scratch_bytes(kvs_.cfg.scratch_pages(), KV_PAGE_BYTES, INDEXER_PAGE_BYTES) : 0;
}

bool NemoChonkEngine::kvs_attach(void* scratch, size_t scratch_bytes) {
    // Device cudaMemset can return before its work on the default stream is
    // complete. Publish the page tables (also used by replicated KV), union
    // tables and QP workspace before any nonblocking stream can use them.
    auto ready = [&] {
        if (paged_kv_enabled_ && af(AF_KV_INIT_SYNC)) NC_CUDA_CHECK(cudaStreamSynchronize(nullptr));
        return true;
    };
    if (!kvs_.on) return ready();
    KvsDevice& d = kvs_.dev;
    d.rank          = tp_.rank();
    d.layers        = kv_pool_.num_layers;
    d.capacity      = kv_pool_.page_capacity;
    d.table_stride  = kv_pool_.table_stride;
    d.scratch_pages = kvs_.cfg.scratch_pages();
    d.kv_pool       = kv_pool_.kv_base;
    d.idx_pool      = kv_pool_.idx_base;
    const size_t pool_pages = static_cast<size_t>(d.layers) * d.layer_pages();
    const size_t pages      = static_cast<size_t>(d.scratch_pages);
    if (kvs_.cfg.scratch == KVS_SCRATCH_OWN) {
        d.kv_scratch  = d.kv_pool + pool_pages * KV_PAGE_BYTES;
        d.idx_scratch = d.idx_pool + pool_pages * INDEXER_PAGE_BYTES;
    } else {
        uint8_t* buf  = static_cast<uint8_t*>(scratch);
        d.kv_scratch  = kvs_align_scratch(d.kv_pool, buf, KV_PAGE_BYTES);
        d.idx_scratch = kvs_align_scratch(d.idx_pool, d.kv_scratch + pages * KV_PAGE_BYTES, INDEXER_PAGE_BYTES);
        if (buf == nullptr || d.idx_scratch + pages * INDEXER_PAGE_BYTES > buf + scratch_bytes) {
            std::fprintf(stderr, "[kv-split] Refusing to start: the gather scratch needs %zu bytes, the buffer has %zu.\n", kvs_scratch_need(), scratch_bytes);
            return false;
        }
    }
    if (!kvs_make_view(d.kv_pool, d.kv_scratch, KV_PAGE_BYTES, pool_pages, pages, d.kv_view) ||
        !kvs_make_view(d.idx_pool, d.idx_scratch, INDEXER_PAGE_BYTES, pool_pages, pages, d.idx_view)) {
        std::fprintf(stderr, "[kv-split] Refusing to start: the gather scratch cannot be numbered in pages from the pool.\n");
        return false;
    }
    // AF_SMQA_V3 can be switched on at any time and has 24 bits for the page. The index is read by kernels without that limit
    const size_t kv_pages = std::max(d.kv_view.pool0 + pool_pages, d.kv_view.scratch0 + pages);
    if (kv_pages > AF_SMQA_MAX_PAGES) {
        std::fprintf(stderr, "[kv-split] Refusing to start: pool and gather scratch are %zu pages apart, %u is the limit. Use AF_KV_SPLIT_SCRATCH=own AF_SCRATCH_ARENA=0.\n",
                     kv_pages, AF_SMQA_MAX_PAGES);
        return false;
    }

    const bool   one_table = d.kv_view.same_numbering(d.idx_view);
    const size_t union_u32 = static_cast<size_t>(KVS_MAX_LANES) * d.table_stride;
    const size_t bytes     = ((one_table ? 1 : 2) * union_u32 + 2 * pages) * sizeof(uint32_t);
    NC_CUDA_CHECK(cudaMalloc(&kvs_.d_tables, bytes));
    NC_CUDA_CHECK(cudaMemset(kvs_.d_tables, 0, bytes));
    d.u_kv     = static_cast<uint32_t*>(kvs_.d_tables);
    d.u_idx    = one_table ? d.u_kv : d.u_kv + union_u32;
    d.list_src = d.u_kv + (one_table ? 1 : 2) * union_u32;
    d.list_dst = d.list_src + pages;
    NC_CUDA_CHECK(cudaHostAlloc(&d.h_err, 4 * sizeof(uint32_t), cudaHostAllocDefault));
    std::fill(d.h_err, d.h_err + 4, 0u);
    NC_CUDA_CHECK(cudaEventCreateWithFlags(&kvs_.go_ev, cudaEventDisableTiming));
    NC_CUDA_CHECK(cudaEventCreateWithFlags(&kvs_.done_ev, cudaEventDisableTiming));

    const double gib = 1024.0 * 1024.0 * 1024.0;
    std::printf("[kv-split] AF_KV_SPLIT=2 on rank %d: %lld tokens in %d bundles of %d tokens | %.2f GiB per rank (replicated: %.2f) | "
                "decode=%s, prelaunch=%d, gather scratch=%s %.1f MiB for %d tokens, union tables=%d, check=%d\n",
                d.rank, static_cast<long long>(d.capacity) * KVS_BUNDLE_TOKENS, d.capacity, KVS_BUNDLE_TOKENS,
                kv_pool_.total_bytes / gib,
                static_cast<double>(d.layers) * kvs_.cfg.pool_pages * (KV_PAGE_BYTES + INDEXER_PAGE_BYTES) / gib,
                kvs_.cfg.decode ? "query parallel" : "history gather, graphs off", kvs_.cfg.prelaunch,
                kvs_.cfg.scratch == KVS_SCRATCH_OWN ? "own" : kvs_.cfg.scratch == KVS_SCRATCH_MOE ? "moe" : "bound",
                pages * (KV_PAGE_BYTES + INDEXER_PAGE_BYTES) / (1024.0 * 1024.0), kvs_.cfg.union_tokens, one_table ? 1 : 2, kvs_.cfg.check);
    std::fflush(stdout);
    if (kvs_.cfg.decode) kvs_qp_attach();
    return ready();
}

void NemoChonkEngine::kvs_release() {
    if (kvs_.qp.block) cudaFree(kvs_.qp.block);
    kvs_.qp = KvsDecode{};
    if (kvs_.d_tables) cudaFree(kvs_.d_tables);
    if (kvs_.dev.h_err) cudaFreeHost(kvs_.dev.h_err);
    if (kvs_.go_ev) cudaEventDestroy(kvs_.go_ev);
    if (kvs_.done_ev) cudaEventDestroy(kvs_.done_ev);
    kvs_.d_tables = nullptr;
    kvs_.go_ev = kvs_.done_ev = nullptr;
    kvs_.dev = KvsDevice{};
    kvs_.on  = false;
}

void NemoChonkEngine::kvs_gather(int layer, const KvsLanes& ln, const int* slots, cudaStream_t stream) {
    const KvsDevice& d = kvs_.dev;
    kvs_stop_on_error(d);
    if (ln.scratch_used > d.scratch_pages) kvs_fatal(d.rank, "sequence is longer than the gather scratch", ln.scratch_used, d.scratch_pages);
    if (kvs_.cfg.check) {
        const uint32_t* w[KVS_MAX_LANES];
        for (int l = 0; l < ln.n; ++l) w[l] = kv_pool_.slot_table_dev(slots[l]);
        launch_kvs_check_tables(d, layer, ln, w, stream);
    }
    const int msgs = launch_kvs_history_gather(tp_.rdma_dev(), d, layer, ln, stream);
    kvs_.gathers.fetch_add(1, std::memory_order_relaxed);
    kvs_.messages.fetch_add(static_cast<uint64_t>(msgs), std::memory_order_relaxed);
    kvs_.bundles.fetch_add(static_cast<uint64_t>(ln.bundles), std::memory_order_relaxed);
}

void NemoChonkEngine::kvs_prelaunch(int layer, int slot, int start, int rows) {
    if (kvs_.on && kvs_.cfg.prelaunch) kvs_gather_on_rdma_stream(layer, slot, start, rows);
}

void NemoChonkEngine::kvs_gather_on_rdma_stream(int layer, int slot, int start, int rows) {
    if (!kvs_.on || rdma_stream_ == nullptr || start <= 0) return;
    if (kvs_.ready_layer >= 0) kvs_fatal(tp_.rank(), "a gather was started twice (layer, slot)", kvs_.ready_layer, kvs_.ready_slot);
    KvsLanes ln;
    ln.add(kv_pool_.slot_bundles_dev(slot), start, rows);
    // After "go" nothing on the main stream reads the scratch pages or the union table any more, and no collective is open there.
    NC_CUDA_CHECK(cudaEventRecord(kvs_.go_ev, main_stream_));
    NC_CUDA_CHECK(cudaStreamWaitEvent(rdma_stream_, kvs_.go_ev, 0));
    kvs_gather(layer, ln, &slot, rdma_stream_);
    NC_CUDA_CHECK(cudaEventRecord(kvs_.done_ev, rdma_stream_));
    kvs_.ready_layer = layer; kvs_.ready_slot = slot; kvs_.ready_start = start; kvs_.ready_rows = rows;
    kvs_.gathers_ahead.fetch_add(1, std::memory_order_relaxed);
}

void NemoChonkEngine::kvs_wait_open_collective() {
    if (kvs_.open_ev == nullptr) return;
    NC_CUDA_CHECK(cudaStreamWaitEvent(main_stream_, kvs_.open_ev, 0));
    kvs_.open_ev = nullptr;
}

KvsLayer NemoChonkEngine::kvs_layer(int layer, int slot, int start, int rows) {
    const KvsDevice& d = kvs_.dev;
    kvs_wait_open_collective();
    if (kvs_.ready_layer >= 0) {
        if (kvs_.ready_layer != layer || kvs_.ready_slot != slot || kvs_.ready_start != start || kvs_.ready_rows != rows) {
            kvs_fatal(d.rank, "the gather started ahead belongs to another layer (started layer, wanted layer, start)", kvs_.ready_layer, layer, start);
        }
        NC_CUDA_CHECK(cudaStreamWaitEvent(main_stream_, kvs_.done_ev, 0));
        kvs_.ready_layer = -1;
    } else {
        KvsLanes ln;
        ln.add(kv_pool_.slot_bundles_dev(slot), start, rows);
        kvs_gather(layer, ln, &slot, main_stream_);
    }
    return KvsLayer{d.kv_view.base, d.idx_view.base, d.u_kv, d.u_idx};
}

bool NemoChonkEngine::kvs_lanes_fit(const SpecLane* lanes, int num_lanes) const {
    if (!kvs_.on) return true;
    int used = 0;
    for (int l = 0; l < num_lanes; ++l) used += kvs_bundles(lanes[l].start_pos + lanes[l].rows);
    return used <= kvs_.dev.scratch_pages;
}

void NemoChonkEngine::kvs_lanes(int layer, const SpecLane* lanes, SmqaLaneBatch& idx_batch, SmqaLaneBatch& kv_batch) {
    if (!kvs_.on) return;
    const KvsDevice& d = kvs_.dev;
    if (kvs_.ready_layer >= 0) kvs_fatal(d.rank, "a gather started ahead was not used (layer, slot)", kvs_.ready_layer, kvs_.ready_slot);
    kvs_wait_open_collective();
    KvsLanes ln;
    int slots[KVS_MAX_LANES];
    for (int l = 0; l < idx_batch.num_lanes; ++l) {
        slots[l] = lanes[l].slot_id;
        ln.add(kv_pool_.slot_bundles_dev(slots[l]), lanes[l].start_pos, lanes[l].rows);
    }
    kvs_gather(layer, ln, slots, main_stream_);
    for (int l = 0; l < idx_batch.num_lanes; ++l) {
        idx_batch.idx_cache[l]  = d.idx_view.base;
        idx_batch.page_table[l] = d.u_idx + static_cast<size_t>(l) * d.table_stride;
        kv_batch.kv_cache[l]    = d.kv_view.base;
        kv_batch.page_table[l]  = d.u_kv + static_cast<size_t>(l) * d.table_stride;
        idx_batch.kv_cache[l]   = nullptr;   // a kernel that mixes both buffers would read wrong pages, let it fault instead
        kv_batch.idx_cache[l]   = nullptr;
    }
}

void NemoChonkEngine::kvs_unsupported(const char* path) const {
    if (kvs_.on) kvs_fatal(tp_.rank(), path);
}

} // namespace nc
