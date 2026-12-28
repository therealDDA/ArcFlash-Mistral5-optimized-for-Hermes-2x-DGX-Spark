// AF_KV_SPLIT=2 on two emulated ranks, against an unsplit copy of the same sequences. Runs the real engine members, page pool,
// worker loop and RDMA mesh; only the model around them is small. Every rank is a process of its own, as in production: some kernel
// files keep their scratch buffers in static variables.
//
//   tools/gpuemu/run.sh -t tests/af/test_kv_split.cu [-- view fuzz attention refuse]
//
//   view       the union view shows every byte of the history, for starts at page and bundle edges, one lane and several lanes, with
//              the scratch pages behind the pool, inside a MoE buffer and in buffers above and below the pool
//   fuzz       allocate, publish, restore, copy on write, evict and release through the engine and the worker loop; every sequence
//              must keep reading back what was written to it, on both ranks
//   attention  run_sparse_mqa_layer and run_sparse_mqa_layer_lanes: prefill in chunks (dense, mixed, sequence parallel DSA), then
//              decode rows of one and of several lanes. Output, top-K and cache bytes must equal those of a replicated engine
//   refuse     settings that differ between the ranks, or that the split does not support, stop the start
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <csignal>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#define private public
#include "nc_engine.h"
#undef private
#include "af_knobs.h"

using namespace nc;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(3); } } while (0)

static FILE* g_out = stdout;                 // stdout of the engine goes to /dev/null
static int*  g_fail = nullptr;               // shared by all processes
static void  failed() { __atomic_fetch_add(g_fail, 1, __ATOMIC_RELAXED); }
static void check(int rank, const std::string& n, long long bad) {
    if (rank == 0 || bad) { std::fprintf(g_out, "  [%s] rank %d %s (%lld)\n", bad ? "FAIL" : "PASS", rank, n.c_str(), bad); std::fflush(g_out); }
    if (bad) failed();
}
template <class T> T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }

// ---- Row contents: every row is a function of (tag, layer) ------------------------------------------------------------------------
__global__ void gen_rows(__nv_bfloat16* out, int cols, const uint32_t* tags, int T, uint32_t salt) {
    for (int t = blockIdx.x; t < T; t += gridDim.x)
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            uint32_t h = (tags[t] * 0x9E3779B1u) ^ (salt * 0x85EBCA77u) ^ (c * 0xC2B2AE3Du);
            h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
            out[(size_t)t * cols + c] = __float2bfloat16(((int)(h & 0xFFFF) - 32768) * (1.0f / 16384.0f));
        }
}
// Compares rows [a, b) of two paged views. owner >= 0 looks only at rows of that rank. bad[0] counts K/V bytes, bad[1] index bytes.
struct View { const uint8_t* kv; const uint8_t* idx; const uint32_t* pt_kv; const uint32_t* pt_idx; };
__global__ void cmp_rows(View x, View y, int a, int b, int owner, unsigned int* bad) {
    unsigned int nk = 0, ni = 0;
    for (int p = a + blockIdx.x; p < b; p += gridDim.x) {
        if (owner >= 0 && kvs_owner(p) != owner) continue;
        const int lp = p >> 8, r = p & 255, t = threadIdx.x;
        const uint8_t* kx = x.kv + (size_t)x.pt_kv[lp] * KV_PAGE_BYTES + r * 528;
        const uint8_t* ky = y.kv + (size_t)y.pt_kv[lp] * KV_PAGE_BYTES + r * 528;
        for (int i = t; i < 528; i += blockDim.x) nk += kx[i] != ky[i];
        const uint8_t* ix = x.idx + (size_t)x.pt_idx[lp] * INDEXER_PAGE_BYTES;
        const uint8_t* iy = y.idx + (size_t)y.pt_idx[lp] * INDEXER_PAGE_BYTES;
        for (int i = t; i < 128; i += blockDim.x) ni += ix[r * 128 + i] != iy[r * 128 + i];
        for (int i = t; i < 4; i += blockDim.x) ni += ix[INDEXER_PAGE_K_BYTES + r * 4 + i] != iy[INDEXER_PAGE_K_BYTES + r * 4 + i];
    }
    if (nk) atomicAdd(&bad[0], nk);
    if (ni) atomicAdd(&bad[1], ni);
}
__global__ void cmp_bytes(const uint8_t* x, const uint8_t* y, size_t n, unsigned int* bad) {
    unsigned int c = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) c += x[i] != y[i];
    if (c) atomicAdd(bad, c);
}

// Forks one process per rank. This process never touches the GPU, so every configuration starts fresh.
static void two_ranks(const std::function<void(int, RdmaMesh&, const struct Wires&)>& fn);

// ---- One rank ---------------------------------------------------------------------------------------------------------------------
struct Wires {                                                                // the control sockets, one pair per engine
    int fd[2][2];
    Wires() { for (auto& p : fd) if (socketpair(AF_UNIX, SOCK_STREAM, 0, p)) std::exit(1); }
    ~Wires() { for (auto& p : fd) for (int f : p) close(f); }
};

static void two_ranks(const std::function<void(int, RdmaMesh&, const Wires&)>& fn) {
    Wires w; int boot[2]; if (socketpair(AF_UNIX, SOCK_STREAM, 0, boot)) std::exit(1);
    setenv("NC_RDMA_PROXY_CPU", "-1", 0);                                     // do not pin both proxies to the same CPU
    pid_t pid[2];
    for (int r = 0; r < 2; ++r) if ((pid[r] = fork()) == 0) {
        prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY);                            // the emulated wire writes into the memory of the peer
        cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        {
            RdmaMesh mesh;
            if (!mesh.init(2, r, r == 0 ? std::vector<int>{boot[0]} : std::vector<int>{}, r == 0 ? -1 : boot[1])) { std::fprintf(g_out, "rank %d: RdmaMesh::init failed\n", r); std::exit(1); }
            fn(r, mesh, w);
            char c = 0; (void)!write(boot[r], &c, 1); (void)!read(boot[r], &c, 1);   // both are done before one takes its slab down
        }
        std::fflush(g_out); std::exit(0);
    }
    for (int left = 2; left > 0; --left) {
        int st = 0; const pid_t p = wait(&st); const int r = p == pid[0] ? 0 : 1;
        if (WIFEXITED(st) && WEXITSTATUS(st) == 0) continue;
        std::fprintf(g_out, "  [FAIL] rank %d ended with %s %d\n", r, WIFSIGNALED(st) ? "signal" : "exit code", WIFSIGNALED(st) ? WTERMSIG(st) : WEXITSTATUS(st)); failed();
        if (left == 2) { kill(pid[1 - r], SIGTERM); waitpid(pid[1 - r], &st, 0); break; }
    }
    close(boot[0]); close(boot[1]);
}

static ModelConfig small_flash(int dim, const char* pattern) {
    ModelConfig c;
    c.profile = ModelProfile::GENERIC; c.dim = dim; c.hybrid_layer_pattern = pattern;
    c.attn_n_heads = 32; c.dsa_n_heads = 8; c.dsa_topk = 2048;
    c.gdp_n_qk_heads = c.gdp_n_v_heads = 40; c.gdp_decay_lower_bound = -20.0f;
    c.moe_num_experts = 16; c.moe_top_k = 2; c.moe_latent_dim = 256; c.moe_expert_hidden_dim = 512; c.moe_shared_hidden_dim = 512;
    c.dense_hidden_dim = 512; c.vocab_size = 1024; c.moe_router_bias_logit = true;
    return c;
}

struct SetUp { ModelConfig cfg; RuntimeConfig rt; int pages = 0; bool scratchpads = false; int prefixes = 4; };

struct Rank {
    int rank = 0;
    NemoChonkEngine* e = nullptr;
    void* extra = nullptr;
    unsigned int* d_bad = nullptr;
    __nv_bfloat16* d_rows = nullptr; uint32_t* d_tags = nullptr;
    cudaStream_t s() const { return e->main_stream_; }

    // The same order of calls as NemoChonkEngine::init(). bound: 0 = scratch as configured, 1 / 2 = a buffer below / above the pool.
    bool start(int r, RdmaMesh& mesh, const int fd[2], const SetUp& su, int bound = 0) {
        rank = r; e = new NemoChonkEngine;
        auto& w = e->weights_; w.cfg = su.cfg; w.rt = su.rt; w.lm_head.mode = WeightQuantMode::FITQ2; w.lm_head.N = su.cfg.vocab_size / 2;
        w.rt.tp_world = 2; w.rt.tp_rank = r;
        CK(cudaStreamCreateWithFlags(&e->main_stream_, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&e->moe_stream_, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&e->rdma_stream_, cudaStreamNonBlocking));
        for (cudaEvent_t* ev : {&e->dsa_local_ready_ev_, &e->dsa_ag_done_ev_, &e->dec_unpack_ev_}) CK(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));
        cublasLtCreate(&e->lt_handle_);
        auto& tp = e->tp_; tp.tp_world_ = 2; tp.tp_rank_ = r; tp.nccl_comm_ = reinterpret_cast<void*>(1); tp.rdma_mesh_.reset(&mesh);
        if (r == 0) tp.worker_fds_ = {fd[0]}; else tp.master_fd_ = fd[1];
        e->paged_kv_enabled_ = true;
        if (!e->kvs_configure(w.rt)) return false;

        void* low = nullptr; const size_t need = e->kvs_scratch_need();
        if (bound == 1) { CK(cudaMalloc(&low, need + 4096)); }
        if (bound) e->kvs_use_caller_scratch();
        e->kv_pool_.allocate(su.pages, su.rt.max_slots, su.rt.max_seq_len, su.cfg.n_smqa_total_layers());
        e->slots_.resize(su.rt.max_slots);
        for (int i = 0; i < su.rt.max_slots; ++i) {
            auto& st = e->slots_[i];
            st.allocate(su.cfg, su.rt.max_seq_len, true, 2);
            st.smqa_kv_cache = e->kv_pool_.kv_base; st.smqa_idx_cache = e->kv_pool_.idx_base;
            st.smqa_page_table = e->kv_pool_.slot_table_dev(i); st.kv_layer_stride_rows = e->kv_pool_.kv_layer_stride_rows();
            st.reset(s());
        }
        e->global_prefixes_.resize(su.prefixes);
        for (auto& gp : e->global_prefixes_) {
            const auto& st = e->slots_[0];
            CK(cudaMalloc(&gp.gdp_conv_state, st.n_gdp_layers * st.conv_layer_elems() * 2)); CK(cudaMalloc(&gp.gdp_ssm_state, st.n_gdp_layers * st.ssm_layer_elems() * 4));
            CK(cudaMalloc(&gp.last_hidden, su.cfg.dim * 2));
        }
        if (su.scratchpads) e->allocate_scratchpads();
        bool ok;
        if (bound) {
            extra = low; if (bound == 2) CK(cudaMalloc(&extra, need + 4096));
            // An address that is only 64 byte aligned, so that both views need their own numbering
            ok = e->kvs_attach(static_cast<uint8_t*>(extra) + 64, need);
        } else if (e->kvs_.on && e->kvs_.cfg.scratch == KVS_SCRATCH_MOE && !su.scratchpads) {
            CK(cudaMalloc(&extra, need + KVS_MOE_SKIP_BYTES)); ok = e->kvs_attach(static_cast<uint8_t*>(extra) + KVS_MOE_SKIP_BYTES, need);
        } else {
            ok = e->kvs_attach(reinterpret_cast<uint8_t*>(e->scratch_.moe_o_grouped) + KVS_MOE_SKIP_BYTES, need);
        }
        d_bad = dev<unsigned int>(2); d_rows = dev<__nv_bfloat16>((size_t)4096 * 640); d_tags = dev<uint32_t>(4096);
        CK(cudaMemset(d_bad, 0, 8));
        return ok;
    }
    void stop() {
        if (!e) return;
        for (cudaStream_t q : {e->main_stream_, e->moe_stream_, e->rdma_stream_}) CK(cudaStreamSynchronize(q));
        e->tp_.rdma_mesh_.release(); e->tp_.nccl_comm_ = nullptr;
        for (auto& gp : e->global_prefixes_) { if (gp.gdp_conv_state) { cudaFree(gp.gdp_conv_state); cudaFree(gp.gdp_ssm_state); cudaFree(gp.last_hidden); gp.gdp_conv_state = nullptr; gp.gdp_ssm_state = nullptr; gp.last_hidden = nullptr; } }
        delete e; e = nullptr;
        if (extra) cudaFree(extra); if (d_bad) cudaFree(d_bad); if (d_rows) cudaFree(d_rows); if (d_tags) cudaFree(d_tags);
        extra = nullptr; d_bad = nullptr; d_rows = nullptr; d_tags = nullptr;
    }
    std::pair<unsigned, unsigned> take_bad() {
        unsigned v[2]; CK(cudaMemcpyAsync(v, d_bad, 8, cudaMemcpyDeviceToHost, s())); CK(cudaStreamSynchronize(s()));
        CK(cudaMemsetAsync(d_bad, 0, 8, s())); return {v[0], v[1]};
    }
    // Rows [start, start + T) with these tags -> K|V in d_rows[T][512], index K behind them
    void gen(const uint32_t* tags, int T, int layer) {
        CK(cudaMemcpyAsync(d_tags, tags, T * 4, cudaMemcpyHostToDevice, s())); CK(cudaStreamSynchronize(s()));
        gen_rows<<<std::min(T, 128), 64, 0, s()>>>(d_rows, 512, d_tags, T, 2 * layer);
        gen_rows<<<std::min(T, 128), 64, 0, s()>>>(d_rows + (size_t)T * 512, 128, d_tags, T, 2 * layer + 1);
    }
    void write(const View& v, int T, int start) {
        launch_dsa_indexer_cache_k_only(d_rows + (size_t)T * 512, const_cast<uint8_t*>(v.idx), T, start, s(), v.pt_idx);
        launch_sparse_mqa_write_fp8_kv_strided(d_rows, 512, 0, const_cast<uint8_t*>(v.kv), T, start, s(), v.pt_kv);
    }
    void compare(const View& x, const View& y, int a, int b, int owner = -1) {
        if (b > a) cmp_rows<<<std::min(b - a, 64), 64, 0, s()>>>(x, y, a, b, owner, d_bad);
    }
    View layer_view(int layer, int slot, int start, int rows) { const KvsLayer k = e->kvs_layer(layer, slot, start, rows); return {k.kv, k.idx, k.pt_kv, k.pt_idx}; }
    // Own rows of a slot directly in the pool, through bank W
    View pool_view(int layer, int slot) {
        auto& p = e->kv_pool_; const uint32_t* t = p.slot_table_dev(slot);
        return {p.kv_base + (size_t)layer * p.layer_pages() * KV_PAGE_BYTES, p.idx_base + (size_t)layer * p.layer_pages() * INDEXER_PAGE_BYTES, t, t};
    }
};

// One sequence in one unsplit buffer per layer, pages in order
struct Flat {
    uint8_t *kv, *idx; uint32_t* id; int pages;
    Flat(int layers, int tokens) : pages((tokens + 255) / 256) {
        kv = dev<uint8_t>((size_t)layers * pages * KV_PAGE_BYTES); idx = dev<uint8_t>((size_t)layers * pages * INDEXER_PAGE_BYTES); id = dev<uint32_t>(pages);
        std::vector<uint32_t> h(pages); for (int i = 0; i < pages; ++i) h[i] = i; CK(cudaMemcpy(id, h.data(), pages * 4, cudaMemcpyHostToDevice));
    }
    ~Flat() { cudaFree(kv); cudaFree(idx); cudaFree(id); }
    View view(int l) const { return {kv + (size_t)l * pages * KV_PAGE_BYTES, idx + (size_t)l * pages * INDEXER_PAGE_BYTES, id, id}; }
};

static void knobs(std::initializer_list<std::pair<const char*, const char*>> kv) {
    for (const char* k : {"AF_KV_SPLIT", "AF_KV_SPLIT_DECODE", "AF_KV_SPLIT_PRELAUNCH", "AF_KV_SPLIT_UNION_TOKENS", "AF_KV_SPLIT_CHECK", "AF_KV_SPLIT_SCRATCH"}) unsetenv(k);
    setenv("AF_KV_SPLIT", "2", 1); setenv("AF_KV_SPLIT_DECODE", "0", 1);
    for (auto& p : kv) setenv(p.first, p.second, 1);
    std::string rep; if (af_load_env(&rep)) { std::fprintf(stderr, "%s", rep.c_str()); std::exit(1); }
}

// Slot pages without the master and worker protocol: both ranks draw from the same shuffled free list
static void take_pages(Rank& k, int slot, int tokens) {
    auto& p = k.e->kv_pool_; auto& sp = p.slot_pages[slot]; const int old = (int)sp.size(), need = (tokens + p.page_tokens() - 1) / p.page_tokens();
    while ((int)sp.size() < need) { const uint32_t b = p.alloc_page(); if (b == UINT32_MAX) { std::fprintf(stderr, "pool too small\n"); std::exit(1); } sp.push_back(b); }
    p.sync_slot_table(slot, old, k.s());
}

// ---- view -------------------------------------------------------------------------------------------------------------------------
static void view_rank(int rank, RdmaMesh& mesh, const Wires& w, const char* name, int bound, int long_tokens) {
    SetUp su; su.cfg = small_flash(128, "M**"); su.rt.max_seq_len = long_tokens + 1024; su.rt.max_slots = 4; su.rt.max_batch_tokens = 2048;
    su.pages = atoi(getenv("NC_KV_POOL_PAGES"));
    Rank k; if (!k.start(rank, mesh, w.fd[0], su, bound)) { check(rank, std::string(name) + " start", 1); return; }
    const KvsDevice& d = k.e->kvs_.dev;
    const std::string where = std::string(name) + (d.kv_scratch > d.kv_pool ? ", scratch above" : ", scratch below") + (d.u_kv == d.u_idx ? ", one table" : ", two tables");
    std::mt19937 g(7); std::shuffle(k.e->kv_pool_.free_list.begin(), k.e->kv_pool_.free_list.end(), g);
    const int len[4] = {long_tokens, 2700, 513, 1024};
    const int L[2] = {0, su.cfg.n_smqa_total_layers() - 1};
    std::vector<std::unique_ptr<Flat>> ref; for (int s = 0; s < 4; ++s) ref.push_back(std::make_unique<Flat>(2, len[s] + 1024));
    // Fill all slots in turns, so that their bundles interleave
    for (int pos = 0; pos < long_tokens; pos += 2048) for (int s = 0; s < 4; ++s) {
        const int T = std::min(2048, len[s] - pos); if (T <= 0) continue;
        take_pages(k, s, pos + T);
        std::vector<uint32_t> tags(T); for (int i = 0; i < T; ++i) tags[i] = s * 1000000 + pos + i;
        for (int li = 0; li < 2; ++li) { k.gen(tags.data(), T, L[li]); k.write(k.layer_view(L[li], s, pos, T), T, pos); k.write(ref[s]->view(li), T, pos); }
    }
    for (int s = 0; s < 4; ++s) for (int li = 0; li < 2; ++li) k.compare(k.pool_view(L[li], s), ref[s]->view(li), 0, len[s], rank);
    auto b = k.take_bad();
    {   // The comparison itself: one changed byte in the K/V rows and one in the index must be found
        const View v = ref[1]->view(0); uint8_t c[2]; const size_t at[2] = {7 * KV_PAGE_BYTES + 200 * 528 + 527, 3 * (size_t)INDEXER_PAGE_BYTES + 5 * 128 + 3}; uint8_t* p[2] = {const_cast<uint8_t*>(v.kv) + at[0], const_cast<uint8_t*>(v.idx) + at[1]};
        CK(cudaStreamSynchronize(k.s()));
        for (int i = 0; i < 2; ++i) { CK(cudaMemcpy(&c[i], p[i], 1, cudaMemcpyDeviceToHost)); const uint8_t x = c[i] ^ 1; CK(cudaMemcpy(p[i], &x, 1, cudaMemcpyHostToDevice)); }
        k.compare(k.pool_view(L[0], 1), v, 0, len[1], 1); const auto one = k.take_bad();
        for (int i = 0; i < 2; ++i) CK(cudaMemcpy(p[i], &c[i], 1, cudaMemcpyHostToDevice));
        check(rank, where + ": a changed byte is noticed", rank == 1 ? one.first != 1 || one.second != 1 : 0);
    }
    check(rank, where + ": own rows in the pool after filling, kv bytes", b.first); check(rank, where + ": the same, index bytes", b.second);

    unsigned bk = 0, bi = 0; const uint64_t m0 = k.e->kvs_.messages;
    std::vector<int> starts = {0, 1, 255, 256, 257, 511, 512, 513, 6143, 6144, 6145, 12287, 12288, 12289, long_tokens - 1};
    for (int start : starts) for (int rows : {1, 300}) for (int li = 0; li < 2; ++li) {
        if (start + rows > len[0]) continue;
        const View v = k.layer_view(L[li], 0, start, rows);
        k.compare(v, ref[0]->view(li), 0, start);
        std::vector<uint32_t> tags(rows); for (int i = 0; i < rows; ++i) tags[i] = start + i;
        k.gen(tags.data(), rows, L[li]); k.write(v, rows, start);              // the layer writes its rows through the same table
        k.compare(v, ref[0]->view(li), 0, start + rows);
        b = k.take_bad(); if (b.first || b.second) { bk += b.first; bi += b.second; std::fprintf(g_out, "    start %d rows %d layer %d: %u kv, %u index\n", start, rows, L[li], b.first, b.second); }
    }
    check(rank, where + ": history of one lane, kv bytes", bk); check(rank, where + ": history of one lane, index bytes", bi);

    // Several lanes in one gather
    bk = bi = 0;
    const int lane_starts[5][4] = {{1, 1, 1, 1}, {0, 2699, 512, 1023}, {4097, 2048, 0, 768}, {511, 257, 256, 1000}, {std::max(1700, long_tokens - 9000), 2560, 505, 255}};
    for (const auto& st : lane_starts) for (int li = 0; li < 2; ++li) {
        SpecLane ln[4]; SmqaLaneBatch a{}, c{}; a.num_lanes = c.num_lanes = 4; int row0 = 0;
        for (int l = 0; l < 4; ++l) { const int slot = (l + 1) & 3; ln[l].slot_id = slot; ln[l].start_pos = st[slot]; ln[l].rows = 1 + l % 3; ln[l].rows = std::min(ln[l].rows, len[slot] - st[slot]); ln[l].row0 = row0; row0 += ln[l].rows;
            a.row0[l] = ln[l].row0; a.rows[l] = ln[l].rows; a.start_pos[l] = ln[l].start_pos; a.max_rows = std::max(a.max_rows, ln[l].rows); }
        a.total_rows = row0; c = a;
        if (!k.e->kvs_lanes_fit(ln, 4)) { std::fprintf(g_out, "  lanes do not fit\n"); failed(); continue; }
        k.e->kvs_lanes(L[li], ln, a, c);
        std::vector<uint32_t> tags; for (int l = 0; l < 4; ++l) for (int i = 0; i < ln[l].rows; ++i) tags.push_back(ln[l].slot_id * 1000000 + ln[l].start_pos + i);
        k.gen(tags.data(), row0, L[li]);
        launch_dsa_indexer_cache_k_only_lanes(k.d_rows + (size_t)row0 * 512, a, k.s());
        launch_sparse_mqa_write_fp8_kv_strided_lanes(k.d_rows, 512, 0, c, k.s());
        for (int l = 0; l < 4; ++l) k.compare({c.kv_cache[l], a.idx_cache[l], c.page_table[l], a.page_table[l]}, ref[ln[l].slot_id]->view(li), 0, ln[l].start_pos + ln[l].rows);
        b = k.take_bad(); bk += b.first; bi += b.second;
    }
    check(rank, where + ": four lanes, kv bytes", bk); check(rank, where + ": four lanes, index bytes", bi);
    for (int s = 0; s < 4; ++s) for (int li = 0; li < 2; ++li) k.compare(k.pool_view(L[li], s), ref[s]->view(li), 0, len[s], rank);
    b = k.take_bad(); check(rank, where + ": own rows unchanged at the end", b.first + b.second);
    check(rank, where + ": no error reported by the kernels", d.h_err[0]);
    if (rank == 0) std::fprintf(g_out, "  %llu messages, up to %d page pairs each\n", (unsigned long long)(k.e->kvs_.messages - m0), kvs_pages_per_message(mesh.dev().cap));
    k.stop();
}

static void test_view() {
    const char* lens = getenv("EMU_KVS_TOKENS"); const int n = lens ? atoi(lens) : 40000;
    char pages[16]; std::snprintf(pages, sizeof pages, "%d", 2 * ((n + 1024 + 511) / 512 + 16)); setenv("NC_KV_POOL_PAGES", pages, 1);
    struct { const char* name; const char* scratch; int bound; const char* check; } cases[] = {{"own", "own", 0, "0"}, {"moe", "moe", 0, "1"}, {"bound low", "own", 1, "1"}, {"bound high", "own", 2, "0"}};
    for (auto& c : cases) {
        knobs({{"AF_KV_SPLIT_SCRATCH", c.scratch}, {"AF_KV_SPLIT_CHECK", c.check}});
        two_ranks([&](int r, RdmaMesh& m, const Wires& w) { view_rank(r, m, w, c.name, c.bound, n); });
    }
}

// ---- fuzz -------------------------------------------------------------------------------------------------------------------------
enum { OP_NONE, OP_WRITE, OP_LANES, OP_PUBLISH, OP_RESTORE, OP_CLEAR, OP_END };
struct Step { int op, n; struct { int slot, start, rows, keep; } lane[8]; int entry; uint32_t tag; int ahead; };

static void fuzz_rank(int rank, RdmaMesh& mesh, const Wires& w, int steps, uint32_t seed) {
    SetUp su; su.cfg = small_flash(128, "M**"); su.rt.max_seq_len = 6144; su.rt.max_slots = 5; su.rt.max_batch_tokens = 2048;
    su.pages = atoi(getenv("NC_KV_POOL_PAGES")); su.prefixes = 6;
    Rank k; if (!k.start(rank, mesh, w.fd[0], su)) { check(rank, "fuzz start", 1); return; }
    NemoChonkEngine& e = *k.e; auto& pool = e.kv_pool_; const int S = su.rt.max_slots, LY = su.cfg.n_smqa_total_layers(), MTP = LY - 1;
    struct Seq { std::vector<uint32_t> t, m; bool open = false; };             // tags of the trunk layers and of the MTP layer
    std::vector<Seq> slot(S), pref(su.prefixes);
    Flat ref(1, su.rt.max_seq_len);
    std::mt19937 g(seed); auto pick = [&](int n) { return (int)(g() % (uint32_t)n); };
    uint32_t tag = 1; uint64_t lru = 1; long long bad = 0, bad_own = 0, bad_ref = 0; int cnt[7] = {}, cow = 0, evicted = 0, denied = 0, split_lanes = 0;
    TpCmdHeader stop{}; stop.op = static_cast<uint32_t>(TpOp::SHUTDOWN);

    auto live = [&]() { int n = 0; for (auto& p : e.global_prefixes_) n += p.len > 0; return n; };
    for (int it = 0; it <= steps; ++it) {
        Step st{}; st.tag = tag;
        if (rank == 0) {
            const int before = live(); const auto old = pool.slot_pages;
            const int s = pick(S), r = pick(24);
            auto room = [&](int sl, int T) { return (int)slot[sl].t.size() + T <= su.rt.max_seq_len; };
            auto drop = [&](int sl) { pool.release_slot(sl); e.reset_slot_state(sl); };
            if (it == steps) st.op = OP_END;
            else if (!slot[s].open || r <= 1) {                                 // admission, as in run_concurrent_scheduler
                int gi = -1; for (int t = 0; t < 4 && gi < 0; ++t) { const int c = pick(su.prefixes); if (e.global_prefixes_[c].len > 0) gi = c; }
                if (gi >= 0 && pick(4)) {
                    auto& gp = e.global_prefixes_[gi]; const int len = gp.len; gp.lru_seq = lru++;
                    pool.release_slot(s); auto& sp = pool.slot_pages[s];
                    for (uint32_t p : gp.pages) { pool.inc_ref(p); sp.push_back(p); }
                    const uint32_t last = sp.back();
                    e.cow_slot_last_page_if_shared(s, len, k.s()); cow += sp.back() != last;
                    if (pool.refcount[sp.back()] > 1u) {                        // the pool is full and nothing could be evicted (upstream goes on with a shared page)
                        drop(s); st.op = OP_CLEAR; st.lane[0].slot = s; ++denied;
                    } else {
                        e.tp_sync_slot_table(s, 0, k.s());
                        e.slots_[s].restore_checkpoint(gp.len > 0 ? gp : e.global_prefixes_[gi], nullptr, su.cfg.dim, k.s());
                        TpCmdHeader h{}; h.op = static_cast<uint32_t>(TpOp::RESTORE_PREFIX); h.a = s; h.b = gi; h.c = len; h.d = 1; e.tp_.send_cmd(h);
                        st.op = OP_RESTORE; st.lane[0].slot = s; st.entry = gi;
                    }
                } else { drop(s); st.op = OP_CLEAR; st.lane[0].slot = s; }
            } else if (r < 7 && !slot[s].t.empty()) {
                const bool more = pick(3) != 0; const int len = (int)slot[s].t.size(); const uint32_t last = pool.slot_pages[s][(len - 1) / 512];
                std::vector<int> toks(slot[s].t.begin(), slot[s].t.end()); const uint64_t id = lru++;
                e.publish_global_prefix(s, toks, {}, nullptr, true, more, id, k.s());
                st.op = OP_PUBLISH; st.entry = -1; st.lane[0].slot = s; st.lane[0].keep = more;
                for (int i = 0; i < su.prefixes; ++i) if (e.global_prefixes_[i].len > 0 && e.global_prefixes_[i].lru_seq == id) st.entry = i;
                if (more) { const uint32_t now = pool.slot_pages[s][(len - 1) / 512]; cow += now != last;
                            if (pool.refcount[now] > 1u) { drop(s); st.lane[0].keep = 0; ++denied; } }
            } else {
                const int want = r < 15 ? 1 : 2 + pick(3); const int T_all[] = {1, 2, 5, 31, 200, 255, 256, 257, 512, 700, 1500};
                bool used[8] = {}; st.op = want == 1 ? OP_WRITE : OP_LANES;
                for (int i = 0; i < want; ++i) {
                    const int sl = i == 0 ? s : pick(S), T = want == 1 ? T_all[pick(11)] : 1 + pick(6);
                    if (used[sl] || !slot[sl].open || !room(sl, T)) continue;
                    if (!e.ensure_slot_kv_pages(sl, (int)slot[sl].t.size() + T, k.s())) { ++denied; continue; }
                    used[sl] = true; st.lane[st.n++] = {sl, (int)slot[sl].t.size(), T, want == 1 ? T : 1 + pick(T)};   // `keep` rows are committed
                }
                if (st.n == 0) st.op = OP_NONE;
                st.ahead = pick(2);
            }
            evicted += std::max(0, before - live() + (st.op == OP_PUBLISH ? 1 : 0));
            e.tp_.send_cmd(stop); e.tp_.send_to_worker(1, &st, sizeof st);
            if (!pool.verify_invariants()) ++bad_ref;
            std::vector<uint32_t> rc(pool.page_capacity, 0u);
            for (auto& sp : pool.slot_pages) for (uint32_t p : sp) rc[p]++;
            for (auto& p : e.global_prefixes_) for (uint32_t q : p.pages) rc[q]++;
            bad_ref += rc != pool.refcount;
        } else {
            e.run_tp_worker_loop(); e.tp_.recv_from_master(&st, sizeof st);
        }
        cnt[st.op]++;
        if (st.op == OP_END) break;
        const int s0 = st.lane[0].slot;
        if (st.op == OP_CLEAR)   { slot[s0] = Seq{}; slot[s0].open = true; }
        if (st.op == OP_RESTORE) { slot[s0] = pref[st.entry]; slot[s0].open = true; }
        if (st.op == OP_PUBLISH) { if (st.entry >= 0) pref[st.entry] = slot[s0]; if (!st.lane[0].keep) slot[s0].open = false; }
        if (st.op == OP_WRITE || st.op == OP_LANES) {
            for (int l = 0; l < st.n; ++l) {
                Seq& q = slot[st.lane[l].slot]; const int n0 = st.lane[l].start;
                q.t.resize(n0); q.m.resize(n0);
                for (int i = 0; i < st.lane[l].rows; ++i) { q.t.push_back(tag); q.m.push_back(tag + 1000000u); ++tag; }
                if (n0 > 0) q.m[n0 - 1] = tag + 2000000u;                       // the MTP layer rewrites the last committed row
            }
            for (int layer = 0; layer < LY; ++layer) {
                const int back = layer == MTP ? 1 : 0;
                auto tags_of = [&](int sl) -> std::vector<uint32_t>& { return layer == MTP ? slot[sl].m : slot[sl].t; };
                SpecLane ln[8]; int row0 = 0;
                for (int l = 0; l < st.n; ++l) { const int a = std::max(0, st.lane[l].start - back); ln[l] = {st.lane[l].slot, row0, st.lane[l].start + st.lane[l].rows - a, a}; row0 += ln[l].rows; }
                std::vector<View> v(st.n);
                const bool fit = e.kvs_lanes_fit(ln, st.n);
                if (st.n > 1 && fit) {
                    SmqaLaneBatch a{}; a.num_lanes = st.n; a.total_rows = row0;
                    for (int l = 0; l < st.n; ++l) { a.row0[l] = ln[l].row0; a.rows[l] = ln[l].rows; a.start_pos[l] = ln[l].start_pos; a.max_rows = std::max(a.max_rows, ln[l].rows); }
                    SmqaLaneBatch c = a; e.kvs_lanes(layer, ln, a, c);
                    std::vector<uint32_t> tg; for (int l = 0; l < st.n; ++l) { auto& q = tags_of(ln[l].slot_id); tg.insert(tg.end(), q.begin() + ln[l].start_pos, q.begin() + ln[l].start_pos + ln[l].rows); }
                    k.gen(tg.data(), row0, layer);
                    launch_dsa_indexer_cache_k_only_lanes(k.d_rows + (size_t)row0 * 512, a, k.s()); launch_sparse_mqa_write_fp8_kv_strided_lanes(k.d_rows, 512, 0, c, k.s());
                    for (int l = 0; l < st.n; ++l) v[l] = {c.kv_cache[l], a.idx_cache[l], c.page_table[l], a.page_table[l]};
                }
                // The whole sequence as this layer sees it
                for (int l = 0; l < st.n; ++l) {
                    auto& q = tags_of(ln[l].slot_id); const int V = (int)q.size();
                    if (st.n == 1 || !fit) {                                    // one lane after the other, as run_sparse_mqa_layer_lanes does
                        if (st.ahead) e.kvs_prelaunch(layer, ln[l].slot_id, ln[l].start_pos, ln[l].rows);
                        v[l] = k.layer_view(layer, ln[l].slot_id, ln[l].start_pos, ln[l].rows); split_lanes += st.n > 1;
                        k.gen(q.data() + ln[l].start_pos, ln[l].rows, layer); k.write(v[l], ln[l].rows, ln[l].start_pos);
                    }
                    for (int p = 0; p < V; p += 4096) { const int T = std::min(4096, V - p); k.gen(q.data() + p, T, layer); k.write(ref.view(0), T, p); }
                    k.compare(v[l], ref.view(0), 0, V); auto b = k.take_bad(); bad += b.first + b.second;
                    if (b.first || b.second) std::fprintf(g_out, "    step %d rank %d layer %d slot %d [%d, %d): %u kv, %u index\n", it, rank, layer, ln[l].slot_id, ln[l].start_pos, V, b.first, b.second);
                }
            }
            for (int l = 0; l < st.n; ++l) { Seq& q = slot[st.lane[l].slot]; const size_t keep = st.lane[l].start + st.lane[l].keep; q.t.resize(keep); q.m.resize(keep); }
        }
        // Now and then every open slot: own rows in the pool, and both ranks' tables
        if (it % 16 == 15) for (int s = 0; s < S; ++s) if (slot[s].open) for (int layer : {0, MTP}) {
            auto& q = layer == MTP ? slot[s].m : slot[s].t; const int V = (int)q.size(); if (!V) continue;
            for (int p = 0; p < V; p += 4096) { const int T = std::min(4096, V - p); k.gen(q.data() + p, T, layer); k.write(ref.view(0), T, p); }
            k.compare(k.pool_view(layer, s), ref.view(0), 0, V, rank); auto b = k.take_bad(); bad_own += b.first + b.second;
        }
    }
    CK(cudaStreamSynchronize(k.s())); CK(cudaStreamSynchronize(e.rdma_stream_));
    const std::string n = "fuzz seed " + std::to_string(seed);
    check(rank, n + ": sequences read back through the union view", bad); check(rank, n + ": own rows of idle slots", bad_own);
    check(rank, n + ": reference counts", bad_ref); check(rank, n + ": no error reported by the kernels", e.kvs_.dev.h_err[0]);
    if (rank == 0) std::fprintf(g_out, "  steps: %d writes, %d lane writes, %d publishes, %d restores, %d clears; %d copies on write, about %d evictions, %d denied, %d lanes on their own\n",
                                cnt[OP_WRITE], cnt[OP_LANES], cnt[OP_PUBLISH], cnt[OP_RESTORE], cnt[OP_CLEAR], cow, evicted, denied, split_lanes);
    k.stop();
}

static void test_fuzz() {
    const char* s = getenv("EMU_KVS_STEPS"); const int steps = s ? atoi(s) : 250;
    for (uint32_t seed : {1u, 2u}) {
        setenv("NC_KV_POOL_PAGES", seed == 1 ? "40" : "72", 1); knobs({{"AF_KV_SPLIT_CHECK", seed == 1 ? "1" : "0"}});
        two_ranks([&](int r, RdmaMesh& m, const Wires& w) { fuzz_rank(r, m, w, steps, seed); });
    }
}

// ---- attention --------------------------------------------------------------------------------------------------------------------
static LinearWeight bf16_weight(int N, int K, float sd, std::mt19937& g) {
    std::normal_distribution<float> d(0, sd); std::vector<__nv_bfloat16> h((size_t)N * K); for (auto& x : h) x = __float2bfloat16(d(g));
    LinearWeight W{}; W.N = N; W.K = K; W.mode = WeightQuantMode::BF16; auto* p = dev<__nv_bfloat16>(h.size()); CK(cudaMemcpy(p, h.data(), h.size() * 2, cudaMemcpyHostToDevice)); W.data = p; return W;
}
static LinearWeight fitq_weight(int N, int K, std::mt19937& g) {
    LinearWeight W{}; W.N = N; W.K = K; W.mode = WeightQuantMode::FITQ2; W.fitq_code = FitqCode::FQ5; W.fitq_rot_out = 128;
    std::vector<uint32_t> d(W.data_bytes() / 4), si(K / 32), so(N / 32); for (auto& x : d) x = g(); for (auto& x : si) x = g(); for (auto& x : so) x = g();
    std::vector<float> sr(N); std::uniform_real_distribution<float> u(0.002f, 0.004f); for (auto& x : sr) x = u(g);
    auto up = [](auto& v) { auto* p = dev<typename std::decay_t<decltype(v)>::value_type>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); return p; };
    W.data = up(d); W.fitq_s_row = up(sr); W.fitq_sign_in = up(si); W.fitq_sign_out = up(so); return W;
}
static __nv_bfloat16* norm_vec(int n, float mean, float sd, std::mt19937& g) {
    std::normal_distribution<float> d(mean, sd); std::vector<__nv_bfloat16> h(n); for (auto& x : h) x = __float2bfloat16(d(g));
    auto* p = dev<__nv_bfloat16>(n); CK(cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice)); return p;
}

static void attention_rank(int rank, RdmaMesh& mesh, const Wires& w, const char* name) {
    constexpr int D = 256;
    SetUp su; su.cfg = small_flash(D, "M**"); su.rt.max_seq_len = 8192; su.rt.max_slots = 4; su.rt.max_batch_tokens = 2048; su.pages = atoi(getenv("NC_KV_POOL_PAGES")); su.scratchpads = true;
    const int LY = su.cfg.n_smqa_total_layers();
    Rank a, b;                                                                // a: replicated, b: split
    const std::string keep = getenv("AF_KV_SPLIT");
    setenv("AF_KV_SPLIT", "0", 1); af_load_env();
    const bool ok_a = a.start(rank, mesh, w.fd[0], su);
    setenv("AF_KV_SPLIT", keep.c_str(), 1); af_load_env();
    const bool ok_b = b.start(rank, mesh, w.fd[1], su);
    if (!ok_a || !ok_b || a.e->kvs_.on || !b.e->kvs_.on) { check(rank, "attention start", 1); return; }
    // Page commands to the worker are part of the fuzz test. Here both ranks run the same calls.
    for (Rank* k : {&a, &b}) { k->e->tp_.worker_fds_.clear(); std::mt19937 g(k == &a ? 3 : 4); std::shuffle(k->e->kv_pool_.free_list.begin(), k->e->kv_pool_.free_list.end(), g); }

    std::mt19937 g(100 + rank), gs(55);                                       // the Q part and wo differ per rank, everything else is replicated
    SparseMqaLayerWeights W;
    {
        std::normal_distribution<float> n(0, 0.06f); const int N = 4096 + 512; std::vector<__nv_bfloat16> h((size_t)N * D);
        for (int i = 0; i < N * D; ++i) h[i] = __float2bfloat16(n(i < 4096 * D ? g : gs));
        W.wqkv.N = N; W.wqkv.K = D; W.wqkv.mode = WeightQuantMode::BF16; auto* p = dev<__nv_bfloat16>(h.size()); CK(cudaMemcpy(p, h.data(), h.size() * 2, cudaMemcpyHostToDevice)); W.wqkv.data = p;
    }
    W.wo = bf16_weight(D, 4096, 0.02f, g);
    W.idx_wk_wproj = bf16_weight(136, D, 0.06f, gs); W.idx_wq_b = fitq_weight(1024, D, gs);
    W.idx_q_norm_w = norm_vec(D, 1, 0.1f, gs); W.idx_q_norm_b = norm_vec(D, 0, 0.1f, gs); W.idx_k_norm_w = norm_vec(128, 1, 0.1f, gs); W.idx_k_norm_b = norm_vec(128, 0, 0.1f, gs);

    const int maxT = 2048;
    auto* x = dev<__nv_bfloat16>((size_t)maxT * D); auto* ya = dev<__nv_bfloat16>((size_t)maxT * D); auto* yb = dev<__nv_bfloat16>((size_t)maxT * D);
    const size_t arn = 60000; auto *ar_in = dev<__nv_bfloat16>(arn), *ar_out = dev<__nv_bfloat16>(arn), *ar_ref = dev<__nv_bfloat16>(arn);
    CK(cudaMemsetAsync(ar_in, 0x3D, arn * 2, a.s())); launch_rdma_allreduce_bf16(mesh.dev(), ar_in, ar_ref, arn, a.s()); CK(cudaStreamSynchronize(a.s()));

    const time_t t0 = time(nullptr);
    uint32_t salt = 1; std::map<std::string, long long> sums; int layer = 0, n_exact = 0, n_order = 0;
    // The candidate path of the prefill scorer (contexts above 12K tokens) keeps candidates in the order of atomics and breaks ties of the
    // last score in that order. EMU_KVS_COMPACT=1 uses it for all lengths. The replicated engine then runs twice for comparison.
    const bool compact = getenv("EMU_KVS_COMPACT") != nullptr; set_smqa_fitq2_r13_opt(!compact); std::vector<int32_t> first_topk;
    enum { PLAIN, AHEAD, OPEN };
    // One attention layer on both engines. Lanes: (slot, start, rows).
    auto run = [&](const std::string& what, std::vector<SpecLane> ln, bool lanes_path, int mode) {
        int T = 0; for (auto& l : ln) { l.row0 = T; T += l.rows; }
        std::vector<uint32_t> tags(T); for (int i = 0; i < T; ++i) tags[i] = i; CK(cudaMemcpyAsync(b.d_tags, tags.data(), T * 4, cudaMemcpyHostToDevice, b.s()));
        gen_rows<<<std::min(T, 128), 64, 0, b.s()>>>(x, D, b.d_tags, T, 5000 + salt++); CK(cudaStreamSynchronize(b.s()));
        first_topk.clear(); bool first = true;
        for (Rank* k : {&a, &a, &b}) {
            if (k == &a && !first && !compact) continue;
            NemoChonkEngine& e = *k->e; auto* y = k == &a ? ya : yb;
            for (auto& l : ln) take_pages(*k, l.slot_id, l.start_pos + l.rows);
            // The MoE of a decode step may still use the head of its buffer, also after the gather
            if (k == &b && e.kvs_.cfg.scratch == KVS_SCRATCH_MOE) CK(cudaMemsetAsync(e.scratch_.moe_o_grouped, 0x5A, KVS_MOE_SKIP_BYTES, e.moe_stream_));
            if (k == &b && mode == AHEAD) {                                  // on rdma_stream_: a collective, the gather, another collective
                launch_rdma_allreduce_bf16(mesh.dev(), ar_in, ar_out, arn, e.rdma_stream_);
                if (salt & 1) e.kvs_prelaunch(layer, ln[0].slot_id, ln[0].start_pos, ln[0].rows); else e.kvs_gather_on_rdma_stream(layer, ln[0].slot_id, ln[0].start_pos, ln[0].rows);
                launch_rdma_allreduce_bf16(mesh.dev(), ar_in, ar_out, arn, e.rdma_stream_);
            }
            if (k == &b && mode == OPEN) {                                   // the MoE projection exchange of a decode step is still open
                CK(cudaMemsetAsync(ar_out, 0, arn * 2, e.moe_stream_));
                launch_rdma_allreduce_bf16(mesh.dev(), ar_in, ar_out, arn, e.moe_stream_);
                CK(cudaEventRecord(e.dec_unpack_ev_, e.moe_stream_)); e.kvs_.open_ev = e.dec_unpack_ev_;
            }
            if (lanes_path) e.run_sparse_mqa_layer_lanes(W, layer, x, ln.data(), (int)ln.size(), T, y, true);
            else            e.run_sparse_mqa_layer(W, layer, x, T, ln[0].start_pos, y, ln[0].slot_id, true);
            for (cudaStream_t q : {e.main_stream_, e.moe_stream_, e.rdma_stream_}) CK(cudaStreamSynchronize(q));
            if (first && compact && ln.size() == 1) { const int skip = std::max(0, std::min(T, 2048 - ln[0].start_pos)); if (T > skip) { first_topk.resize((size_t)(T - skip) * 2048); CK(cudaMemcpy(first_topk.data(), e.scratch_.idx_topk + (size_t)skip * 2048, first_topk.size() * 4, cudaMemcpyDeviceToHost)); } }
            first = false;
        }
        auto count = [&](const char* n, const void* p, const void* q, size_t bytes) {
            cmp_bytes<<<64, 256, 0, b.s()>>>((const uint8_t*)p, (const uint8_t*)q, bytes, b.d_bad); const long long c = b.take_bad().first; sums[n] += c;
            if (c) std::fprintf(g_out, "    rank %d %s: %s differs in %lld bytes\n", rank, what.c_str(), n, c);
        };
        auto topk = [&](Rank& k, const SpecLane& l, int skip) { std::vector<int32_t> h((size_t)(l.rows - skip) * 2048); CK(cudaMemcpy(h.data(), k.e->scratch_.idx_topk + (size_t)(l.row0 + skip) * 2048, h.size() * 4, cudaMemcpyDeviceToHost)); return h; };
        // Entries of sorted rows that only one of the two sets has, and entries that cannot be right
        auto set_diff = [&](std::vector<int32_t> u, std::vector<int32_t> v, int first) {
            long long c = 0;
            for (size_t o = 0; o < u.size(); o += 2048, ++first) {
                std::sort(u.begin() + o, u.begin() + o + 2048); std::sort(v.begin() + o, v.begin() + o + 2048);
                std::vector<int32_t> d; std::set_symmetric_difference(u.begin() + o, u.begin() + o + 2048, v.begin() + o, v.begin() + o + 2048, std::back_inserter(d)); c += (long long)d.size();
                c += v[o] < 0 || v[o + 2047] > first || std::adjacent_find(v.begin() + o, v.begin() + o + 2048) != v.begin() + o + 2048;
            }
            return c;
        };
        bool same_order = true;
        for (auto& l : ln) {
            const int skip = std::max(0, std::min(l.rows, 2048 - l.start_pos)); if (l.rows <= skip) continue;
            const auto u = topk(a, l, skip), v = topk(b, l, skip); same_order &= u == v;
            const long long c = set_diff(u, v, l.start_pos + skip); if (!compact) sums["top-K sets"] += c;
            if (compact) { if (c) std::fprintf(g_out, "    rank %d %s: %lld top-K entries differ from the replicated engine\n", rank, what.c_str(), c); if (!first_topk.empty()) std::fprintf(g_out, "      two runs of the replicated engine differ in %lld\n", set_diff(u, first_topk, l.start_pos + skip)); }
            else if (c) std::fprintf(g_out, "    rank %d %s: %lld top-K entries differ or are not valid\n", rank, what.c_str(), c);
        }
        if (same_order) { count("output", ya, yb, (size_t)T * D * 2); count("attention", a.e->scratch_.smqa_attn_out, b.e->scratch_.smqa_attn_out, (size_t)T * 4096 * 2); ++n_exact; }
        else { ++n_order; if (!compact) { sums["top-K order"]++; std::fprintf(g_out, "    rank %d %s: top-K order differs\n", rank, what.c_str()); } }
        for (auto& l : ln) { a.compare(b.pool_view(layer, l.slot_id), a.pool_view(layer, l.slot_id), 0, l.start_pos + l.rows, rank); auto c = a.take_bad(); sums["cache"] += c.first + c.second;
            if (c.first || c.second) std::fprintf(g_out, "    rank %d %s: cache differs, slot %d: %u kv, %u index bytes\n", rank, what.c_str(), l.slot_id, c.first, c.second); }
        if (mode != PLAIN) count("collective of the other stream", ar_out, ar_ref, arn * 2);
        // The output must depend on the history: a row of zeros or NaN would compare equal for the wrong reason
        std::vector<__nv_bfloat16> h((size_t)T * D); CK(cudaMemcpy(h.data(), ya, h.size() * 2, cudaMemcpyDeviceToHost)); int small = 0, odd = 0;
        for (int t = 0; t < T; ++t) { float mx = 0; for (int i = 0; i < D; ++i) { uint16_t u; std::memcpy(&u, &h[(size_t)t * D + i], 2); odd += (u & 0x7F80) == 0x7F80; mx = std::max(mx, std::fabs(__bfloat162float(h[(size_t)t * D + i]))); } small += mx < 1e-3f; }
        if (rank == 0) { long long bad = 0; for (auto& v : sums) bad += v.second; std::fprintf(g_out, "    %5lld s %s: %d rows, %lld differences so far\n", (long long)(time(nullptr) - t0), what.c_str(), T, bad + small + odd); std::fflush(g_out); }
        sums["degenerate rows"] += small + odd; if (small + odd) std::fprintf(g_out, "    rank %d %s: %d rows near zero, %d values not finite\n", rank, what.c_str(), small, odd);
    };

    const char* nl = getenv("EMU_KVS_LAYERS"); const int n_layers = nl ? atoi(nl) : 2;
    for (int li = 0; li < n_layers; ++li) {
        layer = li == 0 ? 0 : LY - 1; const std::string L = " layer " + std::to_string(layer);
        // Slot 0: prefill in chunks. 700 and 1300 rows are dense, 900 rows cross position 2048, 1100 and 520 rows are fully sparse.
        int pos = 0;
        const struct { int T, mode; } chunk[] = {{700, PLAIN}, {1200, AHEAD}, {900, AHEAD}, {1100, PLAIN}, {520, AHEAD}, {17, AHEAD}};
        for (auto& c : chunk) { run("prefill " + std::to_string(pos) + "+" + std::to_string(c.T) + L, {{0, 0, c.T, pos}}, false, c.mode); pos += c.T; }
        // Decode rows of one lane, across page and bundle edges, with rows that are rolled back
        for (int i = 0; i < 6; ++i) { const int rows = 1 + i; run("decode " + std::to_string(pos) + "+" + std::to_string(rows) + L, {{0, 0, rows, pos}}, i & 1, OPEN); pos += 1 + i / 2; }
        for (int p : {4608 - 2, 4608, 4864 - 3}) {
            if (p > pos) run("prefill " + std::to_string(pos) + "+" + std::to_string(p - pos) + L, {{0, 0, p - pos, pos}}, false, AHEAD);
            run("decode edge " + std::to_string(p) + L, {{0, 0, 6, p}}, true, OPEN); pos = p + 2;
        }
        // More slots: a short one, one that crosses the top-K limit, one at a bundle edge
        run("prefill slot 1" + L, {{1, 0, 300, 0}}, false, PLAIN);
        run("prefill slot 2" + L, {{2, 0, 2046, 0}}, false, PLAIN);
        run("prefill slot 3" + L, {{3, 0, 512, 0}}, false, PLAIN);
        int at[4] = {pos, 300, 2046, 512};
        for (int i = 0; i < 5; ++i) {
            std::vector<SpecLane> ln; const int order[4] = {2, 0, 3, 1}; const int n = i == 0 ? 2 : i == 1 ? 3 : 4;
            for (int j = 0; j < n; ++j) { const int s = order[(i + j) & 3]; ln.push_back({s, 0, 1 + (i + j) % 6, at[s]}); }
            run("lanes step " + std::to_string(i) + L, ln, true, i & 1 ? OPEN : PLAIN);
            for (auto& l : ln) at[l.slot_id] += std::max(1, l.rows - 1);
        }
        run("two short lanes" + L, {{1, 0, 2, at[1]}, {3, 0, 3, at[3]}}, true, OPEN);
    }
    for (auto& s : sums) check(rank, std::string(name) + ": " + s.first, s.second);
    check(rank, std::string(name) + ": no error reported by the kernels", b.e->kvs_.dev.h_err[0]);
    if (rank == 0) std::fprintf(g_out, "  %d layer calls equal byte for byte, %d with another top-K order; %llu gathers, %llu ahead, %llu messages\n", n_exact, n_order, (unsigned long long)b.e->kvs_.gathers, (unsigned long long)b.e->kvs_.gathers_ahead, (unsigned long long)b.e->kvs_.messages);
    for (void* p : {(void*)x, (void*)ya, (void*)yb, (void*)ar_in, (void*)ar_out, (void*)ar_ref, W.wqkv.data, W.wo.data, W.idx_wk_wproj.data, W.idx_wq_b.data, (void*)W.idx_wq_b.fitq_s_row, (void*)W.idx_wq_b.fitq_sign_in, (void*)W.idx_wq_b.fitq_sign_out, (void*)W.idx_q_norm_w, (void*)W.idx_q_norm_b, (void*)W.idx_k_norm_w, (void*)W.idx_k_norm_b}) cudaFree(p);
    a.stop(); b.stop();
}

static void test_attention() {
    setenv("NC_FLASH_V7_DSA_SP_MIN_LONG", "512", 1);                         // sequence parallel DSA from 512 rows, so that small chunks reach it
    setenv("NC_KV_POOL_PAGES", "80", 1);
    const char* only = getenv("EMU_KVS_SCRATCH");
    for (const char* scratch : {"moe", "own"}) {
        if (only && std::string(only) != scratch) continue;
        knobs({{"AF_KV_SPLIT_SCRATCH", scratch}, {"AF_KV_SPLIT_CHECK", scratch[0] == 'm' ? "1" : "0"}});
        two_ranks([&](int r, RdmaMesh& m, const Wires& w) { attention_rank(r, m, w, scratch); });
    }
}

// ---- refuse -----------------------------------------------------------------------------------------------------------------------
static void test_refuse() {
    using KV = std::pair<const char*, const char*>;
    struct { const char* name; KV both, worker; bool ok; } cases[] = {
        {"equal settings start", {"AF_KV_SPLIT", "2"}, {}, true},
        {"the split is off on both ranks", {"AF_KV_SPLIT", "0"}, {}, true},
        {"the worker did not get AF_KV_SPLIT", {"AF_KV_SPLIT", "2"}, {"AF_KV_SPLIT", "0"}, false},
        {"the worker did not get AF_KV_SPLIT_SCRATCH", {"AF_KV_SPLIT_SCRATCH", "moe"}, {"AF_KV_SPLIT_SCRATCH", "own"}, false},
        {"the pool sizes differ", {"NC_KV_POOL_PAGES", "64"}, {"NC_KV_POOL_PAGES", "66"}, false},
        {"AF_KV_SPLIT=1", {"AF_KV_SPLIT", "1"}, {}, false},
        {"union tokens below MAX_SEQ_LEN", {"AF_KV_SPLIT_UNION_TOKENS", "4096"}, {}, false},
        {"pool smaller than one sequence", {"NC_KV_POOL_PAGES", "16"}, {}, false},
        {"odd pool size", {"NC_KV_POOL_PAGES", "65"}, {}, false},
        {"no pool size", {"NC_KV_POOL_PAGES", "0"}, {}, false},
        {"query parallel decode before it exists", {"AF_KV_SPLIT_DECODE", "1"}, {}, KVS_QP_DECODE_READY}};
    for (auto& c : cases) {
        setenv("NC_KV_POOL_PAGES", "64", 1); knobs({c.both});
        two_ranks([&](int r, RdmaMesh& m, const Wires& w) {
            if (r == 1 && c.worker.first) { setenv(c.worker.first, c.worker.second, 1); af_load_env(); }
            if (!getenv("EMU_KVS_VERBOSE")) dup2(open("/dev/null", O_WRONLY), 2);   // the refusals print their reason
            SetUp su; su.cfg = small_flash(128, "M**"); su.rt.max_seq_len = 8192; su.rt.max_slots = 2; su.rt.max_batch_tokens = 2048; su.pages = 64;
            Rank k; const bool up = k.start(r, m, w.fd[0], su); check(r, c.name, up != c.ok); k.stop();
        });
    }
}

int main(int argc, char** argv) {
    std::vector<std::string> sel(argv + 1, argv + argc); if (sel.empty()) sel = {"refuse", "view", "fuzz", "attention"};
    g_fail = static_cast<int*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    std::fflush(stdout); g_out = fdopen(dup(1), "w"); const int nul = open("/dev/null", O_WRONLY); if (!getenv("EMU_KVS_VERBOSE")) dup2(nul, 1);
    for (auto& s : sel) {
        std::fprintf(g_out, "%s\n", s.c_str()); std::fflush(g_out);
        if (s == "view") test_view(); else if (s == "fuzz") test_fuzz(); else if (s == "attention") test_attention(); else if (s == "refuse") test_refuse();
        else { std::fprintf(g_out, "unknown test\n"); return 2; }
    }
    std::fprintf(g_out, "\n=== %s (%d failures) ===\n", *g_fail ? "FAILED" : "ALL PASSED", *g_fail); std::fflush(g_out);
    return *g_fail ? 1 : 0;
}
