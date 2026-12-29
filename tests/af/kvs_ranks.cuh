#pragma once
// Two emulated ranks, each a process of its own, with a small engine around the real page pool, engine members and RDMA mesh.
// Shared by test_kv_split.cu and test_kv_split_decode.cu.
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
static void two_ranks(const std::function<void(int, RdmaMesh&, const struct Wires&)>& fn, bool unequal_cutoffs = false);

// ---- One rank ---------------------------------------------------------------------------------------------------------------------
struct Wires {                                                                // the control sockets, one pair per engine
    int fd[2][2];
    Wires() { for (auto& p : fd) if (socketpair(AF_UNIX, SOCK_STREAM, 0, p)) std::exit(1); }
    ~Wires() { for (auto& p : fd) for (int f : p) close(f); }
};

static void two_ranks(const std::function<void(int, RdmaMesh&, const Wires&)>& fn, bool unequal_cutoffs) {
    Wires w; int boot[2]; if (socketpair(AF_UNIX, SOCK_STREAM, 0, boot)) std::exit(1);
    setenv("NC_RDMA_PROXY_CPU", "-1", 0);                                     // do not pin both proxies to the same CPU
    pid_t pid[2];
    for (int r = 0; r < 2; ++r) if ((pid[r] = fork()) == 0) {
        prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY);                            // the emulated wire writes into the memory of the peer
        cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        {
            RdmaMesh mesh;
            if (unequal_cutoffs) {
                // The mesh must refuse this before its 44 KiB calibration.
                alarm(45);
                setenv("NC_RDMA_DUAL_RAIL_BYTES", r ? "65536" : "32768", 1);
            }
            const bool up = mesh.init(2, r, r == 0 ? std::vector<int>{boot[0]} : std::vector<int>{}, r == 0 ? -1 : boot[1]);
            if (unequal_cutoffs) {
                check(r, "refuse mismatched dual-rail cutoffs before RDMA", up);
            } else {
                if (!up) { std::fprintf(g_out, "rank %d: RdmaMesh::init failed\n", r); std::exit(1); }
                fn(r, mesh, w);
            }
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

struct SetUp {
    ModelConfig cfg; RuntimeConfig rt; int pages = 0; bool scratchpads = false; int prefixes = 4;
    int gather_tokens = 0;                                                    // > 0: smaller gather scratch than the settings ask for
};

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
        if (su.gather_tokens && e->kvs_.on) { e->kvs_.cfg.union_tokens = su.gather_tokens; e->kv_pool_.scratch_pages = e->kvs_.cfg.scratch_pages(); }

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
        CK(cudaMemsetAsync(d_bad, 0, 8, s()));  // keep the test counter on its consumer stream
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
    for (const char* k : {"AF_KV_SPLIT", "AF_KV_SPLIT_DECODE", "AF_KV_SPLIT_PRELAUNCH", "AF_KV_SPLIT_UNION_TOKENS", "AF_KV_SPLIT_CHECK", "AF_KV_SPLIT_SCRATCH", "AF_DSA_WIDE8", "AF_DSA_SHARED8", "AF_STRICT_SUMS"}) unsetenv(k);
    setenv("AF_KV_SPLIT", "2", 1); setenv("AF_KV_SPLIT_DECODE", "0", 1);
    setenv("AF_PEER_WATCH", "0", 1);                     // a first run translates kernels for longer than the watch waits during start-up
    for (auto& p : kv) setenv(p.first, p.second, 1);
    std::string rep; if (af_load_env(&rep)) { std::fprintf(stderr, "%s", rep.c_str()); std::exit(1); }
}

// Slot pages without the master and worker protocol: both ranks draw from the same shuffled free list
static void take_pages(Rank& k, int slot, int tokens) {
    auto& p = k.e->kv_pool_; auto& sp = p.slot_pages[slot]; const int old = (int)sp.size(), need = (tokens + p.page_tokens() - 1) / p.page_tokens();
    while ((int)sp.size() < need) { const uint32_t b = p.alloc_page(); if (b == UINT32_MAX) { std::fprintf(stderr, "pool too small\n"); std::exit(1); } sp.push_back(b); }
    p.sync_slot_table(slot, old, k.s());
}

// ---- Weights of an attention layer --------------------------------------------------------------------------------------------------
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
