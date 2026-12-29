// AF_KV_SPLIT_DECODE=1 on two emulated ranks: decode rows over a split history without copying it, against a replicated engine and
// against a double precision reference on the host.
//
//   tools/gpuemu/run.sh -t tests/af/test_kv_split_decode.cu [-- layer graph life strict eager far differ bulk rail context limit]
//
//   layer   the device path of the graph emitters for 1 to 8 lanes and 1 to 32 rows, called outside a graph
//   graph   the same inside a captured CUDA graph that is replayed with other lengths, with an exchange open on another stream
//   life    slots are released, refilled and forked from each other (shared pages, copy on write) behind a decode step that is still queued
//   strict  AF_STRICT_SUMS=1: the same step again gives the same bytes, in random block and thread order
//   eager   run_sparse_mqa_layer_lanes, and its way back to the history gather above 32 rows
//   far     positions up to EMU_KVQ_FAR (default 300000)
//   context fixed vs compact at 1,048,576 positions with three short queries on a second lane, using AF_STRICT_SUMS
//   limit   the same at 4,194,304, a logical indexing test with repeated pages
//   differ  the ranks decode different rows: both must notice
//   bulk    startup agreement, then fixed and compact replays of identical rows
//   rail    reject a two-rail cutoff mismatch before the mesh self-tests
//
// Per row: both ranks publish the keys they attended to. Their union must be the exact global top 2048: every key above the threshold,
// the right number of keys on it, no key twice, each on its owner, ties shared by the rule of kvs_ties_of_rank0(). The output must agree
// with a reference over that union as well as the replicated engine agrees with it over its own list.
#include "kvs_ranks.cuh"
#include "af_kvs_decode.cuh"
#include "af_rdma_order.h"
#include "af_strict_sums.cuh"

#include <cmath>
#include <pthread.h>

struct Shared {
    pthread_barrier_t bar;
    int n[2][32], pos[2][32][2048];
};
static Shared* g_sh = nullptr;
static void meet() { pthread_barrier_wait(&g_sh->bar); }

enum Keys { RANDOM, FEW, ZERO, SPARSE };                                       // index keys of a slot: distinct, 37 distinct ones, all zero, every 5th not zero
__global__ void gen_index(__nv_bfloat16* k, const uint32_t* tags, int T, int kind) {
    for (int t = blockIdx.x; t < T; t += gridDim.x) for (int c = threadIdx.x; c < 128; c += blockDim.x) {
        const uint32_t tag = kind == FEW ? tags[t] % 37 : tags[t];
        uint32_t h = (tag * 0x9E3779B1u) ^ (c * 0xC2B2AE3Du) ^ 0x5bd1e995u; h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
        const bool zero = kind == ZERO || (kind == SPARSE && tag % 5 != 0);
        k[(size_t)t * 128 + c] = __float2bfloat16(zero ? 0.0f : ((int)(h & 0xFFFF) - 32768) * (1.0f / 16384.0f));
    }
}

struct Case { std::string name; std::vector<SpecLane> ln; int pad_rows = 0, pad_lanes = 0; };   // padding: rows and lanes a canonical graph has too many

struct Bench {
    int rank; RdmaMesh* mesh; Rank a, b; SetUp su; int layer = 0;
    std::vector<int> kind, len;                                                // per slot
    SmqaLaneBatch *da, *db;
    std::string label; uint32_t salt = 1; bool open = false;
    long long rows = 0, listed = 0, tied = 0, bad_keys = 0, bad_split = 0, bad_cache = 0, bad_out = 0, bad_same = 0, bad_ar = 0; double worst_a = 0, worst_b = 0;
    __nv_bfloat16 *ar_in, *ar_out, *ar_ref; static constexpr size_t AR = 60000;
    time_t t0 = time(nullptr);

    bool start(int r, RdmaMesh& m, const Wires& w, const SetUp& s) {
        rank = r; mesh = &m; su = s;
        setenv("AF_KV_SPLIT", "0", 1); af_load_env(); const bool ok_a = a.start(r, m, w.fd[0], su);
        setenv("AF_KV_SPLIT", "2", 1); af_load_env(); const bool ok_b = b.start(r, m, w.fd[1], su);
        if (!ok_a || !ok_b || a.e->kvs_.on || !b.e->kvs_.on || !b.e->kvs_.qp.block) { check(r, label + " start", 1); return false; }
        if (su.rt.max_seq_len <= 16384) for (Rank* k : {&a, &b}) {              // NaN wherever no row was written: a rank that reads there shows it
            auto& p = k->e->kv_pool_; const size_t n = (size_t)p.num_layers * p.layer_pages();
            CK(cudaMemsetAsync(p.kv_base, 0xFF, n * KV_PAGE_BYTES, k->s())); CK(cudaMemsetAsync(p.idx_base, 0xFF, n * INDEXER_PAGE_BYTES, k->s()));
        }
        for (Rank* k : {&a, &b}) { k->e->tp_.worker_fds_.clear(); std::mt19937 g(k == &a ? 3 : 4); std::shuffle(k->e->kv_pool_.free_list.begin(), k->e->kv_pool_.free_list.end(), g); }
        da = dev<SmqaLaneBatch>(1); db = dev<SmqaLaneBatch>(1); ar_in = dev<__nv_bfloat16>(AR); ar_out = dev<__nv_bfloat16>(AR); ar_ref = dev<__nv_bfloat16>(AR);
        CK(cudaMemsetAsync(ar_in, 0x3D, AR * 2, a.s())); launch_rdma_allreduce_bf16(m.dev(), ar_in, ar_ref, AR, a.s()); CK(cudaStreamSynchronize(a.s()));
        return true;
    }
    void stop() { for (void* p : {(void*)da, (void*)db, (void*)ar_in, (void*)ar_out, (void*)ar_ref}) cudaFree(p); a.stop(); b.stop(); }

    void write_rows(int slot, int pos, int T) {                                // the same content in both engines, all layers
        std::vector<uint32_t> tags(T); for (int i = 0; i < T; ++i) tags[i] = slot * 10000000 + pos + i;
        for (int l : {0, su.cfg.n_smqa_total_layers() - 1}) {
            a.gen(tags.data(), T, l); gen_index<<<std::min(T, 128), 64, 0, a.s()>>>(a.d_rows + (size_t)T * 512, a.d_tags, T, kind[slot]); a.write(a.pool_view(l, slot), T, pos);
            CK(cudaStreamSynchronize(a.s())); CK(cudaMemcpyAsync(b.d_rows, a.d_rows, (size_t)T * 640 * 2, cudaMemcpyDeviceToDevice, b.s()));
            b.write(b.pool_view(l, slot), T, pos); CK(cudaStreamSynchronize(b.s()));
        }
    }
    void fill(const std::vector<std::pair<int, int>>& slots, int spare) {      // (keys, tokens)
        for (auto& s : slots) { kind.push_back(s.first); len.push_back(s.second); }
        for (size_t s = 0; s < slots.size(); ++s) { take_pages(a, s, len[s] + spare); take_pages(b, s, len[s] + spare); }
        for (size_t s = 0; s < slots.size(); ++s) write_all(s, len[s]);
    }
    void write_all(int slot, int tokens) {
        // Pages of the other rank all map to the dump page, which nobody reads. A wide write stores there from many blocks at once, so the race
        // detector gets one page at a time.
        const int step = getenv("EMU_RACE") ? 256 : 4096;
        for (int p = 0; p < tokens; p += step) write_rows(slot, p, std::min(step, tokens - p));
    }

    SmqaLaneBatch batch(Rank& k, Case& c, int& T) {
        SmqaLaneBatch x{}; T = 0; x.num_lanes = (int)c.ln.size() + c.pad_lanes;
        for (size_t l = 0; l < c.ln.size(); ++l) { auto& n = c.ln[l]; n.row0 = T; T += n.rows; const auto& st = k.e->slots_[n.slot_id];
            x.row0[l] = n.row0; x.rows[l] = n.rows; x.start_pos[l] = n.start_pos; x.kv_cache[l] = st.smqa_kv_cache; x.idx_cache[l] = st.smqa_idx_cache; x.page_table[l] = st.smqa_page_table;
            x.kv_layer_stride_rows = st.kv_layer_stride_rows; x.max_rows = std::max(x.max_rows, n.rows); }
        T += c.pad_rows; x.total_rows = T; x.score_stride = su.rt.max_seq_len & ~15; return x;
    }
    static bool is_long(const Case& c) { for (auto& n : c.ln) if (n.start_pos + n.rows > 2048) return true; return false; }

    // Random inputs of the layer, equal on both engines. Queries differ between the ranks, everything else does not.
    void inputs(const Case& c, int T) {
        std::vector<uint32_t> tags(T); for (int i = 0; i < T; ++i) tags[i] = salt * 64 + i; ++salt;
        for (Rank* k : {&a, &b}) {
            auto& sc = k->e->scratch_; const auto s = k->s();
            CK(cudaMemcpyAsync(k->d_tags, tags.data(), T * 4, cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s));
            gen_rows<<<T, 64, 0, s>>>(sc.smqa_qkv, 4608, k->d_tags, T, 700 + rank);
            gen_rows<<<T, 64, 0, s>>>(k->d_rows, 512, k->d_tags, T, 800);
            CK(cudaMemcpy2DAsync(sc.smqa_qkv + 4096, 9216, k->d_rows, 1024, 1024, T, cudaMemcpyDeviceToDevice, s));
            gen_rows<<<T, 64, 0, s>>>(sc.idx_q_raw, 1024, k->d_tags, T, 801); gen_rows<<<T, 64, 0, s>>>(sc.idx_kw_raw, 136, k->d_tags, T, 802);
            // Positive weights, as after training, and index keys of the kind of the slot
            std::vector<__nv_bfloat16> w((size_t)T * 136); CK(cudaMemcpyAsync(w.data(), sc.idx_kw_raw, w.size() * 2, cudaMemcpyDeviceToHost, s)); CK(cudaStreamSynchronize(s));
            for (int t = 0; t < T; ++t) for (int h = 128; h < 136; ++h) w[t * 136 + h] = __float2bfloat16(0.25f + std::fabs(__bfloat162float(w[t * 136 + h])));
            CK(cudaMemcpyAsync(sc.idx_kw_raw, w.data(), w.size() * 2, cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s));
            gen_index<<<T, 64, 0, s>>>(sc.idx_k_norm, k->d_tags, T, RANDOM);
            for (auto& n : c.ln) gen_index<<<n.rows, 64, 0, s>>>(sc.idx_k_norm + (size_t)n.row0 * 128, k->d_tags + n.row0, n.rows, kind[n.slot_id]);
        }
    }
    void run_a(Case& c) {
        auto& e = *a.e; auto& sc = e.scratch_; const auto s = a.s(); int T; const SmqaLaneBatch x = batch(a, c, T); const bool lng = is_long(c); const auto& cfg = su.cfg;
        CK(cudaMemcpyAsync(da, &x, sizeof x, cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s));
        if (lng) {
            launch_dsa_indexer_prep_and_cache_lanes_dev(sc.idx_q_raw, sc.idx_k_norm, sc.idx_kw_raw + 128, 136, sc.idx_q_fp8, sc.idx_weights, da, x.num_lanes, x.max_rows, layer, s, 8);
            launch_dsa_indexer_score_topk_lanes_dev(sc.idx_q_fp8, sc.idx_weights, da, x.num_lanes, x.max_rows, layer, true, sc.idx_scores, sc.idx_topk, cfg.dsa_topk, s, T, nullptr, 8);
        } else launch_dsa_indexer_cache_k_only_lanes_dev(sc.idx_k_norm, da, x.num_lanes, x.max_rows, layer, s);
        launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(sc.smqa_qkv, 4608, 4096, da, x.num_lanes, x.max_rows, layer, s);
        launch_sparse_mqa_fp8_attn_lanes_dev(sc.smqa_qkv, da, x.num_lanes, x.max_rows, layer, sc.idx_topk, sc.smqa_attn_out, 2048, s, lng, T, 16);
    }
    void open_exchange() {                                                    // the MoE projection exchange of a decode step
        auto& e = *b.e; CK(cudaEventRecord(e.dsa_local_ready_ev_, e.main_stream_)); CK(cudaStreamWaitEvent(e.moe_stream_, e.dsa_local_ready_ev_, 0));
        launch_rdma_allreduce_bf16(mesh->dev(), ar_in, ar_out, AR, e.moe_stream_);
        CK(cudaEventRecord(e.dec_unpack_ev_, e.moe_stream_)); e.kvs_.open_ev = e.dec_unpack_ev_;
    }
    void put_b(Case& c, int& T, SmqaLaneBatch& x) { x = batch(b, c, T); CK(cudaMemcpyAsync(db, &x, sizeof x, cudaMemcpyHostToDevice, b.s())); CK(cudaStreamSynchronize(b.s())); }
    void emit_b(const SmqaLaneBatch& x, int T, bool lng, std::initializer_list<int> layers) {
        auto& e = *b.e; if (open) CK(cudaMemsetAsync(ar_out, 0, AR * 2, e.moe_stream_));
        e.kvs_qp_begin(db, x.num_lanes, T, lng);
        for (int l : layers) { if (open) open_exchange(); if (!e.kvs_qp_layer(l, db, x.num_lanes, x.max_rows, T, lng)) failed(); }
        if (open) { CK(cudaEventRecord(e.dsa_ag_done_ev_, e.moe_stream_)); CK(cudaStreamWaitEvent(e.main_stream_, e.dsa_ag_done_ev_, 0)); }
    }
    void sync() { for (Rank* k : {&a, &b}) for (cudaStream_t q : {k->e->main_stream_, k->e->moe_stream_, k->e->rdma_stream_}) CK(cudaStreamSynchronize(q)); }

    template <class T> static std::vector<T> host(const void* p, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
    static uint32_t ord(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u ^ ((uint32_t)(-(int32_t)(u >> 31)) | 0x80000000u); }
    static float fp8(uint8_t v) { __nv_fp8_e4m3 x; x.__x = v; return (float)x; }

    void verify(Case& c, bool eager = false) {
        sync(); auto& q = b.e->kvs_.qp; auto& sa = a.e->scratch_; auto& sb = b.e->scratch_;
        int T; batch(a, c, T); const bool lng = is_long(c);
        long long w_keys = 0, w_split = 0, w_same = 0, w_out = 0; double ea = 0, eb = 0;
        const auto kr = host<KvsRows>(q.rows, 1); const auto nsel = host<int32_t>(q.n_sel, 32), sel = host<int32_t>(q.sel, 32 * 2048);
        const auto outa = host<__nv_bfloat16>(sa.smqa_attn_out, (size_t)T * 4096), outb = host<__nv_bfloat16>(sb.smqa_attn_out, (size_t)T * 4096), qkv = host<__nv_bfloat16>(sa.smqa_qkv, (size_t)T * 4608);
        const auto top = lng ? host<int32_t>(sa.idx_topk, (size_t)T * 2048) : std::vector<int32_t>();
        for (auto& n : c.ln) for (int t = 0; t < n.rows; ++t) {
            const int g = n.row0 + t, V = n.start_pos + t + 1; const bool list = lng && V > 2048;
            w_keys += kr[0].len[g] != V || kr[0].n_local[g] != kvs_n_local(V, rank) || (kr[0].local.rows[g] != 0) != list;
            const int m = list ? nsel[g] : kvs_n_local(V, rank); g_sh->n[rank][g] = std::min(2048, std::max(0, m));
            for (int i = 0; i < g_sh->n[rank][g]; ++i) { const int j = list ? sel[(size_t)g * 2048 + i] : i; w_keys += j < 0 || j >= kvs_n_local(V, rank); g_sh->pos[rank][g][i] = kvs_global(j, rank); }
        }
        meet();
        for (auto& n : c.ln) {
            const View v = a.pool_view(layer, n.slot_id); const auto pt = host<uint32_t>(v.pt_kv, kvs_pages(n.start_pos + n.rows));
            for (int t = 0; t < n.rows; ++t) {
                const int g = n.row0 + t, V = n.start_pos + t + 1; ++rows;
                std::vector<int> u; for (int r = 0; r < 2; ++r) for (int i = 0; i < g_sh->n[r][g]; ++i) { u.push_back(g_sh->pos[r][g][i]); w_keys += kvs_owner(u.back()) != r; }
                std::sort(u.begin(), u.end()); w_keys += (int)u.size() != std::min(V, 2048) || std::adjacent_find(u.begin(), u.end()) != u.end() || (u.size() && u.back() >= V);
                std::vector<int> ua = u;                                       // list of the replicated engine
                if (lng && V > 2048) {
                    ++listed; ua.assign(top.begin() + (size_t)g * 2048, top.begin() + (size_t)(g + 1) * 2048); std::sort(ua.begin(), ua.end());
                    if (!eager) {
                        const auto sc = host<float>(sa.idx_scores + (size_t)g * (su.rt.max_seq_len & ~15), V); std::vector<uint32_t> o(V); for (int p = 0; p < V; ++p) o[p] = ord(sc[p]);
                        std::vector<uint32_t> so = o; std::nth_element(so.begin(), so.begin() + 2047, so.end(), std::greater<uint32_t>()); const uint32_t th = so[2047];
                        uint32_t gt[2] = {}, eq[2] = {}, in = 0; for (int p = 0; p < V; ++p) { gt[kvs_owner(p)] += o[p] > th; eq[kvs_owner(p)] += o[p] == th; }
                        for (int p : u) { w_keys += o[p] < th; in += o[p] > th; } w_keys += in != gt[0] + gt[1];
                        const uint32_t need = 2048 - gt[0] - gt[1], e0 = std::min(eq[0], 2048 - gt[0]), e1 = std::min(eq[1], 2048 - gt[1]), r0 = gt[0] + kvs_ties_of_rank0(need, e0, e1);
                        w_split += (uint32_t)g_sh->n[0][g] != r0 || (uint32_t)g_sh->n[1][g] != 2048 - r0; tied += eq[0] + eq[1] > need;
                        if (eq[0] + eq[1] == need) w_same += u != ua;
                    } else w_same += u != ua;
                }
                // Reference: softmax(q k / 16) v in double precision over the keys that were used
                auto worst = [&](const std::vector<int>& keys, const __nv_bfloat16* out) {
                    const size_t N = keys.size(); std::vector<double> kk(N * 256), vv(N * 256);
                    for (size_t i = 0; i < N; ++i) { const uint8_t* r = v.kv + (size_t)pt[keys[i] >> 8] * KV_PAGE_BYTES + (size_t)(keys[i] & 255) * 528; uint8_t row[528]; CK(cudaMemcpy(row, r, 528, cudaMemcpyDeviceToHost)); float s[4]; std::memcpy(s, row + 512, 16);
                        for (int d = 0; d < 256; ++d) { kk[i * 256 + d] = (double)fp8(row[d]) * s[d >> 7]; vv[i * 256 + d] = (double)fp8(row[256 + d]) * s[2 + (d >> 7)]; } }
                    double w = 0;
                    for (int h = 0; h < 16; ++h) {
                        double qh[256]; for (int d = 0; d < 256; ++d) qh[d] = __bfloat162float(qkv[(size_t)g * 4608 + h * 256 + d]);
                        std::vector<double> p(N); double mx = -1e300, z = 0; for (size_t i = 0; i < N; ++i) { double s = 0; for (int d = 0; d < 256; ++d) s += qh[d] * kk[i * 256 + d]; p[i] = s / 16; mx = std::max(mx, p[i]); }
                        for (auto& x : p) { x = std::exp(x - mx); z += x; }
                        double o[256] = {}, big = 0; for (size_t i = 0; i < N; ++i) for (int d = 0; d < 256; ++d) o[d] += p[i] * vv[i * 256 + d];
                        for (double& x : o) { x /= z; big = std::max(big, std::fabs(x)); }
                        for (int d = 0; d < 256; ++d) { const double y = __bfloat162float(out[((size_t)g * 16 + h) * 256 + d]); const double err = std::isfinite(y) ? std::fabs(y - o[d]) / big : 1e9; w = std::max(w, err); }
                    }
                    return w;
                };
                const double wb = worst(u, &outb[0]), wa = worst(ua, &outa[0]); ea = std::max(ea, wa); eb = std::max(eb, wb); w_out += wb > 0.005;
            }
            a.compare(b.pool_view(layer, n.slot_id), a.pool_view(layer, n.slot_id), std::max(0, n.start_pos - 1024), n.start_pos + n.rows, rank);
        }
        const auto cb = a.take_bad(); const long long w_cache = cb.first + cb.second; long long w_ar = 0;
        if (open) { cmp_bytes<<<64, 256, 0, b.s()>>>((const uint8_t*)ar_out, (const uint8_t*)ar_ref, AR * 2, b.d_bad); w_ar = b.take_bad().first; }
        bad_keys += w_keys; bad_split += w_split; bad_same += w_same; bad_out += w_out; bad_cache += w_cache; bad_ar += w_ar; worst_a = std::max(worst_a, ea); worst_b = std::max(worst_b, eb);
        const uint32_t err = b.e->kvs_.dev.h_err[0];
        if (rank == 0 || w_keys + w_split + w_same + w_out + w_cache + w_ar + err)
            std::fprintf(g_out, "    %4lld s rank %d %s: keys %lld, split %lld, lists %lld, output %lld (error %.5f, replicated %.5f), cache %lld, other stream %lld, kernel error %u\n", (long long)(time(nullptr) - t0), rank, c.name.c_str(), w_keys, w_split, w_same, w_out, eb, ea, w_cache, w_ar, err);
        std::fflush(g_out); meet();
    }
    void run(Case c) {
        int T; SmqaLaneBatch x; put_b(c, T, x); inputs(c, T); run_a(c); sync();     // both engines use the static buffers of the decode kernels
        emit_b(x, T, is_long(c), {layer}); verify(c);
    }
    void report() {
        check(rank, label + ": attended keys are the exact global top 2048", bad_keys); check(rank, label + ": shares of the ranks", bad_split); check(rank, label + ": same keys as the replicated engine", bad_same);
        check(rank, label + ": output against the reference", bad_out); check(rank, label + ": own rows of the cache", bad_cache); check(rank, label + ": exchange of the other stream", bad_ar);
        check(rank, label + ": no error reported by the kernels", b.e->kvs_.dev.h_err[0]);
        if (rank == 0) std::fprintf(g_out, "  %lld rows, %lld above 2048 tokens, %lld of them with ties at the threshold. Largest error relative to the largest value of the head: split %.5f, replicated %.5f\n", rows, listed, tied, worst_b, worst_a);
    }
};

static SetUp set_up(int max_seq_len) {
    SetUp su; su.cfg = small_flash(256, "M**"); su.rt.max_seq_len = max_seq_len; su.rt.max_slots = 8; su.rt.max_batch_tokens = 2048; su.pages = atoi(getenv("NC_KV_POOL_PAGES")); su.scratchpads = true; return su;
}
static const std::vector<std::pair<int, int>> SLOTS = {{RANDOM, 9000}, {FEW, 6200}, {ZERO, 5000}, {SPARSE, 5200}, {RANDOM, 300}, {RANDOM, 2600}, {RANDOM, 513}, {RANDOM, 4700}};

static std::vector<Case> cases(int part) {
    std::vector<Case> c;
    auto one = [&](int slot, int start, int rows) { c.push_back({"slot " + std::to_string(slot) + " " + std::to_string(start) + "+" + std::to_string(rows), {{slot, 0, rows, start}}}); };
    auto many = [&](const char* n, std::vector<SpecLane> l, int pr = 0, int pl = 0) { c.push_back({n, l, pr, pl}); };
    if (part & 1) {
        one(0, 0, 1); one(0, 1, 4); one(0, 253, 5); one(0, 256, 1); one(0, 510, 5); one(0, 512, 1); one(0, 767, 4); one(0, 2043, 5); one(0, 2047, 1);     // short, page and bundle edges
        one(0, 2046, 5); one(0, 2048, 1); one(0, 2303, 4); one(0, 2559, 5); one(0, 4094, 4); one(0, 8959, 5); one(0, 8192, 1);                            // long, the first one crosses 2048
        for (int s : {1, 2, 3}) { one(s, 2047, 4); one(s, 4607, 5); } one(1, 6100, 1); one(2, 2559, 1); one(3, 5119, 1);                                  // equal scores
        one(0, 8953, 7); one(5, 2043, 7); one(1, 5115, 7);                                                                                                // 7 rows: long, across 2048, equal scores
    }
    if (part & 2) {
        many("2 lanes, 5 rows", {{0, 0, 4, 8000}, {4, 0, 1, 299}});
        many("4 lanes, 16 rows", {{0, 0, 4, 8190}, {1, 0, 4, 5118}, {5, 0, 4, 2045}, {6, 0, 4, 511}});
        many("8 lanes, 8 rows", {{7, 0, 1, 4607}, {6, 0, 1, 512}, {5, 0, 1, 2048}, {4, 0, 1, 255}, {3, 0, 1, 5100}, {2, 0, 1, 4999}, {1, 0, 1, 6143}, {0, 0, 1, 8959}});
        many("8 lanes, 32 rows", {{0, 0, 4, 8701}, {1, 0, 4, 6141}, {2, 0, 4, 4863}, {3, 0, 4, 4350}, {4, 0, 4, 254}, {5, 0, 4, 2046}, {6, 0, 4, 509}, {7, 0, 4, 2302}});
        many("5 lanes, uneven rows", {{5, 0, 6, 2300}, {0, 0, 1, 4095}, {2, 0, 3, 3000}, {7, 0, 5, 3583}, {6, 0, 2, 0}});
        many("lanes of 7 rows", {{0, 0, 7, 8700}, {7, 0, 7, 4603}, {5, 0, 1, 2555}});
        many("short lanes only", {{4, 0, 3, 250}, {6, 0, 4, 100}, {5, 0, 4, 2044}});
        many("padded graph", {{0, 0, 2, 7000}, {5, 0, 3, 2047}}, 3, 2);
        many("1 lane, 32 rows", {{0, 0, 32, 8950}});
    }
    return c;
}

static void layer_rank(int rank, RdmaMesh& m, const Wires& w, const std::string& label, int part, bool open) {
    Bench t; t.label = label; t.open = open; if (!t.start(rank, m, w, set_up(16384))) return;
    t.fill(SLOTS, 64); int i = 0; const int last = t.su.cfg.n_smqa_total_layers() - 1;
    for (auto& c : cases(part)) { t.layer = i++ & 1 ? last : 0; t.run(c); }
    t.report(); t.stop();
}

// Two layers in one graph. The replay changes lengths, slots and row counts in the device batch, as the fused graphs do.
static void graph_rank(int rank, RdmaMesh& m, const Wires& w) {
    Bench t; t.label = "graph"; t.open = true; if (!t.start(rank, m, w, set_up(16384))) return;
    t.fill(SLOTS, 64); const int last = t.su.cfg.n_smqa_total_layers() - 1; cudaStream_t s = t.b.s();
    std::vector<std::vector<Case>> shapes = {
        {{"graph 1 lane long", {{0, 0, 4, 8190}}}, {"replay, crosses 2048", {{5, 0, 4, 2046}}}, {"replay, fewer rows, ties", {{1, 0, 2, 5119}}, 2, 0}},
        {{"graph 3 lanes long", {{7, 0, 4, 4606}, {6, 0, 4, 508}, {3, 0, 4, 5000}}}, {"replay, 2 lanes", {{2, 0, 4, 2700}, {0, 0, 3, 8958}}, 5, 1}},
        {{"graph 2 lanes short", {{4, 0, 1, 298}, {6, 0, 1, 512}}}, {"replay short", {{0, 0, 1, 2047}, {5, 0, 1, 0}}}}};
    const bool owned = af(AF_KV_OWNER_WRITES);
    if (owned) {
        // Three lanes share a dump offset. Cross the page in opposite
        // directions on replay, in both the K-only and Q+K index kernels.
        shapes.push_back({{"aligned short", {{0,0,3,255}, {1,0,3,767}, {2,0,3,1279}}},
                          {"flip owners short", {{0,0,3,511}, {1,0,3,1023}, {2,0,3,1535}}}});
        shapes.push_back({{"aligned long", {{0,0,3,2303}, {1,0,3,2815}, {2,0,3,3327}}},
                          {"flip owners long", {{0,0,3,2559}, {1,0,3,3071}, {2,0,3,3583}}}});
    }
    size_t changed = 0;
    auto dump = [&](bool poison) {
        const auto& d = t.b.e->kvs_.dev;
        auto page = [&](uint8_t* base, size_t bytes) {
            uint8_t* p = base + d.capacity * bytes;
            if (poison) { CK(cudaMemsetAsync(p, 0xFF, bytes, s)); }
            else for (uint8_t x : Bench::host<uint8_t>(p, bytes)) changed += x != 0xFF;
        };
        for (int l : {0, last}) { page(d.kv_layer(l), KV_PAGE_BYTES); page(d.idx_layer(l), INDEXER_PAGE_BYTES); }
    };
    for (auto& sh : shapes) {
        cudaGraph_t g; cudaGraphExec_t x; bool first = true; int T0 = 0; bool lng0 = false;
        for (auto& c : sh) {
            int T; SmqaLaneBatch b; t.put_b(c, T, b);
            if (first) {
                T0 = T; lng0 = Bench::is_long(c); CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed)); t.emit_b(b, T, lng0, {0, last}); CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&x, g, 0));
            } else if (T != T0 || Bench::is_long(c) != lng0) { std::fprintf(g_out, "  the replay has another shape\n"); failed(); }
            t.inputs(c, T);
            for (int l : {0, last}) { t.layer = l; t.run_a(c); }              // scratch keeps the results of the last layer
            t.sync();
            if (owned) dump(true);
            rdma_graph_launch(m.dev(), "decode graph", x, s); t.verify(c); first = false;
            if (owned) dump(false);
        }
        CK(cudaGraphExecDestroy(x)); CK(cudaGraphDestroy(g));
    }
    if (owned) check(rank, "all bytes of both K/V and index dump pages stayed poisoned", changed);
    t.report(); t.stop();
}

// Between two decode steps a slot goes away and comes back: with new rows on pages that others have used before, or as a fork of another
// slot. Everything is queued behind the running step without waiting for it. Both ranks draw the same numbers.
static void life_rank(int rank, RdmaMesh& m, const Wires& w) {
    Bench t; t.label = "life"; t.open = true; SetUp su = set_up(8192); su.rt.max_slots = 5; if (!t.start(rank, m, w, su)) return;
    t.fill({{RANDOM, 5000}, {FEW, 3300}, {RANDOM, 700}, {RANDOM, 2045}, {SPARSE, 2561}}, 16);
    const int S = 5, last = su.cfg.n_smqa_total_layers() - 1, steps = getenv("EMU_KVQ_LIFE") ? atoi(getenv("EMU_KVQ_LIFE")) : 14;
    std::mt19937 g(77); auto pick = [&](int n) { return (int)(g() % (uint32_t)n); }; int forks = 0, fresh = 0, copies = 0, shared = 0; long long bad_ref = 0;
    for (int it = 0; it < steps; ++it) {
        const int gone = pick(S); Case c; c.name = "step " + std::to_string(it);
        for (int s = 0; s < S; ++s) if (s != gone && (pick(4) || (c.ln.empty() && s >= S - 2))) c.ln.push_back({s, 0, 1 + pick(5), t.len[s]});
        for (Rank* k : {&t.a, &t.b}) for (auto& n : c.ln) take_pages(*k, n.slot_id, n.start_pos + n.rows);
        int T; SmqaLaneBatch x; t.put_b(c, T, x); t.inputs(c, T); const int l1 = it & 1 ? last : 0, l0 = last - l1;
        for (int l : {l0, l1}) { t.layer = l; t.run_a(c); }                    // the layer that runs last is looked at
        t.sync(); t.emit_b(x, T, Bench::is_long(c), {l0, l1});
        std::vector<int> now = t.len; for (auto& n : c.ln) now[n.slot_id] = n.start_pos + 1 + pick(n.rows);          // some drafts are accepted
        const int from = pick(3) ? (gone + 1 + pick(S - 1)) % S : -1, cut = from < 0 ? 0 : (pick(2) ? now[from] : 1 + pick(now[from])), n_new = 1 + pick(3000);
        for (Rank* k : {&t.a, &t.b}) {
            auto& e = *k->e; auto& p = e.kv_pool_; p.release_slot(gone); e.slots_[gone].reset(k->s());
            if (from >= 0) {                                                   // as the scheduler does with a stored prefix
                for (int i = 0; i < (cut + p.page_tokens() - 1) / p.page_tokens(); ++i) { const uint32_t q = p.slot_pages[from][i]; p.inc_ref(q); p.slot_pages[gone].push_back(q); }
                const uint32_t q = p.slot_pages[gone].back(); e.cow_slot_last_page_if_shared(gone, cut, k->s()); e.tp_sync_slot_table(gone, 0, k->s());
                if (k == &t.b) { copies += p.slot_pages[gone].back() != q; shared += (int)p.slot_pages[gone].size() - 1; }
            } else take_pages(*k, gone, n_new);
        }
        t.verify(c); t.len = now;                                              // waits here
        if (from >= 0) { ++forks; t.len[gone] = cut; t.kind[gone] = t.kind[from]; } else { ++fresh; t.len[gone] = n_new; t.kind[gone] = pick(3); t.write_all(gone, n_new); }
        for (Rank* k : {&t.a, &t.b}) bad_ref += !k->e->kv_pool_.verify_invariants();
    }
    t.report(); check(rank, "life: page counts of both pools", bad_ref);
    if (rank == 0) std::fprintf(g_out, "  %d forks (%d bundles shared, %d copies on write), %d new sequences\n", forks, shared, copies, fresh);
    t.stop();
}

// Capture both layouts and change the *device* lengths between replays.
// Every capture finishes an overlapping all-reduce before its two messages.
// Only the first message may change size. Its posted length is visible in
// the same host-mapped doorbell that the proxy consumes.
static void bulk_rank(int rank, RdmaMesh& m, const Wires& w) {
    // Reject a mismatched wire version on the previously agreed mesh.
    // Keep the socket open for the reference engine.
    int fd[2] = {-1, -1};
    if ((fd[rank] = dup(w.fd[0][rank])) < 0) std::exit(2);
    Rank incompatible;
    if (!af_set(AfKnob::AF_KV_BULK_PREFIX, rank)) std::exit(2);
    check(rank, "refuse a mixed bulk prefix setting", incompatible.start(rank, m, fd, set_up(8192)));
    incompatible.stop();
    setenv("AF_KV_BULK_PREFIX", "1", 1);
    Bench t; t.label = "bulk prefix"; t.open = true;
    if (!t.start(rank, m, w, set_up(8192))) return;
    for (Rank* k : {&t.a, &t.b}) af_strict_prepare(k->s(), t.su.cfg.moe_latent_dim);
    t.fill({{RANDOM, 4352}, {FEW, 3920}, {ZERO, 2210}, {SPARSE, 600}}, 64);
    t.sync();
    auto& ch = m.dev();
    cudaStream_t st = t.b.s();
    size_t bad = 0, matched = 0, bytes[2]{};
    std::vector<std::vector<Case>> shapes = {
        {{"one full", {{0,0,1,4200}}}, {"one boundary", {{2,0,1,2048}}}},
        {{"rail boundary", {{0,0,2,2047}}}, {"two full", {{0,0,2,4096}}}},
        {{"mixed", {{0,0,4,4096}, {1,0,2,2800}, {2,0,2,2046}, {3,0,1,300}}, 3},
         {"fewer live", {{2,0,4,2045}, {1,0,1,2310}}, 7, 2},
         {"dirty ring", {{0,0,4,4097}, {1,0,4,3880}, {2,0,4,2177}}, 0, 1},
         {"short tails", {{1,0,1,2048}, {3,0,4,275}}, 7, 2}},
        {{"all short", {{2,0,4,2030}, {3,0,2,287}}},
         {"short replay", {{3,0,3,0}}, 3, 1}}};
    for (auto& shape : shapes) {
        int rows;
        SmqaLaneBatch first;
        t.put_b(shape.front(), rows, first);
        const bool lng = Bench::is_long(shape.front());
        cudaGraphExec_t exec[2]{};
        for (int mode : {0, 1}) {
            if (!af_set(AfKnob::AF_KV_BULK_PREFIX, mode)) std::exit(2);
            cudaGraph_t g{};
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            t.emit_b(first, rows, lng, {t.layer});
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&exec[mode], g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));
        }
        for (auto& c : shape) {
            int n; SmqaLaneBatch current;
            t.put_b(c, n, current);
            if (n != rows || current.num_lanes != first.num_lanes ||
                current.max_rows > first.max_rows || Bench::is_long(c) != lng) std::exit(2);
            t.inputs(c, n); t.run_a(c); t.sync();
            std::vector<uint16_t> out;
            std::vector<int32_t> count, selected;
            const auto before = Bench::host<unsigned long long>(ch.seq, 1)[0];
            for (int mode : {0, 1}) {
                rdma_graph_launch(ch, "bulk replay", exec[mode], st);
                t.verify(c);
                const auto seq = Bench::host<unsigned long long>(ch.seq, 1)[0];
                bad += seq != before + (mode + 1)*3;
                const auto* door = ch.post[(seq - 1) % RDMA_SLOTS];
                const auto* states = ch.post[seq % RDMA_SLOTS];
                bad += door->seq != seq - 1 || states->seq != seq || states->nbytes != kvs_qp_bytes_2(n);
                const bool bulk = mode && kvs_bulk_eligible(n, lng, ch.num_rails, ch.dual_rail_bytes);
                auto& q = t.b.e->kvs_.qp;
                const auto kr = Bench::host<KvsRows>(q.rows, 1);
                int units = 0;
                for (int i = 0; i < n; ++i) {
                    const int len = kr[0].len[i];
                    if (len > 2048) {
                        const int live = std::min(2048, std::max(kvs_n_local(len, 0), kvs_n_local(len, 1)));
                        units += (live + 15)/16;
                    }
                    if (bulk) bad += kr[0].ordinal_end[i] != units;
                }
                const size_t want = bulk ? 64 + 8192*n + 64*units : kvs_qp_bytes_1(n, lng);
                bytes[mode] += door->nbytes;
                bad += door->nbytes != want;
                const auto got = Bench::host<uint16_t>(t.b.e->scratch_.smqa_attn_out, size_t(n)*4096);
                const auto sizes = Bench::host<int32_t>(q.n_sel, n);
                const auto keys = Bench::host<int32_t>(q.sel, size_t(n)*2048);
                if (!mode) { out = got; count = sizes; selected = keys; }
                else for (int i = 0; i < n; ++i) if (kr[0].len[i] > 0) {
                    bad += std::memcmp(&out[i*4096], &got[i*4096], 8192) != 0;
                    matched += 4096;
                    if (kr[0].len[i] <= 2048) continue;
                    bad += sizes[i] != count[i] || sizes[i] < 0 || sizes[i] > 2048;
                    for (int j = 0; j < std::min(2048, sizes[i]); ++j)
                        bad += keys[i*2048+j] != selected[i*2048+j];
                }
                meet();
            }
        }
        for (auto e : exec) CK(cudaGraphExecDestroy(e));
    }
    if (rank == 0) std::fprintf(g_out, "    bulk compared %zu BF16 elements, message one %zu -> %zu bytes per rank\n",
                                matched, bytes[0], bytes[1]);
    check(rank, "bulk ordered lists, exact outputs, doorbells and rail thresholds", bad + (bytes[0] <= bytes[1]));
    t.report(); t.stop();
}

static void strict_rank(int rank, RdmaMesh& m, const Wires& w, bool on) {
    Bench t; t.label = on ? "strict" : "not strict"; if (!t.start(rank, m, w, set_up(16384))) return;
    for (Rank* k : {&t.a, &t.b}) af_strict_prepare(k->s(), t.su.cfg.moe_latent_dim);
    t.fill(SLOTS, 64); long long moved = 0; uint32_t lists = 0;
    std::vector<Case> cs = {{"3 lanes", {{0, 0, 4, 8190}, {1, 0, 4, 6100}, {5, 0, 3, 2047}}}, {"equal scores", {{2, 0, 2, 4607}, {3, 0, 3, 5100}, {1, 0, 1, 4095}}}, {"1 lane", {{0, 0, 5, 8959}}}};
    for (auto& c : cs) {
        t.run(c); auto& q = t.b.e->kvs_.qp; auto* o = t.b.e->scratch_.smqa_attn_out; int T; SmqaLaneBatch x; t.put_b(c, T, x);
        const auto out = Bench::host<uint8_t>(o, (size_t)T * 8192); const auto sel = Bench::host<int32_t>(q.sel, (size_t)T * 2048), n = Bench::host<int32_t>(q.n_sel, T); const auto kr = Bench::host<KvsRows>(q.rows, 1); const uint32_t l0 = af_strict_stats().lists;
        for (int again = 0; again < 3; ++again) {
            t.emit_b(x, T, true, {t.layer}); t.sync();
            const auto out2 = Bench::host<uint8_t>(o, out.size()); const auto sel2 = Bench::host<int32_t>(q.sel, sel.size()), n2 = Bench::host<int32_t>(q.n_sel, T);
            for (size_t i = 0; i < out.size(); ++i) moved += out[i] != out2[i];
            for (int r = 0; r < T; ++r) if (kr[0].local.rows[r]) { moved += n[r] != n2[r]; for (int i = 0; i < n[r]; ++i) moved += sel[(size_t)r * 2048 + i] != sel2[(size_t)r * 2048 + i]; }
        }
        lists += af_strict_stats().lists - l0; meet();
    }
    const AfStrictStats st = af_strict_stats(); t.report();
    if (on) { check(rank, "strict: the same step gives the same bytes", moved); check(rank, "strict: every list was a correct top 2048", st.wrong); check(rank, "strict: lists were put in order", lists == 0); }
    else std::fprintf(g_out, "  rank %d: %lld bytes and list entries differ between runs without AF_STRICT_SUMS\n", rank, moved);
    t.stop();
}

static void eager_rank(int rank, RdmaMesh& m, const Wires& w) {
    Bench t; t.label = "eager"; if (!t.start(rank, m, w, set_up(16384))) return;
    t.fill(SLOTS, 128); constexpr int D = 256;
    std::mt19937 g(100 + rank), gs(55); SparseMqaLayerWeights W;
    {   // the queries and wo differ per rank, K, V and the index do not
        std::normal_distribution<float> n(0, 0.06f); const int N = 4096 + 512; std::vector<__nv_bfloat16> h((size_t)N * D); for (int i = 0; i < N * D; ++i) h[i] = __float2bfloat16(n(i < 4096 * D ? g : gs));
        W.wqkv.N = N; W.wqkv.K = D; W.wqkv.mode = WeightQuantMode::BF16; auto* p = dev<__nv_bfloat16>(h.size()); CK(cudaMemcpy(p, h.data(), h.size() * 2, cudaMemcpyHostToDevice)); W.wqkv.data = p;
    }
    W.wo = bf16_weight(D, 4096, 0.02f, g); W.idx_wk_wproj = bf16_weight(136, D, 0.06f, gs); W.idx_wq_b = fitq_weight(1024, D, gs);
    W.idx_q_norm_w = norm_vec(D, 1, 0.1f, gs); W.idx_q_norm_b = norm_vec(D, 0, 0.1f, gs); W.idx_k_norm_w = norm_vec(128, 1, 0.1f, gs); W.idx_k_norm_b = norm_vec(128, 0, 0.1f, gs);
    auto* x = dev<__nv_bfloat16>((size_t)128 * D); auto* y = dev<__nv_bfloat16>((size_t)128 * D);
    std::vector<Case> cs = {{"eager 1 lane", {{0, 0, 3, 8958}}}, {"eager 1 short lane", {{4, 0, 2, 255}}}, {"eager 4 lanes", {{7, 0, 4, 4607}, {0, 0, 1, 2560}, {6, 0, 2, 511}, {5, 0, 3, 2047}}}, {"eager prompt tail", {{5, 0, 32, 2040}}}, {"eager 40 rows, history gather", {{0, 0, 20, 4090}, {5, 0, 20, 2300}}}};
    for (auto& c : cs) {
        int T; t.batch(t.a, c, T); std::vector<uint32_t> tags(T); for (int i = 0; i < T; ++i) tags[i] = t.salt * 64 + i; ++t.salt;
        CK(cudaMemcpyAsync(t.b.d_tags, tags.data(), T * 4, cudaMemcpyHostToDevice, t.b.s())); gen_rows<<<T, 64, 0, t.b.s()>>>(x, D, t.b.d_tags, T, 5000); CK(cudaStreamSynchronize(t.b.s()));
        const uint64_t g0 = t.b.e->kvs_.gathers;
        const bool tail = c.name.find("tail") != std::string::npos;
        for (Rank* k : {&t.a, &t.b}) {
            if (tail) k->e->run_sparse_mqa_layer(W, t.layer, x, T, c.ln[0].start_pos, y, c.ln[0].slot_id, true);
            else      k->e->run_sparse_mqa_layer_lanes(W, t.layer, x, c.ln.data(), (int)c.ln.size(), T, y, true);
            t.sync();
        }
        const bool gathered = t.b.e->kvs_.gathers != g0; check(rank, c.name + ": " + (T > 32 ? "gathers" : "does not gather"), gathered != (T > 32));
        if (T <= 32) t.verify(c, true);
        else { t.sync(); cmp_bytes<<<64, 256, 0, t.b.s()>>>((const uint8_t*)t.a.e->scratch_.smqa_attn_out, (const uint8_t*)t.b.e->scratch_.smqa_attn_out, (size_t)T * 8192, t.b.d_bad); check(rank, c.name + ": equal bytes", t.b.take_bad().first); }
    }
    t.report();
    for (void* p : {(void*)x, (void*)y, W.wqkv.data, W.wo.data, W.idx_wk_wproj.data, W.idx_wq_b.data, (void*)W.idx_wq_b.fitq_s_row, (void*)W.idx_wq_b.fitq_sign_in, (void*)W.idx_wq_b.fitq_sign_out, (void*)W.idx_q_norm_w, (void*)W.idx_q_norm_b, (void*)W.idx_k_norm_w, (void*)W.idx_k_norm_b}) cudaFree(p);
    t.stop();
}

// Repeat a 16,384-token prefix (64 pages, 32 split bundles) in each page table.
// Both engines see the same keys, including many ties, without a full-sized pool.
static void far_rank(int rank, RdmaMesh& m, const Wires& w, int tokens, bool boundary = false) {
    const int context = boundary ? tokens : tokens + 512;
    Bench t; t.label = boundary ? "boundary" : "far";
    SetUp su = set_up(context); su.pages = 192; su.gather_tokens = 1024;
    if (!t.start(rank, m, w, su)) return;
    // Compare the wire layouts with the same list order. Without strict sums,
    // two runs of even the fixed layout can visit the selected keys in a different order.
    if (boundary) for (Rank* k : {&t.a, &t.b}) af_strict_prepare(k->s(), t.su.cfg.moe_latent_dim);
    t.fill({{RANDOM, 16384}, {RANDOM, 16384}}, 0);
    for (Rank* k : {&t.a, &t.b}) for (int s = 0; s < 2; ++s) {
        auto& sp = k->e->kv_pool_.slot_pages[s]; const size_t base = sp.size(), want = k == &t.a ? kvs_pages(context) : kvs_bundles(context);
        for (size_t p = base; p < want; ++p) sp.push_back(sp[p % base]);
        k->e->kv_pool_.sync_slot_table(s, 0, k->s()); CK(cudaStreamSynchronize(k->s()));
    }
    if (boundary) {
        // Four rows keep both layouts on two rails at the standard cutoff.
        // Only the first row needs a list, with all 2048 ordinals.
        Case last{"last position and three short rows", {{0, 0, 1, tokens - 1}, {1, 0, 3, 1500}}};
        int n; SmqaLaneBatch batch;
        t.put_b(last, n, batch); t.inputs(last, n); t.run_a(last); t.sync();
        const auto initial = af_strict_stats();
        const auto& ch = m.dev();
        const auto& q = t.b.e->kvs_.qp;
        std::vector<uint16_t> output;
        std::vector<int32_t> selected;
        const int saved = af(AF_KV_BULK_PREFIX);
        const auto before = Bench::host<unsigned long long>(ch.seq, 1)[0];
        for (int mode : {0, 1}) {
            if (!af_set(AfKnob::AF_KV_BULK_PREFIX, mode)) std::exit(2);
            t.emit_b(batch, n, true, {t.layer}); t.verify(last);
            const auto seq = Bench::host<unsigned long long>(ch.seq, 1)[0];
            const bool compact = mode && kvs_bulk_eligible(n, true, ch.num_rails, ch.dual_rail_bytes);
            const uint32_t want = 64 + 4 * 8192 + (compact ? 1 : 4) * 8192;
            int bad = n != 4 || seq != before + (mode + 1) * 2;
            if (!bad) {
                const auto* door = ch.post[(seq - 1) % RDMA_SLOTS];
                const auto* state = ch.post[seq % RDMA_SLOTS];
                bad += door->seq != seq - 1 || state->seq != seq ||
                       door->nbytes != want || state->nbytes != 64 + 4 * 16512;
                if (!rank) std::fprintf(g_out, "    boundary %d positions, compact %d, messages %u and %u bytes per rank\n",
                                        tokens, int(compact), door->nbytes, state->nbytes);
            }
            const auto rows = Bench::host<KvsRows>(q.rows, 1);
            for (int i = 0; i < 4; ++i) {
                bad += rows[0].len[i] != (i == 0 ? tokens : 1500 + i);
                if (compact) bad += rows[0].ordinal_end[i] != 128;
            }
            const int count = Bench::host<int32_t>(q.n_sel, 1)[0];
            bad += count < 0 || count > 2048;
            check(rank, "last position lengths, ordinal boundaries and wire sizes", bad);
            auto got = Bench::host<uint16_t>(t.b.e->scratch_.smqa_attn_out, size_t(n) * 4096);
            std::vector<int32_t> keys;
            if (count > 0 && count <= 2048) keys = Bench::host<int32_t>(q.sel, count);
            if (!mode) { output = got; selected = keys; }
            else {
                check(rank, "identical boundary BF16 output", output != got);
                check(rank, "identical ordered selections", selected != keys);
            }
            meet();
        }
        const auto final = af_strict_stats();
        check(rank, "both boundary lists validated and ordered", final.wrong || final.lists - initial.lists != 2);
        if (!af_set(AfKnob::AF_KV_BULK_PREFIX, saved)) std::exit(2);
    } else {
        t.run({"far 1 row", {{0, 0, 1, tokens - 1}}}); t.run({"far 2 lanes", {{1, 0, 2, tokens - 257}, {0, 0, 1, tokens / 2}}});
    }
    t.report(); t.stop();
}

static void differ_rank(int rank, RdmaMesh& m, const Wires& w) {
    Bench t; t.label = "differ"; if (!t.start(rank, m, w, set_up(16384))) return;
    t.fill({{RANDOM, 3000}}, 64);
    // At 2064/2065 a one-token disagreement can add a whole line to
    // the compact payload. Both ranks must still reach the error check.
    const int start = af(AF_KV_BULK_PREFIX) ? 2063 : 2500;
    Case c{"rank 1 is one token ahead", {{0, 0, 2, start + rank}}}; int T; SmqaLaneBatch x; t.put_b(c, T, x); t.inputs(c, T); t.emit_b(x, T, true, {0}); t.sync();
    const uint32_t* e = t.b.e->kvs_.dev.h_err; check(rank, "different rows are reported on both ranks", e[0] != KVS_ERR_PEER_ROWS);
    t.stop();
}

int main(int argc, char** argv) {
    std::vector<std::string> sel(argv + 1, argv + argc); if (sel.empty()) sel = {"differ", "layer", "graph", "life", "strict", "eager", "far"};
    g_fail = static_cast<int*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    g_sh = static_cast<Shared*>(mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    pthread_barrierattr_t at; pthread_barrierattr_init(&at); pthread_barrierattr_setpshared(&at, PTHREAD_PROCESS_SHARED); pthread_barrier_init(&g_sh->bar, &at, 2);
    std::fflush(stdout); g_out = fdopen(dup(1), "w"); const int nul = open("/dev/null", O_WRONLY); if (!getenv("EMU_KVS_VERBOSE")) dup2(nul, 1);
    const char* f = getenv("EMU_KVQ_FAR"); const int far = f ? atoi(f) : 300000; const char* only = getenv("EMU_KVQ_PART"); const int parts = only ? atoi(only) : 3;
    if (af_load_env()) std::exit(1);
    const char* requested_bulk = af(AF_KV_BULK_PREFIX) ? "1" : "0";
    for (auto& s : sel) {
        const int boundary = s == "context" ? 1048576 : s == "limit" ? 4194304 : 0;
        // The rail and bulk subtests force the option on in the parent process.
        setenv("AF_KV_BULK_PREFIX", requested_bulk, 1);
        std::fprintf(g_out, "%s\n", s.c_str()); std::fflush(g_out);
        const int pages = boundary ? kvs_pages(boundary) : s == "far" ? 2 * ((far + 512) / 512 + 1) : 192;
        setenv("NC_KV_POOL_PAGES", std::to_string(pages).c_str(), 1);
        auto go = [&](std::initializer_list<std::pair<const char*, const char*>> kv, const std::function<void(int, RdmaMesh&, const Wires&)>& fn) { knobs({{"AF_KV_SPLIT_DECODE", "1"}}); for (auto& p : kv) setenv(p.first, p.second, 1); if (af_load_env()) std::exit(1); two_ranks(fn); };
        if (s == "layer") {
            if (parts & 1) go({{"AF_KV_SPLIT_CHECK", "1"}}, [&](int r, RdmaMesh& m, const Wires& w) { layer_rank(r, m, w, "one lane", 1, true); });
            if (parts & 2) go({}, [&](int r, RdmaMesh& m, const Wires& w) { layer_rank(r, m, w, "lanes", 2, true); });
            if (parts & 4) go({{"AF_DSA_WIDE8", "1"}, {"AF_DSA_SHARED8", "1"}}, [&](int r, RdmaMesh& m, const Wires& w) { layer_rank(r, m, w, "wide scorer", 3, false); });
        } else if (s == "rail") {
            knobs({{"AF_KV_SPLIT_DECODE", "1"}, {"AF_KV_BULK_PREFIX", "1"}});
            two_ranks({}, true);
        } else if (s == "bulk")   go({{"AF_STRICT_SUMS", "1"}, {"AF_KV_BULK_PREFIX", "1"}}, bulk_rank);
        else if (s == "graph")    go({}, graph_rank);
        else if (s == "life")     go({{"AF_KV_SPLIT_CHECK", "1"}}, life_rank);
        else if (s == "strict") {
            std::map<std::string, std::string> was; for (const char* k : {"EMU_CTA_ORDER", "EMU_THREAD_ORDER"}) { was[k] = getenv(k) ? getenv(k) : "fwd"; setenv(k, "rand", 1); }
            for (const char* on : {"0", "1"}) go({{"AF_STRICT_SUMS", on}}, [&](int r, RdmaMesh& m, const Wires& w) { strict_rank(r, m, w, *on == '1'); });
            for (auto& k : was) setenv(k.first.c_str(), k.second.c_str(), 1);
        }
        else if (s == "eager")    go({{"AF_KV_SPLIT_CHECK", "1"}}, eager_rank);
        else if (s == "far")      go({}, [&](int r, RdmaMesh& m, const Wires& w) { far_rank(r, m, w, far); });
        else if (boundary)        go({{"AF_STRICT_SUMS", "1"}, {"AF_KV_BULK_PREFIX", "1"}}, [&](int r, RdmaMesh& m, const Wires& w) { far_rank(r, m, w, boundary, true); });
        else if (s == "differ")   go({}, differ_rank);
        else { std::fprintf(g_out, "unknown test\n"); return 2; }
    }
    std::fprintf(g_out, "\n=== %s (%d failures) ===\n", *g_fail ? "FAILED" : "ALL PASSED", *g_fail); std::fflush(g_out);
    return *g_fail ? 1 : 0;
}
