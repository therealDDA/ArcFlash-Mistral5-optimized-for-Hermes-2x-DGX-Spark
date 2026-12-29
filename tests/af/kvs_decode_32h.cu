// Standalone 2-rank gpuemu bit-exactness, race, and stream-order verification for AF_KVS_DECODE_32H (bits 1, 2, 4, and 7 vs 0).
//
//   tools/gpuemu/run.sh -t tests/af/kvs_decode_32h.cu
//   EMU_RACE=2 tools/gpuemu/run.sh -t tests/af/kvs_decode_32h.cu -- --quick
//   EMU_ORDER=1 tools/gpuemu/run.sh -t tests/af/kvs_decode_32h.cu
//
// Tests R in {1, 4, 12, 16, 20} across short-ctx (V = 1200) and long-ctx (V = 4096) on two emulated ranks with split paged KV:
//   - Bit 1: af_kvs_attn_32h_kernel single-pass 32-head split-KV Flash Decode (2 CTAs/SM)
//   - Bit 2: fused af_kvs_merge_ex_kernel -> smqa.wo FITQ2 A8 rotation, dynamic block-128 INT8 quant, and exact 16-warp row sum
//   - Bit 4: RdmaPfPlan (+16 prefetch CTAs, blockIdx.x >= R) in af_kvs_select_pf_kernel and af_kvs_merge_ex_kernel
//   - Bit 7: all three enabled together (eager and inside a captured CUDA graph), with concurrent moe_stream_ RDMA collective
#include "kvs_ranks.cuh"
#include "af_kvs_decode.cuh"
#include "af_rdma_order.h"

#include <pthread.h>

extern "C" __attribute__((weak)) unsigned long long gpuemu_schedule();

namespace {

struct SharedBar {
    pthread_barrier_t bar;
};
static SharedBar* g_bar = nullptr;
static void meet() { pthread_barrier_wait(&g_bar->bar); }

struct ShapeCase {
    std::string           name;
    int                   R;
    bool                  long_ctx;
    std::vector<SpecLane> lanes;
};

struct Snapshot {
    std::vector<uint16_t> attn_out;   // [R, 4096] BF16 raw bits
    std::vector<uint32_t> a8_q;       // [R, 1024] packed s8x4
    std::vector<uint32_t> a8_sc;      // [R, 32]   FP32 raw bits
    std::vector<uint32_t> a8_sum;     // [R]       FP32 raw bits
    std::vector<uint16_t> wo_out;     // [R, D]    BF16 raw bits
    std::vector<uint16_t> ar_out;     // [AR]      concurrent moe_stream_ collective output
    unsigned long long    sched = 0;
};

template <class T>
static std::vector<T> copy_host(const void* dev_ptr, size_t count, cudaStream_t s) {
    std::vector<T> out(count);
    CK(cudaMemcpyAsync(out.data(), dev_ptr, count * sizeof(T), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    return out;
}

template <class T>
static long long count_diffs(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return static_cast<long long>(std::max(a.size(), b.size()));
    long long d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += (a[i] != b[i]);
    return d;
}

static std::vector<ShapeCase> build_cases(bool quick) {
    std::vector<ShapeCase> cs;
    // Short-ctx (V = 1200) and Long-ctx (V = 4096) across R = 1, 4, 12, 16, 20.
    // Multi-lane cases offset each lane by 8 tokens so lanes have distinct lengths and distinct dump-page row offsets under EMU_RACE=2.
    for (int V : {1200, 4096}) {
        const bool lng = V > KVS_TOPK;
        const std::string tag = lng ? "long_V4096" : "short_V1200";
        // R = 1 (B = 1, NS_ONE_LANE = 6)
        cs.push_back({tag + "_R1_1lane", 1, lng, {{0, 0, 1, V - 1}}});
        // R = 4 (both 1-lane speculative verify NS=6 and 4-lane NS=4)
        cs.push_back({tag + "_R4_1lane", 4, lng, {{0, 0, 4, V - 4}}});
        if (!quick) {
            cs.push_back({tag + "_R4_4lanes", 4, lng,
                          {{0, 0, 1, V - 1}, {1, 0, 1, V - 9}, {2, 0, 1, V - 17}, {3, 0, 1, V - 25}}});
        }
        // R = 12 (3 lanes x 4 rows)
        cs.push_back({tag + "_R12_3lanes", 12, lng,
                      {{0, 0, 4, V - 4}, {1, 0, 4, V - 12}, {2, 0, 4, V - 20}}});
        // R = 16 (4 lanes x 4 rows)
        cs.push_back({tag + "_R16_4lanes", 16, lng,
                      {{0, 0, 4, V - 4}, {1, 0, 4, V - 12}, {2, 0, 4, V - 20}, {3, 0, 4, V - 28}}});
        // R = 20 (5 lanes x 4 rows, M > 16 decode tile regime)
        cs.push_back({tag + "_R20_5lanes", 20, lng,
                      {{0, 0, 4, V - 4}, {1, 0, 4, V - 12}, {2, 0, 4, V - 20}, {3, 0, 4, V - 28}, {4, 0, 4, V - 36}}});
    }
    return cs;
}

static void run_rank(int rank, RdmaMesh& mesh, const Wires& w, bool quick) {
    constexpr int D = 256;
    constexpr size_t AR_ELEMS = 8192;

    SetUp su;
    su.cfg = small_flash(D, "M**");
    su.rt.max_seq_len = 8192;
    su.rt.max_slots = 6;
    su.rt.max_batch_tokens = 256;
    su.pages = 192;
    su.scratchpads = true;

    Rank rk;
    if (!rk.start(rank, mesh, w.fd[0], su) || !rk.e->kvs_.on || rk.e->kvs_.qp.block == nullptr) {
        check(rank, "engine start with AF_KV_SPLIT=2", 1);
        return;
    }
    auto& e  = *rk.e;
    auto& sc = e.scratch_;
    const cudaStream_t s = rk.s();

    // Poison unused pool pages with NaN so out-of-range page reads fail immediately.
    {
        auto& p = e.kv_pool_;
        const size_t n = static_cast<size_t>(p.num_layers) * p.layer_pages();
        CK(cudaMemsetAsync(p.kv_base, 0xFF, n * KV_PAGE_BYTES, s));
        CK(cudaMemsetAsync(p.idx_base, 0xFF, n * INDEXER_PAGE_BYTES, s));
    }
    e.tp_.worker_fds_.clear();
    {
        std::mt19937 shuf(rank == 0 ? 17 : 29);
        std::shuffle(e.kv_pool_.free_list.begin(), e.kv_pool_.free_list.end(), shuf);
    }

    // Fill 5 slots up to 4200 tokens in chunks (256 under EMU_RACE so dump-page writes do not collide across blocks).
    const int step = std::getenv("EMU_RACE") ? 256 : 2048;
    for (int slot = 0; slot < 5; ++slot) take_pages(rk, slot, 4352);
    for (int slot = 0; slot < 5; ++slot) {
        for (int pos = 0; pos < 4160; pos += step) {
            const int n = std::min(step, 4160 - pos);
            std::vector<uint32_t> tags(n);
            for (int i = 0; i < n; ++i) tags[i] = static_cast<uint32_t>(slot * 100000 + pos + i + 1);
            rk.gen(tags.data(), n, 0);
            rk.write(rk.pool_view(0, slot), n, pos);
            CK(cudaStreamSynchronize(s));
        }
    }

    // Distinct per-rank FITQ2 FQ5 smqa.wo [N = 256, K = 4096] with rot_out = 128, plus FQ3P5 variant for code != FQ5 check.
    std::mt19937 wg(900 + rank);
    LinearWeight wo_fq5 = fitq_weight(D, KVS_HEADS * KVS_HEAD_DIM, wg);
    LinearWeight wo_fq3 = fitq_weight(D, KVS_HEADS * KVS_HEAD_DIM, wg);
    wo_fq3.fitq_code = FitqCode::FQ3P5;
    // Note: fitq_weight allocates FQ5-sized data (>= FQ3P5 28 words/tile), valid random bit stream for FQ3P5 decode too.

    SmqaLaneBatch* d_batch = dev<SmqaLaneBatch>(1);
    __nv_bfloat16* d_wo_out = dev<__nv_bfloat16>(32 * D);
    __nv_bfloat16* ar_in    = dev<__nv_bfloat16>(AR_ELEMS);
    __nv_bfloat16* ar_out   = dev<__nv_bfloat16>(AR_ELEMS);
    __nv_bfloat16* ar_ref   = dev<__nv_bfloat16>(AR_ELEMS);
    CK(cudaMemsetAsync(ar_in, 0x3C + rank, AR_ELEMS * sizeof(__nv_bfloat16), s));
    launch_rdma_allreduce_bf16(mesh.dev(), ar_in, ar_ref, AR_ELEMS, s);
    CK(cudaStreamSynchronize(s));
    const auto ar_want = copy_host<uint16_t>(ar_ref, AR_ELEMS, s);

    // Ensure FITQ2 stream workspace is initialized before any CUDA graph capture.
    uint32_t* ws_q = nullptr;
    float *ws_sc = nullptr, *ws_sum = nullptr, *ws_sum2 = nullptr;
    get_fitq_a8_buffers(s, ws_q, ws_sc, ws_sum, ws_sum2);

    long long diff_attn = 0, diff_q = 0, diff_sc = 0, diff_sum = 0, diff_wo = 0, diff_ar = 0;
    long long bad_flag = 0, bad_skip_store = 0, bad_sched = 0, bad_graph = 0, bad_fq3 = 0;
    uint32_t salt = 1;

    const auto cases = build_cases(quick);
    for (const auto& tc : cases) {
        const int R = tc.R;
        SmqaLaneBatch hb{};
        hb.num_lanes = static_cast<int>(tc.lanes.size());
        int row_cursor = 0;
        for (size_t l = 0; l < tc.lanes.size(); ++l) {
            const auto& ln = tc.lanes[l];
            const auto& sl = e.slots_[ln.slot_id];
            hb.row0[l]       = row_cursor;
            hb.rows[l]       = ln.rows;
            hb.start_pos[l]  = ln.start_pos;
            hb.kv_cache[l]   = sl.smqa_kv_cache;
            hb.idx_cache[l]  = sl.smqa_idx_cache;
            hb.page_table[l] = sl.smqa_page_table;
            hb.max_rows      = std::max(hb.max_rows, ln.rows);
            hb.kv_layer_stride_rows = sl.kv_layer_stride_rows;
            row_cursor += ln.rows;
        }
        hb.total_rows   = R;
        hb.score_stride = su.rt.max_seq_len & ~15;
        CK(cudaMemcpyAsync(d_batch, &hb, sizeof(hb), cudaMemcpyHostToDevice, s));

        // Deterministic inputs for this case; we reset the newly written KV/index slot tail before each mode so every mode sees
        // identical input tensors and cache state.
        std::vector<uint32_t> tags(R);
        for (int i = 0; i < R; ++i) tags[i] = salt * 128u + static_cast<uint32_t>(i);
        ++salt;
        CK(cudaMemcpyAsync(rk.d_tags, tags.data(), R * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
        gen_rows<<<R, 64, 0, s>>>(sc.smqa_qkv, 4608, rk.d_tags, R, 700 + rank);
        gen_rows<<<R, 64, 0, s>>>(rk.d_rows, 512, rk.d_tags, R, 800);
        CK(cudaMemcpy2DAsync(sc.smqa_qkv + 4096, 9216, rk.d_rows, 1024, 1024, R, cudaMemcpyDeviceToDevice, s));
        gen_rows<<<R, 64, 0, s>>>(sc.idx_q_raw, 1024, rk.d_tags, R, 801);
        gen_rows<<<R, 64, 0, s>>>(sc.idx_kw_raw, 136, rk.d_tags, R, 802);
        std::vector<__nv_bfloat16> kw(static_cast<size_t>(R) * 136);
        CK(cudaMemcpyAsync(kw.data(), sc.idx_kw_raw, kw.size() * 2, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        for (int t = 0; t < R; ++t) {
            for (int h = 128; h < 136; ++h) kw[t * 136 + h] = __float2bfloat16(0.25f + std::fabs(__bfloat162float(kw[t * 136 + h])));
        }
        CK(cudaMemcpyAsync(sc.idx_kw_raw, kw.data(), kw.size() * 2, cudaMemcpyHostToDevice, s));
        gen_rows<<<R, 64, 0, s>>>(sc.idx_k_norm, 128, rk.d_tags, R, 803);
        CK(cudaStreamSynchronize(s));

        auto run_mode = [&](int mode, const LinearWeight& wo, bool in_graph) -> Snapshot {
            meet();
            if (!af_set(AfKnob::AF_KVS_DECODE_32H, mode)) std::exit(2);
            const uint8_t pat = static_cast<uint8_t>(0xA0 + mode + (in_graph ? 8 : 0));
            CK(cudaMemsetAsync(sc.smqa_attn_out, pat, static_cast<size_t>(R) * 4096 * sizeof(__nv_bfloat16), s));
            CK(cudaMemsetAsync(ws_q, pat, static_cast<size_t>(R) * 1024 * sizeof(uint32_t), s));
            CK(cudaMemsetAsync(ws_sc, pat, static_cast<size_t>(R) * 32 * sizeof(float), s));
            CK(cudaMemsetAsync(ws_sum, pat, static_cast<size_t>(R) * sizeof(float), s));
            CK(cudaMemsetAsync(d_wo_out, pat, static_cast<size_t>(R) * D * sizeof(__nv_bfloat16), s));
            CK(cudaMemsetAsync(ar_out, 0, AR_ELEMS * sizeof(__nv_bfloat16), s));
            CK(cudaStreamSynchronize(s));
            meet();

            if (gpuemu_schedule) (void)gpuemu_schedule();
            bool wo_a8_done = false;
            auto emit_body = [&]() {
                e.kvs_qp_begin(d_batch, hb.num_lanes, R, tc.long_ctx);
                // Open concurrent RDMA collective on moe_stream_ as in Flash TP=2 shortcut overlap.
                CK(cudaEventRecord(e.dsa_local_ready_ev_, e.main_stream_));
                CK(cudaStreamWaitEvent(e.moe_stream_, e.dsa_local_ready_ev_, 0));
                launch_rdma_allreduce_bf16(mesh.dev(), ar_in, ar_out, AR_ELEMS, e.moe_stream_);
                CK(cudaEventRecord(e.dec_unpack_ev_, e.moe_stream_));
                e.kvs_.open_ev = e.dec_unpack_ev_;

                if (!e.kvs_qp_layer(0, d_batch, hb.num_lanes, hb.max_rows, R, tc.long_ctx, &wo, &wo_a8_done)) failed();
                if (wo_a8_done) {
                    launch_fitq_decode_prequant_bf16(wo, d_wo_out, R, false, e.main_stream_);
                } else {
                    launch_linear(e.lt_handle_, sc.smqa_attn_out, wo, d_wo_out,
                                  sc.w_dequant, sc.w_dequant_bytes, R, false, e.main_stream_);
                }
                CK(cudaEventRecord(e.dsa_ag_done_ev_, e.moe_stream_));
                CK(cudaStreamWaitEvent(e.main_stream_, e.dsa_ag_done_ev_, 0));
            };

            if (!in_graph) {
                emit_body();
            } else {
                cudaGraph_t g = nullptr;
                cudaGraphExec_t ge = nullptr;
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
                emit_body();
                CK(cudaStreamEndCapture(s, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                rdma_graph_launch(mesh.dev(), "kvs_decode_32h_graph", ge, s);
                CK(cudaStreamSynchronize(s));
                CK(cudaGraphExecDestroy(ge));
                CK(cudaGraphDestroy(g));
            }
            for (cudaStream_t q : {e.main_stream_, e.moe_stream_, e.rdma_stream_}) CK(cudaStreamSynchronize(q));

            const bool expect_a8 = (mode & KVS_DEC32H_WO_A8) != 0;
            bad_flag += (wo_a8_done != expect_a8);

            Snapshot sn;
            sn.sched    = (!in_graph && gpuemu_schedule) ? gpuemu_schedule() : 0;
            sn.attn_out = copy_host<uint16_t>(sc.smqa_attn_out, static_cast<size_t>(R) * 4096, s);
            sn.a8_q     = copy_host<uint32_t>(ws_q, static_cast<size_t>(R) * 1024, s);
            sn.a8_sc    = copy_host<uint32_t>(ws_sc, static_cast<size_t>(R) * 32, s);
            sn.a8_sum   = copy_host<uint32_t>(ws_sum, static_cast<size_t>(R), s);
            sn.wo_out   = copy_host<uint16_t>(d_wo_out, static_cast<size_t>(R) * D, s);
            sn.ar_out   = copy_host<uint16_t>(ar_out, AR_ELEMS, s);

            if (expect_a8) {
                const uint16_t want_pat = static_cast<uint16_t>(pat) | (static_cast<uint16_t>(pat) << 8);
                for (uint16_t v : sn.attn_out) bad_skip_store += (v != want_pat);
            }
            return sn;
        };

        const Snapshot base = run_mode(0, wo_fq5, false);
        diff_ar += count_diffs(base.ar_out, ar_want);

        for (int mode : {1, 2, 4, 7}) {
            const Snapshot cur = run_mode(mode, wo_fq5, false);
            if ((mode & KVS_DEC32H_WO_A8) == 0) {
                diff_attn += count_diffs(base.attn_out, cur.attn_out);
            }
            diff_q   += count_diffs(base.a8_q, cur.a8_q);
            diff_sc  += count_diffs(base.a8_sc, cur.a8_sc);
            diff_sum += count_diffs(base.a8_sum, cur.a8_sum);
            diff_wo  += count_diffs(base.wo_out, cur.wo_out);
            diff_ar  += count_diffs(cur.ar_out, ar_want);
            if (gpuemu_schedule) bad_sched += (cur.sched == base.sched);
        }

        // Also test AF_KVS_DECODE_32H=7 without wo pointer (verifies 0 bit diffs in direct BF16 attention output with 1+4 active).
        {
            meet();
            if (!af_set(AfKnob::AF_KVS_DECODE_32H, 7)) std::exit(2);
            CK(cudaMemsetAsync(sc.smqa_attn_out, 0x55, static_cast<size_t>(R) * 4096 * sizeof(__nv_bfloat16), s));
            CK(cudaStreamSynchronize(s));
            meet();
            e.kvs_qp_begin(d_batch, hb.num_lanes, R, tc.long_ctx);
            if (!e.kvs_qp_layer(0, d_batch, hb.num_lanes, hb.max_rows, R, tc.long_ctx)) failed();
            CK(cudaStreamSynchronize(s));
            const auto attn7 = copy_host<uint16_t>(sc.smqa_attn_out, static_cast<size_t>(R) * 4096, s);
            diff_attn += count_diffs(base.attn_out, attn7);
        }

        // Captured CUDA graph parity at R = 1, 4, 20.
        if (!quick || R == 4) {
            if (R == 1 || R == 4 || R == 20) {
                const Snapshot gr = run_mode(7, wo_fq5, true);
                bad_graph += count_diffs(base.a8_q, gr.a8_q) + count_diffs(base.a8_sc, gr.a8_sc) +
                             count_diffs(base.a8_sum, gr.a8_sum) + count_diffs(base.wo_out, gr.wo_out) +
                             count_diffs(gr.ar_out, ar_want);
            }
        }

        // FQ3P5 (a8_sum == nullptr) check at R = 4: verifies ws_sum is left untouched and wo_out matches bit-for-bit.
        if (R == 4 && tc.long_ctx && hb.num_lanes == 1) {
            const Snapshot b3 = run_mode(0, wo_fq3, false);
            const Snapshot c3 = run_mode(7, wo_fq3, false);
            const uint32_t pat32 = 0xA7A7A7A7u;
            for (uint32_t v : c3.a8_sum) bad_fq3 += (v != pat32);
            bad_fq3 += count_diffs(b3.a8_q, c3.a8_q) + count_diffs(b3.a8_sc, c3.a8_sc) + count_diffs(b3.wo_out, c3.wo_out);
        }

        if (rank == 0) {
            std::fprintf(g_out, "  case %-24s R=%2d lanes=%d long=%d ok\n",
                         tc.name.c_str(), R, hb.num_lanes, tc.long_ctx ? 1 : 0);
            std::fflush(g_out);
        }
    }

    check(rank, "0 bit diffs in attention BF16 output (modes 1, 4, 7 vs 0)", diff_attn);
    check(rank, "0 bit diffs in smqa.wo A8 packed int8 q (modes 1, 2, 4, 7 vs 0)", diff_q);
    check(rank, "0 bit diffs in smqa.wo A8 block-128 scales (modes 1, 2, 4, 7 vs 0)", diff_sc);
    check(rank, "0 bit diffs in smqa.wo A8 exact 16-warp row sum (modes 1, 2, 4, 7 vs 0)", diff_sum);
    check(rank, "0 bit diffs in smqa.wo BF16 output (modes 1, 2, 4, 7 vs 0)", diff_wo);
    check(rank, "wo_a8_done flag and skipped smqa_attn_out global store (modes 2, 7)", bad_flag + bad_skip_store);
    check(rank, "CUDA graph capture + replay parity (AF_KVS_DECODE_32H=7)", bad_graph);
    check(rank, "FQ3P5 nullable a8_sum guard + output parity", bad_fq3);
    check(rank, "concurrent moe_stream_ RDMA collective intact", diff_ar);
    check(rank, "no kernel error in h_err", e.kvs_.dev.h_err[0]);
    if (gpuemu_schedule) check(rank, "distinct kernel schedules for modes 1, 2, 4, 7 vs 0", bad_sched);

    for (void* p : {static_cast<void*>(d_batch), static_cast<void*>(d_wo_out),
                    static_cast<void*>(ar_in), static_cast<void*>(ar_out), static_cast<void*>(ar_ref),
                    wo_fq5.data, static_cast<void*>(wo_fq5.fitq_s_row),
                    static_cast<void*>(wo_fq5.fitq_sign_in), static_cast<void*>(wo_fq5.fitq_sign_out),
                    wo_fq3.data, static_cast<void*>(wo_fq3.fitq_s_row),
                    static_cast<void*>(wo_fq3.fitq_sign_in), static_cast<void*>(wo_fq3.fitq_sign_out)}) {
        cudaFree(p);
    }
    rk.stop();
}

} // namespace

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--quick") quick = true;
        else return 2;
    }
    g_fail = static_cast<int*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    g_bar  = static_cast<SharedBar*>(mmap(nullptr, sizeof(SharedBar), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    pthread_barrierattr_t at;
    pthread_barrierattr_init(&at);
    pthread_barrierattr_setpshared(&at, PTHREAD_PROCESS_SHARED);
    pthread_barrier_init(&g_bar->bar, &at, 2);

    std::fflush(stdout);
    g_out = fdopen(dup(1), "w");
    const int nul = open("/dev/null", O_WRONLY);
    if (!std::getenv("EMU_KVS_VERBOSE")) dup2(nul, 1);

    setenv("NC_KV_POOL_PAGES", "192", 1);
    knobs({{"AF_KV_SPLIT_DECODE", "1"}, {"AF_RDMA_ORDER", "2"}});
    two_ranks([&](int r, RdmaMesh& m, const Wires& w) { run_rank(r, m, w, quick); });

    std::fprintf(g_out, "\n=== kvs_decode_32h: %s (%d failures) ===\n", *g_fail ? "FAILED" : "ALL PASSED", *g_fail);
    std::fflush(g_out);
    return *g_fail ? 1 : 0;
}
