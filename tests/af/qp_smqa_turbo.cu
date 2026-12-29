// Standalone 2-rank gpuemu bitwise-exactness and stream-order test for AF_QP_SMQA_TURBO under
// AF_QP_SMQA=1 + AF_QP_DSA_BATCH=1 + AF_DSA_PIPE=3 up to kv_len = 131,072 (including odd/partial chunks,
// split union KV/index page tables, 24-bit high page numbers, ring wrap-around, and top-K boundary ties).
//
//   tools/gpuemu/run.sh -t tests/af/qp_smqa_turbo.cu
//   EMU_MEM=8g EMU_RACE=2 EMU_ORDER=1 EMU_UNINIT=error tools/gpuemu/run.sh -t tests/af/qp_smqa_turbo.cu -- --fast-128k
#include "af_knobs.h"
#include "af_qp_smqa.cuh"
#include "af_smqa_prefill.cuh"
#include "seq_test_util.h"

#include <condition_variable>
#include <numeric>

extern "C" __attribute__((weak)) unsigned long long gpuemu_schedule();

using namespace nc;
using namespace seqtest;

namespace {

constexpr int TOPK = QpSmqa::topk; // 2048
constexpr int DSA_H = 8;
constexpr int DSA_Q_DIM = DSA_H * 128;

bool g_fast_128k = false;
std::mutex g_dsa_arena_mu; // g_dsa_pf in sparse_mqa_kernels.cu is process-static across fake_mesh threads

void rank_barrier() {
    static std::mutex mu;
    static std::condition_variable cv;
    static int arrived = 0;
    static int phase = 0;
    std::unique_lock<std::mutex> lk(mu);
    const int p = phase;
    if (++arrived == 2) {
        arrived = 0;
        ++phase;
        cv.notify_all();
    } else {
        cv.wait(lk, [&] { return phase != p; });
    }
}

void set_knob(AfKnob k, int64_t v) {
    if (!af_set(k, v)) {
        std::fprintf(stderr, "af_set(%s, %lld) failed\n", af_info(k).name, static_cast<long long>(v));
        std::exit(2);
    }
}

void sync_set_knob(int rank, AfKnob k, int64_t v) {
    rank_barrier();
    if (rank == 0) set_knob(k, v);
    rank_barrier();
}

uint8_t rnd_e4m3(std::mt19937& g) {
    return static_cast<uint8_t>(((g() & 1u) << 7) | ((3u + (g() % 7u)) << 3) | (g() & 7u));
}

void check_host_plan() {
    constexpr int K = 1024;
    size_t bad = 0;
    // 32K chunks and 128K chunks 0..1 stay unsegmented (128 tiles); 128K chunks 2..4 segment into 32 tiles (512 keys).
    bad += af_qp_smqa_turbo_auto_tiles(0, 16 * K) != 128;
    bad += af_qp_smqa_turbo_auto_tiles(16 * K, 16 * K) != 128;
    bad += af_qp_smqa_turbo_auto_tiles(0, 26368) != 128;
    bad += af_qp_smqa_turbo_auto_tiles(26368, 26368) != 128;
    bad += af_qp_smqa_turbo_auto_tiles(52736, 26112) != 32;
    bad += af_qp_smqa_turbo_auto_tiles(78848, 26112) != 32;
    bad += af_qp_smqa_turbo_auto_tiles(104960, 26112) != 32;
    // Segment scratch for 768 owned rows fits comfortably inside the existing 48 MiB DSA cand_buf.
    bad += af_qp_smqa_turbo_seg_bytes(768) > (48ull << 20);
    check(0, "auto-segmentation threshold and 48 MiB scratch budget", bad);
}

size_t diff_bits(const std::vector<bf16>& a, const std::vector<bf16>& b) {
    if (a.size() != b.size()) return 1;
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const uint16_t xa = bits(a[i]), xb = bits(b[i]);
        bad += (xa != xb) || ((xa & 0x7f80u) == 0x7f80u);
    }
    return bad;
}

// End-to-end 2-rank QP SMQA + batched DSA (AF_DSA_PIPE=3) + multi-stream RDMA KV/idx all-gather + H32 attention.
void run_pipeline_case(int rank, const RdmaDevChannel& channel, cudaStream_t main_s, cudaStream_t rdma_s,
                       int start, int T, int tie_span, bool high_pages, const std::string& label)
{
    const SeqPart sp(T, SEQ_TRUNK_WORLD);
    const int n_own = sp.n_owned;
    const int end_pos = start + T;
    const int pages = (end_pos + 255) / 256 + 1;
    constexpr int q_half = QpSmqa::q, primary_w = QpSmqa::qkv, full_q = 2 * q_half, ref_stride = full_q + 512;

    std::mt19937 rng_map(20261229u + static_cast<uint32_t>(start * 13 + T));
    std::vector<uint32_t> kv_pt(pages), idx_pt(pages);
    std::iota(kv_pt.begin(), kv_pt.end(), 0u);
    std::shuffle(kv_pt.begin(), kv_pt.end(), rng_map);
    for (int i = 0; i < pages; ++i) idx_pt[i] = kv_pt[(i + 7) % pages];

    const uint32_t page_shift = high_pages ? (AF_SMQA_MAX_PAGES - static_cast<uint32_t>(pages) - 1u) : 0u;
    std::vector<uint32_t> kv_pt_hi = kv_pt;
    for (auto& p : kv_pt_hi) p += page_shift;

    Buf<uint32_t> d_kv_pt(kv_pt), d_kv_pt_hi(kv_pt_hi), d_idx_pt(idx_pt);

    // Pre-fill history [0 .. start) directly in FP8 pages so 131K runs fast while exercising realistic scales and boundary ties.
    std::mt19937 rng_hist(9001u + static_cast<uint32_t>(T));
    std::vector<uint8_t> h_kv(static_cast<size_t>(pages) * KV_PAGE_BYTES, 0);
    std::vector<uint8_t> h_idx(static_cast<size_t>(pages) * INDEXER_PAGE_BYTES, 0);
    for (int pos = 0; pos < start; ++pos) {
        const uint32_t kp = kv_pt[pos >> 8], ip = idx_pt[pos >> 8];
        const int off = pos & 255;
        uint8_t* kv_row = h_kv.data() + static_cast<size_t>(kp) * KV_PAGE_BYTES + static_cast<size_t>(off) * SPARSE_MQA_FP8_ROW_BYTES;
        for (int d = 0; d < 512; ++d) kv_row[d] = rnd_e4m3(rng_hist);
        float* kv_sc = reinterpret_cast<float*>(kv_row + 512);
        kv_sc[0] = 0.00390625f * static_cast<float>(1 + (pos & 3));
        kv_sc[1] = 0.0078125f  * static_cast<float>(1 + ((pos >> 2) & 3));
        kv_sc[2] = 0.00390625f * static_cast<float>(1 + ((pos >> 4) & 3));
        kv_sc[3] = 0.015625f   * static_cast<float>(1 + ((pos >> 6) & 3));

        uint8_t* ik_row = h_idx.data() + static_cast<size_t>(ip) * INDEXER_PAGE_BYTES + static_cast<size_t>(off) * 128;
        float*   ik_sc  = reinterpret_cast<float*>(h_idx.data() + static_cast<size_t>(ip) * INDEXER_PAGE_BYTES + INDEXER_PAGE_K_BYTES) + off;
        if (tie_span > 0 && pos >= tie_span && pos < 2 * tie_span) {
            // Exact duplicate indexer keys create deterministic top-K boundary ties around rank 2048.
            const int src_pos = pos - tie_span;
            const uint32_t sip = idx_pt[src_pos >> 8];
            const int soff = src_pos & 255;
            const uint8_t* sik = h_idx.data() + static_cast<size_t>(sip) * INDEXER_PAGE_BYTES + static_cast<size_t>(soff) * 128;
            const float*   ssc = reinterpret_cast<const float*>(h_idx.data() + static_cast<size_t>(sip) * INDEXER_PAGE_BYTES + INDEXER_PAGE_K_BYTES) + soff;
            std::memcpy(ik_row, sik, 128);
            *ik_sc = *ssc;
        } else {
            for (int d = 0; d < 128; ++d) ik_row[d] = rnd_e4m3(rng_hist);
            *ik_sc = 0.25f * static_cast<float>(1 + (pos & 7));
        }
    }

    // Current chunk [start .. start + T) raw BF16 KV & index K (identical across ranks so owned slices match).
    const auto chunk_kv  = rnd16(static_cast<size_t>(T) * 512, 171u + static_cast<uint32_t>(T), 0.75f);
    const auto chunk_ik  = rnd16(static_cast<size_t>(T) * 128, 313u + static_cast<uint32_t>(start), 0.65f);
    auto logical_qkv     = rnd16(static_cast<size_t>(n_own) * ref_stride, 91u + static_cast<uint32_t>(rank * 37 + T), 1.15f);
    std::vector<bf16> native_qkv(static_cast<size_t>(n_own) * (primary_w + q_half), __float2bfloat16(-333.f));
    std::vector<bf16> local_ik(static_cast<size_t>(n_own) * 128, __float2bfloat16(0.f));

    std::mt19937 rng_q(777u + static_cast<uint32_t>(rank * 97 + start));
    std::vector<uint8_t> q_fp8(static_cast<size_t>(n_own) * DSA_Q_DIM);
    for (auto& b : q_fp8) b = rnd_e4m3(rng_q);
    std::vector<float> q_wt(static_cast<size_t>(n_own) * DSA_H);
    for (auto& w : q_wt) w = std::uniform_real_distribution<float>(-0.25f, 1.0f)(rng_q);

    for (int i = 0; i < sp.n_valid(rank); ++i) {
        const int gt = sp.global_row(i, rank);
        auto* row = logical_qkv.data() + static_cast<size_t>(i) * ref_stride;
        row[(i * 19 + rank * 4099) % full_q] = __float2bfloat16(21.25f); // asymmetric 16-head maxima
        std::copy_n(row + rank * q_half, q_half, native_qkv.data() + static_cast<size_t>(i) * primary_w);
        std::copy_n(row + (1 - rank) * q_half, q_half, native_qkv.data() + static_cast<size_t>(n_own) * primary_w + static_cast<size_t>(i) * q_half);
        std::copy_n(chunk_kv.data() + static_cast<size_t>(gt) * 512, 512, native_qkv.data() + static_cast<size_t>(i) * primary_w + q_half);
        std::copy_n(chunk_ik.data() + static_cast<size_t>(gt) * 128, 128, local_ik.data() + static_cast<size_t>(i) * 128);
    }

    Buf<uint8_t> d_kv(h_kv), d_idx(h_idx), d_q_fp8(q_fp8);
    Buf<float>   d_q_wt(q_wt);
    Buf<bf16>    d_input(native_qkv), d_local_ik(local_ik), d_ref_input(logical_qkv);
    // Poison topk buffer with -7 so any dense row accidentally reading topk_indices fails immediately.
    Buf<int32_t> d_topk(std::vector<int32_t>(static_cast<size_t>(n_own) * TOPK, -7));
    const int64_t score_cap = static_cast<int64_t>(std::max(64, n_own)) * std::max(4096, ((end_pos + 63) & ~63));
    Buf<float>   d_scores(static_cast<size_t>(std::min<int64_t>(score_cap, 8ll << 20)), 0);
    Buf<bf16>    d_base(static_cast<size_t>(n_own) * full_q, 0x31);
    Buf<bf16>    d_ref(static_cast<size_t>(n_own) * full_q, 0);
    Buf<bf16>    d_got(static_cast<size_t>(n_own) * full_q, 0x5A);
    CK(cudaDeviceSynchronize()); // order Buf NULL-stream setup before non-blocking main_s / rdma_s

    cudaEvent_t ready_ev = nullptr, ag_done_ev = nullptr;
    CK(cudaEventCreateWithFlags(&ready_ev, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ag_done_ev, cudaEventDisableTiming));

    // Record main -> wait rdma -> KV/idx all-gather on rdma_s -> record ag_done -> wait main, matching src/af/qp_smqa.cu.
    CK(cudaEventRecord(ready_ev, main_s));
    CK(cudaStreamWaitEvent(rdma_s, ready_ev, 0));
    auto rdma_ch = channel;
    rdma_ch.cap = 672 * (n_own > 64 ? 53 : 3); // multi-message partial final chunk
    launch_rdma_smqa_kv_idx_allgather(rdma_ch, d_input, primary_w, q_half, d_local_ik,
                                      d_kv, d_idx, d_kv_pt, d_idx_pt, T, start, rdma_s);
    CK(cudaEventRecord(ag_done_ev, rdma_s));
    CK(cudaStreamWaitEvent(main_s, ag_done_ev, 0));

    // Run batched DSA prefill scorer + top-K (AF_QP_DSA_BATCH=1 + AF_DSA_PIPE=3).
    // g_dsa_pf in sparse_mqa_kernels.cu is process-static; serialize the two in-process emulated ranks here.
    if (end_pos > TOPK) {
        std::lock_guard<std::mutex> lk(g_dsa_arena_mu);
        for (int m = 0; m < sp.n_macros(); ) {
            const auto batch = QpSmqa::sparse_batch(sp, rank, m, start, QpSmqa::dsa_batch_macros);
            m += batch.macros;
            if (!batch.rows) continue;
            const size_t r0 = static_cast<size_t>(batch.owned);
            launch_dsa_indexer_score_topk_prefill(
                d_q_fp8.p + r0 * DSA_Q_DIM, d_q_wt.p + r0 * DSA_H, d_idx, d_scores,
                static_cast<int64_t>(d_scores.n), d_topk.p + r0 * TOPK,
                batch.rows, batch.pos, TOPK, main_s, /*use_native_fp8=*/true, 0,
                d_idx_pt, DSA_H, batch.gap);
        }
        CK(cudaStreamSynchronize(main_s));
    }

    const uint8_t* kv_ptr = high_pages
        ? reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(d_kv.p) - static_cast<uintptr_t>(page_shift) * KV_PAGE_BYTES)
        : d_kv.p;
    const uint32_t* pt_ptr = high_pages ? d_kv_pt_hi.p : d_kv_pt.p;

    // Baseline: AF_QP_SMQA_TURBO=0 (sparse_mqa_fp8_attn_tc_h32_bk16_a2_kernel<true>)
    sync_set_knob(rank, AfKnob::AF_QP_SMQA_TURBO, 0);
    launch_qp_smqa_h32(d_input, d_kv, d_topk, d_base, T, start, TOPK, rank, main_s, d_kv_pt);
    CK(cudaStreamSynchronize(main_s));
    const auto base = d_base.get();

    // Contiguous TP4 H32 reference check
    for (int base_r = 0; base_r < T; base_r += 256) {
        const int width = std::min(128, (T - base_r + 1) / 2), g = base_r + rank * width;
        const int rows = std::min(width, T - g), i = base_r / 2;
        if (rows > 0) {
            launch_sparse_mqa_fp8_attn_h32_owned(
                d_ref_input.p + static_cast<size_t>(i) * ref_stride, d_kv,
                d_topk.p + static_cast<size_t>(i) * TOPK, d_ref.p + static_cast<size_t>(i) * full_q,
                rows, rows, start + g, TOPK, 0, 0, rows, main_s, d_kv_pt);
        }
    }
    CK(cudaStreamSynchronize(main_s));
    const auto ref = d_ref.get();
    size_t ref_bad = 0, nonzero = 0;
    for (int i = 0; i < n_own; ++i) {
        for (int h = 0; h < 2; ++h) {
            for (int j = 0; j < q_half; ++j) {
                const uint16_t x = bits(base[(h * n_own + i) * q_half + j]);
                const uint16_t y = bits(ref[static_cast<size_t>(i) * full_q + h * q_half + j]);
                ref_bad += (x != y) || ((x & 0x7f80u) == 0x7f80u);
                nonzero += (x & 0x7fffu) != 0;
            }
        }
    }
    check(rank, label + " baseline matches contiguous H32 reference", ref_bad + (sp.n_valid(rank) > 0 && nonzero == 0));

    // Verify AF_QP_SMQA_TURBO = 1 (auto), 2 (unsegmented V3), 3 (forced 4-segment ring) have 0 bit diffs vs baseline.
    // Re-run async multi-stream RDMA KV/idx all-gather -> cudaStreamWaitEvent -> launch_qp_smqa_h32 with no host sync in between.
    for (int mode : {1, 2, 3}) {
        sync_set_knob(rank, AfKnob::AF_QP_SMQA_TURBO, mode);
        CK(cudaMemsetAsync(d_got.p, 0x5A, d_got.n * sizeof(bf16), main_s));
        CK(cudaEventRecord(ready_ev, main_s));
        CK(cudaStreamWaitEvent(rdma_s, ready_ev, 0));
        launch_rdma_smqa_kv_idx_allgather(rdma_ch, d_input, primary_w, q_half, d_local_ik,
                                          d_kv, d_idx, d_kv_pt, d_idx_pt, T, start, rdma_s);
        CK(cudaEventRecord(ag_done_ev, rdma_s));
        CK(cudaStreamWaitEvent(main_s, ag_done_ev, 0));
        launch_qp_smqa_h32(d_input, kv_ptr, d_topk, d_got, T, start, TOPK, rank, main_s, pt_ptr);
        CK(cudaStreamSynchronize(main_s));
        const auto got = d_got.get();
        check(rank, label + " AF_QP_SMQA_TURBO=" + std::to_string(mode) + " 0 bit diffs vs baseline",
              diff_bits(base, got) + d_got.guard());
    }
    sync_set_knob(rank, AfKnob::AF_QP_SMQA_TURBO, 0);

    const size_t guards = d_kv.guard() + d_idx.guard() + d_q_fp8.guard() + d_q_wt.guard() +
                          d_input.guard() + d_local_ik.guard() + d_ref_input.guard() +
                          d_topk.guard() + d_scores.guard() + d_base.guard() + d_ref.guard() +
                          d_got.guard() + d_kv_pt.guard() + d_kv_pt_hi.guard() + d_idx_pt.guard();
    check(rank, label + " guard zones", guards);

    CK(cudaEventDestroy(ready_ev));
    CK(cudaEventDestroy(ag_done_ev));
}

// Auto-segmented ring wrap-around test at kv_len = 131,072 (T = 3,073 -> 1,537 owned rows > 896 ring slots, odd padded tail).
void run_auto_seg_128k_ring_wrap(int rank, cudaStream_t s) {
    constexpr int T = 3073;
    constexpr int start = 131072 - T; // 127,999 -> end_pos = 131,072 exact
    const SeqPart sp(T, SEQ_TRUNK_WORLD);
    const int n_own = sp.n_owned;     // 1,537 owned rows (> 2 * 768 = 1,536 -> auto-triggers 4-segment ring; > 896 -> wraps ring slots!)
    constexpr int pages = 512;
    constexpr int q_half = QpSmqa::q, primary_w = QpSmqa::qkv, full_q = 2 * q_half;

    std::mt19937 rng(424242u + static_cast<uint32_t>(rank));
    std::vector<uint32_t> kv_pt(pages);
    std::iota(kv_pt.begin(), kv_pt.end(), 0u);
    std::shuffle(kv_pt.begin(), kv_pt.end(), rng);
    const uint32_t page_shift = AF_SMQA_MAX_PAGES - static_cast<uint32_t>(pages) - 1u;
    std::vector<uint32_t> kv_pt_hi = kv_pt;
    for (auto& p : kv_pt_hi) p += page_shift;
    Buf<uint32_t> d_pt(kv_pt), d_pt_hi(kv_pt_hi);

    std::vector<uint8_t> h_kv(static_cast<size_t>(pages) * KV_PAGE_BYTES);
    for (auto& b : h_kv) b = rnd_e4m3(rng);
    for (int p = 0; p < pages; ++p) {
        for (int off = 0; off < 256; ++off) {
            float* sc = reinterpret_cast<float*>(h_kv.data() + static_cast<size_t>(p) * KV_PAGE_BYTES + static_cast<size_t>(off) * SPARSE_MQA_FP8_ROW_BYTES + 512);
            sc[0] = 0.00390625f * static_cast<float>(1 + (off & 3));
            sc[1] = 0.0078125f  * static_cast<float>(1 + ((off >> 2) & 3));
            sc[2] = 0.00390625f * static_cast<float>(1 + (p & 3));
            sc[3] = 0.015625f   * static_cast<float>(1 + ((p >> 2) & 3));
        }
    }
    Buf<uint8_t> d_kv(h_kv);

    auto h_in = rnd16(static_cast<size_t>(n_own) * (primary_w + q_half), 5150u + static_cast<uint32_t>(rank), 1.05f);
    std::vector<int32_t> h_topk(static_cast<size_t>(n_own) * TOPK, -1);
    for (int i = 0; i < sp.n_valid(rank); ++i) {
        const int gt = sp.global_row(i, rank), max_pos = start + gt;
        // Include full 0..131071 span, invalid/out-of-range sentinel slots, and shared neighbor keys.
        for (int k = 0; k < TOPK; ++k) {
            if (k == 511) h_topk[static_cast<size_t>(i) * TOPK + k] = -1;
            else if (k == 1537) h_topk[static_cast<size_t>(i) * TOPK + k] = max_pos + 5; // beyond causal limit -> masked
            else h_topk[static_cast<size_t>(i) * TOPK + k] = static_cast<int32_t>((static_cast<int64_t>(k) * 63 + (i >> 3) * 17) % (max_pos + 1));
        }
    }
    Buf<bf16> d_in(h_in);
    Buf<int32_t> d_topk(h_topk);

    Buf<bf16> d_base(static_cast<size_t>(n_own) * full_q, 0x22);
    sync_set_knob(rank, AfKnob::AF_QP_SMQA_TURBO, 0);
    if (rank == 0 && gpuemu_schedule) (void)gpuemu_schedule();
    rank_barrier();
    launch_qp_smqa_h32(d_in, d_kv, d_topk, d_base, T, start, TOPK, rank, s, d_pt);
    CK(cudaStreamSynchronize(s));
    rank_barrier();
    const unsigned long long sched_base = (rank == 0 && gpuemu_schedule) ? gpuemu_schedule() : 0ull;
    const auto base = d_base.get();

    const uint8_t* kv_hi = reinterpret_cast<const uint8_t*>(
        reinterpret_cast<uintptr_t>(d_kv.p) - static_cast<uintptr_t>(page_shift) * KV_PAGE_BYTES);

    // Direct segmented launch check with explicit scratch inspection to prove 4-segment ring wrap-around ran.
    const size_t seg_bytes = af_qp_smqa_turbo_seg_bytes(768);
    Buf<uint8_t> d_scratch(seg_bytes, 0x5A);
    Buf<bf16> d_seg(static_cast<size_t>(n_own) * full_q, 0x77);
    sync_set_knob(rank, AfKnob::AF_QP_SMQA_TURBO, 1);
    const bool took = launch_af_qp_smqa_turbo(d_in, kv_hi, d_topk, d_seg, T, start, TOPK, rank, d_pt_hi,
                                              d_scratch, seg_bytes, s);
    CK(cudaStreamSynchronize(s));
    rank_barrier();
    const unsigned long long sched_seg = (rank == 0 && gpuemu_schedule) ? gpuemu_schedule() : 1ull;
    const auto got_seg = d_seg.get();

    // Slot 0 served t = 0 (4 segments) and wrapped around to t = 896 (4 segments) -> done[0] == 8!
    constexpr size_t QP_STATE_B = 32 * 256 * 4 + 32 * 2 * 4;
    const size_t done_off = static_cast<size_t>(768 + 128) * QP_STATE_B;
    uint32_t slot0_done = 0;
    CK(cudaMemcpy(&slot0_done, d_scratch.p + done_off, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    const bool sched_diff = (rank != 0) || !gpuemu_schedule || (sched_seg != sched_base);
    check(rank, "128K T=3073 auto-segmented 4-pass ring wrap-around (slot0_done=8) & 0 bit diffs",
          (!took) + (!sched_diff) + (slot0_done != 8u) + diff_bits(base, got_seg) + d_seg.guard() + d_scratch.guard());

    // Also check mode=2 (unsegmented V3+RegQ+4-stage pipe) on the exact same 1,537 owned rows at 128K.
    Buf<bf16> d_v3(static_cast<size_t>(n_own) * full_q, 0x44);
    sync_set_knob(rank, AfKnob::AF_QP_SMQA_TURBO, 2);
    launch_qp_smqa_h32(d_in, kv_hi, d_topk, d_v3, T, start, TOPK, rank, s, d_pt_hi);
    CK(cudaStreamSynchronize(s));
    check(rank, "128K T=3073 unsegmented V3+4-stage (mode=2) 0 bit diffs",
          diff_bits(base, d_v3.get()) + d_v3.guard());
    sync_set_knob(rank, AfKnob::AF_QP_SMQA_TURBO, 0);
}

void worker(int rank, int, RdmaMesh& mesh, cudaStream_t main_s) {
    cudaStream_t rdma_s = nullptr;
    CK(cudaStreamCreateWithFlags(&rdma_s, cudaStreamNonBlocking));

    // 1. Odd partial chunk crossing dense (pos < 2048) -> sparse (pos >= 2048) with high 24-bit page table.
    run_pipeline_case(rank, mesh.dev(), main_s, rdma_s, 2043, 13, 0, true,
                      "cross-2048 odd T=13 start=2043");

    // 2. Multi-macro odd chunk past 12,288 with AF_QP_DSA_BATCH=1 + AF_DSA_PIPE=3 and intentional top-K boundary ties.
    run_pipeline_case(rank, mesh.dev(), main_s, rdma_s, 14080, 259, 3000, false,
                      "batched-DSA tied odd T=259 start=14080");

    // 3. Full 128K (kv_len = 131,072) multi-macro odd chunk with top-K boundary ties and 24-bit high page numbers.
    const int t_128k = g_fast_128k ? 67 : 259;
    run_pipeline_case(rank, mesh.dev(), main_s, rdma_s, 131072 - t_128k, t_128k, 4096, true,
                      "128K tied odd T=" + std::to_string(t_128k) + " end=131072");

    // 4. Full 128K (kv_len = 131,072) T=3073 auto-segmented ring wrap-around (1,537 owned rows > 896 ring slots).
    if (!g_fast_128k) {
        run_auto_seg_128k_ring_wrap(rank, main_s);
    }

    CK(cudaStreamDestroy(rdma_s));
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--fast-128k") g_fast_128k = true;
        else return 2;
    }
    setenv("NC_SMQA_H32_FP8", "0", 1);
    setenv("NC_DSA_DENSE_FAST", "0", 1);
    set_smqa_h32_a2_override(1);
    set_knob(AfKnob::AF_DSA_KHOIST, 1);
    set_knob(AfKnob::AF_DSA_LDSM, 1);
    set_knob(AfKnob::AF_DSA_PIPE, 3);
    check_host_plan();
    run_ranks(2, worker);
    return finish();
}
