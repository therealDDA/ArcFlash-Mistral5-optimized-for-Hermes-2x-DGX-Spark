// The fused trunk graph of 2 to 8 lanes, here two, with one lane that verifies five rows (it drafted four tokens) next to a lane with fewer.
// The attention kernels run as emit_trunk_dev_kernels_flash_tp() launches them at TP=2 (16 local heads, 8 indexer heads), with
// the row count the engine uses for the capture. Every row must leave the same index key, KV row and attention output as the
// same lane alone. Fails with AF_MULTI_K4_ROWFIX=0: row 4 of the long lane is never launched.
//   tools/gpuemu/run.sh -t tests/af/k4_rowfix.cu
#include "af_knobs.h"
#include "af_sched_policy.h"
#include "nc_kernels.cuh"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace nc;

namespace {
constexpr int HEADS = 16, DSA_H = 8, QKV = HEADS * 256 + 512, OUT = HEADS * 256, KW = 128 + DSA_H;
constexpr int MAX_SEQ = 2304, TOPK = 2048, LAYER = 1, STRIDE = 2320, ROWS = 8;
int g_fail = 0;

template <class T> T* dev(size_t n, int fill = 0) {
    T* p = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    NC_CUDA_CHECK(cudaMemset(p, fill, n * sizeof(T)));
    return p;
}
template <class T> std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    NC_CUDA_CHECK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
__nv_bfloat16* noise(size_t n, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 0.3f);
    std::vector<__nv_bfloat16> h(n);
    for (auto& v : h) v = __float2bfloat16(nd(rng));
    __nv_bfloat16* p = dev<__nv_bfloat16>(n);
    NC_CUDA_CHECK(cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice));
    return p;
}

struct Inputs { __nv_bfloat16 *qkv, *iq, *ik, *iw; };
struct Result { std::vector<uint16_t> out; std::vector<uint8_t> kv[2], idx[2]; };

// lanes: which of the two lanes take part, each with its rows at the same place of the batch
Result run(const Inputs& in, const int (&row0)[2], const int (&rows)[2], const int (&pos)[2], int first, int count, int max_rows,
           bool long_ctx, cudaStream_t s) {
    const size_t kv_n = 2ull * MAX_SEQ * SPARSE_MQA_FP8_ROW_BYTES, idx_n = 2ull * MAX_SEQ * INDEXER_FP8_ROW_BYTES;
    uint8_t *kv[2], *idx[2];
    SmqaLaneBatch* h = nullptr;
    NC_CUDA_CHECK(cudaHostAlloc(&h, sizeof(*h), cudaHostAllocDefault));
    *h = SmqaLaneBatch{};
    h->num_lanes = count; h->max_rows = max_rows; h->score_stride = STRIDE; h->kv_layer_stride_rows = MAX_SEQ;
    int total = 0;
    for (int l = 0; l < 2; ++l) {
        kv[l] = dev<uint8_t>(kv_n, 0x38); idx[l] = dev<uint8_t>(idx_n, 0x38);
        if (l < first || l >= first + count) continue;
        const int i = l - first;
        h->row0[i] = row0[l]; h->rows[i] = rows[l]; h->start_pos[i] = pos[l]; h->kv_cache[i] = kv[l]; h->idx_cache[i] = idx[l];
        total += rows[l];
    }
    h->total_rows = total;
    SmqaLaneBatch* d = dev<SmqaLaneBatch>(1);
    auto* out  = dev<__nv_bfloat16>(size_t(ROWS) * OUT, 0x7f);  // NaN where nothing is written
    auto* q8   = dev<uint8_t>(size_t(ROWS) * DSA_H * 128);
    auto* wt   = dev<float>(size_t(ROWS) * DSA_H);
    auto* sc   = dev<float>(size_t(ROWS) * STRIDE);
    auto* topk = dev<int32_t>(size_t(ROWS) * TOPK);

    cudaGraph_t g = nullptr;
    cudaGraphExec_t ex = nullptr;
    NC_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    if (long_ctx) {
        launch_dsa_indexer_prep_and_cache_lanes_dev(in.iq, in.ik, in.iw + 128, KW, q8, wt, d, count, max_rows, LAYER, s, DSA_H);
        launch_dsa_indexer_score_topk_lanes_dev(q8, wt, d, count, max_rows, LAYER, true, sc, topk, TOPK, s, total, nullptr, DSA_H);
    } else {
        launch_dsa_indexer_cache_k_only_lanes_dev(in.ik, d, count, max_rows, LAYER, s);
    }
    launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(in.qkv, QKV, HEADS * 256, d, count, max_rows, LAYER, s);
    launch_sparse_mqa_fp8_attn_lanes_dev(in.qkv, d, count, max_rows, LAYER, topk, out, TOPK, s, long_ctx, total, HEADS);
    NC_CUDA_CHECK(cudaStreamEndCapture(s, &g));
    NC_CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
    NC_CUDA_CHECK(cudaMemcpyAsync(d, h, sizeof(*h), cudaMemcpyHostToDevice, s));
    NC_CUDA_CHECK(cudaGraphLaunch(ex, s));
    NC_CUDA_CHECK(cudaStreamSynchronize(s));

    Result r;
    r.out = down(reinterpret_cast<uint16_t*>(out), size_t(ROWS) * OUT);
    for (int l = 0; l < 2; ++l) { r.kv[l] = down(kv[l], kv_n); r.idx[l] = down(idx[l], idx_n); cudaFree(kv[l]); cudaFree(idx[l]); }
    cudaGraphExecDestroy(ex); cudaGraphDestroy(g);
    cudaFree(d); cudaFree(out); cudaFree(q8); cudaFree(wt); cudaFree(sc); cudaFree(topk); cudaFreeHost(h);
    return r;
}

void compare(const char* name, bool long_ctx, const int (&rows)[2], const int (&pos)[2], const Inputs& in, cudaStream_t s) {
    const int row0[2] = {0, rows[0]};
    const int max_rows = multi_trunk_rows(af(AF_MULTI_K4_ROWFIX) != 0, true, 2, rows[0] + rows[1], true, false);
    const Result fused = run(in, row0, rows, pos, 0, 2, max_rows, long_ctx, s);
    for (int l = 0; l < 2; ++l) {
        const Result alone = run(in, row0, rows, pos, l, 1, rows[l], long_ctx, s);
        long bad = 0;
        for (int t = 0; t < rows[l]; ++t) {
            const size_t r = size_t(row0[l] + t) * OUT;
            // Split-K merges 12 parts for one lane and 8 for two, so long context rows agree to rounding only.
            for (int c = 0; c < OUT; ++c) {
                const uint16_t a = fused.out[r + c], b = alone.out[r + c];
                if (!long_ctx) { bad += a != b; continue; }
                __nv_bfloat16 fa, fb; std::memcpy(&fa, &a, 2); std::memcpy(&fb, &b, 2);
                bad += !(std::abs(__bfloat162float(fa) - __bfloat162float(fb)) < 4e-3f);
            }
        }
        const bool kv = fused.kv[l] == alone.kv[l], idx = fused.idx[l] == alone.idx[l];
        const bool ok = kv && idx && bad == 0;
        std::printf("  [%s] %s lane %d (%d rows): KV rows %s, index rows %s, %ld wrong outputs\n", ok ? "PASS" : "FAIL", name, l, rows[l],
                    kv ? "equal" : "DIFFER", idx ? "equal" : "DIFFER", bad);
        g_fail += !ok;
    }
}
} // namespace

int main() {
    std::mt19937 rng(11);
    cudaStream_t s;
    NC_CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    warmup_sparse_mqa_kernels();
    const Inputs in{noise(size_t(ROWS) * QKV, rng), noise(size_t(ROWS) * DSA_H * 128, rng), noise(size_t(ROWS) * 128, rng), noise(size_t(ROWS) * KW, rng)};
    compare("short context, long lane first", false, {5, 2}, {40, 700}, in, s);
    compare("short context, long lane last", false, {3, 5}, {7, 253}, in, s);
    compare("short context, a lane without a draft first", false, {1, 5}, {90, 511}, in, s);
    compare("short context, a lane without a draft last", false, {5, 1}, {255, 3}, in, s);
    compare("indexed context", true, {5, 2}, {2250, 300}, in, s);
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
