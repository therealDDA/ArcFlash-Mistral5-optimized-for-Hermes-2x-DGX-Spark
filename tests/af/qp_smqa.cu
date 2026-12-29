// Two emulated ranks. Test native split Q and output rows against the
// contiguous TP4 H32 path, with all cached bytes checked independently.
// tools/gpuemu/run.sh -t tests/af/qp_smqa.cu -- [--macro] [--long]
// --swap and --shared-map are negative controls and must fail.
#include "af_qp_smqa.cuh"
#include "seq_test_util.h"

using namespace nc;
using namespace seqtest;
namespace {
bool wrong_heads = false, wrong_map = false, macro = false, long_case = false;

template<class V> size_t differences(const Buf<V>& a, const Buf<V>& b) {
    auto x = a.get(), y = b.get();
    if (x.size() != y.size()) return 1;
    size_t bad = 0;
    for (size_t i = 0; i < x.size(); ++i) bad += std::memcmp(&x[i], &y[i], sizeof(V)) != 0;
    return bad + a.guard() + b.guard();
}

void attention(int rank, const RdmaDevChannel& channel, cudaStream_t stream, int T, int start, int topk, bool common = false) {
    const SeqPart sp(T, 2);
    const int n = sp.n_owned, end = start + T, pages = (end + 255) / 256 + 1;
    const std::string tag = "T=" + std::to_string(T) + " start=" + std::to_string(start) + (common ? " shared map " : " split maps ");
    constexpr int q = 4096, full = 2 * q, primary = q + 512, stride = full + 512;
    std::vector<uint32_t> kvp(pages), ip(pages);
    for (int i = 0; i < pages; ++i) {
        kvp[i] = pages - 1 - i;
        ip[i] = common ? kvp[i] : (kvp[i] + 1) % pages;
    }
    Buf<uint32_t> kmap(kvp), imap(ip);
    const auto kv = rnd16(size_t(end) * 512, 171 + T, 0.73f), idx = rnd16(size_t(end) * 128, 5 + start);
    auto logical = rnd16(size_t(n) * stride, 91 + rank, 1.15f);
    std::vector<bf16> native(size_t(n) * (primary + q), __float2bfloat16(-400.f)), keys(size_t(n) * 128);
    std::vector<int32_t> indices(size_t(n) * topk, -1);
    for (int i = 0; i < sp.n_valid(rank); ++i) {
        const int gt = sp.global_row(i, rank), pos = start + gt;
        const int local = wrong_heads ? 1 - rank : rank;
        auto* row = logical.data() + i * stride;
        row[17] = __float2bfloat16(19.5f); // asymmetric maxima in the 16-head halves
        std::copy_n(row + local * q, q, native.data() + i * primary);
        std::copy_n(row + (1 - local) * q, q, native.data() + n * primary + i * q);
        std::copy_n(kv.data() + pos * 512, 512, native.data() + i * primary + q);
        std::copy_n(idx.data() + pos * 128, 128, keys.data() + i * 128);
        // Dense rows leave indices poisoned. Sparse rows include recent and
        // old positions in a different order for each query.
        if (pos >= topk) {
            for (int j = 0; j < topk; ++j) indices[i * topk + j] = (pos + 1 - topk + j + i) % (pos + 1);
        }
    }

    Buf<bf16> raw(kv), ik(idx), input(native), local_k(keys), ref_input(logical);
    Buf<int32_t> top(indices);
    Buf<uint8_t> ref_kv(size_t(pages) * KV_PAGE_BYTES), got_kv(ref_kv.n),
                 ref_idx(size_t(pages) * INDEXER_PAGE_BYTES), got_idx(ref_idx.n);
    Buf<bf16> ref(size_t(n) * full, 0), got(ref.n, 0x47);
    launch_sparse_mqa_write_fp8_kv_strided(raw, 512, 0, ref_kv, end, 0, stream, kmap);
    launch_dsa_indexer_cache_k_only(ik, ref_idx, end, 0, stream, imap);
    if (start) {
        launch_sparse_mqa_write_fp8_kv_strided(raw, 512, 0, got_kv, start, 0, stream, kmap);
        launch_dsa_indexer_cache_k_only(ik, got_idx, start, 0, stream, imap);
    }
    auto ch = channel;
    // Force several messages with a partial final chunk using real RDMA
    // staging slots. Leave the underlying mesh allocation unchanged.
    ch.cap = 672 * (n > 128 ? 53 : 2);
    if (common) {
        // Cover the original interface, which passes the KV map for both caches.
        launch_rdma_smqa_kv_idx_allgather(ch, input, primary, q, local_k, got_kv, got_idx, kmap, T, start, stream);
    } else {
        launch_rdma_smqa_kv_idx_allgather(ch, input, primary, q, local_k, got_kv, got_idx, kmap,
                                         wrong_map ? kmap.p : imap.p, T, start, stream);
    }
    launch_qp_smqa_h32(input, got_kv, top, got, T, start, topk, rank, stream, kmap);

    // A zero-rank TP4 tail with its own absolute start represents one
    // contiguous slice. Derive each reference slice without the TP2 helper.
    for (int base = 0; base < T; base += 256) {
        const int width = std::min(128, (T - base + 1) / 2), g = base + rank * width;
        const int rows = std::min(width, T - g), i = base / 2;
        if (rows > 0) launch_sparse_mqa_fp8_attn_h32_owned(
            ref_input.p + i * stride, ref_kv, top.p + i * topk, ref.p + i * full,
            rows, rows, start + g, topk, 0, 0, rows, stream, kmap);
    }
    CK(cudaStreamSynchronize(stream));
    check(rank, tag + "packed KV, history and unused pages", differences(ref_kv, got_kv));
    check(rank, tag + "independent index data and scale pages", differences(ref_idx, got_idx));
    auto expected = ref.get(), actual = got.get();
    size_t bad = 0, nonzero = 0;
    for (int i = 0; i < n; ++i) for (int h = 0; h < 2; ++h) for (int j = 0; j < q; ++j) {
        const auto x = bits(actual[(h * n + i) * q + j]), y = bits(expected[i * full + h * q + j]);
        bad += x != y || (x & 0x7f80) == 0x7f80;
        nonzero += (x & 0x7fff) != 0;
    }
    check(rank, tag + "H32 outputs and padded row", bad + (sp.n_valid(rank) && !nonzero));
    check(rank, tag + "guard zones", input.guard() + local_k.guard() + top.guard() + got.guard() + ref.guard() +
                                    kmap.guard() + imap.guard() + raw.guard() + ik.guard() + ref_input.guard());
}

void worker(int rank, int, RdmaMesh& mesh, cudaStream_t s) {
    attention(rank, mesh.dev(), s, 3, 255, 256, true);
    attention(rank, mesh.dev(), s, 7, 253, 256);
    if (macro) attention(rank, mesh.dev(), s, 257, 0, 16);
    if (long_case) attention(rank, mesh.dev(), s, 5, 2046, 2048);
}
} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--swap") wrong_heads = true;
        else if (option == "--shared-map") wrong_map = true;
        else if (option == "--macro") macro = true;
        else if (option == "--long") long_case = true;
        else return 2;
    }
    setenv("NC_SMQA_H32_FP8", "0", 1);
    set_smqa_h32_a2_override(1);
    run_ranks(2, worker);
    return finish();
}
