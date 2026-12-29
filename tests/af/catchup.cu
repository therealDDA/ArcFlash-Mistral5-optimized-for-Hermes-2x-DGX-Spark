// EMU_RACE=2 EMU_ORDER=1 tools/gpuemu/run.sh -t tests/af/catchup.cu
// Synthetic local shards exercise the real RDMA all-gather, normalization,
// split-page writers and staging kernels without loading a checkpoint.
#include "af_catchup.cuh"
#include "af_kv_split.cuh"
#include "af_rdma_order.h"
#include "fake_mesh.h"
#include <algorithm>
#include <map>
#include <vector>

using namespace nc;
using H = __nv_bfloat16;
constexpr int D = 256, B = 8, R = 32, L = 12;
#define CK NC_CUDA_CHECK

template<class T> T* alloc(size_t n) {
    T* d;
    CK(cudaMalloc(&d, n * sizeof(T)));
    return d;
}
template<class T> void upload(T* d, const T* h, size_t n, cudaStream_t s) {
    CK(cudaMemcpyAsync(d, h, n * sizeof(T), cudaMemcpyHostToDevice, s));
}
template<class T> void compare(const T* a, const T* b, int n, const char* name, cudaStream_t s) {
    std::vector<T> x(n), y(n);
    CK(cudaMemcpyAsync(x.data(), a, n * sizeof(T), cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(y.data(), b, n * sizeof(T), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    if (std::memcmp(x.data(), y.data(), n * sizeof(T))) {
        std::fprintf(stderr, "mismatch in %s\n", name);
        std::abort();
    }
}

// Retain the Flash K dimensions and dispatch flags, with just one tile
// of output columns. This catches a bucket crossing a reduction boundary.
static void check_padding(cudaStream_t s) {
    constexpr int K = 11264, N = 32;
    std::vector<H> x(R*K);
    for (size_t i = 0; i < x.size(); ++i) x[i] = __float2bfloat16(float(int(i*17%359)-173) / 179);
    auto* input = alloc<H>(x.size());
    upload(input, x.data(), x.size(), s);
    auto* a = alloc<H>(R*N);
    auto* b = alloc<H>(R*N);
    std::vector<uint8_t> bytes(N*K), scales(N*K/32);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = (i*11%96) | ((i%7 < 3) ? 128 : 0);
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = 124 + i%6;
    auto* q = alloc<uint8_t>(bytes.size());
    auto* sc = alloc<uint8_t>(scales.size());
    upload(q, bytes.data(), bytes.size(), s);
    upload(sc, scales.data(), scales.size(), s);
    for (int mode : {0, 1, 2}) {
        LinearWeight m{};
        m.K = mode == 0 ? K : K/2;
        m.N = mode == 2 ? 8 : N;
        if (mode == 2) {
            m.data = input;
        } else {
            m.data = q;
            m.scale = sc;
            m.mode = WeightQuantMode::MXFP8;
            m.mx8_rebase_ok = true;
        }
        for (int n : {1, 3, 5, 9, 17}) {
            launch_linear(nullptr, input, m, a, nullptr, 0, n, false, s);
            launch_linear(nullptr, input, m, b, nullptr, 0, afcu::bucket(n), false, s);
            compare(a, b, n*m.N, "padded projection", s);
        }
    }
    CK(cudaFree(sc));
    CK(cudaFree(q));
    CK(cudaFree(b));
    CK(cudaFree(a));
    CK(cudaFree(input));
}

struct State {
    H *slots = alloc<H>(B*D), *sessions = alloc<H>(B*D), *prev = alloc<H>(R*D);
    H *full = alloc<H>(R*2*D), *norm = alloc<H>(R*2*D);
    int* tokens = alloc<int>(R);
    uint8_t *kv = alloc<uint8_t>((L+1)*2*KV_PAGE_BYTES), *idx = alloc<uint8_t>((L+1)*2*INDEXER_PAGE_BYTES);
    void reset(const H* old, cudaStream_t s) {
        upload(slots, old, B*D, s);
        CK(cudaMemsetAsync(kv + L*2*KV_PAGE_BYTES, 0xcd, 2*KV_PAGE_BYTES, s));
        CK(cudaMemsetAsync(idx + L*2*INDEXER_PAGE_BYTES, 0xcd, 2*INDEXER_PAGE_BYTES, s));
    }
};

static void run(int rank, int, RdmaMesh& mesh, cudaStream_t s) {
    const auto& ch = mesh.dev();
    rdma_order_set(ch, true, true);
    State ref, got;
    std::vector<H> old(B*D), final(R*D), weight(2*D, __float2bfloat16(1));
    auto* last = alloc<H>(R*D);
    auto* w = alloc<H>(2*D);
    upload(w, weight.data(), weight.size(), s);
    auto* table = alloc<uint32_t>(3);
    const uint32_t page = 0;
    upload(table, &page, 1, s);
    launch_kvs_expand_write_table(table, table+1, 0, 1, rank, 1, s);
    auto* batch = alloc<SmqaLaneBatch>(1);
    auto* plans = alloc<DsaSharedPlan>(5);
    DsaSharedPlan* host;
    CK(cudaHostAlloc(&host, 5*sizeof(DsaSharedPlan), cudaHostAllocDefault));
    auto* post = reinterpret_cast<afcu::Post*>(plans+3);
    std::map<int,cudaGraphExec_t> graphs;
    for (int step = 0; step < 40; ++step) {
        const int n = (step % 20 < 17) ? step % 20 : (step % 20 == 17 ? 17 : step % 20 == 18 ? 25 : 32);
        const int cap = n ? afcu::bucket(n) : 0;
        for (int i = 0; i < B*D; ++i) old[i] = __float2bfloat16(float((i*7 + rank + step) % 101 + 1));
        for (int i = 0; i < R*D; ++i) final[i] = __float2bfloat16(-float((i*11 + rank + step) % 113 + 1));
        upload(last, final.data(), R*D, s);
        ref.reset(old.data(), s);
        got.reset(old.data(), s);
        auto& f = *new (host+3) afcu::Post{};
        f.lanes = B;
        f.rows = n;
        f.stride = 512;
        SmqaLaneBatch sb{};
        sb.total_rows = n;
        sb.kv_layer_stride_rows = 512;
        for (int b = 0; b < B; ++b) {
            const int slot = (b + step) % B;
            const auto* src = last + ((b*4+step)%R)*D;
            f.commit[b] = {got.slots+slot*D, rank ? nullptr : got.sessions+slot*D, src};
        }
        // Alternate all-accepted single rows and copy runs, including j=0
        // from a different old slot on every replay. Positions span both banks.
        for (int i = 0; i < n;) {
            const int l = f.repairs++, slot = (l+step)%B;
            const int count = std::min(n-i, n <= 8 && step < 20 ? 1 : 4);
            const int pos = l*19 + ((l+step)%2)*256;
            f.repair[l] = {got.kv, got.idx, table+1, i, count, pos};
            sb.row0[l] = i;
            sb.rows[l] = count;
            sb.max_rows = std::max(sb.max_rows, count);
            sb.start_pos[l] = pos;
            sb.kv_cache[l] = ref.kv + L*2*KV_PAGE_BYTES;
            sb.idx_cache[l] = ref.idx + L*2*INDEXER_PAGE_BYTES;
            sb.page_table[l] = table+1;
            for (int j = 0; j < count; ++j, ++i) {
                const bool prior = j == 0 && (count > 1 || (step >= 20 && l%2 == 0));
                f.prev[i] = prior ? got.slots+slot*D : last+i*D;
                f.token[i] = 100*step+i;
                CK(cudaMemcpyAsync(ref.prev+i*D, prior ? ref.slots+slot*D : last+i*D,
                                   D*sizeof(H), cudaMemcpyDeviceToDevice, s));
            }
        }
        sb.num_lanes = f.repairs;
        if (n) {
            upload(ref.tokens, f.token, n, s);
            launch_rdma_ag_rmsnorm(ch, ref.prev, ref.full, w, ref.norm, n, 2*D, 1e-6f, s);
            launch_dsa_indexer_cache_k_only_lanes(ref.norm, sb, s);
            launch_sparse_mqa_write_fp8_kv_strided_lanes(ref.norm, 2*D, 0, sb, s);
        }
        for (int b = 0; b < B; ++b) {
            const int slot = (b + step) % B;
            CK(cudaMemcpyAsync(ref.slots+slot*D, f.commit[b].last, D*sizeof(H), cudaMemcpyDeviceToDevice, s));
            if (!rank) CK(cudaMemcpyAsync(ref.sessions+slot*D, f.commit[b].last, D*sizeof(H), cudaMemcpyDeviceToDevice, s));
        }
        upload(post, &f, 1, s);
        if (cap) {
            auto& graph = graphs[cap];
            if (!graph) {
                cudaGraph_t g;
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                afcu::launch_post(post, cap, D, got.tokens, got.prev, batch, s);
                launch_rdma_ag_rmsnorm(ch, got.prev, got.full, w, got.norm, cap, 2*D, 1e-6f, s);
                launch_dsa_indexer_cache_k_only_lanes_dev(got.norm, batch, std::min(B,cap), cap, L, s);
                launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(got.norm, 2*D, 0, batch, std::min(B,cap), cap, L, s);
                CK(cudaStreamEndCapture(s, &g));
                CK(cudaGraphInstantiate(&graph, g, nullptr, nullptr, 0));
                CK(cudaGraphDestroy(g));
            }
            rdma_graph_launch(ch, "catchup test", graph, s);
            compare(ref.prev, got.prev, n*D, "old slot gather", s);
            compare(ref.tokens, got.tokens, n, "tokens", s);
            compare(ref.norm, got.norm, n*2*D, "AG RMSNorm", s);
            compare(ref.kv+L*2*KV_PAGE_BYTES, got.kv+L*2*KV_PAGE_BYTES, 2*KV_PAGE_BYTES, "KV", s);
            compare(ref.idx+L*2*INDEXER_PAGE_BYTES, got.idx+L*2*INDEXER_PAGE_BYTES, 2*INDEXER_PAGE_BYTES, "index", s);
        } else {
            afcu::launch_post(post, 0, D, nullptr, nullptr, nullptr, s);
        }
        compare(ref.slots, got.slots, B*D, "slot commit", s);
        if (!rank) compare(ref.sessions, got.sessions, B*D, "session commit", s);
    }
    if (graphs.size() != 5) std::abort();
    for (auto& it : graphs) CK(cudaGraphExecDestroy(it.second));

    SparseDraftArena arena;
    arena.bitsets = alloc<uint32_t>(33*SPARSE_BITSET_U32);
    arena.counts = alloc<int>(33);
    auto* expected = alloc<uint32_t>(33*SPARSE_BITSET_U32);
    auto* expected_counts = alloc<int>(33);
    auto* data = alloc<int>(2800);
    auto* copy = alloc<int>(2800);
    std::vector<int> words(2800);
    for (int width : {1, 0, 4, 8}) {
        const int props = width == 1 ? 5 : 32;
        for (int i = 0; i < 2800; ++i) words[i] = i + width*10000;
        CK(cudaMemsetAsync(arena.bitsets, 255, 33*SPARSE_BITSET_U32*4, s));
        CK(cudaMemsetAsync(arena.counts, 255, 33*4, s));
        CK(cudaMemsetAsync(expected, 255, 33*SPARSE_BITSET_U32*4, s));
        CK(cudaMemsetAsync(expected_counts, 255, 33*4, s));
        CK(cudaMemsetAsync(expected, 0, props*SPARSE_BITSET_U32*4, s));
        CK(cudaMemsetAsync(expected_counts, 0, props*4, s));
        afcu::Stage stage(true, host, plans, s);
        for (int i = 0; i < 14; ++i) stage.upload(data+i*200, words.data()+i*200, 200*4);
        upload(copy, words.data(), words.size(), s);
        for (int i = 0; i < width; ++i) {
            stage.gather(i, got.prev+i*D, got.slots+(7-i)*D, D*sizeof(H));
            CK(cudaMemcpyAsync(ref.prev+i*D, ref.slots+(7-i)*D, D*sizeof(H), cudaMemcpyDeviceToDevice, s));
        }
        stage.flush();
        stage.capture(got.prev, D, width, arena, props);
        compare(copy, data, 2800, "scatter", s);
        compare(expected, arena.bitsets, 33*SPARSE_BITSET_U32, "bitset including guard", s);
        compare(expected_counts, arena.counts, 33, "counts including guard", s);
        if (width) compare(ref.prev, got.prev, width*D, "compact gather", s);
    }
    CK(cudaFreeHost(host));
    check_padding(s);
    std::printf("[PASS] rank %d: 40 steps, five graphs, no bit differences. draft=%zu post=%zu wire=%zu\n",
                rank, sizeof(afcu::Draft), sizeof(afcu::Post), sizeof(afcu::Command));
}

int main() { run_ranks(2, run); }
