// Collectives of src/kernels/rdma_collectives.cu between 2 and 4 emulated ranks, checked against host references.
//   tools/gpuemu/run.sh -t tools/gpuemu/test_mesh.cu [world ...]
//   EMU_WIRE_US=200 EMU_STREAMS=async tools/gpuemu/run.sh -t tools/gpuemu/test_mesh.cu
#include "fake_mesh.h"
#include "nc_kernels.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <random>
#include <string>

using namespace nc;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(3); } } while (0)

static std::atomic<int> g_fail{0};
static void check(int rank, const std::string& n, size_t bad) { if (rank == 0 || bad) std::printf("  [%s] rank %d %s (%zu)\n", bad ? "FAIL" : "PASS", rank, n.c_str(), bad); if (bad) g_fail++; }
template <class T> T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> T* up(const std::vector<T>& v, cudaStream_t s) { T* p = dev<T>(v.size()); CK(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s)); return p; }
template <class T> std::vector<T> down(const T* p, size_t n, cudaStream_t s) { std::vector<T> v(n); CK(cudaMemcpyAsync(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, s)); CK(cudaStreamSynchronize(s)); return v; }
static uint16_t bits(__nv_bfloat16 v) { uint16_t u; memcpy(&u, &v, 2); return u; }
static std::vector<__nv_bfloat16> rnd16(size_t n, int seed) { std::mt19937 g(seed); std::normal_distribution<float> d(0, 1); std::vector<__nv_bfloat16> v(n); for (auto& x : v) x = __float2bfloat16(d(g)); return v; }

static void rank_main(int rank, int world, RdmaMesh& mesh, cudaStream_t s) {
    const RdmaDevChannel& ch = mesh.dev();
    // AllReduce: f32 sum in rank order, rounded once to bf16. Small, decode sized, dual rail, and RS + AG sized.
    for (size_t n : {size_t(64), size_t(5632), size_t(65536), size_t(400000)}) {
        std::vector<std::vector<__nv_bfloat16>> all; for (int r = 0; r < world; r++) all.push_back(rnd16(n, 100 * r + (int)n));
        auto* in = up(all[rank], s); auto* out = dev<__nv_bfloat16>(n);
        for (int rep = 0; rep < 3; rep++) launch_rdma_allreduce_bf16(ch, in, out, n, s);
        auto o = down(out, n, s); size_t bad = 0;
        for (size_t i = 0; i < n; i++) { float f = 0; for (int r = 0; r < world; r++) f = r ? f + __bfloat162float(all[r][i]) : __bfloat162float(all[r][i]); bad += bits(o[i]) != bits(__float2bfloat16(f)); }
        check(rank, "allreduce_bf16 n=" + std::to_string(n), bad); CK(cudaFree(in)); CK(cudaFree(out));
    }
    for (size_t n : {size_t(3000000), size_t(4194304)}) {
        std::vector<std::vector<__nv_bfloat16>> all; for (int r = 0; r < world; r++) all.push_back(rnd16(n, 7 * r + 1)); auto* in = up(all[rank], s); auto* out = dev<__nv_bfloat16>(n);
        launch_rdma_allreduce_bf16_rs_ag(ch, in, out, n, s); auto o = down(out, n, s); size_t bad = 0;
        for (size_t i = 0; i < n; i++) { float f = 0; for (int r = 0; r < world; r++) f = r ? f + __bfloat162float(all[r][i]) : __bfloat162float(all[r][i]); bad += bits(o[i]) != bits(__float2bfloat16(f)); }
        check(rank, "allreduce_bf16_rs_ag n=" + std::to_string(n), bad); CK(cudaFree(in)); CK(cudaFree(out));
    }
    {   // AllReduce f32
        const size_t n = 100000; std::vector<std::vector<float>> all; for (int r = 0; r < world; r++) { std::mt19937 g(r + 5); std::normal_distribution<float> d(0, 1); std::vector<float> v(n); for (auto& x : v) x = d(g); all.push_back(v); }
        auto* in = up(all[rank], s); auto* out = dev<float>(n); launch_rdma_allreduce_f32(ch, in, out, n, s); auto o = down(out, n, s); size_t bad = 0;
        for (size_t i = 0; i < n; i++) { float f = all[0][i]; for (int r = 1; r < world; r++) f += all[r][i]; bad += !(std::fabs(o[i] - f) <= 1e-6f * std::max(1.0f, std::fabs(f))); } check(rank, "allreduce_f32 n=100000", bad);
    }
    {   // broadcast from rank 0, larger than one slot
        const size_t n = 5000001; std::vector<uint8_t> v(n); std::mt19937 g(9); for (auto& x : v) x = (uint8_t)g(); auto* b = up(rank == 0 ? v : std::vector<uint8_t>(n, 0), s); launch_rdma_broadcast_bytes(ch, b, n, s); auto o = down(b, n, s); size_t bad = 0; for (size_t i = 0; i < n; i++) bad += o[i] != v[i]; check(rank, "broadcast_bytes n=5000001", bad);
    }
    {   // gather rows to rank 0
        const int T = 5, C = 32768; std::vector<float> v((size_t)T * C); for (size_t i = 0; i < v.size(); i++) v[i] = rank * 1e6f + (float)i; auto* in = up(v, s); auto* out = dev<float>((size_t)T * C * world); launch_rdma_gather_rows_f32_to_root(ch, in, out, T, C, s); CK(cudaStreamSynchronize(s)); size_t bad = 0;
        if (rank == 0) { auto o = down(out, (size_t)T * C * world, s); for (int t = 0; t < T; t++) for (int r = 0; r < world; r++) for (int c = 0; c < C; c++) bad += o[((size_t)t * world + r) * C + c] != r * 1e6f + (float)((size_t)t * C + c); } check(rank, "gather_rows_f32_to_root", bad);
    }
}
int main(int argc, char** argv) {
    std::vector<int> w; for (int i = 1; i < argc; i++) w.push_back(atoi(argv[i])); if (w.empty()) w = {2, 4};
    for (int n : w) { std::printf("%d ranks\n", n); std::fflush(stdout); run_ranks(n, rank_main); }
    std::printf("\n=== %s (%d failures) ===\n", g_fail ? "FAILED" : "ALL PASSED", (int)g_fail); return g_fail ? 1 : 0;
}
