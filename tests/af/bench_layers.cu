// Times single layers of the Flash FITQ2 model on one GPU, with the shapes one of two ranks has and synthetic weights. No model files, no
// second rank, no network. Every ArcFlash knob that changes a local kernel runs against the upstream path in the same process.
//
//   build/af/bench_layers [--only PART[,PART]] [--rows LIST] [--repeat N] [--max-gib N] [--keep-gib N] [--quick] [--json FILE] [--budget SEC] [--list]
//
//   --only     bandwidth, experts, ffn, trunk, optc, gdp, smqa, dsa, lmhead (default: all). optc: the parts of the projections with 5 bit weights
//              one by one, all variants of AF_OPTC_TILE and probes that leave work out
//   --rows     1 to 32 are decode batches, larger ones prefill chunks (default 1,2,4,8,16,32,1024,2048,4096,8192,16384)
//   --repeat   samples of each arm, at least 5 (default 10)     --max-gib  limit for GPU memory of this process (default 40)
//   --keep-gib memory of the machine that always stays free where CPU and GPU share it (default 8)
//   --quick    fewer rows, widths and variants, and no new case after 95 s     --json  one JSON object per line, - for stdout
//   --tiny     toy shapes, only to prove on the CPU emulator that everything runs: tools/gpuemu/run.sh -t tests/af/bench_layers.cu -- --tiny
//   --wrong    adds a variant that is wrong on purpose, and two whose control varies now and then: one that differs like the control, and one in
//              1,024 words instead of one. The run has to print WRONG for the first and the last one, to count one variant without a verdict and
//              to end with exit code 1
//
// Method. A sample is the time between two GPU events around the launch calls of the engine. A read of 96 MiB runs before it, which
// empties the L2 cache and keeps the GPU busy until everything is queued. Decode batches run as a captured graph, as in the engine.
// Each arm runs warm first, then control and variant alternate A B B A. `spread` is the distance from the 10th to the 90th percentile
// of the samples, the larger one of both arms. A difference inside the spread is "not shown". Before the timing the outputs are compared:
// control against control, then every variant against control. Some upstream kernels add floats in the order of their atomics, and only
// now and then in another one. So before a difference counts as WRONG the control gets eight more runs to show that it varies too. Then
// there is no verdict on the bits of the knob, the last line says how many variants that concerns. A variant that is off by more than ten
// times as much as the control ("control varies far LESS") needs a look but does not fail the run. One that changes far more words than the
// control ever did (more than four times as many and 100) is WRONG: another order of the atomics changes about as many as the control has.
//
// What this is not: weights, activations and routing are random, so top-k positions are spread over the whole history and expert skew is
// an assumption (lognormal, sigma 1). The engine overlaps some of these layers on two streams and with RDMA, here each one runs alone.
#include "af_dsa_wide8.cuh"
#include "af_gdp_fuse.cuh"
#include "af_gdp_wy3.cuh"
#include "af_knobs.h"
#include "af_moe.cuh"
#include "af_strict_sums.cuh"
#include "af_trunk_plan.h"
#include "af_win3.cuh"
#include "nc_kernels.cuh"
#include "nc_rdma.h"
#include "nc_weights.h"
#include "../../src/af/optc_tiles.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

extern "C" __attribute__((weak)) void gpuemu_name(void*, size_t, const char*);   // only in the emulator
extern char** environ;

using namespace nc;

namespace {

using bf16 = __nv_bfloat16;

// ---- options and shapes ---------------------------------------------------------------------------------------------
struct Options {
    std::vector<std::string> only;
    std::vector<int> rows;
    int    repeat = 10;
    double max_gib = 40.0, keep_gib = 8.0, budget = 0.0;
    bool   quick = false, tiny = false, wrong = false;
    std::string json;
} g_opt;

// One rank of two. The numbers of the full model come from src/weight_loader.cpp and allocate_scratchpads().
struct Dims {
    int D = 5632, L = 1536, E = 512, H = 3584, SH = 3584, DH = 11264, V = 131072;   // H: widest local expert, SH shared, DH dense
    int B = 16384;                                                                    // MAX_BATCH
    int hist[2] = {65536, 131072};
    int sp_min = 2048;                                                                // rows from which the DSA scoring is split over the ranks
    int64_t score_floats = 32LL * 1048576;                                            // max_score_rows x MAX_SEQ_LEN
    size_t  w_dequant = 128ULL << 20;
} g_dim;
constexpr int GDP_H = 20, CONV = GDP_H * 704, QKVG = CONV + GDP_H * 64, GDP_OUT = GDP_H * 64, DB = GDP_H * 4;
constexpr int ATT_H = 16, ATT_Q = ATT_H * 256, SMQA_QKV = ATT_Q + 512, DSA_H = 8, DSA_Q = DSA_H * 128, KW = 128 + DSA_H, TOPK = 2048, STREAMS = 3;
constexpr float CLAMP = 16.0f, FORGET = 0.1f, EPS = 1e-5f, DSA_EPS = 1e-6f, DECAY_LB = -20.0f;
constexpr int PAIR_ROWS = 512;                                                        // rows per all-reduce pair on two ranks

// Local expert width of rank 0 in the 36 MoE layers: 22 full ones and the narrower ones of the checkpoint.
const std::vector<std::pair<int, int>> kExpertWidths = {{896, 1}, {1536, 1}, {1664, 1}, {1792, 1}, {2688, 2}, {2816, 1}, {3072, 1},
                                                        {3200, 2}, {3328, 2}, {3456, 2}, {3584, 22}};
constexpr int N_GDP = 40, N_SMQA = 12, N_MOE = 36, N_DENSE = 4, PROMPT = 131072;

cudaStream_t       g_s = nullptr;
cublasLtHandle_t   g_lt = nullptr;
bool               g_emu = false;
double             g_read_gbs = 0.0;
FILE*              g_json = nullptr;
int                g_wrong = 0, g_skipped = 0, g_cases = 0, g_unjudged = 0;
std::chrono::steady_clock::time_point g_t0;
double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - g_t0).count(); }

[[noreturn]] void die(const char* fmt, ...) {
    va_list a; va_start(a, fmt);
    std::fprintf(stderr, "bench_layers: "); std::vfprintf(stderr, fmt, a); std::fprintf(stderr, "\n");
    va_end(a);
    std::fflush(nullptr);
    std::_Exit(2);
}

// ---- memory ---------------------------------------------------------------------------------------------------------
size_t g_used = 0, g_peak = 0;
bool shared_memory() {
    static const bool shared = [] { cudaDeviceProp p{}; NC_CUDA_CHECK(cudaGetDeviceProperties(&p, 0)); return p.integrated != 0; }();
    return shared;
}
size_t free_bytes() {
    size_t fr = 0, tot = 0;
    NC_CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    if (!shared_memory()) return fr;
    // GB10 shares its memory with the CPU, and CUDA does not count the page cache as free although the kernel gives it back
    unsigned long long kib = 0;
    char line[128];
    if (FILE* f = std::fopen("/proc/meminfo", "r")) { while (std::fgets(line, sizeof line, f)) if (std::sscanf(line, "MemAvailable: %llu", &kib) == 1) break; std::fclose(f); }
    return std::max(fr, static_cast<size_t>(kib) * 1024);
}
struct Pool {   // frees everything at the end of a part
    std::vector<std::pair<void*, size_t>> all;
    Pool() = default;
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    ~Pool() { NC_CUDA_CHECK(cudaStreamSynchronize(g_s)); for (auto& p : all) { cudaFree(p.first); g_used -= p.second; } }
    template <class T> T* get(size_t n) {
        const size_t b = (std::max<size_t>(n * sizeof(T), 4) + 255) & ~size_t(255);
        if (g_used + b > static_cast<size_t>(g_opt.max_gib * 1073741824.0))
            die("%.2f GiB more would pass --max-gib %.1f (%.2f GiB in use). Use fewer --rows or parts", b / 1073741824.0, g_opt.max_gib, g_used / 1073741824.0);
        // A Spark that runs out of memory gives no CUDA error, it stops answering
        const double keep = shared_memory() ? g_opt.keep_gib : 1.0;
        if (free_bytes() < b + static_cast<size_t>(keep * 1073741824.0))
            die("only %.2f GiB of memory are free, %.2f GiB needed and %.1f GiB must stay free (--keep-gib)", free_bytes() / 1073741824.0, b / 1073741824.0, keep);
        void* p = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&p, b));
        all.push_back({p, b});
        g_used += b; g_peak = std::max(g_peak, g_used);
        return static_cast<T*>(p);
    }
    template <class T> T* zero(size_t n) { T* p = get<T>(n); NC_CUDA_CHECK(cudaMemsetAsync(p, 0, std::max<size_t>(n, 1) * sizeof(T), g_s)); return p; }
    template <class T> T* up(const std::vector<T>& h) { T* p = get<T>(h.size()); NC_CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
};
template <class T> std::vector<T> down(const T* p, size_t n) {
    std::vector<T> h(n);
    NC_CUDA_CHECK(cudaStreamSynchronize(g_s));
    NC_CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// ---- synthetic data, written by the GPU -----------------------------------------------------------------------------
__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
enum FillKind : int { WORDS, F32_UNIFORM, BF16_UNIFORM, BF16_NORMAL };
__global__ void bench_fill_kernel(uint32_t* p, size_t n, uint64_t seed, int kind, float a, float b) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint64_t r = mix64(i * 0x9E3779B97F4A7C15ull + seed * 0xD1342543DE82EF95ull + 1);
        const uint32_t lo = static_cast<uint32_t>(r), hi = static_cast<uint32_t>(r >> 32);
        if (kind == WORDS) { p[i] = lo; continue; }
        if (kind == F32_UNIFORM) { reinterpret_cast<float*>(p)[i] = a + (b - a) * (static_cast<float>(lo >> 8) * (1.0f / 16777216.0f)); continue; }
        float v[2];
        for (int k = 0; k < 2; ++k) {
            const uint32_t w = k ? hi : lo;
            if (kind == BF16_UNIFORM) { v[k] = a + (b - a) * (static_cast<float>(w >> 8) * (1.0f / 16777216.0f)); continue; }
            const uint32_t w2 = static_cast<uint32_t>(mix64(r + k + 1));       // sum of four uniforms, unit variance, no tail beyond 3.5
            const float s = static_cast<float>((w & 0xffff) + (w >> 16) + (w2 & 0xffff) + (w2 >> 16)) * (1.0f / 65536.0f) - 2.0f;
            v[k] = b + a * 1.7320508f * s;
        }
        reinterpret_cast<__nv_bfloat162*>(p)[i] = __floats2bfloat162_rn(v[0], v[1]);
    }
}
uint64_t g_seed = 1;
void fill(void* p, size_t bytes, int kind, float a = 0.0f, float b = 0.0f) {
    const size_t n = (bytes + 3) / 4;
    const int blocks = static_cast<int>(std::min<size_t>(2048, (n + 255) / 256));
    bench_fill_kernel<<<std::max(1, blocks), 256, 0, g_s>>>(static_cast<uint32_t*>(p), n, g_seed++, kind, a, b);
}
bf16* normal(Pool& m, size_t n, float sd = 1.0f, float mean = 0.0f) { bf16* p = m.get<bf16>(n); fill(p, n * 2, BF16_NORMAL, sd, mean); return p; }
bf16* uniform(Pool& m, size_t n, float lo, float hi) { bf16* p = m.get<bf16>(n); fill(p, n * 2, BF16_UNIFORM, lo, hi); return p; }

double code_unit(FitqCode c) { return c == FitqCode::FQ3P5 ? 0.14546477794647217 : c == FitqCode::FQ5 ? 0.033017490059137344 : 0.0354977548122406; }

// Row scales as tools/tinymodel/make_tiny.py: gain / sqrt(K) with 20 percent variation, times the unit of the code.
LinearWeight fitq(Pool& m, int N, int K, FitqCode code, double gain, bool rotated_out = true, bool shadow = false) {
    LinearWeight w{};
    w.N = N; w.K = K; w.mode = WeightQuantMode::FITQ2; w.fitq_code = code; w.fitq_rot_out = rotated_out ? 128 : 1;
    w.data = m.get<uint8_t>(w.data_bytes()); fill(w.data, w.data_bytes(), WORDS);
    const float s = static_cast<float>(gain / std::sqrt(static_cast<double>(K)) * code_unit(code));
    w.fitq_s_row = m.get<float>(N); fill(w.fitq_s_row, N * 4ULL, F32_UNIFORM, 0.8f * s, 1.2f * s);
    w.fitq_sign_in = m.get<uint32_t>(K / 32); fill(w.fitq_sign_in, K / 8, WORDS);
    if (rotated_out) { w.fitq_sign_out = m.get<uint32_t>(N / 32); fill(w.fitq_sign_out, N / 8, WORDS); }
    if (shadow) {
        w.fitq_optc_shadow = reinterpret_cast<uint4*>(m.get<uint8_t>(static_cast<size_t>(N) * K));
        launch_fitq_expand_optc_s8(w, w.fitq_optc_shadow, g_s);
    }
    return w;
}
LinearWeight dense_bf16(Pool& m, int N, int K, double gain = 1.0) {
    LinearWeight w{};
    w.N = N; w.K = K; w.mode = WeightQuantMode::BF16;
    w.data = normal(m, static_cast<size_t>(N) * K, static_cast<float>(gain / std::sqrt(static_cast<double>(K))));
    return w;
}
LinearWeight rows_of(const LinearWeight& W, int row0, int nr) {        // slice_fitq_linear_rows of src/engine.cu
    LinearWeight s = W;
    s.N = nr; s.fitq_optc_shadow = nullptr;
    s.data = static_cast<uint32_t*>(W.data) + static_cast<size_t>(row0 >> 4) * (W.K >> 4) * fitq_tile_words(W.fitq_code);
    s.fitq_s_row = W.fitq_s_row + row0;
    if (W.fitq_sign_out != nullptr) s.fitq_sign_out = W.fitq_sign_out + (row0 >> 5);
    return s;
}
struct Residual { bf16 *read, *write, *keep; };
Residual residual(Pool& m) { return {normal(m, 4, 0.3f), normal(m, 4, 0.3f), normal(m, 4, 0.3f, 2.0f)}; }

// ---- plain reads and copies, comparison -----------------------------------------------------------------------------
constexpr size_t SLICE = 1 << 20;       // bytes per block, 512 threads x 16 B per step
__global__ void bench_read_kernel(const uint4* p, size_t bytes, int passes, uint32_t* sink) {
    const size_t lo = blockIdx.x * (SLICE / 16) + threadIdx.x, hi = min(bytes, (static_cast<size_t>(blockIdx.x) + 1) * SLICE) / 16;
    uint32_t x = 0;
    for (int k = 0; k < passes; ++k)
        for (size_t i = lo; i < hi; i += blockDim.x) { const uint4 v = __ldcg(p + i); x = (x << 1 | x >> 31) ^ v.x ^ v.y ^ v.z ^ v.w; }
    if (x == 0xA5A5F00Du) *sink = x;    // keeps the loads alive
}
__global__ void bench_copy_kernel(uint4* d, const uint4* p, size_t bytes) {
    const size_t lo = blockIdx.x * (SLICE / 16) + threadIdx.x, hi = min(bytes, (static_cast<size_t>(blockIdx.x) + 1) * SLICE) / 16;
    for (size_t i = lo; i < hi; i += blockDim.x) d[i] = p[i];
}
// Limits that the GDP kernels run into: launches without work, reads that hit the L2, products of the tensor cores with TF32 factors
__global__ void bench_empty_kernel(uint32_t* sink) { if (blockIdx.x == 0x7fffffff) *sink = 1; }
__global__ void bench_l2_kernel(const uint4* p, size_t bytes, uint32_t* sink) {
    const size_t n = bytes / 16, first = n / gridDim.x * blockIdx.x / 256 * 256;
    uint32_t x = 0;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) { size_t j = first + i; if (j >= n) j -= n; const uint4 v = __ldcg(p + j); x ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (x == 0xA5A5F00Du) *sink = x;
}
__global__ void bench_tf32_kernel(int steps, float a, uint32_t* sink) {
    float c[4][4] = {};
    const uint32_t v = __float_as_uint(a) & 0xffffe000u;
    for (int s = 0; s < steps; ++s) {
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %4, %4, %4}, {%4, %4}, {%0, %1, %2, %3};\n"
                         : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3]) : "r"(v));
    }
    float x = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) x += c[k / 4][k % 4];
    if (x == -1.0f) *sink = 1;
}
int slices(size_t bytes) { return static_cast<int>((bytes + SLICE - 1) / SLICE); }

struct Diff { uint64_t words; uint32_t err, ref; uint32_t rows, pad; };       // words that differ, largest |a - b| and |a| as float bits
__global__ void bench_diff_kernel(const uint32_t* a, const uint32_t* b, size_t bytes, int type, Diff* out) {
    const size_t lo = blockIdx.x * (SLICE / 4) + threadIdx.x, hi = min(bytes, (static_cast<size_t>(blockIdx.x) + 1) * SLICE) / 4;
    unsigned long long n = 0;
    float err = 0.0f, ref = 0.0f;
    for (size_t i = lo; i < hi; i += blockDim.x) {
        const uint32_t x = a[i], y = b[i];
        n += x != y;
        if (type == 'h') {
            for (int k = 0; k < 2; ++k) {
                const float fx = __uint_as_float(k ? (x & 0xffff0000u) : (x << 16)), fy = __uint_as_float(k ? (y & 0xffff0000u) : (y << 16));
                ref = max(ref, fabsf(fx)); err = max(err, fabsf(fx - fy));
            }
        } else if (type == 'f') {
            const float fx = __uint_as_float(x), fy = __uint_as_float(y);
            ref = max(ref, fabsf(fx)); err = max(err, fabsf(fx - fy));
        }
    }
    if (n) atomicAdd(reinterpret_cast<unsigned long long*>(&out->words), n);
    if (err > 0.0f) atomicMax(&out->err, __float_as_uint(err));
    if (ref > 0.0f) atomicMax(&out->ref, __float_as_uint(ref));
}
// Rows of int32 as sets: the sum of the hashes does not depend on the order in a row.
__global__ void bench_set_diff_kernel(const int32_t* a, const int32_t* b, int row, Diff* out) {
    unsigned long long d = 0;
    for (int i = threadIdx.x; i < row; i += blockDim.x) {
        const size_t j = static_cast<size_t>(blockIdx.x) * row + i;
        d += mix64(static_cast<uint32_t>(a[j]) + 1ull) - mix64(static_cast<uint32_t>(b[j]) + 1ull);
    }
    __shared__ unsigned long long sum;
    if (threadIdx.x == 0) sum = 0;
    __syncthreads();
    atomicAdd(&sum, d);
    __syncthreads();
    if (threadIdx.x == 0 && sum != 0) atomicAdd(&out->rows, 1u);
}

// The comparison has to find a single flipped bit at both ends, and must not mind the order inside a top-k row.
void check_compare() {
    Pool m;
    const size_t n = (SLICE / 4) * 3 + 77;
    uint32_t *a = m.get<uint32_t>(n), *b = m.get<uint32_t>(n);
    Diff* d = m.get<Diff>(1);
    auto words = [&](std::vector<size_t> flip) {
        fill(a, n * 4, BF16_NORMAL, 1.0f, 0.0f);
        NC_CUDA_CHECK(cudaMemcpyAsync(b, a, n * 4, cudaMemcpyDeviceToDevice, g_s));
        for (size_t i : flip) { uint32_t v = down(b + i, 1)[0] ^ 1u; NC_CUDA_CHECK(cudaMemcpy(b + i, &v, 4, cudaMemcpyHostToDevice)); }
        NC_CUDA_CHECK(cudaMemsetAsync(d, 0, sizeof(Diff), g_s));
        bench_diff_kernel<<<slices(n * 4), 512, 0, g_s>>>(a, b, n * 4, 'h', d);
        return down(d, 1)[0];
    };
    const Diff none = words({}), two = words({0, n - 1});
    std::vector<int32_t> x(3 * TOPK), y;
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<int32_t>(i * 7);
    y = x; std::reverse(y.begin(), y.begin() + TOPK); y[2 * TOPK + 5] = 1;      // row 0 in another order, row 2 with another member
    NC_CUDA_CHECK(cudaMemsetAsync(d, 0, sizeof(Diff), g_s));
    bench_set_diff_kernel<<<3, 256, 0, g_s>>>(m.up(x), m.up(y), TOPK, d);
    const uint32_t rows = down(d, 1)[0].rows;
    if (none.words != 0 || none.err != 0 || none.ref == 0 || two.words != 2 || two.err == 0 || rows != 1)
        die("the comparison itself is broken: %llu words for equal buffers, %llu for two flipped bits, %u of 1 top-k rows",
            static_cast<unsigned long long>(none.words), static_cast<unsigned long long>(two.words), rows);
}

uint4*    g_flush = nullptr;
size_t    g_flush_bytes = 96ULL << 20;
uint32_t* g_sink = nullptr;
void flush_l2(int passes = 1) { bench_read_kernel<<<slices(g_flush_bytes), 512, 0, g_s>>>(g_flush, g_flush_bytes, passes, g_sink); }

// ---- statistics -----------------------------------------------------------------------------------------------------
double quantile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double x = q * static_cast<double>(v.size() - 1);
    const size_t i = static_cast<size_t>(x);
    return i + 1 < v.size() ? v[i] + (x - static_cast<double>(i)) * (v[i + 1] - v[i]) : v[i];
}
double median(const std::vector<double>& v) { return quantile(v, 0.5); }
double spread(const std::vector<double>& v) { return 100.0 * (quantile(v, 0.9) - quantile(v, 0.1)) / std::max(median(v), 1e-9); }

// ---- one measured case ----------------------------------------------------------------------------------------------
struct Setting { AfKnob knob; int64_t value; };
struct Variant {
    std::string name;
    std::vector<Setting> set;
    std::function<void()> run;          // set: replaces the launches of the case (plans that the engine derives from a knob)
    AfNum num = AfNum::SAME_BITS;       // class of a knob that acts through `run`
};
struct Output { const char* name; void* p; size_t bytes; char type; int set_row = 0; bool keep = false; };   // type h bf16, f float, w words
struct Case {
    std::string name;
    int    rows = 0;
    double x = 0.0;                     // expert width or start position, for the projection
    double bytes = 0.0;                 // weights once, plus activations read and written once. 0: not counted
    bool   graph = false;
    std::function<void()> prep, run, post;      // prep and post are not timed, post runs only for the comparison
    std::vector<Output>  outs;
    std::vector<Variant> vars;
};
struct Record { std::string name, variant; int rows; double x, ms, control, noise; };       // control: median of the samples paired with ms, noise: spread in ms
std::vector<Record> g_records;

// Variants of AF_OPTC_TILE, and the same with the pipeline of the wide pass (AF_WIN3_PIPE or AF_FFN_PIPE) where the case has one
Variant tile(int mask, int pipe = 0, int rows = 2048, AfKnob knob = AfKnob::AF_WIN3_PIPE) {
    char name[64];
    if (pipe) std::snprintf(name, sizeof name, "%sPIPE %d/%d", mask ? ("TILE " + std::to_string(mask) + " ").c_str() : "", pipe, rows);
    else std::snprintf(name, sizeof name, "TILE %d", mask);
    Variant v;
    v.name = name;
    v.set = {{AfKnob::AF_OPTC_TILE, mask}};
    if (pipe) { v.set.push_back({knob, pipe}); v.set.push_back({AfKnob::AF_WIN3_ROWS, g_opt.tiny ? 512 : rows}); }
    return v;
}
std::vector<Variant> tiles(std::initializer_list<int> masks) { std::vector<Variant> v; for (int m : masks) v.push_back(tile(m)); return v; }

AfNum numerics(const Variant& v) {
    AfNum n = v.num;
    for (const auto& s : v.set) if (af_info(s.knob).numerics != AfNum::SAME_BITS) n = af_info(s.knob).numerics;
    return n;
}
const char* class_name(AfNum n) { return n == AfNum::SAME_BITS ? "SAME_BITS" : n == AfNum::PREFILL_NUM ? "PREFILL_NUM" : n == AfNum::DECODE_NUM ? "DECODE_NUM" : "FIX"; }

void json_samples(const char* key, const std::vector<double>& v) {
    std::fprintf(g_json, ",\"%s\":[", key);
    for (size_t i = 0; i < v.size(); ++i) std::fprintf(g_json, "%s%.6f", i ? "," : "", v[i]);
    std::fprintf(g_json, "]");
}
void print_head() {
    std::printf("\n%-34s %6s  %-26s %10s %8s %9s  %-9s %7s  %s\n", "case", "rows", "variant", "median ms", "spread", "vs upstr.", "verdict", "GB/s", "output");
}
void report(const std::string& part, const Case& c, const Variant* v, const std::vector<double>& ctl, const std::vector<double>& ms,
            const std::string& bits, uint64_t words, double err) {
    const double a = median(ctl), b = median(ms), gain = 100.0 * (b - a) / std::max(a, 1e-9), sp = v ? std::max(spread(ctl), spread(ms)) : spread(ms);
    const char* verdict = !v ? "" : g_emu ? "emulated" : std::fabs(gain) <= sp ? "not shown" : gain < 0 ? "faster" : "slower";
    char rel[24] = "", rate[24] = "";
    if (v) std::snprintf(rel, sizeof rel, "%+.2f%%", gain);
    if (c.bytes > 0) std::snprintf(rate, sizeof rate, "%.1f", c.bytes / 1e6 / std::max(b, 1e-9));
    std::printf("%-34s %6d  %-26s %10.4f %7.2f%% %9s  %-9s %7s  %s\n", c.name.c_str(), c.rows, v ? v->name.c_str() : "upstream", b, sp, rel, verdict,
                rate, bits.c_str());
    std::fflush(stdout);
    g_records.push_back({c.name, v ? v->name : "upstream", c.rows, c.x, b, a, sp * a / 100.0});
    if (!g_json) return;
    std::fprintf(g_json, "{\"type\":\"case\",\"emulated\":%s,\"part\":\"%s\",\"case\":\"%s\",\"rows\":%d,\"x\":%.0f,\"variant\":\"%s\",\"numerics\":\"%s\"",
                 g_emu ? "true" : "false", part.c_str(), c.name.c_str(), c.rows, c.x, v ? v->name.c_str() : "upstream", v ? class_name(numerics(*v)) : "");
    std::fprintf(g_json, ",\"median_ms\":%.6f,\"control_ms\":%.6f,\"delta_pct\":%.3f,\"spread_pct\":%.3f,\"verdict\":\"%s\",\"bytes\":%.0f,\"read_gbs\":%.1f"
                 ",\"output\":\"%s\",\"words_differ\":%llu,\"max_rel_err\":%.3g", b, a, v ? gain : 0.0, sp, verdict, c.bytes, g_read_gbs, bits.c_str(),
                 static_cast<unsigned long long>(words), err);
    json_samples("samples_ms", ms);
    if (v) json_samples("control_samples_ms", ctl);
    std::fprintf(g_json, "}\n"); std::fflush(g_json);
}

void measure(const std::string& part, const Case& c) {
    if (g_opt.budget > 0 && seconds() > g_opt.budget) { ++g_skipped; std::printf("%-34s %6d  skipped, the time budget is used up\n", c.name.c_str(), c.rows); return; }
    ++g_cases;
    std::vector<AfKnob> touched;
    for (const auto& v : c.vars) for (const auto& s : v.set) if (std::find(touched.begin(), touched.end(), s.knob) == touched.end()) touched.push_back(s.knob);
    auto apply = [&](const Variant* v) {
        for (AfKnob k : touched) af_set(k, af_info(k).off);
        if (v) for (const auto& s : v->set) if (!af_set(s.knob, s.value)) die("%s=%lld is out of range", af_info(s.knob).name, static_cast<long long>(s.value));
    };
    struct Arm { const Variant* v; cudaGraph_t g = nullptr; cudaGraphExec_t ex = nullptr; };
    auto body = [&](const Arm& a) { (a.v && a.v->run ? a.v->run : c.run)(); };
    auto launch = [&](const Arm& a) { if (a.ex) NC_CUDA_CHECK(cudaGraphLaunch(a.ex, g_s)); else { apply(a.v); body(a); } };
    auto open = [&](Arm& a) {
        apply(a.v);
        if (c.prep) c.prep();
        body(a);                        // allocates what the launchers keep, before a capture forbids it
        NC_CUDA_CHECK(cudaStreamSynchronize(g_s));
        if (!c.graph) return;
        NC_CUDA_CHECK(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeThreadLocal));
        body(a);
        NC_CUDA_CHECK(cudaStreamEndCapture(g_s, &a.g));
        NC_CUDA_CHECK(cudaGraphInstantiate(&a.ex, a.g, 0));
    };
    Arm ctl{nullptr};
    open(ctl);
    std::vector<Arm> arms;
    for (const auto& v : c.vars) { arms.push_back({&v}); open(arms.back()); }

    // Outputs: control twice, then every variant once. The scorer fills a list in the order of its atomics, and equal scores compete for the last
    // place in that order too, so upstream does not repeat its lists. AF_STRICT_SUMS puts every list into one order behind the same kernels and
    // counts those that are no top-k. A captured graph keeps the kernels of its capture, there only the sets are compared.
    const bool strict = !c.graph && std::any_of(c.outs.begin(), c.outs.end(), [](const Output& o) { return o.set_row != 0; });
    const bool values = std::any_of(c.outs.begin(), c.outs.end(), [](const Output& o) { return o.set_row == 0; });
    const int64_t strict_before = af(AF_STRICT_SUMS);
    if (strict) af_set(AfKnob::AF_STRICT_SUMS, 1);
    auto produce = [&](const Arm& a) {
        for (const auto& o : c.outs) if (!o.keep) NC_CUDA_CHECK(cudaMemsetAsync(o.p, 0x5A, o.bytes, g_s));     // nothing stale can look right
        if (c.prep) c.prep();
        launch(a);
        if (c.post) c.post();
        NC_CUDA_CHECK(cudaStreamSynchronize(g_s));
    };
    struct Seen { uint64_t words = 0, order = 0; uint32_t rows = 0, wrong = 0; double err = 0.0; std::string where; };       // where: outputs that differ
    auto differs = [strict](const Seen& s) { return s.words != 0 || s.rows != 0 || s.wrong != 0 || (strict && s.order != 0); };
    std::vector<Seen> seen(arms.size() + 1);
    {
        Pool m;
        std::vector<uint8_t*> ref;
        for (const auto& o : c.outs) ref.push_back(m.get<uint8_t>(o.bytes));
        Diff* d = m.get<Diff>(1);
        auto look = [&](const Arm& a, Seen& most) {
            const uint32_t wrong = strict ? af_strict_stats().wrong : 0;
            produce(a);
            Seen s;
            if (strict) s.wrong = af_strict_stats().wrong - wrong;
            for (size_t i = 0; i < c.outs.size(); ++i) {
                const auto& o = c.outs[i];
                NC_CUDA_CHECK(cudaMemsetAsync(d, 0, sizeof(Diff), g_s));
                bench_diff_kernel<<<slices(o.bytes), 512, 0, g_s>>>(reinterpret_cast<uint32_t*>(ref[i]), static_cast<uint32_t*>(o.p), o.bytes, o.type, d);
                if (o.set_row) bench_set_diff_kernel<<<static_cast<int>(o.bytes / 4 / o.set_row), 256, 0, g_s>>>(reinterpret_cast<int32_t*>(ref[i]), static_cast<int32_t*>(o.p), o.set_row, d);
                const Diff h = down(d, 1)[0];
                float e, r; std::memcpy(&e, &h.err, 4); std::memcpy(&r, &h.ref, 4);
                (o.set_row ? s.order : s.words) += h.words; s.rows += h.rows;
                if (r > 0.0f) s.err = std::max(s.err, static_cast<double>(e) / r);
                if ((h.words != 0 || h.rows != 0) && c.outs.size() > 1) s.where += (s.where.empty() ? " in " : ", ") + std::string(o.name);
            }
            if (!s.where.empty()) most.where = s.where;
            most.words = std::max(most.words, s.words); most.order = std::max(most.order, s.order); most.rows = std::max(most.rows, s.rows); most.wrong = std::max(most.wrong, s.wrong); most.err = std::max(most.err, s.err);
        };
        if (!c.outs.empty()) {
            produce(ctl);
            for (size_t i = 0; i < c.outs.size(); ++i) NC_CUDA_CHECK(cudaMemcpyAsync(ref[i], c.outs[i].p, c.outs[i].bytes, cudaMemcpyDeviceToDevice, g_s));
            look(ctl, seen[0]);
            bool suspect = false;
            for (size_t i = 0; i < arms.size(); ++i) {
                look(arms[i], seen[i + 1]);
                suspect = suspect || (numerics(*arms[i].v) == AfNum::SAME_BITS && differs(seen[i + 1]));
            }
            for (int i = 0; suspect && i < 8 && !differs(seen[0]); ++i) look(ctl, seen[0]);
            for (int i = 0; suspect && i < 3 && differs(seen[0]); ++i) look(ctl, seen[0]);      // the most words that the control changes
        }
    }
    if (strict) af_set(AfKnob::AF_STRICT_SUMS, strict_before);
    const bool repeats = !differs(seen[0]);
    auto bits = [&](const Seen& s, const Variant* v) -> std::string {
        char t[300];
        if (c.outs.empty()) return "";
        if (!differs(s)) return strict ? "same bits with AF_STRICT_SUMS" : s.order == 0 ? "same bits" : "same sets, other order";
        int n = 0;
        if (values) n += std::snprintf(t, sizeof t, "%llu words differ%s, max err %.1e", static_cast<unsigned long long>(s.words), s.where.c_str(), s.err);
        if (s.rows || !values) n += std::snprintf(t + n, sizeof t - n, "%s%u top-k sets differ%s", n ? ", " : "", s.rows, values ? "" : s.where.c_str());
        if (strict) n += std::snprintf(t + n, sizeof t - n, ", %u lists are no top-k", s.wrong);
        const bool many = !repeats && s.words > 4 * seen[0].words + 100;
        if (!v) std::snprintf(t + n, sizeof t - n, " between two control runs");
        else if (many) std::snprintf(t + n, sizeof t - n, " (%s)%s, the control never changed more than %llu", class_name(numerics(*v)), numerics(*v) == AfNum::SAME_BITS ? " WRONG" : "",
                                     static_cast<unsigned long long>(seen[0].words));
        else if (!repeats) std::snprintf(t + n, sizeof t - n, s.err > 10.0 * seen[0].err || s.rows > seen[0].rows || s.wrong > seen[0].wrong ? ", control varies far LESS" : ", control varies too");
        else std::snprintf(t + n, sizeof t - n, " (%s)%s", class_name(numerics(*v)), numerics(*v) == AfNum::SAME_BITS ? " WRONG" : "");
        if (v && numerics(*v) == AfNum::SAME_BITS) ++(repeats || many ? g_wrong : g_unjudged);
        return t;
    };

    static cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (!e0) { NC_CUDA_CHECK(cudaEventCreate(&e0)); NC_CUDA_CHECK(cudaEventCreate(&e1)); }
    auto sample = [&](const Arm& a) {
        if (c.prep) c.prep();
        flush_l2();
        NC_CUDA_CHECK(cudaEventRecord(e0, g_s));
        launch(a);
        NC_CUDA_CHECK(cudaEventRecord(e1, g_s));
        NC_CUDA_CHECK(cudaStreamSynchronize(g_s));
        float ms = 0.0f;
        NC_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return static_cast<double>(ms);
    };
    if (!g_opt.tiny) { sample(ctl); sample(ctl); }
    struct Pair { std::vector<double> a, b; };
    std::vector<Pair> res(arms.size());
    std::vector<double> all;
    if (arms.empty()) for (int i = 0; i < g_opt.repeat; ++i) all.push_back(sample(ctl));
    for (size_t k = 0; k < arms.size(); ++k) {
        if (!g_opt.tiny) sample(arms[k]);
        for (int i = 0; i < (g_opt.repeat + 1) / 2; ++i) {
            res[k].a.push_back(sample(ctl)); res[k].b.push_back(sample(arms[k])); res[k].b.push_back(sample(arms[k])); res[k].a.push_back(sample(ctl));
        }
        all.insert(all.end(), res[k].a.begin(), res[k].a.end());
    }
    report(part, c, nullptr, all, all, bits(seen[0], nullptr), seen[0].words, seen[0].err);
    for (size_t k = 0; k < arms.size(); ++k) report(part, c, arms[k].v, res[k].a, res[k].b, bits(seen[k + 1], arms[k].v), seen[k + 1].words, seen[k + 1].err);
    apply(nullptr);
    arms.push_back(ctl);
    for (auto& a : arms) if (a.ex) { NC_CUDA_CHECK(cudaGraphExecDestroy(a.ex)); NC_CUDA_CHECK(cudaGraphDestroy(a.g)); }
}

// ---- state of the machine -------------------------------------------------------------------------------------------
void gpu_state(const char* when) {
    static const bool have = !g_emu && std::system("command -v nvidia-smi >/dev/null 2>&1") == 0;
    std::string line = "no nvidia-smi";
    if (have) {
        for (int i = 0; i < 20; ++i) flush_l2(200);                              // about two seconds of load, so that the clocks are those of a run
        if (FILE* p = popen("timeout 20 nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw,clocks_event_reasons.active --format=csv,noheader 2>&1", "r")) {
            char buf[256] = "";
            if (std::fgets(buf, sizeof buf, p)) { line = buf; while (!line.empty() && (line.back() == '\n' || line.back() == '"')) line.pop_back(); }
            pclose(p);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(g_s));
    }
    for (char& ch : line) if (ch == '"' || ch == '\\') ch = '\'';
    std::printf("GPU %s: %s%s\n", when, line.c_str(), have ? " (temperature, SM clock, memory clock, power, reasons for lower clocks)" : "");
    if (g_json) { std::fprintf(g_json, "{\"type\":\"gpu\",\"when\":\"%s\",\"at_s\":%.1f,\"state\":\"%s\"}\n", when, seconds(), line.c_str()); std::fflush(g_json); }
}

std::vector<int> rows_between(int lo, int hi) { std::vector<int> r; for (int t : g_opt.rows) if (t >= lo && t <= hi) r.push_back(t); return r; }
std::vector<int> prefill_rows() { return rows_between(33, 1 << 30); }
std::vector<int> decode_rows() { return rows_between(1, 32); }
int max_rows() { return g_opt.rows.empty() ? 1 : *std::max_element(g_opt.rows.begin(), g_opt.rows.end()); }

// ---- (g) memory -----------------------------------------------------------------------------------------------------
void part_bandwidth() {
    Pool m;
    const size_t n = g_opt.tiny ? 4ULL << 20 : g_opt.quick ? 1ULL << 30 : 2ULL << 30;
    uint4 *a = reinterpret_cast<uint4*>(m.get<uint8_t>(n)), *b = reinterpret_cast<uint4*>(m.get<uint8_t>(n));
    fill(a, n, WORDS); fill(b, n, WORDS);
    for (const double t = seconds(); !g_opt.tiny && seconds() - t < (g_opt.quick ? 1.0 : 3.0);) { flush_l2(); NC_CUDA_CHECK(cudaStreamSynchronize(g_s)); }   // clocks up
    Case c;
    c.name = "read"; c.bytes = static_cast<double>(n);
    c.run = [&] { bench_read_kernel<<<slices(n), 512, 0, g_s>>>(a, n, 1, g_sink); };
    measure("bandwidth", c);
    g_read_gbs = g_records.empty() ? 0.0 : c.bytes / 1e6 / g_records.back().ms;
    c.name = "copy, read and write"; c.bytes = 2.0 * static_cast<double>(n);
    c.run = [&] { bench_copy_kernel<<<slices(n), 512, 0, g_s>>>(b, a, n); };
    c.outs = {{"copy", b, n, 'w'}};
    if (g_opt.wrong) c.vars = {{"one byte wrong on purpose", {}, [=] { bench_copy_kernel<<<slices(n), 512, 0, g_s>>>(b, a, n); NC_CUDA_CHECK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(b) + n / 2, 0x5A, 1, g_s)); }}};
    measure("bandwidth", c);
    c.vars.clear();
    if (g_opt.wrong) {                                                           // the control looks stable twice, its fifth run differs
        auto calls = std::make_shared<int>(0);
        Case k = c;
        k.name = "copy that varies now and then";
        auto copy = [=](bool flip) { bench_copy_kernel<<<slices(n), 512, 0, g_s>>>(b, a, n); if (flip) NC_CUDA_CHECK(cudaMemsetAsync(b, 0x5A, 1, g_s)); };
        k.run = [=] { copy(++*calls % 5 == 0); };
        k.vars = {{"differs in the same byte", {}, [=] { copy(true); }},
                  {"differs in 1,024 words", {}, [=] { copy(false); NC_CUDA_CHECK(cudaMemsetAsync(b, 0x5A, 4096, g_s)); }}};
        measure("bandwidth", k);
    }
    c.name = "cudaMemcpy, read and write";
    c.run = [&] { NC_CUDA_CHECK(cudaMemcpyAsync(b, a, n, cudaMemcpyDeviceToDevice, g_s)); };
    measure("bandwidth", c);
    if (!g_opt.only.empty() && std::find(g_opt.only.begin(), g_opt.only.end(), "gdp") == g_opt.only.end()) return;
    c.outs.clear();
    c.name = "L2 read, 8 MiB again and again"; c.bytes = 96.0 * (8 << 20);
    c.run = [&] { bench_l2_kernel<<<g_opt.tiny ? 2 : 96, 256, 0, g_s>>>(a, 8 << 20, g_sink); };
    if (!g_opt.tiny) measure("bandwidth", c);
    c.name = "TF32 mma, 1 ms = 4 clocks per SM"; c.bytes = 0.0;                   // 16 warps per SM, 39,064 products each, at 2.5 GHz
    c.run = [&] { bench_tf32_kernel<<<g_opt.tiny ? 2 : 96, 256, 0, g_s>>>(g_opt.tiny ? 8 : 39064 / 4, 1.0f, g_sink); };
    measure("bandwidth", c);
}

// ---- (a) routed experts ---------------------------------------------------------------------------------------------
struct Routing { int32_t* ids; float* wts; std::vector<int32_t> host; };
// Ten different experts per row, drawn without replacement with the popularity exp(sigma * normal).
Routing routing(Pool& m, int T, double sigma) {
    std::mt19937_64 g(97);
    std::normal_distribution<double> nd(0.0, sigma);
    std::vector<double> p(g_dim.E);
    for (auto& x : p) x = sigma > 0 ? std::exp(nd(g)) : 1.0;
    std::discrete_distribution<int> d(p.begin(), p.end());
    Routing r;
    r.host.resize(static_cast<size_t>(T) * 10);
    for (int t = 0; t < T; ++t) {
        int32_t* row = &r.host[static_cast<size_t>(t) * 10];
        for (int k = 0; k < 10;) { const int e = d(g); if (std::find(row, row + k, e) == row + k) row[k++] = e; }
    }
    r.ids = m.up(r.host);
    r.wts = m.get<float>(r.host.size()); fill(r.wts, r.host.size() * 4, F32_UNIFORM, 0.05f, 0.35f);
    return r;
}

std::vector<Variant> expert_variants(int T) {
    using K = AfKnob;
    const Setting m1{K::AF_MOE_M128, 1}, m2{K::AF_MOE_M128, 2}, epi{K::AF_MOE_EPI_FAST, 1}, bound{K::AF_MOE_CHUNK_BOUND, 1};
    if (T >= 256) {     // CHUNK_BOUND cannot act here: 10 T slots are more than the chunk bound of upstream
        std::vector<Variant> v = {{"M128=1", {m1}}, {"M128=2", {m2}}, {"EPI_FAST", {epi}}, {"M128=2 CHASE=8", {m2, {K::AF_MOE_CHASE, 8}}}};
        if (!g_opt.quick) {
            v.push_back({"M128=2 W1=1", {m2, {K::AF_MOE_M128_W1, 1}}});
            v.push_back({"M128=2 W2=1", {m2, {K::AF_MOE_M128_W2, 1}}});
            v.push_back({"M128=2 CHASE=64", {m2, {K::AF_MOE_CHASE, 64}}});
            v.push_back({"M128=2 CHASE=8 ring 16", {m2, {K::AF_MOE_CHASE, 8}, {K::AF_MOE_CHASE_RING, 16}}});
            v.push_back({"M128=2 CHASE=8 lag 2", {m2, {K::AF_MOE_CHASE, 8}, {K::AF_MOE_CHASE_LAG, 2}}});
        }
        v.push_back({"all", {m2, epi, bound, {K::AF_MOE_CHASE, 8}}});
        return v;
    }
    if (T < 17) return {};
    const Setting low{K::AF_MOE_M128_MIN_T, 17};
    return {{"EPI_FAST", {epi}}, {"CHUNK_BOUND", {bound}}, {"EPI_FAST CHUNK_BOUND", {epi, bound}}, {"M128=1 MIN_T=17", {m1, low}}, {"M128=2 MIN_T=17", {m2, low}},
            {"all, MIN_T=17", {m2, low, epi, bound}}};
}

void part_experts() {
    Pool m;
    const int B = g_dim.B, E = g_dim.E, L = g_dim.L, D = g_dim.D, T_max = max_rows();
    // Experts of the full width. A narrower layer reads the front of the same buffers: [E, H/16, L/16, 28] words of random data.
    MoeRoutedWeights full{};
    full.is_fitq2 = true; full.num_experts = E; full.hidden_dim = g_dim.H; full.latent_dim = L;
    const size_t e = E, H0 = g_dim.H, tiles = e * (H0 / 16) * (L / 16) * 28;
    const float s1 = static_cast<float>(code_unit(FitqCode::FQ3P5) / std::sqrt(static_cast<double>(L)));
    const float s2 = static_cast<float>(code_unit(FitqCode::FQ3P5) / std::sqrt(1.5 * static_cast<double>(H0)));
    full.fitq_w1_streams = m.get<uint32_t>(tiles); fill(full.fitq_w1_streams, tiles * 4, WORDS);
    full.fitq_w2_streams = m.get<uint32_t>(tiles); fill(full.fitq_w2_streams, tiles * 4, WORDS);
    full.fitq_w1_srow = m.get<float>(e * H0); fill(full.fitq_w1_srow, e * H0 * 4, F32_UNIFORM, 0.8f * s1, 1.2f * s1);
    full.fitq_w2_srow = m.get<float>(e * L); fill(full.fitq_w2_srow, e * L * 4, F32_UNIFORM, 0.8f * s2, 1.2f * s2);
    for (auto x : {std::make_pair(&full.fitq_w1_sign_in, static_cast<size_t>(L) / 32), std::make_pair(&full.fitq_w1_sign_out, e * (H0 / 32)),
                   std::make_pair(&full.fitq_w2_sign_in, e * (H0 / 32)), std::make_pair(&full.fitq_w2_sign_out, e * (L / 32))}) {
        *x.first = m.get<uint32_t>(x.second); fill(*x.first, x.second * 4, WORDS);
    }
    const LinearWeight gate = dense_bf16(m, E, D), down_w = fitq(m, L, D, FitqCode::FQ5, 1.0);
    float* bias = m.get<float>(E); fill(bias, E * 4ULL, F32_UNIFORM, -0.1f, 0.1f);

    // Scratch sizes of allocate_scratchpads()
    const size_t slots = static_cast<size_t>(B) * 10;
    auto* normed = normal(m, static_cast<size_t>(T_max) * D);
    auto* x      = normal(m, static_cast<size_t>(T_max) * L);
    auto* down_o = m.get<bf16>(static_cast<size_t>(T_max) * L);
    auto* latent = m.zero<bf16>(static_cast<size_t>(B) * L);
    auto* inter  = m.zero<bf16>(slots * H0 / 2);                                 // int8 rows, half of the BF16 buffer of the engine
    auto* xg     = m.zero<bf16>(slots * 2);
    auto* og     = m.zero<bf16>(slots * (((static_cast<size_t>(L) >> 7) * 164 + 31) & ~size_t(31)) / 2);
    auto* acc    = m.zero<float>(static_cast<size_t>(std::min(B, 2048)) * L);
    auto* gidx   = m.zero<int32_t>(slots);
    auto* gwt    = m.zero<float>(slots);
    auto* logits = m.get<float>(static_cast<size_t>(T_max) * E);
    auto* ids_o  = m.get<int32_t>(slots);
    auto* wts_o  = m.get<float>(slots);
    auto* wdq    = m.get<bf16>(g_dim.w_dequant / 2);
    const Routing skew = routing(m, T_max, 1.0), flat = routing(m, T_max, 0.0);

    auto expert_case = [&](const char* kind, const Routing& r, int T, int H) {
        MoeRoutedWeights w = full; w.hidden_dim = H;
        std::vector<int> n(E, 0);
        for (int i = 0; i < T * 10; ++i) ++n[r.host[i]];
        const int uniq = E - static_cast<int>(std::count(n.begin(), n.end(), 0)), top = *std::max_element(n.begin(), n.end());
        Case c;
        c.name = std::string("experts ") + kind + (H == g_dim.H ? "" : " width " + std::to_string(H));
        c.rows = T; c.x = H; c.graph = T <= 32; c.vars = expert_variants(T);
        if (g_opt.tiny && T > 32 && c.vars.size() > 1 && (kind[0] == 'f' || H != g_dim.H)) c.vars.erase(c.vars.begin(), c.vars.end() - 1);
        c.bytes = 2.0 * uniq * (H / 16.0) * (L / 16.0) * 112 + 2.0 * T * 10 * H + T * 10.0 * L * (T >= 256 ? 1.29 : 0.0) + 2.0 * T * L;
        const bool defer = T >= 512;                                             // NC_FITQ2_OVERLAP_RED_SH: the reduction moves to the RDMA stream
        const bool floats = T <= 16 && (T < 5 || T > 8);                         // skip_f32_cvt_this_blk: the all-reduce of the engine takes the float sums
        c.run = [=] {
            bool deferred = false;
            launch_moe_mxfp4_latent(x, r.ids, r.wts, w, inter, acc, latent, T, CLAMP, g_s, wdq, g_dim.w_dequant, xg, og, gidx, gwt, floats, defer ? &deferred : nullptr);
        };
        if (defer) c.post = [=] { launch_moe_fitq2_reduce_og10(og, reinterpret_cast<int32_t*>(xg), r.ids, w, latent, T, 8, g_s); };
        if (floats) c.outs = {{"latent", acc, static_cast<size_t>(T) * L * 4, 'f'}};
        else        c.outs = {{"latent", latent, static_cast<size_t>(T) * L * 2, 'h'}};
        if (H == g_dim.H) std::printf("  %s, %d rows: %d of %d experts in use, %d slots in the busiest one%s\n", c.name.c_str(), T, uniq, E, top,
                                      T >= 256 ? ". CHUNK_BOUND cannot act here, CHASE, W1 and W2 need M128" : "");
        measure("experts", c);
        if (!defer || H != g_dim.H || kind[0] != 's') return;
        c.run(); c.vars.clear(); c.post = nullptr;
        c.name = "expert output reduction"; c.bytes = T * 10.0 * L * 1.29 + 2.0 * T * L;
        c.run = [=] { launch_moe_fitq2_reduce_og10(og, reinterpret_cast<int32_t*>(xg), r.ids, w, latent, T, 8, g_s); };
        measure("experts", c);
    };
    auto router_case = [&](int T) {
        Case c;
        c.name = "router and routed_down"; c.rows = T; c.graph = T <= 32;
        // Decode: this rank's half of the experts and of the latent columns, as run_routed_moe_pre_ar_sharded_post()
        const LinearWeight half = rows_of(down_w, 0, std::max(128, L / 2));
        LinearWeight gate_half = gate; gate_half.N = E / 2;
        c.bytes = (T <= 32 ? 0.5 : 1.0) * (gate.data_bytes() + down_w.data_bytes()) + 2.0 * T * D;
        c.run = [=] {
            if (T <= 16) { launch_fitq_dual_gate_down(normed, static_cast<const bf16*>(gate.data), logits, E / 2, half, down_o, T, g_s); return; }
            const LinearWeight &gw = T <= 32 ? gate_half : gate, &dw = T <= 32 ? half : down_w;
            launch_linear_f32_out(normed, gw, logits, T, g_s);
            if (T > 32) launch_sigmoid_bias_topk(logits, bias, ids_o, wts_o, T, E, 10, 3.16f, g_s, true);
            launch_linear(g_lt, normed, dw, down_o, wdq, g_dim.w_dequant, T, false, g_s);
        };
        c.outs = {{"latent", down_o, static_cast<size_t>(T) * (T <= 32 ? half.N : L) * 2, 'h'}};
        measure("experts", c);
    };
    auto pre = prefill_rows();
    std::sort(pre.rbegin(), pre.rend());                                         // the largest chunk decides, so it comes first
    for (int T : pre) { expert_case("skewed", skew, T, g_dim.H); expert_case("flat", flat, T, g_dim.H); router_case(T); }
    if (!pre.empty()) for (const auto& w : kExpertWidths) {
        const int H = g_dim.H == 3584 ? w.first : g_dim.H / 2;
        if (H == g_dim.H || (g_opt.quick && H != 1536)) continue;
        expert_case("skewed", skew, pre[0], H);
        if (g_opt.tiny) break;
    }
    for (int T : decode_rows()) { expert_case("skewed", skew, T, g_dim.H); expert_case("flat", flat, T, g_dim.H); router_case(T); }
}

// ---- (b) shared expert and dense FFN --------------------------------------------------------------------------------
void part_ffn() {
    Pool m;
    const int D = g_dim.D, T_max = max_rows();
    const double g2 = 1.0 / std::sqrt(1.5);                                      // the mean square of the squared ReLU is 1.5
    // The resident INT8 copies that fit upstream's budget on a Spark: shared w1, dense w1 and w2. Shared w2 is expanded in every pass.
    const LinearWeight sw1 = fitq(m, g_dim.SH, D, FitqCode::FQ5, 1.0, true, true), sw2 = fitq(m, D, g_dim.SH, FitqCode::FQ5, g2);
    const LinearWeight dw1 = fitq(m, g_dim.DH, D, FitqCode::FQ5, 1.0, true, true), dw2 = fitq(m, D, g_dim.DH, FitqCode::FQ5, g2, true, true);
    const Residual att = residual(m), ffn = residual(m);
    const bf16* norm = uniform(m, D, 0.9f, 1.1f);
    const size_t n = static_cast<size_t>(T_max) * D;
    bf16 *wide = normal(m, n * STREAMS), *mixed = normal(m, n, 0.5f), *out = m.get<bf16>(n), *wdq = m.get<bf16>(g_dim.w_dequant / 2);
    for (int T : prefill_rows()) {
        Case c;
        c.name = "shared expert pair"; c.rows = T;
        c.bytes = sw1.data_bytes() * 1.6 + sw2.data_bytes() + 2.0 * T * D * (STREAMS + 2);
        c.run = [=] { launch_fitq_wide_write_read_rmsnorm_ffn_pair(wide, mixed, att.write, att.keep, FORGET, ffn.read, norm, STREAMS, EPS, sw1, sw2, out, T, CLAMP, g_s,
                                                                    wdq, g_dim.w_dequant, false); };
        c.outs = {{"out", out, static_cast<size_t>(T) * D * 2, 'h'}};
        const auto variants = [] {
            auto v = tiles({8, 11, 26, 43});
            for (int g : {16, 24}) v.push_back(tile(0, g, 2048, AfKnob::AF_FFN_PIPE));        // 4 and 8 blocks are too few on a GX10
            v.push_back(tile(11, 16, 2048, AfKnob::AF_FFN_PIPE));
            return v;
        }();
        c.vars = variants;
        measure("ffn", c);
        c.vars.clear();

        auto dense = [=](int r0, int r1) {
            const size_t o = static_cast<size_t>(r0) * D;
            launch_fitq_wide_write_read_rmsnorm_ffn_pair(wide + o * STREAMS, mixed + o, att.write, att.keep, FORGET, ffn.read, norm, STREAMS, EPS, dw1, dw2, out + o,
                                                         r1 - r0, CLAMP, g_s, nullptr, 0, false);
        };
        const int split = T > 2 * PAIR_ROWS ? (T >= 3072 ? 2 : 1) * PAIR_ROWS : T / 2;
        c.name = "dense FFN pair";
        c.bytes = (dw1.data_bytes() + dw2.data_bytes()) * 1.6 + 2.0 * T * D * (STREAMS + 2);
        c.run = [=] { dense(0, split); dense(split, T); };
        const AfTrainPlan plan = af_train_plan_rows(T, 4 * PAIR_ROWS, PAIR_ROWS);
        if (plan.n >= 2) c.vars = {{"AR_TRAIN=4 stripes", {}, [=] { for (int s = 0; s < plan.n; ++s) dense(plan.row_begin(s), plan.row_end[s]); }}};
        c.vars.insert(c.vars.end(), variants.begin(), variants.end());
        measure("ffn", c);
    }
    for (int T : decode_rows()) {
        Case c;
        c.graph = true; c.rows = T;
        c.outs = {{"out", out, static_cast<size_t>(T) * D * 2, 'h'}};
        // The all-reduce before the pair leaves its input rotated and quantized. Here an untimed pass of the whole pair does that, with its output
        // elsewhere, and the sums that the second half of the pair adds to start at zero again. The emulator run compares with the whole pair.
        auto pair = [&](const char* name, const LinearWeight& p1, const LinearWeight& p2) {
            uint32_t* q; float *qs, *q_sum, *q_sum2;
            get_fitq_a8_buffers(g_s, q, qs, q_sum, q_sum2);
            c.name = name; c.bytes = static_cast<double>(p1.data_bytes() + p2.data_bytes());
            c.prep = [=] { launch_fitq_ffn_pair(mixed, p1, p2, wide, T, CLAMP, g_s); NC_CUDA_CHECK(cudaMemsetAsync(q_sum2, 0, T * sizeof(float), g_s)); };
            c.run  = [=] { launch_fitq_ffn_pair_prequant(p1, p2, out, T, CLAMP, g_s); };
            if (g_opt.tiny) c.vars = {{"the whole pair", {}, [=] { launch_fitq_ffn_pair(mixed, p1, p2, out, T, CLAMP, g_s); }}};
            measure("ffn", c);
        };
        pair("shared expert pair", sw1, sw2);
        pair("dense FFN pair", dw1, dw2);
    }
}

// ---- (c) routed_up, wide residual, projections of the next mixer ------------------------------------------------------
struct Window3 {                                                                 // arguments of emit_wide_a8_and_mixer() in src/engine.cu
    bf16* wide; const bf16 *u1, *u2, *ext;
    Residual r1, r2, rd1, rd2;
    const bf16 *n1, *n2;
    LinearWeight main, aux;
    const uint4* optc;
    bf16 *y_main, *y_aux, *o2, *tile;
    bool keep_rows;
};
enum { WIDE_PASS = 1, PROJECTION = 2 };
void window3(const Window3& w, int gr0, int rows, int max_tile, int parts = WIDE_PASS | PROJECTION, int cut = 0) {      // cut: rows per pass, 0 as upstream
    const int D = g_dim.D;
    if (parts == (WIDE_PASS | PROJECTION) && cut == 0) {
        const size_t g0 = static_cast<size_t>(gr0), d0 = g0 * D;
        if (af_win3_pipe(AfWin3{w.wide + d0 * STREAMS, w.u1 ? w.u1 + d0 : nullptr, w.r1.write, w.r1.keep, w.u2 + d0, w.ext ? w.ext + d0 : nullptr, w.r2.write, w.r2.keep, FORGET,
                                w.rd1.read, w.n1, w.rd2.read, w.n2, w.o2 + d0, &w.main, w.optc, w.y_main + g0 * w.main.N, &w.aux, w.y_aux + g0 * w.aux.N,
                                w.keep_rows ? w.tile + d0 : w.tile, w.keep_rows, STREAMS, EPS}, rows, max_tile, g_lt, g_s)) return;
    }
    uint32_t* aq = nullptr; float *asc = nullptr, *asum = nullptr;
    int m_big = 0;
    launch_fitq_get_pf_a8_ptrs(g_s, w.main.K, rows, aq, asc, asum, m_big);
    if (cut > 0) m_big = std::min(m_big, cut);
    const int tile_k = std::min(max_tile, m_big);
    for (int m0 = 0; m0 < rows; m0 += m_big) {
        const int mb = std::min(m_big, rows - m0);
        for (int k0 = 0; k0 < mb && (parts & WIDE_PASS); k0 += tile_k) {
            const int kb = std::min(tile_k, mb - k0), gr = gr0 + m0 + k0;
            const size_t gd = static_cast<size_t>(gr) * D;
            bf16* out1 = w.keep_rows ? w.tile + gd : w.tile;
            launch_fitq_wide_write_dual_read_rmsnorm_a8(w.wide + gd * STREAMS, w.u1 ? w.u1 + gd : nullptr, w.r1.write, w.r1.keep, w.u2 + gd, w.ext ? w.ext + gd : nullptr,
                w.r2.write, w.r2.keep, FORGET, w.rd1.read, w.n1, w.main.fitq_sign_in, aq + static_cast<size_t>(k0) * (w.main.K >> 2), asc + static_cast<size_t>(k0) * (w.main.K >> 7),
                asum + k0, out1, w.rd2.read, w.n2, w.o2 + gd, kb, D, STREAMS, EPS, g_s);
            launch_linear(g_lt, out1, w.aux, w.y_aux + static_cast<size_t>(gr) * w.aux.N, nullptr, 0, kb, false, g_s);
        }
        if (parts & PROJECTION) launch_fitq_linear_prequant(aq, asc, asum, w.main, w.optc, w.y_main + static_cast<size_t>(gr0 + m0) * w.main.N, mb, false, g_s);
    }
}
int win3_split(int T) {
    int p = T >= 15360 ? 12 : T >= 11264 ? 10 : T >= 6656 ? 6 : T >= 4608 ? 5 : T >= 3072 ? 3 : 1;
    p = std::max(1, std::min(p, T / PAIR_ROWS - 1));
    return std::min(p * PAIR_ROWS, T / 2);
}

void part_trunk() {
    Pool m;
    const int D = g_dim.D, L = g_dim.L, T_max = max_rows();
    const LinearWeight up = fitq(m, D, L, FitqCode::FQ5, 1.0);
    const Residual r1 = residual(m), r2 = residual(m), n1 = residual(m), n2 = residual(m);
    const bf16 *rnorm = uniform(m, L, 0.9f, 1.1f), *w1 = uniform(m, D, 0.9f, 1.1f), *w2 = uniform(m, D, 0.9f, 1.1f);
    const size_t n = static_cast<size_t>(T_max) * D;
    bf16 *lat = normal(m, static_cast<size_t>(T_max) * L), *upd = normal(m, n, 0.5f), *upd2 = normal(m, n, 0.5f), *ext = normal(m, n, 0.5f);
    bf16 *wide0 = normal(m, n * STREAMS), *wide = m.get<bf16>(n * STREAMS), *na = m.get<bf16>(n), *nb = m.get<bf16>(n), *wdq = m.get<bf16>(g_dim.w_dequant / 2);
    const auto pre = prefill_rows();
    if (!pre.empty()) {
        const LinearWeight qkvg = fitq(m, QKVG, D, FitqCode::FQ5, 1.0), db = dense_bf16(m, DB, D), qkv = fitq(m, SMQA_QKV, D, FitqCode::FQ5, 1.0), kw = dense_bf16(m, KW, D);
        bf16 *y_main = m.get<bf16>(static_cast<size_t>(T_max) * QKVG), *y_aux = m.get<bf16>(static_cast<size_t>(T_max) * std::max(DB, KW));
        for (int T : pre) {
            const size_t bytes = static_cast<size_t>(T) * D * 2;
            Case c;
            c.name = "routed_up"; c.rows = T; c.bytes = up.data_bytes() + 2.0 * T * (D + L);
            c.run = [=] { launch_fitq_rmsnorm_linear(lat, rnorm, EPS, up, na, T, g_s, wdq, g_dim.w_dequant); };
            c.outs = {{"out", na, bytes, 'h'}};
            c.vars = tiles({8, 11, 26});
            measure("trunk", c);

            for (int smqa = 0; smqa < 2; ++smqa) {
                // Before a GDP mixer: lazy write of the mixer output, shared expert and routed_up. Before SMQA: a GDP block without FFN.
                Window3 w{wide, smqa ? nullptr : upd, upd2, smqa ? nullptr : ext, r1, r2, n1, n2, w1, w2, smqa ? qkv : qkvg, smqa ? kw : db, nullptr, y_main, y_aux, nb, na, smqa != 0};
                const bool expand = T >= 1536 && static_cast<size_t>(w.main.N) * w.main.K <= g_dim.w_dequant;
                if (expand) w.optc = reinterpret_cast<const uint4*>(wdq);
                const int split = win3_split(T), tile0 = std::min(1024, split);
                auto pass = [=] { if (expand) launch_fitq_expand_optc_s8(w.main, reinterpret_cast<uint4*>(wdq), g_s); };
                Case k;
                k.name = smqa ? "wide write, SMQA projections" : "wide write, GDP projections"; k.rows = T;
                k.bytes = w.main.data_bytes() + w.aux.data_bytes() + 2.0 * T * (2.0 * STREAMS * D + (smqa ? 3 : 4) * D + w.main.N + w.aux.N);
                k.prep = [=] { NC_CUDA_CHECK(cudaMemcpyAsync(wide, wide0, bytes * STREAMS, cudaMemcpyDeviceToDevice, g_s)); };
                k.run  = [=] { pass(); window3(w, 0, split, tile0); window3(w, split, T - split, 1024); };
                k.outs = {{"wide", wide, bytes * STREAMS, 'h'}, {"main", y_main, static_cast<size_t>(T) * w.main.N * 2, 'h'}, {"aux", y_aux, static_cast<size_t>(T) * w.aux.N * 2, 'h'},
                          {"normed", nb, bytes, 'h'}};
                uint32_t* aq; float *asc, *asum; int big0 = 0, big1 = 0;
                launch_fitq_get_pf_a8_ptrs(g_s, D, split, aq, asc, asum, big0);
                launch_fitq_get_pf_a8_ptrs(g_s, D, T - split, aq, asc, asum, big1);
                // Stripes as in the engine. AF_WIN3_PIPE looks at one stripe at a time and leaves those alone that are not longer than AF_WIN3_ROWS
                for (int pairs : {4, 8}) {
                    const AfTrainPlan plan = af_train_plan_tiles(T, split, big0, tile0, big1, 1024, pairs * PAIR_ROWS, PAIR_ROWS);
                    if (plan.n < 2) continue;
                    const auto train = [=] { pass(); for (int s = 0; s < plan.n; ++s) window3(w, plan.row_begin(s), plan.row_end[s] - plan.row_begin(s), 1024); };
                    if (pairs == 4) k.vars.push_back({"AR_TRAIN=4 stripes", {}, train});
                    for (int mask : {0, 26}) {
                        Variant v = tile(mask, 12, 1024);
                        v.name = "TRAIN=" + std::to_string(pairs) + " " + v.name; v.run = train;
                        k.vars.push_back(v);
                    }
                }
                // Upstream's loop without a pipeline, only its passes have 2,048 rows, so that the BF16 GEMM behind the wide pass gets other groups of
                // rows. It has to change the 180 (GDP) and 302 (SMQA) words of aux that the pipeline changed when it still had cuts of its own
                k.vars.push_back({"other cuts, no PIPE", {}, [=] { pass(); window3(w, 0, split, tile0, WIDE_PASS | PROJECTION, 2048);
                                                                   window3(w, split, T - split, 1024, WIDE_PASS | PROJECTION, 2048); }, AfNum::PREFILL_NUM});
                // GX10, 16,384 rows: 4 to 8 blocks are too few (the pass becomes the longer part), 24 too many. One tile knob serves all
                // projections, so the pipeline has to win beside the tile that the FFN pairs want, too
                for (int mask : {8, 11, 26, 35}) k.vars.push_back(tile(mask));
                for (int g : {10, 12, 14, 16}) k.vars.push_back(tile(0, g, 1024));
                for (int mask : {8, 11, 26}) k.vars.push_back(tile(mask, 12, 1024));
                k.vars.push_back(tile(26, 16, 1024));
                for (int mask : {0, 26}) k.vars.push_back(tile(mask, 12, 2048));
                measure("trunk", k);
            }
        }
    }
    // Decode fuses the wide residual with the all-reduce. The local kernel stands in for it.
    const LinearWeight up_half = rows_of(up, 0, D / 2);
    for (int T : decode_rows()) {
        Case c;
        c.graph = true; c.rows = T;
        c.name = "routed_up, half of the rows"; c.bytes = static_cast<double>(up_half.data_bytes());
        c.run = [=] { launch_fitq_rmsnorm_linear(lat, rnorm, EPS, up_half, na, T, g_s); };
        c.outs = {{"out", na, static_cast<size_t>(T) * up_half.N * 2, 'h'}};
        measure("trunk", c);
        c.name = "wide write, two reads"; c.bytes = 2.0 * T * D * (2 * STREAMS + 4);
        c.prep = [=] { NC_CUDA_CHECK(cudaMemcpyAsync(wide, wide0, static_cast<size_t>(T) * D * STREAMS * 2, cudaMemcpyDeviceToDevice, g_s)); };
        c.run = [=] { launch_wide_write_dual_read_rmsnorm(wide, upd, ext, r1.write, r1.keep, FORGET, n1.read, w1, na, n2.read, w2, nb, T, D, STREAMS, EPS, g_s); };
        c.outs = {{"wide", wide, static_cast<size_t>(T) * D * STREAMS * 2, 'h'}, {"a", na, static_cast<size_t>(T) * D * 2, 'h'}, {"b", nb, static_cast<size_t>(T) * D * 2, 'h'}};
        measure("trunk", c);
    }
}

// ---- (c2) the projections with 5 bit weights, part by part ------------------------------------------------------------
void part_optc() {
    const Variant full{"TILE 8 + DENSE_PF_TURBO", {{AfKnob::AF_OPTC_TILE, 8}, {AfKnob::AF_DENSE_PF_TURBO, 1}}, {}};
    const auto pre = prefill_rows();
    if (pre.empty()) return;
    Pool m;
    const int D = g_dim.D, L = g_dim.L, T_max = max_rows();
    const size_t n = static_cast<size_t>(T_max) * D;
    const LinearWeight qkvg = fitq(m, QKVG, D, FitqCode::FQ5, 1.0, true, true), db = dense_bf16(m, DB, D), qkv = fitq(m, SMQA_QKV, D, FitqCode::FQ5, 1.0, true, true), kw = dense_bf16(m, KW, D);
    const Residual r1 = residual(m), r2 = residual(m), n1 = residual(m), n2 = residual(m);
    const bf16 *w1 = uniform(m, D, 0.9f, 1.1f), *w2 = uniform(m, D, 0.9f, 1.1f), *rnorm = uniform(m, L, 0.9f, 1.1f);
    bf16 *upd = normal(m, n, 0.5f), *upd2 = normal(m, n, 0.5f), *ext = normal(m, n, 0.5f), *wide0 = normal(m, n * STREAMS), *wide = m.get<bf16>(n * STREAMS);
    bf16 *na = m.get<bf16>(n), *nb = m.get<bf16>(n), *y = m.get<bf16>(static_cast<size_t>(T_max) * QKVG), *y_aux = m.get<bf16>(static_cast<size_t>(T_max) * std::max(DB, KW));
    uint4* s8 = reinterpret_cast<uint4*>(m.get<uint8_t>(static_cast<size_t>(QKVG) * D));

    for (int T : pre) {
        const int split = win3_split(T), tile0 = std::min(1024, split);
        Case c;
        c.rows = T; c.name = "expansion of the GDP matrix"; c.bytes = static_cast<double>(QKVG) * D + qkvg.data_bytes();
        c.run = [=] { launch_fitq_expand_optc_s8(qkvg, s8, g_s); };
        measure("optc", c);

        for (int smqa = 0; smqa < 2; ++smqa) {
            const Window3 w{wide, smqa ? nullptr : upd, upd2, smqa ? nullptr : ext, r1, r2, n1, n2, w1, w2, smqa ? qkv : qkvg, smqa ? kw : db, nullptr, y, y_aux, nb, na, smqa != 0};
            Case k;
            k.name = smqa ? "SMQA window, wide pass alone" : "GDP window, wide pass alone"; k.rows = T;
            k.bytes = 2.0 * T * (2.0 * STREAMS * D + (smqa ? 4 : 5) * D + D / 2.0);
            k.prep = [=] { NC_CUDA_CHECK(cudaMemcpyAsync(wide, wide0, static_cast<size_t>(T) * D * STREAMS * 2, cudaMemcpyDeviceToDevice, g_s)); };
            k.run  = [=] { window3(w, 0, split, tile0, WIDE_PASS); window3(w, split, T - split, 1024, WIDE_PASS); };
            measure("optc", k);

            // The int8 rows of the last pass stay where they are, every projection below reads them again
            k.name = smqa ? "SMQA window, projection alone" : "GDP window, projection alone"; k.prep = nullptr;
            k.bytes = static_cast<double>(w.main.N) * w.main.K + 2.0 * T * (D / 2.0 + w.main.N);
            k.run  = [=] { window3(w, 0, split, tile0, PROJECTION); window3(w, split, T - split, 1024, PROJECTION); };
            k.outs = {{"main", y, static_cast<size_t>(T) * w.main.N * 2, 'h'}};
            k.vars = smqa ? tiles({3, 11, 15, 26, 43}) : tiles({1, 2, 3, 4, 8, 11, 15, 18, 26, 30, 35, 43, 58});
            measure("optc", k);
        }

        // One size, several depths: the slope is the time per K128 block, the rest is prologue, epilogue and tail. The rows are the same ones.
        const int M = std::min(T, 4096);
        uint32_t* aq; float *asc, *asum; int cap = 0;
        launch_fitq_get_pf_a8_ptrs(g_s, D, M, aq, asc, asum, cap);
        auto rows = [&](int depth) { LinearWeight v = qkvg; v.K = depth; return v; };
        for (int depth : {D / 4, D / 2, D}) {
            const LinearWeight v = rows(depth & ~127);
            char name[64]; std::snprintf(name, sizeof name, "one GEMM, N %d, K %d", v.N, v.K);
            Case k;
            k.name = name; k.rows = M; k.bytes = static_cast<double>(v.N) * v.K + 2.0 * M * (v.K / 2.0 + v.N);
            k.run  = [=] { launch_fitq_linear_prequant(aq, asc, asum, v, qkvg.fitq_optc_shadow, y, M, false, g_s); };
            k.outs = {{"out", y, static_cast<size_t>(M) * v.N * 2, 'h'}};
            k.vars = tiles({8, 11, 26});
            if (v.K == 5632 && M >= 512 && (M & 255) == 0) k.vars.push_back(full);
            measure("optc", k);
        }
        // What a tile costs without a part of its work. No output is compared, the numbers are bounds. `upstream` is the complete kernel.
        {
            using namespace afo;
            Case k;
            k.name = "probes, N 15360, K 5632"; k.rows = M;
            k.run = [=] { launch_fitq_linear_prequant(aq, asc, asum, qkvg, qkvg.fitq_optc_shadow, y, M, false, g_s); };
            const auto probe = [&](const char* name, auto kernel) {
                NC_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Smem))));
                Variant v;
                v.name = name; v.num = AfNum::PREFILL_NUM;
                v.run = [=] { kernel<<<((M + 255) >> 8) * (qkvg.N >> 7), 256, sizeof(Smem), g_s>>>(aq, asc, asum, qkvg.fitq_optc_shadow, qkvg.fitq_s_row, qkvg.fitq_sign_out, y, M, qkvg.N, qkvg.K, 4, false); };
                k.vars.push_back(v);
            };
            probe("only copies", af_optc_bf16_kernel<PROBE_LOAD>);
            probe("no copies", af_optc_bf16_kernel<PROBE_MMA>);
            probe("no copies, STAGGER", af_optc_bf16_kernel<PROBE_MMA | STAGGER>);
            probe("no copies, PIPE", af_optc_bf16_kernel<PROBE_MMA | PIPE | SPREAD>);
            probe("no copies, no products", af_optc_bf16_kernel<PROBE_MMA | PROBE_SMEM>);
            measure("optc", k);
        }
        // routed_up as the engine runs it: rank 0 multiplies its half of the columns and adds to the shared expert's output
        {
            const LinearWeight up = fitq(m, D, L, FitqCode::FQ5, 1.0);
            uint4* half = reinterpret_cast<uint4*>(m.get<uint8_t>(static_cast<size_t>(D) * L / 2));
            launch_fitq_expand_optc_s8_kslice(up, half, 0, L / 2, g_s);
            Case k;
            k.name = "routed_up, half of the columns"; k.rows = T; k.bytes = static_cast<double>(D) * L / 2 + 2.0 * T * (L / 2 + 2.0 * D);
            k.prep = [=] { NC_CUDA_CHECK(cudaMemcpyAsync(na, upd, static_cast<size_t>(T) * D * 2, cudaMemcpyDeviceToDevice, g_s)); };
            k.run  = [=] { launch_fitq_rmsnorm_linear_kslice_accum(ext, rnorm, EPS, up, half, na, T, 0, L / 2, g_s, true); };
            k.outs = {{"out", na, static_cast<size_t>(T) * D * 2, 'h'}};
            k.vars = tiles({1, 8, 11, 26});
            measure("optc", k);
        }
    }
    // The FFN pairs without the wide pass in front of them, both matrices resident as int8
    const double g2 = 1.0 / std::sqrt(1.5);
    for (int dense = 0; dense < 2; ++dense) {
        const int H = dense ? g_dim.DH : g_dim.SH;
        const LinearWeight f1 = fitq(m, H, D, FitqCode::FQ5, 1.0, true, true), f2 = fitq(m, D, H, FitqCode::FQ5, g2, true, true);
        for (int T : pre) {
            const int M = std::min(T, 4096);
            uint32_t* aq; float *asc, *asum; int cap = 0;
            launch_fitq_get_pf_a8_ptrs(g_s, D, M, aq, asc, asum, cap);
            Pool own;                                                            // the pair uses the workspace behind the pointers above for itself
            uint32_t* q = own.get<uint32_t>(static_cast<size_t>(M) * D / 4); float *sc = own.get<float>(static_cast<size_t>(M) * (D >> 7)), *sum = own.get<float>(M);
            fill(q, static_cast<size_t>(M) * D, WORDS); fill(sc, static_cast<size_t>(M) * (D >> 7) * 4, F32_UNIFORM, 0.02f, 0.03f); fill(sum, M * 4ULL, F32_UNIFORM, -1.0f, 1.0f);
            Case k;
            k.name = dense ? "dense pair, both GEMMs alone" : "shared pair, both GEMMs alone"; k.rows = M; k.bytes = 2.0 * H * D + 2.0 * M * (D / 2.0 + H + D);
            k.run  = [=] { launch_fitq_ffn_pair_a8_prefill(q, sc, sum, f1, f2, na, M, CLAMP, g_s); };
            k.outs = {{"out", na, static_cast<size_t>(M) * D * 2, 'h'}};
            k.vars = tiles({1, 2, 3, 4, 8, 11, 15, 18, 26, 30, 43});
            if (H == 3584 && M >= 512 && (M & 255) == 0) k.vars.push_back(full);
            measure("optc", k);
        }
    }
}

// ---- (d) GDP mixer --------------------------------------------------------------------------------------------------
void part_gdp() {
    Pool m;
    const int D = g_dim.D, T_max = std::max(32, max_rows());
    const LinearWeight qkvg = fitq(m, QKVG, D, FitqCode::FQ5, 1.0), db = dense_bf16(m, DB, D), wo = fitq(m, D, GDP_OUT, FitqCode::FQ5, 1.0);
    const bf16 *conv = normal(m, static_cast<size_t>(CONV) * 4, 0.5f), *A_log = uniform(m, GDP_H, -4.0f, 0.0f), *dt = uniform(m, GDP_H, -3.0f, 1.0f), *onorm = uniform(m, GDP_OUT, 0.9f, 1.1f);
    // Eight rows more: the prep kernel loads up to three rows behind the end of the chunk
    bf16 *gate = normal(m, static_cast<size_t>(T_max + 8) * QKVG, 0.5f), *dec = normal(m, static_cast<size_t>(T_max) * DB), *attn = m.zero<bf16>(static_cast<size_t>(T_max) * GDP_OUT);
    bf16 *out = m.get<bf16>(static_cast<size_t>(T_max) * D), *wdq = m.get<bf16>(g_dim.w_dequant / 2);
    const size_t conv_n = static_cast<size_t>(CONV) * 3, ssm_n = static_cast<size_t>(GDP_H) * 64 * 128;
    bf16 *conv0 = normal(m, conv_n, 0.3f), *conv_st = m.get<bf16>(conv_n);
    float *ssm0 = m.get<float>(ssm_n), *ssm_st = m.get<float>(ssm_n);
    fill(ssm0, ssm_n * 4, F32_UNIFORM, -0.1f, 0.1f);
    for (int T : prefill_rows()) {
        Case c;
        c.name = "GDP convolution and scan"; c.rows = T; c.bytes = 2.0 * T * (CONV + DB + GDP_OUT);
        c.prep = [=] {
            NC_CUDA_CHECK(cudaMemcpyAsync(conv_st, conv0, conv_n * 2, cudaMemcpyDeviceToDevice, g_s));
            NC_CUDA_CHECK(cudaMemcpyAsync(ssm_st, ssm0, ssm_n * 4, cudaMemcpyDeviceToDevice, g_s));
        };
        c.run = [=] { launch_gdp_fused_conv_wy(gate, QKVG, conv, conv_st, dec, A_log, dt, ssm_st, attn, T, g_s, 0, -1, GDP_H, DECAY_LB); };
        c.outs = {{"out", attn, static_cast<size_t>(T) * GDP_OUT * 2, 'h'}, {"conv", conv_st, conv_n * 2, 'h', 0, true}, {"ssm", ssm_st, ssm_n * 4, 'f', 0, true}};
        if (T >= 256) {
            using K = AfKnob;
            const Setting v32{K::AF_GDP_WY3_V32, 1}, m1{K::AF_GDP_WY3, 1}, m2{K::AF_GDP_WY3, 2}, m3{K::AF_GDP_WY3, 3};
            c.vars = {{"GDP_PIPE2", {{K::AF_GDP_PIPE2, 1}}}, {"GDP_SCAN_V32", {{K::AF_GDP_SCAN_V32, 1}}}, {"GDP_SCAN_BF16", {{K::AF_GDP_SCAN_BF16, 1}}},
                      {"WY3=1", {m1}}, {"WY3=1 V32", {m1, v32}}, {"WY3=1 V32 RING=8", {m1, v32, {K::AF_GDP_WY3_RING, 8}}},
                      {"WY3=2", {m2}}, {"WY3=2 V32", {m2, v32}}, {"WY3=2 RING=4", {m2, {K::AF_GDP_WY3_RING, 4}}},
                      {"WY3=3", {m3}}, {"WY3=3 V32", {m3, v32}}, {"WY3=3 RING=4", {m3, {K::AF_GDP_WY3_RING, 4}}},
                      {"WY3=3 RING=4 TURBO", {m3, {K::AF_GDP_WY3_RING, 4}, {K::AF_WY3_PF_TURBO, 1}}}, {"WY3=3 RING=9", {m3, {K::AF_GDP_WY3_RING, 9}}},
                      {"WY3=3 V32 RING=9", {m3, v32, {K::AF_GDP_WY3_RING, 9}}},
                      {"WY3=3 SEG=4096", {m3, {K::AF_GDP_WY3_SEG, 4096}}}, {"WY3=3 SEG=2048", {m3, {K::AF_GDP_WY3_SEG, 2048}}}, {"WY3=3 SEG=1024", {m3, {K::AF_GDP_WY3_SEG, 1024}}},
                      {"WY3=3 FREE=8", {m3, {K::AF_GDP_WY3_FREE, 8}}}, {"WY3=3 FREE=16", {m3, {K::AF_GDP_WY3_FREE, 16}}}};
        }
        measure("gdp", c);
        // Where the time goes: the same launches with only the one or only the other kernel. The scan then reads whatever the slab holds.
        if (T >= 256) {
            using K = AfKnob;
            const auto both = c.run;
            const auto outs = c.outs;
            c.outs.clear();
            for (int part = 1; part <= 2; ++part) {
                c.name = part == 1 ? "GDP prep launches alone" : "GDP scan launches alone";
                c.bytes = part == 1 ? 2.0 * T * (CONV + DB) : 0.0;
                c.run = [=] { set_gdp_wy_part_for_bench(part); both(); set_gdp_wy_part_for_bench(0); };
                const Setting v32{K::AF_GDP_WY3_V32, 1}, m1{K::AF_GDP_WY3, 1};
                c.vars = {{"WY3=1", {m1}}};
                if (part == 2) c.vars = {{"GDP_SCAN_V32", {{K::AF_GDP_SCAN_V32, 1}}}, {"WY3=1", {m1}}, {"WY3=1 V32", {m1, v32}}};
                measure("gdp", c);
            }
            c.vars.clear();
            c.name = "empty launches, two per 64 rows"; c.bytes = 0.0;
            c.run = [=] { for (int t = 0; t < T; t += 64) { bench_empty_kernel<<<80, 256, 0, g_s>>>(g_sink); bench_empty_kernel<<<40, 256, 0, g_s>>>(g_sink); } };
            measure("gdp", c);
            // Two output projections on a second stream at the same time, until both are done: what a launch that keeps the GPU costs the others
            static cudaStream_t s2 = nullptr;
            static cudaEvent_t go = nullptr, over = nullptr;
            if (!s2) { NC_CUDA_CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking)); NC_CUDA_CHECK(cudaEventCreate(&go)); NC_CUDA_CHECK(cudaEventCreate(&over)); }
            c.name = "GDP conv, scan beside 2 wo"; c.bytes = 0.0;
            c.outs = outs;                              // the bits too: here a launch can be resident in part and has to wait for the rest
            c.run = [=] {
                NC_CUDA_CHECK(cudaEventRecord(go, g_s)); NC_CUDA_CHECK(cudaStreamWaitEvent(s2, go, 0));
                for (int i = 0; i < 2; ++i) launch_fitq_gdp_gated_rmsnorm_linear(gate, gate + CONV, QKVG, onorm, GDP_H, 64, EPS, wo, out, T, s2, wdq, g_dim.w_dequant);
                NC_CUDA_CHECK(cudaEventRecord(over, s2));
                both();
                NC_CUDA_CHECK(cudaStreamWaitEvent(g_s, over, 0));
            };
            const Setting m2{K::AF_GDP_WY3, 2}, m3{K::AF_GDP_WY3, 3};
            c.vars = {{"GDP_SCAN_V32", {{K::AF_GDP_SCAN_V32, 1}}}, {"WY3=1", {{K::AF_GDP_WY3, 1}}}, {"WY3=2", {m2}}, {"WY3=3", {m3}},
                      {"WY3=3 RING=4", {m3, {K::AF_GDP_WY3_RING, 4}}},
                      {"WY3=3 RING=4 TURBO", {m3, {K::AF_GDP_WY3_RING, 4}, {K::AF_WY3_PF_TURBO, 1}}}, {"WY3=3 RING=4 FREE=8", {m3, {K::AF_GDP_WY3_RING, 4}, {K::AF_GDP_WY3_FREE, 8}}},
                      {"WY3=3 SEG=1024", {m3, {K::AF_GDP_WY3_SEG, 1024}}}, {"WY3=3 FREE=16", {m3, {K::AF_GDP_WY3_FREE, 16}}}};
            measure("gdp", c);
            c.vars.clear();
        }
        c.prep = nullptr; c.vars.clear();
        c.name = "GDP gate, norm and wo"; c.bytes = wo.data_bytes() + 2.0 * T * (2 * GDP_OUT + D);
        c.run = [=] { launch_fitq_gdp_gated_rmsnorm_linear(attn, gate + CONV, QKVG, onorm, GDP_H, 64, EPS, wo, out, T, g_s, wdq, g_dim.w_dequant); };
        c.outs = {{"out", out, static_cast<size_t>(T) * D * 2, 'h'}};
        measure("gdp", c);
    }
    const auto dr = decode_rows();
    if (dr.empty()) return;
    // Lanes with up to three drafted tokens, one GDP layer per lane state
    SequenceState st; st.n_gdp_layers = 1; st.n_gdp_heads = GDP_H; st.conv_dim = CONV;
    bf16 *x = normal(m, 32ULL * D), *q2 = m.get<bf16>(32ULL * QKVG), *d2 = m.get<bf16>(32ULL * DB), *conv_o = m.get<bf16>(32ULL * CONV);
    const size_t replay_n = 2 * st.ssm_replay_bank_floats();
    const size_t ring_n = 8 * 8 * st.conv_layer_elems();
    bf16 *ring0 = normal(m, ring_n, 0.3f), *ring = m.get<bf16>(ring_n);
    float *anchor = m.zero<float>(8 * ssm_n), *replay = m.zero<float>(8 * replay_n);
    auto* d_batch = m.get<GdpRingLaneBatch>(1);
    for (int T : dr) {
        GdpRingLaneBatch b{};
        b.num_lanes = (T + 3) / 4; b.n_gdp_layers = 1; b.n_gdp_heads = GDP_H; b.conv_dim = CONV; b.decay_lower_bound = DECAY_LB;
        for (int l = 0; l < b.num_lanes; ++l) {
            b.row0[l] = 4 * l; b.rows[l] = std::min(4, T - 4 * l); b.write_ring[l] = b.rows[l] > 1;
            b.conv_ring[l] = ring + l * 8 * st.conv_layer_elems(); b.ssm_anchor[l] = anchor + l * ssm_n; b.ssm_replay[l] = replay + l * replay_n;
        }
        NC_CUDA_CHECK(cudaMemcpy(d_batch, &b, sizeof b, cudaMemcpyHostToDevice));
        Case c;
        c.name = "GDP mixer, decode graph"; c.rows = T; c.graph = true;
        c.bytes = static_cast<double>(qkvg.data_bytes() + db.data_bytes() + wo.data_bytes()) + 2.0 * b.num_lanes * ssm_n * 4;
        const int lanes = b.num_lanes;
        // One row updates the convolution history in place, so it starts from the same values too
        c.prep = [=] { NC_CUDA_CHECK(cudaMemsetAsync(anchor, 0, lanes * ssm_n * 4, g_s)); NC_CUDA_CHECK(cudaMemcpyAsync(ring, ring0, ring_n * 2, cudaMemcpyDeviceToDevice, g_s)); };
        c.vars = {{"GDP_DECODE_FUSE", {{AfKnob::AF_GDP_DECODE_FUSE, 1}}}};
        c.run = [=] {
            launch_linear(g_lt, x, qkvg, q2, wdq, g_dim.w_dequant, T, false, g_s);
            launch_linear(g_lt, x, db, d2, wdq, g_dim.w_dequant, T, false, g_s);
            if (launch_fitq_gdp_decode_fused(q2, QKVG, conv, d2, A_log, dt, onorm, EPS, d_batch, lanes, 0, GDP_H, CONV, attn, wo, out, T, g_s)) return;
            launch_gdp_causal_conv1d_silu_lanes_dev(q2, QKVG, conv, d_batch, lanes, 0, conv_o, CONV, g_s);
            launch_gdp_householder3_recurrent_lanes_dev(conv_o, d2, A_log, dt, d_batch, lanes, 0, attn, g_s, GDP_H);
            launch_fitq_gdp_gated_rmsnorm_linear(attn, q2 + CONV, QKVG, onorm, GDP_H, 64, EPS, wo, out, T, g_s);
        };
        c.outs = {{"out", out, static_cast<size_t>(T) * D * 2, 'h'}};
        measure("gdp", c);
    }
}

// ---- (e) sparse attention, and the DSA scorer of decode steps ---------------------------------------------------------
struct Attention {
    const bf16 *qn_w, *qn_b, *kn_w, *kn_b;
    LinearWeight wq, wo, wk, qkv;
    int pages = 0;                      // physical pages of the pool
    uint8_t *kv, *idx;
};
void random_keys(const Attention& a) {                                          // the whole index cache
    Pool t;
    const int rows = a.pages * 256, step = std::min(rows, 4096);
    bf16* k = t.get<bf16>(static_cast<size_t>(step) * 128);
    for (int p = 0; p < rows; p += step) {
        const int n = std::min(step, rows - p);
        fill(k, static_cast<size_t>(n) * 256, BF16_NORMAL, 1.0f, 0.0f);
        launch_dsa_indexer_cache_k_only(k, a.idx, n, p, g_s, nullptr);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(g_s));
}
Attention attention(Pool& m, int pages, bool decode) {
    const int D = g_dim.D;
    Attention a{};
    a.qn_w = uniform(m, D, 0.9f, 1.1f); a.qn_b = normal(m, D, 0.05f); a.kn_w = uniform(m, 128, 0.9f, 1.1f); a.kn_b = normal(m, 128, 0.05f);
    a.wq = fitq(m, DSA_Q, D, FitqCode::FQ6, 1.0); a.wo = fitq(m, D, ATT_Q, FitqCode::FQ5, 1.0);
    if (decode) { a.wk = dense_bf16(m, KW, D); a.qkv = fitq(m, SMQA_QKV, D, FitqCode::FQ5, 1.0); }
    a.pages = pages;
    a.kv = m.get<uint8_t>(static_cast<size_t>(pages) * KV_PAGE_BYTES); a.idx = m.get<uint8_t>(static_cast<size_t>(pages) * INDEXER_PAGE_BYTES);
    // The engine's own writers fill the caches, page by page in physical order
    random_keys(a);
    Pool t;
    const int step = std::min(pages * 256, 4096);
    bf16* q = normal(t, static_cast<size_t>(step) * SMQA_QKV);
    for (int p = 0; p < pages * 256; p += step) {
        const int n = std::min(step, pages * 256 - p);
        fill(q, static_cast<size_t>(n) * SMQA_QKV * 2, BF16_NORMAL, 1.0f, 0.0f);
        launch_sparse_mqa_write_fp8_kv_strided(q, SMQA_QKV, ATT_Q, a.kv, n, p, g_s, nullptr);
    }
    return a;
}

// Lists as the scorer writes them: eight parts of the history, each walked upwards, taken in turn. With probability `common` a row takes the
// position that the 64 rows of its group share.
__global__ void bench_shared_sets_kernel(int32_t* topk, int T, int start, int k, float common) {
    const int t = blockIdx.x, len = start + t + 1, base = start + (t & ~63) + 1, from = base > k ? base : len;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const int s = (i & 7) * (k / 8) + (i >> 3);                              // one position out of each of k equal stretches
        const long long lo = static_cast<long long>(s) * from / k, hi = static_cast<long long>(s + 1) * from / k;
        const uint64_t mine = mix64(static_cast<uint64_t>(t) * 0x9E3779B97F4A7C15ull + s), group = mix64(static_cast<uint64_t>(t / 64) * 0xD1342543DE82EF95ull + s + 77);
        const double u = static_cast<double>(((mine >> 40) < static_cast<uint64_t>(common * 16777216.0f) ? group : mine) & 0xffffffu) / 16777216.0;
        const long long at = lo + static_cast<long long>(u * static_cast<double>(hi - lo));
        topk[static_cast<size_t>(t) * k + i] = len <= k ? (i < len ? i : -1) : static_cast<int32_t>(at);
    }
}
std::vector<Variant> attention_variants(int T) {
    using K = AfKnob;
    auto v = [](const char* name, int mode, int seg, int rows, int pf) {
        return Variant{name, {{K::AF_SMQA_V3, mode}, {K::AF_SMQA_SEG, seg}, {K::AF_SMQA_SEG_ROWS, rows}, {K::AF_SMQA_PF, pf}}};
    };
    if (g_opt.tiny) return {v("V3=1", 1, 0, 384, 0), v("V3=2 PF=2", 2, 0, 384, 2), v("V3=1 SEG=8 R=256", 1, 8, 256, 0), v("V3=2 SEG=16 R=128 PF=2", 2, 16, 128, 2), v("V3=2 SEG=-1 R=256", 2, -1, 256, 0)};
    std::vector<Variant> r = {v("V3=1", 1, 0, 384, 0), v("V3=2", 2, 0, 384, 0), v("V3=2 PF=3", 2, 0, 384, 3),
                              v("V3=1 SEG=8 R=384", 1, 8, 384, 0), v("V3=2 SEG=8 R=384", 2, 8, 384, 0), v("V3=2 SEG=8 R=192", 2, 8, 192, 0),
                              v("V3=2 SEG=8 R=768", 2, 8, 768, 0), v("V3=2 SEG=16 R=384", 2, 16, 384, 0), v("V3=2 SEG=4 R=384", 2, 4, 384, 0),
                              v("V3=2 SEG=4 R=768", 2, 4, 768, 0), v("V3=2 SEG=8 R=384 PF=3", 2, 8, 384, 3), v("V3=2 SEG=-1 R=384", 2, -1, 384, 0)};
    if (T < 2048) r.resize(3);
    return r;
}

void part_smqa() {
    const auto pre = prefill_rows();
    if (pre.empty()) return;
    Pool m;
    const int D = g_dim.D, T_max = max_rows();
    const int pages = (g_dim.hist[1] + T_max + 255) / 256;
    const Attention a = attention(m, pages, false);
    std::vector<uint32_t> tab(pages);
    for (int i = 0; i < pages; ++i) tab[i] = (i + pages / 2) % pages;
    const uint32_t* pt = m.up(tab);
    const size_t n = T_max;
    bf16 *x = normal(m, n * D), *kw = normal(m, n * KW), *qkv = normal(m, n * SMQA_QKV), *kn = m.get<bf16>(n * 128), *qn = m.get<bf16>(n * D), *qr = m.get<bf16>(n * DSA_Q);
    bf16 *att = m.get<bf16>(n * ATT_Q), *out = m.get<bf16>(n * D), *wdq = m.get<bf16>(g_dim.w_dequant / 2);
    uint8_t* q8 = m.get<uint8_t>(n * DSA_Q); float *wt = m.get<float>(n * DSA_H), *sc = m.get<float>(g_dim.score_floats);
    int32_t* topk = m.get<int32_t>(n * TOPK);
    NC_CUDA_CHECK(cudaMemsetAsync(topk, 0xff, n * TOPK * 4, g_s));

    // Index part of run_sparse_mqa_layer() for the rows of one rank. Short chunks are not split, there both ranks score every row.
    auto index = [=](int T, int start, int rank) {
        const int t_short = std::max(0, std::min(T, TOPK - start)), T_long = T - t_short;
        launch_layernorm(kw, a.kn_w, a.kn_b, kn, T, 128, DSA_EPS, g_s, KW);
        const bf16* x_long = x + static_cast<size_t>(t_short) * D;
        if (T_long >= g_dim.sp_min) {
            launch_dsa_indexer_cache_k_only(kn, a.idx, T, start, g_s, pt);
            std::vector<int> off, len; std::vector<DsaSpRound> rd;
            build_dsa_sp_plan_tp2(T_long, rank, start + T <= 65535, off, len, rd);
            int own = 0;
            for (size_t i = 0; i < off.size(); ++i) {
                launch_layernorm(x_long + static_cast<size_t>(off[i]) * D, a.qn_w, a.qn_b, qn + static_cast<size_t>(own) * D, len[i], D, DSA_EPS, g_s);
                own += len[i];
            }
            if (own > 0) launch_linear(g_lt, qn, a.wq, qr, wdq, g_dim.w_dequant, own, false, g_s);
            own = 0;
            for (size_t i = 0; i < off.size(); ++i) {
                const size_t o = own;
                launch_dsa_indexer_prep_q_only(qr + o * DSA_Q, kw + static_cast<size_t>(t_short + off[i]) * KW + 128, KW, q8 + o * DSA_Q, wt + o * DSA_H, len[i], g_s, DSA_H);
                launch_dsa_indexer_score_topk_prefill(q8 + o * DSA_Q, wt + o * DSA_H, a.idx, sc, g_dim.score_floats, topk + static_cast<size_t>(t_short + off[i]) * TOPK,
                                                      len[i], start + t_short + off[i], TOPK, g_s, true, 0, pt, DSA_H);
                own += len[i];
            }
            return;
        }
        if (t_short > 0) launch_dsa_indexer_cache_k_only(kn, a.idx, t_short, start, g_s, pt);
        if (T_long <= 0) return;
        launch_layernorm(x_long, a.qn_w, a.qn_b, qn, T_long, D, DSA_EPS, g_s);
        launch_linear(g_lt, qn, a.wq, qr, wdq, g_dim.w_dequant, T_long, false, g_s);
        launch_dsa_indexer_prep_and_cache(qr, kn + static_cast<size_t>(t_short) * 128, kw + static_cast<size_t>(t_short) * KW + 128, KW, q8, wt, a.idx, T_long, start + t_short, g_s, pt, DSA_H);
        launch_dsa_indexer_score_topk_prefill(q8, wt, a.idx, sc, g_dim.score_floats, topk + static_cast<size_t>(t_short) * TOPK, T_long, start + t_short, TOPK, g_s, true, 0, pt, DSA_H);
    };
    auto attend = [=](int T, int start) {
        const int t_short = std::max(0, std::min(T, TOPK - start));
        const bool two = T - t_short >= g_dim.sp_min && t_short >= 8;
        launch_sparse_mqa_write_fp8_kv_strided(qkv, SMQA_QKV, ATT_Q, a.kv, T, start, g_s, pt);
        for (int part = two ? 0 : 1; part < 2; ++part) {
            const int r0 = two && part ? t_short : 0, nr = !two ? T : part ? T - t_short : t_short;
            launch_sparse_mqa_fp8_attn(qkv + static_cast<size_t>(r0) * SMQA_QKV, a.kv, topk + static_cast<size_t>(r0) * TOPK, att + static_cast<size_t>(r0) * ATT_Q, nr, start + r0, TOPK, g_s, pt, ATT_H);
        }
        launch_linear(g_lt, att, a.wo, out, wdq, g_dim.w_dequant, T, false, g_s);
    };
    auto rows = pre;
    std::sort(rows.rbegin(), rows.rend());
    for (int T : rows) for (int h = 0; h < 3; ++h) {
        if (h == 2 && T != rows[0]) continue;                                    // no history: only the point that the projection needs
        const int start = h < 2 ? g_dim.hist[h] : 0;
        random_keys(a);                                                          // the case before left its chunk of keys: twins with equal scores for this one
        Case c;
        c.rows = T; c.x = start;
        c.name = "DSA index, history " + std::to_string(start / 1024) + "K";
        const double own = T >= g_dim.sp_min ? 0.5 * T : T;
        c.bytes = a.wq.data_bytes() + 2.0 * own * D + own / 256.0 * (start + T / 2.0) * 132 + own * TOPK * 4;
        c.run  = [=] { index(T, start, 0); };
        c.post = [=] { index(T, start, 1); };                                    // the rows of the peer, by the same plan
        c.outs = {{"topk", topk, static_cast<size_t>(T) * TOPK * 4, 'w', TOPK}};
        // The control has AF_DSA_KHOIST=1, the new baseline. Past 12288 positions only AF_DSA_PIPE acts, so there is nothing to see without a history
        af_set(AfKnob::AF_DSA_KHOIST, 1);
        const auto pipe = [](int v) { return Setting{AfKnob::AF_DSA_PIPE, v}; };
        c.vars = {{"DSA_PIPE=1 scorer", {pipe(1)}}, {"DSA_PIPE=2 selection", {pipe(2)}}, {"DSA_PIPE=3", {pipe(3)}}};
        measure("smqa", c);
        index(T, start, 0); index(T, start, 1);                                  // the second call supplies the rows that RDMA would bring
        c.vars.clear(); c.post = nullptr;
        c.name = "sparse attention, history " + std::to_string(start / 1024) + "K";
        c.bytes = 0.0;                                                           // depends on how the selected rows overlap
        c.run = [=] { attend(T, start); };
        c.outs = {{"out", out, static_cast<size_t>(T) * D * 2, 'h'}};
        c.vars = attention_variants(T);
        measure("smqa", c);
        // Rows of a text share most of their selected positions with their neighbours, random keys and queries do not
        if (h == 1 && start + T > 2 * TOPK) {
            bench_shared_sets_kernel<<<T, 256, 0, g_s>>>(topk, T, start, TOPK, 0.7f);
            c.name = "attention, shared sets " + std::to_string(start / 1024) + "K";
            measure("smqa", c);
        }
        c.vars.clear(); c.outs.clear();
        c.name = "KV write and wo alone " + std::to_string(start / 1024) + "K";  // inside both arms of the attention rows
        c.run = [=] {
            launch_sparse_mqa_write_fp8_kv_strided(qkv, SMQA_QKV, ATT_Q, a.kv, T, start, g_s, pt);
            launch_linear(g_lt, att, a.wo, out, wdq, g_dim.w_dequant, T, false, g_s);
        };
        measure("smqa", c);
    }
}

void part_dsa() {
    const auto dr = decode_rows();
    if (dr.empty()) return;
    Pool m;
    const int D = g_dim.D, lanes_max = (*std::max_element(dr.begin(), dr.end()) + 3) / 4;
    const int ctx = (g_dim.hist[1] + 255) / 256 + 1, pages = lanes_max * ctx;
    const Attention a = attention(m, pages, true);
    // Two sets of page tables. Own: no page is shared. Shared: every lane maps the prefix of lane 0 and has its own last two pages.
    std::vector<uint32_t> tab(2ULL * lanes_max * ctx);
    uint32_t* d_tab = m.get<uint32_t>(tab.size());
    auto* d_batch = m.get<SmqaLaneBatch>(1);
    bf16 *x = normal(m, 32ULL * D), *qn = m.get<bf16>(32ULL * D), *qr = m.get<bf16>(32ULL * DSA_Q), *kw = m.get<bf16>(32ULL * KW), *kn = m.get<bf16>(32ULL * 128);
    bf16 *qkv = m.get<bf16>(32ULL * SMQA_QKV), *att = m.get<bf16>(32ULL * ATT_Q), *out = m.get<bf16>(32ULL * D), *wdq = m.get<bf16>(g_dim.w_dequant / 2);
    uint8_t* q8 = m.get<uint8_t>(32ULL * DSA_Q); float *wt = m.get<float>(32ULL * DSA_H), *sc = m.get<float>(g_dim.score_floats);
    int32_t* topk = m.get<int32_t>(32ULL * TOPK);
    const std::vector<Variant> vars = {{"DSA_WIDE8", {{AfKnob::AF_DSA_WIDE8, 1}}}, {"DSA_WIDE8 DSA_SHARED8", {{AfKnob::AF_DSA_WIDE8, 1}, {AfKnob::AF_DSA_SHARED8, 1}}}};
    // Rows and rows per lane. The last one is a step with 6 copied tokens, the most rows that AF_DSA_WIDE8 takes from one lane
    std::vector<std::pair<int, int>> shapes;
    for (int T : dr) shapes.push_back({T, 4});
    shapes.push_back({AF_DSA_WIDE8_MAX_ROWS, AF_DSA_WIDE8_MAX_ROWS});
    for (const auto& shape : shapes) for (int start : {g_dim.hist[0], g_dim.hist[1]}) for (int shared = 0; shared < 2; ++shared) {
        const int T = shape.first, W = shape.second;
        SmqaLaneBatch b{};
        b.num_lanes = (T + W - 1) / W; b.score_stride = static_cast<int>((g_dim.score_floats / T) & ~int64_t(15)); b.kv_layer_stride_rows = pages * 256;
        if (shared && b.num_lanes < 2) continue;
        const int last = (start - 1) / 256;                                      // pages from here on are never shared
        for (int l = 0; l < b.num_lanes; ++l) {
            for (int p = 0; p < ctx; ++p) tab[static_cast<size_t>(l) * ctx + p] = (shared && p < last ? 0 : l) * ctx + p;
            b.row0[l] = W * l; b.rows[l] = std::min(W, T - W * l); b.max_rows = std::max(b.max_rows, b.rows[l]); b.total_rows += b.rows[l];
            b.start_pos[l] = start - W * (l + 1);                                // all rows end before the page after the history
            b.kv_cache[l] = a.kv; b.idx_cache[l] = a.idx; b.page_table[l] = d_tab + static_cast<size_t>(l) * ctx;
        }
        NC_CUDA_CHECK(cudaMemcpy(d_tab, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_batch, &b, sizeof b, cudaMemcpyHostToDevice));
        const int lanes = b.num_lanes, mr = b.max_rows;
        auto project = [=] {
            launch_layernorm(x, a.qn_w, a.qn_b, qn, T, D, DSA_EPS, g_s);
            launch_linear(g_lt, qn, a.wq, qr, wdq, g_dim.w_dequant, T, false, g_s);
            launch_linear(g_lt, x, a.wk, kw, wdq, g_dim.w_dequant, T, false, g_s);
            launch_layernorm(kw, a.kn_w, a.kn_b, kn, T, 128, DSA_EPS, g_s, KW);
            launch_linear(g_lt, x, a.qkv, qkv, wdq, g_dim.w_dequant, T, false, g_s);
            launch_dsa_indexer_prep_and_cache_lanes_dev(qr, kn, kw + 128, KW, q8, wt, d_batch, lanes, mr, 0, g_s, DSA_H);
        };
        auto score = [=] { launch_dsa_indexer_score_topk_lanes_dev(q8, wt, d_batch, lanes, mr, 0, true, sc, topk, TOPK, g_s, T, nullptr, DSA_H); };
        project();
        Case c;
        c.rows = T; c.x = start; c.graph = true; c.vars = vars;
        c.name = "DSA scorer " + std::to_string(start / 1024) + "K" + (shared ? ", shared prefix" : "") + (W == 4 ? "" : ", one lane");
        c.bytes = (shared ? 1.0 : lanes) * start * 132.0;                        // every key once, what the wide scorer reads
        c.run = score;
        c.outs = {{"topk", topk, static_cast<size_t>(T) * TOPK * 4, 'w', TOPK}};
        measure("dsa", c);
        if (shared || (g_opt.quick && start != g_dim.hist[1])) continue;
        c.name = "SMQA mixer " + std::to_string(start / 1024) + "K, " + (W == 4 ? "decode graph" : "graph, one lane");
        c.bytes += static_cast<double>(a.wq.data_bytes() + a.wk.data_bytes() + a.qkv.data_bytes() + a.wo.data_bytes()) + T * TOPK * 528.0;
        c.run = [=] {
            project(); score();
            launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(qkv, SMQA_QKV, ATT_Q, d_batch, lanes, mr, 0, g_s);
            launch_sparse_mqa_fp8_attn_lanes_dev(qkv, d_batch, lanes, mr, 0, topk, att, TOPK, g_s, true, T, ATT_H);
            launch_linear(g_lt, att, a.wo, out, wdq, g_dim.w_dequant, T, false, g_s);
        };
        c.outs = {{"out", out, static_cast<size_t>(T) * D * 2, 'h'}};
        measure("dsa", c);
    }
}

// ---- (f) LM head and verification -----------------------------------------------------------------------------------
void part_lmhead() {
    const auto dr = decode_rows();
    if (dr.empty()) return;
    Pool m;
    const int D = g_dim.D, V = g_dim.V;
    const LinearWeight head = fitq(m, V, D, FitqCode::FQ6, 3.0, false);
    bf16*  x = normal(m, 32ULL * D);
    float* logits = m.zero<float>(32ULL * V);
    SparseDraftArena arena{};
    arena.max_proposals = 32;
    arena.ids = m.zero<int32_t>(32ULL * SPARSE_DRAFT_MAX_K); arena.probs = m.zero<double>(32ULL * SPARSE_DRAFT_MAX_K); arena.counts = m.zero<int32_t>(32);
    arena.sampled_q = m.zero<double>(32); arena.bitsets = m.zero<uint32_t>(32ULL * SPARSE_BITSET_U32);
    auto scratch = [&] {
        ParallelVerifyScratch p{};
        const size_t k = 32ULL * PARALLEL_VERIFY_TILES;
        p.max_rows = 32; p.tile_max = m.zero<float>(k); p.tile_argmax = m.zero<int32_t>(k); p.tile_z_in = m.zero<double>(k); p.tile_z_out = m.zero<double>(k);
        p.tile_best_key = m.zero<double>(k); p.tile_best_id = m.zero<int32_t>(k);
        return p;
    };
    ParallelVerifyScratch pv = scratch(), pv2 = scratch();
    auto *d_rows = m.get<ParallelVerifyRowDesc>(32); auto *d_lanes = m.get<ParallelVerifyLaneDesc>(8);
    auto *win = m.zero<int32_t>(64), *acc = m.zero<int32_t>(8), *next = m.zero<int32_t>(8), *cnt = m.zero<int32_t>(1), *owner = m.zero<int32_t>(32);
    auto *sums = m.zero<RdmaVerifySummary>(32); auto* pairs = m.zero<RdmaSparsePair>(32768);
    for (int T : dr) {
        Case c;
        c.name = "LM head"; c.rows = T; c.graph = true; c.bytes = static_cast<double>(head.data_bytes()) + 4.0 * T * V;
        c.run = [=] { launch_linear_f32_out(x, head, logits, T, g_s); };
        c.outs = {{"logits", logits, static_cast<size_t>(T) * V * 4, 'f'}};
        if (T > 16) c.vars = {{"LMHEAD_M32", {{AfKnob::AF_LMHEAD_M32, 1}}}};
        measure("lmhead", c);

        const auto h = down(logits, static_cast<size_t>(T) * V);                 // logits of the last arm: the same values whichever it was
        std::vector<float> gmax(32ULL * PARALLEL_VERIFY_TILES, 0.0f); std::vector<int32_t> garg(gmax.size(), 0), w(64, 0);
        for (int r = 0; r < T; ++r) {
            const float* p = &h[static_cast<size_t>(r) * V];
            const int k = static_cast<int>(std::max_element(p, p + V) - p);
            gmax[static_cast<size_t>(r) * PARALLEL_VERIFY_TILES] = p[k]; garg[static_cast<size_t>(r) * PARALLEL_VERIFY_TILES] = k;
            if ((r & 3) != 3) w[(r / 4) * 8 + (r & 3) + 1] = k;                  // the copied draft is the argmax, so most drafts are accepted
        }
        NC_CUDA_CHECK(cudaMemcpy(win, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pv2.tile_max, gmax.data(), gmax.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pv2.tile_argmax, garg.data(), garg.size() * 4, cudaMemcpyHostToDevice));
        const int B = (T + 3) / 4;
        c.vars.clear();
        // Two ranks verify sampled rows with the scan below. For greedy rows their argmax is part of the RDMA kernel, which cannot run here.
        // launch_parallel_block_verify() belongs to an engine that has the whole LM head, it only shows what such a scan costs.
        for (int greedy = 1; greedy >= 0; --greedy) {
            std::vector<ParallelVerifyRowDesc> rd(32); std::vector<ParallelVerifyLaneDesc> ld(8);
            for (int l = 0; l < B; ++l) {
                const int k = std::min(4, T - 4 * l) - 1;
                ld[l] = ParallelVerifyLaneDesc{4 * l, k, greedy ? 0 : 1, 0, 8 * l, 1.0f, 0.005f, greedy, 1234567ULL + l, 99ULL};
                for (int i = 0; i <= k; ++i) rd[4 * l + i] = ParallelVerifyRowDesc{l, i, -1, i < k && !greedy ? 1 : 0, i < k ? 8 * l + i + 1 : -1, 1.0f, 0.005f, greedy, 1234567ULL + l, 99ULL};
            }
            NC_CUDA_CHECK(cudaMemcpy(d_rows, rd.data(), rd.size() * sizeof rd[0], cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_lanes, ld.data(), ld.size() * sizeof ld[0], cudaMemcpyHostToDevice));
            c.name = greedy ? "unsplit head, greedy verification" : "unsplit head, sampled verification"; c.bytes = 4.0 * T * V * (greedy ? 1 : 2);
            c.run = [=]() mutable { launch_parallel_block_verify(logits, T, B, V, d_rows, d_lanes, arena, win, pv, acc, next, true, g_s); };
            c.outs = {{"accepted", acc, static_cast<size_t>(B) * 4, 'w'}, {"next", next, static_cast<size_t>(B) * 4, 'w'}};
            if (!g_opt.quick) measure("lmhead", c);
        }
        c.name = "sampled verification, one rank"; c.bytes = 4.0 * T * V;       // the scan each rank runs over its half of the vocabulary
        c.run = [=]() mutable { launch_dist_pv_k2_local(logits, T, V, 0, 32768, d_rows, arena, win, pv2, sums, pairs, cnt, owner, g_s); };
        c.outs = {{"summaries", sums, static_cast<size_t>(T) * sizeof(RdmaVerifySummary), 'w'}};
        measure("lmhead", c);
    }
}

// ---- projection -----------------------------------------------------------------------------------------------------
// Milliseconds at x from the measured points of one case and variant, linear in between and at the ends. Returns the number of points.
struct Point { double ms = 0.0, control = 0.0, noise = 0.0; };
int at(const std::string& name, const std::string& variant, int rows, double x, bool by_prefix, Point& out) {
    std::map<double, Point> p;
    for (const auto& r : g_records)
        if (r.rows == rows && r.variant == variant && (by_prefix ? r.name.compare(0, name.size(), name) == 0 : r.name == name)) p[r.x] = {r.ms, r.control, r.noise};
    if (p.empty()) return 0;
    if (p.size() == 1) { out = p.begin()->second; return 1; }
    auto hi = p.lower_bound(x);
    if (hi == p.begin()) ++hi;
    if (hi == p.end()) --hi;
    const auto lo = std::prev(hi);
    const double f = (x - lo->first) / (hi->first - lo->first);
    auto mix = [f](double a, double b) { return a + (b - a) * f; };
    out = {mix(lo->second.ms, hi->second.ms), mix(lo->second.control, hi->second.control), std::max(lo->second.noise, hi->second.noise)};
    return static_cast<int>(p.size());
}
void projection() {
    const auto pre = prefill_rows();
    if (pre.empty()) return;
    const int T = *std::max_element(pre.begin(), pre.end()), chunks = std::max(1, PROMPT / T);
    struct Part { std::string name; int layers; };
    const std::vector<Part> parts = {{"GDP convolution and scan", N_GDP}, {"GDP gate, norm and wo", N_GDP}, {"wide write, GDP projections", N_GDP}, {"wide write, SMQA projections", N_SMQA},
        {"DSA index, history", N_SMQA}, {"sparse attention, history", N_SMQA}, {"router and routed_down", N_MOE}, {"experts skewed", N_MOE}, {"expert output reduction", N_MOE},
        {"routed_up", N_MOE}, {"shared expert pair", N_MOE}, {"dense FFN pair", N_DENSE}};
    if (std::none_of(g_records.begin(), g_records.end(), [&](const Record& r) { return r.rows == T; })) return;
    std::printf("\n%sPROJECTION, not a measurement: time per layer x layers of the 52 block pattern x %d chunks of %d rows = a prompt of %d tokens on one rank.\n"
                "Leaves out RDMA, drafter, embedding and first token, and adds up layers that the engine partly runs side by side (the expert output reduction\n"
                "beside the shared expert, for one). Expert layers count with their real widths and the skewed routing, attention with the history of each chunk,\n"
                "both linear between the measured points. A variant is compared with the control samples taken in turn with its own.\n",
                g_emu ? "EMULATED, the numbers mean nothing. " : "", chunks, T, PROMPT);
    std::printf("%-30s %6s  %-26s %12s %14s %12s\n", "layer", "layers", "variant", "ms / layer", "128K prompt", "vs upstream");
    double total = 0.0;
    std::string missing, missing_json;
    for (const auto& p : parts) {
        const bool experts = p.name == "experts skewed", hist = p.name.find("history") != std::string::npos;
        std::vector<std::string> variants = {"upstream"};
        for (const auto& r : g_records)
            if (r.rows == T && (r.name == p.name || (hist && r.name.compare(0, p.name.size(), p.name) == 0)) && std::find(variants.begin(), variants.end(), r.variant) == variants.end()) variants.push_back(r.variant);
        for (const auto& v : variants) {
            Point sum;
            int points = 0;
            auto add = [&](double x, bool acts, int layers) {
                Point q;
                points = at(p.name, acts ? v : "upstream", T, x, experts || hist, q);
                if (!acts) { q.control = q.ms; q.noise = 0.0; }
                sum.ms += q.ms * layers; sum.control += q.control * layers; sum.noise += q.noise * layers;
                return points > 0;
            };
            bool ok = true;
            const bool everywhere = std::any_of(g_records.begin(), g_records.end(), [&](const Record& r) { return r.rows == T && r.x == 0.0 && r.variant == v && r.name.compare(0, p.name.size(), p.name) == 0; });
            for (int c = 0; c < chunks && ok; ++c) {
                const double start = hist ? static_cast<double>(c) * T * g_dim.hist[1] / PROMPT : 0.0;
                if (experts) for (const auto& w : kExpertWidths) ok = ok && add(static_cast<double>(w.first) * g_dim.H / 3584.0, true, w.second);
                else ok = add(start, !hist || v == "upstream" || start + T > 65535 || everywhere, p.layers);     // AF_DSA_AG_PACK acts on positions past 64K only
            }
            if (!ok) {
                if (v == "upstream") { missing += (missing.empty() ? "" : "; ") + p.name; missing_json += (missing_json.empty() ? "\"" : ",\"") + p.name + "\""; }
                continue;
            }
            const double delta = sum.ms - sum.control;
            if (v == "upstream") total += sum.ms;
            const char* few = points > 1 ? "" : experts ? "  one width stands for all layers" : hist ? "  one history stands for all chunks" : "";
            char d[32] = "";
            if (v != "upstream") std::snprintf(d, sizeof d, "%+.1f ms", delta);
            std::printf("%-30s %6d  %-26s %12.4f %11.1f ms %12s%s%s\n", p.name.c_str(), p.layers, v.c_str(), sum.ms / chunks / p.layers, sum.ms, d,
                        v != "upstream" && std::fabs(delta) <= sum.noise ? "  inside the spread" : "", few);
            if (g_json) std::fprintf(g_json, "{\"type\":\"projection\",\"emulated\":%s,\"rdma\":\"left out\",\"layer\":\"%s\",\"layers\":%d,\"chunks\":%d,\"rows\":%d,\"variant\":\"%s\",\"ms_per_layer\":%.6f,"
                                     "\"prompt_ms\":%.4f,\"delta_ms\":%.4f,\"spread_ms\":%.4f,\"points\":%d}\n", g_emu ? "true" : "false", p.name.c_str(), p.layers, chunks, T, v.c_str(),
                                     sum.ms / chunks / p.layers, sum.ms, delta, sum.noise, points);
        }
    }
    std::printf("%-30s %6s  %-26s %12s %11.1f ms   sum of the upstream rows above, one after the other\n", missing.empty() ? "all of them" : "INCOMPLETE SUM", "", "upstream", "", total);
    if (!missing.empty()) std::printf("Not measured with %d rows and not in the sum: %s\n", T, missing.c_str());
    if (g_json) std::fprintf(g_json, "{\"type\":\"projection_sum\",\"emulated\":%s,\"rdma\":\"left out\",\"prompt_ms\":%.4f,\"complete\":%s,\"missing\":[%s]}\n", g_emu ? "true" : "false", total,
                             missing.empty() ? "true" : "false", missing_json.c_str());
}

// ---- main -----------------------------------------------------------------------------------------------------------
const std::vector<std::pair<std::string, void (*)()>> kParts = {{"bandwidth", part_bandwidth}, {"experts", part_experts}, {"gdp", part_gdp}, {"trunk", part_trunk}, {"optc", part_optc}, {"ffn", part_ffn},
                                                                {"smqa", part_smqa}, {"dsa", part_dsa}, {"lmhead", part_lmhead}};
std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v;
    for (size_t i = 0; i <= s.size();) { const size_t j = std::min(s.find(',', i), s.size()); if (j > i) v.push_back(s.substr(i, j - i)); i = j + 1; }
    return v;
}
void parse(int argc, char** argv) {
    bool rows_given = false, repeat_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string { if (i + 1 >= argc) die("%s needs a value", a.c_str()); return argv[++i]; };
        if (a == "--only") {
            g_opt.only = split(value());
            for (const auto& o : g_opt.only) if (std::none_of(kParts.begin(), kParts.end(), [&](const auto& p) { return p.first == o; })) die("no part is called %s, see --list", o.c_str());
        } else if (a == "--rows") {
            for (const auto& r : split(value())) { const int t = std::atoi(r.c_str()); if (t < 1 || t > 32768 || (t > 32 && t < 64)) die("--rows %s: 1 to 32 or 64 to 32768", r.c_str()); g_opt.rows.push_back(t); }
            rows_given = true;
        } else if (a == "--repeat") { g_opt.repeat = std::max(1, std::atoi(value().c_str())); repeat_given = true; }
        else if (a == "--max-gib") g_opt.max_gib = std::atof(value().c_str());
        else if (a == "--keep-gib") g_opt.keep_gib = std::max(1.0, std::atof(value().c_str()));
        else if (a == "--budget") g_opt.budget = std::atof(value().c_str());
        else if (a == "--json") g_opt.json = value();
        else if (a == "--quick") g_opt.quick = true;
        else if (a == "--tiny") g_opt.tiny = true;
        else if (a == "--wrong") g_opt.wrong = true;
        else if (a == "--list") { for (const auto& p : kParts) std::printf("%s\n", p.first.c_str()); std::exit(0); }
        else die("unknown option %s, the head of tests/af/bench_layers.cu lists them", a.c_str());
    }
    if (g_opt.quick) { if (g_opt.budget <= 0) g_opt.budget = 95.0; if (!repeat_given) g_opt.repeat = 6; }
    if (!rows_given) g_opt.rows = g_opt.tiny ? std::vector<int>{4, 32, 640} : g_opt.quick ? std::vector<int>{4, 16, 32, 2048, 16384}
                                                                                         : std::vector<int>{1, 2, 4, 8, 16, 32, 1024, 2048, 4096, 8192, 16384};
    if (g_opt.tiny) {
        g_dim.D = 256; g_dim.L = 256; g_dim.E = 16; g_dim.H = 512; g_dim.SH = 512; g_dim.DH = 512; g_dim.V = 2048; g_dim.B = 1024;
        g_dim.hist[0] = 2560; g_dim.hist[1] = 4096; g_dim.sp_min = 256; g_dim.score_floats = 8LL << 20; g_dim.w_dequant = 4ULL << 20;
        g_flush_bytes = 1 << 20; g_opt.keep_gib = std::min(g_opt.keep_gib, 1.0);
        if (!repeat_given) g_opt.repeat = 1;                     // nothing is timed there
    } else {
        g_opt.repeat = std::max(5, g_opt.repeat);
    }
    g_dim.B = std::max(g_dim.B, max_rows());
}

} // namespace

int main(int argc, char** argv) {
    g_t0 = std::chrono::steady_clock::now();
    parse(argc, argv);
    g_emu = gpuemu_name != nullptr;
    const DeviceProfile dev = detect_device(0);
    std::printf("bench_layers on %s, SM %d.%d, %d SMs%s\n", dev.name.c_str(), dev.sm_major, dev.sm_minor, dev.sm_count, g_emu ? ". EMULATED: times are host CPU times and mean nothing" : "");
    if (!g_emu && dev.sm_count != 48) std::printf("This is no DGX Spark (48 SMs). The numbers do not carry over.\n");
    for (char** e = environ; *e; ++e) if (!std::strncmp(*e, "NC_", 3) || !std::strncmp(*e, "AF_", 3)) std::printf("environment: %s\n", *e);
    if (!g_opt.json.empty()) { g_json = g_opt.json == "-" ? stdout : std::fopen(g_opt.json.c_str(), "w"); if (!g_json) die("cannot write %s", g_opt.json.c_str()); }
    if (g_json) std::fprintf(g_json, "{\"type\":\"run\",\"emulated\":%s,\"device\":\"%s\",\"sms\":%d,\"repeat\":%d,\"quick\":%s}\n", g_emu ? "true" : "false", dev.name.c_str(), dev.sm_count, g_opt.repeat, g_opt.quick ? "true" : "false");

    // The settings of NemoChonkEngine::init() for a FITQ2 checkpoint on two ranks. Every knob of the control arm is off.
    for (int k = 0; k < static_cast<int>(AfKnob::COUNT_); ++k) if (std::strncmp(af_info(static_cast<AfKnob>(k)).name, "AF_MOE_", 7) == 0) af_set(static_cast<AfKnob>(k), af_info(static_cast<AfKnob>(k)).off);
    for (AfKnob k : {AfKnob::AF_LMHEAD_M32, AfKnob::AF_DSA_WIDE8, AfKnob::AF_DSA_SHARED8, AfKnob::AF_DSA_KHOIST, AfKnob::AF_DSA_LDSM, AfKnob::AF_DSA_PIPE,
                     AfKnob::AF_GDP_PIPE2, AfKnob::AF_GDP_SCAN_V32, AfKnob::AF_GDP_SCAN_BF16, AfKnob::AF_GDP_WY3}) af_set(k, 0);
    af_set(AfKnob::AF_FITQ_WS_LAZY, 1);                                          // one stream, one workspace. Changes memory only
    set_moe_prefill_qmma_default(false); set_moe_prefill_allow_persist_l2(false); set_moe_prefill_track_a_cohort_default(0); set_gdp_wy_persist_default(false);
    set_smqa_fitq2_r13_opt(true); set_wide_residual_vec4_opt(true); set_rdma_wide_vec4_opt(true);
    set_fitq_moe_m64(true); set_fitq_moe_og10(true); set_fitq_moe_m64_l2_mode(1); set_fitq_ws_max_rows(g_dim.B); set_gdp_wy_prep_v2_h10(false);
    NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g_s, cudaStreamNonBlocking));
    cublasLtCreate(&g_lt);
    warmup_gdp_wy_workspace(); warmup_moe_prefill_workspace(); warmup_sparse_mqa_kernels(); warmup_quant_gemm_kernels();
    bind_fitq_workspace(g_s);
    {
        Pool keep;
        g_flush = reinterpret_cast<uint4*>(keep.zero<uint8_t>(g_flush_bytes)); g_sink = keep.zero<uint32_t>(1);
        check_compare();
        print_head();
        part_bandwidth();                                                        // always: the other tables refer to it
        gpu_state("before");
        for (const auto& p : kParts) {
            if (p.first == "bandwidth" || (!g_opt.only.empty() && std::find(g_opt.only.begin(), g_opt.only.end(), p.first) == g_opt.only.end())) continue;
            p.second();
            std::printf("  -- %s done after %.0f s, GPU memory now %.1f GiB, peak %.1f GiB\n", p.first.c_str(), seconds(), g_used / 1073741824.0, g_peak / 1073741824.0);
        }
        gpu_state("after");
    }
    projection();
    std::printf("\n%d cases in %.0f s, %d skipped, plain read %.1f GB/s. %s\n", g_cases, seconds(), g_skipped, g_read_gbs,
                g_wrong ? "FAILED: a knob that must not change results changed them" : "Every SAME_BITS variant that could be judged gave the bits of the control");
    if (g_unjudged) std::printf("No verdict on the bits of %d SAME_BITS variant(s): the control does not repeat its own bits.\n", g_unjudged);
    if (g_json) { std::fprintf(g_json, "{\"type\":\"end\",\"cases\":%d,\"skipped\":%d,\"wrong\":%d,\"unjudged\":%d,\"seconds\":%.1f}\n", g_cases, g_skipped, g_wrong, g_unjudged, seconds()); std::fflush(g_json); }
    std::fflush(stdout);
    return g_wrong ? 1 : 0;
}
