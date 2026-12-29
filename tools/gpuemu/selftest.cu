// gpuemu self test. Part 1 checks instruction semantics against plain host code and against the host implementations in
// NVIDIA's cuda_bf16.h / cuda_fp8.h / cuda_fp16.h. Part 2 makes every checker fire: each case runs in a child process
// that contains one deliberate bug and must be stopped with the expected message.
//   tools/gpuemu/run.sh -t tools/gpuemu/selftest.cu [substring]
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(3); } } while (0)

template <class T> __host__ __device__ uint16_t raw(T v) { return *reinterpret_cast<uint16_t*>(&v); }
template <class T> __host__ __device__ T mk(unsigned i) { T v; *reinterpret_cast<uint16_t*>(&v) = (uint16_t)i; return v; }
static int g_fail = 0;
static void check(const char* n, bool ok, double v = 0) { std::printf("  [%s] %s (%.6g)\n", ok ? "PASS" : "FAIL", n, v); if (!ok) g_fail++; }
template <class T> T* dmal(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> T* up(const std::vector<T>& v) { T* p = dmal<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
static float bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t ubits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// ---------------------------------------------------------------------------------------------------------------------
// integer instructions
// ---------------------------------------------------------------------------------------------------------------------
enum { NI = 27 };
__global__ void int_kernel(const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    uint32_t x = a[i], y = b[i], z = c[i], r; uint32_t* p = o + (size_t)i * NI;
    asm volatile("bfe.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y & 63), "r"(z & 63)); p[0] = r;
    asm volatile("bfe.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y & 63), "r"(z & 63)); p[1] = r;
    asm volatile("bfi.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(x), "r"(y), "r"(z & 63), "r"((z >> 8) & 63)); p[2] = r;
    p[3] = __popc(x); p[4] = __clz(x & y); p[5] = __ffs(x & y); p[6] = __brev(x); p[7] = __umulhi(x, y); p[8] = (uint32_t)__mulhi((int)x, (int)y);
    asm volatile("shf.l.wrap.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); p[9] = r;
    asm volatile("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(z & 63)); p[10] = r;
    asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); p[11] = r;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); p[12] = r;
    asm volatile("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); p[13] = r;
    asm volatile("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); p[14] = r;
    asm volatile("shl.b32 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(z & 63)); p[15] = r;
    asm volatile("shr.s32 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(z & 63)); p[16] = r;
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xE8;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); p[17] = r;
    p[18] = (uint32_t)(((uint64_t)x * y + z) >> 32); p[19] = x / (y | 1); p[20] = (uint32_t)((int)x % (int)(y | 1)); p[21] = __sad((int)x >> 4, (int)y >> 4, z);
    asm volatile("mad.lo.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); p[22] = r;
    asm volatile("bfind.shiftamt.u32 %0, %1;" : "=r"(r) : "r"(x >> (z & 31))); p[23] = r;
    asm volatile("bmsk.clamp.b32 %0, %1, %2;" : "=r"(r) : "r"(y & 63), "r"(z & 63)); p[24] = r;
    asm volatile("szext.clamp.s32 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(z & 63)); p[25] = r;
    asm volatile("szext.wrap.u32 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(z)); p[26] = r;
}
static uint32_t h_bfe(uint32_t a, uint32_t p, uint32_t l, bool sg) {
    uint32_t sb = !sg || !l ? 0 : (a >> std::min(p + l - 1, 31u)) & 1, d = 0; for (uint32_t i = 0; i < 32; i++) d |= ((i < l && p + i <= 31) ? (a >> (p + i)) & 1 : sb) << i; return d;
}
static void t_int() {
    const int n = 4096; std::mt19937 g(1); std::vector<uint32_t> a(n), b(n), c(n); for (int i = 0; i < n; i++) { a[i] = g(); b[i] = g(); c[i] = g(); if (i % 7 == 0) a[i] = 0; if (i % 11 == 0) b[i] = 0xffffffffu; }
    auto *da = up(a), *db = up(b), *dc = up(c); auto* o = dmal<uint32_t>((size_t)n * NI); int_kernel<<<n / 128, 128>>>(da, db, dc, o, n); CK(cudaGetLastError()); auto r = down(o, (size_t)n * NI); int bad[NI] = {};
    for (int i = 0; i < n; i++) {
        uint32_t x = a[i], y = b[i], z = c[i], e[NI]; auto by = [](uint32_t v, int k) { return (v >> (8 * k)) & 255; };
        e[0] = h_bfe(x, y & 63, z & 63, false); e[1] = h_bfe(x, y & 63, z & 63, true);
        { uint32_t f = y, p = z & 63, l = (z >> 8) & 63; for (uint32_t k = 0; k < l && p + k < 32; k++) f = (f & ~(1u << (p + k))) | ((x >> k & 1) << (p + k)); e[2] = f; }
        e[3] = __builtin_popcount(x); e[4] = (x & y) ? __builtin_clz(x & y) : 32; e[5] = __builtin_ffs((int)(x & y)); { uint32_t v = 0; for (int k = 0; k < 32; k++) v |= (x >> k & 1) << (31 - k); e[6] = v; }
        e[7] = (uint32_t)(((uint64_t)x * y) >> 32); e[8] = (uint32_t)(((int64_t)(int)x * (int)y) >> 32);
        { uint32_t s = z & 31; e[9] = s ? (y << s) | (x >> (32 - s)) : y; } { uint32_t s = std::min(z & 63, 32u); e[10] = (uint32_t)(((uint64_t)y << 32 | x) >> s); }
        { uint64_t s = (uint64_t)y << 32 | x; uint32_t v = 0; for (int k = 0; k < 4; k++) { uint32_t q = z >> (4 * k) & 15, t = (uint32_t)(s >> (8 * (q & 7))) & 255; if (q & 8) t = t & 128 ? 255 : 0; v |= t << (8 * k); } e[11] = v; }
        int d0 = 0, d2 = 0; uint32_t d1 = 0; for (int k = 0; k < 4; k++) { d0 += (int8_t)by(x, k) * (int8_t)by(y, k); d1 += by(x, k) * by(y, k); d2 += (int)by(x, k) * (int8_t)by(y, k); } e[12] = z + d0; e[13] = z + d1; e[14] = z + d2;
        e[15] = (z & 63) > 31 ? 0 : x << (z & 63); e[16] = (uint32_t)((int)x >> std::min(z & 63, 31u)); e[17] = (x & y) | (x & z) | (y & z); e[18] = (uint32_t)(((uint64_t)x * y + z) >> 32); e[19] = x / (y | 1);
        { int64_t q = (int)x, w = (int)(y | 1); e[20] = (uint32_t)(int)(q % w); } { int q = (int)x >> 4, w = (int)y >> 4; e[21] = z + (uint32_t)std::abs(q - w); } e[22] = x * y + z; { uint32_t v = x >> (z & 31); e[23] = v ? __builtin_clz(v) : 0xffffffffu; }
        { uint32_t q = y & 63, w = z & 63, v = 0; for (uint32_t k = 0; k < w && q + k < 32; k++) v |= 1u << (q + k); e[24] = v; v = 0; for (uint32_t k = 0; k < 32 && w; k++) v |= (x >> std::min(k, std::min(w, 32u) - 1) & 1) << k; e[25] = v; w = z & 31; v = 0; for (uint32_t k = 0; k < w; k++) v |= x & 1u << k; e[26] = v; }
        for (int k = 0; k < NI; k++) bad[k] += r[(size_t)i * NI + k] != e[k];
    }
    int tot = 0; for (int k = 0; k < NI; k++) { if (bad[k]) std::printf("    integer op %d: %d mismatches\n", k, bad[k]); tot += bad[k]; } check("27 integer instructions", tot == 0, tot);
}

// ---------------------------------------------------------------------------------------------------------------------
// conversions, exhaustively over 16 and 8 bit inputs
// ---------------------------------------------------------------------------------------------------------------------
__global__ void cvt_kernel(const float* x, int n, uint16_t* b, uint16_t* h, uint8_t* e4, uint8_t* e5, float* fb, float* fh, float* f4, float* f5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { b[i] = raw(__float2bfloat16(x[i])); h[i] = raw(__float2half(x[i])); __nv_fp8_e4m3 q(x[i]); e4[i] = q.__x; __nv_fp8_e5m2 w(x[i]); e5[i] = w.__x; }
    if (i < 65536) { fb[i] = __bfloat162float(mk<__nv_bfloat16>(i)); fh[i] = __half2float(mk<__half>(i)); }
    if (i < 256) { __nv_fp8_e4m3 q; q.__x = (unsigned char)i; f4[i] = float(q); __nv_fp8_e5m2 w; w.__x = (unsigned char)i; f5[i] = float(w); }
}
static void t_cvt() {
    std::mt19937 g(2); std::vector<float> x; for (int i = 0; i < 65536; i++) x.push_back(bits((uint32_t)i << 16 | (i % 3 == 0 ? 0x8000u : i % 3 == 1 ? 0x7fffu : 0x8001u)));
    for (int i = 0; i < 60000; i++) x.push_back(bits(g())); for (int i = 0; i < 60000; i++) x.push_back(std::ldexp((float)(int)(g() % 4096) - 2048, (int)(g() % 40) - 34)); while (x.size() % 256) x.push_back(0);
    int n = (int)x.size(); auto* d = up(x); auto *b = dmal<uint16_t>(n), *h = dmal<uint16_t>(n); auto *e4 = dmal<uint8_t>(n), *e5 = dmal<uint8_t>(n); auto *fb = dmal<float>(65536), *fh = dmal<float>(65536), *f4 = dmal<float>(256), *f5 = dmal<float>(256);
    cvt_kernel<<<n / 256, 256>>>(d, n, b, h, e4, e5, fb, fh, f4, f5); auto rb = down(b, n), rh = down(h, n); auto r4 = down(e4, n), r5 = down(e5, n); auto qb = down(fb, 65536), qh = down(fh, 65536), q4 = down(f4, 256), q5 = down(f5, 256);
    int k[8] = {}; auto isn = [](float v) { return v != v; };
    for (int i = 0; i < n; i++) {
        if (isn(x[i])) { k[0] += !isn(__bfloat162float(mk<__nv_bfloat16>(rb[i]))); k[2] += (r4[i] & 0x7f) != 0x7f; continue; }
        if (std::fabs(x[i]) >= 1.17549435e-38f) k[0] += rb[i] != raw(__float2bfloat16(x[i]));                     // f32 subnormal inputs are flushed by the device under fast math
        k[1] += rh[i] != raw(__float2half(x[i])); __nv_fp8_e4m3 q(x[i]); k[2] += r4[i] != q.__x; __nv_fp8_e5m2 w(x[i]); k[3] += r5[i] != w.__x;
    }
    for (int i = 0; i < 65536; i++) { float e = __bfloat162float(mk<__nv_bfloat16>(i)); if (std::fabs(e) < 1.17549435e-38f) { k[4] += std::fabs(qb[i]) >= 1.17549435e-38f; } else k[4] += isn(e) ? !isn(qb[i]) : e != qb[i]; e = __half2float(mk<__half>(i)); k[5] += isn(e) ? !isn(qh[i]) : e != qh[i]; }
    for (int i = 0; i < 256; i++) { __nv_fp8_e4m3 q; q.__x = (unsigned char)i; float e = float(q); k[6] += isn(e) ? !isn(q4[i]) : e != q4[i]; __nv_fp8_e5m2 w; w.__x = (unsigned char)i; e = float(w); k[7] += isn(e) ? !isn(q5[i]) : e != q5[i]; }
    const char* nm[8] = {"f32 -> bf16 against cuda_bf16.h host code", "f32 -> f16 against cuda_fp16.h host code", "f32 -> e4m3 against cuda_fp8.h host code", "f32 -> e5m2 against cuda_fp8.h host code", "bf16 -> f32, all 65536 values", "f16 -> f32, all 65536 values", "e4m3 -> f32, all 256 values", "e5m2 -> f32, all 256 values"};
    for (int i = 0; i < 8; i++) check(nm[i], k[i] == 0, k[i]);
}

// ---------------------------------------------------------------------------------------------------------------------
// floating point functions
// ---------------------------------------------------------------------------------------------------------------------
__global__ void flt_kernel(const float* x, int n, float* o) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; float v = x[i]; float* p = o + i * 8;
    p[0] = expf(v); p[1] = tanhf(v); p[2] = rsqrtf(fabsf(v)); p[3] = sqrtf(fabsf(v)); p[4] = 1.0f / v; p[5] = logf(fabsf(v)); p[6] = fmaf(v, 1.0000001f, -v); p[7] = rintf(v);
}
static void t_flt() {
    const int n = 8192; std::mt19937 g(3); std::normal_distribution<float> nd(0, 6); std::vector<float> x(n); for (auto& v : x) { v = nd(g); if (std::fabs(v) < 1e-3f) v = 1.5f; }
    auto* d = up(x); auto* o = dmal<float>(n * 8); flt_kernel<<<n / 128, 128>>>(d, n, o); auto r = down(o, n * 8); double w[8] = {};
    for (int i = 0; i < n; i++) { double v = x[i], a = std::fabs(v); double e[8] = {std::exp(v), std::tanh(v), 1 / std::sqrt(a), std::sqrt(a), 1 / v, std::log(a), (double)std::fma(x[i], 1.0000001f, -x[i]), std::nearbyint(v)}; for (int k = 0; k < 8; k++) w[k] = std::max(w[k], std::fabs(r[i * 8 + k] - e[k]) / (k == 5 ? std::max(1.0, std::fabs(e[k])) : std::max(1e-30, std::fabs(e[k])))); }
    const char* nm[8] = {"exp", "tanh", "rsqrt", "sqrt", "rcp", "log", "fma (single rounding)", "rint"}; for (int k = 0; k < 8; k++) check(nm[k], w[k] < (k >= 6 ? 1e-30 : 1.2e-6), w[k]);
}

// ---------------------------------------------------------------------------------------------------------------------
// warp level operations
// ---------------------------------------------------------------------------------------------------------------------
__global__ void warp_kernel(const uint32_t* a, uint32_t* o) {
    int t = threadIdx.x, l = t & 31; uint32_t v = a[t]; uint32_t* p = o + t * 10; int pred;
    p[0] = __shfl_up_sync(~0u, v, 3); p[1] = __shfl_down_sync(~0u, v, 5); p[2] = __shfl_xor_sync(~0u, v, 9); p[3] = __shfl_sync(~0u, v, (l * 7 + 1) & 31); p[4] = __ballot_sync(~0u, v & 1); p[5] = __any_sync(~0u, (v & 0xff) == 7); p[6] = __all_sync(~0u, v != 12345);
    p[7] = __match_any_sync(~0u, v % 5); p[8] = __match_all_sync(~0u, l < 32 ? 77u : 0u, &pred) + pred;
    uint32_t m = l < 13 ? 0x1fffu : 0xffffe000u; if (l < 13) p[9] = __ballot_sync(m, v & 2) ^ __shfl_sync(m, v, 0); else p[9] = __ballot_sync(m, v & 4) + __shfl_sync(m, v, 31);
}
static void t_warp() {
    std::mt19937 g(4); std::vector<uint32_t> a(256); for (auto& v : a) v = g(); auto* d = up(a); auto* o = dmal<uint32_t>(2560); warp_kernel<<<1, 256>>>(d, o); auto r = down(o, 2560); int bad = 0;
    for (int t = 0; t < 256; t++) {
        int l = t & 31; const uint32_t* w = &a[t & ~31]; uint32_t e[10] = {}; e[0] = l >= 3 ? w[l - 3] : w[l]; e[1] = l + 5 < 32 ? w[l + 5] : w[l]; e[2] = w[l ^ 9]; e[3] = w[(l * 7 + 1) & 31]; e[6] = 1;
        uint32_t b2 = 0, b4 = 0; for (int i = 0; i < 32; i++) { e[4] |= (w[i] & 1) << i; e[5] |= (w[i] & 0xff) == 7; e[6] &= w[i] != 12345; e[7] |= (uint32_t)(w[i] % 5 == w[l] % 5) << i; if (i < 13) b2 |= (w[i] >> 1 & 1) << i; else b4 |= (w[i] >> 2 & 1) << i; }
        e[8] = ~0u + 1u; e[9] = l < 13 ? b2 ^ w[0] : b4 + w[31]; for (int k = 0; k < 10; k++) bad += e[k] != r[t * 10 + k];
    }
    check("shfl, vote, match, disjoint masks", bad == 0, bad);
}

// ---------------------------------------------------------------------------------------------------------------------
// tensor core: fragments are filled from the lane layouts in the PTX ISA documentation
// ---------------------------------------------------------------------------------------------------------------------
__global__ void mma_s8_kernel(const int8_t* A, const int8_t* B, int32_t* C) {                 // A[16][32] B[32][8] C[16][8]
    int l = threadIdx.x, g = l >> 2, q = (l & 3) * 4; uint32_t a[4], b[2]; int c[4] = {1, 2, 3, 4};
    for (int k = 0; k < 4; k++) { int row = g + (k & 1) * 8, col = q + (k >> 1) * 16; a[k] = 0; for (int i = 0; i < 4; i++) a[k] |= (uint32_t)(uint8_t)A[row * 32 + col + i] << (8 * i); }
    for (int k = 0; k < 2; k++) { b[k] = 0; for (int i = 0; i < 4; i++) b[k] |= (uint32_t)(uint8_t)B[(q + k * 16 + i) * 8 + g] << (8 * i); }
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    for (int k = 0; k < 4; k++) C[(g + (k >> 1) * 8) * 8 + (l & 3) * 2 + (k & 1)] = c[k] - (k + 1);
}
template <int FP16> __global__ void mma_16_kernel(const uint16_t* A, const uint16_t* B, float* C) {   // A[16][16] B[16][8]
    int l = threadIdx.x, g = l >> 2, q = (l & 3) * 2; uint32_t a[4], b[2]; float c[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; k++) { int row = g + (k & 1) * 8, col = q + (k >> 1) * 8; a[k] = A[row * 16 + col] | (uint32_t)A[row * 16 + col + 1] << 16; }
    for (int k = 0; k < 2; k++) b[k] = B[(q + k * 8) * 8 + g] | (uint32_t)B[(q + k * 8 + 1) * 8 + g] << 16;
    if (FP16) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    else asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    for (int k = 0; k < 4; k++) C[(g + (k >> 1) * 8) * 8 + (l & 3) * 2 + (k & 1)] = c[k];
}
__global__ void mma_e4_kernel(const uint8_t* A, const uint8_t* B, float* C) {                 // A[16][32] B[32][8]
    int l = threadIdx.x, g = l >> 2, q = (l & 3) * 4; uint32_t a[4], b[2]; float c[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; k++) { int row = g + (k & 1) * 8, col = q + (k >> 1) * 16; a[k] = 0; for (int i = 0; i < 4; i++) a[k] |= (uint32_t)A[row * 32 + col + i] << (8 * i); }
    for (int k = 0; k < 2; k++) { b[k] = 0; for (int i = 0; i < 4; i++) b[k] |= (uint32_t)B[(q + k * 16 + i) * 8 + g] << (8 * i); }
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    for (int k = 0; k < 4; k++) C[(g + (k >> 1) * 8) * 8 + (l & 3) * 2 + (k & 1)] = c[k];
}
// ldmatrix.x4 of an 8x8 b16 matrix: register k of lane l holds elements (l/4, 2*(l%4)) and the next one of matrix k
__global__ void ldm_kernel(const uint16_t* M, uint32_t* o) {
    __shared__ __align__(16) uint16_t s[4][8][8]; for (int i = threadIdx.x; i < 256; i += 32) (&s[0][0][0])[i] = M[i]; __syncwarp();
    int l = threadIdx.x, m = l >> 3, r = l & 7; uint32_t p = (uint32_t)__cvta_generic_to_shared(&s[m][r][0]), x[4], y[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(p)); asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(y[0]), "=r"(y[1]), "=r"(y[2]), "=r"(y[3]) : "r"(p));
    for (int k = 0; k < 4; k++) { o[l * 8 + k] = x[k]; o[l * 8 + 4 + k] = y[k]; }
}
// 9.7.16.5.15, figure 108: two 16x16 matrices of bytes, .trans. Lane l holds rows 4*(l%4)..+3 of columns l/4 (first register) and l/4 + 8 (second)
__global__ void ldm16_kernel(const uint8_t* M, uint32_t* o) {
    __shared__ __align__(16) uint8_t s[2][16][16]; for (int i = threadIdx.x; i < 512; i += 32) (&s[0][0][0])[i] = M[i]; __syncwarp();
    int l = threadIdx.x; uint32_t p = (uint32_t)__cvta_generic_to_shared(&s[l >> 4][l & 15][0]), x[4];
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(p)); for (int k = 0; k < 4; k++) o[l * 4 + k] = x[k];
}
__global__ void mma_tf_kernel(const float* a, const float* b, float* c) {     // m16n8k8 tf32, a[16][8], b[8][8] with k first
    int l = threadIdx.x, g = l >> 2, j = l & 3; float d[4], x[4] = {a[g * 8 + j], a[(g + 8) * 8 + j], a[g * 8 + j + 4], a[(g + 8) * 8 + j + 4]}, y[2] = {b[j * 8 + g], b[(j + 4) * 8 + g]}, z = 0.0f;
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};" : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]), "f"(y[0]), "f"(y[1]), "f"(z));
    c[g * 8 + 2 * j] = d[0]; c[g * 8 + 2 * j + 1] = d[1]; c[(g + 8) * 8 + 2 * j] = d[2]; c[(g + 8) * 8 + 2 * j + 1] = d[3];
}
static void t_mma() {
    std::mt19937 g(5); std::vector<int8_t> A(512), B(256); for (auto& v : A) v = (int8_t)g(); for (auto& v : B) v = (int8_t)g(); auto* C = dmal<int32_t>(128); mma_s8_kernel<<<1, 32>>>(up(A), up(B), C); auto r = down(C, 128); int bad = 0;
    for (int m = 0; m < 16; m++) for (int n = 0; n < 8; n++) { int s = 0; for (int k = 0; k < 32; k++) s += A[m * 32 + k] * B[k * 8 + n]; bad += s != r[m * 8 + n]; } check("mma m16n8k32 s8", bad == 0, bad);
    std::normal_distribution<float> nd(0, 1);
    for (int fp16 = 0; fp16 < 2; fp16++) {
        std::vector<uint16_t> a(256), b(128); std::vector<float> fa(256), fb(128); auto q = [&](float v, uint16_t& u) { if (fp16) { __half h = __float2half(v); u = raw(h); return __half2float(h); } __nv_bfloat16 h = __float2bfloat16(v); u = raw(h); return __bfloat162float(h); };
        for (int i = 0; i < 256; i++) fa[i] = q(nd(g), a[i]); for (int i = 0; i < 128; i++) fb[i] = q(nd(g), b[i]); auto* c = dmal<float>(128); if (fp16) mma_16_kernel<1><<<1, 32>>>(up(a), up(b), c); else mma_16_kernel<0><<<1, 32>>>(up(a), up(b), c); auto z = down(c, 128); double w = 0;
        for (int m = 0; m < 16; m++) for (int n = 0; n < 8; n++) { double s = 0; for (int k = 0; k < 16; k++) s += (double)fa[m * 16 + k] * fb[k * 8 + n]; w = std::max(w, std::fabs(s - z[m * 8 + n])); } check(fp16 ? "mma m16n8k16 f16" : "mma m16n8k16 bf16", w < 2e-6, w);
    }
    { std::vector<uint8_t> a(512), b(256); auto f = [](uint8_t x) { __nv_fp8_e4m3 q; q.__x = x; return (double)float(q); }; for (auto& v : a) { __nv_fp8_e4m3 q(nd(g)); v = q.__x; } for (auto& v : b) { __nv_fp8_e4m3 q(nd(g)); v = q.__x; } auto* c = dmal<float>(128); mma_e4_kernel<<<1, 32>>>(up(a), up(b), c); auto z = down(c, 128); double w = 0;
      for (int m = 0; m < 16; m++) for (int n = 0; n < 8; n++) { double s = 0; for (int k = 0; k < 32; k++) s += f(a[m * 32 + k]) * f(b[k * 8 + n]); w = std::max(w, std::fabs(s - z[m * 8 + n])); } check("mma m16n8k32 e4m3", w < 2e-6, w); }
    { std::vector<uint16_t> m(256); for (int i = 0; i < 256; i++) m[i] = (uint16_t)i; auto* o = dmal<uint32_t>(256); ldm_kernel<<<1, 32>>>(up(m), o); auto z = down(o, 256); int bd = 0;
      for (int l = 0; l < 32; l++) for (int k = 0; k < 4; k++) { int i = l >> 2, j = (l & 3) * 2; auto e = [&](int a, int b) { return (uint32_t)(k * 64 + a * 8 + b); }; bd += z[l * 8 + k] != (e(i, j) | e(i, j + 1) << 16); bd += z[l * 8 + 4 + k] != (e(j, i) | e(j + 1, i) << 16); } check("ldmatrix x4 b16, plain and transposed", bd == 0, bd); }
    { std::vector<uint8_t> m(512); for (auto& v : m) v = (uint8_t)g(); auto* o = dmal<uint32_t>(128); ldm16_kernel<<<1, 32>>>(up(m), o); auto z = down(o, 128); int bd = 0;
      for (int l = 0; l < 32; l++) for (int q = 0; q < 2; q++) for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) bd += (uint8_t)(z[l * 4 + q * 2 + h] >> 8 * k) != m[q * 256 + ((l & 3) * 4 + k) * 16 + (l >> 2) + 8 * h]; check("ldmatrix m16n16 x2 b8, transposed", bd == 0, bd); }
    { std::vector<float> a(128), b(64); for (auto* v : {&a, &b}) for (auto& x : *v) x = (float)((int)(g() % 2047) - 1023) / 256.0f; auto* c = dmal<float>(128); mma_tf_kernel<<<1, 32>>>(up(a), up(b), c); auto z = down(c, 128); double w = 0;
      for (int m = 0; m < 16; m++) for (int n = 0; n < 8; n++) { double s = 0; for (int k = 0; k < 8; k++) s += (double)a[m * 8 + k] * b[k * 8 + n]; w = std::max(w, std::fabs(s - z[m * 8 + n])); } check("mma m16n8k8 tf32", w < 1e-5, w); }
}

// ---------------------------------------------------------------------------------------------------------------------
// corner cases written down from the PTX ISA manual (version 9.5), section numbers in the comments
// ---------------------------------------------------------------------------------------------------------------------
#define F2I(k, rnd, dt, T, reg) { T r_; asm volatile("cvt." rnd "." dt ".f32 %0, %1;" : reg(r_) : "f"(v)); p[k] = (long long)r_; }
#define D2I(k, rnd, dt, T, reg) { T r_; asm volatile("cvt." rnd "." dt ".f64 %0, %1;" : reg(r_) : "d"(w)); p[k] = (long long)r_; }
__global__ void f2i_kernel(const float* x, const double* y, long long* o) {
    float v = x[threadIdx.x]; double w = y[threadIdx.x]; long long* p = o + threadIdx.x * 12;
    F2I(0, "rni", "s32", int, "=r") F2I(1, "rzi", "s32", int, "=r") F2I(2, "rmi", "s32", int, "=r") F2I(3, "rpi", "s32", int, "=r") F2I(4, "rni", "u32", unsigned, "=r") F2I(5, "rzi", "s64", long long, "=l") F2I(6, "rzi", "u64", unsigned long long, "=l")
    D2I(7, "rzi", "s32", int, "=r") D2I(8, "rni", "u32", unsigned, "=r") D2I(9, "rmi", "s64", long long, "=l") F2I(10, "rni", "s16", short, "=h") F2I(11, "rzi", "u16", unsigned short, "=h")
}
__global__ void shf_kernel(uint32_t a, uint32_t b, uint32_t* o) {
    uint32_t c = blockIdx.x * 8 + threadIdx.x, r; if (c >= 80) c = 0xffffffe0u + (c - 80); uint32_t* p = o + (blockIdx.x * 8 + threadIdx.x) * 4;
    asm volatile("shf.l.clamp.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); p[0] = r; asm volatile("shf.l.wrap.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); p[1] = r;
    asm volatile("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); p[2] = r; asm volatile("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); p[3] = r;
}
__global__ void bf_kernel(uint32_t a, uint32_t b, uint32_t* o) {              // positions and lengths over the whole 0..255 range and beyond (only 8 bits count)
    uint32_t i = blockIdx.x * 256 + threadIdx.x, q = i % 300, l = i / 300 * 9, r; uint32_t* p = o + i * 3; asm volatile("bfe.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(q), "r"(l)); p[0] = r;
    asm volatile("bfe.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(q), "r"(l)); p[1] = r; asm volatile("bfi.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(q), "r"(l)); p[2] = r;
}
__global__ void cvt2_kernel(const float* x, uint32_t* o) {                    // operand a goes to the upper half of the result
    unsigned short e; uint32_t h; float a = x[0], b = x[1]; asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e) : "f"(a), "f"(b)); o[0] = e; asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(e)); o[1] = h;
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(a), "f"(b)); o[2] = h;
}
// 9.7.16.3: SF_A for rows g and g+8 comes from the lower or upper two threads of quad g, SF_B for column g from one thread of quad g
template <int BA, int TA, int BB, int TB> __device__ void mma_sf(const uint8_t* A, const uint8_t* B, const uint32_t* sf, float* C) {
    int l = threadIdx.x, g = l >> 2, q = (l & 3) * 4; uint32_t a[4], b[2]; float c[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; k++) { int row = g + (k & 1) * 8, col = q + (k >> 1) * 16; a[k] = 0; for (int i = 0; i < 4; i++) a[k] |= (uint32_t)A[row * 32 + col + i] << (8 * i); }
    for (int k = 0; k < 2; k++) { b[k] = 0; for (int i = 0; i < 4; i++) b[k] |= (uint32_t)B[(q + k * 16 + i) * 8 + g] << (8 * i); }
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sf[l]), "n"(BA), "n"(TA), "r"(sf[32 + l]), "n"(BB), "n"(TB));
    for (int k = 0; k < 4; k++) C[(g + (k >> 1) * 8) * 8 + (l & 3) * 2 + (k & 1)] = c[k];
}
__global__ void mma_sf_kernel(const uint8_t* A, const uint8_t* B, const uint32_t* sf, float* C) { mma_sf<0, 0, 0, 0>(A, B, sf, C); mma_sf<1, 1, 3, 2>(A, B, sf, C + 128); mma_sf<3, 0, 1, 3>(A, B, sf, C + 256); }
static void t_isa() {
    const float inf = INFINITY; std::vector<float> x = {0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -2.7f, 2.7f, NAN, inf, -inf, 3e9f, -3e9f, 5e9f, 1e20f, -1e20f, 70000.3f, -40000.0f, 65535.5f, 2147483648.0f, 9.3e18f, 1.9e19f, -0.0f, 1e-40f, 123456.789f}; x.resize(32, -7.5f); std::vector<double> y(x.begin(), x.end());
    auto* o = dmal<long long>(32 * 12); f2i_kernel<<<1, 32>>>(up(x), up(y), o); auto r = down(o, 32 * 12); int bad = 0;
    for (int i = 0; i < 32; i++) {
        double v = x[i]; auto lim = [&](double t, double lo, double hi, long long nan) { return v != v ? nan : t <= lo ? (long long)lo : t >= hi ? (hi > 1.8e19 ? -1ll : hi > 9.2e18 ? INT64_MAX : (long long)hi) : hi > 1.8e19 ? (long long)(unsigned long long)t : (long long)t; }; double I = 2147483647., U = 4294967295., L = 9223372036854775807., W = 18446744073709551615.; long long m = INT64_MIN;
        long long e[12] = {lim(std::nearbyint(v), -I - 1, I, 0), lim(std::trunc(v), -I - 1, I, 0), lim(std::floor(v), -I - 1, I, 0), lim(std::ceil(v), -I - 1, I, 0), lim(std::nearbyint(v), 0, U, 0), lim(std::trunc(v), -L, L, m), lim(std::trunc(v), 0, W, m), lim(std::trunc(v), -I - 1, I, -(1ll << 31)), lim(std::nearbyint(v), 0, U, 1ll << 31), lim(std::floor(v), -L, L, m), lim(std::nearbyint(v), -32768, 32767, 0), lim(std::trunc(v), 0, 65535, 0)};
        for (int k = 0; k < 12; k++) if (r[i * 12 + k] != e[k]) { bad++; std::printf("    float to integer, input %g, form %d: got %lld, want %lld\n", v, k, r[i * 12 + k], e[k]); }
    }
    check("cvt float to integer: four roundings, clamping, NaN", bad == 0, bad);
    { uint32_t a = 0x89abcdefu, b = 0x71234567u; auto* p = dmal<uint32_t>(12 * 8 * 4); shf_kernel<<<12, 8>>>(a, b, p); auto z = down(p, 12 * 8 * 4); uint64_t w = (uint64_t)b << 32 | a; bad = 0;
      for (uint32_t i = 0; i < 96; i++) { uint32_t c = i < 80 ? i : 0xffffffe0u + (i - 80), cl = std::min(c, 32u), wr = c & 31; const uint32_t e[4] = {(uint32_t)((w << cl) >> 32), (uint32_t)((w << wr) >> 32), (uint32_t)(w >> cl), (uint32_t)(w >> wr)}; for (int k = 0; k < 4; k++) bad += z[i * 4 + k] != e[k]; } check("shf left and right, clamp and wrap, amounts past 32", bad == 0, bad); }
    { uint32_t a = 0xb3c5a96du, b = 0x5a5a1234u; const int n = 36 * 256; auto* p = dmal<uint32_t>(n * 3); bf_kernel<<<n / 256, 256>>>(a, b, p); auto z = down(p, n * 3); bad = 0;
      for (int i = 0; i < n; i++) { uint32_t q = (i % 300) & 255, l = (i / 300 * 9) & 255, f = b; for (uint32_t k = 0; k < l && q + k < 32; k++) f = (f & ~(1u << (q + k))) | ((a >> k & 1) << (q + k)); bad += z[i * 3] != h_bfe(a, q, l, false); bad += z[i * 3 + 1] != h_bfe(a, q, l, true); bad += z[i * 3 + 2] != f; } check("bfe and bfi, positions and lengths past the register", bad == 0, bad); }
    { auto* p = dmal<uint32_t>(3); cvt2_kernel<<<1, 1>>>(up(std::vector<float>{1.0f, -2.0f}), p); auto z = down(p, 3); check("packed conversions: operand a in the upper half", z[0] == 0x38c0u && z[1] == 0x3c00c000u && z[2] == 0x3f80c000u, z[0]); }
    { std::mt19937 g(7); std::normal_distribution<float> nd(0, 1); auto f = [](uint8_t u) { __nv_fp8_e4m3 q; q.__x = u; return (double)float(q); }; std::vector<uint8_t> A(512), B(256); for (auto& v : A) { __nv_fp8_e4m3 q(nd(g)); v = q.__x; } for (auto& v : B) { __nv_fp8_e4m3 q(nd(g)); v = q.__x; }
      std::vector<uint32_t> sf(64); for (auto& v : sf) for (int k = 0; k < 4; k++) v |= (uint32_t)(121 + g() % 13) << (8 * k); auto* c = dmal<float>(384); mma_sf_kernel<<<1, 32>>>(up(A), up(B), up(sf), c); auto z = down(c, 384); const int sel[3][4] = {{0, 0, 0, 0}, {1, 1, 3, 2}, {3, 0, 1, 3}}; double w = 0;
      for (int t = 0; t < 3; t++) for (int m = 0; m < 16; m++) for (int n = 0; n < 8; n++) { double s = 0; for (int k = 0; k < 32; k++) s += f(A[m * 32 + k]) * f(B[k * 8 + n]); auto sc = [&](uint32_t u, int by) { return std::ldexp(1.0, (int)(u >> (8 * by) & 255) - 127); };
          s *= sc(sf[(m & 7) * 4 + 2 * sel[t][1] + (m >> 3)], sel[t][0]) * sc(sf[32 + n * 4 + sel[t][3]], sel[t][2]); w = std::max(w, std::fabs(s - z[t * 128 + m * 8 + n]) / std::max(1.0, std::fabs(s))); } check("mma m16n8k32 e4m3 with block scale, three selector settings", w < 1e-6, w); }
}

// ---------------------------------------------------------------------------------------------------------------------
// memory model: atomics over many CTAs, CTAs that wait for each other, cp.async, conditional graphs
// ---------------------------------------------------------------------------------------------------------------------
__global__ void atom_kernel(uint32_t* s, unsigned long long* q, float* f) { uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; atomicAdd(&s[0], i); atomicMax(&s[1], i * 7 % 10007); atomicInc(&s[2], 99); atomicAdd(q, (unsigned long long)i << 20); atomicAdd(f, 1.0f); for (uint32_t o = s[3];;) { uint32_t n = atomicCAS(&s[3], o, o + 1); if (n == o) break; o = n; } }
__global__ void chain_kernel(volatile uint32_t* flag, uint32_t* o) {        // CTA i waits for CTA i+1: needs every CTA resident
    int i = blockIdx.x, n = gridDim.x; if (threadIdx.x == 0) { if (i + 1 < n) while (flag[i + 1] == 0u) {} __threadfence(); o[i] = i + 1 < n ? o[i + 1] + 1 : 1; __threadfence(); flag[i] = 1; } __syncthreads();
}
__global__ void cpa_kernel(const uint32_t* x, uint32_t* o) {
    __shared__ __align__(16) uint32_t s[128]; int t = threadIdx.x; uint32_t p = (uint32_t)__cvta_generic_to_shared(&s[t * 4]); asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\ncp.async.commit_group;\ncp.async.wait_group 0;" ::"r"(p), "l"(x + t * 4) : "memory"); __syncthreads();
    for (int k = 0; k < 4; k++) o[t * 4 + k] = s[((t + 5) & 31) * 4 + k];
}
__global__ void cond_kernel(cudaGraphConditionalHandle h, const uint32_t* v) { cudaGraphSetConditional(h, *v); }
__global__ void add_kernel(uint32_t* o, uint32_t v) { o[0] = o[0] * 10 + v; }
static void t_mem() {
    std::vector<uint32_t> s0(4, 0); auto* s = up(s0); std::vector<unsigned long long> q0(1, 0); auto* q = up(q0); std::vector<float> f0(1, 0); auto* f = up(f0); atom_kernel<<<64, 128>>>(s, q, f); auto r = down(s, 4); auto rq = down(q, 1); auto rf = down(f, 1); uint32_t n = 8192, mx = 0; for (uint32_t i = 0; i < n; i++) mx = std::max(mx, i * 7 % 10007);
    check("global atomics from 64 CTAs", r[0] == n * (n - 1) / 2 && r[1] == mx && r[2] == n % 100 && r[3] == n && rq[0] == (unsigned long long)r[0] << 20 && rf[0] == (float)n);
    std::vector<uint32_t> z(200, 0); auto *fl = up(z), *o = up(z); chain_kernel<<<200, 32>>>(fl, o); auto c = down(o, 200); int bad = 0; for (int i = 0; i < 200; i++) bad += c[i] != (uint32_t)(200 - i); check("200 CTAs that wait for each other in reverse order", bad == 0, bad);
    std::vector<uint32_t> x(128); for (int i = 0; i < 128; i++) x[i] = i * 3 + 1; auto* co = dmal<uint32_t>(128); cpa_kernel<<<1, 32>>>(up(x), co); auto cr = down(co, 128); bad = 0; for (int t = 0; t < 32; t++) for (int k = 0; k < 4; k++) bad += cr[t * 4 + k] != x[((t + 5) & 31) * 4 + k]; check("cp.async delivers at the wait", bad == 0, bad);
    cudaGraph_t g; CK(cudaGraphCreate(&g, 0)); cudaGraphConditionalHandle h; CK(cudaGraphConditionalHandleCreate(&h, g, 0, cudaGraphCondAssignDefault)); auto* v = up(std::vector<uint32_t>(1, 2)); auto* acc = up(std::vector<uint32_t>(1, 0)); void* a1[] = {&h, &v}; cudaGraphNodeParams k1{}; k1.type = cudaGraphNodeTypeKernel; k1.kernel.func = (void*)cond_kernel; k1.kernel.gridDim = dim3(1); k1.kernel.blockDim = dim3(1); k1.kernel.kernelParams = a1; cudaGraphNode_t n1, n2; CK(cudaGraphAddNode(&n1, g, nullptr, nullptr, 0, &k1));
    cudaGraphNodeParams c2{}; c2.type = cudaGraphNodeTypeConditional; c2.conditional.handle = h; c2.conditional.type = cudaGraphCondTypeSwitch; c2.conditional.size = 3; CK(cudaGraphAddNode(&n2, g, &n1, nullptr, 1, &c2));
    for (uint32_t i = 0; i < 3; i++) { uint32_t vv = i + 1; void* a2[] = {&acc, &vv}; cudaGraphNodeParams k2{}; k2.type = cudaGraphNodeTypeKernel; k2.kernel.func = (void*)add_kernel; k2.kernel.gridDim = dim3(1); k2.kernel.blockDim = dim3(1); k2.kernel.kernelParams = a2; cudaGraphNode_t t; CK(cudaGraphAddNode(&t, c2.conditional.phGraph_out[i], nullptr, nullptr, 0, &k2)); }
    cudaGraphExec_t e; CK(cudaGraphInstantiate(&e, g, 0)); cudaStream_t st; CK(cudaStreamCreate(&st)); CK(cudaGraphLaunch(e, st)); CK(cudaStreamSynchronize(st)); uint32_t zero = 0; CK(cudaMemcpy(v, &zero, 4, cudaMemcpyHostToDevice)); CK(cudaGraphLaunch(e, st)); CK(cudaStreamSynchronize(st)); auto av = down(acc, 1); check("conditional switch node", av[0] == 31, av[0]);
}

// ---------------------------------------------------------------------------------------------------------------------
// part 2: one bug per kernel
// ---------------------------------------------------------------------------------------------------------------------
// Warps that rely on converged lanes, as some upstream kernels do: every lane finishes a shared access before any lane goes on.
// In lk_loop a store reaches the load only over the back edge of the loop, lk_if has a store on one side of a branch. lk_quiet is legal
// PTX with a different number of loads per lane between two __syncwarp(), where the translator leaves the lockstep out.
__global__ void lk_loop(uint32_t* o, int n) {
    __shared__ uint32_t s[32]; uint32_t l = threadIdx.x, a = 1; s[l] = l * l; __syncthreads();
    #pragma unroll 1
    for (int i = 0; i < n; i++) { uint32_t v = s[(l + 1) & 31]; if ((v ^ l) & 1) a = a * 31 + v; else a ^= v; s[l] = v * 3 + i; }
    o[l] = a;
}
__global__ void lk_count(uint32_t* o) {
    __shared__ uint32_t c[1]; uint32_t l = threadIdx.x; if (l == 0) c[0] = 5; __syncthreads();
    uint32_t v = c[0]; if (l == 0) c[0] = v * 5 + 1;
    asm volatile("" ::: "memory"); o[l] = v; __syncwarp(); o[l] += c[0];
}
__global__ void lk_if(uint32_t* o) {
    __shared__ uint32_t s[32]; uint32_t l = threadIdx.x; s[l] = l; __syncthreads();
    if (o[l] & 1) { s[l] = 100 + l; o[l + 32] = l; }
    o[l] = s[(l + 1) & 31];
}
// A synchronising instruction that may be skipped does not gather the warp. As a predicated instruction, then as a branch.
__global__ void lk_pred(uint32_t* o, int skip) {
    __shared__ uint32_t s[32]; uint32_t l = threadIdx.x; s[l] = l; __syncthreads(); s[l] = l * 3 + 50;
    asm volatile("{\n .reg .pred p;\n setp.eq.s32 p, %0, 0;\n @p bar.warp.sync 0xffffffff;\n}" :: "r"(skip) : "memory");
    o[l] = s[(l + 1) & 31];
}
__global__ void lk_branch(uint32_t* o, int skip) {
    __shared__ uint32_t s[32]; uint32_t l = threadIdx.x; s[l] = l; __syncthreads(); s[l] = l * 3 + 50;
    if (!skip) __syncwarp();
    o[l] = s[(l + 1) & 31];
}
__global__ void lk_quiet(uint32_t* o, int n) {
    __shared__ uint32_t s[32]; uint32_t l = threadIdx.x, a = 0; s[l] = l * 11; __syncwarp();
    #pragma unroll 1
    for (int i = 0; i < n; i++) {
        #pragma unroll 1
        for (uint32_t j = 0; j <= ((l + i) & 3); j++) a = a * 3 + s[(l + j + i) & 31];
        __syncwarp(); s[l] = a + i; __syncwarp();
    }
    o[l] = a;
}
static void t_lock() {
    const int n = 40; uint32_t* o = dmal<uint32_t>(64); std::vector<uint32_t> s(32), t(32), a(32), h(32); auto same = [&] { return down(o, 32) == a; };
    for (int l = 0; l < 32; l++) { s[l] = l * 11; a[l] = 0; }
    for (int i = 0; i < n; i++) { for (int l = 0; l < 32; l++) for (int j = 0; j <= ((l + i) & 3); j++) a[l] = a[l] * 3 + s[(l + j + i) & 31]; for (int l = 0; l < 32; l++) s[l] = a[l] + i; }
    lk_quiet<<<1, 32>>>(o, n); check("different number of shared loads per lane between __syncwarp()", same());
    const char *m = getenv("EMU_LOCKSTEP"), *race = getenv("EMU_RACE"); if ((m && *m && strcmp(m, "full")) || (race && atoi(race))) return;     // the others are races in strict PTX, see cases()
    for (int l = 0; l < 32; l++) { s[l] = l * l; a[l] = 1; }
    for (int i = 0; i < n; i++) { for (int l = 0; l < 32; l++) { t[l] = s[(l + 1) & 31]; if ((t[l] ^ l) & 1) a[l] = a[l] * 31 + t[l]; else a[l] ^= t[l]; } for (int l = 0; l < 32; l++) s[l] = t[l] * 3 + i; }
    lk_loop<<<1, 32>>>(o, n); check("lockstep: neighbour read, then overwritten, in a loop", same());
    for (int l = 0; l < 32; l++) a[l] = 5 + 26;
    lk_count<<<1, 32>>>(o); check("lockstep: counter read by all lanes, then written by one", same());
    for (int l = 0; l < 32; l++) a[l] = ((l + 1) & 31) * 3 + 50;
    lk_pred<<<1, 32>>>(o, 1); check("lockstep: store, predicated __syncwarp() that is skipped, load", same());
    lk_branch<<<1, 32>>>(o, 1); check("lockstep: store, __syncwarp() behind a branch that is skipped, load", same());
    for (int l = 0; l < 32; l++) { h[l] = l * 5 % 7; a[l] = (l + 1) & 31; if (((l + 1) & 31) * 5 % 7 & 1) a[l] += 100; }
    CK(cudaMemcpy(o, h.data(), 128, cudaMemcpyHostToDevice)); lk_if<<<1, 32>>>(o); check("lockstep: store on one side of a branch, then a load by all", same());
}
__global__ void bug_oob(uint32_t* p, int n) { if (threadIdx.x == 5) p[n] = 1; }
__global__ void bug_align(char* p) { *(uint32_t*)(p + 2) = 1; }
__global__ void bug_shared_oob(uint32_t* o, int n) { __shared__ uint32_t s[32]; s[threadIdx.x] = 1; __syncthreads(); o[threadIdx.x] = s[(threadIdx.x + n) % 4096]; }
__global__ void bug_shared_uninit(uint32_t* o) { __shared__ uint32_t s[64]; s[threadIdx.x] = 1; __syncthreads(); o[threadIdx.x] = s[threadIdx.x * 2]; }
__global__ void bug_cp_nowait(const uint32_t* x, uint32_t* o) { __shared__ __align__(16) uint32_t s[128]; int t = threadIdx.x; uint32_t p = (uint32_t)__cvta_generic_to_shared(&s[t * 4]); asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\ncp.async.commit_group;" ::"r"(p), "l"(x + t * 4) : "memory"); __syncthreads(); o[t] = s[t * 4]; }
__global__ void bug_diverge(uint32_t* o) { int t = threadIdx.x; uint32_t v = t; if (t & 1) { v = __shfl_sync(~0u, v, 0); o[t] = v + 1; } else { v = __shfl_xor_sync(~0u, v, 2) * 3; o[t] = v; } }
__global__ void bug_war(uint32_t* o) { __shared__ uint32_t s[64]; int t = threadIdx.x; s[t] = t; __syncthreads(); o[t] = s[t < 32 ? 40 : 13]; if (t == 13) s[13] = 7; }
__global__ void bug_race(uint32_t* o) { __shared__ uint32_t s[64]; int t = threadIdx.x; s[t] = t; o[t] = s[(t + 32) & 63]; }
__global__ void bug_cp_war(const uint32_t* x, uint32_t* o) {       // warp 1 refills the buffer while warp 0 may still read it: the wait and the barrier come later
    __shared__ __align__(16) uint32_t s[4]; int t = threadIdx.x; if (t < 4) s[t] = t; __syncthreads(); if (t < 32) o[t] = s[t & 3];
    if (t == 32) { uint32_t p = (uint32_t)__cvta_generic_to_shared(s); asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\ncp.async.commit_group;\ncp.async.wait_group 0;" ::"r"(p), "l"(x) : "memory"); } __syncthreads(); if (t < 32) o[32 + t] = s[t & 3];
}
__global__ void bug_race_byte(uint8_t* o) { __shared__ uint8_t s[64]; int t = threadIdx.x; s[t] = t; o[t] = s[(t + 32) & 63]; }
__global__ void bug_grace_read(uint32_t* p) { int i = blockIdx.x; p[i] = i + 1; __syncthreads(); if (i) p[128 + i] = p[i - 1]; }
__global__ void bug_grace_write(uint32_t* p) { if (threadIdx.x < 4) p[(blockIdx.x * 3 + threadIdx.x) / 4] = blockIdx.x + 1; }      // slices that overlap by one row
__global__ void bug_grace_cta(uint32_t* p) { int t = threadIdx.x; p[t] = t + 1; p[64 + t] = p[(t + 32) & 63]; }
__global__ void bug_count(uint32_t* p) { p[threadIdx.x & 7] += 1 + blockIdx.x; }
__global__ void ok_bytes(uint8_t* p) { int i = blockIdx.x * blockDim.x + threadIdx.x; p[i] = (uint8_t)(i + 1); __syncthreads(); p[i] = p[i] + 1; }       // blocks of 33 threads share words, not bytes
__global__ void ok_same(uint32_t* p) { p[threadIdx.x & 3] = 5; }
__global__ void flag_kernel(uint32_t* p, int fence, int acq) {      // CTA 0 writes data and raises a flag, CTA 1 waits for it
    unsigned long long* f = (unsigned long long*)(p + 128); int t = threadIdx.x;
    if (blockIdx.x == 0) { p[t] = t + 1; __syncthreads(); if (t == 0) { if (fence) asm volatile("fence.acq_rel.sys;" ::: "memory"); asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(f), "l"(1ull) : "memory"); } }
    else { if (t == 0) { unsigned long long v; do { if (acq) asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(f) : "memory"); else asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(f) : "memory"); } while (v != 1ull); } __syncthreads(); p[64 + t] = p[t]; }
}
__global__ void cv_kernel(uint32_t* p) {      // CTA 1 fetches the data itself with .cv, as the RDMA kernels do: those loads are no flags, also when the data was stored with .volatile
    unsigned long long* f = (unsigned long long*)(p + 128); int t = threadIdx.x;
    if (blockIdx.x == 0) { if (t == 0) *(volatile uint32_t*)p = 1; else p[t] = t + 1; __syncthreads(); if (t == 0) { asm volatile("fence.acq_rel.sys;" ::: "memory"); asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(f), "l"(1ull) : "memory"); } }
    else {
        if (t == 0) { unsigned long long v; do { asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(f) : "memory"); } while (v != 1ull); } __syncthreads();
        uint32_t v0, v1; asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v0) : "l"(p) : "memory"); asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v1) : "l"(p + 1 + t % 31) : "memory"); p[64 + t] = v0 + v1;
    }
}
__global__ void bug_spin(volatile uint32_t* f) { while (*f == 0) {} }
__global__ void bug_diverge2(uint32_t* o) {        // the translator relies on this being an error: lanes that wait at different barriers would be in different regions
    __shared__ uint32_t s[32]; int t = threadIdx.x; s[t] = t; __syncwarp();
    if (o[t] & 1) { s[t] = 100 + t; __syncthreads(); o[t] = s[(t + 1) & 31]; } else { __syncthreads(); o[t] = s[(t + 1) & 31] * 3 + 1; }
}
__global__ void bug_deadlock(uint32_t* o) { if (threadIdx.x < 16) __syncthreads(); else __syncwarp(~0u); o[threadIdx.x] = 1; }
__global__ void ok_fill(uint32_t* o, uint32_t v) { o[blockIdx.x * blockDim.x + threadIdx.x] = v; }
__global__ void ok_copy(const uint32_t* a, uint32_t* o) { int i = blockIdx.x * blockDim.x + threadIdx.x; o[i] = a[i]; }
__global__ void ok_fadd(float* o, const float* v) { int k = blockIdx.x * 32 + threadIdx.x; atomicAdd(&o[k * 7 & 7], v[k]); }
__global__ void ok_dyn(uint32_t* o) { extern __shared__ uint32_t s[]; s[threadIdx.x] = 1; __syncthreads(); o[threadIdx.x] = s[threadIdx.x]; }

// Blocks take a ticket in arrival order, and later blocks have less to do before it
__global__ void ok_arrive(uint32_t* cnt, uint32_t* at) {
    uint32_t x = blockIdx.x; for (uint32_t i = 0; i < 40u * (gridDim.x - blockIdx.x); i++) x = x * 5u + 1u + (x >> 7);
    if (threadIdx.x == 0) at[blockIdx.x] = atomicAdd(cnt, 1u) + (x == 0x9e3779b9u ? 1000u : 0u);
}
static void arrive_case() {
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); auto *c = up(std::vector<uint32_t>(1, 0)), *at = up(std::vector<uint32_t>(256, 0)); int late = 0;
    for (int rep = 0; rep < 8; rep++) { uint32_t zero = 0; std::vector<uint32_t> v(256); CK(cudaMemcpy(c, &zero, 4, cudaMemcpyHostToDevice)); ok_arrive<<<256, 32, 0, s>>>(c, at); CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(v.data(), at, 1024, cudaMemcpyDeviceToHost)); for (uint32_t i = 0; i < 256; i++) late += v[i] != i; }
    std::printf("blocks out of order: %d\n", late); std::fflush(stdout); CK(late ? cudaErrorUnknown : cudaSuccess); std::exit(97);
}
static void order_case(bool wait, bool sync) {
    cudaStream_t a, b; CK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking)); cudaEvent_t e; CK(cudaEventCreate(&e));
    auto *x = up(std::vector<uint32_t>(256, 0)), *y = up(std::vector<uint32_t>(256, 0)); CK(cudaDeviceSynchronize()); ok_fill<<<8, 32, 0, a>>>(x, 7); CK(cudaEventRecord(e, a));
    if (sync) CK(cudaStreamSynchronize(a));
    if (wait) CK(cudaStreamWaitEvent(b, e, 0));
    ok_copy<<<8, 32, 0, b>>>(x, y);
}

static int fadd_case() {                            // 2 launches of 64 blocks: is each sum the exact one, rounded once?
    std::vector<float> h(8, 0.37f), r(8), v(2048); for (int i = 0; i < 2048; i++) v[i] = (float)((i * 7919 % 4093 - 2000) * (i % 5 ? 1.7e-3 : 3.1e-9)); float *d = up(h), *x = up(v); int bad = 0;
    for (int n = 0; n < 2; n++) { ok_fadd<<<64, 32>>>(d, x); std::vector<long double> e(h.begin(), h.end()); for (int i = 0; i < 2048; i++) e[i * 7 & 7] += v[i]; for (int i = 0; i < 8; i++) h[i] = (float)e[i]; }
    CK(cudaMemcpy(r.data(), d, 32, cudaMemcpyDeviceToHost)); for (int i = 0; i < 8; i++) bad += r[i] != h[i]; std::printf(bad ? "%d sums rounded in between\n" : "all sums exact\n", bad); return 97;
}
struct Case { const char* name; const char* env; const char* expect; std::function<int()> run; };
static std::vector<Case> cases() {
    auto buf = [] { return up(std::vector<uint32_t>(256, 0)); };
    return {
        {"global access past the end", "", "past the end", [=] { bug_oob<<<1, 32>>>(buf(), 256); return 0; }},
        {"use after free", "", "FREED", [=] { auto* p = buf(); CK(cudaFree(p)); bug_oob<<<1, 32>>>(p, 3); return 0; }},
        {"host pointer in a kernel", "", "not a device address", [=] { static uint32_t h[64]; bug_oob<<<1, 32>>>(h, 3); return 0; }},
        {"misaligned global access", "", "misaligned", [=] { bug_align<<<1, 1>>>((char*)buf()); return 0; }},
        {"shared access out of bounds", "", "out of bounds", [=] { bug_shared_oob<<<1, 32>>>(buf(), 100); return 0; }},
        {"uninitialised shared read", "EMU_UNINIT=error", "uninitialised shared memory", [=] { bug_shared_uninit<<<1, 32>>>(buf()); return 0; }},
        {"uninitialised device read", "EMU_TRACK_INIT=1", "uninitialised device memory", [=] { ok_copy<<<1, 32>>>(dmal<uint32_t>(64), buf()); return 97; }},
        {"cp.async without a wait", "", "before cp.async.wait", [=] { bug_cp_nowait<<<1, 32>>>(buf(), buf()); return 0; }},
        {"warp divergence at .sync", "", "warp divergence", [=] { bug_diverge<<<1, 32>>>(buf()); return 0; }},
        {"shared word overwritten while another warp may still read it", "EMU_RACE=2", "shared memory race", [=] { bug_war<<<1, 64>>>(buf()); return 97; }},
        {"shared race without a barrier", "EMU_RACE=1", "shared memory race", [=] { bug_race<<<1, 64>>>(buf()); return 97; }},
        {"kernel that relies on converged lanes", "EMU_RACE=2", "shared memory race", [=] { lk_loop<<<1, 32>>>(buf(), 4); return 97; }},
        {"cp.async into a buffer another warp may still read", "EMU_RACE=2", "shared memory race", [=] { bug_cp_war<<<1, 64>>>(buf(), buf()); return 97; }},
        {"shared race on single bytes", "EMU_RACE=2", "shared memory race", [=] { bug_race_byte<<<1, 64>>>((uint8_t*)buf()); return 97; }},
        {"block reads what another block writes", "EMU_RACE=2", "global memory race", [=] { bug_grace_read<<<8, 32>>>(buf()); return 97; }},
        {"two blocks store different values in one word", "EMU_RACE=2", "global memory race: write", [=] { bug_grace_write<<<8, 32>>>(buf()); return 97; }},
        {"two warps of a block without a barrier, global", "EMU_RACE=2", "in the same barrier interval", [=] { bug_grace_cta<<<1, 64>>>(buf()); return 97; }},
        {"counter without an atomic", "EMU_RACE=2", "global memory race", [=] { bug_count<<<4, 32>>>(buf()); return 97; }},
        {"no global race: neighbouring bytes, equal values", "EMU_RACE=2", "clean", [=] {
            ok_bytes<<<4, 33>>>((uint8_t*)buf());
            // A silent store writes the value already in memory. Starting at
            // zero lets two workers both observe a transition from 0 to 5.
            ok_same<<<4, 64>>>(up(std::vector<uint32_t>(256, 5)));
            CK(cudaDeviceSynchronize()); std::printf("clean\n"); std::fflush(stdout); return 97;
        }},
        {"flag raised without a fence", "EMU_RACE=2", "no fence or .release covers", [=] { flag_kernel<<<2, 32>>>(buf(), 0, 1); return 97; }},
        {"flag polled without an acquire", "EMU_RACE=2", "polled without .acquire", [=] { flag_kernel<<<2, 32>>>(buf(), 1, 0); return 97; }},
        {"flag with fence and acquire", "EMU_RACE=2", "clean", [=] { flag_kernel<<<2, 32>>>(buf(), 1, 1); CK(cudaDeviceSynchronize()); std::printf("clean\n"); std::fflush(stdout); return 97; }},
        {"data fetched with .cv behind an acquire", "EMU_RACE=2", "clean", [=] { cv_kernel<<<2, 32>>>(buf()); CK(cudaDeviceSynchronize()); std::printf("clean\n"); std::fflush(stdout); return 97; }},
        {"two barriers in the two branches of one warp", "", "warp divergence at a barrier", [=] { bug_diverge2<<<1, 32>>>(up([] { std::vector<uint32_t> v(32); for (int i = 0; i < 32; i++) v[i] = i; return v; }())); return 0; }},
        {"half a warp at a barrier, half at a syncwarp", "", "deadlock", [=] { bug_deadlock<<<1, 32>>>(buf()); return 0; }},
        {"endless poll", "EMU_HANG_SEC=2", "no progress", [=] { bug_spin<<<1, 32>>>(buf()); return 0; }},
        {"memcpy past the end", "", "out of bounds", [=] { std::vector<uint32_t> h(300); (void)cudaMemcpy(buf(), h.data(), 1200, cudaMemcpyHostToDevice); return 0; }},
        {"dynamic shared memory without opt-in", "", "MaxDynamicSharedMemorySize", [=] { ok_dyn<<<1, 32, 100000>>>(buf()); return cudaGetLastError() == cudaSuccess ? 0 : 97; }},
        {"cudaMalloc during capture", "", "not permitted when stream is capturing", [=] { cudaStream_t s; CK(cudaStreamCreate(&s)); CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)); void* p; return cudaMalloc(&p, 64) == cudaSuccess ? 0 : 97; }},
        {"captured stream waits for an event from outside", "", "outside the capture", [=] { cudaStream_t s; cudaEvent_t e; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); CK(cudaEventCreate(&e)); CK(cudaEventRecord(e, nullptr)); CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
             if (cudaStreamWaitEvent(s, e, 0) != cudaErrorStreamCaptureIsolation) std::printf("accepted\n"); return 97; }},
        {"missing event wait, lazy streams", "EMU_STREAMS=lazy", "stale", [=] {
             cudaStream_t a, b; CK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking)); auto *x = buf(), *y = buf(); CK(cudaDeviceSynchronize()); ok_fill<<<8, 32, 0, a>>>(x, 7); ok_copy<<<8, 32, 0, b>>>(x, y); CK(cudaStreamSynchronize(b));
             uint32_t v; CK(cudaMemcpyAsync(&v, y, 4, cudaMemcpyDeviceToHost, b)); CK(cudaStreamSynchronize(b)); if (v != 7) { std::fprintf(stderr, "stale\n"); return 97; } return 0; }},
        {"no false alarm with the event wait", "EMU_STREAMS=lazy", "fresh", [=] {
             cudaStream_t a, b; CK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking)); cudaEvent_t e; CK(cudaEventCreate(&e)); auto *x = buf(), *y = buf(); CK(cudaDeviceSynchronize()); ok_fill<<<8, 32, 0, a>>>(x, 7); CK(cudaEventRecord(e, a)); CK(cudaStreamWaitEvent(b, e, 0)); ok_copy<<<8, 32, 0, b>>>(x, y);
             uint32_t v; CK(cudaMemcpyAsync(&v, y, 4, cudaMemcpyDeviceToHost, b)); CK(cudaStreamSynchronize(b)); if (v == 7) { std::fprintf(stderr, "fresh\n"); return 97; } return 0; }},
        {"streams go on while the host makes no calls", "EMU_STREAMS=rand", "all arrived", [=] {
             uint32_t* h; CK(cudaMallocHost(&h, 8 * 128)); memset(h, 0, 8 * 128); volatile uint32_t* v = h; for (int i = 0; i < 8; i++) { cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); ok_fill<<<1, 32, 0, s>>>(h + 32 * i, 7); }
             int left = 256; for (int n = 0; n < 300 && left; n++) { usleep(10000); left = 0; for (int i = 0; i < 256; i++) left += v[i] != 7; } std::printf(left ? "%d missing\n" : "all arrived\n", left); std::fflush(stdout); if (left) _exit(0); return 97; }},
        // EMU_ORDER: order(wait) fills a buffer on stream a and reads it on stream b, with or without the event in between
        {"missing event wait, order checker", "EMU_ORDER=1 EMU_STREAMS=eager", "no order between ok_fill", [=] { order_case(false, false); return 0; }},
        {"order checker accepts the event wait", "EMU_ORDER=1", " 0 unordered pairs", [=] { order_case(true, false); return 97; }},
        {"order checker accepts host synchronisation", "EMU_ORDER=1", " 0 unordered pairs", [=] { order_case(false, true); return 97; }},
        {"order checker, host waits for one stream while the other is still pending", "EMU_ORDER=1 EMU_STREAMS=lazy", "no order between ok_fill", [=] {
             cudaStream_t s[3]; auto *x = buf(), *y = buf(), *z = buf(); CK(cudaDeviceSynchronize()); for (auto& t : s) CK(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking));
             ok_fill<<<1, 32, 0, s[0]>>>(x, 7); ok_copy<<<1, 32, 0, s[1]>>>(x, y); ok_fill<<<1, 32, 0, s[2]>>>(z, 1); CK(cudaStreamSynchronize(s[0])); CK(cudaStreamSynchronize(s[2])); return 0; }},
        {"float sums, every add rounds", "", "sums rounded in between", [=] { return fadd_case(); }},
        {"float sums do not depend on the order", "EMU_FADD=exact", "all sums exact", [=] { return fadd_case(); }},
        {"float sums do not depend on the order, reversed", "EMU_FADD=exact EMU_CTA_ORDER=rev EMU_THREAD_ORDER=rev", "all sums exact", [=] { return fadd_case(); }},
        {"float sums do not depend on the order, random", "EMU_FADD=exact EMU_CTA_ORDER=rand EMU_THREAD_ORDER=rand", "all sums exact", [=] { return fadd_case(); }},
        {"EMU_ONE_BY_ONE keeps the block order", "EMU_ONE_BY_ONE=nothing,ok_arr EMU_WORKERS=4", "blocks out of order: 0\n", [=] { arrive_case(); return 97; }},
        {"order checker explains the event wait", "EMU_ORDER=2", "1 of 1 needed", [=] { order_case(true, false); return 97; }},
        {"disjoint halves need no order", "EMU_ORDER=1", " 0 unordered pairs", [=] {
             cudaStream_t s[2]; auto* x = buf(); CK(cudaDeviceSynchronize()); for (int i = 0; i < 2; i++) { CK(cudaStreamCreateWithFlags(&s[i], cudaStreamNonBlocking)); ok_fill<<<4, 32, 0, s[i]>>>(x + 128 * i, 7); } return 97; }},
        {"copies and BLAS are part of the order", "EMU_ORDER=1", "no order between ", [=] {
             cudaStream_t s[2]; auto *x = buf(), *y = buf(); CK(cudaDeviceSynchronize()); for (auto& t : s) CK(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking)); CK(cudaMemcpyAsync(x, y, 64, cudaMemcpyDeviceToDevice, s[0])); ok_fill<<<1, 32, 0, s[1]>>>(y, 7); return 0; }},
    };
}
static int run_case(const char* self, size_t i, const Case& c) {
    int fd[2]; if (pipe(fd)) return 1; pid_t p = fork();
    if (!p) {
        dup2(fd[1], 1); dup2(fd[1], 2); close(fd[0]); close(fd[1]); std::string v; for (const char* e = c.env; ; e++) { if (*e && *e != ' ') { v += *e; continue; } size_t q = v.find('='); if (q != std::string::npos) setenv(v.substr(0, q).c_str(), v.c_str() + q + 1, 1); v.clear(); if (!*e) break; }
        std::string n = "--case=" + std::to_string(i); execl(self, self, n.c_str(), (char*)nullptr); _exit(9);
    }
    close(fd[1]); std::string out; char b[4096]; ssize_t k; while ((k = read(fd[0], b, sizeof b)) > 0) out.append(b, k); close(fd[0]); int st; waitpid(p, &st, 0); int rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    bool ok = rc == 97 && out.find(c.expect) != std::string::npos; check(c.name, ok, rc); if (!ok) std::printf("---- output\n%s\n----\n", out.substr(0, 1500).c_str()); return ok ? 0 : 1;
}
int main(int argc, char** argv) {
    auto cs = cases(); const char* want = argc > 1 ? argv[1] : "";
    if (!strncmp(want, "--case=", 7)) { int r = cs.at(atoi(want + 7)).run(); (void)cudaDeviceSynchronize(); return r; }
    struct { const char* n; void (*f)(); } T[] = {{"int", t_int}, {"cvt", t_cvt}, {"flt", t_flt}, {"warp", t_warp}, {"mma", t_mma}, {"isa", t_isa}, {"lock", t_lock}, {"mem", t_mem}};
    std::printf("instruction semantics\n"); for (auto& t : T) if (strstr(t.n, want)) t.f();
    std::printf("checkers\n"); std::fflush(stdout); for (size_t i = 0; i < cs.size(); i++) if (!*want || strstr(cs[i].name, want)) run_case("/proc/self/exe", i, cs[i]);
    std::printf("\n=== %s (%d failures) ===\n", g_fail ? "FAILED" : "ALL PASSED", g_fail); return g_fail ? 1 : 0;
}
