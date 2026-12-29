#pragma once
// Shared helpers of the tests that run two or four emulated ranks (tools/gpuemu/fake_mesh.h). Test only.
#include "af_seq_part.h"
#include "fake_mesh.h"
#include "nc_kernels.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <string>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(3); } } while (0)

namespace seqtest {
using bf16 = __nv_bfloat16;

inline std::atomic<int> g_fail{0}, g_pass{0};
inline std::mutex       g_print;

inline void check(int rank, const std::string& what, size_t bad, bool quiet = false) {
    if (bad) g_fail++; else g_pass++;
    if (bad || (!quiet && rank == 0)) {
        std::lock_guard<std::mutex> l(g_print);
        std::printf("  [%s] rank %d %s%s\n", bad ? "FAIL" : "PASS", rank, what.c_str(), bad ? (" (" + std::to_string(bad) + " differences)").c_str() : "");
        std::fflush(stdout);
    }
}
inline int finish() {
    std::printf("\n=== %s: %d checks passed, %d failed ===\n", g_fail ? "FAILED" : "ALL PASSED", (int)g_pass, (int)g_fail);
    return g_fail ? 1 : 0;
}

inline uint16_t bits(bf16 v) { uint16_t u; std::memcpy(&u, &v, 2); return u; }
inline float f32(uint16_t u) {
    static_assert(sizeof(bf16) == sizeof(u), "expected a 16-bit BF16 representation");
    bf16 b;
    std::memcpy(static_cast<void*>(&b), &u, sizeof(u));
    return __bfloat162float(b);
}

// Device buffer with a guard zone on both sides; guard() counts guard bytes that changed.
template <class T> struct Buf {
    static constexpr size_t G = 4096;
    uint8_t* raw = nullptr; T* p = nullptr; size_t n = 0;
    Buf() = default;
    explicit Buf(size_t count, int fill = 0xA5) : n(count) {
        CK(cudaMalloc(&raw, n * sizeof(T) + 2 * G));
        CK(cudaMemset(raw, 0xC3, n * sizeof(T) + 2 * G));
        p = reinterpret_cast<T*>(raw + G);
        if (n) CK(cudaMemset(p, fill, n * sizeof(T)));
    }
    Buf(const std::vector<T>& v) : Buf(v.size()) { put(v); }
    Buf(Buf&& o) noexcept { std::swap(raw, o.raw); std::swap(p, o.p); std::swap(n, o.n); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { if (raw) cudaFree(raw); }
    void put(const std::vector<T>& v) { if (!v.empty()) CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t count = SIZE_MAX, size_t off = 0) const {
        std::vector<T> v(std::min(count, n - off));
        if (!v.empty()) CK(cudaMemcpy(v.data(), p + off, v.size() * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
    size_t guard() const {
        std::vector<uint8_t> a(G), b(G); size_t bad = 0;
        CK(cudaMemcpy(a.data(), raw, G, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), raw + G + n * sizeof(T), G, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < G; ++i) bad += (a[i] != 0xC3) + (b[i] != 0xC3);
        return bad;
    }
    operator T*() const { return p; }
};

inline std::vector<bf16> rnd16(size_t n, uint32_t seed, float sd = 0.45f, float mean = 0.0f) {
    std::mt19937 g(seed); std::normal_distribution<float> d(mean, sd);
    std::vector<bf16> v(n); for (auto& x : v) x = __float2bfloat16(d(g)); return v;
}
inline std::vector<uint32_t> rnd32(size_t n, uint32_t seed) { std::mt19937 g(seed); std::vector<uint32_t> v(n); for (auto& x : v) x = g(); return v; }

// Values that every rank must hold bit for bit: the first rank stores the hash, the others compare.
template <class T> uint64_t hash_of(const std::vector<T>& v) {
    const auto* b = reinterpret_cast<const uint8_t*>(v.data()); uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < v.size() * sizeof(T); ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
inline void same_on_ranks(const std::string& what, uint64_t h) {
    static std::mutex m; static std::map<std::string, uint64_t> seen;
    std::lock_guard<std::mutex> l(m);
    const auto it = seen.emplace(what, h).first;
    if (it->second == h) { g_pass++; return; }
    g_fail++; std::lock_guard<std::mutex> p(g_print); std::printf("  [FAIL] %s differs between the ranks\n", what.c_str());
}

// Difference of two BF16 tensors: number of unequal elements, largest absolute and root mean square difference relative
// to the root mean square of the reference.
struct Err { size_t n = 0, diff = 0; double max_abs = 0, se = 0, sr = 0; double rel_rms() const { return sr > 0 ? std::sqrt(se / sr) : 0; } double frac() const { return n ? double(diff) / double(n) : 0; } };
inline void add_err(Err& e, bf16 ref, bf16 got) {
    const double a = __bfloat162float(ref), b = __bfloat162float(got); const double d = a - b;
    e.n++; e.diff += bits(ref) != bits(got); e.max_abs = std::max(e.max_abs, std::fabs(d)); e.se += d * d; e.sr += a * a;
}
} // namespace seqtest
