// GPU / gpuemu verification test for AF_MOE_WAVE_ACCUM=1 (FP32 wave-accumulated W2 MoE).
//
// Compares AF_MOE_WAVE_ACCUM=1 against BOTH:
//   1. FP32 golden reference (upstream non-og10 FP32 atomicAdd path, o_grouped = nullptr)
//   2. og10 reference (upstream planar 10-bit og10 + reduce_og10)
//
// Covers T = 256, 1024, 4096, 8192 across M64N128, M128N128, M128N256, and pf_turbo = 1, 2, 15,
// plus decode safety at T = 16 and T = 24 inside the 32-row moe_o_grouped decode floor.
// Also verifies:
//   - *out_deferred_og10 == false when AF_MOE_WAVE_ACCUM=1
//   - zero writes to moe_o_grouped (canary 0x5A intact) for all T > 32
//   - zero writes past the 40,960-slot moe_inter wave cap
//   - zero writes to moe_x_grouped (tok_to_slot skipped)
//   - FP32 accum max abs/rel error vs FP32 golden < 1e-4 (and tighter than og10 in BF16)

#include "af_knobs.h"
#include "af_moe.cuh"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace nc;

namespace {

int g_pass = 0, g_fail = 0;

void check(const std::string& name, bool ok, const std::string& detail = "") {
    std::printf("  [%s] %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.empty() ? "" : "  ", detail.c_str());
    std::fflush(stdout);
    ++(ok ? g_pass : g_fail);
}

void settle() { NC_CUDA_CHECK(cudaStreamSynchronize(nullptr)); }

template <class T>
T* dev_zero(size_t n) {
    void* p = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    NC_CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
    settle();
    return static_cast<T*>(p);
}

template <class T>
T* dev_upload(const std::vector<T>& v) {
    void* p = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(v.size(), 1) * sizeof(T)));
    if (!v.empty()) NC_CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    settle();
    return static_cast<T*>(p);
}

template <class T>
std::vector<T> host_copy(const T* p, size_t n) {
    std::vector<T> v(n);
    if (n > 0) NC_CUDA_CHECK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

struct Rng {
    std::mt19937 g;
    explicit Rng(unsigned seed) : g(seed) {}
    std::vector<uint32_t> words(size_t n) {
        std::vector<uint32_t> v(n);
        for (auto& x : v) x = g();
        return v;
    }
    std::vector<float> floats(size_t n, float lo, float hi) {
        std::uniform_real_distribution<float> u(lo, hi);
        std::vector<float> v(n);
        for (auto& x : v) x = u(g);
        return v;
    }
};

struct Experts {
    MoeRoutedWeights w{};
    Experts(Rng& r, int E, int H, int L) {
        const size_t tiles = static_cast<size_t>(E) * (H / 16) * (L / 16) * 28;
        const size_t e = static_cast<size_t>(E);
        w.is_fitq2         = true;
        w.num_experts      = E;
        w.hidden_dim       = H;
        w.latent_dim       = L;
        w.fitq_w1_streams  = dev_upload(r.words(tiles));
        w.fitq_w2_streams  = dev_upload(r.words(tiles));
        w.fitq_w1_srow     = dev_upload(r.floats(e * H, 0.004f, 0.016f));
        w.fitq_w2_srow     = dev_upload(r.floats(e * L, 0.004f, 0.016f));
        w.fitq_w1_sign_in  = dev_upload(r.words(static_cast<size_t>(L / 32)));
        w.fitq_w1_sign_out = dev_upload(r.words(e * static_cast<size_t>(H / 32)));
        w.fitq_w2_sign_in  = dev_upload(r.words(e * static_cast<size_t>(H / 32)));
        w.fitq_w2_sign_out = dev_upload(r.words(e * static_cast<size_t>(L / 32)));
    }
    ~Experts() {
        for (void* p : {static_cast<void*>(w.fitq_w1_streams), static_cast<void*>(w.fitq_w2_streams),
                        static_cast<void*>(w.fitq_w1_srow), static_cast<void*>(w.fitq_w2_srow),
                        static_cast<void*>(w.fitq_w1_sign_in), static_cast<void*>(w.fitq_w1_sign_out),
                        static_cast<void*>(w.fitq_w2_sign_in), static_cast<void*>(w.fitq_w2_sign_out)}) {
            cudaFree(p);
        }
    }
};

struct Mode {
    const char* name;
    int m128;
    int pf_turbo;
};

struct ErrStats {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    double rel_l2 = 0.0;
    double rmse   = 0.0;
};

ErrStats compare_f32(const std::vector<float>& ref, const std::vector<float>& got, int L) {
    ErrStats s;
    double sq = 0.0, ref_sq = 0.0;
    const size_t n_rows = L > 0 ? ref.size() / static_cast<size_t>(L) : 0;
    for (size_t r = 0; r < n_rows; ++r) {
        double rsq = 0.0;
        for (int c = 0; c < L; ++c) {
            const float a = ref[r * L + c];
            rsq += static_cast<double>(a) * static_cast<double>(a);
        }
        const float row_rms = std::max(static_cast<float>(std::sqrt(rsq / static_cast<double>(L))), 1e-3f);
        for (int c = 0; c < L; ++c) {
            const float a = ref[r * L + c], b = got[r * L + c];
            const float d = std::fabs(a - b);
            const float denom = std::max(std::fabs(a), row_rms);
            s.max_abs = std::max(s.max_abs, d);
            s.max_rel = std::max(s.max_rel, d / denom);
            sq += static_cast<double>(d) * static_cast<double>(d);
            ref_sq += static_cast<double>(a) * static_cast<double>(a);
        }
    }
    s.rmse = ref.empty() ? 0.0 : std::sqrt(sq / static_cast<double>(ref.size()));
    s.rel_l2 = ref_sq > 0.0 ? std::sqrt(sq / ref_sq) : 0.0;
    return s;
}

ErrStats compare_bf16(const std::vector<__nv_bfloat16>& ref, const std::vector<__nv_bfloat16>& got, int L) {
    std::vector<float> a(ref.size()), b(got.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        a[i] = __bfloat162float(ref[i]);
        b[i] = __bfloat162float(got[i]);
    }
    return compare_f32(a, b, L);
}

cudaStream_t shared_stream() {
    static cudaStream_t s = [] {
        cudaStream_t t;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking));
        return t;
    }();
    return s;
}

void set_mode(int m128, int pf_turbo) {
    af_set(AfKnob::AF_MOE_M128, m128);
    af_set(AfKnob::AF_MOE_M128_W1, -1);
    af_set(AfKnob::AF_MOE_M128_W2, -1);
    af_set(AfKnob::AF_MOE_M128_MIN_T, 17);
    af_set(AfKnob::AF_MOE_EPI_FAST, 0);
    af_set(AfKnob::AF_MOE_CHUNK_BOUND, 0);
    af_set(AfKnob::AF_MOE_CHASE, 0);
    af_set(AfKnob::AF_MOE_PF_TURBO, pf_turbo);
}

std::vector<int32_t> make_routing(Rng& r, int T, int E) {
    const int S = T * 10;
    std::vector<int> counts(static_cast<size_t>(E), 0);
    // Skewed counts with some empty experts and multi-chunk hot experts.
    int remaining = S;
    for (int e = 0; e < E - 1 && remaining > 0; ++e) {
        if (e % 9 == 0) { counts[static_cast<size_t>(e)] = 0; continue; }
        const int base = std::max(1, S / E);
        const int c = std::min(remaining, (e % 5 == 0) ? (base * 2 + (e * 13) % 64) : std::max(1, (base / 2) + (e * 29) % (base + 1)));
        counts[static_cast<size_t>(e)] = c;
        remaining -= c;
    }
    counts.back() += remaining;
    std::vector<int32_t> ids;
    ids.reserve(static_cast<size_t>(S));
    for (int e = 0; e < E; ++e) ids.insert(ids.end(), static_cast<size_t>(counts[static_cast<size_t>(e)]), e);
    std::shuffle(ids.begin(), ids.end(), r.g);
    return ids;
}

void run_prefill_case(int T, int E, int H, int L, const Experts& ex, unsigned seed) {
    Rng r(seed);
    const int S = T * 10;
    const size_t slot_b = (static_cast<size_t>(L >> 7) * 164 + 31) & ~static_cast<size_t>(31);
    const size_t cap_inter = 40960ULL * static_cast<size_t>(H);
    const size_t inter_bytes = std::max<size_t>(static_cast<size_t>(S) * static_cast<size_t>(H), cap_inter + 4096);
    const size_t og_ref_bytes = static_cast<size_t>(S) * slot_b;
    const size_t og_small_bytes = 983040ULL; // 32-row decode floor
    const size_t xg_bytes = static_cast<size_t>(S) * sizeof(int32_t);

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * static_cast<size_t>(L));
    for (int t = 0; t < T; ++t) {
        const float amp = (t % 41 == 7) ? 0.0f : std::exp(0.4f * nd(r.g));
        for (int c = 0; c < L; ++c) hx[static_cast<size_t>(t) * L + c] = __float2bfloat16(amp * nd(r.g));
    }
    const auto h_ids = make_routing(r, T, E);
    const auto h_wts = r.floats(static_cast<size_t>(S), 0.02f, 0.25f);

    __nv_bfloat16* x     = dev_upload(hx);
    int32_t*       ids   = dev_upload(h_ids);
    float*         wts   = dev_upload(h_wts);
    __nv_bfloat16* inter = reinterpret_cast<__nv_bfloat16*>(dev_zero<uint8_t>(inter_bytes));
    __nv_bfloat16* xg    = reinterpret_cast<__nv_bfloat16*>(dev_zero<uint8_t>(xg_bytes));
    __nv_bfloat16* og    = reinterpret_cast<__nv_bfloat16*>(dev_zero<uint8_t>(og_ref_bytes));
    __nv_bfloat16* og32  = reinterpret_cast<__nv_bfloat16*>(dev_zero<uint8_t>(og_small_bytes));
    float*         acc   = dev_zero<float>(static_cast<size_t>(T) * static_cast<size_t>(L));
    __nv_bfloat16* out   = dev_zero<__nv_bfloat16>(static_cast<size_t>(T) * static_cast<size_t>(L));
    int32_t*       gidx  = dev_zero<int32_t>(static_cast<size_t>(S));
    float*         gwt   = dev_zero<float>(static_cast<size_t>(S));
    cudaStream_t   st    = shared_stream();

    // 1. FP32 golden reference (o_grouped = nullptr -> upstream FP32 atomicAdd path)
    set_fitq_moe_inter_slim(false);
    set_fitq_moe_wave_accum(false);
    set_mode(0, 0);
    NC_CUDA_CHECK(cudaMemset(acc, 0x5A, static_cast<size_t>(T) * L * sizeof(float)));
    NC_CUDA_CHECK(cudaMemset(out, 0x5A, static_cast<size_t>(T) * L * sizeof(__nv_bfloat16)));
    settle();
    bool deferred = true;
    launch_moe_fitq2_latent(x, ids, wts, ex.w, inter, acc, out, T, 16.0f, st, xg, nullptr, gidx, gwt, false, &deferred);
    NC_CUDA_CHECK(cudaStreamSynchronize(st));
    const auto golden_f32  = host_copy(acc, static_cast<size_t>(T) * L);
    const auto golden_bf16 = host_copy(out, static_cast<size_t>(T) * L);

    // 2. og10 reference (upstream planar 10-bit og10 + reduce_og10)
    NC_CUDA_CHECK(cudaMemset(og, 0x5A, og_ref_bytes));
    NC_CUDA_CHECK(cudaMemset(out, 0x5A, static_cast<size_t>(T) * L * sizeof(__nv_bfloat16)));
    settle();
    deferred = false;
    launch_moe_fitq2_latent(x, ids, wts, ex.w, inter, acc, out, T, 16.0f, st, xg, og, gidx, gwt, false, &deferred);
    if (deferred) launch_moe_fitq2_reduce_og10(og, reinterpret_cast<int32_t*>(xg), ids, ex.w, out, T, 32, st);
    NC_CUDA_CHECK(cudaStreamSynchronize(st));
    const auto og10_bf16 = host_copy(out, static_cast<size_t>(T) * L);
    const ErrStats og10_err = compare_bf16(golden_bf16, og10_bf16, L);

    // 3. AF_MOE_WAVE_ACCUM=1 across M64N128, M128N128, M128N256, and pf_turbo={1,2,15}
    const Mode modes[] = {
        {"M64N128",      0, 0},
        {"M128N128",     1, 0},
        {"M128N256",     2, 0},
        {"turbo=1",      1, 1},
        {"turbo=2",      1, 2},
        {"turbo=15",     1, 15},
    };
    set_fitq_moe_inter_slim(true);
    set_fitq_moe_wave_accum(true);
    for (const Mode& m : modes) {
        // Test turbo=1/2 at T=256 and T=8192 to keep runtime lean while covering every template instantiation.
        if ((m.pf_turbo == 1 || m.pf_turbo == 2) && T != 256 && T != 8192) continue;
        set_mode(m.m128, m.pf_turbo);
        NC_CUDA_CHECK(cudaMemset(inter, 0x5A, inter_bytes));
        NC_CUDA_CHECK(cudaMemset(xg, 0x5A, xg_bytes));
        NC_CUDA_CHECK(cudaMemset(og32, 0x5A, og_small_bytes));
        NC_CUDA_CHECK(cudaMemset(acc, 0x5A, static_cast<size_t>(T) * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMemset(out, 0x5A, static_cast<size_t>(T) * L * sizeof(__nv_bfloat16)));
        settle();

        deferred = true;
        launch_moe_fitq2_latent(x, ids, wts, ex.w, inter, acc, out, T, 16.0f, st, xg, og32, gidx, gwt, false, &deferred);
        NC_CUDA_CHECK(cudaStreamSynchronize(st));

        const auto got_f32  = host_copy(acc, static_cast<size_t>(T) * L);
        const auto got_bf16 = host_copy(out, static_cast<size_t>(T) * L);
        const ErrStats e_f32  = compare_f32(golden_f32, got_f32, L);
        const ErrStats e_bf16 = compare_bf16(golden_bf16, got_bf16, L);

        // Verify canaries: og32 untouched, xg untouched, inter tail beyond 40,960 slots untouched.
        const auto h_og32 = host_copy(reinterpret_cast<const uint8_t*>(og32), og_small_bytes);
        const size_t og_dirt = static_cast<size_t>(std::count_if(h_og32.begin(), h_og32.end(), [](uint8_t v) { return v != 0x5A; }));
        const auto h_xg = host_copy(reinterpret_cast<const uint8_t*>(xg), xg_bytes);
        const size_t xg_dirt = static_cast<size_t>(std::count_if(h_xg.begin(), h_xg.end(), [](uint8_t v) { return v != 0x5A; }));
        const auto h_tail = host_copy(reinterpret_cast<const uint8_t*>(inter) + cap_inter, inter_bytes - cap_inter);
        const size_t inter_dirt = static_cast<size_t>(std::count_if(h_tail.begin(), h_tail.end(), [](uint8_t v) { return v != 0x5A; }));

        const bool ok = !deferred && og_dirt == 0 && xg_dirt == 0 && inter_dirt == 0 &&
                        e_f32.max_abs < 1e-4f && e_f32.max_rel < 1e-4f && e_f32.rel_l2 < 1e-5 &&
                        e_bf16.rmse < og10_err.rmse * 0.1;
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "f32(abs=%.2e rel=%.2e l2=%.2e) bf16(rmse=%.2e vs og10=%.2e) defer=%d dirt(og=%zu xg=%zu inter=%zu)",
                      e_f32.max_abs, e_f32.max_rel, e_f32.rel_l2, e_bf16.rmse, og10_err.rmse,
                      deferred ? 1 : 0, og_dirt, xg_dirt, inter_dirt);
        check(std::string("T=") + std::to_string(T) + " " + m.name, ok, buf);
    }

    set_fitq_moe_wave_accum(false);
    set_fitq_moe_inter_slim(false);
    set_mode(0, 0);

    for (void* p : {static_cast<void*>(x), static_cast<void*>(ids), static_cast<void*>(wts),
                    static_cast<void*>(inter), static_cast<void*>(xg), static_cast<void*>(og),
                    static_cast<void*>(og32), static_cast<void*>(acc), static_cast<void*>(out),
                    static_cast<void*>(gidx), static_cast<void*>(gwt)}) {
        cudaFree(p);
    }
}

void run_decode_safety(int T, int E, int H, int L, const Experts& ex, unsigned seed) {
    Rng r(seed);
    const int S = T * 10;
    const size_t og_small_bytes = 983040ULL; // 32-row decode floor
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
    for (auto& v : hx) v = __float2bfloat16(nd(r.g));
    const auto h_ids = make_routing(r, T, E);
    const auto h_wts = r.floats(static_cast<size_t>(S), 0.02f, 0.25f);

    __nv_bfloat16* x     = dev_upload(hx);
    int32_t*       ids   = dev_upload(h_ids);
    float*         wts   = dev_upload(h_wts);
    __nv_bfloat16* inter = reinterpret_cast<__nv_bfloat16*>(dev_zero<uint8_t>(40960ULL * H));
    __nv_bfloat16* xg    = reinterpret_cast<__nv_bfloat16*>(dev_zero<uint8_t>(std::max<size_t>(S * 4, 983040ULL)));
    __nv_bfloat16* og    = reinterpret_cast<__nv_bfloat16*>(dev_zero<uint8_t>(og_small_bytes));
    float*         acc   = dev_zero<float>(static_cast<size_t>(T) * L);
    __nv_bfloat16* out   = dev_zero<__nv_bfloat16>(static_cast<size_t>(T) * L);
    int32_t*       gidx  = dev_zero<int32_t>(static_cast<size_t>(S));
    float*         gwt   = dev_zero<float>(static_cast<size_t>(S));
    cudaStream_t   st    = shared_stream();

    set_mode(0, 0);
    set_fitq_moe_inter_slim(false);
    set_fitq_moe_wave_accum(false);
    bool d0 = false;
    launch_moe_fitq2_latent(x, ids, wts, ex.w, inter, acc, out, T, 16.0f, st, xg, og, gidx, gwt, false, &d0);
    if (d0) launch_moe_fitq2_reduce_og10(og, reinterpret_cast<int32_t*>(xg), ids, ex.w, out, T, 0, st);
    NC_CUDA_CHECK(cudaStreamSynchronize(st));
    const auto ref = host_copy(out, static_cast<size_t>(T) * L);

    set_fitq_moe_inter_slim(true);
    set_fitq_moe_wave_accum(true);
    NC_CUDA_CHECK(cudaMemset(out, 0x5A, static_cast<size_t>(T) * L * sizeof(__nv_bfloat16)));
    settle();
    bool d1 = false;
    launch_moe_fitq2_latent(x, ids, wts, ex.w, inter, acc, out, T, 16.0f, st, xg, og, gidx, gwt, false, &d1);
    if (d1) launch_moe_fitq2_reduce_og10(og, reinterpret_cast<int32_t*>(xg), ids, ex.w, out, T, 0, st);
    NC_CUDA_CHECK(cudaStreamSynchronize(st));
    const auto got = host_copy(out, static_cast<size_t>(T) * L);

    const ErrStats e = compare_bf16(ref, got, L);
    // T <= 16 uses FP32 atomicAdd in both modes (may differ by 1 ULP under randomized scheduling); T = 17..32 is bit-identical og10.
    const bool ok = (d0 == d1) && (T > 16 ? (std::memcmp(ref.data(), got.data(), ref.size() * 2) == 0) : (e.max_abs < 1e-4f));
    char buf[128];
    std::snprintf(buf, sizeof buf, "defer=%d/%d max_abs=%.2e", d0 ? 1 : 0, d1 ? 1 : 0, e.max_abs);
    check(std::string("decode T=") + std::to_string(T) + " (32-row og floor)", ok, buf);

    set_fitq_moe_wave_accum(false);
    set_fitq_moe_inter_slim(false);
    for (void* p : {static_cast<void*>(x), static_cast<void*>(ids), static_cast<void*>(wts),
                    static_cast<void*>(inter), static_cast<void*>(xg), static_cast<void*>(og),
                    static_cast<void*>(acc), static_cast<void*>(out), static_cast<void*>(gidx), static_cast<void*>(gwt)}) {
        cudaFree(p);
    }
}

} // namespace

int main() {
    set_fitq_ws_max_rows(8192);
    set_fitq_moe_m64(true);
    set_fitq_moe_og10(true);
    set_fitq_moe_m64_l2_mode(1);

    // E = 32, H = 256, L = 256: multiple of 256 so M64N128, M128N128, M128N256, and pf_turbo all run cleanly.
    const int E = 32, H = 256, L = 256;
    Rng r(20261230u);
    Experts ex(r, E, H, L);

    std::printf("moe_wave_accum verification (E=%d H=%d L=%d)\n", E, H, L);
    run_decode_safety(16, E, H, L, ex, 101u);
    run_decode_safety(24, E, H, L, ex, 102u);
    for (int T : {256, 1024, 4096, 8192}) {
        run_prefill_case(T, E, H, L, ex, 1000u + static_cast<unsigned>(T));
    }

    std::printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 && g_pass > 0 ? 0 : 1;
}
