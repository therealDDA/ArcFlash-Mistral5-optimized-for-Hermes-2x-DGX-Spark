// GPU tests for the ArcFlash routed expert kernels (AF_MOE_M128, AF_MOE_EPI_FAST, AF_MOE_CHUNK_BOUND, AF_MOE_CHASE, AF_LMHEAD_M32).
// Every case runs the upstream path first and requires the same bytes from the knob under test.
//
//   moe [-r N] [-c N] [-t ROWS] [suite...]   -r runs the list N times with other random data, -c cases of fuzz, -t rows of skew
//   suites: tiles full lowt nan range lmhead chase chasefull graph mix streams fuzz (default: these), skew, big, deadlock
//
// On a GPU: make TARGET=spark build/af/moe && ./build/af/moe, then `build/af/moe -r 200 chase streams mix` for the fences of
// AF_MOE_CHASE: the emulator checks them against the memory model it implements, not against the chip.
//
// deadlock starts the chained launch with lag == ring on purpose and must hang on the emulator with EMU_RESIDENCY of 4 or less.

#include "af_knobs.h"
#include "af_moe.cuh"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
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

// cudaMemset and small cudaMemcpy calls may return before the GPU has done them, and they run on the default stream, which nothing
// orders against the non-blocking streams of the launches. Wait for them, or a launch can meet its own clear.
void settle() { NC_CUDA_CHECK(cudaStreamSynchronize(nullptr)); }

template <class T> T* dev_zero(size_t n) {
    void* p = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    NC_CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
    settle();
    return static_cast<T*>(p);
}
template <class T> T* dev(const std::vector<T>& v) {
    void* p = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(T)));
    NC_CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    settle();
    return static_cast<T*>(p);
}
template <class T> std::vector<T> host(const T* p, size_t n) {
    std::vector<T> v(n);
    NC_CUDA_CHECK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

unsigned g_round = 0;                          // -r
int g_repeat = 1, g_cases = 24, g_rows = 263;  // -r, -c, -t
struct Rng {
    std::mt19937 g;
    explicit Rng(unsigned s) : g(s + 1000 * g_round) {}
    std::vector<uint32_t> words(size_t n) { std::vector<uint32_t> v(n); for (auto& x : v) x = g(); return v; }
    std::vector<float> floats(size_t n, float lo, float hi) {
        std::uniform_real_distribution<float> u(lo, hi);
        std::vector<float> v(n);
        for (auto& x : v) x = u(g);
        return v;
    }
};

struct Knobs { int m128 = 0, w1 = -1, w2 = -1, min_t = 17, epi = 0, bound = 0, chase = 0, lag = 4, ring = 8, pfturbo = 0; std::string name; };
const Knobs kOffKnobs{};
void set_knobs(const Knobs& k) {
    const bool ok = af_set(AfKnob::AF_MOE_M128, k.m128) && af_set(AfKnob::AF_MOE_M128_W1, k.w1) && af_set(AfKnob::AF_MOE_M128_W2, k.w2) &&
                    af_set(AfKnob::AF_MOE_M128_MIN_T, k.min_t) && af_set(AfKnob::AF_MOE_EPI_FAST, k.epi) && af_set(AfKnob::AF_MOE_CHUNK_BOUND, k.bound) &&
                    af_set(AfKnob::AF_MOE_CHASE, k.chase) && af_set(AfKnob::AF_MOE_CHASE_LAG, k.lag) && af_set(AfKnob::AF_MOE_CHASE_RING, k.ring) &&
                    af_set(AfKnob::AF_MOE_PF_TURBO, k.pfturbo);
    if (!ok) { std::printf("knob value out of range in %s\n", k.name.c_str()); std::exit(2); }   // a rejected value would test something else
}
const Knobs& kOff = kOffKnobs;
Knobs knobs(const std::string& name, int m128, int w1 = -1, int w2 = -1, int epi = 0, int bound = 0) {
    Knobs k;
    k.name = name; k.m128 = m128; k.w1 = w1; k.w2 = w2; k.epi = epi; k.bound = bound;
    return k;
}

struct Experts {
    MoeRoutedWeights w{};
    Experts(Rng& r, int E, int H, int L) {
        const size_t tiles = static_cast<size_t>(E) * (H / 16) * (L / 16) * 28, e = E;
        w.is_fitq2 = true; w.num_experts = E; w.hidden_dim = H; w.latent_dim = L;
        w.fitq_w1_streams  = dev(r.words(tiles));
        w.fitq_w2_streams  = dev(r.words(tiles));
        w.fitq_w1_srow     = dev(r.floats(e * H, 0.004f, 0.016f));
        w.fitq_w2_srow     = dev(r.floats(e * L, 0.004f, 0.016f));
        w.fitq_w1_sign_in  = dev(r.words(L / 32));
        w.fitq_w1_sign_out = dev(r.words(e * (H / 32)));
        w.fitq_w2_sign_in  = dev(r.words(e * (H / 32)));
        w.fitq_w2_sign_out = dev(r.words(e * (L / 32)));
    }
    // NaN and infinity in the row scales of expert 0. The int8 steps turn a NaN of the input into finite codes, so this is the only way to
    // the NaN branch of the og10 output.
    void damage() {
        const float bad[2] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()};
        NC_CUDA_CHECK(cudaMemcpy(const_cast<float*>(w.fitq_w1_srow) + 9, &bad[0], sizeof(float), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(const_cast<float*>(w.fitq_w2_srow) + 7, &bad[0], sizeof(float), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(const_cast<float*>(w.fitq_w2_srow) + 130, &bad[1], sizeof(float), cudaMemcpyHostToDevice));
    }
    ~Experts() {
        for (void* p : {static_cast<void*>(w.fitq_w1_streams), static_cast<void*>(w.fitq_w2_streams), static_cast<void*>(w.fitq_w1_srow),
                        static_cast<void*>(w.fitq_w2_srow), static_cast<void*>(w.fitq_w1_sign_in), static_cast<void*>(w.fitq_w1_sign_out),
                        static_cast<void*>(w.fitq_w2_sign_in), static_cast<void*>(w.fitq_w2_sign_out)}) cudaFree(p);
    }
};

// Expert ids for T tokens so that expert e receives counts[e] slots; whatever is missing to 10 * T goes to the last expert.
std::vector<int32_t> ids_from_counts(Rng& r, std::vector<int> counts, int& T) {
    int sum = std::accumulate(counts.begin(), counts.end(), 0);
    T = std::max(17, (sum + 9) / 10);
    counts.back() += T * 10 - sum;
    std::vector<int32_t> ids;
    for (size_t e = 0; e < counts.size(); ++e) ids.insert(ids.end(), counts[e], static_cast<int32_t>(e));
    std::shuffle(ids.begin(), ids.end(), r.g);
    return ids;
}

struct Result { std::vector<uint8_t> inter, scale, og10, latent; };   // all in token order: independent of the slot order race
struct Moe {
    int T, H, L, S;
    cudaStream_t stream = nullptr;
    __nv_bfloat16 *x, *inter, *xg, *og, *out;
    int32_t *ids, *gidx;
    float *wts, *acc, *gwt;
    size_t slot_b, used_b;
    Moe(Rng& r, const std::vector<int32_t>& h_ids, int T_, int H_, int L_, bool nan_rows = false) : T(T_), H(H_), L(L_), S(T_ * 10) {
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        slot_b = (static_cast<size_t>(L >> 7) * 164 + 31) & ~static_cast<size_t>(31);
        used_b = static_cast<size_t>(L >> 7) * 164;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
        for (int t = 0; t < T; ++t) {
            const float amp = (t % 37 == 5) ? 0.0f : std::exp(0.7f * nd(r.g));          // some all zero rows, some large ones
            for (int c = 0; c < L; ++c) hx[static_cast<size_t>(t) * L + c] = __float2bfloat16(amp * nd(r.g));
        }
        if (nan_rows) {
            hx[static_cast<size_t>(3) * L + 5]   = __float2bfloat16(std::numeric_limits<float>::quiet_NaN());
            hx[static_cast<size_t>(9) * L + 130] = __float2bfloat16(std::numeric_limits<float>::infinity());
        }
        auto hw = r.floats(S, 0.01f, 0.3f);
        if (nan_rows) hw[111] = std::numeric_limits<float>::quiet_NaN();
        x = dev(hx); ids = dev(h_ids); wts = dev(hw);
        inter = reinterpret_cast<__nv_bfloat16*>(dev_zero<uint8_t>(static_cast<size_t>(S) * H));
        xg    = reinterpret_cast<__nv_bfloat16*>(dev_zero<int32_t>(S));
        og    = reinterpret_cast<__nv_bfloat16*>(dev_zero<uint8_t>(static_cast<size_t>(S) * slot_b));
        out   = dev_zero<__nv_bfloat16>(static_cast<size_t>(T) * L);
        acc   = dev_zero<float>(16 * static_cast<size_t>(L));
        gidx  = dev_zero<int32_t>(S); gwt = dev_zero<float>(S);
    }
    ~Moe() {
        for (void* p : {static_cast<void*>(x), static_cast<void*>(inter), static_cast<void*>(xg), static_cast<void*>(og), static_cast<void*>(out),
                        static_cast<void*>(ids), static_cast<void*>(gidx), static_cast<void*>(wts), static_cast<void*>(acc), static_cast<void*>(gwt)}) cudaFree(p);
        // the stream stays: workspaces are bound to stream handles for the life of the process
    }
    void clear() {
        NC_CUDA_CHECK(cudaMemset(inter, 0x5A, static_cast<size_t>(S) * H));
        NC_CUDA_CHECK(cudaMemset(og, 0x5A, static_cast<size_t>(S) * slot_b));
        NC_CUDA_CHECK(cudaMemset(out, 0x5A, static_cast<size_t>(T) * L * 2));
        settle();
    }
    void launch(const Experts& e, float clamp, bool defer) {
        bool deferred = false;
        launch_moe_fitq2_latent(x, ids, wts, e.w, inter, acc, out, T, clamp, stream, xg, og, gidx, gwt, false, defer ? &deferred : nullptr);
        if (deferred) launch_moe_fitq2_reduce_og10(og, reinterpret_cast<int32_t*>(xg), ids, e.w, out, T, 32, stream);
    }
    // graph > 0: captured once, then launched that many times with the outputs cleared in between
    Result run(const Experts& e, const Knobs& k, float clamp, bool defer, int graph = 0) {
        set_knobs(k);
        clear();
        if (graph > 0) {
            cudaGraph_t cap = nullptr;
            cudaGraphExec_t exec = nullptr;
            NC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch(e, clamp, defer);
            NC_CUDA_CHECK(cudaStreamEndCapture(stream, &cap));
            NC_CUDA_CHECK(cudaGraphInstantiate(&exec, cap, 0));
            set_knobs(kOffKnobs);                       // the graph must not look at the knobs any more
            for (int i = 0; i < graph; ++i) {
                clear();
                NC_CUDA_CHECK(cudaGraphLaunch(exec, stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            NC_CUDA_CHECK(cudaGraphExecDestroy(exec));
            NC_CUDA_CHECK(cudaGraphDestroy(cap));
        } else {
            launch(e, clamp, defer);
        }
        return collect();
    }
    Result collect() {
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto slot = host(reinterpret_cast<int32_t*>(xg), S);
        const auto hi = host(reinterpret_cast<uint8_t*>(inter), static_cast<size_t>(S) * H);
        const auto ho = host(reinterpret_cast<uint8_t*>(og), static_cast<size_t>(S) * slot_b);
        const size_t sc_b = static_cast<size_t>(H >> 7) * sizeof(float);
        std::vector<uint8_t> hs;
        if (T > 16) hs = host(reinterpret_cast<const uint8_t*>(af_moe_inter_scale(stream)), static_cast<size_t>(S) * sc_b);
        Result r;
        r.inter.resize(hi.size()); r.og10.resize(static_cast<size_t>(S) * used_b); r.scale.resize(hs.size());
        if (T > 16) for (int i = 0; i < S; ++i) {          // smaller batches add up in f32 and leave no slot table
            std::memcpy(&r.scale[i * sc_b], &hs[slot[i] * sc_b], sc_b);
            std::memcpy(&r.inter[static_cast<size_t>(i) * H], &hi[static_cast<size_t>(slot[i]) * H], H);
            std::memcpy(&r.og10[i * used_b], &ho[slot[i] * slot_b], used_b);
        }
        const auto hl = host(out, static_cast<size_t>(T) * L);
        r.latent.resize(hl.size() * 2);
        std::memcpy(r.latent.data(), hl.data(), r.latent.size());
        return r;
    }
};

size_t differ(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t d = a.size() == b.size() ? 0 : 1;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) d += a[i] != b[i];
    return d;
}

cudaStream_t shared_stream() {   // one stream for all cases, so that they share one workspace
    static cudaStream_t s = [] { cudaStream_t t; NC_CUDA_CHECK(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking)); return t; }();
    return s;
}

// The chained launch leaves only ring content in the W1 buffers, so only the outputs are compared.
bool same(const Result& ref, const Result& got, bool chained, std::string& detail) {
    const size_t d0 = chained ? 0 : differ(ref.inter, got.inter), d1 = chained ? 0 : differ(ref.scale, got.scale);
    const size_t d2 = differ(ref.og10, got.og10), d3 = differ(ref.latent, got.latent);
    detail = "differ int8 " + std::to_string(d0) + " scale " + std::to_string(d1) + " og10 " + std::to_string(d2) + " latent " + std::to_string(d3);
    return d0 + d1 + d2 + d3 == 0;
}

void compare(const std::string& name, Moe& m, const Experts& e, const std::vector<Knobs>& ks, float clamp = 6.0f, int graph = 0) {
    m.stream = shared_stream();
    const Result ref = m.run(e, kOff, clamp, false);
    size_t nz = 0;
    for (uint8_t b : ref.inter) nz += b != 0;
    check(name + " reference is not trivial", nz > ref.inter.size() / 4);
    int i = 0;
    for (const auto& k : ks) {
        const Result got = m.run(e, k, clamp, (i++ & 1) != 0, graph);
        std::string detail;
        const bool ok = same(ref, got, k.chase != 0, detail);
        if (k.chase != 0) {
            // W1 output beyond the ring would mean that the separate launches ran
            const auto rest = host(reinterpret_cast<uint8_t*>(m.inter), static_cast<size_t>(m.S) * m.H);
            size_t touched = 0;
            for (size_t j = static_cast<size_t>(k.ring) * 128 * m.H; j < rest.size(); ++j) touched += rest[j] != 0x5A;
            check(name + " " + k.name, ok && touched == 0, detail + " outside the ring " + std::to_string(touched));
            continue;
        }
        check(name + " " + k.name, ok, detail);
    }
    set_knobs(kOff);
}

Knobs chase(int m128, int quota, int lag, int ring) {
    Knobs k;
    k.name = std::string(m128 == 2 ? "8w2t" : "4w2t") + " chase quota " + std::to_string(quota) + " lag " + std::to_string(lag) + " ring " + std::to_string(ring);
    k.m128 = m128; k.chase = quota; k.lag = lag; k.ring = ring;
    return k;
}

const std::vector<Knobs> kAll = {
    knobs("4w2t", 1), knobs("8w2t", 2), knobs("8w2t + 4w2t", 1, 2, 1), knobs("4w2t + 8w2t", 2, 1, 2),
    knobs("fast 64 row W1", 0, -1, -1, 1), knobs("fast W1 + bound", 0, -1, -1, 1, 1), knobs("8w2t + bound", 2, -1, -1, 0, 1)};

// Every fill of a 128 row and a 64 row tile that changes control flow, empty experts, more than two tiles per expert.
void suite_tiles() {
    Rng r(11);
    const std::vector<int> fills[] = {
        {1, 0, 8, 15, 16, 17, 0, 63, 64, 65, 0, 7},
        {112, 113, 127, 128, 129, 0, 1},
        {0, 0, 255, 256, 257, 300, 2, 31},
        {321, 0, 96, 97, 111, 5, 0, 0}};
    const int shapes[][2] = {{256, 128}, {512, 512}, {1408, 256}, {640, 768}, {128, 384}};
    int n = 0;
    for (const auto& s : shapes) {
        const auto& f = fills[n++ % 4];
        const auto& f2 = fills[n % 4];
        for (const auto& counts : {f, f2}) {
            int T;
            const auto ids = ids_from_counts(r, counts, T);
            Experts e(r, static_cast<int>(counts.size()), s[0], s[1]);
            Moe m(r, ids, T, s[0], s[1]);
            compare("H" + std::to_string(s[0]) + " L" + std::to_string(s[1]) + " T" + std::to_string(T) + " max" +
                    std::to_string(*std::max_element(counts.begin(), counts.end())), m, e, kAll);
        }
    }
    // L2 policy modes change cache hints only
    int T;
    const auto ids = ids_from_counts(r, {130, 3, 0, 64}, T);
    Experts e(r, 4, 256, 256);
    Moe m(r, ids, T, 256, 256);
    for (int mode = 0; mode < 4; ++mode) {
        set_fitq_moe_m64_l2_mode(mode);
        compare("l2 mode " + std::to_string(mode), m, e, {kAll[0], kAll[1], kAll[4]});
    }
    set_fitq_moe_m64_l2_mode(1);
}

// The real matrix shape of one rank.
void suite_full() {
    Rng r(12);
    int T;
    const auto ids = ids_from_counts(r, {1, 130, 0, 63, 300, 17}, T);
    Experts e(r, 6, 3584, 1536);
    Moe m(r, ids, T, 3584, 1536);
    compare("H3584 L1536 T" + std::to_string(T), m, e, {kAll[0], kAll[1], kAll[4]}, 16.0f);
}

// 17 to 103 rows over 512 experts: the launch grid bound with random, all equal and all distinct experts, and the minimum T knob.
void suite_lowt() {
    Rng r(13);
    const int E = 512, H = 256, L = 256;
    Experts e(r, E, H, L);
    for (int T : {17, 20, 32, 51, 52, 103}) {
        for (int kind = 0; kind < 3; ++kind) {
            std::vector<int32_t> ids(static_cast<size_t>(T) * 10);
            for (size_t i = 0; i < ids.size(); ++i)
                ids[i] = kind == 0 ? static_cast<int32_t>(r.g() % E) : kind == 1 ? 511 : static_cast<int32_t>((i * 7) % E);
            Moe m(r, ids, T, H, L);
            Knobs below = kAll[1]; below.min_t = T + 1; below.name = "min_t above T";
            compare("T" + std::to_string(T) + (kind == 0 ? " random" : kind == 1 ? " all equal" : " all distinct"), m, e,
                    {knobs("bound", 0, -1, -1, 0, 1), kAll[0], kAll[1], kAll[5], kAll[6], below});
        }
    }
    const auto plan = [](int T, int H2, int L2) { return af_moe_m128_plan(T, H2, L2); };
    Knobs k = kAll[1]; k.min_t = 256; set_knobs(k);
    check("plan: off below the minimum T", !plan(255, 3584, 1536) && plan(256, 3584, 1536).w1 == 2 && plan(256, 3584, 1536).w2 == 2);
    check("plan: N128 where 256 columns do not fit", plan(256, 1408, 1536).w1 == 1 && plan(256, 1408, 1536).w2 == 2 && plan(256, 3584, 384).w2 == 1);
    check("plan: off for widths outside multiples of 128", !plan(256, 3584 + 64, 1536) && !plan(256, 3584, 1536 + 64));
    k.m128 = 0; k.w1 = 2; k.w2 = 2; set_knobs(k);
    check("plan: AF_MOE_M128=0 wins over the overrides", !plan(4096, 3584, 1536));
    set_knobs(kOff);
}

// NaN and infinity in the input and in the gate weights must come out the same way.
void suite_nan() {
    Rng r(14);
    int T;
    const auto ids = ids_from_counts(r, {140, 60, 9, 31}, T);
    Experts e(r, 4, 256, 256);
    Moe m(r, ids, T, 256, 256, true);
    compare("NaN and Inf", m, e, kAll);
    e.damage();
    compare("NaN and Inf in the row scales", m, e, kAll);
}

// Index ranges of a 32,768 row chunk with the full expert set: 327,680 slots x 3,584, expert 511, source row 32,767. The buffers have
// their real size (about 4.3 GiB of address space), but only three tiles are filled. The reference is the same work in small buffers.
void suite_range() {
    Rng r(15);
    const int H = 3584, L = 1536, E = 512, T = 32768, S = T * 10;
    const size_t w_words = static_cast<size_t>(H / 16) * (L / 16) * 28, slot_b = (static_cast<size_t>(L >> 7) * 164 + 31) & ~static_cast<size_t>(31);
    struct Tile { int eid, start, cnt; };
    const Tile big[]   = {{511, S - 128, 128}, {510, S - 128 - 77, 77}, {0, 0, 9}};
    const Tile small[] = {{2, 86, 128}, {1, 9, 77}, {0, 0, 9}};
    const int  s_slots = 214, s_rows = 214;
    auto alloc = [](size_t bytes) { void* p = nullptr; NC_CUDA_CHECK(cudaMalloc(&p, bytes)); return static_cast<uint8_t*>(p); };
    auto put = [](void* dst, const void* src, size_t n) { NC_CUDA_CHECK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice)); };

    // small reference data, one source row per slot
    auto xq = r.words(static_cast<size_t>(s_rows) * L / 4);
    for (auto& w : xq) for (int b = 0; b < 32; b += 8) if (((w >> b) & 255u) == 128u) w ^= 1u << b;   // -128 never occurs
    const auto xs = r.floats(static_cast<size_t>(s_rows) * (L / 128), 0.002f, 0.03f), wt = r.floats(s_slots, 0.01f, 0.3f);
    const auto w1 = r.words(3 * w_words), w2 = r.words(3 * w_words), so = r.words(3 * (H / 32)), si = r.words(3 * (H / 32));
    const auto s1 = r.floats(3 * static_cast<size_t>(H), 0.004f, 0.016f), s2 = r.floats(3 * static_cast<size_t>(L), 0.004f, 0.016f);

    auto run = [&](const Tile* t, int e_n, int slots, int rows, int m1, int m2) {
        std::vector<uint8_t*> bufs;
        auto a8 = [&](size_t n) { bufs.push_back(alloc(n)); return bufs.back(); };
        const bool is_big = slots == S;
        uint8_t* p_xq = a8(static_cast<size_t>(rows) * L);        uint8_t* p_xs = a8(static_cast<size_t>(rows) * (L / 128) * 4);
        uint8_t* p_gt = a8(static_cast<size_t>(slots) * 4);       uint8_t* p_gw = a8(static_cast<size_t>(slots) * 4);
        uint8_t* p_w1 = a8(e_n * w_words * 4);                    uint8_t* p_w2 = a8(e_n * w_words * 4);
        uint8_t* p_s1 = a8(static_cast<size_t>(e_n) * H * 4);     uint8_t* p_s2 = a8(static_cast<size_t>(e_n) * L * 4);
        uint8_t* p_so = a8(static_cast<size_t>(e_n) * (H / 8));   uint8_t* p_si = a8(static_cast<size_t>(e_n) * (H / 8));
        uint8_t* p_iq = a8(static_cast<size_t>(slots) * H);       uint8_t* p_is = a8(static_cast<size_t>(slots) * (H / 128) * 4);
        uint8_t* p_og = a8(static_cast<size_t>(slots) * slot_b);
        std::vector<AfMoeChunk> ch;
        for (int i = 0; i < 3; ++i) {
            const Tile& s = small[i];
            ch.push_back({t[i].eid, t[i].start, t[i].cnt, 3});
            put(p_w1 + t[i].eid * w_words * 4, &w1[s.eid * w_words], w_words * 4);
            put(p_w2 + t[i].eid * w_words * 4, &w2[s.eid * w_words], w_words * 4);
            put(p_s1 + static_cast<size_t>(t[i].eid) * H * 4, &s1[static_cast<size_t>(s.eid) * H], H * 4);
            put(p_s2 + static_cast<size_t>(t[i].eid) * L * 4, &s2[static_cast<size_t>(s.eid) * L], L * 4);
            put(p_so + static_cast<size_t>(t[i].eid) * (H / 8), &so[s.eid * (H / 32)], H / 8);
            put(p_si + static_cast<size_t>(t[i].eid) * (H / 8), &si[s.eid * (H / 32)], H / 8);
            for (int j = 0; j < s.cnt; ++j) {
                const int src = s.start + j, tok = is_big ? T - 1 - src * 11 : src;
                put(p_gt + (static_cast<size_t>(t[i].start) + j) * 4, &tok, 4);
                put(p_gw + (static_cast<size_t>(t[i].start) + j) * 4, &wt[src], 4);
                put(p_xq + static_cast<size_t>(tok) * L, &xq[static_cast<size_t>(src) * (L / 4)], L);
                put(p_xs + static_cast<size_t>(tok) * (L / 128) * 4, &xs[static_cast<size_t>(src) * (L / 128)], (L / 128) * 4);
            }
        }
        const int n_ch = 3;
        AfMoeChunk* d_ch = dev(ch);
        int32_t* d_n = dev(std::vector<int32_t>{n_ch});
        AfMoeArgs a{};
        a.x_q = reinterpret_cast<uint32_t*>(p_xq); a.x_sc = reinterpret_cast<float*>(p_xs);
        a.gather_tok = reinterpret_cast<int32_t*>(p_gt); a.gather_wt = reinterpret_cast<float*>(p_gw);
        a.chunks = d_ch; a.num_chunks = d_n;
        a.w1_streams = reinterpret_cast<uint32_t*>(p_w1); a.w1_srow = reinterpret_cast<float*>(p_s1);
        a.w1_sign_out = reinterpret_cast<uint32_t*>(p_so); a.w2_sign_in = reinterpret_cast<uint32_t*>(p_si);
        a.w2_streams = reinterpret_cast<uint32_t*>(p_w2); a.w2_srow = reinterpret_cast<float*>(p_s2);
        a.inter_q = reinterpret_cast<uint32_t*>(p_iq); a.inter_sc = reinterpret_cast<float*>(p_is); a.og10 = p_og;
        a.H = H; a.L = L; a.clamp_scale = 16.0f; a.l2_mode = 1; a.grid_chunks = 5;
        af_launch_moe_w1_m128(a, m1, shared_stream());
        af_launch_moe_w2_og10_m128(a, m2, shared_stream());
        NC_CUDA_CHECK(cudaStreamSynchronize(shared_stream()));
        std::vector<uint8_t> res;
        for (int i = 0; i < 3; ++i) {
            const auto h1 = host(p_iq + static_cast<size_t>(t[i].start) * H, static_cast<size_t>(t[i].cnt) * H);
            const auto h2 = host(p_is + static_cast<size_t>(t[i].start) * (H / 128) * 4, static_cast<size_t>(t[i].cnt) * (H / 128) * 4);
            res.insert(res.end(), h1.begin(), h1.end());
            res.insert(res.end(), h2.begin(), h2.end());
            for (int j = 0; j < t[i].cnt; ++j) {
                const auto h3 = host(p_og + (static_cast<size_t>(t[i].start) + j) * slot_b, static_cast<size_t>(L >> 7) * 164);
                res.insert(res.end(), h3.begin(), h3.end());
            }
        }
        for (auto* p : bufs) cudaFree(p);
        cudaFree(d_ch); cudaFree(d_n);
        return res;
    };
    const auto ref = run(small, 3, s_slots, s_rows, 1, 1);
    size_t nz = 0;
    for (uint8_t b : ref) nz += b != 0;
    check("range: reference is not trivial", nz > ref.size() / 4);
    check("range: 32K rows, 512 experts, 4w2t", differ(ref, run(big, E, S, T, 1, 1)) == 0);
    check("range: 32K rows, 512 experts, 8w2t", differ(ref, run(big, E, S, T, 2, 2)) == 0);
}

// Whole 16K and 32K chunks over 512 skewed experts on small matrices: chunk counts, grids and offsets of the complete path.
void suite_big() {
    Rng r(16);
    const int E = 512, H = 256, L = 256;
    Experts e(r, E, H, L);
    std::vector<double> p(E);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (auto& v : p) v = std::exp(nd(r.g));
    std::discrete_distribution<int> pick(p.begin(), p.end());
    for (int T : {16384, 32768}) {
        std::vector<int32_t> ids(static_cast<size_t>(T) * 10);
        for (auto& i : ids) i = pick(r.g);
        Moe m(r, ids, T, H, L);
        compare("T" + std::to_string(T), m, e, {kAll[0], kAll[6], kAll[4], chase(2, 8, 4, 8)});
    }
}

std::vector<int> skewed_counts(Rng& r, int E, int max) {
    std::vector<int> c(E);
    for (auto& v : c) v = r.g() % 4 == 0 ? static_cast<int>(r.g() % 9) : static_cast<int>(r.g() % static_cast<unsigned>(max));
    c[1] = 0; c[2] = 129; c[3] = 127; c[4] = max;
    return c;
}

// The chained launch: ring and lag extremes, one to unlimited tiles per block, many ring turns.
void suite_chase() {
    Rng r(18);
    for (const auto& s : {std::pair<int, int>{256, 256}, {1024, 512}}) {
        int T;
        const int E = s.first == 256 ? 48 : 20;
        const auto ids = ids_from_counts(r, skewed_counts(r, E, 330), T);
        Experts e(r, E, s.first, s.second);
        Moe m(r, ids, T, s.first, s.second);
        const std::string name = "H" + std::to_string(s.first) + " L" + std::to_string(s.second) + " T" + std::to_string(T);
        compare(name, m, e, {chase(2, 1, 4, 8), chase(1, 1, 4, 8), chase(2, 3, 1, 2), chase(1, 1024, 0, 1), chase(2, 1024, 7, 8), chase(1, 5, 2, 3)});
    }
    // NaN and infinity travel through the ring as through the full buffer; H = 384 has 128 column tiles only
    int T;
    const auto ids = ids_from_counts(r, skewed_counts(r, 24, 200), T);
    Experts e(r, 24, 384, 256);
    Moe m(r, ids, T, 384, 256, true);
    compare("NaN and Inf", m, e, {chase(1, 2, 1, 3)});
    e.damage();
    compare("NaN and Inf in the row scales", m, e, {chase(1, 2, 1, 3)});
    // knob logic
    set_knobs(chase(2, 4, 63, 8));
    uint32_t dummy;
    const AfMoeM128Plan tiles = af_moe_m128_plan(4096, 3584, 1536);
    const AfMoeChase p = af_moe_chase_plan(tiles, 40960, 832, &dummy, 8192 * 16);
    check("chase plan: lag is limited to ring - 1", p.mode == 2 && p.lag == 7 && p.ring == 8 && p.quota == 4);
    check("chase plan: off without room for the ring", !af_moe_chase_plan(tiles, 1023, 832, &dummy, 8192 * 16) && !af_moe_chase_plan(tiles, 40960, 8192, &dummy, 65535));
    check("chase plan: off without 128 row tiles", !af_moe_chase_plan(AfMoeM128Plan{}, 40960, 832, &dummy, 8192 * 16));
    set_knobs(kOff);
}

void suite_chasefull() {
    Rng r(19);
    int T;
    const auto ids = ids_from_counts(r, {1, 130, 0, 63, 300, 17, 128}, T);
    Experts e(r, 7, 3584, 1536);
    Moe m(r, ids, T, 3584, 1536);
    compare("H3584 L1536 T" + std::to_string(T), m, e, {chase(2, 8, 1, 3), chase(1, 1, 2, 4)}, 16.0f);
}

// Every path captured into a CUDA graph and launched twice, against the eager upstream path.
void suite_graph() {
    Rng r(21);
    for (const auto& s : {std::pair<int, int>{256, 256}, {384, 128}}) {
        int T;
        const auto ids = ids_from_counts(r, skewed_counts(r, 16, 260), T);
        Experts e(r, 16, s.first, s.second);
        Moe m(r, ids, T, s.first, s.second);
        std::vector<Knobs> ks = {knobs("off", 0), kAll[0], kAll[1], kAll[5], kAll[6], chase(2, 3, 4, 8), chase(1, 1, 1, 2)};
        compare("graph H" + std::to_string(s.first) + " T" + std::to_string(T), m, e, ks, 6.0f, 2);
    }
    // the decode range: 17 to 32 rows, where the engine captures
    Experts e(r, 64, 256, 256);
    for (int T : {17, 32}) {
        std::vector<int32_t> ids;
        for (int t = 0; t < T; ++t) for (int i = 0; i < 10; ++i) ids.push_back(static_cast<int32_t>((t * t + i * 6) % 64));
        Moe m(r, ids, T, 256, 256);
        compare("graph T" + std::to_string(T), m, e, {knobs("bound", 0, -1, -1, 0, 1), kAll[4], kAll[5], kAll[1]}, 6.0f, 2);
    }
}

// Batches of all sizes one after the other on one stream: the queue state of the chained launch lives in a buffer of the decode path.
void suite_mix() {
    Rng r(22);
    const int H = 256, L = 256, E = 16;
    Experts e(r, E, H, L);
    struct Step { int T; Knobs k; bool wait; };
    const Knobs c1 = chase(2, 2, 4, 8), c2 = chase(1, 1, 2, 5);
    const std::vector<Step> steps = {{211, c1, false}, {8, c1, false}, {1, c1, false}, {211, c2, false}, {16, c1, true}, {17, kAll[5], false},
                                     {16, kAll[6], false}, {211, c1, false}, {33, kAll[1], false}, {5, c2, false}, {211, c2, false}, {12, kOff, true}};
    std::vector<std::unique_ptr<Moe>> ms;
    std::vector<Result> ref;
    for (const Step& s : steps) {
        std::vector<int32_t> ids;
        for (int t = 0; t < s.T; ++t) for (int i = 0; i < 10; ++i) ids.push_back(static_cast<int32_t>((t * 3 + i + (i > 5 ? r.g() % 3 : 0)) % E));
        for (int t = 0; t < s.T; ++t) { std::set<int32_t> u; for (int i = 0; i < 10; ++i) { auto& v = ids[t * 10 + i]; while (!u.insert(v).second) v = (v + 1) % E; } }
        ms.push_back(std::make_unique<Moe>(r, ids, s.T, H, L));
        ms.back()->stream = shared_stream();
        ref.push_back(ms.back()->run(e, kOff, 6.0f, false));
        ms.back()->clear();
    }
    for (size_t i = 0; i < steps.size(); ++i) {        // no host wait between the launches except where asked
        set_knobs(steps[i].k);
        ms[i]->launch(e, 6.0f, (i & 1) != 0);
        if (steps[i].wait) NC_CUDA_CHECK(cudaStreamSynchronize(shared_stream()));
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(shared_stream()));
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto got = host(ms[i]->out, static_cast<size_t>(steps[i].T) * L);
        std::vector<__nv_bfloat16> want(got.size());
        std::memcpy(want.data(), ref[i].latent.data(), got.size() * 2);
        float top = 0.0f;
        for (auto v : want) top = std::max(top, std::fabs(__bfloat162float(v)));
        // Up to 16 rows upstream adds the ten experts of a token with atomicAdd in f32, so the last bit depends on the block order.
        // The tolerance covers that sum and one BF16 rounding step, and only there.
        size_t bad = 0;
        for (size_t j = 0; j < got.size(); ++j) {
            const float a = __bfloat162float(got[j]), b = __bfloat162float(want[j]);
            bad += steps[i].T > 16 ? std::memcmp(&got[j], &want[j], 2) != 0 : !(std::fabs(a - b) <= 0.008f * std::fabs(b) + 2e-6f * top);
        }
        std::string what = std::to_string(bad) + " differ";
        if (bad != 0) what += ms[i]->run(e, kOff, 6.0f, false).latent == ref[i].latent ? ", the reference repeats" : ", the reference does not repeat";
        check("mix step " + std::to_string(i) + " T" + std::to_string(steps[i].T) + " " + steps[i].k.name, bad == 0 && top > 0.0f, what);
    }
    set_knobs(kOff);
}

// Two streams at the same time, each with its own workspace.
void suite_streams() {
    Rng r(23);
    const int H = 256, L = 256, E = 24;
    Experts e(r, E, H, L);
    static cudaStream_t second = [] { cudaStream_t t; NC_CUDA_CHECK(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking)); return t; }();
    int T[2];
    std::unique_ptr<Moe> m[2];
    Result ref[2];
    for (int i = 0; i < 2; ++i) {
        const auto ids = ids_from_counts(r, skewed_counts(r, E, 300), T[i]);
        m[i] = std::make_unique<Moe>(r, ids, T[i], H, L);
        m[i]->stream = i ? second : shared_stream();
        ref[i] = m[i]->run(e, kOff, 6.0f, false);
    }
    const Knobs pairs[][2] = {{chase(2, 2, 4, 8), chase(1, 1, 3, 4)}, {chase(2, 1024, 7, 8), kAll[1]}, {kAll[0], kAll[4]}};
    for (const auto& p : pairs) {
        for (int i = 0; i < 2; ++i) m[i]->clear();
        for (int i = 0; i < 2; ++i) { set_knobs(p[i]); m[i]->launch(e, 6.0f, i != 0); }
        for (int i = 0; i < 2; ++i) {
            std::string detail;
            const bool ok = same(ref[i], m[i]->collect(), p[i].chase != 0, detail);
            check("two streams, " + p[i].name + " beside " + p[1 - i].name, ok, detail);
        }
    }
    set_knobs(kOff);
}

// Random shapes, routing, batch sizes and knob values.
void suite_fuzz() {
    Rng r(24);
    for (int n = 0; n < g_cases; ++n) {
        auto pick = [&](int lo, int hi) { return lo + static_cast<int>(r.g() % static_cast<unsigned>(hi - lo + 1)); };
        const int H = 128 * pick(1, 8), L = 128 * pick(1, 5), E = pick(10, 40), T = pick(17, 260);
        std::vector<double> p(E);
        std::normal_distribution<double> nd(0.0, 0.3 + 0.4 * (n % 5));
        for (auto& v : p) v = std::exp(nd(r.g));
        std::vector<int32_t> ids;
        for (int t = 0; t < T; ++t) {                  // ten different experts per row, as the router gives them
            auto q = p;
            for (int i = 0; i < 10; ++i) { std::discrete_distribution<int> d(q.begin(), q.end()); const int x = d(r.g); q[x] = 0.0; ids.push_back(x); }
        }
        Experts e(r, E, H, L);
        Moe m(r, ids, T, H, L, n % 6 == 5);
        std::vector<Knobs> ks;
        for (int v = 0; v < 3; ++v) {
            const int ring = pick(1, std::min(16, T * 10 / 128 > 0 ? T * 10 / 128 : 1));
            Knobs k = (v == 2 && T * 10 >= 128) ? chase(pick(1, 2), pick(0, 2) == 0 ? 1024 : pick(1, 9), pick(0, ring - 1), ring) : knobs("", pick(0, 2), pick(-1, 2), pick(-1, 2), pick(0, 1));
            k.bound = pick(0, 1);
            if (k.name.empty()) k.name = "m128 " + std::to_string(k.m128) + " w1 " + std::to_string(k.w1) + " w2 " + std::to_string(k.w2) + " epi " + std::to_string(k.epi);
            k.name += " bound " + std::to_string(k.bound);
            ks.push_back(k);
        }
        set_fitq_moe_m64_l2_mode(pick(0, 3));
        compare("fuzz " + std::to_string(n) + " H" + std::to_string(H) + " L" + std::to_string(L) + " E" + std::to_string(E) + " T" + std::to_string(T), m, e, ks, 2.0f + n);
    }
    set_fitq_moe_m64_l2_mode(1);
}

// The real matrix shape with routing as skewed as in a prompt: one expert with hundreds of rows, many with a few, and the default ring.
void suite_skew() {
    Rng r(25);
    const int E = 24, T = g_rows;
    std::vector<double> p(E);
    std::normal_distribution<double> nd(0.0, 1.5);
    for (auto& v : p) v = std::exp(nd(r.g));
    std::discrete_distribution<int> d(p.begin(), p.end());
    std::vector<int32_t> ids(static_cast<size_t>(T) * 10);
    for (auto& i : ids) i = d(r.g);
    Experts e(r, E, 3584, 1536);
    Moe m(r, ids, T, 3584, 1536);
    compare("H3584 L1536 T" + std::to_string(T), m, e, {kAll[0], kAll[1], kAll[4], chase(2, 8, 4, 8)}, 16.0f);
}

void suite_deadlock() {
    Rng r(20);
    const int H = 1024, L = 256, E = 24;
    int T;
    const auto ids = ids_from_counts(r, std::vector<int>(E, 100), T);
    Experts e(r, E, H, L);
    Moe m(r, ids, T, H, L);
    m.stream = shared_stream();
    m.run(e, kOff, 6.0f, true);                     // leaves the grouping in gidx and the scratch buffers in a valid state
    std::vector<AfMoeChunk> ch;
    for (int i = 0; i < E; ++i) ch.push_back({i, i * 100, 100, 3});
    AfMoeArgs a{};
    a.x_q = reinterpret_cast<uint32_t*>(dev_zero<uint8_t>(static_cast<size_t>(T) * L)); a.x_sc = dev_zero<float>(static_cast<size_t>(T) * (L / 128));
    a.gather_tok = m.gidx; a.gather_wt = m.gwt; a.chunks = dev(ch); a.num_chunks = dev(std::vector<int32_t>{E});
    a.w1_streams = e.w.fitq_w1_streams; a.w1_srow = e.w.fitq_w1_srow; a.w1_sign_out = e.w.fitq_w1_sign_out; a.w2_sign_in = e.w.fitq_w2_sign_in;
    a.w2_streams = e.w.fitq_w2_streams; a.w2_srow = e.w.fitq_w2_srow;
    a.inter_q = reinterpret_cast<uint32_t*>(m.inter); a.inter_sc = dev_zero<float>(static_cast<size_t>(m.S) * (H / 128));
    a.og10 = reinterpret_cast<uint8_t*>(m.og); a.H = H; a.L = L; a.clamp_scale = 6.0f; a.l2_mode = 1; a.grid_chunks = E;
    AfMoeChase c;
    c.mode = 2; c.lag = 3; c.ring = 3; c.quota = 1; c.state = dev_zero<uint32_t>(4096);
    af_launch_moe_chase(a, c, shared_stream());
    NC_CUDA_CHECK(cudaStreamSynchronize(shared_stream()));
    check("lag == ring finished although it should not", false);
}

void suite_lmhead() {
    Rng r(17);
    const int K = 1408;
    struct Case { int N; FitqCode code; const char* what; };
    for (const Case& c : {Case{2048, FitqCode::FQ6, "fq6 128 stripes"}, Case{1536, FitqCode::FQ6, "fq6 96 stripes (upstream path)"},
                          Case{2048, FitqCode::FQ5, "fq5 (upstream path)"}}) {
        LinearWeight W{};
        W.N = c.N; W.K = K; W.mode = WeightQuantMode::FITQ2; W.fitq_code = c.code; W.fitq_rot_out = 1;
        W.data = dev(r.words(static_cast<size_t>(c.N / 16) * (K / 16) * fitq_tile_words(c.code)));
        W.fitq_s_row = dev(r.floats(c.N, 0.002f, 0.01f));
        W.fitq_sign_in = dev(r.words(K / 32));
        const int max_m = 70;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(max_m) * K);
        for (auto& v : hx) v = __float2bfloat16(nd(r.g));
        __nv_bfloat16* x = dev(hx);
        float* y = dev_zero<float>(static_cast<size_t>(max_m) * c.N);
        const size_t bytes = static_cast<size_t>(max_m) * c.N * 4;
        size_t bad = 0;
        std::string ms;
        for (int m : {1, 8, 15, 16, 17, 23, 24, 25, 31, 32, 33, 48, 49, 57, 64, 70}) {
            std::vector<uint8_t> out[2];
            for (int on = 0; on < 2; ++on) {
                af_set(AfKnob::AF_LMHEAD_M32, on);
                NC_CUDA_CHECK(cudaMemset(y, 0x5A, bytes));       // rows past m must stay untouched
                launch_fitq_linear_f32_out(x, W, y, m, shared_stream());
                NC_CUDA_CHECK(cudaStreamSynchronize(shared_stream()));
                out[on] = host(reinterpret_cast<uint8_t*>(y), bytes);
            }
            const size_t d = differ(out[0], out[1]);
            if (d) ms += " M" + std::to_string(m) + ":" + std::to_string(d);
            bad += d;
        }
        af_set(AfKnob::AF_LMHEAD_M32, 0);
        check(std::string("lm_head M=1..70 ") + c.what, bad == 0, ms);
        cudaFree(W.data); cudaFree(W.fitq_s_row); cudaFree(W.fitq_sign_in); cudaFree(x); cudaFree(y);
    }
}

void suite_pfturbo() {
    Rng r(29);
    auto pt = [](const std::string& name, int m128, int bits) {
        Knobs k = knobs(name, m128);
        k.pfturbo = bits;
        return k;
    };
    const std::vector<Knobs> ks = {
        pt("m128 turbo=1 (kloop)", 1, 1),
        pt("m128 turbo=2 (epi2)", 1, 2),
        pt("m128 turbo=3 (kloop+epi2)", 1, 3),
        pt("m128 turbo=4 (reduce)", 1, 4),
        pt("m128 turbo=8 (setup+lpt)", 1, 8),
        pt("m128 turbo=15 (all)", 1, 15),
        pt("m64 turbo=12 (reduce+setup)", 0, 12),
    };
    // T >= 256 with full (128), partial (1..127), multi-chunk (>128), and empty (0) experts,
    // covering both (K/128) % 4 == 0 (vec4 scales) and (K/128) % 4 != 0 (scalar cp4 scales).
    const std::vector<int> counts = {
        0, 1, 7, 8, 15, 16, 17, 31, 32, 63, 64, 65, 95, 96, 127, 128,
        129, 192, 255, 256, 257, 384, 512, 0, 5, 130, 67, 11
    };
    const int shapes[][2] = {{512, 512}, {640, 384}};
    for (const auto& s : shapes) {
        int T = 0;
        const auto ids = ids_from_counts(r, counts, T);
        Experts e(r, static_cast<int>(counts.size()), s[0], s[1]);
        Moe m(r, ids, T, s[0], s[1], true);
        compare("pfturbo H" + std::to_string(s[0]) + " L" + std::to_string(s[1]) + " T" + std::to_string(T), m, e, ks, 16.0f);
        e.damage();
        compare("pfturbo NaN/Inf srow H" + std::to_string(s[0]) + " L" + std::to_string(s[1]), m, e, {ks[5], ks[6]}, 16.0f);
    }
    // Deferred vs non-deferred og10 reducer on both arms for T=260
    {
        int T = 0;
        const auto ids = ids_from_counts(r, counts, T);
        Experts e(r, static_cast<int>(counts.size()), 512, 512);
        Moe m(r, ids, T, 512, 512);
        m.stream = shared_stream();
        const Result ref0 = m.run(e, kOff, 16.0f, false);
        const Result got0 = m.run(e, ks[5], 16.0f, false);
        const Result got1 = m.run(e, ks[5], 16.0f, true);
        std::string d0, d1;
        check("pfturbo=15 non-deferred", same(ref0, got0, false, d0), d0);
        check("pfturbo=15 deferred persist_grid=32", same(ref0, got1, false, d1), d1);
        set_knobs(kOff);
    }
    // Low-T guard (T=32): AF_MOE_PF_TURBO must leave decode batches untouched and bit-exact.
    {
        const int E = 32, T = 32;
        std::vector<int32_t> ids(static_cast<size_t>(T) * 10);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>((i * 7 + (i / 10)) % E);
        Experts e(r, E, 256, 256);
        Moe m(r, ids, T, 256, 256);
        compare("pfturbo decode guard T32", m, e, {pt("m128 turbo=15", 1, 15), pt("m64 turbo=15", 0, 15)}, 6.0f);
    }
}

void suite_wave() {
    Rng r(43);
    auto pt = [](const std::string& name, int m128, int bits, int w1 = -1, int w2 = -1) {
        Knobs k = knobs(name, m128, w1, w2);
        k.pfturbo = bits;
        return k;
    };
    const std::vector<Knobs> ks = {
        pt("wave m64", 0, 0),
        pt("wave m128 4w2t", 1, 0),
        pt("wave m128 8w2t", 2, 0),
        pt("wave m128 turbo=1", 1, 1),
        pt("wave m128 turbo=2", 1, 2),
        pt("wave m128 turbo=3", 1, 3),
        pt("wave m128 turbo=15", 1, 15),
    };
    // T=4129 (> 4096 slim threshold, odd tail) with skewed + empty + multi-chunk experts; H=256, L=256 so full slim path runs multiple waves!
    {
        const int E = 48;
        std::vector<int> counts(E, 0);
        for (int e = 0; e < E; ++e) counts[e] = (e % 7 == 0) ? 0 : (e % 5 == 0) ? (129 + e * 7) : (64 + (e * 53) % 900);
        int T = 4129;
        int sum = std::accumulate(counts.begin(), counts.end(), 0);
        counts.back() += std::max(0, T * 10 - sum);
        if (sum > T * 10) {
            T = (sum + 9) / 10;
            if (T <= 4096) T = 4129;
            counts.back() += T * 10 - sum;
        }
        std::vector<int32_t> ids;
        for (int e = 0; e < E; ++e) ids.insert(ids.end(), counts[e], e);
        std::shuffle(ids.begin(), ids.end(), r.g);
        Experts e(r, E, 256, 256);
        Moe m(r, ids, T, 256, 256, true);
        m.stream = shared_stream();
        set_fitq_moe_inter_slim(false);
        const Result ref = m.run(e, kOff, 16.0f, false);
        set_fitq_moe_inter_slim(true);
        const size_t cap_inter = 40960ULL * 256;
        for (size_t i = 0; i < ks.size(); ++i) {
            const Result got = m.run(e, ks[i], 16.0f, (i & 1) != 0);
            std::string detail;
            const bool eq = same(ref, got, /*chained=*/true, detail);
            // Canary: bytes beyond 40,960 slots in moe_inter must stay 0x5A!
            const auto tail = host(reinterpret_cast<uint8_t*>(m.inter) + cap_inter, static_cast<size_t>(m.S) * 256 - cap_inter);
            const size_t dirt = static_cast<size_t>(std::count_if(tail.begin(), tail.end(), [](uint8_t v) { return v != 0x5A; }));
            check(ks[i].name + " T=" + std::to_string(T), eq && dirt == 0, detail + " tail_dirt=" + std::to_string(dirt));
        }
        set_fitq_moe_inter_slim(false);
        set_knobs(kOff);
    }
}

} // namespace

int main(int argc, char** argv) {
    struct Suite { const char* name; void (*fn)(); bool by_default; };
    const Suite suites[] = {{"tiles", suite_tiles, true}, {"full", suite_full, true}, {"lowt", suite_lowt, true}, {"nan", suite_nan, true},
                            {"range", suite_range, true}, {"lmhead", suite_lmhead, true}, {"chase", suite_chase, true},
                            {"chasefull", suite_chasefull, true}, {"graph", suite_graph, true}, {"mix", suite_mix, true}, {"streams", suite_streams, true},
                            {"fuzz", suite_fuzz, true}, {"pfturbo", suite_pfturbo, true}, {"wave", suite_wave, false}, {"skew", suite_skew, false}, {"big", suite_big, false}, {"deadlock", suite_deadlock, false}};
    std::vector<std::string> names;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        int* opt = a == "-r" ? &g_repeat : a == "-c" ? &g_cases : a == "-t" ? &g_rows : nullptr;
        if (opt != nullptr && i + 1 < argc) { *opt = std::max(1, std::atoi(argv[++i])); continue; }
        if (std::none_of(std::begin(suites), std::end(suites), [&](const Suite& s) { return a == s.name; })) { std::printf("unknown suite %s\n", a.c_str()); return 2; }
        names.push_back(a);
    }
    if (std::count(names.begin(), names.end(), "big") || std::count(names.begin(), names.end(), "wave")) set_fitq_ws_max_rows(32768);
    if (std::count(names.begin(), names.end(), "skew")) set_fitq_ws_max_rows(g_rows);
    set_fitq_moe_m64(true);
    set_fitq_moe_og10(true);
    set_fitq_moe_m64_l2_mode(1);
    for (; g_round < static_cast<unsigned>(g_repeat); ++g_round) for (const auto& s : suites) {
        bool run = names.empty() && s.by_default;
        for (const auto& n : names) run |= n == s.name;
        if (!run) continue;
        std::printf("%s\n", s.name);
        s.fn();
    }
    std::printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 && g_pass > 0 ? 0 : 1;
}
