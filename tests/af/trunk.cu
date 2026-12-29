// Prefill trunk pieces on one or two emulated ranks, each compared bit by bit with the upstream path:
//   train  events of launch_rdma_allreduce_bf16_rs_ag for AF_AR_TRAIN: rows are final when their event fires, on every path
//   dsa    AF_DSA_AG_PACK and AF_DSA_AG_STREAM against the upstream 32-bit gather
//   gdp    AF_GDP_PIPE2 against the upstream prep / scan loop, then everything of bf16
//   bf16   AF_GDP_SCAN_BF16 rounds more than upstream, so its output and its state are held against the FP32 loop over single rows
//          (launch_gdp_householder3_recurrent), at most 1e-2 apart in relative L2, with the bits of the convolution history. Together with
//          AF_GDP_SCAN_V32, AF_GDP_PIPE2, any number of chunks per macro and a prompt in two calls it has to give the bits it gives alone.
//          persist needs 16 MiB of persistent L2, which the emulator does not have: only a GPU runs that path
//   stripe the kernels AF_AR_TRAIN runs per stripe (wide residual and mixer projection, wide residual and dense FFN) give a row the same bits
//          whatever other rows are in the call. Upstream's split, the plan of the engine and arbitrary cuts. Needs EMU_FADD=exact on the emulator
//   tools/gpuemu/run.sh -t tests/af/trunk.cu [-- all|train|dsa|gdp|bf16|stripe [big]], and bf16 quick for two of its nine lengths
//   Run it again with EMU_ORDER=1 and with EMU_STREAMS=rand EMU_WIRE_US=200, and `train` with NC_RDMA_PIPE_CONT=0. These runs are not optional: the
//   default mode finishes every operation when it is submitted, so an event that fires too early or a wait that is missing passes there.
//   Planted faults: event one pair early, prep without its wait, one bank for both macros are found by EMU_ORDER=1 and by rand, not by the default
//   and not by lazy. Sentinel or width of the packed positions, a row left out: every mode. Wait for one rail only: EMU_RACE=2.
#include "af_knobs.h"
#include "af_trunk.h"
#include "fake_mesh.h"
#include "nc_kernels.cuh"

#include <atomic>
#include <cmath>
#include <cstring>
#include <random>
#include <string>

extern "C" __attribute__((weak)) unsigned long long gpuemu_schedule();

using namespace nc;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(3); } } while (0)

static std::atomic<int> g_fail{0};
static void check(int rank, const std::string& n, size_t bad) {
    if (rank == 0 || bad) std::printf("  [%s] rank %d %s (%zu)\n", bad ? "FAIL" : "PASS", rank, n.c_str(), bad);
    if (bad) g_fail++;
}
static cudaStream_t mkstream() { cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); return s; }
static cudaEvent_t mkevent() { cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); return e; }
template <class T> T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> void put(T* p, const std::vector<T>& v, cudaStream_t s) { CK(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s)); }
template <class T> T* up(const std::vector<T>& v, cudaStream_t s) { T* p = dev<T>(v.size()); put(p, v, s); return p; }
template <class T> std::vector<T> down(const T* p, size_t n, cudaStream_t s) { std::vector<T> v(n); CK(cudaMemcpyAsync(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, s)); CK(cudaStreamSynchronize(s)); return v; }
template <class T> size_t differ(const std::vector<T>& a, const std::vector<T>& b) { size_t n = a.size() != b.size(); for (size_t i = 0; i < a.size() && i < b.size(); i++) n += memcmp(&a[i], &b[i], sizeof(T)) != 0; return n; }
static std::vector<__nv_bfloat16> rnd16(size_t n, int seed, float sd = 1.0f) { std::mt19937 g(seed); std::normal_distribution<float> d(0, sd); std::vector<__nv_bfloat16> v(n); for (auto& x : v) x = __float2bfloat16(d(g)); return v; }

// ---------------------------------------------------------------------------------------------------------------------
static bool g_big = false;
static void train_rank(int rank, int, RdmaMesh& mesh, cudaStream_t rdma) {
    const RdmaDevChannel& ch = mesh.dev();
    cudaStream_t probe = mkstream(), idle = mkstream();
    cudaEvent_t ev[AF_TRAIN_MAX], done = mkevent(); for (auto& e : ev) e = mkevent();
    struct C { int T, D, target; size_t extra; };                  // extra: elements after the last row
    std::vector<C> cases = {{2048, 512, 512, 0}, {4096, 512, 2048, 0}, {4100, 512, 1024, 0}, {5000, 256, 512, 0}, {1023, 512, 512, 0}, {511, 512, 512, 0}, {40, 256, 512, 0}, {3000, 256, 1024, 77}, {0, 256, 512, 0}};
    if (g_big) cases = {{16384, 5632, 2048, 0}};
    for (auto& c : cases) {
        const size_t n = size_t(c.T) * c.D + c.extra;
        AfTrainPlan p = af_train_plan_rows(std::max(c.T, 1), c.target, 512);
        if (c.T == 4096) { p.n = 6; for (int s = 0; s < 6; s++) { p.row_end[s] = std::min(4096, 700 * (s + 1)); p.after_pairs[s] = af_pairs_for_rows(p.row_end[s], 4096, 512); } p.row_end[5] = 4096; p.after_pairs[5] = 9; }   // uneven rows, the last one only at the end
        auto h = rnd16(std::max<size_t>(n, 1), 17 * rank + c.T);
        auto *in = up(h, rdma), *ref = dev<__nv_bfloat16>(h.size()), *buf = up(h, rdma), *snap = dev<__nv_bfloat16>(h.size());
        launch_rdma_allreduce_bf16_rs_ag(ch, in, ref, n, rdma, 128ull * c.D);
        CK(cudaStreamSynchronize(rdma));
        for (int s = 0; s < p.n; s++) CK(cudaEventRecord(ev[s], idle));   // an event the launcher forgets would let the probe run at once
        launch_rdma_allreduce_bf16_rs_ag(ch, buf, buf, n, rdma, 128ull * c.D, 0, nullptr, 0, nullptr, p.after_pairs, ev, p.n);
        for (int s = 0; s < p.n && c.T > 0; s++) {
            CK(cudaStreamWaitEvent(probe, ev[s], 0));
            const size_t o = size_t(p.row_begin(s)) * c.D, e = s + 1 == p.n ? n : size_t(p.row_end[s]) * c.D;
            CK(cudaMemcpyAsync(snap + o, buf + o, (e - o) * 2, cudaMemcpyDeviceToDevice, probe));
        }
        CK(cudaEventRecord(done, probe)); CK(cudaStreamWaitEvent(rdma, done, 0));
        auto r = down(ref, n, rdma), a = down(buf, n, rdma), b = down(snap, n, rdma);
        check(rank, "train T=" + std::to_string(c.T) + " D=" + std::to_string(c.D) + " +" + std::to_string(c.extra) + " stripes=" + std::to_string(p.n) + ": all-reduce", differ(r, a));
        if (c.T > 0) check(rank, "train T=" + std::to_string(c.T) + ": rows at their event", differ(r, b));
        for (auto* x : {in, ref, buf, snap}) CK(cudaFree(x));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
static void dsa_rank(int rank, int, RdmaMesh& mesh, cudaStream_t rdma) {
    const RdmaDevChannel& ch = mesh.dev();
    cudaStream_t score = mkstream(); cudaEvent_t ready = mkevent(), done = mkevent();
    const int topk = 2048;
    struct C { int rows; int64_t end; };
    std::vector<C> cases = {{1, 65536}, {2, 65537}, {255, 65600}, {512, 131071}, {513, 131072}, {1000, 131073}, {1024, 262144}, {1300, 262145}, {2600, 1048576}, {300, 1048577}, {700, 4194304}, {64, 4194305}};
    if (g_big) cases = {{16384, 131072}, {14336, 81920}};
    for (auto& c : cases) {
        // reference rows: increasing positions as the scorer writes them, the largest possible one, and -1 where a code is left for it
        std::vector<int32_t> want(size_t(c.rows) * topk); std::mt19937 g(c.rows + int(c.end));
        const bool sentinel = af_dsa_has_sentinel(c.end, af_dsa_high_bits(c.end));
        for (int r = 0; r < c.rows; r++) {
            for (int k = 0; k < topk; k++) want[size_t(r) * topk + k] = int32_t(g() % c.end);
            want[size_t(r) * topk + r % topk] = int32_t(c.end - 1); want[size_t(r) * topk + (r + 7) % topk] = 0;
            if (sentinel) want[size_t(r) * topk + (r + 9) % topk] = -1;
        }
        auto* all = up(want, rdma);
        for (int mode = 0; mode < 4; mode++) {                     // 0 upstream, 1 stream, 2 stream and pack, 3 the same with rounds of 512 rows, which take two messages
            auto* idx = dev<int32_t>(want.size()); CK(cudaMemsetAsync(idx, 0x77, want.size() * 4, score));
            std::vector<int> off, len; std::vector<DsaSpRound> rounds;
            build_dsa_sp_plan_tp2(c.rows, rank, mode == 3, off, len, rounds);
            for (size_t i = 0; i < rounds.size(); i++) {
                const DsaSpRound& rd = rounds[i];                  // the order of run_sparse_mqa_layer: score a round, then gather it
                if (rd.row_len[rank] > 0) CK(cudaMemcpyAsync(idx + size_t(rd.row_off[rank]) * topk, all + size_t(rd.row_off[rank]) * topk, size_t(rd.row_len[rank]) * topk * 4, cudaMemcpyDeviceToDevice, score));
                if (mode == 0) continue;
                CK(cudaEventRecord(ready, score)); CK(cudaStreamWaitEvent(rdma, ready, 0));
                if (mode == 1) launch_rdma_dsa_topk_allgather(ch, idx, topk, &rd, 1, false, rdma);
                else launch_af_dsa_topk_allgather_packed(ch, idx, topk, rd, c.end, rdma);
            }
            if (mode == 0) { CK(cudaEventRecord(ready, score)); CK(cudaStreamWaitEvent(rdma, ready, 0)); launch_rdma_dsa_topk_allgather(ch, idx, topk, rounds.data(), int(rounds.size()), false, rdma); }
            CK(cudaEventRecord(done, rdma)); CK(cudaStreamWaitEvent(score, done, 0));
            check(rank, "dsa rows=" + std::to_string(c.rows) + " end=" + std::to_string(c.end) + (mode == 0 ? " upstream" : mode == 1 ? " stream" : " pack " + std::to_string(16 + af_dsa_high_bits(c.end)) + " bits" + (mode == 3 ? ", 512-row rounds" : "")), differ(want, down(idx, want.size(), score)));
            CK(cudaFree(idx));
        }
        CK(cudaFree(all));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
static void gdp() {
    constexpr int NH = 20, CD = NH * 704, STRIDE = CD + 64;
    cudaStream_t s = mkstream();
    auto *cw = up(rnd16(CD * 4, 2, 0.3f), s), *A = up(rnd16(NH, 5, 0.3f), s), *dt = up(rnd16(NH, 6, 0.2f), s);
    const auto cs0 = rnd16(CD * 3, 3, 0.3f); std::vector<float> st0(size_t(NH) * 64 * 128); { std::mt19937 g(7); std::normal_distribution<float> d(0, 0.1f); for (auto& x : st0) x = d(g); }
    auto* cs = dev<__nv_bfloat16>(cs0.size()); auto* st = dev<float>(st0.size());
    std::vector<int> lens = {40, 255, 256, 257, 320, 700, 1000}; if (g_big) lens = {16384};
    for (int T : lens) {
        // 8 rows more: the upstream prep kernel loads the three rows before the second half of its last chunk even when T ends earlier
        auto *q = up(rnd16(size_t(T + 8) * STRIDE, T, 0.5f), s), *db = up(rnd16(size_t(T) * NH * 4, T + 1, 0.5f), s), *out = dev<__nv_bfloat16>(size_t(T) * NH * 64);
        std::vector<__nv_bfloat16> o[2], c[2]; std::vector<float> z[2];
        for (int on = 0; on < 2; on++) {
            CK(af_set(AfKnob::AF_GDP_PIPE2, on) ? cudaSuccess : cudaErrorInvalidValue);
            put(cs, cs0, s); put(st, st0, s);
            for (int rep = 0; rep < (g_big ? 1 : 2); rep++) launch_gdp_fused_conv_wy(q, STRIDE, cw, cs, db, A, dt, st, out, T, s, 0, 0, NH, -10.0f);   // twice: the state carries over, the slab is reused at once
            o[on] = down(out, size_t(T) * NH * 64, s); c[on] = down(cs, cs0.size(), s); z[on] = down(st, st0.size(), s);
        }
        check(0, "gdp T=" + std::to_string(T) + " output", differ(o[0], o[1])); check(0, "gdp T=" + std::to_string(T) + " states", differ(c[0], c[1]) + differ(z[0], z[1]));
        CK(cudaFree(q)); CK(cudaFree(db)); CK(cudaFree(out));
    }
    CK(af_set(AfKnob::AF_GDP_PIPE2, 0) ? cudaSuccess : cudaErrorInvalidValue);
}

// Relative L2 distance of a from b
template <class T> static double apart(const std::vector<T>& a, const std::vector<T>& b) {
    const auto f = [](T x) { if constexpr (sizeof(T) == 2) return double(__bfloat162float(x)); else return double(x); };
    double e = 0, r = 0; for (size_t i = 0; i < a.size(); i++) { const double x = f(a[i]), y = f(b[i]); e += (x - y) * (x - y); r += y * y; }
    return std::sqrt(e / std::max(r, 1e-30));
}
static void gdp_bf16(bool quick) {
    struct Var { const char* name; int v32, pipe2, macro, persist, split; };       // split: rows of the first of two calls
    struct Case { int heads, T; float bound; std::vector<Var> vars; };             // the most chunks per macro are 9 for 20 heads, 18 for 10 and 7 for 24
    const Var V32{"SCAN_V32", 1, 0, 0, 0, 0}, PIPE{"PIPE2", 0, 1, 0, 0, 0};
    const std::vector<Case> cases = {
        {20, 33, -20.0f, {V32, {"macro 1", 0, 0, 1, 0, 0}, {"split 16", 0, 0, 0, 0, 16}}},
        {20, 47, -20.0f, {{"macro 3", 0, 0, 3, 0, 0}, {"split 32", 0, 0, 0, 0, 32}}},
        {20, 129, -1e9f, {V32, {"macro 1", 0, 0, 1, 0, 0}, {"macro 4", 0, 0, 4, 0, 0}, {"macro 9", 0, 0, 9, 0, 0}, {"split 64", 0, 0, 0, 0, 64}}},
        {20, 513, -20.0f, {PIPE, {"PIPE2 SCAN_V32", 1, 1, 0, 0, 0}, {"persist", 0, 0, 0, 1, 0}, {"split 256", 0, 0, 0, 0, 256}}},
        {20, 700, -20.0f, {PIPE, {"PIPE2 macro 3", 0, 1, 3, 0, 0}, {"PIPE2 macro 9", 0, 1, 9, 0, 0}, {"macro 16", 0, 0, 16, 0, 0}}},
        {10, 33, -20.0f, {V32, {"macro 1", 0, 0, 1, 0, 0}}},
        {10, 303, -20.0f, {V32, {"macro 4", 0, 0, 4, 0, 0}, {"macro 16", 0, 0, 16, 0, 0}, {"split 144", 0, 0, 0, 0, 144}}},
        {24, 33, -20.0f, {V32, {"macro 1", 0, 0, 1, 0, 0}}},
        {24, 303, -20.0f, {V32, {"macro 3", 0, 0, 3, 0, 0}, {"macro 16", 0, 0, 16, 0, 0}, {"split 144", 0, 0, 0, 0, 144}}},
    };
    struct Res { std::vector<__nv_bfloat16> out, conv; std::vector<float> state; unsigned long long launches = 0; size_t stray = 0; };
    const auto knobs = [](int bf16, const Var& v) {
        CK(af_set(AfKnob::AF_GDP_SCAN_BF16, bf16) && af_set(AfKnob::AF_GDP_SCAN_V32, v.v32) && af_set(AfKnob::AF_GDP_PIPE2, v.pipe2) ? cudaSuccess : cudaErrorInvalidValue);
    };
    const Var alone{"alone", 0, 0, 0, 0, 0};
    cudaStream_t s = mkstream();
    for (const Case& c : cases) {
        if (quick && (c.heads != 20 || (c.T != 129 && c.T != 513))) continue;
        const int NH = c.heads, T = c.T, CD = NH * 704, STRIDE = CD + NH * 64; const size_t row = size_t(NH) * 64, n = T * row;   // and one row of guard bytes behind the output
        // From heads that forget within ten rows to heads that keep the state for tens of thousands
        std::vector<__nv_bfloat16> hA(NH, __float2bfloat16(0.0f)), hd(NH); for (int i = 0; i < NH; i++) hd[i] = __float2bfloat16(-1.0f - 0.45f * i);
        auto db0 = rnd16(size_t(T) * NH * 4, T + 1, 0.5f); for (auto& x : db0) x = __float2bfloat16(__bfloat162float(x) - 1.0f);
        const auto cs0 = rnd16(size_t(CD) * 3, 3, 0.3f); std::vector<float> st0(size_t(NH) * 64 * 128); { std::mt19937 g(7); std::normal_distribution<float> d(0, 0.1f); for (auto& x : st0) x = d(g); }
        auto *cw = up(rnd16(size_t(CD) * 4, 2, 0.3f), s), *A = up(hA, s), *dt = up(hd, s), *q = up(rnd16(size_t(T + 8) * STRIDE, T, 0.7f), s), *db = up(db0, s);
        auto *cs = dev<__nv_bfloat16>(cs0.size()), *out = dev<__nv_bfloat16>(n + row), *cv = dev<__nv_bfloat16>(size_t(T) * CD); auto* st = dev<float>(st0.size());
        const auto start = [&] { put(cs, cs0, s); put(st, st0, s); CK(cudaMemsetAsync(out, 0x55, (n + row) * 2, s)); if (gpuemu_schedule) gpuemu_schedule(); };
        const auto take = [&] { Res r; if (gpuemu_schedule) r.launches = gpuemu_schedule(); r.out = down(out, n, s); r.conv = down(cs, cs0.size(), s); r.state = down(st, st0.size(), s); for (auto x : down(out + n, row, s)) { uint16_t u; memcpy(&u, &x, 2); r.stray += u != 0x5555; } return r; };
        const auto run = [&](int bf16, const Var& v) {
            knobs(bf16, v); start();
            if (v.split) launch_gdp_fused_conv_wy(q, STRIDE, cw, cs, db, A, dt, st, out, v.split, s, v.macro, v.persist, NH, c.bound);
            const size_t o = v.split; launch_gdp_fused_conv_wy(q + o * STRIDE, STRIDE, cw, cs, db + o * NH * 4, A, dt, st, out + o * NH * 64, T - v.split, s, v.macro, v.persist, NH, c.bound);
            return take();
        };
        start(); launch_gdp_causal_conv1d_silu(q, STRIDE, cw, cs, nullptr, cv, T, CD, s); launch_gdp_householder3_recurrent(cv, db, A, dt, st, nullptr, out, T, s, NH, c.bound);
        const Res loop = take(), bf = run(1, alone);
        const std::string name = "bf16 heads=" + std::to_string(NH) + " T=" + std::to_string(T);
        const double eo = apart(bf.out, loop.out), ez = apart(bf.state, loop.state); char e[96]; std::snprintf(e, sizeof e, ": %.2e and %.2e", eo, ez);
        check(0, name + " output and state against the FP32 loop" + e, size_t(!(eo < 1e-2)) + size_t(!(ez < 1e-2)));
        check(0, name + " convolution history", differ(bf.conv, loop.conv)); check(0, name + " behind the last row", bf.stray);
        if (T < 200) { const Res f32 = run(0, alone); check(0, name + " is not what AF_GDP_SCAN_BF16=0 gives", differ(f32.out, bf.out) == 0 || (gpuemu_schedule && f32.launches == bf.launches)); }
        for (const Var& v : c.vars) {
            const Res x = run(1, v);
            check(0, name + " " + v.name, differ(x.out, bf.out) + differ(x.state, bf.state) + differ(x.conv, bf.conv) + x.stray);
            if (gpuemu_schedule && v.pipe2) check(0, name + " " + v.name + " prepares on another stream", x.launches == bf.launches);
        }
        for (auto* x : {cw, A, dt, q, db, cs, out, cv}) CK(cudaFree(x));
        CK(cudaFree(st));
    }
    knobs(0, alone);
}

// ---------------------------------------------------------------------------------------------------------------------
static LinearWeight fitq(FitqCode code, int N, int K, int seed, cudaStream_t s) {
    std::mt19937 g(seed); LinearWeight W; W.N = N; W.K = K; W.mode = WeightQuantMode::FITQ2; W.fitq_code = code; W.fitq_rot_out = 128;
    std::vector<uint32_t> st(size_t(N >> 4) * (K >> 4) * fitq_tile_words(code)), a(K >> 5), b(N >> 5); for (auto* v : {&st, &a, &b}) for (auto& x : *v) x = g();
    std::vector<float> r(N); for (int i = 0; i < N; i++) r[i] = 0.005f + 0.003f * (i % 7);
    W.data = up(st, s); W.fitq_s_row = up(r, s); W.fitq_sign_in = up(a, s); W.fitq_sign_out = up(b, s);
    auto* o = reinterpret_cast<uint4*>(dev<uint8_t>(size_t(N) * K)); launch_fitq_expand_optc_s8(W, o, s); W.fitq_optc_shadow = o; return W;
}
static void stripe() {
    constexpr int K = 768, N = 1024, H = 1536, R = 3;                             // N and H large enough for the 256x128 kernels of upstream
    cudaStream_t s = mkstream();
    auto ones = [&](int n, float v) { return up(std::vector<__nv_bfloat16>(n, __float2bfloat16(v)), s); };
    auto logits = [&](int seed) { return up(rnd16(R, seed), s); };
    auto *w1 = logits(1), *ret1 = logits(2), *w2 = logits(3), *ret2 = logits(4), *rd1 = logits(5), *rd2 = logits(6), *n1 = ones(K, 0.9f), *n2 = ones(K, 1.1f);
    std::vector<int> lens = {2048, 2303}; if (g_big) lens = {5000, 16384};
    for (FitqCode code : {FitqCode::FQ5, FitqCode::FQ6}) {
        LinearWeight Wm = fitq(code, N, K, 11, s), W1 = fitq(FitqCode::FQ5, H, K, 12, s), W2 = fitq(code, K, H, 13, s);
        for (int T : lens) {
            const size_t t = T; auto *u1 = up(rnd16(t * K, 21), s), *u2 = up(rnd16(t * K, 22), s), *u3 = up(rnd16(t * K, 23), s); const auto wide0 = rnd16(t * K * R, 24);
            auto *wide = dev<__nv_bfloat16>(t * K * R), *y = dev<__nv_bfloat16>(t * N), *o2 = dev<__nv_bfloat16>(t * K), *tile = dev<__nv_bfloat16>(t * K);
            const int split = T >= 3072 ? 1536 : 512; int m0 = 0, m1 = 0; uint32_t* aq; float *asc, *asum;
            launch_fitq_get_pf_a8_ptrs(s, 5632, split, aq, asc, asum, m0); launch_fitq_get_pf_a8_ptrs(s, 5632, T - split, aq, asc, asum, m1);   // passes of the engine's width
            std::vector<std::pair<std::string, std::vector<int>>> cuts = {{"upstream", {split, T}}};
            for (int target : {512, 1024}) { auto p = af_train_plan_tiles(T, split, m0, std::min(1024, split), m1, 1024, target, 512); cuts.push_back({"plan " + std::to_string(target), {p.row_end, p.row_end + p.n}}); }
            { std::mt19937 g(T); std::vector<int> c; for (int r = 0; r < T;) { r = std::min(T, r + (c.empty() ? 17 : 17 + int(g() % 900))); c.push_back(r); } cuts.push_back({"any", c}); }
            std::vector<std::vector<__nv_bfloat16>> ref;
            for (auto& [name, ends] : cuts) for (int what = 0; what < 2; what++) {     // 0: emit_wide_a8_and_mixer, 1: phase A of a dense block
                put(wide, wide0, s); CK(cudaMemsetAsync(y, 0x55, t * N * 2, s)); CK(cudaMemsetAsync(o2, 0x55, t * K * 2, s)); int r0 = 0;
                for (int e : ends) {
                    const size_t o = size_t(r0) * K; const int rows = e - r0; int mb = 0;
                    if (what == 0) {
                        launch_fitq_get_pf_a8_ptrs(s, K, rows, aq, asc, asum, mb); if (mb < rows) { std::printf("test case too large for one pass\n"); std::exit(3); }
                        for (int k = 0; k < rows; k += 1024) launch_fitq_wide_write_dual_read_rmsnorm_a8(wide + (o + size_t(k) * K) * R, u1 + o + size_t(k) * K, w1, ret1, u2 + o + size_t(k) * K, u3 + o + size_t(k) * K, w2, ret2, 0.9f, rd1, n1,
                            Wm.fitq_sign_in, aq + size_t(k) * (K >> 2), asc + size_t(k) * (K >> 7), code == FitqCode::FQ5 ? asum + k : nullptr, tile, rd2, n2, o2 + o + size_t(k) * K, std::min(1024, rows - k), K, R, 1e-5f, s);
                        launch_fitq_linear_prequant(aq, asc, code == FitqCode::FQ5 ? asum : nullptr, Wm, Wm.fitq_optc_shadow, y + size_t(r0) * N, rows, false, s);
                    } else launch_fitq_wide_write_read_rmsnorm_ffn_pair(wide + o * R, u1 + o, w1, ret1, 0.9f, rd1, n1, R, 1e-5f, W1, W2, o2 + o, rows, 16.0f, s, nullptr, 0, true);
                    r0 = e;
                }
                std::vector<std::vector<__nv_bfloat16>> got = {down(wide, t * K * R, s), down(o2, t * K, s)}; if (what == 0) got.push_back(down(y, t * N, s));
                if (ref.size() < 5 && name == "upstream") { for (auto& g : got) ref.push_back(std::move(g)); continue; }
                size_t bad = 0; for (size_t i = 0; i < got.size(); i++) bad += differ(ref[what * 3 + i], got[i]);
                check(0, "stripe T=" + std::to_string(T) + (code == FitqCode::FQ5 ? " 5 bit, " : " 6 bit, ") + (what ? "wide + dense FFN, " : "wide + mixer projection, ") + name + " (" + std::to_string(ends.size()) + " parts)", bad);
            }
            for (auto* x : {u1, u2, u3, wide, y, o2, tile}) CK(cudaFree(x));
        }
    }
}

int main(int argc, char** argv) {
    std::string w = argc > 1 ? argv[1] : "all"; const std::string how = argc > 2 ? argv[2] : ""; if (how == "big") g_big = true;
    if (w == "all") w.clear(); else if (w != "gdp" && w != "bf16" && w != "train" && w != "dsa" && w != "stripe") { std::printf("unknown section %s\n", w.c_str()); return 2; }
    if (w.empty() || w == "gdp") gdp();
    if (w.empty() || w == "gdp" || w == "bf16") gdp_bf16(how == "quick");
    if (w.empty() || w == "stripe") stripe();
    if (w.empty() || w == "train") run_ranks(2, train_rank);
    if (w.empty() || w == "dsa") run_ranks(2, dsa_rank);
    std::printf("\n=== %s (%d failures) ===\n", g_fail ? "FAILED" : "ALL PASSED", int(g_fail)); std::fflush(stdout);
    return g_fail ? 1 : 0;
}
