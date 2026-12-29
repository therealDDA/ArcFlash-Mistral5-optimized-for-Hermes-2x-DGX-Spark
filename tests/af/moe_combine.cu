// AF_MOE_COMBINE against AF_MOE_W2_NOATOMIC, bit for bit, through launch_moe_fitq2_latent, and the kernels that each setting puts into a graph.
//   tools/gpuemu/run.sh -t tests/af/moe_combine.cu -- [--rows | --split | --wide]      (no argument: everything but --wide)
#include "af_decode_dispatch.h"
#include "af_knobs.h"
#include "af_moe.cuh"
#include "af_node_prio.h"
#include "af_strict_sums.cuh"
#include "seq_test_util.h"

using namespace nc;
using namespace seqtest;
namespace {
constexpr int K = 10;
cudaStream_t stream;
void set(AfKnob k, int v) { if (!af_set(k, v)) std::exit(2); }
void sync() { CK(cudaStreamSynchronize(nullptr)); CK(cudaStreamSynchronize(stream)); }
enum Mode { OFF, SLOTS, COMBINE };
void mode(Mode m) { set(AfKnob::AF_MOE_W2_NOATOMIC, m == SLOTS); set(AfKnob::AF_MOE_COMBINE, m == COMBINE); }
enum Routes { MIXED, HOT, HOLES, NONE };

struct Rig {
    int H, L, E;
    MoeRoutedWeights w{};
    Buf<uint32_t> w1, w2, in1, out1, in2, out2;
    Buf<float> scale1, scale2;
    Rig(int h, int l, int e) : H(h), L(l), E(e),
        w1(rnd32(size_t(e) * (h / 16) * (l / 16) * 28, 3)), w2(rnd32(size_t(e) * (h / 16) * (l / 16) * 28, 5)), in1(rnd32(l / 32, 7)),
        out1(rnd32(e * h / 32, 11)), in2(rnd32(e * h / 32, 13)), out2(rnd32(e * l / 32, 17)), scale1(size_t(e) * h), scale2(size_t(e) * l) {
        std::mt19937 g(23); std::uniform_real_distribution<float> d(.004f, .012f);
        std::vector<float> a(scale1.n), b(scale2.n);
        for (auto& v : a) v = d(g);
        for (auto& v : b) v = d(g);
        scale1.put(a); scale2.put(b);
        w.is_fitq2 = true; w.num_experts = e; w.hidden_dim = h; w.latent_dim = l;
        w.fitq_w1_streams = w1.p; w.fitq_w1_srow = scale1.p; w.fitq_w1_sign_in = in1.p; w.fitq_w1_sign_out = out1.p;
        w.fitq_w2_streams = w2.p; w.fitq_w2_srow = scale2.p; w.fitq_w2_sign_in = in2.p; w.fitq_w2_sign_out = out2.p;
    }
};

struct Out { std::vector<float> acc; std::vector<bf16> y; };
struct Case {
    const Rig& r; int T; bool f32;
    Buf<bf16> x, inter, y; Buf<int32_t> ids, gidx; Buf<float> wt, gwt, acc;
    Case(const Rig& rig, int t, Routes kind, bool skip) : r(rig), T(t), f32(skip), x(size_t(t) * rig.L), inter(size_t(t) * K * rig.H), y(size_t(t) * rig.L),
        ids(t * K), gidx(t * K), wt(t * K), gwt(t * K), acc(size_t(t) * rig.L) {
        auto in = rnd16(size_t(t) * rig.L, 19 + t);
        if (t > 2) in[size_t(2) * rig.L + 5] = f32bits(0x7fc0);                // upstream quantizes a NaN to 0
        x.put(in);
        std::mt19937 g(31 * t + kind);
        std::vector<int32_t> id(t * K); std::vector<float> we(t * K);
        std::vector<int> pool(rig.E); for (int i = 0; i < rig.E; ++i) pool[i] = i;
        for (int row = 0; row < t; ++row) {
            std::shuffle(pool.begin(), pool.end(), g);                         // ten different experts per row
            for (int k = 0; k < K; ++k) {
                id[row * K + k] = pool[k];
                we[row * K + k] = float(1 + g() % 97) / 256.f;
                if (kind == HOLES && (row == 0 || (row * K + k) % 7 == 3)) id[row * K + k] = (k & 1) ? rig.E : -1;
                if (kind == NONE) id[row * K + k] = -1;
            }
            if (kind == HOT) { auto* p = &id[row * K]; if (std::find(p, p + K, 0) == p + K) p[row % K] = 0; }     // more than 8 rows of one expert
        }
        ids.put(id); wt.put(we); sync();
    }
    static bf16 f32bits(uint16_t u) { bf16 b; std::memcpy(static_cast<void*>(&b), &u, 2); return b; }
    void enqueue() {
        CK(cudaMemsetAsync(acc.p, 0xff, acc.n * 4, stream));
        CK(cudaMemsetAsync(y.p, 0xff, y.n * 2, stream));
        launch_moe_fitq2_latent(x, ids, wt, r.w, inter, acc, y, T, 4.f, stream, nullptr, nullptr, gidx, gwt, f32);
    }
    Out read() { sync(); return {acc.get(), y.get()}; }
    size_t guards() const { return x.guard() + inter.guard() + y.guard() + ids.guard() + gidx.guard() + wt.guard() + gwt.guard() + acc.guard(); }
    cudaGraph_t capture() {
        cudaGraph_t g{};
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)); enqueue(); CK(cudaStreamEndCapture(stream, &g));
        return g;
    }
};
template <class T> size_t differ(const std::vector<T>& a, const std::vector<T>& b) {
    size_t n = a.size() != b.size();
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}
template <class T> size_t written(const std::vector<T>& v) { size_t n = 0; const std::vector<uint8_t> ff(sizeof(T), 0xff); for (auto& e : v) n += std::memcmp(&e, ff.data(), sizeof(T)) != 0; return n; }

std::vector<std::string> kernels(cudaGraph_t g) {
    size_t n = 0; CK(cudaGraphGetNodes(g, nullptr, &n)); std::vector<cudaGraphNode_t> nodes(n); CK(cudaGraphGetNodes(g, nodes.data(), &n));
    std::vector<std::string> names;
    for (auto nd : nodes) {
        cudaGraphNodeType t{}; CK(cudaGraphNodeGetType(nd, &t)); if (t != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams p{}; CK(cudaGraphKernelNodeGetParams(nd, &p));
        const char* nm = nullptr; CK(cudaFuncGetName(&nm, p.func)); names.push_back(nm);
    }
    return names;
}
bool uses(const std::vector<std::string>& v, const char* part) { for (auto& s : v) if (s.find(part) != std::string::npos) return true; return false; }

void same(const Rig& r, int T, Routes kind, bool f32) {
    static const char* names[] = {"mixed", "hot", "holes", "none"};
    Case c(r, T, kind, f32);
    mode(SLOTS); c.enqueue(); const Out ref = c.read();
    mode(COMBINE); c.enqueue(); const Out got = c.read();
    size_t bad = 0;
    bad += f32 ? differ(ref.acc, got.acc) + written(got.y) : differ(ref.y, got.y) + written(got.acc);
    if (kind == NONE) { for (float v : got.acc) bad += f32 && v != 0.f; for (bf16 v : got.y) bad += !f32 && (bits(v) & 0x7fff) != 0; }
    else { size_t nz = 0; for (float v : got.acc) nz += v != 0.f; for (bf16 v : got.y) nz += (bits(v) & 0x7fff) != 0; bad += nz < r.L / 2u; }
    // a replayed graph, with the counters and the workspace as the last launch of another shape left them
    cudaGraph_t g = c.capture(); cudaGraphExec_t e{}; CK(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
    for (int i = 0; i < 3; ++i) { CK(cudaGraphLaunch(e, stream)); const Out again = c.read(); bad += differ(got.acc, again.acc) + differ(got.y, again.y); }
    CK(cudaGraphExecDestroy(e)); CK(cudaGraphDestroy(g));
    check(0, "T=" + std::to_string(T) + " H=" + std::to_string(r.H) + " L=" + std::to_string(r.L) + " " + names[kind] + (f32 ? " f32" : " bf16"), bad + c.guards());
}

// Launches per call: {off, slots, combine}. A prompt row block and AF_STRICT_SUMS must never see the knob.
void launches(const Rig& r, int T, bool f32) {
    Case c(r, T, MIXED, f32);
    size_t n[3];
    for (Mode m : {OFF, SLOTS, COMBINE}) {
        mode(m); cudaGraph_t g = c.capture(); const auto v = kernels(g); CK(cudaGraphDestroy(g)); n[m] = v.size();
        int w1 = 0, w2 = 0; for (auto& s : v) if (af_node_prio_expert(s.c_str(), 1, T)) { w1 += s.find("moe_w1") != std::string::npos; w2 += s.find("moe_w2") != std::string::npos; }
        check(0, "T=" + std::to_string(T) + " mode " + std::to_string(m) + ": " + std::to_string(v.size()) + " kernels", (w1 != 1) + (w2 != 1) + (uses(v, "combine") != (m == COMBINE)));
    }
    check(0, "launches saved: " + std::to_string(n[OFF] - n[COMBINE]) + " against off, " + std::to_string(n[SLOTS] - n[COMBINE]) + " against slots", (n[COMBINE] != 3) + (n[OFF] != (f32 ? 4u : 5u)) + (n[SLOTS] != (f32 ? 5u : 6u)));
}
void unscoped(const Rig& r, int T, const char* what) {
    Case c(r, T, MIXED, false);
    mode(OFF); cudaGraph_t a = c.capture(); mode(COMBINE); cudaGraph_t b = c.capture();
    check(0, std::string("knob has no effect: ") + what, kernels(a) != kernels(b));
    CK(cudaGraphDestroy(a)); CK(cudaGraphDestroy(b));
}
} // namespace

int main(int argc, char** argv) {
    const std::string part = argc > 1 ? argv[1] : "";
    const bool rows = part.empty() || part == "--rows", split_k = part.empty() || part == "--split", wide = part == "--wide";
    if (argc > 2 || !(rows || split_k || wide) || af(AF_MOE_COMBINE)) return 2; // off by default
    set(AfKnob::AF_FITQ_WS_LAZY, 1);
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bind_fitq_workspace(stream);                                               // no allocations inside a capture
    if (rows) {
        Rig small(256, 128, 24);
        unscoped(small, 4, "outside a decode graph");
        AfDecodeDispatch decode(true);
        unscoped(small, 17, "17 rows");
        set(AfKnob::AF_STRICT_SUMS, 1); af_strict_prepare(stream, 128); unscoped(small, 4, "AF_STRICT_SUMS"); set(AfKnob::AF_STRICT_SUMS, 0);
        for (bool f32 : {true, false}) for (int T : {1, 4, 16}) launches(small, T, f32);
        for (int T = 1; T <= 16; ++T) for (Routes k : {MIXED, HOT, HOLES}) same(small, T, k, (T + k) & 1);
        for (bool f32 : {true, false}) { same(small, 3, NONE, f32); same(small, 16, NONE, f32); }
    }
    AfDecodeDispatch decode(true);
    if (split_k) {
        Rig split(2048, 256, 12);                                              // two K splits through 6 rows
        for (int T : {1, 5, 6, 7}) for (Routes k : {HOT, HOLES}) same(split, T, k, T & 1);
        same(split, 4, NONE, false);
    }
    if (wide) {                                                                // the narrowest and a common width of a rank
        Rig a(896, 1536, 16), b(3584, 1536, 12);
        same(a, 16, HOT, true); same(a, 8, MIXED, false);
        same(b, 4, MIXED, true); same(b, 6, HOLES, false); same(b, 13, HOT, true);
    }
    CK(cudaStreamDestroy(stream));
    return finish();
}
