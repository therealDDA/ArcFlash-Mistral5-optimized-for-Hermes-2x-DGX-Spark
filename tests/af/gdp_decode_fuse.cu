// AF_GDP_DECODE_FUSE against the three launches it replaces, byte for byte: mixer output, recurrence output, convolution ring, state and the
// records of speculative rows. The int8 rows are compared through the output projection.
//   tools/gpuemu/run.sh -t tests/af/gdp_decode_fuse.cu -- [--quick] [--part=0/4]
//   --wrong-row, --wrong-ring: controls that change one input or history value on one side only. Both must fail.
//   --wo-pdl: compare serial fused GDP to AF_GDP_WO_PDL at the Flash WO shape, replaying both graphs.
//   --dense-pdl also keeps AF_DENSE_PDL active on both sides of that comparison.
#include "af_decode_dispatch.h"
#include "af_gdp_fuse.cuh"
#include "af_knobs.h"
#include "seq_test_util.h"

using namespace nc;
using namespace seqtest;
extern "C" __attribute__((weak)) unsigned long long gpuemu_schedule();

namespace {
constexpr int H = 20, CONV = H * 704, OUT = H * 64, GATE = CONV + OUT, LAYERS = 3, DB = H * 4;
bool wo_pdl = false, dense_pdl = false;
int output_width() { return wo_pdl ? 5632 : 256; }
constexpr float EPS = 1e-5f;
cudaStream_t s;
bool wrong_row = false, wrong_ring = false;
int part = 0, parts = 1, next_case = 0;

struct Lane { int rows, ring, tau, bank, buf; };
struct Shape { const char* name; std::vector<Lane> lanes; int spare; bool reversed; };       // spare: captured lanes beyond the active ones

struct Side {       // everything a step changes
    Buf<bf16> ring, attn, out, conv;
    Buf<float> anchor, replay;
    Buf<GdpRingLaneBatch> batch;
    Side(const std::vector<bf16>& r, const std::vector<float>& a, const std::vector<float>& p, size_t rows)
        : ring(r), attn(rows * OUT), out(rows * output_width()), conv(rows * CONV), anchor(a), replay(p), batch(1) {}
    size_t guards() const { return ring.guard() + attn.guard() + out.guard() + conv.guard() + anchor.guard() + replay.guard() + batch.guard(); }
};
template <class T> size_t differ(const Buf<T>& a, const Buf<T>& b) {
    const auto x = a.get(), y = b.get();
    size_t bad = 0;
    for (size_t i = 0; i < x.size(); ++i) bad += std::memcmp(&x[i], &y[i], sizeof(T)) != 0;
    return bad;
}
std::vector<float> rndf(size_t n, uint32_t seed, float sd) {
    std::mt19937 g(seed); std::normal_distribution<float> d(0.0f, sd);
    std::vector<float> v(n); for (auto& x : v) x = d(g); return v;
}

// The native graph needs one edge from the recurrent update to WO. The
// emulator deliberately represents a programmatic edge by an ordinary one.
bool wo_edge(cudaGraph_t graph, bool programmatic) {
    cudaGraphNode_t nodes[2]{};
    size_t n = 2, edges = 0;
    CK(cudaGraphGetNodes(graph, nodes, &n));
    if (n != 2) return false;
    for (auto node : nodes) {
        cudaGraphNode_t from{};
        cudaGraphEdgeData edge{};
        size_t count = 1;
        CK(cudaGraphNodeGetDependencies(node, &from, &edge, &count));
        if (count == 0) continue;
        const auto type = programmatic && !gpuemu_schedule ? cudaGraphDependencyTypeProgrammatic : cudaGraphDependencyTypeDefault;
        if (!from || count != 1 || edge.type != type) return false;
        ++edges;
    }
    return edges == 1;
}

void run(const Shape& sh, FitqCode code, bool signs, float sd, float bound) {
    const int N = output_width();
    if (next_case++ % parts != part) return;
    SequenceState st; st.n_gdp_layers = LAYERS; st.n_gdp_heads = H; st.conv_dim = CONV;
    const int active = static_cast<int>(sh.lanes.size()), captured = active + sh.spare;
    int rows = 0; for (const auto& l : sh.lanes) rows += l.rows;
    const size_t ring_n = size_t(SequenceState::GDP_RING_SLOTS) * LAYERS * st.conv_layer_elems(), ssm_n = size_t(LAYERS) * H * 64 * 128,
                 replay_n = 2 * st.ssm_replay_bank_floats();

    LinearWeight w{}; w.N = N; w.K = OUT; w.mode = WeightQuantMode::FITQ2; w.fitq_code = code; w.fitq_rot_out = 128;
    Buf<uint32_t> data(rnd32(w.data_bytes() / 4, 919)), in(rnd32(OUT / 32, 920)), so(rnd32(N / 32, 921));
    Buf<float> scale(std::vector<float>(N, 0.0006f));
    w.data = data.p; w.fitq_sign_in = signs ? in.p : nullptr; w.fitq_sign_out = so.p; w.fitq_s_row = scale.p;

    // Input rows end at the buffer, a second set replaces them between replays of the graph
    Buf<bf16> x(size_t(rows) * GATE), beta(size_t(rows) * DB), conv_w(rnd16(size_t(CONV) * 4, 31, 0.6f)), A(rnd16(H, 32, 0.4f, -1.5f)),
              dt(rnd16(H, 33, 0.3f, 0.1f)), norm(rnd16(OUT, 34, 0.1f, 1.0f));
    const auto ring0 = rnd16(ring_n * active, 41, 0.5f);
    const auto anchor0 = rndf(ssm_n * active, 42, 0.2f), replay0 = rndf(replay_n * active, 43, 0.1f);
    Side side[2] = {{ring0, anchor0, replay0, size_t(rows)}, {ring0, anchor0, replay0, size_t(rows)}};
    if (wrong_ring) { auto r = ring0; r[(size_t(sh.lanes[0].buf) * LAYERS + 1) * st.conv_layer_elems() + 7] = __float2bfloat16(3.0f); side[1].ring.put(r); }

    auto step = [&](Side& d, int layer) {
        if (launch_fitq_gdp_decode_fused(x.p, GATE, conv_w.p, beta.p, A.p, dt.p, norm.p, EPS, d.batch.p, captured, layer, H, CONV, d.attn.p, w, d.out.p, rows, s)) return true;
        launch_gdp_causal_conv1d_silu_lanes_dev(x.p, GATE, conv_w.p, d.batch.p, captured, layer, d.conv.p, CONV, s);
        launch_gdp_householder3_recurrent_lanes_dev(d.conv.p, beta.p, A.p, dt.p, d.batch.p, captured, layer, d.attn.p, s, H);
        launch_fitq_gdp_gated_rmsnorm_linear(d.attn.p, x.p + CONV, GATE, norm.p, H, 64, EPS, w, d.out.p, rows, s);
        return false;
    };
    cudaGraphExec_t ex[2][2];
    bool fused_ok = true;
    for (int f = 0; f < 2; ++f) {
        const bool use_fuse = wo_pdl || f;
        AfDecodeDispatch decode(wo_pdl);
        fused_ok &= af_set(AfKnob::AF_GDP_DECODE_FUSE, use_fuse);
        fused_ok &= af_set(AfKnob::AF_GDP_WO_PDL, wo_pdl && f);
        fused_ok &= af_set(AfKnob::AF_DENSE_PDL, dense_pdl);
        for (int layer = 1; layer <= 2; ++layer) {
            cudaGraph_t g; bool fused = false;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)); fused = step(side[f], layer); CK(cudaStreamEndCapture(s, &g));
            size_t nodes = 0; CK(cudaGraphGetNodes(g, nullptr, &nodes));
            fused_ok = fused_ok && fused == use_fuse && nodes == (use_fuse ? 2u : 4u);
            if (wo_pdl) fused_ok &= wo_edge(g, (f && code != FitqCode::FQ6) || (dense_pdl && rows <= 8));
            CK(cudaGraphInstantiate(&ex[f][layer - 1], g, 0)); CK(cudaGraphDestroy(g));
        }
    }
    size_t bad = !fused_ok, equal_inputs = 0;
    uint64_t before = 0;
    std::vector<int> order(active); for (int l = 0; l < active; ++l) order[l] = sh.reversed ? active - 1 - l : l;
    for (int rep = 0; rep < 3; ++rep) {
        auto xs = rnd16(x.n, 100 + rep, sd); auto bs = rnd16(beta.n, 200 + rep, 1.0f);
        for (int c = 0; c < 128; ++c) xs[c] = __float2bfloat16(0.0f);                       // one Q row and one gate head of zeros
        for (int c = 0; c < 64; ++c) xs[CONV + 64 + c] = __float2bfloat16(-90.0f);
        for (int f = 0; f < 2; ++f) {
            Side& d = side[f];
            GdpRingLaneBatch b{};
            std::memset(static_cast<void*>(&b), 0, sizeof b);
            b.num_lanes = active; b.n_gdp_layers = LAYERS; b.n_gdp_heads = H; b.conv_dim = CONV; b.decay_lower_bound = bound;
            int r0 = 0;
            for (int i = 0; i < active; ++i) {
                const int l = order[i]; const Lane& q = sh.lanes[l];
                b.row0[l] = r0; b.rows[l] = q.rows; r0 += q.rows;
                b.write_ring[l] = q.ring; b.pending_tau[l] = rep ? q.tau : 0; b.read_bank[l] = (q.bank + rep) & 1;
                b.committed_buf[l] = (q.buf + rep) % SequenceState::GDP_RING_SLOTS;
                b.conv_ring[l] = d.ring.p + l * ring_n; b.ssm_anchor[l] = d.anchor.p + l * ssm_n; b.ssm_replay[l] = d.replay.p + l * replay_n;
            }
            for (int l = active; l < captured; ++l) { b.rows[l] = 4; b.write_ring[l] = 1; }     // stale lanes of a canonical graph, null pointers
            d.batch.put({b});
            x.put(xs); beta.put(bs);
            if (wrong_row && f) { auto y = xs; y[size_t(rows - 1) * GATE + 200] = __float2bfloat16(1.5f); x.put(y); }
            for (int layer = 0; layer < 2; ++layer) {        // the output of the second one is compared, both change the state
                CK(cudaMemsetAsync(d.out.p, 0x5A, d.out.n * 2, s)); CK(cudaGraphLaunch(ex[f][layer], s)); CK(cudaStreamSynchronize(s));
            }
        }
        for (auto v : side[0].out.get()) bad += !std::isfinite(__bfloat162float(v));
        const uint64_t h = hash_of(side[0].out.get()); equal_inputs += h == before; before = h;
        bad += differ(side[0].out, side[1].out) + differ(side[0].attn, side[1].attn) + differ(side[0].ring, side[1].ring) +
               differ(side[0].anchor, side[1].anchor) + differ(side[0].replay, side[1].replay);
    }
    bad += equal_inputs + (hash_of(side[0].ring.get()) == hash_of(ring0)) + (hash_of(side[0].anchor.get()) == hash_of(anchor0));   // both really changed
    bad += side[0].guards() + side[1].guards() + x.guard() + beta.guard() + conv_w.guard() + norm.guard() + A.guard() + dt.guard();
    for (auto& e : ex) for (auto& g : e) CK(cudaGraphExecDestroy(g));
    const char* format = code == FitqCode::FQ5 ? " FQ5" : code == FitqCode::FQ3P5 ? " FQ3P5" : " FQ6";
    check(0, std::string("T=") + std::to_string(rows) + " " + sh.name + format + (signs ? "" : " no signs") + (wo_pdl ? " WO PDL" : ""), bad);
}

void refusals() {
    LinearWeight w{}; w.mode = WeightQuantMode::FITQ2; w.K = OUT; w.N = output_width(); w.fitq_rot_out = 128;
    auto call = [&](int lanes, int rows, int heads, int conv, const LinearWeight& m) {
        return launch_fitq_gdp_decode_fused(nullptr, GATE, nullptr, nullptr, nullptr, nullptr, nullptr, EPS, nullptr, lanes, 0, heads, conv, nullptr, m, nullptr, rows, s);
    };
    if (gpuemu_schedule) gpuemu_schedule();
    size_t bad = 0;
    af_set(AfKnob::AF_GDP_DECODE_FUSE, 0); bad += call(1, 1, H, CONV, w);
    af_set(AfKnob::AF_GDP_DECODE_FUSE, 1);
    auto b16 = w; b16.mode = WeightQuantMode::BF16;
    auto odd = w; odd.K = 19 * 64;
    bad += call(1, 0, H, CONV, w) + call(1, 33, H, CONV, w) + call(0, 1, H, CONV, w) + call(33, 32, H, CONV, w) + call(1, 1, H, CONV - 1, w) +
           call(1, 1, 19, 19 * 704, odd) + call(1, 1, H, CONV, odd) + call(1, 1, H, CONV, b16);
    if (gpuemu_schedule) { const auto a = gpuemu_schedule(), b = gpuemu_schedule(); bad += a != b; }
    check(0, "refused shapes launch nothing", bad);
}
} // namespace

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--wrong-row") wrong_row = quick = true;
        else if (a == "--wrong-ring") wrong_ring = quick = true;
        else if (a == "--quick") quick = true;
        else if (a == "--wo-pdl") wo_pdl = true;
        else if (a == "--dense-pdl") wo_pdl = dense_pdl = true;
        else if (std::sscanf(a.c_str(), "--part=%d/%d", &part, &parts) == 2 && parts > 0 && part >= 0 && part < parts) continue;
        else return 2;
    }
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    af_set(AfKnob::AF_FITQ_WS_LAZY, 1);
    uint32_t* q; float *f1, *f2, *f3; get_fitq_a8_buffers(s, q, f1, f2, f3);      // a capture may not allocate
    refusals();
    // rows, ring, pending rows, bank, buffer
    const Shape one{"one lane in place", {{1, 0, 0, 0, 0}}, 0, false}, two{"speculative lane", {{2, 1, 1, 0, 3}}, 0, false};
    const Shape four{"speculative lane", {{4, 1, 3, 1, 6}}, 0, false}, eight{"two lanes and two spare", {{5, 1, 2, 0, 7}, {3, 1, 1, 1, 2}}, 2, false};
    const Shape odd{"mixed lanes, reversed", {{7, 1, 6, 0, 1}, {1, 0, 0, 1, 5}, {4, 1, 0, 1, 4}, {1, 0, 0, 0, 0}}, 0, true};
    const Shape eight1{"prompt lane of one chunk", {{8, 0, 0, 0, 0}}, 0, false};
    const Shape sixteen{"four lanes", {{4, 1, 1, 0, 0}, {4, 1, 2, 1, 1}, {4, 1, 3, 0, 2}, {4, 1, 0, 1, 3}}, 4, false}, nine{"prompt lane beside a reply", {{13, 0, 0, 0, 6}, {3, 1, 2, 0, 0}}, 0, false};
    const Shape full{"eight lanes", std::vector<Lane>(8, {4, 1, 2, 0, 5}), 0, false}, prompt{"prompt lane", {{32, 0, 0, 0, 0}}, 0, false};
    const Shape many{"32 lanes", std::vector<Lane>(32, {1, 0, 0, 0, 0}), 0, false};
    if (wo_pdl) {
        const Shape seventeen{"four lanes plus one", {{5, 1, 2, 0, 3}, {4, 1, 0, 0, 2}, {4, 1, 0, 1, 3}, {4, 1, 3, 0, 5}}, 4, true};
        for (FitqCode code : {FitqCode::FQ5, FitqCode::FQ3P5}) {
            run(four, code, true, 0.6f, -20.0f);
            run(odd, code, true, 0.6f, -20.0f);
            if (quick) continue;
            run(one, code, false, 0.6f, -1e9f);
            run(eight, code, true, 1e-3f, -20.0f);
            run(sixteen, code, true, 0.6f, -20.0f);
            run(seventeen, code, true, 0.6f, -20.0f);
            run(full, code, true, 0.6f, -20.0f);
        }
        if (!quick) run(two, FitqCode::FQ6, true, 0.6f, -20.0f); // unsupported format stays on the ordinary path
        CK(cudaStreamDestroy(s));
        return finish();
    }
    run(one, FitqCode::FQ5, true, 0.6f, -1e9f);
    run(four, FitqCode::FQ5, true, 0.6f, -20.0f);
    if (!quick) {
        run(one, FitqCode::FQ6, true, 0.6f, -20.0f);
        run(two, FitqCode::FQ6, true, 0.6f, -20.0f); run(two, FitqCode::FQ5, false, 0.6f, -20.0f);
        run(four, FitqCode::FQ5, true, 40.0f, -20.0f); run(four, FitqCode::FQ5, true, 1e-3f, -20.0f);
        run(eight1, FitqCode::FQ5, true, 0.6f, -20.0f); run(eight, FitqCode::FQ5, true, 0.6f, -20.0f);
        run(odd, FitqCode::FQ5, true, 0.6f, -20.0f); run(nine, FitqCode::FQ5, true, 0.6f, -20.0f);
        run(sixteen, FitqCode::FQ5, true, 0.6f, -20.0f); run(sixteen, FitqCode::FQ6, true, 0.6f, -20.0f);
        run(full, FitqCode::FQ5, true, 0.6f, -20.0f); run(prompt, FitqCode::FQ5, true, 0.6f, -20.0f); run(many, FitqCode::FQ5, true, 0.6f, -20.0f);
    }
    CK(cudaStreamDestroy(s));
    return finish();
}
