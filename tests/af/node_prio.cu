// AF_NODE_PRIO_TP2: does af_node_prio_expert() find one W1 and one W2 kernel and nothing else in what launch_moe_fitq2_latent puts into a graph? The graphs are
// captured and never launched. One layer, all row counts of a decode graph, with every knob that picks another expert kernel.
//   tools/gpuemu/run.sh -t tests/af/node_prio.cu
//   make TARGET=spark build/af/node_prio && build/af/node_prio
#include "nc_kernels.cuh"
#include "af_knobs.h"
#include "af_node_prio.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace nc;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(3); } } while (0)

template <class T> static T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }

int main() {
    constexpr int L = 1536, H = 3584, E = 512, MAX_T = 32, S = MAX_T * 10;      // this model on two ranks: each has all experts and half of their hidden rows
    int checks = 0, fails = 0;
    const auto check = [&](const std::string& n, bool ok) { checks++; fails += !ok; std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", n.c_str()); };
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    MoeRoutedWeights w{};                                                        // addresses only
    w.is_fitq2 = true; w.num_experts = E; w.hidden_dim = H; w.latent_dim = L;
    auto* u = dev<uint32_t>(1024); auto* f = dev<float>(1024);
    w.fitq_w1_streams = w.fitq_w2_streams = w.fitq_w1_sign_in = w.fitq_w1_sign_out = w.fitq_w2_sign_in = w.fitq_w2_sign_out = u;
    w.fitq_w1_srow = w.fitq_w2_srow = f;
    auto *x = dev<__nv_bfloat16>(size_t(MAX_T) * L), *inter = dev<__nv_bfloat16>(size_t(S) * H), *out = dev<__nv_bfloat16>(size_t(MAX_T) * L), *xg = dev<__nv_bfloat16>(size_t(S) * 2), *og = dev<__nv_bfloat16>(size_t(S) * L);
    auto *ids = dev<int32_t>(S), *gidx = dev<int32_t>(S); auto *wts = dev<float>(S), *gwt = dev<float>(S), *acc = dev<float>(size_t(MAX_T) * L);
    set_fitq_moe_m64(true); set_fitq_moe_og10(true); set_fitq_moe_m64_l2_mode(1);      // what the engine sets on two ranks
    bind_fitq_workspace(s);                                                      // no allocations inside a capture

    struct K { const char* name; int m128, w1, w2, epi, bound, chase; };
    const auto count = [&](int T, int mode, int* w1, int* w2, int* marked, std::string* names) {
        cudaGraph_t g; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        launch_moe_fitq2_latent(x, ids, wts, w, inter, acc, out, T, 16.0f, s, xg, og, gidx, gwt);
        CK(cudaStreamEndCapture(s, &g));
        size_t n = 0; CK(cudaGraphGetNodes(g, nullptr, &n)); std::vector<cudaGraphNode_t> nodes(n); CK(cudaGraphGetNodes(g, nodes.data(), &n));
        *w1 = *w2 = *marked = 0; names->clear();
        for (auto nd : nodes) {
            cudaGraphNodeType t{}; CK(cudaGraphNodeGetType(nd, &t)); if (t != cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeParams p{}; CK(cudaGraphKernelNodeGetParams(nd, &p));
            const char* nm = nullptr; CK(cudaFuncGetName(&nm, p.func));
            if (!af_node_prio_expert(nm, mode, T)) continue;
            ++*marked; *w1 += std::strstr(nm, "moe_w1") != nullptr; *w2 += std::strstr(nm, "moe_w2") != nullptr; *names += std::string(" ") + nm;
        }
        CK(cudaGraphDestroy(g));
    };
    for (const K& k : std::vector<K>{{"defaults", 0, 0, 0, 0, 0, 0}, {"epi", 0, 0, 0, 1, 0, 0}, {"bound", 0, 0, 0, 0, 1, 0}, {"m128=1", 1, 0, 0, 0, 0, 0}, {"m128=2", 2, 0, 0, 0, 0, 0},
                                    {"m128=2 w2=1 epi bound", 2, 2, 1, 1, 1, 0}, {"m128=2 chase", 2, 0, 0, 0, 0, 8}}) {     // chase needs more rows, so it must not change these graphs
        af_set(AfKnob::AF_MOE_M128, k.m128); af_set(AfKnob::AF_MOE_M128_W1, k.w1); af_set(AfKnob::AF_MOE_M128_W2, k.w2); af_set(AfKnob::AF_MOE_M128_MIN_T, 17);
        af_set(AfKnob::AF_MOE_EPI_FAST, k.epi); af_set(AfKnob::AF_MOE_CHUNK_BOUND, k.bound); af_set(AfKnob::AF_MOE_CHASE, k.chase);
        for (int T = 9; T <= MAX_T; T++) for (int mode : {1, 2}) {
            int a, b, all; std::string names; count(T, mode, &a, &b, &all, &names);
            const int want = T <= 16 || mode == 2 ? 1 : 0;
            const bool ok = a == want && b == want && all == 2 * want;      // the engine gives up on priorities when it finds more or fewer
            if (!ok || T == 16 || T == 17) check(std::string(k.name) + " rows=" + std::to_string(T) + " mode=" + std::to_string(mode) + ": W1 " + std::to_string(a) + ", W2 " + std::to_string(b) + ", marked " + std::to_string(all) + names, ok);
            else checks++;
        }
    }
    std::printf("node_prio: %d checks, %d failed\n", checks, fails);
    return fails ? 1 : 0;
}
