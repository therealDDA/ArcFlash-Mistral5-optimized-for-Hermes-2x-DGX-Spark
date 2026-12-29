#pragma once
// AF_NODE_PRIO_TP2: which trunk graphs get node priorities on two ranks and which of their kernels go last, the two expert kernels of
// every MoE layer. Used by instantiate_fitq2_tp4_trunk_graph (src/engine.cu). tests/test_af_node_prio.cpp checks the table,
// tests/af/node_prio.cu checks the names against the kernels that launch_moe_fitq2_latent really puts into a graph.
#include <cstdlib>
#include <cstring>

namespace nc {

// Largest trunk graph in rows. Mode 1 stops at 16 rows, mode 2 at 32, the largest graph. env is NC_FITQ2_GRAPH_PRIO_MAX_T and can only lower it.
inline int af_node_prio_max_rows(int mode, const char* env) {
    const int most = mode >= 2 ? 32 : 16;
    if (env == nullptr) return most;
    const int v = std::atoi(env);
    return v < most ? v : most;
}

// Does this kernel compute W1 or W2 of the routed experts? Up to 16 rows there is one kernel for each (AF_MOE_COMBINE has its own W2). From 17 rows on the prefill kernels
// with 64 rows per block run, or those of AF_MOE_EPI_FAST and AF_MOE_M128 (src/af/moe_tiles.cu). The single kernel of AF_MOE_CHASE is not here:
// it needs 1024 expert slots, 32 rows have 320.
inline bool af_node_prio_expert(const char* name, int mode, int rows) {
    const auto has = [name](const char* part) { return std::strstr(name, part) != nullptr; };
    if (name == nullptr) return false;
    if (has("fitq_moe_w1_a8_imma_kernel") || has("fitq_moe_w2_a8_imma_kernel") ||
        has("af_moe_w2_combine_kernel")) return true;
    return mode >= 2 && rows > 16 &&
           (has("fitq_moe_w1_a8_imma_prefill_m64") || has("fitq_moe_w2_a8_imma_prefill_m64") || has("af_moe_w1_kernel") || has("af_moe_w2_og10_kernel"));
}

}  // namespace nc
