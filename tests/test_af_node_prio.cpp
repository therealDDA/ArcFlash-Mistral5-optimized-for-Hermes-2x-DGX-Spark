// Host test of include/af_node_prio.h. The names are the ones of the compiled kernels, tests/af/node_prio.cu checks them against the launcher.
#include "af_node_prio.h"

#include <cstdio>
#include <initializer_list>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace nc;
    CHECK(af_node_prio_max_rows(1, nullptr) == 16 && af_node_prio_max_rows(2, nullptr) == 32);
    CHECK(af_node_prio_max_rows(1, "12") == 12 && af_node_prio_max_rows(2, "12") == 12);     // the variable lowers the limit of both modes
    CHECK(af_node_prio_max_rows(1, "24") == 16 && af_node_prio_max_rows(2, "24") == 24);
    CHECK(af_node_prio_max_rows(1, "64") == 16 && af_node_prio_max_rows(2, "64") == 32);     // and never raises it
    CHECK(af_node_prio_max_rows(2, "0") == 0);

    const char* small[] = {"_ZN2nc12_GLOBAL__N_126fitq_moe_w1_a8_imma_kernelILi1EEEvPKhPKj", "_ZN2nc12_GLOBAL__N_126fitq_moe_w2_a8_imma_kernelILi1EEEvPKhPKj",
                           "_ZN2nc12_GLOBAL__N_124af_moe_w2_combine_kernelILb1EEEvNS_12AfMoeCombineE"};
    const char* large[] = {"_ZN2nc12_GLOBAL__N_146fitq_moe_w1_a8_imma_prefill_m64_1x8_ldsm_kernelILb1EEEvPKh", "_ZN2nc12_GLOBAL__N_151fitq_moe_w2_a8_imma_prefill_m64_og10_1x8_ldsm_kernelEPKh",
                           "_ZN2nc12_GLOBAL__N_116af_moe_w1_kernelINS0_4TileILi64ELi128EEEEEvPKh", "_ZN2nc12_GLOBAL__N_121af_moe_w2_og10_kernelINS0_4TileILi128ELi256EEEEEvPKh"};
    const char* other[] = {"_ZN2nc12_GLOBAL__N_130fitq_rot_quant_a8_decode_kernelEv", "_ZN2nc12_GLOBAL__N_132fitq_moe_reduce_og10_bf16_kernelEv", "_ZN2nc12_GLOBAL__N_119af_moe_chase_kernelIvEEvv",
                           "_ZN2nc12_GLOBAL__N_133fitq_moe_scatter_group_inv_kernelEv", "_ZN2nc12_GLOBAL__N_120fitq_moe_hist_kernelEPKiPii",
                           "_ZN2nc12_GLOBAL__N_126af_moe_prep_combine_kernelENS_12AfMoeCombineE", "", nullptr};
    for (int mode : {0, 1, 2}) for (int rows : {1, 9, 16, 17, 24, 32}) {
        for (const char* n : small) CHECK(af_node_prio_expert(n, mode, rows));
        for (const char* n : large) CHECK(af_node_prio_expert(n, mode, rows) == (mode == 2 && rows > 16));
        for (const char* n : other) CHECK(!af_node_prio_expert(n, mode, rows));
    }
    std::printf(fails ? "af node prio: %d failures\n" : "af node prio: ok\n", fails);
    return fails ? 1 : 0;
}
