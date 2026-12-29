// The kernels of the MTP adapter against the host reference of include/af_mtp_adapter.h, and exactness of the identity they start from.
#include "af_mtp_adapter.h"
#include "af_mtp_kernels.h"
#include "seq_test_util.h"

using namespace nc;
using namespace seqtest;

static MtpAdapterWeights place(const AfMtpAdapter& a, const uint8_t* p) {
    const AfMtpAdapterLayout l = a.at();
    const auto bf = [&](size_t off) { return reinterpret_cast<const bf16*>(p + off); };
    return {true, a.dim, a.rank, a.depths, bf(l.A), bf(l.C), bf(l.B), reinterpret_cast<const float*>(p + l.b), bf(l.alpha), bf(l.beta), bf(l.g)};
}

int main() {
    constexpr int D = 5632, LANES = 16, DEPTHS = 4;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const auto h = rnd16(static_cast<size_t>(16) * D, 1, 2.0f), anc = rnd16(static_cast<size_t>(LANES) * D, 2, 2.0f);
    Buf<bf16> dh(h), danc(anc);
    for (int rank : {8, 128, 256}) for (bool identity : {true, false}) {
        AfMtpAdapter a = af_mtp_identity(D, rank, DEPTHS);
        const AfMtpAdapterLayout l = a.at();
        for (size_t i = 0; i < l.B / 2; ++i) a.u16(0)[i] = af_f32_to_bf16(nd(rng) / 75.0f);
        for (int i = 0; i < DEPTHS * rank; ++i) a.f32(l.b)[i] = nd(rng);
        if (!identity) {
            for (size_t i = 0; i < static_cast<size_t>(D) * rank; ++i) a.u16(l.B)[i] = af_f32_to_bf16(0.1f * nd(rng));
            for (size_t i = 0; i < static_cast<size_t>(D) * DEPTHS; ++i) {
                a.u16(l.alpha)[i] = af_f32_to_bf16(1.0f + 0.2f * nd(rng));
                a.u16(l.beta)[i] = af_f32_to_bf16(0.2f * nd(rng));
                a.u16(l.g)[i] = af_f32_to_bf16(1.0f + 0.2f * nd(rng));
            }
        }
        Buf<uint8_t> dw(a.payload);
        const MtpAdapterWeights w = place(a, dw.p);
        for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 11, 16}) {
            if (rank != 128 && rows != 1 && rows != 4 && rows != 16) continue;
            std::vector<DraftLaneDesc> desc(static_cast<size_t>(rows));
            for (int i = 0; i < rows; ++i) {
                desc[static_cast<size_t>(i)].logical_lane = (5 * i + 3) % LANES;    // compact rows of lanes in another order
                desc[static_cast<size_t>(i)].draft_depth = (i + rows) % 5;          // depth 4 uses the parameters of depth 3
            }
            Buf<DraftLaneDesc> dd(desc);
            Buf<float> z(static_cast<size_t>(rows) * 256);
            Buf<bf16> out(static_cast<size_t>(rows) * D);
            af_launch_mtp_adapter(dh, danc, LANES, w, dd, rows, z, out, nullptr);
            CK(cudaStreamSynchronize(nullptr));
            const auto got = out.get();
            size_t bad = 0;
            double err = 0, ref = 0, moved = 0;
            std::vector<uint16_t> want(D), hr(D), ar(D);
            for (int i = 0; i < rows; ++i) {
                for (int j = 0; j < D; ++j) {
                    hr[static_cast<size_t>(j)] = bits(h[static_cast<size_t>(i) * D + j]);
                    ar[static_cast<size_t>(j)] = bits(anc[static_cast<size_t>(desc[static_cast<size_t>(i)].logical_lane) * D + j]);
                }
                af_mtp_adapter_apply(a, desc[static_cast<size_t>(i)].draft_depth, hr.data(), ar.data(), want.data());
                for (int j = 0; j < D; ++j) {
                    const uint16_t g = bits(got[static_cast<size_t>(i) * D + j]), o = want[static_cast<size_t>(j)];
                    if (identity) { bad += g != hr[static_cast<size_t>(j)] && !(hr[static_cast<size_t>(j)] == 0x8000u && g == 0); continue; }
                    const double x = f32(g), y = f32(o);
                    err += (x - y) * (x - y);
                    ref += y * y;
                    moved += (y - f32(hr[static_cast<size_t>(j)])) * (y - f32(hr[static_cast<size_t>(j)]));
                    bad += std::fabs(x - y) > 0.01 * std::fabs(y) + 1e-3;
                }
            }
            char what[160];
            std::snprintf(what, sizeof(what), "rank %d, %d rows, %s", rank, rows, identity ? "identity is exact" : "reference");
            check(0, what, bad + dw.guard() + z.guard() + out.guard() + dd.guard());
            if (!identity) {
                std::printf("       relative L2 error %.2e, the adapter moves the state by %.2f\n", std::sqrt(err / ref), std::sqrt(moved / ref));
                check(0, "it changes the state and rounds well", !(std::sqrt(moved / ref) > 0.05 && std::sqrt(err / ref) < 0.003), true);
            }
        }
    }
    // Scatter by lane, and by depth and lane. Rows outside are dropped, other places stay as they are.
    for (int depths : {1, 5}) {
        std::vector<DraftLaneDesc> desc(6);
        const int lane[6] = {3, 0, 15, 16, -1, 7}, depth[6] = {0, 4, 2, 1, 1, 5};
        for (int i = 0; i < 6; ++i) { desc[static_cast<size_t>(i)].logical_lane = lane[i]; desc[static_cast<size_t>(i)].draft_depth = depth[i]; }
        Buf<DraftLaneDesc> dd(desc);
        Buf<bf16> out(static_cast<size_t>(depths) * LANES * D, 0);
        af_launch_mtp_scatter(dh, dd, 6, out, D, LANES, depths, nullptr);
        af_launch_mtp_scatter(dh, dd, 0, out, D, LANES, depths, nullptr);
        CK(cudaStreamSynchronize(nullptr));
        std::vector<uint16_t> want(static_cast<size_t>(depths) * LANES * D, 0);
        for (int i = 0; i < 6; ++i) {
            const int d = depths == 1 ? 0 : depth[i];
            if (lane[i] < 0 || lane[i] >= LANES || d >= depths) continue;
            for (int j = 0; j < D; ++j) want[(static_cast<size_t>(d) * LANES + lane[i]) * D + j] = bits(h[static_cast<size_t>(i) * D + j]);
        }
        const auto got = out.get();
        size_t bad = out.guard();
        for (size_t i = 0; i < want.size(); ++i) bad += bits(got[i]) != want[i];
        check(0, "scatter, " + std::to_string(depths) + " depths", bad);
    }
    check(0, "inputs untouched", dh.guard() + danc.guard());
    return finish();
}
