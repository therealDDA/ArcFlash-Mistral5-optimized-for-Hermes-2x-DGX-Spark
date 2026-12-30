// Decode-only FITQ copies. This translation unit adds two boot kernels.
// No changes to the native FQ5 or FQ3P5 device paths.
#include "nc_engine.h"
#include "af_fq3p5.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace nc {
namespace {

constexpr int warps = 4;

__global__ void encode_tiles(const uint32_t* src, uint32_t* dst) {
    __shared__ fq3p5::Tile tiles[warps];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int i = blockIdx.x * warps + warp;
    auto& tile = tiles[warp];
    for (int t = lane; t < 64; t += 32) tile.raw[t] = fq3p5::source(src + i * 40, t);
    __syncwarp();
    fq3p5::search(tile, lane);
    __syncwarp();
    if (lane < 28) dst[i * 28 + lane] = fq3p5::pack(tile, lane);
}

// One CTA per physical row. The s_row multiplier spans all K tiles,
// including all WHT-128 groups, with no second rotation or temporary buffer.
__global__ void fit_rows(const uint32_t* src, const float* scales, const uint32_t* dst, float* out, int k) {
    const int row = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int xy = 0, yy = 0;
    for (int col = threadIdx.x; col < k / 4; col += blockDim.x) {
        const int i = row / 16 * (k / 16) + col / 4;
        const int t = (row % 16) * 4 + col % 4;
        fq3p5::moments(fq3p5::source(src + i * 40, t), fq3p5::decode(dst + i * 28, t), xy, yy);
    }
    __shared__ int dots[warps], norms[warps];
    xy = __reduce_add_sync(0xffffffffu, xy);
    yy = __reduce_add_sync(0xffffffffu, yy);
    if (!lane) { dots[warp] = xy; norms[warp] = yy; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int dot = 0, norm = 0;
        for (int i = 0; i < warps; ++i) { dot += dots[i]; norm += norms[i]; }
        out[row] = fq3p5::fitted(scales[row], dot, norm);
    }
}

void encode(LinearWeight& w, uint8_t*& storage, cudaStream_t stream) {
    const int tiles = (w.N / 16) * (w.K / 16);
    auto* src = static_cast<const uint32_t*>(w.data);
    auto* dst = reinterpret_cast<uint32_t*>(storage);
    auto* scales = reinterpret_cast<float*>(dst + tiles * 28);
    encode_tiles<<<tiles / warps, 32 * warps, 0, stream>>>(src, dst);
    NC_CUDA_CHECK(cudaGetLastError());
    fit_rows<<<w.N, 32 * warps, 0, stream>>>(src, w.fitq_s_row, dst, scales, w.K);
    NC_CUDA_CHECK(cudaGetLastError());
    storage += af_fq3p5_bytes(w.N, w.K);
    w.data = dst;
    w.fitq_s_row = scales;
    w.fitq_code = FitqCode::FQ3P5;
    w.fitq_optc_shadow = nullptr;
    w.fitq_u8_shadow = nullptr;
    w.bf16_shadow = nullptr;
}

} // namespace

void NemoChonkEngine::af_prepare_fq3p5() {
    const int mode = af(AF_DECODE_FQ3P5_SHADOW);
    if (!mode || !tp_.active() || tp_.world() != 2 || !weights_.cfg.is_flash() ||
        weights_.lm_head.mode != WeightQuantMode::FITQ2) return;
    const int min_mats = static_cast<int>(af(AF_FQ3P5_MIN));
    const int max_mats = static_cast<int>(af(AF_FQ3P5_MAX));
    if (max_mats > 0 && min_mats > max_mats) {
        throw std::runtime_error("AF_FQ3P5_MIN exceeds AF_FQ3P5_MAX");
    }

    // Last optional copy, after all three AF_SHADOW_ORDER steps. Exchange
    // post-debt, post-reserve room so even different reserves cannot diverge.
    NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
    size_t available = 0, total = 0;
    if (device_.is_spark) available = af_mem_available();
    else NC_CUDA_CHECK(cudaMemGetInfo(&available, &total));
    double reserve = device_.is_spark ? 13.5 : 4.;
    if (device_.is_spark) {
        if (const char* s = std::getenv("NC_SPARK_MEM_RESERVE_GIB")) {
            const double g = std::atof(s);
            if (g >= 2 && g <= 64) reserve = g;
        }
    }
    AfOptcBudget room{af_optc_budget_.debt + uint64_t(reserve * (1ULL << 30))};
    if (!room.refresh(available, [this](int64_t a, int64_t& b) { return af_mem_exchange(a, b); }))
        throw std::runtime_error("FQ3P5 budget exchange failed");

    auto blocks = weights_.blocks;
    std::vector<LinearWeight*> selected;
    uint64_t bytes = 0, counts = 0;
    const auto need = [](const LinearWeight& w) -> uint64_t {
        if (w.mode != WeightQuantMode::FITQ2 || w.fitq_code != FitqCode::FQ5 ||
            !w.data || !w.fitq_s_row || !w.fitq_sign_in || !w.fitq_sign_out || w.fitq_rot_out != 128)
            return 0;
        return af_fq3p5_bytes(w.N, w.K);
    };
    bool valid = true;
    const auto pair = [&](int family, LinearWeight& a, LinearWeight& b) {
        if (mode == 1 && max_mats > 0 && static_cast<int>(selected.size()) + 2 > max_mats) return;
        const uint64_t x = need(a), y = need(b);
        if (!x || !y || bytes + x + y > uint64_t(room.shared)) {
            if (mode == 2) valid = false;
            return;
        }
        selected.push_back(&a);
        selected.push_back(&b);
        bytes += x + y;
        counts += 1ULL << (8 * family);
    };
    for (auto& b : blocks) if (b.spec.mixer == MixerType::GDP) pair(0, b.gdp.wqkv_gate, b.gdp.wo);
    for (auto& b : blocks) if (b.spec.ffn == FfnType::MOE) pair(1, b.moe.shared_w1, b.moe.shared_w2);
    for (auto& b : blocks) if (b.spec.ffn == FfnType::DENSE) pair(2, b.dense_ffn.w1, b.dense_ffn.w2);
    if (mode == 2) {
        for (auto& b : blocks) if (b.spec.mixer == MixerType::SPARSE_MQA) pair(3, b.smqa.wqkv, b.smqa.wo);
        for (auto& b : blocks) if (b.spec.ffn == FfnType::MOE) pair(4, b.moe.routed_down_proj, b.moe.routed_up_proj);
    }
    if (min_mats > 0 && static_cast<int>(selected.size()) < min_mats) {
        std::fprintf(stderr,
            "[af-mem] rank %d FQ3P5 requires at least %d matrices (AF_FQ3P5_MIN), only %zu fit "
            "(%llu bytes used of %lld bytes available after reserve %.2f GiB and debt %llu bytes)\n",
            tp_.rank(), min_mats, selected.size(), (unsigned long long)bytes, (long long)room.shared,
            reserve, (unsigned long long)af_optc_budget_.debt);
        valid = false;
    }

    int64_t peer = 0;
    if (!af_mem_exchange(valid ? int64_t(counts) : -1, peer) || !valid || peer != int64_t(counts))
        throw std::runtime_error(min_mats > 0
            ? "FQ3P5 admitted fewer matrices than AF_FQ3P5_MIN or eligible pairs differ across ranks"
            : "FQ3P5 copies do not fit or eligible pairs differ across ranks");
    void* slab = nullptr;
    if (bytes && cudaMalloc(&slab, bytes) != cudaSuccess) cudaGetLastError();
    const bool exchanged = af_mem_exchange(slab ? int64_t(bytes) : 0, peer);
    if (!exchanged || peer != int64_t(bytes) || (bytes && !slab)) {
        if (slab) NC_CUDA_CHECK(cudaFree(slab));
        if (!exchanged || mode == 2 || min_mats > 0 || (peer && peer != int64_t(bytes)))
            throw std::runtime_error("FQ3P5 allocation or budget agreement failed");
        std::printf("[af-mem] FQ3P5 allocation failed on a rank, both ranks keep FQ5.\n");
        return;
    }
    std::printf("[af-mem] rank %d FQ3P5 mode %d: %zu matrices, %llu bytes, %lld bytes available after reserve and debt\n",
                tp_.rank(), mode, selected.size(), (unsigned long long)bytes, (long long)room.shared);
    if (!bytes) return;
    weights_.device_allocs.push_back(slab);
    weights_.total_gpu_bytes += bytes;
    af_mem_shadows_.emplace_back("shadow_fq3p5", bytes);
    auto* cursor = static_cast<uint8_t*>(slab);
    for (auto* w : selected) encode(*w, cursor, main_stream_);
    NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
    af_decode_blocks_ = std::move(blocks);
    af_fq3p5_pairs_ = counts;
}

} // namespace nc
