// Work buffer layouts (AF_VISION_COMPACT, AF_VISION_ARENA_ALIAS) and layer streaming (AF_VISION_RESIDENCY) of the vision tower, on the
// real encoder with a small random tower. Every variant must give the bits of the upstream path.
// Emulator: tools/gpuemu/run.sh -t tests/af/vision_mem.cu
// Run it with EMU_ORDER=1 (finds a missing wait between the copy stream and the encoder) and again with EMU_STREAMS=async: by default a copy is
// done when the call returns, so a staging buffer that is filled again too early cannot show up.

#include "af_knobs.h"
#include "af_vision_plan.h"
#include "af_vision_stream.h"
#include "nc_vision.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace nc;

namespace {

int g_bad = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what);
    g_bad += !ok;
}

constexpr int      LAYERS = 5, TEXT = 512, SPLIT = 96;
constexpr uint64_t STAGE  = 96 * 1024 + 64;  // smaller than most matrices, not a multiple of a row

struct Tower {
    VisionWeights w;                                   // all layers resident
    std::vector<std::vector<AfVisionPiece>> pieces;    // the same layers in the file, fd not set
    std::string path;
    off_t size = 0;
};

__nv_bfloat16* upload(const std::vector<__nv_bfloat16>& v) {
    void* p = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&p, v.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
    return static_cast<__nv_bfloat16*>(p);
}

LinearWeight matrix(const std::vector<__nv_bfloat16>& v, int N, int K) {
    LinearWeight w;
    w.N = N; w.K = K; w.mode = WeightQuantMode::BF16;
    w.data = upload(v);
    return w;
}

Tower make_tower(const char* path) {
    Tower t;
    t.path = path;
    auto& c = t.w.cfg;
    c.hidden_size = 256; c.intermediate_size = 512; c.num_layers = LAYERS; c.num_heads = 2; c.head_dim = 128; c.text_hidden_size = TEXT;
    c.af_mlp_split = SPLIT;
    const int D = c.hidden_size, F = c.intermediate_size, m2 = c.spatial_merge_size * c.spatial_merge_size;
    std::mt19937 rng(11);
    const auto fill = [&](size_t n, float mean, float dev) {
        std::normal_distribution<float> d(mean, dev);
        std::vector<__nv_bfloat16> v(n);
        for (auto& x : v) x = __float2bfloat16(d(rng));
        return v;
    };
    const auto mat = [&](int N, int K) { return fill(static_cast<size_t>(N) * static_cast<size_t>(K), 0.0f, 1.0f / std::sqrt(static_cast<float>(K))); };
    t.w.patch_conv    = matrix(mat(D, 588), D, 588);
    t.w.ln_pre        = upload(fill(static_cast<size_t>(D), 1.0f, 0.1f));
    t.w.pre_mm_norm   = upload(fill(static_cast<size_t>(D), 1.0f, 0.1f));
    t.w.patch_merger  = matrix(mat(D, D * m2), D, D * m2);
    t.w.adapter_w_in  = matrix(mat(TEXT, D), TEXT, D);
    t.w.adapter_w_out = matrix(mat(TEXT, TEXT), TEXT, TEXT);

    FILE* f = std::fopen(path, "wb");
    if (f == nullptr) { std::perror(path); std::exit(2); }
    const auto put = [&](std::vector<AfVisionPiece>& out, const std::vector<__nv_bfloat16>& v, uint64_t dst) {
        const char gap[37] = {};                       // tensors of a checkpoint are not aligned to pages
        std::fwrite(gap, 1, sizeof gap, f);
        out.push_back({-1, static_cast<uint64_t>(std::ftell(f)), v.size() * 2, dst});
        std::fwrite(v.data(), 2, v.size(), f);
    };
    const auto     at = AfVisionLayerLayout::of(D, F);
    const uint64_t DD = static_cast<uint64_t>(D) * static_cast<uint64_t>(D) * 2, FD = static_cast<uint64_t>(F) * static_cast<uint64_t>(D) * 2;
    for (int i = 0; i < LAYERS; ++i) {
        auto& out = t.pieces.emplace_back();
        auto& l   = t.w.layers.emplace_back();
        std::vector<__nv_bfloat16> q, w;
        for (uint64_t k = 0; k < 3; ++k) {
            const auto v = mat(D, D);
            put(out, v, at.wqkv + k * DD);
            q.insert(q.end(), v.begin(), v.end());
        }
        const auto wo = mat(D, D), w2 = mat(D, F), n1 = fill(static_cast<size_t>(D), 1.0f, 0.1f), n2 = fill(static_cast<size_t>(D), 1.0f, 0.1f);
        put(out, wo, at.wo);
        for (uint64_t k = 0; k < 2; ++k) {
            const auto v = mat(F, D);
            put(out, v, at.w13 + k * FD);
            w.insert(w.end(), v.begin(), v.end());
        }
        put(out, w2, at.w2);
        put(out, n1, at.attn_norm);
        put(out, n2, at.ffn_norm);
        l.wqkv = matrix(q, 3 * D, D);
        l.wo   = matrix(wo, D, D);
        l.w13  = matrix(w, 2 * F, D);
        l.w2   = matrix(w2, D, F);
        l.attn_norm = upload(n1);
        l.ffn_norm  = upload(n2);
    }
    t.size = std::ftell(f);
    std::fclose(f);
    t.w.loaded = true;
    return t;
}

// The tower with its layers in the file
struct Streamed {
    VisionWeights w;
    Streamed(const Tower& t, bool cached, double idle_s, uint64_t reserve) {
        w = t.w;
        w.layers.assign(LAYERS, VisionLayerWeights{});
        auto pieces = t.pieces;
        const int fd = open(t.path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) { std::perror(t.path.c_str()); std::exit(2); }
        for (auto& l : pieces) for (auto& p : l) p.fd = fd;
        w.af_stream = std::make_shared<AfVisionStreamer>(w, std::move(pieces), cached, idle_s, reserve, STAGE);
    }
};

ImageInput make_image(int h, int w, unsigned seed) {
    ImageInput img;
    img.height = h;
    img.width  = w;
    img.rgb_chw.resize(3 * static_cast<size_t>(h) * static_cast<size_t>(w));
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0f, 1.0f);
    for (auto& x : img.rgb_chw) x = d(rng);
    return img;
}

struct Run { std::string err; std::vector<uint16_t> out; };

} // namespace

int main(int argc, char** argv) {
    const std::string path = (argc > 1 ? std::string(argv[1]) : std::string("/tmp/af_vision_mem_")) + std::to_string(getpid()) + ".bin";
    cublasLtHandle_t lt = nullptr;
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) return 2;
    cudaStream_t stream = nullptr;
    NC_CUDA_CHECK(cudaStreamCreate(&stream));
    Tower t = make_tower(path.c_str());

    // 70, 140 and 240 patches: whole MLP, split MLP with equal and with unequal parts
    const std::vector<ImageInput> imgs = {make_image(140, 98, 1), make_image(140, 196, 2), make_image(168, 280, 3)};
    const auto encode = [&](const VisionWeights& w, const ImageInput& img) {
        Run r;
        const size_t elems = static_cast<size_t>(img.height / 28) * static_cast<size_t>(img.width / 28) * TEXT;
        void* d = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d, elems * 2));
        NC_CUDA_CHECK(cudaMemset(d, 0x7F, elems * 2));
        r.err = run_pixtral_vision_encode(lt, w, img, static_cast<__nv_bfloat16*>(d), stream);
        r.out.resize(elems);
        NC_CUDA_CHECK(cudaMemcpyAsync(r.out.data(), d, elems * 2, cudaMemcpyDeviceToHost, stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(d);
        return r;
    };

    af_set(AfKnob::AF_VISION_COMPACT, 0);
    std::vector<Run> want;
    bool finite = true;
    for (const auto& img : imgs) {
        want.push_back(encode(t.w, img));
        for (uint16_t v : want.back().out) finite &= (v & 0x7F80) != 0x7F80;
    }
    check(finite && want[0].out != want[1].out, "upstream buffers, finite reference");
    const auto same = [&](const VisionWeights& w, size_t i) {
        const Run r = encode(w, imgs[i]);
        return r.err.empty() && r.out == want[i].out;
    };
    const auto all_same = [&](const VisionWeights& w) {
        bool ok = true;
        for (size_t i : {2u, 0u, 1u, 2u}) ok &= same(w, i);
        return ok;
    };

    AfVisionDims dims;
    dims.hidden = t.w.cfg.hidden_size; dims.ff = t.w.cfg.intermediate_size; dims.text = TEXT; dims.split = SPLIT;
    af_set(AfKnob::AF_VISION_COMPACT, 1);
    check(all_same(t.w), "AF_VISION_COMPACT with its own block");
    check(vision_work_buffer_bytes() == af_vision_layout(168, 280, true, dims).total, "its size is that of the largest image");

    // Inside a shared block: garbage before every image, guard bytes behind the block
    for (int compact = 0; compact < 2; ++compact) {
        af_set(AfKnob::AF_VISION_COMPACT, compact);
        const uint64_t work = af_vision_layout(168, 280, compact != 0, dims).total, slots = AF_VIS_SLOTS * Streamed(t, false, 0, 0).w.af_stream->slot_bytes();
        const uint64_t guard = 65536, total = work + slots + guard;
        void* block = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&block, total));
        std::vector<uint8_t> tail(guard);
        const auto garbage = [&] {
            NC_CUDA_CHECK(cudaMemset(block, 0xFF, total));
            NC_CUDA_CHECK(cudaDeviceSynchronize());    // the copy stream of the streamer does not wait for the default stream
        };
        const auto guard_ok = [&](uint64_t at) {
            NC_CUDA_CHECK(cudaDeviceSynchronize());
            NC_CUDA_CHECK(cudaMemcpy(tail.data(), static_cast<uint8_t*>(block) + at, guard, cudaMemcpyDeviceToHost));
            for (uint8_t b : tail) if (b != 0xFF) return false;
            return true;
        };
        af_vision_use_block(block, work);
        bool ok = true, clean = true;
        for (size_t i : {2u, 0u, 1u}) {
            garbage();
            ok &= same(t.w, i);
            clean &= guard_ok(work);
        }
        check(ok && clean, compact ? "compact layout in a shared block" : "upstream layout in a shared block");
        Streamed s(t, false, 0, 0);
        s.w.af_stream->use_slots(static_cast<uint8_t*>(block) + work);
        for (size_t i : {1u, 2u, 0u}) {
            garbage();
            ok &= same(s.w, i);
            clean &= guard_ok(work + slots);
        }
        check(ok && clean && s.w.af_stream->bytes_held() == AF_VIS_STAGES * STAGE, "streamed layers with work buffers and slots in the shared block");
        const Run big = encode(t.w, make_image(196, 280, 4));
        check(!big.err.empty(), "an image that does not fit into the block is refused");
        af_vision_use_block(nullptr, 0);
        cudaFree(block);
    }
    check(same(t.w, 0), "own block again");

    {
        Streamed s(t, false, 0, 0);
        auto& st = *s.w.af_stream;
        check(all_same(s.w) && st.bytes_held() == AF_VIS_SLOTS * st.slot_bytes() + AF_VIS_STAGES * STAGE, "stream: same bits, two slots and the staging buffers");
        // An abandoned encode
        bool ok = true;
        for (int steps : {1, 2, 3, 5, 8, 11}) {
            VisionEncodeCursor cur{};
            void* d = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d, 60 * TEXT * 2));
            for (int k = 0; k < steps; ++k) ok &= !step_pixtral_vision_encode(lt, s.w, imgs[2], static_cast<__nv_bfloat16*>(d), cur, stream);
            ok &= same(s.w, static_cast<size_t>(steps) % 3);
            cudaFree(d);
        }
        check(ok, "stream: an encode after an abandoned one");
        {
            VisionEncodeCursor cur{};
            void* d = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d, 60 * TEXT * 2));
            for (int k = 0; k < 4; ++k) step_pixtral_vision_encode(lt, s.w, imgs[2], static_cast<__nv_bfloat16*>(d), cur, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaFree(d);
        }                                              // destroyed while its reader waits for a slot
    }
    {
        // A short file: an error that names the layer, and a good encode once the file is complete again
        Streamed s(t, false, 0, 0);
        bool err = true, good = true;
        for (int li = 0; li < LAYERS; ++li) {
            std::vector<char> keep(static_cast<size_t>(t.size));
            FILE* f = std::fopen(path.c_str(), "rb");
            if (f == nullptr || std::fread(keep.data(), 1, keep.size(), f) != keep.size()) std::exit(2);
            std::fclose(f);
            if (truncate(path.c_str(), static_cast<off_t>(t.pieces[static_cast<size_t>(li)][5].file_off + 1000)) != 0) std::exit(2);
            const Run r = encode(s.w, imgs[2]);
            err &= r.err.find("layer " + std::to_string(li) + " ") != std::string::npos && r.err.find("too short") != std::string::npos;
            for (uint16_t v : r.out) err &= v == 0x7F7F;  // no embeddings
            f = std::fopen(path.c_str(), "r+b");
            if (f == nullptr || std::fwrite(keep.data(), 1, keep.size(), f) != keep.size()) std::exit(2);
            std::fclose(f);
            good &= same(s.w, 2);
        }
        check(err, "stream: a short file ends the encode with an error");
        check(good, "stream: the next encode works");
    }
    {
        Streamed s(t, true, 0.0, 0);
        auto& st = *s.w.af_stream;
        bool ok = same(s.w, 1);
        check(ok && st.bytes_held() == (AF_VIS_SLOTS + LAYERS) * st.slot_bytes() + AF_VIS_STAGES * STAGE, "cached: all layers stay in memory");
        std::vector<char> keep(static_cast<size_t>(t.size));
        FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr || std::fread(keep.data(), 1, keep.size(), f) != keep.size()) std::exit(2);
        std::fclose(f);
        if (truncate(path.c_str(), 0) != 0) std::exit(2);
        check(all_same(s.w), "cached: later images do not read the file");
        st.idle();
        check(st.bytes_held() == AF_VIS_SLOTS * st.slot_bytes() + AF_VIS_STAGES * STAGE, "cached: layers are freed after the idle time");
        check(!encode(s.w, imgs[0]).err.empty(), "cached: the file is read again");
        f = std::fopen(path.c_str(), "wb");
        if (f == nullptr || std::fwrite(keep.data(), 1, keep.size(), f) != keep.size()) std::exit(2);
        std::fclose(f);
        check(all_same(s.w), "cached: loaded again");
    }
    {
        Streamed s(t, true, 3600.0, 0);
        auto& st = *s.w.af_stream;
        const bool ok = same(s.w, 0);
        const uint64_t held = st.bytes_held();
        st.idle();
        check(ok && st.bytes_held() == held, "cached: layers stay before the idle time is over");
        Streamed n(t, true, 3600.0, 1ULL << 60);
        check(all_same(n.w) && n.w.af_stream->bytes_held() == AF_VIS_SLOTS * st.slot_bytes() + AF_VIS_STAGES * STAGE, "cached: without free memory it streams");
    }
    unlink(path.c_str());
    std::printf(g_bad ? "%d checks failed\n" : "all vision memory checks passed\n", g_bad);
    return g_bad != 0;
}
