// Vision tower at TP=2: rank 1 encodes, rank 0 asks for it. AF_VISION_STATUS (a status in front of the embeddings),
// AF_VISION_ARENA_ALIAS (work buffers inside the scratch arena) and the start of AF_VISION_RESIDENCY.
#include "af_mem.h"
#include "af_vision_stream.h"
#include "nc_engine.h"

#include <cstdio>
#include <cstring>

namespace nc {
namespace {

// Sent before the embeddings with AF_VISION_STATUS=1. The embeddings follow only when code == 0.
struct AfVisionReply {
    int32_t magic = 0x41465653;
    int32_t code  = 0;
    char    text[120] = {};
};
static_assert(sizeof(AfVisionReply) == 128, "wire format");

} // namespace

// Bytes of the scratch arena entry "vision_work", 0 when the tower is not on this rank or runs between decode steps (rank 0).
size_t NemoChonkEngine::af_vision_work_bytes() const {
    if (!weights_.vision || !weights_.vision->loaded || !tp_.active() || tp_.world() != 2 || tp_.rank() != 1) return 0;
    const auto& vs = weights_.vision->af_stream;
    return af_vision_layout(AF_VIS_MAX_SIDE, AF_VIS_MAX_SIDE, af(AF_VISION_COMPACT) != 0).total + (vs ? AF_VIS_SLOTS * vs->slot_bytes() : 0);
}

// After af_arena_commit(): the tower uses that entry
void NemoChonkEngine::af_vision_bind() {
    if (af(AF_VISION_ARENA_ALIAS) == 0) return;
    if (!af_sa_on_ || !(af_sa_.features() & AF_AR_VIS)) {
        if (weights_.vision && weights_.vision->loaded) std::printf("[vision] AF_VISION_ARENA_ALIAS=1 has no effect, it needs AF_SCRATCH_ARENA and the tower on rank 1.\n");
        return;
    }
    const uint64_t work = af_vision_layout(AF_VIS_MAX_SIDE, AF_VIS_MAX_SIDE, af(AF_VISION_COMPACT) != 0).total;
    af_vision_use_block(scratch_.vision_work, work);
    if (weights_.vision->af_stream) weights_.vision->af_stream->use_slots(scratch_.vision_work + work);
}

// VISION_ENCODE on rank 1. Returns false when no option of this file is on, then upstream's handler runs.
bool NemoChonkEngine::af_vision_worker(const TpCmdHeader& hdr, const std::vector<uint8_t>& payload) {
    const bool status = af(AF_VISION_STATUS) != 0, shared = af_sa_on_ && (af_sa_.features() & AF_AR_VIS) != 0;
    if (!status && af(AF_VISION_COMPACT) == 0 && !shared) return false;
    std::string err;
    std::vector<__nv_bfloat16> h_emb;
    const int n_m = hdr.c;
    if (!weights_.vision || !weights_.vision->loaded) {
        err = "rank 1 has no vision tower";
    } else {
        const auto& vc   = weights_.vision->cfg;
        const int   side = vc.patch_size * vc.spatial_merge_size;
        if (hdr.a <= 0 || hdr.b <= 0 || hdr.a > 65536 || hdr.b > 65536 || n_m <= 0 || (hdr.a / side) * static_cast<int64_t>(hdr.b / side) != n_m ||
            payload.size() != 12 * static_cast<size_t>(hdr.a) * static_cast<size_t>(hdr.b)) {
            err = "image data does not match its size";
        }
    }
    if (err.empty()) {
        ImageInput img{};
        img.height = hdr.a;
        img.width  = hdr.b;
        img.rgb_chw.resize(payload.size() / sizeof(float));
        std::memcpy(img.rgb_chw.data(), payload.data(), payload.size());
        const size_t elems = static_cast<size_t>(n_m) * static_cast<size_t>(weights_.cfg.dim);
        __nv_bfloat16* d_emb = scratch_.vision_embed_slab;
        void* own = nullptr;
        if (d_emb == nullptr || n_m > scratch_.vision_embed_cap) {
            if (cudaMalloc(&own, elems * 2) != cudaSuccess) err = "no memory for the image embeddings";
            d_emb = static_cast<__nv_bfloat16*>(own);
        }
        if (err.empty()) {
            if (shared) for (cudaStream_t s : {main_stream_, moe_stream_, rdma_stream_, proj_stream_}) if (s != nullptr) NC_CUDA_CHECK(cudaStreamSynchronize(s));
            const AfPhase at = static_cast<AfPhase>(af_dbg_phase_);
            const bool paused = at == AfPhase::YIELD, held = at == AfPhase::HOLD;
            if (!paused && !held && at != AfPhase::IDLE) af_dbg_phase_ = -1;
            const int rows = weights_.rt.max_batch_tokens;
            if (shared) af_phase(paused ? AfPhase::VISY : held ? AfPhase::VISP : AfPhase::VISE, rows);
            err = run_pixtral_vision_encode(lt_handle_, *weights_.vision, img, d_emb, main_stream_);
            if (err.empty()) {
                h_emb.resize(elems);
                NC_CUDA_CHECK(cudaMemcpyAsync(h_emb.data(), d_emb, elems * 2, cudaMemcpyDeviceToHost, main_stream_));
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
            if (shared) af_phase(paused ? AfPhase::YIELD : held ? AfPhase::HOLD : AfPhase::IDLE, rows);
        }
        if (own != nullptr) cudaFree(own);
    }
    if (!err.empty()) std::fprintf(stderr, "[vision] Image %dx%d was not encoded: %s\n", hdr.a, hdr.b, err.c_str());
    if (tp_.rank() != 1) return true;
    if (status) {
        AfVisionReply r;
        r.code = err.empty() ? 0 : 1;
        std::snprintf(r.text, sizeof r.text, "%s", err.c_str());
        tp_.send_to_master(&r, sizeof r);
    } else if (!err.empty()) {
        std::exit(EXIT_FAILURE);  // rank 0 waits for embeddings and would take anything for them
    }
    if (err.empty()) tp_.send_to_master(h_emb.data(), h_emb.size() * 2);
    return true;
}

// Rank 0, between the request and the embeddings
bool NemoChonkEngine::af_vision_reply() {
    if (af(AF_VISION_STATUS) == 0) return true;
    AfVisionReply r;
    r.magic = 0;
    if (!tp_.recv_from_worker(1, &r, sizeof r) || r.magic != AfVisionReply{}.magic) {
        af_vision_error_ = "no answer from rank 1";
        return false;
    }
    r.text[sizeof r.text - 1] = 0;
    if (r.code != 0) af_vision_error_ = r.text;
    return r.code == 0;
}

// Start of a request, on both ranks
void NemoChonkEngine::af_request_start() {
    af_mem_request();
    if (weights_.vision && weights_.vision->af_stream) weights_.vision->af_stream->idle();
}

} // namespace nc
