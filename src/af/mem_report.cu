// Engine side of the memory plan: AF_MEM_ADMIT, AF_MEM_REPORT, AF_MEM_DEBT, AF_SHADOW_ORDER and AF_SHADOW_SYMMETRIC.
// The arithmetic is src/af/af_mem.cpp, the same plan for both ranks before a start is tools/memplan.py.
#include "af_mem.h"
#include "af_vision_stream.h"
#include "nc_engine.h"

#include <cstdio>
#include <fstream>

namespace nc {
namespace {

constexpr double   GiB          = 1073741824.0;
constexpr uint64_t ADMIT_FLOOR  = 2ULL << 30;  // the engine never starts below this, larger reserves are the business of memplan.py

void add(AfMemItems& items, const char* id, uint64_t bytes) {
    if (bytes == 0) return;
    for (auto& i : items) if (i.first == id) { i.second += bytes; return; }
    items.emplace_back(id, bytes);
}

uint64_t vision_bytes(const VisionWeights& v) {
    const auto m = [](const LinearWeight& w) { return w.data == nullptr ? uint64_t(0) : static_cast<uint64_t>(w.N) * static_cast<uint64_t>(w.K) * 2; };
    const uint64_t norm = static_cast<uint64_t>(v.cfg.hidden_size) * 2;
    uint64_t t = m(v.patch_conv) + m(v.patch_merger) + m(v.adapter_w_in) + m(v.adapter_w_out) + 2 * norm;
    for (const auto& l : v.layers) if (!v.af_stream && l.wqkv.data != nullptr) t += m(l.wqkv) + m(l.wo) + m(l.w13) + m(l.w2) + 2 * norm;
    return t;
}

} // namespace

void NemoChonkEngine::af_mem_mark(const char* when) {
    if (af(AF_MEM_REPORT) != 0) af_mem_marks_.emplace_back(when, af_mem_available());
}

// Exchanges one number with the other rank. Rank 0 receives first, like the vision probe of init().
bool NemoChonkEngine::af_mem_exchange(int64_t mine, int64_t& peer) {
    if (tp_.is_master()) return tp_.recv_from_worker(1, &peer, sizeof peer) && tp_.send_to_worker(1, &mine, sizeof mine);
    return tp_.send_to_master(&mine, sizeof mine) && tp_.recv_from_master(&peer, sizeof peer);
}

// Called by the loader when the checkpoint headers are parsed and nothing is allocated. Both ranks get the same answer.
bool NemoChonkEngine::af_mem_admit(const RuntimeConfig& rt, const ModelConfig& cfg, const std::vector<AfTensorSize>& tensors, bool attic_held) {
    int64_t missing = 0;  // bytes, above 0 = does not fit
    AfMemSetup s = af_mem_setup(rt, cfg);
    // init enters this callback only after both imports succeeded.
    s.kv_attic = attic_held;
    bool fitq2 = false;
    s.vision = false;
    for (const auto& t : tensors) {
        fitq2 |= t.name == "output.weight.streams";
        s.vision |= t.name == "vision_encoder.patch_conv.weight";
    }
    const uint64_t avail = af_mem_available();
    if (!fitq2 || cfg.dim != 5632 || !tp_.active() || tp_.world() != 2 || avail == 0) {
        std::printf("[af-mem] AF_MEM_ADMIT=1 has no effect, the plan covers Flash FITQ2 on two ranks.\n");
    } else {
        s.pca = !rt.pca_sidecar_path.empty() && std::ifstream(rt.pca_sidecar_path, std::ios::binary).good();
        AfMemItems items;
        uint64_t text = af_mem_draft_head_bytes(s), vision = 0;
        for (const auto& t : tensors) {
            const bool vis = t.name.rfind("vision_", 0) == 0 || t.name.rfind("patch_merger.", 0) == 0 || t.name.rfind("pre_mm_", 0) == 0;
            (vis ? vision : text) += af_mem_tensor_bytes(s, t.name, t.bytes, t.rows);
        }
        add(items, "weights", text);
        add(items, "vision", vision);
        std::string err;
        for (const auto& i : af_mem_early(s, err)) add(items, i.first.c_str(), i.second);
        for (const auto& i : af_mem_late(s)) add(items, i.first.c_str(), i.second);
        const uint64_t need = af_mem_sum(items) + ADMIT_FLOOR;
        missing = err.empty() ? static_cast<int64_t>(need) - static_cast<int64_t>(avail) : 1;
        std::printf("[af-mem] rank %d: %.2f GiB free, the settings need at least %.2f (%s, floor 2.00)%s%s\n", tp_.rank(), static_cast<double>(avail) / GiB,
                    static_cast<double>(need) / GiB, af_mem_text(items).c_str(), err.empty() ? "" : ": ", err.c_str());
    }
    if (tp_.active() && tp_.world() == 2) {
        int64_t peer = 0;
        if (!af_mem_exchange(missing, peer)) {
            std::fprintf(stderr, "[af-mem] The other rank did not answer the memory check.\n");
            return false;
        }
        const int me = tp_.rank();
        for (int r = 0; r < 2; ++r) {
            const int64_t m = r == me ? missing : peer;
            if (m > 0) std::fprintf(stderr, "[af-mem] Not started: rank %d lacks %.2f GiB. Use a smaller NC_KV_POOL_PAGES, MAX_BATCH or slot count, "
                                    "free memory on that node, or check the settings with tools/memplan.py.\n", r, static_cast<double>(m) / GiB);
        }
        missing = std::max(missing, peer);
    }
    std::fflush(stdout);
    return missing <= 0;
}

void NemoChonkEngine::af_mem_begin(const RuntimeConfig& rt, bool attic_held) {
    if (af(AF_MEM_ADMIT) != 0)
        g_af_admit = [this, rt, attic_held](const ModelConfig& cfg, const std::vector<AfTensorSize>& t) {
            return af_mem_admit(rt, cfg, t, attic_held);
        };
}

// Which optional shadow block of prepare_prefill_dense_weights() runs as number `i`: 0 = BF16, 1 = u8, 2 = INT8, -1 = done.
int NemoChonkEngine::af_shadow_step(int i) {
    static const char* const ids[3] = {"shadow_bf16", "shadow_u8", "shadow_optc"};
    if (i > 0) add(af_mem_shadows_, ids[af_shadow_kinds_[i - 1]], weights_.total_gpu_bytes - af_shadow_mark_);
    af_shadow_mark_ = weights_.total_gpu_bytes;
    if (i > 2) return -1;
    if (i == 0) {
        af_mem_shadows_.clear();
        af_shadow_cut_ = 0;
        if (!af_shadow_order(af_str(AF_SHADOW_ORDER), af_shadow_kinds_)) {
            std::printf("[af-mem] AF_SHADOW_ORDER=%s must list bf16, u8 and optc once each, using bf16,u8,optc.\n", af_str(AF_SHADOW_ORDER).c_str());
            for (int k = 0; k < 3; ++k) af_shadow_kinds_[k] = k;
        }
        const bool pair = tp_.active() && tp_.world() == 2;
        const bool decode_copies = pair && weights_.cfg.is_flash() && af(AF_DECODE_FQ3P5_SHADOW);
        if (af(AF_MEM_DEBT) != 0 || decode_copies) {
            AfMemSetup s = af_mem_setup(weights_.rt, weights_.cfg);
            s.vision = has_vision_;
            // What this engine does, which is less than the settings ask for when the arena or the streaming was refused
            s.vis_alias    = af_sa_on_ && (af_sa_.features() & AF_AR_VIS) != 0;
            s.vis_streamed = weights_.vision != nullptr && weights_.vision->af_stream != nullptr;
            const AfMemItems late = af_mem_late(s);
            af_shadow_cut_ = af_mem_sum(late);
            std::printf("[af-mem] rank %d: %.2f GiB kept free for later allocations (%s)\n", tp_.rank(), static_cast<double>(af_shadow_cut_) / GiB, af_mem_text(late).c_str());
        }
        af_optc_budget_ = {af_shadow_cut_, -1};  // save debt before the initial peer adjustment
        if ((af(AF_SHADOW_SYMMETRIC) != 0 || decode_copies) && pair) {
            NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
            const int64_t mine = static_cast<int64_t>(af_mem_available()) - static_cast<int64_t>(af_shadow_cut_);
            int64_t peer = 0;
            if (!af_mem_exchange(mine, peer)) throw std::runtime_error("[af-mem] the other rank did not send its memory budget");
            if (peer < mine) {
                af_shadow_cut_ += static_cast<uint64_t>(mine - peer);
                std::printf("[af-mem] rank %d: shadows are chosen with the budget of rank %d, %.2f GiB less\n", tp_.rank(), 1 - tp_.rank(), static_cast<double>(mine - peer) / GiB);
            }
        }
    }
    // Do this at the common phase boundary, outside the rank-local
    // checkpoint, environment and allocation guards in the loader.
    if (af_shadow_kinds_[i] == 2 && af(AF_SHADOW_RECHECK) && af(AF_SHADOW_SYMMETRIC) &&
        tp_.active() && tp_.world() == 2) {
        NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
        size_t available = 0, total = 0;
        if (device_.is_spark) available = af_mem_available();
        else NC_CUDA_CHECK(cudaMemGetInfo(&available, &total));
        if (!af_optc_budget_.refresh(available, [this](int64_t mine, int64_t& peer) { return af_mem_exchange(mine, peer); }))
            throw std::runtime_error("[af-mem] failed to exchange Option C budgets");
        std::printf("[af-mem] rank %d: Option C available %.3f GiB, debt %.3f GiB, shared %.3f GiB before reserve\n",
                    tp_.rank(), available / GiB, af_optc_budget_.debt / GiB, af_optc_budget_.shared / GiB);
    }
    return af_shadow_kinds_[i];
}

size_t NemoChonkEngine::af_shadow_avail(size_t avail) const { return avail > af_shadow_cut_ ? avail - static_cast<size_t>(af_shadow_cut_) : 0; }

void NemoChonkEngine::af_mem_note(const char* id, uint64_t bytes) { add(af_mem_notes_, id, bytes); }

// One JSON line for memplan.py --compare. Item names are those of memplan.
void NemoChonkEngine::af_mem_report(const char* when) {
    if (af(AF_MEM_REPORT) == 0) return;
    if (af_mem_marks_.empty() || af_mem_marks_.back().first != when) af_mem_mark(when);
    AfMemItems it;
    const uint64_t vis = weights_.vision != nullptr && weights_.vision->loaded ? vision_bytes(*weights_.vision) : 0;
    add(it, "weights", weights_.total_gpu_bytes - vis - af_mem_sum(af_mem_shadows_));
    add(it, "vision", vis);
    const uint64_t tables = static_cast<uint64_t>(kv_pool_.max_slots) * static_cast<uint64_t>(kv_pool_.table_stride) * sizeof(uint32_t);
    const uint64_t saved = kv_pool_.af_attic ? kv_pool_.af_attic->saved() : 0;
    add(it, "kv", kv_pool_.total_bytes - tables - saved);
    add(it, "kv_tables", tables);
    uint64_t slots = 0;
    for (const auto& st : slots_) slots += st.total_state_bytes;
    add(it, "slots", slots);
    if (!slots_.empty()) {
        const auto& st = slots_[0];
        const uint64_t layers = static_cast<uint64_t>(st.n_gdp_layers);
        add(it, "prefix", global_prefixes_.size() * (layers * st.conv_layer_elems() * 2 + layers * st.ssm_layer_elems() * 4 + static_cast<uint64_t>(weights_.cfg.dim) * 2));
    }
    add(it, "scratch", scratch_.total_bytes);
    add(it, "fitq_ws", static_cast<uint64_t>(fitq_workspace_sets()) * af_fitq_workspace_bytes(weights_.rt.max_batch_tokens, fitq_moe_inter_slim()));
    add(it, "vision_arena", vision_work_buffer_bytes());
    if (weights_.vision != nullptr && weights_.vision->af_stream) add(it, "vision_stream", weights_.vision->af_stream->bytes_held());
    // Not counted by the code that allocates them: the constants of the plan
    std::string err;
    AfMemSetup s = af_mem_setup(weights_.rt, weights_.cfg);
    s.arena = 0;
    for (const auto& i : af_mem_early(s, err)) if (i.first == "rdma" || i.first == "dsa" || i.first == "wy") add(it, i.first.c_str(), i.second);
    add(it, "cublas", af_mem_late(s).front().second);
    for (const auto& i : af_mem_notes_) add(it, i.first.c_str(), i.second);
    for (const auto& i : af_mem_shadows_) add(it, i.first.c_str(), i.second);

    std::string line = "[af-mem] {\"rank\":" + std::to_string(tp_.active() ? tp_.rank() : 0) + ",\"when\":\"" + when + "\",\"items\":{";
    for (size_t i = 0; i < it.size(); ++i) line += (i ? ",\"" : "\"") + it[i].first + "\":" + std::to_string(it[i].second);
    line += "},\"avail\":{";
    for (size_t i = 0; i < af_mem_marks_.size(); ++i) line += (i ? ",\"" : "\"") + af_mem_marks_[i].first + "\":" + std::to_string(af_mem_marks_[i].second);
    std::printf("%s}}\n", line.c_str());
    std::fflush(stdout);
}

// Both ranks reset a slot for every request. Lazy allocations (graphs, vision, cuBLAS) show up after the first ones.
void NemoChonkEngine::af_mem_request() {
    const int n = ++af_mem_requests_;
    if (n != 2 && n != 10 && n != 100) return;
    const std::string when = "request_" + std::to_string(n);
    af_mem_report(when.c_str());
}

} // namespace nc
