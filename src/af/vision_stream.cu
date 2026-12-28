// Layers of the vision tower from disk, see include/af_vision_stream.h
#include "af_vision_stream.h"
#include "af_mem.h"
#include "nc_vision.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace nc {

AfVisionLayerLayout AfVisionLayerLayout::of(int hidden, int intermediate) {
    const uint64_t D = static_cast<uint64_t>(hidden), F = static_cast<uint64_t>(intermediate);
    AfVisionLayerLayout l{};
    uint64_t top = 0;
    const auto put = [&top](uint64_t& off, uint64_t elems) { off = top; top += elems * 2; };
    put(l.wqkv, 3 * D * D);
    put(l.wo, D * D);
    put(l.w13, 2 * F * D);
    put(l.w2, D * F);
    put(l.attn_norm, D);
    put(l.ffn_norm, D);
    l.total = top;
    return l;
}

AfVisionStreamer::AfVisionStreamer(VisionWeights& vw, std::vector<std::vector<AfVisionPiece>> pieces, bool cached, double idle_s, uint64_t reserve,
                                   uint64_t stage_bytes)
    : vw_(vw), pieces_(std::move(pieces)), cached_(cached), idle_s_(idle_s), reserve_(reserve), stage_bytes_(stage_bytes),
      lay_(AfVisionLayerLayout::of(vw.cfg.hidden_size, vw.cfg.intermediate_size)) {
    slot_bytes_ = (lay_.total + AF_VIS_SLOT_ALIGN - 1) / AF_VIS_SLOT_ALIGN * AF_VIS_SLOT_ALIGN;
    const size_t n = pieces_.size();
    up_ev_.resize(n);
    done_ev_.resize(n);
    keep_.assign(n, nullptr);
    at_.assign(n, nullptr);
    NC_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
    for (size_t i = 0; i < n; ++i) {
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&up_ev_[i], cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&done_ev_[i], cudaEventDisableTiming));
        // Shapes are fixed, only the addresses change
        auto& l = vw_.layers[i];
        const auto shape = [](LinearWeight& w, int N, int K) { w.N = N; w.K = K; w.mode = WeightQuantMode::BF16; };
        shape(l.wqkv, 3 * vw_.cfg.hidden_size, vw_.cfg.hidden_size);
        shape(l.wo, vw_.cfg.hidden_size, vw_.cfg.hidden_size);
        shape(l.w13, 2 * vw_.cfg.intermediate_size, vw_.cfg.hidden_size);
        shape(l.w2, vw_.cfg.hidden_size, vw_.cfg.intermediate_size);
    }
}

AfVisionStreamer::~AfVisionStreamer() {
    stop_reader();
    cudaDeviceSynchronize();
    active_ = false;
    drop_cached();
    for (int i = 0; i < AF_VIS_STAGES; ++i) {
        if (stage_[i] != nullptr) cudaFreeHost(stage_[i]);
        if (stage_ev_[i] != nullptr) cudaEventDestroy(stage_ev_[i]);
    }
    if (own_slots_ != nullptr) cudaFree(own_slots_);
    for (cudaEvent_t e : up_ev_) cudaEventDestroy(e);
    for (cudaEvent_t e : done_ev_) cudaEventDestroy(e);
    if (copy_stream_ != nullptr) cudaStreamDestroy(copy_stream_);
    std::vector<int> fds;
    for (const auto& l : pieces_) for (const auto& p : l) fds.push_back(p.fd);
    std::sort(fds.begin(), fds.end());
    fds.erase(std::unique(fds.begin(), fds.end()), fds.end());
    for (int fd : fds) if (fd >= 0) close(fd);
}

uint64_t AfVisionStreamer::bytes_held() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t t = own_slots_ != nullptr ? AF_VIS_SLOTS * slot_bytes_ : 0;
    if (stage_[0] != nullptr) t += AF_VIS_STAGES * stage_bytes_;
    for (const uint8_t* p : keep_) if (p != nullptr) t += slot_bytes_;
    return t;
}

void AfVisionStreamer::fail(const std::string& why) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!failed_) why_ = why;
    failed_ = true;
    cv_.notify_all();
}

void AfVisionStreamer::stop_reader() {
    if (!reader_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        cancel_ = true;
        cv_.notify_all();
    }
    reader_.join();
}

bool AfVisionStreamer::begin(std::string& err) {
    stop_reader();
    if (active_) {
        // The encode before this one was abandoned. Its kernels may still read the slots
        NC_CUDA_CHECK(cudaDeviceSynchronize());
        active_ = false;
    }
    if (stage_[0] == nullptr) {
        for (int i = 0; i < AF_VIS_STAGES; ++i) {
            void* p = nullptr;
            if (cudaHostAlloc(&p, stage_bytes_, cudaHostAllocDefault) != cudaSuccess) {
                for (int k = 0; k < i; ++k) { cudaFreeHost(stage_[k]); stage_[k] = nullptr; }
                err = "no host memory for reading the vision tower";
                return false;
            }
            stage_[i] = static_cast<uint8_t*>(p);
            if (stage_ev_[i] == nullptr) NC_CUDA_CHECK(cudaEventCreateWithFlags(&stage_ev_[i], cudaEventDisableTiming));
        }
    }
    slots_ = shared_slots_;
    if (slots_ == nullptr) {
        if (own_slots_ == nullptr) {
            void* p = nullptr;
            if (cudaMalloc(&p, AF_VIS_SLOTS * slot_bytes_) != cudaSuccess) {
                err = "no memory for the layer slots of the vision tower";
                return false;
            }
            own_slots_ = static_cast<uint8_t*>(p);
        }
        slots_ = own_slots_;
    }
    at_.assign(pieces_.size(), nullptr);
    released_ = -1;
    cancel_ = failed_ = false;
    why_.clear();
    active_ = true;
    reader_ = std::thread([this] { read_layers(); });
    return true;
}

// Memory for a layer that stays, or nullptr when the free memory would fall below the reserve
uint8_t* AfVisionStreamer::room_for_layer() {
    if (!cached_ || af_mem_available() < reserve_ + 2 * slot_bytes_) return nullptr;
    void* p = nullptr;
    return cudaMalloc(&p, slot_bytes_) == cudaSuccess ? static_cast<uint8_t*>(p) : nullptr;
}

void AfVisionStreamer::read_layers() {
    int stage = 0, slot = 0, user[AF_VIS_SLOTS] = {-1, -1};  // layer that used a slot last in this pass
    static_assert(AF_VIS_SLOTS == 2, "initialise user[]");
    bool staged[AF_VIS_STAGES] = {};
    for (size_t i = 0; i < pieces_.size(); ++i) {
        uint8_t* dst = keep_[i];
        if (dst == nullptr) {
            uint8_t* stay = room_for_layer();
            dst = stay;
            if (dst == nullptr) {
                dst = slots_ + static_cast<size_t>(slot) * slot_bytes_;
                if (user[slot] >= 0) {
                    // The host must have recorded the last use before the copy stream can wait for it
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&] { return cancel_ || released_ >= user[slot]; });
                    if (cancel_) return;
                    lk.unlock();
                    NC_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, done_ev_[static_cast<size_t>(user[slot])], 0));
                }
                user[slot] = static_cast<int>(i);
                slot = (slot + 1) % AF_VIS_SLOTS;
            }
            std::string bad;
            for (const AfVisionPiece& p : pieces_[i]) {
                for (uint64_t at = 0; at < p.bytes && bad.empty(); at += stage_bytes_) {
                    const uint64_t n = std::min<uint64_t>(stage_bytes_, p.bytes - at);
                    const off_t    off = static_cast<off_t>(p.file_off + at);
                    if (at + n < p.bytes) posix_fadvise(p.fd, off + static_cast<off_t>(n), static_cast<off_t>(std::min<uint64_t>(2 * stage_bytes_, p.bytes - at - n)), POSIX_FADV_WILLNEED);
                    if (staged[stage]) NC_CUDA_CHECK(cudaEventSynchronize(stage_ev_[stage]));
                    for (uint64_t have = 0; have < n;) {
                        const ssize_t r = pread(p.fd, stage_[stage] + have, n - have, off + static_cast<off_t>(have));
                        if (r < 0 && errno == EINTR) continue;
                        if (r <= 0) {
                            bad = "cannot read layer " + std::to_string(i) + " of the vision tower: " + (r == 0 ? "the file is too short" : std::strerror(errno));
                            break;
                        }
                        have += static_cast<uint64_t>(r);
                    }
                    posix_fadvise(p.fd, off, static_cast<off_t>(n), POSIX_FADV_DONTNEED);
                    if (!bad.empty()) break;
                    NC_CUDA_CHECK(cudaMemcpyAsync(dst + p.dst_off + at, stage_[stage], n, cudaMemcpyHostToDevice, copy_stream_));
                    NC_CUDA_CHECK(cudaEventRecord(stage_ev_[stage], copy_stream_));
                    staged[stage] = true;
                    stage = (stage + 1) % AF_VIS_STAGES;
                }
            }
            bool stop = !bad.empty();
            if (!stop) {
                std::lock_guard<std::mutex> lk(mu_);
                stop = cancel_;
            }
            if (stop) {
                NC_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
                if (stay != nullptr) cudaFree(stay);
                if (!bad.empty()) fail(bad);
                return;
            }
            NC_CUDA_CHECK(cudaEventRecord(up_ev_[i], copy_stream_));
            if (stay != nullptr) {
                std::lock_guard<std::mutex> lk(mu_);
                keep_[i] = stay;
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        at_[i] = dst;
        cv_.notify_all();
        if (cancel_) return;
    }
}

bool AfVisionStreamer::acquire(int layer, cudaStream_t stream, std::string& err) {
    const size_t i = static_cast<size_t>(layer);
    uint8_t* base = nullptr;
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return failed_ || at_[i] != nullptr; });
        base = at_[i];
        if (base == nullptr) err = why_;
    }
    if (base == nullptr) {
        // The reader has ended and its copies are complete. The slots are free once the layers before this one are done
        reader_.join();
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        active_   = false;
        last_use_ = std::chrono::steady_clock::now();
        return false;
    }
    // For a layer kept from an earlier image this event completed long ago
    NC_CUDA_CHECK(cudaStreamWaitEvent(stream, up_ev_[i], 0));
    auto& l = vw_.layers[i];
    l.wqkv.data = base + lay_.wqkv;
    l.wo.data   = base + lay_.wo;
    l.w13.data  = base + lay_.w13;
    l.w2.data   = base + lay_.w2;
    l.attn_norm = reinterpret_cast<__nv_bfloat16*>(base + lay_.attn_norm);
    l.ffn_norm  = reinterpret_cast<__nv_bfloat16*>(base + lay_.ffn_norm);
    return true;
}

void AfVisionStreamer::release(int layer, cudaStream_t stream) {
    NC_CUDA_CHECK(cudaEventRecord(done_ev_[static_cast<size_t>(layer)], stream));
    {
        std::lock_guard<std::mutex> lk(mu_);
        released_ = layer;
        cv_.notify_all();
    }
    if (static_cast<size_t>(layer) + 1 == pieces_.size()) {
        if (reader_.joinable()) reader_.join();
        active_   = false;
        last_use_ = std::chrono::steady_clock::now();
    }
}

void AfVisionStreamer::idle() {
    if (!cached_ || active_) return;
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - last_use_).count() < idle_s_) return;
    drop_cached();
}

void AfVisionStreamer::drop_cached() {
    if (active_) return;
    uint64_t freed = 0;
    for (size_t i = 0; i < keep_.size(); ++i) {
        if (keep_[i] == nullptr) continue;
        NC_CUDA_CHECK(cudaEventSynchronize(done_ev_[i]));  // rank 0 does not wait for the end of an encode
        cudaFree(keep_[i]);
        std::lock_guard<std::mutex> lk(mu_);
        keep_[i] = nullptr;
        freed += slot_bytes_;
    }
    if (freed != 0) {
        std::printf("[vision] Freed %.0f MiB of cached encoder layers.\n", static_cast<double>(freed) / 1048576.0);
        std::fflush(stdout);
    }
}

} // namespace nc
