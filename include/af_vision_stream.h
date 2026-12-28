#pragma once
// AF_VISION_RESIDENCY=cached and stream: the 30 encoder layers of the vision tower (3.05 GiB) come from the checkpoint file while an image
// is encoded. A reader thread fills two layer slots through pinned staging buffers and a copy stream of its own. With "cached", layers
// that fit into free memory stay loaded until no image has arrived for AF_VISION_IDLE_S seconds.
// Any read error ends the encode with an error. The encoder never runs on a layer that was not loaded completely.

#include "af_vision_plan.h"

#include <cuda_runtime.h>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace nc {

struct VisionWeights;

// One tensor of a layer: a contiguous range of a checkpoint file and its place inside the layer's block
struct AfVisionPiece {
    int      fd       = -1;
    uint64_t file_off = 0, bytes = 0, dst_off = 0;
};

// Places of the matrices inside one layer block, in the order wqkv, wo, w13, w2, attn_norm, ffn_norm
struct AfVisionLayerLayout {
    uint64_t wqkv, wo, w13, w2, attn_norm, ffn_norm, total;
    static AfVisionLayerLayout of(int hidden, int intermediate);
};

class AfVisionStreamer {
public:
    // `pieces[i]` covers layer i completely. Takes over the file descriptors. `reserve`: free memory that cached layers leave alone.
    AfVisionStreamer(VisionWeights& vw, std::vector<std::vector<AfVisionPiece>> pieces, bool cached, double idle_s, uint64_t reserve,
                     uint64_t stage_bytes = AF_VIS_STAGE_BYTES);
    ~AfVisionStreamer();
    AfVisionStreamer(const AfVisionStreamer&) = delete;
    AfVisionStreamer& operator=(const AfVisionStreamer&) = delete;

    uint64_t slot_bytes() const { return slot_bytes_; }                 // for one of the AF_VIS_SLOTS slots
    void     use_slots(void* base) { shared_slots_ = static_cast<uint8_t*>(base); }  // slots inside the scratch arena
    uint64_t bytes_held() const;                                        // slots of its own, staging and cached layers

    bool begin(std::string& err);                                       // before the first layer of an image. Ends an abandoned encode
    bool acquire(int layer, cudaStream_t stream, std::string& err);     // later work on `stream` can use the weights of `layer`
    void release(int layer, cudaStream_t stream);                       // work launched so far on `stream` is the last use of `layer`
    void idle();                                                        // frees cached layers after the idle time, call between images
    void drop_cached();

private:
    void     read_layers();
    uint8_t* room_for_layer();
    void     fail(const std::string& why);
    void     stop_reader();

    VisionWeights& vw_;
    std::vector<std::vector<AfVisionPiece>> pieces_;
    const bool     cached_;
    const double   idle_s_;
    const uint64_t reserve_, stage_bytes_;
    AfVisionLayerLayout lay_;
    uint64_t       slot_bytes_ = 0;
    uint8_t*       shared_slots_ = nullptr;
    uint8_t*       own_slots_    = nullptr;
    uint8_t*       slots_        = nullptr;
    uint8_t*       stage_[AF_VIS_STAGES] = {};
    cudaEvent_t    stage_ev_[AF_VIS_STAGES] = {};
    cudaStream_t   copy_stream_ = nullptr;
    std::vector<cudaEvent_t> up_ev_, done_ev_;
    std::vector<uint8_t*>    keep_;                                     // cached layers, nullptr = not in memory

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::thread             reader_;
    std::vector<uint8_t*>   at_;                                        // this pass: where layer i is, set when its upload is recorded
    int                     released_ = -1;                             // this pass: highest released layer
    bool                    cancel_ = false, failed_ = false, active_ = false;
    std::string             why_;
    std::chrono::steady_clock::time_point last_use_{};
};

} // namespace nc
