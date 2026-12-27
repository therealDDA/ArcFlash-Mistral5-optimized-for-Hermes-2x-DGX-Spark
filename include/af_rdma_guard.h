#pragma once
// Stall detection and GPU release for the RDMA mesh (src/rdma_mesh.cpp), kept apart from verbs and CUDA so that a host test
// can drive it with a fake clock.
//
// tick() is called by the proxy thread only while it has had no doorbell for a while, never between two collectives that
// follow each other. A missing arrival flag alone says little: the peer may still be capturing a graph. So the proxy asks.
// It writes a probe word into the slab of the peer, whose proxy answers with the number of collectives it has handed to its
// NIC. That separates four cases:
//   * the probe itself fails            the link or the peer process is gone; the completion queue reports it within seconds
//   * the peer has posted this message  it was lost or its rails do not match ours: LOST
//   * the peer has not posted it yet    a slow peer: wait, up to stall_ms. Without limit before its first collective
//   * no answer at all                  the peer process is stopped or its proxy died: SILENT after silent_ms

#include <cstdint>
#include <functional>
#include <string>

namespace nc {

class RdmaGuard {
public:
    static constexpr int SLOTS = 4, RANKS = 4, RAILS = 2;

    // Layout of the start of RdmaFlag (nc_rdma.h)
    struct Post {
        uint64_t seq;
        uint32_t nbytes;
        uint32_t op;
    };
    struct View {
        int         world = 1, rank = 0, rails = 1;
        uint32_t    dual_rail_bytes = 0;
        const Post* post[SLOTS]{};                       // own doorbells, written by the GPU
        uint64_t*   wait[SLOTS][RANKS][RAILS]{};         // arrival flags, written by the peers
        uint64_t*   tx_done[2]{};
        uint64_t*   probe[RANKS]{};                      // written by that peer: its latest question
        uint64_t*   reply[RANKS]{};                      // written by that peer: its answer to our latest question
    };
    struct Limits {
        int64_t probe_ms = 1000, silent_ms = 30000, stall_ms = 180000;   // 0 switches silent and stall off
    };
    enum class Verdict { OK, LOST, SILENT, STALLED };

    // Sends one 8 byte word to probe[own rank] or reply[own rank] in the slab of `peer`. False: try again later.
    using Send = std::function<bool(int peer, int rail, bool is_reply, uint64_t word)>;

    void init(const View& v, const Limits& l);
    // The self tests are over and `posted` collectives have run. From now on STALLED needs a peer that has posted at least one
    // more: until then it may still be loading weights, which has no useful upper limit.
    void set_limits(const Limits& l, uint64_t posted) { lim_ = l; stall_seq_ = 0; floor_ = posted; }

    // next_seq is the collective whose doorbell the proxy waits for, so next_seq - 1 was the last one posted.
    Verdict tick(int64_t now_ms, uint64_t next_seq, const Send& send);

    // First collective this rank has posted and whose flags have not all arrived, 0 if there is none.
    uint64_t first_missing(uint64_t next_seq, int* peer = nullptr, int* rail = nullptr) const;

    // Ghost peer. follow() returns the next doorbell to expect. release() writes every arrival flag a kernel can be waiting
    // for: the last three collectives and the next one, because rdma_wait_from_root waits before its rank posts. The next one
    // shares its slot with the collective four before it; `old_phase` offers that number instead, for a kernel that is late.
    uint64_t follow(uint64_t next_seq) const;
    void     release(uint64_t next_seq, bool old_phase) const;

    std::string status(int64_t now_ms) const;            // one line about the collective that is stuck

private:
    // Probe and reply words can never look like a collective number: bit 62 is always set.
    static constexpr uint64_t MARK = 1ULL << 62, SEQ_MASK = (1ULL << 40) - 1ULL;

    View     v_;
    Limits   lim_;
    uint64_t answered_[RANKS]{};
    uint64_t stall_seq_ = 0, reply_seen_ = 0, peer_posted_ = 0, floor_ = 0;
    uint32_t ask_id_ = 0, first_id_ = 0;
    int      peer_ = -1, rail_ = -1;
    int64_t  since_ms_ = 0, asked_ms_ = 0, heard_ms_ = 0, posted_ms_ = -1;
};

} // namespace nc
