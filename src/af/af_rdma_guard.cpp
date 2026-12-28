#include "af_rdma_guard.h"

#include <algorithm>

namespace nc {
namespace {

// Values of RdmaOp and its flags in nc_rdma.h, which needs CUDA headers. src/rdma_mesh.cpp asserts that they agree.
constexpr uint32_t OP_MASK = 0xFFu, OP_ALLREDUCE = 0u, OP_RS = 5u, FORCE_1RAIL = 0x100u;

uint64_t load(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }

} // namespace

void RdmaGuard::init(const View& v, const Limits& l) {
    *this = RdmaGuard();
    v_    = v;
    lim_  = l;
}

uint64_t RdmaGuard::first_missing(uint64_t next_seq, int* peer, int* rail) const {
    for (uint64_t s = next_seq > SLOTS ? next_seq - SLOTS : 1; s < next_seq; ++s) {
        const int   slot = static_cast<int>(s % SLOTS);
        const Post* po   = v_.post[slot];
        if (load(&po->seq) != s) continue;
        const uint32_t raw  = __atomic_load_n(&po->op, __ATOMIC_RELAXED);
        const uint32_t op   = raw & OP_MASK;
        const bool     mesh = op == OP_ALLREDUCE || op == OP_RS;
        // Gather and broadcast: rank 0 talks to every worker and a worker only to rank 0. What is still outstanding after
        // our own doorbell is the payload or an acknowledgement, and both start on rail 0.
        const bool dual = mesh && v_.rails >= 2 && (raw & FORCE_1RAIL) == 0u &&
                          __atomic_load_n(&po->nbytes, __ATOMIC_RELAXED) >= v_.dual_rail_bytes;
        for (int p = 0; p < v_.world; ++p) {
            if (p == v_.rank || (!mesh && v_.rank != 0 && p != 0)) continue;
            for (int r = 0; r < (dual ? 2 : 1); ++r) {
                if (load(v_.wait[slot][p][r]) >= s) continue;
                if (peer) *peer = p;
                if (rail) *rail = r;
                return s;
            }
        }
    }
    return 0;
}

RdmaGuard::Verdict RdmaGuard::tick(int64_t now_ms, uint64_t next_seq, const Send& send) {
    if (last_tick_ >= 0) clock_ms_ += std::clamp<int64_t>(now_ms - last_tick_, 0, lim_.probe_ms);
    last_tick_ = now_ms;
    const int64_t now = clock_ms_;
    if (next_seq != idle_seq_) { idle_seq_ = next_seq; idle_ms_ = now; }
    for (int p = 0; p < v_.world; ++p) {
        if (p == v_.rank) continue;
        const uint64_t q = load(v_.probe[p]);
        if (q == answered_[p]) continue;
        const uint64_t id = q & ID_MASK;
        if (send(p, 0, true, MARK | (id << 40) | ((next_seq - 1) & SEQ_MASK))) answered_[p] = q;
    }

    int peer = -1, rail = -1;
    const uint64_t s = first_missing(next_seq, &peer, &rail);
    if (s != stall_seq_ || (s != 0 && peer != peer_)) {
        stall_seq_ = s;
        peer_      = peer;
        since_ms_  = heard_ms_ = now;
        asked_ms_  = now;
        posted_ms_ = -1;
        first_id_  = ask_id_ + 1;
    }
    if (s == 0) return testing_ && lim_.stall_ms > 0 && now - idle_ms_ >= lim_.stall_ms ? Verdict::STALLED : Verdict::OK;
    rail_ = rail;
    const int64_t waited = now - since_ms_;
    if (waited < lim_.probe_ms) return Verdict::OK;

    if (now - asked_ms_ >= lim_.probe_ms) {
        bool sent = true;
        for (int r = 0; r < v_.rails; ++r) sent = send(peer, r, false, MARK | ((ask_id_ + 1) & ID_MASK)) && sent;
        if (sent) ++ask_id_;
        asked_ms_ = now;
    }
    const uint64_t w  = load(v_.reply[peer]);
    if ((w & MARK) != 0 && w != reply_seen_ && current(w)) {
        reply_seen_  = w;
        heard_ms_    = now;
        peer_posted_ = w & SEQ_MASK;
        if (peer_posted_ < s) posted_ms_ = -1;
        else if (posted_ms_ < 0) posted_ms_ = now;
    }
    if (posted_ms_ >= 0 && now - posted_ms_ >= std::max(RETRY_MS, 10 * lim_.probe_ms)) return Verdict::LOST;
    if (lim_.silent_ms > 0 && now - heard_ms_ >= lim_.silent_ms) return Verdict::SILENT;
    const bool started = floor_ == 0 || peer_posted_ > floor_;
    if (lim_.stall_ms > 0 && waited >= lim_.stall_ms && started) return Verdict::STALLED;
    return Verdict::OK;
}

uint64_t RdmaGuard::follow(uint64_t next_seq) const {
    for (int i = 0; i < SLOTS; ++i) next_seq = std::max(next_seq, load(&v_.post[i]->seq) + 1);
    return next_seq;
}

void RdmaGuard::release(uint64_t next_seq, bool old_phase) const {
    for (int b = 0; b < 2; ++b) __atomic_store_n(v_.tx_done[b], MARK, __ATOMIC_RELEASE);
    for (uint64_t s = next_seq > 3 ? next_seq - 3 : 1; s <= next_seq; ++s) {
        const uint64_t val = (s == next_seq && old_phase && s > SLOTS) ? s - SLOTS : s;
        for (int p = 0; p < v_.world; ++p) {
            if (p == v_.rank) continue;
            for (int r = 0; r < RAILS; ++r) __atomic_store_n(v_.wait[s % SLOTS][p][r], val, __ATOMIC_RELEASE);
        }
    }
}

std::string RdmaGuard::status() const {
    if (stall_seq_ == 0) return "no new collective for " + std::to_string(clock_ms_ - idle_ms_) + " ms, the last one was " + std::to_string(idle_seq_ - 1);
    std::string t = "collective " + std::to_string(stall_seq_) + " has waited " + std::to_string(clock_ms_ - since_ms_) +
                    " ms for rank " + std::to_string(peer_) + " rail " + std::to_string(rail_);
    if (reply_seen_ != 0 && current(reply_seen_))
        t += ", which last answered " + std::to_string(clock_ms_ - heard_ms_) + " ms ago and has posted " + std::to_string(peer_posted_);
    else
        t += ", which has not answered";
    return t;
}

} // namespace nc
