// Session bookkeeping of the scheduler that works on engine state: page growth, eviction and stored prefixes. The decisions
// are made by the host only functions in af_page_plan.h and af_sched_policy.h.

#include "nc_engine.h"

#include "af_knobs.h"
#include "af_page_plan.h"
#include "af_sched_policy.h"

#include <algorithm>
#include <chrono>
#include <thread>

namespace nc {

namespace {

// Does `b` continue `a`: same tokens and images up to the end of `a`?
bool extends(const PrefixCheckpoint& b, const PrefixCheckpoint& a) {
    return b.len > a.len && b.numeric_mode_tag == a.numeric_mode_tag && b.tokens.size() >= a.tokens.size() &&
           b.image_spans.size() >= a.image_spans.size() &&
           std::equal(a.image_spans.begin(), a.image_spans.end(), b.image_spans.begin()) &&
           std::equal(a.tokens.begin(), a.tokens.end(), b.tokens.begin());
}

} // namespace

PoolView NemoChonkEngine::af_pool_view() const {
    return {kv_pool_.refcount.data(), kv_pool_.page_capacity, kv_pool_.free_page_count()};
}

std::vector<PrefixView> NemoChonkEngine::af_prefix_views(bool find_superseded) const {
    std::vector<PrefixView> v(global_prefixes_.size());
    for (size_t i = 0; i < v.size(); ++i) {
        const PrefixCheckpoint& e = global_prefixes_[i];
        if (e.len <= 0) continue;
        v[i].len     = e.len;
        v[i].lru     = e.lru_seq;
        v[i].pinned  = e.af_pins > 0;
        v[i].pages   = e.pages.data();
        v[i].n_pages = static_cast<int>(e.pages.size());
        if (find_superseded && e.af_kind == static_cast<uint8_t>(PrefixKind::INTERMEDIATE)) {
            for (const auto& longer : global_prefixes_) {
                if ((longer.af_kind == static_cast<uint8_t>(PrefixKind::INTERMEDIATE) ||
                     longer.af_kind == static_cast<uint8_t>(PrefixKind::FORCED)) &&
                    extends(longer, e)) {
                    v[i].superseded = true;
                    break;
                }
            }
        }
    }
    return v;
}

bool NemoChonkEngine::af_make_room(int want, bool yield) {
    if (kv_pool_.free_page_count() >= want) return true;
    GrowthPlan plan = plan_page_growth(af_pool_view(), af_prefix_views(), want, af(AF_EVICT_POLICY) != 0);
    // [AF:SESSION_DISK] a session never waits for the disk
    while (!plan.ok && yield && af_disk_yield()) plan = plan_page_growth(af_pool_view(), af_prefix_views(), want, af(AF_EVICT_POLICY) != 0);
    // [/AF]
    if (!plan.ok) return false;
    for (int i : plan.evict) clear_global_prefix_entry(global_prefixes_[i]);
    return kv_pool_.free_page_count() >= want;
}

bool NemoChonkEngine::af_evict_one() {
    const int i = pick_prefix_victim(af_pool_view(), af_prefix_views(), EvictFor::PAGES, af(AF_EVICT_POLICY) != 0);
    if (i < 0) return false;
    clear_global_prefix_entry(global_prefixes_[i]);
    return true;
}

int NemoChonkEngine::af_prefix_target() const {
    for (int i = 0; i < static_cast<int>(global_prefixes_.size()); ++i) {
        if (global_prefixes_[i].len <= 0 && global_prefixes_[i].af_pins == 0) return i;  // pinned: being read from disk
    }
    return pick_prefix_victim(af_pool_view(), af_prefix_views(), EvictFor::ENTRY, af(AF_EVICT_POLICY) != 0);
}

// A row of the text was damaged. The recurrent state keeps NaN for good while later rows can look healthy again, so nobody knows since
// when it was there. A prefix that stayed would fail every request that starts from it.
int NemoChonkEngine::af_forget_sequence(const std::vector<int>& toks, const std::vector<ImageSpanKey>& spans) {
    if (af_disk_) af_disk_forget_text(toks, spans);  // [AF:SESSION_DISK] first, it still knows what is being written [/AF]
    int n = 0;
    for (auto& e : global_prefixes_) {
        if (e.len <= 0 || e.tokens.size() > toks.size() || e.image_spans.size() > spans.size() ||
            !std::equal(e.image_spans.begin(), e.image_spans.end(), spans.begin()) || !std::equal(e.tokens.begin(), e.tokens.end(), toks.begin())) continue;
        clear_global_prefix_entry(e);
        ++n;
    }
    return n;
}

bool NemoChonkEngine::af_tail_shared(int slot, int pos) const {
    const auto& sp = kv_pool_.slot_pages[slot];
    const int lp = (pos - 1) / kv_pool_.page_tokens();
    return pos > 0 && lp < static_cast<int>(sp.size()) && kv_pool_.refcount[sp[lp]] > 1u;
}

AdmitLimits NemoChonkEngine::af_admit_limits(const KvPagePool& pool, int max_seq_len) {
    AdmitLimits lim;
    lim.page_tokens     = pool.page_tokens();
    lim.capacity_pages  = pool.page_capacity;
    lim.max_seq_len     = max_seq_len;
    lim.out_reserve     = af(AF_ADMIT_OUT);
    lim.slot_max_tokens = af(AF_SLOT_MAX_TOKENS);
    return lim;
}

// Moves the request to admit now to the front of the queue. False: none can start yet, or the queue is empty. Requests whose
// client has left and requests that can never run go to `ended`. The caller holds queue_mu_.
bool NemoChonkEngine::af_admit_front(int active_sessions, int owed_pages, std::vector<ConcurrentRequest>& ended) {
    auto end = [&](size_t i, std::string why) {
        ended.push_back(std::move(pending_queue_[i]));
        ended.back().af_q.stats.prompt_tokens = static_cast<int>(ended.back().prompt_ids.size());
        ended.back().af_q.stats.error = std::move(why);
        pending_queue_.erase(pending_queue_.begin() + static_cast<std::ptrdiff_t>(i));
        pending_requests_.store(static_cast<int>(pending_queue_.size()), std::memory_order_relaxed);
    };
    if (af(AF_CANCEL_PROBE)) {
        for (size_t i = 0; i < pending_queue_.size();) {
            if (pending_queue_[i].cancelled && pending_queue_[i].cancelled()) end(i, "cancelled");
            else ++i;
        }
    }
    if (!af(AF_ADMIT_PAGES)) return !pending_queue_.empty();

    const AdmitLimits lim = af_admit_limits(kv_pool_, weights_.rt.max_seq_len);
    size_t look = 0;  // requests that wait in front of i
    size_t head = pending_queue_.size();
    for (size_t i = 0; i < pending_queue_.size();) {
        ConcurrentRequest& r = pending_queue_[i];
        if (af_disk_holds(r)) { ++i; continue; }  // [AF:SESSION_DISK] its prefix comes from disk, others may start [/AF]
        head = std::min(head, i);
        const auto at = pending_queue_.begin() + static_cast<std::ptrdiff_t>(i);
        if (r.prompt_ids.empty()) {
            std::rotate(pending_queue_.begin(), at, at + 1);
            return true;
        }
        af_match_prefix(r);
        AdmitState st;
        st.active_sessions = active_sessions;
        st.free_pages      = kv_pool_.free_page_count();
        st.owed_pages      = owed_pages + af_disk_owed(r.af_q.id);
        st.reclaimable     = active_sessions > 0 ? reclaimable_pages(af_pool_view(), af_prefix_views(false), r.af_q.match_idx) : 0;
        std::string why;
        const Admit verdict = admit_request({static_cast<int>(r.prompt_ids.size()), r.params.max_tokens - r.af_q.generated, r.af_q.match_len}, st, lim, &why);
        if (verdict == Admit::REJECT) { end(i, why); continue; }
        const bool in_line = af_disk_in_line(r, verdict == Admit::YES);  // [AF:SESSION_DISK] waits for the pages of its stored prefix [/AF]
        if (verdict == Admit::YES && !in_line) {
            // One page now, for the copy of the matched prefix's last page
            PrefixCheckpoint* m = r.af_q.match_idx >= 0 ? &global_prefixes_[r.af_q.match_idx] : nullptr;
            if (m != nullptr) ++m->af_pins;
            const bool room = af_make_room(1);
            if (m != nullptr) --m->af_pins;
            if (room || active_sessions == 0) {
                std::rotate(pending_queue_.begin(), at, at + 1);
                return true;
            }
        }
        const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - pending_queue_[head].af_q.since).count();
        if (static_cast<int>(++look) > af(AF_ADMIT_BYPASS) || waited > 10.0) return false;
        ++i;
    }
    return false;
}

void NemoChonkEngine::af_end_queue(const char* why, std::vector<ConcurrentRequest>& ended) {
    for (auto& r : pending_queue_) {
        r.af_q.stats.prompt_tokens = static_cast<int>(r.prompt_ids.size());
        r.af_q.stats.error = why;
        ended.push_back(std::move(r));
    }
    pending_queue_.clear();
    pending_requests_.store(0, std::memory_order_relaxed);
}

void NemoChonkEngine::af_request_stop(std::atomic<bool>& stop_flag) {
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        stop_flag = true;
    }
    queue_cv_.notify_all();
}

bool NemoChonkEngine::af_drain(double seconds) {
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        af_draining_ = true;
    }
    queue_cv_.notify_all();
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    int idle = 0;  // the scheduler counts a session a moment after it has taken it from the queue
    while (idle < 3) {
        idle = (active_sessions_ == 0 && pending_requests_ == 0 && !af_disk_busy()) ? idle + 1 : 0;
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return true;
}

void NemoChonkEngine::af_wide_swap(int row0, int rows, bool back) {
    if (rows <= 0) return;
    if (tp_.active() && tp_.is_master()) {
        TpCmdHeader hdr{};
        hdr.op = static_cast<uint32_t>(TpOp::AF_WIDE_SWAP);
        hdr.a  = row0;
        hdr.b  = rows;
        hdr.c  = back ? 1 : 0;
        tp_.send_cmd(hdr);
    }
    const size_t row = static_cast<size_t>(weights_.cfg.num_residual_streams) * weights_.cfg.dim;
    __nv_bfloat16* wide = scratch_.wide_streams + row0 * row;
    __nv_bfloat16* keep = scratch_.cursor_wide_streams + row0 * row;
    NC_CUDA_CHECK(cudaMemcpyAsync(back ? wide : keep, back ? keep : wide, rows * row * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                  main_stream_));
}

} // namespace nc
