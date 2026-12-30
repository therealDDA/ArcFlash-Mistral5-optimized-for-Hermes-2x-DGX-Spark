#include "af_sched_policy.h"

#include <algorithm>

#include "af_page_plan.h"

namespace nc {

int admit_need_pages(const AdmitAsk& ask, const AdmitLimits& lim) {
    int64_t out    = std::max(1, std::min(std::max(0, ask.max_tokens), std::max(1, lim.out_reserve)));
    int64_t tokens = static_cast<int64_t>(ask.prompt_len) + out + 8;
    if (lim.max_seq_len > 0) tokens = std::min<int64_t>(tokens, lim.max_seq_len);
    return pages_for_tokens(tokens, lim.page_tokens) + 1;
}

Admit admit_request(const AdmitAsk& ask, const AdmitState& st, const AdmitLimits& lim, std::string* why) {
    auto say = [&](const std::string& s) { if (why != nullptr) *why = s; };
    // A prompt of max_seq_len - 1 tokens plus its 1st sampled token fills max_seq_len exactly.
    if (lim.max_seq_len > 0 && static_cast<int64_t>(ask.prompt_len) + 1 > lim.max_seq_len) {
        say("context_length_exceeded: the prompt is " + std::to_string(ask.prompt_len) + " tokens and the context window " +
            std::to_string(lim.max_seq_len));
        return Admit::REJECT;
    }
    if (lim.slot_max_tokens > 0 && ask.prompt_len > lim.slot_max_tokens) {
        say("context_length_exceeded: the prompt is " + std::to_string(ask.prompt_len) + " tokens and the limit per request " +
            std::to_string(lim.slot_max_tokens));
        return Admit::REJECT;
    }
    const int least = pages_for_tokens(static_cast<int64_t>(ask.prompt_len) + 8, lim.page_tokens);
    if (least > lim.capacity_pages) {
        say("context_exceeds_pool: the prompt is " + std::to_string(ask.prompt_len) + " tokens and the KV pool holds " +
            std::to_string(static_cast<int64_t>(lim.capacity_pages) * lim.page_tokens));
        return Admit::REJECT;
    }
    if (st.active_sessions == 0) return Admit::YES;
    const int fresh = admit_need_pages(ask, lim) - ask.cached_len / lim.page_tokens;
    return st.free_pages + st.reclaimable - st.owed_pages >= fresh ? Admit::YES : Admit::WAIT;
}

int pick_prefill(const std::vector<PrefillCand>& cands) {
    int best = -1;
    double best_key = 0.0;
    for (const auto& c : cands) {
        double key = static_cast<double>(c.remaining) - 1500.0 * c.waited_s;
        if (best < 0 || key < best_key) { best = c.slot; best_key = key; }
    }
    return best;
}

StallChoice pick_stalled(const std::vector<StallCand>& cands, int active_sessions) {
    StallChoice out;
    uint64_t best = 0;
    if (active_sessions > 1) {
        for (const auto& c : cands) {
            if (c.may_park && (out.slot < 0 || c.admit_seq > best)) { out.slot = c.slot; out.park = true; best = c.admit_seq; }
        }
        if (out.slot >= 0) return out;
    }
    for (const auto& c : cands) {
        if (out.slot < 0 || c.admit_seq > best) { out.slot = c.slot; best = c.admit_seq; }
    }
    return out;
}

} // namespace nc
