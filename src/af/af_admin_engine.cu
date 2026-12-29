// Socket commands of ArcFlash that need the engine: knob changes at idle, clearing prefixes, draining, scoring, health fields.
// The protocol is described in include/af_admin.h.
#include "af_admin.h"
#include "af_knobs.h"
#include "af_score.h"
#include "nc_engine.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <limits>
#include <thread>

namespace nc {

namespace {

constexpr int SCORE_ROWS = 32;   // rows per LM head call, the size of the logits buffer

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::string knob_state() {
    char b[80];
    std::snprintf(b, sizeof(b), "\"epoch\":%u,\"digest\":\"%016llx\"", af_epoch(), static_cast<unsigned long long>(af_digest()));
    return b;
}

void print_change(int rank, const AfKnobWire* w, size_t n) {
    std::string out = "[af] knobs changed, rank " + std::to_string(rank) + " " + knob_state();
    for (size_t i = 0; i < n; ++i) {
        if (w[i].id < 0 || w[i].id >= static_cast<int>(AfKnob::COUNT_)) continue;
        out += std::string(" ") + af_info(static_cast<AfKnob>(w[i].id)).name + "=" + std::to_string(w[i].value);
    }
    std::printf("%s\n", out.c_str());
    std::fflush(stdout);
}

} // namespace

// ---- socket thread ----------------------------------------------------------------------------------------------------------------

bool NemoChonkEngine::af_has_vision() const {
    // Upstream looks at the weights of rank 0, which has none when the encoder is on rank 1
    return af(AF_HEALTH) ? has_vision_ : (weights_.vision && weights_.vision->loaded);
}

std::string NemoChonkEngine::af_health_fields() const {
    if (af(AF_HEALTH) == 0) return "";
    std::string out = ",\"af_admin\":1,\"af_progress\":" + std::to_string(af_progress_count());
    if (tp_.active()) out += ",\"af_idle_ms\":" + std::to_string(af_idle_ms());
    out += ",\"af_epoch\":" + std::to_string(af_epoch()) + ",\"af_runtime_knobs\":" + std::to_string(af(AF_ALLOW_RUNTIME_KNOBS)) +
           ",\"af_score\":" + std::to_string(af(AF_SCORE)) + ",\"af_score_gap\":1";
    char b[48];
    std::snprintf(b, sizeof(b), ",\"af_digest\":\"%016llx\"", static_cast<unsigned long long>(af_digest()));
    out += b;
    if (af(AF_PF_PACK)) {
        out += ",\"af_packed_passes\":" + std::to_string(af_packed_passes_.load(std::memory_order_relaxed)) +
               ",\"af_packed_lanes\":" + std::to_string(af_packed_lanes_.load(std::memory_order_relaxed)) +
               ",\"af_packed_faults\":" + std::to_string(af_packed_faults_.load(std::memory_order_relaxed));
    }
    return out;
}

bool NemoChonkEngine::af_wait_idle(double seconds) {
    const auto t0 = std::chrono::steady_clock::now();
    while (true) {
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            if (pending_queue_.empty() && active_sessions_.load(std::memory_order_relaxed) == 0) return true;
        }
        if (ms_since(t0) >= seconds * 1000.0) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

std::string NemoChonkEngine::af_admin(const std::string& line) {
    const AfCommand c = af_parse_command(line);
    if (!c.error.empty()) return af_error_reply(c.error);
    const auto wake = [this] {
        { std::lock_guard<std::mutex> lk(queue_mu_); }   // the scheduler is either before its test of pending() or already waiting
        queue_cv_.notify_all();
    };

    if (c.name == "knobs" && !c.has_set) {
        std::string list;
        const std::string dump = af_dump(true);
        for (size_t at = 0; at < dump.size();) {
            const size_t end = dump.find('\n', at), eq = dump.find('=', at);
            list += (list.empty() ? "" : ",") + af_json_str(dump.substr(at, eq - at)) + ":" + af_json_str(dump.substr(eq + 1, end - eq - 1));
            at = end + 1;
        }
        return "{\"ok\":true," + knob_state() + ",\"knobs\":{" + list + "}}\n";
    }
    if (c.name == "knobs" || c.name == "clear_prefixes") {
        if (af(AF_ALLOW_RUNTIME_KNOBS) == 0) return af_error_reply("needs AF_ALLOW_RUNTIME_KNOBS=1 at the start");
        AfAdminQueue::Job job;
        if (c.name == "knobs") {
            job.kind = AfAdminQueue::Job::KNOBS;
            const std::string why = af_check_set(c.set, job.set);
            if (!why.empty()) return af_error_reply(why);
        }
        return af_admin_.submit(std::move(job), c.seconds > 0 ? c.seconds : 120.0, wake);
    }
    if (c.name == "drain") {
        bool refusing = false;
        const bool idle = af_try_drain(*this, c.seconds > 0 ? c.seconds : 30.0, refusing, 0);
        return std::string("{\"ok\":true,\"idle\":") + (idle ? "true" : "false") + ",\"refusing\":" + (refusing ? "true" : "false") + "}\n";
    }
    if (c.name == "score") {
        if (af(AF_SCORE) == 0) return af_error_reply("needs AF_SCORE=1 at the start");
        const int n = static_cast<int>(c.ids.size());
        if (n < 2 || n >= weights_.rt.max_seq_len) return af_error_reply("ids must hold 2 to " + std::to_string(weights_.rt.max_seq_len - 1) + " tokens");
        for (int id : c.ids) if (id < 0 || id >= weights_.cfg.vocab_size) return af_error_reply("token " + std::to_string(id) + " is not in the vocabulary");
        // An ordinary request, so that exactly the prefill path of a user's request is judged. The scheduler fills the sink chunk by chunk.
        auto sink = std::make_shared<AfScoreSink>();
        sink->nll.assign(static_cast<size_t>(n - 1), std::numeric_limits<float>::quiet_NaN());
        sink->top.assign(static_cast<size_t>(n - 1), -1);
        if (c.gap) sink->gap.assign(sink->nll.size(), std::numeric_limits<float>::quiet_NaN());
        auto done = std::make_shared<std::promise<GenerationStats>>();
        auto got = done->get_future();
        ConcurrentRequest req;
        req.af_score = sink;
        req.prompt_ids = c.ids;
        req.params.max_tokens = 1;
        req.params.temperature = 0.0f;
        req.params.greedy = true;
        req.on_token = [](int) { return true; };
        req.on_done = [done](const GenerationStats& s) { done->set_value(s); };
        enqueue_request(std::move(req));
        if (got.wait_for(std::chrono::duration<double>(c.seconds > 0 ? c.seconds : 3600.0)) != std::future_status::ready) {
            return af_error_reply("no result in time");
        }
        const GenerationStats s = got.get();
        return af_score_reply(*sink, s.cached_tokens, s.prefill_ms, c.top);
    }
    return af_error_reply("unknown command " + c.name);
}

// ---- scheduler thread -------------------------------------------------------------------------------------------------------------

void NemoChonkEngine::af_run_admin() {
    af_admin_.run([this](AfAdminQueue::Job& job) {
        NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
        bool clear = job.kind == AfAdminQueue::Job::CLEAR;
        bool same = true;
        if (job.kind == AfAdminQueue::Job::KNOBS) {
            const uint32_t epoch = af_epoch() + 1;
            if (tp_.active()) {
                TpCmdHeader hdr{};
                hdr.op = AF_OP_KNOBS;
                hdr.a  = static_cast<int32_t>(job.set.size());
                hdr.b  = static_cast<int32_t>(epoch);
                hdr.payload_bytes = static_cast<uint32_t>(job.set.size() * sizeof(AfKnobWire));
                same = tp_.send_cmd(hdr, job.set.data());
            }
            // Stored prefixes were computed with the old numerics. Dropping them is simpler and safer than telling them apart. With another
            // mode tag no request could use them, and they would keep their pages.
            const uint32_t tag = prefill_numeric_mode_tag_;
            clear = af_apply_set(job.set.data(), job.set.size());
            af_update_mode_tag();
            clear |= prefill_numeric_mode_tag_ != tag;
            af_set_epoch(epoch);
            for (int r = 1; r < tp_.world() && tp_.active(); ++r) {
                uint64_t theirs = 0;
                same = tp_.recv_from_worker(r, &theirs, sizeof(theirs)) && theirs == af_digest() && same;
            }
            print_change(tp_.rank(), job.set.data(), job.set.size());
        }
        int cleared = 0;
        if (clear) {
            // Rank 1 needs no message: it holds only state buffers that are addressed by the number of the entry
            for (auto& e : global_prefixes_) if (e.len > 0) { clear_global_prefix_entry(e); ++cleared; }
            for (auto& s : slots_) {
                for (PrefixCheckpoint* p : {&s.prompt_ckpt, &s.gen_ckpt}) if (p->len > 0) { p->len = 0; p->tokens.clear(); ++cleared; }
            }
            if (paged_kv_enabled_) {
                kv_used_tokens_.store(static_cast<int64_t>(kv_pool_.used_page_count()) * kv_pool_.page_tokens(), std::memory_order_relaxed);
            }
        }
        job.reply = same ? "{\"ok\":true," + knob_state() + ",\"cleared\":" + std::to_string(cleared) + "}\n"
                         : af_error_reply("the ranks have different knobs now, restart the pair");
    });
}

// Rows [pos, pos + n) of the prompt have their final hidden states in rows [row0, row0 + n) of final_hidden, on every rank.
void NemoChonkEngine::af_score_rows(ConcurrentRequest& req, int pos, int row0, int n) {
    AfScoreSink& s = *req.af_score;
    n = std::min(n, static_cast<int>(req.prompt_ids.size()) - 1 - pos);     // the last token has no successor in the prompt
    if (n <= 0) return;
    int32_t* d_ids = nullptr;                                               // targets, NLL, top token, optional gap
    NC_CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(n) * (s.gap.empty() ? 3 : 4) * sizeof(int32_t)));
    float*   d_nll = reinterpret_cast<float*>(d_ids + n);
    int32_t* d_top = d_ids + 2 * static_cast<size_t>(n);
    float*   d_gap = s.gap.empty() ? nullptr : reinterpret_cast<float*>(d_top + n);
    NC_CUDA_CHECK(cudaMemcpyAsync(d_ids, req.prompt_ids.data() + pos + 1, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream_));
    const int step = std::min(SCORE_ROWS, scratch_.max_logits_rows);
    for (int i = 0; i < n; i += step) {
        const int m = std::min(step, n - i);
        run_lm_head_logits(scratch_.final_hidden + static_cast<size_t>(row0 + i) * weights_.cfg.dim, m, false, 0, row0 + i);
        af_launch_score(scratch_.logits_f32, weights_.cfg.vocab_size, m, d_ids + i, d_nll + i, d_top + i, main_stream_,
                        d_gap ? d_gap + i : nullptr);
    }
    NC_CUDA_CHECK(cudaMemcpyAsync(s.nll.data() + pos, d_nll, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost, main_stream_));
    NC_CUDA_CHECK(cudaMemcpyAsync(s.top.data() + pos, d_top, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream_));
    if (d_gap) NC_CUDA_CHECK(cudaMemcpyAsync(s.gap.data() + pos, d_gap, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost, main_stream_));
    NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
    NC_CUDA_CHECK(cudaFree(d_ids));
}

// ---- worker -----------------------------------------------------------------------------------------------------------------------

bool NemoChonkEngine::af_worker_command(const TpCmdHeader& hdr, const std::vector<uint8_t>& payload) {
    if (hdr.op != AF_OP_KNOBS) return false;
    NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
    std::vector<AfKnobWire> w(payload.size() / sizeof(AfKnobWire));
    if (!w.empty()) std::memcpy(w.data(), payload.data(), w.size() * sizeof(AfKnobWire));
    af_apply_set(w.data(), w.size());
    af_update_mode_tag();
    af_set_epoch(static_cast<uint32_t>(hdr.b));
    const uint64_t digest = af_digest();
    tp_.send_to_master(&digest, sizeof(digest));
    print_change(tp_.rank(), w.data(), w.size());
    return true;
}

} // namespace nc
