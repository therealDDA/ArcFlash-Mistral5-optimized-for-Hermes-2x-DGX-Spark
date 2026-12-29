// Session files, the engine's side: the device of the tier, and the scheduler's decisions about stored prefixes on disk.
// The kernels are in session_pages.cu, the files and threads in af_session_*.cpp.

#include "af_session_disk.h"

#include "af_knobs.h"
#include "af_peer.h"
#include "af_session_pages.h"
#include "nc_engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

extern char** environ;

namespace nc {

// Raise this by hand when a change to the kernels alters what a prefill or decode step stores by more than low order bits, or alters
// the layout of a page or of the recurrent state. The same for a new default of an upstream setting, or a new meaning of the off value of a
// knob, because the identity below has no line for them. Session files of another number are not used.
constexpr int AF_SESSION_NUMERIC_ABI = 1;

// =====================================================================================================================
// device
// =====================================================================================================================

CudaTierGpu::CudaTierGpu(int device, const KvPagePool& pool, const std::vector<PrefixCheckpoint>& entries, cudaStream_t main_stream)
    : device_(device), kv_(pool.kv_base), idx_(pool.idx_base), layer_pages_(pool.kv_layer_stride_rows() / KV_PAGE_TOKENS),
      num_layers_(pool.num_layers), main_(main_stream) {
    for (const auto& e : entries) {
        entries_.push_back({{reinterpret_cast<uint8_t*>(e.gdp_conv_state), reinterpret_cast<uint8_t*>(e.gdp_ssm_state),
                             reinterpret_cast<uint8_t*>(e.last_hidden)}});
    }
    int least = 0, greatest = 0;
    NC_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    for (auto& s : lane_) NC_CUDA_CHECK(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, least));
    auto make = [](cudaEvent_t& e) { NC_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventBlockingSync | cudaEventDisableTiming)); };
    for (auto& e : ready_) make(e);
    for (auto& e : tail_) make(e);
    for (auto& lane : fence_) for (auto& e : lane) make(e);
}

CudaTierGpu::~CudaTierGpu() {
    for (auto s : lane_) if (s) { cudaStreamSynchronize(s); cudaStreamDestroy(s); }
    for (auto e : ready_) if (e) cudaEventDestroy(e);
    for (auto e : tail_) if (e) cudaEventDestroy(e);
    for (auto& lane : fence_) for (auto e : lane) if (e) cudaEventDestroy(e);
    if (host_) cudaFreeHost(host_);
}

void CudaTierGpu::attach() { NC_CUDA_CHECK(cudaSetDevice(device_)); }

uint8_t* CudaTierGpu::alloc_host(size_t bytes) {
    if (cudaHostAlloc(&host_, bytes + SESS_BLOCK, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();  // or the next check after a launch would find this error
        host_ = nullptr;
        return nullptr;
    }
    host_bytes_ = bytes;
    return reinterpret_cast<uint8_t*>(sess_round(reinterpret_cast<uintptr_t>(host_)));
}

void CudaTierGpu::mark(int ticket) { NC_CUDA_CHECK(cudaEventRecord(ready_[ticket], main_)); }
void CudaTierGpu::begin(Lane lane, int ticket) { NC_CUDA_CHECK(cudaStreamWaitEvent(lane_[lane], ready_[ticket], 0)); }
void CudaTierGpu::fence(Lane lane, int buf) { NC_CUDA_CHECK(cudaEventRecord(fence_[lane][buf], lane_[lane])); }
void CudaTierGpu::wait(Lane lane, int buf) { NC_CUDA_CHECK(cudaEventSynchronize(fence_[lane][buf])); }

bool CudaTierGpu::sound() const { return !af_peer_failed(); }

void CudaTierGpu::join(Lane lane) {
    NC_CUDA_CHECK(cudaEventRecord(tail_[lane], lane_[lane]));
    NC_CUDA_CHECK(cudaStreamWaitEvent(main_, tail_[lane], 0));
}

void CudaTierGpu::gather(Lane lane, const uint32_t* phys, int n, uint8_t* dst, size_t stride) {
    launch_kv_pages_gather(kv_, idx_, layer_pages_, num_layers_, phys, n, dst, stride, lane_[lane]);
    NC_CUDA_CHECK(cudaGetLastError());
}

void CudaTierGpu::scatter(Lane lane, const uint8_t* src, size_t stride, const uint32_t* phys, int n) {
    launch_kv_pages_scatter(kv_, idx_, layer_pages_, num_layers_, phys, n, src, stride, lane_[lane]);
    NC_CUDA_CHECK(cudaGetLastError());
}

void CudaTierGpu::state(Lane lane, int entry, SessSection what, uint64_t off, uint8_t* host, size_t n, bool to_host) {
    uint8_t* dev = entries_[static_cast<size_t>(entry)].part[what - SEC_CONV] + off;
    NC_CUDA_CHECK(cudaMemcpyAsync(to_host ? host : dev, to_host ? dev : host, n, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, lane_[lane]));
}

// =====================================================================================================================
// identity
// =====================================================================================================================
namespace {

// Upstream settings that say where, when or how fast something runs, those of the HTTP server, which can be in the environment here too,
// and secrets. Everything else that starts with NC_ counts as numerics.
bool ignored_env(const std::string& name) {
    for (const char* n : {"NC_TP_RANK", "NC_TP_MASTER", "NC_TP_MASTER_PORT", "NC_TP_SPIN", "NC_KV_POOL_PAGES", "NC_PREFIX_GLOBAL_LRU",
                          "NC_SPARK_MEM_RESERVE_GIB", "NC_STEP_PROFILE", "NC_PREFILL_PROFILE", "NC_PREFILL_CURSOR_LOG", "NC_PV_TELEMETRY",
                          "NC_RDMA_PROXY_CPU", "NC_RDMA_HCAS", "NC_RDMA_HOP_TS", "NC_STREAM_PRIO", "NC_ASYNC_IPC", "NC_ADMISSION_CREDIT_PCT",
                          "NC_PREFILL_QUANTUM_MS", "NC_PACKED_COALESCE_MS", "NC_DUMP_MTP_H", "NC_DUMP_MTP_H_MAX", "NC_ALLOW_LOCAL_IMAGES",
                          "NC_ALLOW_REMOTE_IMAGES", "NC_MAX_BODY_BYTES", "NC_MAX_IMAGE_BYTES", "NC_DEFAULT_MAX_TOKENS", "NC_MAX_OUTPUT_TOKENS",
                          "NC_DEFAULT_REASONING_EFFORT", "NC_THINKING_BUDGET", "NC_IPC_TIMEOUT", "NC_DIRECT_PREFIX_CACHE", "NC_HTTP_WORKER_ID",
                          "NC_DROP_OLD_REASONING"}) {
        if (name == n) return true;
    }
    for (const char* w : {"KEY", "TOKEN", "SECRET", "PASSW", "CREDENTIAL"}) if (name.find(w) != std::string::npos) return true;
    const std::string timing = "NC_PREFILL_CURSOR_";
    return name.compare(0, timing.size(), timing) == 0 && name.size() > 3 && name.compare(name.size() - 3, 3, "_MS") == 0;
}

void complain(const char* why) {
    std::fprintf(stderr, "[session] off: %s\n", why);
    std::fflush(stderr);
}

// The fixes that stored bytes rely on. Without them an entry can change after it was published, or two images can share a name.
const char* missing_fix() {
    if (!af(AF_ORDERED_UPLOAD)) return "AF_ORDERED_UPLOAD";
    if (!af(AF_KV_TXN)) return "AF_KV_TXN";
    if (!af(AF_COW_STRICT)) return "AF_COW_STRICT";
    if (!af(AF_TURN_CKPT)) return "AF_TURN_CKPT";
    if (!af(AF_IMG_SHA)) return "AF_IMG_SHA";
    if (!af(AF_ADMIT_PAGES)) return "AF_ADMIT_PAGES";
    return nullptr;
}

std::vector<SessSpan> to_disk(const std::vector<ImageSpanKey>& v) {
    std::vector<SessSpan> out;
    for (const auto& s : v) out.push_back({s.start_pos, s.end_pos, s.num_tokens, 0, s.hash, s.hash2});
    return out;
}
std::vector<ImageSpanKey> from_disk(const std::vector<SessSpan>& v) {
    std::vector<ImageSpanKey> out;
    for (const auto& s : v) out.push_back({s.start, s.end, s.tokens, s.h1, s.h2});
    return out;
}

// Does the stored prefix `a` begin `b`?
bool begins(const PrefixCheckpoint& a, const PrefixCheckpoint& b) {
    return a.len < b.len && a.numeric_mode_tag == b.numeric_mode_tag && a.image_spans.size() <= b.image_spans.size() &&
           std::equal(a.image_spans.begin(), a.image_spans.end(), b.image_spans.begin()) &&
           std::equal(a.tokens.begin(), a.tokens.end(), b.tokens.begin());
}

struct TierWire { uint64_t job; CkptRef ref; int32_t pages; int32_t pad; };  // then u32 physical ids and, for a read, u8 skip marks

} // namespace

// =====================================================================================================================
// start, both ranks
// =====================================================================================================================

void NemoChonkEngine::af_disk_start() {
    if (!af(AF_SESSION_DISK)) return;
    const RuntimeConfig& rt = weights_.rt;
    if (af_str(AF_SESSION_DIR).empty()) return complain("AF_SESSION_DIR is not set");
    if (!paged_kv_enabled_ || rt.tp_world > 2 || (rt.tp_world == 2 && !tp_.active())) return complain("it needs paged KV on one or two ranks");
    if (const char* fix = missing_fix()) return complain((std::string(fix) + "=1 is needed").c_str());
    if (global_prefixes_.size() < 12) return complain("it needs NC_PREFIX_GLOBAL_LRU=12 or more");

    const SequenceState& st = slots_[0];
    TierConfig c;
    c.dir               = af_str(AF_SESSION_DIR);
    c.shape.rank        = rt.tp_world > 1 ? tp_.rank() : 0;
    c.shape.world       = rt.tp_world;
    c.shape.page_tokens = kv_pool_.page_tokens();
    c.shape.split       = kv_pool_.page_tokens() == KV_PAGE_TOKENS ? 0 : 1;
    c.shape.page_bytes  = static_cast<uint32_t>(kv_pool_.num_layers * (KV_PAGE_BYTES + INDEXER_PAGE_BYTES));
    c.shape.conv        = static_cast<uint64_t>(st.n_gdp_layers) * st.conv_layer_elems() * sizeof(__nv_bfloat16);
    c.shape.ssm         = static_cast<uint64_t>(st.n_gdp_layers) * st.ssm_layer_elems() * sizeof(float);
    c.shape.hidden      = static_cast<uint64_t>(weights_.cfg.dim) * sizeof(__nv_bfloat16);
    c.page_capacity     = kv_pool_.page_capacity;
    c.budget            = static_cast<uint64_t>(af(AF_SESSION_DISK_GIB)) << 30;
    c.floor             = static_cast<uint64_t>(af(AF_SESSION_DISK_FLOOR_GIB)) << 30;
    c.lanes             = static_cast<int>(af(AF_SESSION_LANES));
    c.dedup             = static_cast<int>(af(AF_SESSION_DEDUP));
    c.max_writes        = static_cast<int>(af(AF_SESSION_MAX_WRITES));
    c.max_restores      = static_cast<int>(af(AF_SESSION_MAX_RESTORES));
    c.staging           = static_cast<size_t>(af(AF_SESSION_STAGING_MIB)) << 20;
    c.cpus              = af_str(AF_SESSION_CPUS);
    c.listen_fd         = tp_.af_listen_fd();
    c.host              = rt.tp_master;
    c.port              = rt.tp_master_port;

    IdentityText common, own;
    common.add("format", SESS_FORMAT);
    common.add("numeric_abi", AF_SESSION_NUMERIC_ABI);
    common.add("world", c.shape.world);
    common.add("split", c.shape.split);
    common.add("page_tokens", c.shape.page_tokens);
    common.add("page_bytes", c.shape.page_bytes);
    common.add("kv_layers", kv_pool_.num_layers);
    common.add("gdp_layers", st.n_gdp_layers);
    common.add("gdp_heads", st.n_gdp_heads);
    common.add("conv", static_cast<int64_t>(c.shape.conv));
    common.add("ssm", static_cast<int64_t>(c.shape.ssm));
    common.add("hidden", static_cast<int64_t>(c.shape.hidden));
    common.add("mode_tag", prefill_numeric_mode_tag_);
    // A different free-memory budget can change which decode weights were used.
    if (af_fq3p5_pairs_) common.add("fq3p5_pairs", static_cast<int64_t>(af_fq3p5_pairs_));
    common.add("mtp", rt.mtp_steps > 0 ? 1 : 0);
    common.add("model_tag", af_str(AF_SESSION_MODEL_TAG));
    for (int i = 0; i < static_cast<int>(AfKnob::COUNT_); ++i) {
        const AfKnob k = static_cast<AfKnob>(i);
        if (af_session_knob(k)) common.add(af_info(k).name, af_get(k));
    }
    // Upstream's settings are here at any value, also at their default. Their defaults stand all over its code, some follow the GPU, the model
    // or another setting (NC_GDP_WY_PERSIST, NC_FITQ2_MOE_M64_L2MODE, NC_DENSE_PREFILL_FUSE), and nothing here could tell. mode_tag, which is
    // always there, has the prefill switches and weight formats that came out of settings, defaults and command line.
    std::map<std::string, std::string> env;
    for (char** e = environ; *e != nullptr; ++e) {
        const std::string s = *e;
        const size_t eq = s.find('=');
        if (s.compare(0, 3, "NC_") == 0 && eq != std::string::npos && !ignored_env(s.substr(0, eq))) env[s.substr(0, eq)] = s.substr(eq + 1);
    }
    for (const auto& kv : env) own.add(kv.first, kv.second);
    c.identity = [common, own, model_dir = rt.model_dir, strict = af(AF_SESSION_STRICT_BUILD) != 0](std::string& common_out, std::string& own_out) mutable {
        if (strict) {
            const std::string build = file_digest("/proc/self/exe");
            if (build.empty()) return std::string("the engine's own file cannot be read");
            common.add("build", build);
        }
        const std::string model = model_digest(model_dir);
        own.add("model", model);
        common_out = common.text();
        own_out    = own.text();
        return model.empty() ? "the model files in " + model_dir + " cannot be read" : std::string();
    };

    int device = 0;
    NC_CUDA_CHECK(cudaGetDevice(&device));
    kv_pool_.page_uid.assign(static_cast<size_t>(kv_pool_.page_capacity), 0);
    auto d = std::make_shared<AfSessionDisk>();
    d->gpu      = std::make_unique<CudaTierGpu>(device, kv_pool_, global_prefixes_, main_stream_);
    d->numerics = af_session_numerics(prefill_numeric_mode_tag_);
    d->keep_all = af_str(AF_SESSION_KEEP) == "all";
    d->start_by = AfSessionDisk::Clock::now() + std::chrono::milliseconds(af(AF_SESSION_RESTORE_MS));
    std::function<void()> wake;
    if (c.shape.rank == 0) {
        wake = [this, p = d.get()] {
            { std::lock_guard<std::mutex> lk(queue_mu_); p->woken = true; }
            queue_cv_.notify_all();
        };
    }
    d->tier = std::make_unique<SessionTier>(c, *d->gpu, wake);
    d->tier->start();
    af_mem_note("sessions", d->gpu->host_bytes());
    af_disk_ = std::move(d);
}

// Rank 1, from the command loop
void NemoChonkEngine::af_disk_command(const TpCmdHeader& hdr, const std::vector<uint8_t>& payload) {
    TierWire w;
    if (!af_disk_ || payload.size() < sizeof(w)) return;
    std::memcpy(&w, payload.data(), sizeof(w));
    if (hdr.op == static_cast<uint32_t>(TpOp::AF_TIER_CANCEL)) return af_disk_->tier->cancel(w.job);
    const bool read = hdr.op == static_cast<uint32_t>(TpOp::AF_TIER_RESTORE);
    const size_t n = static_cast<size_t>(std::max(0, w.pages));
    if (payload.size() != sizeof(w) + n * (read ? 5 : 4) || hdr.a < 0 || hdr.a >= static_cast<int>(global_prefixes_.size())) return;
    std::vector<uint32_t> phys(n);
    std::memcpy(phys.data(), payload.data() + sizeof(w), n * 4);
    for (uint32_t p : phys) if (p >= static_cast<uint32_t>(kv_pool_.page_capacity)) return;
    if (!read) return af_disk_->tier->follow_persist(w.job, hdr.a, hdr.b, std::move(phys));
    const uint8_t* skip = payload.data() + sizeof(w) + n * 4;
    af_disk_->tier->follow_restore(w.job, w.ref, hdr.a, std::move(phys), std::vector<uint8_t>(skip, skip + n));
}

// =====================================================================================================================
// scheduler thread of rank 0
// =====================================================================================================================

void NemoChonkEngine::af_disk_tell(TpOp op, uint64_t job, int entry, int len, const CkptRef& ref, const std::vector<uint32_t>& phys,
                                   const std::vector<uint8_t>& skip) {
    if (!tp_.active()) return;
    const TierWire w{job, ref, static_cast<int32_t>(phys.size()), 0};
    std::vector<uint8_t> body(sizeof(w) + phys.size() * 4 + skip.size());
    std::memcpy(body.data(), &w, sizeof(w));
    if (!phys.empty()) std::memcpy(body.data() + sizeof(w), phys.data(), phys.size() * 4);
    if (!skip.empty()) std::memcpy(body.data() + sizeof(w) + phys.size() * 4, skip.data(), skip.size());
    TpCmdHeader hdr{};
    hdr.op = static_cast<uint32_t>(op);
    hdr.a  = entry;
    hdr.b  = len;
    hdr.payload_bytes = static_cast<uint32_t>(body.size());
    tp_.send_cmd(hdr, body.data());
}

// After this both ranks launch no more copies for the job, and what the main streams run later comes after those that were launched
void NemoChonkEngine::af_disk_cancel(uint64_t job) {
    af_disk_->tier->cancel(job);
    af_disk_tell(TpOp::AF_TIER_CANCEL, job, 0, 0, {}, {}, {});
}

// The entry is about to be cleared. Nobody may still copy from it or into it.
void NemoChonkEngine::af_disk_forget(PrefixCheckpoint& e) {
    AfSessionDisk& d = *af_disk_;
    const int idx = static_cast<int>(&e - global_prefixes_.data());
    if (idx < 0 || idx >= static_cast<int>(global_prefixes_.size())) return;
    for (auto& w : d.writes) {
        if (w.entry != idx) continue;
        if (!w.copied) { af_disk_cancel(w.job); --e.af_pins; }
        w = {w.job, -1, true};
    }
    for (size_t i = 0; i < d.reads.size();) {
        if (d.reads[i].entry != idx) { ++i; continue; }
        if (!d.reads[i].ready) af_disk_cancel(d.reads[i].job);
        --e.af_pins;
        d.reads.erase(d.reads.begin() + static_cast<std::ptrdiff_t>(i));
    }
    const bool wanted = e.af_disk == DiskCopy::WANTED;
    e.af_disk = DiskCopy::NO;
    if (!wanted) return;
    // A longer one may have been left out because this one was to be written
    bool instead = false;
    for (int i = 0; i < static_cast<int>(global_prefixes_.size()); ++i) {
        const PrefixCheckpoint& o = global_prefixes_[static_cast<size_t>(i)];
        if (i == idx || o.af_disk != DiskCopy::NO || !begins(e, o)) continue;
        af_disk_published(i);
        instead |= o.af_disk == DiskCopy::WANTED;
    }
    if (!instead) ++d.missed;
}

// The files of a damaged text go too, or the same request would start from them again. Requests that wait for one of them are computed
// from the beginning.
void NemoChonkEngine::af_disk_forget_text(const std::vector<int>& toks, const std::vector<ImageSpanKey>& spans) {
    AfSessionDisk& d = *af_disk_;
    const std::vector<CkptRef> gone = d.tier->forget(toks, to_disk(spans));
    for (size_t i = d.reads.size(); i-- > 0;) {  // clearing an entry takes its read out
        if (d.reads[i].ready || std::find(gone.begin(), gone.end(), d.reads[i].ref) == gone.end()) continue;
        clear_global_prefix_entry(global_prefixes_[static_cast<size_t>(d.reads[i].entry)]);
        d.read_gone = AfSessionDisk::Clock::now();
    }
}

// A prefix was stored in entry `idx`, or found there again. Does it go to disk?
void NemoChonkEngine::af_disk_published(int idx) {
    if (!af_disk_ || af_disk_->off) return;
    PrefixCheckpoint& e = global_prefixes_[static_cast<size_t>(idx)];
    if (e.af_disk != DiskCopy::NO || e.len < af(AF_SESSION_DISK_MIN) || (!e.mtp_valid && weights_.rt.mtp_steps > 0)) return;
    if (missing_fix() != nullptr || af_session_numerics(prefill_numeric_mode_tag_) != af_disk_->numerics) return;
    if (!af_disk_->keep_all) {
        const bool between = e.af_kind == static_cast<uint8_t>(PrefixKind::INTERMEDIATE);
        const int64_t gain = between ? af(AF_SESSION_CKPT_EVERY) : af(AF_SESSION_MIN_GAIN);
        if (gain == 0) return;
        if (between && e.len < gain) return;
        for (const auto& o : global_prefixes_) {
            if (o.len > 0 && o.af_disk != DiskCopy::NO && e.len - o.len < gain && begins(o, e)) return;
        }
    }
    e.af_disk = DiskCopy::WANTED;
    af_disk_->busy = true;
    af_disk_->woken = true;  // one more round before the scheduler sleeps, which starts to write
}

bool NemoChonkEngine::af_disk_begin_write(int idx) {
    PrefixCheckpoint& e = global_prefixes_[static_cast<size_t>(idx)];
    SessionTier::Persist p;
    p.entry     = idx;
    p.tokens    = e.tokens;
    p.spans     = to_disk(e.image_spans);
    p.kind      = e.af_kind;
    p.mtp_valid = e.mtp_valid;
    p.mode_tag  = e.numeric_mode_tag;
    p.phys      = e.pages;
    for (uint32_t phys : e.pages) p.uids.push_back(kv_pool_.page_uid[phys]);
    const uint64_t job = af_disk_->tier->persist(std::move(p));
    if (job == 0) return false;
    af_disk_tell(TpOp::AF_TIER_PERSIST, job, idx, e.len, {}, e.pages, {});
    ++e.af_pins;
    e.af_disk = DiskCopy::WRITING;
    af_disk_->writes.push_back({job, idx, false});
    return true;
}

// Starts to read `ref` for request `at` of the queue. PAGES: later, when there are pages for it and for the requests before it.
// GONE: look it up again. NEVER: waiting would not help.
NemoChonkEngine::AfDiskStart NemoChonkEngine::af_disk_begin_read(size_t at, const CkptRef& ref, int len, int active_sessions, int owed_pages) {
    AfSessionDisk& d = *af_disk_;
    const ConcurrentRequest& r = pending_queue_[at];
    // Pages that are in RAM with the same bytes are shared. Take them first, so that nothing below evicts them.
    const std::vector<int64_t> have = d.tier->resident(ref, kv_pool_.page_uid, kv_pool_.refcount);
    const int n_pages = pages_for_tokens(len, kv_pool_.page_tokens());
    if (static_cast<int>(have.size()) != n_pages - 1) return AfDiskStart::GONE;  // just deleted
    int shared = 0;
    for (int64_t p : have) if (p >= 0) { kv_pool_.inc_ref(static_cast<uint32_t>(p)); ++shared; }

    // Requests that come first keep the pages they wait for and the prefixes they will use. Without this a read could take the pages that
    // the head of the queue needs, while the request it is for may not pass the head. AF_ADMIT_BYPASS lets some pass, as in af_admit_front().
    const AdmitLimits lim = af_admit_limits(kv_pool_, weights_.rt.max_seq_len);
    auto ask = [&](const ConcurrentRequest& q, int cached) { return AdmitAsk{static_cast<int>(q.prompt_ids.size()), q.params.max_tokens - q.af_q.generated, cached}; };
    std::vector<int> pinned;
    int first = 0, first_pages = 0;
    bool strict = false;
    for (size_t i = 0; i < at; ++i) {
        ConcurrentRequest& q = pending_queue_[i];
        if (q.prompt_ids.empty() || (q.af_q.disk && q.af_q.disk->state == AfDiskAsk::READING)) continue;  // the latter are in owed_pages
        af_match_prefix(q);
        if (admit_request(ask(q, q.af_q.match_len), {}, lim) == Admit::REJECT) continue;
        if (first == 0) strict = std::chrono::duration<double>(AfSessionDisk::Clock::now() - q.af_q.since).count() > 10.0;
        ++first;
        first_pages += std::max(0, admit_need_pages(ask(q, 0), lim) - q.af_q.match_len / lim.page_tokens);
        if (q.af_q.match_idx >= 0) pinned.push_back(q.af_q.match_idx);
    }
    if (!strict && first <= af(AF_ADMIT_BYPASS)) first = first_pages = 0;
    for (int i : pinned) ++global_prefixes_[static_cast<size_t>(i)].af_pins;
    auto undo = [&](AfDiskStart why) {
        for (int i : pinned) --global_prefixes_[static_cast<size_t>(i)].af_pins;
        for (int64_t p : have) if (p >= 0) kv_pool_.dec_ref(static_cast<uint32_t>(p));
        return why;
    };

    AdmitState st;
    st.active_sessions = active_sessions + first;
    st.free_pages      = kv_pool_.free_page_count();
    st.owed_pages      = owed_pages + first_pages;
    st.reclaimable     = st.active_sessions > 0 ? reclaimable_pages(af_pool_view(), af_prefix_views(false)) : 0;
    const Admit verdict = admit_request(ask(r, shared * lim.page_tokens), st, lim);
    if (verdict == Admit::REJECT) return undo(AfDiskStart::NEVER);
    if (verdict != Admit::YES) return undo(AfDiskStart::PAGES);
    bool room = af_make_room(n_pages - shared, false);
    // The head of the queue, and nothing runs. Prefixes that are being copied to disk are free in a moment. One that was read for a request
    // behind this one stays until that request starts, which cannot be before this one.
    if (st.active_sessions == 0 && std::all_of(d.writes.begin(), d.writes.end(), [](const auto& w) { return w.copied; }))
        while (!room && af_disk_yield()) room = af_make_room(n_pages - shared, false);
    const int idx = room ? af_prefix_target() : -1;
    if (idx < 0) return undo(st.active_sessions == 0 && d.writes.empty() && d.reads.empty() ? AfDiskStart::NEVER : AfDiskStart::PAGES);
    for (int i : pinned) --global_prefixes_[static_cast<size_t>(i)].af_pins;
    PrefixCheckpoint& e = global_prefixes_[static_cast<size_t>(idx)];
    clear_global_prefix_entry(e);

    std::vector<uint8_t>  skip(static_cast<size_t>(n_pages), 0);
    std::vector<uint64_t> uids;
    for (int i = 0; i < n_pages; ++i) {
        const bool here = i + 1 < n_pages && have[static_cast<size_t>(i)] >= 0;
        const uint32_t phys = here ? static_cast<uint32_t>(have[static_cast<size_t>(i)]) : kv_pool_.alloc_page();
        skip[static_cast<size_t>(i)] = here;
        e.pages.push_back(phys);
        uids.push_back(kv_pool_.page_uid[phys]);
    }
    const uint64_t job = d.tier->restore(ref, idx, e.pages, skip, uids);
    if (job == 0) { clear_global_prefix_entry(e); return AfDiskStart::GONE; }
    af_disk_tell(TpOp::AF_TIER_RESTORE, job, idx, len, ref, e.pages, skip);
    ++e.af_pins;
    e.af_disk = DiskCopy::READING;
    d.reads.push_back({job, idx, ref, len, false, AfSessionDisk::Clock::now()});
    return AfDiskStart::STARTED;
}

void NemoChonkEngine::af_disk_events(uint64_t& lru) {
    AfSessionDisk& d = *af_disk_;
    for (auto& ev : d.tier->poll()) {
        const auto w = std::find_if(d.writes.begin(), d.writes.end(), [&](const auto& x) { return x.job == ev.job; });
        const auto r = std::find_if(d.reads.begin(), d.reads.end(), [&](const auto& x) { return x.job == ev.job; });
        if (r != d.reads.end()) d.read_end = AfSessionDisk::Clock::now();
        switch (ev.type) {
        case TierEvent::READY: break;
        case TierEvent::COPIED:
            if (w == d.writes.end() || w->copied) break;
            --global_prefixes_[static_cast<size_t>(w->entry)].af_pins;
            w->copied = true;
            break;
        case TierEvent::STORED:
        case TierEvent::NOT_STORED:
            if (w == d.writes.end()) break;
            if (w->entry >= 0) {
                PrefixCheckpoint& e = global_prefixes_[static_cast<size_t>(w->entry)];
                if (!w->copied) { af_disk_cancel(w->job); --e.af_pins; }  // the other rank did not say that it is done
                // One that does not fit is not tried again. After other failures the tier pauses.
                e.af_disk = ev.type == TierEvent::STORED ? DiskCopy::STORED : ev.err == TierErr::FULL ? DiskCopy::NO : DiskCopy::WANTED;
            }
            d.writes.erase(w);
            break;
        case TierEvent::RESTORED: {
            if (r == d.reads.end()) break;
            PrefixCheckpoint& e = global_prefixes_[static_cast<size_t>(r->entry)];
            TierRestored& got = *ev.data;
            // The numerics may have been changed by an admin command since the read began
            if (got.mode_tag != prefill_numeric_mode_tag_ || af_session_numerics(prefill_numeric_mode_tag_) != d.numerics || static_cast<int>(got.tokens.size()) != r->len) {
                clear_global_prefix_entry(e);
                break;
            }
            e.len              = r->len;
            e.tokens           = std::move(got.tokens);
            e.image_spans      = from_disk(got.spans);
            e.mtp_valid        = got.mtp_valid != 0;
            e.numeric_mode_tag = got.mode_tag;
            e.af_kind          = got.kind;
            e.lru_seq          = lru++;
            e.af_disk          = DiskCopy::STORED;
            r->ready           = true;  // the pin stays until the requests have started
            ++af_prefix_epoch_;
            std::printf("[session] read %d tokens from disk in %.0f ms\n", r->len,
                        std::chrono::duration<double, std::milli>(AfSessionDisk::Clock::now() - r->since).count());
            std::fflush(stdout);
            break;
        }
        case TierEvent::NOT_RESTORED: {
            if (r == d.reads.end()) break;
            const uint64_t job = r->job;
            // The next best prefix may be intact
            for (auto& q : pending_queue_) {
                if (q.af_q.disk && q.af_q.disk->job == job && ev.err == TierErr::DAMAGED && ++q.af_q.disk->tries < 2) q.af_q.disk->state = AfDiskAsk::OPEN;
            }
            clear_global_prefix_entry(global_prefixes_[static_cast<size_t>(r->entry)]);  // cancels the read
            break;
        }
        case TierEvent::OFF:
            d.off = true;
            for (size_t i = d.reads.size(); i-- > 0;) {  // clearing an entry takes its read out
                if (!d.reads[i].ready) clear_global_prefix_entry(global_prefixes_[static_cast<size_t>(d.reads[i].entry)]);
            }
            for (const auto& x : d.writes) if (x.entry >= 0 && !x.copied) { af_disk_cancel(x.job); --global_prefixes_[static_cast<size_t>(x.entry)].af_pins; }
            d.writes.clear();
            for (auto& e : global_prefixes_) e.af_disk = DiskCopy::NO;
            break;
        }
    }
}

// Once per round of the scheduler, before it admits requests. The caller holds queue_mu_.
void NemoChonkEngine::af_disk_round(int active_sessions, int owed_pages, uint64_t& lru) {
    if (!af_disk_) return;
    AfSessionDisk& d = *af_disk_;
    using State = AfDiskAsk::State;
    const auto now = AfSessionDisk::Clock::now();
    d.woken = false;
    af_disk_events(lru);
    const bool usable = !d.off && missing_fix() == nullptr && af_session_numerics(prefill_numeric_mode_tag_) == d.numerics;
    const bool may_read = usable && !d.closing;
    const auto longest = std::chrono::milliseconds(af(AF_SESSION_RESTORE_MS));
    const int64_t gain = af(AF_SESSION_MIN_GAIN);

    // Requests whose read has ended, or that have waited long enough. The time counts from the last read that came to its end, so that the
    // last of many requests does not give up on a disk that works.
    for (auto& q : pending_queue_) {
        AfDiskAsk* a = q.af_q.disk.get();
        if (a == nullptr || a->state == State::OPEN || a->state == State::DONE) continue;
        const bool late = a->state != State::PAGES && now - std::max(a->since, d.read_end) > longest;
        if (a->state == State::READING) {
            const auto r = std::find_if(d.reads.begin(), d.reads.end(), [&](const auto& x) { return x.job == a->job; });
            if (r != d.reads.end() && (r->ready || (!late && may_read))) continue;
            // One that had to give its pages back starts again when there is room, but not for ever
            const bool again = r == d.reads.end() && std::find(d.yielded.begin(), d.yielded.end(), a->job) != d.yielded.end() && ++a->yields < 4;
            a->state = again ? State::OPEN : State::DONE;
            a->pages = 0;
            a->job = 0;
            a->tier_epoch = 0;
        } else if (late || !may_read) {
            a->state = State::DONE;
        }
    }
    d.yielded.clear();
    // Reads that nobody waits for any more
    for (size_t i = 0; i < d.reads.size();) {
        const auto r = d.reads[i];
        if (std::any_of(pending_queue_.begin(), pending_queue_.end(), [&](const auto& q) { return q.af_q.disk && q.af_q.disk->job == r.job; })) { ++i; continue; }
        PrefixCheckpoint& e = global_prefixes_[static_cast<size_t>(r.entry)];
        if (r.ready) { --e.af_pins; d.reads.erase(d.reads.begin() + static_cast<std::ptrdiff_t>(i)); }
        else { clear_global_prefix_entry(e); d.read_gone = now; }
    }

    // Look the queue up in the index, and start to read what the first ones need. Who comes behind one that waits for pages waits too.
    int in_line = 0;
    for (size_t at = 0; at < std::min<size_t>(64, pending_queue_.size()) && may_read; ++at) {
        ConcurrentRequest& q = pending_queue_[at];
        const int n = static_cast<int>(q.prompt_ids.size());
        if (n < af(AF_SESSION_DISK_MIN) || q.af_score) continue;
        if (q.af_q.disk && (q.af_q.disk->state == State::READING || q.af_q.disk->state == State::DONE)) continue;
        af_match_prefix(q);
        if (n - q.af_q.match_len < gain) { if (q.af_q.disk) q.af_q.disk->state = State::OPEN; continue; }
        if (!q.af_q.disk) af_disk_prepare(q);  // a reply that was parked
        AfDiskAsk& a = *q.af_q.disk;
        auto wait = [&] { if (a.state != State::WAIT) { a.state = State::WAIT; a.since = now; } };
        if (!d.tier->ready()) {
            if (now < d.start_by) wait();
            else a.state = State::OPEN;
            continue;
        }
        const bool room = d.tier->can_restore();
        const uint64_t epoch = d.tier->epoch();
        if (a.state == State::OPEN && a.tier_epoch == epoch && a.ram_epoch == af_prefix_epoch_) continue;
        if (a.state == State::WAIT && !room) {
            // Only reads that were given up are left, so the disk hangs. One that has just ended is still busy with the manifest.
            if (d.reads.empty() && now - std::max({a.since, d.read_gone, d.read_end}) > std::chrono::seconds(1)) a.state = State::DONE;
            continue;
        }
        const bool full = now < d.quiet_until || in_line > af(AF_ADMIT_BYPASS);
        if (a.state == State::PAGES && full) { ++in_line; continue; }
        SessionTier::Hit hit;
        if (!d.tier->find(a.keys, q.prompt_ids.data(), n, a.spans, q.af_q.match_len + static_cast<int>(gain) - 1, hit)) {
            a.state      = State::OPEN;
            a.tier_epoch = epoch;
            a.ram_epoch  = af_prefix_epoch_;
            continue;
        }
        auto r = std::find_if(d.reads.begin(), d.reads.end(), [&](const auto& x) { return x.ref == hit.ref; });
        if (r == d.reads.end()) {
            if (!room) { wait(); continue; }
            const AfDiskStart s = full ? AfDiskStart::PAGES
                                       : af_disk_begin_read(at, hit.ref, hit.len, active_sessions, owed_pages + af_disk_owed(q.af_q.id));
            if (s == AfDiskStart::GONE) wait();
            if (s == AfDiskStart::NEVER) a.state = State::DONE;
            if (s == AfDiskStart::PAGES) {
                if (a.state != State::PAGES) a.cold_since = {};
                a.state = State::PAGES;
                a.gain  = hit.len - q.af_q.match_len;
                ++in_line;
            }
            if (s != AfDiskStart::STARTED) continue;
            r = d.reads.end() - 1;
        }
        if (a.state != State::WAIT) a.since = now;
        a.state = State::READING;
        a.job   = r->job;
        a.pages = std::max(0, admit_need_pages({n, q.params.max_tokens - q.af_q.generated, 0}, af_admit_limits(kv_pool_, weights_.rt.max_seq_len)) -
                                  hit.len / kv_pool_.page_tokens());
    }

    // Writes, the latest prefix first
    while (usable && d.tier->can_persist()) {
        int best = -1;
        for (int i = 0; i < static_cast<int>(global_prefixes_.size()); ++i) {
            const auto& e = global_prefixes_[static_cast<size_t>(i)];
            if (e.len > 0 && e.af_disk == DiskCopy::WANTED && (best < 0 || e.lru_seq > global_prefixes_[static_cast<size_t>(best)].lru_seq)) best = i;
        }
        if (best < 0 || !af_disk_begin_write(best)) break;
    }
    const bool wanted = std::any_of(global_prefixes_.begin(), global_prefixes_.end(), [](const auto& e) { return e.af_disk == DiskCopy::WANTED; });
    d.busy   = !d.writes.empty() || (wanted && usable && d.tier->can_persist());
    d.pinned = static_cast<int>(d.reads.size() + std::count_if(d.writes.begin(), d.writes.end(), [](const auto& w) { return !w.copied; }));
}

// Is the request waiting for the disk?
bool NemoChonkEngine::af_disk_holds(const ConcurrentRequest& r) const {
    const AfDiskAsk* a = r.af_q.disk.get();
    if (a == nullptr || (a->state != AfDiskAsk::WAIT && a->state != AfDiskAsk::READING)) return false;
    if (a->state == AfDiskAsk::WAIT) return true;
    for (const auto& x : af_disk_->reads) if (x.job == a->job) return !x.ready;
    return true;  // given up a moment ago, the next round lets it go
}

// Does the request wait for the pages that its stored prefix needs? It then keeps its place in line, and requests behind it wait too.
// `could_start`: there is room to compute it without the prefix. That can only be when many of its pages are in RAM already or while
// other prefixes are being copied to disk. It does not wait longer for the read than the read saves, at a guessed 3 tokens per ms.
bool NemoChonkEngine::af_disk_in_line(ConcurrentRequest& r, bool could_start) const {
    AfDiskAsk* a = r.af_q.disk.get();
    if (a == nullptr || a->state != AfDiskAsk::PAGES) return false;
    const auto now = AfSessionDisk::Clock::now();
    if (!could_start || now < af_disk_->quiet_until) { a->cold_since = {}; return true; }
    if (a->cold_since == AfSessionDisk::Clock::time_point{}) a->cold_since = now;
    if (now - a->cold_since < std::chrono::milliseconds(std::min<int64_t>(af(AF_SESSION_RESTORE_MS), a->gain / 3))) return true;
    a->state = AfDiskAsk::DONE;
    return false;
}

// Pages that requests with a read will need when they start, except request `id`
int NemoChonkEngine::af_disk_owed(uint64_t id) const {
    int n = 0;
    for (const auto& q : pending_queue_) if (q.af_q.disk && q.af_q.id != id && q.af_q.disk->state == AfDiskAsk::READING) n += q.af_q.disk->pages;
    return n;
}

// The pool has run out. Unpins one prefix that holds pages of its own: first one that is being written, then one that was read and
// whose request has not started, then one that is being read. False if there is none.
bool NemoChonkEngine::af_disk_yield() {
    if (!af_disk_) return false;
    AfSessionDisk& d = *af_disk_;
    auto entry = [&](int i) -> PrefixCheckpoint& { return global_prefixes_[static_cast<size_t>(i)]; };
    auto worse = [&](int a, int b) {  // is `a` a better one to give up than `b`? The older one is.
        const auto& e = entry(a);
        return std::any_of(e.pages.begin(), e.pages.end(), [&](uint32_t p) { return kv_pool_.refcount[p] == 1; }) && (b < 0 || e.lru_seq < entry(b).lru_seq);
    };
    int best = -1;
    for (size_t i = 0; i < d.writes.size(); ++i) {
        if (!d.writes[i].copied && worse(d.writes[i].entry, best < 0 ? -1 : d.writes[static_cast<size_t>(best)].entry)) best = static_cast<int>(i);
    }
    if (best >= 0) {
        const auto w = d.writes.begin() + best;
        af_disk_cancel(w->job);
        --entry(w->entry).af_pins;
        entry(w->entry).af_disk = DiskCopy::WANTED;
        d.writes.erase(w);
        return true;
    }
    for (const bool ready : {true, false}) {
        for (size_t i = 0; i < d.reads.size(); ++i) {
            if (d.reads[i].ready == ready && worse(d.reads[i].entry, best < 0 ? -1 : d.reads[static_cast<size_t>(best)].entry)) best = static_cast<int>(i);
        }
        if (best < 0) continue;
        const auto r = d.reads.begin() + best;
        d.yielded.push_back(r->job);
        d.quiet_until = AfSessionDisk::Clock::now() + std::chrono::milliseconds(500);
        if (ready) { --entry(r->entry).af_pins; d.reads.erase(r); }
        else clear_global_prefix_entry(entry(r->entry));
        return true;
    }
    return false;
}

// Is it time to store a long prompt that is not finished? A chunk ends at `pos`.
bool NemoChonkEngine::af_disk_due(int pos, int published) const {
    return af_disk_ && !af_disk_->off && af(AF_SESSION_CKPT_EVERY) > 0 && pos - published >= af(AF_SESSION_CKPT_EVERY);
}

bool NemoChonkEngine::af_disk_woken() const { return af_disk_ && af_disk_->woken; }
bool NemoChonkEngine::af_disk_busy() const { return af_disk_ && af_disk_->busy; }

// No session is active. If requests wait for the disk, sleeps until something happens, at most 5 ms.
void NemoChonkEngine::af_disk_wait() {
    if (!af_disk_) return;
    std::unique_lock<std::mutex> lk(queue_mu_);
    if (std::none_of(pending_queue_.begin(), pending_queue_.end(), [&](const auto& q) {
            return af_disk_holds(q) || (q.af_q.disk && q.af_q.disk->state == AfDiskAsk::PAGES); })) return;
    queue_cv_.wait_for(lk, std::chrono::milliseconds(5), [&] { return af_disk_woken(); });
}

// The scheduler has ended all sessions. Waits for the files that are being written.
void NemoChonkEngine::af_disk_flush(uint64_t& lru) {
    if (!af_disk_) return;
    AfSessionDisk& d = *af_disk_;
    const auto end = AfSessionDisk::Clock::now() + std::chrono::milliseconds(af(AF_SESSION_FLUSH_MS));
    std::unique_lock<std::mutex> lk(queue_mu_);
    d.closing = true;
    for (;;) {
        af_disk_round(0, 0, lru);
        if (!d.busy || AfSessionDisk::Clock::now() >= end) break;
        queue_cv_.wait_for(lk, std::chrono::milliseconds(50), [&] { return af_disk_woken(); });
    }
    if (d.busy) std::fprintf(stderr, "[session] stopping before %zu prefixes were written\n", d.writes.size());
}

// Any thread. Hashing a long prompt takes milliseconds, so the thread that brings a request does it.
void NemoChonkEngine::af_disk_prepare(ConcurrentRequest& req) const {
    const int n = static_cast<int>(req.prompt_ids.size());
    if (!af_disk_ || n < af(AF_SESSION_DISK_MIN) || req.af_score) return;  // a score needs every row computed
    auto a = std::make_shared<AfDiskAsk>();
    a->spans = to_disk(af_image_spans(req));
    extend_page_keys(req.prompt_ids.data(), n, a->spans, kv_pool_.page_tokens(), a->keys);
    req.af_q.disk = std::move(a);
}

std::string NemoChonkEngine::af_disk_metrics() const {
    if (!af_disk_) return "";
    const TierStats s = af_disk_->tier->stats();
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "\"session_disk\":{\"ready\":%s,\"checkpoints\":%llu,\"segments\":%llu,\"bytes\":%llu,\"writes_total\":%llu,"
                  "\"write_failures_total\":%llu,\"write_bytes_total\":%llu,\"evicted_total\":%llu,\"restores_total\":%llu,"
                  "\"restore_failures_total\":%llu,\"restored_tokens_total\":%llu,\"restore_ms_total\":%.0f,\"jobs\":%d,\"pinned_prefixes\":%d,\"evicted_before_write_total\":%d}",
                  s.ready ? "true" : "false", static_cast<unsigned long long>(s.checkpoints), static_cast<unsigned long long>(s.segments),
                  static_cast<unsigned long long>(s.bytes), static_cast<unsigned long long>(s.writes),
                  static_cast<unsigned long long>(s.write_failures), static_cast<unsigned long long>(s.write_bytes),
                  static_cast<unsigned long long>(s.evicted), static_cast<unsigned long long>(s.restores),
                  static_cast<unsigned long long>(s.restore_failures), static_cast<unsigned long long>(s.restored_tokens), s.restore_ms, s.jobs,
                  af_disk_->pinned.load(), af_disk_->missed.load());
    return buf;
}

} // namespace nc
