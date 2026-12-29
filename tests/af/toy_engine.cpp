#include "toy_engine.h"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define private public
#include "nc_engine.h"
#undef private
#include "af_multi_decide.h"
#include "af_row_guard.h"
#include "af_session_disk.h"
#include "af_session_pages.h"
#include "nc_weights.h"

using namespace nc;

ToyCounters toy;
std::function<void(int, int, int, int)> toy_on_block;
std::function<bool()> toy_on_idle;
std::function<bool(int, int)> toy_on_nan;
int toy_slow_us = 0, toy_slow_scatter_us = 0, toy_slow_gather_us = 0;
std::atomic<int> toy_scatters{0}, toy_gathers{0};
std::function<int(bool, int, const std::string&)> toy_on_disk;

extern "C" void gpuemu_set_devices(int n);

namespace nc { int g_tp_recv_spin = 0; }

// =====================================================================================================================
// the model
// =====================================================================================================================
namespace {

const char* kPattern = "M-MEM*EMEM*EM-";
constexpr int kSmqa = 2, kReads = 8;

inline uint64_t mix(uint64_t a, uint64_t b) {
    a ^= b * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull;
    a = (a ^ (a >> 31)) * 0xBF58476D1CE4E5B9ull;
    return a ^ (a >> 29);
}
inline uint64_t embed(int tok) { return mix(0x1234567, static_cast<uint64_t>(tok)); }
inline uint64_t image_seed(int h, int w, const float* rgb, size_t n) {
    uint64_t s = mix(static_cast<uint64_t>(h), static_cast<uint64_t>(w));
    for (size_t i = 0; i < n; ++i) { uint32_t u; std::memcpy(&u, &rgb[i], 4); s = mix(s, u); }
    return s;
}
inline int target(uint64_t x, int tok) { return (x % 4 == 0) ? 100 + static_cast<int>((x >> 8) % 800) : toy_guess(tok); }
inline int read_pos(uint64_t x, int i, int pos) { return static_cast<int>(mix(x, 77 + i) % static_cast<uint64_t>(pos + 1)); }

struct Row { uint64_t x; int32_t tok, pos, kind, nan; };  // a hidden state. kind 1 = trunk, 2 = drafter
inline Row text_row(int tok, int pos) {
    if (toy_on_nan && toy_on_nan(tok, pos)) return Row{mix(embed(tok), 0xBAD), tok, pos, 0, 1};
    return Row{embed(tok), tok, pos, 0, 0};
}
inline int head(const Row& r) { return r.nan ? 0 : target(r.x, r.tok); }
struct KvRow { uint64_t x; int32_t pos, tag; };
static_assert(sizeof(Row) <= 32 && sizeof(KvRow) == 16);

const std::vector<BlockSpec>& specs() { static const auto s = parse_layer_pattern(kPattern); return s; }

} // namespace

int toy_blocks() { return static_cast<int>(specs().size()); }
int toy_guess(int tok) { return 100 + (tok * 7 + 13) % 800; }

namespace {
struct Oracle {
    std::array<uint64_t, 16> conv{}, ssm{};
    std::vector<uint64_t> kv[kSmqa];
    std::vector<uint64_t> final_x;
    std::vector<int> toks;
    void push(int tok, const uint64_t* img = nullptr) {
        uint64_t x = img ? *img : embed(tok);
        const int pos = static_cast<int>(toks.size());
        for (const auto& b : specs()) {
            if (b.mixer == MixerType::GDP) {
                const int g = b.gdp_idx;
                x = mix(mix(x, conv[g]), mix(ssm[g], g));
                conv[g] = mix(conv[g], x);
                ssm[g] = mix(ssm[g], x);
            } else {
                auto& k = kv[b.smqa_idx];
                k.push_back(x);
                uint64_t a = x;
                for (int i = 0; i < kReads; ++i) a = mix(a, k[read_pos(x, i, pos)]);
                x = a;
            }
        }
        toks.push_back(tok);
        final_x.push_back(x);
    }
    int next() const { return target(final_x.back(), toks.back()); }
};
void feed(Oracle& o, const std::vector<int>& p, const std::vector<ToyImage>& images) {
    std::vector<uint64_t> emb;
    for (const auto& im : images) {
        const uint64_t s = image_seed(im.height, im.width, im.rgb.data(), im.rgb.size());
        const int n = (im.height / 28) * (im.width / 28);
        for (int i = 0; i < n; ++i) emb.push_back(mix(s, i));
    }
    size_t e = 0;
    for (int t : p) o.push(t, (t == TOY_IMG && e < emb.size()) ? &emb[e++] : nullptr);
}
} // namespace

std::vector<int> toy_oracle(const std::vector<int>& prompt, int max_tokens, const std::vector<ToyImage>& images, ToyThink th,
                            const std::vector<int>& stop) {
    Oracle o;
    feed(o, prompt, images);
    std::vector<int> out;
    ThinkBudget tb;
    tb.init(th.budget, th.open, th.close, th.inside);
    int tok = o.next();
    while (true) {
        out.push_back(tok);
        const bool close = tb.reached(tok, static_cast<int>(out.size()), max_tokens);
        if (std::find(stop.begin(), stop.end(), tok) != stop.end() || static_cast<int>(out.size()) >= max_tokens) return out;
        o.push(tok);
        tok = close ? th.close : o.next();
    }
}

// =====================================================================================================================
// the link between the ranks: ordered commands, stream ordered collectives
// =====================================================================================================================
namespace {
struct Link {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::vector<uint8_t>> cmd, to_master, bcast;
    std::map<long, std::pair<int, uint64_t>> meet;  // collective number -> ranks seen, hash of the first one
    long meet_no[2] = {0, 0};
    int need[2] = {0, 0};                           // how many operations wait for progress of that rank
    cudaStream_t stream[2] = {};
    bool down = false;
    // Blocks an operation of `rank` until pred() holds. The pump thread of the other rank then runs that rank's queued work,
    // because with EMU_STREAMS=lazy nothing runs by itself.
    template <class P> void wait(std::unique_lock<std::mutex>& l, int rank, P pred) {
        if (pred()) return;
        ++need[1 - rank];
        cv.notify_all();
        cv.wait(l, pred);
        --need[1 - rank];
    }
};
Link& lk = *new Link;  // never destroyed, the pump threads wait in it until the process ends

void pump(int rank) {
    cudaSetDevice(rank);
    std::unique_lock<std::mutex> l(lk.m);
    while (true) {
        lk.cv.wait(l, [&] { return lk.need[rank] > 0 && lk.stream[rank]; });
        l.unlock();
        cudaStreamSynchronize(lk.stream[rank]);
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        l.lock();
    }
}

void on_stream(cudaStream_t s, std::function<void()> fn) {
    auto* f = new std::function<void()>(std::move(fn));
    cudaLaunchHostFunc(s, [](void* u) { std::unique_ptr<std::function<void()>> g(static_cast<std::function<void()>*>(u)); (*g)(); }, f);
}
void slow(long rows) {
    if (toy_slow_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(1 + rows * toy_slow_us / 1000));
}

// Both ranks have to arrive, as in a real allreduce. The hash has to agree.
void collective(int rank, cudaStream_t s, std::function<uint64_t()> hash) {
    on_stream(s, [=] {
        const uint64_t h = hash ? hash() : 0;
        std::unique_lock<std::mutex> l(lk.m);
        const long no = lk.meet_no[rank]++;
        auto& e = lk.meet[no];
        if (++e.first == 1) {
            e.second = h;
            lk.wait(l, rank, [&] { return lk.meet[no].first == 2; });
            lk.meet.erase(no);
        } else {
            if (e.second != h) ++toy.rank_diff;
            lk.cv.notify_all();
        }
    });
}
} // namespace

namespace nc {
struct RdmaMesh::Impl {};
RdmaMesh::RdmaMesh() = default;
RdmaMesh::~RdmaMesh() = default;
bool RdmaMesh::active() const { return false; }

TpCommunicator::~TpCommunicator() = default;
}  // namespace nc
static void toy_join_worker();
namespace nc {
void TpCommunicator::shutdown() { if (tp_rank_ == 0) toy_join_worker(); }  // the engine's destructor has sent SHUTDOWN
bool TpCommunicator::init(int, int, const std::string&, int) { return true; }
void TpCommunicator::allreduce_bf16_inplace(void*, size_t, cudaStream_t s, bool) { collective(tp_rank_, s, nullptr); }
void TpCommunicator::allreduce_f32_inplace(float*, size_t, cudaStream_t s) { collective(tp_rank_, s, nullptr); }
void TpCommunicator::broadcast_bf16(void* d, size_t count, cudaStream_t s) {
    const size_t n = count * 2;
    if (tp_rank_ == 0) {
        on_stream(s, [=] {
            std::vector<uint8_t> v(static_cast<uint8_t*>(d), static_cast<uint8_t*>(d) + n);
            std::lock_guard<std::mutex> l(lk.m);
            lk.bcast.push_back(std::move(v));
            lk.cv.notify_all();
        });
    } else {
        on_stream(s, [=] {
            std::unique_lock<std::mutex> l(lk.m);
            lk.wait(l, 1, [&] { return !lk.bcast.empty(); });
            if (lk.bcast.front().size() != n) {
                std::fprintf(stderr, "[toy] broadcast size %zu, expected %zu\n", lk.bcast.front().size(), n);
                std::_Exit(5);
            }
            std::memcpy(d, lk.bcast.front().data(), n);
            lk.bcast.pop_front();
        });
    }
}
void TpCommunicator::broadcast_i32(int32_t* d, size_t count, cudaStream_t s) { broadcast_bf16(d, count * 2, s); }
bool TpCommunicator::send_cmd(const TpCmdHeader& hdr, const void* payload) {
    std::vector<uint8_t> v(sizeof(hdr) + hdr.payload_bytes);
    std::memcpy(v.data(), &hdr, sizeof(hdr));
    if (hdr.payload_bytes) std::memcpy(v.data() + sizeof(hdr), payload, hdr.payload_bytes);
    std::lock_guard<std::mutex> l(lk.m);
    lk.cmd.push_back(std::move(v));
    lk.cv.notify_all();
    return true;
}
bool TpCommunicator::recv_cmd(TpCmdHeader& hdr, std::vector<uint8_t>& payload) {
    std::unique_lock<std::mutex> l(lk.m);
    lk.cv.wait(l, [&] { return !lk.cmd.empty(); });
    const auto& v = lk.cmd.front();
    std::memcpy(&hdr, v.data(), sizeof(hdr));
    payload.resize(hdr.payload_bytes);  // keeps its capacity, like the real one
    if (hdr.payload_bytes) std::memcpy(payload.data(), v.data() + sizeof(hdr), hdr.payload_bytes);
    lk.cmd.pop_front();
    return true;
}
bool TpCommunicator::send_to_master(const void* b, size_t n) {
    std::lock_guard<std::mutex> l(lk.m);
    lk.to_master.emplace_back(static_cast<const uint8_t*>(b), static_cast<const uint8_t*>(b) + n);
    lk.cv.notify_all();
    return true;
}
bool TpCommunicator::recv_from_worker(int, void* b, size_t n) {
    // Rank 1 may be blocked in a collective of work that rank 0 has only queued. A real GPU would have run it by now.
    cudaStreamSynchronize(lk.stream[0]);
    std::unique_lock<std::mutex> l(lk.m);
    lk.cv.wait(l, [&] { return !lk.to_master.empty(); });
    if (lk.to_master.front().size() != n) return false;
    std::memcpy(b, lk.to_master.front().data(), n);
    lk.to_master.pop_front();
    return true;
}

// =====================================================================================================================
// slot state access
// =====================================================================================================================
namespace {
struct View {  // everything a queued operation needs, captured when it is enqueued
    int slot = 0, row0 = 0, rows = 0, start = 0, held = 0, cap = 0, rank = 0;
    bool spec = false, graph = false;  // graph: the fused graphs write the snapshot ring also for a single row
    uint8_t *conv = nullptr, *ssm = nullptr, *rep = nullptr, *kv = nullptr, *idx = nullptr;
    const uint32_t* pt = nullptr;
    size_t conv_ring = 0, conv_layer = 0, ssm_layer = 0, rep_layer = 0, rep_row = 0, rep_bank = 0, kv_layer = 0, idx_layer = 0;
    int committed = 0, read_bank = 0, pending = 0;
    int cur = 0;  // trunk rows before this one belong to the text, later ones may be left from a rejected draft

    uint64_t& conv_at(int ring, int g) const { return *reinterpret_cast<uint64_t*>(conv + (ring % SequenceState::GDP_RING_SLOTS) * conv_ring + g * conv_layer); }
    uint64_t& ssm_at(int g) const { return *reinterpret_cast<uint64_t*>(ssm + g * ssm_layer); }
    uint64_t& rep_at(int bank, int i, int g) const { return *reinterpret_cast<uint64_t*>(rep + bank * rep_bank + i * rep_row + g * rep_layer); }
    uint8_t* row(uint8_t* base, size_t layer_bytes, size_t page_bytes, size_t row_bytes, int layer, int pos) const {
        const int lp = pos / KV_PAGE_TOKENS;
        if (rank == 0 && lp >= held) { ++toy.kv_oob; return nullptr; }
        const uint32_t phys = pt[lp];
        if (phys >= static_cast<uint32_t>(cap)) { ++toy.kv_oob; return nullptr; }
        return base + layer * layer_bytes + phys * page_bytes + (pos % KV_PAGE_TOKENS) * row_bytes;
    }
    KvRow* kv_at(int layer, int pos) const { return reinterpret_cast<KvRow*>(row(kv, kv_layer, KV_PAGE_BYTES, SPARSE_MQA_FP8_ROW_BYTES, layer, pos)); }
    KvRow* idx_at(int pos) const { return reinterpret_cast<KvRow*>(row(idx, idx_layer, INDEXER_PAGE_BYTES, INDEXER_FP8_ROW_BYTES, 0, pos)); }
};

View view_of(NemoChonkEngine& e, int slot, int row0, int rows, int start, bool spec) {
    const auto& st = e.slots_[slot];
    View v;
    v.slot = slot; v.row0 = row0; v.rows = rows; v.start = start; v.spec = spec;
    v.rank = e.tp_.rank();
    v.held = static_cast<int>(e.kv_pool_.slot_pages[slot].size());
    v.cap = e.kv_pool_.page_capacity;
    v.conv = reinterpret_cast<uint8_t*>(st.gdp_conv_ring);
    v.ssm = reinterpret_cast<uint8_t*>(st.gdp_ssm_anchor);
    v.rep = reinterpret_cast<uint8_t*>(st.gdp_ssm_replay);
    v.conv_layer = st.conv_layer_elems() * 2;
    v.conv_ring = v.conv_layer * st.n_gdp_layers;
    v.ssm_layer = st.ssm_layer_elems() * 4;
    v.rep_layer = st.ssm_replay_layer_floats() * 4;
    v.rep_row = v.rep_layer * st.n_gdp_layers;
    v.rep_bank = v.rep_row * SequenceState::GDP_SPEC_MAX;
    v.kv = st.smqa_kv_cache;
    v.idx = st.smqa_idx_cache;
    v.pt = st.smqa_page_table;
    v.kv_layer = static_cast<size_t>(st.kv_layer_stride_rows) * SPARSE_MQA_FP8_ROW_BYTES;
    v.idx_layer = idx_cache_bytes_for_rows(st.kv_layer_stride_rows);
    v.committed = st.gdp_committed_buf;
    v.read_bank = st.gdp_replay_read_bank;
    v.pending = st.gdp_pending_tau;
    v.cur = st.cur_pos;
    return v;
}

constexpr int DIM = 16;
inline Row& wide_row(__nv_bfloat16* wide, int r) { return *reinterpret_cast<Row*>(wide + static_cast<size_t>(r) * 3 * DIM); }
inline Row& hid_row(__nv_bfloat16* h, int r) { return *reinterpret_cast<Row*>(h + static_cast<size_t>(r) * DIM); }
inline const Row& hid_row(const __nv_bfloat16* h, int r) { return *reinterpret_cast<const Row*>(h + static_cast<size_t>(r) * DIM); }

void run_block(const View& v, __nv_bfloat16* wide, const BlockSpec& b) {
    if (b.mixer == MixerType::GDP) {
        const int g = b.gdp_idx;
        uint64_t conv = v.conv_at(v.committed, g), ssm = v.ssm_at(g);
        for (int i = 0; i < v.pending; ++i) ssm = mix(ssm, v.rep_at(v.read_bank, i, g));
        const bool ring = v.spec && (v.rows > 1 || v.graph);
        for (int t = 0; t < v.rows; ++t) {
            Row& r = wide_row(wide, v.row0 + t);
            r.x = mix(mix(r.x, conv), mix(ssm, g));
            conv = mix(conv, r.x);
            ssm = mix(ssm, r.x);
            if (!ring) continue;
            v.conv_at(v.committed + 1 + t, g) = conv;
            if (t == 0) v.ssm_at(g) = ssm;
            else v.rep_at(v.read_bank ^ 1, t - 1, g) = r.x;
        }
        if (!ring) { v.conv_at(v.committed, g) = conv; v.ssm_at(g) = ssm; }
        return;
    }
    for (int t = 0; t < v.rows; ++t) {
        Row& r = wide_row(wide, v.row0 + t);
        const int pos = v.start + t;
        if (r.pos != pos) ++toy.kv_bad;
        if (KvRow* k = v.kv_at(b.smqa_idx, pos)) *k = {r.x, pos, r.tok};
        uint64_t a = r.x;
        for (int i = 0; i < kReads; ++i) {
            const int q = read_pos(r.x, i, pos);
            const KvRow* k = v.kv_at(b.smqa_idx, q);
            if (!k) continue;
            if (k->pos != q) ++toy.kv_bad;
            a = mix(a, k->x);
        }
        r.x = a;
    }
}
void run_final(const View& v, __nv_bfloat16* wide, __nv_bfloat16* out) {
    for (int t = 0; t < v.rows; ++t) {
        Row r = wide_row(wide, v.row0 + t);
        r.kind = 1;
        if (KvRow* k = v.idx_at(v.start + t)) *k = {r.x, r.pos, r.tok};
        hid_row(out, v.row0 + t) = r;
    }
}
uint64_t hash_rows(const __nv_bfloat16* h, int row0, int rows) {
    uint64_t s = 1;
    for (int t = 0; t < rows; ++t) { const Row& r = hid_row(h, row0 + t); s = mix(s, r.x ^ static_cast<uint64_t>(r.pos)); }
    return s;
}
// One drafter row: position m pairs the hidden state of position m with the token of position m + 1.
Row mtp_row(const View& v, int m, const Row& prev, int tok, bool draft) {
    if (prev.pos != m) ++toy.hidden_bad;
    Row o{mix(prev.x, tok), tok, m + 1, 2, 0};
    if (KvRow* k = v.kv_at(kSmqa, m)) *k = {o.x, m, tok};
    if (draft && m > 1) {
        for (int i = 0; i < 4; ++i) {
            const int q = read_pos(o.x, i, m - 1);
            if (q + 1 >= v.cur) continue;
            const KvRow *k = v.kv_at(kSmqa, q), *next = v.idx_at(q + 1);
            if (!k || !next) continue;
            if (next->pos == q + 1 && (k->pos != q || k->tag != next->tag)) ++toy.mtp_bad;
        }
    }
    return o;
}
void count_work(int rank, long rows, int blocks) { if (rank == 0) toy.work += rows * blocks; slow(rows * blocks); }

std::vector<View> views_of(NemoChonkEngine& e, const SpecLane* lanes, int n, bool spec) {
    std::vector<View> v;
    for (int l = 0; l < n; ++l) v.push_back(view_of(e, lanes[l].slot_id, lanes[l].row0, lanes[l].rows, lanes[l].start_pos, spec));
    return v;
}
void send_lanes(NemoChonkEngine& e, TpOp op, const SpecLane* lanes, int n, int rows, int c) {
    std::vector<TpLaneWire> w(n);
    for (int l = 0; l < n; ++l) w[l] = TpLaneWire{lanes[l].slot_id, lanes[l].row0, lanes[l].rows, lanes[l].start_pos};
    TpCmdHeader h{};
    h.op = static_cast<uint32_t>(op); h.a = n; h.b = rows; h.c = c;
    h.payload_bytes = static_cast<uint32_t>(w.size() * sizeof(TpLaneWire));
    e.tp_.send_cmd(h, w.data());
}

// Trunk rows of one lane inside a decode step: embed, all blocks, final norm. Uses the shared wide scratch like the real step.
void run_step_rows(const View& v, const int32_t* win, __nv_bfloat16* wide, __nv_bfloat16* out) {
    for (int t = 0; t < v.rows; ++t) wide_row(wide, v.row0 + t) = text_row(win[t], v.start + t);
    for (const auto& b : specs()) run_block(v, wide, b);
    run_final(v, wide, out);
}
// TOY_SURVIVAL=1: 1 for a draft that hits, 0 from the first miss on, as the kernels report a greedy lane. Otherwise 0.6, so that the depths do not
// depend on the text.
void survival(float* sw, int hits, int n) {
    static const bool by_hit = std::getenv("TOY_SURVIVAL") != nullptr;
    for (int d = 0; d < n; ++d) sw[d] = by_hit ? (d < hits ? 1.0f : 0.0f) : 0.6f;
}
// TOY_MISS=1: the drafter proposes a token that is never right
int drafted(int tok) {
    static const bool miss = std::getenv("TOY_MISS") != nullptr;
    return miss ? 99 : toy_guess(tok);
}
void verify_rows(const __nv_bfloat16* h, int row0, int k, const int32_t* win, int32_t* acc, int32_t* next, float* sw) {
    int tau = 0;
    while (tau < k) {
        const Row& r = hid_row(h, row0 + tau);
        if (head(r) != win[tau + 1]) break;
        ++tau;
    }
    const Row& r = hid_row(h, row0 + tau);
    *acc = tau;
    *next = head(r);
    survival(sw, tau, k);
}

struct FusedSpecWire { int32_t init_tok, pad0; FusedSpecCondCfg cond_cfg; DraftLaneDesc draft_descs[5]; ParallelVerifyRowDesc pv_rows[6]; };
struct FusedMultiWire { int32_t slot_ids[8], pos_before[8], init_toks[8]; FusedMultiSpecCfg multi_cfg; };
} // namespace

// =====================================================================================================================
// replaced engine methods
// =====================================================================================================================
void NemoChonkEngine::forward_trunk_range(const int* d_tok, int T, int b0, int b1, __nv_bfloat16* wide, bool rec, __nv_bfloat16* out,
                                          const int* d_img_idx, const __nv_bfloat16* d_img, int slot, int seq, const AfPack* pack) {
    const int n = static_cast<int>(weights_.blocks.size());
    b0 = std::max(0, b0); b1 = std::min(n, b1);
    if (b0 >= b1 || T <= 0) return;
    auto& st = slots_[slot];
    if (b0 == 0 && !(rec && T > 1) && st.gdp_pending_tau > 0) flush_gdp_pending(slot);
    const bool mm = d_img_idx && d_img;
    const int rank = tp_.rank();
    if (pack) {
        if (b0 || b1 != n || seq || rec || mm || !pack->valid(af_pack_limits(), slot, T)) std::abort();
        for (int i = 0; i < pack->n; ++i) {
            const auto& x = pack->lane[i];
            if (slots_[x.slot_id].cur_pos != x.start_pos) std::abort();
            if (slots_[x.slot_id].gdp_pending_tau) flush_gdp_pending(x.slot_id);
        }
        if (!rank) {
            TpCmdHeader h{};
            h.op = static_cast<uint32_t>(TpOp::FORWARD_TRUNK_RANGE);
            h.a = slot; h.b = T; h.c = b0; h.d = b1;
            AfPackWire<TpLaneWire> w{};
            pack->encode(h, w);
            tp_.send_cmd(h, &w);
            tp_.broadcast_i32(const_cast<int*>(d_tok), T, main_stream_);
            toy.prefill_rows += static_cast<long>(T) * n;
        }
        const auto views = views_of(*this, pack->lane, pack->n, false);
        on_stream(main_stream_, [=] {
            for (const auto& v : views) for (int t = 0; t < v.rows; ++t)
                wide_row(wide, v.row0 + t) = text_row(d_tok[v.row0 + t], v.start + t);
            for (int b = 0; b < n; ++b) {
                for (const auto& v : views) {
                    if (!rank && toy_on_block) toy_on_block(v.slot, v.start, v.rows, b);
                    run_block(v, wide, specs()[b]);
                }
                count_work(rank, T, 1);
            }
            for (const auto& v : views) run_final(v, wide, out);
        });
        collective(rank, main_stream_, [=] { return hash_rows(out, 0, T); });
        for (const auto& v : views) slots_[v.slot].cur_pos += v.rows;
        af_pack_ready_ = *pack;
        return;
    }
    af_pack_ready_.n = 0;
    if (rank == 0) {
        TpCmdHeader h{};
        h.op = static_cast<uint32_t>(TpOp::FORWARD_TRUNK_RANGE);
        h.a = slot; h.b = T; h.c = b0; h.d = b1;
        h.e = (wide == scratch_.cursor_wide_streams ? 1 : 0) | (rec ? 2 : 0) | (mm ? 4 : 0);
        int32_t pos = st.cur_pos;
        h.payload_bytes = 4;
        tp_.send_cmd(h, &pos);
        if (b0 == 0 && !mm) tp_.broadcast_i32(const_cast<int*>(d_tok), T, main_stream_);
        toy.prefill_rows += static_cast<long>(T) * (b1 - b0);
        if (wide == scratch_.wide_streams && (b0 != 0 || b1 != n)) ++toy.split_chunks;
    }
    const int start = st.cur_pos;
    if (b0 == 0 && d_tok) {
        on_stream(main_stream_, [=] {
            for (int t = 0; t < T; ++t) {
                Row& r = wide_row(wide, t);
                r = text_row(d_tok[t], start + t);
                if (mm && d_img_idx[t] >= 0) r.x = hid_row(d_img, d_img_idx[t]).x;
            }
        });
        if (mm && rank == 0) tp_.broadcast_bf16(wide, static_cast<size_t>(T) * 3 * DIM, main_stream_);
    }
    const View v = view_of(*this, slot, 0, T, start, rec);
    for (int b = b0; b < b1; ++b) {
        on_stream(main_stream_, [=] {
            if (rank == 0 && toy_on_block) toy_on_block(slot, start, T, b);
            run_block(v, wide, specs()[b]);
            count_work(rank, T, 1);
        });
    }
    if (b1 == n) {
        on_stream(main_stream_, [=] { run_final(v, wide, out); });
        collective(rank, main_stream_, [=] { return hash_rows(out, 0, T); });
        st.cur_pos += T;
    } else {
        collective(rank, main_stream_, nullptr);
    }
}

void NemoChonkEngine::forward_trunk_lanes(const int* d_tok, const SpecLane* lanes, int n, int rows, bool rec, __nv_bfloat16* out, bool) {
    const int rank = tp_.rank();
    if (rank == 0) { send_lanes(*this, TpOp::FORWARD_TRUNK_LANES, lanes, n, rows, rec ? 1 : 0); ++toy.eager_steps; }
    tp_.broadcast_i32(const_cast<int*>(d_tok), rows, main_stream_);
    const auto vs = views_of(*this, lanes, n, rec);
    __nv_bfloat16* wide = scratch_.wide_streams;
    on_stream(main_stream_, [=] {
        for (const View& v : vs) run_step_rows(v, d_tok + v.row0, wide, out);
        count_work(rank, rows, toy_blocks());
    });
    collective(rank, main_stream_, [=] { return hash_rows(out, 0, rows); });
    for (int l = 0; l < n; ++l) {
        auto& st = slots_[lanes[l].slot_id];
        st.cur_pos += lanes[l].rows;
        if (!(rec && lanes[l].rows > 1)) st.gdp_pending_tau = 0;
    }
}

void NemoChonkEngine::forward_mtp_lanes(const int* d_tok, const __nv_bfloat16* d_prev, const SpecLane* lanes, int n, int rows,
                                        __nv_bfloat16* out) {
    if (tp_.rank() == 0) send_lanes(*this, TpOp::FORWARD_MTP_LANES, lanes, n, rows, 0);
    tp_.broadcast_i32(const_cast<int*>(d_tok), rows, main_stream_);
    tp_.broadcast_bf16(const_cast<__nv_bfloat16*>(d_prev), static_cast<size_t>(rows) * DIM, main_stream_);
    auto vs = views_of(*this, lanes, n, false);
    // Rank 1 counts rejected rows until the next commit. Drafts start at most four rows behind the text.
    if (tp_.rank() != 0) for (View& v : vs) v.cur = std::min(v.cur, v.start - 3);
    on_stream(main_stream_, [=] {
        for (const View& v : vs)
            for (int t = 0; t < v.rows; ++t)
                hid_row(out, v.row0 + t) = mtp_row(v, v.start + t, Row(hid_row(d_prev, v.row0 + t)), d_tok[v.row0 + t], true);
    });
    collective(tp_.rank(), main_stream_, nullptr);
}

void NemoChonkEngine::forward_mtp_cache_only_lanes(const int* d_tok, const __nv_bfloat16* d_prev, const SpecLane* lanes, int n, int rows,
                                                   bool) {
    if (n <= 0 || rows <= 0) return;
    if (tp_.rank() == 0) send_lanes(*this, TpOp::FORWARD_MTP_CACHE_LANES, lanes, n, rows, 0);
    tp_.broadcast_i32(const_cast<int*>(d_tok), rows, main_stream_);
    tp_.broadcast_bf16(const_cast<__nv_bfloat16*>(d_prev), static_cast<size_t>(rows) * DIM, main_stream_);
    const auto vs = views_of(*this, lanes, n, false);
    on_stream(main_stream_, [=] {
        for (const View& v : vs)
            for (int t = 0; t < v.rows; ++t) mtp_row(v, v.start + t, hid_row(d_prev, v.row0 + t), d_tok[v.row0 + t], false);
    });
}

void NemoChonkEngine::forward_mtp_cache_only_layer(const int* d_tok, const __nv_bfloat16* d_prev, int T, int pos, const int* d_img_idx,
                                                   const __nv_bfloat16* d_img, int slot, int, bool, int pack_row) {
    if (T <= 0) return;
    const bool mm = d_img_idx && d_img;
    if (pack_row >= 0 && (!af_pack_ready_.interior(slot, pos, pack_row, T) ||
        d_prev != scratch_.final_hidden + static_cast<size_t>(pack_row) * DIM)) std::abort();
    const bool skip_h = pack_row >= 0 || d_prev == scratch_.final_hidden;
    if (tp_.rank() == 0) {
        TpCmdHeader h{};
        h.op = static_cast<uint32_t>(TpOp::FORWARD_MTP_CACHE_ONLY);
        h.a = slot; h.b = T; h.c = pos; h.d = skip_h ? 2 : 0;
        if (pack_row >= 0) { h.d |= AF_PACK_LOCAL; h.e = pack_row; }
        tp_.send_cmd(h);
        tp_.broadcast_i32(const_cast<int*>(d_tok), T, main_stream_);  // the toy drafter only knows tokens, also for images
        if (!skip_h) tp_.broadcast_bf16(const_cast<__nv_bfloat16*>(d_prev), static_cast<size_t>(T) * DIM, main_stream_);
    }
    (void)mm;
    const View v = view_of(*this, slot, 0, T, pos, false);
    on_stream(main_stream_, [=] { for (int t = 0; t < T; ++t) mtp_row(v, pos + t, hid_row(d_prev, t), d_tok[t], false); });
}
void NemoChonkEngine::forward_mtp_layer(const int*, const __nv_bfloat16*, int, int, __nv_bfloat16*, const int*, const __nv_bfloat16*, int) {
    std::fprintf(stderr, "[toy] forward_mtp_layer is not modelled\n");
    std::_Exit(5);
}

bool NemoChonkEngine::run_lm_head_argmax(const __nv_bfloat16* h, int T, bool draft, int src, int off, int32_t* out) {
    if (draft || src == 1) return false;
    if (tp_.rank() != 0) return true;
    on_stream(main_stream_, [=] { for (int t = 0; t < T; ++t) out[t] = head(hid_row(h, t + (src == 0 ? off : 0))); });
    return true;
}
void NemoChonkEngine::run_lm_head_logits(const __nv_bfloat16* h, int T, bool, int src, int off) {
    float* l = scratch_.logits_f32;
    const int V = weights_.cfg.vocab_size;
    // Source 0: every rank reads its own final_hidden, so the rows have to be the same on both
    if (src == 0) {
        if (tp_.rank() == 0) {
            TpCmdHeader c{};
            c.op = static_cast<uint32_t>(TpOp::RUN_LM_HEAD);
            c.a = T; c.c = src; c.d = off;
            tp_.send_cmd(c);
        }
        const __nv_bfloat16* fh = scratch_.final_hidden;
        collective(tp_.rank(), main_stream_, [=] { return hash_rows(fh, off, T); });
        h = fh + static_cast<size_t>(off) * DIM;
    }
    if (tp_.rank() != 0) return;
    on_stream(main_stream_, [=] { for (int t = 0; t < T; ++t) std::memcpy(l + static_cast<size_t>(t) * V, &hid_row(h, t), sizeof(Row)); });
}
bool NemoChonkEngine::run_lm_head_draft_dist(int B_d, bool, int, int, int, const DraftLaneDesc*, DraftLaneDesc* d_descs, bool) {
    const __nv_bfloat16* h = scratch_.mtp_hidden;
    int32_t* win = scratch_.d_verify_window;
    on_stream(main_stream_, [=] { for (int i = 0; i < B_d; ++i) win[d_descs[i].out_win_idx] = drafted(hid_row(h, i).tok); });
    return true;
}
bool NemoChonkEngine::run_lm_head_verify_dist(int, int B, bool, const ParallelVerifyRowDesc*, const ParallelVerifyLaneDesc* h_lanes,
                                              const int32_t*, uint32_t, bool) {
    const std::vector<ParallelVerifyLaneDesc> ld(h_lanes, h_lanes + B);
    const __nv_bfloat16* h = scratch_.final_hidden;
    const int32_t* win = scratch_.d_verify_window;
    int32_t *acc = scratch_.d_pv_accepted, *next = scratch_.d_pv_next_tok;
    float* sw = scratch_.d_pv_sw;
    on_stream(main_stream_, [=] {
        for (int b = 0; b < B; ++b)
            verify_rows(h, ld[b].row0, ld[b].k, win + ld[b].win_base, acc + b, next + b, sw + b * NemoChonkEngine::Scratchpad::PROP_STRIDE);
    });
    return true;
}
// Stands for the kernel in src/af/af_row_guard.cu. TOY_GUARD=0 leaves the engine without a word of the damage.
static void mark_nan_rows(const __nv_bfloat16* h, int rows, int32_t* bad) {
    static const bool on = [] { const char* e = std::getenv("TOY_GUARD"); return !e || std::atoi(e) != 0; }();
    for (int t = 0; t < rows && on; ++t) if (hid_row(h, t).nan) bad[t] = ROW_NOT_FINITE;
}
void NemoChonkEngine::af_row_guard(const __nv_bfloat16* h, int rows, int32_t* bad) {
    if (tp_.rank() == 0) on_stream(main_stream_, [=] { mark_nan_rows(h, rows, bad); });
}
bool NemoChonkEngine::run_mtp_step_flash_graph(int, int, bool, bool, bool, bool, bool, int, int, const SpecLane*, const int32_t*, int32_t*,
                                               const DraftLaneDesc*, DraftLaneDesc*, bool) { return false; }
bool NemoChonkEngine::run_mtp_chain_flash_graph(int, int, bool, bool, bool, bool, int, int, const SpecLane*, const int32_t*, const int32_t*,
                                                const DraftLaneDesc*, bool, int) { return false; }
bool NemoChonkEngine::run_trunk_verify_flash_graph(const SpecLane*, int, int, bool, bool, bool, bool, uint32_t, const int32_t*, int32_t*,
                                                   const int32_t*, const ParallelVerifyRowDesc*, const ParallelVerifyLaneDesc*) { return false; }

namespace {
struct FusedLane { View v; int mtp_pos, k_min, k_max; bool plain = false; };
// The conditional graphs: draft, pick the depth on the GPU, run the trunk, verify. The toy likes deep drafts, so that every row the
// host allowed is used sooner or later.
void fused(NemoChonkEngine& e, std::vector<FusedLane> ls, const int32_t* init, int r_cap) {
    auto& sc = e.scratch_;
    const int B = static_cast<int>(ls.size()), rank = e.tp_.rank();
    for (int b = 0; b < B; ++b) sc.h_pin_toks[b] = init[b];
    cudaMemcpyAsync(sc.d_tokens, sc.h_pin_toks, B * 4, cudaMemcpyHostToDevice, e.main_stream_);
    if (rank == 0) ++toy.fused_steps;
    std::vector<const __nv_bfloat16*> prev;
    for (const auto& l : ls) prev.push_back(e.slots_[l.v.slot].d_mtp_hidden);
    auto* p = &sc;
    on_stream(e.main_stream_, [=]() mutable {
        int row = 0, left = r_cap - 2 * B;
        for (int b = 0; b < B; ++b) {
            FusedLane& l = ls[b];
            int32_t* win = p->d_verify_window + b * NemoChonkEngine::Scratchpad::WIN_STRIDE;
            win[0] = p->d_tokens[b];
            Row h = hid_row(prev[b], 0);
            const uint64_t dice = mix(h.x, 99);
            int k = (dice % 3 == 0 || l.plain) ? l.k_max : l.k_min + static_cast<int>((dice >> 8) % (l.k_max - l.k_min + 1));
            k = l.plain ? 0 : std::min(k, 1 + left);
            left -= k - 1;
            if (l.plain) mtp_row(l.v, l.mtp_pos, h, win[0], true);  // the first wave fills the drafter cache of every lane
            for (int d = 0; d < k; ++d) {
                h = mtp_row(l.v, l.mtp_pos + d, h, win[d], true);
                win[d + 1] = drafted(win[d]);
            }
            l.v.row0 = row;
            l.v.rows = k + 1;
            l.v.graph = true;
            run_step_rows(l.v, win, p->wide_streams, p->final_hidden);
            verify_rows(p->final_hidden, row, k, win, p->d_pv_accepted + b, p->d_pv_next_tok + b, p->d_pv_sw + b * (B == 1 ? 5 : NemoChonkEngine::Scratchpad::PROP_STRIDE));
            p->d_chosen_k[b] = k;
            row += k + 1;
        }
        if (rank == 0) mark_nan_rows(p->final_hidden, row, p->h_pin_row_bad);
        count_work(rank, row, toy_blocks());
    });
    auto* ck = sc.d_chosen_k;
    auto* fh = sc.final_hidden;
    collective(rank, e.main_stream_, [=] { int r = 0; for (int b = 0; b < B; ++b) r += ck[b] + 1; return hash_rows(fh, 0, r); });
}
} // namespace

bool NemoChonkEngine::run_fused_spec_flash_graph(int slot, int pos, int mtp_pos, int32_t init, bool long_ctx, bool use_draft, int kloc,
                                                 const FusedSpecCondCfg& c, const DraftLaneDesc dd[5], const ParallelVerifyRowDesc rows[6],
                                                 const ParallelVerifyLaneDesc*) {
    if (tp_.rank() == 0) {
        FusedSpecWire w{};
        w.init_tok = init;
        w.cond_cfg = c;
        std::memcpy(w.draft_descs, dd, sizeof(w.draft_descs));
        std::memcpy(w.pv_rows, rows, sizeof(w.pv_rows));
        TpCmdHeader h{};
        h.op = static_cast<uint32_t>(TpOp::RUN_FUSED_SPEC_FLASH);
        h.a = slot; h.b = pos; h.c = (long_ctx ? 1 : 0) | (use_draft ? 2 : 0); h.d = mtp_pos; h.e = kloc;
        h.payload_bytes = sizeof(w);
        tp_.send_cmd(h, &w);
    }
    FusedLane one{view_of(*this, slot, 0, 0, pos, true), mtp_pos, c.k_min, c.k_max};
    one.v.cur = pos;
    fused(*this, {one}, &init, 6);
    return true;
}
bool NemoChonkEngine::run_fused_multi_spec_flash_graph(int B, const int32_t sids[8], const int32_t pos[8], const int32_t init[8], bool long_ctx,
                                                       bool use_draft, int kloc, const FusedMultiSpecCfg& c) {
    if (tp_.rank() == 0) {
        FusedMultiWire w{};
        for (int b = 0; b < B; ++b) { w.slot_ids[b] = sids[b]; w.pos_before[b] = pos[b]; w.init_toks[b] = init[b]; }
        w.multi_cfg = c;
        TpCmdHeader h{};
        h.op = static_cast<uint32_t>(TpOp::RUN_FUSED_MULTI_SPEC_FLASH);
        h.a = B; h.b = kloc; h.c = (long_ctx ? 1 : 0) | (use_draft ? 2 : 0);
        h.payload_bytes = sizeof(w);
        tp_.send_cmd(h, &w);
    }
    std::vector<FusedLane> ls;
    for (int b = 0; b < B; ++b) {
        const bool plain = (c.af_flags & afm::F_ACTIVE) != 0 && (c.af_kind[b] & afm::KIND_MASK) == afm::KIND_PLAIN;
        ls.push_back({view_of(*this, sids[b], 0, 0, pos[b], true), c.mtp_base_pos[b], c.k_min[b], c.k_max[b], plain});
        if (plain && tp_.rank() == 0) ++toy.plain_lanes;
    }
    for (auto& l : ls) l.v.cur = l.v.start;
    fused(*this, ls, init, c.r_cap);
    return true;
}

// =====================================================================================================================
// kernels the scheduler launches itself
// =====================================================================================================================
void launch_gdp_flush_pending_ssm(float* ssm, const float* rep, int bank, int tau, cudaStream_t s, int heads, int layers) {
    SequenceState st;
    st.n_gdp_heads = heads; st.n_gdp_layers = layers;
    const size_t la = st.ssm_layer_elems(), lr = st.ssm_replay_layer_floats();
    on_stream(s, [=] {
        for (int g = 0; g < layers; ++g) {
            uint64_t& x = *reinterpret_cast<uint64_t*>(ssm + g * la);
            for (int i = 0; i < tau; ++i)
                x = mix(x, *reinterpret_cast<const uint64_t*>(rep + ((static_cast<size_t>(bank) * SequenceState::GDP_SPEC_MAX + i) * layers + g) * lr));
        }
    });
}
void launch_kv_idx_copy_page(uint8_t* kv, uint8_t* idx, int cap, uint32_t a, uint32_t b, cudaStream_t s, int layers) {
    on_stream(s, [=] {
        for (size_t l = 0; l < static_cast<size_t>(layers); ++l) {
            std::memcpy(kv + (l * cap + b) * KV_PAGE_BYTES, kv + (l * cap + a) * KV_PAGE_BYTES, KV_PAGE_BYTES);
            std::memcpy(idx + (l * cap + b) * INDEXER_PAGE_BYTES, idx + (l * cap + a) * INDEXER_PAGE_BYTES, INDEXER_PAGE_BYTES);
        }
    });
}
static void copy_pages(uint8_t* kv, uint8_t* idx, int layer_pages, int layers, const uint32_t* phys, int n, uint8_t* buf, size_t stride, bool out, cudaStream_t s) {
    const std::vector<uint32_t> p(phys, phys + n);
    ++(out ? toy_gathers : toy_scatters);
    on_stream(s, [=] {
        if (const int us = out ? toy_slow_gather_us : toy_slow_scatter_us; us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us));
        for (int i = 0; i < n; ++i) {
            uint8_t* rec = buf + static_cast<size_t>(i) * stride;
            for (size_t l = 0; l < static_cast<size_t>(layers); ++l) {
                uint8_t* a = kv + (l * layer_pages + p[i]) * KV_PAGE_BYTES;
                uint8_t* b = idx + (l * layer_pages + p[i]) * INDEXER_PAGE_BYTES;
                std::memcpy(out ? rec : a, out ? a : rec, KV_PAGE_BYTES);
                rec += KV_PAGE_BYTES;
                std::memcpy(out ? rec : b, out ? b : rec, INDEXER_PAGE_BYTES);
                rec += INDEXER_PAGE_BYTES;
            }
        }
    });
}
void launch_kv_pages_gather(const uint8_t* kv, const uint8_t* idx, int lp, int layers, const uint32_t* phys, int n, uint8_t* buf, size_t stride, cudaStream_t s) {
    copy_pages(const_cast<uint8_t*>(kv), const_cast<uint8_t*>(idx), lp, layers, phys, n, buf, stride, true, s);
}
void launch_kv_pages_scatter(uint8_t* kv, uint8_t* idx, int lp, int layers, const uint32_t* phys, int n, const uint8_t* buf, size_t stride, cudaStream_t s) {
    copy_pages(kv, idx, lp, layers, phys, n, const_cast<uint8_t*>(buf), stride, false, s);
}
void launch_parallel_sample_one(const float* logits, int, float, float, bool, uint64_t, uint64_t, ParallelVerifyScratch&, int32_t* out,
                                cudaStream_t s) {
    on_stream(s, [=] { Row r; std::memcpy(&r, logits, sizeof(r)); *out = head(r); });
}
void launch_gather_draft_tokens(const int32_t* win, const int32_t* at, int32_t* out, int n, cudaStream_t s) {
    on_stream(s, [=] { for (int i = 0; i < n; ++i) out[i] = win[at[i]]; });
}
void launch_pack_verify_tokens(const int32_t* win, const int32_t* at, int32_t* out, int n, cudaStream_t s) {
    launch_gather_draft_tokens(win, at, out, n, s);
}
void launch_greedy_verify_from_argmax(const int32_t* arg, int B, const ParallelVerifyLaneDesc* ld, const int32_t* win, int32_t* acc,
                                      int32_t* next, float* sw, PvOracleStats*, cudaStream_t s, int stride) {
    on_stream(s, [=] {
        for (int b = 0; b < B; ++b) {
            int t = 0;
            while (t < ld[b].k && arg[ld[b].row0 + t] == win[ld[b].win_base + t + 1]) ++t;
            acc[b] = t;
            next[b] = arg[ld[b].row0 + t];
            survival(sw + b * stride, t, stride);
        }
    });
}
void set_moe_prefill_allow_persist_l2(bool) {}
void set_moe_small_uniq_counter(int32_t*) {}
std::string run_pixtral_vision_encode(cublasLtHandle_t, const VisionWeights&, const ImageInput& img, __nv_bfloat16* d_out, cudaStream_t s) {
    const uint64_t seed = image_seed(img.height, img.width, img.rgb_chw.data(), img.rgb_chw.size());
    const int n = (img.height / 28) * (img.width / 28);
    on_stream(s, [=] { for (int i = 0; i < n; ++i) hid_row(d_out, i) = Row{mix(seed, i), TOY_IMG, 0, 0, 0}; });
    return "";
}
void ModelWeights::free_all() {}
bool NemoChonkEngine::af_prewarm_step() { return tp_.rank() == 0 && toy_on_idle && toy_on_idle(); }
// The rows of one call are consecutive positions of one text.
void af_launch_score(const float* logits, int V, int rows, const int32_t* target, float* nll, int32_t* top, cudaStream_t s, float* gap) {
    on_stream(s, [=] {
        int first = 0;
        for (int i = 0; i < rows; ++i) {
            Row r;
            std::memcpy(&r, logits + static_cast<size_t>(i) * V, sizeof(r));
            if (i == 0) first = r.pos;
            ++toy.scored;
            if (r.kind != 1 || r.pos != first + i) ++toy.score_bad;
            nll[i] = 1.0f;
            top[i] = target[i];
            if (gap) gap[i] = static_cast<float>(r.pos);                // tells whether it reaches its place in the reply
        }
    });
}

// =====================================================================================================================
// session files with faults: sched.mk makes these two replaceable
// =====================================================================================================================
static int disk_fault(bool write, int fd) {
    if (!toy_on_disk) return 0;
    char path[1024];
    const ssize_t n = readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), path, sizeof(path));
    const std::string p(path, n < 0 ? 0 : static_cast<size_t>(n));
    return toy_on_disk(write, p.find("/rank1/") != std::string::npos ? 1 : 0, p);
}
int PosixFs::write(int fd, const void* p, size_t n, uint64_t off) {
    if (const int e = disk_fault(true, fd)) return -e;
    return pwrite(fd, p, n, static_cast<off_t>(off)) == static_cast<ssize_t>(n) ? 0 : -EIO;
}
int64_t PosixFs::read(int fd, void* p, size_t n, uint64_t off) {
    if (const int e = disk_fault(false, fd)) return -e;
    const ssize_t k = pread(fd, p, n, static_cast<off_t>(off));
    return k < 0 ? -errno : k;
}

// =====================================================================================================================
// start and stop
// =====================================================================================================================
namespace {
std::unique_ptr<NemoChonkEngine> g_rank1;
std::thread g_worker;
int env_int(const char* n, int d) { const char* e = std::getenv(n); return e ? std::atoi(e) : d; }
} // namespace

bool NemoChonkEngine::init(const RuntimeConfig& rt_in) {
    static std::atomic<int> next_rank{0};
    const int rank = next_rank++;
    if (rank == 0) {
        gpuemu_set_devices(2);
        toy_slow_us = env_int("TOY_SLOW_US", 0);
    }
    cudaSetDevice(rank);
    RuntimeConfig rt = rt_in;
    rt.tp_world = 2;
    rt.tp_rank = rank;
    if (rank == 0) {  // where the session tiers of the ranks meet
        tp_.listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t n = sizeof(a);
        if (bind(tp_.listen_fd_, reinterpret_cast<sockaddr*>(&a), n) || listen(tp_.listen_fd_, 4) ||
            getsockname(tp_.listen_fd_, reinterpret_cast<sockaddr*>(&a), &n)) std::abort();
        rt.tp_master_port = ntohs(a.sin_port);
    }
    for (cudaStream_t* s : {&main_stream_, &moe_stream_, &rdma_stream_}) cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    lk.stream[rank] = main_stream_;
    tp_.tp_world_ = 2;
    tp_.tp_rank_ = rank;
    tp_.nccl_comm_ = &lk;
    std::thread(pump, rank).detach();

    auto& c = weights_.cfg;
    c.profile = ModelProfile::FLASH_422B;
    c.hybrid_layer_pattern = kPattern;
    c.dim = DIM;
    c.vocab_size = TOY_VOCAB;
    c.n_blocks = toy_blocks();
    c.dense_hidden_dim = 4096;  // the scratch buffers that alias gdp_qkv_gate need the room
    c.moe_expert_hidden_dim = c.moe_shared_hidden_dim = 32;
    c.moe_latent_dim = 16;
    c.attn_n_heads = 2;
    c.dsa_n_heads = 1;
    c.gdp_n_qk_heads = c.gdp_n_v_heads = 2;
    weights_.rt = rt;
    weights_.lm_head.mode = WeightQuantMode::FITQ2;
    weights_.lm_head.N = TOY_VOCAB / 2;
    weights_.pca_draft_head.enabled = true;
    weights_.pca_draft_head.rank = 256;
    for (const auto& b : specs()) { weights_.blocks.emplace_back(); weights_.blocks.back().spec = b; }
    has_vision_ = true;
    remote_vision_ = rank == 0;
    vision_cfg_.patch_size = 14;
    vision_cfg_.spatial_merge_size = 2;
    vision_cfg_.image_token_id = TOY_IMG;
    if (rank == 1) { weights_.vision = new VisionWeights(); weights_.vision->loaded = true; weights_.vision->cfg = vision_cfg_; }
    trunk_graph_enabled_ = mtp_graph_enabled_ = mtp_cache_only_graph_enabled_ = false;
    tp4_trunk_graph_enabled_ = tp4_mtp_graph_enabled_ = tp4_graph_dedup_warmed_ = enable_dist_stoch_verify_ = true;
    device_.is_spark = true;
    prefill_numeric_mode_tag_ = static_cast<uint32_t>(env_int("TOY_TAG", 0));   // upstream's part of it
    af_update_mode_tag();

    paged_kv_enabled_ = true;
    const int n_tot = c.n_smqa_total_layers();
    kv_pool_.allocate(env_int("NC_KV_POOL_PAGES", 256), rt.max_slots, rt.max_seq_len, n_tot);
    kv_pool_.af_ring = &af_ring_;
    slots_.resize(rt.max_slots);
    for (int s = 0; s < rt.max_slots; ++s) {
        slots_[s].allocate(c, rt.max_seq_len, true, 2);
        slots_[s].smqa_kv_cache = kv_pool_.kv_base;
        slots_[s].smqa_idx_cache = kv_pool_.idx_base;
        slots_[s].smqa_page_table = kv_pool_.slot_table_dev(s);
        slots_[s].kv_layer_stride_rows = kv_pool_.kv_layer_stride_rows();
        slots_[s].reset(main_stream_);
    }
    global_prefixes_.resize(env_int("NC_PREFIX_GLOBAL_LRU", 16));
    for (auto& gp : global_prefixes_) {
        cudaMalloc(&gp.gdp_conv_state, slots_[0].n_gdp_layers * slots_[0].conv_layer_elems() * 2);
        cudaMalloc(&gp.gdp_ssm_state, slots_[0].n_gdp_layers * slots_[0].ssm_layer_elems() * 4);
        cudaMalloc(&gp.last_hidden, DIM * 2);
    }
    // Unwritten rows must never look like rows of position 0.
    cudaMemsetAsync(kv_pool_.kv_base, 0xFF, static_cast<size_t>(n_tot) * kv_pool_.page_capacity * KV_PAGE_BYTES, main_stream_);
    cudaMemsetAsync(kv_pool_.idx_base, 0xFF, static_cast<size_t>(n_tot) * kv_pool_.page_capacity * INDEXER_PAGE_BYTES, main_stream_);
    cudaMemsetAsync(kv_pool_.d_page_tables, 0, static_cast<size_t>(rt.max_slots) * kv_pool_.table_stride * 4, main_stream_);
    allocate_scratchpads();
    cudaDeviceSynchronize();  // also the null stream, on which the page pool clears its tables
    if (rank == 0) {
        g_rank1 = std::make_unique<NemoChonkEngine>();
        std::atomic<bool> up{false};
        g_worker = std::thread([rt, &up] {
            g_rank1->init(rt);
            up = true;
            g_rank1->run_tp_worker_loop();
        });
        while (!up) std::this_thread::yield();
    }
    af_disk_start();
    return true;
}
} // namespace nc

NemoChonkEngine* toy_rank1() { return g_rank1.get(); }
static void toy_join_worker() { if (g_worker.joinable()) g_worker.join(); }

void toy_shutdown(NemoChonkEngine& e) {
    cudaStreamSynchronize(e.main_stream_);
    TpCmdHeader h{};
    h.op = static_cast<uint32_t>(TpOp::SHUTDOWN);
    e.tp_.send_cmd(h);
    toy_join_worker();
}

int toy_check_prefixes(NemoChonkEngine& e0) {
    int bad = 0;
    NemoChonkEngine* ranks[2] = {&e0, g_rank1.get()};
    for (size_t i = 0; i < e0.global_prefixes_.size(); ++i) {
        const auto& gp = e0.global_prefixes_[i];
        if (gp.pages.empty() || !gp.image_spans.empty()) continue;
        Oracle o;
        for (int t : gp.tokens) o.push(t);
        for (int r = 0; r < 2; ++r) {
            const auto& p = ranks[r]->global_prefixes_[i];
            const auto& st = ranks[r]->slots_[0];
            const auto& pool = ranks[r]->kv_pool_;
            long state = 0, rows = 0, mtp = 0;
            for (int g = 0; g < st.n_gdp_layers; ++g) {
                state += *reinterpret_cast<const uint64_t*>(p.gdp_conv_state + g * st.conv_layer_elems()) != o.conv[g];
                state += *reinterpret_cast<const uint64_t*>(p.gdp_ssm_state + g * st.ssm_layer_elems()) != o.ssm[g];
            }
            if (r == 0) state += hid_row(p.last_hidden, 0).x != o.final_x.back();
            auto row = [&](int layer, int pos) {
                return reinterpret_cast<const KvRow*>(pool.kv_base + (static_cast<size_t>(layer) * pool.page_capacity + gp.pages[pos / KV_PAGE_TOKENS]) * KV_PAGE_BYTES +
                                                      (pos % KV_PAGE_TOKENS) * static_cast<size_t>(SPARSE_MQA_FP8_ROW_BYTES));
            };
            for (int l = 0; l < kSmqa; ++l)
                for (int q = 0; q < gp.len; ++q) rows += row(l, q)->x != o.kv[l][q] || row(l, q)->pos != q;
            if (gp.mtp_valid) for (int q = 0; q + 1 < gp.len; ++q) mtp += row(kSmqa, q)->pos != q || row(kSmqa, q)->tag != gp.tokens[q + 1];
            if (state || rows || mtp) {
                ++bad;
                std::fprintf(stderr, "[toy] prefix %zu (len %d) on rank %d: %ld recurrent states, %ld KV rows, %ld drafter rows are wrong\n", i,
                             gp.len, r, state, rows, mtp);
            }
        }
    }
    return bad;
}
