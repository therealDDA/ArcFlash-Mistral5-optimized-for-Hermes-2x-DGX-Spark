// The real prefill trunk on two emulated ranks (two processes) with a small synthetic Flash checkpoint: runs the same chunks with every
// combination of the trunk knobs and compares hidden states, KV pages and recurrent states with the run that has all of them off.
// Started by tests/af/trunk_engine.sh, which makes the checkpoint and sets the emulator options that make two runs of upstream itself comparable.
// A set of zeros in --matrix repeats the run without knobs. That control has to pass before a difference says anything about a knob.
// With results from --ref, a knob that changes no operation is only noticed when such a control ran in front of it.
//   trunk_engine --model DIR [--chunks 2048,2300] [--history N] [--matrix off|quick|full|dsa|index|SETS] [--reps N] [--ref FILE] [--first N] [--blocks N]
//     --blocks N    stop before block N. Compares the residual streams instead of the hidden states.
//     --first N     start at block N with made-up residual streams, the same on both ranks. Two or three blocks are enough for one boundary
//                   and leave time for longer chunks. Block of the model: 0 GDP+dense, 1 GDP, 2 SMQA+MoE, 3 GDP+MoE, 4 GDP+dense.
//     SETS          AR_TRAIN:MOE_EARLY:DSA_AG_STREAM:DSA_AG_PACK:GDP_PIPE2[:DSA_PIPE[:SMQA_V3]], comma separated, for example 4:1:0:0:1,0:0:1:0:0:3
//                   DSA_PIPE comes with AF_DSA_KHOIST and orders its lists in its own way, so it needs AF_STRICT_SUMS=1, which --matrix index sets.
//                   SMQA_V3 comes with AF_SMQA_SEG=16.
//     --ref FILE    keeps the results of the run with all knobs off in FILE.0 and FILE.1 and reads them back in the next start.
//                   The options and the kernels must be the same.
//     --history N   positions before the first chunk. They are made up from computed pages, to get past 64K positions quickly.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#define private public              // forward passes, slots and scratch buffers of the engine
#include "nc_engine.h"
#undef private
#include "af_knobs.h"
#include "af_peer.h"
#include "af_strict_sums.cuh"
#include "nc_tp.h"

using namespace nc;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(3); } } while (0)
extern "C" __attribute__((weak)) void gpuemu_name(void*, size_t, const char*);
extern "C" __attribute__((weak)) void gpuemu_name_stream(cudaStream_t, const char*);
extern "C" __attribute__((weak)) void gpuemu_mark(const char*);
extern "C" __attribute__((weak)) unsigned long long gpuemu_schedule();

struct Knobs { int train, early, stream, pack, pipe, index = 0, attn = 0; };
static std::string text(const Knobs& k) {
    char b[160]; std::snprintf(b, sizeof b, "AR_TRAIN=%d MOE_EARLY=%d DSA_STREAM=%d DSA_PACK=%d GDP_PIPE2=%d DSA_PIPE=%d SMQA_V3=%d", k.train, k.early, k.stream, k.pack, k.pipe, k.index, k.attn); return b;
}
static void set(const Knobs& k) {
    af_set(AfKnob::AF_AR_TRAIN, k.train); af_set(AfKnob::AF_MOE_EARLY, k.early); af_set(AfKnob::AF_DSA_AG_STREAM, k.stream);
    af_set(AfKnob::AF_DSA_AG_PACK, k.pack); af_set(AfKnob::AF_GDP_PIPE2, k.pipe);
    af_set(AfKnob::AF_DSA_KHOIST, k.index != 0); af_set(AfKnob::AF_DSA_PIPE, k.index); af_set(AfKnob::AF_SMQA_V3, k.attn); af_set(AfKnob::AF_SMQA_SEG, k.attn ? 16 : 0);
}
static std::vector<Knobs> matrix(const std::string& m) {
    std::vector<Knobs> v = {{0, 0, 0, 0, 0}};
    std::stringstream s(m); std::string x;
    if (m.find(':') != std::string::npos) while (std::getline(s, x, ',')) {
        Knobs k{}; if (std::sscanf(x.c_str(), "%d:%d:%d:%d:%d:%d:%d", &k.train, &k.early, &k.stream, &k.pack, &k.pipe, &k.index, &k.attn) < 5) { std::printf("bad knob set %s\n", x.c_str()); std::exit(2); }
        v.push_back(k);
    }
    if (m == "quick") for (Knobs k : {Knobs{4, 0, 0, 0, 0}, {0, 1, 0, 0, 0}, {0, 0, 0, 0, 1}, {1, 1, 0, 1, 1}, {4, 1, 1, 1, 1}}) v.push_back(k);
    if (m == "full") for (int t : {0, 1, 2, 4}) for (int e : {0, 1}) for (int p : {0, 1}) if (t || e || p) v.push_back({t, e, 1, 1, p});
    if (m == "dsa") for (Knobs k : {Knobs{0, 0, 1, 0, 0}, {0, 0, 0, 1, 0}, {0, 0, 1, 1, 0}, {4, 1, 1, 0, 1}, {4, 1, 0, 1, 1}}) v.push_back(k);
    if (m == "index") for (Knobs k : {Knobs{0, 0, 0, 0, 0, 3, 0}, {0, 0, 0, 1, 0, 3, 2}}) v.push_back(k);
    if (v.size() == 1 && m != "off") { std::printf("unknown matrix %s\n", m.c_str()); std::exit(2); }
    return v;
}
struct Args { std::string model, ref, matrix = "quick"; std::vector<int> chunks = {2048, 2300}; int history = 0, reps = 1, blocks = 0, first = 0; };
struct Shared { std::atomic<int> bad{0}, have{0}, seen{0}; };                                  // of both processes

struct Rank {
    NemoChonkEngine e; Args a; int rank; Shared* sh;
    std::vector<std::vector<uint8_t>> ref; std::vector<std::string> names; std::vector<__nv_bfloat16> conv; std::vector<float> ssm; size_t cur = 0; bool first = true, knobs_on = false; std::vector<unsigned long long> off_schedules;

    std::vector<uint8_t> bytes(const void* p, size_t n) { std::vector<uint8_t> v(n); CK(cudaMemcpyAsync(v.data(), p, n, cudaMemcpyDeviceToHost, e.main_stream_)); CK(cudaStreamSynchronize(e.main_stream_)); return v; }
    // compares with the first run, which had every knob off
    void look(const std::string& name, const void* p, size_t n, size_t row) {
        auto v = bytes(p, n);
        if (first) { ref.push_back(std::move(v)); names.push_back(name); return; }
        auto& r = ref.at(cur); if (names[cur] != name || r.size() != v.size()) { std::printf("  test out of step at %s\n", name.c_str()); std::exit(3); }
        size_t bad = 0, at = 0; for (size_t i = 0; i < n; i++) if (r[i] != v[i]) { if (!bad) at = i; bad++; }
        if (bad) { sh->bad++; std::printf("  [FAIL] rank %d %s: %zu of %zu bytes differ, first in row %zu\n", rank, name.c_str(), bad, n, at / row); }
        cur++;
    }
    // A knob that starts the very operations of a run without knobs has not been tested: its conditions were not met.
    void schedule() {
        if (!gpuemu_schedule) return;
        const unsigned long long h = gpuemu_schedule(); const bool known = std::find(off_schedules.begin(), off_schedules.end(), h) != off_schedules.end();
        if (!knobs_on) { if (!known) off_schedules.push_back(h); }
        else if (known) { sh->bad++; std::printf("  [FAIL] rank %d: these knobs changed nothing, every operation is the one of the run without them\n", rank); }
    }
    void state(const char* when) {                                            // everything a chunk leaves behind
        auto& s = e.slots_[0]; auto& p = e.kv_pool_; const size_t rows = size_t(p.page_capacity) * p.num_layers * KV_PAGE_TOKENS;
        look(std::string("KV pages ") + when, p.kv_base, rows * SPARSE_MQA_FP8_ROW_BYTES, SPARSE_MQA_FP8_ROW_BYTES);
        look(std::string("index pages ") + when, p.idx_base, rows * 132, 132);
        look(std::string("conv state ") + when, s.gdp_conv_state_ptr(), s.n_gdp_layers * s.conv_layer_elems() * 2, s.conv_layer_elems() * 2);
        look(std::string("ssm state ") + when, s.gdp_ssm_state_ptr(), s.n_gdp_layers * s.ssm_layer_elems() * 4, s.ssm_layer_elems() * 4);
    }
    void save() {
        auto& s = e.slots_[0]; auto c = bytes(s.gdp_conv_state_ptr(), s.n_gdp_layers * s.conv_layer_elems() * 2), m = bytes(s.gdp_ssm_state_ptr(), s.n_gdp_layers * s.ssm_layer_elems() * 4);
        conv.resize(c.size() / 2); memcpy(conv.data(), c.data(), c.size()); ssm.resize(m.size() / 4); memcpy(ssm.data(), m.data(), m.size());
    }
    void restore(int pos) {
        auto& s = e.slots_[0]; s.reset(e.main_stream_); s.cur_pos = pos;
        if (pos) { CK(cudaMemcpyAsync(s.gdp_conv_state_ptr(), conv.data(), conv.size() * 2, cudaMemcpyHostToDevice, e.main_stream_)); CK(cudaMemcpyAsync(s.gdp_ssm_state_ptr(), ssm.data(), ssm.size() * 4, cudaMemcpyHostToDevice, e.main_stream_)); }
        CK(cudaStreamSynchronize(e.main_stream_));
    }
    // Copies the first `have` computed pages over the rest of the history, with noise in the index keys so that no two scores tie.
    void invent(int have, int pages) {
        auto& p = e.kv_pool_; auto& t = p.slot_pages[0]; const size_t kp = KV_PAGE_BYTES, ip = 132 * KV_PAGE_TOKENS;
        for (int l = 0; l < p.num_layers; l++) for (int q = have; q < pages; q++) {
            const size_t from = size_t(l) * p.page_capacity + t[q % have], to = size_t(l) * p.page_capacity + t[q];
            auto k = bytes(p.kv_base + from * kp, kp), x = bytes(p.idx_base + from * ip, ip); std::mt19937 g(q * 64 + l);
            for (size_t i = 0; i < size_t(128) * KV_PAGE_TOKENS; i++) if ((x[i] & 0x78) && (x[i] & 0x78) != 0x78) x[i] ^= g() & 3;
            CK(cudaMemcpyAsync(p.kv_base + to * kp, k.data(), kp, cudaMemcpyHostToDevice, e.main_stream_)); CK(cudaMemcpyAsync(p.idx_base + to * ip, x.data(), ip, cudaMemcpyHostToDevice, e.main_stream_)); CK(cudaStreamSynchronize(e.main_stream_));
        }
    }
    bool part() const { return a.blocks > 0 && a.blocks < int(e.weights_.blocks.size()); }
    void after_chunk(int i, int T) {
        const size_t row = size_t(e.weights_.cfg.dim) * 2 * e.weights_.cfg.num_residual_streams;
        if (part()) { look("residual streams of chunk " + std::to_string(i), e.scratch_.wide_streams, size_t(T) * row, row); return; }
        look("hidden states of chunk " + std::to_string(i), e.scratch_.final_hidden, size_t(T) * e.weights_.cfg.dim * 2, e.weights_.cfg.dim * 2); }

    void open() {
        RuntimeConfig rt; rt.model_dir = a.model; rt.pca_sidecar_path = a.model + "/pca256.bin"; rt.tp_world = 2; rt.tp_rank = rank;
        int total = a.history, big = 512; for (int c : a.chunks) { total += c; big = std::max(big, c); }
        rt.max_batch_tokens = big; rt.max_seq_len = std::max(16384, (total + 1024 + 255) / 256 * 256); rt.max_slots = 1; rt.mtp_steps = 0;
        setenv("NC_KV_POOL_PAGES", std::to_string((total + 255) / 256 + 24).c_str(), 0);
        if (!e.init(rt)) { std::printf("rank %d: init failed\n", rank); std::exit(3); }
        if (gpuemu_name_stream) { gpuemu_name_stream(e.main_stream_, "main"); gpuemu_name_stream(e.moe_stream_, "moe"); gpuemu_name_stream(e.rdma_stream_, "rdma"); }
        if (gpuemu_name) {
            const auto& c = e.weights_.cfg; auto& s = e.scratch_; const size_t T = big, D = c.dim;
            auto n = [&](void* p, size_t b, const char* x) { if (p) gpuemu_name(p, b, x); };
            n(s.wide_streams, T * D * 2 * c.num_residual_streams, "wide_streams"); n(s.normed_a, T * D * 2, "normed_a"); n(s.normed_b, T * D * 2, "normed_b"); n(s.normed_ffn, T * D * 2, "normed_ffn");
            n(s.mixer_out, T * D * 2, "mixer_out"); n(s.shared_out, T * D * 2, "shared_out"); n(s.routed_out, T * D * 2, "routed_out"); n(s.w_dequant, s.w_dequant_bytes, "w_dequant"); n(s.moe_inter, 1 << 20, "moe_inter");
            n(s.gdp_qkv_gate, T * 20 * 768 * 2, "gdp_qkv_gate"); n(s.smqa_qkv, 1 << 20, "smqa_qkv"); n(s.idx_kw_raw, 1 << 20, "idx_kw_raw"); n(s.idx_topk, T * 2048 * 4, "idx_topk"); n(s.moe_latent_in, 1 << 20, "moe_latent_in"); n(s.moe_latent_o, 1 << 20, "moe_latent_o");
        }
    }
    std::string ref_id() const { std::string s = a.model + " history " + std::to_string(a.history) + " blocks " + std::to_string(a.first) + " to " + std::to_string(a.blocks) + " chunks"; for (int c : a.chunks) s += " " + std::to_string(c); return s; }
    void keep_ref() const {
        if (a.ref.empty()) return;
        const std::string f = a.ref + "." + std::to_string(rank); FILE* o = std::fopen((f + ".new").c_str(), "wb"); if (!o) { std::perror(f.c_str()); std::exit(3); }
        auto put = [&](const void* p, uint64_t n) { if (std::fwrite(&n, 8, 1, o) != 1 || std::fwrite(p, 1, n, o) != n) { std::perror(f.c_str()); std::exit(3); } };
        const std::string id = ref_id(); put(id.data(), id.size()); for (size_t i = 0; i < ref.size(); i++) { put(names[i].data(), names[i].size()); put(ref[i].data(), ref[i].size()); }
        std::fclose(o); std::rename((f + ".new").c_str(), f.c_str());
    }
    bool load_ref() {
        FILE* i = a.ref.empty() ? nullptr : std::fopen((a.ref + "." + std::to_string(rank)).c_str(), "rb"); if (!i) return false;
        auto get = [&](auto& v) { uint64_t n; if (std::fread(&n, 8, 1, i) != 1) return false; v.resize(n); return std::fread(&v[0], 1, n, i) == n; };
        std::string id, name; std::vector<uint8_t> v; const bool ok = get(id) && id == ref_id();
        while (ok && get(name) && get(v)) { names.push_back(name); ref.push_back(v); }
        std::fclose(i); return ok && !ref.empty();
    }
    void cmd(uint32_t op, int a_, const void* p = nullptr, size_t n = 0) { TpCmdHeader h{}; h.op = op; h.a = a_; h.payload_bytes = uint32_t(n); e.tp_.send_cmd(h, p); }

    // Commands of the test itself, on the engine's own control channel so that both ranks stay in step
    enum : uint32_t { KNOBS = 70, STATE = 71, SAVE = 72, RESTORE = 73, INVENT = 74, HIDDEN = 75, NEXT = 76, HAVE = 77, SYNC = 78, FILL = 79 };
    void apply(uint32_t op, int x, const std::vector<uint8_t>& p) {
        int v[8] = {}; memcpy(v, p.data(), std::min(p.size(), sizeof v)); CK(cudaDeviceSynchronize());
        if (op == KNOBS) { const Knobs k{v[0], v[1], v[2], v[3], v[4], v[5], v[6]}; set(k); cur = 0; knobs_on = std::any_of(v, v + 7, [](int x) { return x != 0; }); if (gpuemu_schedule) gpuemu_schedule(); if (gpuemu_mark) gpuemu_mark(text(k).c_str()); }
        else if (op == SYNC) first = false;
        else if (op == FILL) {                                                // residual streams in front of block --first
            const size_t n = size_t(v[1]) * e.weights_.cfg.dim * e.weights_.cfg.num_residual_streams; std::vector<__nv_bfloat16> h(n);
            std::mt19937 g(v[0] + 5); std::vector<float> t(1 << 16); std::normal_distribution<float> d; for (auto& f : t) f = d(g);
            for (auto& f : h) f = __float2bfloat16(t[g() & 0xffff]);
            CK(cudaMemcpyAsync(e.scratch_.wide_streams, h.data(), n * 2, cudaMemcpyHostToDevice, e.main_stream_)); CK(cudaStreamSynchronize(e.main_stream_));
        }
        else if (op == STATE) { state(x ? "at the end" : "of the history"); if (x) schedule(); }
        else if (op == SAVE) save(); else if (op == RESTORE) restore(x); else if (op == INVENT) invent(v[0], v[1]); else if (op == HIDDEN) after_chunk(v[0], v[1]); else if (op == NEXT) { first = false; keep_ref(); }
        else if (op == HAVE) { if (load_ref()) sh->have++; }
    }
    void both(uint32_t op, int x, std::vector<int> v = {0}) { std::vector<uint8_t> b(v.size() * 4); memcpy(b.data(), v.data(), b.size()); cmd(op, x, b.data(), b.size()); apply(op, x, b); }

    void lead() {
        std::mt19937 g(3); int total = a.history; for (int c : a.chunks) total += c;
        std::vector<int> tok(total + 8); for (auto& t : tok) t = 16 + int(g() % (e.weights_.cfg.vocab_size - 16));
        auto chunk = [&](int pos, int T) {
            CK(cudaMemcpyAsync(e.scratch_.d_tokens, &tok[pos], T * 4, cudaMemcpyHostToDevice, e.main_stream_)); CK(cudaStreamSynchronize(e.main_stream_));
            if (!e.ensure_slot_kv_pages(0, pos + T, e.main_stream_)) { std::printf("KV pool too small\n"); std::exit(3); }
            if (a.first) both(FILL, 0, {pos, T});
            e.forward_trunk_range(e.scratch_.d_tokens, T, a.first, part() ? a.blocks : int(e.weights_.blocks.size()), e.scratch_.wide_streams, false, part() ? nullptr : e.scratch_.final_hidden, nullptr, nullptr, 0);
            CK(cudaStreamSynchronize(e.main_stream_));
        };
        both(HAVE, 0); while (sh->seen < 1) usleep(1000);
        const bool have = sh->have == 2; first = !have; if (have) both(SYNC, 1);
        both(RESTORE, 0);
        if (a.history) {
            const int base = std::min({a.history, e.weights_.rt.max_batch_tokens, 512}) / 256 * 256; chunk(0, base); both(SAVE, 0);
            if (!e.ensure_slot_kv_pages(0, total, e.main_stream_)) std::exit(3);
            both(INVENT, 0, {base / 256, (a.history + 255) / 256});
        }
        int n = 0; auto ks = matrix(a.matrix); if (have) { std::printf("  results without the knobs from %s\n", a.ref.c_str()); ks.erase(ks.begin()); }
        for (int rep = 0; rep < a.reps; rep++) for (auto& k : ks) {
            const auto t0 = std::chrono::steady_clock::now(); const int before = sh->bad;
            both(KNOBS, 0, {k.train, k.early, k.stream, k.pack, k.pipe, k.index, k.attn}); both(RESTORE, a.history);
            int pos = a.history; for (size_t i = 0; i < a.chunks.size(); i++) { chunk(pos, a.chunks[i]); pos += a.chunks[i]; both(HIDDEN, 0, {int(i), a.chunks[i]}); }
            both(STATE, 1); if (!n && !have) both(NEXT, 0);
            cmd(uint32_t(TpOp::RESET_SLOT), 0); usleep(1000);
            std::printf("  [%s] %s, %.0f s of emulation\n", sh->bad == before ? n || have ? "PASS" : "REF " : "FAIL", text(k).c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); std::fflush(stdout); n++;
        }
        PeerWatch::get().expect_close(); cmd(uint32_t(TpOp::SHUTDOWN), 0); CK(cudaDeviceSynchronize());
        if (af_strict()) {
            const AfStrictStats st = af_strict_stats(); const bool ok = st.lists > 0 && st.wrong == 0 && st.sums == 0; if (!ok) sh->bad++;
            std::printf("  [%s] AF_STRICT_SUMS=1 on rank 0: %u DSA lists put in order, %u of them are no top-k, %u wrong row sums\n", ok ? "PASS" : "FAIL", st.lists, st.wrong, st.sums);
        }
    }
    void follow() {                                                           // the cases of run_tp_worker_loop that a prefill needs
        for (;;) {
            TpCmdHeader h{}; std::vector<uint8_t> p; if (!e.tp_.recv_cmd(h, p)) std::exit(3);
            if (h.op == uint32_t(TpOp::SHUTDOWN)) { PeerWatch::get().expect_close(); break; }
            if (h.op == uint32_t(TpOp::RESET_SLOT)) e.slots_[h.a].reset(e.main_stream_);
            else if (h.op == uint32_t(TpOp::KV_SYNC_TABLE)) { auto& sp = e.kv_pool_.slot_pages[h.a]; const int cnt = int(p.size() / 4); sp.resize(std::max<size_t>(sp.size(), h.c + cnt)); memcpy(sp.data() + h.c, p.data(), p.size()); e.kv_pool_.sync_slot_table(h.a, h.c, e.main_stream_); }
            else if (h.op == uint32_t(TpOp::FORWARD_TRUNK_RANGE)) {
                int pos; memcpy(&pos, p.data(), 4); e.slots_[h.a].cur_pos = pos; if (h.c == 0) e.tp_.broadcast_i32(e.scratch_.d_tokens, h.b, e.main_stream_);
                e.forward_trunk_range(e.scratch_.d_tokens, h.b, h.c, h.d, e.scratch_.wide_streams, false, e.scratch_.final_hidden, nullptr, nullptr, h.a, ((h.e & 8) ? 1 : 0) | ((h.e & 16) ? 2 : 0));
            } else if (h.op >= KNOBS && h.op <= FILL) { apply(h.op, h.a, p); sh->seen++; }
            else { std::printf("rank 1: unexpected command %u\n", h.op); std::exit(3); }
        }
        CK(cudaDeviceSynchronize());
    }
};

int main(int argc, char** argv) {
    Args a; for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--model") a.model = v; else if (k == "--matrix") a.matrix = v; else if (k == "--ref") a.ref = v; else if (k == "--blocks") a.blocks = std::stoi(v); else if (k == "--first") a.first = std::stoi(v); else if (k == "--history") a.history = std::stoi(v); else if (k == "--reps") a.reps = std::stoi(v);
        else if (k == "--chunks") { a.chunks.clear(); std::stringstream s(v); std::string x; while (std::getline(s, x, ',')) a.chunks.push_back(std::stoi(x)); }
        else { std::printf("unknown option %s\n", k.c_str()); return 2; }
    }
    if (a.matrix == "index") setenv("AF_STRICT_SUMS", "1", 0);
    setenv("AF_TINY_MODEL", "1", 1); setenv("NC_RDMA_PROXY_CPU", "-1", 0); setenv("NC_SPARK_MEM_RESERVE_GIB", "5", 0); setenv("EMU_HANG_SEC", "900", 0);
    if (a.history) setenv("NC_FLASH_V7_DSA_SP_MIN_LONG", "256", 0);            // upstream divides the DSA scoring only from 2048 rows on
    auto* sh = new (mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0)) Shared();
    const pid_t child = fork();                                                // before the first CUDA call
    const int rank = child == 0 ? 1 : 0;
    if (rank) { if (const char* m = getenv("EMU_MANIFEST")) setenv("EMU_MANIFEST", (std::string(m) + ".1").c_str(), 1); if (const char* t = getenv("EMU_ORDER_TRACE")) setenv("EMU_ORDER_TRACE", (std::string(t) + ".1").c_str(), 1); (void)!freopen((std::string(getenv("TRUNK_LOG") ? getenv("TRUNK_LOG") : "/tmp/trunk_engine") + ".rank1").c_str(), "w", stdout); }
    auto* r = new Rank(); r->a = a; r->rank = rank; r->sh = sh; r->open();
    if (rank) { r->follow(); PeerWatch::get().stop(); std::fflush(stdout); std::exit(0); }
    std::printf("ready: %zu blocks, dim %d\n", r->e.weights_.blocks.size(), r->e.weights_.cfg.dim); std::fflush(stdout);
    r->lead();
    PeerWatch::get().stop(); int st = 0; waitpid(child, &st, 0);
    if (!WIFEXITED(st) || WEXITSTATUS(st)) { std::printf("rank 1 ended with status 0x%x\n", st); sh->bad++; }
    std::printf("\n=== %s (%d differences) ===\n", sh->bad ? "FAILED" : "ALL PASSED", sh->bad.load()); std::fflush(stdout);
    std::exit(sh->bad ? 1 : 0);
}
