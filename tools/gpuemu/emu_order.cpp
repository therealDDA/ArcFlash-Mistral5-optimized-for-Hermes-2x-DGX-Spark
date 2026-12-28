// EMU_ORDER: finds work on different streams that touches the same device memory without an order between the two.
//
// Every operation (kernel, copy, memset, BLAS call, graph launch) records which 4-byte words it loads and stores while it runs. Every
// operation also carries a vector clock: one counter per stream, joined over stream order, event waits, the rules of the NULL stream
// and host synchronisation. Two operations whose clocks do not order them and that touch the same word, at least one of them with a
// store, are an error, whatever the order in which they happened to run. One eager run therefore checks every legal schedule of the
// operations it has seen. Accesses of the CPU, of the NIC and between nodes of one graph are not tracked.
//
//   EMU_ORDER=1              report unordered pairs
//   EMU_ORDER=2              also explain every event wait at exit: which accesses would be unordered without it
//   EMU_ORDER_TRACE=file     one JSON line per operation: stream, kernel, grid, waits, ranges read and written
#include "emu_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>

namespace emu {
namespace {
constexpr int PW = 16;                                            // 64-bit words per page and direction: 4096 / 4 / 64
constexpr u64 FULL = ~0ull;
struct Page { u64 pg; u64* bits; bool r, w; };                    // bits == nullptr: r and w hold for every word of the page
}
struct Foot {
    std::mutex mu; std::unordered_map<u64, u64*> live;            // while running: 16 words loaded, 16 words stored
    std::vector<Page> pages;                                      // afterwards, sorted
    u64 rlo = FULL, rhi = 0, wlo = FULL, whi = 0;                  // page bounds of loads and stores
    ~Foot() { for (auto& x : live) free(x.second); for (auto& p : pages) free(p.bits); }
    u64* get(u64 pg) { std::lock_guard<std::mutex> l(mu); auto& b = live[pg]; if (!b) b = (u64*)calloc(2 * PW, 8); return b; }
    void note(u64 a, u64 n, bool store) {
        if (!n) return;
        for (u64 w = a >> 2, e = (a + n + 3) >> 2; w < e;) {
            u64* b = get(w >> 10) + (store ? PW : 0); u64 stop = std::min(e, (w | 1023) + 1);
            while (w < stop) {
                u64 k = std::min<u64>(64 - (w & 63), stop - w), m = (k == 64 ? FULL : (1ull << k) - 1) << (w & 63);
                __atomic_fetch_or(&b[(w & 1023) >> 6], m, __ATOMIC_RELAXED); w += k;
            }
        }
    }
    void seal() {
        std::lock_guard<std::mutex> l(mu); pages.reserve(live.size());
        for (auto& [pg, b] : live) {
            u64 ra = 0, rn = FULL, wa = 0, wn = FULL; for (int i = 0; i < PW; i++) { ra |= b[i]; rn &= b[i]; wa |= b[PW + i]; wn &= b[PW + i]; }
            Page p{pg, b, ra != 0, wa != 0};
            if ((!ra || rn == FULL) && (!wa || wn == FULL)) { free(b); p.bits = nullptr; }
            if (ra) { rlo = std::min(rlo, pg); rhi = std::max(rhi, pg); } if (wa) { wlo = std::min(wlo, pg); whi = std::max(whi, pg); }
            pages.push_back(p);
        }
        live.clear(); std::sort(pages.begin(), pages.end(), [](const Page& a, const Page& b) { return a.pg < b.pg; });
    }
};
struct OrderOp {
    int dev, sid, vid; u64 seq, idx; std::vector<u64> vc; std::string what; std::shared_ptr<Foot> foot = std::make_shared<Foot>();
    std::vector<std::shared_ptr<OrderOp>> waits; bool is_wait = false; u64 near = 0; std::vector<u64> dep_idx;
};
namespace {
struct Hit { u64 addr = 0, words = 0; bool p_store = false, q_store = false; };
struct State {
    std::mutex mu; std::vector<u64> host; std::vector<std::shared_ptr<OrderOp>> last;      // last operation per stream
    std::vector<std::shared_ptr<OrderOp>> hist, all; std::set<std::shared_ptr<OrderOp>> open; std::vector<std::vector<u64>> hostclk;
    struct Pair { u64 p, q; Hit h; }; std::vector<Pair> pairs;                             // ordered across streams, EMU_ORDER=2
    std::set<std::string> told; u64 bad = 0, ops = 0, nwait = 0; std::FILE* trace = nullptr;
    std::map<u64, std::pair<u64, std::string>> names; std::map<int, std::string> snames;
};
State& S() { static State* s = [] { auto* x = new State(); if (const char* t = getenv("EMU_ORDER_TRACE")) x->trace = std::fopen(t, "w"); return x; }(); return *s; }
thread_local Foot* tl_foot;
void join(std::vector<u64>& a, const std::vector<u64>& b) { if (a.size() < b.size()) a.resize(b.size()); for (size_t i = 0; i < b.size(); i++) a[i] = std::max(a[i], b[i]); }
bool before(const OrderOp& p, const std::vector<u64>& vc) { return (size_t)p.vid < vc.size() && vc[p.vid] >= p.seq; }

bool overlap(const Foot& p, const Foot& q, Hit& h) {
    auto meets = [](u64 al, u64 ah, u64 bl, u64 bh) { return al <= bh && bl <= ah && al != FULL && bl != FULL; };
    if (!meets(p.wlo, p.whi, q.wlo, q.whi) && !meets(p.wlo, p.whi, q.rlo, q.rhi) && !meets(p.rlo, p.rhi, q.wlo, q.whi)) return false;
    auto a = p.pages.begin(), b = q.pages.begin();
    while (a != p.pages.end() && b != q.pages.end()) {
        if (a->pg < b->pg) { a = std::lower_bound(a, p.pages.end(), b->pg, [](const Page& x, u64 v) { return x.pg < v; }); continue; }
        if (b->pg < a->pg) { b = std::lower_bound(b, q.pages.end(), a->pg, [](const Page& x, u64 v) { return x.pg < v; }); continue; }
        if (a->w || b->w) for (int i = 0; i < PW; i++) {
            u64 ar = a->bits ? a->bits[i] : a->r ? FULL : 0, aw = a->bits ? a->bits[PW + i] : a->w ? FULL : 0;
            u64 br = b->bits ? b->bits[i] : b->r ? FULL : 0, bw = b->bits ? b->bits[PW + i] : b->w ? FULL : 0;
            u64 c = (aw & (br | bw)) | (bw & ar); if (!c) continue;
            if (!h.words) h.addr = (a->pg << 12) + (u64)(i * 64 + __builtin_ctzll(c)) * 4;
            h.words += __builtin_popcountll(c); h.p_store |= (aw & (br | bw)) != 0; h.q_store |= (bw & (ar | aw)) != 0;
        }
        ++a; ++b;
    }
    return h.words != 0;
}
std::string stream_name(const OrderOp& o) {
    auto it = S().snames.find(o.vid); std::string s = it != S().snames.end() ? it->second : o.sid ? "stream " + std::to_string(o.sid) : "NULL stream";
    return s;
}
std::string place(u64 a) {
    auto& s = S(); auto it = s.names.upper_bound(a);
    if (it != s.names.begin() && a < std::prev(it)->first + std::prev(it)->second.first) { --it; return it->second.second + " + " + std::to_string(a - it->first); }
    return describe_addr(a);
}
std::string pair_text(const OrderOp& p, const OrderOp& q, const Hit& h) {
    char b[1200]; std::snprintf(b, sizeof b, "%s (%s, operation %llu) %s and %s (%s, operation %llu) %s %llu bytes from %s", p.what.c_str(), stream_name(p).c_str(), (unsigned long long)p.idx, h.p_store ? "writes" : "reads",
        q.what.c_str(), stream_name(q).c_str(), (unsigned long long)q.idx, h.q_store ? "writes" : "reads", (unsigned long long)h.words * 4, place(h.addr).c_str());
    return b;
}
void trace_op(const OrderOp& o) {
    auto& s = S(); auto ranges = [&](int dir) {
        std::string r = "["; u64 lo = 0, hi = 0; bool open = false; int n = 0;
        auto put = [&] { if (open && n++ < 4096) r += (r.size() > 1 ? ",[" : "[") + std::to_string(lo - (u64)emu_arena) + "," + std::to_string(hi - lo) + "]"; open = false; };
        for (auto& p : o.foot->pages) for (int i = 0; i < PW; i++) {
            u64 m = p.bits ? p.bits[dir * PW + i] : (dir ? p.w : p.r) ? FULL : 0, base = (p.pg << 12) + i * 256;
            while (m) { int f = __builtin_ctzll(m); u64 t = m >> f; int c = t == FULL ? 64 : __builtin_ctzll(~t); u64 a = base + f * 4;
                if (open && a == hi) hi = a + c * 4; else { put(); lo = a; hi = a + c * 4; open = true; }
                if (f + c >= 64) break; m &= ~(((1ull << c) - 1) << f); }
        }
        put(); return r + "]"; };
    std::string w = "["; for (auto& x : o.waits) w += (w.size() > 1 ? "," : "") + std::to_string(x->idx); w += "]";
    std::fprintf(s.trace, "{\"op\":%llu,\"dev\":%d,\"stream\":\"%s\",\"what\":\"%s\",\"after\":%s,\"reads\":%s,\"writes\":%s}\n", (unsigned long long)o.idx, o.dev, stream_name(o).c_str(), o.what.c_str(), w.c_str(), ranges(0).c_str(), ranges(1).c_str());
}
}  // namespace

Foot* foot_sink() { static Foot* f = new Foot(); return f; }
Foot* foot_current() { return tl_foot; }
void foot_set_current(Foot* f) { tl_foot = f; }
Foot* foot_of(const std::shared_ptr<OrderOp>& o) { return o ? o->foot.get() : nullptr; }
void foot_note(const void* p, size_t n, bool store) { if (tl_foot && in_arena(p)) tl_foot->note((u64)p, n, store); }

// Called in submission order. deps[0] is the previous operation of the stream.
std::shared_ptr<OrderOp> order_submit(int dev, int sid, int& vid, const std::string& what, bool is_wait, const std::vector<std::shared_ptr<OrderOp>>& deps) {
    auto& s = S(); std::lock_guard<std::mutex> l(s.mu);
    if (vid < 0) { vid = (int)s.last.size(); s.last.push_back(nullptr); s.host.resize(s.last.size()); }
    auto o = std::make_shared<OrderOp>(); o->dev = dev; o->sid = sid; o->vid = vid; o->what = what; o->is_wait = is_wait; o->idx = ++s.ops; o->vc = s.host;
    bool first = true; for (auto& d : deps) { if (d) { join(o->vc, d->vc); if (!first) o->waits.push_back(d); if (opt.order > 1) o->dep_idx.push_back(d->idx); } first = false; }
    if (o->vc.size() <= (size_t)vid) o->vc.resize(vid + 1);
    o->seq = ++o->vc[vid]; s.last[vid] = o; s.open.insert(o); s.nwait += is_wait;
    if (opt.order > 1) { s.all.push_back(o); s.hostclk.push_back(s.host); }
    return o;
}
void order_host_wait(const std::shared_ptr<OrderOp>& o) { if (!o) return; auto& s = S(); std::lock_guard<std::mutex> l(s.mu); join(s.host, o->vc); }

void order_done(const std::shared_ptr<OrderOp>& o) {
    o->foot->seal(); auto& s = S(); std::unique_lock<std::mutex> l(s.mu); std::vector<std::string> msgs;
    if (s.trace) trace_op(*o);
    if (!o->foot->pages.empty()) {
        for (auto& p : s.hist) {
            if (p->dev != o->dev || p->vid == o->vid) continue;
            bool pq = before(*p, o->vc), qp = before(*o, p->vc);
            if ((pq || qp) && opt.order < 2) continue;
            Hit h; if (!overlap(*p->foot, *o->foot, h)) continue;
            if (pq) { s.pairs.push_back({p->idx, o->idx, h}); continue; }
            if (qp) { std::swap(h.p_store, h.q_store); s.pairs.push_back({o->idx, p->idx, h}); continue; }
            s.bad++; if (s.told.insert(p->what + "|" + o->what + "|" + std::to_string(h.p_store * 2 + h.q_store)).second) msgs.push_back("no order between " + pair_text(*p, *o, h));
        }
        s.hist.push_back(o);
    }
    // An operation that every later one is ordered after (stream order or host synchronisation) is not needed any more.
    std::vector<u64> low; bool any = false;
    auto meet = [&](std::vector<u64> v) { if (!any) { low = std::move(v); any = true; return; } low.resize(std::max(low.size(), v.size())); v.resize(low.size()); for (size_t i = 0; i < low.size(); i++) low[i] = std::min(low[i], v[i]); };
    if (opt.order > 1) meet(s.host);
    else for (auto& t : s.last) { if (!t) continue; std::vector<u64> v = t->vc; join(v, s.host); meet(std::move(v)); }
    s.open.erase(o); for (auto& t : s.open) meet(opt.order > 1 ? s.hostclk[t->idx - 1] : t->vc);     // submitted before the host waited, not finished yet: knows nothing of that wait
    s.hist.erase(std::remove_if(s.hist.begin(), s.hist.end(), [&](const std::shared_ptr<OrderOp>& p) { return before(*p, low); }), s.hist.end());
    l.unlock();
    for (auto& m : msgs) report(1, "%s", m.c_str());
}
void order_never_recorded(const char* what) { auto& s = S(); std::lock_guard<std::mutex> l(s.mu); if (s.told.insert("never").second) std::fprintf(stderr, "[gpuemu] order: %s waits for an event that was never recorded, which orders nothing\n", what); }
void order_name_mem(const void* p, size_t n, const char* name) { auto& s = S(); std::lock_guard<std::mutex> l(s.mu); s.names[(u64)p] = {n, name}; }
void order_name_stream(int& vid, const char* name) { auto& s = S(); std::lock_guard<std::mutex> l(s.mu); if (vid < 0) { vid = (int)s.last.size(); s.last.push_back(nullptr); s.host.resize(s.last.size()); } s.snames[vid] = name; }

void order_mark(const char* text) { auto& s = S(); std::lock_guard<std::mutex> l(s.mu); if (s.trace) std::fprintf(s.trace, "{\"mark\":\"%s\",\"op\":%llu}\n", text, (unsigned long long)s.ops); }

void order_summary() {
    auto& s = S(); std::lock_guard<std::mutex> l(s.mu); if (s.trace) std::fflush(s.trace);
    std::fprintf(stderr, "[gpuemu] order: %llu operations on %zu streams, %llu event waits, %llu unordered pairs\n", (unsigned long long)s.ops, s.last.size(), (unsigned long long)s.nwait, (unsigned long long)s.bad);
    if (opt.order < 2) return;
    // Drop one event wait at a time, recompute the clocks and look for a pair that is no longer ordered.
    struct Row { u64 n = 0, needed = 0; std::string why; }; std::map<std::string, Row> rows; size_t N = s.all.size();
    std::vector<std::vector<u64>> vc(N);
    auto label = [&](size_t i, int step) { for (size_t j = i; j < N; j += step) { auto& o = *s.all[j]; if (o.vid == s.all[i]->vid && !o.foot->pages.empty()) return o.what; if (!j && step < 0) break; } return std::string("-"); };
    auto next = [&](size_t i) { return label(i, 1); };
    auto prev = [&](size_t i) { for (size_t j = i + 1; j-- > 0;) { auto& o = *s.all[j]; if (o.vid == s.all[i]->vid && !o.foot->pages.empty()) return o.what; } return std::string("start"); };
    std::sort(s.pairs.begin(), s.pairs.end(), [](const State::Pair& a, const State::Pair& b) { return a.q < b.q; });
    for (size_t w = 0; w < N; w++) {
        auto& W = *s.all[w]; if (!W.is_wait || W.waits.empty()) continue;
        for (size_t i = w; i < N; i++) {
            auto& o = *s.all[i]; auto& v = vc[i]; v = s.hostclk[i];
            size_t nd = i == w ? o.dep_idx.size() - W.waits.size() : o.dep_idx.size();
            for (size_t d = 0; d < nd; d++) { u64 k = o.dep_idx[d] - 1; join(v, k < w ? s.all[k]->vc : vc[k]); }
            if (v.size() <= (size_t)o.vid) v.resize(o.vid + 1); v[o.vid] = o.seq;
        }
        const State::Pair* hit = nullptr;
        for (auto it = std::lower_bound(s.pairs.begin(), s.pairs.end(), w + 1, [](const State::Pair& a, u64 x) { return a.q < x; }); it != s.pairs.end(); ++it) if (!before(*s.all[it->p - 1], vc[it->q - 1])) { hit = &*it; break; }
        auto& r = rows[stream_name(W) + " before " + next(w) + " waits for " + stream_name(*W.waits[0]) + " after " + prev(W.waits[0]->idx - 1)];
        r.n++; if (hit) { r.needed++; if (r.why.empty()) r.why = pair_text(*s.all[hit->p - 1], *s.all[hit->q - 1], hit->h); }
    }
    for (auto& [k, r] : rows) std::fprintf(stderr, "[gpuemu] wait: %s: %llu of %llu needed%s%s\n", k.c_str(), (unsigned long long)r.needed, (unsigned long long)r.n, r.needed ? ", for example " : "", r.why.c_str());
}
}  // namespace emu

extern "C" void emu_foot_page(Cta* c, u64 page) {
    FootLine& e = c->foot[page & 63]; e.page = page; emu::Foot* f = c->g->foot ? c->g->foot : emu::foot_sink(); e.bits = f->get(page);
}
