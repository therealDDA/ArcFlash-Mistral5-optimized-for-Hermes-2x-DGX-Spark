// gpuemu core: device memory with guard zones, fibers, warp / CTA rendezvous, grid scheduler, checkers and the
// just-in-time translation of PTX kernels.
#include "emu_internal.h"

#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cxxabi.h>
#include <dlfcn.h>
#include <fstream>
#include <pthread.h>
#include <set>
#include <signal.h>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <thread>
#include <time.h>
#include <unistd.h>

// ---------------------------------------------------------------------------------------------------------------------
// context switch: callee saved registers only
// ---------------------------------------------------------------------------------------------------------------------
__asm__(R"(
    .text
    .align 4
    .global emu_ctx_switch
    .type emu_ctx_switch, %function
emu_ctx_switch:
    hint #34
    stp x29, x30, [sp, #-160]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    mov x9, sp
    str x9, [x0]
    mov sp, x1
    ldp x19, x20, [sp, #16]
    ldp x21, x22, [sp, #32]
    ldp x23, x24, [sp, #48]
    ldp x25, x26, [sp, #64]
    ldp x27, x28, [sp, #80]
    ldp d8, d9, [sp, #96]
    ldp d10, d11, [sp, #112]
    ldp d12, d13, [sp, #128]
    ldp d14, d15, [sp, #144]
    ldp x29, x30, [sp], #160
    ret
    .size emu_ctx_switch, . - emu_ctx_switch
    .global emu_fiber_tramp
    .type emu_fiber_tramp, %function
emu_fiber_tramp:
    hint #36
    mov x0, x19
    blr x20
    mov x0, x19
    bl emu_thread_exit
    brk #1
    .size emu_fiber_tramp, . - emu_fiber_tramp
)");
extern "C" void emu_ctx_switch(void** save, void* load);
extern "C" void emu_fiber_tramp();
extern "C" __attribute__((used)) void emu_thread_exit(Thr*);

extern "C" { u8 *emu_arena, *emu_pg, *emu_fine, *emu_initmap; }

namespace emu {
Options& opt = *new Options();               // never destroyed: when two rank threads call exit() at once, one still writes the summary while the other tears down
std::atomic<u64> n_errors{0}, n_warnings{0}, activity{0};

static constexpr size_t STACK_BYTES = 128 << 10;       // virtual; only touched pages are committed
static constexpr u64 ARENA = EMU_ARENA_BYTES;
static constexpr u8 POISON_DEV = 0xFE, POISON_SHM = 0xFF;

u64 now_ns() { timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (u64)ts.tv_sec * 1000000000ull + ts.tv_nsec; }
u64 rnd(u64& s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }

void die(const char* fmt, ...) {
    va_list ap; va_start(ap, fmt);
    std::fprintf(stderr, "[gpuemu] fatal: "); std::vfprintf(stderr, fmt, ap); std::fprintf(stderr, "\n"); va_end(ap);
    std::fflush(stdout); std::fflush(stderr); std::_Exit(97);
}
static std::mutex& g_rep_mu = *new std::mutex();
void report(int fatal_kind, const char* fmt, ...) {
    char buf[4096]; va_list ap; va_start(ap, fmt); std::vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
    std::lock_guard<std::mutex> l(g_rep_mu);
    std::fflush(stdout);
    if (fatal_kind) {
        u64 n = ++n_errors;
        if (n <= 200) std::fprintf(stderr, "[gpuemu] ERROR %s\n", buf);
        if (opt.fatal) { std::fflush(stdout); std::fflush(stderr); std::_Exit(97); }
    } else {
        ++n_warnings; std::fprintf(stderr, "[gpuemu] warning %s\n", buf);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// device memory: never reused address space, 64 KiB guard on both sides, byte exact bounds
// ---------------------------------------------------------------------------------------------------------------------
struct Alloc { u64 base; size_t size; std::string what; bool live; };
static std::mutex& g_mem_mu = *new std::mutex();
static std::map<u64, Alloc>& g_allocs = *new std::map<u64, Alloc>();           // by base, freed ones are kept for diagnostics
static u64 g_bump = 1 << 20;
static size_t g_live = 0;

// EMU_RACE: the last store (g_gw) and the last load (g_gr) of every 4 bytes of device memory, only valid within one launch.
// store: launch 16 | CTA 20 | barrier interval 12 | a flag 1 | changed nothing 1 | thread 10 | bytes 4
// load:  launch 16 | CTA 20 | barrier interval 14 | warp 5 | several warps 1 | several CTAs 1 | 0 | bytes 4
// Loads from buffers above 32 MiB are only noted in 64 KiB blocks that a kernel has written before: weights would triple the host memory.
constexpr u64 GFLAG = 0x8000, GQUIET = 0x4000, GNIC = 0x4fff;
// GNIC: the network card wrote the word, in no launch: 0 16 | number of the write 22 | queue pair 10 | GNIC 16. Queue pairs have no order among
// each other, so a word may be read when a flag has been seen that came later on the same queue pair, or when it was there before the launch.
static std::atomic<u64> g_nic_count{0}, g_nic_seen[1024];
static bool is_nic(u64 w) { return (w & 0xffff) == GNIC && !(w >> 48); }
static u64 nic_number(u64 w) { const u64 now = g_nic_count; return now - ((now - (w >> 26)) & 0x3fffff); }
static u64 *g_gw = nullptr, *g_gr = nullptr; static u8* g_gnote = nullptr;

static void arena_init() {
    auto rsv = [](size_t n) {
        void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) die("cannot reserve %zu GiB of address space", n >> 30);
        return (u8*)p;
    };
    u8* a = rsv(ARENA + (2 << 20));
    emu_arena = (u8*)(((u64)a + (2 << 20) - 1) & ~((2ull << 20) - 1));
    emu_pg = rsv(ARENA >> 16); emu_fine = rsv(ARENA >> 3);
    if (opt.track_init) emu_initmap = rsv(ARENA >> 3);
    if (opt.race) { g_gw = (u64*)rsv(ARENA * 2); g_gr = (u64*)rsv(ARENA * 2); g_gnote = rsv(ARENA >> 16); }
}
bool in_arena(const void* p) { return (u64)p - (u64)emu_arena < ARENA; }

// Junk for new device memory. Large buffers map a file of junk copy-on-write, so they cost host memory only where they are
// written: an engine allocates several times what a small test touches.
static void fill_poison(u8* p, size_t n) {
    constexpr size_t CH = 16u << 20; static int fd = -2; static const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    if (n < (1u << 20)) { memset(p, POISON_DEV, n); return; }
    if (fd == -2) { fd = memfd_create("gpuemu-junk", MFD_CLOEXEC); std::string b(CH, (char)POISON_DEV); if (fd >= 0 && write(fd, b.data(), CH) != (ssize_t)CH) { close(fd); fd = -1; } }
    n = (n + pg - 1) & ~(pg - 1);                   // the rest of the last page belongs to no other buffer
    for (size_t o = 0; o < n; o += CH) {
        size_t m = std::min(CH, n - o);
        if (fd < 0 || mmap(p + o, m, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE, fd, 0) == MAP_FAILED) memset(p + o, POISON_DEV, m);
    }
}
void* dev_alloc(size_t n, bool poison, const char* what) {
    if (n == 0) n = 1;
    std::lock_guard<std::mutex> l(g_mem_mu);
    u64 off = g_bump; size_t span = ((n + 65535) & ~65535ull) + 65536;
    if (off + span > ARENA) die("device address space exhausted");
    g_bump += span;
    // Place the buffer at the start of its page run: hardware alignment is at least 256 B, more would hide bugs only
    // for kernels that need > 64 KiB alignment, which cudaMalloc never promises.
    u64 full = n >> 16;
    memset(emu_pg + (off >> 16), 1, full);
    size_t rest = n - (full << 16);
    if (rest) {
        emu_pg[(off >> 16) + full] = 2;
        u8* f = emu_fine + ((off + (full << 16)) >> 3);
        memset(f, 8, rest >> 3); if (rest & 7) f[rest >> 3] = rest & 7;
    }
    u8* p = emu_arena + off;
    if (poison && opt.poison) fill_poison(p, n);
    if (opt.race && n <= (32u << 20)) memset(g_gnote + (off >> 16), 1, span >> 16);
    g_allocs[(u64)p] = {(u64)p, n, what, true}; g_live += n;
    return p;
}
void dev_free(void* p) {
    std::lock_guard<std::mutex> l(g_mem_mu);
    auto it = g_allocs.find((u64)p);
    if (it == g_allocs.end() || !it->second.live) { report(1, "free of an invalid device pointer %p", p); return; }
    size_t n = it->second.size; u64 off = (u64)p - (u64)emu_arena; size_t span = (n + 65535) & ~65535ull;
    memset(emu_pg + (off >> 16), 0, span >> 16);
    if (n & 65535) memset(emu_fine + ((off + (n & ~65535ull)) >> 3), 0, 8192);
    madvise(p, span, MADV_DONTNEED);
    if (opt.race) { madvise(g_gw + off / 4, span * 2, MADV_DONTNEED); madvise(g_gr + off / 4, span * 2, MADV_DONTNEED); }
    if (emu_initmap) memset(emu_initmap + (off >> 3), 0, span >> 3);
    it->second.live = false; g_live -= n;
}
void race_nic_store(const void* p, size_t n, u32 qp) {
    if (!opt.race || !in_arena(p)) return;
    const u64 w = (++g_nic_count & 0x3fffff) << 26 | (u64)(qp & 1023) << 16 | GNIC;
    for (u64 x = ((u64)p - (u64)emu_arena) >> 2, e = ((u64)p + n - (u64)emu_arena + 3) >> 2; x < e; x++) __atomic_store_n(&g_gw[x], w, __ATOMIC_RELAXED);
}
static void nic_flag_seen(u64 a) {
    __atomic_thread_fence(__ATOMIC_ACQUIRE); const u64 w = __atomic_load_n(&g_gw[(a - (u64)emu_arena) >> 2], __ATOMIC_RELAXED); if (!is_nic(w)) return;
    auto& seen = g_nic_seen[w >> 16 & 1023]; const u64 k = nic_number(w); u64 o = seen; while (o < k && !seen.compare_exchange_weak(o, k)) {}
}
bool dev_range_ok(const void* p, size_t n) {
    std::lock_guard<std::mutex> l(g_mem_mu);
    auto it = g_allocs.upper_bound((u64)p); if (it == g_allocs.begin()) return false; --it;
    return it->second.live && (u64)p + n <= it->second.base + it->second.size;
}
void mark_init(const void* p, size_t n) {
    if (!emu_initmap || !n) return;
    u64 a = (u64)p - (u64)emu_arena, e = a + n;
    while (a < e && (a & 7)) { __atomic_fetch_or(&emu_initmap[a >> 3], (u8)(1u << (a & 7)), __ATOMIC_RELAXED); a++; }
    if (e > a) { memset(emu_initmap + (a >> 3), 0xff, (e - a) >> 3); a += (e - a) & ~7ull; }
    while (a < e) { __atomic_fetch_or(&emu_initmap[a >> 3], (u8)(1u << (a & 7)), __ATOMIC_RELAXED); a++; }
}
size_t dev_bytes_live() { return g_live; }
std::string describe_addr(u64 a) {
    char b[400];
    if (!in_arena((void*)a)) { snprintf(b, sizeof b, "0x%llx is not a device address%s", (unsigned long long)a, a < 65536 ? " (null pointer?)" : ""); return b; }
    std::lock_guard<std::mutex> l(g_mem_mu);
    auto it = g_allocs.upper_bound(a);
    std::string r;
    if (it != g_allocs.begin()) {
        auto p = std::prev(it); long long d = (long long)(a - (p->second.base + p->second.size));
        if (a < p->second.base + p->second.size) snprintf(b, sizeof b, "0x%llx is offset %llu of %s %s of %zu bytes", (unsigned long long)a, (unsigned long long)(a - p->second.base), p->second.live ? "live" : "FREED", p->second.what.c_str(), p->second.size);
        else snprintf(b, sizeof b, "0x%llx is %lld bytes past the end of %s %s of %zu bytes", (unsigned long long)a, d, p->second.live ? "live" : "FREED", p->second.what.c_str(), p->second.size);
        r = b;
    } else r = "before the first allocation";
    if (it != g_allocs.end()) { snprintf(b, sizeof b, ", %llu bytes before %s of %zu bytes", (unsigned long long)(it->second.base - a), it->second.what.c_str(), it->second.size); r += b; }
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// diagnostics that need the PTX text
// ---------------------------------------------------------------------------------------------------------------------
std::string describe_kernel(const Kernel* k) { return k->demangled.empty() ? k->name : k->demangled; }
static std::string ins_text(Kernel* k, u32 pc) {
    std::lock_guard<std::mutex> l(k->mu);
    if (k->map.empty()) { std::ifstream f(opt.cache + "/" + k->hash + ".map"); std::string s; while (std::getline(f, s)) k->map.push_back(s); if (k->map.empty()) k->map.push_back("?"); }
    std::string s = pc < k->map.size() ? k->map[pc] : "?";
    if (s.size() > 240) s = s.substr(0, 240) + " ...";
    return s;
}
static std::string where(Thr* t, u32 pc) {
    Cta* c = t->c; char b[256];
    snprintf(b, sizeof b, " by thread (%u,%u,%u) of CTA (%u,%u,%u) / grid (%u,%u,%u) x (%u,%u,%u)\n    at PTX instruction %u: ", t->tid[0], t->tid[1], t->tid[2],
             c->ctaid[0], c->ctaid[1], c->ctaid[2], c->nctaid[0], c->nctaid[1], c->nctaid[2], c->ntid[0], c->ntid[1], c->ntid[2], pc);
    return "in " + describe_kernel(c->g->k) + b + ins_text(c->g->k, pc);
}
// warnings are reported once per (kernel, pc, kind) and counted
struct WarnKey { const Kernel* k; u32 pc, kind; bool operator<(const WarnKey& o) const { return std::tie(k, pc, kind) < std::tie(o.k, o.pc, o.kind); } };
static std::mutex& g_warn_mu = *new std::mutex(); static std::map<WarnKey, u64>& g_warn = *new std::map<WarnKey, u64>();
static bool warn_once(Thr* t, u32 pc, u32 kind) {
    std::lock_guard<std::mutex> l(g_warn_mu); return g_warn[{t->c->g->k, pc, kind}]++ == 0;
}
static void dump_cta(Cta* c, const char* why) {
    std::string s = std::string(why) + "\n  kernel " + describe_kernel(c->g->k); char b[512];
    snprintf(b, sizeof b, "\n  CTA (%u,%u,%u) of (%u,%u,%u), %u of %u threads alive, %u at a barrier", c->ctaid[0], c->ctaid[1], c->ctaid[2], c->nctaid[0], c->nctaid[1], c->nctaid[2], c->live, c->nthr, c->bar_arrived);
    s += b;
    for (u32 i = 0; i < c->nwarp && i < 40; i++) {
        Warp* w = &c->warps[i]; if (!w->live) continue;
        std::map<u32, u32> pcs; for (u32 l = 0; l < w->n; l++) if (w->live >> l & 1) pcs[w->t[l].pc] |= 1u << l;
        snprintf(b, sizeof b, "\n   warp %u live %08x ready %08x barrier %08x", i, w->live, w->ready, w->bar_mask); s += b;
        int n = 0;
        for (auto& p : pcs) { if (n++ == 6) { s += "\n      ..."; break; } snprintf(b, sizeof b, "\n      lanes %08x last sync/poll at %u: ", p.second, p.first); s += b + ins_text(c->g->k, p.first).substr(0, 160); }
        if (s.size() > 3500) { s += "\n   ..."; break; }
    }
    report(1, "%s", s.c_str());
}

// ---------------------------------------------------------------------------------------------------------------------
// CTA execution
// ---------------------------------------------------------------------------------------------------------------------
static inline u32 pick_lane(Cta* c, u32 r, u32 from) {
    if (opt.thr_order == 0) { u32 hi = from >= 31 ? 0 : r & ~((2u << from) - 1); return __builtin_ctz(hi ? hi : r); }
    if (opt.thr_order == 1) { u32 lo = r & ((1u << from) - 1); return 31 - __builtin_clz(lo ? lo : r); }
    u32 n = (u32)(rnd(c->rng) % __builtin_popcount(r)); while (n--) r &= r - 1; return __builtin_ctz(r);
}
// Lanes parked at a lockstep point run only when no other lane of the warp can, smallest instruction index first.
// This is the usual model of SIMT reconvergence: whoever is behind catches up before the others go on. All lanes that wait
// at the chosen instruction execute it before another one is chosen, else a lane that takes a loop back edge would get
// ahead of the rest of its group.
static inline Thr* pick_next(Warp* w, u32 r, u32 from) {
    u32 n = r & ~w->soft; if (EMU_LIKELY(n)) return w->t + pick_lane(w->c, n, from);
    u32 m = w->low & r;
    if (!m) {
        u32 best = ~0u; for (u32 x = r; x; x &= x - 1) { u32 l = __builtin_ctz(x), pc = w->t[l].pc; if (pc < best) { best = pc; m = 0; } if (pc == best) m |= 1u << l; }
    }
    u32 l = pick_lane(w->c, m, from); w->low = m & ~(1u << l); w->soft &= ~(1u << l); return w->t + l;
}
static inline void switch_out(Thr* t) {
    Warp* w = t->w; Cta* c = t->c; u32 r = w->ready & ~w->spun; void* dst;
    if (r) { Thr* n = pick_next(w, r, t->lane); c->cur = n; if (n == t) return; dst = n->sp; } else dst = c->sched_sp;
    emu_ctx_switch(&t->sp, dst);
}
extern "C" void emu_lockstep(Thr* t, u32 pc) { t->pc = pc; Warp* w = t->w; if (w->ready == 1u << t->lane) return; w->soft |= 1u << t->lane; switch_out(t); }
// A store a thread has not fenced yet, or a flag it has seen without acquiring, concerns every thread it synchronises with
struct Order { u32 f = 0, q = 0; u64 a = 0; void get(const Thr& x) { if (x.unfenced) f = x.unfenced; if (x.unacquired) q = x.unacquired, a = x.unacq_a; } void put(Thr& x) const { if (f) x.unfenced = f; if (q) x.unacquired = q, x.unacq_a = a; } };
static void merge_order(Thr* t, u32 set) { Order o; for (u32 m = set; m; m &= m - 1) o.get(t[__builtin_ctz(m)]); if (o.f | o.q) for (u32 m = set; m; m &= m - 1) o.put(t[__builtin_ctz(m)]); }
static void bar_release(Cta* c) {
    c->bar_arrived = 0; c->progress++; c->bar_epoch++;
    if (c->race && c->coop) { Order o; for (u32 i = 0; i < c->nthr; i++) o.get(c->thr[i]); if (o.f | o.q) for (u32 i = 0; i < c->nthr; i++) o.put(c->thr[i]); }
    for (u32 i = 0; i < c->nwarp; i++) { Warp* w = &c->warps[i]; w->ready |= w->bar_mask; w->bar_mask = 0; w->wepoch++; }
}
// 0: finished, 1: every runnable thread is polling, 2: aborted (deadlock with non-fatal errors)
static int cta_run(Cta* c) {
    std::vector<u32> ord;
    if (opt.thr_order) { ord.resize(c->nwarp); for (u32 i = 0; i < c->nwarp; i++) ord[i] = opt.thr_order == 1 ? c->nwarp - 1 - i : i; }
    for (;;) {
        bool any = false; u32 p0 = c->progress;
        if (opt.thr_order == 2) for (u32 i = c->nwarp; i > 1; i--) std::swap(ord[i - 1], ord[rnd(c->rng) % i]);
        for (u32 i = 0; i < c->nwarp; i++) {
            Warp* w = &c->warps[ord.empty() ? i : ord[i]];
            if (!w->ready) continue;
            any = true; w->spun = 0;
            Thr* n = pick_next(w, w->ready, 31);
            c->cur = n; emu_ctx_switch(&c->sched_sp, n->sp);
        }
        c->cur = nullptr;
        if (c->live == 0) return 0;
        if (!any) { dump_cta(c, "deadlock: every thread of the CTA is blocked"); return 2; }
        if (c->progress == p0) return 1;
    }
}

// readers of each 4 shared bytes, stored behind the writer cells
struct RaceRead { u32 epoch, mask, warps; };
static RaceRead* race_reads(Cta* c) { return (RaceRead*)(c->race + c->cap_smem / 4 + 4); }
struct CtaPool { std::mutex mu; std::vector<Cta*> free_; } g_pool;
static Cta* cta_get(u32 nthr, u32 ssize) {
    {
        std::lock_guard<std::mutex> l(g_pool.mu);
        for (size_t i = g_pool.free_.size(); i-- > 0;) {
            Cta* c = g_pool.free_[i];
            if (c->cap_thr >= nthr && c->cap_smem >= ssize && c->cap_thr <= nthr * 4 + 64) { g_pool.free_.erase(g_pool.free_.begin() + i); return c; }
        }
    }
    Cta* c = new Cta(); c->cap_thr = std::max(32u, (nthr + 31) & ~31u); c->cap_smem = std::max(16384u, (ssize + 65535) & ~65535u);
    c->stack_bytes = (size_t)c->cap_thr * STACK_BYTES;
    c->stacks = (u8*)mmap(nullptr, c->stack_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    // shared memory sits inside its own mapping with an inaccessible page after it
    u8* m = (u8*)mmap(nullptr, 2 * (size_t)c->cap_smem + 3 * 65536, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (c->stacks == MAP_FAILED || m == MAP_FAILED) die("out of memory for CTA contexts");
    m = (u8*)(((u64)m + 65535) & ~65535ull);
    c->sm = m; c->sms = m + c->cap_smem + 65536;
    c->race = opt.race ? (RaceCell*)calloc(c->cap_smem / 4 + 4, sizeof(RaceCell) + sizeof(RaceRead)) : nullptr;
    c->warps = new Warp[(c->cap_thr + 31) / 32](); c->thr = new Thr[c->cap_thr]();
    return c;
}
static void cta_put(Cta* c) { std::lock_guard<std::mutex> l(g_pool.mu); g_pool.free_.push_back(c); }

static Cta* cta_start(Grid* g, u32 idx) {
    const EmuKernelInfo* ki = g->k->info; u32 nthr = (u32)g->b.n();
    u32 ssize = g->dynshared ? ki->dyn_shared_off + g->dynshared : ki->static_shared;
    Cta* c = cta_get(nthr, ssize);
    c->g = g; c->ctaid[0] = idx % g->g.x; c->ctaid[1] = idx / g->g.x % g->g.y; c->ctaid[2] = idx / g->g.x / g->g.y;
    c->nctaid[0] = g->g.x; c->nctaid[1] = g->g.y; c->nctaid[2] = g->g.z; c->ntid[0] = g->b.x; c->ntid[1] = g->b.y; c->ntid[2] = g->b.z;
    c->nthr = c->live = nthr; c->nwarp = (nthr + 31) / 32; c->bar_arrived = 0; c->bar_epoch = 1; c->progress = 0; c->ssize = ssize; c->stall_us = 0; c->cur = nullptr;
    c->gkey = g->race_id && idx < (1u << 20) ? (u64)g->race_id << 48 | (u64)idx << 28 : 0; c->coop = ki->flags >> 1 & 1; c->atomics = 0;
    c->rng = opt.seed * 0x9E3779B97F4A7C15ull + idx * 0xD1B54A32D192ED03ull + 1;
    if (ssize) { memset(c->sm, opt.poison ? POISON_SHM : 0, ssize); memset(c->sms, SM_UNINIT, ssize); }
    if (c->race) { memset(c->race, 0, (ssize / 4 + 1) * sizeof(RaceCell)); memset(race_reads(c), 0, (ssize / 4 + 1) * sizeof(RaceRead)); }
    if (opt.order) { if (!c->foot) c->foot = new FootLine[64]; for (int i = 0; i < 64; i++) c->foot[i].page = ~0ull; }
    for (u32 w = 0; w < c->nwarp; w++) {
        Warp* W = &c->warps[w]; u32 n = std::min(32u, nthr - 32 * w);
        W->t = &c->thr[32 * w]; W->c = c; W->id = w; W->n = n; W->live = W->ready = n == 32 ? ~0u : (1u << n) - 1; W->spun = W->soft = W->low = 0;
        W->bar_mask = 0; W->wepoch = 1; W->ngrp = 0;
    }
    for (u32 i = 0; i < nthr; i++) {
        Thr* t = &c->thr[i];
        t->w = &c->warps[i >> 5]; t->c = c; t->lane = i & 31; t->lin = i; t->pc = 0; t->P = g->params.data();
        t->tid[0] = i % g->b.x; t->tid[1] = i / g->b.x % g->b.y; t->tid[2] = i / g->b.x / g->b.y;
        t->sm = c->sm; t->sms = c->sms; t->ssize = ssize; t->polled = 0; t->cp_open = 0; t->cp_done = 0; t->cp_n = 0; t->spins = 0; t->poll_i = 0;
        memset(t->poll_a, 0, sizeof t->poll_a); t->wsync_epoch = 0; t->unfenced = t->unacquired = 0; t->unacq_a = 0;
        // stack colouring: without it every fiber's hot frame would map to the same cache sets
        u64* sp = (u64*)(c->stacks + (size_t)(i + 1) * STACK_BYTES - 64 - (i * 1088 & 0x3fc0)); sp = (u64*)((u64)sp & ~63ull); sp -= 20;
        memset(sp, 0, 160); sp[1] = (u64)&emu_fiber_tramp; sp[2] = (u64)t; sp[3] = (u64)ki->fn; t->sp = sp;
    }
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// grid scheduler
// ---------------------------------------------------------------------------------------------------------------------
static std::mutex& g_mu = *new std::mutex(); static std::condition_variable& g_cv = *new std::condition_variable();
static std::vector<std::shared_ptr<Grid>>& g_active = *new std::vector<std::shared_ptr<Grid>>(); static std::deque<Cta*>& g_stalled = *new std::deque<Cta*>();
static double g_used[16];
struct WorkerState { std::atomic<Cta*> cta{nullptr}; std::atomic<u64> since{0}; pthread_t th; };
static std::vector<WorkerState*>& g_workers = *new std::vector<WorkerState*>();
static thread_local WorkerState* tl_worker;

static void grid_finish_locked(Grid* g, std::shared_ptr<Grid>& keep) {
    for (size_t i = 0; i < g_active.size(); i++) if (g_active[i].get() == g) { keep = g_active[i]; g_active.erase(g_active.begin() + i); return; }
}
static void worker_main(WorkerState* ws) {
    tl_worker = ws;
    static thread_local u8 alt[64 << 10]; stack_t ss{}; ss.ss_sp = alt; ss.ss_size = sizeof alt; sigaltstack(&ss, nullptr);
    const u64 fpcr0 = fpcr_get();
    u64 tick = 0;
    std::unique_lock<std::mutex> l(g_mu);
    for (;;) {
        Cta* c = nullptr; std::shared_ptr<Grid> g; u32 idx = 0; bool fresh = false;
        u64 now = now_ns() / 1000; tick++;
        bool due = !g_stalled.empty() && g_stalled.front()->resume_at <= now;
        if (!(due && (tick & 1))) {
            for (auto& x : g_active)
                if (x->started < x->ncta && g_used[x->device] + 1.0 / x->cap <= 1.0 + 1e-9) {
                    g = x; idx = x->order.empty() ? (u32)x->started : x->order[x->started]; x->started++; x->resident++; g_used[x->device] += 1.0 / x->cap; fresh = true; break;
                }
        }
        if (!g && due) { c = g_stalled.front(); g_stalled.pop_front(); }
        if (!g && !c) {
            if (g_stalled.empty()) g_cv.wait(l);
            else { u64 r = g_stalled.front()->resume_at; g_cv.wait_for(l, std::chrono::microseconds(r > now ? r - now : 1)); }
            continue;
        }
        l.unlock();
        if (fresh) c = cta_start(g.get(), idx);
        fpcr_set((fpcr0 & ~(1ull << 24)) | ((u64)(c->g->k->info->flags & 1) << 24));
        ws->since = now_ns(); ws->cta = c;
        u32 p0 = c->progress;
        int r = cta_run(c);
        ws->cta = nullptr;
        fpcr_set(fpcr0);
        if (c->progress != p0 || r != 1) activity++;
        std::shared_ptr<Grid> fin;
        if (r == 1) {
            c->stall_us = c->progress != p0 ? 1 : std::min<u64>(c->stall_us * 2 + 1, 200); c->resume_at = now_ns() / 1000 + c->stall_us;
            l.lock(); g_stalled.push_back(c); if (g_stalled.size() == 1) g_cv.notify_one();
            continue;
        }
        Grid* G = c->g; cta_put(c);
        l.lock();
        G->resident--; g_used[G->device] -= 1.0 / G->cap; if (++G->done == G->ncta) { G->k->ns += now_ns() - G->t0; G->k->launches++; grid_finish_locked(G, fin); }
        if (fin) { l.unlock(); if (fin->on_done) fin->on_done(); fin.reset(); activity++; l.lock(); }
        if (!g_active.empty()) g_cv.notify_one();
    }
}
static volatile sig_atomic_t g_term, g_watching;
static void summary();
static void watchdog_main() {
    u64 last = activity; u64 t = now_ns(); g_watching = 1;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        if (g_term) {   // usually the time limit of run.sh: say where the time went before leaving
            { std::lock_guard<std::mutex> l(g_mu); for (auto& g : g_active) std::fprintf(stderr, "[gpuemu] terminated while running %s: %llu CTAs, %llu done\n", describe_kernel(g->k).c_str(), (unsigned long long)g->ncta, (unsigned long long)g->done); }
            opt.profile = 1; summary(); std::fflush(stdout); std::fflush(stderr); std::_Exit(124);
        }
        u64 a = activity; u64 n = now_ns();
        if (a != last) { last = a; t = n; }
        for (auto* w : g_workers) { Cta* c = w->cta; if (c && (s64)(n - w->since) > (s64)opt.hang_sec * 1000000000ll) { pthread_kill(w->th, SIGUSR2); std::this_thread::sleep_for(std::chrono::seconds(2)); die("a CTA ran for more than %d s without reaching a sync point (EMU_HANG_SEC)", opt.hang_sec); } }
        std::unique_lock<std::mutex> l(g_mu);
        if (g_stalled.empty()) { t = n; continue; }
        if (n - t > (u64)opt.hang_sec * 1000000000ull) {
            opt.fatal = 0; int k = 0; std::set<Grid*> seen;
            for (Cta* c : g_stalled) if (k < 8 && (seen.insert(c->g).second || k < 3)) { k++; dump_cta(c, "hang: resident CTA keeps polling"); }
            for (auto& g : g_active) std::fprintf(stderr, "[gpuemu] active grid %s: %llu CTAs, %llu started, %llu done, %u resident (cap %u)\n", describe_kernel(g->k).c_str(), (unsigned long long)g->ncta, (unsigned long long)g->started, (unsigned long long)g->done, g->resident, g->cap);
            die("no progress for %d s (EMU_HANG_SEC)", opt.hang_sec);
        }
    }
}
// How many CTAs GB10 can hold at once: 20 SMs, 32 CTA slots and 64 warps per SM, 227 KiB of shared memory per SM.
// Register file limits are not known from PTX, so this is an upper bound.
static u32 residency(const Grid& g, u32 ssize) {
    if (!opt.hw_residency) return std::max(1, opt.max_resident);
    u32 warps = ((u32)g.b.n() + 31) / 32, per = std::min(32u, 64u / std::max(1u, warps)); if (ssize) per = std::min(per, 232448u / ssize);
    return std::max(1u, per) * 20;
}
static std::once_flag g_pool_once;
void grid_submit(std::shared_ptr<Grid> g) {
    std::call_once(g_pool_once, [] {
        int n = opt.serial ? 1 : opt.workers ? opt.workers : (int)std::max(1u, std::thread::hardware_concurrency());
        for (int i = 0; i < n; i++) { auto* w = new WorkerState(); g_workers.push_back(w); }
        for (auto* w : g_workers) { std::thread t(worker_main, w); w->th = t.native_handle(); t.detach(); }
        std::thread(watchdog_main).detach();
    });
    g->ncta = g->g.n(); u32 ssize = g->dynshared ? g->k->info->dyn_shared_off + g->dynshared : g->k->info->static_shared;
    if (g->b.n() == 0 || g->b.n() > 1024) die("invalid block size in %s", describe_kernel(g->k).c_str());
    if (ssize > 232448) die("%s needs %u bytes of shared memory, GB10 has 232448 per SM", describe_kernel(g->k).c_str(), ssize);
    g->cap = residency(*g, ssize); g->t0 = now_ns(); g->nic0 = g_nic_count;
    if (!opt.one_by_one.empty()) {
        std::string name = describe_kernel(g->k), x; std::stringstream s(opt.one_by_one);
        while (std::getline(s, x, ',')) if (!x.empty() && name.find(x) != std::string::npos) g->cap = 1;
    }
    if (opt.race) {                                              // launch numbers wrap after 65535: forget everything then, a launch that still runs only loses reports
        static std::atomic<u32> next{0}; do { g->race_id = ++next & 0xffff; if (!g->race_id) { madvise(g_gw, ARENA * 2, MADV_DONTNEED); madvise(g_gr, ARENA * 2, MADV_DONTNEED); } } while (!g->race_id);
    }
    if (opt.cta_order) {
        static std::atomic<u64> salt{0}; u64 s = opt.seed * 0x9E3779B97F4A7C15ull + 77 + ++salt;
        g->order.resize(g->ncta); for (u32 i = 0; i < g->ncta; i++) g->order[i] = opt.cta_order == 1 ? (u32)g->ncta - 1 - i : i;
        if (opt.cta_order == 2) for (u32 i = (u32)g->ncta; i > 1; i--) std::swap(g->order[i - 1], g->order[rnd(s) % i]);
    }
    if (opt.fadd_exact) { static std::atomic<u64> id{0}; g->sums = std::make_shared<SumTable>(); g->sums->id = ++id; }
    std::lock_guard<std::mutex> l(g_mu); g_active.push_back(g); g_cv.notify_all();
}
void grid_run(std::shared_ptr<Grid> g) {
    std::mutex m; std::condition_variable cv; bool fin = false; auto prev = g->on_done;
    g->on_done = [&] { if (prev) prev(); std::lock_guard<std::mutex> l(m); fin = true; cv.notify_all(); };
    grid_submit(g); std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return fin; });
}

// ---------------------------------------------------------------------------------------------------------------------
// module registry and JIT
// ---------------------------------------------------------------------------------------------------------------------
static std::mutex& g_mod_mu = *new std::mutex(); static std::vector<Module*>& g_mods = *new std::vector<Module*>(); static std::unordered_map<const void*, Kernel*>& g_by_host = *new std::unordered_map<const void*, Kernel*>();
static std::string& g_toolhash = *new std::string(); static std::once_flag g_prewarm_once; static std::set<std::string>& g_used_names = *new std::set<std::string>();

static u64 fnv(const std::string& s, u64 h) { for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; } return h; }
static std::string hash_text(const std::string& s) { char b[40]; snprintf(b, sizeof b, "%016llx%016llx", (unsigned long long)fnv(s, 14695981039346656037ull), (unsigned long long)fnv(s, 0x9E3779B97F4A7C15ull)); return b; }
static std::string slurp(const std::string& p) { std::ifstream f(p, std::ios::binary); std::stringstream ss; ss << f.rdbuf(); return ss.str(); }
// nvcc puts content hashes into the names of internal symbols; strip them so that an unchanged kernel keeps its cache entry
static std::string normalize(std::string s) {
    auto hex8 = [&](size_t p) { if (p + 8 > s.size()) return; for (int i = 0; i < 8; i++) if (!isxdigit((unsigned char)s[p + i])) return; for (int i = 0; i < 8; i++) s[p + i] = '0'; };
    for (const char* tag : {"_GLOBAL__N__", "_INTERNAL_"}) {
        size_t n = strlen(tag);
        for (size_t p = s.find(tag); p != std::string::npos; p = s.find(tag, p + n)) { hex8(p + n); size_t q = s.find("_cu_", p + n); if (q != std::string::npos && q - p < 120) hex8(q + 4); }
    }
    return s;
}
static size_t match_brace(const std::string& s, size_t p) { int d = 0; for (; p < s.size(); p++) { if (s[p] == '{') d++; else if (s[p] == '}' && --d == 0) return p; } return std::string::npos; }

static bool has_word(const std::string& s, const std::string& w) {
    auto id = [](char c) { return isalnum((unsigned char)c) || c == '_' || c == '$' || c == '%'; };
    for (size_t p = s.find(w); p != std::string::npos; p = s.find(w, p + 1)) if ((p == 0 || !id(s[p - 1])) && (p + w.size() >= s.size() || !id(s[p + w.size()]))) return true;
    return false;
}
static void parse_module(Module* m, const std::string& raw) {
    std::string s; s.reserve(raw.size());                       // drop comments first: they may contain braces
    for (size_t i = 0; i < raw.size(); i++) {
        if (raw[i] == '/' && i + 1 < raw.size() && raw[i + 1] == '/') { while (i < raw.size() && raw[i] != '\n') i++; s += '\n'; continue; }
        if (raw[i]) s += raw[i];
    }
    size_t i = 0; std::vector<std::string> decls; std::vector<std::pair<std::string, std::string>> ents;
    while (i < s.size()) {
        while (i < s.size() && isspace((unsigned char)s[i])) i++;
        if (i >= s.size()) break;
        size_t eol = s.find('\n', i); std::string line = s.substr(i, eol == std::string::npos ? std::string::npos : eol - i);
        if (line.rfind(".version", 0) == 0 || line.rfind(".target", 0) == 0 || line.rfind(".address_size", 0) == 0 || line.rfind(".file", 0) == 0) { i = eol == std::string::npos ? s.size() : eol + 1; continue; }
        if (line.rfind(".section", 0) == 0) { size_t b = s.find('{', i); size_t e = match_brace(s, b); i = e == std::string::npos ? s.size() : e + 1; continue; }
        size_t j = i; int d = 0; bool isfn = false;
        std::string head = s.substr(i, 64); if (head.find(".entry") != std::string::npos || head.find(".func") != std::string::npos) isfn = true;
        if (isfn) {
            size_t b = s.find('{', i), sc = s.find(';', i); if (b == std::string::npos || (sc != std::string::npos && sc < b)) { decls.push_back(s.substr(i, sc + 1 - i)); i = sc + 1; continue; }
            size_t e = match_brace(s, b); size_t n0 = s.find(".entry", i);
            if (n0 == std::string::npos || n0 > b) die("module contains a .func definition, which the emulator does not support: %.200s", s.c_str() + i);
            n0 += 6; while (isspace((unsigned char)s[n0])) n0++; size_t n1 = n0; while (isalnum((unsigned char)s[n1]) || s[n1] == '_' || s[n1] == '$') n1++;
            ents.push_back({s.substr(n0, n1 - n0), s.substr(i, e + 1 - i)}); i = e + 1; continue;
        }
        while (j < s.size() && (s[j] != ';' || d)) { if (s[j] == '{') d++; else if (s[j] == '}') d--; j++; }
        decls.push_back(s.substr(i, j + 1 - i)); i = j + 1;
    }
    std::vector<std::pair<std::string, std::string>> vars;      // (symbol, declaration)
    for (auto& d : decls) {
        std::string h = d.substr(0, d.find('=')); if (h.find(".func") != std::string::npos) continue;
        size_t b = h.find('['); std::string x = h.substr(0, b); while (!x.empty() && (isspace((unsigned char)x.back()) || x.back() == ';')) x.pop_back();
        size_t p = x.find_last_of(" \t\n"); vars.push_back({x.substr(p + 1), d});
    }
    for (auto& e : ents) {
        auto* k = new Kernel(); k->name = e.first; k->mod = m; std::string u;
        for (auto& v : vars) if (has_word(e.second, v.first)) u += v.second + "\n";
        k->unit = u + e.second; m->kernels[k->name] = k;
        int st = 0; char* dm = abi::__cxa_demangle(k->name.c_str(), nullptr, nullptr, &st);
        if (st == 0 && dm) { std::string q = dm; free(dm); for (const char* z : {"(anonymous namespace)::", "nc::"}) for (size_t p; (p = q.find(z)) != std::string::npos;) q.erase(p, strlen(z)); if (q.rfind("void ", 0) == 0) q = q.substr(5); k->short_name = q.substr(0, q.find('(')); k->demangled = k->short_name; }
        if (k->demangled.empty()) k->short_name = k->demangled = k->name;
    }
}

struct FatWrap { u32 magic, version; const u64* data; void* aux; };
void* module_register(const void* w_) {
    auto* w = (const FatWrap*)w_; auto* m = new Module();
    if (w->magic != 0x466243b1) die("unknown fat binary wrapper");
    const u8* p = (const u8*)w->data;
    struct Hdr { u32 magic; u16 ver, hsize; u64 fsize; }; const Hdr* h = (const Hdr*)p;
    if (h->magic != 0xBA55ED50) die("unknown fat binary header");
    const u8 *q = p + h->hsize, *e = q + h->fsize; bool found = false;
    struct Ent { u16 kind, ver; u32 hsize; u64 size; u32 csize, u1; u16 minor, major; u32 arch; u32 name_off, name_len; u64 flags, zero, usize; };
    while (q < e) {
        const Ent* x = (const Ent*)q;
        if (x->kind == 1 && !found) {
            const char* txt = (const char*)q + x->hsize; std::string s(txt, x->size);
            if (s.find(".version") == std::string::npos) die("PTX in the fat binary is compressed: compile with nvcc --no-compress");
            parse_module(m, s); found = true;
        }
        q += x->hsize + x->size;
    }
    if (!found) die("no PTX in the fat binary: compile with -gencode arch=compute_121a,code=compute_121a --no-compress");
    std::lock_guard<std::mutex> l(g_mod_mu); g_mods.push_back(m); return m;
}
void kernel_register(void* mod, const void* host, const char* name) {
    auto* m = (Module*)mod; auto it = m->kernels.find(name);
    if (it == m->kernels.end()) return;                          // e.g. templates that were not emitted
    std::lock_guard<std::mutex> l(g_mod_mu); g_by_host[host] = it->second;
}
Kernel* kernel_by_host(const void* f) { std::lock_guard<std::mutex> l(g_mod_mu); auto it = g_by_host.find(f); return it == g_by_host.end() ? nullptr : it->second; }
bool is_kernel(const void* p) { std::lock_guard<std::mutex> l(g_mod_mu); for (auto* m : g_mods) for (auto& e : m->kernels) if (e.second == p) return true; return false; }
u8* module_var(Module* m, const EmuGVar& v) {
    static std::mutex mu; std::lock_guard<std::mutex> l(mu);
    auto it = m->vars.find(v.name); if (it != m->vars.end()) return it->second;
    u8* p = (u8*)dev_alloc(v.size, false, "module variable"); memset(p, 0, v.size); if (v.init_len) memcpy(p, v.init, v.init_len);
    mark_init(p, v.size); return m->vars[v.name] = p;
}

static int env_i(const char* n, int d) { const char* e = getenv(n); return e && *e ? atoi(e) : d; }
static void kernel_hash(Kernel* k) { if (k->hash.empty()) k->hash = hash_text(g_toolhash + normalize(k->unit)); }
static bool exists(const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; }
static std::string jit_command(Kernel* k) {
    std::string b = opt.cache + "/" + k->hash, tag = "." + std::to_string(getpid());
    { std::ofstream f(b + tag + ".ptx"); f << k->unit; }
    return "python3 -I '" + opt.home + "/ptx2cpp.py' '" + b + tag + ".ptx' '" + b + tag + ".cpp' --map '" + b + ".map' && g++ " + opt.cxxflags + " -I'" + opt.home + "' -o '" + b + tag + ".so' '" + b + tag + ".cpp'" +
           " && mv '" + b + tag + ".so' '" + b + ".so' && mv '" + b + tag + ".ptx' '" + b + ".ptx' && " + (getenv("EMU_KEEP_CPP") ? "mv '" + b + tag + ".cpp' '" + b + ".cpp'" : "rm -f '" + b + tag + ".cpp'");
}
static int run_cmd(const std::string& c) { if (opt.verbose > 1) std::fprintf(stderr, "[gpuemu] %s\n", c.c_str()); int r = std::system(c.c_str()); return WIFEXITED(r) ? WEXITSTATUS(r) : 255; }
// Translates a kernel unless another process has done it. The ranks of one engine share the cache and need the same kernels
// at the same time. Returns 0, the exit code, or -1 when the other process is still busy with it and wait is false.
static int translate(Kernel* k, bool wait) {
    std::string so = opt.cache + "/" + k->hash + ".so"; if (exists(so)) return 0;
    int fd = open((opt.cache + "/" + k->hash + ".lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
    if (fd >= 0 && flock(fd, LOCK_EX | (wait ? 0 : LOCK_NB)) && !wait) { close(fd); return -1; }
    int r = exists(so) ? 0 : run_cmd(jit_command(k)); if (fd >= 0) close(fd);
    return r;
}
static void prewarm() {
    if (opt.manifest.empty()) return;
    std::ifstream f(opt.manifest); std::set<std::string> want; std::string s; while (std::getline(f, s)) want.insert(s);
    std::vector<Kernel*> todo; std::set<std::string> dup;
    { std::lock_guard<std::mutex> l(g_mod_mu); for (auto* m : g_mods) for (auto& e : m->kernels) if (want.count(normalize(e.first)) || want.count("*")) { kernel_hash(e.second); if (dup.insert(e.second->hash).second && !exists(opt.cache + "/" + e.second->hash + ".so")) todo.push_back(e.second); } }
    if (todo.empty()) return;
    std::sort(todo.begin(), todo.end(), [](Kernel* a, Kernel* b) { return a->unit.size() > b->unit.size(); });
    u64 t0 = now_ns(); std::atomic<size_t> nx{0}; std::atomic<int> bad{0}; std::vector<std::thread> th;
    for (int i = 0; i < std::max(1, opt.jit_jobs); i++) th.emplace_back([&] { for (size_t j; (j = nx++) < 2 * todo.size();) if (translate(todo[j % todo.size()], j >= todo.size()) > 0) bad++; });
    for (auto& t : th) t.join();
    std::fprintf(stderr, "[gpuemu] translated %zu kernels in %.1f s%s\n", todo.size(), (now_ns() - t0) / 1e9, bad ? " (with failures, reported when they are launched)" : "");
}
void Kernel::load() {
    std::call_once(g_prewarm_once, prewarm);
    if (env_i("EMU_TRANSLATE_ONLY", 0)) { std::fflush(stdout); std::fflush(stderr); std::_Exit(0); }
    std::lock_guard<std::mutex> l(mu); if (info) return;
    kernel_hash(this); std::string so = opt.cache + "/" + hash + ".so";
    if (!exists(so)) {
        u64 t0 = now_ns(); int r = translate(this, true); if (r) die("translation of %s failed (exit %d)", describe_kernel(this).c_str(), r);
        if (opt.verbose) std::fprintf(stderr, "[gpuemu] jit %s %.2f s\n", short_name.c_str(), (now_ns() - t0) / 1e9);
    }
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL); if (!h) die("dlopen: %s", dlerror());
    auto* ki = (const EmuKernelInfo*)dlsym(h, "emu_info"); if (!ki || ki->abi != EMU_ABI) die("bad kernel object %s", so.c_str());
    for (u32 i = 0; i < ki->ngvars; i++) ki->gvars[i].addr = module_var(mod, ki->gvars[i]);
    { std::lock_guard<std::mutex> l2(g_mod_mu); g_used_names.insert(normalize(name)); }
    info = ki;
}

// ---------------------------------------------------------------------------------------------------------------------
// start-up, signals, summary
// ---------------------------------------------------------------------------------------------------------------------
static void on_signal(int sig, siginfo_t* si, void* uc) {
    WorkerState* w = tl_worker; Cta* c = w ? w->cta.load() : nullptr;
    void* pc = (void*)((ucontext_t*)uc)->uc_mcontext.pc; Dl_info di{}; dladdr(pc, &di);
    std::fprintf(stderr, "[gpuemu] signal %d at host pc %p (%s+0x%lx) address %p\n", sig, pc, di.dli_fname ? di.dli_fname : "?", di.dli_fbase ? (long)((u8*)pc - (u8*)di.dli_fbase) : 0, si->si_addr);
    if (c && c->cur) std::fprintf(stderr, "[gpuemu]   %s\n", where(c->cur, c->cur->pc).c_str());
    if (sig == SIGUSR2) return;
    std::fflush(stdout); std::fflush(stderr); std::_Exit(98);
}
static void summary() {
    {
        std::lock_guard<std::mutex> l(g_warn_mu); u64 tot = 0; for (auto& e : g_warn) tot += e.second;
        if (!g_warn.empty()) std::fprintf(stderr, "[gpuemu] %zu warning sites, %llu occurrences\n", g_warn.size(), (unsigned long long)tot);
    }
    if (opt.profile) {
        std::vector<Kernel*> v; for (auto* m : g_mods) for (auto& e : m->kernels) if (e.second->launches) v.push_back(e.second);
        std::sort(v.begin(), v.end(), [](Kernel* a, Kernel* b) { return a->ns > b->ns; });
        std::fprintf(stderr, "[gpuemu] host milliseconds per kernel (emulation time, says nothing about GPU speed)\n");
        for (size_t i = 0; i < v.size() && i < 40; i++) std::fprintf(stderr, "  %10.1f ms %6llu x %s\n", v[i]->ns / 1e6, (unsigned long long)v[i]->launches, v[i]->short_name.c_str());
    }
    if (!opt.manifest.empty()) {
        std::set<std::string> all; { std::ifstream f(opt.manifest); std::string s; while (std::getline(f, s)) all.insert(s); }
        size_t n = all.size(); all.insert(g_used_names.begin(), g_used_names.end());
        if (all.size() != n) { std::string t = opt.manifest + "." + std::to_string(getpid()); { std::ofstream f(t); for (auto& s : all) f << s << "\n"; } rename(t.c_str(), opt.manifest.c_str()); }
    }
    if (opt.order) order_summary();
    if (n_errors) { std::fprintf(stderr, "[gpuemu] %llu checker errors\n", (unsigned long long)n_errors.load()); std::fflush(stdout); std::fflush(stderr); std::_Exit(97); }
}
static int env_pick(const char* n, std::initializer_list<const char*> v, int d) {
    const char* e = getenv(n); if (!e || !*e) return d; int i = 0; for (auto* x : v) { if (!strcmp(x, e)) return i; i++; } die("bad value %s=%s", n, e);
}
static std::once_flag g_init_once;
void core_init() {
    std::call_once(g_init_once, [] {
        opt.workers = env_i("EMU_WORKERS", 0); opt.serial = env_i("EMU_SERIAL", 0); opt.seed = (unsigned)env_i("EMU_SEED", 1); if (!opt.seed) opt.seed = 1;
        opt.cta_order = env_pick("EMU_CTA_ORDER", {"fwd", "rev", "rand"}, 0); opt.thr_order = env_pick("EMU_THREAD_ORDER", {"fwd", "rev", "rand"}, 0);
        opt.streams = env_pick("EMU_STREAMS", {"eager", "async", "lazy", "rand"}, 0); opt.fatal = !env_pick("EMU_ON_ERROR", {"abort", "continue"}, 0);
        opt.warn_uninit = env_pick("EMU_UNINIT", {"off", "warn", "error"}, 1); opt.poison = env_i("EMU_POISON", 1); opt.track_init = env_i("EMU_TRACK_INIT", 0); opt.race = env_i("EMU_RACE", 0); opt.fair = env_pick("EMU_WARPS", {"run", "fair"}, 0); opt.fadd_exact = env_pick("EMU_FADD", {"round", "exact"}, 0);
        opt.verbose = env_i("EMU_VERBOSE", 0); opt.profile = env_i("EMU_PROFILE", 0); opt.hang_sec = env_i("EMU_HANG_SEC", 120); opt.devices = env_i("EMU_DEVICES", 1); opt.jit_jobs = env_i("EMU_JIT_JOBS", 4); opt.ats = env_i("EMU_ATS", 0); opt.lockstep = env_pick("EMU_LOCKSTEP", {"off", "cp", "full"}, 2); opt.order = env_i("EMU_ORDER", 0);
        const char* r = getenv("EMU_RESIDENCY"); if (r && strcmp(r, "hw")) { opt.hw_residency = 0; opt.max_resident = atoi(r); }
        const char* h = getenv("EMU_HOME"); if (h) opt.home = h; else { Dl_info di{}; dladdr((void*)&core_init, &di); std::string p = di.dli_fname ? di.dli_fname : "."; opt.home = p.substr(0, p.rfind('/')); }
        const char* c = getenv("EMU_CACHE"); opt.cache = c ? c : "/tmp/gpuemu-cache"; run_cmd("mkdir -p '" + opt.cache + "'"); const char* m = getenv("EMU_MANIFEST"); if (m) opt.manifest = m;
        const char* o = getenv("EMU_ONE_BY_ONE"); if (o) opt.one_by_one = o;
        opt.cxxflags = "-O1 -std=c++17 -march=native -shared -fPIC -fwrapv -fno-strict-aliasing -fno-exceptions -fno-rtti -fno-math-errno -ffp-contract=off -fno-trapping-math -fno-stack-protector -fno-asynchronous-unwind-tables -w -Wframe-larger-than=100000 -Werror=frame-larger-than=100000 -Wl,--unresolved-symbols=ignore-all";
        if (opt.track_init) opt.cxxflags += " -DEMU_TRACK_INIT"; if (opt.race) opt.cxxflags += " -DEMU_RACE"; if (opt.order) opt.cxxflags += " -DEMU_ORDER"; if (opt.fadd_exact) opt.cxxflags += " -DEMU_FADD_EXACT"; if (opt.lockstep == 2) opt.cxxflags += " -DEMU_LOCKSTEP_FULL"; if (const char* x = getenv("EMU_CXXFLAGS")) opt.cxxflags += std::string(" ") + x;
        struct sigaction st{}; st.sa_handler = [](int) { if (!g_watching) std::_Exit(124); g_term = 1; }; sigaction(SIGTERM, &st, nullptr);
        g_toolhash = hash_text(slurp(opt.home + "/emu_rt.h") + slurp(opt.home + "/ptx2cpp.py") + opt.cxxflags);
        if (slurp(opt.home + "/ptx2cpp.py").empty()) die("cannot find ptx2cpp.py in %s (set EMU_HOME)", opt.home.c_str());
        arena_init();
        struct sigaction sa{}; sa.sa_sigaction = on_signal; sa.sa_flags = SA_SIGINFO | SA_ONSTACK; for (int s : {SIGSEGV, SIGBUS, SIGILL, SIGTRAP, SIGFPE, SIGUSR2}) sigaction(s, &sa, nullptr);
        std::atexit(summary);
    });
}
}  // namespace emu
using namespace emu;

// ---------------------------------------------------------------------------------------------------------------------
// functions called by translated code
// ---------------------------------------------------------------------------------------------------------------------
extern "C" {
void emu_gfault(Thr* t, u64 a, u32 n, u32 kind, u32 pc) {
    t->pc = pc; const char* op = (kind & 15) == FK_LOAD ? "load" : (kind & 15) == FK_STORE ? "store" : "atomic";
    if (kind & FK_UNINIT) { if (warn_once(t, pc, kind)) report(opt.warn_uninit == 2, "uninitialised device memory: %u byte %s, %s\n    %s", n, op, describe_addr(a).c_str(), where(t, pc).c_str()); return; }
    if (kind & FK_ALIGN) report(1, "misaligned %u byte global %s at 0x%llx\n    %s", n, op, (unsigned long long)a, where(t, pc).c_str());
    else report(1, "invalid %u byte global %s: %s\n    %s", n, op, describe_addr(a).c_str(), where(t, pc).c_str());
}
void emu_sfault(Thr* t, u32 a, u32 n, u32 kind, u32 pc) {
    t->pc = pc; const char* op = (kind & 15) == FK_LOAD ? "load" : (kind & 15) == FK_STORE ? "store" : "atomic";
    if (kind & FK_UNINIT) {
        for (u32 i = 0; i < n; i++) if (t->sms[a + i] == SM_PENDING) { report(1, "shared memory read at 0x%x+%u before cp.async.wait: the bytes are the destination of a cp.async that has not completed\n    %s", a, n, where(t, pc).c_str()); return; }
        if (opt.warn_uninit == 0) return;
        if (opt.warn_uninit == 2) { report(1, "uninitialised shared memory: %u byte %s at 0x%x\n    %s", n, op, a, where(t, pc).c_str()); return; }
        if (warn_once(t, pc, kind)) report(0, "uninitialised shared memory: %u byte %s at 0x%x\n    %s", n, op, a, where(t, pc).c_str());
        return;
    }
    report(1, "%s %u byte shared %s at 0x%x (CTA has 0x%x bytes)\n    %s", kind & FK_ALIGN ? "misaligned" : "out of bounds", n, op, a, t->ssize, where(t, pc).c_str());
}
void emu_unsupported(Thr* t, const char* what, u32 pc) { report(1, "%s\n    %s", what, where(t, pc).c_str()); }

void emu_poll(Thr* t, u64 a, u64 v, u32 pc) {
    t->pc = pc; if (EMU_UNLIKELY(opt.race) && in_arena((const void*)a)) nic_flag_seen(a);
    for (int i = 0; i < 8; i++)
        if (t->poll_a[i] == a) {
            if (t->poll_v[i] == v) { if (++t->spins > 16) t->polled = 1; } else { t->poll_v[i] = v; t->spins = 0; t->polled = 0; t->c->progress++; }
            return;
        }
    u32 i = t->poll_i++; t->poll_a[i & 7] = a; t->poll_v[i & 7] = v; if ((i & 4095) == 4095) t->polled = 1;
}
// atomicAdd(float) with EMU_FADD=exact. The cell always holds the exact sum so far, rounded once, so the last value is the same for every order of the
// adds. The exact sum is kept as hi + lo (two-sum). When the cell holds something else, somebody has stored a new value and the sum starts from there.
u32 emu_fadd(Cta* c, u64 a, u32 add) {
    SumTable& T = *c->g->sums; u64 pg = a >> 12; static thread_local struct { u64 id, pg; SumPage* p; } last{};
    if (last.id != T.id || last.pg != pg) {
        auto& part = T.part[(pg ^ pg >> 4) & 15]; std::lock_guard<std::mutex> l(part.mu); auto& p = part.page[pg]; if (!p) p = std::make_unique<SumPage>(); last = {T.id, pg, p.get()};
    }
    SumPage& p = *last.p; u32 i = (u32)(a >> 2) & 1023; float* cell = (float*)a; double b = F(add); while (p.busy.test_and_set(std::memory_order_acquire)) {}
    float old = *cell; double hi = p.hi[i], lo = p.lo[i]; if (!((float)hi == old)) { hi = old; lo = 0; }
    double s = hi + b, x = s - hi, e = (hi - (s - x)) + (b - x); if (__builtin_isfinite(s)) { lo += e; hi = s + lo; lo -= hi - s; } else { hi = s; lo = 0; }
    p.hi[i] = hi; p.lo[i] = lo; __atomic_store_n((u32*)a, U((float)hi), __ATOMIC_RELEASE); p.busy.clear(std::memory_order_release); return U(old);
}
void emu_spin(Thr* t) { t->polled = 0; t->w->spun |= 1u << t->lane; switch_out(t); }

// Pending warp level operations of a warp live in grp[0 .. ngrp), one entry per distinct member mask.
static void complete(Warp* w, WGrp* g, u32 set) { WGrp x = *g; *g = w->grp[--w->ngrp]; w->ready |= set; w->wepoch++; w->c->progress++; if (w->c->race && w->c->coop) merge_order(w->t, set); x.fn(w, set, x.aux); }
void emu_warp_sync(Thr* t, u32 pc, u32 mask, void (*fn)(Warp*, u32, const void*), void* slot, const void* aux) {
    Warp* w = t->w; u32 bit = 1u << t->lane; t->pc = pc;
    if (EMU_UNLIKELY(!(mask & bit))) { report(1, "warp operation executed by lane %u which is not in its member mask %08x\n    %s", t->lane, mask, where(t, pc).c_str()); return; }
    u32 need = mask & w->live; t->slot = slot; WGrp* g = nullptr;
    for (u32 i = 0; i < w->ngrp; i++) {
        WGrp* x = &w->grp[i]; if (x->mask == mask) g = x;
        if (EMU_UNLIKELY((x->mask == mask && x->pc != pc) || (x->mask != mask && x->pc == pc && (x->mask & bit) && (x->arrived & mask))))
            report(1, "warp divergence: lane %u reached instruction %u (mask %08x) while lanes %08x wait at instruction %u (mask %08x): %s\n    %s", t->lane, pc, mask, x->arrived, x->pc, x->mask, ins_text(t->c->g->k, x->pc).c_str(), where(t, pc).c_str());
    }
    if (!g) { if (w->ngrp == 32) die("too many warp level operations in flight"); g = &w->grp[w->ngrp++]; g->arrived = 0; g->pc = pc; g->mask = mask; g->fn = fn; g->aux = aux; }
    g->arrived |= bit;
    if (g->arrived == need) { complete(w, g, need); if (EMU_UNLIKELY(opt.fair)) emu_ctx_switch(&t->sp, t->c->sched_sp); return; }
    w->ready &= ~bit; switch_out(t);
}
void emu_bar(Thr* t, u32 id, u32 pc) {
    Warp* w = t->w; Cta* c = t->c; t->pc = pc;
    if (c->bar_arrived && c->bar_id != id) report(1, "threads of one CTA wait at different named barriers (%u and %u)\n    %s", c->bar_id, id, where(t, pc).c_str());
    if (w->bar_mask && w->bar_pc != pc) report(1, "warp divergence at a barrier: lanes %08x wait at instruction %u\n    %s", w->bar_mask, w->bar_pc, where(t, pc).c_str());
    for (u32 i = 0; i < w->ngrp; i++) if (w->grp[i].mask >> t->lane & 1) report(1, "warp divergence: lane %u reached a barrier while other lanes of its warp wait for it at a warp level operation\n    %s", t->lane, where(t, pc).c_str());
    c->bar_id = id; w->bar_pc = pc; w->bar_mask |= 1u << t->lane; c->bar_arrived++;
    if (c->bar_arrived == c->live) { bar_release(c); return; }
    w->ready &= ~(1u << t->lane); switch_out(t);
}
void emu_thread_exit(Thr* t) {
    Warp* w = t->w; Cta* c = t->c; u32 bit = 1u << t->lane;
    w->live &= ~bit; w->ready &= ~bit; c->live--; c->progress++;
    for (u32 i = 0; i < w->ngrp;) { WGrp* g = &w->grp[i]; if (g->arrived == (g->mask & w->live)) { complete(w, g, g->arrived); i = 0; } else i++; }
    if (c->bar_arrived && c->bar_arrived == c->live) bar_release(c);
    switch_out(t); __builtin_trap();
}

// ---- cp.async: the source is read when the instruction executes, the shared bytes appear at the wait ----
void emu_cp_async(Thr* t, u32 dst, u64 src, u32 size, u32 srcsize, u32 pc) {
    t->pc = pc; if (opt.lockstep) emu_lockstep(t, pc);
    if (EMU_UNLIKELY((u64)dst + size > t->ssize || (dst & (size - 1)))) { emu_sfault(t, dst, size, FK_STORE | ((dst & (size - 1)) ? FK_ALIGN : 0), pc); return; }
    if (srcsize > size) { report(1, "cp.async source size %u exceeds %u\n    %s", srcsize, size, where(t, pc).c_str()); return; }
    if (t->cp_n == t->cp_cap) { t->cp_cap = t->cp_cap ? t->cp_cap * 2 : 32; t->cp = (CpAsync*)realloc(t->cp, t->cp_cap * sizeof(CpAsync)); }
    CpAsync* e = &t->cp[t->cp_n++]; e->dst = dst; e->size = (u16)size; e->pc = pc; e->group = t->cp_open; e->src = nullptr; memset(e->data, 0, 16);
    if (srcsize) {
        if (src & (size - 1)) { emu_gfault(t, src, size, FK_LOAD | FK_ALIGN, pc); return; }
        if (EMU_UNLIKELY(!gvalid(src, srcsize))) { emu_gfault(t, src, srcsize, FK_LOAD, pc); return; }
        if (emu_initmap) for (u32 i = 0; i < srcsize; i++) { u64 o = src + i - (u64)emu_arena; if (!(emu_initmap[o >> 3] >> (o & 7) & 1)) { emu_gfault(t, src, srcsize, FK_LOAD | FK_UNINIT, pc); break; } }
        if (opt.order) for (u32 i = 0; i < srcsize; i += 4) { FootLine& f = t->c->foot[((src + i) >> 12) & 63]; if (f.page != (src + i) >> 12) emu_foot_page(t->c, (src + i) >> 12); u32 w = ((src + i) & 4095) >> 2; __atomic_fetch_or(&f.bits[w >> 6], 1ull << (w & 63), __ATOMIC_RELAXED); }
        if (t->c->race) for (u32 i = 0; i < srcsize; i += 4) emu_grace(t, src + i, std::min(4u, srcsize - i), nullptr, pc);
        memcpy(e->data, (const void*)src, srcsize); if (srcsize == size) e->src = (const u8*)src;
    }
    emu_race_check(t, dst, size, 1, pc);                         // the bytes may arrive from now on, the wait is only the latest moment
    memset(t->sms + dst, SM_PENDING, size);
}
void emu_cp_commit(Thr* t) { t->cp_open++; }
void emu_cp_wait(Thr* t, u32 keep, u32 pc) {
    t->pc = pc; u32 done = t->cp_open > keep ? t->cp_open - keep : 0, j = 0;       // groups [0, done) complete
    for (u32 i = 0; i < t->cp_n; i++) {
        CpAsync* e = &t->cp[i]; if (e->group >= done) { if (i != j) t->cp[j] = *e; j++; continue; }
        if (e->src && memcmp(e->src, e->data, e->size) && warn_once(t, e->pc, 0x1000)) report(0, "global source of a cp.async changed between issue and wait (data race)\n    %s", where(t, e->pc).c_str());
        memcpy(t->sm + e->dst, e->data, e->size); memset(t->sms + e->dst, SM_INIT, e->size);
        emu_race_check(t, e->dst, e->size, 1, e->pc);
    }
    t->cp_n = j;
}
// Shared memory races: a word written by another thread may only be read (or overwritten) after a synchronisation that
// covers both threads: any warp level rendezvous inside one warp, a CTA barrier otherwise.
void emu_race_check(Thr* t, u32 a, u32 n, u32 store, u32 pc) {
    Cta* c = t->c; if (!c->race) return;
    const u32 wbit = 1u << (t->lin >> 5); const u16 me = (u16)(t->lin + 1); const u32 by = n >= 4 ? 15 : ((1u << n) - 1) << (a & 3);
    auto say = [&](const char* what, u32 x, const char* how, u32 who) {
        if (warn_once(t, pc, 0x2000 | store)) report(opt.race > 1, "shared memory race: %s of 0x%x %s %u in the same barrier interval\n    %s", what, x, how, who, where(t, pc).c_str());
    };
    for (u32 x = a & ~3u; x < a + n; x += 4) {
        RaceCell* r = &c->race[x >> 2]; RaceRead* q = race_reads(c) + (x >> 2);
        if (r->w_tid && r->w_tid != me && (r->w_mask & by) && r->w_epoch == c->bar_epoch && (((r->w_tid - 1) ^ t->lin) >> 5 || r->w_wepoch == (u16)t->w->wepoch))
            say(store ? "write" : "read", x, "written by thread", r->w_tid - 1);
        if (q->epoch != c->bar_epoch || (!store && q->mask != by)) *q = {c->bar_epoch, by, 0};       // one set of bytes per word is remembered, the latest
        if (store) {
            if (u32 o = q->mask & by ? q->warps & ~wbit : 0) say("write", x, "that was read by warp", __builtin_ctz(o));
            const bool same = r->w_epoch == c->bar_epoch && r->w_tid == me && r->w_wepoch == (u16)t->w->wepoch; *r = {c->bar_epoch, me, (u16)t->w->wepoch, same ? r->w_mask | by : by};
        } else q->warps |= wbit;
    }
}

// Global memory races inside one launch. Two CTAs, or two warps of one CTA without a barrier in between, touch the same bytes and at least one of
// them stores a new value (storing what is already there is harmless, unless somebody else stores something different). CTAs that wait for each
// other through flags may be ordered in ways this check does not see and are only compared within their CTA. After a global atomic of its own a CTA
// may know that others are done, so a store after a load, or a load after a store, of another CTA no longer counts. Two stores still do.
void emu_grace(Thr* t, u64 a, u32 n, const void* val, u32 pc) {
    Cta* c = t->c; const u64 key = c->gkey, ep = (u64)(c->bar_epoch & 0x3fff) << 14, wep = (u64)(c->bar_epoch & 0xfff) << 16; const bool cross = !c->coop && !c->atomics, silent = val && !memcmp((const void*)a, val, n);
    if (val) { if (!silent) t->unfenced = pc + 1; }
    if (!key) return;
    auto say = [&](u64 x, const char* how, u64 cta, const char* what, u32 who, bool same) {
        if (warn_once(t, pc, 0x3000 | (val != nullptr) | same << 1)) report(opt.race > 1, "global memory race: %s of %u bytes in %s %s CTA %llu, %s %u%s\n    %s", val ? "write" : "read", n, describe_addr(x).c_str(), how, (unsigned long long)cta, what, who, same ? ", in the same barrier interval" : ", nothing orders the two",
            where(t, pc).c_str());
    };
    const u32 warp = t->lin >> 5; constexpr u64 WE = 0xfff0000, RE = 0xfffc000;
    for (u32 i = 0; i < n; i += 4) {
        const u64 off = a + i - (u64)emu_arena, x = off >> 2, m = n >= 4 ? 15 : ((1u << n) - 1) << (a & 3), w = __atomic_load_n(&g_gw[x], __ATOMIC_RELAXED);
        const bool wseen = w >> 48 == key >> 48 && (w & m) && !(w & GFLAG);
        if (EMU_UNLIKELY(!val && t->unacquired) && c->coop && (is_nic(w) || (wseen && (w ^ key) >> 28)) && !(a < t->unacq_a + 8 && t->unacq_a < a + n) && warn_once(t, pc, 0x4000))
            report(opt.race > 1, "data of somebody else is read after a flag was polled without .acquire and without a fence: %s\n    %s", describe_addr(a).c_str(), (where(t, pc) + "\n    flag: " + ins_text(c->g->k, t->unacquired - 1)).c_str());
        if (EMU_UNLIKELY(!val && is_nic(w))) if (const u64 k = nic_number(w); k > c->g->nic0 && k > g_nic_seen[w >> 16 & 1023] && warn_once(t, pc, 0x6000))
            report(opt.race > 1, "data from another rank is read before its flag was seen: %s\n    %s\n    it arrived after this kernel had started, and nobody has looked at a flag that came later on the same queue pair", describe_addr(a).c_str(), where(t, pc).c_str());
        if (silent) { if (!wseen) __atomic_store_n(&g_gw[x], key | wep | GQUIET | (u64)t->lin << 4 | m, __ATOMIC_RELAXED); continue; }
        if (wseen && (val || !(w & GQUIET))) {
            const u32 wt = (u32)(w >> 4) & 1023;
            if ((w ^ key) >> 28) { if (cross || (val && !c->coop)) say(a + i, "written by", w >> 28 & 0xfffff, "thread", wt, false); }
            else if ((w & WE) == wep && wt >> 5 != warp) say(a + i, "written by", w >> 28 & 0xfffff, "thread", wt, true);
        }
        if (!val && !__atomic_load_n(&g_gnote[off >> 16], __ATOMIC_RELAXED)) continue;
        const u64 r = __atomic_load_n(&g_gr[x], __ATOMIC_RELAXED); const u32 rw = (u32)(r >> 9) & 31;
        if (val) {
            if (r >> 48 == key >> 48 && (r & m)) {
                if ((r ^ key) >> 28 || (r & 128)) { if (cross) say(a + i, "read by", r >> 28 & 0xfffff, "warp", rw, false); }
                else if ((r & RE) == ep && (rw != warp || (r & 256))) say(a + i, "read by", r >> 28 & 0xfffff, "warp", rw, true);
            }
            u64 nw = key | wep | (u64)t->lin << 4 | m; if ((w ^ nw) >> 4 == 0) nw |= w & 15;
            __atomic_store_n(&g_gw[x], nw, __ATOMIC_RELAXED); if (!g_gnote[off >> 16]) __atomic_store_n(&g_gnote[off >> 16], (u8)1, __ATOMIC_RELAXED);
        } else {
            u64 nr = key | ep | (u64)warp << 9 | m;
            if (r >> 48 == key >> 48 && (r & 15) == m) { if ((r ^ key) >> 28 || (r & 128)) nr |= 128; if (!((r ^ key) >> 28) && (r & RE) == ep && (rw != warp || (r & 256))) nr |= 256; }
            if (nr != r) __atomic_store_n(&g_gr[x], nr, __ATOMIC_RELAXED);
        }
    }
}
// The stores that raise flags (.release, .relaxed, .volatile, atomics) are remembered, so that a poll that never had to wait is judged like one that did
void emu_flag_store(Thr* t, u64 a) { if (const u64 key = t->c->gkey) __atomic_store_n(&g_gw[(a - (u64)emu_arena) >> 2], key | GFLAG | (u64)t->lin << 4 | 15, __ATOMIC_RELAXED); }
bool emu_flag_other(Thr* t, u64 a) { const u64 key = t->c->gkey, w = key ? __atomic_load_n(&g_gw[(a - (u64)emu_arena) >> 2], __ATOMIC_RELAXED) : 0; return is_nic(w) || ((w & GFLAG) && w >> 48 == key >> 48 && (w ^ key) >> 28); }
void emu_unfenced(Thr* t, u64 a, u32 pc) {
    if (warn_once(t, pc, 0x5000)) report(opt.race > 1, "%s is written to tell others about earlier stores, but no fence or .release covers those\n    %s", describe_addr(a).c_str(), (where(t, pc) + "\n    store: " + ins_text(t->c->g->k, t->unfenced - 1)).c_str());
}

// ---- warp operations ----
#define LANES(i, set) for (u32 m_ = (set), i; m_ && (i = __builtin_ctz(m_), true); m_ &= m_ - 1)
void emu_op_nop(Warp*, u32, const void*) {}
void emu_op_shfl(Warp* w, u32 set, const void* aux) {
    int mode = (int)(intptr_t)aux; u32 src[32]; LANES(i, set) src[i] = ((SlotShfl*)w->t[i].slot)->a;
    LANES(i, set) {
        SlotShfl* s = (SlotShfl*)w->t[i].slot; u32 b = s->b & 31, cv = s->c & 31, mk = (s->c >> 8) & 31;
        u32 mx = (i & mk) | (cv & ~mk), mn = i & mk; int j; bool p;
        switch (mode) { case 0: j = (int)i - (int)b; p = j >= (int)mx; break; case 1: j = (int)(i + b); p = j <= (int)mx; break;
                        case 2: j = (int)(i ^ b); p = j <= (int)mx; break; default: j = (int)(mn | (b & ~mk)); p = j <= (int)mx; }
        if (!p) j = (int)i;
        s->p = p; if (set >> j & 1) s->d = src[j]; else s->d = 0xDEADBEEFu;          // undefined on hardware
    }
}
void emu_op_vote(Warp* w, u32 set, const void* aux) {
    u32 b = 0; LANES(i, set) if (((SlotVote*)w->t[i].slot)->p) b |= 1u << i;
    int k = (int)(intptr_t)aux; u32 r = k == 0 ? b : k == 1 ? b != 0 : k == 2 ? b == set : (b == 0 || b == set);
    LANES(i, set) ((SlotVote*)w->t[i].slot)->d = r;
}
void emu_op_match(Warp* w, u32 set, const void* aux) {
    LANES(i, set) { SlotMatch* s = (SlotMatch*)w->t[i].slot; u32 m = 0; LANES(j, set) if (((SlotMatch*)w->t[j].slot)->a == s->a) m |= 1u << j; s->p = m == set; s->d = aux ? (s->p ? set : 0) : m; }
}
static bool full_warp(Warp* w, u32 set, const char* what) {
    if (EMU_LIKELY(set == ~0u)) return true;
    Thr* t = &w->t[__builtin_ctz(set)]; report(1, "%s needs a full warp, live lanes are %08x\n    %s", what, set, where(t, t->pc).c_str()); return false;
}
static bool sm_row(Warp* w, u32 lane, u8* out) {
    Thr* t = &w->t[lane]; u64 a = ((SlotLdm*)t->slot)->addr;
    if (EMU_UNLIKELY(a + 16 > t->ssize || (a & 15))) { emu_sfault(t, (u32)a, 16, FK_LOAD | ((a & 15) ? FK_ALIGN : 0), t->pc); memset(out, 0xA5, 16); return false; }
    if (EMU_UNLIKELY(!sinit<Blk<16>>(t->sms + a))) emu_sfault(t, (u32)a, 16, FK_LOAD | FK_UNINIT, t->pc);
    if (w->c->race) emu_race_check(t, (u32)a, 16, 0, t->pc);
    memcpy(out, t->sm + a, 16); return true;
}
void emu_op_ldmatrix(Warp* w, u32 set, const void* aux_) {
    if (!full_warp(w, set, "ldmatrix")) return;
    auto* x = (const AuxLdm*)aux_;
    for (u32 q = 0; q < x->num; q++) {
        if (!x->b8_16x16) {
            u16 M[8][8]; for (u32 r = 0; r < 8; r++) sm_row(w, q * 8 + r, (u8*)M[r]);
            for (u32 l = 0; l < 32; l++) { u32 r = l >> 2, j = (l & 3) * 2; u32 v = x->trans ? (u32)M[j][r] | (u32)M[j + 1][r] << 16 : (u32)M[r][j] | (u32)M[r][j + 1] << 16; ((SlotLdm*)w->t[l].slot)->d[q] = v; }
        } else {
            u8 M[16][16]; for (u32 r = 0; r < 16; r++) sm_row(w, q * 16 + r, M[r]);
            for (u32 l = 0; l < 32; l++) { u32 g = l >> 2, j = (l & 3) * 4; u32 v0 = 0, v1 = 0; for (u32 k = 0; k < 4; k++) { v0 |= (u32)M[j + k][g] << (8 * k); v1 |= (u32)M[j + k][g + 8] << (8 * k); }
                auto* s = (SlotLdm*)w->t[l].slot; s->d[2 * q] = v0; s->d[2 * q + 1] = v1; }
        }
    }
}
// m16n8k32 integer: A rows and B columns are contiguous bytes once the fragments are gathered
void emu_op_mma_s8(Warp* w, u32 set, const void* aux_) {
    if (!full_warp(w, set, "mma.sync")) return;
    auto* x = (const AuxMma*)aux_; alignas(16) u32 A[16][8], B[8][8]; s32 C[16][8];
    for (u32 l = 0; l < 32; l++) { auto* s = (SlotMma*)w->t[l].slot; u32 g = l >> 2, j = l & 3; A[g][j] = s->a[0]; A[g + 8][j] = s->a[1]; A[g][j + 4] = s->a[2]; A[g + 8][j + 4] = s->a[3]; B[g][j] = s->b[0]; B[g][j + 4] = s->b[1]; }
    if (!x->us) {
        int8x16_t b0[8], b1[8]; for (int c = 0; c < 8; c++) { b0[c] = vld1q_s8((s8*)B[c]); b1[c] = vld1q_s8((s8*)B[c] + 16); }
        for (int r = 0; r < 16; r++) {
            int8x16_t a0 = vld1q_s8((s8*)A[r]), a1 = vld1q_s8((s8*)A[r] + 16); int32x4_t d[8];
            for (int c = 0; c < 8; c++) d[c] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), a0, b0[c]), a1, b1[c]);
            vst1q_s32(C[r], vpaddq_s32(vpaddq_s32(d[0], d[1]), vpaddq_s32(d[2], d[3]))); vst1q_s32(C[r] + 4, vpaddq_s32(vpaddq_s32(d[4], d[5]), vpaddq_s32(d[6], d[7])));
        }
    } else for (int r = 0; r < 16; r++) for (int c = 0; c < 8; c++) { s32 v = 0; for (int k = 0; k < 32; k++) { int a = x->us & 1 ? ((u8*)A[r])[k] : ((s8*)A[r])[k], b = x->us & 2 ? ((u8*)B[c])[k] : ((s8*)B[c])[k]; v += a * b; } C[r][c] = v; }
    for (u32 l = 0; l < 32; l++) {
        auto* s = (SlotMma*)w->t[l].slot; u32 g = l >> 2, j = (l & 3) * 2; const s32 v[4] = {C[g][j], C[g][j + 1], C[g + 8][j], C[g + 8][j + 1]};
        for (int i = 0; i < 4; i++) { if (x->sat) { s64 y = (s64)(s32)s->c[i] + v[i]; s->d[i] = (u32)(s32)(y > INT32_MAX ? INT32_MAX : y < INT32_MIN ? INT32_MIN : y); } else s->d[i] = s->c[i] + (u32)v[i]; }
    }
}
// floating point MMA. The PTX ISA leaves accumulation order and rounding open ("at least single precision"). Model: the
// K products of one instruction are summed exactly (f64), then added to the f32 accumulator with one rounding.
static f64 g_e4m3[256], g_e5m2[256], g_e2m1p[256], g_e3m2[256], g_e2m3[256]; static std::once_flag g_tab_once;
static void tab_init() {
    for (int i = 0; i < 256; i++) {
        g_e4m3[i] = e4m3_f((u8)i); g_e5m2[i] = e5m2_f((u8)i); u32 s = (i >> 5) & 1; g_e2m1p[i] = e2m1_f(s << 3 | ((i >> 2) & 7));   // 4 bits in the centre of the byte
        { u32 e = (i >> 2) & 7, m = i & 3; f64 v = e ? std::ldexp(1.0 + m / 4.0, (int)e - 3) : m / 4.0 * 0.25; g_e3m2[i] = (i >> 5 & 1) ? -v : v; }
        { u32 e = (i >> 3) & 3, m = i & 7; f64 v = e ? std::ldexp(1.0 + m / 8.0, (int)e - 1) : m / 8.0; g_e2m3[i] = (i >> 5 & 1) ? -v : v; }
    }
}
static inline f64 dec(u8 ty, u32 v) { switch (ty) { case MT_E4M3: return g_e4m3[v]; case MT_E5M2: return g_e5m2[v]; case MT_E2M1P: return g_e2m1p[v]; case MT_E3M2: return g_e3m2[v]; default: return g_e2m3[v]; } }
void emu_op_mma_fp(Warp* w, u32 set, const void* aux_) {
    if (!full_warp(w, set, "mma.sync")) return;
    std::call_once(g_tab_once, tab_init);
    auto* x = (const AuxMma*)aux_; f64 A[16][32], B[32][8], C[16][8]; const u32 K = x->k;
    for (u32 l = 0; l < 32; l++) {
        auto* s = (SlotMma*)w->t[l].slot; u32 g = l >> 2, j = l & 3;
        for (u32 i = 0; i < 4; i++) {                          // a0: row g, low half of K; a1: row g+8; a2/a3: high half
            u32 r = g + ((i & 1) ? 8 : 0), v = s->a[i];
            if (K == 16) { u32 c = 2 * j + (i >> 1) * 8; if (x->at == MT_BF16) { A[r][c] = b2d((u16)v); A[r][c + 1] = b2d((u16)(v >> 16)); } else { A[r][c] = h2f((u16)v); A[r][c + 1] = h2f((u16)(v >> 16)); } }
            else if (K == 8) A[r][j + (i >> 1) * 4] = F(v);
            else { u32 c = 4 * j + (i >> 1) * 16; for (u32 k = 0; k < 4; k++) A[r][c + k] = dec(x->at, (v >> (8 * k)) & 255); }
        }
        for (u32 i = 0; i < 2; i++) {
            u32 v = s->b[i];
            if (K == 16) { u32 r = 2 * j + i * 8; if (x->bt == MT_BF16) { B[r][g] = b2d((u16)v); B[r + 1][g] = b2d((u16)(v >> 16)); } else { B[r][g] = h2f((u16)v); B[r + 1][g] = h2f((u16)(v >> 16)); } }
            else if (K == 8) B[j + i * 4][g] = F(v);
            else { u32 r = 4 * j + i * 16; for (u32 k = 0; k < 4; k++) B[r + k][g] = dec(x->bt, (v >> (8 * k)) & 255); }
        }
    }
    for (int r = 0; r < 16; r++) {
        f64 acc[8] = {}; for (u32 k = 0; k < K; k++) { f64 a = A[r][k]; for (int c = 0; c < 8; c++) acc[c] += a * B[k][c]; }
        memcpy(C[r], acc, sizeof acc);
    }
    if (x->scaled) {                                             // SF_A: one of two thread pairs per quad, SF_B: one thread per quad
        f64 sa[16], sb[8];
        for (u32 g = 0; g < 8; g++) {
            for (u32 i = 0; i < 2; i++) sa[g + 8 * i] = ue8m0_f((u8)(((SlotMma*)w->t[4 * g + 2 * x->ta + i].slot)->sa >> (8 * x->ba)));
            sb[g] = ue8m0_f((u8)(((SlotMma*)w->t[4 * g + x->tb].slot)->sb >> (8 * x->bb)));
        }
        for (int r = 0; r < 16; r++) for (int c = 0; c < 8; c++) C[r][c] *= sa[r] * sb[c];
    }
    for (u32 l = 0; l < 32; l++) {
        auto* s = (SlotMma*)w->t[l].slot; u32 g = l >> 2, j = (l & 3) * 2; const f64 v[4] = {C[g][j], C[g][j + 1], C[g + 8][j], C[g + 8][j + 1]};
        for (int i = 0; i < 4; i++) s->d[i] = U((f32)((f64)F(s->c[i]) + v[i]));
    }
}

// ---- scalar helpers that are not worth inlining ----
f32 emu_exp2f(f32 x) { return exp2f(x); }
f32 emu_log2f(f32 x) { return log2f(x); }
f32 emu_tanhf(f32 x) { return tanhf(x); }
f32 emu_sinf(f32 x) { return sinf(x); }
f32 emu_cosf(f32 x) { return cosf(x); }
void emu_set_conditional(u64 h, u32 v) { set_conditional(h, v); }
void emu_assertfail(Thr* t, u64 msg, u64 file, u32 line, u64 func) { report(1, "device assertion failed: %s (%s:%u, %s)\n    %s", (const char*)msg, (const char*)file, line, (const char*)func, where(t, t->pc).c_str()); }
int emu_vprintf(Thr*, u64 fmt_, u64 args_) {
    const char* f = (const char*)fmt_; const u8* a = (const u8*)args_; size_t off = 0; std::string out; int n = 0;
    while (*f) {
        if (*f != '%') { out += *f++; continue; }
        if (f[1] == '%') { out += '%'; f += 2; continue; }
        std::string sp = "%"; f++; while (*f && !strchr("diouxXeEfFgGaAcsp", *f)) sp += *f++; char cv = *f ? *f++ : 'd'; bool ll = sp.find('l') != std::string::npos || sp.find('z') != std::string::npos; sp += cv; char b[512]; n++;
        if (strchr("eEfFgGaA", cv)) { off = (off + 7) & ~7ull; f64 v; memcpy(&v, a + off, 8); off += 8; snprintf(b, sizeof b, sp.c_str(), v); }
        else if (cv == 's' || cv == 'p' || ll) { off = (off + 7) & ~7ull; u64 v; memcpy(&v, a + off, 8); off += 8; if (cv == 's') snprintf(b, sizeof b, sp.c_str(), (const char*)v); else snprintf(b, sizeof b, sp.c_str(), v); }
        else { off = (off + 3) & ~3ull; u32 v; memcpy(&v, a + off, 4); off += 4; snprintf(b, sizeof b, sp.c_str(), v); }
        out += b;
    }
    fputs(out.c_str(), stdout); return n;
}
}

static u32 d_round(f64 x, int M, int E) {
    u64 u = L(x); u32 s = (u32)(u >> 63); int e = (int)((u >> 52) & 2047); u64 m = u & ((1ull << 52) - 1); const u32 inf = ((1u << E) - 1) << M, sg = s << (M + E);
    if (e == 2047) return m ? (0x7fffffffu >> (31 - M - E)) : sg | inf;
    if (e == 0) return sg;
    m |= 1ull << 52; int te = e - 1023 + (1 << (E - 1)) - 1, sh = 52 - M; if (te <= 0) { sh += 1 - te; te = 0; }
    if (sh > 62) return sg;
    u64 q = m >> sh, rem = m & ((1ull << sh) - 1), half = 1ull << (sh - 1); if (rem > half || (rem == half && (q & 1))) q++;
    u64 r = te ? (((u64)te - 1) << M) + q : q; if (r > inf) r = inf; return sg | (u32)r;
}
u16 emu_d2b(f64 x) { return (u16)d_round(x, 7, 8); }
u16 emu_d2h(f64 x) { return (u16)d_round(x, 10, 5); }
u32 emu_enc_mini(f32 x, int M, int bias, f32 maxn, u32 nan_code, u32 sign_bit, int rz) {
    u32 b = U(x); u32 s = (b >> 31) ? sign_bit : 0; f64 a = std::fabs((f64)x);
    if (x != x) return nan_code | (nan_code == 7 ? 0 : s);
    const u32 maxc = [&] { int e = std::ilogb((f64)maxn); u32 m = (u32)std::ldexp((f64)maxn, M - e); return (u32)((e + bias) << M) | (m - (1u << M)); }();
    if (a >= maxn) return s | maxc;
    if (a == 0) return s;
    int e = std::max(std::ilogb(a), 1 - bias); f64 q = std::ldexp(a, M - e); u32 m = (u32)(rz ? std::floor(q) : std::nearbyint(q));
    if (m == (2u << M)) { m >>= 1; e++; }
    u32 c = m < (1u << M) ? m : ((u32)(e + bias) << M) | (m - (1u << M)); return s | std::min(c, maxc);
}
