// gpuemu: device-side runtime ABI shared by libgpuemu.so and by every translated kernel.
//
// A translated kernel is one C++ function `emu_entry(Thr*)` that is executed once per CUDA thread on its
// own fiber. Everything in this header is either plain data shared with the core or an always-inline
// helper that implements one PTX instruction. Keep it light: it is parsed for every kernel that is JITed.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef uint8_t u8;   typedef int8_t s8;
typedef uint16_t u16; typedef int16_t s16;
typedef uint32_t u32; typedef int32_t s32;
typedef uint64_t u64; typedef int64_t s64;
typedef float f32;    typedef double f64;

#define EMU_ABI 8
#define EMU_INL static inline __attribute__((always_inline))
#define EMU_COLD __attribute__((cold, noinline))
#define EMU_LIKELY(x) __builtin_expect(!!(x), 1)
#define EMU_UNLIKELY(x) __builtin_expect(!!(x), 0)

struct Thr; struct Warp; struct Cta;

struct EmuGVar { const char* name; u64 size; u32 align; u32 is_const; const u8* init; u64 init_len; u8* addr; };

struct EmuKernelInfo {
    u32 abi; u32 flags;                 // bit 0: run with hardware flush-to-zero (FPCR.FZ), bit 1: polls or publishes flags in global memory
    const char* name;
    u32 nparams; const u32* param_off; const u32* param_size; u32 param_bytes;
    u32 static_shared; u32 dyn_shared_off; u32 has_dyn_shared;
    u32 maxntid; u32 minnctapersm; u32 ninstr;
    EmuGVar* gvars; u32 ngvars;
    void (*fn)(Thr*);
};

// ---- shared memory byte states (one shadow byte per shared byte) --------------------------------------
enum : u8 { SM_UNINIT = 0, SM_INIT = 1, SM_PENDING = 2 };

// ---- race shadow (only when kernels are compiled with EMU_RACE) ---------------------------------------
struct RaceCell { u32 w_epoch; u16 w_tid; u16 w_wepoch; u32 w_mask; };   // per 4 shared bytes: last writer and the bytes it wrote

struct CpAsync { u32 dst; u16 size; u16 pc_hi; u32 pc; u32 group; const u8* src; u8 data[16]; };

struct Thr {                                 // one CUDA thread
    void* sp;                                // saved fiber stack pointer
    Warp* w; Cta* c;
    u32 tid[3]; u32 lane; u32 lin;           // lin: linear thread id in the CTA
    u32 pc;                                  // PTX instruction index of the last sync / poll / checked op
    const u8* P;                             // kernel parameter buffer
    u8* sm; u8* sms; u32 ssize; u32 polled;  // shared memory, its shadow and its size
    void* slot;                              // operands of the pending warp-level operation
    u32 cp_open; u32 cp_done;                // cp.async group counters
    CpAsync* cp; u32 cp_n, cp_cap;           // pending cp.async operations
    u64 poll_a[8]; u64 poll_v[8]; u32 poll_i; u32 spins;
    u32 wsync_epoch;                         // number of warp-level synchronisations passed
    u32 unfenced, unacquired; u64 unacq_a;                // EMU_RACE: PTX line of a global store no fence has covered yet, of a polled flag no fence has followed yet
};

struct WGrp { u32 arrived, mask, pc; void (*fn)(Warp*, u32, const void*); const void* aux; };
struct Warp {
    Thr* t;                                  // first thread
    Cta* c;
    u32 id; u32 n;
    u32 live, ready, spun, soft;             // lane masks (soft: parked at a lockstep point)
    u32 bar_mask, bar_pc;
    u32 wepoch;
    u32 ngrp;
    WGrp grp[32];
    u32 low;                                 // rest of the parked group whose instruction is being executed
};
namespace emu { struct Grid; }
struct Cta {
    Thr* cur;                                // currently executing thread (for diagnostics)
    void* sched_sp;                          // worker context
    emu::Grid* g;
    u32 ctaid[3], nctaid[3], ntid[3];
    u32 nthr, nwarp, live;
    u32 bar_arrived, bar_id, bar_epoch;
    u32 progress;                            // bumped by every non-spin event
    u32 ssize;
    u8* sm; u8* sms; RaceCell* race;
    Warp* warps; Thr* thr;
    u8* stacks; size_t stack_bytes;
    u32 cap_thr, cap_smem;
    u64 stall_us, resume_at;
    u64 rng;
    Cta* next;
    struct FootLine* foot;                   // EMU_ORDER: cache of 64 page bitmaps
    u64 gkey; u32 coop, atomics;             // EMU_RACE: launch and CTA number for the global shadow, cooperative kernel, CTA has used a global atomic
};
struct FootLine { u64 page; u64* bits; };    // 4 KiB page, 1024 bits for words loaded and 1024 for words stored

// ---- globals exported by the core -----------------------------------------------------------------------
extern "C" {
extern u8*  emu_arena;                       // base of the device memory reservation
extern u8*  emu_pg;                          // per 64 KiB page: 0 invalid, 1 fully valid, 2 look at the fine shadow
extern u8*  emu_fine;                        // per 8 bytes: number of leading valid bytes (0..8)
extern u8*  emu_initmap;                     // per 8 bytes: bitmask of initialised bytes (EMU_TRACK_INIT)

void emu_gfault(Thr*, u64 addr, u32 size, u32 kind, u32 pc) EMU_COLD;       // returns only when errors are non-fatal
void emu_sfault(Thr*, u32 addr, u32 size, u32 kind, u32 pc) EMU_COLD;
void emu_unsupported(Thr*, const char* what, u32 pc) EMU_COLD;
void emu_poll(Thr*, u64 addr, u64 val, u32 pc);
void emu_spin(Thr*);
void emu_foot_page(Cta*, u64 page);
void emu_lockstep(Thr*, u32 pc);
void emu_warp_sync(Thr*, u32 pc, u32 mask, void (*fn)(Warp*, u32, const void*), void* slot, const void* aux);
void emu_bar(Thr*, u32 id, u32 pc);
void emu_cp_async(Thr*, u32 dst, u64 src, u32 size, u32 srcsize, u32 pc);
void emu_cp_commit(Thr*);
void emu_cp_wait(Thr*, u32 keep, u32 pc);
void emu_race_check(Thr*, u32 addr, u32 size, u32 store, u32 pc);
void emu_grace(Thr*, u64 addr, u32 size, const void* stored, u32 pc);
void emu_unfenced(Thr*, u64 addr, u32 pc) EMU_COLD;
u32  emu_fadd(Cta*, u64 addr, u32 add);
void emu_flag_store(Thr*, u64 addr); bool emu_flag_other(Thr*, u64 addr);
void emu_set_conditional(u64 handle, u32 value);
int  emu_vprintf(Thr*, u64 fmt, u64 args);
void emu_assertfail(Thr*, u64 msg, u64 file, u32 line, u64 func);

void emu_op_shfl(Warp*, u32, const void*);
void emu_op_vote(Warp*, u32, const void*);
void emu_op_match(Warp*, u32, const void*);
void emu_op_nop(Warp*, u32, const void*);
void emu_op_ldmatrix(Warp*, u32, const void*);
void emu_op_mma_s8(Warp*, u32, const void*);
void emu_op_mma_fp(Warp*, u32, const void*);

f32 emu_exp2f(f32); f32 emu_log2f(f32); f32 emu_tanhf(f32); f32 emu_sinf(f32); f32 emu_cosf(f32);
}
enum { FK_LOAD = 1, FK_STORE = 2, FK_ATOM = 3, FK_ALIGN = 16, FK_UNINIT = 32, FK_PENDING = 64 };

// ---- bit casts -------------------------------------------------------------------------------------------
EMU_INL f32 F(u32 x) { return __builtin_bit_cast(f32, x); }
EMU_INL f32 F(f32 x) { return x; }
EMU_INL u32 U(f32 x) { return __builtin_bit_cast(u32, x); }
EMU_INL u32 U(u32 x) { return x; }
EMU_INL f64 D(u64 x) { return __builtin_bit_cast(f64, x); }
EMU_INL f64 D(unsigned long long x) { return __builtin_bit_cast(f64, x); }
EMU_INL f64 D(f64 x) { return x; }
EMU_INL u64 L(f64 x) { return __builtin_bit_cast(u64, x); }
EMU_INL u64 L(u64 x) { return x; }
EMU_INL u64 L(unsigned long long x) { return x; }

// ---- flush to zero -----------------------------------------------------------------------------------------
// Kernels whose f32 arithmetic is all .ftz and that use no f64 arithmetic run with FPCR.FZ set, so the
// helper is a no-op. Mixed kernels define EMU_SOFT_FTZ and flush explicitly.
#ifdef EMU_SOFT_FTZ
EMU_INL f32 Z(f32 x) { return __builtin_fabsf(x) < 0x1p-126f ? __builtin_copysignf(0.0f, x) : x; }
#else
EMU_INL f32 Z(f32 x) { return x; }
#endif

// ---- global / generic memory --------------------------------------------------------------------------------
#define EMU_ARENA_BYTES (1ULL << 40)
template <int N> struct Blk { alignas(N) u8 b[N]; };

EMU_INL bool gvalid(u64 a, u32 n) {
    u64 o = a - (u64)emu_arena;
    if (EMU_UNLIKELY(o >= EMU_ARENA_BYTES)) return false;
    u8 p = emu_pg[o >> 16];
    if (EMU_LIKELY(p == 1)) return true;
    if (p == 0) return false;
    if (n <= 8) return (o & 7) + n <= emu_fine[o >> 3];
    return emu_fine[o >> 3] == 8 && (o & 7) + n - 8 <= emu_fine[(o >> 3) + 1];
}
#ifdef EMU_TRACK_INIT
EMU_INL bool ginit(u64 a, u32 n) {
    u64 o = a - (u64)emu_arena;
    u32 m = n >= 8 ? 0xffu : ((1u << n) - 1u) << (o & 7);
    if ((emu_initmap[o >> 3] & m) != m) return false;
    return n <= 8 || emu_initmap[(o >> 3) + 1] == 0xff;
}
EMU_INL void gmark(u64 a, u32 n) {
    u64 o = a - (u64)emu_arena;
    u8 m = n >= 8 ? 0xffu : (u8)(((1u << n) - 1u) << (o & 7));
    if ((emu_initmap[o >> 3] & m) != m) __atomic_fetch_or(&emu_initmap[o >> 3], m, __ATOMIC_RELAXED);
    if (n > 8) emu_initmap[(o >> 3) + 1] = 0xff;
}
#endif
#ifdef EMU_ORDER
EMU_INL void gfoot(Thr* t, u64 a, u32 n, u32 kind) {
    FootLine& e = t->c->foot[(a >> 12) & 63];
    if (EMU_UNLIKELY(e.page != a >> 12)) emu_foot_page(t->c, a >> 12);
    u32 w = (a & 4095) >> 2; u64 m = (n <= 4 ? 1ull : n == 8 ? 3ull : 15ull) << (w & 63);
    u64* b = e.bits + (w >> 6) + (kind == FK_LOAD ? 0 : 16);
    if ((__atomic_load_n(b, __ATOMIC_RELAXED) & m) != m) __atomic_fetch_or(b, m, __ATOMIC_RELAXED);
}
#endif
EMU_INL bool gcheck(Thr* t, u64 a, u32 n, u32 kind, u32 pc) {
    if (EMU_UNLIKELY(a & (n - 1))) { emu_gfault(t, a, n, kind | FK_ALIGN, pc); return false; }
    if (EMU_UNLIKELY(!gvalid(a, n))) { emu_gfault(t, a, n, kind, pc); return false; }
#ifdef EMU_TRACK_INIT
    if (kind != FK_STORE && EMU_UNLIKELY(!ginit(a, n))) emu_gfault(t, a, n, kind | FK_UNINIT, pc);
    if (kind != FK_LOAD) gmark(a, n);
#endif
#ifdef EMU_ORDER
    gfoot(t, a, n, kind);
#endif
    return true;
}
#ifdef EMU_RACE
#define EMU_GRACE(t, a, n, v, pc) emu_grace(t, a, n, v, pc)
#define EMU_FLAG(t, a) do { if (t->c->coop) emu_flag_store(t, a); } while (0)
#define EMU_PUBLISH(t, a, pc) do { if (EMU_UNLIKELY(t->unfenced) && t->c->coop) emu_unfenced(t, a, pc); } while (0)
#else
#define EMU_GRACE(t, a, n, v, pc) (void)0
#define EMU_PUBLISH(t, a, pc) (void)0
#define EMU_FLAG(t, a) (void)0
#endif
template <class T> EMU_INL T ldg(Thr* t, u64 a, u32 pc) {
    T v;
    if (EMU_LIKELY(gcheck(t, a, sizeof(T), FK_LOAD, pc))) {
        EMU_GRACE(t, a, sizeof(T), nullptr, pc); memcpy(&v, (const void*)a, sizeof(T));
    } else memset(&v, 0xA5, sizeof(T));
    return v;
}
template <class T> EMU_INL void stg(Thr* t, u64 a, T v, u32 pc) {
    if (EMU_LIKELY(gcheck(t, a, sizeof(T), FK_STORE, pc))) { EMU_GRACE(t, a, sizeof(T), &v, pc); memcpy((void*)a, &v, sizeof(T)); }
}
// Polling loads (.volatile, .cv, ld.acquire): single-copy atomic, never cached by the host compiler, and
// they feed the spin detector so that a waiting fiber gives way to the thread it waits for. acq: 1 ld.acquire, 2 .cv
template <class T> EMU_INL T ldg_poll(Thr* t, u64 a, u32 pc, int acq) {
    T v;
    if (EMU_LIKELY(gcheck(t, a, sizeof(T), FK_LOAD, pc))) {
        if (acq == 2) EMU_GRACE(t, a, sizeof(T), nullptr, pc);
        if constexpr (sizeof(T) <= 8) v = acq == 1 ? __atomic_load_n((const T*)a, __ATOMIC_ACQUIRE) : __atomic_load_n((const T*)a, __ATOMIC_RELAXED);
        else memcpy(&v, (const void*)a, sizeof(T));
    } else memset(&v, 0xA5, sizeof(T));
    u64 h = 0; memcpy(&h, &v, sizeof(T) < 8 ? sizeof(T) : 8);
#ifdef EMU_RACE
    if (acq != 1 && t->c->coop) {
        // Somebody else raised it, or it changed while this thread was waiting. A single .cv load is how the kernels fetch data the network card wrote: no flag.
        bool seen = !acq && emu_flag_other(t, a); for (int i = 0; i < 8; i++) seen |= t->poll_a[i] == a && t->poll_v[i] != h;
        if (seen) t->unacquired = pc + 1, t->unacq_a = a;
    }
#endif
    emu_poll(t, a, h, pc);
    return v;
}
template <class T> EMU_INL void stg_rel(Thr* t, u64 a, T v, u32 pc) {
    if (EMU_LIKELY(gcheck(t, a, sizeof(T), FK_STORE, pc))) { __atomic_store_n((T*)a, v, __ATOMIC_RELEASE); EMU_FLAG(t, a); }
    t->c->progress++;
}
template <class T> EMU_INL void stg_rlx(Thr* t, u64 a, T v, u32 pc) {
    EMU_PUBLISH(t, a, pc);
    if (EMU_LIKELY(gcheck(t, a, sizeof(T), FK_STORE, pc))) { __atomic_store_n((T*)a, v, __ATOMIC_RELAXED); EMU_FLAG(t, a); }
    t->c->progress++;
}
EMU_INL void emu_fence(Thr* t) { __atomic_thread_fence(__ATOMIC_SEQ_CST); t->unfenced = t->unacquired = 0; }

// ---- shared memory --------------------------------------------------------------------------------------------
template <class T> EMU_INL bool sinit(const u8* s) {
    if constexpr (sizeof(T) == 1) return *s == SM_INIT;
    else if constexpr (sizeof(T) == 2) { u16 v; memcpy(&v, s, 2); return v == 0x0101; }
    else if constexpr (sizeof(T) == 4) { u32 v; memcpy(&v, s, 4); return v == 0x01010101u; }
    else { u64 v; memcpy(&v, s, 8); bool ok = v == 0x0101010101010101ull;
           if constexpr (sizeof(T) == 16) { memcpy(&v, s + 8, 8); ok = ok && v == 0x0101010101010101ull; } return ok; }
}
#ifdef EMU_LOCKSTEP_FULL
#define EMU_LS(t, pc) emu_lockstep(t, pc)
#else
#define EMU_LS(t, pc) (void)0
#endif
template <class T> EMU_INL T ldsq(Thr* t, u32 a, u32 pc) {
    T v;
    if (EMU_UNLIKELY((u64)a + sizeof(T) > t->ssize || (a & (sizeof(T) - 1)))) {
        emu_sfault(t, a, sizeof(T), FK_LOAD | ((a & (sizeof(T) - 1)) ? FK_ALIGN : 0), pc);
        memset(&v, 0xA5, sizeof(T)); return v;
    }
    if (EMU_UNLIKELY(!sinit<T>(t->sms + a))) emu_sfault(t, a, sizeof(T), FK_LOAD | FK_UNINIT, pc);
#ifdef EMU_RACE
    emu_race_check(t, a, sizeof(T), 0, pc);
#endif
    memcpy(&v, t->sm + a, sizeof(T));
    return v;
}
// ldsq: the translator proved that no lane of the warp can still be in front of a shared store before this load
template <class T> EMU_INL T lds(Thr* t, u32 a, u32 pc) { EMU_LS(t, pc); return ldsq<T>(t, a, pc); }
template <class T> EMU_INL void sts(Thr* t, u32 a, T v, u32 pc) {
    EMU_LS(t, pc);
    if (EMU_UNLIKELY((u64)a + sizeof(T) > t->ssize || (a & (sizeof(T) - 1)))) {
        emu_sfault(t, a, sizeof(T), FK_STORE | ((a & (sizeof(T) - 1)) ? FK_ALIGN : 0), pc); return;
    }
#ifdef EMU_RACE
    emu_race_check(t, a, sizeof(T), 1, pc);
#endif
    memcpy(t->sm + a, &v, sizeof(T)); memset(t->sms + a, SM_INIT, sizeof(T));
}
template <class T> EMU_INL T lds_poll(Thr* t, u32 a, u32 pc) {
    T v = lds<T>(t, a, pc); u64 h = 0; memcpy(&h, &v, sizeof(T) < 8 ? sizeof(T) : 8);
    __asm__ volatile("" ::: "memory");
    emu_poll(t, a, h, pc);
    return v;
}
// Generic accesses resolve the shared window of the CTA first; the local depot is plain host stack.
EMU_INL bool in_shared(Thr* t, u64 a) { return a - (u64)t->sm < t->ssize; }
EMU_INL bool in_stack(Thr* t, u64 a) { return a - (u64)t->c->stacks < t->c->stack_bytes; }
template <class T> EMU_INL T ldx(Thr* t, u64 a, u32 pc) {
    if (in_shared(t, a)) return lds<T>(t, (u32)(a - (u64)t->sm), pc);
    if (in_stack(t, a)) { T v; memcpy(&v, (const void*)a, sizeof(T)); return v; }
    return ldg<T>(t, a, pc);
}
template <class T> EMU_INL void stx(Thr* t, u64 a, T v, u32 pc) {
    if (in_shared(t, a)) return sts<T>(t, (u32)(a - (u64)t->sm), v, pc);
    if (in_stack(t, a)) { memcpy((void*)a, &v, sizeof(T)); return; }
    stg<T>(t, a, v, pc);
}
template <class T> EMU_INL T ldl(Thr*, u64 a, u32) { T v; memcpy(&v, (const void*)a, sizeof(T)); return v; }
template <class T> EMU_INL void stl(Thr*, u64 a, T v, u32) { memcpy((void*)a, &v, sizeof(T)); }
template <class T> EMU_INL T ldp(const u8* P, u32 off) { T v; memcpy(&v, P + off, sizeof(T)); return v; }

// ---- atomics --------------------------------------------------------------------------------------------------
enum AtomOp { A_ADD, A_SUB, A_AND, A_OR, A_XOR, A_MIN, A_MAX, A_EXCH, A_INC, A_DEC, A_CAS, A_FADD, A_FMIN, A_FMAX };
template <AtomOp O, class T> EMU_INL T aop(T o, T b, T c) {
    if constexpr (O == A_ADD) return o + b; else if constexpr (O == A_SUB) return o - b;
    else if constexpr (O == A_AND) return o & b; else if constexpr (O == A_OR) return o | b;
    else if constexpr (O == A_XOR) return o ^ b; else if constexpr (O == A_MIN) return o < b ? o : b;
    else if constexpr (O == A_MAX) return o > b ? o : b; else if constexpr (O == A_EXCH) return b;
    else if constexpr (O == A_INC) return o >= b ? 0 : o + 1; else if constexpr (O == A_DEC) return (o == 0 || o > b) ? b : o - 1;
    else if constexpr (O == A_CAS) return o == b ? c : o;
    else if constexpr (O == A_FADD) {
        if constexpr (sizeof(T) == 4) return (T)U(F((u32)o) + F((u32)b)); else return (T)L(D((u64)o) + D((u64)b));
    } else if constexpr (O == A_FMIN) return (T)U(__builtin_fminf(F((u32)o), F((u32)b)));
    else return (T)U(__builtin_fmaxf(F((u32)o), F((u32)b)));
}
template <AtomOp O, class T> EMU_INL T atomg(Thr* t, u64 a, T b, T c, u32 pc, bool poll = false, bool tells = false) {
    if (EMU_UNLIKELY(!gcheck(t, a, sizeof(T), FK_ATOM, pc))) return (T)0;
    if (tells) EMU_PUBLISH(t, a, pc);
#ifdef EMU_FADD_EXACT
    if constexpr (O == A_FADD && sizeof(T) == 4) if (!poll) { t->c->atomics = 1; t->c->progress++; EMU_FLAG(t, a); return (T)emu_fadd(t->c, a, (u32)b); }
#endif
    t->c->atomics = 1; T o = __atomic_load_n((T*)a, __ATOMIC_RELAXED), n;
    do { n = aop<O, T>(o, b, c); } while (!__atomic_compare_exchange_n((T*)a, &o, n, true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE));
    if (n != o) t->c->progress++;
    EMU_FLAG(t, a);
    if (poll) emu_poll(t, a, (u64)o, pc);
    return o;
}
template <AtomOp O, class T> EMU_INL T atoms(Thr* t, u32 a, T b, T c, u32 pc) {
    EMU_LS(t, pc);
    if (EMU_UNLIKELY((u64)a + sizeof(T) > t->ssize || (a & (sizeof(T) - 1)))) { emu_sfault(t, a, sizeof(T), FK_ATOM, pc); return (T)0; }
    if (EMU_UNLIKELY(!sinit<T>(t->sms + a))) emu_sfault(t, a, sizeof(T), FK_ATOM | FK_UNINIT, pc);
    T o; memcpy(&o, t->sm + a, sizeof(T));
    T n = aop<O, T>(o, b, c); memcpy(t->sm + a, &n, sizeof(T)); memset(t->sms + a, SM_INIT, sizeof(T));
    return o;
}
template <AtomOp O, class T> EMU_INL T atomx(Thr* t, u64 a, T b, T c, u32 pc) {
    if (in_shared(t, a)) return atoms<O, T>(t, (u32)(a - (u64)t->sm), b, c, pc);
    return atomg<O, T>(t, a, b, c, pc);
}

// ---- integer helpers --------------------------------------------------------------------------------------------
EMU_INL u32 shl32(u32 a, u32 b) { return b > 31 ? 0 : a << b; }
EMU_INL u64 shl64(u64 a, u32 b) { return b > 63 ? 0 : a << b; }
EMU_INL u16 shl16(u16 a, u32 b) { return b > 15 ? 0 : (u16)(a << b); }
EMU_INL u32 shru32(u32 a, u32 b) { return b > 31 ? 0 : a >> b; }
EMU_INL u64 shru64(u64 a, u32 b) { return b > 63 ? 0 : a >> b; }
EMU_INL u16 shru16(u16 a, u32 b) { return b > 15 ? 0 : (u16)(a >> b); }
EMU_INL s32 shrs32(s32 a, u32 b) { return a >> (b > 31 ? 31 : b); }
EMU_INL s64 shrs64(s64 a, u32 b) { return a >> (b > 63 ? 63 : b); }
EMU_INL s16 shrs16(s16 a, u32 b) { return (s16)(a >> (b > 15 ? 15 : b)); }
EMU_INL u32 shf_l(u32 a, u32 b, u32 n) { return (u32)((((u64)b << 32 | a) << n) >> 32); }
EMU_INL u32 shf_r(u32 a, u32 b, u32 n) { return (u32)(((u64)b << 32 | a) >> n); }
EMU_INL u32 brev32(u32 x) { u32 r; __asm__("rbit %w0, %w1" : "=r"(r) : "r"(x)); return r; }
EMU_INL u64 brev64(u64 x) { u64 r; __asm__("rbit %0, %1" : "=r"(r) : "r"(x)); return r; }
EMU_INL u32 clz32(u32 x) { return x ? __builtin_clz(x) : 32; }
EMU_INL u32 clz64(u64 x) { return x ? __builtin_clzll(x) : 64; }
EMU_INL u32 bfind_u32(u32 x) { return x ? 31 - __builtin_clz(x) : 0xffffffffu; }
EMU_INL u32 bfind_u64(u64 x) { return x ? 63 - __builtin_clzll(x) : 0xffffffffu; }
EMU_INL u32 bfind_sa_u32(u32 x) { return x ? __builtin_clz(x) : 0xffffffffu; }
EMU_INL u32 bfind_sa_u64(u64 x) { return x ? __builtin_clzll(x) : 0xffffffffu; }
EMU_INL u32 bfe_u32(u32 a, u32 p, u32 l) { p &= 255; l &= 255; u32 v = p > 31 ? 0 : a >> p; return l > 31 ? v : v & ((1u << l) - 1); }
EMU_INL u32 bfe_s32(s32 a, u32 p, u32 l) {
    p &= 255; l &= 255; if (l == 0) return 0;
    u32 msb = p + l - 1 < 31 ? p + l - 1 : 31; u32 sb = ((u32)a >> msb) & 1, d = 0;
    for (u32 i = 0; i < 32; i++) d |= ((i < l && p + i <= 31) ? (((u32)a >> (p + i)) & 1) : sb) << i;
    return d;
}
EMU_INL u64 bfe_u64(u64 a, u32 p, u32 l) { p &= 255; l &= 255; u64 v = p > 63 ? 0 : a >> p; return l > 63 ? v : v & ((1ull << l) - 1); }
EMU_INL u32 bfi32(u32 a, u32 b, u32 p, u32 l) {
    p &= 255; l &= 255; if (p > 31 || l == 0) return b;
    u32 m = l > 31 ? 0xffffffffu : (1u << l) - 1; return (b & ~(m << p)) | ((a & m) << p);
}
EMU_INL u64 bfi64(u64 a, u64 b, u32 p, u32 l) {
    p &= 255; l &= 255; if (p > 63 || l == 0) return b;
    u64 m = l > 63 ? ~0ull : (1ull << l) - 1; return (b & ~(m << p)) | ((a & m) << p);
}
template <class T> EMU_INL T sad(T a, T b, T c) { return (T)(c + (a < b ? (T)(b - a) : (T)(a - b))); }
EMU_INL u32 bmsk(u32 a, u32 b, int clamp) { a = clamp ? (a > 32 ? 32 : a) : a & 31; b = clamp ? (b > 32 ? 32 : b) : b & 31; return shl32(b > 31 ? ~0u : (1u << b) - 1, a); }
EMU_INL u32 szext(u32 a, u32 b, int clamp, int sg) { b = clamp ? (b > 32 ? 32 : b) : b & 31; if (b == 0) return 0; if (b == 32) return a; return sg ? (u32)((s32)(a << (32 - b)) >> (32 - b)) : a & ((1u << b) - 1); }
EMU_INL u32 fns32(u32 mask, u32 base, s32 off) {
    u32 temp = mask;
    if (off == 0) { return (temp >> (base & 31)) & 1 ? base : 0xffffffffu; }
    if (off > 0) { for (u32 i = base; i < 32; i++) if ((temp >> i) & 1 && --off == 0) return i; }
    else { for (s32 i = (s32)base; i >= 0; i--) if ((temp >> i) & 1 && ++off == 0) return (u32)i; }
    return 0xffffffffu;
}
EMU_INL u32 prmt(u32 a, u32 b, u32 c) {
    u64 s = (u64)b << 32 | a; u32 d = 0;
    for (int i = 0; i < 4; i++) {
        u32 n = (c >> (4 * i)) & 15; u8 v = (u8)(s >> (8 * (n & 7)));
        if (n & 8) v = (v & 0x80) ? 0xff : 0; d |= (u32)v << (8 * i);
    }
    return d;
}
EMU_INL u32 lop3(u32 a, u32 b, u32 c, u32 lut) {
    u32 r = 0;
    if (lut & 0x01) r |= ~a & ~b & ~c; if (lut & 0x02) r |= ~a & ~b & c;
    if (lut & 0x04) r |= ~a & b & ~c;  if (lut & 0x08) r |= ~a & b & c;
    if (lut & 0x10) r |= a & ~b & ~c;  if (lut & 0x20) r |= a & ~b & c;
    if (lut & 0x40) r |= a & b & ~c;   if (lut & 0x80) r |= a & b & c;
    return r;
}
template <class A, class B> EMU_INL u32 dp4a(u32 a, u32 b, u32 c) {
    s32 r = 0; for (int i = 0; i < 4; i++) r += (s32)(A)(a >> (8 * i)) * (s32)(B)(b >> (8 * i)); return c + (u32)r;
}
template <class T> EMU_INL T idiv(T a, T b) { return b == 0 ? (T)-1 : ((T)-1 < 0 && b == (T)-1) ? (T)(0 - a) : (T)(a / b); }
template <class T> EMU_INL T irem(T a, T b) { return b == 0 ? a : ((T)-1 < 0 && b == (T)-1) ? (T)0 : (T)(a % b); }
EMU_INL u64 mulhi_u64(u64 a, u64 b) { return (u64)(((unsigned __int128)a * b) >> 64); }
EMU_INL s64 mulhi_s64(s64 a, s64 b) { return (s64)(((__int128)a * b) >> 64); }

// ---- floating point ------------------------------------------------------------------------------------------------
EMU_INL u64 fpcr_get() { u64 r; __asm__ volatile("mrs %0, fpcr" : "=r"(r)); return r; }
EMU_INL void fpcr_set(u64 r) { __asm__ volatile("msr fpcr, %0" :: "r"(r)); }
// directed rounding: 1 = +inf, 2 = -inf, 3 = zero (FPCR.RMode encoding)
#define EMU_ROUNDED(T, expr_asm, mode, a, b)                                                                              \
    ({ T r_; u64 o_ = fpcr_get(); fpcr_set((o_ & ~(3ull << 22)) | ((u64)(mode) << 22));                                    \
       __asm__ volatile(expr_asm : "=w"(r_) : "w"(a), "w"(b)); fpcr_set(o_); r_; })
EMU_INL f32 addf_r(f32 a, f32 b, int m) { return EMU_ROUNDED(f32, "fadd %s0, %s1, %s2", m, a, b); }
EMU_INL f32 mulf_r(f32 a, f32 b, int m) { return EMU_ROUNDED(f32, "fmul %s0, %s1, %s2", m, a, b); }
EMU_INL f32 fmaf_r(f32 a, f32 b, f32 c, int m) {
    f32 r; u64 o = fpcr_get(); fpcr_set((o & ~(3ull << 22)) | ((u64)m << 22));
    __asm__ volatile("fmadd %s0, %s1, %s2, %s3" : "=w"(r) : "w"(a), "w"(b), "w"(c)); fpcr_set(o); return r;
}
EMU_INL f64 addd_r(f64 a, f64 b, int m) { return EMU_ROUNDED(f64, "fadd %d0, %d1, %d2", m, a, b); }
EMU_INL f64 muld_r(f64 a, f64 b, int m) { return EMU_ROUNDED(f64, "fmul %d0, %d1, %d2", m, a, b); }
EMU_INL f32 satf(f32 x) { return x > 0.0f ? (x < 1.0f ? x : 1.0f) : 0.0f; }
EMU_INL f64 satd(f64 x) { return x > 0.0 ? (x < 1.0 ? x : 1.0) : 0.0; }
EMU_INL f32 rintf_(f32 x)  { f32 r; __asm__("frintn %s0, %s1" : "=w"(r) : "w"(x)); return r; }
EMU_INL f32 rcpf(f32 x) { return 1.0f / x; }
EMU_INL f64 rcp_approx_d(f64 x) { return D(L(1.0 / D(L(x) & 0xffffffff00000000ul)) & 0xffffffff00000000ul); }
EMU_INL f64 rsqrt_approx_d(f64 x) { return D(L(1.0 / __builtin_sqrt(D(L(x) & 0xffffffff00000000ul))) & 0xffffffff00000000ul); }

// float -> int: saturating like FCVT*. NaN gives 0 only for f32 -> 32 bits and below, everything else gives 1 << (bits - 1).
#define EMU_F2I(NAME, INS, DT, DR, ST, SR) EMU_INL DT NAME(ST x) { DT r; __asm__(INS " %" DR "0, %" SR "1" : "=r"(r) : "w"(x)); \
    return (sizeof(ST) == 8 || sizeof(DT) == 8) && EMU_UNLIKELY(x != x) ? (DT)(1ull << (8 * sizeof(DT) - 1)) : r; }
EMU_F2I(f2i_rni_s32, "fcvtns", s32, "w", f32, "s") EMU_F2I(f2i_rzi_s32, "fcvtzs", s32, "w", f32, "s")
EMU_F2I(f2i_rmi_s32, "fcvtms", s32, "w", f32, "s") EMU_F2I(f2i_rpi_s32, "fcvtps", s32, "w", f32, "s")
EMU_F2I(f2i_rni_u32, "fcvtnu", u32, "w", f32, "s") EMU_F2I(f2i_rzi_u32, "fcvtzu", u32, "w", f32, "s")
EMU_F2I(f2i_rmi_u32, "fcvtmu", u32, "w", f32, "s") EMU_F2I(f2i_rpi_u32, "fcvtpu", u32, "w", f32, "s")
EMU_F2I(f2i_rni_s64, "fcvtns", s64, "x", f32, "s") EMU_F2I(f2i_rzi_s64, "fcvtzs", s64, "x", f32, "s")
EMU_F2I(f2i_rmi_s64, "fcvtms", s64, "x", f32, "s") EMU_F2I(f2i_rpi_s64, "fcvtps", s64, "x", f32, "s")
EMU_F2I(f2i_rni_u64, "fcvtnu", u64, "x", f32, "s") EMU_F2I(f2i_rzi_u64, "fcvtzu", u64, "x", f32, "s")
EMU_F2I(f2i_rmi_u64, "fcvtmu", u64, "x", f32, "s") EMU_F2I(f2i_rpi_u64, "fcvtpu", u64, "x", f32, "s")
EMU_F2I(d2i_rni_s32, "fcvtns", s32, "w", f64, "d") EMU_F2I(d2i_rzi_s32, "fcvtzs", s32, "w", f64, "d")
EMU_F2I(d2i_rmi_s32, "fcvtms", s32, "w", f64, "d") EMU_F2I(d2i_rpi_s32, "fcvtps", s32, "w", f64, "d")
EMU_F2I(d2i_rni_u32, "fcvtnu", u32, "w", f64, "d") EMU_F2I(d2i_rzi_u32, "fcvtzu", u32, "w", f64, "d")
EMU_F2I(d2i_rmi_u32, "fcvtmu", u32, "w", f64, "d") EMU_F2I(d2i_rpi_u32, "fcvtpu", u32, "w", f64, "d")
EMU_F2I(d2i_rni_s64, "fcvtns", s64, "x", f64, "d") EMU_F2I(d2i_rzi_s64, "fcvtzs", s64, "x", f64, "d")
EMU_F2I(d2i_rmi_s64, "fcvtms", s64, "x", f64, "d") EMU_F2I(d2i_rpi_s64, "fcvtps", s64, "x", f64, "d")
EMU_F2I(d2i_rni_u64, "fcvtnu", u64, "x", f64, "d") EMU_F2I(d2i_rzi_u64, "fcvtzu", u64, "x", f64, "d")
EMU_F2I(d2i_rmi_u64, "fcvtmu", u64, "x", f64, "d") EMU_F2I(d2i_rpi_u64, "fcvtpu", u64, "x", f64, "d")
template <class D_, class S_> EMU_INL D_ clampi(S_ v) {
    constexpr s64 lo = (D_)-1 < 0 ? -(1ll << (8 * sizeof(D_) - 1)) : 0;
    constexpr s64 hi = (D_)-1 < 0 ? (1ll << (8 * sizeof(D_) - 1)) - 1 : (s64)((1ull << (8 * sizeof(D_))) - 1);
    return (s64)v < lo ? (D_)lo : (s64)v > hi ? (D_)hi : (D_)v;
}
template <class D_> EMU_INL D_ d2i_small(f64 x, s32 r) { return x != x ? (D_)(1u << (8 * sizeof(D_) - 1)) : clampi<D_, s32>(r); }
#define EMU_FRINT(NAME, INS) EMU_INL f32 NAME(f32 x) { f32 r; __asm__(INS " %s0, %s1" : "=w"(r) : "w"(x)); return r; } \
                             EMU_INL f64 NAME(f64 x) { f64 r; __asm__(INS " %d0, %d1" : "=w"(r) : "w"(x)); return r; }
EMU_FRINT(frint_rni, "frintn") EMU_FRINT(frint_rzi, "frintz") EMU_FRINT(frint_rmi, "frintm") EMU_FRINT(frint_rpi, "frintp")

// f16 / bf16 / tf32 conversions, done on the integer representation so FPCR never matters
EMU_INL f32 h2f(u16 h) {
    u32 s = (u32)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 0x3ff;
    if (e == 31) return F(s | 0x7f800000u | m << 13);
    if (e) return F(s | (e + 112) << 23 | m << 13);
    if (!m) return F(s);
    int k = __builtin_clz(m) - 21; m = (m << k) & 0x3ff;      // subnormal half is a normal float
    return F(s | (u32)(113 - k) << 23 | m << 13);
}
EMU_INL f32 b2f(u16 b) { return F((u32)b << 16); }
EMU_INL f64 b2d(u16 b) {                                          // exact also for subnormals when FPCR.FZ is set
    if ((b & 0x7f80) == 0) { f64 v = (f64)(b & 0x7f) * 0x1p-133; return (b & 0x8000) ? -v : v; }
    return (f64)b2f(b);
}
EMU_INL u16 f2b(f32 x) {                                          // bf16, round to nearest even
    u32 u = U(x); if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fff;
    u32 r = u + 0x7fffu + ((u >> 16) & 1u); return (u16)(r >> 16);
}
EMU_INL u16 f2b_rz(f32 x) { u32 u = U(x); if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fff; return (u16)(u >> 16); }
EMU_INL u16 f2h(f32 x) {                                          // f16, round to nearest even
    u32 u = U(x), s = (u >> 16) & 0x8000, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return 0x7fff;
    if (a >= 0x477ff000u) return (u16)(s | 0x7c00);                // >= 65520 rounds to infinity
    if (a >= 0x38800000u) { u32 r = a + 0xfffu + ((a >> 13) & 1u); return (u16)(s | ((r - 0x38000000u) >> 13)); }
    if (a < 0x33000000u) return (u16)s;                            // < 2^-25
    u32 e = a >> 23, m = (a & 0x7fffffu) | 0x800000u, sh = 126 - e; // 14..24
    u32 q = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
    q += rem > half || (rem == half && (q & 1)); return (u16)(s | q);
}
EMU_INL u16 f2h_rz(f32 x) {
    u32 u = U(x), s = (u >> 16) & 0x8000, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return 0x7fff;
    if (a == 0x7f800000u) return (u16)(s | 0x7c00);
    if (a >= 0x47800000u) return (u16)(s | 0x7bff);
    if (a >= 0x38800000u) return (u16)(s | ((a - 0x38000000u) >> 13));
    if (a < 0x33800000u) return (u16)s;
    u32 e = a >> 23, m = (a & 0x7fffffu) | 0x800000u; return (u16)(s | (m >> (126 - e)));
}
EMU_INL u16 satfin_b(u16 v) { return (v & 0x7fff) == 0x7f80 ? (u16)((v & 0x8000) | 0x7f7f) : v; }
EMU_INL u16 satfin_h(u16 v) { return (v & 0x7fff) == 0x7c00 ? (u16)((v & 0x8000) | 0x7bff) : v; }
EMU_INL u32 f2tf32_rna(f32 x) {                                   // 10 explicit mantissa bits, ties away from zero
    u32 u = U(x); if ((u & 0x7fffffffu) >= 0x7f800000u) return u & 0xffffe000u;
    return (u + 0x1000u) & 0xffffe000u;
}
EMU_INL u32 pk(u16 hi, u16 lo) { return (u32)hi << 16 | lo; }
// 8-bit / 4-bit minifloats
EMU_INL f32 e4m3_f(u8 v) {
    u32 e = (v >> 3) & 15, m = v & 7; f32 r;
    if ((v & 0x7f) == 0x7f) return F(0x7fffffffu);
    r = e ? F((e + 120) << 23 | m << 20) : (f32)m * 0x1p-9f; return (v & 0x80) ? -r : r;
}
EMU_INL f32 e5m2_f(u8 v) { return h2f((u16)((u16)v << 8)); }
EMU_INL f32 e2m1_f(u32 v) { static const f32 T[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f}; f32 r = T[v & 7]; return (v & 8) ? -r : r; }
// generic satfinite encoder: E exponent bits, M mantissa bits, bias; `maxn` largest finite magnitude
u32 emu_enc_mini(f32 x, int M, int bias, f32 maxn, u32 nan_code, u32 sign_bit, int rz);
EMU_INL u8 f2e4m3(f32 x, int rz) { return (u8)emu_enc_mini(x, 3, 7, 448.0f, 0x7f, 0x80, rz); }
EMU_INL u8 f2e5m2(f32 x, int rz) { return (u8)emu_enc_mini(x, 2, 15, 57344.0f, 0x7e, 0x80, rz); }
EMU_INL u8 f2e2m1(f32 x, int rz) { return (u8)emu_enc_mini(x, 1, 1, 6.0f, 0x7, 0x8, rz); }
EMU_INL f32 ue8m0_f(u8 e) { return e == 255 ? F(0x7fffffffu) : e == 0 ? 0x1p-127f : F((u32)e << 23); }

// bf16 / f16 packed arithmetic: exact in f64 with round-to-odd, then one rounding to the target
EMU_INL f64 to_odd(f64 p, f64 c) {
    f64 s = p + c; f64 bb = s - p; f64 err = (p - (s - bb)) + (c - bb);
    if (err != 0.0 && !(L(s) & 1)) { bool up = (err > 0) == (s > 0); s = D(L(s) + (up ? 1 : -1)); }
    return s;
}
u16 emu_d2b(f64 x); u16 emu_d2h(f64 x);
EMU_INL u32 fma_bf16x2(u32 a, u32 b, u32 c) {
    u16 lo = emu_d2b(to_odd(b2d((u16)a) * b2d((u16)b), b2d((u16)c)));
    u16 hi = emu_d2b(to_odd(b2d((u16)(a >> 16)) * b2d((u16)(b >> 16)), b2d((u16)(c >> 16)))); return pk(hi, lo);
}
EMU_INL u32 add_bf16x2(u32 a, u32 b) { return pk(emu_d2b(to_odd(b2d((u16)(a >> 16)), b2d((u16)(b >> 16)))), emu_d2b(to_odd(b2d((u16)a), b2d((u16)b)))); }
EMU_INL u32 mul_bf16x2(u32 a, u32 b) { return pk(emu_d2b(b2d((u16)(a >> 16)) * b2d((u16)(b >> 16))), emu_d2b(b2d((u16)a) * b2d((u16)b))); }
EMU_INL u32 fma_f16x2(u32 a, u32 b, u32 c) {
    u16 lo = emu_d2h(to_odd((f64)h2f((u16)a) * h2f((u16)b), h2f((u16)c)));
    u16 hi = emu_d2h(to_odd((f64)h2f((u16)(a >> 16)) * h2f((u16)(b >> 16)), h2f((u16)(c >> 16)))); return pk(hi, lo);
}
EMU_INL u32 add_f16x2(u32 a, u32 b) { return pk(emu_d2h((f64)h2f((u16)(a >> 16)) + h2f((u16)(b >> 16))), emu_d2h((f64)h2f((u16)a) + h2f((u16)b))); }
EMU_INL u32 mul_f16x2(u32 a, u32 b) { return pk(emu_d2h((f64)h2f((u16)(a >> 16)) * h2f((u16)(b >> 16))), emu_d2h((f64)h2f((u16)a) * h2f((u16)b))); }
#define NEG2 0x80008000u

// ---- warp-level operations: operand slots ------------------------------------------------------------------------------
struct SlotShfl  { u32 a, b, c; u32 d; u32 p; };                   // aux: mode 0 up, 1 down, 2 bfly, 3 idx
struct SlotVote  { u32 p; u32 d; };                                // aux: 0 ballot, 1 any, 2 all, 3 uni
struct SlotMatch { u64 a; u32 d; u32 p; };                         // aux: 0 any, 1 all
struct SlotLdm   { u64 addr; u32 d[4]; };
struct SlotMma   { u32 a[4]; u32 b[2]; u32 c[4]; u32 sa, sb; u32 d[4]; };
struct AuxLdm    { u8 num, trans, b8_16x16, pad; };
enum { MT_F16 = 0, MT_BF16, MT_TF32, MT_E4M3, MT_E5M2, MT_E2M1P, MT_E3M2, MT_E2M3, MT_E2M1X2 };
struct AuxMma    { u8 k; u8 at, bt; u8 scaled; u8 ba, ta, bb, tb; u8 sat; u8 us; };

EMU_INL void emu_backedge(Thr* t) { if (EMU_UNLIKELY(t->polled)) emu_spin(t); }

#ifndef EMU_POISON32
#define EMU_POISON32 0xBADDCAFEu
#endif
