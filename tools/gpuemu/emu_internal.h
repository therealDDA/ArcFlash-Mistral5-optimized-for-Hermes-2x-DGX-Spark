// gpuemu internals shared between the core (fibers, grids, checkers) and the fake CUDA runtime.
#pragma once
#include "emu_rt.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace emu {

struct Options {
    int workers = 0;                 // EMU_WORKERS      worker threads (0: one per CPU)
    int serial = 0;                  // EMU_SERIAL       one worker, CTAs in ascending order
    int cta_order = 0;               // EMU_CTA_ORDER    fwd | rev | rand
    int thr_order = 0;               // EMU_THREAD_ORDER fwd | rev | rand
    int streams = 0;                 // EMU_STREAMS      eager | async | lazy | rand
    unsigned long long seed = 1;     // EMU_SEED
    int hw_residency = 1;            // EMU_RESIDENCY    hw | <n>: CTAs that may be resident at the same time
    int max_resident = 0;
    int fatal = 1;                   // EMU_ON_ERROR     abort | continue
    int warn_uninit = 1;             // EMU_UNINIT       warn | error | off   (shared memory)
    int poison = 1;                  // EMU_POISON       0/1 fill new device and shared memory with junk
    int track_init = 0;              // EMU_TRACK_INIT   report reads of never written device memory
    int race = 0;                    // EMU_RACE         races in shared and global memory, missing fences: 1 warn, 2 error
    int fair = 0;                    // EMU_WARPS        run | fair: a warp runs until it blocks | until its next warp level operation
    int verbose = 0;                 // EMU_VERBOSE      1 kernels, 2 jit commands
    int profile = 0;                 // EMU_PROFILE      per kernel host time summary at exit
    int hang_sec = 120;              // EMU_HANG_SEC     abort when nothing progresses for that long
    int devices = 1;                 // EMU_DEVICES      number of visible devices
    int jit_jobs = 4;                // EMU_JIT_JOBS     parallel compiles when a manifest is prewarmed
    int lockstep = 2;                // EMU_LOCKSTEP     off | cp | full: where lanes of a warp wait for each other as SIMT hardware does
    int ats = 0;                     // EMU_ATS          allow kernels to touch plain host memory
    int fadd_exact = 0;              // EMU_FADD         round | exact: sums of atomicAdd(float) do not depend on the order of the adds
    int order = 0;                   // EMU_ORDER        find conflicting work on streams without an order (emu_order.cpp)
    std::string home, cache, manifest, cxxflags, one_by_one;
};
extern Options& opt;

struct Module;
struct Kernel {
    std::string name, short_name, unit, hash, demangled;
    Module* mod = nullptr;
    const EmuKernelInfo* info = nullptr;
    std::vector<std::string> map;        // PTX text per instruction index (loaded lazily)
    std::vector<std::string> srcloc;
    std::mutex mu;
    std::atomic<u64> launches{0}, ns{0};
    size_t max_dyn = 0;                  // cudaFuncSetAttribute(MaxDynamicSharedMemorySize)
    void load();                         // translate + compile if needed, then dlopen
};
struct Module {
    std::string decls;
    std::map<std::string, Kernel*> kernels;      // by mangled device name
    std::map<std::string, u8*> vars;             // module scope variables living in device memory
    std::map<std::string, std::pair<const void*, size_t>> hostvars;
};

struct Dim { u32 x, y, z; u64 n() const { return (u64)x * y * z; } };

// EMU_FADD=exact: the running sums of one launch in twice double precision, one page per 4 KiB of device memory
struct SumPage { std::atomic_flag busy = ATOMIC_FLAG_INIT; double hi[1024]{}, lo[1024]{}; };
struct SumTable { u64 id; struct { std::mutex mu; std::unordered_map<u64, std::unique_ptr<SumPage>> page; } part[16]; };

struct Grid {
    Kernel* k = nullptr;
    std::vector<u8> params;
    Dim g{}, b{};
    u32 dynshared = 0;
    int device = 0;
    u64 ncta = 0, started = 0, done = 0;
    u32 cap = 0, resident = 0;
    std::vector<u32> order;
    std::function<void()> on_done;               // called without locks held
    struct Foot* foot = nullptr;                 // EMU_ORDER: where the accesses are recorded
    u32 race_id = 0;                             // EMU_RACE: number of this launch in the global shadow, 0 if not checked
    std::shared_ptr<SumTable> sums;              // EMU_FADD=exact
    u64 t0 = 0, nic0 = 0;                        // nic0: writes that had arrived from other ranks before the start
};

// core
void core_init();
void grid_submit(std::shared_ptr<Grid> g);
void grid_run(std::shared_ptr<Grid> g);           // submit and wait
std::string describe_kernel(const Kernel* k);
[[noreturn]] void die(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void report(int fatal_kind, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
u64 now_ns();
u64 rnd(u64& s);

// memory
void* dev_alloc(size_t n, bool poison, const char* what);
void race_nic_store(const void* p, size_t n, u32 qp);      // EMU_RACE: a write arrives from another rank
void dev_free(void* p);
bool dev_range_ok(const void* p, size_t n);        // completely inside one live allocation
bool in_arena(const void* p);
void mark_init(const void* p, size_t n);
size_t dev_bytes_live();
std::string describe_addr(u64 a);

// kernels / modules
void* module_register(const void* fatbin_wrapper);
Kernel* kernel_by_host(const void* host_fun);
bool is_kernel(const void* p);
void kernel_register(void* mod, const void* host_fun, const char* dev_name);
u8* module_var(Module* m, const EmuGVar& v);

extern std::atomic<u64> n_errors, n_warnings, activity;
void set_conditional(u64 handle, u32 v);

// EMU_ORDER (emu_order.cpp)
struct Foot; struct OrderOp;
Foot* foot_current(); void foot_set_current(Foot*); Foot* foot_of(const std::shared_ptr<OrderOp>&);
void foot_note(const void* p, size_t n, bool store);              // access of the host function that runs on this thread
std::shared_ptr<OrderOp> order_submit(int dev, int sid, int& vid, const std::string& what, bool is_wait, const std::vector<std::shared_ptr<OrderOp>>& deps);
void order_host_wait(const std::shared_ptr<OrderOp>&);
void order_done(const std::shared_ptr<OrderOp>&);
void order_never_recorded(const char* what);
void order_name_mem(const void* p, size_t n, const char* name); void order_name_stream(int& vid, const char* name); void order_mark(const char* text);
void order_summary();
}  // namespace emu
