// Fake libnccl.so.2 for the emulator: the seven entry points src/tp_comm.cpp loads, over a POSIX shared memory segment, so
// the ranks can be processes on one machine or threads of one process. The library needs libgpuemu.so next to it. Every
// operation runs in stream order through emu::submit_host_op and is recorded as a host node while a stream is captured.
#include "emu_cuda.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

using namespace emu;

namespace {
constexpr int MAX_RANKS = 8; constexpr size_t CHUNK = 1 << 20;
struct Shared { std::atomic<u32> joined; u32 pad; alignas(64) std::atomic<u64> step[MAX_RANKS]; };
struct Comm { Shared* s; u8* data; size_t bytes; int world, rank; u64 step = 0; std::mutex mu; };
struct UniqueId { char name[128]; };
enum { OK = 0, INVALID = 3, SYSTEM = 2 };
size_t type_size(int t) { switch (t) { case 0: case 1: return 1; case 6: case 9: return 2; case 2: case 3: case 7: return 4; case 4: case 5: case 8: return 8; default: return 0; } }

template <class F> void wait_for(const char* what, F ok) {
    const u64 t0 = now_ns(), limit = 10ull * (u64)opt.hang_sec * 1000000000ull;
    for (int i = 0; !ok(); i++) { if (i < 64) std::this_thread::yield(); else std::this_thread::sleep_for(std::chrono::microseconds(50)); if (now_ns() - t0 > limit) die("NCCL: %s waits for a peer that never arrives", what); }
}
void barrier(Comm* c, const char* what) { u64 n = ++c->step; c->s->step[c->rank].store(n, std::memory_order_release); for (int r = 0; r < c->world; r++) wait_for(what, [&] { return c->s->step[r].load(std::memory_order_acquire) >= n; }); }
float bf(u16 v) { u32 u = (u32)v << 16; float f; memcpy(&f, &u, 4); return f; }
u16 to_bf(float f) { u32 u; memcpy(&u, &f, 4); if ((u & 0x7fffffff) > 0x7f800000) return 0x7fff; u += 0x7fff + ((u >> 16) & 1); return (u16)(u >> 16); }
template <class T> void add(void* d, const void* s, size_t n) { for (size_t i = 0; i < n; i++) ((T*)d)[i] += ((const T*)s)[i]; }

enum Kind { ALLREDUCE, BROADCAST, ALLGATHER };
void run(Comm* c, Kind k, const u8* in, u8* out, size_t bytes, int type, int root) {
    std::lock_guard<std::mutex> l(c->mu); const char* what = k == ALLREDUCE ? "ncclAllReduce" : k == BROADCAST ? "ncclBroadcast" : "ncclAllGather";
    const size_t out_bytes = k == ALLGATHER ? bytes * c->world : bytes;
    if (!check_span(in, bytes, what) || !check_span(out, out_bytes, what)) return;
    for (size_t o = 0; o < bytes; o += CHUNK) {
        size_t n = std::min(CHUNK, bytes - o); auto area = [&](int r) { return c->data + (size_t)r * CHUNK; };
        if (k != BROADCAST || c->rank == root) memcpy(area(c->rank), in + o, n);
        barrier(c, what); activity++;
        if (k == ALLGATHER) { for (int r = 0; r < c->world; r++) memcpy(out + (size_t)r * bytes + o, area(r), n); }
        else if (k == BROADCAST) memcpy(out + o, area(root), n);
        else if (type == 9) { auto* d = (u16*)(out + o); for (size_t i = 0; i < n / 2; i++) { float s = 0; for (int r = 0; r < c->world; r++) s += bf(((u16*)area(r))[i]); d[i] = to_bf(s); } }
        else { memcpy(out + o, area(0), n); for (int r = 1; r < c->world; r++) { if (type == 7) add<float>(out + o, area(r), n / 4); else add<int>(out + o, area(r), n / 4); } }
        barrier(c, what);
    }
    mark_init(out, out_bytes);
}
int submit(Comm* c, Kind k, const void* in, void* out, size_t count, int type, int root, cudaStream_t s, const char* what) {
    const size_t sz = type_size(type); if (!c || !sz || (k == ALLREDUCE && type != 9 && type != 7 && type != 2)) return INVALID;
    if (count) submit_host_op(s, [=] { run(c, k, (const u8*)in, (u8*)out, count * sz, type, root); }, what);
    return OK;
}
}  // namespace

extern "C" {
int ncclGetUniqueId(UniqueId* id) { static std::atomic<u32> n{0}; memset(id, 0, sizeof *id); snprintf(id->name, sizeof id->name, "/gpuemu-nccl-%d-%u-%llx", (int)getpid(), n++, (unsigned long long)now_ns()); return OK; }
int ncclCommInitRank(void** out, int world, UniqueId id, int rank) {
    core_init(); if (world < 1 || world > MAX_RANKS || rank < 0 || rank >= world) return INVALID;
    const size_t head = 4096, bytes = head + (size_t)world * CHUNK; int fd = shm_open(id.name, O_CREAT | O_RDWR, 0600); if (fd < 0) return SYSTEM;
    if (ftruncate(fd, (off_t)bytes)) { close(fd); return SYSTEM; }        // all ranks set the same size, new pages read as zero
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); close(fd); if (p == MAP_FAILED) return SYSTEM;
    auto* c = new Comm(); c->s = (Shared*)p; c->data = (u8*)p + head; c->bytes = bytes; c->world = world; c->rank = rank;
    c->s->joined++; wait_for("ncclCommInitRank", [&] { return c->s->joined.load() >= (u32)world; }); shm_unlink(id.name);
    *out = c; return OK;
}
int ncclCommDestroy(void* p) { auto* c = (Comm*)p; if (c) { munmap(c->s, c->bytes); delete c; } return OK; }
int ncclAllReduce(const void* in, void* out, size_t n, int type, int op, void* c, cudaStream_t s) { return op != 0 ? INVALID : submit((Comm*)c, ALLREDUCE, in, out, n, type, 0, s, "ncclAllReduce"); }
int ncclBroadcast(const void* in, void* out, size_t n, int type, int root, void* c, cudaStream_t s) { return submit((Comm*)c, BROADCAST, in, out, n, type, root, s, "ncclBroadcast"); }
int ncclAllGather(const void* in, void* out, size_t n, int type, void* c, cudaStream_t s) { return submit((Comm*)c, ALLGATHER, in, out, n, type, 0, s, "ncclAllGather"); }
const char* ncclGetErrorString(int r) { return r == OK ? "no error" : r == INVALID ? "invalid argument" : "system error"; }
}
