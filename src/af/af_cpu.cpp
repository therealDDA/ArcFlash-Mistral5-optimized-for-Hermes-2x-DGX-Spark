#include "af_cpu.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <link.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

extern "C" char __executable_start, etext;               // defined by the linker: start and end of the code of this program

namespace nc {
namespace {

struct LockSum {
    size_t bytes  = 0;
    int    failed = 0;

    void lock(uintptr_t lo, uintptr_t hi) {
        const uintptr_t pg = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
        lo &= ~(pg - 1);
        hi = (hi + pg - 1) & ~(pg - 1);
        if (hi <= lo) return;
        if (mlock(reinterpret_cast<const void*>(lo), hi - lo) == 0) bytes += hi - lo;
        else ++failed;
    }
};

int lock_object(dl_phdr_info* info, size_t, void* arg) {
    static const char* const libs[] = {"libibverbs", "libmlx5", "libc.so", "libpthread", "ld-linux"};
    const char* name = info->dlpi_name != nullptr ? info->dlpi_name : "";
    const bool self = (*name == '\0');                   // the program itself (the vdso has a name)
    bool hot = self;
    for (const char* l : libs) hot = hot || std::strstr(name, l) != nullptr;
    if (!hot) return 0;
    LockSum* sum = static_cast<LockSum*>(arg);
    // The code segment of the engine also carries 20 MB of GPU binaries behind its code. Those stay unlocked.
    if (self) sum->lock(reinterpret_cast<uintptr_t>(&__executable_start), reinterpret_cast<uintptr_t>(&etext));
    for (int i = 0; i < info->dlpi_phnum; ++i) {
        const auto& ph = info->dlpi_phdr[i];
        if (ph.p_type != PT_LOAD || (ph.p_flags & (self ? PF_W : PF_X | PF_W)) == 0) continue;
        const uintptr_t lo = info->dlpi_addr + ph.p_vaddr;
        sum->lock(lo, lo + ph.p_memsz);
    }
    return 0;
}

long read_long(const std::string& path) {
    long v = -1;
    if (FILE* f = std::fopen(path.c_str(), "r")) {
        if (std::fscanf(f, "%ld", &v) != 1) v = -1;
        std::fclose(f);
    }
    return v;
}

} // namespace

int af_proxy_cpu() {
    const char* e = std::getenv("NC_RDMA_PROXY_CPU");
    return e != nullptr ? std::atoi(e) : 5;
}

bool af_cpu_fence(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (cpu < 0 || cpu >= CPU_SETSIZE || sched_getaffinity(0, sizeof(set), &set) != 0) return false;
    if (!CPU_ISSET(cpu, &set) || CPU_COUNT(&set) < 2) return false;
    CPU_CLR(cpu, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
}

std::string af_describe_cpu(int cpu) {
    if (cpu < 0) return "any CPU (not pinned)";
    const std::string base = "/sys/devices/system/cpu/cpu";
    const long cap = read_long(base + std::to_string(cpu) + "/cpu_capacity");
    std::string s = "CPU " + std::to_string(cpu);
    if (cap <= 0) return s;
    long best = cap;
    const long n = sysconf(_SC_NPROCESSORS_CONF);
    for (long i = 0; i < n; ++i) best = std::max(best, read_long(base + std::to_string(i) + "/cpu_capacity"));
    return s + " (capacity " + std::to_string(cap) + " of " + std::to_string(best) + ")";
}

size_t af_lock_hot_pages(const std::vector<std::pair<const void*, size_t>>& extra, int* failed) {
    LockSum sum;
    dl_iterate_phdr(lock_object, &sum);

    pthread_attr_t attr;
    if (pthread_getattr_np(pthread_self(), &attr) == 0) {
        void*  lo   = nullptr;
        size_t size = 0;
        if (pthread_attr_getstack(&attr, &lo, &size) == 0) {
            const uintptr_t here   = reinterpret_cast<uintptr_t>(&sum);
            const uintptr_t bottom = reinterpret_cast<uintptr_t>(lo);
            const uintptr_t from   = here - bottom > (256u << 10) + 65536u ? here - (256u << 10) : here;
            sum.lock(from, bottom + size);
        }
        pthread_attr_destroy(&attr);
    }
    for (const auto& e : extra) {
        const uintptr_t lo = reinterpret_cast<uintptr_t>(e.first);
        sum.lock(lo, lo + e.second);
    }
    if (failed != nullptr) *failed = sum.failed;
    return sum.bytes;
}

} // namespace nc
