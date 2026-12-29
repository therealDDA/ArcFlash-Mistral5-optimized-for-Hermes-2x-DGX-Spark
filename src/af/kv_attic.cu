// One contiguous KV virtual address range. No dependency on a real driver
// for CPU builds or when the loan is off. Use the current CUDA context.
#include "af_attic_detail.h"

#include <cuda.h>
#include <dlfcn.h>

namespace nc::attic {
namespace {

struct Driver {
    using Word = unsigned long long;
    void* handle = nullptr;
    CUmemAllocationProp prop{};
#define AF_ATTIC_SYMS(X) \
    X(cuCtxGetDevice) X(cuMemGetAllocationGranularity) X(cuMemImportFromShareableHandle) \
    X(cuMemAddressReserve) X(cuMemMap) X(cuMemRelease) X(cuMemCreate) X(cuMemSetAccess) \
    X(cuMemcpyHtoD_v2) X(cuMemcpyDtoH_v2) X(cuMemUnmap) X(cuMemAddressFree)
#define AF_ATTIC_DECL(sym) decltype(&sym) fn_##sym = nullptr;
    AF_ATTIC_SYMS(AF_ATTIC_DECL)
#undef AF_ATTIC_DECL

    ~Driver() { if (handle) dlclose(handle); }
    static bool check(CUresult r, const char* step) {
        if (r == CUDA_SUCCESS) return true;
        std::fprintf(stderr, "[af-attic] CUDA error %d at %s\n", int(r), step);
        return false;
    }
    bool init() {
        handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!handle) return false;
#define AF_ATTIC_LOAD(sym) \
        fn_##sym = reinterpret_cast<decltype(fn_##sym)>(dlsym(handle, #sym)); \
        if (!fn_##sym) return false;
        AF_ATTIC_SYMS(AF_ATTIC_LOAD)
#undef AF_ATTIC_LOAD
#undef AF_ATTIC_SYMS
        CUdevice device = 0;
        if (!check(fn_cuCtxGetDevice(&device), "current device")) return false;
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
        size_t granule = 0;
        return check(fn_cuMemGetAllocationGranularity(&granule, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity")
            && granule && AF_ATTIC_SLICE % granule == 0;
    }
    bool import(Word& h, int fd) {
        return check(fn_cuMemImportFromShareableHandle(&h, reinterpret_cast<void*>(intptr_t(fd)),
                                                      CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR), "import");
    }
    bool reserve(Word& addr, size_t bytes) {
        return check(fn_cuMemAddressReserve(&addr, bytes, AF_ATTIC_SLICE, 0, 0), "reserve");
    }
    bool create(Word& h, size_t bytes) { return check(fn_cuMemCreate(&h, bytes, &prop, 0), "create tail"); }
    bool map(Word a, size_t n, Word h) { return check(fn_cuMemMap(a, n, 0, h, 0), "map"); }
    bool release(Word h) { return check(fn_cuMemRelease(h), "release"); }
    bool access(Word a, size_t n) {
        CUmemAccessDesc access{prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        return check(fn_cuMemSetAccess(a, n, &access, 1), "access");
    }
    bool write(Word a, uint32_t x) { return check(fn_cuMemcpyHtoD_v2(a, &x, sizeof x), "boundary write"); }
    bool read(Word a, uint32_t& x) { return check(fn_cuMemcpyDtoH_v2(&x, a, sizeof x), "boundary read"); }
    void unmap(Word a, size_t n) { check(fn_cuMemUnmap(a, n), "unmap"); }
    void unreserve(Word a, size_t n) { check(fn_cuMemAddressFree(a, n), "free reservation"); }
};
} // namespace
} // namespace nc::attic

namespace nc {
AfAtticPtr af_attic_borrow() {
    auto loan = std::make_unique<attic::Mapping<attic::Driver>>();
    if (!loan->prepare(attic::borrow)) {
        std::fprintf(stderr, "[af-attic] Could not import the requested 2044 MiB KV loan. Check CUDA VMM and local spark-attic access.\n");
        return {};
    }
    return loan;
}
} // namespace nc
