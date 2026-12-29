#include "af_tensor_pages.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

using namespace nc;

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static void arithmetic() {
    REQUIRE(af_strided_bytes(3, 4096, 128) == 8320);
    REQUIRE(af_strided_bytes(1, 2048, 4) == 4);
    REQUIRE(af_strided_bytes(4, 100, 100) == 400);
    REQUIRE(af_strided_bytes(0, 1, 1) == 0);
    REQUIRE(af_strided_bytes(3, 5, 6) == 0);
    REQUIRE(af_strided_bytes(1, 0, 0) == 0);
    REQUIRE(af_strided_bytes(SIZE_MAX, 2, 1) == 0);
    REQUIRE(af_strided_bytes(2, SIZE_MAX - 1, 1) == SIZE_MAX);
    size_t seen = 0;
    for (size_t page : {4096u, 16384u, 65536u}) {
        const AfFileMapping f{page * 5, page * 7 + 133, 9};
        REQUIRE(!af_page_range(f, f.base, 1, 0).bytes);
        REQUIRE(!af_page_range(f, f.base - 1, 1, page).bytes);
        REQUIRE(!af_page_range(f, f.base + 1, SIZE_MAX, page).bytes);
        REQUIRE(!af_page_range({f.base, SIZE_MAX, 9}, f.base, 1, page).bytes);
        REQUIRE(!af_page_range({f.base, f.bytes, -1}, f.base, 1, page).bytes);
        REQUIRE(!af_page_range({f.base + 1, f.bytes, 8}, f.base + 1, 1, page).bytes);
        for (size_t off = 0; off <= f.bytes + 1; ++off)
            for (size_t bytes : std::array<size_t, 7>{0, 1, 128, page - 1, page, page + 1, 3 * page + 127}) {
                const auto r = af_page_range(f, f.base + off, bytes, page);
                ++seen;
                if (!bytes || off + bytes > f.bytes) { REQUIRE(!r.bytes); continue; }
                const size_t first = off / page * page;
                const size_t last = std::min(f.bytes, ((off + bytes - 1) / page + 1) * page);
                REQUIRE(r.fd == f.fd && r.addr == f.base + first && r.offset == first);
                REQUIRE(r.bytes == last - first);
                REQUIRE(r.offset + r.bytes <= f.bytes);
            }
    }
    std::printf("page ranges: %zu boundary checks\n", seen);
}

static uint8_t value(size_t offset, unsigned salt) {
    return static_cast<uint8_t>((offset * 37 + salt * 61 + offset / 257) & 255);
}

struct Fixture {
    FILE* fp;
    void* map;
    size_t size;
    explicit Fixture(size_t n, unsigned salt) : fp(std::tmpfile()), size(n) {
        REQUIRE(fp);
        std::vector<uint8_t> host(n);
        for (size_t i = 0; i < n; ++i) host[i] = value(i, salt);
        REQUIRE(std::fwrite(host.data(), 1, n, fp) == n);
        REQUIRE(std::fflush(fp) == 0);
        REQUIRE(fsync(fileno(fp)) == 0);
        map = mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fileno(fp), 0);
        REQUIRE(map != MAP_FAILED);
    }
    ~Fixture() { REQUIRE(munmap(map, size) == 0); REQUIRE(std::fclose(fp) == 0); }
    const uint8_t* data() const { return static_cast<const uint8_t*>(map); }
};

static void readers() {
    const long ps = sysconf(_SC_PAGESIZE);
    REQUIRE(ps > 0);
    const size_t page = size_t(ps), bytes = 8 * page + 33;
    Fixture first(bytes, 0), second(bytes, 1);
    for (int mode : {0, 1, 2}) {
        AfTensorPages pages(mode != 0, mode == 2);
        pages.add(fileno(second.fp), second.map, bytes);
        pages.add(fileno(first.fp), first.map, bytes);
        {
            auto original = pages.read(first.data() + page - 3, 8);
            auto keep = std::move(original);
            REQUIRE(pages.counts().dropped == 0);
            REQUIRE(pages.counts().bytes == (mode ? 2 * page : 0));
        }
        REQUIRE(pages.counts().dropped == (mode == 2 ? 1u : 0u));
        {
            auto over = pages.read(first.data() + bytes - 2, 3);
            auto invalid = pages.read(nullptr, 123);
            auto empty = pages.read(first.data(), 0);
        }
        REQUIRE(pages.counts().invalid == (mode ? 2u : 0u));
        std::vector<std::thread> workers;
        for (int worker = 0; worker < 8; ++worker) workers.emplace_back([&, worker]() {
            for (size_t i = 0; i < 16; ++i) {
                const unsigned salt = (i + worker) % 2;
                const auto* data = (salt ? second : first).data();
                const size_t off = (i * 3 + worker) % 8 * page + i;
                const size_t n = std::min(bytes - off, page + 64);
                auto region = pages.read(data + off, n);
                for (size_t j = 0; j < n; ++j) REQUIRE(data[off + j] == value(off + j, salt));
            }
        });
        for (auto& th : workers) th.join();
        const auto c = pages.counts();
        REQUIRE(c.ranges == (mode ? 129u : 0u));
        REQUIRE(c.fallback <= c.ranges && c.errors == 0);
        REQUIRE(c.dropped == (mode == 2 ? c.ranges : 0u));
        REQUIRE(c.invalid == (mode ? 2u : 0u));
        pages.report();
    }
    for (size_t i = 0; i < bytes; ++i)
        REQUIRE(first.data()[i] == value(i, 0) && second.data()[i] == value(i, 1));
}

int main() {
    arithmetic();
    readers();
    std::puts("tensor pages: disabled, retained, evicted and concurrent readers passed");
}
