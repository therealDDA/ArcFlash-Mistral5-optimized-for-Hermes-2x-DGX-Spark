#include "af_crc32c.h"

#include <array>
#include <atomic>
#include <cstring>

#if defined(__aarch64__)
#include <arm_acle.h>
#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#elif defined(__x86_64__)
#include <nmmintrin.h>
#endif

namespace nc {
namespace {

std::atomic<bool> g_portable{false};

const std::array<std::array<uint32_t, 256>, 8>& tables() {
    static const auto t = [] {
        std::array<std::array<uint32_t, 256>, 8> r{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c >> 1) ^ ((c & 1u) ? 0x82F63B78u : 0u);
            r[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i) {
            for (int k = 1; k < 8; ++k) r[k][i] = (r[k - 1][i] >> 8) ^ r[0][r[k - 1][i] & 0xFFu];
        }
        return r;
    }();
    return t;
}

uint32_t run_portable(const uint8_t* p, size_t n, uint32_t c) {
    const auto& t = tables();
    while (n >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        v ^= c;
        c = t[7][v & 0xFF] ^ t[6][(v >> 8) & 0xFF] ^ t[5][(v >> 16) & 0xFF] ^ t[4][(v >> 24) & 0xFF] ^
            t[3][(v >> 32) & 0xFF] ^ t[2][(v >> 40) & 0xFF] ^ t[1][(v >> 48) & 0xFF] ^ t[0][v >> 56];
        p += 8;
        n -= 8;
    }
    while (n--) c = (c >> 8) ^ t[0][(c ^ *p++) & 0xFFu];
    return c;
}

#if defined(__aarch64__)
bool have_crc() {
#if defined(__linux__)
    static const bool yes = (getauxval(AT_HWCAP) & HWCAP_CRC32) != 0;
    return yes;
#else
    return true;
#endif
}
__attribute__((target("arch=armv8-a+crc"))) uint32_t run_crc(const uint8_t* p, size_t n, uint32_t c) {
    while (n >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        c = __crc32cd(c, v);
        p += 8;
        n -= 8;
    }
    while (n--) c = __crc32cb(c, *p++);
    return c;
}
#elif defined(__x86_64__)
bool have_crc() { return __builtin_cpu_supports("sse4.2"); }
__attribute__((target("sse4.2"))) uint32_t run_crc(const uint8_t* p, size_t n, uint32_t c) {
    uint64_t w = c;
    while (n >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        w = _mm_crc32_u64(w, v);
        p += 8;
        n -= 8;
    }
    c = static_cast<uint32_t>(w);
    while (n--) c = _mm_crc32_u8(c, *p++);
    return c;
}
#else
bool have_crc() { return false; }
uint32_t run_crc(const uint8_t* p, size_t n, uint32_t c) { return run_portable(p, n, c); }
#endif

} // namespace

bool crc32c_accelerated() { return have_crc() && !g_portable.load(std::memory_order_relaxed); }
void crc32c_force_portable(bool on) { g_portable.store(on, std::memory_order_relaxed); }

uint32_t crc32c(const void* data, size_t n, uint32_t crc) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    return ~(crc32c_accelerated() ? run_crc(p, n, ~crc) : run_portable(p, n, ~crc));
}

} // namespace nc
