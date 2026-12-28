#pragma once
// CRC32C (Castagnoli, reflected polynomial 0x82F63B78), the checksum of session files. Uses the ARMv8 or SSE4.2 instruction when
// the CPU has it, else tables. Host only.

#include <cstddef>
#include <cstdint>

namespace nc {

// Checksum of `n` bytes. Pass the result of the previous call as `crc` to continue a longer message.
uint32_t crc32c(const void* data, size_t n, uint32_t crc = 0);

bool crc32c_accelerated();
void crc32c_force_portable(bool on);  // for tests

} // namespace nc
