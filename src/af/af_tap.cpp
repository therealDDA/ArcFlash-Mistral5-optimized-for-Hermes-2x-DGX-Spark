#include "af_tap.h"

#include "af_knobs.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace nc {
namespace {

constexpr uint64_t kSeed = 1469598103934665603ull, kPrime = 1099511628211ull;

uint64_t fnv(const void* p, size_t n, uint64_t h = kSeed) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * kPrime;
    return h;
}

} // namespace

bool af_tap_on() { return !af_str(AF_E2E_TAP).empty(); }

void af_tap_rows(int slot, bool decode, const int* toks, int first_len, const void* bf16_rows, int rows, int dim) {
    static std::mutex mu;
    static std::FILE* f = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (f == nullptr && (f = std::fopen(af_str(AF_E2E_TAP).c_str(), "ab")) == nullptr) {
        std::perror("[af] AF_E2E_TAP");
        std::exit(EXIT_FAILURE);
    }
    const auto* row = static_cast<const uint16_t*>(bf16_rows);
    std::vector<uint16_t> part;
    uint64_t h = fnv(toks, static_cast<size_t>(first_len - 1) * sizeof(int));
    for (int r = 0; r < rows; ++r, row += dim) {
        h = fnv(toks + first_len - 1 + r, sizeof(int), h);
        const bool full = decode || r + 1 == rows;
        part.assign(row, row + (full ? dim : 0));
        for (int i = 0; !full && i < 256; ++i) part.push_back(row[i * (dim / 256)]);
        AfTapRecord rec;
        rec.slot = slot;
        rec.tokens = first_len + r;
        rec.token = toks[first_len - 1 + r];
        rec.values = static_cast<int32_t>(part.size());
        rec.decode = decode ? 1 : 0;
        rec.prefix_hash = h;
        rec.row_hash = fnv(row, static_cast<size_t>(dim) * sizeof(uint16_t));
        std::fwrite(&rec, sizeof(rec), 1, f);
        std::fwrite(part.data(), sizeof(uint16_t), part.size(), f);
    }
    std::fflush(f);
}

} // namespace nc
