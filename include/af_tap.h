#pragma once
// Test tap for tools/tinymodel: writes the final hidden state of every row the scheduler commits to the file AF_E2E_TAP.
// The LM head input is the last point all decode and prefill paths share, so two runs can be compared row by row, and the
// record key (hash of the token prefix) finds the same row again when batching or speculation differ.

#include <cstdint>

namespace nc {

struct AfTapRecord {                // followed by `values` BF16 values: all of them, or every (dim / 256)th one
    uint32_t magic = 0x50415441u;   // "ATAP"
    int32_t  slot = 0, tokens = 0, token = 0, values = 0, decode = 0;
    uint64_t prefix_hash = 0;       // FNV-1a 64 over tokens[0 .. tokens)
    uint64_t row_hash = 0;          // FNV-1a 64 over the whole row
};
static_assert(sizeof(AfTapRecord) == 40, "read by tools/tinymodel/e2e.py");

bool af_tap_on();
// rows consecutive rows [rows, dim] of BF16. Row r belongs to the prefix toks[0 .. first_len + r).
void af_tap_rows(int slot, bool decode, const int* toks, int first_len, const void* bf16_rows, int rows, int dim);

} // namespace nc
