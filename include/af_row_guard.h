#pragma once
// Finds a row of the trunk's last hidden states that no token can be read from. Upstream has no check: a NaN there becomes token 0 or a
// random token with the FITQ2 head, whose int8 input turns NaN into 0, and token 0x7fffffff with a float head. Since the guards of
// upstream pull request 51 such a row no longer ends in a crash, so somebody has to look.
//
// The test is on the row that goes into the LM head, not on the logits. An exact 0.0 or any other value can be the best logit of a healthy
// row, but the head's input comes out of an RMS norm, x * scale / sqrt(mean(x^2) + eps). For a finite, non zero x it is finite and not all
// zero. One NaN or Inf in x spoils the mean and with it the whole row, and an x whose squares overflow gives a row of zeros. So a healthy
// row cannot be reported, whatever the head does with it.
//
// Rank 0 alone looks, because it alone decides which rows are committed (engine.cu, "3.5 Commit Tokens"). A bad row of a rejected draft is
// no fault. There is no knob: nothing but the flag is written, so the results of healthy rows are upstream's in every mode.

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace nc {

enum RowFault : int32_t { ROW_OK = 0, ROW_NOT_FINITE = 1, ROW_ALL_ZERO = 2 };

inline const char* row_fault_text(int32_t f) {
    return f == ROW_NOT_FINITE ? "the hidden row holds NaN or Inf" : f == ROW_ALL_ZERO ? "the hidden row is all zero" : "the token is out of range";
}

// bad[row] is written for a bad row only, so the caller clears it. dim is even.
void af_launch_row_guard(const __nv_bfloat16* hidden, int dim, int rows, int32_t* bad, cudaStream_t stream);

} // namespace nc
