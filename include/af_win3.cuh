#pragma once
// AF_WIN3_PIPE, AF_FFN_PIPE: the wide residual of the next rows is computed beside the matrix products of the current ones, see src/af/win3_pipe.cu.

#include <cublasLt.h>
#include <cuda_runtime.h>
#include "nc_types.h"

namespace nc {

// Arguments of emit_wide_a8_and_mixer() in src/engine.cu. Every pointer belongs to the first row.
struct AfWin3 {
    __nv_bfloat16 *wide;
    const __nv_bfloat16 *u1, *w1, *ret1, *u2, *ext, *w2, *ret2;
    float forget;
    const __nv_bfloat16 *rd1, *n1, *rd2, *n2;
    __nv_bfloat16 *o2;
    const LinearWeight *main;
    const uint4 *optc;
    __nv_bfloat16 *y_main;
    const LinearWeight *aux;
    __nv_bfloat16 *y_aux, *tile;
    bool  keep_rows;                 // tile holds all rows instead of one piece
    int   streams;
    float eps;
};

// Returns false without launching anything when the knob is off or there are too few rows. Everything is finished in the order of `st`.
bool af_win3_pipe(const AfWin3& a, int rows, int max_tile, cublasLtHandle_t lt, cudaStream_t st);

// Arguments of launch_fitq_wide_write_read_rmsnorm_ffn_pair() in src/kernels/fitq_kernels.cu, which calls this first: the same with an FFN pair.
struct AfFfn {
    __nv_bfloat16 *wide;
    const __nv_bfloat16 *u, *w, *ret;
    float forget;
    const __nv_bfloat16 *rd, *norm;
    int   streams;
    float eps;
    const LinearWeight *w1, *w2;
    __nv_bfloat16 *y;
    float clamp;
    bool  write;
};
bool af_ffn_pipe(const AfFfn& a, int rows, cudaStream_t st, void* optc_scratch, size_t optc_scratch_bytes);

} // namespace nc
