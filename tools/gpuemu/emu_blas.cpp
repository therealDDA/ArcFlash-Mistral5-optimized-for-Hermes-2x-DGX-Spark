// cuBLAS / cuBLASLt entry points used by the linear layers, computed on the CPU: exact f64 free f32 accumulation in
// ascending K order. Results agree with cuBLAS to normal GEMM rounding noise, not bit for bit.
// EMU_GEMM=shape: the order of the sum depends on m and n. cuBLAS may take another algorithm for another shape, so code that cuts the rows
// of a GEMM in a new way and claims the same bits must fail a test. Without the option such a cut goes unnoticed.
#include "emu_cuda.h"

#include <algorithm>
#include <arm_neon.h>
#include <cstring>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <thread>

using namespace emu;

struct cublasContext { cudaStream_t s = nullptr; };
struct cublasLtContext { int x = 0; };
struct Layout { cudaDataType t; u64 rows, cols; s64 ld; };
struct Desc { cublasOperation_t ta = CUBLAS_OP_N, tb = CUBLAS_OP_N; int sa = 0, sb = 0; void *pa = nullptr, *pb = nullptr; };

namespace {
void parallel(int n, const std::function<void(int, int)>& f) {
    int T = std::min(8, std::max(1, n / 16)); if (T == 1) { f(0, n); return; }
    std::atomic<int> nx{0}; int step = std::max(1, n / (T * 4)); std::vector<std::thread> th;
    for (int i = 0; i < T; i++) th.emplace_back([&] { for (int b; (b = nx.fetch_add(step)) < n;) f(b, std::min(n, b + step)); });
    for (auto& t : th) t.join();
}
f32 dot(const f32* a, const f32* b, int n, int cut = 0) {        // cut: the first `cut` products are added up on their own
    if (cut > 0 && cut < n) return dot(a, b, cut) + dot(a + cut, b + cut, n - cut);
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0; int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i)); s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)); s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    f32 r = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))); for (; i < n; i++) r += a[i] * b[i]; return r;
}
size_t esize(cudaDataType t) { switch (t) { case CUDA_R_32F: return 4; case CUDA_R_16F: case CUDA_R_16BF: return 2; case CUDA_R_8F_E4M3: return 1; default: die("cuBLAS data type %d is not emulated", (int)t); } }
f32 get(const u8* p, cudaDataType t) { switch (t) { case CUDA_R_32F: { f32 v; memcpy(&v, p, 4); return v; } case CUDA_R_16BF: { u16 v; memcpy(&v, p, 2); return b2f(v); } case CUDA_R_16F: { u16 v; memcpy(&v, p, 2); return h2f(v); } default: return e4m3_f(*p); } }
void put(u8* p, cudaDataType t, f32 v) { if (t == CUDA_R_32F) memcpy(p, &v, 4); else if (t == CUDA_R_16BF) { u16 x = f2b(v); memcpy(p, &x, 2); } else if (t == CUDA_R_16F) { u16 x = f2h(v); memcpy(p, &x, 2); } else die("cuBLAS output type %d is not emulated", (int)t); }
size_t lt_off(size_t r, size_t g, size_t K) { size_t tile = (r >> 7) * (K >> 7) + (g >> 2); return 512 * tile + 16 * (r & 31) + 4 * ((r >> 5) & 3) + (g & 3); }

// C[m, n] = alpha * op(A)[m, k] op(B)[k, n] + beta * C, column major. Scales are the 128x4 tiled UE8M0 blocks of 32.
void gemm(int m, int n, int k, const void* A, cudaDataType ta, s64 lda, bool tra, const u8* sa, const void* B, cudaDataType tb, s64 ldb, bool trb, const u8* sb,
          const void* C, void* D, cudaDataType tc, s64 ldc, f32 alpha, f32 beta) {
    size_t ea = esize(ta), eb = esize(tb), ec = esize(tc);
    auto span = [](s64 ld, s64 rows, s64 cols, size_t e) { return (size_t)((cols - 1) * ld + rows) * e; };
    if (!check_span(A, tra ? span(lda, k, m, ea) : span(lda, m, k, ea), "GEMM operand A") || !check_span(B, trb ? span(ldb, n, k, eb) : span(ldb, k, n, eb), "GEMM operand B") || !check_span(D, span(ldc, m, n, ec), "GEMM result")) return;
    if ((sa || sb) && k % 128) die("cuBLASLt MX GEMM with K %% 128 != 0 is not emulated");
    if (sa && !check_span(sa, lt_off(m - 1, k / 32 - 1, k) + 1, "GEMM scales A")) return;
    if (sb && !check_span(sb, lt_off(n - 1, k / 32 - 1, k) + 1, "GEMM scales B")) return;
    for (int i = 0; i < (tra ? m : k); i++) foot_note((const u8*)A + (size_t)i * lda * ea, (size_t)(tra ? k : m) * ea, false);
    for (int i = 0; i < (trb ? k : n); i++) foot_note((const u8*)B + (size_t)i * ldb * eb, (size_t)(trb ? n : k) * eb, false);
    for (int i = 0; i < n; i++) { if (beta != 0) foot_note((const u8*)C + (size_t)i * ldc * ec, (size_t)m * ec, false); foot_note((u8*)D + (size_t)i * ldc * ec, (size_t)m * ec, true); }
    if (sa) foot_note(sa, lt_off(m - 1, k / 32 - 1, k) + 1, false);
    if (sb) foot_note(sb, lt_off(n - 1, k / 32 - 1, k) + 1, false);
    std::vector<f32> a((size_t)m * k), b((size_t)n * k);
    auto pack = [&](std::vector<f32>& d, int rows, const void* p, cudaDataType t, s64 ld, bool tr, const u8* sc, size_t e) {
        parallel(rows, [&](int r0, int r1) { for (int r = r0; r < r1; r++) { f32* q = &d[(size_t)r * k]; for (int i = 0; i < k; i++) { q[i] = get((const u8*)p + (tr ? r * ld + i : i * ld + r) * e, t); if (sc) q[i] *= ue8m0_f(sc[lt_off(r, i >> 5, k)]); } } });
    };
    pack(a, m, A, ta, lda, tra, sa, ea);
    { bool tr = !trb; parallel(n, [&](int r0, int r1) { for (int r = r0; r < r1; r++) { f32* q = &b[(size_t)r * k]; for (int i = 0; i < k; i++) { q[i] = get((const u8*)B + (tr ? r * ldb + i : i * ldb + r) * eb, tb); if (sb) q[i] *= ue8m0_f(sb[lt_off(r, i >> 5, k)]); } } }); }
    static const bool by_shape = [] { const char* e = getenv("EMU_GEMM"); if (e && strcmp(e, "shape")) die("EMU_GEMM=%s is unknown, only shape", e); return e != nullptr; }();
    const int cut = by_shape ? 16 + (int)(((u64)m * 0x9E3779B1u + (u64)n * 0x85EBCA77u) % 1021 * (u64)k / 1021) : 0;
    parallel(n, [&](int c0, int c1) { for (int j = c0; j < c1; j++) for (int i = 0; i < m; i++) { size_t o = ((size_t)j * ldc + i) * ec; f32 v = alpha * dot(&a[(size_t)i * k], &b[(size_t)j * k], k, cut); if (beta != 0) v += beta * get((const u8*)C + o, tc); put((u8*)D + o, tc, v); } });
    for (int j = 0; j < n; j++) mark_init((u8*)D + (size_t)j * ldc * ec, (size_t)m * ec);
}
}  // namespace

extern "C" {
cublasStatus_t cublasCreate_v2(cublasHandle_t* h) { *h = new cublasContext(); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasDestroy_v2(cublasHandle_t h) { delete h; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetStream_v2(cublasHandle_t h, cudaStream_t s) { h->s = s; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetMathMode(cublasHandle_t, cublasMath_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t, void* p, size_t n) { return check_span(p, n, "cublasSetWorkspace") ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE; }
cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const void* al, const void* A, cudaDataType tA, int lda, const void* B, cudaDataType tB, int ldb,
                            const void* be, void* C, cudaDataType tC, int ldc, cublasComputeType_t ct, cublasGemmAlgo_t) {
    if (ct != CUBLAS_COMPUTE_32F) die("cublasGemmEx compute type %d is not emulated", (int)ct);
    if (m < 0 || n < 0 || k < 0 || lda < (ta == CUBLAS_OP_N ? m : k) || ldb < (tb == CUBLAS_OP_N ? k : n) || ldc < m) return CUBLAS_STATUS_INVALID_VALUE;
    if (!m || !n || !k) return CUBLAS_STATUS_SUCCESS;
    f32 a = *(const f32*)al, b = *(const f32*)be;
    submit_host_op(h->s, [=] { gemm(m, n, k, A, tA, lda, ta != CUBLAS_OP_N, nullptr, B, tB, ldb, tb != CUBLAS_OP_N, nullptr, C, C, tC, ldc, a, b); }, "cublasGemmEx");
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtCreate(cublasLtHandle_t* h) { *h = new cublasLtContext(); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtDestroy(cublasLtHandle_t h) { delete h; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* d, cublasComputeType_t ct, cudaDataType st) { if (ct != CUBLAS_COMPUTE_32F || st != CUDA_R_32F) die("cublasLt compute type is not emulated"); *d = (cublasLtMatmulDesc_t)new Desc(); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t d) { delete (Desc*)d; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t d_, cublasLtMatmulDescAttributes_t a, const void* v, size_t n) {
    auto* d = (Desc*)d_; int i = 0; void* p = nullptr; if (n == 4) memcpy(&i, v, 4); else if (n == 8) memcpy(&p, v, 8);
    switch ((int)a) {
    case CUBLASLT_MATMUL_DESC_TRANSA: d->ta = (cublasOperation_t)i; break; case CUBLASLT_MATMUL_DESC_TRANSB: d->tb = (cublasOperation_t)i; break;
    case CUBLASLT_MATMUL_DESC_A_SCALE_MODE: d->sa = i; break; case CUBLASLT_MATMUL_DESC_B_SCALE_MODE: d->sb = i; break;
    case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: d->pa = p; break; case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: d->pb = p; break;
    default: die("cublasLtMatmulDescSetAttribute(%d) is not emulated", (int)a);
    }
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* l, cudaDataType t, uint64_t r, uint64_t c, int64_t ld) { *l = (cublasLtMatrixLayout_t)new Layout{t, r, c, ld}; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatrixLayoutDestroy(const cublasLtMatrixLayout_t l) { delete (Layout*)l; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* p) { *p = (cublasLtMatmulPreference_t)new int(0); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t p) { delete (int*)p; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int n, cublasLtMatmulHeuristicResult_t r[], int* got) {
    *got = 0; if (n > 0) { r[0] = cublasLtMatmulHeuristicResult_t{}; r[0].state = CUBLAS_STATUS_SUCCESS; r[0].workspaceSize = 0; *got = 1; } return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulAlgoCheck(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t* a, cublasLtMatmulHeuristicResult_t* r) {
    if (r) { r->algo = *a; r->state = CUBLAS_STATUS_SUCCESS; r->workspaceSize = 0; } return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t*, cublasLtMatmulAlgoConfigAttributes_t a, void* v, size_t n, size_t*) { int x = a == CUBLASLT_ALGO_CONFIG_SPLITK_NUM ? 1 : 0; memcpy(v, &x, std::min(n, sizeof x)); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmul(cublasLtHandle_t, cublasLtMatmulDesc_t d_, const void* al, const void* A, cublasLtMatrixLayout_t la, const void* B, cublasLtMatrixLayout_t lb, const void* be, const void* C, cublasLtMatrixLayout_t, void* D, cublasLtMatrixLayout_t ld, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t s) {
    Desc d = *(Desc*)d_; Layout a = *(Layout*)la, b = *(Layout*)lb, o = *(Layout*)ld; f32 x = *(const f32*)al, y = *(const f32*)be;
    int m = (int)o.rows, n = (int)o.cols, k = (int)(d.ta == CUBLAS_OP_N ? a.cols : a.rows);
    submit_host_op(s, [=] { gemm(m, n, k, A, a.t, a.ld, d.ta != CUBLAS_OP_N, d.sa ? (const u8*)d.pa : nullptr, B, b.t, b.ld, d.tb != CUBLAS_OP_N, d.sb ? (const u8*)d.pb : nullptr, C, D, o.t, o.ld, x, y); }, "cublasLtMatmul");
    return CUBLAS_STATUS_SUCCESS;
}
}
