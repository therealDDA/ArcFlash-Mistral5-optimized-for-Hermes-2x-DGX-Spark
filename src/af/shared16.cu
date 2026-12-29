// DS 4.1 patch 0260 combines six D-wide expert outputs inside shared W2.
// Here the ten routed slots have already been reduced in latent space.
// Join the two D-wide products after independent rotations. Retain the
// intermediate BF16 rounding of the TP2 sequence trunk's accumulating path.
#include "af_shared16.cuh"
#include "moe_prims.cuh"

#include <mutex>

namespace nc {
namespace {

struct Tile {
    union {
        struct {
            uint4 a[2][128][8];           // K128, swizzle the 16-byte columns
            uint4 w[2][4][8][32];         // stage, K32, N16, lane
            float sc[2][128];
        } pipe;
        float z[128][132];                // reorders products into WHT rows
    };
    uint2 rounded[128][32];               // survives reuse of the pipe
};
static_assert(sizeof(Tile) == 100352);

template<bool ADD>
__device__ __forceinline__ void product(Tile& s, AfShared16Operand a, __nv_bfloat16* y,
                                        int m, int n, int m0, int n0) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, c = lane & 3, g = lane >> 2;
    const int wm = (wid >> 1) * 32, wn = (wid & 1) * 4;
    const int last = min(128, m - m0) - 1;
    const int blocks = a.k >> 7;
    const uint4* codes = reinterpret_cast<const uint4*>(a.q) + size_t(m0) * (a.k >> 4) + (tid & 7);
    const uint4* weight = a.weight + size_t(n0 >> 7) * blocks * 1024 + tid;

    auto load = [&](int kb) {
        const int st = kb & 1;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = (tid >> 3) + 32*p;
            const int col = (tid & 7) ^ (r & 7);
            afm::cp16(&s.pipe.w[st][p][wid][lane], weight + 1024*kb + 256*p);
            // A short tile copies its last valid row as padding.
            afm::cp16(&s.pipe.a[st][r][col], codes + min(r, last) * (a.k >> 4) + 8*kb);
        }
        if (tid < 128) afm::cp4(&s.pipe.sc[st][tid], a.scales + size_t(m0 + min(tid, last)) * blocks + kb);
        afm::cp_commit();
    };
    load(0);
    float acc[4][4][4] = {};
    #pragma unroll 1
    for (int kb = 0; kb < blocks; ++kb) {
        const int st = kb & 1;
        // The previous copy must be visible to every warp. The same
        // barrier retires every reader of the other stage before reuse.
        afm::cp_wait<0>();
        __syncthreads();
        if (kb + 1 < blocks) load(kb + 1);
        int32_t d[4][4][4] = {};
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int r = wm + (lane >> 4)*8 + (lane & 7);
            const int col = (2*kk + ((lane >> 3) & 1)) ^ (lane & 7);
            uint32_t b[8];
            afm::ldsm_x4(b[0], b[1], b[2], b[3], &s.pipe.a[st][r][col]);
            afm::ldsm_x4(b[4], b[5], b[6], b[7], &s.pipe.a[st][r + 16][col]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 v = s.pipe.w[st][kk][wn + i][lane];
                const uint32_t w[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) afm::imma_m16n8k32(d[i][j], w, b[2*j], b[2*j + 1]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 sc = *reinterpret_cast<const float2*>(&s.pipe.sc[st][wm + 8*j + 2*c]);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    acc[i][j][k] = __fmaf_rn(float(d[i][j][k]), k & 1 ? sc.y : sc.x, acc[i][j][k]);
        }
    }
    __syncthreads(); // all reads from pipe precede its reuse as z
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = wm + 8*j + 2*c;
        const float f0 = a.sum && r <= last ? a.sum[m0+r] : 0.f;
        const float f1 = a.sum && r < last ? a.sum[m0+r+1] : 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = (wn + i)*16 + 2*g;
            const float2 sc = *reinterpret_cast<const float2*>(a.row + n0 + col);
            float v[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float x = acc[i][j][k];
                if (a.sum) x = __fmaf_rn(13.5f, k & 1 ? f1 : f0, x);
                v[k] = __fmul_rn(x, k < 2 ? sc.x : sc.y);
            }
            *reinterpret_cast<float2*>(&s.z[r][col])   = make_float2(v[0], v[2]);
            *reinterpret_cast<float2*>(&s.z[r+1][col]) = make_float2(v[1], v[3]);
        }
    }
    __syncthreads();

    float sg[5];
    afm::wht_signs(sg, lane);
    const uint32_t word = a.sign ? a.sign[(n0 >> 5) + (lane >> 3)] >> (4*(lane & 7)) : 0;
    #pragma unroll 2
    for (int r = wid; r <= last; r += 8) {
        const float4 q = *reinterpret_cast<const float4*>(&s.z[r][4*lane]);
        float v[4] = {q.x, q.y, q.z, q.w};
        afm::wht128(v, sg);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            v[j] = __fmul_rn(v[j], (word >> j) & 1 ? -afm::INV_SQRT_128 : afm::INV_SQRT_128);
        if constexpr (ADD) {
            const uint2 old = s.rounded[r][lane];
            const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.x));
            const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.y));
            v[0] = __fadd_rn(v[0], lo.x); v[1] = __fadd_rn(v[1], lo.y);
            v[2] = __fadd_rn(v[2], hi.x); v[3] = __fadd_rn(v[3], hi.y);
        }
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
        const uint2 pair = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        if constexpr (ADD) *reinterpret_cast<uint2*>(y + size_t(m0+r)*n + n0 + 4*lane) = pair;
        else s.rounded[r][lane] = pair;
    }
}

__global__ void __launch_bounds__(256, 1) af_shared16_kernel(
    AfShared16Operand shared, AfShared16Operand routed, __nv_bfloat16* out, int m, int n) {
    extern __shared__ __align__(16) uint8_t raw[];
    Tile& s = *reinterpret_cast<Tile*>(raw);
    const int m0 = blockIdx.x * 128, n0 = blockIdx.y * 128;
    product<false>(s, shared, out, m, n, m0, n0);
    __syncthreads(); // preserve rounded, recycle z as the second pipe
    product<true>(s, routed, out, m, n, m0, n0);
}
} // namespace

void af_shared16_launch(AfShared16Operand shared, AfShared16Operand routed,
                        __nv_bfloat16* out, int m, int n, cudaStream_t stream) {
    static std::once_flag once;
    std::call_once(once, [] {
        NC_CUDA_CHECK(cudaFuncSetAttribute(af_shared16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Tile))));
    });
    af_shared16_kernel<<<dim3((m+127)/128, n/128), 256, sizeof(Tile), stream>>>(shared, routed, out, m, n);
    NC_CUDA_CHECK(cudaGetLastError());
}

} // namespace nc
