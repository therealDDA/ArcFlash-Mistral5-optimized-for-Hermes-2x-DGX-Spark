// The MTP hidden adapter in front of the draft LM head, and the collector of its training records. See include/af_mtp_adapter.h.
// scratch_.mtp_hidden is never written here: MTP depth d + 1 continues from the raw state, and stored sessions keep it too.
#include "af_mtp_kernels.h"

#include "af_knobs.h"
#include "nc_engine.h"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace nc {
namespace {

constexpr int MAX_ROWS = 16;    // rows of launch_pca_draft_dist_local()
constexpr int MAX_R    = AF_MTP_MAX_RANK;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ int clampi(int v, int n) { return v < 0 ? 0 : (v >= n ? n - 1 : v); }

// z = SiLU(A h + C anchor + b[depth]), one rank per warp, all N rows in one pass over A and C
template <int N>
__global__ void af_mtp_down_kernel(const __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ anchor,
                                   const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ C, const float* __restrict__ bias,
                                   const DraftLaneDesc* __restrict__ desc, float* __restrict__ z, int D, int R, int depths, int lanes)
{
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= R) return;
    const uint4* a4 = reinterpret_cast<const uint4*>(A + static_cast<size_t>(r) * D);
    const uint4* c4 = reinterpret_cast<const uint4*>(C + static_cast<size_t>(r) * D);
    const uint4* n4[N];
    float acc[N];
    #pragma unroll
    for (int b = 0; b < N; ++b) {
        n4[b] = reinterpret_cast<const uint4*>(anchor + static_cast<size_t>(clampi(desc[b].logical_lane, lanes)) * D);
        acc[b] = 0.0f;
    }
    for (int v = lane; v < (D >> 3); v += 32) {
        const uint4 aw = a4[v], cw = c4[v];
        const __nv_bfloat162 *ap = reinterpret_cast<const __nv_bfloat162*>(&aw), *cp = reinterpret_cast<const __nv_bfloat162*>(&cw);
        #pragma unroll
        for (int b = 0; b < N; ++b) {
            const uint4 hw = reinterpret_cast<const uint4*>(h + static_cast<size_t>(b) * D)[v], nw = n4[b][v];
            const __nv_bfloat162 *hp = reinterpret_cast<const __nv_bfloat162*>(&hw), *np = reinterpret_cast<const __nv_bfloat162*>(&nw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 af = __bfloat1622float2(ap[j]), hf = __bfloat1622float2(hp[j]);
                const float2 cf = __bfloat1622float2(cp[j]), nf = __bfloat1622float2(np[j]);
                acc[b] = fmaf(af.x, hf.x, acc[b]);
                acc[b] = fmaf(af.y, hf.y, acc[b]);
                acc[b] = fmaf(cf.x, nf.x, acc[b]);
                acc[b] = fmaf(cf.y, nf.y, acc[b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < N; ++b) {
        const float s = warp_sum(acc[b]);
        if (lane == 0) {
            const float u = s + bias[clampi(desc[b].draft_depth, depths) * R + r];
            z[b * MAX_R + r] = u / (1.0f + expf(-u));
        }
    }
}

// h_hat = alpha h + (beta + g (B z)). Every warp goes through its own output columns, a thread keeps the 8 values of z it needs in registers.
template <int N>
__global__ void af_mtp_up_kernel(const __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ B, const __nv_bfloat16* __restrict__ alpha,
                                 const __nv_bfloat16* __restrict__ beta, const __nv_bfloat16* __restrict__ g, const DraftLaneDesc* __restrict__ desc,
                                 const float* __restrict__ z, __nv_bfloat16* __restrict__ h_hat, int D, int R, int depths)
{
    const int lane = threadIdx.x & 31, warps = gridDim.x * (blockDim.x >> 5);
    const bool mine = lane < (R >> 3);
    float zv[N][8];
    #pragma unroll
    for (int b = 0; b < N; ++b) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) zv[b][i] = mine ? z[b * MAX_R + lane * 8 + i] : 0.0f;
    }
    const int depth = lane < N ? clampi(desc[lane].draft_depth, depths) : 0;
    for (int j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); j < D; j += warps) {
        uint4 w = make_uint4(0u, 0u, 0u, 0u);
        if (mine) w = reinterpret_cast<const uint4*>(B + static_cast<size_t>(j) * R)[lane];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w);
        float own = 0.0f;
        #pragma unroll
        for (int b = 0; b < N; ++b) {
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(wp[i]);
                acc = fmaf(f.x, zv[b][2 * i], acc);
                acc = fmaf(f.y, zv[b][2 * i + 1], acc);
            }
            acc = warp_sum(acc);
            if (lane == b) own = acc;
        }
        if (lane < N) {
            const size_t at = static_cast<size_t>(depth) * D + j, row = static_cast<size_t>(lane) * D + j;
            const float add = fmaf(__bfloat162float(g[at]), own, __bfloat162float(beta[at]));
            h_hat[row] = __float2bfloat16(fmaf(__bfloat162float(alpha[at]), __bfloat162float(h[row]), add));
        }
    }
}

// Row i of h goes to out[depth of row i][lane of row i], with depths == 1 to out[lane of row i]
__global__ void af_mtp_scatter_kernel(const uint4* __restrict__ h, const DraftLaneDesc* __restrict__ desc, uint4* __restrict__ out, int D, int lanes, int depths)
{
    const int i = blockIdx.x, lane = desc[i].logical_lane, depth = depths == 1 ? 0 : desc[i].draft_depth, words = D >> 3;
    if (lane < 0 || lane >= lanes || depth < 0 || depth >= depths) return;
    const uint4* src = h + static_cast<size_t>(i) * words;
    uint4* dst = out + (static_cast<size_t>(depth) * lanes + lane) * words;
    for (int v = threadIdx.x; v < words; v += blockDim.x) dst[v] = src[v];
}

template <int N>
void launch_rows(const __nv_bfloat16* h, const __nv_bfloat16* anchor, int lanes, const MtpAdapterWeights& w, const DraftLaneDesc* desc, float* z,
                 __nv_bfloat16* h_hat, cudaStream_t stream) {
    af_mtp_down_kernel<N><<<(w.rank + 7) / 8, 256, 0, stream>>>(h, anchor, w.A, w.C, w.b, desc, z, w.dim, w.rank, w.depths, lanes);
    af_mtp_up_kernel<N><<<(w.dim + 63) / 64, 256, 0, stream>>>(h, w.B, w.alpha, w.beta, w.g, desc, z, h_hat, w.dim, w.rank, w.depths);
}

} // namespace

void af_launch_mtp_adapter(const __nv_bfloat16* h, const __nv_bfloat16* anchor, int lanes, const MtpAdapterWeights& w, const DraftLaneDesc* desc, int rows,
                           float* z, __nv_bfloat16* h_hat, cudaStream_t stream) {
    for (int at = 0; at < rows; at += 8) {
        const __nv_bfloat16* hr = h + static_cast<size_t>(at) * w.dim;
        __nv_bfloat16* out = h_hat + static_cast<size_t>(at) * w.dim;
        float* zr = z + static_cast<size_t>(at) * MAX_R;
        switch (std::min(8, rows - at)) {
            case 1: launch_rows<1>(hr, anchor, lanes, w, desc + at, zr, out, stream); break;
            case 2: launch_rows<2>(hr, anchor, lanes, w, desc + at, zr, out, stream); break;
            case 3: launch_rows<3>(hr, anchor, lanes, w, desc + at, zr, out, stream); break;
            case 4: launch_rows<4>(hr, anchor, lanes, w, desc + at, zr, out, stream); break;
            case 5: launch_rows<5>(hr, anchor, lanes, w, desc + at, zr, out, stream); break;
            case 6: launch_rows<6>(hr, anchor, lanes, w, desc + at, zr, out, stream); break;
            case 7: launch_rows<7>(hr, anchor, lanes, w, desc + at, zr, out, stream); break;
            default: launch_rows<8>(hr, anchor, lanes, w, desc + at, zr, out, stream); break;
        }
    }
    NC_CUDA_CHECK(cudaGetLastError());
}

void af_launch_mtp_scatter(const __nv_bfloat16* h, const DraftLaneDesc* desc, int rows, __nv_bfloat16* out, int dim, int lanes, int depths, cudaStream_t stream) {
    if (rows <= 0) return;
    af_mtp_scatter_kernel<<<rows, 256, 0, stream>>>(reinterpret_cast<const uint4*>(h), desc, reinterpret_cast<uint4*>(out), dim, lanes, depths);
    NC_CUDA_CHECK(cudaGetLastError());
}

bool NemoChonkEngine::af_mtp_setup() {
    const bool adapt = weights_.mtp_adapter.enabled, trace = !af_str(AF_MTP_TRACE_OUT).empty() && tp_.is_master();
    if (!adapt && !trace) return true;
    const char* what = adapt ? "AF_MTP_ADAPTER" : "AF_MTP_TRACE_OUT";
    const size_t D = static_cast<size_t>(weights_.cfg.dim), lanes = slots_.size();
    if (!tp_.active() || tp_.world() != 2 || !weights_.pca_draft_head.enabled || weights_.pca_draft_head.rank != 256) {
        std::fprintf(stderr, "[engine] Refusing to start: %s needs two ranks and the PCA-256 draft head.\n", what);
        return false;
    }
    auto alloc = [&](size_t bytes) {
        void* p = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&p, bytes));
        NC_CUDA_CHECK(cudaMemsetAsync(p, 0, bytes, main_stream_));
        scratch_.allocs.push_back(p);
        scratch_.total_bytes += bytes;
        return p;
    };
    if (adapt) {
        scratch_.mtp_h_hat = static_cast<__nv_bfloat16*>(alloc(MAX_ROWS * D * 2));
        scratch_.mtp_h_anc = static_cast<__nv_bfloat16*>(alloc(lanes * D * 2));
        scratch_.mtp_ad_z  = static_cast<float*>(alloc(static_cast<size_t>(MAX_ROWS) * MAX_R * sizeof(float)));
    }
    if (trace) {
        if (weights_.cfg.dim != AF_MTP_DIM) {
            std::fprintf(stderr, "[engine] Refusing to start: AF_MTP_TRACE_OUT needs a model of hidden size %d.\n", AF_MTP_DIM);
            return false;
        }
        if (const std::string why = af_mtp_out_.open(af_str(AF_MTP_TRACE_OUT), af(AF_MTP_TRACE_MAX)); !why.empty()) {
            std::fprintf(stderr, "[engine] Refusing to start: AF_MTP_TRACE_OUT: %s.\n", why.c_str());
            return false;
        }
        if (!af_mtp_out_.active()) return true;     // the file is full, so there is nothing to record
        scratch_.mtp_trace_h = static_cast<__nv_bfloat16*>(alloc(AF_MTP_TRACE_DEPTHS * lanes * D * 2));
        void* p = nullptr;
        NC_CUDA_CHECK(cudaHostAlloc(&p, AF_MTP_TRACE_DEPTHS * lanes * sizeof(AfMtpTraceRec), cudaHostAllocDefault));
        scratch_.host_allocs.push_back(p);
        scratch_.h_pin_mtp_trace = static_cast<AfMtpTraceRec*>(p);
    }
    return true;
}

void NemoChonkEngine::af_mtp_anchor(int rows, const DraftLaneDesc* desc) {
    if (scratch_.mtp_h_anc) af_launch_mtp_scatter(scratch_.mtp_hidden, desc, rows, scratch_.mtp_h_anc, weights_.cfg.dim, static_cast<int>(slots_.size()), 1, main_stream_);
}

const __nv_bfloat16* NemoChonkEngine::af_mtp_head_in(int rows, const DraftLaneDesc* desc) {
    const int lanes = static_cast<int>(slots_.size());
    if (scratch_.mtp_trace_h) af_launch_mtp_scatter(scratch_.mtp_hidden, desc, rows, scratch_.mtp_trace_h, weights_.cfg.dim, lanes, AF_MTP_TRACE_DEPTHS, main_stream_);
    if (!scratch_.mtp_h_hat || rows <= 0 || rows > MAX_ROWS) return scratch_.mtp_hidden;
    af_launch_mtp_adapter(scratch_.mtp_hidden, scratch_.mtp_h_anc, lanes, weights_.mtp_adapter, desc, rows, scratch_.mtp_ad_z, scratch_.mtp_h_hat, main_stream_);
    return scratch_.mtp_h_hat;
}

void NemoChonkEngine::af_mtp_trace_row(int lane, int depth, bool accepted, float temp, const __nv_bfloat16* anchor, const __nv_bfloat16* trunk) {
    const size_t D = static_cast<size_t>(weights_.cfg.dim), lanes = slots_.size();
    if (depth >= AF_MTP_TRACE_DEPTHS || static_cast<size_t>(lane) >= lanes || static_cast<size_t>(af_mtp_rows_) >= AF_MTP_TRACE_DEPTHS * lanes) return;
    AfMtpTraceRec& r = scratch_.h_pin_mtp_trace[af_mtp_rows_++];
    r.depth = static_cast<uint16_t>(depth);
    r.accepted = accepted ? 1 : 0;
    r.temp = temp;
    auto copy = [&](uint16_t* to, const __nv_bfloat16* from) { NC_CUDA_CHECK(cudaMemcpyAsync(to, from, D * 2, cudaMemcpyDeviceToHost, main_stream_)); };
    copy(r.h_anc, anchor);
    copy(r.h_mtp, scratch_.mtp_trace_h + (static_cast<size_t>(depth) * lanes + static_cast<size_t>(lane)) * D);
    copy(r.h_trk, trunk);
}

void NemoChonkEngine::af_mtp_trace_flush() {
    if (af_mtp_rows_ > 0) {
        NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
        // A depth that no PCA draft step wrote is still zero: another draft head ran, and its input was not recorded
        int n = 0;
        AfMtpTraceRec* r = scratch_.h_pin_mtp_trace;
        for (int i = 0; i < af_mtp_rows_; ++i) {
            if (std::all_of(r[i].h_mtp, r[i].h_mtp + AF_MTP_DIM, [](uint16_t v) { return v == 0; })) continue;
            if (n != i) r[n] = r[i];
            ++n;
        }
        af_mtp_out_.add(r, n);
        af_mtp_rows_ = 0;
    }
    NC_CUDA_CHECK(cudaMemsetAsync(scratch_.mtp_trace_h, 0, AF_MTP_TRACE_DEPTHS * slots_.size() * static_cast<size_t>(weights_.cfg.dim) * 2, main_stream_));
}

} // namespace nc
