// The collectives that src/rdma_mesh.cpp and src/tp_comm.cpp launch, as plain C++ on the host. Used by rdma_fault_host.mk in
// place of src/kernels/rdma_collectives.cu, so that the fault suite tests proxy, guard and shutdown under a sanitizer and in
// seconds. Each function is one operation of a stream of the fake CUDA runtime (tools/gpuemu) and follows the protocol of the
// real kernels word by word: doorbell, arrival flags compared with !=, acknowledgements, and rs_tx_done before a bank is
// reused. The arithmetic is simple and is no reference for the kernels.
#include "af_rdma_order.h"
#include "nc_rdma.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <unistd.h>
#include <vector>

namespace nc {
namespace {

using Ch = RdmaDevChannel;

void on_stream(cudaStream_t s, std::function<void()> f) {
    cudaLaunchHostFunc(s, [](void* p) { auto* g = static_cast<std::function<void()>*>(p); (*g)(); delete g; }, new std::function<void()>(std::move(f)));
}
uint64_t load(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
template <class F> void spin(F ok) { for (int i = 0; !ok(); ++i) if (i > 200) usleep(20); }
uint64_t next(const Ch& c) { return load(reinterpret_cast<const uint64_t*>(c.seq)) + 1; }
void finish(const Ch& c, uint64_t s) { __atomic_store_n(reinterpret_cast<uint64_t*>(c.seq), s, __ATOMIC_RELEASE); }
uint8_t* src(const Ch& c, uint64_t s, int rank) { return c.src[s % RDMA_SLOTS][rank]; }
bool dual(const Ch& c, uint32_t n) { return c.num_rails >= 2 && n >= c.dual_rail_bytes; }

void post(const Ch& c, uint64_t s, uint32_t nbytes, uint32_t op) {
    RdmaFlag* f = c.post[s % RDMA_SLOTS];
    __atomic_store_n(&f->nbytes, nbytes, __ATOMIC_RELAXED);
    __atomic_store_n(&f->op, op, __ATOMIC_RELAXED);
    __atomic_store_n(&f->seq, s, __ATOMIC_RELEASE);
}
void wait_flag(const Ch& c, uint64_t s, int peer, bool both) {
    for (int r = 0; r < (both ? 2 : 1); ++r) spin([&] { return load(&c.wait[s % RDMA_SLOTS][peer][r]->seq) == s; });
}
void wait_own(const Ch& c, uint64_t s) { spin([&] { return load(&c.post[s % RDMA_SLOTS]->seq) == s; }); }
void wait_all(const Ch& c, uint64_t s, bool both) {
    wait_own(c, s);
    for (int p = 0; p < c.world; ++p) if (p != c.rank) wait_flag(c, s, p, both);
}
// All-gather of one message: `mine` has nbytes, afterwards src(c, s, p) holds the message of rank p.
uint64_t gather(const Ch& c, const void* mine, uint32_t nbytes, uint32_t flags = 0) {
    const uint64_t s = next(c);
    std::memcpy(src(c, s, c.rank), mine, nbytes);
    post(c, s, nbytes, RDMA_OP_ALLREDUCE | flags);
    wait_all(c, s, flags == 0 && dual(c, nbytes));
    return s;
}
void add(float& a, float b) { a += b; }
float  get(const float* p, size_t i) { return p[i]; }
float  get(const __nv_bfloat16* p, size_t i) { return __bfloat162float(p[i]); }
void   put(float* p, size_t i, float v) { p[i] = v; }
void   put(__nv_bfloat16* p, size_t i, float v) { p[i] = __float2bfloat16(v); }

template <class T> void sum_all(const Ch& c, const T* in, T* out, size_t n) {
    for (size_t o = 0; o < n;) {
        const size_t k = std::min(n - o, c.cap / sizeof(T));
        const uint64_t s = gather(c, in + o, static_cast<uint32_t>(k * sizeof(T)));
        for (size_t i = 0; i < k; ++i) {
            float v = 0.0f;
            for (int p = 0; p < c.world; ++p) add(v, get(reinterpret_cast<const T*>(src(c, s, p)), i));
            put(out + o, i, v);
        }
        finish(c, s);
        o += k;
    }
}

// Reduce-scatter on one sequence number, all-gather on the next. The bank s & 1 of rs_tx is free once the NIC has completed
// the reduce-scatter that used it last.
void rs_ag(const Ch& c, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n) {
    const size_t W = static_cast<size_t>(c.world), cap = c.cap / 2;
    std::vector<float> acc;
    uint64_t last[2] = {0, 0};
    for (size_t o = 0; o < n;) {
        const size_t m = std::min(n - o, W * cap), q = (m + W - 1) / W;
        const auto   part = [&](size_t p) { return std::min(q, m > p * q ? m - p * q : 0); };
        const auto   nb   = static_cast<uint32_t>(q * 2);
        const size_t me   = static_cast<size_t>(c.rank);
        uint64_t     s    = next(c);
        const int    bank = static_cast<int>(s & 1);
        spin([&] { return load(c.rs_tx_done[bank]) >= last[bank]; });
        for (size_t p = 0; p < W; ++p) if (p != me) std::memcpy(c.rs_tx[bank][p], in + o + p * q, part(p) * 2);
        post(c, s, nb, RDMA_OP_RS | RDMA_FLAG_SIGNAL_TX);
        last[bank] = s;
        wait_all(c, s, dual(c, nb));
        acc.assign(part(me), 0.0f);
        for (size_t p = 0; p < W; ++p) {
            const auto* v = p == me ? in + o + me * q : reinterpret_cast<const __nv_bfloat16*>(src(c, s, static_cast<int>(p)));
            for (size_t i = 0; i < acc.size(); ++i) acc[i] += __bfloat162float(v[i]);
        }
        finish(c, s);
        std::vector<__nv_bfloat16> mine(q);
        for (size_t i = 0; i < acc.size(); ++i) mine[i] = __float2bfloat16(acc[i]);
        s = gather(c, mine.data(), nb);
        for (size_t p = 0; p < W; ++p) std::memcpy(out + o + p * q, src(c, s, static_cast<int>(p)), part(p) * 2);
        finish(c, s);
        o += m;
    }
}

void rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int D, float eps) {
    double ss = 0.0;
    for (int i = 0; i < D; ++i) ss += static_cast<double>(__bfloat162float(x[i])) * __bfloat162float(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + eps);
    for (int i = 0; i < D; ++i) out[i] = __float2bfloat16(__bfloat162float(x[i]) * inv * __bfloat162float(w[i]));
}

struct Best { float v; int32_t id; };
Best best_of(const float* x, int n, int base) {
    const int i = static_cast<int>(std::max_element(x, x + n) - x);
    return {x[i], base + i};
}

} // namespace

void launch_rdma_allreduce_bf16(const Ch& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t s) {
    on_stream(s, [=] { sum_all(ch, in, out, n); });
}
void launch_rdma_allreduce_f32(const Ch& ch, const float* in, float* out, size_t n, cudaStream_t s) {
    on_stream(s, [=] { sum_all(ch, in, out, n); });
}
void launch_rdma_allreduce_bf16_rs_ag(const Ch& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t s, size_t, size_t,
                                      cudaEvent_t split, size_t, cudaEvent_t early) {
    on_stream(s, [=] { rs_ag(ch, in, out, n); });
    for (cudaEvent_t e : {split, early}) if (e != nullptr) cudaEventRecord(e, s);
}
// The same call with the event list of AF_AR_TRAIN (stream trunk). nc_rdma.h declares one of the two, the other is never called.
void launch_rdma_allreduce_bf16_rs_ag(const Ch& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t s, size_t, size_t,
                                      cudaEvent_t split, size_t, cudaEvent_t early, const size_t*, const cudaEvent_t* train, int n_train) {
    on_stream(s, [=] { rs_ag(ch, in, out, n); });
    for (cudaEvent_t e : {split, early}) if (e != nullptr) cudaEventRecord(e, s);
    for (int i = 0; train != nullptr && i < n_train; ++i) cudaEventRecord(train[i], s);
}
void launch_rdma_broadcast_bytes(const Ch& ch, void* buf, size_t n, cudaStream_t st) {
    on_stream(st, [=] {
        for (size_t o = 0; o < n; o += ch.cap) {
            const auto     nb = static_cast<uint32_t>(std::min<size_t>(ch.cap, n - o));
            const uint64_t s  = next(ch);
            uint8_t*       b  = static_cast<uint8_t*>(buf) + o;
            if (ch.rank == 0) {
                std::memcpy(src(ch, s, 0), b, nb);
                post(ch, s, nb, RDMA_OP_BCAST);
                wait_all(ch, s, false);                  // the acknowledgements
            } else {
                wait_flag(ch, s, 0, dual(ch, nb));       // waits before it posts
                std::memcpy(b, src(ch, s, 0), nb);
                post(ch, s, 0, RDMA_OP_BCAST_ACK);
            }
            finish(ch, s);
        }
    });
}
// Workers send to rank 0 only, which acknowledges after it has read everything
static void to_root(const Ch& ch, const void* mine, uint32_t nb, uint32_t flags, const std::function<void(int, const uint8_t*)>& take) {
    const uint64_t s = next(ch);
    if (ch.rank != 0) {
        std::memcpy(src(ch, s, ch.rank), mine, nb);
        post(ch, s, nb, RDMA_OP_GATHER_ROOT | flags);
        wait_own(ch, s);
        wait_flag(ch, s, 0, false);
    } else {
        for (int p = 1; p < ch.world; ++p) wait_flag(ch, s, p, flags == 0 && dual(ch, nb));
        take(0, static_cast<const uint8_t*>(mine));
        for (int p = 1; p < ch.world; ++p) take(p, src(ch, s, p));
        post(ch, s, 0, RDMA_OP_GATHER_ACK);
    }
    finish(ch, s);
}
void launch_rdma_gather_rows_f32_to_root(const Ch& ch, const float* in, float* out, int T, int cols, cudaStream_t st) {
    on_stream(st, [=] {
        const size_t C = static_cast<size_t>(cols), W = static_cast<size_t>(ch.world);
        for (int t = 0; t < T; ++t)
            to_root(ch, in + t * C, static_cast<uint32_t>(C * 4), 0, [&](int p, const uint8_t* m) { std::memcpy(out + (t * W + p) * C, m, C * 4); });
    });
}
void launch_rdma_sharded_argmax_f32(const Ch& ch, const float* in, int T, int cols, float*, int32_t*, int32_t* out, cudaStream_t st) {
    on_stream(st, [=] {
        std::vector<Best> mine(T), top(T, Best{-INFINITY, -1});
        for (int t = 0; t < T; ++t) mine[t] = best_of(in + static_cast<size_t>(t) * cols, cols, ch.rank * cols);
        to_root(ch, mine.data(), static_cast<uint32_t>(T * sizeof(Best)), RDMA_FLAG_FORCE_1RAIL, [&](int, const uint8_t* m) {
            const auto* b = reinterpret_cast<const Best*>(m);
            for (int t = 0; t < T; ++t) if (b[t].v > top[t].v) top[t] = b[t];
        });
        if (ch.rank == 0) for (int t = 0; t < T; ++t) out[t] = top[t].id;
    });
}
// One stream launches everything here, so the channel needs no owner
void rdma_order_adopt(const Ch&) {}
void rdma_order_drop(const Ch&) {}

void launch_rdma_post_moe_proj(const Ch& ch, const __nv_bfloat16* lat, const float* rtr, int T, int L, int E, cudaStream_t st) {
    on_stream(st, [=] {                                  // posts, and leaves waiting and finishing to the next one
        const uint64_t s = next(ch);
        const size_t   a = static_cast<size_t>(T) * L * 2, b = static_cast<size_t>(T) * E * 4;
        std::memcpy(src(ch, s, ch.rank), lat, a);
        std::memcpy(src(ch, s, ch.rank) + a, rtr, b);
        post(ch, s, static_cast<uint32_t>(a + b), RDMA_OP_ALLREDUCE);
    });
}
void launch_rdma_wait_unpack_moe_proj(const Ch& ch, __nv_bfloat16* lat, float* rtr, int T, int L, int E, cudaStream_t st, bool) {
    on_stream(st, [=] {
        const uint64_t s = next(ch);
        const size_t   a = static_cast<size_t>(T) * L * 2, b = static_cast<size_t>(T) * E * 4, W = static_cast<size_t>(ch.world);
        wait_all(ch, s, dual(ch, static_cast<uint32_t>(a + b)));
        for (size_t p = 0; p < W; ++p) for (int t = 0; t < T; ++t) {
            const uint8_t* m = src(ch, s, static_cast<int>(p));
            std::memcpy(lat + (t * W + p) * L, m + static_cast<size_t>(t) * L * 2, static_cast<size_t>(L) * 2);
            std::memcpy(rtr + (t * W + p) * E, m + a + static_cast<size_t>(t) * E * 4, static_cast<size_t>(E) * 4);
        }
        finish(ch, s);
    });
}
void launch_rdma_ar_ag_add2_rmsnorm(const Ch& ch, const __nv_bfloat16* shared, const __nv_bfloat16* routed, __nv_bfloat16* res,
                                    const __nv_bfloat16* w, __nv_bfloat16* out, int T, int D, float eps, cudaStream_t st, const void*, uint32_t) {
    on_stream(st, [=] {
        const int    Dl = D / ch.world;
        const size_t a  = static_cast<size_t>(T) * D;
        std::vector<__nv_bfloat16> mine(shared, shared + a);
        mine.insert(mine.end(), routed, routed + static_cast<size_t>(T) * Dl);
        const uint64_t s = gather(ch, mine.data(), static_cast<uint32_t>(mine.size() * 2));
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < D; ++d) {
                const size_t i = static_cast<size_t>(t) * D + d;
                float v = __bfloat162float(res[i]) + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(src(ch, s, d / Dl))[a + static_cast<size_t>(t) * Dl + d % Dl]);
                for (int p = 0; p < ch.world; ++p) v += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(src(ch, s, p))[i]);
                res[i] = __float2bfloat16(v);
            }
            rmsnorm(res + static_cast<size_t>(t) * D, w, out + static_cast<size_t>(t) * D, D, eps);
        }
        finish(ch, s);
    });
}
void launch_rdma_ag_rmsnorm(const Ch& ch, const __nv_bfloat16* in, __nv_bfloat16* full, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int D,
                            float eps, cudaStream_t st, const void*, uint32_t) {
    on_stream(st, [=] {
        const size_t   W = static_cast<size_t>(ch.world), Dl = static_cast<size_t>(D) / W;
        const uint64_t s = gather(ch, in, static_cast<uint32_t>(T * Dl * 2));
        for (int t = 0; t < T; ++t) {
            for (size_t p = 0; p < W; ++p) std::memcpy(full + (t * W + p) * Dl, src(ch, s, static_cast<int>(p)) + t * Dl * 2, Dl * 2);
            rmsnorm(full + static_cast<size_t>(t) * D, w, out + static_cast<size_t>(t) * D, D, eps);
        }
        finish(ch, s);
    });
}
void launch_rdma_ar_rmsnorm(const Ch& ch, const __nv_bfloat16* in, __nv_bfloat16* res, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int D,
                            float eps, cudaStream_t st, const void*, uint32_t) {
    on_stream(st, [=] {
        std::vector<__nv_bfloat16> sum(static_cast<size_t>(T) * D);
        sum_all(ch, in, sum.data(), sum.size());
        if (res != nullptr) for (size_t i = 0; i < sum.size(); ++i) res[i] = sum[i] = __float2bfloat16(__bfloat162float(res[i]) + __bfloat162float(sum[i]));
        for (int t = 0; t < T; ++t) rmsnorm(&sum[static_cast<size_t>(t) * D], w, out + static_cast<size_t>(t) * D, D, eps);
    });
}
void launch_rdma_dsa_topk_allgather(const Ch& ch, int32_t* idx, int topk, const DsaSpRound* rounds, int n, bool u16, cudaStream_t st) {
    on_stream(st, [=, rd = std::vector<DsaSpRound>(rounds, rounds + n)] {
        const size_t K = static_cast<size_t>(topk);
        std::vector<uint8_t> mine;
        for (const DsaSpRound& r : rd) {
            mine.assign(static_cast<size_t>(r.xfer_rows) * K * (u16 ? 2 : 4), 0);
            const auto each = [&](int rank, const auto& f) {
                for (size_t i = 0; i < static_cast<size_t>(r.row_len[rank]) * K; ++i) f(i, idx[static_cast<size_t>(r.row_off[rank]) * K + i]);
            };
            each(ch.rank, [&](size_t i, int32_t v) { if (u16) reinterpret_cast<uint16_t*>(mine.data())[i] = static_cast<uint16_t>(v); else reinterpret_cast<int32_t*>(mine.data())[i] = v; });
            const uint64_t s = gather(ch, mine.data(), static_cast<uint32_t>(mine.size()));
            for (int p = 0; p < ch.world; ++p) {
                const uint8_t* m = src(ch, s, p);
                each(p, [&](size_t i, int32_t& v) {
                    if (!u16) { v = reinterpret_cast<const int32_t*>(m)[i]; return; }
                    const uint16_t x = reinterpret_cast<const uint16_t*>(m)[i];
                    v = x == 0xFFFFu ? -1 : x;
                });
            }
            finish(ch, s);
        }
    });
}
void launch_rdma_dist_global_max_f32(const Ch& ch, const float* in, int T, int cols, float* tm, int32_t* ta, int stride, cudaStream_t st) {
    on_stream(st, [=] {
        std::vector<Best> mine(T);
        for (int t = 0; t < T; ++t) mine[t] = best_of(in + static_cast<size_t>(t) * cols, cols, ch.rank * cols);
        const uint64_t s = gather(ch, mine.data(), static_cast<uint32_t>(T * sizeof(Best)), RDMA_FLAG_FORCE_1RAIL);
        for (int t = 0; t < T; ++t) {
            Best b{-INFINITY, -1};
            for (int p = 0; p < ch.world; ++p) { const Best x = reinterpret_cast<const Best*>(src(ch, s, p))[t]; if (x.v > b.v) b = x; }
            tm[static_cast<size_t>(t) * stride] = b.v;
            ta[static_cast<size_t>(t) * stride] = b.id;
        }
        finish(ch, s);
    });
}
void launch_rdma_dist_draft_allgather(const Ch& ch, const RdmaSparsePair* pairs, const int32_t* cnts, const int32_t* slots, int B, int max_k, int sparse_k,
                                      int32_t* ids, double* probs, int32_t* counts, cudaStream_t st) {
    on_stream(st, [=] {
        const size_t a = static_cast<size_t>(B) * 8, b = static_cast<size_t>(B) * max_k * sizeof(RdmaSparsePair);
        std::vector<uint8_t> mine(a + b, 0);
        std::memcpy(mine.data(), cnts, static_cast<size_t>(B) * 4);
        std::memcpy(mine.data() + a, pairs, b);
        const uint64_t s = gather(ch, mine.data(), static_cast<uint32_t>(mine.size()), RDMA_FLAG_FORCE_1RAIL);
        for (int r = 0; r < B; ++r) {
            if (slots[r] < 0) continue;
            int n = 0;
            for (int p = 0; p < ch.world; ++p) {
                const auto* pc = reinterpret_cast<const int32_t*>(src(ch, s, p));
                const auto* pp = reinterpret_cast<const RdmaSparsePair*>(src(ch, s, p) + a) + static_cast<size_t>(r) * max_k;
                // After a failure the message is stale memory: a wrong count must not write past the end
                for (int i = 0; i < std::min(std::max(pc[r], 0), max_k) && n < sparse_k; ++i, ++n) {
                    ids[static_cast<size_t>(slots[r]) * sparse_k + n]   = pp[i].id;
                    probs[static_cast<size_t>(slots[r]) * sparse_k + n] = pp[i].val;
                }
            }
            counts[slots[r]] = n;
        }
        finish(ch, s);
    });
}

} // namespace nc
