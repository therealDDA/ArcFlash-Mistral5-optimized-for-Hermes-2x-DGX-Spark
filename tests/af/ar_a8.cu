// Two emulated RDMA ranks. Compare both fused quantizers and the plain
// BF16 read. Recompute FQ5 sums directly from signed bytes and float scales.
// tools/gpuemu/run.sh -t tests/af/ar_a8.cu -- [--all]
#include "af_knobs.h"
#include "seq_test_util.h"
#include <pthread.h>

using namespace nc;
using namespace seqtest;
namespace {
pthread_barrier_t ready;
bool full_sweep = false;
std::atomic<int> distinguished{0};

struct Out {
    Buf<bf16> wide, latent, normed;
    Buf<uint32_t> q;
    Buf<float> scale, sum, zero;

    Out(const std::vector<bf16>& w, const std::vector<bf16>& l, int t, int d, int poison)
        : wide(w), latent(l), normed(t*d, poison), q(t*d/4, poison), scale(t*d/128, poison), sum(t, poison), zero(t, poison) {}
    size_t guards() const {
        return wide.guard() + latent.guard() + normed.guard() + q.guard() + scale.guard() + sum.guard() + zero.guard();
    }
};

template<class T> bool differs(const Buf<T>& a, const Buf<T>& b) {
    return a.n && std::memcmp(a.get().data(), b.get().data(), a.n * sizeof(T)) != 0;
}

float reference(const uint32_t* q, const float* scale, int blocks, int warps) {
    float partial[16]{};
    for (int b = 0; b < blocks; ++b) {
        int sum = 0;
        for (int i = 0; i < 128; ++i) {
            const int byte = (q[32*b+i/4] >> (8*(i%4))) & 255;
            sum += byte < 128 ? byte : byte - 256;
        }
        partial[b%warps] = std::fma(scale[b], static_cast<float>(sum), partial[b%warps]);
    }
    float result = 0;
    for (int i = 0; i < warps; ++i) result += partial[i];
    return result;
}

void run(int rank, const RdmaDevChannel& ch, cudaStream_t s, int t, int d, int l, bool signs) {
    const std::string tag = "T=" + std::to_string(t) + " D=" + std::to_string(d) + " L=" + std::to_string(l) +
                            " signs=" + std::to_string(signs) + " ";
    const auto wide = rnd16(t*3*d, 100+t), latent = rnd16(t*l, 7+rank);
    Buf<bf16> partial(rnd16(t*d, 11+rank)), write(rnd16(3, 13)), retention(rnd16(3, 17)), read(rnd16(3, 19));
    Buf<bf16> weight(rnd16(d, 23, 0.09f, 1.f));
    Buf<uint32_t> sign(rnd32(d/32, 29));
    Out plain(wide, latent, t, d, 0x12), base(wide, latent, t, d, 0x35), exact(wide, latent, t, d, 0x47),
        only(wide, latent, t, d, 0x59), no_sum(wide, latent, t, d, 0x6a);
    const auto base_norm = base.normed.get(), only_norm = only.normed.get();
    const auto unused = no_sum.sum.get(), unused_zero = no_sum.zero.get();
    RdmaPfPlan plan{};
    const auto launch = [&](Out& y, bool fuse, bool emit, bool need_sum) {
        RdmaFitqA8Out a{signs ? sign.p : nullptr, y.q.p, y.scale.p,
                        need_sum ? y.sum.p : nullptr, need_sum ? y.zero.p : nullptr};
        launch_rdma_fused_allreduce_wide_residual(ch, y.wide, partial, nullptr, l ? y.latent.p : nullptr, l,
            write, retention, 0.5f, read, weight, emit ? y.normed.p : nullptr, nullptr, nullptr, nullptr,
            t, d, 3, 1e-5f, s, nullptr, 0, false, &plan, nullptr, fuse ? &a : nullptr);
        CK(cudaStreamSynchronize(s));
    };
    // Both emulated ranks share the registry. Change BOOT values only
    // between complete launches, with both threads at the same boundary.
    for (int on : {0, 1}) {
        pthread_barrier_wait(&ready);
        if (!rank && !af_set(AfKnob::AF_AR_A8_EXACT, on)) std::exit(2);
        pthread_barrier_wait(&ready);
        if (!on) {
            launch(plain, false, true, false);
            launch(base, true, true, true);
        } else {
            launch(exact, true, true, true);
            launch(only, true, false, true);
            launch(no_sum, true, true, false);
        }
    }
    size_t bad = plain.guards();
    for (auto* y : {&base, &exact, &only, &no_sum})
        bad += y->guards() + differs(plain.wide, y->wide) + differs(plain.latent, y->latent) +
               differs(base.q, y->q) + differs(base.scale, y->scale);
    check(rank, tag+"guards, wide, latent, codes and scales", bad);
    check(rank, tag+"BF16 output and null destinations",
          differs(plain.normed, exact.normed) + differs(plain.normed, no_sum.normed) +
          (hash_of(base_norm) != hash_of(base.normed.get())) + (hash_of(only_norm) != hash_of(only.normed.get())) +
          (unused != no_sum.sum.get()) + (unused_zero != no_sum.zero.get()));
    const auto codes = exact.q.get();
    const auto scales = exact.scale.get(), sums = exact.sum.get(), original = base.sum.get();
    bad = differs(exact.sum, only.sum);
    for (int row = 0; row < t; ++row) {
        const float r8 = reference(codes.data()+row*d/4, scales.data()+row*d/128, d/128, 8);
        const float r16 = reference(codes.data()+row*d/4, scales.data()+row*d/128, d/128, 16);
        bad += std::memcmp(&r8, &original[row], sizeof(float)) != 0;
        bad += std::memcmp(&r16, &sums[row], sizeof(float)) != 0;
        distinguished += r8 != r16;
    }
    for (auto* y : {&base, &exact, &only})
        for (float zero : y->zero.get()) bad += zero != 0.0f || std::signbit(zero);
    check(rank, tag+"8 and 16 partials, optional zero output", bad);
    same_on_ranks(tag+"sums", hash_of(sums));
    same_on_ranks(tag+"codes", hash_of(codes));
}

void worker(int rank, int, RdmaMesh& mesh, cudaStream_t s) {
    run(rank, mesh.dev(), s, 1, 5632, 0, false);
    run(rank, mesh.dev(), s, 3, 5632, 1536, true);
    if (full_sweep) for (int t : {2, 8, 16, 17, 32}) {
        run(rank, mesh.dev(), s, t, 5632, 0, true);
        run(rank, mesh.dev(), s, t, 5632, 1536, false);
    }
}
} // namespace

int main(int argc, char** argv) {
    full_sweep = argc == 2 && std::string(argv[1]) == "--all";
    if (!full_sweep && argc != 1) return 2;
    if (af(AF_AR_A8_EXACT) || pthread_barrier_init(&ready, nullptr, 2)) return 2;
    run_ranks(2, worker);
    pthread_barrier_destroy(&ready);
    std::printf("Rank rows distinguishing the two sums: %d\n", int(distinguished));
    check(0, "negative control", distinguished == 0);
    return finish();
}
