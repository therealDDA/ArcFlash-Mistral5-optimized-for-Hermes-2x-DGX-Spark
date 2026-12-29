// Emulator regression for random stream schedules with more than one rank.
// EMU_STREAMS=rand EMU_SEED=31 tools/gpuemu/run.sh -t tests/af/emu_peer.cu
// Detect taking another rank's work inline without actually blocking a peer.
#include <cuda_runtime.h>
#include <atomic>
#include <cstdio>

extern "C" __attribute__((weak)) void gpuemu_set_devices(int);

namespace {
thread_local int caller = -1;
struct Count {
    int device;
    std::atomic<int> total{0}, foreign{0};
};
void CUDART_CB mark(void* arg) {
    auto* c = static_cast<Count*>(arg);
    if (caller >= 0 && caller != c->device) ++c->foreign;
    ++c->total;
}
} // namespace

#define CHECK(op) do { const auto rc = (op); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%s failed: %s\n", #op, cudaGetErrorString(rc)); return 2; } } while (0)

int main() {
    if (!gpuemu_set_devices) { std::puts("requires gpuemu"); return 0; }
    gpuemu_set_devices(2);
    cudaStream_t stream[2]{};
    Count counts[2]{{0}, {1}};
    constexpr int steps = 512;
    for (int d = 0; d < 2; ++d) {
        caller = d;
        CHECK(cudaSetDevice(d));
        CHECK(cudaStreamCreateWithFlags(&stream[d], cudaStreamNonBlocking));
    }
    for (int i = 0; i < steps; ++i) {
        for (int d = 0; d < 2; ++d) {
            caller = d;
            CHECK(cudaSetDevice(d));
            CHECK(cudaLaunchHostFunc(stream[d], mark, &counts[d]));
            if ((i & 7) == 7) CHECK(cudaStreamSynchronize(stream[d]));
        }
    }
    int failed = 0;
    for (int d = 0; d < 2; ++d) {
        caller = d;
        CHECK(cudaSetDevice(d));
        CHECK(cudaStreamSynchronize(stream[d]));
        CHECK(cudaStreamDestroy(stream[d]));
        std::printf("rank %d: %d callbacks, %d borrowed the other rank's calling thread\n",
                    d, counts[d].total.load(), counts[d].foreign.load());
        failed += counts[d].total != steps || counts[d].foreign != 0;
    }
    return failed != 0;
}
