// Runs N ranks inside one process: one host thread per rank, each with its own emulated GPU, stream and a connected
// nc::RdmaMesh. The mesh is the real src/rdma_mesh.cpp (bootstrap votes, queue pairs, proxy thread, start-up self tests);
// only libibverbs underneath is emulated (emu_verbs.cpp), so doorbells, rail striping and flags behave as in production.
//
//   run_ranks(2, [](int rank, int world, nc::RdmaMesh& mesh, cudaStream_t s) { launch_rdma_...(mesh.dev(), ..., s); });
#pragma once
#include "nc_rdma.h"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" __attribute__((weak)) void gpuemu_set_devices(int);     // only in libgpuemu.so

// Branches with the peer watch (RdmaMesh::arm) report a broken link through a callback; without it the engine only prints.
template <class Mesh> auto arm_mesh(Mesh& m, int r, int) -> decltype(m.arm(nullptr)) {
    return m.arm([r](const std::string& why) { std::fprintf(stderr, "rank %d: the mesh failed: %s\n", r, why.c_str()); std::fflush(nullptr); std::_Exit(96); });
}
template <class Mesh> void arm_mesh(Mesh&, int, long) {}

inline void run_ranks(int world, const std::function<void(int, int, nc::RdmaMesh&, cudaStream_t)>& fn) {
    if (gpuemu_set_devices) gpuemu_set_devices(world);
    setenv("NC_RDMA_PROXY_CPU", "-1", 0);                           // do not pin every proxy to the same CPU
    std::vector<int> hub, leaf(world, -1);
    for (int r = 1; r < world; ++r) { int sv[2]; if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) { std::perror("socketpair"); std::exit(1); } hub.push_back(sv[0]); leaf[r] = sv[1]; }
    std::vector<std::thread> th;
    for (int r = 0; r < world; ++r) th.emplace_back([&, r] {
        if (cudaSetDevice(gpuemu_set_devices ? r : 0) != cudaSuccess) { std::fprintf(stderr, "rank %d: cudaSetDevice failed\n", r); std::exit(1); }
        cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        {
            nc::RdmaMesh mesh;
            if (!mesh.init(world, r, r == 0 ? hub : std::vector<int>{}, leaf[r])) { std::fprintf(stderr, "rank %d: RdmaMesh::init failed\n", r); std::exit(1); }
            arm_mesh(mesh, r, 0);
            fn(r, world, mesh, s);
            cudaStreamSynchronize(s);
            char c = 0;                                             // everybody done before anybody tears its slab down
            if (r) { (void)!write(leaf[r], &c, 1); (void)!read(leaf[r], &c, 1); } else { for (int f : hub) (void)!read(f, &c, 1); for (int f : hub) (void)!write(f, &c, 1); }
        }
        cudaStreamDestroy(s);
    });
    for (auto& t : th) t.join();
    for (int f : hub) close(f); for (int r = 1; r < world; ++r) close(leaf[r]);
}
