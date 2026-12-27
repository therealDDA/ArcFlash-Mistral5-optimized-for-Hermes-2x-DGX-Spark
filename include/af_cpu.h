#pragma once
// CPU placement and page locking for the RDMA proxy thread. Host code only.

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace nc {

// CPU of the proxy thread: NC_RDMA_PROXY_CPU, default 5 as upstream. Negative: not pinned.
int af_proxy_cpu();

// Takes `cpu` out of the affinity mask of the calling thread. Threads created later inherit the mask, so call it at the start
// of main(), before CUDA starts its threads. Leaves the mask alone and returns false when nothing else would be left.
bool af_cpu_fence(int cpu);

// "CPU 5 (capacity 1024 of 1024)": tells a big core from a little one.
std::string af_describe_cpu(int cpu);

// Locks what a pinned busy loop touches: code and writable data of this program, libc and the verbs libraries, the used part
// of the calling thread's stack plus 256 KiB, and `extra`. Returns the number of bytes locked; `failed` counts ranges that
// could not be locked (RLIMIT_MEMLOCK).
size_t af_lock_hot_pages(const std::vector<std::pair<const void*, size_t>>& extra, int* failed = nullptr);

} // namespace nc
