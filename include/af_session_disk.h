#pragma once
// The engine's side of the session tier (af_session_tier.h): what goes to disk, which queued requests wait for a read, and who owns
// the pages meanwhile. With AF_SESSION_DISK=0 the engine holds a null pointer and every hook returns at once.
//
// Rank 0 uses this on the scheduler thread. Rank 1 only follows the three commands AF_TIER_*. The rules for memory:
// - A prefix that is being copied to disk is pinned until both ranks have copied it.
// - A prefix that is being read has len 0, holds its pages and is pinned until both ranks are done with it.
// - When the pool runs out, disk work gives its pages back before any session has to wait (af_disk_yield).

#include "af_session_tier.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <vector>

namespace nc {

struct KvPagePool;
struct PrefixCheckpoint;

// Streams, events and copies for the tier
class CudaTierGpu : public TierGpu {
public:
    CudaTierGpu(int device, const KvPagePool& pool, const std::vector<PrefixCheckpoint>& entries, cudaStream_t main_stream);
    ~CudaTierGpu() override;
    void attach() override;
    uint8_t* alloc_host(size_t bytes) override;
    void mark(int ticket) override;
    void join(Lane lane) override;
    void begin(Lane lane, int ticket) override;
    void gather(Lane lane, const uint32_t* phys, int n, uint8_t* dst, size_t stride) override;
    void scatter(Lane lane, const uint8_t* src, size_t stride, const uint32_t* phys, int n) override;
    void state(Lane lane, int entry, SessSection what, uint64_t off, uint8_t* host, size_t n, bool to_host) override;
    void fence(Lane lane, int buf) override;
    void wait(Lane lane, int buf) override;
    bool sound() const override;
    size_t host_bytes() const { return host_bytes_; }

private:
    struct Entry { uint8_t* part[3]; };  // convolution, recurrent state, last hidden row
    int device_;
    uint8_t *kv_, *idx_;
    int layer_pages_, num_layers_;
    std::vector<Entry> entries_;
    cudaStream_t main_, lane_[2] = {};
    cudaEvent_t ready_[TIER_TICKETS] = {}, fence_[2][TIER_BUFFERS] = {}, tail_[2] = {};
    void* host_ = nullptr;
    size_t host_bytes_ = 0;
};

// Disk state of a stored prefix, in PrefixCheckpoint::af_disk
enum class DiskCopy : uint8_t { NO, WANTED, WRITING, STORED, READING };

// Of a queued request, in ConcurrentRequest::af_q.disk
struct AfDiskAsk {
    // Something longer than in RAM is on disk, but the read cannot start yet: WAIT because of the disk, and others may pass meanwhile.
    // PAGES because the pool is full. The request then keeps its place in line, as one without session files does.
    enum State : uint8_t { OPEN, WAIT, PAGES, READING, DONE } state = OPEN;
    uint64_t tier_epoch = 0, ram_epoch = 0;  // of the last lookup without a result
    uint64_t job = 0;
    int pages = 0;                           // pool pages it will need besides those of its prefix
    int gain = 0;                            // PAGES: tokens that the read saves
    int tries = 0, yields = 0;               // reads that found a damaged file, and reads that gave their pages back
    std::chrono::steady_clock::time_point since{};       // WAIT, READING: when it began to wait for the disk
    std::chrono::steady_clock::time_point cold_since{};  // PAGES: since when it could be computed instead
    std::vector<Key16>    keys;              // of the pages of its prompt
    std::vector<SessSpan> spans;
};

struct AfSessionDisk {
    using Clock = std::chrono::steady_clock;
    struct Write { uint64_t job; int entry; bool copied; };  // entry -1: gone from RAM
    struct Read  { uint64_t job; int entry; CkptRef ref; int len; bool ready; Clock::time_point since; };  // ready: waits for its requests to start

    std::unique_ptr<CudaTierGpu> gpu;
    std::unique_ptr<SessionTier> tier;
    std::vector<Write> writes;
    std::vector<Read>  reads;
    uint64_t numerics = 0;          // of the settings that the stored bytes were computed with
    bool keep_all = false, off = false, closing = false;
    std::vector<uint64_t> yielded;  // reads that gave their pages back since the last round
    Clock::time_point start_by{};   // requests wait until then for a tier that is still starting
    Clock::time_point quiet_until{};  // no new reads, because one had to give its pages back
    Clock::time_point read_end{};   // of the last read that came to its end, so the disk works
    Clock::time_point read_gone{};  // when a read was last given up
    std::atomic<bool> woken{false}, busy{false};
    std::atomic<int>  pinned{0};
    std::atomic<int>  missed{0};    // prefixes that had to leave RAM before they were written
    ~AfSessionDisk() { if (tier) tier->stop(); }
};

// Digest of all settings that change what a prefill or a decode step stores
uint64_t af_session_numerics();

} // namespace nc
