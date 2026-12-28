#pragma once
// The NVMe tier of stored prefixes: writes checkpoints after they were published in RAM and reads them back while a request waits
// in the queue. Every rank stores its own part. Host only: the device is behind TierGpu, so tests run the real code without one.
//
// Threads of each rank: one writer, one reader, one that serves the connection between the ranks, and a few for file I/O. The
// scheduler (rank 0) and the command loop (rank 1) only start and cancel jobs. They never wait for a file, a thread or the other
// rank. Jobs start through the engine's command channel, because their place in the order of GPU work matters; everything
// else goes over a separate TCP connection.
//
// Who may touch what: the pages and buffers of a job belong to it until its COPIED or RESTORED event, or until cancel() returns.
// After cancel() no thread launches GPU work for the job any more, and work of the main stream that is launched later runs after
// what was launched before. Rank 1 gets the cancel through the command channel, so the same holds there.

#include "af_session_index.h"
#include "af_session_store.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace nc {

// The device as the tier sees it. WRITE and READ are two streams; a fence belongs to one staging buffer of a stream.
class TierGpu {
public:
    enum Lane { WRITE = 0, READ = 1 };
    virtual ~TierGpu() = default;
    virtual uint8_t* alloc_host(size_t bytes) = 0;       // pinned, aligned to a file block, freed with the object
    virtual void attach() {}                             // called first on every tier thread
    // Command thread
    virtual void mark(int ticket) = 0;                   // the point in the main stream that a job has to wait for
    virtual void join(Lane lane) = 0;                    // later work of the main stream runs after everything the lane has queued
    // Tier threads, serialized per lane by the caller except wait()
    virtual void begin(Lane lane, int ticket) = 0;       // later work of the lane runs after the marked point
    virtual void gather(Lane lane, const uint32_t* phys, int n, uint8_t* dst, size_t stride) = 0;
    virtual void scatter(Lane lane, const uint8_t* src, size_t stride, const uint32_t* phys, int n) = 0;
    virtual void state(Lane lane, int entry, SessSection what, uint64_t off, uint8_t* host, size_t n, bool to_host) = 0;
    virtual void fence(Lane lane, int buf) = 0;
    virtual void wait(Lane lane, int buf) = 0;           // host waits until the work before the fence has completed
    virtual bool sound() const { return true; }          // false once the other rank is lost, because the GPU then computes without its data
};
constexpr int TIER_TICKETS = 64;  // jobs alive at a time, at most
constexpr int TIER_BUFFERS = 64;  // staging buffers per lane, at most

struct TierConfig {
    std::string dir;
    SessShape   shape;
    int         page_capacity = 0;
    uint64_t    budget = 0, floor = 0;   // bytes per rank, and bytes to leave free on the file system
    int         lanes = 4, dedup = 1, max_writes = 4, max_restores = 2;
    size_t      staging = 128u << 20;
    std::string cpus;                    // for example "5-9,15"
    int         listen_fd = -1;          // rank 0 with two ranks: accepts rank 1 here
    std::string host;                    // rank 1: where rank 0 listens
    int         port = 0;
    int         connect_ms = 600000;
    SessFs*     fs = nullptr;            // null: the real one
    // Text that has to be equal on all ranks, and this rank's own part. Runs on a tier thread, because it reads the model files.
    // Returns "" or why there can be no store.
    std::function<std::string(std::string& common, std::string& own)> identity;
};

enum class TierErr : int { NONE = 0, CANCELLED, SKIPPED, IO, DAMAGED, FULL, LINK, OFF };
const char* tier_err_name(TierErr e);

struct TierRestored {
    std::vector<int32_t>  tokens;
    std::vector<SessSpan> spans;
    uint8_t  kind = 0, mtp_valid = 0;
    uint32_t mode_tag = 0;
};

struct TierEvent {
    enum Type { READY, COPIED, STORED, NOT_STORED, RESTORED, NOT_RESTORED, OFF } type;
    uint64_t job = 0;
    TierErr  err = TierErr::NONE;
    std::shared_ptr<TierRestored> data;  // RESTORED
};

struct TierStats {
    uint64_t checkpoints = 0, segments = 0, bytes = 0;
    uint64_t writes = 0, write_failures = 0, write_bytes = 0;
    uint64_t restores = 0, restore_failures = 0, restored_tokens = 0, evicted = 0;
    double   restore_ms = 0;
    int      jobs = 0;
    bool     ready = false;
};

class SessionTier {
public:
    struct Persist {
        int entry = 0;
        std::vector<int32_t>  tokens;
        std::vector<SessSpan> spans;
        uint8_t  kind = 0, mtp_valid = 0;
        uint32_t mode_tag = 0;
        std::vector<uint32_t> phys;  // pages of the entry, the last one is not sealed
        std::vector<uint64_t> uids;  // which contents each of them holds: a page gets a new uid when it is allocated
    };
    struct Hit { CkptRef ref; int len = 0; };

    // `wake` is called from tier threads after an event was added
    SessionTier(const TierConfig& cfg, TierGpu& gpu, std::function<void()> wake);
    ~SessionTier();
    void start();
    void stop();  // waits for the I/O that is running. Unfinished jobs are dropped, which the next start cleans up

    bool ready() const { return ready_.load(std::memory_order_acquire); }
    bool idle() const;         // no job is queued or running, and no file waits to be deleted
    uint64_t epoch() const { return epoch_.load(std::memory_order_acquire); }  // changes when find() may answer differently
    TierStats stats() const;

    // --- rank 0, scheduler thread ---
    bool can_persist() const;
    bool can_restore() const;
    // Starts writing. Returns the job, or 0 if there is no room for another one. The caller tells rank 1 at once.
    uint64_t persist(Persist&& what);
    bool find(const std::vector<Key16>& keys, const int32_t* tokens, int n, const std::vector<SessSpan>& spans, int longer_than, Hit& out) const;
    // For every sealed page of a checkpoint the physical page in RAM with exactly these bytes, or -1
    std::vector<int64_t> resident(const CkptRef& ref, const std::vector<uint64_t>& page_uid, const std::vector<uint32_t>& refcount) const;
    // Starts reading into `phys`, except the pages that `skip` marks. `uids` are those of the pages.
    uint64_t restore(const CkptRef& ref, int entry, const std::vector<uint32_t>& phys, const std::vector<uint8_t>& skip, const std::vector<uint64_t>& uids);
    // The text turned out to be damaged. No checkpoint that it starts with is found any more, also none that is being written now, and
    // nothing new refers to their pages. The files go soon, on both ranks. Returns the ones that were stored: the caller cancels
    // their reads.
    std::vector<CkptRef> forget(const std::vector<int32_t>& tokens, const std::vector<SessSpan>& spans);
    std::vector<TierEvent> poll();

    // --- rank 1, command thread ---
    void follow_persist(uint64_t job, int entry, int len, std::vector<uint32_t> phys);
    void follow_restore(uint64_t job, const CkptRef& ref, int entry, std::vector<uint32_t> phys, std::vector<uint8_t> skip);

    // Both. The job's pages and buffers are free afterwards, and it reports nothing more that the caller has to act on.
    void cancel(uint64_t job);

private:
    struct Job;
    struct OutFile;
    struct InSeg;
    using JobPtr = std::shared_ptr<Job>;
    struct Plan { CkptMeta ckpt; std::vector<SegMeta> fresh; uint32_t n_spans = 0; bool skip = true; };
    struct Buffers { uint8_t* base = nullptr; size_t size = 0; std::vector<int> free; };

    JobPtr new_job(uint64_t id, TierGpu::Lane lane);
    JobPtr job(uint64_t id) const;
    void   queue(const JobPtr& j);
    void   finish(const JobPtr& j);

    void run_net();
    std::string bring_up();       // "" or why the tier stays off
    std::string open_store(const std::string& common, const std::string& own0, const std::string& own1, Inventory& found);
    void run_writer();
    void run_reader();
    void run_io();
    void begin_thread();

    TierErr do_persist(const JobPtr& j);
    void follow_plan(const JobPtr& j);
    TierErr make_plan(Job& j, Plan& p);
    TierErr write_files(const JobPtr& j, CkptMeta& c, std::vector<SegMeta>& fresh, uint32_t n_spans);
    void copied(const JobPtr& j);
    void do_restore(const JobPtr& j);
    TierErr read_files(const JobPtr& j, TierRestored& out);
    void drop(const std::vector<CkptRef>& ckpts, const std::vector<Key16>& segs);
    void remember_pages(const std::vector<uint32_t>& phys, const std::vector<uint64_t>& uids, const std::vector<SegRef>& refs);

    template <typename F> bool on_gpu(Job& j, F&& f);
    int  take(TierGpu::Lane lane);
    void give(TierGpu::Lane lane, int buf);
    uint8_t* buffer(TierGpu::Lane lane, int buf) { return buf_[lane].base + static_cast<size_t>(buf) * buf_[lane].size; }
    void submit(const JobPtr& j, std::function<TierErr()> work);
    void wait_tasks(Job& j);
    void pace(uint64_t bytes);

    bool send(uint32_t type, uint64_t job, const std::vector<uint8_t>& body);
    bool receive(uint32_t& type, uint64_t& job, std::vector<uint8_t>& body, int timeout_ms);
    void handle(uint32_t type, uint64_t job, const std::vector<uint8_t>& body);
    void post(TierEvent e);
    void turn_off(const std::string& why);
    void update_epoch();

    TierConfig cfg_;
    TierGpu&   gpu_;
    std::function<void()> wake_;
    PosixFs    posix_;
    std::unique_ptr<SessionStore> store_;
    size_t     pages_per_buf_ = 1;

    std::atomic<bool> stop_{false}, ready_{false}, off_{false};
    bool       no_memory_ = false;      // rank 1 without staging buffers
    std::atomic<uint64_t> epoch_{1};

    mutable std::mutex mu_;             // jobs, queues, index and page homes. Never held during I/O or GPU calls
    std::condition_variable cv_;
    std::unordered_map<uint64_t, JobPtr> jobs_;
    std::unordered_map<uint64_t, Plan>   plans_;  // rank 1: arrived before or after the job itself
    std::deque<JobPtr> writes_, reads_;
    struct Drop { std::vector<CkptRef> ckpts; std::vector<Key16> segs; };
    std::deque<Drop> drops_;            // out of the index already, the writer deletes the files
    int        reading_ = 0;            // restores queued or running
    uint64_t   next_job_ = 0;
    SessionIndex index_;
    struct Home { uint64_t uid = 0; SegRef at; };
    std::vector<Home> home_;            // where the contents of a physical page are stored
    std::map<std::pair<Key16, uint32_t>, uint32_t> page_of_;  // the reverse
    uint64_t   others_ = 0;             // bytes of another identity that stay
    int64_t    peer_free_ = INT64_MAX;
    std::chrono::steady_clock::time_point quiet_until_{};     // no new writes after a failure
    int        failures_ = 0;
    TierStats  stats_;

    std::mutex gate_[2];                // GPU work of a lane and cancel()
    std::mutex io_mu_;                  // buffers and I/O tasks
    std::condition_variable io_cv_, buf_cv_;
    Buffers    buf_[2];
    std::deque<std::function<void()>> tasks_[2];
    bool       io_stop_ = false;
    std::chrono::steady_clock::time_point next_write_{};

    std::atomic<int> sock_{-1};
    uint32_t   max_msg_ = 0;
    std::mutex send_mu_, event_mu_;
    std::vector<TierEvent> events_;
    std::vector<std::thread> threads_, io_threads_;
};

} // namespace nc
