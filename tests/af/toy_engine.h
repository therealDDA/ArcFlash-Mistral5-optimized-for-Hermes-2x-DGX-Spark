#pragma once
// A toy model behind the real scheduler, worker loop, prefix cache and page pool of src/engine.cu.
//
// The tests in tests/af/sched_*.cpp link the real engine object. Only its GPU heavy methods (forward passes, sampling heads,
// weight loading) are replaced by small host functions that run in stream order on the CPU emulator (tools/gpuemu). The toy keeps
// its state where the real model keeps it: convolution ring, SSM anchor and replay banks, paged KV rows, index rows, MTP rows.
// Every token depends on all earlier tokens through that state, so a lost upload, a stale page table entry, a missing rollback or
// a wrong checkpoint changes the output. toy_oracle() computes the right answer without the engine.
//
// Two ranks run in one process. Rank 1 executes the real run_tp_worker_loop().

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct ToyCounters {
    std::atomic<long> kv_bad{0};       // a row read from the KV cache belongs to another position
    std::atomic<long> kv_oob{0};       // a row was read or written outside the pages the slot holds
    std::atomic<long> mtp_bad{0};      // a drafter row does not match the committed text
    std::atomic<long> hidden_bad{0};   // the drafter was started from the hidden state of another position
    std::atomic<long> rank_diff{0};    // the two ranks computed different hidden states
    std::atomic<long> work{0};         // rows x blocks done by rank 0, used as a clock
    std::atomic<long> prefill_rows{0}; // rows x blocks of prefill enqueued by rank 0
    std::atomic<long> fused_steps{0}, eager_steps{0};
    std::atomic<long> plain_lanes{0};  // lanes without a draft inside a fused step (AF_MULTI_K0)
    std::atomic<long> split_chunks{0}; // groups of blocks of an idle chunk that was cut (AF_PREFILL_YIELD)
    std::atomic<long> scored{0}, score_bad{0};  // rows of score requests, and those whose hidden state belongs to another token
};
extern ToyCounters toy;

// Runs on rank 0 in stream order before each block of a prefill range.
extern std::function<void(int slot, int pos, int rows, int block)> toy_on_block;
// Is the row that reads token `tok` at position `pos` hit by a NaN? On both ranks. Such a row gives token 0, as the FITQ2 head does. Its
// recurrent state and every later row are wrong from then on but look healthy. Set it while no request runs.
extern std::function<bool(int tok, int pos)> toy_on_nan;
// Replaces af_prewarm_step(), which needs RDMA. Returns false when nothing is left to do.
extern std::function<bool()> toy_on_idle;
// Microseconds the emulated GPU needs for 1,000 rows of one block (0 = no delay). Useful with EMU_STREAMS=async.
extern int toy_slow_us;
// Microseconds the emulated GPU needs to put pages from a session file into the pool or to copy them out, and how many such copies were launched.
extern int toy_slow_scatter_us, toy_slow_gather_us;
extern std::atomic<int> toy_scatters, toy_gathers;
// Runs before every read and write of a session file. Returns 0, or an errno that the access then fails with.
extern std::function<int(bool write, int rank, const std::string& path)> toy_on_disk;

struct ToyImage { int height = 0, width = 0; std::vector<float> rgb; };

constexpr int TOY_VOCAB = 1024, TOY_IMG = 10;
int toy_blocks();
int toy_guess(int tok);  // the token the drafter proposes after tok
inline int toy_word(int i) { return 100 + (i % 800 + 800) % 800; }

struct ToyThink { int budget = 0, open = -1, close = -1; bool inside = false; };
// Greedy continuation of the prompt. Stops after max_tokens or behind a stop token.
std::vector<int> toy_oracle(const std::vector<int>& prompt, int max_tokens, const std::vector<ToyImage>& images = {},
                            ToyThink think = {}, const std::vector<int>& stop = {2});

namespace nc { class NemoChonkEngine; }
// Checks every stored prefix on both ranks against the model: recurrent state, KV rows, drafter rows, last hidden state.
// Returns the number of wrong entries and describes them on stderr. Call it when the scheduler has returned.
int toy_check_prefixes(nc::NemoChonkEngine& rank0);
nc::NemoChonkEngine* toy_rank1();
void toy_shutdown(nc::NemoChonkEngine& rank0);  // sends SHUTDOWN and joins rank 1
