#pragma once
// AF_CYCLE_TRACE. The graphs always write to the same small device frame. The only
// download is queued ahead of the existing verify synchronization. No token ids,
// prompt data, seeds or expert identities go to the host log.

#include <cstdint>
#include <cstdio>
#include <vector>

namespace nc::afcycle {

constexpr int LANES = 8, ROWS = 32, DEPTH = 5, TOP = 10, BLOCKS = 52, EXPERTS = 512;
constexpr int CAPACITY = 2048;  // first steps in a busy interval, then count drops
// Four multi-lane drafts at most. One base-5 digit for each lane in a
// 2..4 lane graph, 0 absent, 1..4 the first draft that needs this expert.
// Roots are mandatory. The C1 graph already has exact prefix prices in added.
constexpr int SIGNATURES = 5 * 5 * 5 * 5;
enum Stage { DRAFT_END, TRUNK, HEAD, VERIFY, END, N_STAGES };
enum Point { INPUT, FORK, MIXED, ROUTED, JOINED, OUTPUT, N_POINTS };

struct Confidence {
    float pmax, sampled_q, log_q, entropy;
};

struct Wave {
    uint64_t begin, pca, end;
    int width;
    Confidence lane[LANES];
};

struct Layer {
    uint64_t t[N_POINTS];
    int rows;
    uint16_t ids[ROWS * TOP];
};

struct Frame {
    Wave wave[DEPTH];
    uint64_t t[N_STAGES];
    Layer layer[BLOCKS];
};

struct Shape {
    int blocks = 0, experts = 0;
    int hidden[BLOCKS] = {}, latent[BLOCKS] = {}; // zero hidden = no MoE
    bool sparse[BLOCKS] = {};
};

struct Lane {
    int pos, proposed, accepted, match;
    char kind;  // m = MTP, c = copy, h = hybrid, g = greedy, z = no proposal
    bool stopped;
    float survival[DEPTH];
    int slot;
    float prior[DEPTH];
    int tau;
    float temperature, min_p;
};

// Prefix unions take all roots first, then the first draft of each lane, etc.
// Removing one depth can affect later routing, so these are traffic diagnostics.
struct Counts {
    int unique, chunks, useful;
    int added[DEPTH + 1];
};

struct Step {
    int b, rows, graph, emitted, catchup;
    int64_t host_us, post_us, gap_us;
    Lane lane[LANES];
    Wave wave[DEPTH];
    uint64_t t[N_STAGES];
    uint16_t unique[BLOCKS], chunks[BLOCKS];
    int64_t stream_bytes, chunk_bytes, useful_bytes, meta_bytes, added[DEPTH + 1];
    uint64_t first_bytes[SIGNATURES];
    uint64_t blocks_ns[2], exposed_ns[2], routed_ns[2], join_tail_ns[2];
    bool valid, detailed;
};

bool count(const Layer& layer, const Lane* lanes, int b, int rows, int experts, Counts& result,
           uint64_t* first_bytes = nullptr, uint64_t pair = 0);
bool summarize(const Frame& src, const Shape& shape, Step& out, bool detail);

class Trace {
public:
    void setup(int mode, const Shape& shape, Frame* device, Frame* pinned, bool master);
    Step* begin(int b, int graph);
    void finish(Step* step, int rows, int emitted, int catchup, int64_t start_us, int64_t sync_us, int64_t end_us);
    void flush(FILE* out);
    bool pending() const { return size_ || dropped_; }

    Frame* gpu = nullptr;
    Frame* host = nullptr;
    int mode = 0;

private:
    Shape shape_{};
    std::vector<Step> steps_;
    int size_ = 0;
    uint64_t dropped_ = 0, batch_ = 0;
    int64_t last_end_us_ = 0;
};

} // namespace nc::afcycle
