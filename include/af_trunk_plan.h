#pragma once
// Host side planning for the prefill trunk knobs (AF_AR_TRAIN, AF_DSA_AG_PACK, AF_BALANCED_CHUNKS). No CUDA, so that the
// host tests can check it for every length.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace nc {

// ---- AF_AR_TRAIN ----------------------------------------------------------------------------------------------------
// Rows [row_end[s-1], row_end[s]) are computed as soon as the all-reduce has finished after_pairs[s] pairs.
constexpr int AF_TRAIN_MAX = 32;

struct AfTrainPlan {
    int    n = 0;                              // 0: no plan, keep the upstream split
    int    row_end[AF_TRAIN_MAX] = {};
    size_t after_pairs[AF_TRAIN_MAX] = {};     // larger than the number of pairs: only when the whole all-reduce is done
    int    row_begin(int s) const { return s == 0 ? 0 : row_end[s - 1]; }
};

inline size_t af_pairs_for_rows(int rows, int T, int rows_per_pair) {
    const int num_pairs = T / rows_per_pair;
    const int need      = (rows + rows_per_pair - 1) / rows_per_pair;
    return static_cast<size_t>(need <= num_pairs ? need : num_pairs + 1);
}

// Stripes of about target_rows for kernels that are independent per row. The last stripe takes the remainder.
inline AfTrainPlan af_train_plan_rows(int T, int target_rows, int rows_per_pair) {
    AfTrainPlan p;
    if (T <= 0 || rows_per_pair <= 0) return p;
    int step = std::max(1, (target_rows + rows_per_pair - 1) / rows_per_pair) * rows_per_pair;
    while (T / step > AF_TRAIN_MAX) step *= 2;
    p.n = std::max(1, T / step);
    for (int s = 0; s < p.n; ++s) {
        p.row_end[s]     = (s + 1 == p.n) ? T : (s + 1) * step;
        p.after_pairs[s] = af_pairs_for_rows(p.row_end[s], T, rows_per_pair);
    }
    return p;
}

// Stripes for boundaries that also run a cuBLAS GEMM per tile of rows (w_decay_beta, idx_wk_wproj). cuBLAS does not promise
// that a row has the same bits for every M, so the stripes are cut only where upstream cuts a tile too: upstream computes
// [0, split_rows) in passes of m_big0 rows and [split_rows, T) in passes of m_big1 rows, both in tiles of tile0 / tile1.
// Every stripe starts on a tile, only its last tile may be short and it fits one pass, so tiling the stripe again gives the
// same tiles.
inline AfTrainPlan af_train_plan_tiles(int T, int split_rows, int m_big0, int tile0, int m_big1, int tile1,
                                       int target_rows, int rows_per_pair) {
    AfTrainPlan none;
    if (split_rows <= 0 || split_rows >= T || m_big0 <= 0 || m_big1 <= 0 || tile0 <= 0 || tile1 <= 0 || rows_per_pair <= 0) return none;
    const int one_pass = std::max(m_big0, m_big1);
    for (int target = std::max(1, target_rows); ; target *= 2) {
        const int limit = std::min(target, one_pass);
        AfTrainPlan p;
        bool fits = true;
        int  begin = 0, end = 0;        // current stripe
        int  stripe_tile = 0;           // tile size of the current stripe
        auto close = [&]() {
            if (end == begin) return;
            if (p.n == AF_TRAIN_MAX) { fits = false; return; }
            p.row_end[p.n]     = end;
            p.after_pairs[p.n] = af_pairs_for_rows(end, T, rows_per_pair);
            ++p.n;
            begin = end;
        };
        for (int part = 0; part < 2; ++part) {
            const int r0 = part ? split_rows : 0, r1 = part ? T : split_rows;
            const int m_big = part ? m_big1 : m_big0;
            const int tile  = std::min(part ? tile1 : tile0, m_big);
            for (int m0 = r0; m0 < r1; m0 += m_big) {
                const int m1 = std::min(m0 + m_big, r1);
                for (int k0 = m0; k0 < m1; k0 += tile) {
                    const int rows      = std::min(tile, m1 - k0);
                    const bool tail_ok  = (end > begin) && (end - begin) % stripe_tile == 0 && stripe_tile == tile;
                    if (end > begin && (!tail_ok || end - begin + rows > limit)) close();
                    if (end == begin) stripe_tile = tile;
                    end = k0 + rows;
                }
            }
        }
        close();
        if (fits) return p;
        if (target >= T) return none;
    }
}

// ---- AF_DSA_AG_PACK -------------------------------------------------------------------------------------------------
// A packed row is a plane with the low 16 bits of every position and a plane with `bits` high bits per position.
// Returns the smallest supported width for positions below end_pos, or -1 if 24 bits are not enough.
inline int af_dsa_high_bits(int64_t end_pos) {
    for (int b : {0, 1, 2, 4, 8}) if (end_pos <= (int64_t(1) << (16 + b))) return b;
    return -1;
}
inline size_t af_dsa_row_bytes(int topk, int bits) { return static_cast<size_t>(topk) * 2 + static_cast<size_t>(topk) * bits / 8; }

// The code with all bits set stands for "no position" (-1) unless end_pos - 1 is that very position.
inline bool af_dsa_has_sentinel(int64_t end_pos, int bits) { return end_pos < (int64_t(1) << (16 + bits)); }

// Rows per message when a round of xfer_rows is sent in equal messages of at most cap bytes.
inline int af_dsa_msg_rows(int xfer_rows, size_t row_bytes, size_t cap) {
    const int max_rows = static_cast<int>(cap / row_bytes);
    if (xfer_rows <= 0 || max_rows <= 0) return 0;
    const int n = (xfer_rows + max_rows - 1) / max_rows;
    return (xfer_rows + n - 1) / n;
}

// ---- AF_BALANCED_CHUNKS ---------------------------------------------------------------------------------------------
// First position in front of the end of the prompt where a chunk has to stop, -1 if there is none. The candidates may be unset (0 or -1).
inline int af_first_stop(int pos, int prompt_len, std::initializer_list<int> stops) {
    int first = -1;
    for (int s : stops) if (s > pos && s < prompt_len && (first < 0 || s < first)) first = s;
    return first;
}

// Length of the next idle prefill chunk when the rest of the prompt is spread over equal chunks that end on KV pages. The
// stretch ends at `boundary` when a checkpoint has to be cut there (pos < boundary < prompt_len), so rows are never moved
// across it. Chunk count and chunk size limit are the ones of the unbalanced plan.
inline int af_balanced_chunk_len(int pos, int prompt_len, int chunk_sz, int boundary, int page = 256) {
    const int end = (boundary > pos && boundary < prompt_len) ? boundary : prompt_len;
    const int rem = end - pos;
    if (rem <= chunk_sz) return std::max(rem, 0);
    const int n   = (rem + chunk_sz - 1) / chunk_sz;
    int       cut = (pos + (rem + n - 1) / n + page - 1) / page * page;
    if (cut > pos + chunk_sz) cut = (pos + chunk_sz) / page * page;
    if (cut <= pos || end - cut > (n - 1) * chunk_sz) cut = pos + chunk_sz;     // a page cut would cost one more chunk
    return std::min(cut, end) - pos;
}

} // namespace nc
