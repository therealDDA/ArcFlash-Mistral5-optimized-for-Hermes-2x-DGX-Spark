#pragma once
#include "af_kv_split.h"

namespace nc {

// Only the MTP cache-only path uses these ranges. The ordinary prefill
// attention path also needs the other rank's rows in its gathered view.
template<class Emit>
inline void af_mtp_owned_pages(int rank, int start, int rows, Emit emit) {
    for (int i = 0; i < rows; ) {
        const int pos = start + i;
        const int left = KVS_PAGE_TOKENS - pos % KVS_PAGE_TOKENS;
        const int n = left < rows - i ? left : rows - i;
        if (kvs_owner(pos) == rank) emit(i, n);
        i += n;
    }
}

// By-value lane writers read row0 from the original packed projections.
// Never repack those inputs. A lane crossing a page can start on either rank.
template<class Batch, class Emit>
inline void af_mtp_owned_lanes(int rank, const Batch& in, Emit emit) {
    Batch out{};
    auto flush = [&] {
        if (out.num_lanes) emit(out);
        out.num_lanes = out.total_rows = out.max_rows = 0;
    };
    for (int l = 0; l < in.num_lanes; ++l) {
        af_mtp_owned_pages(rank, in.start_pos[l], in.rows[l], [&](int i, int n) {
            if (out.num_lanes == Batch::MAX_LANES) flush();
            int b = out.num_lanes++;
            out.row0[b] = in.row0[l] + i;
            out.start_pos[b] = in.start_pos[l] + i;
            out.rows[b] = n;
            out.total_rows += n;
            if (out.max_rows < n) out.max_rows = n;
            out.kv_cache[b] = in.kv_cache[l];
            out.idx_cache[b] = in.idx_cache[l];
            out.page_table[b] = in.page_table[l];
        });
    }
    flush();
}

} // namespace nc
