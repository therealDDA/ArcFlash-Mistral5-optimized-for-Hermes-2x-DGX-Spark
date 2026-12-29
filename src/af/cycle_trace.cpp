#include "af_cycle_trace.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>

namespace nc::afcycle {

bool count(const Layer& layer, const Lane* lanes, int b, int rows, int experts, Counts& result,
           uint64_t* first_bytes, uint64_t pair, int radix) {
    result = {};
    if (radix != 5 && radix != 7) return false;
    if (b < 1 || b > LANES || rows < b || rows > ROWS || rows != layer.rows || experts < TOP || experts > EXPERTS) return false;
    int base[LANES], offset = 0;
    for (int i = 0; i < b; ++i) {
        const Lane& l = lanes[i];
        const int depth = (l.kind == 'c' && radix == 7) ? COPY_DEPTH : DEPTH;
        if (l.proposed < 0 || l.proposed > depth || l.accepted < 0 || l.accepted > l.proposed) return false;
        if (first_bytes && (b > 4 || l.proposed >= radix)) return false;
        base[i] = offset;
        offset += 1 + l.proposed;
    }
    if (rows != offset) return false;
    uint8_t hits[EXPERTS] = {}, kept[EXPERTS] = {}, seen[EXPERTS] = {};
    uint16_t first[EXPERTS] = {};
    uint8_t present[EXPERTS] = {};
    const int factor[] = {1, radix, radix * radix, radix * radix * radix};
    // W1/W2 use chunks of 8 when R <= 16. Above that the default K128
    // path uses at least 32 rows per expert tile, so each union member fits once.
    const int tile = rows <= 16 ? 8 : 32;
    for (int d = 0; d <= COPY_DEPTH; ++d) {
        for (int i = 0; i < b; ++i) {
            if (d > lanes[i].proposed) continue;
            const int r = base[i] + d;
            for (int k = 0; k < TOP; ++k) {
                const int id = layer.ids[r * TOP + k];
                if (id >= experts || seen[id] == r + 1) return false;
                seen[id] = static_cast<uint8_t>(r + 1);
                if (first_bytes) {
                    if (!d) present[id] = 0xff; // any root makes this expert compulsory
                    else if (!(present[id] & (1u << i))) {
                        first[id] += static_cast<uint16_t>(d * factor[i]);
                        present[id] |= static_cast<uint8_t>(1u << i);
                    }
                }
                if (hits[id] == 0) {
                    ++result.unique;
                    ++result.added[d];
                }
                if (hits[id]++ % tile == 0) ++result.chunks;
                if (d <= lanes[i].accepted && !kept[id]++) ++result.useful;
            }
        }
    }
    if (first_bytes) {
        for (int e = 0; e < experts; ++e)
            if (first[e]) first_bytes[first[e]] += pair;
    }
    return true;
}

static bool timing_valid(const Timing& src, const Shape& shape, int b, int rows, int mask) {
    if (shape.blocks < 1 || shape.blocks > BLOCKS || b < 1 || b > LANES ||
        rows < b || rows > ROWS || mask < -1 || mask >= (1 << b)) return false;
    const int first = mask < 0 ? b : __builtin_popcount(static_cast<unsigned>(mask));
    if (src.wave[0].width != first) return false;
    uint64_t prev = src.wave[0].begin;
    for (int d = 0; d < DEPTH; ++d) {
        const Wave& w = src.wave[d];
        if (w.width == 0) break;
        if (w.width < 0 || w.width > first || w.begin < prev || w.pca < w.begin || w.end < w.pca) return false;
        prev = w.end;
    }
    for (int i = 0; i < N_STAGES; ++i) {
        if (i == DRAFT_END && !src.t[i]) continue;
        if (src.t[i] < prev) return false;
        prev = src.t[i];
    }
    prev = src.t[TRUNK];
    for (int i = 0; i < shape.blocks; ++i) if (shape.hidden[i]) {
        if (src.route_rows[i] != rows || src.split[i] > 1 || src.routed[i] < prev || src.routed[i] > src.t[HEAD]) return false;
        prev = src.routed[i];
    }
    return true;
}

bool summarize(const Frame& src, const Shape& shape, Step& out, bool detail) {
    if (!timing_valid(src, shape, out.b, out.rows, out.draft_mask)) return false;
    const bool compact = out.draft_mask >= 0;
    if (compact && out.b <= 4) {
        int n = 1;
        for (int b = 0; b < out.b; ++b) n *= 7;
        out.copy_first.assign(n, 0);
    }
    static_cast<Timing&>(out) = src;
    for (int i = 0; i < shape.blocks; ++i) {
        const Layer& layer = src.layer[i];
        const int h = shape.hidden[i], l = shape.latent[i], m = shape.sparse[i] ? 1 : 0;
        if (detail) {
            const uint64_t next = i + 1 < shape.blocks ? src.layer[i + 1].t[INPUT] : src.t[HEAD];
            if (layer.t[INPUT] < src.t[TRUNK] || next < layer.t[INPUT] || next > src.t[HEAD]) return false;
            out.blocks_ns[m] += next - layer.t[INPUT];
        }
        if (!h) continue;
        Counts c{};
        if (h < 0 || l <= 0) return false;
        auto* first = out.b >= 2 && out.b <= 4 ? (compact ? out.copy_first.data() : out.first_bytes) : nullptr;
        const int64_t pair = int64_t(h) * l * 7 / 8;  // two 3.5-bit matrices, locally sharded H
        if (!count(layer, out.lane, out.b, out.rows, shape.experts, c, first, pair, compact ? 7 : 5)) return false;
        out.unique[i] = static_cast<uint16_t>(c.unique);
        out.chunks[i] = static_cast<uint16_t>(c.chunks);
        out.stream_bytes += pair * c.unique;
        out.chunk_bytes += pair * c.chunks;
        out.useful_bytes += pair * c.useful;
        out.meta_bytes += int64_t(c.unique) * (4 * (h + l) + (2 * h + l) / 8) + l / 8;
        for (int d = 0; d <= COPY_DEPTH; ++d) out.added[d] += pair * c.added[d];
        if (detail) {
            const auto* t = layer.t;
            const uint64_t ready = src.routed[i];
            if (t[FORK] < t[INPUT] || t[MIXED] < t[FORK] || ready < t[INPUT] ||
                t[JOINED] < t[MIXED] || t[OUTPUT] < std::max(t[JOINED], ready)) return false;
            // The routed branch may start before the main stream stamps FORK.
            out.routed_ns[m] += ready - t[INPUT];
            out.exposed_ns[m] += std::max(ready, t[MIXED]) - t[MIXED];
            out.join_tail_ns[m] += t[OUTPUT] - std::max(t[JOINED], ready);
            // In the split path JOINED precedes the W2 wait. Its difference from
            // ROUTED can be negative, and the separate latent AR has no stamp.
            if (!src.split[i]) {
                if (t[JOINED] < ready) return false;
                out.unsplit_join_ns[m] += t[JOINED] - std::max(ready, t[MIXED]);
            }
        }
    }
    out.detailed = detail;
    return true;
}

void Trace::setup(int level, const Shape& shape, Frame* device, Frame* pinned, Timing* worker) {
    mode = level;
    shape_ = shape;
    gpu = device;
    host = pinned;
    peer_ = worker;
    if (mode && host) steps_.resize(CAPACITY);
    if (mode && peer_) commands_.resize(CAPACITY);
}

static int64_t epoch_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(system_clock::now().time_since_epoch()).count();
}

Timing* Trace::peer_slot(int b, int graph, int draft_mask) {
    if (!peer_) return nullptr;
    if (!fused_) epoch_us_ = epoch_us();
    ++fused_;
    if (size_ == CAPACITY) { ++dropped_; return nullptr; }
    commands_[size_] = {b, graph, draft_mask};
    return peer_ + size_++;
}

Step* Trace::begin(int b, int graph) {
    if (!host) return nullptr;
    if (graph) ++fused_;
    if (size_ == CAPACITY || b < 1 || b > LANES) {
        ++dropped_;
        return nullptr;
    }
    Step& step = steps_[size_++];
    step = {};
    step.b = b;
    step.graph = graph;
    step.fused = graph ? fused_ : 0;
    return &step;
}

void Trace::finish(Step* step, int rows, int emitted, int catchup, int64_t start_us, int64_t sync_us, int64_t end_us) {
    if (!step) return;
    if (step == steps_.data()) {
        // Map the first host step start to wall time once. begin() itself is after graph submission.
        using namespace std::chrono;
        const auto now = duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
        epoch_us_ = epoch_us() - (now - start_us);
    }
    step->rows = rows;
    step->emitted = emitted;
    step->catchup = catchup;
    step->host_us = sync_us - start_us;
    step->post_us = end_us - sync_us;
    step->gap_us = last_end_us_ ? start_us - last_end_us_ : -1;
    last_end_us_ = end_us;
    step->valid = step->graph && summarize(*host, shape_, *step, mode > 1);
}

void Trace::flush(FILE* out) {
    // A worker receives one flush even for a fallback-only busy interval.
    if (!pending() && !peer_) return;
    // stderr may be unbuffered. Issue one write per line after the last active
    // reply, instead of hundreds of writes for each step in a long run.
    char line[24576];
    size_t used = 0;
    auto put = [&](const char* fmt, auto... args) {
        if (used >= sizeof(line)) return;
        const int n = std::snprintf(line + used, sizeof(line) - used, fmt, args...);
        used = n < 0 ? sizeof(line) : used + static_cast<size_t>(n);
    };
    auto newline = [&]() {
        if (used < sizeof(line)) {
            line[used++] = '\n';
            std::fwrite(line, 1, used, out);
        } else {
            std::fputs("[af-cycle] line_overflow=1\n", out);
        }
        used = 0;
    };
    auto timing = [&](const Timing& s, int mask) {
        if (mask >= 0) put(" draft_mask=%d", mask);
        const uint64_t first = s.wave[0].begin;
        put("%s", " ns=");
        for (int k = 0; k < N_STAGES; ++k) put("%s%" PRIu64, k ? "," : "", s.t[k] ? s.t[k] - first : 0);
        put("%s", mask == 0 ? " waves=-" : " waves=");
        for (int d = 0; d < DEPTH && s.wave[d].width; ++d) {
            const Wave& w = s.wave[d];
            put("%s%d/%" PRIu64 "/%" PRIu64 "/%" PRIu64, d ? "," : "", w.width, w.begin - first, w.pca - first, w.end - first);
        }
        put("%s", " routed_ns=");
        int n = 0;
        for (int i = 0; i < shape_.blocks; ++i) if (shape_.hidden[i])
            put("%s%" PRIu64 "/%d", n++ ? "," : "", s.routed[i] - s.t[TRUNK], int(s.split[i]));
        if (!n) put("%s", "-");
    };
    ++batch_;
    put("[af-cycle%s-batch] v=2 id=%" PRIu64 " steps=%d dropped=%" PRIu64 " mode=%d fused=%d epoch_us=%" PRId64 ",%" PRId64 " shape=",
        peer_ ? "-peer" : "", batch_, size_, dropped_, mode, fused_, epoch_us_, epoch_us());
    for (int i = 0; i < shape_.blocks; ++i)
        put("%s%c%d/%d", i ? "," : "", shape_.sparse[i] ? 's' : 'g', shape_.hidden[i], shape_.latent[i]);
    newline();
    for (int i = 0; i < size_; ++i) {
        if (peer_) {
            const Timing& t = peer_[i];
            const Command cmd = commands_[i];
            int rows = 0;
            for (int j = 0; j < shape_.blocks; ++j) {
                if (shape_.hidden[j]) { rows = t.route_rows[j]; break; }
            }
            const bool valid = timing_valid(t, shape_, cmd.b, rows, cmd.draft_mask);
            put("[af-cycle-peer] id=%" PRIu64 " f=%d b=%d r=%d graph=%d valid=%d", batch_, i + 1, cmd.b, rows, cmd.graph, int(valid));
            if (valid) timing(t, cmd.draft_mask);
            newline();
            continue;
        }
        const Step& s = steps_[i];
        put("[af-cycle] id=%" PRIu64 " i=%d f=%d b=%d r=%d graph=%d valid=%d emit=%d catch=%d host_us=%" PRId64 ",%" PRId64 ",%" PRId64 " lanes=",
                     batch_, i, s.fused, s.b, s.rows, s.graph, int(s.valid), s.emitted, s.catchup, s.host_us, s.post_us, s.gap_us);
        for (int b = 0; b < s.b; ++b) {
            const Lane& l = s.lane[b];
            put("%s%c/%d/%d/%d/%d/%d", b ? "," : "", l.kind, l.pos, l.proposed, l.accepted, l.match, int(l.stopped));
        }
        put("%s", " prior=");
        for (int b = 0; b < s.b; ++b) {
            const Lane& l = s.lane[b];
            put("%s%d", b ? "," : "", l.slot);
            for (float prior : l.prior) put("/%.5g", prior);
        }
        put("%s", " verify=");
        for (int b = 0; b < s.b; ++b) {
            const Lane& l = s.lane[b];
            put("%s%d/%.5g/%.5g", b ? "," : "", l.tau, l.temperature, l.min_p);
        }
        if (s.valid) {
            timing(s, s.draft_mask);
            put(" bytes=%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 " added=",
                         s.stream_bytes, s.chunk_bytes, s.useful_bytes, s.meta_bytes);
            const int depth = s.draft_mask >= 0 ? COPY_DEPTH : DEPTH;
            for (int d = 0; d <= depth; ++d) put("%s%" PRId64, d ? "," : "", s.added[d]);
            if (s.b >= 2 && s.b <= 4) {
                put("%s", " first=");
                bool sep = false;
                const auto* first = s.draft_mask >= 0 ? s.copy_first.data() : s.first_bytes;
                const int limit = s.draft_mask >= 0 ? static_cast<int>(s.copy_first.size()) : SIGNATURES;
                for (int k = 1; k < limit; ++k) if (first[k]) {
                    put("%s%d/%" PRIu64, sep ? "," : "", k, first[k]);
                    sep = true;
                }
                if (!sep) put("%s", "-");
            }
            put("%s", " routes=");
            bool separator = false;
            for (int k = 0; k < shape_.blocks; ++k) if (shape_.hidden[k]) {
                put("%s%u/%u", separator ? "," : "", unsigned(s.unique[k]), unsigned(s.chunks[k]));
                separator = true;
            }
            if (!separator) put("%s", "-");
            put("%s", " stats=");
            separator = false;
            for (int b = 0; b < s.b; ++b) {
                const Lane& l = s.lane[b];
                if (l.kind != 'm') continue;
                for (int d = 0; d < l.proposed && d < DEPTH; ++d) {
                    const Confidence& q = s.wave[d].lane[b];
                    put("%s%d/%d/%.5g/%.5g/%.5g/%.5g/%.5g", separator ? "," : "", b, d,
                                 q.pmax, q.sampled_q, q.log_q, l.survival[d], q.entropy);
                    separator = true;
                }
            }
            if (!separator) put("%s", "-");
            // V7 may sample a first proposal but decide to verify only the root
            // from entropy and p_max. This proposal has no verifier observation.
            if (s.graph == 7) {
                bool any = false;
                for (int b = 0; b < s.b; ++b) {
                    const Confidence& q = s.wave[0].lane[b];
                    if (s.draft_mask >= 0 && !(s.draft_mask & (1 << b))) continue;
                    if (s.lane[b].kind != 'z' || q.pmax <= 0) continue;
                    put("%s%d/%.5g/%.5g/%.5g/%.5g", any ? "," : " unused=", b,
                        q.pmax, q.sampled_q, q.log_q, q.entropy);
                    any = true;
                }
            }
            if (s.detailed) {
                put("%s", " overlap_ns=");
                for (int m = 0; m < 2; ++m)
                    put("%s%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64, m ? "," : "",
                                 s.blocks_ns[m], s.routed_ns[m], s.exposed_ns[m], s.join_tail_ns[m]);
                put(" unsplit_join_ns=%" PRIu64 ",%" PRIu64, s.unsplit_join_ns[0], s.unsplit_join_ns[1]);
            }
        }
        newline();
    }
    std::fflush(out);
    size_ = fused_ = 0;
    dropped_ = 0;
    last_end_us_ = epoch_us_ = 0;
}

} // namespace nc::afcycle
