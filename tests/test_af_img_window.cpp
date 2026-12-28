// Host test of include/af_img_window.h: random prompts and chunk lengths, every row that a chunk reads must hold the right image row.
#include "af_img_window.h"

#include <cstdio>
#include <random>

using namespace nc;

int main() {
    std::mt19937 rng(7);
    const auto pick = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };
    int fails = 0, wrapped = 0, bounded = 0;
    for (int round = 0; round < 3000 && fails < 5; ++round) {
        constexpr int IMG = 10;
        const int chunk = pick(1, 40), n_img = pick(1, 30), big = pick(1, 25);
        std::vector<int> prompt(static_cast<size_t>(pick(0, 30)), 7), tokens;
        const int cached = pick(0, static_cast<int>(prompt.size()));
        for (int k = 0; k < n_img; ++k) {
            const int n = pick(1, big), row = pick(1, 8);
            tokens.push_back(n);
            for (int t = 0; t < n; ++t) { prompt.push_back(IMG); if (t % row == row - 1) prompt.push_back(12); }
            prompt.insert(prompt.end(), static_cast<size_t>(pick(0, 1) ? pick(0, 60) : 0), 7);
        }
        std::vector<int> want(prompt.size(), -1);
        for (size_t i = static_cast<size_t>(cached), t = 0; i < prompt.size(); ++i) if (prompt[i] == IMG) want[i] = static_cast<int>(t++);
        AfImgWindow w;
        w.start(prompt, cached, IMG, tokens, chunk);
        std::vector<int> buf(static_cast<size_t>(w.capacity()), -5), idx(prompt.size(), -1);  // buffer content = global image row
        int64_t total = 0, last = 0;
        for (int n : tokens) total += n;
        bounded += w.capacity() < total;
        int row = 0;
        for (int pos = cached; pos < static_cast<int>(prompt.size());) {
            while (w.needs(pos)) {
                const int k = w.next_image();
                const int64_t off = w.place(pos);
                if (off < 0 || off + tokens[static_cast<size_t>(k)] > w.capacity()) { std::printf("round %d: no room\n", round); ++fails; break; }
                wrapped += off < last;
                last = off;
                for (int t = 0; t < tokens[static_cast<size_t>(k)]; ++t) buf[static_cast<size_t>(off + t)] = row++;
                int first = 0;
                std::vector<int> part;
                w.placed(off, first, part);
                for (size_t i = 0; i < part.size(); ++i) idx[static_cast<size_t>(first) + i] = part[i];
            }
            if (fails) break;
            const int len = std::min(pick(1, chunk), static_cast<int>(prompt.size()) - pos);
            for (int i = pos; i < pos + len; ++i) {
                const int at = idx[static_cast<size_t>(i)], got = at < 0 ? -1 : buf[static_cast<size_t>(at)];
                if (got != want[static_cast<size_t>(i)]) { std::printf("round %d: row %d has %d, not %d\n", round, i, got, want[static_cast<size_t>(i)]); ++fails; break; }
            }
            pos += len;
        }
    }
    // A prompt with fewer image tokens than the images have
    AfImgWindow w;
    w.start({1, 10, 10, 1}, 0, 10, {4, 4}, 8);
    if (!w.needs(0)) ++fails;
    int first = 0;
    std::vector<int> part;
    w.placed(w.place(0), first, part);
    if (first != 1 || part != std::vector<int>({0, 1}) || w.needs(0)) ++fails;
    if (wrapped < 100 || bounded < 100) ++fails;
    std::printf("af image window: %s (%d wraps, %d bounded)\n", fails ? "FAILED" : "ok", wrapped, bounded);
    return fails ? 1 : 0;
}
