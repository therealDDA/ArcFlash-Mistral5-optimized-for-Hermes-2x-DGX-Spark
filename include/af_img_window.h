#pragma once
// AF_IMG_EMBED_WINDOW: which image embeddings of a request are in GPU memory. Images are encoded shortly before the prefill reaches them
// and their rows are reused after it has passed them. Host only, no CUDA calls.

#include <algorithm>
#include <cstdint>
#include <deque>
#include <vector>

namespace nc {

class AfImgWindow {
public:
    // `tokens[k]`: merged patches of the k-th image that has to be encoded. The image tokens of the prompt from `first_row` on belong to
    // them in order, as in the upstream scheduler. `chunk`: longest prefill chunk.
    void start(const std::vector<int>& prompt, int first_row, int image_token, const std::vector<int>& tokens, int chunk) {
        images_.clear();
        live_.clear();
        next_ = 0;
        write_ = 0;
        chunk_ = chunk;
        int64_t total = 0;
        int     big   = 0;
        size_t  at    = static_cast<size_t>(std::max(0, first_row));
        for (int n : tokens) {
            Image im;
            im.n = n;
            for (; at < prompt.size() && static_cast<int>(im.rows.size()) < n; ++at) if (prompt[at] == image_token) im.rows.push_back(static_cast<int>(at));
            total += n;
            big = std::max(big, n);
            images_.push_back(std::move(im));
        }
        // Enough for every image that a chunk touches: its own rows, the parts of the first and the last image outside of it, and the
        // rows left over at the end of the ring, which are fewer than one image
        cap_ = std::min<int64_t>(total, static_cast<int64_t>(chunk) + 3LL * big);
    }

    bool    on() const { return !images_.empty(); }
    int64_t capacity() const { return cap_; }              // rows of the buffer

    // Must another image be encoded before a chunk of any allowed length can start at row `pos`?
    bool needs(int pos) const {
        return next_ < images_.size() && !images_[next_].rows.empty() && images_[next_].rows.front() < static_cast<int64_t>(pos) + chunk_;
    }
    int next_image() const { return static_cast<int>(next_); }

    // Row of the buffer for the next image, given that the prefill has reached `pos`. -1 when there is no room, which the capacity excludes.
    int64_t place(int pos) {
        while (!live_.empty() && images_[live_.front().image].rows.back() < pos) live_.pop_front();
        const int64_t n = images_[next_].n;
        if (live_.empty()) write_ = 0;
        if (write_ + n > cap_) write_ = 0;
        if (write_ + n > cap_) return -1;
        for (const Live& l : live_) if (write_ < l.off + images_[l.image].n && l.off < write_ + n) return -1;
        return write_;
    }
    // The image went to row `off`. Fills `idx` for the prompt rows from `first`: the buffer row of every image token, -1 in between
    void placed(int64_t off, int& first, std::vector<int>& idx) {
        const Image& im = images_[next_];
        first = im.rows.empty() ? 0 : im.rows.front();
        idx.assign(im.rows.empty() ? 0 : static_cast<size_t>(im.rows.back() - first + 1), -1);
        for (size_t k = 0; k < im.rows.size(); ++k) idx[static_cast<size_t>(im.rows[k] - first)] = static_cast<int>(off + static_cast<int64_t>(k));
        if (!im.rows.empty()) live_.push_back({next_, off});
        write_ = off + im.n;
        ++next_;
    }

private:
    struct Image { int n = 0; std::vector<int> rows; };    // rows: positions of its tokens in the prompt
    struct Live { size_t image; int64_t off; };
    std::vector<Image> images_;
    std::deque<Live>   live_;
    size_t  next_  = 0;
    int64_t write_ = 0, cap_ = 0;
    int     chunk_ = 0;
};

} // namespace nc
