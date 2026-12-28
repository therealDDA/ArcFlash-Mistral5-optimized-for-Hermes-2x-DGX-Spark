#pragma once
// Names of stored KV pages and checkpoints. A page key covers every token and image that the rows of the page depend on, from
// the start of the prompt, so two sessions with equal keys have the same text up to there. Host only.

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nc {

class Sha256;

struct Key16 {
    uint64_t a = 0, b = 0;
    bool operator==(const Key16& o) const { return a == o.a && b == o.b; }
    bool operator!=(const Key16& o) const { return !(*this == o); }
    bool operator<(const Key16& o) const { return a != o.a ? a < o.a : b < o.b; }
    explicit operator bool() const { return (a | b) != 0; }
    std::string hex() const;
};
static_assert(sizeof(Key16) == 16);
struct Key16Hash {
    size_t operator()(const Key16& k) const { return static_cast<size_t>(k.a ^ (k.b * 0x9E3779B97F4A7C15ull)); }
};
bool key16_from_hex(const std::string& s, Key16& out);
Key16 random_key16();

// An image in a prompt, in the layout of the SPANS section. The fields are those of ImageSpanKey.
struct SessSpan {
    int32_t  start = 0, end = 0, tokens = 0, pad = 0;
    uint64_t h1 = 0, h2 = 0;
    bool operator==(const SessSpan& o) const {
        return start == o.start && end == o.end && tokens == o.tokens && h1 == o.h1 && h2 == o.h2;
    }
};
static_assert(sizeof(SessSpan) == 32);

// Pages of a prefix of `len` tokens that nobody writes to again. The page with row len - 1 is not one of them: the drafter
// rewrites that row when the session goes on.
inline int sealed_pages(int len, int page_tokens) { return len <= 0 ? 0 : (len - 1) / page_tokens; }

// Extends `keys` to the sealed pages of tokens[0, len). Keys that are already there must belong to the same prompt. The key of
// page p covers one token past the page, because the drafter's last row in the page depends on it.
void extend_page_keys(const int32_t* tokens, int len, const std::vector<SessSpan>& spans, int page_tokens, std::vector<Key16>& keys);

// Name of a checkpoint after `len` tokens. `keys` holds at least the sealed pages of the prefix.
Key16 checkpoint_key(const int32_t* tokens, int len, const std::vector<SessSpan>& spans, int page_tokens, const std::vector<Key16>& keys);

// Images that the tokens after the sealed pages belong to
std::vector<SessSpan> tail_spans(const std::vector<SessSpan>& spans, int from, int len);

// A canonical "name=value" text that says which stored bytes fit an engine
class IdentityText {
public:
    void add(const std::string& name, const std::string& value);
    void add(const std::string& name, int64_t value) { add(name, std::to_string(value)); }
    const std::string& text() const { return text_; }
private:
    std::string text_;
};
// SHA-256 of a text in hex, to compare what should not be shown
std::string text_digest(const std::string& text);
// First line in which two identity texts differ, as "a | b", or ""
std::string first_difference(const std::string& a, const std::string& b);

struct Identity { uint8_t b[32] = {}; std::string hex16() const; };
Identity make_identity(const std::string& common, const std::string& rank0, const std::string& rank1);

// Digest of the files a model was loaded from: params.json or config.json and the index in full, and of every shard its name, size,
// header and samples. Two builds of a model with equal shapes differ in the samples. Returns "" if the directory cannot be read.
std::string model_digest(const std::string& model_dir);
std::string file_digest(const std::string& path);

} // namespace nc
