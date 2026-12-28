#include "af_session_key.h"

#include "af_sha256.h"

#include <algorithm>
#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <random>
#include <sys/stat.h>
#include <unistd.h>

namespace nc {
namespace {

Key16 first16(const std::array<uint8_t, 32>& d) {
    Key16 k;
    std::memcpy(&k, d.data(), 16);
    if (!k) k.a = 1;
    return k;
}

std::string hex(const uint8_t* p, size_t n) {
    static const char* d = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; ++i) { s += d[p[i] >> 4]; s += d[p[i] & 15]; }
    return s;
}

template <typename T> void put(Sha256& h, const T& v) { h.update(&v, sizeof(v)); }

void put_spans(Sha256& h, const std::vector<SessSpan>& spans, size_t& first, int from, int to) {
    while (first < spans.size() && spans[first].end <= from) ++first;
    for (size_t i = first; i < spans.size() && spans[i].start < to; ++i) put(h, spans[i]);
}

bool read_all(int fd, uint8_t* p, size_t n, uint64_t off) {
    while (n > 0) {
        const ssize_t r = pread(fd, p, n, static_cast<off_t>(off));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r; off += static_cast<uint64_t>(r); n -= static_cast<size_t>(r);
    }
    return true;
}

} // namespace

std::string Key16::hex() const { return nc::hex(reinterpret_cast<const uint8_t*>(this), 16); }

bool key16_from_hex(const std::string& s, Key16& out) {
    if (s.size() != 32) return false;
    uint8_t b[16];
    for (int i = 0; i < 32; ++i) {
        const char c = s[static_cast<size_t>(i)];
        const int v = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (v < 0) return false;
        b[i / 2] = static_cast<uint8_t>(i % 2 ? (b[i / 2] | v) : v << 4);
    }
    std::memcpy(&out, b, 16);
    return true;
}

Key16 random_key16() {
    static thread_local std::random_device dev;
    Key16 k;
    k.a = (static_cast<uint64_t>(dev()) << 32) | dev();
    k.b = (static_cast<uint64_t>(dev()) << 32) | dev();
    if (!k) k.a = 1;
    return k;
}

void extend_page_keys(const int32_t* tokens, int len, const std::vector<SessSpan>& spans, int page_tokens, std::vector<Key16>& keys) {
    const int n = sealed_pages(len, page_tokens);
    if (static_cast<int>(keys.size()) > n) keys.resize(static_cast<size_t>(n));
    size_t span = 0;
    for (int p = static_cast<int>(keys.size()); p < n; ++p) {
        Sha256 h;
        if (p == 0) {
            h.update("af-page-1", 9);
            put(h, page_tokens);
        } else {
            put(h, keys.back());
        }
        const int from = p * page_tokens;
        h.update(tokens + from, static_cast<size_t>(page_tokens + 1) * sizeof(int32_t));
        put_spans(h, spans, span, from, from + page_tokens + 1);
        keys.push_back(first16(h.digest()));
    }
}

Key16 checkpoint_key(const int32_t* tokens, int len, const std::vector<SessSpan>& spans, int page_tokens, const std::vector<Key16>& keys) {
    const int n = sealed_pages(len, page_tokens), from = n * page_tokens;
    Sha256 h;
    h.update("af-ckpt-1", 9);
    if (n > 0) put(h, keys[static_cast<size_t>(n - 1)]);
    put(h, len);
    h.update(tokens + from, static_cast<size_t>(len - from) * sizeof(int32_t));
    size_t first = 0;
    put_spans(h, spans, first, from, len);
    return first16(h.digest());
}

std::vector<SessSpan> tail_spans(const std::vector<SessSpan>& spans, int from, int len) {
    std::vector<SessSpan> v;
    for (const auto& s : spans) if (s.end > from && s.start < len) v.push_back(s);
    return v;
}

void IdentityText::add(const std::string& name, const std::string& value) {
    text_ += name + "=";
    for (char c : value) text_ += (c == '\n' || c == '\r') ? ' ' : c;
    text_ += '\n';
}

std::string text_digest(const std::string& text) {
    Sha256 h;
    h.update(text.data(), text.size());
    const auto d = h.digest();
    return hex(d.data(), 32);
}

std::string first_difference(const std::string& a, const std::string& b) {
    if (a == b) return "";
    size_t i = 0, line = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) { if (a[i] == '\n') line = i + 1; ++i; }
    auto rest = [&](const std::string& s) { return line >= s.size() ? std::string("(nothing)") : s.substr(line, std::min<size_t>(s.find('\n', line) - line, 200)); };
    return rest(a) + " | " + rest(b);
}

std::string Identity::hex16() const { return hex(b, 16); }

Identity make_identity(const std::string& common, const std::string& rank0, const std::string& rank1) {
    Sha256 h;
    for (const std::string* s : {&common, &rank0, &rank1}) {
        const uint64_t n = s->size();
        put(h, n);
        h.update(s->data(), s->size());
    }
    const auto d = h.digest();
    Identity id;
    std::memcpy(id.b, d.data(), 32);
    return id;
}

std::string file_digest(const std::string& path) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return "";
    Sha256 h;
    std::vector<uint8_t> buf(1 << 20);
    bool ok = true;
    for (;;) {
        const ssize_t r = read(fd, buf.data(), buf.size());
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) ok = false;
        if (r <= 0) break;
        h.update(buf.data(), static_cast<size_t>(r));
    }
    close(fd);
    const auto d = h.digest();
    return ok ? hex(d.data(), 32) : "";
}

std::string model_digest(const std::string& model_dir) {
    std::vector<std::string> shards;
    DIR* dir = opendir(model_dir.c_str());
    if (dir == nullptr) return "";
    while (const dirent* e = readdir(dir)) {
        const std::string n = e->d_name;
        if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) shards.push_back(n);
    }
    closedir(dir);
    std::sort(shards.begin(), shards.end());

    Sha256 h;
    for (const char* name : {"params.json", "config.json", "model.safetensors.index.json", "consolidated.safetensors.index.json"}) {
        const std::string d = file_digest(model_dir + "/" + name);
        h.update(name, std::strlen(name) + 1);
        h.update(d.data(), d.size());
    }
    constexpr size_t SAMPLE = 1 << 20;
    std::vector<uint8_t> buf(SAMPLE);
    for (const std::string& n : shards) {
        const int fd = open((model_dir + "/" + n).c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st {};
        if (fd < 0 || fstat(fd, &st) != 0) { if (fd >= 0) close(fd); return ""; }
        const uint64_t size = static_cast<uint64_t>(st.st_size);
        h.update(n.c_str(), n.size() + 1);
        put(h, size);
        bool ok = true;
        auto sample = [&](uint64_t off, uint64_t len) {
            len = std::min<uint64_t>(len, size - std::min(off, size));
            for (uint64_t at = 0; ok && at < len; at += SAMPLE) {
                const size_t k = static_cast<size_t>(std::min<uint64_t>(SAMPLE, len - at));
                ok = read_all(fd, buf.data(), k, off + at);
                if (ok) h.update(buf.data(), k);
            }
        };
        uint64_t header = 0;
        if (size >= 8) ok = read_all(fd, reinterpret_cast<uint8_t*>(&header), 8, 0);
        sample(0, 8 + std::min<uint64_t>(header, 64ull << 20));
        for (uint64_t i = 0; i < 8; ++i) sample(size / 8 * i, SAMPLE);
#if defined(POSIX_FADV_DONTNEED)
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);  // the page cache competes with the model for memory
#endif
        close(fd);
        if (!ok) return "";
    }
    const auto d = h.digest();
    return hex(d.data(), 32);
}

} // namespace nc
