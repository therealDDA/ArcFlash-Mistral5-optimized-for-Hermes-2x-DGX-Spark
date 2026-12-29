#pragma once
// Reads the LM head of a checkpoint as BF16 rows [V, D] on the host: from the FITQ2 FQ6 tensors, or from a raw BF16 "output.weight".
// The FQ6 path gives the bytes of launch_fitq_dequant_unrotate_rows() (src/kernels/fitq_kernels.cu) and tools/af_pca.py: decode, scale and
// round to BF16, undo the 128 point Hadamard rotation and the input signs, round again. Host only, no CUDA. Used by offline tools.

#include "af_mtp_adapter.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace nc {
namespace fq6 {

constexpr int      WORDS = 48;                      // uint32 words of a tile of 16 x 16 weights
constexpr float    UNIT = 0.03549775481224060f;     // step of the FQ6 grid, multiplies the stored row scales
constexpr float    INV_SQRT_128 = 0.08838834764831844f;
constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

inline uint32_t swar(uint32_t x, uint32_t k) {
    const uint32_t a = x * k;
    return a + ((a >> 4) & 0x0F0F0F0Fu) * 0xFFFFFFF1u;
}

// Four codes (one per byte, first column lowest) for columns 4c to 4c+3 of row r of a tile
inline uint32_t codes(const uint32_t* w, int r, int c) {
    const uint32_t cur = w[r], prev = w[(r + 15) % 16];
    const int shift = 8 * (c + 1);
    const uint32_t x = shift == 32 ? cur : (prev << shift) | (cur >> (32 - shift));
    const uint32_t fine = (w[16 + 2 * r + c / 2] >> ((c % 2) * 4)) & 0x0F0F0F0Fu;
    return 3u * (swar(x, K0[c]) + swar(x, K1[c])) + (fine << 2);
}

// Rows [16 * n0, 16 * n1) into out[(row - 16 * n0) * K ...]. streams is [K/16, N/16, 48] as in the file, scale the stored one.
inline void rows(const uint32_t* streams, const float* scale, const uint32_t* signs, int N, int K, int n0, int n1, uint16_t* out) {
    const int kt = K / 16, nt = N / 16;
    std::vector<float> x(static_cast<size_t>(K) * 16);
    for (int n = n0; n < n1; ++n) {
        float s[16];
        for (int r = 0; r < 16; ++r) s[r] = scale[n * 16 + r] * UNIT;
        for (int k = 0; k < kt; ++k) {
            const uint32_t* w = streams + (static_cast<size_t>(k) * static_cast<size_t>(nt) + static_cast<size_t>(n)) * WORDS;
            for (int r = 0; r < 16; ++r) for (int c = 0; c < 4; ++c) {
                const uint32_t q = codes(w, r, c);
                for (int i = 0; i < 4; ++i) {
                    const float code = static_cast<float>(static_cast<int>((q >> (8 * i)) & 255u) - 120);
                    x[static_cast<size_t>(r) * K + k * 16 + c * 4 + i] = af_bf16_to_f32(af_f32_to_bf16(code * s[r]));
                }
            }
        }
        for (int r = 0; r < 16; ++r) {
            float* row = x.data() + static_cast<size_t>(r) * K;
            uint16_t* dst = out + (static_cast<size_t>(n - n0) * 16 + r) * K;
            for (int b = 0; b < K; b += 128) {
                float* v = row + b;
                for (int st = 1; st < 128; st *= 2) {
                    for (int i = 0; i < 128; i += 2 * st) for (int j = i; j < i + st; ++j) {
                        const float p = v[j], q = v[j + st];
                        v[j] = p + q;
                        v[j + st] = p - q;
                    }
                }
            }
            for (int j = 0; j < K; ++j) {
                const float v = row[j] * INV_SQRT_128;
                dst[j] = af_f32_to_bf16(((signs[j / 32] >> (j % 32)) & 1u) ? -v : v);
            }
        }
    }
}

struct Tensor {
    std::string file, dtype;
    std::vector<int64_t> shape;
    uint64_t at = 0, bytes = 0;     // absolute offset
    int64_t items() const {
        int64_t n = 1;
        for (int64_t s : shape) n *= s;
        return n;
    }
};

// Finds `name` in a safetensors header. 0 = not there, 1 = found, -1 = damaged. A tensor entry holds no nested object.
inline int find_tensor(const std::string& hdr, const std::string& name, Tensor& t) {
    const std::string key = "\"" + name + "\"";
    const auto skip = [&](size_t p) { return hdr.find_first_not_of(" \t\r\n", p); };
    for (size_t p = hdr.find(key); p != std::string::npos; p = hdr.find(key, p + 1)) {
        size_t q = skip(p + key.size());
        if (q == std::string::npos || hdr[q] != ':') continue;
        q = skip(q + 1);
        if (q == std::string::npos || hdr[q] != '{') continue;
        const size_t end = hdr.find('}', q);
        if (end == std::string::npos) return -1;
        const std::string e = hdr.substr(q, end - q);
        const auto list = [&](const char* field, std::vector<int64_t>& out) {
            const size_t f = e.find(field), a = f == std::string::npos ? f : e.find('[', f), z = a == std::string::npos ? a : e.find(']', a);
            if (z == std::string::npos) return false;
            const char* s = e.c_str() + a + 1;
            const char* stop = e.c_str() + z;
            while (s < stop) {
                char* next = nullptr;
                const long long v = std::strtoll(s, &next, 10);
                if (next == s || v < 0) return false;
                out.push_back(v);
                s = next;
                while (s < stop && (*s == ',' || *s == ' ')) ++s;
            }
            return !out.empty();
        };
        std::vector<int64_t> off;
        t.shape.clear();
        const size_t d = e.find("\"dtype\""), a = d == std::string::npos ? d : e.find('"', e.find(':', d)), z = a == std::string::npos ? a : e.find('"', a + 1);
        if (z == std::string::npos || !list("\"shape\"", t.shape) || !list("\"data_offsets\"", off) || off.size() != 2 || off[0] >= off[1]) return -1;
        t.dtype = e.substr(a + 1, z - a - 1);
        t.at = static_cast<uint64_t>(off[0]);
        t.bytes = static_cast<uint64_t>(off[1] - off[0]);
        return 1;
    }
    return 0;
}

struct Fd {
    int fd = -1;
    explicit Fd(const std::string& path) : fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {}
    ~Fd() { if (fd >= 0) ::close(fd); }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    bool read(void* p, uint64_t n, uint64_t at) const {
        auto* c = static_cast<char*>(p);
        while (n > 0) {
            const ssize_t k = ::pread(fd, c, static_cast<size_t>(std::min<uint64_t>(n, 1u << 30)), static_cast<off_t>(at));
            if (k <= 0) return false;
            c += k;
            n -= static_cast<uint64_t>(k);
            at += static_cast<uint64_t>(k);
        }
        return true;
    }
};

} // namespace fq6

// T is any 16 bit type (uint16_t, __nv_bfloat16). "" or what is wrong. `from` names the format that was read.
template <class T>
std::string af_load_output_head(const std::string& dir, std::vector<T>& out, int& V, int& D, std::string& from) {
    static_assert(sizeof(T) == 2, "BF16");
    const std::string STREAMS = "output.weight.streams", SCALES = "output.weight.s_row", SIGNS = "HEAD.in.lm_head.signs",
                      ROT_OUT = "output.weight.out_signs", RAW = "output.weight";
    DIR* dp = ::opendir(dir.c_str());
    if (dp == nullptr) return "cannot open the folder " + dir;
    std::vector<std::string> files;
    while (const dirent* e = ::readdir(dp)) {
        const std::string n = e->d_name;
        if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) files.push_back(dir + "/" + n);
    }
    ::closedir(dp);
    std::sort(files.begin(), files.end());
    std::map<std::string, fq6::Tensor> found;
    for (const auto& path : files) {
        fq6::Fd f(path);
        struct stat st{};
        uint64_t len = 0;
        if (f.fd < 0 || ::fstat(f.fd, &st) != 0 || st.st_size < 8 || !f.read(&len, 8, 0)) return "cannot read " + path;
        const uint64_t size = static_cast<uint64_t>(st.st_size);
        if (len > 100000000u || len > size - 8) return path + " has an invalid header length";
        std::string hdr(static_cast<size_t>(len), '\0');
        if (!f.read(&hdr[0], len, 8)) return "cannot read the header of " + path;
        for (const auto& name : {STREAMS, SCALES, SIGNS, ROT_OUT, RAW}) {
            fq6::Tensor t;
            const int r = fq6::find_tensor(hdr, name, t);
            if (r == 0) continue;
            if (r < 0 || t.at + t.bytes > size - 8 - len) return path + " has a damaged entry for " + name;
            t.at += 8 + len;
            t.file = path;
            if (!found.emplace(name, t).second) return name + " is in more than one file";
        }
    }
    if (found.count(STREAMS) != 0) {
        for (const auto& n : {SCALES, SIGNS}) if (found.count(n) == 0) return "missing " + n;
        if (found.count(ROT_OUT) != 0) return ROT_OUT + " is present, this head has rotated rows";
        const fq6::Tensor &t = found[STREAMS], &sc = found[SCALES], &sg = found[SIGNS];
        const auto words = [](const fq6::Tensor& x) { return x.dtype == "U32" || x.dtype == "I32"; };
        if (t.shape.size() != 3 || t.shape[2] != fq6::WORDS || !words(t) || t.items() * 4 != static_cast<int64_t>(t.bytes) || t.shape[0] > 4096 ||
            t.shape[1] > (1 << 20)) return STREAMS + " is not [D/16, V/16, 48] words";
        D = static_cast<int>(t.shape[0]) * 16;
        V = static_cast<int>(t.shape[1]) * 16;
        if (D % 128 != 0) return "the FQ6 head has " + std::to_string(D) + " columns, not a multiple of 128";
        if (sc.dtype != "F32" || sc.items() != V || sc.bytes != static_cast<uint64_t>(V) * 4) return SCALES + " does not fit";
        if (!words(sg) || sg.items() != D / 32 || sg.bytes != static_cast<uint64_t>(D / 8)) return SIGNS + " does not fit";
        std::vector<float> scale(static_cast<size_t>(V));
        std::vector<uint32_t> signs(static_cast<size_t>(D / 32));
        if (!fq6::Fd(sc.file).read(scale.data(), sc.bytes, sc.at) || !fq6::Fd(sg.file).read(signs.data(), sg.bytes, sg.at)) return "cannot read the scales or signs";
        for (float s : scale) if (!std::isfinite(s)) return SCALES + " holds a value that is not finite";
        fq6::Fd f(t.file);
        const uint64_t page = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE)), lo = t.at / page * page, span = t.at + t.bytes - lo;
        void* map = f.fd < 0 ? MAP_FAILED : ::mmap(nullptr, static_cast<size_t>(span), PROT_READ, MAP_PRIVATE, f.fd, static_cast<off_t>(lo));
        if (map == MAP_FAILED) return "cannot map " + t.file;
        ::madvise(map, static_cast<size_t>(span), MADV_WILLNEED);
        const char* base = static_cast<const char*>(map) + (t.at - lo);
        std::vector<uint32_t> copy;                     // safetensors only promises offsets that are multiples of 8, and old files not even that
        if (reinterpret_cast<uintptr_t>(base) % 4 != 0) {
            copy.resize(static_cast<size_t>(t.bytes / 4));
            std::memcpy(copy.data(), base, static_cast<size_t>(t.bytes));
        }
        const uint32_t* streams = copy.empty() ? reinterpret_cast<const uint32_t*>(base) : copy.data();
        out.resize(static_cast<size_t>(V) * static_cast<size_t>(D));
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        std::atomic<int> next{0};
        const int nt = V / 16, step = 64, use = static_cast<int>(std::max(1u, std::min(20u, std::thread::hardware_concurrency())));
        std::vector<std::thread> pool;
        for (int i = 0; i < use; ++i) pool.emplace_back([&] {
            for (int n; (n = next.fetch_add(step)) < nt;)
                fq6::rows(streams, scale.data(), signs.data(), V, D, n, std::min(nt, n + step), dst + static_cast<size_t>(n) * 16 * static_cast<size_t>(D));
        });
        for (auto& th : pool) th.join();
        ::munmap(map, static_cast<size_t>(span));
        from = "FITQ2 FQ6, " + t.file;
        return "";
    }
    if (found.count(RAW) == 0) return dir + " holds neither " + STREAMS + " nor " + RAW;
    const fq6::Tensor& t = found[RAW];
    if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[0] > (1 << 24) || t.shape[1] > 65536 || t.items() * 2 != static_cast<int64_t>(t.bytes)) {
        return RAW + " is not a BF16 matrix";
    }
    V = static_cast<int>(t.shape[0]);
    D = static_cast<int>(t.shape[1]);
    out.resize(static_cast<size_t>(V) * static_cast<size_t>(D));
    if (!fq6::Fd(t.file).read(out.data(), t.bytes, t.at)) return "cannot read " + RAW;
    from = "BF16, " + t.file;
    return "";
}

} // namespace nc
