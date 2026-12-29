#include "af_pair.h"

#include "af_knobs.h"
#include "nc_config.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

extern char** environ;

namespace nc {
namespace {

constexpr uint32_t kMagic = 0x31504641u;       // "AFP1"
constexpr uint32_t kMaxText = 256u * 1024u;
constexpr int      kTimeoutMs = 30000;

// The first six are PER_RANK in arcflash/lib/af_config.py and its upstream counterparts, the rest describe one machine or one test.
const char* const kPerRank[] = {"NC_TP_RANK", "NCCL_IB_HCA", "NCCL_SOCKET_IFNAME", "NCCL_IB_GID_INDEX", "NC_RDMA_HCAS", "NC_RDMA_PROXY_CPU",
                                "CUDA_VISIBLE_DEVICES", "AF_E2E_TAP", "AF_MTP_TRACE_OUT"};

std::string g_text;

uint64_t fnv(const void* p, size_t n, uint64_t h) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
constexpr uint64_t kSeed = 1469598103934665603ull;

std::string hex(uint64_t v) {
    char b[20];
    std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(v));
    return b;
}

std::string file_hash(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) return "unknown";
    std::vector<unsigned char> buf(1 << 20);
    uint64_t h = kSeed;
    size_t n = 0;
    while ((n = std::fread(buf.data(), 1, buf.size(), f)) > 0) h = fnv(buf.data(), n, h);
    std::fclose(f);
    return hex(h);
}

bool secret(const std::string& name) {
    for (const char* w : {"KEY", "TOKEN", "SECRET", "PASSW", "CREDENTIAL"}) if (name.find(w) != std::string::npos) return true;
    return false;
}

std::map<std::string, std::string> parse(const std::string& text) {
    std::map<std::string, std::string> m;
    for (size_t at = 0; at < text.size();) {
        size_t end = text.find('\n', at);
        if (end == std::string::npos) end = text.size();
        const std::string line = text.substr(at, end - at);
        const size_t eq = line.find('=');
        if (eq != std::string::npos) m[line.substr(0, eq)] = line.substr(eq + 1);
        at = end + 1;
    }
    return m;
}

using Clock = std::chrono::steady_clock;

// Moves n bytes or fails at the deadline. The socket itself stays in the mode it has.
bool move(int fd, void* buf, size_t n, bool sending, Clock::time_point until) {
    auto* p = static_cast<char*>(buf);
    while (n > 0) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - Clock::now()).count();
        if (left <= 0) return false;
        pollfd pf{fd, static_cast<short>(sending ? POLLOUT : POLLIN), 0};
        const int r = poll(&pf, 1, static_cast<int>(left));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        const ssize_t k = sending ? send(fd, p, n, MSG_NOSIGNAL | MSG_DONTWAIT) : recv(fd, p, n, MSG_DONTWAIT);
        if (k < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (k <= 0) return false;
        p += k;
        n -= static_cast<size_t>(k);
    }
    return true;
}

bool put_text(int fd, const std::string& s, Clock::time_point until) {
    uint32_t head[2] = {kMagic, static_cast<uint32_t>(s.size())};
    return move(fd, head, sizeof(head), true, until) && move(fd, const_cast<char*>(s.data()), s.size(), true, until);
}

bool get_text(int fd, std::string& s, Clock::time_point until) {
    uint32_t head[2] = {0, 0};
    if (!move(fd, head, sizeof(head), false, until) || head[0] != kMagic || head[1] > kMaxText) return false;
    s.resize(head[1]);
    return move(fd, &s[0], s.size(), false, until);
}

} // namespace

std::string af_pair_text(const RuntimeConfig& rt) {
    std::vector<std::string> lines;
    auto add = [&](const std::string& name, const std::string& value) { lines.push_back(name + "=" + value); };
    auto num = [&](const char* name, long long v) { add(name, std::to_string(v)); };
    add("engine file", file_hash("/proc/self/exe"));
    if (!af_str(AF_MTP_ADAPTER).empty()) add("AF_MTP_ADAPTER file", file_hash(af_str(AF_MTP_ADAPTER).c_str()));
    num("--gdp-quant", static_cast<int>(rt.gdp_quant));
    num("--lm-head-quant", static_cast<int>(rt.lm_head_quant));
    num("--trunk-quant", static_cast<int>(rt.trunk_quant));
    num("latent quant", static_cast<int>(rt.latent_quant));
    num("--max-seq-len", rt.max_seq_len);
    num("--max-batch", rt.max_batch_tokens);
    num("--slots", rt.max_slots);
    num("--mtp", rt.mtp_steps);
    num("--tp", rt.tp_world);
    num("shortcut overlap", rt.enable_shortcut_overlap);
    const size_t cut = rt.pca_sidecar_path.find_last_of('/');       // the folder may differ, the file must not
    add("--pca-sidecar", cut == std::string::npos ? rt.pca_sidecar_path : rt.pca_sidecar_path.substr(cut + 1));

    const auto skip = [](const std::string& name) {
        return std::any_of(std::begin(kPerRank), std::end(kPerRank), [&](const char* p) { return name == p; });
    };
    // ArcFlash knobs with their resolved values, so a default that is written out equals one that is not
    for (const auto& kv : parse(af_dump(false))) if (!skip(kv.first)) add(kv.first, kv.second);
    for (char** e = environ; e != nullptr && *e != nullptr; ++e) {
        const std::string s = *e;
        const size_t eq = s.find('=');
        if (eq == std::string::npos) continue;
        const std::string name = s.substr(0, eq);
        if (name.rfind("NC_", 0) != 0 && name.rfind("NCCL_", 0) != 0 && name.rfind("CUDA_", 0) != 0) continue;
        if (skip(name)) continue;
        std::string value = s.substr(eq + 1);
        if (secret(name)) value = "hash " + hex(fnv(value.data(), value.size(), kSeed));
        std::replace(value.begin(), value.end(), '\n', ' ');
        add(name, value);
    }
    std::sort(lines.begin(), lines.end());
    std::string out;
    for (const auto& l : lines) out += l + "\n";
    return out;
}

void af_pair_prepare(const RuntimeConfig& rt) {
    if (af(AF_PAIR_CHECK) != 0) g_text = af_pair_text(rt);
}

std::vector<std::string> af_pair_diff(const std::string& text0, const std::string& text1, int other_rank) {
    const auto a = parse(text0), b = parse(text1);
    std::vector<std::string> out;
    auto say = [&](const std::string& n, const std::string* x, const std::string* y) {
        auto one = [&](const std::string* v) { return v ? n + "=" + *v : n + " is not set"; };
        out.push_back("rank 0: " + one(x) + " | rank " + std::to_string(other_rank) + ": " + one(y));
    };
    for (const auto& kv : a) {
        const auto it = b.find(kv.first);
        if (it == b.end()) say(kv.first, &kv.second, nullptr);
        else if (it->second != kv.second) say(kv.first, &kv.second, &it->second);
    }
    for (const auto& kv : b) if (a.find(kv.first) == a.end()) say(kv.first, nullptr, &kv.second);
    return out;
}

bool af_pair_exchange(int rank, const std::vector<int>& fds, const std::string& mine, int timeout_ms, std::string& report) {
    bool ok = true;
    for (size_t w = 0; w < fds.size(); ++w) {
        const int other = rank == 0 ? static_cast<int>(w) + 1 : 0;
        const auto until = Clock::now() + std::chrono::milliseconds(timeout_ms);
        std::string theirs;
        const bool talked = rank == 0 ? put_text(fds[w], mine, until) && get_text(fds[w], theirs, until)
                                      : get_text(fds[w], theirs, until) && put_text(fds[w], mine, until);
        if (!talked) {
            report += "rank " + std::to_string(other) + " did not take part. AF_PAIR_CHECK must have the same value on both ranks\n";
            ok = false;
            continue;
        }
        const auto diff = rank == 0 ? af_pair_diff(mine, theirs, other) : af_pair_diff(theirs, mine, rank);
        for (const auto& d : diff) report += d + "\n";
        ok = ok && diff.empty();
    }
    return ok;
}

bool af_pair_check(int rank, const std::vector<int>& fds) {
    if (af(AF_PAIR_CHECK) == 0) return true;
    std::string report;
    if (af_pair_exchange(rank, fds, g_text, kTimeoutMs, report)) {
        std::printf("[af] rank %d: both ranks run the same engine with the same settings.\n", rank);
        std::fflush(stdout);
        return true;
    }
    std::fprintf(stderr, "[af] rank %d: the ranks do not match, stopping before the weights are loaded:\n%s", rank, report.c_str());
    std::fflush(stderr);
    return false;
}

} // namespace nc
