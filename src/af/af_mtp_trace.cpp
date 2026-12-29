#include "af_mtp_trace.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nc {
namespace {

constexpr int64_t kRec = static_cast<int64_t>(sizeof(AfMtpTraceRec));
constexpr int64_t kSay = 10000;

} // namespace

AfMtpTraceWriter::~AfMtpTraceWriter() { close_file(); }

void AfMtpTraceWriter::close_file() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
}

std::string AfMtpTraceWriter::open(const std::string& path, int64_t cap) {
    close_file();
    path_ = path;
    cap_ = cap;
    records_ = 0;
    fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (fd_ < 0) return path + ": " + std::strerror(errno);
    struct stat st{};
    std::string why;
    if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode)) why = "not a regular file";
    else if (st.st_size % kRec != 0) why = "its size is not a multiple of " + std::to_string(kRec) + " bytes, so it is no trace";
    else if (st.st_size > 0) {
        struct { uint16_t depth, accepted; float temp; } h{};
        static_assert(sizeof(h) == 8, "head of a record");
        if (::pread(fd_, &h, sizeof(h), 0) != static_cast<ssize_t>(sizeof(h)) || h.depth > 7 || h.accepted > 1 || !(h.temp >= 0.0f && h.temp <= 100.0f)) {
            why = "its first bytes are no trace record";
        }
    }
    if (!why.empty()) {
        close_file();
        return path + ": " + why;
    }
    records_ = st.st_size / kRec;
    std::printf("[af-mtp-trace] %s: %lld records there, collecting up to %lld (%.2f GiB)\n", path.c_str(), static_cast<long long>(records_),
                static_cast<long long>(cap_), static_cast<double>(cap_ * kRec) / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);
    if (records_ >= cap_) close_file();
    return "";
}

void AfMtpTraceWriter::add(const AfMtpTraceRec* recs, int n) {
    if (fd_ < 0 || n <= 0) return;
    const int64_t take = std::min<int64_t>(n, cap_ - records_), bytes = take * kRec;
    const char* p = reinterpret_cast<const char*>(recs);
    int64_t done = 0;
    while (done < bytes) {
        const ssize_t k = ::write(fd_, p + done, static_cast<size_t>(bytes - done));
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) {
            const std::string why = k < 0 ? std::strerror(errno) : "nothing was written";
            const int64_t whole = records_ + done / kRec;
            const bool cut = ::ftruncate(fd_, static_cast<off_t>(whole * kRec)) == 0;
            std::fprintf(stderr, "[af-mtp-trace] %s: %s. Stopped after %lld records%s. The engine goes on.\n", path_.c_str(), why.c_str(),
                         static_cast<long long>(whole), cut ? "" : ", the last one may be incomplete");
            records_ = whole;
            close_file();
            return;
        }
        done += k;
    }
    const int64_t before = records_;
    records_ += take;
    if (records_ >= cap_) {
        std::printf("[af-mtp-trace] %s is complete with %lld records\n", path_.c_str(), static_cast<long long>(records_));
        close_file();
    } else if (before / kSay != records_ / kSay) {
        std::printf("[af-mtp-trace] %lld of %lld records\n", static_cast<long long>(records_), static_cast<long long>(cap_));
    } else {
        return;
    }
    std::fflush(stdout);
}

} // namespace nc
