#include "af_session_fs.h"

#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace nc {

int PosixFs::open(const std::string& path, Mode mode, bool direct) {
    int flags = O_CLOEXEC | O_NOFOLLOW;
    flags |= mode == READ ? O_RDONLY : mode == CREATE ? (O_WRONLY | O_CREAT | O_EXCL) : (O_RDWR | O_CREAT);
#if defined(O_DIRECT)
    if (direct) {
        const int fd = ::open(path.c_str(), flags | O_DIRECT, 0600);
        if (fd >= 0) return fd;
        if (errno != EINVAL) return -errno;
        // tmpfs has no direct I/O. Linux may have created the file before it said so.
        if (mode == CREATE) flags &= ~O_EXCL;
    }
#else
    (void)direct;
#endif
    const int fd = ::open(path.c_str(), flags, 0600);
    return fd >= 0 ? fd : -errno;
}

void PosixFs::close(int fd) { ::close(fd); }

int PosixFs::write(int fd, const void* p, size_t n, uint64_t off) {
    const char* c = static_cast<const char*>(p);
    while (n > 0) {
        const ssize_t w = ::pwrite(fd, c, n, static_cast<off_t>(off));
        if (w < 0 && errno == EINTR) continue;
        if (w < 0) return -errno;
        if (w == 0) return -EIO;
        c += w; off += static_cast<uint64_t>(w); n -= static_cast<size_t>(w);
    }
    return 0;
}

int64_t PosixFs::read(int fd, void* p, size_t n, uint64_t off) {
    char* c = static_cast<char*>(p);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, c + got, n - got, static_cast<off_t>(off + got));
        if (r < 0 && errno == EINTR) continue;
        if (r < 0 && errno == EINVAL && got % 4096 != 0) break;  // the file ended there, and a direct read cannot go on
        if (r < 0) return -errno;
        if (r == 0) break;
        got += static_cast<size_t>(r);
    }
    return static_cast<int64_t>(got);
}

int PosixFs::reserve(int fd, uint64_t bytes) {
#if defined(__linux__)
    if (::fallocate(fd, 0, 0, static_cast<off_t>(bytes)) != 0 && errno != EOPNOTSUPP && errno != ENOSYS) return -errno;
    return 0;
#else
    (void)bytes;
    return 0;
#endif
}

int PosixFs::truncate(int fd, uint64_t bytes) { return ::ftruncate(fd, static_cast<off_t>(bytes)) == 0 ? 0 : -errno; }

int PosixFs::sync(int fd) {
#if defined(__APPLE__)
    return ::fsync(fd) == 0 ? 0 : -errno;
#else
    return ::fdatasync(fd) == 0 ? 0 : -errno;
#endif
}

int PosixFs::sync_dir(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return -errno;
    const int r = ::fsync(fd) == 0 ? 0 : -errno;
    ::close(fd);
    return r;
}

int PosixFs::rename(const std::string& a, const std::string& b) { return ::rename(a.c_str(), b.c_str()) == 0 ? 0 : -errno; }
int PosixFs::unlink(const std::string& path) { return ::unlink(path.c_str()) == 0 ? 0 : -errno; }
int PosixFs::rmdir(const std::string& path) { return ::rmdir(path.c_str()) == 0 ? 0 : -errno; }

int PosixFs::mkdir(const std::string& path) {
    if (::mkdir(path.c_str(), 0700) == 0) return 0;
    if (errno != EEXIST) return -errno;
    struct stat st {};
    if (::lstat(path.c_str(), &st) != 0) return -errno;
    if (!S_ISDIR(st.st_mode)) return -ENOTDIR;
    return st.st_uid == ::geteuid() ? 0 : -EPERM;  // the files hold what users wrote
}

int PosixFs::list(const std::string& path, std::vector<std::string>& names) {
    names.clear();
    DIR* d = ::opendir(path.c_str());
    if (d == nullptr) return -errno;
    while (const dirent* e = ::readdir(d)) {
        const std::string n = e->d_name;
        if (n != "." && n != "..") names.push_back(n);
    }
    ::closedir(d);
    return 0;
}

int64_t PosixFs::size(const std::string& path) {
    struct stat st {};
    if (::lstat(path.c_str(), &st) != 0) return -errno;
    return S_ISREG(st.st_mode) ? static_cast<int64_t>(st.st_size) : -EINVAL;
}

int64_t PosixFs::mtime(const std::string& path) {
    struct stat st {};
    return ::lstat(path.c_str(), &st) != 0 ? -errno : static_cast<int64_t>(st.st_mtime);
}

int PosixFs::lock(int fd) { return ::flock(fd, LOCK_EX | LOCK_NB) == 0 ? 0 : -errno; }

int64_t PosixFs::free_bytes(const std::string& path) {
    struct statvfs st {};
    if (::statvfs(path.c_str(), &st) != 0) return -errno;
    return static_cast<int64_t>(st.f_bavail) * static_cast<int64_t>(st.f_frsize);
}

} // namespace nc
