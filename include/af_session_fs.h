#pragma once
// File operations of the session store. The store calls nothing else, so that a test can stop, fail or tear any of them.

#include <cstdint>
#include <string>
#include <vector>

namespace nc {

// Results are 0 or a positive count, and -errno on failure.
class SessFs {
public:
    virtual ~SessFs() = default;
    enum Mode { READ, CREATE, APPEND };  // CREATE: new file, for writing. APPEND: existing or new file, read and write
    virtual int     open(const std::string& path, Mode mode, bool direct) = 0;  // direct: skip the page cache if possible
    virtual void    close(int fd) = 0;
    virtual int     write(int fd, const void* p, size_t n, uint64_t off) = 0;   // all of it, or an error
    virtual int64_t read(int fd, void* p, size_t n, uint64_t off) = 0;          // fewer than n only at the end of the file
    virtual int     reserve(int fd, uint64_t bytes) = 0;                        // makes sure that later writes find space
    virtual int     truncate(int fd, uint64_t bytes) = 0;
    virtual int     sync(int fd) = 0;
    virtual int     sync_dir(const std::string& path) = 0;
    virtual int     rename(const std::string& from, const std::string& to) = 0;
    virtual int     unlink(const std::string& path) = 0;
    virtual int     rmdir(const std::string& path) = 0;
    virtual int     mkdir(const std::string& path) = 0;                         // 0 too if it is there and is ours
    virtual int     list(const std::string& path, std::vector<std::string>& names) = 0;
    virtual int64_t size(const std::string& path) = 0;                          // of a regular file, no links
    virtual int64_t mtime(const std::string& path) = 0;
    virtual int     lock(int fd) = 0;                                           // exclusive, fails at once if taken
    virtual int64_t free_bytes(const std::string& path) = 0;
};

class PosixFs : public SessFs {
public:
    int     open(const std::string& path, Mode mode, bool direct) override;
    void    close(int fd) override;
    int     write(int fd, const void* p, size_t n, uint64_t off) override;
    int64_t read(int fd, void* p, size_t n, uint64_t off) override;
    int     reserve(int fd, uint64_t bytes) override;
    int     truncate(int fd, uint64_t bytes) override;
    int     sync(int fd) override;
    int     sync_dir(const std::string& path) override;
    int     rename(const std::string& from, const std::string& to) override;
    int     unlink(const std::string& path) override;
    int     rmdir(const std::string& path) override;
    int     mkdir(const std::string& path) override;
    int     list(const std::string& path, std::vector<std::string>& names) override;
    int64_t size(const std::string& path) override;
    int64_t mtime(const std::string& path) override;
    int     lock(int fd) override;
    int64_t free_bytes(const std::string& path) override;
};

} // namespace nc
