#pragma once
// File systems for the session tests. MemFs keeps what has been synced apart from what has only been written, so a test can cut
// the power at any operation: unsynced writes then survive sector by sector at random, and unsynced names at random too. That is
// harsher than ext4 or XFS, which keep the order of name changes.

#include "af_session_fs.h"

#include <atomic>
#include <cerrno>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace sesstest {

using nc::SessFs;

class MemFs : public SessFs {
public:
    // --- faults ---
    uint64_t steps = 0;                // operations that change something, or that make a change durable
    uint64_t power_off_at = 0;         // 0: never. The operation with this number and all later ones fail
    uint64_t capacity = 1ull << 40;
    std::atomic<bool> off{false};
    std::vector<std::string> trace;    // of the steps, if keep_trace
    bool     keep_trace = false;
    std::function<int(const std::string& op, const std::string& path)> fault;  // returns 0 or an errno to fail with

    // The disk after a power loss. Returns a new file system.
    std::unique_ptr<MemFs> crash(std::mt19937& rng, double keep = 0.5) {
        std::lock_guard<std::mutex> lk(mu_);
        auto n = std::make_unique<MemFs>();
        n->capacity = capacity;
        std::bernoulli_distribution lucky(keep);
        std::map<std::string, std::shared_ptr<Inode>> names = durable_;
        for (const Op& op : pending_) if (lucky(rng)) apply(names, op);
        std::map<Inode*, std::shared_ptr<Inode>> copies;
        for (const auto& kv : names) {
            auto& c = copies[kv.second.get()];
            if (!c) {
                c = std::make_shared<Inode>();
                c->dir = kv.second->dir;
                std::vector<uint8_t> d = kv.second->durable;
                const std::vector<uint8_t>& v = kv.second->data;
                if (kv.second->resized && lucky(rng)) d.resize(v.size());
                for (size_t at = 0; at < v.size(); at += 512) {
                    const size_t k = std::min<size_t>(512, v.size() - at);
                    if (!kv.second->dirty.count(at / 512) || !lucky(rng)) continue;
                    if (d.size() < at + k) d.resize(at + k);
                    std::memcpy(d.data() + at, v.data() + at, k);
                }
                c->data = c->durable = d;
            }
            n->names_[kv.first] = c;
        }
        n->durable_ = n->names_;
        return n;
    }
    // Changes a file, also while a tier uses the file system. False if the file is not there, or not any more.
    bool edit(const std::string& path, const std::function<void(std::vector<uint8_t>&)>& change) {
        if (before_edit) before_edit(path);
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = names_.find(path);
        if (it == names_.end() || it->second->dir) return false;
        change(it->second->data);
        return true;
    }
    std::function<void(const std::string& path)> before_edit;  // without the lock, for a test that lets something else come first
    std::vector<uint8_t>* contents(const std::string& path) {  // for use while nothing runs
        if (before_edit) before_edit(path);  // so a test that edits through this pointer meets the same order
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = names_.find(path);
        return it == names_.end() ? nullptr : &it->second->data;
    }
    std::vector<std::string> files() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::string> v;
        for (const auto& kv : names_) if (!kv.second->dir) v.push_back(kv.first);
        return v;
    }
    bool remove(const std::string& path) {
        if (before_edit) before_edit(path);
        std::lock_guard<std::mutex> lk(mu_);
        durable_.erase(path);
        return names_.erase(path) > 0;
    }
    uint64_t used() const { std::lock_guard<std::mutex> lk(mu_); uint64_t n = 0; for (const auto& kv : names_) n += kv.second->data.size(); return n; }

    // --- SessFs ---
    int open(const std::string& path, Mode mode, bool) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (off) return -EIO;
        auto it = names_.find(path);
        if (mode == READ || (mode == APPEND && it != names_.end())) {
            if (it == names_.end()) return -ENOENT;
        } else {
            if (it != names_.end()) return -EEXIST;
            if (!parent_ok(path)) return -ENOENT;
            if (const int e = step("create", path)) return e;
            auto n = std::make_shared<Inode>();
            it = names_.emplace(path, n).first;
            pending_.push_back({Op::LINK, "", path, n});
        }
        fds_[++next_fd_] = it->second;
        return next_fd_;
    }
    void close(int fd) override { std::lock_guard<std::mutex> lk(mu_); locks_.erase(fd); fds_.erase(fd); }
    int write(int fd, const void* p, size_t n, uint64_t at) override {
        std::lock_guard<std::mutex> lk(mu_);
        const auto f = fds_.at(fd);
        const bool dies = steps + 1 == power_off_at && !off;
        const int e = step("write", name_of(f.get()));
        if (e != 0 && !dies) return e;
        bool full = false;
        if (at + n > f->data.size()) {
            const uint64_t room = capacity - std::min(capacity, total()), end = f->data.size() + room;
            if (at + n > end) { full = true; n = at < end ? static_cast<size_t>(end - at) : 0; }
            f->data.resize(std::max<uint64_t>(f->data.size(), at + n));
            f->resized = true;
        }
        std::memcpy(f->data.data() + at, p, n);
        for (uint64_t s = at / 512; s * 512 < at + n; ++s) f->dirty.insert(s);
        // What fits is written, and a write that the power loss interrupts may have reached the disk in part
        return full ? -ENOSPC : e;
    }
    int64_t read(int fd, void* p, size_t n, uint64_t at) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (off) return -EIO;
        const auto f = fds_.at(fd);
        if (fault) if (const int e = fault("read", name_of(f.get()))) return -e;
        if (at >= f->data.size()) return 0;
        n = std::min<size_t>(n, f->data.size() - at);
        std::memcpy(p, f->data.data() + at, n);
        return static_cast<int64_t>(n);
    }
    int reserve(int fd, uint64_t bytes) override {
        std::lock_guard<std::mutex> lk(mu_);
        const auto f = fds_.at(fd);
        if (const int e = step("reserve", name_of(f.get()))) return e;
        if (bytes > f->data.size()) {
            if (total() + bytes - f->data.size() > capacity) return -ENOSPC;
            f->data.resize(bytes);
            f->resized = true;
        }
        return 0;
    }
    int truncate(int fd, uint64_t bytes) override {
        std::lock_guard<std::mutex> lk(mu_);
        const auto f = fds_.at(fd);
        if (const int e = step("truncate", name_of(f.get()))) return e;
        f->data.resize(bytes);
        f->resized = true;
        return 0;
    }
    int sync(int fd) override {
        std::lock_guard<std::mutex> lk(mu_);
        const auto f = fds_.at(fd);
        if (const int e = step("sync", name_of(f.get()))) return e;
        f->durable = f->data;
        f->dirty.clear();
        f->resized = false;
        return 0;
    }
    int sync_dir(const std::string& path) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (const int e = step("sync_dir", path)) return e;
        std::vector<Op> rest;
        for (const Op& op : pending_) {
            if (parent(op.from) == path || parent(op.to) == path) apply(durable_, op);
            else rest.push_back(op);
        }
        pending_.swap(rest);
        return 0;
    }
    int rename(const std::string& a, const std::string& b) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (const int e = step("rename", b)) return e;
        const auto it = names_.find(a);
        if (it == names_.end() || !parent_ok(b)) return -ENOENT;
        auto n = it->second;
        names_.erase(it);
        names_[b] = n;
        pending_.push_back({Op::MOVE, a, b, n});
        return 0;
    }
    int unlink(const std::string& path) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (off) return -EIO;
        const auto it = names_.find(path);
        if (it == names_.end()) return -ENOENT;
        if (const int e = step("unlink", path)) return e;
        pending_.push_back({Op::UNLINK, path, "", it->second});
        names_.erase(it);
        return 0;
    }
    int rmdir(const std::string& path) override {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& kv : names_) if (parent(kv.first) == path) return -ENOTEMPTY;
        const auto it = names_.find(path);
        if (it == names_.end()) return -ENOENT;
        names_.erase(it);
        durable_.erase(path);
        return 0;
    }
    int mkdir(const std::string& path) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (off) return -EIO;
        if (names_.count(path)) return 0;
        auto n = std::make_shared<Inode>();
        n->dir = true;
        names_[path] = n;
        durable_[path] = n;  // directories come before anything that matters
        return 0;
    }
    int list(const std::string& path, std::vector<std::string>& out) override {
        std::lock_guard<std::mutex> lk(mu_);
        out.clear();
        if (off) return -EIO;
        if (!names_.count(path)) return -ENOENT;
        for (const auto& kv : names_) if (parent(kv.first) == path && kv.first != path) out.push_back(kv.first.substr(path.size() + 1));
        return 0;
    }
    int64_t size(const std::string& path) override {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = names_.find(path);
        if (off || it == names_.end()) return -ENOENT;
        return it->second->dir ? -EINVAL : static_cast<int64_t>(it->second->data.size());
    }
    int64_t mtime(const std::string& path) override {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = names_.find(path);
        return it == names_.end() ? -ENOENT : (times.count(path) ? times[path] : 1);
    }
    std::map<std::string, int64_t> times;
    int lock(int fd) override {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& kv : locks_) if (kv.second == fds_.at(fd).get()) return -EWOULDBLOCK;
        locks_[fd] = fds_.at(fd).get();
        return 0;
    }
    int64_t free_bytes(const std::string&) override {
        std::lock_guard<std::mutex> lk(mu_);
        return static_cast<int64_t>(capacity - std::min(capacity, total()));
    }

private:
    struct Inode {
        std::vector<uint8_t> data, durable;
        std::set<uint64_t> dirty;  // sectors written since the last sync
        bool resized = false, dir = false;
    };
    struct Op { enum Type { LINK, MOVE, UNLINK } type; std::string from, to; std::shared_ptr<Inode> node; };

    static std::string parent(const std::string& p) { const size_t s = p.rfind('/'); return s == std::string::npos ? "" : p.substr(0, s); }
    bool parent_ok(const std::string& p) const { const auto it = names_.find(parent(p)); return it != names_.end() && it->second->dir; }
    static void apply(std::map<std::string, std::shared_ptr<Inode>>& names, const Op& op) {
        if (op.type == Op::LINK) names[op.to] = op.node;
        if (op.type == Op::MOVE) { const auto it = names.find(op.from); if (it != names.end() && it->second == op.node) names.erase(it); names[op.to] = op.node; }
        if (op.type == Op::UNLINK) { const auto it = names.find(op.from); if (it != names.end() && it->second == op.node) names.erase(it); }
    }
    uint64_t total() const { uint64_t n = 0; for (const auto& kv : names_) n += kv.second->data.size(); return n; }
    std::string name_of(const Inode* n) const { for (const auto& kv : names_) if (kv.second.get() == n) return kv.first; return "?"; }
    int step(const char* op, const std::string& path) {
        if (off) return -EIO;
        ++steps;
        if (keep_trace) trace.push_back(std::string(op) + " " + path);
        if (steps == power_off_at) { off = true; return -EIO; }
        if (fault) if (const int e = fault(op, path)) return -e;
        return 0;
    }

    mutable std::mutex mu_;
    std::map<std::string, std::shared_ptr<Inode>> names_, durable_;
    std::vector<Op> pending_;
    std::map<int, std::shared_ptr<Inode>> fds_;
    std::map<int, Inode*> locks_;
    int next_fd_ = 0;
};

} // namespace sesstest
