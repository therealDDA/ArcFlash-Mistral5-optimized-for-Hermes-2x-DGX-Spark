#pragma once
// Session files of one rank: segments of sealed KV pages, checkpoints, and an append only manifest. Host only, no CUDA.
//
//   <dir>/v1/<identity>/rank<r>/LOCK MANIFEST seg/<id>.afs ckpt/<id>-<gen>.afc tmp/
//
// A file is written to tmp/, synced and renamed, its directory is synced, and only then does the manifest name it. So whatever
// the manifest lists is complete, and whatever it does not list is rubbish that the next start deletes. A checkpoint can be used
// once rank 0 has written COMMIT for it, which happens after both ranks have it in their manifests.

#include "af_session_fs.h"
#include "af_session_key.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace nc {

constexpr int      SESS_FORMAT    = 1;
constexpr int      SESS_SEG_PAGES = 64;
constexpr uint32_t SESS_BLOCK     = 4096;      // alignment of everything in a file
constexpr uint32_t SESS_PIECE     = 4u << 20;  // bytes per checksum in a checkpoint

inline uint64_t sess_round(uint64_t n) { return (n + SESS_BLOCK - 1) / SESS_BLOCK * SESS_BLOCK; }

// What one rank stores for a page and for a checkpoint
struct SessShape {
    int      rank = 0, world = 1;
    int      split = 0;        // 1: a page is this rank's half of a bundle
    int      page_tokens = 256;
    uint32_t page_bytes = 0;   // one page of every layer, keys and index
    uint64_t conv = 0, ssm = 0, hidden = 0;
    uint32_t stride() const { return static_cast<uint32_t>(sess_round(page_bytes)); }
};

struct SegRef  { Key16 seg; uint32_t first = 0, count = 0; };
struct CkptRef {
    Key16 id; uint64_t gen = 0;  // gen: this copy. The same prefix can be stored again after it was deleted.
    bool operator==(const CkptRef& o) const { return id == o.id && gen == o.gen; }
    bool operator<(const CkptRef& o) const { return id != o.id ? id < o.id : gen < o.gen; }
};

struct SegMeta {
    Key16 id;
    int32_t first_page = 0;
    std::vector<Key16> keys;  // one per page
    uint64_t bytes = 0;       // size of the file
};

struct CkptMeta {
    CkptRef  ref;
    int32_t  len = 0;
    uint8_t  kind = 0;        // PrefixKind
    uint8_t  mtp_valid = 0;
    uint32_t mode_tag = 0;
    Key16    last_key;        // key of the last sealed page, zero without one
    std::vector<int32_t>  tail;   // tokens after the sealed pages, rank 0 only
    std::vector<SessSpan> spans;  // images in the tail, rank 0 only
    std::vector<SegRef>   refs;   // the sealed pages in order
    uint64_t bytes = 0;
    int64_t  used = 0;        // seconds since 1970
    bool     committed = false;
};

struct Inventory { std::vector<SegMeta> segs; std::vector<CkptMeta> ckpts; };

// --- file headers, one block each -------------------------------------------------------------------------------------------

struct SegHeader {
    char     magic[8];
    uint8_t  identity[32];
    Key16    id;
    int32_t  rank, world, split, page_tokens, first_page, n_pages;
    uint32_t page_bytes, stride;
    uint8_t  pad0[512 - 88];
    Key16    keys[SESS_SEG_PAGES];
    uint32_t crc[SESS_SEG_PAGES];  // of each page record without its padding
    uint8_t  pad1[SESS_BLOCK - 32 - 1536 - 4 * SESS_SEG_PAGES];
    uint8_t  sha[32];              // of the block up to here
};
static_assert(sizeof(SegHeader) == SESS_BLOCK && offsetof(SegHeader, keys) == 512 && offsetof(SegHeader, crc) == 1536);

enum SessSection { SEC_TOKENS, SEC_SPANS, SEC_REFS, SEC_CONV, SEC_SSM, SEC_HIDDEN, SEC_TAIL, SEC_COUNT };

struct CkptHeader {
    char     magic[8];
    uint8_t  identity[32];
    CkptRef  ref;
    int32_t  rank, world, split, page_tokens, len, kind, mtp_valid;
    uint32_t mode_tag;
    struct Section { uint64_t off, len; uint32_t first_crc, n_crc; } sec[SEC_COUNT];
    uint8_t  pad0[1024 - 96 - SEC_COUNT * 24];
    uint32_t crc[512];  // one per SESS_PIECE of every section
    uint8_t  pad1[SESS_BLOCK - 32 - 1024 - 2048];
    uint8_t  sha[32];
};
static_assert(sizeof(CkptHeader) == SESS_BLOCK && offsetof(CkptHeader, crc) == 1024);

inline uint64_t seg_file_bytes(const SessShape& s, int pages) { return SESS_BLOCK + static_cast<uint64_t>(pages) * s.stride(); }
// Fills in the section table. Returns the size of the file, 0 if it has too many pieces.
uint64_t layout_checkpoint(const SessShape& s, int len, size_t n_spans, size_t n_refs, CkptHeader& h);

// --- the store --------------------------------------------------------------------------------------------------------------

class SessionStore {
public:
    SessionStore(SessFs& fs, const SessShape& shape) : fs_(fs), shape_(shape) {}
    ~SessionStore();
    SessionStore(const SessionStore&) = delete;

    // Locks the directory, empties tmp/, reads the manifest up to the first bad record and checks the header of every listed file.
    // Returns "" or why the store cannot be used. Call keep() before anything else.
    std::string open(const std::string& root, const Identity& identity, Inventory& found);
    // Deletes everything except `keep` and writes a compact manifest
    int keep(const Inventory& keep);
    void close();

    // Writing a file: create() in tmp/, then finish() moves it to its name. sync_names() makes the new names durable.
    int  create(const std::string& name, uint64_t bytes, int& fd);
    int  finish(int fd, const std::string& name, bool seg);
    void discard(int fd, const std::string& name);  // fd < 0: already closed
    int  sync_names(bool segs, bool ckpts);

    // Manifest. Every call returns after its records are durable.
    int add(const std::vector<SegMeta>& segs, const CkptMeta& ckpt);
    int commit(const CkptRef& ref);
    int touch(const CkptRef& ref, int64_t now);
    int forget(const std::vector<CkptRef>& ckpts, const std::vector<Key16>& segs);
    void unlink(const std::vector<CkptRef>& ckpts, const std::vector<Key16>& segs);

    static std::string seg_name(const Key16& id) { return id.hex() + ".afs"; }
    static std::string ckpt_name(const CkptRef& r);
    std::string seg_path(const Key16& id) const { return dir_ + "/seg/" + seg_name(id); }
    std::string ckpt_path(const CkptRef& r) const { return dir_ + "/ckpt/" + ckpt_name(r); }

    // Header blocks. check_* return "" or what is wrong.
    void seal(SegHeader& h) const;
    void seal(CkptHeader& h) const;
    std::string check(const SegHeader& h, const Key16& id) const;
    std::string check(const CkptHeader& h, const CkptRef& ref) const;

    // Files of other identities: keeps the one used last if it is not larger than `limit`, deletes the rest unless a process has
    // them locked. Returns the bytes that stay.
    static uint64_t trim_others(SessFs& fs, const std::string& root, const Identity& own, int rank, uint64_t limit);

    int64_t  free_bytes() const { return fs_.free_bytes(dir_); }
    bool     broken() const { return broken_; }   // the manifest can no longer be trusted, so nothing more is written
    SessFs&  fs() { return fs_; }
    const SessShape& shape() const { return shape_; }
    const std::string& dir() const { return dir_; }

private:
    int  append(std::vector<uint8_t>&& records);
    int  compact();
    void shrink();
    void put_record(std::vector<uint8_t>& out, uint32_t type, const std::vector<uint8_t>& payload);
    void read_manifest(const std::vector<uint8_t>& bytes, size_t& good);
    bool file_ok(const std::string& path, uint64_t bytes, const SegMeta* seg, const CkptMeta* ckpt);

    SessFs&     fs_;
    SessShape   shape_;
    Identity    identity_;
    std::string dir_;
    int         lock_fd_ = -1, man_fd_ = -1;
    std::mutex  mu_;  // manifest and the two maps
    uint64_t    man_bytes_ = 0, live_bytes_ = 0, seq_ = 0;
    std::map<Key16, SegMeta>    segs_;
    std::map<CkptRef, CkptMeta> ckpts_;
    std::atomic<bool> broken_{false};
};

// What both ranks can still serve: checkpoints that rank 0 has committed and rank 1 has too, with all their segments on both, and
// the segments these use. `b` is null with one rank.
Inventory vote_inventory(const Inventory& a, const Inventory* b);

// Byte strings for manifest records and messages
class ByteOut {
public:
    std::vector<uint8_t> b;
    void bytes(const void* p, size_t n) { const uint8_t* c = static_cast<const uint8_t*>(p); b.insert(b.end(), c, c + n); }
    template <typename T> void pod(const T& v) { bytes(&v, sizeof(T)); }
    template <typename T> void vec(const std::vector<T>& v) { pod(static_cast<uint32_t>(v.size())); if (!v.empty()) bytes(v.data(), v.size() * sizeof(T)); }
    void str(const std::string& s) { pod(static_cast<uint32_t>(s.size())); bytes(s.data(), s.size()); }
};
class ByteIn {
public:
    ByteIn(const uint8_t* p, size_t n) : p_(p), n_(n) {}
    bool ok = true;  // false after a read past the end; everything read since then is zero
    template <typename T> T pod() { T v{}; if (take(sizeof(T))) std::memcpy(&v, p_ - sizeof(T), sizeof(T)); return v; }
    template <typename T> std::vector<T> vec() {
        const uint32_t k = pod<uint32_t>();
        std::vector<T> v;
        if (k > n_ / sizeof(T)) { ok = false; return v; }
        v.resize(k);
        if (k > 0 && take(k * sizeof(T))) std::memcpy(v.data(), p_ - k * sizeof(T), k * sizeof(T));
        return v;
    }
    std::string str() { const std::vector<char> v = vec<char>(); return std::string(v.begin(), v.end()); }
    size_t left() const { return n_; }
private:
    bool take(size_t k) { if (!ok || k > n_) { ok = false; return false; } p_ += k; n_ -= k; return true; }
    const uint8_t* p_;
    size_t n_;
};
void put_meta(ByteOut& o, const SegMeta& s);
void put_meta(ByteOut& o, const CkptMeta& c);
SegMeta  get_seg(ByteIn& in);
CkptMeta get_ckpt(ByteIn& in);

} // namespace nc
