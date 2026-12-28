#include "af_session_store.h"

#include "af_crc32c.h"
#include "af_sha256.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <memory>
#include <set>

namespace nc {
namespace {

enum Record : uint32_t { REC_HEADER = 1, REC_SEG, REC_CKPT, REC_COMMIT, REC_DELETE_CKPT, REC_DELETE_SEG, REC_TOUCH };
struct RecordHead { uint32_t len, type; uint64_t seq; };  // then the payload and a CRC32C of both
constexpr uint32_t MAX_RECORD = 16u << 20;

template <typename H> void put_sha(const H& h, uint8_t out[32]) {
    Sha256 s;
    s.update(&h, sizeof(H) - 32);
    const auto d = s.digest();
    std::memcpy(out, d.data(), 32);
}

struct AlignedFree { void operator()(void* p) const { std::free(p); } };
std::unique_ptr<uint8_t, AlignedFree> aligned_block(size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, SESS_BLOCK, n) != 0) p = nullptr;
    return std::unique_ptr<uint8_t, AlignedFree>(static_cast<uint8_t*>(p));
}

bool ends_with(const std::string& s, const char* e) {
    const size_t n = std::strlen(e);
    return s.size() >= n && s.compare(s.size() - n, n, e) == 0;
}

} // namespace

void put_meta(ByteOut& o, const SegMeta& s) {
    o.pod(s.id); o.pod(s.first_page); o.vec(s.keys); o.pod(s.bytes);
}

SegMeta get_seg(ByteIn& in) {
    SegMeta s;
    s.id = in.pod<Key16>(); s.first_page = in.pod<int32_t>(); s.keys = in.vec<Key16>(); s.bytes = in.pod<uint64_t>();
    if (s.keys.empty() || s.keys.size() > SESS_SEG_PAGES) in.ok = false;
    return s;
}

void put_meta(ByteOut& o, const CkptMeta& c) {
    o.pod(c.ref.id); o.pod(c.ref.gen); o.pod(c.len); o.pod(c.kind); o.pod(c.mtp_valid); o.pod(c.mode_tag); o.pod(c.last_key);
    o.vec(c.tail); o.vec(c.spans); o.vec(c.refs); o.pod(c.bytes); o.pod(c.used); o.pod(static_cast<uint8_t>(c.committed));
}

CkptMeta get_ckpt(ByteIn& in) {
    CkptMeta c;
    c.ref.id = in.pod<Key16>(); c.ref.gen = in.pod<uint64_t>(); c.len = in.pod<int32_t>(); c.kind = in.pod<uint8_t>();
    c.mtp_valid = in.pod<uint8_t>(); c.mode_tag = in.pod<uint32_t>(); c.last_key = in.pod<Key16>(); c.tail = in.vec<int32_t>();
    c.spans = in.vec<SessSpan>(); c.refs = in.vec<SegRef>(); c.bytes = in.pod<uint64_t>(); c.used = in.pod<int64_t>();
    c.committed = in.pod<uint8_t>() != 0;
    return c;
}

uint64_t layout_checkpoint(const SessShape& s, int len, size_t n_spans, size_t n_refs, CkptHeader& h) {
    const uint64_t want[SEC_COUNT] = {
        s.rank == 0 ? static_cast<uint64_t>(len) * sizeof(int32_t) : 0, s.rank == 0 ? n_spans * sizeof(SessSpan) : 0,
        n_refs * sizeof(SegRef), s.conv, s.ssm, s.hidden, s.page_bytes};
    uint64_t off = SESS_BLOCK;
    uint32_t crc = 0;
    for (int i = 0; i < SEC_COUNT; ++i) {
        const uint32_t n = static_cast<uint32_t>((want[i] + SESS_PIECE - 1) / SESS_PIECE);
        h.sec[i] = {off, want[i], crc, n};
        off += sess_round(want[i]);
        crc += n;
    }
    return crc <= sizeof(h.crc) / sizeof(h.crc[0]) ? off : 0;
}

SessionStore::~SessionStore() { close(); }

void SessionStore::close() {
    if (man_fd_ >= 0) fs_.close(man_fd_);
    if (lock_fd_ >= 0) fs_.close(lock_fd_);
    man_fd_ = lock_fd_ = -1;
}

std::string SessionStore::ckpt_name(const CkptRef& r) {
    char gen[24];
    std::snprintf(gen, sizeof(gen), "-%016llx.afc", static_cast<unsigned long long>(r.gen));
    return r.id.hex() + gen;
}

// ---- headers ----

void SessionStore::seal(SegHeader& h) const {
    std::memcpy(h.magic, "AFSG0001", 8);
    std::memcpy(h.identity, identity_.b, 32);
    h.rank = shape_.rank; h.world = shape_.world; h.split = shape_.split; h.page_tokens = shape_.page_tokens;
    h.page_bytes = shape_.page_bytes; h.stride = shape_.stride();
    put_sha(h, h.sha);
}

void SessionStore::seal(CkptHeader& h) const {
    std::memcpy(h.magic, "AFCK0001", 8);
    std::memcpy(h.identity, identity_.b, 32);
    h.rank = shape_.rank; h.world = shape_.world; h.split = shape_.split; h.page_tokens = shape_.page_tokens;
    put_sha(h, h.sha);
}

std::string SessionStore::check(const SegHeader& h, const Key16& id) const {
    uint8_t sha[32];
    put_sha(h, sha);
    if (std::memcmp(h.magic, "AFSG0001", 8) != 0 || std::memcmp(sha, h.sha, 32) != 0) return "damaged header";
    if (std::memcmp(h.identity, identity_.b, 32) != 0 || h.rank != shape_.rank || h.world != shape_.world || h.split != shape_.split ||
        h.page_tokens != shape_.page_tokens || h.page_bytes != shape_.page_bytes || h.stride != shape_.stride()) return "written by another engine";
    if (h.id != id || h.n_pages < 1 || h.n_pages > SESS_SEG_PAGES) return "wrong segment";
    return "";
}

std::string SessionStore::check(const CkptHeader& h, const CkptRef& ref) const {
    uint8_t sha[32];
    put_sha(h, sha);
    if (std::memcmp(h.magic, "AFCK0001", 8) != 0 || std::memcmp(sha, h.sha, 32) != 0) return "damaged header";
    if (std::memcmp(h.identity, identity_.b, 32) != 0 || h.rank != shape_.rank || h.world != shape_.world || h.split != shape_.split ||
        h.page_tokens != shape_.page_tokens) return "written by another engine";
    if (!(h.ref == ref) || h.len < 1) return "wrong checkpoint";
    CkptHeader want{};
    if (layout_checkpoint(shape_, h.len, h.sec[SEC_SPANS].len / sizeof(SessSpan), h.sec[SEC_REFS].len / sizeof(SegRef), want) == 0 ||
        std::memcmp(want.sec, h.sec, sizeof(h.sec)) != 0) return "wrong sections";
    return "";
}

// ---- manifest ----

void SessionStore::put_record(std::vector<uint8_t>& out, uint32_t type, const std::vector<uint8_t>& payload) {
    const RecordHead h{static_cast<uint32_t>(payload.size()), type, ++seq_};
    const size_t at = out.size();
    ByteOut o;
    o.b = std::move(out);
    o.pod(h);
    o.bytes(payload.data(), payload.size());
    o.pod(crc32c(o.b.data() + at, o.b.size() - at));
    out = std::move(o.b);
}

int SessionStore::append(std::vector<uint8_t>&& rec) {
    if (broken_ || man_fd_ < 0) return -EIO;
    int e = fs_.write(man_fd_, rec.data(), rec.size(), man_bytes_);
    if (e != 0) {
        // Cut the torn record off. If that fails too, later records would stand behind it and never be read.
        if (fs_.truncate(man_fd_, man_bytes_) != 0) broken_ = true;
        return e;
    }
    e = fs_.sync(man_fd_);
    if (e != 0) { broken_ = true; return e; }  // the kernel may have dropped the data, and a second sync would not tell
    man_bytes_ += rec.size();
    return 0;
}

// Call after the maps have the new records too, because the compact manifest is written from them
void SessionStore::shrink() {
    if (man_bytes_ > (16u << 20) && man_bytes_ > 4 * live_bytes_) compact();
}

int SessionStore::compact() {
    std::vector<uint8_t> out;
    ByteOut head;
    head.pod(SESS_FORMAT);
    head.bytes(identity_.b, 32);
    head.pod(shape_.rank);
    const uint64_t old_seq = seq_;
    seq_ = 0;
    put_record(out, REC_HEADER, head.b);
    for (const auto& kv : segs_) { ByteOut o; put_meta(o, kv.second); put_record(out, REC_SEG, o.b); }
    for (const auto& kv : ckpts_) { ByteOut o; put_meta(o, kv.second); put_record(out, REC_CKPT, o.b); }

    const std::string tmp = dir_ + "/tmp/MANIFEST.new", path = dir_ + "/MANIFEST";
    fs_.unlink(tmp);
    int fd = fs_.open(tmp, SessFs::APPEND, false);
    int e = fd < 0 ? fd : fs_.write(fd, out.data(), out.size(), 0);
    if (e == 0) e = fs_.sync(fd);
    if (e == 0) e = fs_.rename(tmp, path);
    if (e != 0) {
        if (fd >= 0) fs_.close(fd);
        fs_.unlink(tmp);
        seq_ = old_seq;
        return e;
    }
    if (man_fd_ >= 0) fs_.close(man_fd_);
    man_fd_    = fd;
    man_bytes_ = live_bytes_ = out.size();
    e = fs_.sync_dir(dir_);
    // The old manifest could come back after a power loss, without the records that follow now
    if (e != 0) broken_ = true;
    return e;
}

void SessionStore::read_manifest(const std::vector<uint8_t>& m, size_t& good) {
    good = 0;
    seq_ = 0;
    for (size_t at = 0; m.size() - at >= sizeof(RecordHead) + 4;) {
        RecordHead h;
        std::memcpy(&h, m.data() + at, sizeof(h));
        if (h.len > MAX_RECORD || m.size() - at - sizeof(h) - 4 < h.len || h.seq != seq_ + 1) return;
        const size_t body = sizeof(h) + h.len;
        uint32_t crc;
        std::memcpy(&crc, m.data() + at + body, 4);
        if (crc != crc32c(m.data() + at, body)) return;
        ByteIn in(m.data() + at + sizeof(h), h.len);
        if (at == 0) {
            if (h.type != REC_HEADER || in.pod<int>() != SESS_FORMAT) return;
            Identity id;
            for (uint8_t& b : id.b) b = in.pod<uint8_t>();
            if (std::memcmp(id.b, identity_.b, 32) != 0 || in.pod<int>() != shape_.rank) return;
        } else if (h.type == REC_SEG) {
            SegMeta s = get_seg(in);
            if (!in.ok) return;
            const Key16 id = s.id;
            segs_[id] = std::move(s);
        } else if (h.type == REC_CKPT) {
            CkptMeta c = get_ckpt(in);
            if (!in.ok) return;
            const CkptRef r = c.ref;
            ckpts_[r] = std::move(c);
        } else if (h.type == REC_DELETE_SEG) {
            segs_.erase(in.pod<Key16>());
        } else {
            CkptRef r;
            r.id  = in.pod<Key16>();
            r.gen = in.pod<uint64_t>();
            const auto it = ckpts_.find(r);
            if (h.type == REC_DELETE_CKPT) { if (it != ckpts_.end()) ckpts_.erase(it); }
            else if (it == ckpts_.end()) { /* deleted since */ }
            else if (h.type == REC_COMMIT) it->second.committed = true;
            else if (h.type == REC_TOUCH) it->second.used = in.pod<int64_t>();
        }
        if (!in.ok) return;
        seq_ = h.seq;
        at += body + 4;
        good = at;
    }
}

bool SessionStore::file_ok(const std::string& path, uint64_t bytes, const SegMeta* seg, const CkptMeta* ckpt) {
    if (fs_.size(path) != static_cast<int64_t>(bytes)) return false;
    const int fd = fs_.open(path, SessFs::READ, true);
    if (fd < 0) return false;
    auto buf = aligned_block(SESS_BLOCK);
    bool ok = buf && fs_.read(fd, buf.get(), SESS_BLOCK, 0) == SESS_BLOCK;
    fs_.close(fd);
    if (ok && seg != nullptr) {
        const auto& h = *reinterpret_cast<const SegHeader*>(buf.get());
        ok = check(h, seg->id).empty() && h.n_pages == static_cast<int>(seg->keys.size()) && h.first_page == seg->first_page &&
             bytes == seg_file_bytes(shape_, h.n_pages);
    } else if (ok) {
        const auto& h = *reinterpret_cast<const CkptHeader*>(buf.get());
        ok = check(h, ckpt->ref).empty() && h.len == ckpt->len && h.sec[SEC_REFS].len == ckpt->refs.size() * sizeof(SegRef);
    }
    return ok;
}

std::string SessionStore::open(const std::string& root, const Identity& identity, Inventory& found) {
    identity_ = identity;
    const auto why = [](const std::string& what, int e) { return what + ": " + std::strerror(-e); };
    std::string d = root;
    for (const std::string& part : {std::string(), std::string("/v1"), "/" + identity.hex16(), "/rank" + std::to_string(shape_.rank)}) {
        d += part;
        if (const int e = fs_.mkdir(d)) return why(d, e);
    }
    dir_ = d;
    lock_fd_ = fs_.open(d + "/LOCK", SessFs::APPEND, false);
    if (lock_fd_ < 0) return why(d + "/LOCK", lock_fd_);
    if (const int e = fs_.lock(lock_fd_)) return why(d + " is in use by another engine", e);
    for (const char* sub : {"/seg", "/ckpt", "/tmp"}) if (const int e = fs_.mkdir(d + sub)) return why(d + sub, e);
    std::vector<std::string> names;
    if (fs_.list(d + "/tmp", names) == 0) for (const auto& n : names) fs_.unlink(d + "/tmp/" + n);

    segs_.clear();
    ckpts_.clear();
    broken_ = false;
    std::vector<uint8_t> m;
    const int64_t size = fs_.size(d + "/MANIFEST");
    if (size > 0) {
        const int fd = fs_.open(d + "/MANIFEST", SessFs::READ, false);
        if (fd < 0) return why(d + "/MANIFEST", fd);
        m.resize(static_cast<size_t>(size));
        const int64_t got = fs_.read(fd, m.data(), m.size(), 0);
        fs_.close(fd);
        if (got < 0) return why(d + "/MANIFEST", static_cast<int>(got));
        m.resize(static_cast<size_t>(got));
    }
    size_t good = 0;
    read_manifest(m, good);
    if (good < m.size()) std::fprintf(stderr, "[session] %s: %zu of %zu manifest bytes are readable, the rest is dropped\n", d.c_str(), good, m.size());

    for (auto it = segs_.begin(); it != segs_.end();) it = file_ok(seg_path(it->first), it->second.bytes, &it->second, nullptr) ? std::next(it) : segs_.erase(it);
    for (auto it = ckpts_.begin(); it != ckpts_.end();) it = file_ok(ckpt_path(it->first), it->second.bytes, nullptr, &it->second) ? std::next(it) : ckpts_.erase(it);
    found = {};
    for (const auto& kv : segs_) found.segs.push_back(kv.second);
    for (const auto& kv : ckpts_) found.ckpts.push_back(kv.second);
    return "";
}

int SessionStore::keep(const Inventory& keep) {
    std::lock_guard<std::mutex> lk(mu_);
    std::map<Key16, SegMeta> segs;
    std::map<CkptRef, CkptMeta> ckpts;
    for (const auto& s : keep.segs) { const auto it = segs_.find(s.id); if (it != segs_.end()) segs.insert(*it); }
    for (const auto& c : keep.ckpts) { const auto it = ckpts_.find(c.ref); if (it != ckpts_.end()) ckpts.insert(*it); }
    segs_.swap(segs);
    ckpts_.swap(ckpts);
    // The manifest first: if this stops half way, the files without a name in it go at the next start
    if (const int e = compact()) return e;
    std::set<std::string> live;
    for (const auto& kv : segs_) live.insert(seg_name(kv.first));
    for (const auto& kv : ckpts_) live.insert(ckpt_name(kv.first));
    for (const char* sub : {"/seg", "/ckpt"}) {
        std::vector<std::string> names;
        if (const int e = fs_.list(dir_ + sub, names)) return e;
        for (const auto& n : names) if (live.count(n) == 0) fs_.unlink(dir_ + sub + "/" + n);
    }
    return 0;
}

int SessionStore::add(const std::vector<SegMeta>& segs, const CkptMeta& ckpt) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<uint8_t> out;
    const uint64_t seq = seq_;
    for (const auto& s : segs) { ByteOut o; put_meta(o, s); put_record(out, REC_SEG, o.b); }
    ByteOut o;
    put_meta(o, ckpt);
    put_record(out, REC_CKPT, o.b);
    if (const int e = append(std::move(out))) { seq_ = seq; return e; }
    for (const auto& s : segs) segs_[s.id] = s;
    ckpts_[ckpt.ref] = ckpt;
    shrink();
    return 0;
}

int SessionStore::commit(const CkptRef& ref) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = ckpts_.find(ref);
    if (it == ckpts_.end()) return -ENOENT;
    ByteOut o;
    o.pod(ref.id); o.pod(ref.gen);
    std::vector<uint8_t> out;
    const uint64_t seq = seq_;
    put_record(out, REC_COMMIT, o.b);
    if (const int e = append(std::move(out))) { seq_ = seq; return e; }
    it->second.committed = true;
    shrink();
    return 0;
}

int SessionStore::touch(const CkptRef& ref, int64_t now) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = ckpts_.find(ref);
    if (it == ckpts_.end()) return -ENOENT;
    ByteOut o;
    o.pod(ref.id); o.pod(ref.gen); o.pod(now);
    std::vector<uint8_t> out;
    const uint64_t seq = seq_;
    put_record(out, REC_TOUCH, o.b);
    if (const int e = append(std::move(out))) { seq_ = seq; return e; }
    it->second.used = now;
    shrink();
    return 0;
}

int SessionStore::forget(const std::vector<CkptRef>& ckpts, const std::vector<Key16>& segs) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<uint8_t> out;
    const uint64_t seq = seq_;
    for (const auto& r : ckpts) if (ckpts_.count(r) != 0) { ByteOut o; o.pod(r.id); o.pod(r.gen); put_record(out, REC_DELETE_CKPT, o.b); }
    for (const auto& s : segs) if (segs_.count(s) != 0) { ByteOut o; o.pod(s); put_record(out, REC_DELETE_SEG, o.b); }
    if (out.empty()) return 0;
    if (const int e = append(std::move(out))) { seq_ = seq; return e; }
    for (const auto& r : ckpts) ckpts_.erase(r);
    for (const auto& s : segs) segs_.erase(s);
    shrink();
    return 0;
}

void SessionStore::unlink(const std::vector<CkptRef>& ckpts, const std::vector<Key16>& segs) {
    for (const auto& r : ckpts) fs_.unlink(ckpt_path(r));
    for (const auto& s : segs) fs_.unlink(seg_path(s));
}

// ---- files ----

int SessionStore::create(const std::string& name, uint64_t bytes, int& fd) {
    fd = -1;
    if (broken_) return -EIO;
    const std::string path = dir_ + "/tmp/" + name;
    fs_.unlink(path);
    const int f = fs_.open(path, SessFs::CREATE, true);
    if (f < 0) return f;
    if (const int e = fs_.reserve(f, bytes)) { discard(f, name); return e; }
    fd = f;
    return 0;
}

int SessionStore::finish(int fd, const std::string& name, bool seg) {
    const int e = fs_.sync(fd);
    fs_.close(fd);
    const std::string tmp = dir_ + "/tmp/" + name;
    if (e != 0) { fs_.unlink(tmp); return e; }
    if (const int r = fs_.rename(tmp, dir_ + (seg ? "/seg/" : "/ckpt/") + name)) { fs_.unlink(tmp); return r; }
    return 0;
}

void SessionStore::discard(int fd, const std::string& name) {
    if (fd >= 0) fs_.close(fd);
    fs_.unlink(dir_ + "/tmp/" + name);
}

int SessionStore::sync_names(bool segs, bool ckpts) {
    if (segs) if (const int e = fs_.sync_dir(dir_ + "/seg")) return e;
    if (ckpts) if (const int e = fs_.sync_dir(dir_ + "/ckpt")) return e;
    return 0;
}

uint64_t SessionStore::trim_others(SessFs& fs, const std::string& root, const Identity& own, int rank, uint64_t limit) {
    struct Other { int64_t mtime; std::string dir, parent; uint64_t bytes; };
    std::vector<Other> others;
    std::vector<std::string> ids, names;
    if (fs.list(root + "/v1", ids) != 0) return 0;
    for (const auto& id : ids) {
        Key16 k;
        if (id == own.hex16() || !key16_from_hex(id, k)) continue;
        Other o;
        o.parent = root + "/v1/" + id;
        o.dir    = o.parent + "/rank" + std::to_string(rank);
        o.mtime  = fs.mtime(o.dir + "/MANIFEST");
        o.bytes  = 0;
        for (const char* sub : {"/seg", "/ckpt", "/tmp"}) {
            if (fs.list(o.dir + sub, names) != 0) continue;
            for (const auto& n : names) o.bytes += static_cast<uint64_t>(std::max<int64_t>(0, fs.size(o.dir + sub + "/" + n)));
        }
        if (o.mtime < 0 && o.bytes == 0) continue;  // no store of this rank
        others.push_back(std::move(o));
    }
    std::sort(others.begin(), others.end(), [](const Other& a, const Other& b) { return a.mtime > b.mtime; });
    uint64_t kept = 0;
    for (size_t i = 0; i < others.size(); ++i) {
        const Other& o = others[i];
        if (i == 0 && o.bytes <= limit) { kept += o.bytes; continue; }
        const int lock = fs.open(o.dir + "/LOCK", SessFs::APPEND, false);
        if (lock < 0 || fs.lock(lock) != 0) { if (lock >= 0) fs.close(lock); kept += o.bytes; continue; }
        fs.unlink(o.dir + "/MANIFEST");  // first, so that nothing half deleted is ever listed
        for (const char* sub : {"/seg", "/ckpt", "/tmp"}) {
            if (fs.list(o.dir + sub, names) == 0) {
                for (const auto& n : names) if (ends_with(n, ".afs") || ends_with(n, ".afc") || n == "MANIFEST.new") fs.unlink(o.dir + sub + "/" + n);
            }
            fs.rmdir(o.dir + sub);
        }
        fs.unlink(o.dir + "/LOCK");
        fs.close(lock);
        fs.rmdir(o.dir);
        fs.rmdir(o.parent);
    }
    return kept;
}

Inventory vote_inventory(const Inventory& a, const Inventory* b) {
    std::map<Key16, const SegMeta*> have, other;
    for (const auto& s : a.segs) have[s.id] = &s;
    if (b != nullptr) for (const auto& s : b->segs) other[s.id] = &s;
    std::set<CkptRef> theirs;
    if (b != nullptr) for (const auto& c : b->ckpts) theirs.insert(c.ref);
    const auto usable = [&](const SegRef& r) {
        const auto x = have.find(r.seg);
        if (x == have.end() || r.count == 0 || r.first + r.count > x->second->keys.size()) return false;
        if (b == nullptr) return true;
        const auto y = other.find(r.seg);
        return y != other.end() && y->second->keys.size() == x->second->keys.size() && y->second->first_page == x->second->first_page;
    };
    Inventory keep;
    std::set<Key16> used;
    for (const auto& c : a.ckpts) {
        if (!c.committed || (b != nullptr && theirs.count(c.ref) == 0)) continue;
        if (!std::all_of(c.refs.begin(), c.refs.end(), usable)) continue;
        keep.ckpts.push_back(c);
        for (const auto& r : c.refs) used.insert(r.seg);
    }
    for (const auto& s : a.segs) if (used.count(s.id) != 0) keep.segs.push_back(s);
    return keep;
}

} // namespace nc
