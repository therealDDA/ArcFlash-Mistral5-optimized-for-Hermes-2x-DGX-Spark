// Host test for the session files of one or two ranks: crash at every step with loss of unsynced data, a manifest cut at every
// byte, damaged files, a full disk, the index against a plain model of it, and the disk budget that clients need who take turns.
#include "af_session_index.h"
#include "af_session_store.h"

#include "af/sess_testfs.h"

#include "af_crc32c.h"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <random>

using namespace nc;
using sesstest::MemFs;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); if (++fails > 40) std::exit(1); } } while (0)

static SessShape shape(int rank, int world) {
    SessShape s;
    s.rank = rank; s.world = world; s.split = world - 1; s.page_tokens = 16; s.page_bytes = 5000;
    s.conv = 3000; s.ssm = 9000; s.hidden = 100;
    return s;
}
static const Identity kId = make_identity("test", "a", "b");
static const std::string kDir = "/s";

static void prepare(MemFs& fs) { fs.mkdir(kDir); }

struct Text { std::vector<int32_t> t; std::vector<Key16> keys; };
static Text text(unsigned seed, int len) {
    Text x;
    std::mt19937 rng(seed);
    for (int i = 0; i < len; ++i) x.t.push_back(static_cast<int32_t>(rng() % 5000));
    extend_page_keys(x.t.data(), len, {}, 16, x.keys);
    return x;
}

static CkptMeta meta(const SessShape& s, const Text& x, std::vector<SegRef> refs, uint64_t gen) {
    CkptMeta c;
    const int len = static_cast<int>(x.t.size()), from = sealed_pages(len, 16) * 16;
    c.ref = {checkpoint_key(x.t.data(), len, {}, 16, x.keys), gen};
    c.len = len;
    c.kind = 5;
    if (from > 0) c.last_key = x.keys.back();
    if (s.rank == 0) c.tail.assign(x.t.begin() + from, x.t.end());
    c.refs = std::move(refs);
    CkptHeader h{};
    c.bytes = layout_checkpoint(s, len, 0, c.refs.size(), h);
    c.used = static_cast<int64_t>(gen);
    return c;
}

// The write order of the tier, without its threads
static int store_files(SessionStore& st, const std::vector<SegMeta>& segs, const CkptMeta& c) {
    std::vector<uint8_t> block(SESS_BLOCK);
    for (const auto& s : segs) {
        int fd;
        if (const int e = st.create(SessionStore::seg_name(s.id), s.bytes, fd)) return e;
        auto& h = *reinterpret_cast<SegHeader*>(block.data());
        h = {};
        h.id = s.id; h.first_page = s.first_page; h.n_pages = static_cast<int>(s.keys.size());
        std::copy(s.keys.begin(), s.keys.end(), h.keys);
        std::vector<uint8_t> body(s.bytes - SESS_BLOCK, 0x5A);
        st.seal(h);
        int e = st.fs().write(fd, body.data(), body.size(), SESS_BLOCK);
        if (e == 0) e = st.fs().write(fd, &h, sizeof(h), 0);
        if (e != 0) { st.discard(fd, SessionStore::seg_name(s.id)); return e; }
        if ((e = st.finish(fd, SessionStore::seg_name(s.id), true)) != 0) return e;
    }
    int fd;
    if (const int e = st.create(SessionStore::ckpt_name(c.ref), c.bytes, fd)) return e;
    auto& h = *reinterpret_cast<CkptHeader*>(block.data());
    h = {};
    layout_checkpoint(st.shape(), c.len, 0, c.refs.size(), h);
    h.ref = c.ref; h.len = c.len; h.kind = c.kind;
    st.seal(h);
    std::vector<uint8_t> body(c.bytes - SESS_BLOCK, 0x3C);
    int e = st.fs().write(fd, body.data(), body.size(), SESS_BLOCK);
    if (e == 0) e = st.fs().write(fd, &h, sizeof(h), 0);
    if (e != 0) { st.discard(fd, SessionStore::ckpt_name(c.ref)); return e; }
    if ((e = st.finish(fd, SessionStore::ckpt_name(c.ref), false)) != 0) return e;
    if ((e = st.sync_names(!segs.empty(), true)) != 0) return e;
    return st.add(segs, c);
}

struct Node {
    std::unique_ptr<MemFs> fs;
    std::unique_ptr<SessionStore> st;
    Inventory found;
    std::string open(int rank, int world) {
        st.reset();
        st = std::make_unique<SessionStore>(*fs, shape(rank, world));
        return st->open(kDir, kId, found);
    }
};

// Two ranks store three checkpoints that share segments, and delete one. Returns the ids that were complete when it stopped.
struct Pair {
    Node n[2];
    std::vector<CkptRef> committed, deleted;
    CkptRef in_doubt{};
    bool deleting = false;

    Inventory start() {
        for (int r = 0; r < 2; ++r) { const std::string why = n[r].open(r, 2); if (!why.empty()) std::printf("open: %s\n", why.c_str()); CHECK(why.empty()); }
        const Inventory k = vote_inventory(n[0].found, &n[1].found);
        for (auto& x : n) CHECK(x.st->keep(k) == 0);
        return k;
    }
    bool persist(const Text& x, const std::vector<SegMeta>& segs, const std::vector<SegRef>& refs, uint64_t gen) {
        in_doubt = meta(shape(0, 2), x, refs, gen).ref;
        for (int r = 0; r < 2; ++r) {
            std::vector<SegMeta> s = segs;
            for (auto& y : s) y.bytes = seg_file_bytes(shape(r, 2), static_cast<int>(y.keys.size()));
            if (store_files(*n[r].st, s, meta(shape(r, 2), x, refs, gen)) != 0) return false;
        }
        if (n[0].st->commit(in_doubt) != 0) return false;
        committed.push_back(in_doubt);
        in_doubt = {};
        return true;
    }
    void script() {
        const Text a = text(1, 70), b = text(2, 40);
        Text a2 = a;
        const Text more = text(3, 50);
        a2.t.insert(a2.t.end(), more.t.begin(), more.t.end());
        a2.keys.clear();
        extend_page_keys(a2.t.data(), static_cast<int>(a2.t.size()), {}, 16, a2.keys);
        const SegMeta s1{random_key16(), 0, {a.keys.begin(), a.keys.end()}, 0};
        const SegMeta s2{random_key16(), 4, {a2.keys.begin() + 4, a2.keys.end()}, 0};
        const SegMeta s3{random_key16(), 0, {b.keys.begin(), b.keys.end()}, 0};
        if (!persist(a, {s1}, {{s1.id, 0, 4}}, 1)) return;
        if (!persist(a2, {s2}, {{s1.id, 0, 4}, {s2.id, 0, 3}}, 2)) return;
        if (!persist(b, {s3}, {{s3.id, 0, 2}}, 3)) return;
        deleting = true;
        deleted = {committed[2]};
        for (auto& x : n) if (x.st->forget(deleted, {s3.id}) != 0) return;
        for (auto& x : n) x.st->unlink(deleted, {s3.id});
        n[0].st->touch(committed[0], 77);
    }
};

static bool has(const Inventory& v, const CkptRef& r) {
    return std::any_of(v.ckpts.begin(), v.ckpts.end(), [&](const CkptMeta& c) { return c.ref == r; });
}

static void power_loss() {
    std::mt19937 rng(9);
    uint64_t total[2] = {0, 0}, cases = 0;
    {
        Pair p;
        for (auto& x : p.n) { x.fs = std::make_unique<MemFs>(); prepare(*x.fs); }
        p.start();
        p.script();
        CHECK(p.committed.size() == 3 && p.deleted.size() == 1);
        const Inventory k = p.start();
        for (int r = 0; r < 2; ++r) total[r] = p.n[r].fs->steps;
        CHECK(k.ckpts.size() == 2 && k.segs.size() == 2);
        CHECK(has(k, p.committed[0]) && has(k, p.committed[1]));
        for (const auto& c : k.ckpts) if (c.ref == p.committed[0]) CHECK(c.used == 77);
        // both checkpoints, their two segments, the manifest and the lock
        for (auto& x : p.n) CHECK(x.fs->files().size() == 6);
    }
    for (int victim = 0; victim < 2; ++victim) {
        for (uint64_t at = 1; at <= total[victim]; ++at) {
            for (double luck : {0.0, 0.5, 0.5, 0.5, 1.0}) {
                Pair p;
                for (auto& x : p.n) { x.fs = std::make_unique<MemFs>(); prepare(*x.fs); }
                p.n[victim].fs->power_off_at = at;
                {
                    // The first start may be the one that is cut
                    bool up = true;
                    for (int r = 0; r < 2; ++r) up = p.n[r].open(r, 2).empty() && up;
                    if (up) {
                        const Inventory k = vote_inventory(p.n[0].found, &p.n[1].found);
                        for (auto& x : p.n) up = x.st->keep(k) == 0 && up;
                    }
                    if (up) p.script();
                    // And a second start, which finds something to lose
                    if (up && !p.n[victim].fs->off) {
                        for (auto& x : p.n) x.st->close();
                        for (int r = 0; r < 2; ++r) up = p.n[r].open(r, 2).empty() && up;
                        if (up) { const Inventory k = vote_inventory(p.n[0].found, &p.n[1].found); for (auto& x : p.n) x.st->keep(k); }
                    }
                }
                // The other rank loses power too in half of the cases, since one switch may feed both
                const bool both = rng() % 2;
                for (int r = 0; r < 2; ++r) {
                    p.n[r].st.reset();
                    p.n[r].fs = (r == victim || both) ? p.n[r].fs->crash(rng, luck) : p.n[r].fs->crash(rng, 1.0);
                }
                const Inventory k = p.start();
                ++cases;
                for (const auto& c : p.committed) {
                    const bool gone = std::find(p.deleted.begin(), p.deleted.end(), c) != p.deleted.end();
                    if (!gone) CHECK(has(k, c));
                }
                for (const auto& c : k.ckpts) {
                    const bool known = std::find(p.committed.begin(), p.committed.end(), c.ref) != p.committed.end() || c.ref == p.in_doubt;
                    CHECK(known);
                    for (const auto& r : c.refs) CHECK(std::any_of(k.segs.begin(), k.segs.end(), [&](const SegMeta& s) { return s.id == r.seg; }));
                }
                for (int r = 0; r < 2; ++r) CHECK(p.n[r].fs->files().size() == 2 + k.ckpts.size() + k.segs.size());
                for (auto& x : p.n) for (const auto& f : x.fs->files()) CHECK(f.find("/tmp/") == std::string::npos);
                // It goes on working
                const Text x = text(50, 30);
                const SegMeta s{random_key16(), 0, {x.keys.begin(), x.keys.end()}, 0};
                CHECK(p.persist(x, {s}, {{s.id, 0, 1}}, 99));
                CHECK(has(p.start(), p.committed.back()));
            }
        }
    }
    std::printf("power loss: %llu cases, %llu + %llu steps\n", (unsigned long long)cases, (unsigned long long)total[0], (unsigned long long)total[1]);
}

static std::vector<uint8_t> bytes_of(CkptMeta c) {
    c.used = 0;
    c.committed = false;
    ByteOut o;
    put_meta(o, c);
    return o.b;
}

static void vote() {
    const Text x = text(1, 40);
    const SegMeta s{random_key16(), 0, {x.keys.begin(), x.keys.end()}, 9};
    CkptMeta c = meta(shape(0, 2), x, {{s.id, 0, 2}}, 1);
    c.committed = true;
    Inventory a{{s}, {c}};
    CHECK(vote_inventory(a, &a).ckpts.size() == 1 && vote_inventory(a, nullptr).segs.size() == 1);
    Inventory b = a;
    b.ckpts[0].committed = false;  // only rank 0 writes COMMIT
    CHECK(vote_inventory(a, &b).ckpts.size() == 1);
    CHECK(vote_inventory(b, &a).ckpts.empty() && vote_inventory(b, &a).segs.empty());
    b = a; b.ckpts[0].ref.gen = 2;
    CHECK(vote_inventory(a, &b).ckpts.empty());
    b = a; b.segs.clear();
    CHECK(vote_inventory(a, &b).ckpts.empty());
    CHECK(vote_inventory(b, &a).ckpts.empty());
    b = a; b.segs[0].keys.pop_back();
    CHECK(vote_inventory(a, &b).ckpts.empty());
    b = a; b.ckpts[0].refs[0].count = 3;
    CHECK(vote_inventory(b, nullptr).ckpts.empty());
}

static void manifest_cut() {
    Pair p;
    for (auto& x : p.n) { x.fs = std::make_unique<MemFs>(); prepare(*x.fs); }
    p.start();
    p.script();
    const std::string man = p.n[0].st->dir() + "/MANIFEST";
    std::mt19937 rng(3);
    const auto whole = *p.n[0].fs->contents(man);
    std::map<CkptRef, std::vector<uint8_t>> original;
    {
        Node a;
        p.n[0].st->close();
        a.fs = p.n[0].fs->crash(rng, 1.0);
        CHECK(a.open(0, 2).empty());
        for (const auto& c : a.found.ckpts) original[c.ref] = bytes_of(c);
    }
    size_t most = 0;
    int by_len = -1;
    for (int mode = 0; mode < 2; ++mode) {
        for (size_t cut = 0; cut <= whole.size(); ++cut) {
            Node a;
            p.n[0].st->close();
            a.fs = p.n[0].fs->crash(rng, 1.0);
            auto& m = *a.fs->contents(man);
            if (mode == 0) m.resize(cut);
            else if (cut < whole.size()) m[cut] ^= static_cast<uint8_t>(1u << (rng() % 8));
            CHECK(a.open(0, 2).empty());
            // Nothing that was never complete may come back, and nothing altered. The third one was deleted and has no files.
            const Inventory self = vote_inventory(a.found, nullptr);
            for (const auto& c : self.ckpts) CHECK(original.count(c.ref) == 1 && bytes_of(c) == original[c.ref]);
            CHECK(a.st->keep(self) == 0);
            CHECK(a.fs->files().size() == 2 + self.ckpts.size() + self.segs.size());
            if (mode == 0) { CHECK(static_cast<int>(self.ckpts.size()) >= by_len || cut + 200 > whole.size() - 200); by_len = static_cast<int>(self.ckpts.size()); }
            most = std::max(most, self.ckpts.size());
        }
    }
    CHECK(most >= 2);
    std::printf("manifest: cut and damaged at each of %zu bytes\n", whole.size());
}

static void damaged_files() {
    std::mt19937 rng(4);
    // A header with any flipped bit, a missing file and a wrong size all drop what depends on the file, on either rank
    for (int rank = 0; rank < 2; ++rank) {
        for (int what = 0; what < 40; ++what) {
            Pair p;
            for (auto& x : p.n) { x.fs = std::make_unique<MemFs>(); prepare(*x.fs); }
            p.start();
            p.script();
            for (auto& x : p.n) { x.st->close(); }
            auto& fs = *p.n[rank].fs;
            std::string seg1, ck1;
            for (const auto& f : fs.files()) {
                if (f.find(".afc") != std::string::npos && f.find(p.committed[0].id.hex()) != std::string::npos) ck1 = f;
                if (f.find(".afs") != std::string::npos && fs.contents(f)->size() == seg_file_bytes(shape(rank, 2), 4)) seg1 = f;
            }
            CHECK(!seg1.empty() && !ck1.empty());
            const bool seg = what % 2;
            const std::string f = seg ? seg1 : ck1;
            if (what < 2) fs.remove(f);
            else if (what < 4) fs.contents(f)->resize(fs.contents(f)->size() - 1);
            else (*fs.contents(f))[rng() % SESS_BLOCK] ^= static_cast<uint8_t>(1u << (rng() % 8));
            const Inventory k = p.start();
            CHECK(!has(k, p.committed[0]));
            CHECK(has(k, p.committed[1]) == !seg);  // it shares the segment, not the checkpoint
            for (int r = 0; r < 2; ++r) CHECK(p.n[r].fs->files().size() == 2 + k.ckpts.size() + k.segs.size());
        }
    }
    // Another engine's file under the right name
    Pair p;
    for (auto& x : p.n) { x.fs = std::make_unique<MemFs>(); prepare(*x.fs); }
    p.start();
    p.script();
    SessionStore other(*p.n[0].fs, shape(1, 2));
    SegHeader h{};
    h.id = random_key16();
    h.n_pages = 1;
    p.n[0].st->seal(h);
    CHECK(p.n[0].st->check(h, h.id).empty());
    CHECK(!other.check(h, h.id).empty());
    CHECK(!p.n[0].st->check(h, random_key16()).empty());
}

static void full_disk() {
    // Coarse steps through the files, fine ones through the manifest record at the end
    std::vector<uint64_t> rooms;
    uint64_t whole = 0;
    {
        Pair p;
        for (auto& x : p.n) { x.fs = std::make_unique<MemFs>(); prepare(*x.fs); }
        p.start();
        const Text a = text(1, 70);
        const SegMeta s1{random_key16(), 0, {a.keys.begin(), a.keys.end()}, 0};
        const uint64_t before = p.n[1].fs->used();
        CHECK(p.persist(a, {s1}, {{s1.id, 0, 4}}, 1));
        whole = p.n[1].fs->used() - before;
    }
    for (uint64_t r = 0; r < whole; r += 1500) rooms.push_back(r);
    for (uint64_t r = whole - 400; r <= whole; r += 20) rooms.push_back(r);
    for (uint64_t room : rooms) {
        Pair p;
        for (auto& x : p.n) { x.fs = std::make_unique<MemFs>(); prepare(*x.fs); }
        p.start();
        p.n[1].fs->capacity = p.n[1].fs->used() + room;
        const Text a = text(1, 70);
        const SegMeta s1{random_key16(), 0, {a.keys.begin(), a.keys.end()}, 0};
        const bool ok = p.persist(a, {s1}, {{s1.id, 0, 4}}, 1);
        CHECK(!p.n[1].st->broken());
        CHECK(ok == (room >= whole));
        if (!ok) {
            for (auto& x : p.n) { CHECK(x.st->forget({p.in_doubt}, {s1.id}) == 0); x.st->unlink({p.in_doubt}, {s1.id}); }
            for (auto& x : p.n) CHECK(x.fs->files().size() == 2);
        }
        p.n[1].fs->capacity = 1ull << 40;
        const Text b = text(2, 40);
        const SegMeta s3{random_key16(), 0, {b.keys.begin(), b.keys.end()}, 0};
        CHECK(p.persist(b, {s3}, {{s3.id, 0, 2}}, 3));
        CHECK(p.start().ckpts.size() == (ok ? 2u : 1u));
    }
}

static void locking_and_trim() {
    MemFs fs;
    prepare(fs);
    SessionStore a(fs, shape(0, 1)), b(fs, shape(0, 1));
    Inventory inv;
    CHECK(a.open(kDir, kId, inv).empty() && a.keep(inv) == 0);
    CHECK(b.open(kDir, kId, inv).find("in use") != std::string::npos);
    b.close();
    // Three older identities: the newest stays if it is small, a locked one stays, the rest goes
    std::vector<std::unique_ptr<SessionStore>> old;
    for (int i = 0; i < 3; ++i) {
        const Identity id = make_identity("old", std::to_string(i), "");
        old.push_back(std::make_unique<SessionStore>(fs, shape(0, 1)));
        CHECK(old[i]->open(kDir, id, inv).empty() && old[i]->keep(inv) == 0);
        const Text x = text(10 + i, 40);
        const SegMeta s{random_key16(), 0, {x.keys.begin(), x.keys.end()}, seg_file_bytes(shape(0, 1), 2)};
        CHECK(store_files(*old[i], {s}, meta(shape(0, 1), x, {{s.id, 0, 2}}, 1)) == 0);
        fs.times[old[i]->dir() + "/MANIFEST"] = 100 + i;
        if (i != 1) old[i]->close();
    }
    const size_t before = fs.files().size();
    const uint64_t kept = SessionStore::trim_others(fs, kDir, kId, 0, 1u << 20);
    CHECK(kept > 0 && fs.files().size() == before - 4);  // the oldest is gone, the locked one and the newest stay
    old[1]->close();
    CHECK(SessionStore::trim_others(fs, kDir, kId, 0, 0) == 0);
    CHECK(fs.files().size() == 2);
    CHECK(a.commit({random_key16(), 1}) != 0);
}

// --- index ---

struct FakeCkpt { std::vector<int32_t> t; std::vector<SessSpan> spans; CkptRef ref; uint64_t order; };

static void index_model() {
    std::mt19937 rng(6);
    for (int round = 0; round < 60; ++round) {
        SessionIndex ix(16);
        std::vector<FakeCkpt> model;
        std::map<Key16, SegMeta> segs;
        uint64_t gen = 0, order = 0;
        for (int step = 0; step < 120; ++step) {
            const int act = static_cast<int>(rng() % 10);
            if (act < 6 || model.empty()) {
                // A new prompt that often goes on from an old one
                FakeCkpt c;
                if (!model.empty() && rng() % 3) {
                    c = model[rng() % model.size()];
                    c.t.resize(1 + rng() % c.t.size());
                    while (!c.spans.empty() && c.spans.back().end > static_cast<int>(c.t.size())) c.spans.pop_back();
                }
                const int add = 1 + static_cast<int>(rng() % 60);
                for (int i = 0; i < add; ++i) c.t.push_back(static_cast<int32_t>(rng() % 3));
                if (rng() % 3 == 0 && add > 6) c.spans.push_back({static_cast<int>(c.t.size()) - 5, static_cast<int>(c.t.size()) - 1, 4, 0, rng() % 2, 1});
                const int len = static_cast<int>(c.t.size());
                std::vector<Key16> keys;
                extend_page_keys(c.t.data(), len, c.spans, 16, keys);
                const Key16 id = checkpoint_key(c.t.data(), len, c.spans, 16, keys);
                const bool dup = std::any_of(model.begin(), model.end(), [&](const FakeCkpt& m) { return m.ref.id == id; });
                CHECK(ix.has(id) == dup);
                if (dup) continue;
                CkptMeta m;
                m.ref = {id, ++gen};
                m.len = len;
                m.kind = static_cast<uint8_t>(rng() % 6);
                const int n = sealed_pages(len, 16);
                if (n > 0) m.last_key = keys.back();
                m.tail.assign(c.t.begin() + n * 16, c.t.end());
                m.spans = tail_spans(c.spans, n * 16, len);
                m.bytes = 1000;
                std::vector<SegMeta> fresh;
                for (int p = 0; p < n; ++p) {
                    SegRef at;
                    if (ix.page(keys[p], at) && rng() % 4) {
                        CHECK(ix.segment(at.seg)->keys[at.first] == keys[p]);
                        if (!m.refs.empty() && m.refs.back().seg == at.seg && m.refs.back().first + m.refs.back().count == at.first) ++m.refs.back().count;
                        else m.refs.push_back(at);
                    } else {
                        if (fresh.empty() || m.refs.empty() || !(m.refs.back().seg == fresh.back().id)) {
                            fresh.push_back({random_key16(), p, {}, 0});
                            m.refs.push_back({fresh.back().id, 0, 0});
                        }
                        fresh.back().keys.push_back(keys[p]);
                        ++m.refs.back().count;
                    }
                }
                for (auto& s : fresh) { s.bytes = 100 * s.keys.size(); segs[s.id] = s; }
                ix.add(fresh, m);
                c.ref = m.ref;
                c.order = ++order;
                model.push_back(c);
            } else if (act < 7) {
                auto& c = model[rng() % model.size()];
                ix.touch(c.ref, 5);
                c.order = ++order;
            } else if (act < 9) {
                const uint64_t budget = ix.bytes() * (50 + rng() % 60) / 100, need = rng() % 500;
                const CkptRef held = model[rng() % model.size()].ref;
                ix.hold(held);
                const std::vector<SegRef> plan = ix.get(model[rng() % model.size()].ref)->refs;  // of a checkpoint in the making
                ix.hold_segments(plan);
                const uint64_t before = ix.bytes();
                std::vector<CkptRef> out;
                if (ix.pick_victims(need, budget, out)) {
                    std::vector<Key16> gone;
                    CHECK(std::find(out.begin(), out.end(), held) == out.end());
                    ix.remove(out, gone);
                    CHECK(ix.bytes() + need <= budget);
                    for (const auto& r : plan) CHECK(ix.segment(r.seg) != nullptr);
                    // The oldest ones that are not held
                    uint64_t newest = 0;
                    for (const auto& r : out) for (const auto& m : model) if (m.ref == r) newest = std::max(newest, m.order);
                    model.erase(std::remove_if(model.begin(), model.end(), [&](const FakeCkpt& m) { return std::find(out.begin(), out.end(), m.ref) != out.end(); }), model.end());
                    for (const auto& m : model) CHECK(out.empty() || m.order > newest || m.ref == held);
                } else {
                    CHECK(ix.bytes() == before);
                }
                ix.release(held);
                std::vector<Key16> unused;
                ix.release_segments(plan, unused);
                for (const auto& s : unused) CHECK(ix.segment(s) == nullptr);
            } else {
                Inventory inv;
                for (const auto& m : model) inv.ckpts.push_back(*ix.get(m.ref));
                std::set<Key16> used;
                for (const auto& c : inv.ckpts) for (const auto& r : c.refs) used.insert(r.seg);
                for (const auto& s : used) inv.segs.push_back(*ix.segment(s));
                std::vector<FakeCkpt*> by_age;
                for (auto& m : model) by_age.push_back(&m);
                std::sort(by_age.begin(), by_age.end(), [](auto* a, auto* b) { return a->order < b->order; });
                for (size_t i = 0; i < by_age.size(); ++i) for (auto& c : inv.ckpts) if (c.ref == by_age[i]->ref) c.used = static_cast<int64_t>(i);
                ix.load(inv);
            }
            const std::string bad = ix.check();
            if (!bad.empty()) std::printf("index: %s\n", bad.c_str());
            CHECK(bad.empty());
            CHECK(ix.checkpoints() == model.size());
            // find() agrees with a search through everything
            if (model.empty()) continue;
            FakeCkpt q = model[rng() % model.size()];
            if (rng() % 2) q.t[rng() % q.t.size()] ^= 1;
            for (int i = static_cast<int>(rng() % 30); i > 0; --i) q.t.push_back(1);
            if (!q.spans.empty() && rng() % 3 == 0) q.spans.back().h2 ^= 1;
            std::vector<Key16> keys;
            extend_page_keys(q.t.data(), static_cast<int>(q.t.size()), q.spans, 16, keys);
            const int over = static_cast<int>(rng() % 60);
            int best = 0;
            for (const auto& m : model) {
                const int len = static_cast<int>(m.t.size());
                if (len <= over || len > static_cast<int>(q.t.size()) || !std::equal(m.t.begin(), m.t.end(), q.t.begin())) continue;
                if (tail_spans(q.spans, 0, len) == m.spans) best = std::max(best, len);
            }
            const CkptMeta* f = ix.find(keys, q.t.data(), static_cast<int>(q.t.size()), q.spans, over);
            CHECK((f ? f->len : 0) == best);
            for (const auto& r : ix.superseded(keys, q.t.data(), static_cast<int>(q.t.size()), q.spans)) {
                CHECK(ix.get(r)->kind == 1 && ix.get(r)->len < static_cast<int>(q.t.size()));
                for (const auto& m : model) if (m.ref == r) CHECK(std::equal(m.t.begin(), m.t.end(), q.t.begin()));
            }
            const std::vector<CkptRef> all = ix.prefixes(keys, q.t.data(), static_cast<int>(q.t.size()), q.spans);
            size_t want = 0;
            for (const auto& m : model) {
                const bool begins = m.t.size() <= q.t.size() && std::equal(m.t.begin(), m.t.end(), q.t.begin()) && tail_spans(q.spans, 0, static_cast<int>(m.t.size())) == m.spans;
                CHECK(std::count(all.begin(), all.end(), m.ref) == (begins ? 1 : 0));
                want += begins;
            }
            CHECK(all.size() == want);
        }
    }
}

// Clients take turns, and each replaces its last message in its next turn. How much disk do they need before a client that returns
// finds its transcript every time? Sizes are those of one rank of the real model, two prefixes are stored per turn.
static void turns() {
    SessShape s;
    s.world = 2; s.page_tokens = 256; s.page_bytes = 2199552; s.conv = 3379200; s.ssm = 26214400; s.hidden = 11264;
    constexpr int kRounds = 10, kGrow = 3000, kMessage = 2000;
    struct Turn { Text whole; int stable; };  // stable: tokens that the next turn begins with
    for (const int context : {32000, 128000}) {
        for (const int clients : {4, 8}) {
            std::vector<std::vector<Turn>> talk(static_cast<size_t>(clients));
            uint64_t live = 0;
            for (int c = 0; c < clients; ++c) {
                std::mt19937 rng(static_cast<unsigned>(100 + c));
                std::vector<int32_t> t;
                for (int r = 0; r < kRounds; ++r) {
                    for (int want = context + r * kGrow; static_cast<int>(t.size()) < want;) t.push_back(static_cast<int32_t>(rng() % 130000));
                    Turn x{{t, {}}, static_cast<int>(t.size())};
                    for (int i = 0; i < kMessage; ++i) x.whole.t.push_back(static_cast<int32_t>(rng() % 130000));
                    extend_page_keys(x.whole.t.data(), static_cast<int>(x.whole.t.size()), {}, s.page_tokens, x.whole.keys);
                    talk[static_cast<size_t>(c)].push_back(std::move(x));
                }
                CkptHeader h{};
                live += seg_file_bytes(s, sealed_pages(static_cast<int>(t.size()) + kMessage, s.page_tokens)) + 2 * layout_checkpoint(s, static_cast<int>(t.size()), 0, 8, h);
            }
            auto misses = [&](uint64_t budget) {
                SessionIndex ix(s.page_tokens);
                uint64_t gen = 0;
                int n = 0;
                for (int r = 0; r < kRounds; ++r) {
                    for (auto& client : talk) {
                        const Turn& x = client[static_cast<size_t>(r)];
                        const int before = r ? client[static_cast<size_t>(r - 1)].stable : 0;
                        const CkptMeta* hit = ix.find(x.whole.keys, x.whole.t.data(), static_cast<int>(x.whole.t.size()), {}, 0);
                        n += r > 0 && (hit == nullptr || hit->len < before);
                        if (hit) ix.touch(hit->ref, 1);
                        for (const int len : {x.stable, static_cast<int>(x.whole.t.size())}) {
                            const std::vector<Key16> keys(x.whole.keys.begin(), x.whole.keys.begin() + sealed_pages(len, s.page_tokens));
                            CkptMeta m;
                            m.ref = {checkpoint_key(x.whole.t.data(), len, {}, s.page_tokens, keys), ++gen};
                            m.len = len;
                            m.kind = 3;
                            m.last_key = keys.back();
                            m.tail.assign(x.whole.t.begin() + static_cast<std::ptrdiff_t>(keys.size()) * s.page_tokens, x.whole.t.begin() + len);
                            m.committed = true;
                            std::vector<SegMeta> fresh;
                            for (size_t p = 0; p < keys.size(); ++p) {
                                SegRef at;
                                if (!ix.page(keys[p], at)) {
                                    if (fresh.empty() || fresh.back().keys.size() == SESS_SEG_PAGES) fresh.push_back({random_key16(), static_cast<int32_t>(p), {}, 0});
                                    at = {fresh.back().id, static_cast<uint32_t>(fresh.back().keys.size()), 1};
                                    fresh.back().keys.push_back(keys[p]);
                                }
                                if (!m.refs.empty() && m.refs.back().seg == at.seg && m.refs.back().first + m.refs.back().count == at.first) ++m.refs.back().count;
                                else m.refs.push_back({at.seg, at.first, 1});
                            }
                            CkptHeader h{};
                            uint64_t need = m.bytes = layout_checkpoint(s, len, 0, m.refs.size(), h);
                            for (auto& f : fresh) need += f.bytes = seg_file_bytes(s, static_cast<int>(f.keys.size()));
                            std::vector<CkptRef> out;
                            std::vector<Key16> gone;
                            ix.hold_segments(m.refs);
                            if (ix.pick_victims(need, budget, out)) { ix.remove(out, gone); ix.add(fresh, m); }
                            ix.release_segments(m.refs, gone);
                            CHECK(ix.bytes() <= budget);
                        }
                    }
                }
                CHECK(ix.check().empty());
                return n;
            };
            uint64_t lo = 0, hi = 256;  // in units of 256 MiB
            CHECK(misses(hi << 28) == 0);  // the default of AF_SESSION_DISK_GIB
            while (hi - lo > 1) { const uint64_t mid = (lo + hi) / 2; (misses(mid << 28) ? lo : hi) = mid; }
            std::printf("%d clients with %d to %d tokens: every turn finds its transcript with %.2f GiB per rank. What they use at the end takes %.2f GiB. "
                        "With half of the budget %d of %d turns miss\n", clients, context, context + (kRounds - 1) * kGrow, static_cast<double>(hi) / 4,
                        static_cast<double>(live) / (1u << 30), misses(hi << 27), clients * (kRounds - 1));
            CHECK(static_cast<double>(hi << 28) < 1.5 * static_cast<double>(live) + (512u << 20));
        }
    }
}

int main() {
    if (std::freopen("/dev/null", "w", stderr) == nullptr) return 1;  // hundreds of notes about cut manifests
    power_loss();
    vote();
    manifest_cut();
    damaged_files();
    full_disk();
    locking_and_trim();
    index_model();
    turns();
    std::printf(fails ? "test_af_session_store: %d FAILED\n" : "test_af_session_store: ok\n", fails);
    return fails != 0;
}
