#include "af_session_index.h"

#include <algorithm>

namespace nc {

void SessionIndex::load(const Inventory& inv) {
    *this = SessionIndex(page_tokens_);
    ++epoch_;
    for (const auto& s : inv.segs) {
        segs_[s.id].meta = s;
        bytes_ += s.bytes;
        for (size_t i = 0; i < s.keys.size(); ++i) page_at_[s.keys[i]] = {s.id, static_cast<uint32_t>(i), 1};
    }
    std::vector<const CkptMeta*> order;
    for (const auto& c : inv.ckpts) order.push_back(&c);
    std::stable_sort(order.begin(), order.end(), [](const CkptMeta* a, const CkptMeta* b) { return a->used < b->used; });
    for (const CkptMeta* c : order) add({}, *c);
}

void SessionIndex::add(const std::vector<SegMeta>& segs, const CkptMeta& c) {
    for (const auto& s : segs) {
        segs_[s.id].meta = s;
        bytes_ += s.bytes;
        for (size_t i = 0; i < s.keys.size(); ++i) page_at_[s.keys[i]] = {s.id, static_cast<uint32_t>(i), 1};
    }
    Ckpt& e = ckpts_[c.ref];
    e.meta  = c;
    e.order = ++order_;
    bytes_ += c.bytes;
    by_id_[c.ref.id] = c.ref;
    by_last_.emplace(c.last_key, c.ref);
    std::set<Key16> once;
    for (const auto& r : c.refs) if (once.insert(r.seg).second) ++segs_[r.seg].refs;
    ++epoch_;
}

bool SessionIndex::matches(const CkptMeta& c, const int32_t* tokens, int n, const std::vector<SessSpan>& spans) const {
    if (c.len > n) return false;
    const int from = sealed_pages(c.len, page_tokens_) * page_tokens_;
    if (static_cast<int>(c.tail.size()) != c.len - from || !std::equal(c.tail.begin(), c.tail.end(), tokens + from)) return false;
    std::vector<SessSpan> mine = tail_spans(spans, from, c.len);
    return mine == c.spans;
}

const CkptMeta* SessionIndex::find(const std::vector<Key16>& keys, const int32_t* tokens, int n, const std::vector<SessSpan>& spans,
                                   int longer_than) const {
    const CkptMeta* best = nullptr;
    for (int p = static_cast<int>(keys.size()); p >= 0; --p) {
        // A checkpoint after p sealed pages has at most (p + 1) * page_tokens tokens
        if (static_cast<int64_t>(p + 1) * page_tokens_ <= longer_than) break;
        const auto range = by_last_.equal_range(p > 0 ? keys[static_cast<size_t>(p - 1)] : Key16{});
        for (auto it = range.first; it != range.second; ++it) {
            const CkptMeta& c = ckpts_.at(it->second).meta;
            if (c.len > longer_than && (best == nullptr || c.len > best->len) && matches(c, tokens, n, spans)) best = &c;
        }
        if (best != nullptr) return best;
    }
    return nullptr;
}

const CkptMeta* SessionIndex::get(const CkptRef& ref) const {
    const auto it = ckpts_.find(ref);
    return it == ckpts_.end() ? nullptr : &it->second.meta;
}

const SegMeta* SessionIndex::segment(const Key16& id) const {
    const auto it = segs_.find(id);
    return it == segs_.end() || it->second.bad ? nullptr : &it->second.meta;
}

void SessionIndex::condemn(const Key16& id) {
    const auto it = segs_.find(id);
    if (it == segs_.end()) return;
    it->second.bad = true;
    forget_pages(it->second.meta);
}

void SessionIndex::forget_pages(const SegMeta& s) {
    for (const auto& k : s.keys) {
        const auto it = page_at_.find(k);
        if (it != page_at_.end() && it->second.seg == s.id) page_at_.erase(it);
    }
}

bool SessionIndex::page(const Key16& key, SegRef& at) const {
    const auto it = page_at_.find(key);
    if (it == page_at_.end()) return false;
    at = it->second;
    return true;
}

void SessionIndex::touch(const CkptRef& ref, int64_t now) {
    const auto it = ckpts_.find(ref);
    if (it == ckpts_.end()) return;
    it->second.meta.used = now;
    it->second.order     = ++order_;
}

void SessionIndex::hold(const CkptRef& ref) {
    const auto it = ckpts_.find(ref);
    if (it != ckpts_.end()) ++it->second.held;
}

void SessionIndex::release(const CkptRef& ref) {
    const auto it = ckpts_.find(ref);
    if (it != ckpts_.end() && it->second.held > 0) --it->second.held;
}

void SessionIndex::hold_segments(const std::vector<SegRef>& refs) {
    for (const auto& r : refs) {
        const auto it = segs_.find(r.seg);
        if (it != segs_.end()) ++it->second.held;
    }
}

void SessionIndex::release_segments(const std::vector<SegRef>& refs, std::vector<Key16>& gone) {
    for (const auto& r : refs) {
        const auto it = segs_.find(r.seg);
        if (it != segs_.end() && it->second.held > 0) --it->second.held;
        if (drop_if_unused(r.seg)) gone.push_back(r.seg);
    }
}

bool SessionIndex::drop_if_unused(const Key16& id) {
    const auto s = segs_.find(id);
    if (s == segs_.end() || s->second.refs > 0 || s->second.held > 0) return false;
    forget_pages(s->second.meta);
    bytes_ -= s->second.meta.bytes;
    segs_.erase(s);
    return true;
}

bool SessionIndex::pick_victims(uint64_t need, uint64_t budget, std::vector<CkptRef>& out) const {
    out.clear();
    if (need > budget) return false;
    uint64_t left = bytes_;
    if (left + need <= budget) return true;
    std::vector<const Ckpt*> order;
    for (const auto& kv : ckpts_) if (kv.second.held == 0) order.push_back(&kv.second);
    std::sort(order.begin(), order.end(), [](const Ckpt* a, const Ckpt* b) { return a->order < b->order; });
    std::unordered_map<Key16, int, Key16Hash> refs;
    for (const Ckpt* c : order) {
        out.push_back(c->meta.ref);
        left -= c->meta.bytes;
        std::set<Key16> once;
        for (const auto& r : c->meta.refs) {
            if (!once.insert(r.seg).second) continue;
            const Seg& s = segs_.at(r.seg);
            if (++refs[r.seg] == s.refs && s.held == 0) left -= s.meta.bytes;
        }
        if (left + need <= budget) return true;
    }
    out.clear();
    return false;
}

std::vector<CkptRef> SessionIndex::users(const Key16& seg) const {
    std::vector<CkptRef> v;
    for (const auto& kv : ckpts_) {
        const auto& refs = kv.second.meta.refs;
        if (std::any_of(refs.begin(), refs.end(), [&](const SegRef& r) { return r.seg == seg; })) v.push_back(kv.first);
    }
    return v;
}

std::vector<CkptRef> SessionIndex::superseded(const std::vector<Key16>& keys, const int32_t* tokens, int len,
                                              const std::vector<SessSpan>& spans) const {
    std::vector<CkptRef> v;
    for (const auto& kv : ckpts_) {
        const CkptMeta& c = kv.second.meta;
        if (c.kind != 1 /* PrefixKind::INTERMEDIATE */ || c.len >= len || kv.second.held > 0) continue;
        const int n = sealed_pages(c.len, page_tokens_);
        if (n > static_cast<int>(keys.size())) continue;
        if ((n > 0 ? keys[static_cast<size_t>(n - 1)] : Key16{}) == c.last_key && matches(c, tokens, len, spans)) v.push_back(c.ref);
    }
    return v;
}

std::vector<CkptRef> SessionIndex::prefixes(const std::vector<Key16>& keys, const int32_t* tokens, int n, const std::vector<SessSpan>& spans) const {
    std::vector<CkptRef> v;
    for (size_t p = 0; p <= keys.size(); ++p) {
        const auto range = by_last_.equal_range(p > 0 ? keys[p - 1] : Key16{});
        for (auto it = range.first; it != range.second; ++it) if (matches(ckpts_.at(it->second).meta, tokens, n, spans)) v.push_back(it->second);
    }
    return v;
}

void SessionIndex::remove(const std::vector<CkptRef>& ckpts, std::vector<Key16>& segs) {
    for (const auto& ref : ckpts) {
        const auto it = ckpts_.find(ref);
        if (it == ckpts_.end()) continue;
        const CkptMeta& c = it->second.meta;
        bytes_ -= c.bytes;
        const auto id = by_id_.find(c.ref.id);
        if (id != by_id_.end() && id->second == ref) by_id_.erase(id);
        const auto range = by_last_.equal_range(c.last_key);
        for (auto b = range.first; b != range.second; ++b) if (b->second == ref) { by_last_.erase(b); break; }
        std::set<Key16> once;
        for (const auto& r : c.refs) {
            if (!once.insert(r.seg).second) continue;
            const auto s = segs_.find(r.seg);
            if (s != segs_.end()) --s->second.refs;
            if (drop_if_unused(r.seg)) segs.push_back(r.seg);
        }
        ckpts_.erase(it);
        ++epoch_;
    }
}

std::string SessionIndex::check() const {
    std::map<Key16, int> refs;
    uint64_t bytes = 0;
    for (const auto& kv : ckpts_) {
        std::set<Key16> once;
        int pages = 0;
        for (const auto& r : kv.second.meta.refs) {
            const auto s = segs_.find(r.seg);
            if (s == segs_.end()) return "a checkpoint refers to a missing segment";
            if (r.first + r.count > s->second.meta.keys.size()) return "a checkpoint refers past the end of a segment";
            pages += static_cast<int>(r.count);
            if (once.insert(r.seg).second) ++refs[r.seg];
        }
        if (pages != sealed_pages(kv.second.meta.len, page_tokens_)) return "a checkpoint has a wrong number of pages";
        bytes += kv.second.meta.bytes;
    }
    for (const auto& kv : segs_) {
        if (kv.second.refs != refs[kv.first] || (kv.second.refs == 0 && kv.second.held == 0)) return "wrong reference count of a segment";
        bytes += kv.second.meta.bytes;
    }
    if (bytes != bytes_) return "wrong byte count";
    if (by_last_.size() != ckpts_.size() || by_id_.size() > ckpts_.size()) return "wrong number of index entries";
    return "";
}

} // namespace nc
