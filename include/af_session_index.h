#pragma once
// What the session store holds, in memory, on rank 0: finds the longest stored prefix of a prompt and chooses what to delete.
// Pure logic without locks and files.

#include "af_session_store.h"

#include <map>
#include <set>
#include <unordered_map>
#include <vector>

namespace nc {

class SessionIndex {
public:
    explicit SessionIndex(int page_tokens = 256) : page_tokens_(page_tokens) {}

    void load(const Inventory& inv);
    void add(const std::vector<SegMeta>& segs, const CkptMeta& ckpt);

    // Longest checkpoint that `tokens[0, n)` starts with and that is longer than `longer_than`, else null. `keys` holds the page
    // keys of the prompt.
    const CkptMeta* find(const std::vector<Key16>& keys, const int32_t* tokens, int n, const std::vector<SessSpan>& spans,
                         int longer_than) const;
    const CkptMeta* get(const CkptRef& ref) const;
    const SegMeta*  segment(const Key16& id) const;  // null for a condemned one
    // A file of this segment is damaged on one of the ranks. Nothing new may refer to it.
    void condemn(const Key16& id);
    bool has(const Key16& ckpt_id) const { return by_id_.count(ckpt_id) != 0; }
    // Where a page with this key is stored
    bool page(const Key16& key, SegRef& at) const;

    void touch(const CkptRef& ref, int64_t now);
    // A checkpoint that is being read is not chosen for deletion
    void hold(const CkptRef& ref);
    void release(const CkptRef& ref);
    // Segments that a checkpoint in the making refers to stay when their last checkpoint goes. release_segments() takes the ones
    // out that nothing uses by then and adds them to `gone`.
    void hold_segments(const std::vector<SegRef>& refs);
    void release_segments(const std::vector<SegRef>& refs, std::vector<Key16>& gone);

    // Checkpoints to delete, least recently used first, so that `need` more bytes fit into `budget`. False if that is impossible,
    // and then nothing should be deleted.
    bool pick_victims(uint64_t need, uint64_t budget, std::vector<CkptRef>& out) const;
    // Checkpoints that need this segment
    std::vector<CkptRef> users(const Key16& seg) const;
    // INTERMEDIATE checkpoints that the prompt with these keys goes past
    std::vector<CkptRef> superseded(const std::vector<Key16>& keys, const int32_t* tokens, int len, const std::vector<SessSpan>& spans) const;
    // Every checkpoint that the text starts with, also those that are being read
    std::vector<CkptRef> prefixes(const std::vector<Key16>& keys, const int32_t* tokens, int n, const std::vector<SessSpan>& spans) const;
    // Takes checkpoints out. `segs` receives the segments that nothing uses any more, which are taken out too.
    void remove(const std::vector<CkptRef>& ckpts, std::vector<Key16>& segs);

    uint64_t bytes() const { return bytes_; }
    size_t   checkpoints() const { return ckpts_.size(); }
    size_t   segments() const { return segs_.size(); }
    uint64_t epoch() const { return epoch_; }  // changes whenever find() could answer differently
    std::string check() const;                 // "" or a broken invariant, for tests

private:
    struct Seg  { SegMeta meta; int refs = 0, held = 0; bool bad = false; };
    struct Ckpt { CkptMeta meta; int held = 0; uint64_t order = 0; };
    bool matches(const CkptMeta& c, const int32_t* tokens, int n, const std::vector<SessSpan>& spans) const;
    bool drop_if_unused(const Key16& id);
    void forget_pages(const SegMeta& s);

    int page_tokens_;
    std::unordered_map<Key16, Seg, Key16Hash> segs_;
    std::map<CkptRef, Ckpt> ckpts_;
    std::unordered_map<Key16, CkptRef, Key16Hash> by_id_;
    std::unordered_multimap<Key16, CkptRef, Key16Hash> by_last_;  // key of the last sealed page
    std::unordered_map<Key16, SegRef, Key16Hash> page_at_;
    uint64_t bytes_ = 0, epoch_ = 1, order_ = 0;
};

} // namespace nc
