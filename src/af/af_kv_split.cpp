// AF_KV_SPLIT: rank agreement and startup refusals. Host only.
#include "af_kv_split.h"

#include "af_knobs.h"

#include <algorithm>
#include <cstdlib>

namespace nc {

KvsConfig kvs_config(int max_seq_len, int max_slots, int max_batch) {
    const auto env = [](const char* name, int def) { const char* e = std::getenv(name); return e ? std::atoi(e) : def; };
    KvsConfig c;
    c.split        = static_cast<int32_t>(af(AF_KV_SPLIT));
    c.decode       = static_cast<int32_t>(af(AF_KV_SPLIT_DECODE));
    c.prelaunch    = static_cast<int32_t>(af(AF_KV_SPLIT_PRELAUNCH));
    c.check        = static_cast<int32_t>(af(AF_KV_SPLIT_CHECK));
    const std::string where = af_str(AF_KV_SPLIT_SCRATCH);
    c.scratch      = where == "own" ? KVS_SCRATCH_OWN : where == "moe" ? KVS_SCRATCH_MOE : -1;
    const int64_t ut = af(AF_KV_SPLIT_UNION_TOKENS);
    c.union_tokens = ut > 0 ? static_cast<int32_t>(ut) : max_seq_len;
    c.pool_pages   = std::max(0, env("NC_KV_POOL_PAGES", 0));
    c.slots        = std::max(1, std::min(32, max_slots));
    c.max_seq_len  = max_seq_len;
    c.max_batch    = max_batch;
    c.batched      = env("NC_USE_BATCHED_SMQA", 1) != 0 ? 1 : 0;
    return c;
}

std::string kvs_first_difference(const KvsWire& a, const KvsWire& b) {
    if (a.magic != b.magic) return "KV split handshake (one rank runs a different build)";
    if (a.version != b.version) return "KV split handshake version";
    if (a.cfg.split != b.cfg.split) return "AF_KV_SPLIT";
    if (a.cfg.split == 0) return {};
    if (a.cfg.decode != b.cfg.decode) return "AF_KV_SPLIT_DECODE";
    if (a.cfg.prelaunch != b.cfg.prelaunch) return "AF_KV_SPLIT_PRELAUNCH";
    if (a.cfg.scratch != b.cfg.scratch) return "AF_KV_SPLIT_SCRATCH";
    if (a.cfg.union_tokens != b.cfg.union_tokens) return "AF_KV_SPLIT_UNION_TOKENS";
    if (a.cfg.check != b.cfg.check) return "AF_KV_SPLIT_CHECK";
    if (a.cfg.pool_pages != b.cfg.pool_pages) return "NC_KV_POOL_PAGES";
    if (a.cfg.slots != b.cfg.slots) return "--slots";
    if (a.cfg.max_seq_len != b.cfg.max_seq_len) return "--max-seq-len";
    if (a.cfg.max_batch != b.cfg.max_batch) return "--max-batch";
    if (a.cfg.batched != b.cfg.batched) return "NC_USE_BATCHED_SMQA";
    return {};
}

std::string kvs_refusal(const KvsConfig& c, const KvsFacts& f) {
    const auto num = [](long long v) { return std::to_string(v); };
    if (c.split == 0) return {};
    if (c.split != 2) return "AF_KV_SPLIT=" + num(c.split) + " is not supported. Use 2 (split) or 0 (replicated)";
    if (f.world != KVS_WORLD) return "AF_KV_SPLIT=2 needs exactly 2 ranks, this engine has " + num(f.world);
    if (!f.rdma_active) return "AF_KV_SPLIT=2 needs the direct RDMA mesh, which is not active";
    if (f.rdma_cap < (2ull << 20)) return "AF_KV_SPLIT=2 needs RDMA slots of 2 MiB, found " + num(static_cast<long long>(f.rdma_cap)) + " bytes";
    if (!f.paged) return "AF_KV_SPLIT=2 needs the paged KV pool, remove NC_KV_PAGED=0";
    if (!f.fitq2) return "AF_KV_SPLIT=2 needs FITQ2 weights";
    if (f.dsa_heads != 8 || f.dsa_topk != 2048 || f.local_heads != 16) {
        return "AF_KV_SPLIT=2 needs 8 DSA heads, DSA top 2048 and 16 attention heads per rank, found " + num(f.dsa_heads) + ", " +
               num(f.dsa_topk) + " and " + num(f.local_heads);
    }
    if (c.pool_pages <= 0) return "AF_KV_SPLIT=2 needs NC_KV_POOL_PAGES (256 token pages over both ranks, for example 16384 for 4M tokens)";
    if (c.pool_pages % KVS_WORLD != 0) return "NC_KV_POOL_PAGES=" + num(c.pool_pages) + " must be even with AF_KV_SPLIT=2";
    if (static_cast<int64_t>(c.pool_pages) * KVS_PAGE_TOKENS < c.max_seq_len) {
        return "NC_KV_POOL_PAGES=" + num(c.pool_pages) + " holds " + num(static_cast<int64_t>(c.pool_pages) * KVS_PAGE_TOKENS) +
               " tokens, less than MAX_SEQ_LEN=" + num(c.max_seq_len);
    }
    if (c.union_tokens < c.max_seq_len) {
        return "AF_KV_SPLIT_UNION_TOKENS=" + num(c.union_tokens) + " is less than MAX_SEQ_LEN=" + num(c.max_seq_len);
    }
    if (c.scratch < KVS_SCRATCH_OWN || c.scratch > KVS_SCRATCH_BOUND) return "AF_KV_SPLIT_SCRATCH must be own or moe";
    if (c.decode != 0) {
        if (!f.decode_split_k) return "AF_KV_SPLIT_DECODE=1 needs the split K attention kernels, remove NC_DECODE_ATTN_SPLITK=0";
        if (f.rdma_cap < kvs_qp_bytes_1(KVS_QP_ROWS, true) || f.rdma_cap < kvs_qp_bytes_2(KVS_QP_ROWS)) {
            return "AF_KV_SPLIT_DECODE=1 needs RDMA slots of " + num(static_cast<long long>(kvs_qp_bytes_2(KVS_QP_ROWS))) + " bytes";
        }
    }
    return {};
}

} // namespace nc
