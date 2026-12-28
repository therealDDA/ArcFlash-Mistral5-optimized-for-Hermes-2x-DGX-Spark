// Host test for AF_KV_SPLIT: coordinates, page numbering, rank agreement and startup refusals.
#include "af_knobs.h"
#include "af_kv_split.h"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); if (++fails > 20) return; } } while (0)

static void coordinates() {
    int count[2] = {0, 0};                       // rows below p owned by each rank
    for (int p = 0; p <= (1 << 22); ++p) {
        CHECK(kvs_n_local(p, 0) == count[0] && kvs_n_local(p, 1) == count[1]);
        CHECK(kvs_pages(p) == (p + 255) / 256 && kvs_bundles(p) == (p + 511) / 512);
        const int r = kvs_owner(p), j = kvs_local(p);
        CHECK(j == count[r] && kvs_global(j, r) == p);
        CHECK((j >> 8) == (p >> 9) && (j & 255) == (p & 255));       // local page = bundle number, same row in the page
        ++count[r];
    }
    CHECK(count[0] + count[1] == (1 << 22) + 1);
}

// Entries of bank W and of the union table address distinct pages, own pages through the pool and peer pages through scratch
static void tables() {
    std::mt19937 rng(7);
    constexpr size_t PB = 135168, IPB = 33792;
    std::vector<uint8_t> mem(64);                // addresses only, never dereferenced
    uint8_t* zero = reinterpret_cast<uint8_t*>(uintptr_t{1} << 40);
    for (int it = 0; it < 200; ++it) {
        const int layers = 13, cap = 1 + static_cast<int>(rng() % 9000), scr = 1 + static_cast<int>(rng() % 2048);
        const size_t pool_pages = static_cast<size_t>(layers) * (cap + 1);
        uint8_t* kv = zero + (rng() % 1024) * 512;
        const bool own = it % 3 == 0, below = it % 3 == 1;
        uint8_t* buf = own ? kv + pool_pages * PB : below ? kv - (static_cast<size_t>(scr + 1) * PB + rng() % (1u << 30))
                                                          : kv + pool_pages * PB + rng() % (1u << 30);
        uint8_t* s = kvs_align_scratch(kv, buf, PB);
        CHECK(s >= buf && s < buf + PB);
        KvsView v;
        CHECK(kvs_make_view(kv, s, PB, pool_pages, scr, v));
        CHECK(v.base == (below ? s : kv));
        const int layer = static_cast<int>(rng() % layers), rank = static_cast<int>(rng() & 1), lp = static_cast<int>(rng() % (2 * scr));
        const uint32_t bundle = rng() % cap, first = static_cast<uint32_t>(layer) * (cap + 1);
        const uint8_t* at = v.base + static_cast<size_t>(kvs_union_entry(v, first, 0, bundle, lp, rank)) * PB;
        const uint8_t* want = (lp & 1) == rank ? kv + (static_cast<size_t>(first) + bundle) * PB : s + static_cast<size_t>(lp >> 1) * PB;
        CHECK(at == want);
        CHECK(kvs_write_entry(bundle, cap, lp, rank) == ((lp & 1) == rank ? bundle : static_cast<uint32_t>(cap)));
        CHECK(!kvs_make_view(kv, s + 16, PB, pool_pages, scr, v));
        // K/V and index pages fit the advertised size at any alignment
        const size_t need = kvs_scratch_bytes(scr, PB, IPB);
        uint8_t* idx = zero + (uintptr_t{1} << 38) + (rng() % 1024) * 512;
        uint8_t* si = kvs_align_scratch(idx, s + static_cast<size_t>(scr) * PB, IPB);
        CHECK(si + static_cast<size_t>(scr) * IPB <= buf + need);
    }
    KvsView v;
    CHECK(!kvs_make_view(nullptr, zero, PB, 1, 1, v));
    CHECK(!kvs_make_view(zero, zero + (static_cast<size_t>(UINT32_MAX) + 1) * PB, PB, 1, 1, v));   // does not fit 32 bits
}

static KvsConfig good_config() {
    KvsConfig c;
    c.split = 2; c.decode = 0; c.pool_pages = 16384; c.slots = 16; c.max_seq_len = 1048576; c.union_tokens = 1048576; c.max_batch = 16384;
    return c;
}
static KvsFacts good_facts() {
    KvsFacts f;
    f.world = 2; f.rdma_active = true; f.rdma_cap = 2u << 20; f.paged = true; f.fitq2 = true;
    f.dsa_heads = 8; f.dsa_topk = 2048; f.local_heads = 16; f.smqa_layers = 13;
    return f;
}

static void agreement() {
    KvsWire a, b;
    a.cfg = b.cfg = good_config();
    CHECK(kvs_first_difference(a, b).empty());
    const auto differs = [&](const char* name, const std::function<void(KvsConfig&)>& f) {
        KvsWire x = a; f(x.cfg);
        const bool ok = kvs_first_difference(a, x).find(name) != std::string::npos && kvs_first_difference(x, a).find(name) != std::string::npos;
        if (!ok) { std::printf("FAIL difference in %s is not reported\n", name); ++fails; }
    };
    differs("AF_KV_SPLIT", [](KvsConfig& c) { c.split = 0; });
    differs("AF_KV_SPLIT_DECODE", [](KvsConfig& c) { c.decode = 1; });
    differs("AF_KV_SPLIT_PRELAUNCH", [](KvsConfig& c) { c.prelaunch = 0; });
    differs("AF_KV_SPLIT_SCRATCH", [](KvsConfig& c) { c.scratch = 1; });
    differs("AF_KV_SPLIT_UNION_TOKENS", [](KvsConfig& c) { c.union_tokens *= 2; });
    differs("AF_KV_SPLIT_CHECK", [](KvsConfig& c) { c.check = 1; });
    differs("NC_KV_POOL_PAGES", [](KvsConfig& c) { c.pool_pages = 6400; });
    differs("--slots", [](KvsConfig& c) { c.slots = 8; });
    differs("--max-seq-len", [](KvsConfig& c) { c.max_seq_len = 262144; });
    differs("--max-batch", [](KvsConfig& c) { c.max_batch = 8192; });
    differs("NC_USE_BATCHED_SMQA", [](KvsConfig& c) { c.batched = 0; });
    b.version = 9;
    CHECK(!kvs_first_difference(a, b).empty());
    KvsWire off1, off2;                          // split off: other settings may differ as in upstream
    off2.cfg.slots = 5; off2.cfg.pool_pages = 77;
    CHECK(kvs_first_difference(off1, off2).empty());
}

static void refusals() {
    CHECK(kvs_refusal(good_config(), good_facts()).empty());
    CHECK(kvs_refusal(KvsConfig{}, KvsFacts{}).empty());          // off is never refused
    const auto refused = [&](const char* word, const std::function<void(KvsConfig&, KvsFacts&)>& f) {
        KvsConfig c = good_config(); KvsFacts x = good_facts(); f(c, x);
        const std::string why = kvs_refusal(c, x);
        if (why.find(word) == std::string::npos) { std::printf("FAIL refusal should name %s: '%s'\n", word, why.c_str()); ++fails; }
    };
    refused("Use 2", [](KvsConfig& c, KvsFacts&) { c.split = 1; });
    refused("2 ranks", [](KvsConfig&, KvsFacts& f) { f.world = 4; });
    refused("RDMA mesh", [](KvsConfig&, KvsFacts& f) { f.rdma_active = false; });
    refused("2 MiB", [](KvsConfig&, KvsFacts& f) { f.rdma_cap = 1u << 20; });
    refused("NC_KV_PAGED", [](KvsConfig&, KvsFacts& f) { f.paged = false; });
    refused("FITQ2", [](KvsConfig&, KvsFacts& f) { f.fitq2 = false; });
    refused("8 DSA heads", [](KvsConfig&, KvsFacts& f) { f.dsa_heads = 4; });
    refused("2048", [](KvsConfig&, KvsFacts& f) { f.dsa_topk = 1024; });
    refused("16 attention heads", [](KvsConfig&, KvsFacts& f) { f.local_heads = 8; });
    refused("needs NC_KV_POOL_PAGES", [](KvsConfig& c, KvsFacts&) { c.pool_pages = 0; });
    refused("must be even", [](KvsConfig& c, KvsFacts&) { c.pool_pages = 16385; });
    refused("less than MAX_SEQ_LEN", [](KvsConfig& c, KvsFacts&) { c.pool_pages = 2048; });
    refused("AF_KV_SPLIT_UNION_TOKENS", [](KvsConfig& c, KvsFacts&) { c.union_tokens = 524288; });
    refused("AF_KV_SPLIT_SCRATCH", [](KvsConfig& c, KvsFacts&) { c.scratch = -1; });
    refused("NC_DECODE_ATTN_SPLITK", [](KvsConfig& c, KvsFacts& f) { c.decode = 1; f.decode_split_k = false; });
    // The launcher knows the rules of include/af_knobs.def only, so they have to say the same
    setenv("AF_KV_SPLIT", "2", 1);
    for (const char* v : {"0", "1"}) {
        setenv("AF_KV_SPLIT_DECODE", v, 1);
        setenv("NC_KV_POOL_PAGES", "16384", 1);
        CHECK(af_load_env() == 0);
        const KvsConfig k = kvs_config(1048576, 8, 16384);
        CHECK(k.split == 2 && k.decode == std::atoi(v) && k.pool_pages == 16384 && k.slots == 8 && k.union_tokens == 1048576 && k.scratch == KVS_SCRATCH_OWN);
        CHECK(kvs_refusal(k, good_facts()).empty() == af_rule_refusal().empty());
    }
    for (const char* n : {"AF_KV_SPLIT", "AF_KV_SPLIT_DECODE", "NC_KV_POOL_PAGES"}) unsetenv(n);
    KvsConfig c = good_config();
    CHECK(c.bundles() == 8192 && c.scratch_pages() == 2048);
}

// Exact split of the top K between two ranks. Brute force: every split that keeps need rows and both lists within bounds, the one with
// the smallest larger share wins, rank 0 takes the odd row.
static void tie_split() {
    long long bad = 0;
    for (uint32_t e0 = 0; e0 <= 40; ++e0) for (uint32_t e1 = 0; e1 <= 40; ++e1) for (uint32_t need = 0; need <= e0 + e1; ++need) {
        uint32_t best = 0, worst = ~0u;
        for (uint32_t t = 0; t <= need; ++t) {
            if (t > e0 || need - t > e1) continue;
            const uint32_t larger = std::max(t, need - t);
            if (larger < worst || (larger == worst && t > best)) { best = t; worst = larger; }
        }
        bad += kvs_ties_of_rank0(need, e0, e1) != best;
    }
    CHECK(bad == 0);
    CHECK(kvs_ties_of_rank0(2048, 2048, 2048) == 1024 && kvs_ties_of_rank0(2047, 2048, 2048) == 1024);   // all scores equal
    CHECK(kvs_ties_of_rank0(1, 5, 0) == 1 && kvs_ties_of_rank0(1, 0, 5) == 0);
    CHECK(kvs_qp_bytes_1(1, false) == 64 + 8192 && kvs_qp_bytes_1(32, true) == 64 + 32 * 16384 && kvs_qp_bytes_2(32) == 64 + 32 * (128 + 16384));
}

int main() {
    tie_split();
    coordinates();
    tables();
    agreement();
    refusals();
    std::printf(fails ? "af kv split: %d failures\n" : "af kv split: ok\n", fails);
    return fails ? 1 : 0;
}
