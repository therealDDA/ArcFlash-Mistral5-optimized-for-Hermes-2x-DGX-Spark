// The page kernels of the session tier, and a prefix that goes to disk and back through the real tier with real streams, events and
// kernels. Every byte of the pool is compared, also of the pages that must not change.
//   tools/gpuemu/run.sh -t tests/af/session_pages.cu
#include "af_session_disk.h"
#include "af_session_pages.h"
#include "nc_types.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <thread>
#include <vector>

using namespace nc;

namespace {

constexpr int LAYERS = 13;  // Flash
constexpr size_t REC = LAYERS * static_cast<size_t>(KV_PAGE_BYTES + INDEXER_PAGE_BYTES);
int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; std::printf("[FAIL] line %d: %s ", __LINE__, #c); std::printf(" " __VA_ARGS__); std::printf("\n"); } } while (0)

std::vector<uint8_t> noise(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= n; i += 8) { const uint64_t x = rng(); std::memcpy(&v[i], &x, 8); }
    return v;
}
void up(void* d, const std::vector<uint8_t>& h) { NC_CUDA_CHECK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice)); }
std::vector<uint8_t> down(const void* d, size_t n) {
    std::vector<uint8_t> v(n);
    NC_CUDA_CHECK(cudaMemcpy(v.data(), d, n, cudaMemcpyDeviceToHost));
    return v;
}
// What a record must hold: for each layer the KV page, then the index page
std::vector<uint8_t> record(const std::vector<uint8_t>& kv, const std::vector<uint8_t>& idx, int layer_pages, uint32_t phys) {
    std::vector<uint8_t> r;
    for (size_t l = 0; l < LAYERS; ++l) {
        const size_t p = l * layer_pages + phys;
        r.insert(r.end(), &kv[p * KV_PAGE_BYTES], &kv[p * KV_PAGE_BYTES] + KV_PAGE_BYTES);
        r.insert(r.end(), &idx[p * INDEXER_PAGE_BYTES], &idx[p * INDEXER_PAGE_BYTES] + INDEXER_PAGE_BYTES);
    }
    return r;
}
void put(std::vector<uint8_t>& kv, std::vector<uint8_t>& idx, int layer_pages, uint32_t phys, const uint8_t* r) {
    for (size_t l = 0; l < LAYERS; ++l) {
        const size_t p = l * layer_pages + phys;
        std::memcpy(&kv[p * KV_PAGE_BYTES], r, KV_PAGE_BYTES);
        r += KV_PAGE_BYTES;
        std::memcpy(&idx[p * INDEXER_PAGE_BYTES], r, INDEXER_PAGE_BYTES);
        r += INDEXER_PAGE_BYTES;
    }
}

// `extra`: pages at the end of each layer that are not part of the pool, one with split KV
void kernels(int cap, int extra, const std::vector<uint32_t>& phys, size_t stride, cudaStream_t s) {
    const int lp = cap + extra, n = static_cast<int>(phys.size());
    const size_t kv_n = static_cast<size_t>(LAYERS) * lp * KV_PAGE_BYTES, idx_n = static_cast<size_t>(LAYERS) * lp * INDEXER_PAGE_BYTES;
    uint8_t *kv, *idx, *buf;
    NC_CUDA_CHECK(cudaMalloc(&kv, kv_n));
    NC_CUDA_CHECK(cudaMalloc(&idx, idx_n));
    NC_CUDA_CHECK(cudaHostAlloc(&buf, n * stride, cudaHostAllocDefault));
    auto hkv = noise(kv_n, 1), hidx = noise(idx_n, 2);
    up(kv, hkv);
    up(idx, hidx);
    std::memset(buf, 0xA5, n * stride);
    launch_kv_pages_gather(kv, idx, lp, LAYERS, phys.data(), n, buf, stride, s);
    NC_CUDA_CHECK(cudaStreamSynchronize(s));
    for (int i = 0; i < n; ++i) {
        const auto want = record(hkv, hidx, lp, phys[i]);
        CHECK(std::memcmp(buf + i * stride, want.data(), REC) == 0, "record %d", i);
        for (size_t k = REC; k < stride; ++k) if (buf[i * stride + k] != 0xA5) { CHECK(false, "padding of record %d", i); break; }
    }
    CHECK(down(kv, kv_n) == hkv && down(idx, idx_n) == hidx, "a gather changed the pool");

    const auto fresh = noise(n * stride, 3);
    std::memcpy(buf, fresh.data(), fresh.size());
    launch_kv_pages_scatter(kv, idx, lp, LAYERS, phys.data(), n, buf, stride, s);
    NC_CUDA_CHECK(cudaStreamSynchronize(s));
    for (int i = 0; i < n; ++i) put(hkv, hidx, lp, phys[i], fresh.data() + i * stride);
    CHECK(down(kv, kv_n) == hkv && down(idx, idx_n) == hidx, "a scatter wrote something else");
    std::printf("[%s] %d pages of a pool of %d + %d, stride %zu\n", g_fail ? "FAIL" : "PASS", n, cap, extra, stride);
    cudaFree(kv);
    cudaFree(idx);
    cudaFreeHost(buf);
}

TierEvent next_event(SessionTier& t, TierEvent::Type want) {
    for (int i = 0; i < 60000; ++i) {
        for (auto& e : t.poll()) {
            if (e.type == want) return e;
            if (e.type != TierEvent::COPIED && e.type != TierEvent::READY) { CHECK(false, "event %d: %s", e.type, tier_err_name(e.err)); return e; }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(false, "nothing happened");
    return {};
}

void round_trip(cudaStream_t main_stream) {
    const char* tmp = std::getenv("TMPDIR");
    std::string dir = std::string(tmp ? tmp : "/tmp") + "/af_pages.XXXXXX";
    if (!mkdtemp(dir.data())) { CHECK(false, "no directory"); return; }
    constexpr int CAP = 24, LEN = 7 * 256 + 100, PAGES = 8;
    KvPagePool pool;
    pool.allocate(CAP, 1, 4096, LAYERS);
    pool.page_uid.assign(CAP, 0);
    TierConfig c;
    c.dir = dir;
    c.shape.page_bytes = static_cast<uint32_t>(REC);
    c.shape.conv = 3379200; c.shape.ssm = 26214400; c.shape.hidden = 11264;
    c.page_capacity = CAP;
    c.budget = 1ull << 30;
    c.staging = 32u << 20;
    c.identity = [](std::string& a, std::string&) { a = "test=1\n"; return std::string(); };
    std::vector<PrefixCheckpoint> entries(2);
    for (auto& e : entries) {
        NC_CUDA_CHECK(cudaMalloc(&e.gdp_conv_state, c.shape.conv));
        NC_CUDA_CHECK(cudaMalloc(&e.gdp_ssm_state, c.shape.ssm));
        NC_CUDA_CHECK(cudaMalloc(&e.last_hidden, c.shape.hidden));
    }
    const size_t kv_n = static_cast<size_t>(LAYERS) * CAP * KV_PAGE_BYTES, idx_n = static_cast<size_t>(LAYERS) * CAP * INDEXER_PAGE_BYTES;
    const auto kv0 = noise(kv_n, 11), idx0 = noise(idx_n, 12), conv = noise(c.shape.conv, 13), ssm = noise(c.shape.ssm, 14), hid = noise(c.shape.hidden, 15);
    {
        CudaTierGpu gpu(0, pool, entries, main_stream);
        SessionTier tier(c, gpu, nullptr);
        tier.start();
        next_event(tier, TierEvent::READY);

        SessionTier::Persist p;
        p.mtp_valid = 1;
        for (int i = 0; i < LEN; ++i) p.tokens.push_back(1000 + i % 777);
        for (int i = 0; i < PAGES; ++i) { p.phys.push_back(pool.alloc_page()); p.uids.push_back(pool.page_uid[p.phys.back()]); }
        const auto phys = p.phys;
        const auto tokens = p.tokens;
        // The contents arrive on the main stream just before the job starts, and are gone just after it has let go of them
        NC_CUDA_CHECK(cudaMemcpyAsync(pool.kv_base, kv0.data(), kv_n, cudaMemcpyHostToDevice, main_stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(pool.idx_base, idx0.data(), idx_n, cudaMemcpyHostToDevice, main_stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(entries[0].gdp_conv_state, conv.data(), conv.size(), cudaMemcpyHostToDevice, main_stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(entries[0].gdp_ssm_state, ssm.data(), ssm.size(), cudaMemcpyHostToDevice, main_stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(entries[0].last_hidden, hid.data(), hid.size(), cudaMemcpyHostToDevice, main_stream));
        CHECK(tier.persist(std::move(p)) != 0);
        next_event(tier, TierEvent::COPIED);
        NC_CUDA_CHECK(cudaMemsetAsync(pool.kv_base, 0x5A, kv_n, main_stream));
        NC_CUDA_CHECK(cudaMemsetAsync(pool.idx_base, 0x5A, idx_n, main_stream));
        next_event(tier, TierEvent::STORED);

        std::vector<Key16> keys;
        extend_page_keys(tokens.data(), LEN, {}, 256, keys);
        SessionTier::Hit hit;
        CHECK(tier.find(keys, tokens.data(), LEN, {}, 0, hit) && hit.len == LEN);
        for (uint32_t x : phys) pool.dec_ref(x);
        std::vector<uint32_t> to;
        std::vector<uint64_t> uids;
        for (int i = 0; i < PAGES + 3; ++i) { const uint32_t x = pool.alloc_page(); if (i >= 3) { to.push_back(x); uids.push_back(pool.page_uid[x]); } }
        const auto same = tier.resident(hit.ref, pool.page_uid, pool.refcount);
        for (int64_t x : same) CHECK(x == -1, "a page that was allocated again counts as the old one");
        CHECK(tier.restore(hit.ref, 1, to, std::vector<uint8_t>(PAGES, 0), uids) != 0);
        const TierEvent done = next_event(tier, TierEvent::RESTORED);
        CHECK(done.data && done.data->tokens == tokens);

        std::vector<uint8_t> kv1(kv_n, 0x5A), idx1(idx_n, 0x5A);
        for (int i = 0; i < PAGES; ++i) put(kv1, idx1, CAP, to[i], record(kv0, idx0, CAP, phys[i]).data());
        CHECK(down(pool.kv_base, kv_n) == kv1, "KV pages");
        CHECK(down(pool.idx_base, idx_n) == idx1, "index pages");
        CHECK(down(entries[1].gdp_conv_state, conv.size()) == conv, "convolution state");
        CHECK(down(entries[1].gdp_ssm_state, ssm.size()) == ssm, "recurrent state");
        CHECK(down(entries[1].last_hidden, hid.size()) == hid, "last hidden row");
        tier.stop();
    }
    std::filesystem::remove_all(dir);
    pool.free_all();
    for (auto& e : entries) { cudaFree(e.gdp_conv_state); cudaFree(e.gdp_ssm_state); cudaFree(e.last_hidden); }
    std::printf("[%s] a prefix of %d tokens went to disk and back into other pages\n", g_fail ? "FAIL" : "PASS", LEN);
}

} // namespace

int main() {
    cudaStream_t s;
    NC_CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    kernels(9, 0, {4}, REC, s);
    kernels(9, 0, {8, 0, 3, 7, 1}, sess_round(REC), s);
    kernels(8, 1, {7, 2, 0}, sess_round(REC), s);  // split KV
    round_trip(s);
    cudaStreamDestroy(s);
    std::printf("%s\n", g_fail ? "session_pages: FAILED" : "session_pages: ok");
    return g_fail != 0;
}
