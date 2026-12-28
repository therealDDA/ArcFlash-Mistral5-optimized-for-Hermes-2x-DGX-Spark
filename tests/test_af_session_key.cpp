// Host test for the names of stored pages and checkpoints and for the identity of a store.
#include "af_crc32c.h"
#include "af_session_key.h"
#include "af_sha256.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <set>
#include <sys/stat.h>
#include <unistd.h>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static void crc() {
    // RFC 3720 B.4
    std::vector<uint8_t> z(32, 0), f(32, 0xFF), up(32);
    for (int i = 0; i < 32; ++i) up[i] = static_cast<uint8_t>(i);
    for (bool portable : {false, true}) {
        crc32c_force_portable(portable);
        CHECK(crc32c("123456789", 9) == 0xE3069283u);
        CHECK(crc32c(z.data(), 32) == 0x8A9136AAu);
        CHECK(crc32c(f.data(), 32) == 0x62A8AB43u);
        CHECK(crc32c(up.data(), 32) == 0x46DD794Eu);
        CHECK(crc32c(nullptr, 0) == 0);
    }
    std::mt19937 rng(1);
    std::vector<uint8_t> v(5000);
    for (auto& b : v) b = static_cast<uint8_t>(rng());
    for (int i = 0; i < 300; ++i) {
        const size_t at = rng() % 100, n = rng() % 4800, cut = n ? rng() % n : 0;
        crc32c_force_portable(true);
        const uint32_t want = crc32c(v.data() + at, n);
        crc32c_force_portable(false);
        CHECK(crc32c(v.data() + at, n) == want);
        CHECK(crc32c(v.data() + at + cut, n - cut, crc32c(v.data() + at, cut)) == want);
    }
    std::printf("crc32c: %s\n", crc32c_accelerated() ? "with the CPU instruction" : "tables only");
}

static std::vector<Key16> keys_of(const std::vector<int32_t>& t, int len, const std::vector<SessSpan>& s, int P) {
    std::vector<Key16> k;
    extend_page_keys(t.data(), len, s, P, k);
    return k;
}

static void pages(int P) {
    std::mt19937 rng(2);
    const int n = 5 * P + 17;
    std::vector<int32_t> t(n);
    for (auto& x : t) x = static_cast<int32_t>(rng() % 1000);
    const std::vector<SessSpan> img = {{P + 10, P + 40, 30, 0, 7, 8}, {2 * P - 5, 2 * P + 5, 10, 0, 9, 9}};
    const auto base = keys_of(t, n, img, P);
    CHECK(static_cast<int>(base.size()) == 5);
    CHECK(std::set<Key16>(base.begin(), base.end()).size() == 5);
    CHECK(sealed_pages(P, P) == 0 && sealed_pages(P + 1, P) == 1 && sealed_pages(2 * P, P) == 1 && sealed_pages(0, P) == 0 && sealed_pages(1, P) == 0);

    // Growing the list gives the same keys as computing it at once, whatever the steps
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<Key16> k;
        for (int len = 1; len < n; len += 1 + static_cast<int>(rng() % P)) {
            extend_page_keys(t.data(), len, img, P, k);
            CHECK(static_cast<int>(k.size()) == sealed_pages(len, P));
            for (size_t i = 0; i < k.size(); ++i) CHECK(k[i] == base[i]);
        }
    }
    // A key covers its page, the token after it and everything before it, and nothing else
    for (int p = 0; p < 5; ++p) {
        for (int at : {p * P, p * P + P / 2, p * P + P}) {
            auto u = t;
            u[at] ^= 1;
            const auto k = keys_of(u, n, img, P);
            const int first = at % P == 0 && at > 0 ? at / P - 1 : at / P;  // the token after a page is in two keys
            for (int q = 0; q < 5; ++q) CHECK((k[q] == base[q]) == (q < first));
        }
    }
    for (int f = 0; f < 4; ++f) {
        auto s = img;
        if (f == 0) s[0].h1 ^= 1;
        if (f == 1) s[0].h2 ^= 1;
        if (f == 2) s[0].start += 1;
        if (f == 3) s[0].end += 1;
        const auto k = keys_of(t, n, s, P);
        CHECK(k[0] == base[0]);
        CHECK(k[1] != base[1] && k[2] != base[2]);
    }
    // The second image crosses a page boundary, so both pages know it
    auto s = img;
    s[1].h1 ^= 1;
    CHECK(keys_of(t, n, s, P)[1] != base[1]);

    std::set<Key16> ids;
    for (int len = 1; len <= n; ++len) ids.insert(checkpoint_key(t.data(), len, img, P, base));
    CHECK(static_cast<int>(ids.size()) == n);
    const Key16 id = checkpoint_key(t.data(), n, img, P, base);
    auto u = t;
    u[n - 1] ^= 1;
    CHECK(checkpoint_key(u.data(), n, img, P, base) != id);
    auto w = img;
    w.push_back({n - 9, n - 2, 7, 0, 1, 2});
    CHECK(checkpoint_key(t.data(), n, w, P, base) != id);
    CHECK(tail_spans(w, 5 * P, n).size() == 1 && tail_spans(w, 0, P).empty() && tail_spans(w, P, P + 11).size() == 1);
}

static void names() {
    const Key16 k = random_key16();
    Key16 b;
    CHECK(k.hex().size() == 32 && key16_from_hex(k.hex(), b) && b == k);
    CHECK(!key16_from_hex("xyz", b) && !key16_from_hex(std::string(32, 'G'), b));

    IdentityText a, c;
    for (auto* t : {&a, &c}) { t->add("P", 256); t->add("model", "line\nbreak"); }
    CHECK(first_difference(a.text(), c.text()).empty());
    a.add("AF_X", 1);
    c.add("AF_X", 2);
    CHECK(first_difference(a.text(), c.text()) == "AF_X=1 | AF_X=2");
    CHECK(first_difference(a.text(), a.text() + "Z=1\n") == "(nothing) | Z=1");
    CHECK(make_identity("ab", "c", "").hex16() != make_identity("a", "bc", "").hex16());
    CHECK(make_identity("a", "b", "c").hex16() != make_identity("a", "c", "b").hex16());
    CHECK(make_identity("a", "b", "c").hex16() == make_identity("a", "b", "c").hex16());
}

static void model() {
    char dir[] = "/tmp/af_model_XXXXXX";
    CHECK(mkdtemp(dir) != nullptr);
    const std::string d = dir;
    auto put = [&](const std::string& name, const std::string& body) { std::ofstream(d + "/" + name, std::ios::binary) << body; };
    std::string shard(8, '\0');
    shard[0] = 100;
    shard += std::string(100, 'h') + std::string(20 << 20, 'x');
    put("params.json", "{}");
    put("a.safetensors", shard);
    const std::string one = model_digest(d);
    CHECK(one.size() == 64 && model_digest(d) == one);
    std::string other = shard;
    other[other.size() / 2 + 5] = 'y';  // inside the fifth sample, same size and header
    put("a.safetensors", other);
    CHECK(model_digest(d) != one);
    put("a.safetensors", shard);
    CHECK(model_digest(d) == one);
    put("params.json", "{ }");
    CHECK(model_digest(d) != one);
    put("params.json", "{}");
    put("b.safetensors", "tiny");
    CHECK(model_digest(d) != one);
    CHECK(model_digest(d + "/none").empty());
    for (const char* f : {"params.json", "a.safetensors", "b.safetensors"}) unlink((d + "/" + f).c_str());
    rmdir(dir);
}

int main() {
    crc();
    pages(256);
    pages(512);
    names();
    model();
    std::printf(fails ? "test_af_session_key: %d FAILED\n" : "test_af_session_key: ok\n", fails);
    return fails != 0;
}
