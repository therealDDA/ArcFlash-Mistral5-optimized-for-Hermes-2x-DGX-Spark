// Host test for SHA-256 and the image key, with a collision of upstream's 64-bit image hash.
#include "af_sha256.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static std::string hex(const std::string& s, size_t piece = 0) {
    Sha256 h;
    if (piece == 0) h.update(s.data(), s.size());
    for (size_t i = 0; piece > 0 && i < s.size(); i += piece) h.update(s.data() + i, std::min(piece, s.size() - i));
    std::string out;
    char b[3];
    for (uint8_t x : h.digest()) { std::snprintf(b, sizeof(b), "%02x", x); out += b; }
    return out;
}

// ImageInput::ensure_hash in include/nc_vision.h
static uint64_t upstream_hash(int height, int width, const std::vector<float>& rgb) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    mix(static_cast<uint64_t>(height));
    mix(static_cast<uint64_t>(width));
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(rgb.data());
    size_t n = rgb.size() * sizeof(float), i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; std::memcpy(&w, bytes + i, 8); mix(w); }
    for (; i < n; ++i) mix(bytes[i]);
    return h == 0 ? 1ULL : h;
}

int main() {
    for (int portable = 0; portable < 2; ++portable) {
        Sha256::force_portable(portable == 1);
        CHECK(hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        CHECK(hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        CHECK(hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        CHECK(hex(std::string(1000000, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
        CHECK(hex(std::string(1000000, 'a'), 77) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
        std::vector<char> big(64 << 20, 'x');
        auto t0 = std::chrono::steady_clock::now();
        Sha256 h;
        h.update(big.data(), big.size());
        h.digest();
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("sha256 %s: %.0f MB/s on this host\n", Sha256::accelerated() ? "armv8" : "portable", 64 * 1.048576 / s);
    }
    Sha256::force_portable(false);
    std::mt19937 rng(5);
    for (int i = 0; i < 300; ++i) {
        std::string s(rng() % 400, 0);
        for (char& c : s) c = static_cast<char>(rng());
        std::string a = hex(s);
        Sha256::force_portable(true);
        CHECK(hex(s) == a && hex(s, 1 + rng() % 70) == a);
        Sha256::force_portable(false);
    }

    // Two different images with the same upstream key: the top bit of a 64-bit word only ever reaches the top bit of the hash,
    // so negating the second float of any two words cancels out. Normalized pixels take both signs.
    std::vector<float> a(3 * 56 * 56);
    for (float& v : a) v = static_cast<float>(static_cast<int>(rng() % 2000)) / 500.0f - 2.0f + 0.001f;
    std::vector<float> b = a;
    for (size_t i = 1; i < 2 * 56 * 40; i += 2) b[i] = -b[i];  // an even number of words
    CHECK(a != b);
    CHECK(upstream_hash(56, 56, a) == upstream_hash(56, 56, b));
    ImageDigest da = image_digest(56, 56, a.data(), a.size()), db = image_digest(56, 56, b.data(), b.size());
    CHECK(da.lo != db.lo && da.hi != db.hi && da.lo != 0 && da.hi != 0);
    ImageDigest dc = image_digest(28, 112, a.data(), a.size());
    CHECK(dc.lo != da.lo && dc.hi != da.hi);
    std::printf("%s test_af_sha256\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
