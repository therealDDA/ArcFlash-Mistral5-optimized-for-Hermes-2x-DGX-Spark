// Host tests of the MTP adapter: the file NCMTPA01, the identity it starts from, the training record, its writer, and the FQ6 LM head
// that the trainer reads.
#include "af_fq6_head.h"
#include "af_mtp_adapter.h"
#include "af_mtp_trace.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static std::vector<uint8_t> slurp(const std::string& p) {
    std::vector<uint8_t> v;
    if (std::FILE* f = std::fopen(p.c_str(), "rb")) {
        uint8_t b[65536];
        for (size_t n; (n = std::fread(b, 1, sizeof(b), f)) > 0;) v.insert(v.end(), b, b + n);
        std::fclose(f);
    }
    return v;
}
static void spit(const std::string& p, const void* d, size_t n) {
    std::FILE* f = std::fopen(p.c_str(), "wb");
    CHECK(f != nullptr && std::fwrite(d, 1, n, f) == n);
    if (f) std::fclose(f);
}

static void adapter_file(const std::string& dir) {
    // The bytes of the trainer's file for the real model, spelled out
    const AfMtpAdapterLayout l(5632, 128, 4);
    CHECK(l.A == 0 && l.C == 1441792 && l.B == 2883584 && l.b == 4325376 && l.alpha == 4327424 && l.beta == 4372480 && l.g == 4417536);
    CHECK(24 + l.bytes == 4462616 && 24 + AfMtpAdapterLayout(5632, 256, 4).bytes == 8790040);
    for (int r : {8, 128, 256}) {
        const AfMtpAdapterLayout m(5632, r, 4);
        CHECK((m.C | m.B | m.b | m.alpha | m.beta | m.g) % 16 == 0);
    }
    const std::string p = dir + "/a.bin";
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int rank : {128, 256}) {
        AfMtpAdapter a = af_mtp_identity(5632, rank, 4);
        for (size_t i = 0; i < a.at().B / 2; ++i) a.u16(0)[i] = af_f32_to_bf16(nd(rng) / 75.0f);      // A and C as the trainer draws them
        for (int i = 0; i < 4 * rank; ++i) a.f32(a.at().b)[i] = nd(rng);
        CHECK(af_mtp_adapter_write(p, a).empty() && access((p + ".part").c_str(), F_OK) != 0);
        const auto raw = slurp(p);
        const int32_t want[4] = {5632, rank, 4, 0};
        CHECK(raw.size() == 24 + a.payload.size() && std::memcmp(raw.data(), "NCMTPA01", 8) == 0 && std::memcmp(raw.data() + 8, want, 16) == 0);
        CHECK(std::memcmp(raw.data() + 24, a.payload.data(), a.payload.size()) == 0);
        AfMtpAdapter b;
        CHECK(af_mtp_adapter_read(p, 5632, b).empty() && b.rank == rank && b.depths == 4 && b.payload == a.payload);
        // Identity: every finite BF16 value comes back, whatever A, C, b and the anchor are. Only -0 turns into +0.
        std::vector<uint16_t> h(5632), anc(5632), got(5632);
        size_t wrong = 0, seen = 0;
        for (uint32_t v = 0; v < 65536 && rank == 128;) {
            for (auto& x : anc) x = af_f32_to_bf16(nd(rng));
            for (auto& x : h) {
                while (v < 65536 && (v & 0x7f80u) == 0x7f80u) ++v;
                x = v < 65536 ? static_cast<uint16_t>(v++) : 0;
            }
            // Values up to 3e38 overflow A h, so the large ones go in with A = 0. They cannot occur in a hidden state.
            AfMtpAdapter c = b;
            std::memset(c.payload.data(), 0, c.at().C);
            af_mtp_adapter_apply(c, static_cast<int>(seen++ % 6), h.data(), anc.data(), got.data());
            for (size_t j = 0; j < h.size(); ++j) wrong += got[j] != (h[j] == 0x8000u ? 0 : h[j]);
        }
        for (auto& x : h) x = af_f32_to_bf16(3.0f * nd(rng));
        for (auto& x : anc) x = af_f32_to_bf16(3.0f * nd(rng));
        for (int d = 0; d < 5; ++d) {
            af_mtp_adapter_apply(b, d, h.data(), anc.data(), got.data());
            wrong += static_cast<size_t>(got != h);
        }
        CHECK(wrong == 0);
        // It is not a no-op by accident: one entry of B moves one value, by g * B * z
        b.u16(b.at().B)[7 * rank + 5] = 0x3f80;
        af_mtp_adapter_apply(b, 1, h.data(), anc.data(), got.data());
        size_t moved = 0;
        for (size_t j = 0; j < h.size(); ++j) moved += got[j] != h[j];
        CHECK(moved <= 1);
        b.f32(b.at().b)[rank + 5] = 100.0f;                          // depth 1: SiLU(100 + ...) is close to 100 + ...
        af_mtp_adapter_apply(b, 1, h.data(), anc.data(), got.data());
        CHECK(af_bf16_to_f32(got[7]) - af_bf16_to_f32(h[7]) > 50.0f);
        af_mtp_adapter_apply(b, 0, h.data(), anc.data(), got.data());
        CHECK(af_bf16_to_f32(got[7]) - af_bf16_to_f32(h[7]) < 50.0f);
        // Refusals
        auto bad = [&](size_t at, uint8_t v, size_t len) {
            auto r = raw;
            r.resize(len);
            if (at < r.size()) r[at] = v;
            spit(p, r.data(), r.size());
            AfMtpAdapter c;
            return !af_mtp_adapter_read(p, 5632, c).empty() && c.payload.empty();
        };
        CHECK(!bad(raw.size(), 0, raw.size()));
        CHECK(bad(7, '2', raw.size()));                              // another version
        CHECK(bad(12, 100, raw.size()));                             // rank 100
        CHECK(bad(16, 9, raw.size()) && bad(20, 1, raw.size()));     // depths, reserved word
        CHECK(bad(0, 'N', raw.size() - 1) && bad(0, 'N', raw.size() + 1) && bad(0, 'N', 10) && bad(0, 'N', 24));
        auto nan = raw;
        nan[24 + a.at().g] = 0x80;
        nan[24 + a.at().g + 1] = 0x7f;
        spit(p, nan.data(), nan.size());
        AfMtpAdapter c;
        CHECK(af_mtp_adapter_read(p, 5632, c).find("finite") != std::string::npos);
        nan = raw;
        const float inf = INFINITY;
        std::memcpy(nan.data() + 24 + a.at().b + 4, &inf, 4);
        spit(p, nan.data(), nan.size());
        CHECK(af_mtp_adapter_read(p, 5632, c).find("finite") != std::string::npos);
        spit(p, raw.data(), raw.size());
        CHECK(af_mtp_adapter_read(p, 3072, c).find("hidden size") != std::string::npos && af_mtp_adapter_read(p, 0, c).empty());
        CHECK(!af_mtp_adapter_read(dir + "/none", 0, c).empty());
    }
    CHECK(af_f32_to_bf16(1.00390625f) == 0x3f80 && af_f32_to_bf16(1.01171875f) == 0x3f82);       // ties go to even
    CHECK(af_bf16_to_f32(0xc040) == -3.0f);
}

static void trace_file(const std::string& dir) {
    CHECK(sizeof(AfMtpTraceRec) == 33800 && offsetof(AfMtpTraceRec, depth) == 0 && offsetof(AfMtpTraceRec, accepted) == 2 && offsetof(AfMtpTraceRec, temp) == 4);
    CHECK(offsetof(AfMtpTraceRec, h_anc) == 8 && offsetof(AfMtpTraceRec, h_mtp) == 11272 && offsetof(AfMtpTraceRec, h_trk) == 22536);
    const std::string p = dir + "/t.bin";
    std::vector<AfMtpTraceRec> r(3);
    for (int i = 0; i < 3; ++i) {
        r[static_cast<size_t>(i)].depth = static_cast<uint16_t>(i);
        r[static_cast<size_t>(i)].accepted = i < 2;
        r[static_cast<size_t>(i)].temp = 0.5f;
        for (int j = 0; j < AF_MTP_DIM; ++j) {
            r[static_cast<size_t>(i)].h_anc[j] = static_cast<uint16_t>(j + i);
            r[static_cast<size_t>(i)].h_mtp[j] = static_cast<uint16_t>(2 * j + i);
            r[static_cast<size_t>(i)].h_trk[j] = static_cast<uint16_t>(3 * j + i);
        }
    }
    {
        AfMtpTraceWriter w;
        CHECK(!w.active());
        w.add(r.data(), 3);                                          // not open, does nothing
        CHECK(w.open(p, 7).empty() && w.active() && w.records() == 0);
        w.add(r.data(), 3);
        CHECK(slurp(p).size() == 3 * sizeof(AfMtpTraceRec));         // on disk before the writer is closed
    }
    struct stat st{};
    CHECK(stat(p.c_str(), &st) == 0 && (st.st_mode & 0077) == 0);
    AfMtpTraceWriter w;
    CHECK(w.open(p, 7).empty() && w.records() == 3);                 // the next start continues
    w.add(r.data(), 3);
    CHECK(w.active() && w.records() == 6);
    w.add(r.data(), 3);                                              // one fits
    CHECK(!w.active() && w.records() == 7);
    w.add(r.data(), 3);
    const auto raw = slurp(p);
    CHECK(raw.size() == 7 * sizeof(AfMtpTraceRec) && std::memcmp(raw.data() + 3 * sizeof(AfMtpTraceRec), r.data(), 3 * sizeof(AfMtpTraceRec)) == 0);
    CHECK(raw[sizeof(AfMtpTraceRec)] == 1 && raw[sizeof(AfMtpTraceRec) + 2] == 1);        // little-endian depth and accepted of record 1
    CHECK(w.open(p, 7).empty() && !w.active());                      // full already
    spit(p, raw.data(), 40000);
    CHECK(w.open(p, 7).find("multiple") != std::string::npos && !w.active() && slurp(p).size() == 40000);   // a foreign file stays as it is
    auto bad = raw;
    bad[2] = 9;
    spit(p, bad.data(), bad.size());
    CHECK(!w.open(p, 100).empty() && slurp(p) == bad);
    CHECK(!w.open(dir, 7).empty() && !w.open(dir + "/no/such/folder", 7).empty());
    // A full disk, played by a limit on the file size that ends inside the third record: whole records stay, the engine goes on
    CHECK(unlink(p.c_str()) == 0);
    std::signal(SIGXFSZ, SIG_IGN);
    rlimit was{};
    getrlimit(RLIMIT_FSIZE, &was);
    CHECK(w.open(p, 100).empty());
    rlimit lim = was;
    lim.rlim_cur = 2 * sizeof(AfMtpTraceRec) + 1000;
    CHECK(setrlimit(RLIMIT_FSIZE, &lim) == 0);
    w.add(r.data(), 3);
    setrlimit(RLIMIT_FSIZE, &was);
    CHECK(!w.active() && w.records() == 2 && slurp(p).size() == 2 * sizeof(AfMtpTraceRec));
}

static uint64_t digest(const std::vector<uint16_t>& v) {
    uint64_t h = 14695981039346656037ull;
    for (uint16_t x : v) for (int b : {x & 255, x >> 8}) h = (h ^ static_cast<uint64_t>(b)) * 1099511628211ull;
    return h;
}

static void shard(const std::string& path, const std::string& header, const std::vector<std::pair<const void*, size_t>>& data) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr);
    if (!f) return;
    const uint64_t n = header.size();
    std::fwrite(&n, 8, 1, f);
    std::fwrite(header.data(), 1, header.size(), f);
    for (const auto& d : data) std::fwrite(d.first, 1, d.second, f);
    std::fclose(f);
}

// The fixture of tests/test_af_pca.py and tests/af/pca_rows.cu, which compare numpy and the CUDA kernels with the same digest
static void fq6_head(const std::string& dir) {
    constexpr int N = 256, K = 128, W = N / 16 * (K / 16) * 48;
    std::vector<uint32_t> s(W);
    for (uint32_t i = 0; i < W; ++i) s[i] = ((i + 17u) * 0x9E3779B9u) ^ (i << 11);
    std::vector<float> scale(N);
    for (int i = 0; i < N; ++i) scale[static_cast<size_t>(i)] = static_cast<float>(i % 13 + 1) / 1024.0f;
    const uint32_t signs[4] = {0xF011203Bu, 0x3B49532Au, 0x11233EDCu, 0xFEFF5512u};
    const std::string a = dir + "/model-00001.safetensors", b = dir + "/model-00002.safetensors";
    // Another tensor first, an odd offset, a decoy in the metadata, and the signs in another shard
    const std::string ha = "{\"__metadata__\":{\"note\":\"output.weight.streams\"},\"x\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]},"
                           "\"output.weight.streams\": {\"dtype\":\"U32\", \"shape\":[8, 16, 48], \"data_offsets\":[3, 24579]}}";
    const std::string hb = "{\"output.weight.s_row\":{\"dtype\":\"F32\",\"shape\":[256],\"data_offsets\":[0,1024]},"
                           "\"HEAD.in.lm_head.signs\":{\"dtype\":\"I32\",\"shape\":[4],\"data_offsets\":[1024,1040]}}";
    shard(a, ha, {{"abc", 3}, {s.data(), s.size() * 4}});
    shard(b, hb, {{scale.data(), 1024}, {signs, 16}});
    std::vector<uint16_t> w, r;
    int V = 0, D = 0;
    std::string from;
    const std::string why = af_load_output_head(dir, w, V, D, from);
    CHECK(why.empty());
    if (!why.empty()) std::printf("%s\n", why.c_str());
    CHECK(V == N && D == K && from.find("FQ6") != std::string::npos && digest(w) == 0x36966d325cee4c01ull);
    shard(b, hb.substr(0, hb.find(",\"HEAD")) + "}", {{scale.data(), 1024}});
    CHECK(af_load_output_head(dir, r, V, D, from).find("signs") != std::string::npos);
    shard(b, hb, {{scale.data(), 1024}});                            // offsets past the end of the file
    CHECK(af_load_output_head(dir, r, V, D, from).find("damaged") != std::string::npos);
    // The BF16 fallback returns the bytes of the file
    shard(a, "{\"output.weight\":{\"dtype\":\"BF16\",\"shape\":[256,128],\"data_offsets\":[0,65536]}}", {{w.data(), w.size() * 2}});
    CHECK(unlink(b.c_str()) == 0);
    CHECK(af_load_output_head(dir, r, V, D, from).empty() && r == w && V == N && D == K && from.find("BF16") == 0);
    CHECK(unlink(a.c_str()) == 0);
    CHECK(!af_load_output_head(dir, r, V, D, from).empty());
}

int main() {
    char tmp[] = "/tmp/af_mtpXXXXXX";
    const char* dir = mkdtemp(tmp);
    if (dir == nullptr) return 2;
    adapter_file(dir);
    trace_file(dir);
    fq6_head(dir);
    for (const char* n : {"/a.bin", "/t.bin"}) unlink((std::string(dir) + n).c_str());
    CHECK(rmdir(dir) == 0);
    std::printf(fails ? "af mtp adapter: %d failures\n" : "af mtp adapter: ok\n", fails);
    return fails ? 1 : 0;
}
