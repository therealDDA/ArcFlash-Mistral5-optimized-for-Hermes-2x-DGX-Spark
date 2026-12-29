#pragma once
// The MTP hidden adapter: a small correction of the drafter's hidden state in front of the draft LM head.
//
//   u = A h + C anchor + b[d]            R values,  h      = hidden state of MTP depth d
//   z = SiLU(u)                                     anchor = trunk hidden state of the last committed token
//   h_hat = alpha[d] h + beta[d] + g[d] (B z)       D values, read by the draft head only
//
// This header is the one description of the file format NCMTPA01 and of the training record. scripts/train_mtp_adapter.cu writes the
// first and reads the second, src/weight_loader.cpp and src/af/mtp_adapter.cu do the opposite. Host only, no CUDA.
//
// NCMTPA01, little-endian: char magic[8]; int32 dim, rank, depths, zero; then
//   A [R,D] bf16, C [R,D] bf16, B [D,R] bf16, b [depths,R] f32, alpha [depths,D] bf16, beta [depths,D] bf16, g [depths,D] bf16

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace nc {

constexpr int AF_MTP_DIM      = 5632;   // of the training record. The adapter file names its own
constexpr int AF_MTP_MAX_RANK = 256;
constexpr int AF_MTP_MAX_DEPTHS = 8;

// One verified draft position. A trace file is nothing but these records.
struct AfMtpTraceRec {
    uint16_t depth;                 // MTP depth that drafted the token, 0 to 4
    uint16_t accepted;              // 1 if the verifier kept it
    float    temp;                  // temperature of the request, 0 = greedy
    uint16_t h_anc[AF_MTP_DIM];     // BF16: trunk hidden state the draft started from
    uint16_t h_mtp[AF_MTP_DIM];     // BF16: hidden state of the drafter, input of the draft head
    uint16_t h_trk[AF_MTP_DIM];     // BF16: hidden state of the trunk for the same position, input of the LM head
};
static_assert(sizeof(AfMtpTraceRec) == 8 + 3 * AF_MTP_DIM * 2 && offsetof(AfMtpTraceRec, h_anc) == 8 &&
              offsetof(AfMtpTraceRec, h_mtp) == 8 + AF_MTP_DIM * 2 && offsetof(AfMtpTraceRec, h_trk) == 8 + AF_MTP_DIM * 4,
              "the trainer reads these bytes");

struct AfMtpAdapterHeader {
    char    magic[8];
    int32_t dim, rank, depths, zero;
};
static_assert(sizeof(AfMtpAdapterHeader) == 24, "NCMTPA01");

// Byte offsets inside the payload, the part behind the header. All are multiples of 16 for a rank and a dimension that are multiples of 8.
struct AfMtpAdapterLayout {
    size_t A = 0, C = 0, B = 0, b = 0, alpha = 0, beta = 0, g = 0, bytes = 0;
    AfMtpAdapterLayout() = default;
    AfMtpAdapterLayout(int dim, int rank, int depths) {
        const size_t m = static_cast<size_t>(rank) * static_cast<size_t>(dim) * 2, v = static_cast<size_t>(depths) * static_cast<size_t>(dim) * 2;
        C = m;
        B = 2 * m;
        b = 3 * m;
        alpha = b + static_cast<size_t>(depths) * static_cast<size_t>(rank) * sizeof(float);
        beta = alpha + v;
        g = beta + v;
        bytes = g + v;
    }
};

inline bool af_mtp_shape_ok(int dim, int rank, int depths) {
    return dim >= 8 && dim <= 65536 && dim % 8 == 0 && rank >= 8 && rank <= AF_MTP_MAX_RANK && rank % 8 == 0 && depths >= 1 && depths <= AF_MTP_MAX_DEPTHS;
}

struct AfMtpAdapter {
    int dim = 0, rank = 0, depths = 0;
    std::vector<uint8_t> payload;
    AfMtpAdapterLayout at() const { return {dim, rank, depths}; }
    const uint16_t* u16(size_t off) const { return reinterpret_cast<const uint16_t*>(payload.data() + off); }
    const float*    f32(size_t off) const { return reinterpret_cast<const float*>(payload.data() + off); }
    uint16_t*       u16(size_t off) { return reinterpret_cast<uint16_t*>(payload.data() + off); }
    float*          f32(size_t off) { return reinterpret_cast<float*>(payload.data() + off); }
};

inline float af_bf16_to_f32(uint16_t v) {
    const uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t af_f32_to_bf16(float f) {   // round to nearest, ties to even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// h_hat equals h: B = 0, alpha = 1, beta = 0, g = 1. This is where training starts (it draws A and C at random).
inline AfMtpAdapter af_mtp_identity(int dim, int rank, int depths) {
    AfMtpAdapter a;
    a.dim = dim;
    a.rank = rank;
    a.depths = depths;
    const AfMtpAdapterLayout l = a.at();
    a.payload.assign(l.bytes, 0);
    for (size_t i = 0; i < static_cast<size_t>(depths) * static_cast<size_t>(dim); ++i) a.u16(l.alpha)[i] = a.u16(l.g)[i] = 0x3f80;
    return a;
}

// "" or what is wrong with the file. want_dim = 0 accepts every dimension.
inline std::string af_mtp_adapter_read(const std::string& path, int want_dim, AfMtpAdapter& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return "cannot open " + path;
    AfMtpAdapterHeader h{};
    std::string why;
    if (std::fread(&h, sizeof(h), 1, f) != 1 || std::memcmp(h.magic, "NCMTPA01", 8) != 0) why = "is not an NCMTPA01 file";
    else if (h.zero != 0 || !af_mtp_shape_ok(h.dim, h.rank, h.depths)) why = "has a shape the engine does not know";
    else if (want_dim > 0 && h.dim != want_dim) why = "is for hidden size " + std::to_string(h.dim) + ", the model has " + std::to_string(want_dim);
    if (why.empty()) {
        out.dim = h.dim;
        out.rank = h.rank;
        out.depths = h.depths;
        const AfMtpAdapterLayout l = out.at();
        out.payload.resize(l.bytes);
        if (std::fread(out.payload.data(), 1, l.bytes, f) != l.bytes) why = "is too short";
        else if (std::fgetc(f) != EOF) why = "is too long";
        bool finite = true;
        if (why.empty()) {
            for (size_t i = 0; i < l.bytes / 2; ++i) {
                if (i * 2 >= l.b && i * 2 < l.alpha) continue;
                finite = finite && (out.u16(0)[i] & 0x7f80u) != 0x7f80u;
            }
            for (size_t i = 0; i < (l.alpha - l.b) / 4; ++i) finite = finite && std::isfinite(out.f32(l.b)[i]);
        }
        if (!finite) why = "holds values that are not finite";
    }
    std::fclose(f);
    if (!why.empty()) out = AfMtpAdapter{};
    return why.empty() ? why : path + " " + why;
}

// "" or why it failed. Writes next to the target and renames, so that a reader never sees half a file.
inline std::string af_mtp_adapter_write(const std::string& path, const AfMtpAdapter& a) {
    if (!af_mtp_shape_ok(a.dim, a.rank, a.depths) || a.payload.size() != a.at().bytes) return "the adapter has an invalid shape";
    const std::string part = path + ".part";
    std::FILE* f = std::fopen(part.c_str(), "wb");
    if (f == nullptr) return "cannot create " + part;
    AfMtpAdapterHeader h{{'N', 'C', 'M', 'T', 'P', 'A', '0', '1'}, a.dim, a.rank, a.depths, 0};
    bool ok = std::fwrite(&h, sizeof(h), 1, f) == 1 && std::fwrite(a.payload.data(), 1, a.payload.size(), f) == a.payload.size();
    ok = std::fclose(f) == 0 && ok;
    if (!ok || std::rename(part.c_str(), path.c_str()) != 0) {
        std::remove(part.c_str());
        return "cannot write " + path;
    }
    return "";
}

// The arithmetic of the kernels in src/af/mtp_adapter.cu for one row. The order of the additions differs, so results agree to rounding.
inline void af_mtp_adapter_apply(const AfMtpAdapter& a, int depth, const uint16_t* h, const uint16_t* anchor, uint16_t* h_hat) {
    const AfMtpAdapterLayout l = a.at();
    const int d = depth < 0 ? 0 : (depth >= a.depths ? a.depths - 1 : depth);
    const size_t D = static_cast<size_t>(a.dim), R = static_cast<size_t>(a.rank), row = static_cast<size_t>(d) * D;
    std::vector<float> z(R);
    for (size_t r = 0; r < R; ++r) {
        double u = a.f32(l.b)[static_cast<size_t>(d) * R + r];
        for (size_t j = 0; j < D; ++j) {
            u += static_cast<double>(af_bf16_to_f32(a.u16(l.A)[r * D + j])) * af_bf16_to_f32(h[j]);
            u += static_cast<double>(af_bf16_to_f32(a.u16(l.C)[r * D + j])) * af_bf16_to_f32(anchor[j]);
        }
        z[r] = static_cast<float>(u / (1.0 + std::exp(-u)));
    }
    for (size_t j = 0; j < D; ++j) {
        double s = 0;
        for (size_t r = 0; r < R; ++r) s += static_cast<double>(af_bf16_to_f32(a.u16(l.B)[j * R + r])) * z[r];
        h_hat[j] = af_f32_to_bf16(static_cast<float>(static_cast<double>(af_bf16_to_f32(a.u16(l.alpha)[row + j])) * af_bf16_to_f32(h[j]) +
                                                     af_bf16_to_f32(a.u16(l.beta)[row + j]) + af_bf16_to_f32(a.u16(l.g)[row + j]) * s));
    }
}

} // namespace nc
