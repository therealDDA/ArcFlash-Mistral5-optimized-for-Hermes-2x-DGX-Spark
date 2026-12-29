// Standalone: clang++ -O2 -std=c++17 -Iinclude tests/test_af_fq3p5.cpp -o build/test_af_fq3p5
#include "af_fq3p5_dispatch.h"
#include "af_fq3p5.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>

namespace {
using namespace nc;
constexpr int n = 128;
constexpr float unit5 = 0.033017490059137344f;
constexpr uint32_t mul0[] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t mul1[] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

// Scalar reference, including windows straddling word and tile boundaries.
uint32_t window(const uint32_t* tile, int t, int bits) {
    uint32_t x = 0;
    for (int j = 0; j < 4 * bits; ++j) {
        int pos = ((t + 61) * bits + j) % (64 * bits);
        x = x * 2 + ((tile[pos / 32] >> (31 - pos % 32)) & 1);
    }
    return x;
}

int coarse(uint32_t x, int c, int j, bool five) {
    uint32_t a = (x * mul0[c]) >> (8 * j);
    return int(a & 15) + int((a >> 4) & 15) + (five ? int(((x * mul1[c]) >> (8 * j)) & 15) : 0);
}

void rotate(float* a, int stride) {
    for (int h = 1; h < n; h *= 2) for (int i = 0; i < n; ++i) if (!(i & h)) {
        float& x = a[i * stride];
        float& y = a[(i + h) * stride];
        float u = x;
        x += y;
        y = u - y;
    }
    for (int i = 0; i < n; ++i) a[i * stride] /= std::sqrt(float(n));
}

// Build an actual 40-word FQ5 fixture from Gaussian WHT coefficients.
// Choose coarse bytes greedily, then close the ring and repack all fine bits.
void make_fq5(const float* a, uint32_t* tile, uint32_t* expected) {
    auto loss4 = [&](int t, uint32_t state) {
        float loss = 0;
        for (int j = 0; j < 4; ++j) {
            int base = 4 * coarse(state, t % 4, j, true);
            float x = a[(t / 4) * n + (t % 4) * 4 + j] / unit5 + 114.5f;
            int f = std::clamp(int(std::round((x - base) / 7)), 0, 7);
            float e = x - (base + 7 * f);
            loss += e * e;
        }
        return loss;
    };
    uint32_t state = 0;
    for (int t = 0; t < 64; ++t) {
        float best = 1e30f;
        int symbol = 0;
        for (int k = 0; k < 256; ++k) {
            float loss = loss4(t, (state << 8) | k);
            if (loss < best) { best = loss; symbol = k; }
        }
        state = (state << 8) | symbol;
        tile[t / 4] |= uint32_t(symbol) << (24 - 8 * (t % 4));
    }
    // Refine the six symbols at the join. Each changes four quartets.
    for (int t : {63, 0, 62, 1, 61, 2}) {
        float best = 1e30f;
        uint32_t symbol = 0;
        int shift = 24 - 8 * (t % 4);
        uint32_t keep = tile[t / 4] & ~(255u << shift);
        for (uint32_t k = 0; k < 256; ++k) {
            tile[t / 4] = keep | (k << shift);
            float loss = 0;
            for (int j = t; j < t + 4; ++j) loss += loss4(j % 64, window(tile, j, 8));
            if (loss < best) { best = loss; symbol = k; }
        }
        tile[t / 4] = keep | (symbol << shift);
    }
    for (int t = 0; t < 64; ++t) for (int j = 0; j < 4; ++j) {
        int base = 4 * coarse(window(tile, t, 8), t % 4, j, true);
        float x = a[(t / 4) * n + (t % 4) * 4 + j] / unit5 + 114.5f;
        int f = std::clamp(int(std::round((x - base) / 7)), 0, 7);
        expected[t] |= uint32_t(base + 7 * f) << (8 * j);
        // Three bit positions per quartet in the 24-bit fine plane.
        constexpr int pos[8][3] = {{0,1,2},{3,4,5},{8,9,10},{11,12,13},{16,17,18},{19,20,21},{6,7,14},{15,22,23}};
        for (int bit = 0; bit < 3; ++bit) {
            int b = pos[t % 8][bit];
            tile[16 + 3 * (t / 8) + b / 8] |= uint32_t((f >> bit) & 1) << (8 * j + b % 8);
        }
    }
}
} // namespace

int main() {
    assert(!af_fq3p5_decode(2, 1));
    {
        AfDecodeDispatch active(true);
        for (int m = 0; m <= 64; ++m) {
            assert(af_fq3p5_decode(2, m) == (m >= 1 && m <= 32));
            assert(!af_fq3p5_decode(1, m) && !af_fq3p5_decode(4, m));
        }
    }
    assert(!af_fq3p5_decode(2, 32));
    std::mt19937 rng(42);
    std::normal_distribution<float> gaussian;
    double energy = 0, error = 0, source_error = 0, gaussian_energy = 0;
    for (int trial = 0; trial < 8; ++trial) {
        float a[n * n], x[n * n], y[n * n];
        int xy[n] = {}, yy[n] = {};
        for (float& v : a) v = gaussian(rng);
        for (int i = 0; i < n; ++i) rotate(a + n * i, 1);
        for (int i = 0; i < n; ++i) rotate(a + i, n);
        for (int r = 0; r < n; r += 16) for (int k = 0; k < n; k += 16) {
            uint32_t src[40] = {}, dst[28], expected[64] = {};
            make_fq5(a + r * n + k, src, expected);
            fq3p5::Tile tile;
            for (int t = 0; t < 64; ++t) {
                tile.raw[t] = fq3p5::source(src, t);
                assert(tile.raw[t] == expected[t]);
            }
            fq3p5::search(tile, 0);
            for (int w = 0; w < 28; ++w) dst[w] = fq3p5::pack(tile, w);
            for (int t = 0; t < 64; ++t) {
                const int row = r + t / 4;
                const uint32_t raw = fq3p5::decode(dst, t);
                fq3p5::moments(expected[t], raw, xy[row], yy[row]);
                const uint32_t state = window(dst, t, 6);
                assert((state & 63) == tile.symbol[t]);
                for (int j = 0; j < 4; ++j) {
                    int q = coarse(state, t % 4, j, false) + 4 * ((dst[12 + t / 4] >> (8 * j + 2 * (t % 4))) & 3);
                    assert(q == int((raw >> (8 * j)) & 255));
                    int i = row * n + k + 4 * (t % 4) + j;
                    x[i] = (int((expected[t] >> (8 * j)) & 255) - 114.5f) * unit5;
                    y[i] = float(q - 21);
                }
            }
        }
        for (int i = 0; i < n * n; ++i) {
            float scale = fq3p5::fitted(unit5, xy[i / n], yy[i / n]);
            energy += x[i] * x[i];
            gaussian_energy += a[i] * a[i];
            error += std::pow(x[i] - scale * y[i], 2);
            source_error += std::pow(a[i] - x[i], 2);
        }
    }
    std::printf("131072 WHT coefficients, FQ5 fixture rel L2 %.6f, FQ5 -> FQ3P5 rel L2 %.6f, SNR %.3f dB\n",
                std::sqrt(source_error / gaussian_energy), std::sqrt(error / energy), 10 * std::log10(energy / error));
    return error / energy < 0.13 * 0.13 ? 0 : 1;
}
