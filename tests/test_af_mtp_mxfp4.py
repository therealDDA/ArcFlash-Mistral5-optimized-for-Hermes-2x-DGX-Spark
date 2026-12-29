"""Host check of the unchanged CUDA block quantizer on synthetic BF16 MTP rows."""
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]

# Compile the device functions themselves without adding host branches to the
# CUDA translation unit. One warp processes one block. Supply its reduced
# maximum and visit odd lanes first so the paired nibble is available.
SHIM = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#define __device__
#define __global__
#define __forceinline__ inline
using __nv_bfloat16 = uint16_t;
uint32_t __float_as_uint(float v) { uint32_t u; memcpy(&u, &v, 4); return u; }
float __uint_as_float(uint32_t u) { float v; memcpy(&v, &u, 4); return v; }
float __bfloat162float(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }
struct Index { int x; } blockDim{32}, blockIdx{}, threadIdx{};
float maximum;
uint32_t neighbor;
float __shfl_xor_sync(unsigned, float, int) { return maximum; }
uint32_t __shfl_down_sync(unsigned, uint32_t code, int offset) {
    assert(offset == 1);
    if (threadIdx.x & 1) neighbor = code;
    return neighbor;
}
"""

CHECK = r"""
int main() {
    std::mt19937 rng(422);
    constexpr float levels[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    struct Matrix { const char* name; int n, k, bytes, shard; };
    int resident = 0, wave = 0, baseline = 0;
    for (Matrix m : {Matrix{"mtp_linear", 5632, 11264, 33701888, 2},
                     {"shared_w1", 3584, 5632, 10723328, 1},
                     {"shared_w2", 5632, 3584, 10723328, 1},
                     {"routed_down", 1536, 5632, 4595712, 2},
                     {"routed_up", 5632, 1536, 4595712, 2}}) {
        assert(m.n * (m.k / 2 + m.k / 32) == m.bytes);
        resident += m.bytes;
        wave += m.bytes / m.shard;
        baseline += m.n * m.k / m.shard * (m.k == 1536 || m.n == 1536 ? 64 : 33) / 32;
        constexpr int rows = 64;
        const int count = rows * m.k;
        std::vector<uint16_t> bf(count);
        std::vector<uint8_t> data(count / 2, 255), scales(count / 32, 255);
        // Zero block, exact signed levels at scale one, then approximately
        // normal samples with BF16 rounding and varying powers of two.
        for (int i = 32; i < count; ++i) {
            float x = 0;
            for (int j = 0; j < 12; ++j) x += float(rng() >> 16) / 65536.f - .5f;
            x = i < 64 ? levels[i % 8] * (i % 2 ? -1 : 1) : std::ldexp(x, (i / 32) % 9 - 10);
            uint32_t u = __float_as_uint(x);
            bf[i] = (u + 0x7fff + ((u >> 16) & 1)) >> 16;
        }
        for (int b = 0; b < count / 32; ++b) {
            maximum = 0;
            for (int i = 0; i < 32; ++i) maximum = std::max(maximum, fabsf(__bfloat162float(bf[32*b+i])));
            blockIdx.x = b;
            for (threadIdx.x = 31; threadIdx.x >= 0; --threadIdx.x)
                quantize_bf16_to_mxfp4_kernel(bf.data(), data.data(), scales.data(), rows, m.k);
        }
        assert(scales[0] == 0 && scales[1] == 127 && data[16] == 0x90 && data[19] == 0xf6);
        double error = 0, norm = 0;
        for (int i = 0; i < count; ++i) {
            const int q = (data[i / 2] >> (4 * (i % 2))) & 15;
            double x = __bfloat162float(bf[i]);
            double y = levels[q & 7] * (q & 8 ? -1 : 1) * ue8m0_to_float(scales[i / 32]);
            if (i < 64) { assert(x == y); continue; }
            norm += x*x;
            error += (x-y)*(x-y);
        }
        const double rel = sqrt(error / norm);
        printf("%s: %d bytes, rel L2 %.6f\n", m.name, m.bytes, rel);
        assert(rel < 0.15);
    }
    assert(resident == 64339968 && wave == 42893312 && baseline == 91643904);
}
"""


def test_mtp_mxfp4():
    src = (ROOT / "src/kernels/quant_gemm.cu").read_text()
    functions = []
    for name in ("ue8m0_to_float", "float_to_ue8m0_ceil", "quantize_fp4_e2m1", "quantize_bf16_to_mxfp4_kernel"):
        pos = src.index(" " + name + "(")
        functions.append(src[src.rindex("\n", 0, pos):src.index("\n}", pos) + 2])
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "mtp"
        subprocess.run([shutil.which("clang++") or "c++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", exe],
                       input=SHIM + "".join(functions) + CHECK, text=True, check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    test_mtp_mxfp4()
