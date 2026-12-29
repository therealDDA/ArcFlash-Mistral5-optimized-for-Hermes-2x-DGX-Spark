"""Synthetic FQ6 head, raw head and NCPCA001 compatibility tests. No model downloads."""
from pathlib import Path
import json
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import af_pca as pca  # noqa: E402
sys.path.pop(0)


def bf16(x):
    words = np.asarray(x, dtype="<f4").view("<u4")
    return ((words + 0x7FFF + ((words >> 16) & 1)) >> 16).astype("<u2")


def expand(x):
    return (x.astype("<u4") << 16).view("<f4")


def shard(path, tensors):
    meta = {}
    body = bytearray()
    for key, (typ, array) in tensors.items():
        start = len(body)
        body.extend(array.tobytes())
        meta[key] = dict(dtype=typ, shape=list(array.shape), data_offsets=[start, len(body)])
    header = json.dumps(meta).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + body)


def tile(words):
    """Independent reference using a single circular 512-bit coarse stream."""
    packed = int.from_bytes(np.asarray(words[:16], dtype=">u4").tobytes(), "big")
    mask = 0xFFFFFFFF
    out = np.zeros((16, 16), np.uint8)
    for row in range(16):
        for c in range(4):
            end = 8 * (row * 4 + c + 1)
            word = ((packed | packed << 512) >> (512 - end)) & mask
            q = 0
            for k in (pca.K0[c], pca.K1[c]):
                x = (k * word) & mask
                q += sum(((x >> (4 * n)) & 15) << ((n // 2) * 8) for n in range(8))
            fine = int(words[16 + row * 2 + c // 2])
            for i in range(4):
                out[row, c * 4 + i] = 3 * ((q >> (8 * i)) & 255) + 4 * ((fine >> (8 * i + 4 * (c % 2))) & 15)
    return out


def fixture_data():
    # Corresponding fixture in tests/af/pca_rows.cu. Use wraparound deliberately.
    i = np.arange(8 * 16 * 48, dtype=np.uint32)
    streams = ((i + 17) * np.uint32(0x9E3779B9) ^ (i << 11)).reshape(8, 16, 48)
    scales = ((np.arange(256, dtype=np.float32) % 13) + 1) / 1024
    signs = np.array([0xF011203B, 0x3B49532A, 0x11233EDC, 0xFEFF5512], dtype=np.uint32)
    return streams, scales, signs


def digest(b):
    out = 14695981039346656037
    for byte in b:
        out = ((out ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return f"{out:016x}"


class FQ6(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.streams, self.scale, self.sign = fixture_data()
        self.st = {pca.STREAMS: ("U32", self.streams)}
        self.aux = {pca.SCALES: ("F32", self.scale), pca.SIGNS: ("I32", self.sign)}
        self.write()

    def write(self):
        shard(self.root / "head.safetensors", self.st)
        shard(self.root / "other.safetensors", self.aux)

    def head(self, rows=128):
        return pca.OutputHead(self.root, rows)

    def test_words_and_rotations(self):
        rng = np.random.default_rng(77)
        for data in (self.streams[:3, :4], rng.integers(0, 1 << 32, (2, 5, 48), dtype=np.uint32)):
            ref = np.block([[tile(data[k, n]) for k in range(data.shape[0])] for n in range(data.shape[1])])
            np.testing.assert_array_equal(pca.decode_fq6(data), ref)
        got = np.vstack([x for _, x in self.head(193).blocks()])
        np.testing.assert_array_equal(got, next(self.head(4096).blocks())[1])
        # Signed rerank compares WHT(h*sign) with the original rotated rows.
        # The builder rounds to BF16 before and after the column transform.
        codes = pca.decode_fq6(self.streams).astype(np.float64)
        rotated = (codes - 120) * self.scale[:, None] * 0.0354977548122406
        h = rng.standard_normal(128)
        signs = np.array([(-1) ** ((int(self.sign[i // 32]) >> (i % 32)) & 1) for i in range(128)])
        hadamard = np.ones((1, 1))
        for _ in range(7):
            hadamard = np.kron(hadamard, np.array([[1, 1], [1, -1]]))
        ref = rotated @ (hadamard @ (h * signs)) / np.sqrt(128)
        error = np.linalg.norm(got @ h - ref) / np.linalg.norm(ref)
        self.assertLess(error, 0.005)
        self.assertEqual(digest(bf16(got).tobytes()), "36966d325cee4c01")
        print("FQ6 reference", digest(bf16(got).tobytes()), "rerank relative L2", error)

    def test_sidecar(self):
        raw = self.root / "raw"
        raw.mkdir()
        got = np.vstack([x for _, x in self.head().blocks()])
        shard(raw / "head.safetensors", {pca.RAW: ("BF16", bf16(got))})
        trace = self.root / "hidden"
        data = bf16(np.random.default_rng(19).standard_normal((143, 128)))
        trace.write_bytes(struct.pack("<8sii", b"NCHMTP01", 143, 128) + data.tobytes())
        raw_trace = self.root / "raw-hidden"
        raw_trace.write_bytes(data.tobytes())
        np.testing.assert_array_equal(pca.covariance(trace, 128), pca.covariance(raw_trace, 128))
        for i, extra in enumerate(([], ["--exact-gram"], ["--cov-traces", str(trace), "--cov-iters", "3"])):
            opts = ["--rank", "32", "--chunk-rows", "128", *extra]
            target = self.root / f"fq{i}.bin"
            args = pca.parser().parse_args(["--model-dir", str(self.root), "--out", str(target), *opts])
            pca.build(args)
            raw_path = self.root / f"raw{i}.bin"
            args.model_dir, args.out = raw, raw_path
            pca.build(args)
            buf = target.read_bytes()
            self.assertEqual(raw_path.read_bytes(), buf)
            with self.assertRaises(FileExistsError):
                pca.build(args)
            self.assertEqual(raw_path.read_bytes(), buf)
            self.assertEqual(struct.unpack("<8siii", buf[:20]), (b"NCPCA001", 256, 128, 32))
            self.assertEqual(len(buf), 20 + 32 * 128 * 2 + 256 * 32 + 4 * 256)
            v = expand(np.frombuffer(buf, "<u2", 32 * 128, 20)).reshape(32, 128)
            np.testing.assert_allclose(v @ v.T, np.eye(32), atol=0.003)
            q = np.frombuffer(buf, "u1", 256 * 32, 20 + 32 * 128 * 2)
            self.assertFalse(((q & 127) == 127).any())
            scales = np.frombuffer(buf, "<f4", 256, len(buf) - 4 * 256)
            self.assertTrue(np.isfinite(scales).all() and (scales > 0).all())
            # Check the unchanged official builder with an equivalent BF16 matrix.
            legacy = self.root / f"legacy{i}.bin"
            subprocess.run([sys.executable, "-IB", str(ROOT / "scripts/build_pca_head.py"),
                            "--model-dir", str(raw), "--out", str(legacy), *opts],
                           check=True, timeout=90, stdout=subprocess.PIPE)
            v0 = expand(np.frombuffer(legacy.read_bytes(), "<u2", 32 * 128, 20)).reshape(32, 128)
            # Eigenvectors can flip signs without changing the projection.
            np.testing.assert_allclose(v.T @ v, v0.T @ v0, atol=0.003)

    def test_guards(self):
        with self.assertRaises(ValueError):
            self.head(127)
        for field, invalid in ((pca.SCALES, ("BF16", self.scale)),
                               (pca.SCALES, ("F32", np.zeros(240, np.float32))),
                               (pca.SCALES, ("F32", self.scale * np.nan)),
                               (pca.SIGNS, ("I32", self.sign[:2])),
                               (pca.ROT_OUT, ("U32", self.sign)),
                               (pca.STREAMS, self.st[pca.STREAMS])):
            saved = self.aux.copy()
            self.aux[field] = invalid
            self.write()
            with self.assertRaises(ValueError):
                self.head()
            self.aux = saved
        for invalid in (("F32", self.streams), ("U32", self.streams[:, :, :40]), ("U32", self.streams[:, :15])):
            self.st[pca.STREAMS] = invalid
            self.write()
            with self.assertRaises(ValueError):
                self.head()
        self.st[pca.STREAMS] = ("U32", self.streams)
        self.aux.pop(pca.SIGNS)
        self.write()
        with self.assertRaisesRegex(ValueError, "signs"):
            self.head()
        path = self.root / "head.safetensors"
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "offsets"):
            self.head()
        for raw in (b"", b"\xff" * 8, b"NCHMTP01" + b"\0" * 8, b"NCHMTP01" + struct.pack("<ii", 32, 128)):
            path.write_bytes(raw)
            with self.assertRaises(ValueError):
                pca.covariance(path, 128)


if __name__ == "__main__":
    unittest.main()
