#!/usr/bin/env python3
"""Build an NCPCA001 draft head from a FITQ 2.0 FQ6 or raw BF16 output head.

  python3 -IB tools/af_pca.py --model-dir MODEL --out NEW.bin [--rank 256]

This offline command is opt-in. It does not change the engine, the checkpoint
or the sidecar selected by a launcher. It streams vocabulary blocks and never
needs an intermediate BF16 checkpoint. The FQ6 reconstruction follows
hackenschere's NemoChonk-Engine #63 and fitq_decode_optc_raw<3>. The three
projection methods and file layout follow scripts/build_pca_head.py.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np

# Use the shipped BF16 and E4M3 encoding functions. The model directory is
# data only. In particular it is never an import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_pca_head import bf16_bytes_to_f32, f32_to_bf16_u16, f32_to_fp8_e4m3_rows  # noqa: E402
sys.path.pop(0)

STREAMS = "output.weight.streams"
SCALES = "output.weight.s_row"
SIGNS = "HEAD.in.lm_head.signs"
ROT_OUT = "output.weight.out_signs"
RAW = "output.weight"
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
UNIT = np.float32(0.03549775481224060)
INV_SQRT_128 = np.float32(0.08838834764831844)


def _read(f, size):
    data = f.read(size)
    if len(data) != size:
        raise ValueError(f"{f.name}: short read, wanted {size} bytes, got {len(data)}")
    return data


@dataclass(frozen=True)
class Tensor:
    path: Path
    start: int
    size: int
    shape: tuple[int, ...]
    dtype: str

    def check(self, name, types, items, unit=4):
        if self.dtype not in types or math.prod(self.shape) != items or self.size != items * unit:
            raise ValueError(f"{name}: expected {items} {types} values, found {self.dtype} {self.shape}, {self.size} bytes")

    def values(self, dtype):
        with self.path.open("rb") as f:
            f.seek(self.start)
            return np.frombuffer(_read(f, self.size), dtype=dtype)


def _distinct(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate header key {k}")
        d[k] = v
    return d


def head_tensors(root):
    """Read just the metadata needed for the head, including cross-shard signs."""
    found = {}
    for path in sorted(Path(root).glob("*.safetensors")):
        with path.open("rb") as f:
            length = os.fstat(f.fileno()).st_size
            size, = struct.unpack("<Q", _read(f, 8))
            if size > min(length - 8, 100_000_000):
                raise ValueError(f"{path}: invalid header length {size}")
            meta = json.loads(_read(f, size), object_pairs_hook=_distinct)
            if not isinstance(meta, dict):
                raise ValueError(f"{path}: expected a safetensors header")
        for key in (STREAMS, SCALES, SIGNS, ROT_OUT, RAW):
            if key not in meta:
                continue
            if key in found:
                raise ValueError(f"duplicate {key} in {path} and {found[key].path}")
            t = meta[key]
            try:
                lo, hi = t["data_offsets"]
                shape = tuple(t["shape"])
                dtype = t["dtype"]
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}: invalid {key} metadata") from exc
            if (not shape or any(type(n) is not int or n < 1 for n in shape)
                    or type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= length - 8 - size):
                raise ValueError(f"{path}: invalid {key} shape or offsets")
            found[key] = Tensor(path, 8 + size + lo, hi - lo, shape, dtype)
    return found


def decode_fq6(streams):
    """Unpack [K/16, N/16, 48] words into [N, K] bytes in engine order."""
    if streams.ndim != 3 or streams.shape[2] != 48 or streams.dtype != np.uint32:
        raise ValueError("expected 48 uint32 words per FQ6 tile")
    kt, nt, _ = streams.shape
    tiles = streams.transpose(1, 0, 2)
    raw = np.empty((nt, 16, kt, 16), dtype=np.uint8)
    nibble = np.uint32(0x0F0F0F0F)

    def swar(x, k):
        a = x * np.uint32(k)
        return a + ((a >> 4) & nibble) * np.uint32(0xFFFFFFF1)

    # FQ6 wraps the previous coarse word at the tile boundary. Arithmetic
    # above and below intentionally wraps at 32 bits, exactly as in CUDA.
    for row in range(16):
        prev, cur = tiles[..., (row - 1) % 16], tiles[..., row]
        for c in range(4):
            shift = 8 * (c + 1)
            x = cur if shift == 32 else (prev << shift) | (cur >> (32 - shift))
            coarse = swar(x, K0[c]) + swar(x, K1[c])
            fine = (tiles[..., 16 + 2 * row + c // 2] >> ((c % 2) * 4)) & nibble
            q = np.ascontiguousarray(3 * coarse + (fine << 2), dtype="<u4")
            raw[:, row, :, c * 4:c * 4 + 4] = q.view(np.uint8).reshape(nt, kt, 4)
    return raw.reshape(nt * 16, kt * 16)


def _round_bf16(x):
    return (f32_to_bf16_u16(x).astype(np.uint32) << 16).view(np.float32)


def reconstruct(streams, scales, signs):
    # fitq_dequant_rows_to_bf16_kernel stores BF16 before unrotating.
    x = _round_bf16((decode_fq6(streams).astype(np.float32) - 120) * scales[:, None])
    for stride in (1, 2, 4, 8, 16, 32, 64):
        v = x.reshape(-1, 2, stride)
        a, b = v[:, 0], v[:, 1]
        diff = a - b
        a += b
        b[:] = diff
    x *= INV_SQRT_128
    x *= signs
    return _round_bf16(x)


class OutputHead:
    def __init__(self, root, chunk_rows):
        if chunk_rows <= 0:
            raise ValueError("--chunk-rows must be positive")
        if sys.byteorder != "little":
            raise ValueError("the engine sidecar uses little-endian data")
        tensors = head_tensors(root)
        self.packed = STREAMS in tensors
        if not self.packed:
            if RAW not in tensors or len(tensors[RAW].shape) != 2:
                raise ValueError(f"missing {STREAMS} or a two-dimensional {RAW}")
            self.tensor = tensors[RAW]
            self.vocab, self.dim = self.tensor.shape
            self.tensor.check(RAW, ("BF16",), self.vocab * self.dim, 2)
            self.rows = chunk_rows
            return
        if ROT_OUT in tensors:
            raise ValueError(f"{ROT_OUT} is incompatible with the unrotated PCA reranker")
        for key in (SCALES, SIGNS):
            if key not in tensors:
                raise ValueError(f"missing {key} for FQ6")
        self.tensor = tensors[STREAMS]
        if len(self.tensor.shape) != 3 or self.tensor.shape[2] != 48:
            raise ValueError(f"{STREAMS} must have shape [D/16, V/16, 48]")
        kt, nt, _ = self.tensor.shape
        self.vocab, self.dim = nt * 16, kt * 16
        if self.vocab % 128 or self.dim % 128 or chunk_rows < 128:
            raise ValueError("FQ6 needs dimensions divisible by 128 and --chunk-rows >= 128")
        self.rows = min(chunk_rows, 2048) // 128 * 128
        self.tensor.check(STREAMS, ("U32", "I32"), kt * nt * 48)
        tensors[SCALES].check(SCALES, ("F32",), self.vocab)
        tensors[SIGNS].check(SIGNS, ("U32", "I32"), self.dim // 32)
        self.scales = tensors[SCALES].values("<f4") * UNIT
        if not np.isfinite(self.scales).all():
            raise ValueError("nonfinite FQ6 row scale")
        bits = np.unpackbits(tensors[SIGNS].values("u1"), bitorder="little")
        self.signs = 1 - 2 * bits.astype(np.float32)

    def blocks(self):
        with self.tensor.path.open("rb") as f:
            f.seek(self.tensor.start)
            for offset in range(0, self.vocab, self.rows):
                n = min(self.rows, self.vocab - offset)
                if self.packed:
                    words = np.empty((self.dim // 16, n // 16, 48), dtype="<u4")
                    for k, stripe in enumerate(words):
                        f.seek(self.tensor.start + (k * self.vocab + offset) * 12)
                        stripe[:] = np.frombuffer(_read(f, stripe.nbytes), dtype="<u4").reshape(-1, 48)
                    x = reconstruct(words, self.scales[offset:offset+n], self.signs)
                else:
                    x = bf16_bytes_to_f32(_read(f, n * self.dim * 2), (n, self.dim))
                if not np.isfinite(x).all():
                    raise ValueError(f"nonfinite output head near row {offset}")
                yield offset, x


def covariance(path, dim):
    gram = np.zeros((dim, dim), dtype=np.float64)
    with Path(path).open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        if _read(f, 8) == b"NCHMTP01":
            n, d = struct.unpack("<ii", _read(f, 8))
            if d != dim or n <= 0 or 16 + n * d * 2 != size:
                raise ValueError("bad NCHMTP01 shape or size")
        else:
            f.seek(0)
            n, tail = divmod(size, 2 * dim)
            if tail or not n:
                raise ValueError("invalid raw BF16 trace size")
        for offset in range(0, n, 4096):
            m = min(n - offset, 4096)
            x = bf16_bytes_to_f32(_read(f, m * dim * 2), (m, dim))
            gram += x.T @ x
    total = np.trace(gram)
    if not (total > 0 and math.isfinite(total)):
        raise ValueError("covariance requires finite, nonzero traces")
    return (gram + gram.T) * (0.5 * dim / total)


def fit(head, args):
    """Return the right basis, projection for the vocabulary rows and optional mean."""
    dim, rank = head.dim, args.rank
    rng = np.random.default_rng(12345)
    if not (args.exact_gram or args.cov_traces):
        width = min(dim, rank + args.oversample)
        basis = rng.standard_normal((dim, width), dtype=np.float32)
        for _ in range(2):
            y = np.zeros_like(basis, dtype=np.float64)
            for _, w in head.blocks():
                y += w.T @ (w @ basis)
            basis, _ = np.linalg.qr(y.astype(np.float32))
        gram = np.zeros((width, width), dtype=np.float64)
        for _, w in head.blocks():
            z = w @ basis
            gram += z.T @ z
        _, eig = np.linalg.eigh(gram)
        v = (basis @ eig[:, ::-1][:, :rank]).T.astype(np.float32)
        return v, v.T.copy(), None

    gram = np.zeros((dim, dim), dtype=np.float64)
    mu = np.zeros(dim, dtype=np.float64)
    for _, w in head.blocks():
        mu += w.sum(axis=0, dtype=np.float64)
        gram += w.T @ w
    mu /= head.vocab
    gram -= head.vocab * np.outer(mu, mu)
    if not args.cov_traces:
        _, eig = np.linalg.eigh(gram)
        v = eig[:, ::-1][:, :rank].T.astype(np.float32)
        return v, v.T.copy(), mu.astype(np.float32)

    total = np.trace(gram)
    if not (total > 0 and math.isfinite(total)):
        raise ValueError("covariance needs a nonconstant output head")
    gram = (gram + gram.T) * (0.5 / total)
    sigma = covariance(args.cov_traces, dim)
    sigma.flat[::dim + 1] += args.cov_lambda
    width = min(dim, rank + args.cov_oversample)
    x, _ = np.linalg.qr(rng.standard_normal((dim, width)))
    for _ in range(args.cov_iters):
        x, _ = np.linalg.qr(gram @ (sigma @ x))
    y = sigma @ x
    a, b = y.T @ gram @ y, x.T @ y
    lower = np.linalg.cholesky((b + b.T) * 0.5)
    z = np.linalg.solve(lower, (a + a.T) * 0.5)
    z = np.linalg.solve(lower, z.T).T
    _, eig = np.linalg.eigh((z + z.T) * 0.5)
    axes, _ = np.linalg.qr(x @ np.linalg.solve(lower.T, eig[:, ::-1][:, :rank]))
    y = sigma @ axes
    proj = np.linalg.solve((axes.T @ y).T, y.T).T
    return axes.T.astype(np.float32), proj.astype(np.float32), mu.astype(np.float32)


def build(args):
    head = OutputHead(args.model_dir, args.chunk_rows)
    if not 1 <= args.rank <= min(head.vocab, head.dim, 256):
        raise ValueError("rank must be in 1..min(V,D,256)")
    if min(args.oversample, args.cov_oversample, args.cov_iters) < 0:
        raise ValueError("iteration and oversample counts must be nonnegative")
    if not math.isfinite(args.cov_lambda) or args.cov_lambda < 0:
        raise ValueError("covariance shrinkage must be finite and nonnegative")
    out = Path(args.out)
    if os.path.lexists(out):
        raise FileExistsError(f"choose a new output path, {out} exists")
    print(f"{'FQ6' if head.packed else 'BF16'} {head.vocab} x {head.dim}, rank {args.rank}, block {head.rows}", flush=True)
    v, projection, mu = fit(head, args)
    if not np.isfinite(v).all() or not np.isfinite(projection).all():
        raise ValueError("nonfinite PCA basis or projection")
    bias = None if mu is None else mu @ projection
    scales = np.empty(head.vocab, dtype="<f4")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish the complete sidecar at once, without clobbering an existing file.
    with tempfile.NamedTemporaryFile(dir=out.parent, prefix=".af-pca-") as f:
        f.write(struct.pack("<8siii", b"NCPCA001", head.vocab, head.dim, args.rank))
        f.write(f32_to_bf16_u16(v).tobytes())
        for offset, w in head.blocks():
            u = w @ projection
            if bias is not None:
                u -= bias
            if not np.isfinite(u).all():
                raise ValueError("nonfinite projected rows")
            q, scale = f32_to_fp8_e4m3_rows(u)
            f.write(q.tobytes())
            scales[offset:offset + len(w)] = scale
        f.write(scales.tobytes())
        f.flush()
        size = 20 + args.rank * (2 * head.dim + head.vocab) + head.vocab * 4
        if f.tell() != size:
            raise ValueError("unexpected sidecar length")
        os.link(f.name, out)
    print(f"Wrote {out} ({size} bytes)")


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="new NCPCA001 file")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--chunk-rows", type=int, default=2048, help="FQ6 uses blocks of 128 to 2048 rows")
    ap.add_argument("--oversample", type=int, default=16)
    ap.add_argument("--exact-gram", action="store_true", help="center the vocabulary and solve the full Gram matrix")
    ap.add_argument("--cov-traces", type=Path, help="NCHMTP01 or raw BF16 hidden rows for weighted PCA")
    ap.add_argument("--cov-lambda", type=float, default=1.0)
    ap.add_argument("--cov-iters", type=int, default=8)
    ap.add_argument("--cov-oversample", type=int, default=44)
    return ap


if __name__ == "__main__":
    args_parser = parser()
    try:
        build(args_parser.parse_args())
    except (OSError, ValueError, np.linalg.LinAlgError) as exc:
        args_parser.error(str(exc))
