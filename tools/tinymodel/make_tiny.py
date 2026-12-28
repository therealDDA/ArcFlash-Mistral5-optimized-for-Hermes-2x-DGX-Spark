#!/usr/bin/env python3
"""Writes a small synthetic Flash checkpoint in the format src/weight_loader.cpp reads for FITQ2.

  make_tiny.py --out DIR [--preset small] [--seed 1] [--vocab 4096] [--experts 16] ...

What is real: tensor names, dtypes, shapes (apart from block count, experts, vocabulary, expert and dense widths), the FITQ2
tile format, the MTP layer in BF16 / MXFP4 and the PCA-256 sidecar. What is synthetic: the values. All large tensors are
random codes. They alias two random blobs at different offsets (the loader follows data_offsets, which may overlap), so a
model whose tensors add up to several GB takes about 250 MB on disk. Every tensor has its own row scales and rotation signs.

The weights are scaled so that every linear layer keeps unit variance, and the token embedding carries the direction of one
"next token" row of the LM head. The model therefore predicts next[t] with a probability well below 1, the MTP layer mostly
agrees with the trunk, and greedy, sampled and speculative decoding all have something to decide.
"""
import argparse, json, os, struct, sys
import numpy as np

D, L = 5632, 1536
UNIT = {28: 0.14546477794647217, 40: 0.033017490059137344, 48: 0.03549775481224060}
PRESETS = {
    # pattern (M GDP, * sparse MQA, - dense FFN, E MoE; a mixer followed by a mixer has no FFN), routed expert width per MoE block, dense width
    "small":  ("M-M*EMEM-", [1920, 1792], 5632),
    "medium": ("M-M*EMEMEM*EMEM-", [1920, 7168, 1792, 3328, 1792], 5632),
    "wide":   ("M-M*EMEM-", [7168, 7168], 22528),
}


def bf16(a):
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((u + ((u >> 16) & 1) + 0x7FFF) >> 16).astype(np.uint16)


def e4m3_rows(m):
    """Row scaled FP8 E4M3 as scripts/build_pca_head.py writes it: value = scale * decode(byte)."""
    grid = np.array([(1 + f / 8) * 2.0 ** (e - 7) if e else f / 8 * 2.0 ** -6 for e in range(16) for f in range(8)][:127], np.float32)
    scale = np.maximum(np.abs(m).max(1, keepdims=True) / 448.0, 1e-12).astype(np.float32)
    x = np.abs(m / scale)
    i = np.clip(np.searchsorted(grid, x), 1, 126)
    i = np.where(x - grid[i - 1] <= grid[i] - x, i - 1, i)
    return (i | np.where(m < 0, 128, 0)).astype(np.uint8), scale[:, 0]


def nib(x, k):
    a = x * np.uint32(k)
    return a + ((a >> np.uint32(4)) & np.uint32(0x0F0F0F0F)) * np.uint32(0xFFFFFFF1)


def decode_fq6(streams, s_row):
    """[K/16, N/16, 48] codes to the rotated weight matrix [N, K] (same arithmetic as fitq_decode_optc_raw<3>)."""
    k0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
    k1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
    kt, nt, _ = streams.shape
    s = streams.transpose(1, 0, 2)                      # [nt, kt, 48]
    out = np.empty((nt, 16, kt, 16), np.uint8)
    for r in range(16):
        prev, cur = s[..., (r - 1) & 15], s[..., r]
        for c in range(4):
            sh = np.uint32((c + 1) * 8)
            x = cur if c == 3 else (prev << sh) | (cur >> (np.uint32(32) - sh))
            f = (s[..., 16 + 4 * (r >> 1) + (c >> 1) + 2 * (r & 1)] >> np.uint32((c & 1) * 4)) & np.uint32(0x0F0F0F0F)
            q = (nib(x, k0[c]) + nib(x, k1[c])) * np.uint32(3) + (f << np.uint32(2))
            out[:, r, :, 4 * c:4 * c + 4] = np.ascontiguousarray(q, np.uint32)[..., None].view(np.uint8).reshape(nt, kt, 4)
    return (out.reshape(nt * 16, kt * 16).astype(np.float32) - 120.0) * (s_row[:, None] * np.float32(UNIT[48]))


def wht128(a):
    """Sylvester transform over the last axis in blocks of 128, scaled by 1/sqrt(128)."""
    b = a.reshape(a.shape[0], -1, 128).copy()
    h = 1
    while h < 128:
        v = b.reshape(a.shape[0], -1, 128 // (2 * h), 2, h)
        x, y = v[..., 0, :].copy(), v[..., 1, :].copy()
        v[..., 0, :], v[..., 1, :] = x + y, x - y
        h *= 2
    return b.reshape(a.shape) / np.float32(np.sqrt(128.0))


def sign_vec(words):
    return 1.0 - 2.0 * np.unpackbits(words.view(np.uint8), bitorder="little").astype(np.float32)


def read_tensor(path, name):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))[name]
        f.seek(8 + n + h["data_offsets"][0])
        t = {"U32": np.uint32, "F32": np.float32, "BF16": np.uint16, "U8": np.uint8}[h["dtype"]]
        return np.frombuffer(f.read(h["data_offsets"][1] - h["data_offsets"][0]), t).reshape(h["shape"])


def lm_head(model_dir):
    """The LM head of a tiny model as plain [vocab, dim] float32 weights."""
    p = os.path.join(model_dir, "model.safetensors")
    w = decode_fq6(read_tensor(p, "output.weight.streams"), read_tensor(p, "output.weight.s_row"))
    return wht128(w) * sign_vec(read_tensor(p, "HEAD.in.lm_head.signs"))


class Writer:
    """Collects tensors, then writes one safetensors file. alias() points into a shared blob."""
    def __init__(self):
        self.head, self.parts, self.off = {}, [], 0

    def blob(self, a):
        self.off = (self.off + 63) & ~63
        at = self.off
        self.parts.append((at, a))
        self.off += a.nbytes
        return at

    def put(self, name, dtype, a, shape=None):
        at = self.blob(a)
        self.head[name] = {"dtype": dtype, "shape": list(shape or a.shape), "data_offsets": [at, at + a.nbytes]}

    def alias(self, name, dtype, shape, at, nbytes):
        self.head[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [at, at + nbytes]}

    def write(self, path):
        h = json.dumps(self.head, separators=(",", ":")).encode()
        h += b" " * (-(8 + len(h)) % 4096)              # page aligned data
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(h)) + h)
            base = 8 + len(h)
            for at, a in self.parts:
                f.seek(base + at)
                if isinstance(a, SparseRows):
                    a.write(f, base + at)
                else:
                    a.tofile(f)
            f.truncate(base + self.off)


class SparseRows:
    """[D, 2D] BF16 matrix [a I | b I], written as a sparse file."""
    def __init__(self, a, b):
        self.v, self.nbytes = bf16(np.array([a, b], np.float32)), D * 2 * D * 2

    def write(self, f, base):
        for r in range(D):
            row = base + r * 2 * D * 2
            f.seek(row + r * 2); f.write(self.v[0:1].tobytes())
            f.seek(row + (D + r) * 2); f.write(self.v[1:2].tobytes())


def parse_pattern(p):
    """(mixer id, mixer, ffn id, ffn) per block, as parse_layer_pattern in include/nc_types.h."""
    out, i = [], 0
    while i < len(p):
        m, f = p[i], p[i + 1] if i + 1 < len(p) and p[i + 1] in "-E" else ""
        out.append((i, m, i + 1 if f else -1, f))
        i += 2 if f else 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", choices=PRESETS, default="small")
    ap.add_argument("--pattern"); ap.add_argument("--expert-hidden", help="comma separated widths, reused in turn")
    ap.add_argument("--dense-hidden", type=int)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--vocab", type=int, default=4096); ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--signal", type=float, default=0.8, help="share of the next token direction in an embedding, 0..1")
    ap.add_argument("--update", type=float, default=2.0, help="variance all block updates add to a unit embedding")
    ap.add_argument("--sharpness", type=float, default=1.5, help="standard deviation of the logits of unrelated tokens")
    ap.add_argument("--nan-token", type=int, help="the embedding of this token is NaN, everything else stays the same (scenario nan)")
    a = ap.parse_args()
    pat, widths, dense = PRESETS[a.preset]
    pat = a.pattern or pat
    widths = [int(x) for x in a.expert_hidden.split(",")] if a.expert_hidden else widths
    dense, V, E = a.dense_hidden or dense, a.vocab, a.experts
    if V % 1024 or E % 8 or E < 16 or dense % 256 or any(h % 128 or not 256 <= h <= 7168 for h in widths):
        sys.exit("vocab must be a multiple of 1024, experts a multiple of 8 and at least 16, dense width of 256, expert widths of 128")
    if dense < 5632:                                    # TP=2 uses the fused dense path from 22 tiles per rank on, the other one has a
        sys.exit("dense width must be at least 5632")   # buffer of 1,024 rows and overflows with a full prefill chunk
    rng = np.random.Generator(np.random.PCG64(a.seed))
    os.makedirs(a.out, exist_ok=True)
    w, blocks = Writer(), parse_pattern(pat)
    n_upd = sum(1 + (2 if b[3] == "E" else 1 if b[3] else 0) for b in blocks)
    u = float(np.sqrt(a.update / n_upd))                # standard deviation of one update

    # shared random blobs: uniform words for FITQ2 codes and MXFP4 nibbles, Gaussian BF16 for the MTP matrices
    rand_bytes = max(15360 * D * 5 // 8, dense * D * 5 // 8, V * D * 6 // 8) + (4 << 20)
    rand = rng.integers(0, 1 << 32, rand_bytes // 4, np.uint32)
    gauss_elems = 8192 * D + (1 << 20)
    g_std = 1 / np.sqrt(D)
    at_rand, at_gauss = w.blob(rand), w.blob(bf16(np.concatenate([rng.standard_normal(1 << 20, np.float32) for _ in range(-(-gauss_elems >> 20))])[:gauss_elems] * g_std))

    def pick(blob_bytes, need):
        return int(rng.integers(0, (blob_bytes - need) // 64 + 1)) * 64

    def signs(n):
        return rng.integers(0, 1 << 32, n // 32, np.uint32)

    def s_row(n, gain):
        return (gain * rng.uniform(0.8, 1.2, n)).astype(np.float32)

    def fitq(name, n, k, words, gain, out_signs=True, dot=".weight"):
        nb = (k // 16) * (n // 16) * words * 4
        w.alias(f"{name}{dot}.streams", "U32", [k // 16, n // 16, words], at_rand + pick(rand_bytes, nb), nb)
        w.put(f"{name}{dot}.s_row", "F32", s_row(n, gain / np.sqrt(k)))
        if out_signs:
            w.put(f"{name}{dot}.out_signs", "U32", signs(n))

    def gauss(name, n, k):                              # row std 1/sqrt(D), also fine for smaller K
        w.alias(name, "BF16", [n, k], at_gauss + pick(gauss_elems * 2, n * k * 2), n * k * 2)

    def bf(name, x):
        w.put(name, "BF16", bf16(np.asarray(x, np.float32)))

    def norm(name, n=D):
        bf(name, rng.uniform(0.9, 1.1, n))

    def gate3(name, centre):
        bf(name, centre + rng.uniform(-0.3, 0.3, 3))

    def indexer(p, fit):
        norm(p + ".indexer.q_input_norm.weight"); bf(p + ".indexer.q_input_norm.bias", rng.normal(0, 0.02, D))
        norm(p + ".indexer.k_norm.weight", 128); bf(p + ".indexer.k_norm.bias", rng.normal(0, 0.02, 128))
        gauss(p + ".indexer.wk.weight", 128, D); gauss(p + ".indexer.weights_proj.weight", 8, D)
        if fit:
            fitq(p + ".indexer.wq_b", 1024, D, 48, 1.0)
        else:
            gauss(p + ".indexer.wq_b.weight", 1024, D)

    def router(p):
        gauss(p + ".gate.weight", E, D)
        w.put(p + ".router_biases", "F32", rng.normal(0, 0.3, E).astype(np.float32))
        norm(p + ".routed_expert_norm.weight", L)

    n_moe = 0
    for mid, m, fid, f in blocks:
        p, s = f"layers.{mid}", f"L{mid}.in"
        norm(p + ".attention_norm.weight")
        for part, c in (("reader.read_logit", 0.0), ("writer.write_logit", 0.0), ("writer.discount.retention_logit", 2.0)):
            gate3(f"{p}.attention_connection.{part}", c)
        q = p + ".attention"
        w.put(s + ".attention.wq.signs", "U32", signs(D))
        if m == "M":
            for nm, n in (("wq", 5120), ("wk", 15360), ("wv", 7680), ("wo_gate", 2560)):
                fitq(f"{q}.{nm}", n, D, 40, 1.0)
            fitq(q + ".wo", D, 2560, 40, u); w.put(s + ".attention.wo.signs", "U32", signs(2560))
            gauss(q + ".w_decay.weight", 40, D); gauss(q + ".w_beta.weight", 120, D)
            for nm, n in (("q", 5120), ("k", 15360), ("v", 7680)):
                bf(f"{q}.{nm}_conv1d.weight", rng.normal(0, 0.5, (n, 4)))
            bf(q + ".decay.A_log", rng.uniform(-4, 0, 40)); bf(q + ".decay.dt_bias", rng.uniform(-3, 1, 40))
            norm(q + ".o_norm.weight", 2560)
        else:
            fitq(q + ".wq", 8192, D, 40, 2.0); fitq(q + ".wk", 256, D, 40, 2.0); fitq(q + ".wv", 256, D, 40, 1.0)
            fitq(q + ".wo", D, 8192, 40, 2 * u); w.put(s + ".attention.wo.signs", "U32", signs(8192))
            w.put(s + ".attention.indexer.wq_b.signs", "U32", signs(D)); indexer(q, True)
        if not f:
            continue
        i = mid if f == "E" else fid                    # the Flash checkpoint stores a MoE under the id of its mixer
        p, s = f"layers.{i}", f"L{i}.in"
        norm(p + ".ffn_norm.weight")
        for part, c in (("reader.read_logit", 0.0), ("writer.write_logit", 0.0), ("writer.discount.retention_logit", 2.0)):
            gate3(f"{p}.ffn_connection.{part}", c)
        relu2 = np.sqrt(1.5)                            # rms of max(0, z)^2 for unit z
        if f == "-":
            fitq(p + ".ffn.ffn.w1", dense, D, 40, 1.0); fitq(p + ".ffn.ffn.w2", D, dense, 40, u / relu2)
            w.put(s + ".ffn.ffn.w1.signs", "U32", signs(D)); w.put(s + ".ffn.ffn.w2.signs", "U32", signs(dense))
            continue
        h = widths[n_moe % len(widths)]; n_moe += 1
        gate3(p + ".shortcut_moe_reader.read_logit", 0.0); norm(p + ".shortcut_moe_pre_norm.weight"); router(p)
        fitq(p + ".routed_expert_down_proj", L, D, 40, 1.0); fitq(p + ".routed_expert_up_proj", D, L, 40, u)
        fitq(p + ".shared_experts.w1", 7168, D, 40, 1.0); fitq(p + ".shared_experts.w2", D, 7168, 40, u / relu2)
        for nm, k in (("routed_expert_down_proj", D), ("routed_expert_up_proj", L), ("shared_experts.w1", D), ("shared_experts.w2", 7168)):
            w.put(f"{s}.{nm}.signs", "U32", signs(k))
        w.put(s + ".experts.gate_up.signs", "U32", signs(L))
        for e in range(E):
            fitq(f"{p}.experts.{e}.gate_up", h, L, 28, 1.0, dot=""); fitq(f"{p}.experts.{e}.down", L, h, 28, 1 / relu2, dot="")
            w.put(f"{s}.experts.{e}.down.signs", "U32", signs(h))

    # LM head, then embeddings and PCA sidecar derived from it
    nb = (D // 16) * (V // 16) * 48 * 4
    at = pick(rand_bytes, nb)
    w.alias("output.weight.streams", "U32", [D // 16, V // 16, 48], at_rand + at, nb)
    sr = s_row(V, a.sharpness / np.sqrt(D)); sr[:16] *= 0.01      # control tokens (EOS is 2) stay improbable
    sg = signs(D)
    w.put("output.weight.s_row", "F32", sr); w.put("HEAD.in.lm_head.signs", "U32", sg)
    W = wht128(decode_fq6(rand[at // 4:(at + nb) // 4].reshape(D // 16, V // 16, 48), sr)) * sign_vec(sg)
    basis = np.linalg.qr(rng.standard_normal((D, 256)))[0].T.astype(np.float32)
    coef = W @ basis.T                                  # [V, 256]
    order = 16 + rng.permutation(V - 16)
    nxt = np.empty(V, np.int64); nxt[order] = np.roll(order, -1); nxt[:16] = order[:16]
    aim = (coef[nxt] / np.linalg.norm(coef[nxt], axis=1, keepdims=True)) @ basis * np.sqrt(D)
    emb = a.signal * aim + np.sqrt(1 - a.signal ** 2) * rng.standard_normal((V, D), np.float32)
    if a.nan_token is not None:
        emb[a.nan_token] = np.nan
    bf("tok_embeddings.weight", emb)
    norm("norm.weight"); gate3("wide_residual_readout.read_logit", 0.0)

    # MTP layer: BF16 matrices, MXFP4 experts. The projection of (token, hidden state) is larger than the updates of the layer, so that
    # the drafts follow next[]. With equal size sampled drafts were almost never accepted.
    for nm in ("mtp_norm_e", "mtp_norm_h", "mtp_norm", "mtp_layers.0.attention_norm", "mtp_layers.0.ffn_norm"):
        norm(nm + ".weight")
    lin = SparseRows(2.4, 0.8); w.put("mtp_linear.weight", "BF16", lin, [D, 2 * D])
    q = "mtp_layers.0"
    gauss(q + ".attention.wq.weight", 8192, D); gauss(q + ".attention.wk.weight", 256, D); gauss(q + ".attention.wv.weight", 256, D)
    gauss(q + ".attention.wo.weight", D, 8192); indexer(q + ".attention", False); router(q)
    gauss(q + ".routed_expert_down_proj.weight", L, D); gauss(q + ".routed_expert_up_proj.weight", D, L)
    gauss(q + ".shared_experts.w1.weight", 7168, D); gauss(q + ".shared_experts.w2.weight", D, 7168)
    live = rng.random((7168, 1)) < 0.25                 # the other hidden units stay at zero, which exercises the sparse W2 kernels and keeps them fast
    s1 = w.blob((rng.integers(119, 121, (7168, 48), np.uint8, True) * live).astype(np.uint8))
    s2 = w.blob(rng.integers(118, 120, 1536 * 224, np.uint8, True))
    for e in range(E):
        n1, n2 = 7168 * 768, 1536 * 3584
        w.alias(f"{q}.experts.{e}.w1.weight", "U8", [7168, 768], at_rand + pick(rand_bytes, n1), n1)
        w.alias(f"{q}.experts.{e}.w2.weight", "U8", [1536, 3584], at_rand + pick(rand_bytes, n2), n2)
        w.alias(f"{q}.experts.{e}.w1.weight_scale", "U8", [7168, 48], s1, 7168 * 48)
        w.alias(f"{q}.experts.{e}.w2.weight_scale", "U8", [1536, 224], s2, 1536 * 224)
    w.write(os.path.join(a.out, "model.safetensors"))

    with open(os.path.join(a.out, "pca256.bin"), "wb") as f:
        fp8, sc = e4m3_rows(coef)
        f.write(b"NCPCA001" + struct.pack("<iii", V, D, 256) + bf16(basis).tobytes() + fp8.tobytes() + sc.tobytes())
    cfg = {
        "model_type": "mistral_large5", "dtype": "bfloat16", "hidden_size": D, "hybrid_layer_pattern": pat, "vocab_size": V, "rms_norm_eps": 1e-05,
        "max_position_embeddings": 1048576, "intermediate_size": dense, "activation_tanh_clamp_scale": 16.0, "num_attention_heads": 32, "num_key_value_heads": 1,
        "head_dim": 256, "index_topk": 2048, "index_n_heads": 8, "index_head_dim": 128, "indexer_norm_eps": 1e-06, "linear_num_key_heads": 40, "linear_num_value_heads": 40,
        "linear_key_head_dim": 128, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4, "linear_num_householder": 3, "linear_decay_lower_bound": -20.0,
        "n_routed_experts": E, "num_experts_per_tok": 10, "moe_intermediate_size": 7168, "moe_latent_size": L, "n_shared_experts": 1, "routed_scaling_factor": 3.16,
        "router_bias_space": "logit", "num_residual_streams": 3, "wide_residual_max_forget": 0.1, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 11,
        "quantization_config": {"quant_method": "fitq", "version": "2.0", "tile_order": "input_major"},
    }
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    json.dump({"argv": sys.argv[1:], "seed": a.seed, "next": nxt.tolist()}, open(os.path.join(a.out, "tiny.json"), "w"))
    st = os.stat(os.path.join(a.out, "model.safetensors"))
    print(f"tiny model: {len(blocks)} blocks {pat}, vocab {V}, {E} experts, {len(w.head)} tensors, {st.st_blocks * 512 / 1e6:.0f} MB on disk")


if __name__ == "__main__":
    main()
