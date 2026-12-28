#!/usr/bin/env python3
"""Image requests against the real engine binary, two emulated TP ranks (tools/tinymodel) and a synthetic vision tower.
Started by vision_e2e.sh inside the dev container.

  vision_e2e.py --bin DIR --base TINY_MODEL --out DIR [--a 'K=V ...'] [--b 'K=V ...'] [--max-batch N] [--only a|b|fail]

Runs the same requests with the knobs of A and of B and compares the tokens. The run "fail" cuts the checkpoint file while the engine
runs: the image request must end with an error, and the engine must go on with text and, once the file is whole again, with images.
"""
import argparse, json, os, shutil, struct, sys, threading, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools/tinymodel"))
import e2e
from make_tiny import bf16

D, H, F, LAYERS = 5632, 2048, 6144, 30
IMG, IMG_BREAK, IMG_END = 10, 12, 13
STREAM = "AF_VISION_RESIDENCY=stream"
ALL = ("AF_SCRATCH_ARENA=1 AF_VISION_ARENA_ALIAS=1 AF_VISION_COMPACT=1 AF_IMG_EMBED_WINDOW=1 AF_FITQ_WS_LAZY=1 AF_SCRATCH_CANARY=1 AF_SCRATCH_POISON=2 "
       "AF_MEM_REPORT=1 AF_MEM_ADMIT=1 AF_MEM_DEBT=1 AF_SHADOW_ORDER=optc,bf16,u8 AF_SHADOW_SYMMETRIC=1 " + STREAM)


def vision_model(base, out):
    """The tiny text model plus one more file with a tower of the real size. All matrices alias one random blob of 70 MB."""
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(base):
        if not os.path.exists(os.path.join(out, f)):
            os.symlink(os.path.join(base, f), os.path.join(out, f))
    path = os.path.join(out, "vision.safetensors")
    if os.path.exists(path):
        return path
    rng = np.random.Generator(np.random.PCG64(77))
    n = D * D + (4 << 20)
    head, blob = {}, bf16(rng.standard_normal(n, np.float32) / np.sqrt(4096))
    norms = bf16(rng.uniform(0.9, 1.1, 64 * H).astype(np.float32))

    def mat(name, r, k):
        at = int(rng.integers(0, n - r * k + 1)) * 2
        head[name] = {"dtype": "BF16", "shape": [r, k], "data_offsets": [at, at + r * k * 2]}

    def norm(name, i):
        at = n * 2 + i * H * 2
        head[name] = {"dtype": "BF16", "shape": [H], "data_offsets": [at, at + H * 2]}

    mat("vision_encoder.patch_conv.weight", H, 588)
    norm("vision_encoder.ln_pre.weight", 60); norm("pre_mm_projector_norm.weight", 61)
    mat("patch_merger.merging_layer.weight", H, 4 * H)
    mat("vision_language_adapter.w_in.weight", D, H); mat("vision_language_adapter.w_out.weight", D, D)
    for i in range(LAYERS):
        p = f"vision_encoder.transformer.layers.{i}."
        norm(p + "attention_norm.weight", 2 * i); norm(p + "ffn_norm.weight", 2 * i + 1)
        for x in ("wq", "wk", "wv", "wo"):
            mat(f"{p}attention.{x}.weight", H, H)
        mat(p + "feed_forward.w1.weight", F, H); mat(p + "feed_forward.w3.weight", F, H); mat(p + "feed_forward.w2.weight", H, F)
    h = json.dumps(head, separators=(",", ":")).encode()
    with open(path + ".tmp", "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h); blob.tofile(f); norms.tofile(f)
    os.replace(path + ".tmp", path)
    return path


class Images:
    def __init__(self, out):
        self.dir = os.path.join(out, "images")
        os.makedirs(self.dir, exist_ok=True)

    def make(self, seed, h, w):
        """(tokens of the image, entry of the request)"""
        p = os.path.join(self.dir, f"{seed}_{h}x{w}.f32")
        np.random.Generator(np.random.PCG64(seed)).standard_normal((3, h, w), np.float32).tofile(p)
        rows, cols = h // 28, w // 28
        ids = ([IMG] * cols + [IMG_BREAK]) * rows
        return ids[:-1] + [IMG_END], {"height": h, "width": w, "path": p}


def requests(p, im, big):
    def mix(parts, n, temp=0.0, seed=7):
        ids, imgs = [], []
        for x in parts:
            if isinstance(x, tuple):
                ids += x[0]; imgs.append(x[1])
            else:
                ids += x
        return e2e.req(ids, n, temp, seed, **({"images": imgs} if imgs else {}))
    a, b, c = im.make(1, 56, 84), im.make(2, 84, 56), im.make(3, 112, 84)
    first = [p.make(21, 40), a, p.make(22, 300)[1:], b, p.make(23, 21)[1:]]
    waves = [("two images", [mix(first, 4)]),
             ("cached images and a new one", [mix(first + [p.make(24, 30)[1:], c, p.make(25, 12)[1:]], 4)]),
             ("an image beside running text", [e2e.req(p.make(26, 30), 16, 0.8, 5), mix([p.make(27, 20), c, p.make(28, 300)[1:]], 4)]),
             ("images far apart", [mix([p.make(29, 60), b, p.make(30, big - 100)[1:], a, p.make(31, big // 2)[1:], c, p.make(32, 40)[1:]], 4)])]
    return waves


def wave(ranks, reqs, limit):
    outs = [{"tokens": [], "at": []} for _ in reqs]
    th = [threading.Thread(target=e2e.ask, args=(ranks.sock, r, o), daemon=True) for r, o in zip(reqs, outs)]
    for t in th:
        t.start(); time.sleep(0.2)
    t0 = time.time()
    while any(t.is_alive() for t in th):
        if ranks.dead():
            raise RuntimeError(f"rank {ranks.dead()} exited")
        if time.time() - t0 > limit:
            raise RuntimeError(f"no answer within {limit} s")
        time.sleep(0.1)
    return outs


def start(a, model, name, knobs):
    env = dict(os.environ, AF_TINY_MODEL="1", NC_RDMA_PROXY_CPU="-1")
    for k, v in (("NC_KV_POOL_PAGES", "160"), ("NC_SPARK_MEM_RESERVE_GIB", "5"), ("NC_PREFIX_GLOBAL_LRU", "8"), ("EMU_HANG_SEC", "1800"), ("EMU_ON_ERROR", "continue"),
                 ("EMU_FADD", "exact"), ("EMU_THREAD_ORDER", "rev")):  # as in e2e.py: equal engines give equal bits
        env.setdefault(k, v)
    env.update(k.split("=", 1) for k in knobs.split())
    ns = argparse.Namespace(out=os.path.join(a.out, name), bin=a.bin, model=model, max_seq_len=16384, max_batch=a.max_batch, slots=4, mtp=3, no_pca=False)
    os.makedirs(ns.out, exist_ok=True)
    r = e2e.Ranks(ns, env)
    print(f"== {name}: {knobs}\n  ready after {r.wait_ready(3000):.0f} s", flush=True)
    return r


def finish(r, name):
    """Stops both ranks. True when neither reports a checker error."""
    peak, code = r.peak_mb(), r.stop()
    ok = True
    for k in (0, 1):
        err, _ = e2e.checker_lines(r.log(k))
        for l in err[:4]:
            print(f"  rank {k}: {l[:500]}")
        ok &= not err
    print(f"  {name}: peak memory {peak} MB, exit {code}", flush=True)
    return ok and all(c in (0, 124) for c in code)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--a", default=STREAM); ap.add_argument("--b", default=ALL)
    ap.add_argument("--max-batch", type=int, default=2048); ap.add_argument("--only", default="a,b,fail"); ap.add_argument("--limit", type=float, default=3600)
    a = ap.parse_args()
    model = a.base + "-vision"
    vfile, p, ok = vision_model(a.base, model), e2e.Prompts(a.base), True
    waves, got = requests(p, Images(a.out), a.max_batch), {}
    only = a.only.split(",")
    for name in ("a", "b"):
        if name not in only:
            continue
        r = start(a, model, name, getattr(a, name))
        try:
            for title, reqs in waves:
                t0, outs = time.time(), wave(r, reqs, a.limit)
                for o in outs:
                    if "done" not in o:
                        raise RuntimeError(f"{title}: {o.get('error')}")
                got.setdefault(name, []).append([o["tokens"] for o in outs])
                print(f"  {title}: {time.time() - t0:.0f} s, cached {[o['done']['cached_tokens'] for o in outs]}, tokens {[o['tokens'][:6] for o in outs]}", flush=True)
        except RuntimeError as e:
            ok = False
            print(f"  PROBLEM: {e}")
            for k in (0, 1):
                print(f"  --- rank {k}\n" + "\n".join("    " + l[:200] for l in open(r.log(k), errors="replace").read().splitlines()[-25:]))
        ok &= finish(r, name)
    if "a" in got and "b" in got:
        same = got["a"] == got["b"]
        ok &= same
        print("tokens of A and B: " + ("identical" if same else f"DIFFERENT\n  {got['a']}\n  {got['b']}"))
        if len({json.dumps(w) for w in got["a"]}) < 2:
            print("  the requests do not differ, the test proves nothing"); ok = False
    if "fail" in only:
        cut = model + "-cut"                            # a file of its own, the other runs share theirs
        shutil.rmtree(cut, ignore_errors=True); os.makedirs(cut)
        for f in os.listdir(a.base):
            os.symlink(os.path.join(a.base, f), os.path.join(cut, f))
        vc = os.path.join(cut, "vision.safetensors")
        shutil.copyfile(vfile, vc)
        size = os.path.getsize(vc)
        r = start(a, cut, "fail", a.b)
        try:
            img, text = waves[0][1], [e2e.req(p.make(40, 25), 4)]
            os.truncate(vc, 4096)
            o = wave(r, img, a.limit)[0]
            print(f"  short file: {o.get('error')}")
            good = "vision: cannot read layer 0" in str(o.get("error")) and not o["tokens"]
            good &= "done" in wave(r, text, a.limit)[0]
            shutil.copyfile(vfile, vc)                  # same inode, so the open descriptor sees it
            good &= os.path.getsize(vc) == size
            o = wave(r, img, a.limit)[0]
            good &= "done" in o and ("b" not in got or o["tokens"] == got["b"][0][0])
            print("  error, text, image again: " + ("ok" if good else f"FAILED {o}"))
            ok &= good
        except RuntimeError as e:
            ok = False
            print(f"  PROBLEM: {e}")
        ok &= finish(r, "fail")
        shutil.rmtree(cut, ignore_errors=True)
    print("vision end to end: " + ("ok" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
