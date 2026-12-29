#!/usr/bin/env python3
"""The socket commands, the pair check, the command ring and the health fields with the real engine binary as two emulated ranks.

Needs tools/tinymodel (tiny checkpoint and runner) and runs inside the dev container that run_e2e.sh starts, after
`tools/tinymodel/run_e2e.sh run base` has built the engine and the checkpoint:

  python3 tests/af/admin_e2e.py --bin build/e2e --model /e2e/models/small-<hash> --out build/e2e/admin
"""
import argparse, atexit, json, math, os, signal, socket, sys, threading, time
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "tinymodel"))
sys.path.insert(0, os.path.join(ROOT, "arcflash", "lib"))
import af_config
import e2e
import op_ring
from make_tiny import decode_fq6, read_tensor, sign_vec, wht128

FAILED = []
ON = {"AF_PAIR_CHECK": "1", "AF_HEALTH": "1", "AF_OP_RING": "1", "AF_ALLOW_RUNTIME_KNOBS": "1", "AF_SCORE": "1"}


def check(name, ok, info=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + str(info) if info != '' else ''}", flush=True)
    if not ok:
        FAILED.append(name)


def start(a, name, both, rank1=None):
    out = os.path.join(a.out, name)
    os.makedirs(out, exist_ok=True)
    tap = os.path.join(out, "tap.bin")
    if os.path.exists(tap):
        os.remove(tap)
    env = dict(os.environ, AF_TINY_MODEL="1", NC_RDMA_PROXY_CPU="-1", AF_E2E_TAP=tap)
    for k, v in (("NC_KV_POOL_PAGES", "160"), ("NC_SPARK_MEM_RESERVE_GIB", "5"), ("NC_PREFIX_GLOBAL_LRU", "8"), ("EMU_HANG_SEC", "900")):
        env.setdefault(k, v)
    env.update(both)
    popen = e2e.subprocess.Popen

    def with_rank(cmd, env, **kw):
        return popen(cmd, env=dict(env, **(rank1 or {})) if cmd[cmd.index("--rank") + 1] == "1" else env, **kw)
    e2e.subprocess.Popen = with_rank
    try:
        r = e2e.Ranks(SimpleNamespace(bin=a.bin, model=a.model, out=out, max_seq_len=16384, max_batch=a.max_batch, slots=4, mtp=3, no_pca=False), env)
    finally:
        e2e.subprocess.Popen = popen
    r.tap = tap
    atexit.register(lambda: [q.kill() for q in r.p if q.poll() is None])        # a pair that stays behind keeps the port of the next one
    return r


def line(r, body):
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(r.sock)
        s.sendall(json.dumps(body).encode() + b"\n")
        got = s.makefile("rb").readline()
    if not got:
        time.sleep(1)
        raise SystemExit(f"no answer to {str(body)[:80]}, the ranks ended with {[q.poll() for q in r.p]} (-9: the container has no memory left)")
    return json.loads(got)


def ask(r, body):
    out = {"tokens": [], "at": []}
    e2e.ask(r.sock, body, out)
    if "done" not in out:
        raise SystemExit(f"request failed: {out}")
    return out


def begin(r, body):
    """A request in the background, once it has given three tokens"""
    out = {"tokens": [], "at": []}
    t = threading.Thread(target=e2e.ask, args=(r.sock, body, out), daemon=True)
    t.start()
    while len(out["tokens"]) < 3 and t.is_alive():
        time.sleep(0.01)
    return t, out


def text(r, k):
    return open(r.log(k), errors="replace").read()


def fnv(b, h=1469598103934665603):          # as in src/af/af_tap.cpp
    for x in b:
        h = (h ^ x) * 0x100000001b3 & (1 << 64) - 1
    return h


def scored(r, ids, top=False, gap=False):
    """Clears the prefixes and scores. Returns the reply and the hidden states behind it, {number of tokens: tap row}."""
    old = {k: len(v) for k, v in e2e.read_tap(r.tap).items()}
    c = line(r, {"af": "clear_prefixes"})
    if not c["ok"]:
        raise SystemExit(f"clear_prefixes failed: {c}")
    s = line(r, {"af": "score", "ids": ids, **({"top": True} if top else {}), **({"gap": True} if gap else {})})
    tap, h, rows = e2e.read_tap(r.tap), fnv(b""), {}
    for n, t in enumerate(ids, 1):
        h = fnv(int(t).to_bytes(4, "little"), h)
        new = tap.get(h, [])[old.get(h, 0):]
        if new:
            rows[n] = new[-1]
    return s, rows


def same_rows(a, b):
    """(rows whose hidden state has the same bits in both runs, rows, largest difference of their likelihoods)
    Upstream's prefill does not always repeat the last bit: relu2_a8 adds a float per block with atomicAdd, so the order of the blocks
    counts, and in this small model one bit can change the choice of an expert. The score command is judged on equal hidden states."""
    (s, x), (t, y) = a, b
    same = [n for n in range(1, len(s["nll"]) + 1) if n in x and n in y and x[n].hash == y[n].hash]
    return len(same), len(s["nll"]), max((abs(s["nll"][n - 1] - t["nll"][n - 1]) for n in same), default=0.0)


class Head:
    """The output layer as the engine computes it: signs, transform, activations of 8 bits with one scale for 128 values, weights. The 8 bits
    change a likelihood of the small model by up to 0.02 nats, so the plain product of hidden state and matrix is no reference."""
    def __init__(self, model):
        f = os.path.join(model, "model.safetensors")
        self.w = decode_fq6(read_tensor(f, "output.weight.streams"), read_tensor(f, "output.weight.s_row"))
        self.sign = sign_vec(read_tensor(f, "HEAD.in.lm_head.signs"))

    def score(self, raw, target):
        x = wht128((e2e.f32(raw) * self.sign)[None])[0].reshape(-1, 128)
        scale = np.maximum(np.abs(x).max(1, keepdims=True), 1e-8) / 127
        z = (self.w @ (np.rint(x / scale) * scale).reshape(-1).astype(np.float32)).astype(np.float64)
        return np.log(np.exp(z - z.max()).sum()) + z.max() - z[target], z.max() - z[target]


def score_checks(a, r, p, P, G):
    # score: against the greedy run and against the output layer computed by numpy from the hidden states
    ids = P + G + [P[1], P[1]]                              # the tokens of a greedy reply have no gap, these two do
    s = line(r, {"af": "score", "ids": ids, "top": True, "gap": True})
    check("a stored prefix is reported, not guessed", not s["ok"] and "stored prefix" in s["error"], s.get("error"))
    c = line(r, {"af": "clear_prefixes"})
    check("clear_prefixes", c["ok"] and c["cleared"] > 0, c)
    first = s, seen = scored(r, ids, True, True)
    check("score", s["ok"] and s["scored"] == len(ids) - 1 and len(s["nll"]) == len(ids) - 1 and all(math.isfinite(x) for x in s["nll"]), s.get("mean_nll"))
    check("one gap per target", len(s["gap"]) == len(ids) - 1 and all(math.isfinite(x) and 0 <= x <= y + 1e-5 for x, y in zip(s["gap"], s["nll"])))
    check("first choices have zero gap", all(t != a or d == 0 for t, a, d in zip(ids[1:], s["top"], s["gap"])))
    same = sum(x == y for x, y in zip(s["top"][len(P) - 1:], G))
    check("most likely tokens are the greedy ones", same >= len(G) - 1, f"{same} of {len(G)}")
    # The tap has the last row of a prefill completely. A score of the first n tokens gives row n, a longer one its likelihood.
    head, err, gaps = Head(a.model), [], []
    for n in range(len(ids) - 1, len(ids) - 5, -1):
        rec = scored(r, ids[:n])[1].get(n)
        if rec is not None and len(rec.raw) == e2e.D and n in seen and rec.hash == seen[n].hash:
            nll, gap = head.score(rec.raw, ids[n])
            err.append(abs(nll - s["nll"][n - 1]))
            gaps.append((abs(gap - s["gap"][n - 1]), gap))
    check("same likelihood as numpy from the hidden state", len(err) >= 2 and max(err) < 1e-3, f"{len(err)} rows of 4 comparable, largest difference {max(err or [9]):.3g}")
    check("same gaps as numpy from the hidden state", max(g for _, g in gaps or [(9, 0)]) > 1 and max(gaps)[0] < 1e-3, [f"{g:.4f} +- {e:.2g}" for e, g in gaps])
    again = scored(r, ids, True)
    check("no gaps unless asked for", list(again[0]) == ["ok", "digits", "scored", "mean_nll", "prefill_ms", "nll", "top"], list(again[0]))
    n, of, d = same_rows(first, again)
    check("same bits twice", n > 0 and d == 0, f"{n} of {of} hidden states repeated, largest difference there {d:.3g}")


def long_scores(a, p):
    print("longer scores")
    r = start(a, "long", ON)
    r.wait_ready(1800)
    long = p.make(14, 2 * a.max_batch + 400)
    s = line(r, {"af": "score", "ids": long, "gap": True})
    check("gaps cross chunk boundaries without top", s["ok"] and "top" not in s and len(s["gap"]) == len(long) - 1 and all(x >= 0 for x in s["gap"]))
    chain = [x for x, (u, v) in zip(s.get("nll", []), zip(long, long[1:])) if p.next[u] == v]
    jump = [x for x, (u, v) in zip(s.get("nll", []), zip(long, long[1:])) if p.next[u] != v]
    check("three chunks", s["ok"] and s["scored"] == len(long) - 1 and np.mean(chain) + 1 < np.mean(jump), f"expected next token {np.mean(chain):.2f}, random jump {np.mean(jump):.2f} nats" if s["ok"] else s)
    others = [line(r, {"af": "score", "ids": x}) for x in ([1], [1, 10**6], [])]
    check("bad ids are refused", not any(x["ok"] for x in others))
    four = [{} for _ in range(3)]
    th = [threading.Thread(target=lambda o, k: o.update(line(r, {"af": "score", "ids": p.make(30 + k, 50 + 15 * k)})), args=(o, k), daemon=True) for k, o in enumerate(four)]
    for t in th: t.start()
    for t in th: t.join()
    alone = [scored(r, p.make(30 + k, 50 + 15 * k))[0] for k in range(3)]
    d = [float(np.median([abs(x - y) for x, y in zip(u["nll"], v["nll"])])) for u, v in zip(four, alone)]
    mixed = float(np.median([abs(x - y) for x, y in zip(four[0]["nll"], alone[1]["nll"])]))
    check("three at once like one after the other", max(d) < 0.1 * mixed, f"median difference {max(d):.3g} nats, between two different texts {mixed:.3g}")
    end(r)


def result():
    print("ALL PASSED" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    return 1 if FAILED else 0


def neutral(a, bodies):
    print("neutral engine")
    r = start(a, "neutral", {"AF_NEUTRAL": "1"})
    r.wait_ready(1800)
    ref = [ask(r, b)["tokens"] for b in bodies]
    h = line(r, {"health": True})
    check("health has no new fields", not [k for k in h if k.startswith("af_")])
    check("changes are refused", "AF_ALLOW_RUNTIME_KNOBS" in line(r, {"af": "clear_prefixes"})["error"])
    check("score is refused", "AF_SCORE" in line(r, {"af": "score", "ids": [1, 2]})["error"])
    check("gap also needs AF_SCORE", "AF_SCORE" in line(r, {"af": "score", "ids": [1, 2], "gap": True})["error"])
    check("no line about the pair or changes in the logs", not [k for k in (0, 1) if "same engine with the same" in text(r, k) or "[af-ring]" in text(r, k)])
    r.stop()
    return ref


def end(r):
    codes = r.stop()
    bad = [l for n in (0, 1) for l in e2e.checker_lines(r.log(n))[0]]
    check("no checker error", not bad, codes if not bad else bad[:3])


def drain_checks(a, p):
    print("drain")
    r = start(a, "drain", {"AF_PAIR_CHECK": "1", "AF_HEALTH": "1", "AF_OP_RING": "1"})      # its own pair: an engine that can refuse requests does not take any again
    r.wait_ready(1800)
    t, slow = begin(r, e2e.req(p.make(42, 60), 60))
    d = line(r, {"af": "drain", "seconds": 0.1})
    check("drain waits no longer than asked", t.is_alive() and d["ok"] and d["idle"] is False, d)
    late = {"tokens": [], "at": []}
    if d["refusing"]:
        e2e.ask(r.sock, e2e.req(p.make(43, 20), 4), late)
        check("a new request is refused", not late["tokens"], late)
    d2 = line(r, {"af": "drain", "seconds": 600})
    t.join()
    check("drain lets the running request finish", d2 == {**d, "idle": True} and "done" in slow and len(slow["tokens"]) > 3, d2)
    end(r)


def mismatch(a, p):
    print("ranks that do not match")
    r = start(a, "mismatch", {"AF_PAIR_CHECK": "1"}, {"NC_MTP_THRESH": "0.25", "AF_HEALTH": "1"})
    t0 = time.time()
    while time.time() - t0 < 120 and len(r.dead()) < 2:
        time.sleep(0.2)
    check("both ranks stop at once", len(r.dead()) == 2 and all(q_.returncode == 1 for q_ in r.p), f"{[q_.poll() for q_ in r.p]} after {time.time() - t0:.0f} s")
    check("both name the differences", all("rank 0: NC_MTP_THRESH is not set | rank 1: NC_MTP_THRESH=0.25" in text(r, n) and "rank 0: AF_HEALTH=0 | rank 1: AF_HEALTH=1" in text(r, n) for n in (0, 1)))
    r.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--only", choices=("score", "long", "rest", "drain", "mismatch"), help="one part of the checks, without the neutral engine")
    ap.add_argument("--max-batch", type=int, default=512, help="rows per prefill chunk. The score of three chunks of 1024 needs more than the 4 GiB of the container")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped from outside"))
    p = e2e.Prompts(a.model)
    bodies = [e2e.req(p.make(1, 24), 24), e2e.req(p.make(2, 300), 12, 0.8, 11)]

    if a.only in ("long", "drain", "mismatch"):
        {"long": long_scores, "drain": drain_checks, "mismatch": mismatch}[a.only](a, p)
        return result()
    ref = None if a.only else neutral(a, bodies)
    print("everything on")
    r = start(a, "on", ON)
    r.wait_ready(1800)
    check("both ranks compared", all("both ranks run the same engine with the same settings" in text(r, k) for k in (0, 1)))
    out = [ask(r, b) for b in bodies]
    if ref:
        check("same tokens as the neutral engine", [o["tokens"] for o in out] == ref)
    ref = ref or [o["tokens"] for o in out]
    h0 = line(r, {"health": True})
    check("score gaps advertised", h0.get("af_score_gap") == 1)
    check("health fields", h0.get("af_admin") == 1 and h0["af_progress"] > 0 and h0["af_idle_ms"] >= 0 and h0["af_epoch"] == 0 and len(h0["af_digest"]) == 16, h0)

    if a.only in (None, "score"):
        score_checks(a, r, p, bodies[0]["prompt_ids"], ref[0])
    if a.only == "score":
        end(r)
        return result()

    # knobs
    print("knobs")
    check("unknown knob", "not a knob" in line(r, {"af": "knobs", "set": {"AF_NOPE": 1}})["error"])
    check("knob that needs a restart", "restart" in line(r, {"af": "knobs", "set": {"AF_HEALTH": 1, "AF_SCORE": 0}})["error"])
    # One that changes what decoding does, if this tree has it as a knob of this class. AF_HEALTH is on already, so it goes off
    reg = af_config.load_registry(os.path.join(ROOT, "include", "af_knobs.def"))
    fast = next((n for n in ("AF_MTP_CATCHUP_NOBCAST", "AF_GDP_PIPE2") if n in reg and (reg[n].klass, reg[n].numerics) == ("RUNTIME", "SAME_BITS")), "AF_HEALTH")
    val = 1 if fast != "AF_HEALTH" else 0
    k = line(r, {"af": "knobs", "set": {fast: val}})
    check("change", k["ok"] and k["epoch"] == 1 and k["digest"] != h0["af_digest"], k)
    if not k["ok"]:
        r.stop()
        return result()                                 # nothing below means anything then
    want = f'[af] knobs changed, rank %d "epoch":1,"digest":"{k["digest"]}" {fast}={val}'
    time.sleep(0.5)
    check("both ranks report it", all(want % n in text(r, n) for n in (0, 1)))
    q = line(r, {"af": "knobs"})
    check("query", q["ok"] and q["digest"] == k["digest"] and q["knobs"].get(fast) == (str(val) if val else None), q)
    check("same tokens after the change", [ask(r, b)["tokens"] for b in bodies] == ref)
    back = line(r, {"af": "knobs", "set": {fast: 1 - val}})
    check("back to the first digest", back["ok"] and back["digest"] == h0["af_digest"] and back["epoch"] == 2)

    # waiting for idle
    hot = ask(r, dict(bodies[1]))
    check("a repeated prompt uses the stored prefix", hot["done"]["cached_tokens"] > 0 and hot["tokens"] == ref[1], hot["done"]["cached_tokens"])
    t, slow = begin(r, e2e.req(p.make(40, 60), 60))
    e = line(r, {"af": "clear_prefixes", "seconds": 0.1})
    check("not idle in time", t.is_alive() and not e["ok"] and "not idle" in e["error"], e)
    e = line(r, {"af": "clear_prefixes", "seconds": 600})
    t.join()
    check("waits for the running request", e["ok"] and "done" in slow and len(slow["tokens"]) > 3, e)
    cold = ask(r, dict(bodies[1]))
    check("prefixes are gone, tokens stay", cold["done"]["cached_tokens"] == 0 and cold["tokens"] == ref[1])

    # the ring. The last request still flushes and stores its prefix after its reply, a change of a knob is answered by both ranks behind that
    line(r, {"af": "knobs", "set": {fast: 1 - val}})
    time.sleep(0.5)
    for q_ in r.p:
        os.kill(q_.pid, signal.SIGUSR2)
    t0 = time.time()
    while time.time() - t0 < 10 and not all("[af-ring] rank %d end" % n in text(r, n) for n in (0, 1)):
        time.sleep(0.1)
    verdict = op_ring.judge(text(r, 0), text(r, 1), op_ring.op_names(ROOT))
    check("command ring of an idle pair", verdict and "in step" in verdict[0], verdict)
    os.kill(r.p[1].pid, signal.SIGSTOP)                 # a hung worker: rank 0 is ahead
    t = threading.Thread(target=e2e.ask, args=(r.sock, e2e.req(p.make(41, 30), 4), {"tokens": [], "at": []}), daemon=True)
    t.start()
    time.sleep(3)
    h = line(r, {"health": True})
    os.kill(r.p[0].pid, signal.SIGUSR2)
    time.sleep(1)
    os.kill(r.p[1].pid, signal.SIGCONT)
    check("health answers while the worker hangs and shows no progress", h["active_sessions"] + h["pending_requests"] > 0 and h["af_idle_ms"] > 1000, h["af_idle_ms"])
    t.join(300)

    end(r)
    if a.only != "rest":
        for part in (long_scores, drain_checks, mismatch):
            part(a, p)
    return result()


if __name__ == "__main__":
    sys.exit(main())
