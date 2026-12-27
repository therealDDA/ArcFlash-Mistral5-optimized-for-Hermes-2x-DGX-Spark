#!/usr/bin/env python3
"""The socket commands, the pair check, the command ring and the health fields with the real engine binary as two emulated ranks.

Needs tools/tinymodel (tiny checkpoint and runner) and runs inside the dev container that run_e2e.sh starts, after
`tools/tinymodel/run_e2e.sh run base` has built the engine and the checkpoint:

  python3 tests/af/admin_e2e.py --bin build/e2e --model /e2e/models/small-<hash> --out build/e2e/admin
"""
import argparse, json, math, os, signal, socket, sys, threading, time
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "tinymodel"))
sys.path.insert(0, os.path.join(ROOT, "arcflash", "lib"))
import e2e
import op_ring
from make_tiny import lm_head

FAILED = []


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
        r = e2e.Ranks(SimpleNamespace(bin=a.bin, model=a.model, out=out, max_seq_len=16384, max_batch=2048, slots=4, mtp=3, no_pca=False), env)
    finally:
        e2e.subprocess.Popen = popen
    r.tap = tap
    return r


def line(r, body):
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(r.sock)
        s.sendall(json.dumps(body).encode() + b"\n")
        return json.loads(s.makefile("rb").readline())


def ask(r, body):
    out = {"tokens": [], "at": []}
    e2e.ask(r.sock, body, out)
    if "done" not in out:
        raise SystemExit(f"request failed: {out}")
    return out


def text(r, k):
    return open(r.log(k), errors="replace").read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = e2e.Prompts(a.model)
    bodies = [e2e.req(p.make(1, 24), 24), e2e.req(p.make(2, 300), 12, 0.8, 11)]

    print("neutral engine")
    r = start(a, "neutral", {"AF_NEUTRAL": "1"})
    r.wait_ready(1800)
    ref = [ask(r, b)["tokens"] for b in bodies]
    h = line(r, {"health": True})
    check("health has no new fields", not [k for k in h if k.startswith("af_")])
    check("changes are refused", "AF_ALLOW_RUNTIME_KNOBS" in line(r, {"af": "clear_prefixes"})["error"])
    check("score is refused", "AF_SCORE" in line(r, {"af": "score", "ids": [1, 2]})["error"])
    check("no line about the pair or changes in the logs", not [k for k in (0, 1) if "same engine with the same" in text(r, k) or "[af-ring]" in text(r, k)])
    r.stop()

    print("everything on")
    r = start(a, "on", {"AF_PAIR_CHECK": "1", "AF_HEALTH": "1", "AF_OP_RING": "1", "AF_ALLOW_RUNTIME_KNOBS": "1", "AF_SCORE": "1"})
    r.wait_ready(1800)
    check("both ranks compared", all("both ranks run the same engine with the same settings" in text(r, k) for k in (0, 1)))
    out = [ask(r, b) for b in bodies]
    check("same tokens as the neutral engine", [o["tokens"] for o in out] == ref)
    h0 = line(r, {"health": True})
    check("health fields", h0.get("af_admin") == 1 and h0["af_progress"] > 0 and h0["af_idle_ms"] >= 0 and h0["af_epoch"] == 0 and len(h0["af_digest"]) == 16, h0)

    # score: against the greedy run and against hidden states times the LM head, computed by numpy
    P, G = bodies[0]["prompt_ids"], ref[0]
    ids = P + G
    s = line(r, {"af": "score", "ids": ids, "top": True})
    check("a stored prefix is reported, not guessed", not s["ok"] and "stored prefix" in s["error"], s.get("error"))
    c = line(r, {"af": "clear_prefixes"})
    check("clear_prefixes", c["ok"] and c["cleared"] > 0, c)
    s = line(r, {"af": "score", "ids": ids, "top": True})
    check("score", s["ok"] and s["scored"] == len(ids) - 1 and len(s["nll"]) == len(ids) - 1 and all(math.isfinite(x) for x in s["nll"]), s.get("mean_nll"))
    same = sum(x == y for x, y in zip(s["top"][len(P) - 1:], G))
    check("most likely tokens are the greedy ones", same >= len(G) - 1, f"{same} of {len(G)}")
    head, tap = lm_head(a.model), e2e.read_tap(r.tap)
    rows = {}
    for rec in (x for v in tap.values() for x in v):
        if len(rec.raw) == e2e.D and rec.decode and len(P) < rec.tokens < len(ids) and rec.token == ids[rec.tokens - 1]:
            rows.setdefault(rec.tokens, rec)
    err = []
    for n, rec in rows.items():
        z = e2e.f32(rec.raw).astype(np.float64) @ head.T.astype(np.float64)
        m = z.max()
        err.append(abs((np.log(np.exp(z - m).sum()) + m - z[ids[n]]) - s["nll"][n - 1]))
    check("same likelihood as numpy from the decode rows", len(err) >= 8 and max(err) < 0.02, f"{len(err)} rows, largest difference {max(err or [9]):.3g}")
    line(r, {"af": "clear_prefixes"})
    check("same bits twice", line(r, {"af": "score", "ids": ids, "top": True})["nll"] == s["nll"])
    long = p.make(14, 4500)
    s = line(r, {"af": "score", "ids": long})
    chain = [x for x, (u, v) in zip(s.get("nll", []), zip(long, long[1:])) if p.next[u] == v]
    jump = [x for x, (u, v) in zip(s.get("nll", []), zip(long, long[1:])) if p.next[u] != v]
    check("three chunks", s["ok"] and s["scored"] == 4499 and np.mean(chain) + 1 < np.mean(jump), f"expected next token {np.mean(chain):.2f}, random jump {np.mean(jump):.2f} nats" if s["ok"] else s)
    others = [line(r, {"af": "score", "ids": x}) for x in ([1], [1, 10**6], [])]
    check("bad ids are refused", not any(x["ok"] for x in others))
    four = [{} for _ in range(3)]
    th = [threading.Thread(target=lambda o, k: o.update(line(r, {"af": "score", "ids": p.make(30 + k, 150 + 40 * k)})), args=(o, k)) for k, o in enumerate(four)]
    for t in th: t.start()
    for t in th: t.join()
    line(r, {"af": "clear_prefixes"})
    alone = [line(r, {"af": "score", "ids": p.make(30 + k, 150 + 40 * k)}) for k in range(3)]
    d = max(abs(x - y) for u, v in zip(four, alone) for x, y in zip(u["nll"], v["nll"]))
    check("three at once like one after the other", d < 0.02, f"largest difference {d:.3g}")

    # knobs
    print("knobs")
    check("unknown knob", "not a knob" in line(r, {"af": "knobs", "set": {"AF_NOPE": 1}})["error"])
    check("knob that needs a restart", "restart" in line(r, {"af": "knobs", "set": {"AF_HEALTH": 1, "AF_SCORE": 0}})["error"])
    fast = "AF_MOE_EPI_FAST" if "AF_MOE_EPI_FAST" in open(os.path.join(ROOT, "include", "af_knobs.def")).read() else "AF_HEALTH"
    val = 1 if fast != "AF_HEALTH" else 0
    k = line(r, {"af": "knobs", "set": {fast: val}})
    check("change", k["ok"] and k["epoch"] == 1 and k["digest"] != h0["af_digest"], k)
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
    slow = {"tokens": [], "at": []}
    t = threading.Thread(target=e2e.ask, args=(r.sock, e2e.req(p.make(40, 60), 120), slow))
    t.start()
    while len(slow["tokens"]) < 3 and t.is_alive():
        time.sleep(0.01)
    d0 = line(r, {"af": "drain", "seconds": 0.1})
    e = line(r, {"af": "clear_prefixes", "seconds": 0.1})
    busy = t.is_alive()
    check("not idle in time", busy and d0["idle"] is False and not e["ok"] and "not idle" in e["error"], (d0, e))
    e = line(r, {"af": "clear_prefixes", "seconds": 600})
    t.join()
    check("waits for the running request", e["ok"] and "done" in slow and len(slow["tokens"]) > 3, e)
    check("drain", line(r, {"af": "drain", "seconds": 60}) == {"ok": True, "idle": True, "refusing": d0["refusing"]}, d0)
    if not d0["refusing"]:
        cold = ask(r, dict(bodies[1]))
        check("prefixes are gone, tokens stay", cold["done"]["cached_tokens"] == 0 and cold["tokens"] == ref[1])

    # the ring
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
    codes = r.stop()
    bad = [l for n in (0, 1) for l in e2e.checker_lines(r.log(n))[0]]
    check("no checker error", not bad, codes if not bad else bad[:3])

    print("ranks that do not match")
    r = start(a, "mismatch", {"AF_PAIR_CHECK": "1"}, {"NC_MTP_THRESH": "0.25", "AF_HEALTH": "1"})
    t0 = time.time()
    while time.time() - t0 < 120 and len(r.dead()) < 2:
        time.sleep(0.2)
    check("both ranks stop at once", len(r.dead()) == 2 and all(q_.returncode == 1 for q_ in r.p), f"{[q_.poll() for q_ in r.p]} after {time.time() - t0:.0f} s")
    check("both name the differences", all("rank 0: NC_MTP_THRESH is not set | rank 1: NC_MTP_THRESH=0.25" in text(r, n) and "rank 0: AF_HEALTH=0 | rank 1: AF_HEALTH=1" in text(r, n) for n in (0, 1)))
    r.stop()

    print("ALL PASSED" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
