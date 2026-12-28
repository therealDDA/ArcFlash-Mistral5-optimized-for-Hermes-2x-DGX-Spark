#!/usr/bin/env python3
"""Runs the real engine binary as two emulated TP ranks and compares runs. Started by run_e2e.sh inside the dev container.

  e2e.py run --bin DIR --model DIR --out DIR [--scenarios a,b] [--set K=V ...]     one server start, one result directory
  e2e.py compare DIR_A DIR_B --model DIR                                           tokens, final hidden states, logits, checker reports
"""
import argparse, json, os, re, socket, struct, subprocess, sys, threading, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
D = 5632
REC = struct.Struct("<IiiiiiQQ")                        # AfTapRecord in include/af_tap.h
SCENARIOS = ["chat", "sampled", "prefix", "streams", "boundary", "long", "chunks"]     # run by default
EXTRA = ["cold", "cold2", "wide", "copy", "yield", "mix8", "nan"]


# ----------------------------------------------------------------------------------------------------------------------
# prompts
# ----------------------------------------------------------------------------------------------------------------------
class Prompts:
    """Deterministic token sequences: runs of the model's own next[] chain with random jumps, so that drafts can hit."""
    def __init__(self, model):
        t = json.load(open(os.path.join(model, "tiny.json")))
        self.next, self.vocab = t["next"], len(t["next"])
        self.damaged = "--nan-token" in t["argv"]

    def make(self, seed, n):
        rng = np.random.Generator(np.random.PCG64(seed))
        out, t = [1], int(rng.integers(16, self.vocab))
        while len(out) < n:
            out.append(t)
            t = self.next[t] if rng.random() < 0.8 else int(rng.integers(16, self.vocab))
        return out[:n]


def req(prompt, n, temp=0.0, seed=7, **kw):
    return dict(prompt_ids=prompt, max_tokens=n, temperature=temp, seed=seed, min_p=0.005, top_p=1.0, **kw)


def scenario(name, p, scale):
    """A list of waves. The requests of one wave are sent together, the next wave starts when all of them are done."""
    n = lambda x: max(2, int(x * scale))
    if name == "chat":                                  # short prompt, greedy (argmax verification)
        return [[req(p.make(1, 24), n(16))]]
    if name == "sampled":                               # MTP drafts, conditional graph, block verification
        return [[req(p.make(2, 40), n(24), 0.8, 11)], [req(p.make(3, 9), n(12), 0.3, 12)]]
    if name == "prefix":                                # publish, extend, exact hit, a second continuation of the same prefix
        a = p.make(4, 600)                              # ends inside a page, which both continuations have to copy
        return [[req(a, 4)], [req(a + p.make(5, 45)[1:], n(8), 0.8, 13)], [req(a, n(8))], [req(a + p.make(6, 60)[1:], n(8))]]
    if name == "streams":                               # packed prefill, then a long prompt joining running streams
        return [[req(p.make(7, 30), n(16), 0.8, 14), req(p.make(8, 75), n(16), 0.8, 15), req(p.make(9, 20), n(16), 0.8, 16), req(p.make(10, 420), n(8), 0.8, 17)],
                [req(p.make(11, 33), n(8)), req(p.make(12, 51), n(8), 0.7, 18)]]
    # The next three extend one another, so that a later one finds the prefix of the earlier one in the cache. Alone they start cold.
    base = lambda: p.make(13, 2040)
    if name == "boundary":                              # cold, two chunks, then decode across the 2,048 token limit where DSA selection starts
        return [[req(base(), n(14), 0.8, 19)]]
    if name == "long":                                  # prefill across the limit, DSA selection active in decode
        return [[req(base() + p.make(14, 81)[1:], n(8), 0.8, 20)]]
    if name == "chunks":                                # two chunks entirely behind the limit
        return [[req(base() + p.make(14, 81)[1:] + p.make(15, 1201)[1:], n(4))]]
    if name == "cold":                                  # the same length without a cached prefix
        return [[req(p.make(26, 3300), n(4))]]
    if name == "cold2":                                 # with --max-batch 2304: chunks of 2,304 and 2,096 rows, both long enough for AF_TP2_SEQ_TRUNK
        return [[req(p.make(39, 4400), n(4))]]
    if name == "wide":                                  # needs --max-batch 2048: one chunk of 2,048 rows behind a cached prefix (AF_TP2_SEQ_TRUNK)
        a = p.make(27, 260)
        return [[req(a, 2)], [req(a + p.make(28, 2049)[1:], n(4))]]
    if name == "copy":                                  # repeated text, one lane at a time: drafts copied from the prompt
        a = p.make(16, 60)
        return [[req(a + a[1:] + a[1:30], n(20))], [req(a + a[1:] + a[1:40], n(20), 0.8, 21)]]
    if name == "yield":                                 # a short request arrives while a long prompt is being read
        return [[req(p.make(17, 3400), n(4)), req(p.make(18, 60), n(8))]]
    if name == "mix8":                                  # needs --slots 8: greedy, sampled, repeating and short lanes together
        a = p.make(19, 50)
        return [[req(p.make(20, 2100), n(12), 0.8, 31), req(a + a[1:] + a[1:30], n(16), 0.8, 32), req(p.make(21, 25), n(16)), req(p.make(22, 2036), n(16), 0.7, 33),
                 req(p.make(23, 90), n(16), 0.8, 34), req(p.make(24, 12), n(16), 0.8, 35), req(a[:40] + a[1:40] + a[1:20], n(16)), req(p.make(25, 64), n(16), 1.0, 36)]]
    if name == "nan":                                   # the greedy reply to `a` has token 4019 in sixth place, see README for the damaged model
        a, n6 = p.make(1, 24), 16 if p.damaged else 6   # the healthy reply ends at the same token, so that its neighbours run in the same batches
        bad = lambda *x: req(a, n6, *x, may_fail=True)
        return [[req(p.make(2, 40), 24, 0.8, 11), bad(0.02, 20)],                                # sampled lanes: the fused graph for several lanes
                [req(a, 4)],                                                                     # nothing of the damaged request may be found
                [bad(), req(p.make(2, 40), 10, 0.8, 11), req(p.make(3, 9), 12, 0.3, 12)],        # greedy and sampled lanes: trunk and verify graph
                [bad(), req(p.make(7, 30), 10)],                                                 # greedy lanes only: another verifier
                [bad(0.02, 19)],                                                                 # one sampled lane: the conditional graph
                [req(a + [2988, 2161, 692, 307, 1173, 4019], 1, may_fail=True)], [req(a, 4)]]    # the row of the first token
    sys.exit(f"unknown scenario {name}, known: {', '.join(SCENARIOS + EXTRA)}")


# ----------------------------------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------------------------------
class Ranks:
    def __init__(self, a, env):
        self.out = a.out
        base = [os.path.join(a.bin, "main"), "--model-dir", a.model, "--tp", "2", "--master", "127.0.0.1", "--max-seq-len", str(a.max_seq_len),
                "--max-batch", str(a.max_batch), "--slots", str(a.slots), "--mtp", str(a.mtp)]
        if not a.no_pca:
            base += ["--pca-sidecar", os.path.join(a.model, "pca256.bin")]
        self.sock, self.p = "/tmp/engine.sock", []
        for r in (0, 1):
            e = dict(env, EMU_MANIFEST=os.path.join(env["EMU_CACHE"], f"rank{r}.txt"))
            if r:
                e.pop("AF_E2E_TAP", None)
            self.p.append(subprocess.Popen(base + ["--rank", str(r)] + (["--serve-socket", self.sock] if r == 0 else []), env=e,
                                           stdout=open(self.log(r), "wb"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))

    def log(self, r):
        return os.path.join(self.out, f"rank{r}.log")

    def dead(self):
        return [r for r in (0, 1) if self.p[r].poll() is not None]

    def wait_ready(self, limit):
        t0 = time.time()
        while time.time() - t0 < limit and not self.dead():
            if b"[daemon] Listening" in open(self.log(0), "rb").read():
                return time.time() - t0
            time.sleep(0.5)
        raise RuntimeError(f"rank {self.dead()} exited during start" if self.dead() else "start took too long")

    def peak_mb(self):
        try:
            return [int(re.search(r"VmHWM:\s+(\d+)", open(f"/proc/{p.pid}/status").read()).group(1)) // 1024 for p in self.p]
        except (OSError, AttributeError):
            return None

    def stop(self):
        for p in self.p:
            if p.poll() is None:
                p.terminate()                           # the emulator prints its summary and leaves with 124
        t0 = time.time()
        while time.time() - t0 < 20 and len(self.dead()) < 2:
            time.sleep(0.1)
        for p in self.p:
            if p.poll() is None:
                p.kill(); p.wait()
        return [p.returncode for p in self.p]


def ask(sock, body, out):
    t0 = time.time()
    try:
        with socket.socket(socket.AF_UNIX) as s:
            s.connect(sock); s.sendall(json.dumps(body).encode() + b"\n")
            for line in s.makefile("rb"):               # ends when a rank dies or is stopped
                m = json.loads(line)
                if "token" in m:
                    out["tokens"].append(m["token"]); out["at"].append(round(time.time() - t0, 2))
                elif m.get("done"):
                    out["done"] = m; break
                else:
                    out["error"] = m; break
    except OSError as e:
        out["error"] = str(e)
    out["wall_s"] = round(time.time() - t0, 2)


def container_mb():
    """Memory of the whole container: peak, now without file pages, and processes ended by the limit."""
    try:
        g = lambda f: open("/sys/fs/cgroup/" + f).read()
        stat = dict(l.split() for l in g("memory.stat").splitlines())
        return {"peak": int(g("memory.peak")) >> 20, "anon": int(stat["anon"]) >> 20, "shmem": int(stat["shmem"]) >> 20, "file": int(stat["file"]) >> 20,
                "oom_kill": int(re.search(r"oom_kill (\d+)", g("memory.events")).group(1))}
    except (OSError, KeyError, ValueError, AttributeError):
        return None


def checker_lines(path):
    err, warn, text = [], [], open(path, errors="replace").read().splitlines()
    for i, l in enumerate(text):
        if re.match(r"\[gpuemu\] (ERROR|fatal|signal)", l) or "process_vm_writev" in l:
            err.append("\n".join([l] + [x for x in text[i + 1:i + 3] if x.startswith("  ")]))
        elif l.startswith("[gpuemu] warning"):
            warn.append("\n".join([l] + [x for x in text[i + 1:i + 3] if x.startswith("  ")]))
    return err, warn


def cmd_run(a):
    env = dict(os.environ)
    env.update(AF_TINY_MODEL="1", NC_RDMA_PROXY_CPU="-1", AF_E2E_TAP=os.path.join(a.out, "tap.bin"))
    for k, v in (("NC_KV_POOL_PAGES", "160"), ("NC_SPARK_MEM_RESERVE_GIB", "5"), ("NC_PREFIX_GLOBAL_LRU", "8"), ("EMU_HANG_SEC", "900"), ("EMU_PROFILE", "1"), ("EMU_ON_ERROR", "continue"),
                 ("EMU_THREAD_ORDER", "rev"),           # warp 0 last: in the default order upstream's draft sampler loses a race every time, see README
                 ("EMU_FADD", "exact")):                # sums of atomicAdd(float) do not depend on the order of the blocks, so that equal engines give equal bits
        env.setdefault(k, v)
    knobs = {}
    for kv in a.set:
        k, _, v = kv.partition("=")
        env[k] = knobs[k] = v
    if env["AF_E2E_TAP"] == "":
        del env["AF_E2E_TAP"]
    os.makedirs(a.out, exist_ok=True)
    for f in ("tap.bin", "result.json"):
        if os.path.exists(os.path.join(a.out, f)):
            os.remove(os.path.join(a.out, f))
    res = {"knobs": knobs, "emu": {k: v for k, v in sorted(env.items()) if k.startswith("EMU_")}, "model": a.model, "scenarios": {}, "skipped": [], "problem": None}
    prompts, ranks, t0 = Prompts(a.model), Ranks(a, env), time.time()
    if env.get("EMU_TRANSLATE_ONLY") == "1":            # both ranks leave at the first kernel launch
        if any([p.wait() for p in ranks.p]):
            print("the engine ended before the first kernel launch, end of rank0.log:\n" + "\n".join("    " + l[:200] for l in open(ranks.log(0), errors="replace").read().splitlines()[-5:]))
            return 1
        print("\n".join(sorted(l for r in (0, 1) for l in open(ranks.log(r), errors="replace").read().splitlines() if "translated" in l) or ["nothing to translate"]))
        return 0
    try:
        res["start_s"] = round(ranks.wait_ready(a.start_limit), 1)
        print(f"  ready after {res['start_s']} s", flush=True)
        for name in a.scenarios.split(","):
            t1, waves = time.time(), []
            if a.budget and t1 - t0 > a.budget:
                res["skipped"].append(name); print(f"  {name:<9} skipped, the budget of {a.budget:.0f} s is used up", flush=True); continue
            for wave in scenario(name, prompts, a.scale):
                outs = [{"prompt_len": len(b["prompt_ids"]), "max_tokens": b["max_tokens"], "temperature": b["temperature"], "may_fail": b.pop("may_fail", False), "tokens": [], "at": []} for b in wave]
                th = [threading.Thread(target=ask, args=(ranks.sock, b, o), daemon=True) for b, o in zip(wave, outs)]
                for t in th:
                    t.start()
                    if a.serial:
                        t.join(a.limit)
                    elif len(th) > 1:
                        time.sleep(a.gap)               # arrival order is part of the scenario
                while any(t.is_alive() for t in th):
                    if ranks.dead():
                        raise RuntimeError(f"rank {ranks.dead()} exited during {name}")
                    if time.time() - t1 > a.limit:
                        raise RuntimeError(f"{name} did not finish within {a.limit} s")
                    time.sleep(0.1)
                waves.append(outs)
                bad = [o for o in outs if "done" not in o and not (o["may_fail"] and "numeric_fault" in str(o.get("error")))]
                if bad:
                    raise RuntimeError(f"{name}: request without an end: {bad[0].get('error')}")
            res["scenarios"][name] = {"wall_s": round(time.time() - t1, 1), "waves": waves}
            d = [o["done"] for w in waves for o in w if "done" in o]
            for o in (o for w in waves for o in w if "done" not in o):
                print(f"  {name}: a request ended after {len(o['tokens'])} tokens: {o['error']['error']}")
            print("  %-9s %7.1f s  %d requests, %d prompt tokens (%d cached), %d generated, MTP %d of %d drafts accepted" % (
                name, time.time() - t1, len(d), sum(x["prompt_tokens"] for x in d), sum(x["cached_tokens"] for x in d), sum(x["generated_tokens"] for x in d),
                sum(x["mtp_accepted"] for x in d), sum(x["mtp_drafted"] for x in d)), flush=True)
    except RuntimeError as e:
        res["problem"] = str(e)
    res["peak_mb"], res["container_mb"] = ranks.peak_mb(), container_mb()
    if (res["container_mb"] or {}).get("oom_kill"):
        res["problem"] = (res["problem"] or "a process was killed") + " (memory limit of the container reached, see EMU_MEM)"
    res["exit"], res["wall_s"] = ranks.stop(), round(time.time() - t0, 1)
    rep = [checker_lines(ranks.log(r)) for r in (0, 1)]
    res["checker_errors"], res["checker_warnings"] = [x[0] for x in rep], [x[1] for x in rep]
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    ne, nw = sum(map(len, res["checker_errors"])), sum(map(len, res["checker_warnings"]))
    bad_exit = [c for c in res["exit"] if c not in (0, 124)]
    print(f"  {res['wall_s']} s in total, peak memory {res['peak_mb']} MB, container {res['container_mb']}, checker errors {ne}, warnings {nw}, exit {res['exit']}" + (f"\n  PROBLEM: {res['problem']}" if res["problem"] else ""))
    for r in (0, 1):
        for l in (res["checker_errors"][r] + res["checker_warnings"][r])[:6]:
            print(f"  rank {r}: " + l[:600].replace("\n", "\n    "))
    if res["problem"]:
        for r in (0, 1):
            print(f"  --- end of rank{r}.log\n" + "\n".join("    " + l[:200] for l in open(ranks.log(r), errors="replace").read().splitlines() if not re.match(r"\s+[\d.]+ ms +\d+ x ", l))[-1500:])
    return 1 if res["problem"] or ne or bad_exit else 0


# ----------------------------------------------------------------------------------------------------------------------
# compare
# ----------------------------------------------------------------------------------------------------------------------
class Row:
    __slots__ = ("slot", "tokens", "token", "decode", "hash", "raw")


def read_tap(path):
    """prefix hash -> rows in order of computation"""
    out = {}
    if not os.path.exists(path):
        return out
    b, o = open(path, "rb").read(), 0
    while o + REC.size <= len(b):
        r = Row()
        magic, r.slot, r.tokens, r.token, n, r.decode, key, r.hash = REC.unpack_from(b, o)
        if magic != 0x50415441:
            sys.exit(f"{path}: bad record at {o}")
        r.raw = np.frombuffer(b, np.uint16, n, o + REC.size)
        o += REC.size + 2 * n
        out.setdefault(key, []).append(r)
    return out


def f32(raw):
    return (raw.astype(np.uint32) << 16).view(np.float32)


class RowDiff:
    """Collects differences of final hidden states and, for complete rows, of the logits they produce."""
    def __init__(self, head):
        self.head, self.same, self.diff, self.rel, self.full = head, 0, 0, 0.0, []

    def add(self, x, y):
        if x.hash == y.hash:
            self.same += 1
            return
        self.diff += 1
        if len(x.raw) != len(y.raw):
            n = min(len(x.raw), len(y.raw)); step = D // n
            u, v = f32(x.raw[::step] if len(x.raw) > n else x.raw), f32(y.raw[::step] if len(y.raw) > n else y.raw)
        else:
            u, v = f32(x.raw), f32(y.raw)
        rel = float(np.linalg.norm(u - v) / max(1e-30, np.linalg.norm(u)))
        self.rel = max(self.rel, rel if np.isfinite(rel) else np.inf)
        if len(x.raw) == len(y.raw) == D:
            self.full.append((x.tokens, u, v))

    def report(self, what):
        n = self.same + self.diff
        if not n:
            return f"  {what}: no common rows"
        s = f"  {what}: {self.same} of {n} rows bit identical"
        if self.diff:
            s += f", largest relative difference of a hidden state {self.rel:.3g}"
        if self.full and self.head is not None:
            a, b = (np.stack([x[i] for x in self.full]).astype(np.float64) @ self.head.T.astype(np.float64) for i in (1, 2))
            d = np.abs(a - b)
            la, lb = (z - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)) - z.max(1, keepdims=True) for z in (a, b))
            kl = (np.exp(la) * (la - lb)).sum(1)
            flip = (a.argmax(1) != b.argmax(1))
            i = int(d.max(1).argmax())
            s += (f"\n    logits of {len(d)} differing decode rows: largest difference {d.max():.4g} (prefix of {self.full[i][0]} tokens), mean {d.mean():.3g}, "
                  f"top token changes in {int(flip.sum())} rows, largest KL {kl.max():.3g}")
        return s


def cmd_compare(a):
    ra, rb = (json.load(open(os.path.join(d, "result.json"))) for d in (a.a, a.b))
    rc, head, rows = 0, None, 0
    print(f"A {a.a}  {ra['knobs']}\nB {a.b}  {rb['knobs']}")
    for n, r in (("A", ra), ("B", rb)):
        if r["problem"]:
            print(f"  {n} is incomplete: {r['problem']}"); rc = 2
    if not set(ra["scenarios"]) & set(rb["scenarios"]):
        print("  no common scenario"); rc = 2
    for name in ra["scenarios"]:
        if name not in rb["scenarios"]:
            print(f"  {name}: not run in B"); continue
        la, lb = ([o for w in r["scenarios"][name]["waves"] for o in w] for r in (ra, rb))
        for i, (x, y) in enumerate(zip(la, lb)):
            t = f"  {name}[{i}] prompt {x['prompt_len']:>4}, temperature {x['temperature']}: "
            if "done" in x and "done" not in y and y["tokens"] == x["tokens"][:len(y["tokens"])]:      # scenario nan, the model of B has the damaged token
                print(t + f"B ends with an error after {len(y['tokens'])} tokens, which are those of A")
                continue
            if "done" not in x or "done" not in y:
                print(t + "one of the two ended with an error"); rc = max(rc, 1)
                continue
            if x["tokens"] == y["tokens"]:
                s = f"{len(x['tokens'])} tokens identical"
            else:
                k = next((j for j, (u, v) in enumerate(zip(x["tokens"], y["tokens"])) if u != v), min(len(x["tokens"]), len(y["tokens"])))
                s = f"FIRST DIVERGENCE at token {k} (position {x['prompt_len'] + k}): {x['tokens'][k:k + 4]} against {y['tokens'][k:k + 4]}"; rc = max(rc, 1)
            q = lambda o: "%d/%d/%d" % (o["done"]["mtp_cycles"], o["done"]["mtp_accepted"], o["done"]["mtp_drafted"])
            c = "" if x["done"]["cached_tokens"] == y["done"]["cached_tokens"] else f", cached {x['done']['cached_tokens']} against {y['done']['cached_tokens']}"
            print(t + s + c + ("" if q(x) == q(y) else f", MTP cycles/accepted/drafted {q(x)} against {q(y)}"))
    if a.model and os.path.exists(os.path.join(a.model, "model.safetensors")):
        from make_tiny import lm_head
        head = lm_head(a.model)
    ta, tb = read_tap(os.path.join(a.a, "tap.bin")), read_tap(os.path.join(a.b, "tap.bin"))
    for dec, what in ((0, "prefill"), (1, "decode ")):
        d = RowDiff(head)
        for k in ta:
            u, v = [r for r in ta[k] if r.decode == dec], [r for r in tb.get(k, ()) if r.decode == dec]
            for x, y in zip(u, v):
                d.add(x, y)
        print(d.report(f"{what} rows, A against B"))
        rows += d.diff
        if d.diff:
            rc = max(rc, 1) if a.strict else rc
    for n, t in (("A", ta), ("B", tb)):
        d = RowDiff(head)
        for k in t:
            for y in t[k][1:]:
                d.add(t[k][0], y)
        print(d.report(f"rows {n} computed more than once (cached prefix, other batch, prefill against decode)"))
    for n, r in (("A", ra), ("B", rb)):
        e, w = sum(map(len, r["checker_errors"])), sum(map(len, r["checker_warnings"]))
        print(f"  checker {n}: {e} errors, {w} warnings, exit {r['exit']}, {r['wall_s']} s")
        if e:
            rc = 2
    new = [l for r in (0, 1) for l in rb["checker_errors"][r] + rb["checker_warnings"][r] if l not in ra["checker_errors"][r] + ra["checker_warnings"][r]]
    nw = [sum(map(len, r["checker_warnings"])) for r in (ra, rb)]
    if nw[1] > nw[0]:
        print(f"  B has {nw[1] - nw[0]} warnings more than A"); rc = 2
    for l in new[:12]:
        print("  only in B: " + l[:600].replace("\n", "\n    "))
    print({0: "RESULT: same tokens, " + (f"{rows} hidden states differ" if rows else "same hidden states"), 1: "RESULT: DIFFERENT", 2: "RESULT: FAILED"}[rc])
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--bin", required=True); r.add_argument("--model", required=True); r.add_argument("--out", required=True)
    r.add_argument("--scenarios", default=",".join(SCENARIOS)); r.add_argument("--set", action="append", default=[], metavar="K=V")
    r.add_argument("--max-seq-len", type=int, default=16384); r.add_argument("--max-batch", type=int, default=1024)
    r.add_argument("--slots", type=int, default=4); r.add_argument("--mtp", type=int, default=3); r.add_argument("--no-pca", action="store_true")
    r.add_argument("--scale", type=float, default=1.0, help="factor on the number of generated tokens")
    r.add_argument("--gap", type=float, default=0.05, help="seconds between the requests of a wave")
    r.add_argument("--serial", action="store_true", help="send the requests of a wave one after the other")
    r.add_argument("--budget", type=float, default=0, help="start no further scenario after this many seconds")
    r.add_argument("--limit", type=float, default=3600, help="seconds per scenario"); r.add_argument("--start-limit", type=float, default=1800)
    c = sp.add_parser("compare")
    c.add_argument("a"); c.add_argument("b"); c.add_argument("--model"); c.add_argument("--strict", action="store_true", help="also fail when a hidden state differs")
    a = ap.parse_args()
    sys.exit(cmd_run(a) if a.cmd == "run" else cmd_compare(a))


if __name__ == "__main__":
    main()
