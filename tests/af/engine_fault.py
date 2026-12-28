#!/usr/bin/env python3
"""The real engine binary as two emulated ranks: kill, stop or pause one of them while requests are running.

Needs tools/tinymodel (tiny checkpoint and runner) and runs inside the dev container that run_e2e.sh starts, after
`tools/tinymodel/run_e2e.sh run base` has built the engine and the checkpoint:

  python3 tests/af/engine_fault.py --bin build/e2e --model /e2e/models/small-<hash> --out build/e2e/fault [case ...]

Checked per case: the clients get a final error line, no wrong token leaves the engine (what arrived is a prefix of an undisturbed
run), and both processes end with the expected code in bounded time. A short pause must change nothing at all; that case uses one
greedy request, because the batches of several requests, and with them sampled tokens, depend on timing.
"""
import argparse, os, signal, sys, threading, time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "tinymodel"))
import e2e

LOST, DEAD = 75, -signal.SIGKILL
#        who, signal, resume after s, exit codes, seconds until both are gone, requests are running
CASES = {
    "kill_worker":  (1, signal.SIGKILL, None, (LOST, DEAD), 6, True),
    "kill_master":  (0, signal.SIGKILL, None, (DEAD, LOST), 6, True),
    "idle_kill":    (1, signal.SIGKILL, None, (LOST, DEAD), 6, False),
    "stop_worker":  (1, signal.SIGSTOP, None, (LOST, LOST), 12, True),
    "pause_worker": (1, signal.SIGSTOP, 1.5, None, None, True),
}


def requests(p):
    return [e2e.req(p.make(1, 24), 24), e2e.req(p.make(2, 40), 32, 0.8, 11), e2e.req(p.make(7, 60), 24, 0.8, 14)], [e2e.req(p.make(20, 24), 40)]


def start(a, name):
    out = os.path.join(a.out, name)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, AF_TINY_MODEL="1", NC_RDMA_PROXY_CPU="-1", AF_RDMA_SILENT_MS="4000", AF_RDMA_STALL_MS="120000", AF_RDMA_SELFTEST_MS="300000")
    env.pop("AF_E2E_TAP", None)
    # As e2e.py run. EMU_FADD=exact is what makes two undisturbed runs give the same tokens: some kernels add floats with atomicAdd
    # in the order in which the blocks come. Needs the emulator of stream e2e (6b6810d).
    for k, v in (("NC_KV_POOL_PAGES", "160"), ("NC_SPARK_MEM_RESERVE_GIB", "5"), ("NC_PREFIX_GLOBAL_LRU", "8"), ("EMU_HANG_SEC", "900"), ("EMU_ON_ERROR", "continue"),
                 ("EMU_THREAD_ORDER", "rev"), ("EMU_FADD", "exact")):
        env.setdefault(k, v)
    r = e2e.Ranks(SimpleNamespace(bin=a.bin, model=a.model, out=out, max_seq_len=16384, max_batch=1024, slots=4, mtp=3, no_pca=False), env)
    print(f"  {name}: ready after {r.wait_ready(1800):.0f} s", flush=True)
    return r


def send(r, bodies):
    outs = [{"tokens": [], "at": []} for _ in bodies]
    th = [threading.Thread(target=e2e.ask, args=(r.sock, b, o), daemon=True) for b, o in zip(bodies, outs)]
    for t in th:
        t.start()
        time.sleep(0.05)
    return outs, th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("cases", nargs="*", default=[])
    a = ap.parse_args()
    (many, one), failed = requests(e2e.Prompts(a.model)), 0

    names = [c for c in a.cases or CASES if c != "reference"]     # "reference" alone: only the undisturbed run

    def undisturbed(label, waves):
        r, got = start(a, label), []
        for bodies in waves:
            ref, th = send(r, bodies)
            for t in th:
                t.join()
            if any("done" not in o for o in ref):
                r.stop()
                sys.exit(f"the undisturbed run failed: {ref}")
            got.append([o["tokens"] for o in ref])
            print(f"  {label}: {[len(t) for t in got[-1]]} tokens, checker errors so far {sum(len(e2e.checker_lines(r.log(k))[0]) for k in (0, 1))}", flush=True)
        r.stop()
        return got

    refs = undisturbed("reference", [one] if names and all(CASES[c][2] is not None for c in names) else [one, many])

    for name in names:
        who, sig, resume, codes, limit, busy = CASES[name]
        bodies, ref = (one, refs[0]) if resume is not None else (many, refs[1])
        r = start(a, name)
        outs, th = send(r, bodies) if busy else ([], [])
        while busy and sum(len(o["tokens"]) for o in outs) < 12 and any(t.is_alive() for t in th):
            time.sleep(0.002)
        t0 = time.time()
        os.kill(r.p[who].pid, sig)
        problems, info, differ = [], "", False
        if resume is not None:
            time.sleep(resume)
            os.kill(r.p[who].pid, signal.SIGCONT)
            for t in th:
                t.join(600)
            if [o["tokens"] for o in outs] != ref or any("done" not in o for o in outs):
                problems.append(f"tokens differ from the undisturbed run: {[o['tokens'] for o in outs]} against {ref}")
                differ = True
            if r.dead():
                problems.append(f"rank {r.dead()} ended")
            r.stop()
            if differ and undisturbed("control", [one])[0] != ref:
                problems.append("two undisturbed runs differ as well: this says nothing about the pause")
            info = f"{len(ref[0])} tokens, no alarm"
        else:
            other, end = 1 - who, {}
            while len(end) < 2 and time.time() - t0 < 60:
                for k in (0, 1):
                    if k not in end and r.p[k].poll() is not None:
                        end[k] = time.time() - t0
                        if k == other and sig == signal.SIGSTOP:
                            os.kill(r.p[who].pid, signal.SIGCONT)      # it has to notice the loss as soon as it runs again
                time.sleep(0.002)
            hung = [k for k in (0, 1) if k not in end]
            for k in hung:
                r.p[k].kill(); r.p[k].wait()
            for t in th:
                t.join(10)
            got = tuple(p.returncode for p in r.p)
            if hung or got != codes:
                problems.append(f"exit codes {got} instead of {codes}" + (f", rank {hung} never ended" if hung else ""))
            elif max(end.values()) > limit:
                problems.append(f"took {max(end.values()):.1f} s, limit {limit} s")
            if [x for x, y in zip(outs, ref) if x["tokens"] != y[:len(x["tokens"])]]:
                problems.append("a wrong token reached a client")
            if who != 0 and [o for o in outs if "done" not in o and "other rank" not in str(o.get("error"))]:
                problems.append(f"a client got no error line: {[o.get('error') for o in outs]}")
            info = f"exit codes {got}, both gone after {max(list(end.values()) or [0]):.2f} s, tokens before the end {[len(o['tokens']) for o in outs]} of {[len(t) for t in ref]}"
        failed += bool(problems)
        print(f"[{'FAIL' if problems else 'PASS'}] {name}: {info}" + "".join("\n    " + p for p in problems), flush=True)
        if problems:
            for k in (0, 1):
                print(f"  --- end of rank{k}.log\n" + "\n".join("    " + l[:200] for l in open(r.log(k), errors="replace").read().splitlines()[-25:]))
    print("ALL PASSED" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
