#!/usr/bin/env python3
"""Session files (AF_SESSION_DISK=1) with the real engine binary as two emulated ranks: a prefix is stored, both ranks end, two new
ones read it and go on. The tokens and the bits of every hidden state have to be those of one engine that kept the prefix in RAM.

Needs tools/tinymodel (tiny checkpoint and runner) and runs inside the dev container that run_e2e.sh starts, after
`tools/tinymodel/run_e2e.sh build` has built the engine:

  python3 tests/af/session_e2e.py --bin build/e2e --model /e2e/models/small-<hash> --out build/e2e/session \
    --files /e2e/session-files [--life ram,store,read] [--split]

--split: the same with split K/V (AF_KV_SPLIT=2), where each rank stores its own half.
"""
import argparse
import json
import os
import shutil
import signal
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tests", "af"))
import admin_e2e as admin
import e2e
from admin_e2e import ask, check, line, start


def end(r):
    """SIGTERM to rank 0, as the launcher does. It stops rank 1."""
    r.p[0].send_signal(signal.SIGTERM)
    t0 = time.time()
    while time.time() - t0 < 60 and len(r.dead()) < 2:
        time.sleep(0.1)
    codes = r.stop()
    bad = [l for n in (0, 1) for l in e2e.checker_lines(r.log(n))[0]]
    check("both ranks end, no checker error", codes == [0, 0] and not bad, codes if not bad else bad[:3])


def said(r):
    return [l for n in (0, 1) for l in open(r.log(n), errors="replace").read().splitlines() if l.startswith("[session]")]


def settled(r, count, limit=120):
    """Waits until something was written or read (`count`) and no job is left. The engine is idle, so it has to do that by itself."""
    t0 = time.time()
    while True:
        d = line(r, {"health": True}).get("session_disk")
        if time.time() - t0 > limit or (d and d["ready"] and d["jobs"] == 0 and d[count] > 0):
            return d
        time.sleep(0.2)


def begin(a, life, env):
    print({"ram": "one engine, the prefix stays in RAM", "store": "an engine stores the prefix", "read": "the next engine reads it"}[life], flush=True)
    r = start(a, life, env)
    print(f"  ready after {r.wait_ready(1800):.0f} s", flush=True)
    return r


def save(a, life, replies):
    with open(os.path.join(a.out, life, "result.json"), "w") as f:
        json.dump([{"tokens": x["tokens"], "cached": x["done"]["cached_tokens"]} for x in replies], f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", required=True, help="directory for the session files, on a local file system")
    ap.add_argument("--life", default="ram,store,read", help="which engines to start. Results of the others are taken from --out")
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--both", action="store_true", help="the engine that stores the prefix also goes on from RAM, in place of the first one (saves a start)")
    ap.add_argument("--max-batch", type=int, default=1024)
    a = ap.parse_args()

    p = e2e.Prompts(a.model)
    head = p.make(51, 600)  # ends inside a page
    first = e2e.req(head, 4)
    later = [e2e.req(head + p.make(52, 45)[1:], 8, 0.8, 13), e2e.req(head + p.make(53, 330)[1:], 8)]
    both = {"NC_PREFIX_GLOBAL_LRU": "12", "EMU_FADD": "exact", "EMU_THREAD_ORDER": "rev", "EMU_ON_ERROR": "continue"}
    if a.split:
        both.update(AF_KV_SPLIT="2", AF_KV_SPLIT_DECODE="0")
    disk = dict(both, AF_SESSION_DISK="1", AF_SESSION_DIR=a.files, AF_SESSION_DISK_GIB="1", AF_SESSION_DISK_FLOOR_GIB="0", AF_SESSION_DISK_MIN="256",
                AF_SESSION_MIN_GAIN="64", AF_SESSION_STAGING_MIB="32", AF_SESSION_RESTORE_MS="600000", AF_SESSION_FLUSH_MS="20000")
    lives = a.life.split(",")

    if "ram" in lives and not a.both:
        r = begin(a, "ram", both)
        ask(r, dict(first))
        got = [ask(r, dict(b)) for b in later]
        save(a, "ram", got)
        check("the prefix was found in RAM", all(x["done"]["cached_tokens"] == len(head) for x in got), [x["done"]["cached_tokens"] for x in got])
        check("no session files with the tier off", "session_disk" not in line(r, {"health": True}))
        end(r)

    if "store" in lives:
        shutil.rmtree(a.files, ignore_errors=True)
        os.makedirs(a.files, mode=0o700)
        r = begin(a, "store", dict(disk, AF_SESSION_MIN_GAIN="4096") if a.both else disk)  # then only the first prefix is stored
        ask(r, dict(first))
        if a.both:
            got = [ask(r, dict(b)) for b in later]
            os.makedirs(os.path.join(a.out, "ram"), exist_ok=True)
            save(a, "ram", got)
            shutil.copy(r.tap, os.path.join(a.out, "ram", "tap.bin"))
            check("the prefix was found in RAM", all(x["done"]["cached_tokens"] == len(head) for x in got), [x["done"]["cached_tokens"] for x in got])
        d = settled(r, "writes_total")
        check("stored", d and d["writes_total"] > 0 and d["write_failures_total"] == 0, d)
        end(r)
        files = [os.path.join(x, f) for x, _, fs in os.walk(a.files) for f in fs if f.endswith((".afs", ".afc"))]
        check("each rank has its files", {f.split("/rank")[1][0] for f in files} == {"0", "1"}, f"{len(files)} files, {sum(map(os.path.getsize, files)) / 1e6:.1f} MB")

    if "read" in lives:
        r = begin(a, "read", disk)
        t0 = time.time()
        while not (line(r, {"health": True}).get("session_disk") or {}).get("ready") and time.time() - t0 < 60:
            time.sleep(0.2)
        got = [ask(r, dict(b)) for b in later]
        save(a, "read", got)
        d = settled(r, "restores_total")
        check("read once, then in RAM", d and d["restores_total"] == 1 and d["restore_failures_total"] == 0, d)
        check("as many cached tokens as in RAM", all(x["done"]["cached_tokens"] == len(head) for x in got), [x["done"]["cached_tokens"] for x in got])
        end(r)
        want = os.path.join(a.out, "ram", "result.json")
        if os.path.exists(want):
            want = json.load(open(want))
            check("the same tokens", [x["tokens"] for x in got] == [x["tokens"] for x in want], [len(x["tokens"]) for x in got])
        ram, tap = e2e.read_tap(os.path.join(a.out, "ram", "tap.bin")), e2e.read_tap(r.tap)
        rows = [(x, y) for k in tap for x, y in zip(ram.get(k, ()), tap[k])]
        n, same = sum(map(len, tap.values())), sum(x.token == y.token and x.hash == y.hash for x, y in rows)
        check("the same bits in every hidden state", n > 0 and same == len(rows) == n, f"{same} of {n} rows, {sum(x.decode for v in tap.values() for x in v)} of them in decode")
        for l in said(r):
            print("    " + l)
    print("session e2e:", "FAILED " + ", ".join(admin.FAILED) if admin.FAILED else "passed")
    return 1 if admin.FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
