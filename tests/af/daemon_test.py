#!/usr/bin/env python3
"""The real daemon (src/main.cpp) with the toy model of toy_engine.cpp: stop signal, clients that leave, impossible prompts, and
session files that outlive the process.

usage: daemon_test.py build/sched/sched_daemon     (see sched.mk)
Every check runs with its fix off, where it has to fail, and with it on.
"""
import json
import os
import random
import signal
import socket
import subprocess
import sys
import tempfile
import time

BIN = os.path.abspath(sys.argv[1])
bad = 0


def words(seed, n):
    r = random.Random(seed)
    return [100 + r.randrange(800) for _ in range(n)]


class Daemon:
    def __init__(self, model="toy", **env):
        self.dir = tempfile.mkdtemp()
        self.path = self.dir + "/s"
        e = dict(os.environ, EMU_STREAMS="async", **env)
        self.log = open(self.dir + "/log", "w+")
        self.p = subprocess.Popen([BIN, "--model-dir", model, "--serve-socket", self.path, "--slots", "2", "--max-seq-len", "16384",
                                   "--max-batch", "4096"], stdout=self.log, stderr=subprocess.STDOUT, env=e)
        for _ in range(400):
            try:
                self.health()
                return
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("the daemon did not start: " + self.output())

    def output(self):
        self.log.flush()
        return open(self.dir + "/log").read()[-2000:]

    def connect(self, msg):
        s = socket.socket(socket.AF_UNIX)
        s.settimeout(20)
        s.connect(self.path)
        s.sendall(json.dumps(msg).encode() + b"\n")
        return s

    def health(self):
        return next(lines(self.connect({"health": 1})))

    def ask(self, prompt, timeout=20.0, **kw):
        s = self.connect({"prompt_ids": prompt, "max_tokens": 8, "temperature": 0, "stop_ids": [2], **kw})
        s.settimeout(timeout)
        return s

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait()


def lines(s):
    buf = b""
    while True:
        try:
            d = s.recv(65536)
        except socket.timeout:
            yield {"timeout": True}
            return
        if not d:
            return
        buf += d
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield json.loads(line)


def last(s):
    out = {}
    for out in lines(s):
        pass
    return out


def check(name, off_env, fn, on_env={}):
    global bad
    for env, want in ((off_env, False), (on_env, True)):
        d = Daemon(**{"TOY_SLOW_US": SLOW.get(fn, "0"), **env})
        try:
            ok, text = fn(d)
        finally:
            d.close()
        good = ok == want
        bad += not good
        print(f"{'ok   ' if good else 'WRONG'} {name:12} {' '.join(f'{k}={v}' for k, v in env.items()) or 'fix on':34} {text}", flush=True)
        if not good:
            print(d.output())


def sigterm(d):
    a = d.ask(words(1, 500), max_tokens=12000, stop_ids=[])
    b = d.ask(words(2, 500), max_tokens=12000, stop_ids=[])
    replies = [lines(a), lines(b)]
    for r in replies:
        next(r)  # both slots are taken, so the next request waits in the queue
    replies.append(lines(d.ask(words(3, 500))))
    time.sleep(0.3)
    d.p.send_signal(signal.SIGTERM)
    ends = [None] * 3
    for i, src in enumerate(replies):
        for ends[i] in src:
            pass
    try:
        rc = d.p.wait(15)
    except subprocess.TimeoutExpired:
        rc = "still running"
    told = [bool(e) and str(e.get("error", "")).startswith("shutting_down") for e in ends]
    return rc == 0 and all(told), f"exit status {rc}, clients told: {told}"


def dead_peer(d):
    """Work that never ends, as when rank 1 is gone: the process must not outlive its deadline."""
    s = d.ask(words(7, 500))
    time.sleep(0.5)
    d.p.send_signal(signal.SIGTERM)
    try:
        rc = d.p.wait(8)
    except subprocess.TimeoutExpired:
        rc = "still running"
    s.close()
    return rc == 143, f"exit status {rc}"


def cancel(d):
    prompt = words(4, 15000)
    t0 = time.time()
    s = d.ask(prompt)
    time.sleep(1.5)  # in the second of four chunks of 1.3 s
    s.close()
    while d.health()["active_sessions"] and time.time() - t0 < 30:
        time.sleep(0.02)
    busy = time.time() - t0
    end = last(d.ask(prompt, timeout=60))
    return busy < 4.5 and end.get("cached_tokens", 0) >= 4096, f"slot busy for {busy:.1f} s, retry found {end.get('cached_tokens')} tokens"


def impossible(d):
    end = last(d.ask(words(5, 16383), timeout=4))
    return str(end.get("error", "")).startswith("context_length_exceeded"), json.dumps(end)[:120]


def big_request(d):
    t0 = time.time()
    end = last(d.ask(words(6, 600000), timeout=100))
    print(f"      600,000 token ids: answered after {time.time() - t0:.2f} s")
    return "error" in end, json.dumps(end)[:120]


SLOW = {cancel: "40000", dead_peer: "100000000"}
check("sigterm", {"AF_GRACEFUL_STOP": "0"}, sigterm)
check("dead_peer", {"AF_STOP_SEC": "0"}, dead_peer, {"AF_STOP_SEC": "3"})
check("cancel", {"AF_CANCEL_PROBE": "0"}, cancel)
check("impossible", {"AF_ADMIT_PAGES": "0", "AF_KV_TXN": "0"}, impossible)
for reader in ("0", "1"):
    d = Daemon(AF_LINE_READER=reader)
    try:
        ok, text = big_request(d)
    finally:
        d.close()
    bad += not ok
    print(f"{'ok   ' if ok else 'WRONG'} big_request  AF_LINE_READER={reader} {text}")


def tokens(s):
    """All tokens of a reply and its last line."""
    out, end = [], {}
    for end in lines(s):
        if "token" in end:
            out.append(end["token"])
    return out, end


def restart(disk, how):
    """Ends the daemon with SIGTERM after a reply, or with SIGKILL: "kill" while the first prefix is written, "late" once one is stored.
    The next daemon goes on from the files."""
    home = tempfile.mkdtemp()
    os.mkdir(home + "/files")
    os.mkdir(home + "/model")
    with open(home + "/model/params.json", "w") as f:
        f.write("{}")
    env = {"AF_SESSION_DISK": disk, "AF_SESSION_DIR": home + "/files", "AF_SESSION_DISK_FLOOR_GIB": "0", "AF_SESSION_DISK_GIB": "1"}
    first, later = [words(20 + i, 6000) for i in range(2)], []
    d = Daemon(home + "/model", **env)
    try:
        if ("session_disk" in d.health()) != (disk == "1"):
            return False, "the health report is wrong"
        if how == "term":
            for p in first:
                last(d.ask(p))
            d.p.send_signal(signal.SIGTERM)
        else:
            asked = [d.ask(p) for p in first]
            t0 = time.time()
            while disk == "1" and d.health()["session_disk"]["jobs" if how == "kill" else "checkpoints"] == 0 and time.time() - t0 < 10:
                pass
            d.p.kill()
            for s in asked:
                s.close()
        rc = d.p.wait(25)
    finally:
        d.close()
    if rc != (0 if how == "term" else -9):
        return False, f"exit status {rc}\n{d.output()}"
    d = Daemon(home + "/model", **env)
    try:
        for i, p in enumerate(first):
            later.append(tokens(d.ask(p + words(30 + i, 200))))
        left = [f for _, _, files in os.walk(home + "/files") for f in files if f.endswith((".afs", ".afc"))]
        report = d.health().get("session_disk", {})
    finally:
        d.close()
    d = Daemon()
    try:
        plain = [tokens(d.ask(p + words(30 + i, 200))) for i, p in enumerate(first)]
    finally:
        d.close()
    cached = [e.get("cached_tokens", 0) for _, e in later]
    same = all(a == b and len(a) > 0 for (a, _), (b, _) in zip(later, plain))
    good = same and (disk == "0" or how == "kill" or (all if how == "term" else any)(c >= 6000 for c in cached)) and (disk == "1" or cached == [0, 0])
    return good, f"found {cached} of [6200, 6200] tokens, same text: {same}, {len(left)} files, {report.get('checkpoints')} checkpoints"


for disk, how in (("0", "term"), ("1", "term"), ("0", "kill"), ("1", "kill"), ("1", "kill"), ("1", "late"), ("1", "late")):
    ok, text = restart(disk, how)
    bad += not ok
    print(f"{'ok   ' if ok else 'WRONG'} restart      AF_SESSION_DISK={disk} {dict(term="SIGTERM", kill="SIGKILL", late="SIGKILL after a write")[how]:22} {text}", flush=True)
print("daemon tests:", "failed" if bad else "passed")
sys.exit(1 if bad else 0)
