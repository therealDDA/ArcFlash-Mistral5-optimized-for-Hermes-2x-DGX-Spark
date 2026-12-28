"""ab.py stop PRESET: how long a stop takes with a full pool and session files on (AF_SESSION_DISK=1), and whether a damaged file is ever used.

  1. fills the pool with prompts that hold a code word each, and stops while replies and files are still being written. This stop is the measured one
  2. starts, and asks the same prompts again: their beginning now comes from disk
  3. sends more prompts and kills both ranks while files are being written, then damages two older files: one is cut in half on rank 0, in another one 64 bytes are
     changed on rank 1
  4. starts, and asks everything again. A wrong code word, or a damaged file that was used without a word, is FAILED

The files are in a folder of their own, sessions-check next to the one of the settings, so nothing that clients have stored is touched. Tokens that differ from
the first reply are counted but prove nothing, because a prompt from disk is continued in other steps than one that was read as a whole."""
from __future__ import annotations

import os
import re
import threading
import time

import engine_client as ec
import stats
import suites
from prompts import code_word

PROMPTS = 12                # fill the pool together
LATE = 2                    # more of them, for the kill
LIVE = 2                    # replies that are being written when the stop comes
REPLY = 32
SHARE = 0.9                 # of the pool
READY = 900                 # seconds after a start until the files can be used
SETTLE = 10                 # seconds after that until half written files have to be gone
SMALLEST = 4096             # tokens of a prompt. Shorter prefixes do not go to disk
LATE_TOKENS = 131072
FOLDER = "sessions-check"
NOTICED = re.compile(r"damaged|dropped|deleted|could not be read|unreadable")


class NoFiles(Exception):
    """This engine or these settings keep no session files."""


def sizes(fill: int, longest: int) -> tuple[int, int]:
    n = min(fill // PROMPTS, longest - 1024)
    if n < SMALLEST:
        raise ValueError(f"--fill has to be at least {PROMPTS * SMALLEST} tokens")
    return n, min(n, LATE_TOKENS)


def wants(fill: int, longest: int) -> dict:
    n, late = sizes(fill, longest)
    return {**{f"stop/{i}": {"kind": "code", "tokens": n, "seed": f"stop/{i}", "word": i} for i in range(PROMPTS)},
            **{f"stop/late/{i}": {"kind": "code", "tokens": late, "seed": f"stop/late/{i}", "word": PROMPTS + i} for i in range(LATE)},
            **{f"stop/live/{i}": {"kind": "chat", "tokens": 400, "seed": f"stop/live/{i}", "topic": i} for i in range(LIVE)}}


def minutes(fill: int, longest: int, start: float) -> float:
    n, late = sizes(fill, longest)
    return (3 * start + ((PROMPTS + 3) * n + 2 * LATE * late) / suites.PREFILL_TOK_S + 180) / 60


class Check:
    def __init__(self, pair, boot, folder: str, prompts: dict, decode, say, save):
        self.pair, self.boot, self.folder, self.prompts, self.decode, self.say, self.store = pair, boot, folder, prompts, decode, say, save       # boot() returns the socket
        self.fill = [f"stop/{i}" for i in range(PROMPTS)]
        self.late = [f"stop/late/{i}" for i in range(LATE)]
        self.words = {k: code_word(i) for i, k in enumerate(self.fill + self.late)}
        self.first: dict = {}           # key -> {"tokens", "cached"} of the reply that was computed as a whole
        self.d: dict = {"steps": {}, "failed": [], "cut_off": [], "open": []}

    # ---- pieces ----
    def keep(self, name: str, got: dict):
        self.d["steps"][name] = got
        self.store(self.d)

    def disk(self) -> dict:
        h = ec.health(self.sock)
        if h is None:
            raise ec.EngineDown("the engine does not answer")
        return h.get("session_disk") or {}

    def said(self) -> list:
        return [x for x in self.pair.node("said") if "[session]" in x]

    def files(self, what: str, *more) -> list:
        return [x.split() for x in self.pair.node("files", what, self.folder, *map(str, more))]

    def listed(self) -> dict:
        """{"rank0": {"files", "bytes", "unfinished"}, ...}"""
        return {f"rank{x[1]}": dict(zip(("files", "bytes", "unfinished"), map(int, x[2:]))) for x in self.files("list") if x[0] == "files"}

    def after_start(self) -> dict:
        """listed(). A start removes half written files within seconds, only what stays longer is a leftover"""
        end, got = time.time() + SETTLE, self.listed()
        while any(x["unfinished"] for x in got.values()) and time.time() < end:
            time.sleep(0.5)
            got = self.listed()
        return got

    def start(self) -> dict:
        self.say("  starting the pair")
        self.sock = self.boot()
        t0 = time.time()
        self.d["device"] = (ec.health(self.sock) or {}).get("device")
        while not (d := self.disk()).get("ready"):
            if not d or time.time() - t0 > READY:
                why = next((x.split("] ", 1)[1] for x in self.said() if " off: " in x), "its health reply has no session_disk" if not d else f"not ready after {READY} s")
                raise NoFiles(f"this engine keeps no session files: {why}")
            time.sleep(0.1)
        return {"ready_s": time.time() - t0, "checkpoints": d.get("checkpoints"), "said": self.said()}

    def ask(self, keys: list) -> dict:
        """The prompts one after the other. Right is a reply with the word of its own prompt and no other one."""
        a, got = self.disk(), []
        for k in keys:
            s = ec.ask(self.sock, ec.Stream(self.prompts[k], REPLY), 300 + 8 * len(self.prompts[k]) / suites.PREFILL_TOK_S)
            got.append((k, s))
            self.say(f"    {k:<12} {s.done['cached_tokens']:>9,} of {s.done['prompt_tokens']:,} tokens were stored, first token after {s.ttft_ms / 1000:.1f} s")
        text = self.decode([suites.ended(s.tokens) for _, s in got])
        out = {"asked": len(got), "right": 0, "unread": 0, "other": 0, "wrong": [], "cached": {k: s.done["cached_tokens"] for k, s in got},
               "prompt_tokens": sum(s.done["prompt_tokens"] for _, s in got), "ttft_ms": stats.median([s.ttft_ms for _, s in got])}
        for (k, s), t in zip(got, text):
            own, ref = self.words[k] in t, self.first.get(k)
            if any(w in t for n, w in self.words.items() if n != k) or ref and ref["right"] and not own:
                out["wrong"].append({"prompt": k, "want": self.words[k], "got": t[:120]})
            elif not own:
                out["unread"] += 1
            else:
                out["right"] += 1
                out["other"] += bool(ref) and ref["tokens"] != suites.ended(s.tokens)
            self.first.setdefault(k, {"tokens": suites.ended(s.tokens), "right": own})
        b = self.disk()
        for k in ("restores_total", "restore_failures_total", "restored_tokens_total", "write_failures_total"):
            out[k.removesuffix("_total")] = int(b.get(k) or 0) - int(a.get(k) or 0)
        return out

    def beside(self, keys: list, tokens: int):
        """Sends requests from a thread that outlives the engine. Returns the thread and the streams."""
        ss = [ec.Stream(self.prompts[k], tokens) for k in keys]

        def work():
            try:
                ec.drive(self.sock, ss, 900)
            except (ec.EngineDown, ec.EngineStuck, ec.Refused):
                pass
        t = threading.Thread(target=work, daemon=True)
        t.start()
        return t, ss

    def stop(self, name: str) -> dict:
        jobs, t0 = self.disk().get("jobs"), time.time()
        rc, lines = self.pair.stop()
        out: dict = {"seconds": time.time() - t0, "rc": rc, "jobs": jobs}
        for x in lines:
            if m := re.match(r"rank([01]) ended (\d+) after (\d+) s", x):
                out[f"rank{m[1]}"] = {"code": int(m[2]), "seconds": int(m[3]), "unwritten": 0}
            elif m := re.match(r"rank([01]) \[session\] stopping before (\d+) prefixes", x):
                out[f"rank{m[1]}"]["unwritten"] = int(m[2])
        for r in ("rank0", "rank1"):
            if (code := out.get(r, {}).get("code")) != 0:
                self.d["cut_off"].append(f"{name}: rank {r[-1]} " + ("gave no exit code" if code is None else f"ended with code {code} after {out[r]['seconds']} s"))
        if rc:
            self.d["failed"].append(f"{name}: stop-arcflash.sh ended with code {rc}")
        self.say(f"  stopped in {out['seconds']:.0f} s: " + ", ".join(f"rank {r[-1]} {out[r]['seconds']} s, code {out[r]['code']}" for r in ("rank0", "rank1") if r in out))
        return out

    def kill(self) -> dict:
        """Kills both ranks at the first sight of a file being written after the late prompts began."""
        t, _ = self.beside(self.late, REPLY)
        over = None
        while not (jobs := self.disk().get("jobs") or 0):
            over = over or (None if t.is_alive() else time.time())
            if over and time.time() - over > 10:
                break
            time.sleep(0.01)
        self.pair.node("kill")
        t.join(30)
        if not jobs:
            self.d["open"].append("no file was being written when both ranks were killed, so half a file was not tested that way")
        self.say(f"  killed both ranks with {jobs} files being written")
        return {"jobs": jobs, "files": self.listed()}

    # ---- the run ----
    def run(self) -> dict:
        self.files("drop")
        self.say("filling the pool")
        self.keep("start 1", self.start())
        got = self.ask(self.fill)
        self.keep("fill", got)
        if got["right"] < len(self.fill):
            self.d["open"].append(f"{len(self.fill) - got['right']} of {len(self.fill)} prompts do not get their own code word even before the first stop, so they show nothing")
        t, live = self.beside([f"stop/live/{i}" for i in range(LIVE)], 4000)
        while t.is_alive() and not all(s.tokens for s in live):
            time.sleep(0.02)
        self.say("stopping while replies are being written")
        self.keep("stop", {**self.stop("the stop with a full pool"), "files": self.listed()})
        t.join(30)
        written = time.time()

        self.say("the same prompts after a start")
        self.keep("start 2", self.start())
        back = self.ask(self.fill)
        self.keep("again", back)
        self.judge(back, "after the stop")
        if not back["restores"]:
            self.d["open"].append("nothing came back from disk, so this run says nothing about the files")

        self.say("more prompts, and both ranks killed")
        self.keep("kill", self.kill())
        did = [x for rank, what, nth in ((0, "cut", 1), (1, "flip", 2)) for x in self.files(what, nth, rank, f"{written:.3f}")]
        self.keep("damage", {"files": [{"what": x[0], "rank": int(x[1]), "file": x[2], "bytes": int(x[3])} for x in did if len(x) > 3]})
        hurt = self.d["steps"]["damage"]["files"]
        if len(hurt) < 2:
            self.d["open"].append("there were not enough files to damage one on each rank")

        self.say("everything after the kill")
        self.keep("start 3", {**self.start(), "files": self.after_start()})
        last = self.ask(self.fill + self.late)
        self.judge(last, "after the kill")
        last["said"] = [x for x in self.said() if NOTICED.search(x)]
        last["computed"] = [k for k in self.fill if last["cached"][k] < back["cached"][k]]
        self.keep("after the kill", last)
        if left := [f"rank {r[-1]} {x['unfinished']}" for r, x in self.d["steps"]["start 3"]["files"].items() if x["unfinished"]]:
            self.d["failed"].append(f"half written files are still there after a start: {', '.join(left)}")
        if hurt and back["restores"] and not (last["restore_failures"] or last["said"] or last["computed"]):
            self.d["failed"].append("a damaged file was used: every prompt came from disk again, and the engine reported nothing")
        self.keep("last stop", self.stop("the last stop"))
        self.d["result"] = verdict(self.d)
        if self.d["result"][0] in ("PASSED", "OPEN"):
            self.files("drop")
        else:
            self.say(f"  the files stay in {self.folder} on both nodes. They hold only made up text")
        self.store(self.d)
        return self.d

    def judge(self, got: dict, when: str):
        if got["wrong"]:
            w = got["wrong"][0]
            self.d["failed"].append(f"{when}: {len(got['wrong'])} of {got['asked']} replies have a wrong code word. The first: {w['prompt']} should say {w['want']} and says {w['got']!r}")


def verdict(d: dict) -> tuple[str, str]:
    if d["failed"]:
        return "FAILED", d["failed"][0]
    if d["cut_off"]:
        return "CUT OFF", d["cut_off"][0] + ". What was not written is computed again. AF_SESSION_FLUSH_MS, AF_STOP_SEC and AF_STOP_WAIT set how long a stop may take"
    if d["open"]:
        return "OPEN", d["open"][0]
    return "PASSED", "both ranks stopped by themselves, no wrong code word, and no damaged file was used"


def table(run: dict, d: dict) -> str:
    out = [f"stop check  preset {run['profile']}{''.join(f' {k}={v}' for k, v in run['env'].items())}  engine {run['engine']}  {run['started']}", ""]
    s = d["steps"]
    word, why = d.get("result") or ("OPEN", "the check did not get to its end, run it again")
    out.append(f"{word}: {why}")
    for x in [*d["failed"], *d["cut_off"], *d["open"]]:
        if x not in why:
            out.append(f"  also: {x}")
    out.append("")
    gib = lambda b: f"{b / 2**30:.1f} GiB" if b >= 2**30 else f"{b / 2**20:.1f} MiB"
    row = lambda x: ", ".join(f"rank {r[-1]} {x[r]['files']} files with {gib(x[r]['bytes'])}{f' and {n} half written' if (n := x[r]['unfinished']) else ''}" for r in ("rank0", "rank1") if r in x)
    if x := s.get("fill"):
        out.append(f"pool filled with       {x['prompt_tokens']:,} tokens in {x['asked']} prompts, first token of one after {x['ttft_ms'] / 1000:.1f} s")
    for name, label in (("stop", "stop with a full pool"), ("last stop", "stop without load")):
        if x := s.get(name):
            out.append(f"{label:<22} {x['seconds']:.0f} s in all, " + ", ".join(
                f"rank {r[-1]} {x[r]['seconds']} s with code {x[r]['code']}" + (f", {x[r]['unwritten']} prefixes not written" if x[r]["unwritten"] else "") for r in ("rank0", "rank1") if r in x))
    if x := s.get("stop"):
        out.append(f"{'files afterwards':<22} {row(x['files'])}")
    words = lambda x: f"{x['right']} of {x['asked']} code words right, {len(x['wrong'])} wrong" + (f", {x['unread']} not judged" if x["unread"] else "") + (
        f", {x['other']} with other tokens than before (not proven either way)" if x["other"] else "")
    for name, label in (("again", "after the stop"), ("after the kill", "after kill and damage")):
        if x := s.get(name):
            out.append(f"{label:<22} {words(x)}")
            out.append(f"{'':<22} {x['restored_tokens']:,} tokens from disk in {x['restores']} reads, {x['restore_failures']} reads failed, first token of one after {x['ttft_ms'] / 1000:.1f} s")
    if x := s.get("kill"):
        out.append(f"{'the kill':<22} with {x['jobs']} files being written: {row(x['files'])}")
    if x := s.get("damage"):
        how = {"cut": "cut in half", "flip": "64 bytes changed"}
        out.append(f"{'damaged by us':<22} " + (", ".join(f"rank {f['rank']} {f['file']} {how[f['what']]}" for f in x["files"]) or "nothing"))
    if x := s.get("after the kill"):
        out += [f"{'the engine said':<22} rank {y}" for y in x["said"][:4]]
        if x["computed"]:
            out.append(f"{'computed again':<22} {', '.join(x['computed'])}")
    return "\n".join(out)
