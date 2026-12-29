"""The test cases. A suite is written as "NAME" or "NAME case case...", a case as "32768" or "32768x3" (three repetitions).

  prefill   cold prompt, one token of reply          prefill 16384x3 32768x3 65536x2 131072x2 131105x1 262144x1
  decode    N clients, 512 tokens each, prose        decode c1x3 c4x2 c8x1
            c1+program, c4+program: 512 tokens of source code from generated programming tasks with sample data
            c4+greedy, c8+greedy: 256 tokens at temperature 0. Greedy lanes stay out of the fused graphs for several clients (AF_MULTI_MIXED
            without bit 4), so another part of the engine picks their drafts, and no other decode case shows it
            c4@65536: each client's prompt is that long, all but its last 256 tokens are the same for all clients
            c8+direct: the requests as the HTTP server sends them for an answer without thinking, with the hint that the last two tokens of the
            prompt are not worth storing. c8+short: the same with prompts of 200 tokens. c8+system: a system prompt of about 600 tokens in front,
            behind which AF_TURN_CKPT cuts the prompt
            Two numbers: tok_s while all clients write, whole_tok_s from the first request to the last token, so that slow starts count
  mixed     three replies running, then a cold prompt of N tokens arrives
  late      a cold prompt of N tokens is being read, one second later a request with 200 tokens arrives
  burst     three replies running, then N prompts of 200 tokens arrive together: their first tokens and the longest pause of the running replies
  fanout    N clients at once with a common prefix of 14,848 tokens and 1,000 tokens of their own
  sessions  N conversations of 12,000 tokens taking turns, the last turn edits text near the end
  image     a short question with a picture of N x N pixels that the engine has never seen: the time to the first token (N: 28 to 1540 in steps of 28)
  needle    four codes hidden in N tokens
  exact     greedy replies whose token ids have to be the same in every arm
  score     likelihood of N tokens of fixed text while the engine reads them (needs AF_SCORE=1)
            16384@3: while three other replies are being written
  agree     N clients write greedy replies, then every token is compared with the first choice of the prefill path for the same text.
            Judges decoding where replies cannot be repeated bit by bit. 4@65536: with prompts of that length
  sampled   N clients write replies at temperature 0.6 as in the decode cases, N times xR prompts. Greedy requests do not use the fused graphs
            of the engine for several clients, so agree says nothing about them. Every reply is then read by the prefill path. Counted are
            its likelihood and the tokens that sampling with this min_p can never give (needs AF_SCORE=1)
  long      one prompt of N tokens with four codes, then eight clients of an eighth of the pool each
  crosstalk N short requests at the same moment, 25 to 3,000 tokens long, three times. Each has a code word of its own that its reply has to
            repeat. A wrong code word means that prompts were mixed. Every prompt is sent alone too, to compare the tokens.
            With the first N also: prefix (2,560 common tokens, stored by a request just before), quit (every third client leaves halfway),
            image (each with a picture of one colour to name), queued (they arrive in a fixed order while a prompt of 18,432 tokens with a
            code word of its own is being read).
            The defect of upstream's issue 38 needs a prompt that is read in more than one piece. Upstream's engine reads what fits one
            chunk (16,384 tokens) at once when it is idle, so there prefix and queued are the cases that can show it
  paused    a cold prompt of N tokens, undisturbed and with six short requests that arrive while it is being read: the likelihood of a
            fixed text and a greedy reply, both compared between the two (needs AF_SCORE=1)

prefill, decode, mixed, late, burst, fanout, sessions and image measure speed and run in every visit. The others are checks and run once per arm.
crosstalk needs nothing but ordinary requests, so it can judge upstream's engine too.
"""
from __future__ import annotations

import array
import fnmatch
import hashlib
import math
import os
import re
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

import engine_client as ec
import stats
from prompts import COLOURS, code_word

# For time estimates only: 131,105 tokens in 45.7 s, 50.2 and 111.7 tok/s are published by upstream, 140 is an assumption.
PREFILL_TOK_S = 2877.0
DECODE_TOK_S = {1: 50.2, 4: 111.7, 8: 140.0}

DEFAULTS = {
    "prefill": "16384x3 32768x3 65536x2 131072x2 131105x1 262144x1",
    "decode": "c1x3 c4x2 c8x1 c4+direct c8+direct c8+short c8+system",
    "mixed": "65536x1",
    "late": "131072x1",
    "burst": "5",
    "fanout": "2 4 8",              # one client alone is a cold prompt of 15,848 tokens, nearly prefill/16384
    "sessions": "4 8",
    "image": "336x1 1540x2",
    "needle": "32768 131072",
    "exact": "100 2048 2049 16384 16385 32801 131105 repeat turns eight",
    "score": "65536 16384@3",
    "agree": "1 8",
    "sampled": "1x4 8x3",
    "long": "1000000",
    "crosstalk": "8 24 prefix quit image queued",
    "paused": "32768 131072",
}
SPEED = ("prefill", "decode", "mixed", "late", "burst", "fanout", "sessions", "image")
CHECKS = ("exact", "needle", "score", "agree", "sampled", "long", "crosstalk", "paused")
COMMANDS = ("score", "agree", "sampled", "paused")     # need the socket commands of ArcFlash
# What has to be tested before a knob that can change tokens is called good, by class and for knobs that need more than their class
QUALITY = {"PREFILL_NUM": ("score", "needle"), "DECODE_NUM": ("agree",)}
QUALITY_OF = {"AF_PREFILL_YIELD": ("paused",), "AF_PF_CURSOR_TP2": ("paused",), "AF_PF_QUANTUM_FRAC": ("paused",), "AF_PF_PACK": ("agree", "crosstalk")}
# These act only inside the graph that writes for several clients at once, and requests at temperature 0 stay out of it (af_lane_kind in src/engine.cu,
# unless AF_MULTI_MIXED has bit 4). For them agree would compare the control with itself. They need sampled instead, with one of these numbers of clients.
# AF_MULTI_MIXED itself is one of them without that bit
SAMPLED_ONLY = {"AF_MULTI_EVEN2": (4,), **dict.fromkeys(("AF_MULTI_CONF_CAP", "AF_MULTI_K0", "AF_MULTI_K0_C1_US", "AF_MULTI_MIXED"), (2, 3, 4)),
                **dict.fromkeys(("AF_MULTI_B8_TP2", "AF_MULTI_B8_RHO5", "AF_MULTI_B8_RHO6", "AF_MULTI_B8_RHO7", "AF_MULTI_B8_RHO8", "AF_MULTI_B8_C2_US", "AF_MULTI_B8_C3_US", "AF_MULTI_B8_CLIFF_US"), (5, 6, 7, 8))}
SETS = {     # names for several suites
    "quick": ["prefill 32768x2 131072x1", "decode c1x2 c4x1 c8x1"],
    "checks": ["exact 100 2048 2049 16385 32801 repeat turns", "needle 32768"],
    "full": ["prefill", "decode", "mixed", "late", "burst", "fanout", "sessions", "exact", "needle", "score", "agree", "crosstalk", "paused"],
}
NAMES = {"defaults": dict(DEFAULTS), "sets": dict(SETS)}      # what the names stand for in a new run, kept in its run.json
# The same for a folder that does not say it: it was begun before there was burst and before decode had kinds
OLDER = {"defaults": {**DEFAULTS, "decode": "c1x3 c4x2 c8x2", "fanout": "1 2 4 8"}, "sets": {**SETS, "full": [s for s in SETS["full"] if s != "burst"]}}
# The numbers a verdict is made from: name of the metric and which direction is better
MAIN = {"prefill": [("tok_s", "higher")], "decode": [("tok_s", "higher"), ("whole_tok_s", "higher")], "mixed": [("stream_tok_s", "higher"), ("prefill_tok_s", "higher")],
        "late": [("short_ttft_ms", "lower"), ("prefill_tok_s", "higher")], "burst": [("last_ttft_ms", "lower"), ("pause_ms", "lower")], "fanout": [("last_ttft_ms", "lower")],
        "sessions": [("turn_ttft_ms", "lower")], "image": [("ttft_ms", "lower")]}
MORE = {"prefill": [("ttft_ms", "lower")], "decode": [("user_tok_s", "higher"), ("ttft_ms", "lower"), ("last_ttft_ms", "lower"), ("gap_p95_ms", "lower"), ("accept_pct", "higher")],
        "mixed": [("gap_p95_ms", "lower"), ("gap_max_ms", "lower")], "late": [], "burst": [("median_ttft_ms", "lower"), ("stream_tok_s", "higher")],
        "fanout": [("median_ttft_ms", "lower"), ("computed", "lower")], "sessions": [("worst_ttft_ms", "lower"), ("computed", "lower")], "image": []}
# decode: these count only while all clients write. A window shorter than this share of a reply says nothing
COMMON_RATE, WINDOW = ("tok_s", "gap_p95_ms"), 0.25
# decode: (tokens of a prompt, tokens of its reply) by kind. Startup cases use shorter replies.
ASKS = {"": (1000, 512), "program": (1024, 512), "direct": (1000, 256), "short": (200, 128), "system": (1000, 256), "greedy": (1000, 256)}
SYSTEM = 600

PREFIX, TAIL = 14848, 1000
RUNNING = 3                                                     # replies that a burst meets
KINDS = ("prefix", "quit", "image", "queued")                   # of crosstalk
SIZES = (25, 1500, 60, 3000, 150, 2100, 400, 900)               # its prompts, short ones next to long ones
BURSTS, COMMON, OPENER, REPLY = 3, 2560, 18432, 32               # the opener is longer than one chunk
SHORTS = 6                                                      # requests that disturb a prompt in paused
END = 2                                                         # the token that ends a reply. The engine stops there, whatever was asked for
SHM = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()        # the engine's containers see the first one


def decode_seconds(n: int, tokens: int) -> float:
    rate = DECODE_TOK_S[min(DECODE_TOK_S, key=lambda k: abs(k - n))]
    return n * tokens / rate


@dataclass
class Context:
    """What a case needs from the harness."""
    sock: str
    prompts: dict
    decode_text: Callable[[list], list]
    warn: Callable[[str], None] = print
    clear: Callable[[], int] = lambda: 0            # makes the engine forget the stored prefixes, returns the prompt tokens this took


@dataclass
class Case:
    suite: str
    name: str                                       # "prefill/131072"
    reps: int
    seconds: float                                  # estimate for one repetition
    run: Callable[[Context, int], list]             # one dict per measured thing
    wants: dict = field(default_factory=dict)       # prompt id -> want of prompts.py
    parts: list = field(default_factory=list)       # names of its results, where they are more than its own

    @property
    def check(self) -> bool:
        return self.suite in CHECKS

    @property
    def limit(self) -> float:
        """Nothing healthy takes this long."""
        return 120 + 8 * self.seconds


def sha(ids) -> str:
    return hashlib.sha256(b"".join(int(i).to_bytes(4, "little") for i in ids)).hexdigest()


def result(name: str, streams: list, cold=True, want_tokens=None, may_end=False, **extra) -> dict:
    """The part of a record that is the same for every case. `problems` make the visit invalid. `may_end`: a reply that the model ends by itself is complete.
    That is so in the checks. In the speed cases a shorter reply is another amount of work."""
    d = [s.done for s in streams]
    total = lambda k: sum(int(x.get(k) or 0) for x in d)
    out = {"case": name, "prompt_sha256": sha(i for s in streams for i in s.body["prompt_ids"]), "prompt_tokens": total("prompt_tokens"),
           "cached_tokens": total("cached_tokens"), "generated_tokens": total("generated_tokens"), "token_sha256": [sha(s.tokens) for s in streams],
           "mtp": {k: total("mtp_" + k) for k in ("cycles", "drafted", "accepted")}, "metrics": {}, "problems": [], **extra}
    if cold and out["cached_tokens"]:
        out["problems"].append(f"{name}: {out['cached_tokens']} tokens came from a stored prefix in a cold test")
    for s in streams:
        if s.done["prompt_tokens"] != len(s.body["prompt_ids"]):
            out["problems"].append(f"{name}: the engine saw {s.done['prompt_tokens']} of {len(s.body['prompt_ids'])} prompt tokens")
        if len(s.tokens) != (want_tokens or s.body["max_tokens"]) and not (may_end and s.tokens and s.tokens[-1] == END):
            out["problems"].append(f"{name}: {len(s.tokens)} tokens instead of {want_tokens or s.body['max_tokens']}")
    return out


# ---- speed ------------------------------------------------------------------------------------------------------------------------------
def prefill(n: int, reps: int) -> Case:
    name = f"prefill/{n}"

    def run(c, rep):
        s = ec.ask(c.sock, ec.Stream(c.prompts[f"{name}/{rep}"], 1), case.limit)
        r = result(name, [s])
        ms = float(s.done["prefill_ms"])
        r["metrics"] = {"tok_s": n / (ms / 1000), "prefill_ms": ms, "ttft_ms": s.ttft_ms}
        if s.ttft_ms > ms * 1.05 + 250:
            c.warn(f"{name}: the first token came after {s.ttft_ms:.0f} ms, the engine reports {ms:.0f} ms")
        return [r]
    case = Case("prefill", name, reps, n / PREFILL_TOK_S, run, {f"{name}/{k}": {"kind": "text", "tokens": n, "seed": f"{name}/{k}"} for k in range(reps)})
    return case


def apart(r: dict) -> str:
    """Why the common rate of one repetition of decode does not count, or nothing. Works on every record that was ever written."""
    m = r["metrics"]
    if "tok_s" not in m:
        return "the first reply ended before the last one began"
    if "window_s" not in m:             # older records
        return ""
    reply = r["generated_tokens"] / len(r["token_sha256"]) / m["user_tok_s"]
    return f"all clients wrote together for only {m['window_s']:.1f} s" if m["window_s"] < WINDOW * reply else ""


def decode(n: int, reps: int, context=0, kind="") -> Case:
    name, (size, tokens) = f"decode/c{n}" + (f"@{context}" if context else "") + (f"+{kind}" if kind else ""), ASKS[kind]
    hint = {"cache_before_suffix": 2} if kind in ("direct", "short") else {}

    def run(c, rep):
        common, first = [], 0
        if context:
            common = c.prompts[f"{name}/{rep}/common"]
            s = ec.ask(c.sock, ec.Stream(common, 1), case.limit)        # stored once, so that the clients do not all read it
            first = s.done["prompt_tokens"]
        ss = [ec.Stream(common + c.prompts[f"{name}/{rep}/{i}"], tokens, 0.0 if kind == "greedy" else 0.6, 1000 * rep + i, **hint) for i in range(n)]
        ec.drive(c.sock, ss, case.limit)
        r = result(name, ss, cold=not context)
        r["prompt_tokens"] += first
        m, w = r["mtp"], {}
        if max(s.at[0] for s in ss) < min(s.at[-1] for s in ss):
            w = stats.decode_window([s.at for s in ss])
            w = {k: w[k] for k in ("tok_s", "gap_p95_ms", "window_s")}
        # whole_tok_s covers the time from the first request to the last token. It always exists, reading the prompts and slow starts of the later clients count in it.
        r["metrics"] = {**w, "whole_tok_s": sum(len(s.at) for s in ss) / (max(s.at[-1] for s in ss) - min(s.sent for s in ss)),
                        "user_tok_s": stats.median([(len(s.at) - 1) / (s.at[-1] - s.at[0]) for s in ss]),
                        "ttft_ms": stats.median([s.ttft_ms for s in ss]), "last_ttft_ms": max(s.ttft_ms for s in ss),
                        "accept_pct": 100 * m["accepted"] / m["drafted"] if m["drafted"] else 0.0}
        return [r]
    chat = {"kind": "program" if kind == "program" else "chat", "tokens": size}
    if context:
        chat = {"kind": "piece", "tokens": 256}
    if kind == "system":
        chat["system"] = SYSTEM         # another one for each client, so that nothing is stored and every prompt is cut
    wants = {f"{name}/{k}/{i}": {**chat, "seed": f"{name}/{k}/{i}", "topic": k * n + i} for k in range(reps) for i in range(n)}
    if context:
        wants |= {f"{name}/{k}/common": {"kind": "text", "tokens": context - 256, "seed": f"{name}/{k}/common"} for k in range(reps)}
    case = Case("decode", name, reps, decode_seconds(n, tokens) + (context + n * (size + chat.get("system", 0))) / PREFILL_TOK_S, run, wants)
    return case


def mixed(n: int, reps: int) -> Case:
    name, tokens = f"mixed/{n}", 2400

    def run(c, rep):
        ss = [ec.Stream(c.prompts[f"{name}/{rep}/{i}"], tokens, 0.6, 50 + i) for i in range(3)]
        big = ec.Stream(c.prompts[f"{name}/{rep}/big"], 1)
        ec.drive(c.sock, ss, case.limit, later=[(big, lambda: all(len(s.at) >= 32 for s in ss))])
        r = result(name, [*ss, big])
        t0, t1 = big.sent, big.at[0]
        end = min(t1, *(s.at[-1] for s in ss))              # a reply that ends first ends the window
        got = [[t for t in s.at if t0 <= t <= end] for s in ss]
        gaps = [b - a for s in got for a, b in zip(s, s[1:])]
        if end - t0 >= 10:                                  # a reply may end by itself, the window is long enough without its rest
            r["problems"] = [x for x in r["problems"] if " tokens instead of " not in x]
        r["metrics"] = {"stream_tok_s": sum(map(len, got)) / (end - t0), "prefill_tok_s": n / (t1 - t0),
                        "gap_p95_ms": 1000 * stats.percentile(gaps, 95) if gaps else 0.0, "gap_max_ms": 1000 * max(gaps, default=0.0)}
        return [r]
    wants = {f"{name}/{k}/{i}": {"kind": "chat", "tokens": 1000, "seed": f"{name}/{k}/{i}", "topic": i} for k in range(reps) for i in range(3)}
    wants |= {f"{name}/{k}/big": {"kind": "text", "tokens": n, "seed": f"{name}/{k}/big"} for k in range(reps)}
    case = Case("mixed", name, reps, max(decode_seconds(3, tokens), n / PREFILL_TOK_S * 1.6), run, wants)
    return case


def late(n: int, reps: int) -> Case:
    name = f"late/{n}"

    def run(c, rep):
        big, short = ec.Stream(c.prompts[f"{name}/{rep}/big"], 1), ec.Stream(c.prompts[f"{name}/{rep}/short"], 16)
        ec.drive(c.sock, [big], case.limit, later=[(short, lambda: time.perf_counter() - big.sent > 1.0)])
        r = result(name, [big, short])
        r["metrics"] = {"short_ttft_ms": short.ttft_ms, "prefill_tok_s": n / (big.at[0] - big.sent)}
        return [r]
    wants = {f"{name}/{k}/{w}": {"kind": "text", "tokens": t, "seed": f"{name}/{k}/{w}"} for k in range(reps) for w, t in (("big", n), ("short", 200))}
    case = Case("late", name, reps, n / PREFILL_TOK_S + 2, run, wants)
    return case


def burst(n: int, reps: int) -> Case:
    name, tokens, answer = f"burst/{n}", 512, 64

    def run(c, rep):
        ss = [ec.Stream(c.prompts[f"{name}/{rep}/running/{i}"], tokens, 0.6, 50 + i, cache_before_suffix=2) for i in range(RUNNING)]
        new = [ec.Stream(c.prompts[f"{name}/{rep}/{i}"], answer, 0.6, 80 + i, cache_before_suffix=2) for i in range(n)]
        ready = lambda: all(len(s.at) >= 32 for s in ss)
        ec.drive(c.sock, ss, case.limit, later=[(s, ready) for s in new])
        r = result(name, [*ss, *new])
        t0, t1, tt = min(s.sent for s in new), max(s.at[0] for s in new), [s.ttft_ms for s in new]
        # every pause that touches the time from the arrival to the last first token. A reply that ends first ends its part
        pauses = [b - a for s in ss for a, b in zip(s.at, s.at[1:]) if b > t0 and a < t1]
        r["metrics"] = {"last_ttft_ms": max(tt), "median_ttft_ms": stats.median(tt), "stream_tok_s": sum(t0 < t <= t1 for s in ss for t in s.at) / (t1 - t0)}
        if pauses:
            r["metrics"]["pause_ms"] = 1000 * max(pauses)
        return [r]
    wants = {f"{name}/{k}/running/{i}": {"kind": "chat", "tokens": 1000, "seed": f"{name}/{k}/running/{i}", "topic": i} for k in range(reps) for i in range(RUNNING)}
    wants |= {f"{name}/{k}/{i}": {"kind": "chat", "tokens": 200, "seed": f"{name}/{k}/{i}", "topic": RUNNING + i} for k in range(reps) for i in range(n)}
    case = Case("burst", name, reps, decode_seconds(RUNNING, tokens) + decode_seconds(n, answer) + (RUNNING * 1000 + n * 200) / PREFILL_TOK_S, run, wants)
    return case


def fanout(n: int, reps: int) -> Case:
    name = f"fanout/{n}"

    def run(c, rep):
        p = c.prompts
        ss = [ec.Stream(p[f"{name}/{rep}/prefix"] + p[f"{name}/{rep}/{i}"], 16) for i in range(n)]
        ec.drive(c.sock, ss, case.limit)
        r = result(name, ss, cold=False)
        tt = [s.ttft_ms for s in ss]
        r["metrics"] = {"last_ttft_ms": max(tt), "median_ttft_ms": stats.median(tt), "computed": r["prompt_tokens"] - r["cached_tokens"]}
        return [r]
    wants = {f"{name}/{k}/prefix": {"kind": "text", "tokens": PREFIX, "seed": f"{name}/{k}/prefix"} for k in range(reps)}
    wants |= {f"{name}/{k}/{i}": {"kind": "piece", "tokens": TAIL, "seed": f"{name}/{k}/{i}"} for k in range(reps) for i in range(n)}
    case = Case("fanout", name, reps, n * (PREFIX + TAIL) / PREFILL_TOK_S + 1, run, wants)
    return case


def sessions(n: int, reps: int) -> Case:
    name, start, turns, reply = f"sessions/{n}", 12000, 4, 32

    def run(c, rep):
        p = c.prompts
        texts = [list(p[f"{name}/{rep}/{i}"]) for i in range(n)]
        every, warm = [], []
        for t in range(turns):
            for i in range(n):
                if t == turns - 1:
                    texts[i] = texts[i][:-150]                      # somebody edits the last message
                if t:
                    texts[i] += p[f"{name}/{rep}/{i}/{t}"]
                s = ec.ask(c.sock, ec.Stream(texts[i], reply), case.limit)
                texts[i] = texts[i] + s.tokens
                every.append(s)
                if t:
                    warm.append(s)
        r = result(name, every, cold=False)
        r["metrics"] = {"turn_ttft_ms": stats.median([s.ttft_ms for s in warm]), "worst_ttft_ms": max(s.ttft_ms for s in warm),
                        "computed": sum(s.done["prompt_tokens"] - s.done["cached_tokens"] for s in warm)}
        return [r]
    wants = {f"{name}/{k}/{i}": {"kind": "text", "tokens": start, "seed": f"{name}/{k}/{i}"} for k in range(reps) for i in range(n)}
    wants |= {f"{name}/{k}/{i}/{t}": {"kind": "piece", "tokens": 300, "seed": f"{name}/{k}/{i}/{t}"} for k in range(reps) for i in range(n) for t in range(1, turns)}
    case = Case("sessions", name, reps, n * (start / PREFILL_TOK_S + turns * decode_seconds(1, reply) + 3 * 0.5), run, wants)
    return case


# ---- checks -----------------------------------------------------------------------------------------------------------------------------
def pictures(p: dict, files: list, shade=0.0) -> list:
    """Writes the pictures of a prompt where the engine reads them. `files` gets the names, the caller deletes them."""
    out = []
    for h, w, colour in p["images"]:
        files.append(os.path.join(SHM, f"nc_img_ab_{uuid.uuid4().hex}.f32"))
        with open(files[-1], "wb") as f:
            for v in colour:
                f.write(array.array("f", [v + shade]).tobytes() * (h * w))
        out.append({"height": h, "width": w, "path": files[-1]})
    return out


def image(n: int, reps: int) -> Case:
    if n % 28 or not 28 <= n <= 1540:
        raise ValueError(f"image: {n} is no size, 28 to 1540 in steps of 28")
    name = f"image/{n}"

    def run(c, rep):
        p, files = c.prompts[f"{name}/{rep}"], []
        try:                                            # another shade every time, or the engine takes the picture it encoded before
            s = ec.ask(c.sock, ec.Stream(p["ids"], REPLY, images=pictures(p, files, (uuid.uuid4().int % 9973) * 1e-6)), case.limit)
        finally:
            for f in files:
                if os.path.exists(f):
                    os.unlink(f)
        r = result(name, [s], may_end=True)
        r["metrics"] = {"ttft_ms": s.ttft_ms}
        return [r]
    case = Case("image", name, reps, 2.5, run, {f"{name}/{k}": {"kind": "code", "tokens": 25, "seed": f"{name}/{k}", "word": k, "colour": list(COLOURS)[k % len(COLOURS)], "side": n} for k in range(reps)})
    return case


def exact(names: list) -> Case:
    lengths = [int(x) for x in names if x.isdigit()]
    want = lambda n: f"exact/{n}"

    def one(c, name, ids, tokens=256, cold=True):
        s = ec.ask(c.sock, ec.Stream(ids, tokens), case.limit)
        return {**result(name, [s], cold, may_end=True), "tokens": [s.tokens]}, s

    def run(c, rep):
        out = []
        for n in lengths:
            r, s = one(c, f"exact/{n}", c.prompts[want(n)])
            out.append(r)
            if n == 2048 and "repeat" in names:
                out.append(one(c, "exact/repeat", c.prompts[want(n)], cold=False)[0])
        if "turns" in names:
            ids, ss = list(c.prompts["exact/turns"]), []
            for t in range(3):
                r, s = one(c, "exact/turns", ids, 64, cold=False)
                ss.append(s)
                ids = ids + s.tokens + c.prompts[f"exact/turns/{t}"]
            out.append({**result("exact/turns", ss, False, may_end=True), "tokens": [s.tokens for s in ss]})
        if "eight" in names:
            alone = [one(c, "exact/alone", c.prompts[f"exact/eight/{i}"], 128)[1] for i in range(8)]
            out.append({**result("exact/alone", alone, may_end=True), "tokens": [s.tokens for s in alone]})
            ss = [ec.Stream(c.prompts[f"exact/eight/{i}"], 128) for i in range(8)]
            ec.drive(c.sock, ss, case.limit)
            out.append({**result("exact/eight", ss, False, may_end=True), "tokens": [s.tokens for s in ss], "like_alone": sum(a.tokens == b.tokens for a, b in zip(alone, ss))})
        return out
    wants = {want(n): {"kind": "text", "tokens": n, "seed": f"exact/{n}"} for n in lengths}
    if "repeat" in names and 2048 not in lengths:
        raise ValueError("exact: repeat needs 2048 in the list")
    seconds = sum(n / PREFILL_TOK_S + decode_seconds(1, 256) for n in lengths)
    if "repeat" in names:
        seconds += decode_seconds(1, 256)
    if "turns" in names:
        wants["exact/turns"] = {"kind": "text", "tokens": 600, "seed": "exact/turns"}
        wants |= {f"exact/turns/{t}": {"kind": "piece", "tokens": 200, "seed": f"exact/turns/{t}"} for t in range(3)}
        seconds += decode_seconds(1, 192) + 1
    if "eight" in names:
        wants |= {f"exact/eight/{i}": {"kind": "chat", "tokens": 300 + 60 * i, "seed": f"exact/eight/{i}", "topic": i} for i in range(8)}
        seconds += 8 * decode_seconds(1, 128) + decode_seconds(8, 128) + 2
    case = Case("exact", "exact", 1, seconds, run, wants, [f"exact/{n}" for n in names])
    return case


def needle(lengths: list) -> Case:
    def run(c, rep):
        out = []
        for n in lengths:
            s = ec.ask(c.sock, ec.Stream(c.prompts[f"needle/{n}"], 96), case.limit)
            text = c.decode_text([s.tokens])[0]
            from prompts import NEEDLES
            out.append({**result(f"needle/{n}", [s], may_end=True), "found": sum(x in text for x in NEEDLES), "of": len(NEEDLES), "reply": text[:400]})
        return out
    case = Case("needle", "needle", 1, sum(n / PREFILL_TOK_S + 2 for n in lengths), run,
                {f"needle/{n}": {"kind": "needle", "tokens": n, "seed": f"needle/{n}"} for n in lengths})
    return case


def score(n: int, _reps=1, lanes=0) -> Case:
    name = f"score/{n}" + (f"@{lanes}" if lanes else "")

    def run(c, rep):
        ids, r, wrong = c.prompts[f"score/{n}"], {}, []

        def ask():
            try:
                r.update(ec.command(c.sock, "score", case.limit, ids=ids, top=True, seconds=case.limit))
            except (ec.EngineDown, ec.Refused) as e:
                wrong.append(e)
        ec.command(c.sock, "clear_prefixes", 200)
        ss = [ec.Stream(c.prompts[f"{name}/{i}"], 600, 0.6, 70 + i) for i in range(lanes)]
        t = threading.Thread(target=ask)
        if ss:
            begun = []
            ec.drive(c.sock, ss, case.limit, tick=lambda: begun or not all(len(s.at) >= 16 for s in ss) or (begun.append(1), t.start()))
        else:
            t.start()
        t.join()
        if wrong:
            raise wrong[0]
        out = {"case": name, "prompt_sha256": sha(ids), "prompt_tokens": len(ids) + sum(s.done["prompt_tokens"] for s in ss), "problems": [], "metrics": {},
               "mean_nll": sum(r["nll"]) / len(r["nll"]), "nll": r["nll"], "top": r["top"], "digits": r.get("digits", 6)}
        return [out]
    wants = {f"score/{n}": {"kind": "source", "tokens": n, "seed": "score"}, **{f"{name}/{i}": {"kind": "chat", "tokens": 400, "seed": f"{name}/{i}", "topic": i} for i in range(lanes)}}
    case = Case("score", name, 1, n / PREFILL_TOK_S * (2 if lanes else 1) + 10, run, wants)
    return case


def agree(n: int, _reps=1, context=0, tokens=256) -> Case:
    name = f"agree/{n}" + (f"@{context}" if context else "")

    def run(c, rep):
        common, first = c.prompts.get(f"{name}/common", []), 0
        if common:
            first = ec.ask(c.sock, ec.Stream(common, 1), case.limit).done["prompt_tokens"]
        ss = [ec.Stream(common + c.prompts[f"{name}/{i}"], tokens) for i in range(n)]
        ec.drive(c.sock, ss, case.limit)
        r = result(name, ss, cold=False, may_end=True)
        r["prompt_tokens"] += first
        same = 0
        for s in ss:
            ids = s.body["prompt_ids"] + s.tokens
            ec.command(c.sock, "clear_prefixes", 200)               # the score needs every row computed
            top = ec.command(c.sock, "score", case.limit, ids=ids, top=True, seconds=case.limit)["top"]
            same += sum(x == y for x, y in zip(top[len(s.body["prompt_ids"]) - 1:], s.tokens))
            r["prompt_tokens"] += len(ids)
        r.update(first_choice=same, rows=sum(len(s.tokens) for s in ss))
        return [r]
    wants = {f"{name}/{i}": {"kind": "piece", "tokens": 256, "seed": f"{name}/{i}"} if context else {"kind": "chat", "tokens": 700, "seed": f"{name}/{i}", "topic": i} for i in range(n)}
    if context:
        wants[f"{name}/common"] = {"kind": "text", "tokens": context - 256, "seed": f"{name}/common"}
    case = Case("agree", name, 1, decode_seconds(n, tokens) + (n + bool(context)) * (context + 1000) / PREFILL_TOK_S + 1, run, wants)
    return case


HEAT, MIN_P = 0.6, 0.005                                        # of every request of the speed cases
FLOOR = -HEAT * math.log(MIN_P)                                 # nats below the first choice where the engine cuts: min_p counts after the temperature
LOOSE = 1.0                                                     # nats that the decode path and the prefill path may differ in one row
LOOKED = 80                                                     # engines without af_score_gap: unlikely tokens that are looked at more closely, each costs a prompt


def sampled(n: int, rounds=1, tokens=256) -> Case:
    name = f"sampled/{n}"

    def run(c, rep):
        ss = [[ec.Stream(c.prompts[f"{name}/{k}/{i}"], tokens, HEAT, 1000 * k + i, min_p=MIN_P) for i in range(n)] for k in range(rounds)]
        for group in ss:
            ec.drive(c.sock, group, case.limit)
        ss = [s for group in ss for s in group]
        r = result(name, ss, cold=False, may_end=True)

        direct = (ec.health(c.sock) or {}).get("af_score_gap") == 1

        def read(ids):
            ec.command(c.sock, "clear_prefixes", 200)               # the score needs every row computed
            r["prompt_tokens"] += len(ids)
            fields = {"gap": True} if direct else {"top": True}
            return ec.command(c.sock, "score", case.limit, ids=ids, seconds=case.limit, **fields)
        means, unlikely, gaps = [], [], []
        for s in ss:
            ids, first = s.body["prompt_ids"] + s.tokens, len(s.body["prompt_ids"])
            got = read(ids)
            nll = got["nll"][first - 1:]
            means.append(sum(nll) / len(nll))
            if direct:
                # Use the very same row for the top and the sampled token. The prompt rows do not count.
                gap = got.get("gap")
                if (not isinstance(gap, list) or len(gap) != len(ids) - 1 or
                        any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in gap)):
                    raise ec.Refused("score: missing or invalid gaps")
                gaps += gap[first - 1:]
            else:
                # Older engines return the first choice but not its likelihood. Re-read the least likely targets.
                top = got["top"][first - 1:]
                unlikely += [(x, ids[:first + i] + [top[i]]) for i, x in enumerate(nll) if x > FLOOR + LOOSE and top[i] != s.tokens[i]]
        if direct:
            count = looked = sum(x > FLOOR for x in gaps)
            impossible, furthest = sum(x > FLOOR + LOOSE for x in gaps), max(gaps) - FLOOR
        else:
            unlikely.sort(key=lambda x: -x[0])
            below = [x - read(ids)["nll"][-1] - FLOOR for x, ids in unlikely[:LOOKED]]
            count, looked = len(unlikely), len(below)
            impossible, furthest = sum(x > LOOSE for x in below), max(below, default=None)
        r.update(rows=sum(len(s.tokens) for s in ss), reply_nll=means, unlikely=count, looked=looked, impossible=impossible, furthest=furthest)
        return [r]
    wants = {f"{name}/{k}/{i}": {"kind": "chat", "tokens": 700, "seed": f"{name}/{k}/{i}", "topic": 8 * k + i} for k in range(rounds) for i in range(n)}
    case = Case("sampled", name, 1, rounds * decode_seconds(n, tokens) + (rounds * n + LOOKED / 2) * 1000 / PREFILL_TOK_S + 1, run, wants)
    return case


def long(n: int) -> Case:
    def run(c, rep):
        s = ec.ask(c.sock, ec.Stream(c.prompts[f"long/{n}"], 96), case.limit)
        text = c.decode_text([s.tokens])[0]
        from prompts import NEEDLES
        h = ec.health(c.sock) or {}
        first = {**result(f"long/{n}", [s], may_end=True), "found": sum(x in text for x in NEEDLES), "of": len(NEEDLES), "kv_used_tokens": h.get("kv_used_tokens")}
        ss = [ec.Stream(c.prompts[f"long/eight/{i}"], 64) for i in range(8)]
        ec.drive(c.sock, ss, case.limit)
        h = ec.health(c.sock) or {}
        return [first, {**result("long/eight", ss, may_end=True), "kv_used_tokens": h.get("kv_used_tokens")}]
    each = n // 2
    case = Case("long", f"long/{n}", 1, (n + 8 * each) / PREFILL_TOK_S * 1.5, run,
                {f"long/{n}": {"kind": "needle", "tokens": n, "seed": "long"}, **{f"long/eight/{i}": {"kind": "text", "tokens": each, "seed": f"long/eight/{i}"} for i in range(8)}})
    return case


def pace(n: int) -> float:
    """Seconds between the short requests of paused, so that they spread over the time the prompt takes."""
    return n / PREFILL_TOK_S / (SHORTS + 1)


def ended(ids: list) -> list:
    return ids[:ids.index(END)] if END in ids else ids


def settle(c, seconds=60.0):
    """Waits for what clients that left still have running, or the next count of the engine would be wrong."""
    end = time.time() + seconds
    while time.time() < end and (h := ec.health(c.sock)) and (h.get("active_sessions") or h.get("pending_requests")):
        time.sleep(0.05)


def colours_in(text: str) -> list:
    return [w for w in COLOURS if w in re.findall("[a-z]+", text.lower())]


def crosstalk(names: list) -> Case:
    counts = [int(x) for x in names if x.isdigit()]
    plans = [(n, "") for n in counts] + [(counts[0], k) for k in KINDS if k in names]
    label = lambda n, kind: f"crosstalk/{n}" + (f"+{kind}" if kind else "")
    source = lambda n, kind: label(n, kind if kind in ("prefix", "image") else "")          # quit and queued send the prompts of the plain case
    sources = {source(*p): [f"{source(*p)}/{i}" for i in range(p[0])] for p in plans}
    opener, wants, words, colours = "crosstalk/opener", {}, {}, {}

    def want(key, tokens, **more):
        wants[key] = {"kind": "code", "tokens": tokens, "seed": key, "word": len(words), **more}
        words[key] = code_word(len(words))
    for src, keys in sources.items():
        for i, k in enumerate(keys):
            want(k, SIZES[i % len(SIZES)], **({"common": [COMMON, src]} if src.endswith("+prefix") else {}))
            if src.endswith("+image"):
                colours[k] = wants[k]["colour"] = list(COLOURS)[i % len(COLOURS)]
        if src.endswith("+prefix"):
            want(f"{src}/before", 25, common=[COMMON, src])
    if any(k == "queued" for _, k in plans):
        want(opener, OPENER)
        sources[opener] = [opener]
    if len(set(words.values())) < len(words):
        raise ValueError(f"crosstalk: {len(words)} prompts are more than there are code words")

    def stream(c, key, files):
        p = c.prompts[key]
        if isinstance(p, list):
            return ec.Stream(p, REPLY, cache_before_suffix=2)           # as the HTTP server does for a direct answer: the block of thoughts is not kept
        return ec.Stream(p["ids"], REPLY, images=pictures(p, files))

    def burst(c, kind, keys, b, files):
        """-> (streams of `keys`, a request that was sent before them and is not judged)"""
        ss = [stream(c, k, files) for k in keys]
        if kind == "quit":
            for j, s in enumerate(ss):
                if j % 3 == b % 3:
                    s.leave = 3 * (j // 3 % 2)                      # while its prompt waits or is read, or after three tokens
        if kind == "queued":
            first = ss[0]
            due = lambda j: lambda: first.over or time.perf_counter() - first.sent > 0.3 + 0.02 * j
            ec.drive(c.sock, [first], case.limit, later=[(s, due(j)) for j, s in enumerate(ss[1:])])
            return ss, []
        before = [ec.ask(c.sock, stream(c, f"{keys[0].rpartition('/')[0]}/before", files), case.limit)] if kind == "prefix" else []
        ec.drive(c.sock, ss, case.limit)
        if kind == "quit":
            settle(c)
        return ss, before

    def run(c, rep):
        files, alone, skipped, bursts, tiny = [], {}, {}, {}, 0
        try:
            tiny += c.clear()
            for src, keys in sources.items():
                try:
                    for k in keys:
                        alone[k] = ec.ask(c.sock, stream(c, k, files), case.limit)
                except ec.Refused as e:
                    if not src.endswith("+image"):
                        raise
                    skipped[src] = str(e)
            for n, kind in plans:
                src = source(n, kind)
                if src in skipped:
                    continue
                for b in range(BURSTS):
                    tiny += c.clear()                               # a stored prompt is not read again, so it cannot be mixed up either
                    keys = [opener] * (kind == "queued") + [f"{src}/{(i + 3 * b) % n}" for i in range(n)]
                    bursts.setdefault((n, kind), []).append((keys, *burst(c, kind, keys, b, files)))
        finally:
            for f in files:
                if os.path.exists(f):
                    os.unlink(f)
        replies = [*alone.values(), *(s for x in bursts.values() for _, ss, _ in x for s in ss)]
        said = dict(zip(map(id, replies), c.decode_text([ended(s.tokens) for s in replies])))
        every = list(words.values())
        # A prompt that the model answers wrongly on its own cannot show anything
        good = {k: words[k] in said[id(s)] for k, s in alone.items()}
        named = {k: k in colours and colours_in(said[id(s)]) == [colours[k]] for k, s in alone.items()}
        out = []
        for name in ("crosstalk/alone", "crosstalk/alone+image"):
            if one := {k: s for k, s in alone.items() if (k in colours) == name.endswith("+image")}:
                out.append({**result(name, list(one.values()), False, may_end=True), "tokens": [s.tokens for s in one.values()], "asked": len(one), "right": sum(good[k] for k in one)})
        out[0]["prompt_tokens"] += tiny
        for (n, kind), x in bursts.items():
            stay = [(b, j, k, s) for b, (keys, ss, _) in enumerate(x) for j, (k, s) in enumerate(zip(keys, ss)) if s.leave is None]
            gone = [s for _, ss, _ in x for s in ss if s.leave is not None]
            before = [s for _, _, more in x for s in more]
            r = {**result(label(n, kind), [s for *_, s in stay], False, may_end=True), "tokens": [s.tokens for *_, s in stay], "asked": len(stay), "right": 0, "unread": 0, "left": len(gone),
                 "stored": sum(s.done["cached_tokens"] > (COMMON + 256 if kind == "prefix" else 0) for *_, s in stay), "maybe_tokens": sum(len(s.body["prompt_ids"]) for s in gone), "wrong": [], "other": []}
            r["prompt_tokens"] += sum(s.done["prompt_tokens"] for s in before)
            for b, j, k, s in stay:
                text, at = said[id(s)], {"burst": b + 1, "request": j + 1, "tokens": len(s.body["prompt_ids"])}
                foreign = [w for w in every if w in text and w != words[k]]
                if foreign or good[k] and words[k] not in text or named[k] and colours_in(text) != [colours[k]]:
                    whose = next((i + 1 for i, q in enumerate(x[b][0]) if words[q] in foreign), None)
                    r["wrong"].append({**at, "want": words[k] + (f" {colours[k]}" if named[k] else ""), "got": text[:120], "whose": whose})
                elif not good[k]:
                    r["unread"] += 1
                else:
                    r["right"] += 1
                    if ended(s.tokens) != ended(alone[k].tokens):
                        r["other"].append({**at, "at": stats.first_difference(ended(s.tokens), ended(alone[k].tokens))})
            out.append(r)
        return out + [{"case": label(n, kind), "problems": [], "metrics": {}, "prompt_tokens": 0, "skipped": skipped[source(n, kind)]} for n, kind in plans if source(n, kind) in skipped]
    # Every request of a burst can have to read the common part itself, because they are admitted together
    tokens = lambda keys: sum(wants[k]["tokens"] + wants[k].get("common", [0])[0] for k in keys)
    seconds = sum(tokens(keys) / PREFILL_TOK_S + decode_seconds(1, REPLY) * len(keys) for keys in sources.values())
    for n, kind in plans:
        first = {"queued": [opener], "prefix": [f"{source(n, kind)}/before"]}.get(kind, [])
        seconds += BURSTS * (tokens(sources[source(n, kind)] + first) / PREFILL_TOK_S + decode_seconds(8, n * REPLY) / 8 + decode_seconds(1, REPLY) * len(first))
    case = Case("crosstalk", "crosstalk", 1, seconds + 5, run, wants, ["crosstalk/alone", *["crosstalk/alone+image"] * bool(colours), *(label(*p) for p in plans)])
    return case


def paused(n: int, _reps=1) -> Case:
    name = f"paused/{n}"

    def run(c, rep):
        runs, keys, tiny = [], [f"{name}/short/{k}" for k in range(SHORTS)], c.clear()
        alone = [ec.ask(c.sock, ec.Stream(c.prompts[k], 64), case.limit) for k in keys]
        for make in (lambda: ec.Command("score", ids=c.prompts[f"score/{n}"], top=True, seconds=case.limit), lambda: ec.Stream(c.prompts[f"{name}/text"], 128)):
            for disturb in (False, True):
                tiny += c.clear()
                big = make()
                short = [ec.Stream(c.prompts[k], 64) for k in keys] if disturb else []
                due = lambda k: lambda: big.over or time.perf_counter() - big.sent > (k + 1) * pace(n)
                ec.drive(c.sock, [big], case.limit, later=[(s, due(k)) for k, s in enumerate(short)])
                runs.append((big, short, sum(s.first < (big.first or big.ended) for s in short)))
        (a, _, _), (b, s1, d1), (x, _, _), (y, s2, d2) = runs
        texts, words = c.decode_text([ended(s.tokens) for s in alone + s1 + s2]), [code_word(k) for k in range(SHORTS)]
        good, texts = [w in t for w, t in zip(words, texts)], texts[SHORTS:]        # a prompt that the model answers wrongly on its own cannot show anything
        mixed_up = lambda i, t: any(w in t for k, w in enumerate(words) if k != i % SHORTS) or good[i % SHORTS] and words[i % SHORTS] not in t
        d = [q - p for p, q in zip(a.done["nll"], b.done["nll"])]
        r = result(name, [x, y, *alone, *s1, *s2], cold=False, may_end=True)
        r["prompt_tokens"] += 2 * n + tiny
        r.update(rows=len(d), mean_nll=sum(a.done["nll"]) / len(d), shift=sum(d) / len(d), worst=max(map(abs, d)), from_row=next((i for i, v in enumerate(d) if v), None),
                 top_changed=sum(p != q for p, q in zip(a.done["top"], b.done["top"])) / len(d), tokens=[x.tokens, y.tokens],
                 differs_at=stats.first_difference(ended(x.tokens), ended(y.tokens)), during=[d1, d2], of=SHORTS,
                 wrong=[{"burst": 1 + i // SHORTS, "request": 1 + i % SHORTS, "tokens": len(s.body["prompt_ids"]), "want": words[i % SHORTS], "got": t[:120], "whose": None}
                        for i, (s, t) in enumerate(zip(s1 + s2, texts)) if mixed_up(i, t)])
        return [r]
    wants = {f"score/{n}": {"kind": "source", "tokens": n, "seed": "score"}, f"{name}/text": {"kind": "text", "tokens": n, "seed": f"{name}/text"}}
    wants |= {f"{name}/short/{k}": {"kind": "code", "tokens": 200, "seed": f"{name}/short/{k}", "word": k} for k in range(SHORTS)}
    case = Case("paused", name, 1, 4 * n / PREFILL_TOK_S + 2 * decode_seconds(1, 128) + 3 * SHORTS * decode_seconds(1, 64) + 5, run, wants)
    return case


# ---- parsing ----------------------------------------------------------------------------------------------------------------------------
def stand_for(names: dict):
    """Sets what a suite without cases and the names of SETS stand for. A run that goes on needs the cases it was begun with, whatever is the default by now."""
    DEFAULTS.update(names["defaults"])
    SETS.update(names["sets"])


def expand(specs: list) -> list[Case]:
    """["prefill 32768x2", "decode", "quick"] -> cases. A suite named twice takes the cases of the first entry only once each."""
    flat: list[str] = []
    for s in specs:
        flat += SETS[s] if s in SETS else [s]
    out: dict[str, Case] = {}
    for spec in flat:
        suite, _, rest = spec.partition(" ")
        if suite not in DEFAULTS:
            raise ValueError(f"unknown suite {suite!r}, known: {', '.join([*DEFAULTS, *SETS])}")
        words = (rest or DEFAULTS[suite]).split()
        if suite in ("exact", "crosstalk"):
            if bad := [w for w in words if not (w.isdigit() or w in (("repeat", "turns", "eight") if suite == "exact" else KINDS))]:
                raise ValueError(f"{suite}: unknown case {bad[0]!r}")
            if suite == "crosstalk" and (not words[0].isdigit() or any(w.isdigit() and not 2 <= int(w) <= 64 for w in words)):
                raise ValueError("crosstalk: begins with the number of requests at a time, 2 to 64")
            cases = [exact(words) if suite == "exact" else crosstalk(words)]
        else:
            items = []
            for w in words:
                m = re.fullmatch(r"(c?)(\d+)(?:@(\d+))?(?:x(\d+))?" if "+" not in w else r"(c)(\d+)()\+([a-z]+?)(?:x(\d+))?", w)
                kind = m[4] if m and "+" in w else ""
                reps = m and int(m[m.re.groups] or 1)
                if (not m or bool(m[1]) != (suite == "decode") or (m[3] and suite not in ("decode", "score", "agree")) or int(m[2]) < 1 or reps < 1 or kind not in ASKS):
                    raise ValueError(f"{suite}: cannot read the case {w!r}")
                items.append((int(m[2]), reps, *([int(m[3])] if m[3] else [0, kind] if kind else [])))
            if suite == "needle":
                cases = [needle([i[0] for i in items])]
            elif suite == "long":
                cases = [long(i[0]) for i in items]
            else:
                cases = [{"prefill": prefill, "decode": decode, "mixed": mixed, "late": late, "burst": burst, "fanout": fanout, "sessions": sessions, "image": image, "score": score, "agree": agree, "sampled": sampled, "paused": paused}[suite](*i) for i in items]
        for c in cases:
            out.setdefault(c.name, c)
    return list(out.values())


def matches(case: str, patterns: list, metric="") -> bool:
    """Whether a pattern names the case. "decode/c8" covers "decode/c8+direct" too, "decode/* whole_tok_s" only this number of the cases."""
    names = [case, *([case.partition("+")[0]] if case.startswith("decode/") else [])]
    return any(fnmatch.fnmatchcase(n, p) or metric and fnmatch.fnmatchcase(f"{n} {metric}", p) for n in names for p in patterns)
