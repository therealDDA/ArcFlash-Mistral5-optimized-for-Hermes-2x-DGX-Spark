#!/usr/bin/env python3
"""Prompts of the benchmark as token ids. The same request always gives the same ids, on every machine and for every arm.

Runs as a separate program with the server's python, because the tokenizer needs its packages:

  prompts.py build  --model-dir DIR < wants.json > ids.json     wants: {"id": {"kind": ..., "tokens": N, "seed": "..."}}
  prompts.py decode --model-dir DIR < ids.json   > texts.json   ids: [[...], ...]

Kinds: text     prose from the sentence templates below, exactly N tokens, starts with BOS and a salt of 64 tokens that no other seed shares
       piece    the same without BOS and salt, to be appended to something
       chat     a writing task with notes, about N tokens, in the chat format
       needle   about N tokens of prose in the chat format with NEEDLES at DEPTHS and a question that asks for all of them
       source   the first N tokens of this repository's own text and code, for the score test
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SALT = 64
NEEDLES = ("AMBER-COMPASS-4129", "TITANIUM-ORCHID-8472", "COBALT-FALCON-9134", "CRIMSON-VECTOR-6219")     # the four of upstream's test
DEPTHS = (0.05, 0.35, 0.65, 0.95)

WHO = ("the harbour master", "a retired surveyor", "the night librarian", "our eldest cousin", "the ferry pilot", "a botanist from the coast", "the clockmaker",
       "two apprentices", "the village baker", "a patient mechanic", "the orchestra's archivist", "an engineer on leave", "the lighthouse keeper", "a travelling teacher")
DID = ("measured", "repaired", "described", "forgot about", "drew a map of", "argued over", "catalogued", "walked past", "photographed", "rebuilt", "listened to",
       "wrote a letter about", "sold", "painted")
WHAT = ("the old pumping station", "a crate of brass fittings", "the northern footpath", "three unopened ledgers", "the abandoned greenhouse", "a leaking canal gate",
        "the winter timetable", "an unfinished bridge", "the copper roof", "a set of tide tables", "the parish well", "a broken telescope", "the quarry road", "the seed store")
WHEN = ("before sunrise", "during the long drought", "on the second Tuesday of March", "after the market closed", "while the river was still high", "in the last week of autumn",
        "shortly after the storm", "on the way back from the hills", "at the end of a quiet season", "when the snow had melted")
WHY = ("because nobody else had the key", "although the letter advised against it", "so that the children could cross safely", "in exchange for a cart of firewood",
       "without telling the council", "and kept the receipt for years", "to settle an old bet", "since the instruments could not be trusted", "and found the figures did not agree",
       "just to see how the light fell in the evening")
JOIN = ("Later, ", "According to the minutes, ", "It is said that ", "In the same year, ", "By then, ", "Quite unexpectedly, ", "For reasons that were never written down, ", "")
TASKS = ("a detailed history of how a small harbour town built its first lighthouse", "an essay on why bread recipes differ so much between valleys",
         "a long letter from a railway surveyor to her sister about one winter of work", "a chapter of a novel that begins with a missing key",
         "an explanation of how tides work for curious adults, with everyday examples", "a report on the restoration of an old botanical garden",
         "a travel account of a slow journey along a canal", "a portrait of a village orchestra through one difficult season",
         "a careful description of a clockmaker's workshop and the people who visit it", "an essay on maps, and what they leave out",
         "a story about two neighbours who share a well", "a guide to walking in the hills in every season")


def rng(seed: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "big"))


def sentence(r: random.Random) -> str:
    s = f"{r.choice(JOIN)}{r.choice(WHO)} {r.choice(DID)} {r.choice(WHAT)} {r.choice(WHEN)}, {r.choice(WHY)}."
    if r.random() < 0.25:
        s = f"{s[:-1]}, which took {r.randint(2, 90)} days and cost {r.randint(3, 900)} crowns."
    return s[0].upper() + s[1:]


def prose(r: random.Random, words: int) -> str:
    out, n = [], 0
    while n < words:
        p = " ".join(sentence(r) for _ in range(r.randint(3, 7)))
        out.append(p)
        n += p.count(" ") + 1
    return "\n\n".join(out)


class Words:
    """A stand-in tokenizer for tests: one token per word, no packages, no model files."""
    bos_id = 1

    def __init__(self, _dir=""):
        self.names = {}

    def encode_text(self, text):
        out = []
        for w in text.split():
            t = 1000 + int.from_bytes(hashlib.sha256(w.encode()).digest()[:4], "big") % 120000
            self.names[t] = w
            out.append(t)
        return out

    def encode_chat(self, messages, reasoning_effort="none"):
        return [1, 3, *self.encode_text(messages[-1]["content"]), 4], []


    def decode_ids(self, ids, skip_special=False):
        for w in (*NEEDLES, "the"):
            self.encode_text(w)
        return " ".join(self.names.get(i, "?") for i in ids)


def pieces(tok, r: random.Random, n: int) -> list[int]:
    """Exactly n tokens of prose. Encoded in parts, so that the length of a part does not change the tokens before it."""
    out: list[int] = []
    while len(out) < n:
        out += tok.encode_text(prose(r, min(4000, max(60, n - len(out)))) + "\n\n")
    return out[:n]


def build(tok, want: dict) -> list[int]:
    kind, n, r = want["kind"], want["tokens"], rng(want["seed"])
    if kind == "piece":
        return pieces(tok, r, n)
    if kind == "text":
        salt = tok.encode_text(" ".join(f"{r.getrandbits(32):08x}" for _ in range(SALT)))[:SALT]
        return ([tok.bos_id, *salt, *pieces(tok, r, n)])[:n]
    if kind == "chat":
        # The notes are different for every seed, the task decides what the reply is like.
        task = TASKS[want.get("topic", 0) % len(TASKS)]
        notes = tok.decode_ids(pieces(tok, r, max(8, n - 80))) if not isinstance(tok, Words) else prose(r, n - 40)
        return tok.encode_chat([{"role": "user", "content": f"Notes from the archive:\n\n{notes}\n\nUsing the mood of these notes, write {task}. "
                                 "Write at least 2,000 words of continuous prose without headings or lists."}], reasoning_effort="none")[0]
    if kind == "needle":
        body = pieces(tok, r, n) if not isinstance(tok, Words) else None
        parts, at = [], 0
        words = prose(r, n).split(" ") if body is None else None
        size = len(body or words)
        for i, (needle, depth) in enumerate(zip(NEEDLES, DEPTHS), 1):
            cut = int(size * depth)
            parts.append(tok.decode_ids(body[at:cut]) if body is not None else " ".join(words[at:cut]))
            parts.append(f"\n\nImportant: secret code number {i} is {needle} . Remember it.\n\n")
            at = cut
        parts.append(tok.decode_ids(body[at:]) if body is not None else " ".join(words[at:]))
        return tok.encode_chat([{"role": "user", "content": "".join(parts) + "\n\nThe text above contains four secret codes. List all four, in order, "
                                 "one per line, and nothing else."}], reasoning_effort="none")[0]
    if kind == "source":
        out: list[int] = [tok.bos_id]
        for name in ("README.md", "CHANGELOG.md", "server/http_server.py", "src/rdma_mesh.cpp", "src/engine.cu"):
            path = os.path.join(ROOT, name)
            if len(out) < n and os.path.isfile(path):
                with open(path, encoding="utf-8", errors="replace") as f:
                    out += tok.encode_text(f.read(n * 8))
        return (out + pieces(tok, r, max(0, n - len(out))))[:n]
    raise SystemExit(f"unknown prompt kind {kind}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("build", "decode"))
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--tokenizer", choices=("tekken", "words"), default="tekken", help="words is for the tests of the harness")
    a = ap.parse_args()
    if a.tokenizer == "words":
        tok = Words()
    else:
        sys.path.insert(0, os.path.join(ROOT, "server"))
        from tekken_tokenizer import TekkenTokenizer
        with contextlib.redirect_stdout(sys.stderr):        # it reports which tokenizer it found
            tok = TekkenTokenizer(a.model_dir)
    data = json.load(sys.stdin)
    json.dump({k: build(tok, w) for k, w in data.items()} if a.cmd == "build" else [tok.decode_ids(x) for x in data], sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
