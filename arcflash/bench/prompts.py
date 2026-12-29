#!/usr/bin/env python3
"""Prompts of the benchmark as token ids. The same request always gives the same ids, on every machine and for every arm.

Runs as a separate program with the server's python, because the tokenizer needs its packages:

  prompts.py build  --model-dir DIR < wants.json > ids.json     wants: {"id": {"kind": ..., "tokens": N, "seed": "..."}}
  prompts.py decode --model-dir DIR < ids.json   > texts.json   ids: [[...], ...]

Kinds: text     prose from the sentence templates below, exactly N tokens, starts with BOS and a salt of 64 tokens that no other seed shares
       piece    the same without BOS and salt, to be appended to something
       chat     a writing task with notes, about N tokens, in the chat format. "system": M puts a system prompt of about M tokens in front
       program  a programming task with synthetic input records, at most N tokens in the chat format
       needle   about N tokens of prose in the chat format with NEEDLES at DEPTHS and a question that asks for all of them
       code     a message of about N tokens that begins with a code word of its own and ends with the request to repeat it. "word" is the
                number of the code word, "common": [N, seed] puts N tokens in front that other messages share, "colour": "red" adds a
                picture of one colour and asks for its name too. The result is then {"ids", "images": [[height, width, [r, g, b]]]}
       source   the first N tokens of this repository's own text and code, for the score test
"""
from __future__ import annotations

import argparse
import array
import base64
import contextlib
import hashlib
import io
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SALT = 64
NEEDLES = ("AMBER-COMPASS-4129", "TITANIUM-ORCHID-8472", "COBALT-FALCON-9134", "CRIMSON-VECTOR-6219")     # the four of upstream's test
DEPTHS = (0.05, 0.35, 0.65, 0.95)
CODE_A = ("SILVER", "BRONZE", "VELVET", "GRANITE", "MARBLE", "COPPER", "INDIGO", "SCARLET", "WALNUT", "IVORY", "EMERALD", "TOPAZ", "OLIVE", "CANVAS", "PEPPER", "MAPLE",
          "CEDAR", "LINEN", "SAFFRON", "PEWTER")
CODE_B = ("HARBOR", "LANTERN", "PARROT", "WINDOW", "GARDEN", "THUNDER", "SADDLE", "MEADOW", "ANCHOR", "BUTTON", "CASTLE", "DOLPHIN", "ENGINE", "FEATHER", "GLACIER", "HAMMER",
          "ISLAND", "KETTLE", "LADDER", "MIRROR", "NEEDLE", "ORCHARD", "PENCIL", "RIBBON")
COLOURS = {"red": (220, 20, 20), "green": (20, 170, 40), "blue": (20, 50, 220), "yellow": (250, 220, 20), "white": (255, 255, 255), "black": (0, 0, 0)}
PICTURE = (336, 448)        # height and width, both whole numbers of 28 pixels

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


def code_word(i: int) -> str:
    """The same number gives the same word everywhere. All of them differ in both words or in the figures."""
    i %= len(CODE_A) * len(CODE_B)
    return f"{CODE_A[i % len(CODE_A)]}-{CODE_B[(i // len(CODE_A) + i) % len(CODE_B)]}-{1000 + i * 7919 % 9000}"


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
            t = 1000 + int.from_bytes(hashlib.sha256(w.encode()).digest()[:4], "big") % 1000000000
            self.names[t] = w
            out.append(t)
        return out

    def empty_thinking_block(self):
        return [5, 6]

    def encode_chat(self, messages, reasoning_effort="low"):
        ids, images = [1, 3], []
        if len(messages) > 1:                               # a system prompt
            ids[1:1] = [17, *self.encode_text(messages[0]["content"]), 18]
        for part in messages[-1]["content"] if isinstance(messages[-1]["content"], list) else [{"type": "text", "text": messages[-1]["content"]}]:
            if part["type"] == "text":
                ids += self.encode_text(part["text"])
            else:                                       # "picture:red:0" stands for a picture
                _, colour, side = part["image_url"]["url"].split(":")
                h, w = (int(side), int(side)) if int(side) else PICTURE
                ids += [10] * 12
                images.append((h, w, array.array("f", [c for v in COLOURS[colour] for c in [v / 255] * (h * w)]).tobytes()))
        return [*ids, 4], images

    def decode_ids(self, ids, skip_special=False):
        for w in (*NEEDLES, *COLOURS, *map(code_word, range(len(CODE_A) * len(CODE_B)))):
            self.encode_text(w)
        return " ".join(self.names.get(i, "?") for i in ids)


def pieces(tok, r: random.Random, n: int) -> list[int]:
    """Exactly n tokens of prose. Encoded in parts, so that the length of a part does not change the tokens before it."""
    out: list[int] = []
    while len(out) < n:
        out += tok.encode_text(prose(r, min(4000, max(60, n - len(out)))) + "\n\n")
    return out[:n]


def direct(tok, content, system="") -> tuple[list, list]:
    """(token ids, pictures) of a message that is answered without thinking first, as the HTTP server sends it for reasoning_effort "none"."""
    ids, images = tok.encode_chat([*([{"role": "system", "content": system}] if system else []), {"role": "user", "content": content}], reasoning_effort="low")
    return [*ids, *tok.empty_thinking_block()], images


def picture(tok, colour: str, side=0) -> dict:
    """One colour everywhere, `side` pixels wide and high or as large as PICTURE."""
    if isinstance(tok, Words):
        url = f"picture:{colour}:{side}"
    else:
        from PIL import Image
        f = io.BytesIO()
        Image.new("RGB", (side, side) if side else PICTURE[::-1], COLOURS[colour]).save(f, "PNG")
        url = "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def one_colour(h: int, w: int, raw: bytes) -> list:
    """The pixels as the engine gets them are 3 planes of floats. These pictures have one value per plane, which is all that is kept."""
    a = array.array("f", raw)
    out = []
    for c in range(3):
        plane = a[c * h * w:(c + 1) * h * w]
        if len(plane) != h * w or max(plane) - min(plane) > 0.01:
            raise SystemExit("the picture of one colour did not come out of the preprocessing with one value per plane")
        out.append(plane[0])
    return [h, w, out]


def code(tok, want: dict, r: random.Random) -> list[int] | dict:
    n, colour = want["tokens"], want.get("colour")
    fill = lambda q, k: tok.decode_ids(pieces(tok, q, k)) if not isinstance(tok, Words) else " ".join(prose(q, k).split()[:k])
    front = fill(rng(want["common"][1]), want["common"][0]) + "\n\n" if want.get("common") else ""
    ask = "Repeat the code word exactly and nothing else." if not colour else "First repeat the code word exactly, then name the colour of the picture in one word. Write nothing else."
    first = f"The code word is {code_word(want['word'])} .\n\n"
    body = fill(r, n - 28) + "\n\n" if n > 40 else ""
    if not colour:
        return direct(tok, front + first + body + ask)[0]
    ids, images = direct(tok, [{"type": "text", "text": front + first + body}, picture(tok, colour, want.get("side", 0)), {"type": "text", "text": ask}])
    return {"ids": ids, "images": [one_colour(*x) for x in images]}


def program(tok, r, n, topic):
    """Public programming tasks with fresh sample data. No client data or saved replies."""
    tasks = (
        ("Python", "Merge overlapping intervals per station, taking the maximum load at each minute. "
         "Emit consecutive spans of equal load, omitting gaps. Use a sweep line, never a per-minute array."),
        ("C++17", "Pick non-overlapping jobs of maximum total load per station. Use weighted interval scheduling. "
         "Recover the chosen jobs and resolve ties in favour of fewer jobs, then the earliest finish."),
        ("Go", "Find the earliest minute of peak total load for each station, and the duration of all spans at that peak. "
         "Handle simultaneous starts and finishes together. Avoid scanning empty minutes."),
        ("JavaScript for Node.js", "Allocate the fewest tracks at each station so overlapping jobs never share a track. "
         "Process jobs by start time, then input order, and reuse the lowest free track. Print assignments in input order."),
    )
    language, job = tasks[topic % len(tasks)]
    intro = (f"Batch {r.getrandbits(48):012x}. Here are example rows from a job log, in the order received. "
             "The columns are station, start minute, end minute and load. The end is exclusive.\n\n")
    task = (f"\nWrite a complete {language} command-line program for logs in this format. {job} "
            "Read standard input, support unsorted logs, validate every field and give errors with line numbers. "
            "Use only the standard library. Include a test mode with a slow independent reference implementation, "
            "explicit boundary tests and randomized cross-checks. Return only source code. Do not embed these example rows.")
    rows = []
    for _ in range(n // 4):
        t = r.randrange(900)
        rows.append(f"{r.choice(('north', 'lake', 'quay', 'pine'))} {t} {t + r.randint(1, 80)} {r.randint(1, 40)}\n")

    # Fit whole records. Cutting the encoded message would lose the task or chat delimiters.
    def prompt(count):
        return direct(tok, intro + "".join(rows[:count]) + task)[0]

    lo, hi = 0, len(rows) + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if len(prompt(mid)) <= n:
            lo = mid
        else:
            hi = mid
    if not lo:
        raise ValueError("program prompt needs room for the task and an example row")
    return prompt(lo)


def build(tok, want: dict) -> list[int] | dict:
    kind, n, r = want["kind"], want["tokens"], rng(want["seed"])
    if kind == "piece":
        return pieces(tok, r, n)
    if kind == "text":
        salt = tok.encode_text(" ".join(f"{r.getrandbits(32):08x}" for _ in range(SALT)))[:SALT]
        return ([tok.bos_id, *salt, *pieces(tok, r, n)])[:n]
    if kind == "program":
        return program(tok, r, n, want.get("topic", 0))
    if kind == "chat":
        # The notes are different for every seed, the task decides what the reply is like.
        task = TASKS[want.get("topic", 0) % len(TASKS)]
        text = lambda k: tok.decode_ids(pieces(tok, r, max(8, k))) if not isinstance(tok, Words) else " ".join(prose(r, k).split()[:k])
        notes = text(n - 80)
        rules = "You are the writer of a small archive. House rules:\n\n" + text(want["system"] - 10) if want.get("system") else ""
        return direct(tok, f"Notes from the archive:\n\n{notes}\n\nUsing the mood of these notes, write {task}. Write at least 2,000 words of continuous prose "
                           "without headings or lists.", rules)[0]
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
        return direct(tok, "".join(parts) + "\n\nThe text above contains four secret codes. List all four, in order, one per line, and nothing else.")[0]
    if kind == "code":
        return code(tok, want, r)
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
        said = io.StringIO()
        with contextlib.redirect_stdout(said):              # it reports which tokenizer it found
            tok = TekkenTokenizer(a.model_dir)
        said = " ".join(said.getvalue().split())
        if tok._mc_tok is None:         # it goes on with a replacement that gives other ids, and every number would be about another text
            sys.exit(f"the official tokenizer did not load from {a.model_dir or 'an empty --model-dir'} ({said}), the benchmark needs mistral-common 1.13.1 or newer")
        print(said, file=sys.stderr)
    data = json.load(sys.stdin)
    json.dump({k: build(tok, w) for k, w in data.items()} if a.cmd == "build" else [tok.decode_ids(x) for x in data], sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
