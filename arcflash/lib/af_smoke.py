#!/usr/bin/env python3
"""Checks a freshly started pair through its own HTTP server. It only ever talks to the address it is given.

  text     greedy answer, compared with the text stored for the same engine class (settings that can change tokens)
  needle   a prompt of about 5,000 tokens with a code word that the answer must contain
  cache    the same prompt again, most of it must come from the prefix cache
  chat     one ordinary chat request
  image    one 64 x 64 red square (skipped when the engine reports no vision)

Prints one line per check: PASS|WARN|FAIL <tab> name <tab> detail. Exit 0 when nothing failed.
The API key is read from API_KEY or NC_API_KEY and never printed.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

WORD = "QUARTZ-7319"
FIXED = "List the first twelve prime numbers, then name the capital cities of France, Japan and Brazil. Be brief."


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    if key := os.environ.get("API_KEY") or os.environ.get("NC_API_KEY"):
        req.add_header("Authorization", "Bearer " + key)
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        return json.load(r)


def get(url: str, timeout: float) -> dict:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=timeout) as r:
        return json.load(r)


def red_png(n: int = 64) -> bytes:
    raw = b"".join(b"\0" + b"\xff\0\0" * n for _ in range(n))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def long_prompt(salt: str) -> str:
    """About 5,000 tokens of plain lines, the code word at one third. The salt keeps an old prefix from answering the first request."""
    lines = [f"Log {salt}. Read the records and answer the question at the end."]
    for i in range(330):
        lines.append(f"Record {i}: station {(i * 37) % 911} reports {(i * 7919) % 10007} units.")
        if i == 110:
            lines.append(f"Record 110b: the maintenance code word is {WORD}.")
    lines.append("What is the maintenance code word? Answer with the code word only.")
    return "\n".join(lines)


def answer(d: dict) -> str:
    return ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


class Smoke:
    def __init__(self, base: str, model: str, timeout: float):
        self.base, self.model, self.timeout, self.failed = base, model, timeout, 0

    def say(self, state: str, name: str, detail: str):
        self.failed += state == "FAIL"
        print(f"{state}\t{name}\t{' '.join(str(detail).split())[:200]}", flush=True)

    def chat(self, content, tokens: int) -> dict:
        return post(self.base + "/v1/chat/completions", {
            "model": self.model, "messages": [{"role": "user", "content": content}], "max_tokens": tokens, "temperature": 0,
            "reasoning_effort": "none"}, self.timeout)

    def run(self, refs: str, klass: str, salt: str):
        for name, fn in (("text", lambda: self.text(refs, klass)), ("needle", lambda: self.needle(salt)), ("chat", self.plain),
                         ("image", self.image)):
            try:
                fn()
            except urllib.error.HTTPError as e:
                self.say("FAIL", name, f"HTTP {e.code}: {e.read(300).decode(errors='replace')}")
            except (OSError, ValueError, LookupError, TypeError, AttributeError, http.client.HTTPException) as e:
                self.say("FAIL", name, f"{type(e).__name__}: {e}")

    def text(self, refs: str, klass: str):
        got = answer(self.chat(FIXED, 32))
        if not got.strip():
            return self.say("FAIL", "text", "empty answer")
        sha = hashlib.sha256(got.encode()).hexdigest()
        old = {}
        try:
            with open(refs, encoding="utf-8") as f:
                old = {k: v for k, v in json.load(f).items() if isinstance(v, dict) and "sha256" in v}
        except (OSError, ValueError, AttributeError):       # none yet, or damaged: says nothing about the engine
            pass
        if klass in old and old[klass]["sha256"] != sha:
            return self.say("WARN", "text", f"differs from the stored answer of this engine class: {got!r}")
        if klass not in old and refs:
            old[klass] = {"sha256": sha, "text": got}
            with open(refs + ".tmp", "w", encoding="utf-8") as f:
                json.dump(old, f, indent=1)
            os.replace(refs + ".tmp", refs)
            return self.say("PASS", "text", f"stored as the reference for {klass}: {got!r}")
        self.say("PASS", "text", repr(got))

    def needle(self, salt: str):
        prompt = long_prompt(salt)
        first = self.chat(prompt, 24)
        n = (first.get("usage") or {}).get("prompt_tokens", 0)
        ok = WORD in answer(first)
        self.say("PASS" if ok else "FAIL", "needle", f"{n} prompt tokens, answer {answer(first)!r}")
        again = self.chat(prompt, 24)
        cached = ((again.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        self.say("PASS" if cached >= min(4096, n * 3 // 4) and n else "FAIL", "cache", f"{cached} of {n} prompt tokens reused")
        if ok and WORD not in answer(again):
            self.say("FAIL", "cache", f"the cached answer lost the code word: {answer(again)!r}")

    def plain(self):
        d = self.chat("Reply with the single word OK.", 8)
        self.say("PASS" if answer(d).strip() else "FAIL", "chat", f"{(d.get('usage') or {}).get('completion_tokens', '?')} tokens, {answer(d)!r}")

    def image(self):
        if not get(self.base + "/health", 10).get("vision", True):
            return self.say("PASS", "image", "skipped, the engine runs without vision")
        url = "data:image/png;base64," + base64.b64encode(red_png()).decode()
        d = self.chat([{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Which color fills this image? One word."}], 16)
        got = answer(d)
        self.say("PASS" if "red" in got.lower() else "WARN" if got.strip() else "FAIL", "image", repr(got))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--refs", default="", help="JSON file with the stored answers")
    ap.add_argument("--class", dest="klass", default="default")
    ap.add_argument("--salt", default=str(int(time.time())))
    ap.add_argument("--timeout", type=float, default=180)
    a = ap.parse_args()
    s = Smoke(a.url.rstrip("/"), a.model, a.timeout)
    s.run(a.refs, a.klass, a.salt)
    return 1 if s.failed else 0


if __name__ == "__main__":
    sys.exit(main())
