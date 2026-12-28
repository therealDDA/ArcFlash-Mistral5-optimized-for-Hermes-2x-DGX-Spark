#!/usr/bin/env python3
"""Talks to the engine's Unix socket: health, waiting for idle, the ArcFlash commands and the stall rule of the watchdog.

  health SOCK                     the engine's health reply as JSON, exit 1 without an answer
  idle SOCK --max SEC             waits until no session is active, exit 0 idle, 1 still busy, 2 no answer
  drain SOCK --max SEC            the same through the engine's own drain command, which also refuses new requests where the engine can.
                                  An engine without the command is polled like idle
  watch SOCK --stall SEC --legacy SEC [--period SEC]
                                  runs until the engine stops making progress, then prints the reason and exits 3
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time


def one_line(path: str, body: dict, timeout: float) -> dict | None:
    """One line out, one line back. None without a usable answer."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(path)
            s.sendall(json.dumps(body).encode() + b"\n")
            buf = b""
            while b"\n" not in buf[-65536:] and len(buf) < 1 << 26:
                b = s.recv(65536)
                if not b:
                    break
                buf += b
        d = json.loads(buf.split(b"\n", 1)[0])
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def health(path: str, timeout: float = 5.0) -> dict | None:
    return one_line(path, {"health": True}, timeout)


def admin(path: str, name: str, timeout: float = 150.0, **fields) -> dict | None:
    """An ArcFlash command (include/af_admin.h). None when this engine has none: it would take the line for a request to generate."""
    h = health(path)
    if h is None or not h.get("af_admin"):
        return None
    return one_line(path, {"af": name, **fields}, timeout)


class Stall:
    """active sessions and no progress for longer than the limit, or no health answer for that long.

    An engine with af_idle_ms reports the time since its last command or token. Without it, only the counters of the health reply
    can show progress, and they stand still during a long cold prefill, so the limit is much longer.
    """

    def __init__(self, stall: float, legacy: float):
        self.stall, self.legacy = stall, legacy
        self.seen = None
        self.since = None
        self.silent = None

    def poll(self, h: dict | None, now: float) -> str | None:
        if h is None:
            if self.silent is None:
                self.silent = now
            if now - self.silent > self.stall * 2:
                return f"no health answer for {now - self.silent:.0f} s"
            return None
        self.silent = None
        active = int(h.get("active_sessions") or 0)
        if "af_idle_ms" in h:
            idle = float(h["af_idle_ms"]) / 1000
            if active and idle > self.stall:
                if self.since is not None:            # second poll in a row
                    return f"{active} active sessions and no progress for {idle:.0f} s"
                self.since = now
            else:
                self.since = None
            return None
        mark = json.dumps({k: v for k, v in h.items() if "uptime" not in k and "time" not in k}, sort_keys=True)
        if not active or mark != self.seen:
            self.seen, self.since = mark, now
            return None
        if now - self.since > self.legacy:
            return f"{active} active sessions and no counter moved for {now - self.since:.0f} s"
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("health", "idle", "drain", "watch"))
    ap.add_argument("sock")
    ap.add_argument("--max", type=float, default=30)
    ap.add_argument("--stall", type=float, default=60)
    ap.add_argument("--legacy", type=float, default=900)
    ap.add_argument("--period", type=float, default=10)
    a = ap.parse_args()
    if a.cmd == "health":
        h = health(a.sock)
        if h is None:
            return 1
        print(json.dumps(h, indent=1))
        return 0
    if a.cmd == "drain" and (r := admin(a.sock, "drain", a.max + 10, seconds=max(a.max, 0.1))) is not None and r.get("ok"):
        return 0 if r.get("idle") else 1
    if a.cmd in ("idle", "drain"):
        end = time.monotonic() + a.max
        told = False
        while True:
            h = health(a.sock)
            if h is None:
                return 2
            n = int(h.get("active_sessions") or 0)
            if not n:
                return 0
            if not told:
                print(f"waiting up to {a.max:.0f} s for {n} active session(s)", flush=True)
                told = True
            if time.monotonic() >= end:
                return 1
            time.sleep(min(1.0, a.period))
    rule = Stall(a.stall, a.legacy)
    while True:
        if why := rule.poll(health(a.sock), time.monotonic()):
            print(why, flush=True)
            return 3
        time.sleep(a.period)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
