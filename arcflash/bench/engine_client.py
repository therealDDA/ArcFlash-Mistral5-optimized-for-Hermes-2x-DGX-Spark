"""Client of the engine's Unix socket: one JSON line per request, then {"token":N} lines and a {"done":true,...} line.

All streams of a case run in one thread over a selector, so the arrival times are taken with nothing in between.
"""
from __future__ import annotations

import json
import os
import selectors
import socket
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from af_sock import admin, health  # noqa: E402,F401  the harness uses the launcher's client for these two


class EngineDown(Exception):
    """The connection failed or ended before the reply was complete: the engine died."""


class EngineStuck(Exception):
    """No complete reply within the time limit."""


class Refused(Exception):
    """The engine answered with an error line."""


class Stream:
    leave = None                # a client that goes away after this many tokens, 0 = while its prompt is still waiting or being read

    def __init__(self, prompt_ids, max_tokens, temperature=0.0, seed=7, **extra):
        self.body = {"prompt_ids": prompt_ids, "max_tokens": max_tokens, "temperature": temperature, "seed": seed, "top_p": 1.0, "min_p": 0.005, **extra}
        self.tokens: list[int] = []
        self.at: list[float] = []
        self.sent = 0.0
        self.first = self.ended = None      # when the first token and the end arrived, never replaced by when()
        self.done: dict | None = None
        self._sock = None
        self._buf = b""
        self._out = b""

    def when(self, m: dict, now: float) -> float:
        """Arrival time of a token. The tests replace it with the times of their fake engine."""
        return now

    @property
    def ttft_ms(self):
        return (self.at[0] - self.sent) * 1000

    @property
    def over(self) -> bool:
        return self.done is not None or self.left

    @property
    def left(self) -> bool:
        return self.leave is not None and self.sent > 0 and not self._out and len(self.tokens) >= self.leave

    def _open(self, path):
        self._out = json.dumps(self.body, separators=(",", ":")).encode() + b"\n"
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(10)
            s.connect(path)
            s.setblocking(False)
        except OSError as e:
            raise EngineDown(f"cannot connect to {path}: {e}") from e
        self._sock = s
        self.sent = time.perf_counter()

    def _write(self):
        try:
            self._out = self._out[self._sock.send(self._out[:1 << 20]):]
        except BlockingIOError:
            pass

    def _read(self):
        now = time.perf_counter()
        try:
            b = self._sock.recv(1 << 16)
        except BlockingIOError:
            return
        if not b:
            raise EngineDown(f"the engine closed the connection after {len(self.tokens)} tokens")
        self._buf += b
        *lines, self._buf = self._buf.split(b"\n")
        for raw in lines:
            if not raw:
                continue
            m = json.loads(raw)
            if "token" in m:
                self.first = self.first or now
                self.tokens.append(m["token"])
                self.at.append(self.when(m, now))
            elif m.get("done"):
                self.done, self.ended = m, now
            elif "error" in m:
                raise Refused(str(m["error"]))

    def close(self):
        if self._sock is not None:
            self._sock.close()
            self._sock = None


class Command(Stream):
    """An {"af":...} command that runs beside other streams. `done` is its reply."""
    def __init__(self, name: str, **fields):
        super().__init__([], 0)
        self.name, self.body = name, {"af": name, **fields}

    def _read(self):
        now = time.perf_counter()
        try:
            while b := self._sock.recv(1 << 20):
                self._buf = self._buf or bytearray()
                self._buf += b
                if b.endswith(b"\n"):
                    m = json.loads(self._buf)
                    if not m.get("ok"):
                        raise Refused(f"{self.name}: {m.get('error')}")
                    self.done, self.ended = m, now
                    return
        except BlockingIOError:
            return
        raise EngineDown(f"no answer to the command {self.name}")


def drive(path: str, streams: list, limit: float, later=(), tick=None):
    """Sends all `streams` at once and waits for every reply. `later` holds (stream, condition) pairs that are sent when condition() is
    true, looked at after every received piece, like tick(). Raises EngineDown, EngineStuck or Refused."""
    every = [*streams, *(s for s, _ in later)]
    waiting = list(later)
    sel = selectors.DefaultSelector()
    end = time.perf_counter() + limit
    try:
        def begin(s):
            s._open(path)
            sel.register(s._sock, selectors.EVENT_READ | selectors.EVENT_WRITE, s)
        for s in streams:
            begin(s)
        while any(not s.over for s in every):
            left = end - time.perf_counter()
            if left <= 0:
                raise EngineStuck(f"no complete reply after {limit:.0f} s, tokens so far: {[len(s.tokens) for s in every]}")
            for key, mask in sel.select(min(left, 0.05 if waiting else 1.0)):
                s = key.data
                try:
                    if mask & selectors.EVENT_WRITE:
                        s._write()
                        if not s._out:
                            sel.modify(s._sock, selectors.EVENT_READ, s)
                    if mask & selectors.EVENT_READ:
                        s._read()
                except (BrokenPipeError, ConnectionError) as e:
                    raise EngineDown(f"connection lost after {len(s.tokens)} tokens: {e}") from e
                if s.over and s._sock is not None:
                    sel.unregister(s._sock)
                    s.close()
            if tick:
                tick()
            for item in [w for w in waiting if w[1]()]:
                waiting.remove(item)
                begin(item[0])
            if waiting and all(s.over for s in every if s not in [w[0] for w in waiting]):
                raise EngineStuck("a request that should have started in between never did")
    finally:
        sel.close()
        for s in every:
            s.close()


def ask(path: str, stream: Stream, limit: float) -> Stream:
    drive(path, [stream], limit)
    return stream


def command(path: str, name: str, timeout: float, **fields) -> dict:
    """An {"af":...} command. The caller has checked with health() that this engine has them."""
    from af_sock import one_line
    r = one_line(path, {"af": name, **fields}, timeout)
    if r is None:
        raise EngineDown(f"no answer to the command {name}")
    if not r.get("ok"):
        raise Refused(f"{name}: {r.get('error')}")
    return r
