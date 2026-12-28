#!/usr/bin/env python3
"""What arcflash/swap.sh asks the shared port, and the record of the last swap. Talks only to the addresses it is given.

  af_swap.py look URL HEALTH_URL                   key=value lines: up (0 or 1), models, busy (a number or unknown), served, health
  af_swap.py ready URL HEALTH_URL MODEL SECONDS    0 once health, /v1/models and one short request work, else 1 and the last reason
  af_swap.py put FILE key=value...                 changes the record in one step
  af_swap.py get FILE key                          prints one value of it
The API key is read from API_KEY or NC_API_KEY and never printed.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError)


def call(url: str, body: dict | None = None, timeout: float = 10):
    req = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    if key := os.environ.get("API_KEY") or os.environ.get("NC_API_KEY"):
        req.add_header("Authorization", "Bearer " + key)
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        return json.load(r)


def why(e: BaseException) -> str:
    if isinstance(e, urllib.error.HTTPError):
        return f"HTTP {e.code}: {' '.join(e.read(300).decode(errors='replace').split())}"
    return f"{type(e).__name__}: {e}"


def busy(h: dict) -> int | None:
    """Requests in flight, in the words of the servers this is used with. None when the server does not say."""
    live = h.get("live")
    if isinstance(live, dict) and "connections" in live:
        return int(live["connections"]) + int(live.get("waiting") or 0)
    if "active_sessions" in h:
        return int(h["active_sessions"]) + int(h.get("pending_requests") or 0)
    if "requests_running" in h:
        return int(h["requests_running"])
    return None


def served(h: dict) -> str:
    """Tokens the server has read and written since its start: they show a request that came and went between two looks. Empty when it does not say."""
    live = h.get("live")
    n = [int(d[k]) for d in (h, live if isinstance(live, dict) else {}) for k in ("prompt_tokens_total", "generation_tokens_total") if isinstance(d.get(k), (int, float))]
    return str(sum(n)) if n else ""


def models(url: str) -> list[str]:
    return [m["id"] for m in call(url + "/v1/models")["data"]]


def look(url: str, health: str):
    h, names = {}, []
    try:
        h = call(health)
    except ERRORS as e:
        h = {"status": why(e)}
    try:
        names = models(url)
    except ERRORS:
        pass
    n = busy(h)
    ok = h.get("status") == "ok"
    print(f"up={int(ok and bool(names))}\nmodels={' '.join(names)}\nbusy={'unknown' if n is None else n}\nserved={served(h)}\nhealth={' '.join(str(h.get('status', 'no status')).split())[:200]}")


def reason(url: str, health: str, model: str) -> str:
    """Empty when the model works, else what does not."""
    try:
        h = call(health)
        if h.get("status") != "ok":
            return f"health says {h.get('status')!r}"
        v = h.get("vision")
        if isinstance(v, str) and v != "ok":                    # the state of a second container. ArcFlash has true or false here
            return f"health says vision is {v!r}"
        if model not in (names := models(url)):
            return f"/v1/models has {', '.join(names) or 'nothing'} instead of {model}"
        d = call(url + "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "Reply with the single word OK."}], "max_tokens": 64}, 120)
        m = d["choices"][0]["message"]
        if not (m.get("content") or m.get("reasoning_content") or m.get("reasoning") or "").strip():
            return "the test request got an empty reply"
    except ERRORS as e:
        return why(e)
    return ""


def ready(url: str, health: str, model: str, seconds: float) -> int:
    end = time.time() + seconds
    while (text := reason(url, health, model)) and time.time() < end:
        time.sleep(float(os.environ.get("ARCFLASH_POLL", "3")))
    print(text or f"{model} answers")
    return 1 if text else 0


def record(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def put(path: str, pairs: list):
    d = {**record(path), **dict(p.split("=", 1) for p in pairs)}
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
        f.flush()
        os.fsync(f.fileno())            # it has to survive a power loss in the middle of a swap
    os.replace(path + ".tmp", path)


def main(a: list) -> int:
    n = {"look": 3, "ready": 5, "get": 3}.get(a[0] if a else "", None)
    if a and a[0] == "put" and len(a) > 2:
        put(a[1], a[2:])
    elif n != len(a):
        sys.exit(__doc__)
    elif a[0] == "look":
        look(a[1].rstrip("/"), a[2])
    elif a[0] == "ready":
        return ready(a[1].rstrip("/"), a[2], a[3], float(a[4]))
    else:
        print(record(a[1]).get(a[2], ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
