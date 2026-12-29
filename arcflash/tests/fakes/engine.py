#!/usr/bin/python3 -IS
"""A fake engine that speaks the protocol of the real socket: health, generation, and the commands of include/af_admin.h. It computes
nothing. Speeds, tokens and faults come from FAKE_STATE/sim.json, the knobs from FAKE_ENV (JSON of the container's environment).

  scale     real seconds per simulated second (0: answers at once)      stamp      adds the simulated times to the token lines
  drift     relative change of all speeds per real second, from t0 on   effects    {"AF_X": {"prefill": 0.05, "decode": 0.02, "decode8": 0.1}}
  needs     {"AF_X": "AF_Y"}: X has no effect without Y                 refuse     ["AF_X"] answers every request with an error
  tokens    {"AF_X": 17} other tokens from number 17 on, 0.01: every 100th token is another one. "AF_X+AF_Y": only with both on
  wobble    tokens differ between runs when several requests are active, "AF_X": only with X on, "always": in every run
  blind     ["AF_X"] loses one of the hidden codes                      nll        {"AF_X": 0.01} added to every likelihood
  crash     {"knob": "AF_X" or "base", "times": 2, "tokens": 20, "code": 75}        hang       the same, but it only stops answering
  cold      {"tokens": 30000, "by": -0.2}: slower until the engine has read this many prompt tokens
  sticky    clear_prefixes forgets nothing                              foreign    prompt tokens of somebody else per request
  mixed     ["AF_X", "-AF_Y"]: with X on or with Y off, every third request that is admitted while others wait gets the prompt of the next one.
            Not when its whole prompt is stored, because then nothing of it is read
  in_pieces true: `mixed` acts only on a prompt that is read in more than one piece, as in upstream's issue 38: a part of it is stored or it
            is longer than a chunk
  swapped   "AF_X": every request with a picture gets the picture of the next one that waits, with its own text
  yield     "AF_X" answers short requests between the chunks of a long prompt. Such a prompt gets {"paused": {"nll": 0.01, "tokens": 5}}: worse
            likelihoods, other tokens from number 5 on
  noise     1e-6: likelihoods that differ by this from run to run, while AF_STRICT_SUMS is off or, with "restless", always
  wild      9.0: tokens of a reply that an exact model would not say (see tokens) are this many nats less likely when the reply is scored
  no_score_gap   true: emulate an older engine with no gap field in the score command
  by_start  1e-9: likelihoods that differ by this from one start to the next
  rounded   likelihoods without "digits", as older engines
  ends      7: every reply ends after this many tokens with the end token, as those of a real model, "cut": it stops there without that token
  deaf      code words are not repeated                                 no_vision  true or "AF_X": requests with pictures are refused
  hold      [[3, 512, 32, 5]]: when three replies of 512 tokens run and have 32, they stand still until five other requests wait, for 5 real
            seconds at most. Without it a slow client comes too late, because the replies cost no real time
  no_disk   true: no session files in spite of AF_SESSION_DISK=1
  disk      {"write": 0.05 real seconds for one file, "trust": true reads damaged files and answers from them, "leftovers": true keeps half written files,
             "stop": 143 ends with this code before everything is written, "silent": true reports no damage}

A reply begins with the code word of its prompt ("The code word is X") and the colour of its picture.

With AF_SESSION_DISK=1 every prompt also goes to a file per rank below AF_SESSION_HOST_DIR, with a sum behind it. This one process writes those of both ranks.

The last 16 prompts are stored as a whole, as in upstream's engine. Their state is what was read, also when that was the prompt of another request.

FAKE_STATE/health.json replaces the health reply. One request is prefilled at a time, the others get a token between its chunks."""
import array
import hashlib
import json
import os
import signal
import socket
import sys
import threading
import time

STATE = os.environ["FAKE_STATE"]
ENV = json.loads(os.environ.get("FAKE_ENV") or "{}")
BLOCK, CHUNK, ENTRIES = 2048, 16384, 16
NEEDLES = ("AMBER-COMPASS-4129", "TITANIUM-ORCHID-8472", "COBALT-FALCON-9134", "CRIMSON-VECTOR-6219")


def load(name, default):
    try:
        with open(os.path.join(STATE, name)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


SIM = load("sim.json", {})
COLOURS = {"red": (220, 20, 20), "green": (20, 170, 40), "blue": (20, 50, 220), "yellow": (250, 220, 20), "white": (255, 255, 255), "black": (0, 0, 0)}


word = lambda w: 1000 + int.from_bytes(hashlib.sha256(w.encode()).digest()[:4], "big") % 1000000000      # as prompts.Words
CODES = [word(w) for w in NEEDLES]
ASKED = [word(w) for w in ("code", "word", "is")]


def code_of(ids):
    """The token behind "The code word is", or nothing"""
    i = -1
    while True:
        try:
            i = ids.index(ASKED[0], i + 1)
        except ValueError:
            return []
        if ids[i:i + 3] == ASKED and i + 3 < len(ids):
            return [ids[i + 3]]


def colour_of(image):
    """The name of the colour of a picture, from the file that the client left"""
    a, n = array.array("f"), image["height"] * image["width"]
    with open(image["path"], "rb") as f:
        a.frombytes(f.read())
    if len(a) != 3 * n:
        raise ValueError("size")
    rgb = [255 * a[i * n] for i in range(3)]
    return min(COLOURS, key=lambda c: sum((x - y) ** 2 for x, y in zip(COLOURS[c], rgb)))


class Disk:
    """Files of stored prompts: the hashes of their blocks and the first tokens of the reply, with a sum behind them"""
    def __init__(self, top):
        self.sim = SIM.get("disk", {})
        self.dirs = [os.path.join(top.replace("/node0/", f"/node{r}/"), f"rank{r}") for r in (0, 1)]
        self.jobs, self.closing, self.n, self.lock = [], False, dict.fromkeys(("writes", "restores", "restore_failures", "restored_tokens"), 0), threading.Condition()
        self.known = {}             # last block hash -> (name, number of blocks)
        for d in self.dirs:
            for s in ("seg", "tmp"):
                os.makedirs(os.path.join(d, s), exist_ok=True)
            for f in os.listdir(os.path.join(d, "tmp")) if not self.sim.get("leftovers") else []:
                os.unlink(os.path.join(d, "tmp", f))
        both = [set(os.listdir(os.path.join(d, "seg"))) for d in self.dirs]
        for f in sorted(both[0] & both[1]):         # the end of the engine can leave a file on one rank only
            name, blocks, _ = f.split(".")
            self.known[name] = int(blocks)
        self.say(f"[session] ready: {len(self.known)} checkpoints in {len(self.known)} segments at {top}")
        threading.Thread(target=self.work, daemon=True).start()

    @staticmethod
    def say(line):
        with open(os.environ.get("FAKE_LOG") or os.path.join(STATE, "said"), "a") as f:
            f.write(line + "\n")

    def path(self, r, name, tmp=False):
        return os.path.join(self.dirs[r], "tmp" if tmp else "seg", f"{name}.{self.known.get(name, 0)}.afs")

    def put(self, blocks, say):
        if blocks and (name := blocks[-1][:16]) not in self.known:
            with self.lock:
                self.known[name] = len(blocks)
                self.jobs.append((name, json.dumps({"blocks": blocks, "say": say}).encode() + b" " * 64 * len(blocks)))
                self.lock.notify_all()

    def work(self):
        while True:
            with self.lock:
                self.lock.wait_for(lambda: self.jobs)
                name, raw = self.jobs[0]
            raw += hashlib.sha256(raw).digest()
            for r in (0, 1):
                with open(self.path(r, name, tmp=True), "wb") as f:
                    f.write(raw[:len(raw) // 2])
                    f.flush()
                    time.sleep(self.sim.get("write", 0) / 2)
                    f.write(raw[len(raw) // 2:])
                os.replace(self.path(r, name, tmp=True), self.path(r, name))
            with self.lock:
                self.jobs.pop(0)
                self.n["writes"] += 1
                self.lock.notify_all()

    def get(self, blocks):
        """(number of blocks, what the reply begins with) of the longest stored prefix that can be read on both ranks"""
        for i in range(len(blocks), 0, -1):
            name = blocks[i - 1][:16]
            if self.known.get(name) != i or any(name == j[0] for j in self.jobs):
                continue
            good, got = True, None
            for r in (0, 1):
                with open(self.path(r, name), "rb") as f:
                    raw = f.read()
                good &= hashlib.sha256(raw[:-32]).digest() == raw[-32:]
                try:
                    got = got or json.loads(raw[:-32])
                except ValueError:
                    pass
            if good or self.sim.get("trust"):
                self.n["restores"] += 1
                self.n["restored_tokens"] += i * BLOCK
                return i, got["say"] if good else self.sim.get("says", got["say"])
            if not self.sim.get("silent"):
                self.n["restore_failures"] += 1
                self.say("[session] a stored prefix could not be read (damaged), the prompt is computed instead")
            for r in (0, 1):
                os.unlink(self.path(r, name))
            del self.known[name]
        return 0, None

    def health(self):
        return {"ready": True, "checkpoints": len(self.known), "segments": len(self.known), "jobs": len(self.jobs), "write_failures_total": 0,
                **{f"{k}_total": v for k, v in self.n.items()}}

    def close(self):
        """The end of the engine after SIGTERM"""
        code = self.sim.get("stop", 0)
        with self.lock:
            if not code:
                self.lock.wait_for(lambda: not self.jobs, 20)
        if self.jobs:
            self.say(f"[session] stopping before {len(self.jobs)} prefixes were written")
        if code:
            with open(os.path.join(STATE, "exit_code"), "w") as f:
                f.write(str(code))
        os._exit(code)


def number(s):
    try:
        return int(s, 0)
    except ValueError:
        return s


class Engine:
    def __init__(self):
        self.neutral = ENV.get("AF_NEUTRAL") == "1"
        self.knobs = {k: number(v) for k, v in ENV.items() if k.startswith("AF_")}
        self.admin = not self.neutral and not SIM.get("no_admin")
        self.slots = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        self.lock = threading.Condition()
        self.pending, self.lanes, self.jobs = [], [], []
        self.coming = 0         # connections whose line has not been read yet
        self.store = set()
        self.born = 1 + time.time_ns() // 1000 % 9973
        self.whole = {}         # the prompts read last, as a whole: key -> (what the reply begins with, their blocks). Theirs are all the blocks in store
        self.said = []          # (length, key) of the prompts answered last
        self.now = 0.0          # simulated seconds
        self.epoch = self.prompt = self.cached = self.generated = self.met = 0
        self.disk = Disk(ENV["AF_SESSION_HOST_DIR"]) if self.on("AF_SESSION_DISK") and ENV.get("AF_SESSION_HOST_DIR") and not SIM.get("no_disk") else None
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=self.disk.close if self.disk else lambda: os._exit(0)).start())

    # ---- what the knobs do ----
    def on(self, name):
        return self.knobs.get(name, 0) not in (0, "")

    def speed(self, what, lanes=1):
        f = 1.0 + SIM.get("drift", 0) * (time.time() - SIM.get("t0", time.time()))
        if (x := SIM.get("cold")) and self.prompt <= x["tokens"]:
            f *= 1 + x["by"]
        for k, e in SIM.get("effects", {}).items():
            if self.on(k) and self.on(SIM.get("needs", {}).get(k, k)):
                f *= 1 + e.get(what, 0) + (e.get(f"decode{lanes}", 0) if what == "decode" else 0)
        return f * (2877.0 if what == "prefill" else {1: 50.2, 2: 80.0, 3: 98.0, 4: 111.7}.get(lanes, 140.0))

    def fault(self, kind):
        """True once the current settings have a fault left to happen."""
        x = SIM.get(kind)
        if not x or not (self.on(x["knob"]) if x["knob"] != "base" else not any(self.on(k) for k in SIM.get("arms", []))):
            return None
        if load(f"{kind}.count", 0) >= x.get("times", 1):
            return None
        return x

    def happened(self, kind):
        n = load(f"{kind}.count", 0) + 1
        with open(os.path.join(STATE, f"{kind}.count"), "w") as f:
            f.write(str(n))

    def digest(self):
        return hashlib.sha256(json.dumps(self.knobs, sort_keys=True).encode()).hexdigest()[:16]

    def health(self):
        with self.lock:
            d = {"status": "ok", "device": "FAKE", "sm": "12.1", "vision": True}
            if self.admin:
                d |= {"af_admin": 1, "af_progress": self.generated, "af_idle_ms": 0, "af_epoch": self.epoch, "af_runtime_knobs": int(self.on("AF_ALLOW_RUNTIME_KNOBS")),
                      "af_score": int(self.on("AF_SCORE")), "af_digest": self.digest()}
                if not SIM.get("no_score_gap"):
                    d["af_score_gap"] = 1
            if self.disk:
                d["session_disk"] = self.disk.health()
            return load("health.json", {**d, "max_slots": self.slots, "active_sessions": len(self.lanes), "pending_requests": len(self.pending), "max_seq_len": 1048576,
                                        "kv_used_tokens": BLOCK * len(self.store), "prompt_tokens_total": self.prompt, "cached_tokens_total": self.cached,
                                        "generation_tokens_total": self.generated})

    # ---- socket threads ----
    def read(self, c):
        """The request, or None. The scheduler waits for it, so that requests sent at once run together on a busy machine too."""
        d, buf = None, bytearray()
        try:
            while b"\n" not in buf[-65536:]:
                b = c.recv(1 << 20)
                if not b:
                    return None
                buf += b
            d = json.loads(bytes(buf).split(b"\n", 1)[0])
            return d
        finally:
            with self.lock:
                if d is not None and "prompt_ids" in d and not self.refused(d):
                    d["request"] = self.queue(d, c)
                self.coming -= 1
                self.lock.notify_all()

    def refused(self, d):
        x = SIM.get("no_vision")
        return d.get("images") and x and (x is True or self.on(x))

    def serve(self, c):
        with c:
            d = self.read(c)
            if d is None:
                return
            if "af" in d and not self.neutral and self.admin:
                self.send(c, self.command(d))
            elif "health" in d:
                self.send(c, self.health())
            elif self.refused(d):
                self.send(c, {"error": "this model has no vision tower"})
            else:
                self.finish(d["request"])

    @staticmethod
    def send(c, d):
        try:
            c.sendall(json.dumps(d, separators=(",", ":")).encode() + b"\n")
        except OSError:
            pass

    def queue(self, d, c):
        r = {"ids": d["prompt_ids"], "max": d.get("max_tokens", 512), "conn": c, "done": threading.Event(), "n": 0, "score": d.get("score"), "sent": self.now,
             "colours": [word(colour_of(x)) for x in d.get("images", [])]}
        self.pending.append(r)
        return r

    def enqueue(self, d, c):
        with self.lock:
            self.lock.notify_all()
            return self.queue(d, c)

    @staticmethod
    def finish(r):
        r["done"].wait()

    def command(self, d):
        no = lambda why: {"ok": False, "error": why}
        name = d["af"]
        state = lambda: {"ok": True, "epoch": self.epoch, "digest": self.digest()}
        if name == "knobs" and "set" not in d:
            return {**state(), "knobs": {k: str(v) for k, v in self.knobs.items()}}
        if name in ("knobs", "clear_prefixes"):
            if not self.on("AF_ALLOW_RUNTIME_KNOBS"):
                return no("needs AF_ALLOW_RUNTIME_KNOBS=1 at the start")
            job = {"set": d.get("set"), "done": threading.Event()}
            with self.lock:
                self.jobs.append(job)
                self.lock.notify_all()
            job["done"].wait()
            return {**state(), "cleared": job["cleared"]}
        if name == "drain":
            end = time.time() + d.get("seconds", 30)
            while (self.lanes or self.pending) and time.time() < end:
                time.sleep(0.02)
            return {"ok": True, "idle": not (self.lanes or self.pending), "refusing": False}
        if name == "score":
            if not self.on("AF_SCORE"):
                return no("needs AF_SCORE=1 at the start")
            if SIM.get("no_score_gap") and "gap" in d:
                return no("unknown field gap")
            r = self.enqueue({"prompt_ids": d["ids"], "max_tokens": 1, "score": True}, None)
            r["done"].wait()
            if r["cached"]:
                return no(f"{r['cached']} prompt tokens came from a stored prefix")
            add = sum(v for k, v in SIM.get("nll", {}).items() if self.on(k))
            add += SIM.get("paused", {}).get("nll", 0) if r.get("paused") else 0
            if x := SIM.get("noise") if SIM.get("restless") or not self.on("AF_STRICT_SUMS") else 0:
                self.drawn = (getattr(self, "drawn", 0) + 1 + time.time_ns() % 96) % 97      # never the same twice in a row
                add += x * (1 + self.drawn)
            add += SIM.get("by_start", 0) * self.born
            nll = [round((i * 7919 % 1000) / 250 + add, 9) for i in range(len(d["ids"]) - 1)]
            top = self.first_choices(d["ids"])
            if SIM.get("wild") or d.get("gap"):
                gap = [SIM.get("wild", 0) if i + 1 >= self.known and d["ids"][i + 1] != top[i] else 0 for i in range(len(nll))]
                nll = [v + x for v, x in zip(nll, gap)]
            reply = {"ok": True, **({} if SIM.get("rounded") else {"digits": 9}), "scored": len(nll), "mean_nll": sum(nll) / len(nll),
                     "prefill_ms": r["ms"], "nll": nll}
            if d.get("top"):
                reply["top"] = top
            if d.get("gap"):
                reply["gap"] = gap
            return reply
        return no(f"unknown command {name}")

    # ---- scheduler ----
    def spend(self, seconds):
        self.now += seconds
        if scale := SIM.get("scale", 0):
            time.sleep(seconds * scale)

    def blocks(self, ids):
        """Hash of every prefix that ends at a multiple of BLOCK"""
        raw, h, out = array.array("i", ids).tobytes(), hashlib.sha256(), []
        for i in range(0, len(ids) // BLOCK):
            h.update(raw[i * BLOCK * 4:(i + 1) * BLOCK * 4])
            out.append(h.hexdigest())
        return out

    def token(self, r, i):
        if i + 1 == SIM.get("ends") and not SIM.get("cut"):
            return 2
        if i < len(r["say"]):
            return r["say"][i]
        salt = "".join(k for k, at in SIM.get("tokens", {}).items() if all(map(self.on, k.split("+"))) and (i >= at if at >= 1 else i % round(1 / at) == 1))
        if r.get("paused") and i >= SIM.get("paused", {}).get("tokens", 1 << 30):
            salt += "paused"
        x = SIM.get("wobble")
        if x == "always" or x and len(self.lanes) > 1 and (x is True or self.on(x)):
            salt += str(time.time_ns())
        return self.word(r["key"], i, salt)

    @staticmethod
    def word(key, i, salt=""):
        return 5 + int.from_bytes(hashlib.sha256(f"{key}{i}{salt}".encode()).digest()[:4], "big") % 100000

    def first_choices(self, ids):
        """What an exact model would say after every position: known where the text is a reply that was given before."""
        top, self.known = [i % 500 for i in range(len(ids) - 1)], len(ids)       # known: where the reply begins
        for n, key in self.said:
            if n < len(ids) and hashlib.sha256(array.array("i", ids[:n]).tobytes()).hexdigest() == key:
                self.known = n
                top[n - 1:] = [self.word(key, i) for i in range(len(ids) - n)]
        return top

    def emit(self, r):
        d = {"token": self.token(r, r["n"])}
        if SIM.get("stamp"):
            d |= {"t": self.now, "sent": r["sent"]}
        r["n"] += 1
        self.generated += 1
        if r["conn"]:
            self.send(r["conn"], d)
        if (x := self.fault("crash")) and self.generated >= x.get("tokens", 1):
            self.happened("crash")
            with open(os.path.join(STATE, "exit_code"), "w") as f:
                f.write(str(x.get("code", 139)))
            os._exit(1)
        if (x := self.fault("hang")) and self.generated >= x.get("tokens", 1):
            self.happened("hang")
            time.sleep(3600)
        if r["n"] >= min(r["max"], SIM.get("ends") or r["max"]):
            self.leave(r)

    def leave(self, r):
        n = r["n"]
        with self.lock:
            self.lanes.remove(r)
        if r["conn"]:
            self.said = [*self.said[-63:], (len(r["ids"]), r["key"])]
            self.send(r["conn"], {"done": True, "prompt_tokens": len(r["ids"]), "cached_tokens": r["cached"], "generated_tokens": n, "prefill_ms": r["ms"],
                                  "decode_ms": 1000 * (self.now - r["first"]), "mtp_cycles": n // 2, "mtp_drafted": n, "mtp_accepted": n // 2})
        r["done"].set()

    def step(self):
        lanes = [r for r in self.lanes if r["n"]]
        if lanes:
            self.spend(len(lanes) / self.speed("decode", len(lanes)))
            for r in lanes:
                self.emit(r)

    def prefill(self, r):
        ids = r["ids"]
        have = self.blocks(ids)
        k = max((i + 1 for i, h in enumerate(have) if h in self.store and (i + 1) * BLOCK < len(ids)), default=0)
        n, stored = self.disk.get([h for i, h in enumerate(have) if (i + 1) * BLOCK < len(ids)]) if self.disk else (0, None)
        if n > k:
            k = n
        else:
            stored = None
        t0 = self.now
        r.update(cached=k * BLOCK, key=hashlib.sha256(array.array("i", ids).tobytes()).hexdigest(), say=[])
        again, _ = self.whole.pop(r["key"], (None, 0)) if r["conn"] and not r["colours"] else (None, 0)
        if again is not None and not self.disk:
            r["cached"] = len(ids)
            self.spend(0.001)
        found = [c for c in CODES if c in ids]
        if len(found) == len(CODES):
            r["say"] = found[any(self.on(x) for x in SIM.get("blind", [])):]
        else:
            mixed = r.get("mixed") if not SIM.get("in_pieces") or 0 < r["cached"] < len(ids) or len(ids) > CHUNK else None
            r["say"] = stored or again or ([] if SIM.get("deaf") else code_of(mixed or ids) + r["colours"])
        self.prompt += len(ids) + SIM.get("foreign", 0)
        self.cached += r["cached"]
        at = r["cached"]
        while at < len(ids):
            n = min(CHUNK, len(ids) - at)
            self.spend(n / self.speed("prefill"))
            at += n
            if at < len(ids):
                self.step()
                while self.on(SIM.get("yield")) and self.pending and len(self.lanes) < self.slots:
                    r["paused"] = True
                    self.prefill(self.admit())
        r["ms"], r["first"] = 1000 * (self.now - t0), self.now
        self.whole[r["key"]] = (r["say"], have)
        while len(self.whole) > ENTRIES:
            del self.whole[next(iter(self.whole))]
        self.store = {h for _, x in self.whole.values() for h in x}
        if self.disk:
            self.disk.put([h for i, h in enumerate(have) if (i + 1) * BLOCK < len(ids)], r["say"])
        self.emit(r)

    def admit(self):
        with self.lock:
            r = self.pending.pop(0)
            self.lanes.append(r)
            if self.pending and any(not self.on(k[1:]) if k[0] == "-" else self.on(k) for k in SIM.get("mixed", [])):
                self.met += 1
                if self.met % 3 == 0:
                    r["mixed"] = self.pending[0]["ids"]
            if self.on(SIM.get("swapped")) and self.pending and self.pending[0]["colours"]:
                r["colours"] = self.pending[0]["colours"]
        r["n"] = 0
        return r

    def run(self):
        while True:
            with self.lock:
                while not (self.pending or self.lanes or self.jobs):
                    self.lock.wait()
                n, end = 0, time.time() + 5
                while self.pending and not self.lanes and (n != len(self.pending) or self.coming and time.time() < end):    # requests sent at once are seen at once
                    n = len(self.pending)
                    self.lock.wait_for(lambda: len(self.pending) != n, 0.03)
                if not self.pending and not self.lanes:
                    for j in self.jobs:
                        if j["set"]:
                            self.knobs.update({k: int(v) for k, v in j["set"].items()})
                            self.epoch += 1
                        j["cleared"] = 0 if SIM.get("sticky") else len(self.store)
                        if not SIM.get("sticky"):
                            self.store.clear()
                            self.whole.clear()
                        j["done"].set()
                    self.jobs.clear()
                    continue
                for replies, tokens, at, more in SIM.get("hold", []):
                    if [r["max"] for r in self.lanes] == [tokens] * replies and min(r["n"] for r in self.lanes) == at:
                        self.lock.wait_for(lambda: len(self.pending) >= more, 5)
                r = self.admit() if self.pending and len(self.lanes) < self.slots else None
            if r is None:
                self.step()
            elif any(self.on(k) for k in SIM.get("refuse", [])) and r["conn"]:
                self.lanes.remove(r)
                self.send(r["conn"], {"error": "no page for the request"})
                r["done"].set()
            else:
                self.prefill(r)


def main():
    e = Engine()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(sys.argv[1])
    s.listen(64)

    def accept():
        while True:
            c, _ = s.accept()
            with e.lock:
                e.coming += 1
            threading.Thread(target=e.serve, args=(c,), daemon=True).start()
    threading.Thread(target=accept, daemon=True).start()
    threading.Timer(float(os.environ.get("FAKE_LIFE", "300")), lambda: os._exit(0)).start()       # never outlives a test run by much
    e.run()


main()
