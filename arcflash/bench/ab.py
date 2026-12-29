#!/usr/bin/env python3
"""Compares engine settings on the real pair, in the order A B B A, and says which ones help. Runs on the head node (rank 0).

  ab.py plan MATRIX                 what would run, how often the engine restarts and about how long it takes. Contacts nothing
  ab.py run MATRIX                  runs it. Stops and starts the pair through start-arcflash.sh
  ab.py run --resume FOLDER         goes on after an interruption, with the engine and the options of the first start
  ab.py solo PRESET --suites ...    one start, every case once, no comparison. For a soak or a first look
  ab.py stop PRESET                 how long a stop takes with a full pool and session files on, and whether a damaged file is ever used
  ab.py report FOLDER               the result table, --all with every metric
  ab.py sheet FOLDER...             one row per knob for the owner's decision, in plain words. Takes unfinished runs too. --html FILE writes it as a page,
                                    --all adds the knobs that no run has seen yet
  ab.py compare FOLDER FOLDER       two results of different days. Not an A/B test, only a comparison of absolute numbers
  ab.py check [FILE]                every matrix against the presets and the knob list, by default that of this source tree

MATRIX is a file or a name from bench/matrix. Results go to arcflash/results/NAME-TIME, one JSON file per visit.
Options of plan, run and solo: --arms a,b   --suites "quick" "exact 100"   --blocks N   --restarts (confirm runtime knobs with a restart per visit)
  --set NAME=VALUE (for every arm) or ARM:NAME=VALUE   --skip-missing (leave out arms whose knobs this engine lacks)   --budget MINUTES (stop at a block end)
  --fill TOKENS (stop only, by default 90% of the pool)
"""
from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
ARCFLASH = os.path.dirname(HERE)
ROOT = os.path.dirname(ARCFLASH)
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ARCFLASH, "lib"))
import af_config  # noqa: E402
import engine_client as ec  # noqa: E402
import matrix as mx  # noqa: E402
import metrics  # noqa: E402
import report  # noqa: E402
import sheet  # noqa: E402
import stopcheck  # noqa: E402
import suites  # noqa: E402

BASE = mx.BASE
BOOT_SECONDS = 200          # estimate: load, self tests and graph capture of one start
OVERHEAD = 35               # estimate per visit: cooling, clearing, warm-up
STRICT_OVERHEAD = 15        # the same without cooling
RETRIES = 2                 # repeats of a disturbed visit
WARM_LIMIT = 300            # seconds for each step of the warm-up
TINY = 8                    # prompts at a time that push the stored ones out, of twice as many tokens
# Settings of every benchmark start: no visitors from outside, no watchdog that restarts behind our back.
BENCH_ENV = {"AF_HOST": "127.0.0.1", "AF_WATCHDOG": "0", **af_config.BENCH_KNOBS}


class Down(Exception):
    """The engine did not start, died or stopped answering during a visit."""


class Give(Exception):
    """The run cannot go on."""


class Pause(Exception):
    """The budget is used up."""


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: str, d):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------------------------------------------------
# The pair
# ----------------------------------------------------------------------------------------------------------------------
def bench_env(profile: str, env: dict, registry: dict) -> dict:
    """The settings of a start: those of the benchmark, then those of the matrix. Upstream's behaviour has no ArcFlash knobs, only launch settings."""
    full = {**BENCH_ENV, **env}
    neutral = full.get("AF_PROFILE", profile) == "upstream" or full.get("AF_NEUTRAL") == "1"
    return {k: v for k, v in full.items() if not (neutral and k in registry) and not (k in af_config.BENCH_KNOBS and k not in registry)}


class Pair:
    """Everything that touches the machines. The tests run it against the launcher's fake pair."""
    def __init__(self, out: str, say):
        self.out, self.say = out, say
        self.starts = len(glob.glob(os.path.join(out, "start-*.txt")))

    def settings(self, profile: str, env: dict) -> dict:
        p = subprocess.run(["bash", os.path.join(HERE, "env.sh"), "plan", f"AF_PROFILE={profile}", *(f"{k}={v}" for k, v in env.items())],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if p.returncode or not p.stdout:
            raise Give("the launcher cannot resolve the settings: " + (p.stderr.strip().splitlines() or ["no message"])[-1])
        d = json.loads(p.stdout)
        if not d["ok"]:
            raise Give("the launcher refuses the settings: " + "; ".join(d["errors"]))
        return d

    def boot(self, profile: str, env: dict, smoke: bool) -> dict:
        self.starts += 1
        log = os.path.join(self.out, f"start-{self.starts:03d}.txt")
        cmd = ["bash", os.path.join(ROOT, "start-arcflash.sh"), profile, *(f"{k}={v}" for k, v in env.items()), *([] if smoke else ["--no-smoke"])]
        with open(log, "w", encoding="utf-8") as f:
            f.write("$ " + shlex.join(cmd) + "\n")
            f.flush()
            rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc not in (0, 8):
            with open(log, encoding="utf-8", errors="replace") as f:
                tail = [x.strip() for x in f if "FAIL" in x or "ERROR" in x or "WARN" in x][-3:]
            raise Down(f"start-arcflash.sh ended with code {rc}, see {log}: {' | '.join(tail)}")
        if rc == 8:
            self.say(f"  the smoke test failed, see {log}")
        d = read_json(os.path.join(ARCFLASH, "state", "boot.json"))
        d["smoke_failed"] = rc == 8
        return d

    def capture(self, name: str) -> str:
        folder = os.path.join(self.out, name)
        subprocess.run(["bash", os.path.join(HERE, "env.sh"), "capture", folder], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=600, check=False)
        return folder

    def node(self, *args) -> list:
        """The lines of a command of env.sh on both nodes"""
        try:
            return subprocess.run(["bash", os.path.join(HERE, "env.sh"), *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace",
                                  timeout=300).stdout.splitlines()
        except subprocess.TimeoutExpired:
            return []

    def ended(self) -> str:
        """How both ranks stand after the engine was lost. The exit codes say which one failed and which one only followed"""
        out = []
        for x in self.node("ended"):
            rank, state, code = x.split(" ", 2)
            out.append(f"rank {rank} " + (f"ended with code {code}" if state == "exited" else "still runs" if state == "running" else "gives no answer"))
        return ", ".join(out)

    def stop(self) -> tuple[int, list]:
        """Stops the pair without waiting for replies. The exit code of the script and the lines of state/last-stop.txt"""
        with open(os.path.join(self.out, "stops.txt"), "a", encoding="utf-8") as f:
            rc = subprocess.run(["bash", os.path.join(ROOT, "stop-arcflash.sh"), "--now"], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT).returncode
        try:
            with open(os.path.join(ARCFLASH, "state", "last-stop.txt"), encoding="utf-8", errors="replace") as f:
                return rc, f.read().splitlines()
        except OSError:
            return rc, []

    def sampler(self):
        return metrics.Sampler(["bash", os.path.join(HERE, "env.sh"), "sample"])

    def guard_lines(self) -> int:
        """Lines of the memory guard that report trouble."""
        try:
            with open(os.path.join(ARCFLASH, "state", "memguard.txt"), encoding="utf-8", errors="replace") as f:
                return sum("killed" in x or "recovered" in x or "exited" in x for x in f)
        except OSError:
            return 0


class Prompts:
    """Token ids through bench/prompts.py with the server's python. Built once per folder."""
    def __init__(self, settings: dict, out: str):
        python = settings["AF_PYTHON"] or next((p for p in (os.path.join(ROOT, ".venv/bin/python"),) if os.path.exists(p)), "python3")
        self.cmd = [python, os.path.join(HERE, "prompts.py")]
        self.model = settings["AF_MODEL_DIR"]
        self.cache = os.path.join(out, "prompts.json")

    def call(self, what: str, data):
        p = subprocess.run([*self.cmd, what, "--model-dir", self.model], input=json.dumps(data), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if p.returncode:
            raise Give("prompts.py failed: " + (p.stderr.strip().splitlines() or ["no message"])[-1])
        return json.loads(p.stdout)

    def build(self, wants: dict) -> dict:
        key = hashlib.sha256(json.dumps(wants, sort_keys=True).encode()).hexdigest()
        if os.path.exists(self.cache) and (d := read_json(self.cache))["key"] == key:
            return d["ids"]
        ids = self.call("build", wants)
        write_json(self.cache, {"key": key, "ids": ids})
        return ids

    def decode(self, ids: list) -> list:
        return self.call("decode", ids)


def group_key(arm) -> str:
    return hashlib.sha256(repr(arm.group).encode()).hexdigest()[:10]


def width(c: suites.Case) -> int:
    """How many clients a case has at once, for the warm-up."""
    return {"decode": lambda: int(re.match(r"decode/c(\d+)", c.name)[1]), "burst": lambda: suites.RUNNING + int(c.name.split("/")[1]), "fanout": lambda: int(c.name.split("/")[1]), "mixed": lambda: 3, "crosstalk": lambda: 8}.get(c.suite, lambda: 1)()


# ----------------------------------------------------------------------------------------------------------------------
# The run
# ----------------------------------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, m: mx.Matrix, arms: list, out: str, pair: Pair, opts: dict, say=print):
        self.m, self.arms, self.out, self.pair, self.opts, self.say = m, arms, out, pair, opts, say
        self.state_file = os.path.join(out, "state.json")
        self.st = read_json(self.state_file) if os.path.exists(self.state_file) else {"blocks": [], "failed": {}, "crashes": {}, "checked": {}, "next": 1}
        self.st.setdefault("copies", {})        # {group/arm: the optional copies of its first visit}, see odd_copies
        self.st.setdefault("short", [])         # group/arm whose repeats did not get the copies right
        self.sampler = None
        self.live = None            # the running engine: {"boot", "arm", "fresh", "checked", "health", "knobs"}
        self.last_control = None    # (record, group) of the latest usable control visit
        self.t0 = time.time()
        self.tiny = 0               # tiny prompts sent by forget()

    # ---- small things ----
    def save(self):
        write_json(self.state_file, self.st)

    def fail(self, arm, why: str):
        self.say(f"  {arm.name}: FAILED, {why}")
        self.st["failed"][arm.name] = why
        self.save()

    def over(self) -> bool:
        return bool(self.opts.get("budget")) and time.time() - self.t0 > 60 * self.opts["budget"]

    def key(self, arm) -> str:
        return group_key(arm)

    # ---- engine state ----
    def boot(self, group, name: str, env: dict):
        self.live = None
        self.say(f"  starting the pair for {name}")
        base = group.start if group.runtime else group.base_env
        boot = self.pair.boot(self.m.profile, bench_env(self.m.profile, {**self.m.env, **base, **env}, self.opts["registry"]), smoke=not self.st.get("booted"))
        self.st["booted"] = True
        self.sock = os.path.join(boot["plan"]["settings"]["AF_RUN_DIR"]["value"], "engine.sock")
        h = ec.health(self.sock)
        if h is None:
            raise Down("the engine does not answer after the start")
        self.live = {"boot": boot, "arm": name, "fresh": True, "checked": False, "health": h, "admin": bool(h.get("af_admin")) and bool(h.get("af_runtime_knobs")),
                     "warm": False, "settled": False, "id": boot["started"], "start": group.start if group.runtime else None}

    def switch(self, group, name: str, env: dict):
        """Sets every knob that any arm without a restart changes, so that nothing is left over from the arm before."""
        own = {**self.m.env, **group.base_env, **env}
        resolved = self.live["boot"]["plan"]["knobs"]
        names = {n for a in self.arms if a.runtime for n in (*a.env, *(set(a.base_env) - set(a.start)))}
        want = {n: int(own[n], 0) if n in own else int(str(resolved[n]["value"]), 0) for n in sorted(names)}
        r = ec.command(self.sock, "knobs", 200, set=want)
        self.live.update(arm=name, fresh=True, health=ec.health(self.sock) or {})
        self.live["digest"] = r["digest"]

    def ensure(self, group, name: str, env: dict, fresh: bool):
        if group.runtime:
            if self.live is None or self.live["start"] != group.start:
                self.boot(group, BASE, {})
                if not self.live["admin"]:
                    raise Give("this engine does not accept knob changes, use --restarts")
            if (self.live["arm"], self.live.get("group")) != (name, self.key(group)):
                self.switch(group, name, env)
                self.live["group"] = self.key(group)
        elif self.live is None or self.live["arm"] != name or (fresh and not self.live["fresh"]):
            self.boot(group, name, env)

    def clear(self):
        if self.live["admin"]:
            ec.command(self.sock, "clear_prefixes", 200)

    def forget(self) -> int:
        """clear() for a check that asks the same prompt twice. Returns the prompt tokens that it took: upstream's engine has no command for it, but it
        keeps only its last AF_PREFIX_ENTRIES prefixes, so that many tiny prompts push the others out."""
        if self.live["admin"]:
            self.clear()
            return 0
        n = int(self.live["boot"]["plan"]["settings"].get("AF_PREFIX_ENTRIES", {}).get("value") or 16) + TINY
        for _ in range(0, n, TINY):
            at = [100 + TINY * (self.tiny + i) % 16000 for i in range(TINY)]
            self.tiny += TINY
            ec.drive(self.sock, [ec.Stream(self.prompts["warm/prefill"][k:k + 2 * TINY], 1) for k in at], WARM_LIMIT)
        return 2 * TINY * len(range(0, n, TINY)) * TINY

    def cool(self):
        limit, target = self.opts.get("cool_s", 60), self.opts.get("cool_c", 60)
        end = time.time() + limit
        while time.time() < end and (t := self.sampler.hottest()) is not None and t > target:
            time.sleep(1)

    def warm(self, cases) -> int:
        """Returns the number of prompt tokens sent. Unrecorded. The first requests after a start or a change capture graphs and are slower, so every width is used once."""
        widths = sorted({width(c) for c in cases})
        n, tokens = 4096, 64
        if not self.live["warm"]:
            n, tokens = 16384, 128
            self.live["warm"] = True
        ids = self.prompts
        ec.ask(self.sock, ec.Stream(ids["warm/prefill"][:n], 1), WARM_LIMIT)
        for w in widths:
            ec.drive(self.sock, [ec.Stream(ids[f"warm/{i}"], tokens, 0.6, i) for i in range(w)], WARM_LIMIT)
        return n + sum(len(ids[f"warm/{i}"]) for w in widths for i in range(w))

    # ---- one visit ----
    def visit(self, group, arm, kind: str, cases: list, compare=None) -> dict:
        """Runs the cases once and stores the record. Repeats it when the machine was disturbed. Raises Down when the engine is lost.
        kind: speed, check, solo, or settle, which is a speed visit that is not counted. strict is a check in which heat does not matter.
        A record of the kind start is a speed visit that was given up before anything was measured, see odd_copies."""
        name, env = (BASE, {}) if arm is None else (arm.name, arm.env)
        once, who = kind in ("solo", "settle"), f"{self.key(group)}/{name}"
        for attempt in range(1 if once else RETRIES + 1):
            rec = {"schema": 1, "id": self.st["next"], "matrix": self.m.name, "arm": name, "group": self.key(group), "kind": kind, "started": now_iso(), "problems": [],
                   "disturbed": [], "runs": []}
            odd = []
            self.st["next"] += 1
            self.save()
            path = os.path.join(self.out, f"visit-{rec['id']:03d}.json")
            try:
                self.ensure(group, name, env, fresh=kind == "speed")
                live = self.live
                if kind == "check" and live["checked"] and not live["admin"]:       # upstream engine: only a restart forgets the prompts
                    self.boot(group, name, env)
                    live = self.live
                boot = live["boot"]
                facts = boot.get("facts") or {}
                rec.update(boot_id=live["id"], device=live["health"].get("device"), engine=boot["engine"], image=boot.get("image"), env_digest=boot.get("env_digest"), profile=boot["plan"]["settings"]["AF_PROFILE"]["value"],
                           settings={k: v["value"] for k, v in boot["plan"]["settings"].items() if v["source"] != "default"},
                           knobs={**{k: v["value"] for k, v in boot["plan"]["knobs"].items() if v["value"] != v["off"]},
                                  **{k: v for k, v in group.base_env.items() if k in self.opts["registry"]}, **({} if arm is None else arm.env)},
                           boot={r: {k: v for k, v in (facts.get(r) or {}).items() if k != "af_knobs"} for r in ("rank0", "rank1")}, smoke_failed=boot.get("smoke_failed"))
                odd = self.odd_copies(rec, group, who)
                if odd and attempt < RETRIES and who not in self.st["short"]:       # known before anything is measured
                    rec.update(kind="start", disturbed=odd, ended=now_iso())
                    write_json(path, rec)
                    self.say(f"    {odd[0]}\n    starting it again")
                    self.live = None
                    continue
                if kind != "strict":
                    self.cool()
                self.clear()
                h0 = ec.health(self.sock) or {}
                rec["temp_start"] = self.sampler.hottest()
                guard = self.pair.guard_lines()
                warm = self.warm(cases)
                self.clear()
                t0 = time.time()
                ctx = suites.Context(self.sock, self.prompts, self.decoder.decode, self.say, self.forget)
                live["fresh"] = False
                live["checked"] |= kind in ("check", "strict")
                for c in cases:
                    for rep in range(c.reps):
                        try:
                            got = c.run(ctx, rep)
                        except (ValueError, ArithmeticError, LookupError, TypeError) as e:       # a reply no number can be made from
                            rec["problems"].append(f"{c.name}: no result, {type(e).__name__}: {e}")
                            continue
                        for r in got:
                            r.update(suite=c.suite, rep=rep)
                            rec["problems"] += r.pop("problems")
                            rec["runs"].append(r)
                            self.progress(r)
                t1 = time.time()
                h1 = ec.health(self.sock)
                if h1 is None:
                    raise ec.EngineDown("no health answer after the visit")
                live["settled"] |= kind in ("speed", "settle")
            except (ec.EngineDown, ec.EngineStuck, Down) as e:
                rec["failed"] = f"{type(e).__name__}: {e}"
                how = ""
                if self.live is not None or isinstance(e, ec.EngineStuck):
                    rec["capture"] = os.path.basename(self.pair.capture(f"crash-{rec['id']:03d}"))
                    if how := self.pair.ended():
                        rec["failed"] += f". {how}"
                self.live = None        # one rank cannot go on alone: the next visit starts both
                write_json(path, rec)
                raise Down(str(e) + (f". {how}" if how else "")) from e
            except ec.Refused as e:
                rec["problems"].append(f"the engine refused a request: {e}")
                t0, t1, h0, h1, guard = time.time(), time.time(), {}, {}, self.pair.guard_lines()
            self.sampler.wait(5, t0)                                    # a visit can be shorter than the time between two lines
            samples = self.sampler.between(t0, time.time())
            rec.update(t0=t0, t1=t1, ended=now_iso(), epoch=h1.get("af_epoch"), host=metrics.summary(samples))
            # Keep the existing one-second observations for explicit cycle experiments, including
            # the matched control with AF_CYCLE_TRACE=0. No extra polling or I/O during a request.
            if any("AF_CYCLE_TRACE" in values for values in (self.m.env, group.base_env, env)):
                rec["host_samples"] = [vars(s).copy() for s in samples]
            blind = metrics.unobserved(samples, t0, t1) if kind != "strict" else []
            rec["problems"] += blind
            if kind != "strict":
                rec["disturbed"] += metrics.disturbed(rec["host"], (compare or {}).get("host"))
            if self.pair.guard_lines() != guard:
                rec["disturbed"].append("the memory guard reported low memory")
            if h1 and h1.get("af_digest") != h0.get("af_digest"):
                rec["disturbed"].append("the knobs changed during the visit")
            self.same_hardware(rec, compare)
            rec["disturbed"] += odd
            seen = int(h1.get("prompt_tokens_total") or 0) - int(h0.get("prompt_tokens_total") or 0)
            if h1 and not rec["problems"]:
                sent = warm + sum(r["prompt_tokens"] for r in rec["runs"])
                if not sent <= seen <= sent + sum(r.get("maybe_tokens", 0) for r in rec["runs"]):         # clients that left count or not
                    rec["disturbed"].append(f"the engine read {seen} prompt tokens, the benchmark sent {sent}: somebody else used it")
            self.split_scores(rec, path)
            write_json(path, rec)
            for x in rec["problems"] + rec["disturbed"]:
                self.say(f"    {x}")
            if kind == "speed":
                self.st["short"] = [x for x in self.st["short"] if x != who] + [who] * bool(odd)
            if not rec["problems"] and rec["disturbed"] == odd:         # good, or only the copies are wrong, and more starts did not help
                break
            if blind and not once:
                if attempt == RETRIES:
                    raise Give(f"{', '.join(blind)}, so clocks, memory and other programs there are unknown")
                self.watch()
            if attempt < RETRIES and not once:
                self.say("    repeating the visit")
        if kind == "speed" and None not in (have := report.copies(rec)):
            self.st["copies"].setdefault(who, {"visit": rec["id"], "have": have})
            self.save()
        return rec

    def odd_copies(self, rec, group, who) -> list:
        """What is wrong with the optional copies of this start in a matrix whose arms may have other ones than the control. A control that lacks some of
        them flatters every arm, and an arm that has other ones in its second start was not measured twice. Copies that the settings switch off are not
        missing. Only another start can change it, so arms that are switched inside one start are left out: they share the copies of their control."""
        if not self.m.allow_memory_change or rec["kind"] != "speed" or group.runtime:
            return []
        have = report.copies(rec)
        if rec["arm"] == BASE and not self.m.any_copies:
            full = [report.all_copies(self.live["boot"]["plan"])] * 2
            return [] if have == full else [f"the control does not have all optional copies: {report.copies_text(have)}. All are {report.copies_text(full)}"]
        first = self.st["copies"].get(who)
        if first is None or None in have or have == first["have"]:
            return []
        return [f"other optional copies than in visit {first['visit']} with the same settings: {report.copies_text(have)}, there {report.copies_text(first['have'])}"]

    def same_hardware(self, rec, compare):
        a, b = rec.get("boot") or {}, (compare or {}).get("boot") or {}
        for r in ("rank0", "rank1"):
            x, y = a.get(r) or {}, b.get(r) or {}
            for k in ("rails", "hcas"):
                if x and y and x.get(k) != y.get(k):
                    rec["disturbed"].append(f"{r}: {k} is {x.get(k)}, in the control {y.get(k)}")
            if not self.m.allow_memory_change:
                for k in report.COPIES:
                    if x and y and x.get(k) != y.get(k):
                        rec["disturbed"].append(f"{r}: {k} is {x.get(k)}, in the control {y.get(k)}. The engine found a different amount of free memory")

    @staticmethod
    def split_scores(rec, path):
        """65,535 likelihoods per run do not belong into a readable record."""
        for i, r in enumerate(rec["runs"]):
            if "nll" in r:                  # one file per run, a visit can score several texts
                r["file"] = os.path.basename(path).replace("visit-", "score-").replace(".json", f"-{i}.json")
                write_json(os.path.join(os.path.dirname(path), r["file"]), {"nll": r.pop("nll"), "top": r.pop("top")})

    def progress(self, r):
        m = r["metrics"]
        if m:
            why = suites.apart(r) if r["suite"] == "decode" else ""
            self.say(f"    {r['case']:<16} " + "  ".join(f"{k} {m[k]:,.1f}" if k in m else f"{k} -" for k, _ in suites.MAIN[r["suite"]]) + (f"  (tok_s does not count, {why})" if why else ""))
        elif "found" in r:
            self.say(f"    {r['case']:<16} {r['found']} of {r['of']} codes")
        elif r["suite"] in ("crosstalk", "paused"):
            self.say(f"    {r['case']:<16} {report.talk(r)}")

    # ---- blocks ----
    def control(self, group, cases) -> dict:
        """The control before an arm: the one after the previous arm if nothing came in between."""
        if self.last_control and self.last_control[1] == self.key(group) and (not group.runtime or (self.live and self.last_control[0]["boot_id"] == self.live["id"])):
            return self.last_control[0]
        return self.measure_control(group, cases)

    def measure_control(self, group, cases) -> dict:
        """Arms without a restart are compared inside one engine, and the first round of an engine is slower than the later ones whatever its
        settings are. So the control never is that round. With restarts every visit is a first round, of the control too."""
        for attempt in range(3):
            try:
                if group.runtime and not (self.live and self.live["start"] == group.start and self.live["settled"]):
                    self.say("  the first round after the start, not counted")
                    self.visit(group, None, "settle", cases)
                rec = self.visit(group, None, "speed", cases, self.last_control[0] if self.last_control and self.last_control[1] == self.key(group) else None)
            except Down as e:
                self.say(f"  the control failed: {e}")
                self.last_control = None
                continue
            if rec["problems"]:
                raise Give(f"the control gives no valid result: {rec['problems'][0]}")
            self.last_control = (rec, self.key(group))
            return rec
        raise Give("the control failed three times")

    def check_control(self, group, checks):
        """Twice, because a case that the control itself does not reproduce cannot be held against an arm."""
        key = self.key(group)
        while len(self.st["checked"].setdefault(key, [])) < 2:
            rec = self.visit(group, None, "check", checks)
            if rec["problems"]:
                raise Give(f"the control gives no valid check: {rec['problems'][0]}")
            self.st["checked"][key].append(rec["id"])
            self.save()

    def block(self, arm, b: int):
        cases = suites.expand(arm.specs)
        speed, checks = [c for c in cases if not c.check], [c for c in cases if c.check]
        self.say(f"\n{arm.name}, block {b + 1}: {' '.join(f'{k}={v}' for k, v in arm.env.items())}")
        while arm.name not in self.st["failed"]:
            crashed_in_arm = False
            try:
                before = self.control(arm, speed) if speed else None
                if checks:
                    self.check_control(arm, checks)
                mine = []
                for half in (0, 1) if speed else (0,):
                    crashed_in_arm = True
                    if speed:
                        rec = self.visit(arm, arm, "speed", speed, before)
                        if rec["problems"]:
                            crashed_in_arm = False
                            self.measure_control(arm, speed)            # gives up if the control has the same problem
                            return self.fail(arm, rec["problems"][0])
                        mine.append(rec["id"])
                    if half == 0 and checks and arm.name not in self.st["checked"]:
                        rec = self.visit(arm, arm, "check", checks)
                        if rec["problems"]:
                            return self.fail(arm, rec["problems"][0])
                        self.st["checked"][arm.name] = [rec["id"]]
                        self.save()
                        if why := self.wrong(arm):
                            crashed_in_arm = False
                            # Once more with the control before the arm is blamed
                            self.st["checked"][self.key(arm)].append(self.visit(arm, None, "check", checks)["id"])
                            self.save()
                            if why := self.wrong(arm):
                                return self.fail(arm, why)
                            crashed_in_arm = True
                crashed_in_arm = False
                after = self.measure_control(arm, speed) if speed else None
                if speed and arm.runtime and before["boot_id"] != after["boot_id"]:
                    self.say("  the engine was restarted inside the block, measuring it again")
                    continue
                self.st["blocks"].append({"arm": arm.name, "block": b, "before": before and before["id"], "arms": mine, "after": after and after["id"]})
                self.save()
                return None
            except Down as e:
                self.last_control = None if arm.runtime else self.last_control
                who = arm.name if crashed_in_arm else BASE
                n = self.st["crashes"][who] = self.st["crashes"].get(who, 0) + 1
                self.save()
                self.say(f"  {who}: the engine was lost: {e}")
                if crashed_in_arm and n >= 2:
                    self.fail(arm, f"the engine was lost twice: {e}")
                elif n >= 5:
                    raise Give("the engine was lost five times with the control settings") from e
        return None

    def wrong(self, arm) -> str:
        """Why the checks of an arm fail, judged by the records so far."""
        return report.Result(self.out).check_failure(arm.name)

    # ---- strict ----
    def strict(self) -> str:
        """Every arm against its control, bit by bit. Returns "done", "paused" or why nothing can be proven."""
        s = self.st.setdefault("strict", {"controls": {}, "visits": [], "stop": ""})
        self.save()
        groups: dict = {}
        for a in sorted(self.arms, key=lambda a: not a.runtime):
            groups.setdefault(a.group, []).append(a)
        self.prepare([c for a in self.arms for c in suites.expand(a.specs)])
        try:
            for n, g in enumerate(groups.values()):
                if why := self.off_off(g[0]):
                    self.say(f"  off against off differs, {why}")
                    if not n:
                        s["stop"] = why
                        self.save()
                        return why
                    continue
                for a in g:
                    if a.runtime:
                        self.part([a])
                for label in dict.fromkeys(a.together or a.name for a in g if not a.runtime):
                    self.part([a for a in g if not a.runtime and label == (a.together or a.name)])
        except Pause:
            return "paused"
        finally:
            self.sampler.close()
        return "done"

    def off_off(self, arm) -> str:
        """The control twice. If it does not repeat itself, a difference of an arm says nothing about its knob."""
        ids = self.st["strict"]["controls"].setdefault(self.key(arm), [])
        while len(ids) < 2:
            self.say(f"\noff, {'first' if not ids else 'second'} time{''.join(f' {k}={v}' for k, v in arm.base_env.items())}")
            rec = self.bits(arm, None)
            if isinstance(rec, str):
                raise Give(f"the engine was lost twice with the control settings: {rec}")
            if rec["problems"] or rec["disturbed"]:
                raise Give(f"the control gives no valid result: {(rec['problems'] + rec['disturbed'])[0]}")
            ids.append(rec["id"])
            self.save()
        return report.Result(self.out).off_off(self.key(arm))

    def bits(self, group, arm) -> dict | str:
        """One visit, once more if the engine is lost. The reason if it is lost again."""
        for _ in range(2):
            if self.over():
                raise Pause
            try:
                return self.visit(group, arm, "strict", suites.expand(group.specs))
            except Down as e:
                why = str(e)
                self.say(f"  the engine was lost: {e}")
        return why

    def part(self, arms: list, asked=False, known=False) -> bool:
        """Arms that share a start. When it gives other bits, both halves run on their own, down to the single knob. True if the bits are the same.
        `asked`: the control ran again already and was the same. `known`: they do not have to run together, because it is clear that they differ."""
        names, visits = [a.name for a in arms], self.st["strict"]["visits"]
        v = next((v for v in visits if v["arms"] == names), None)
        if v is None and known and len(arms) > 1:
            return self.halves(arms, asked)
        if v is None:
            one = arms[0] if len(arms) == 1 else replace(arms[0], name="+".join(names), env={k: x for a in arms for k, x in a.env.items()})
            self.say(f"\n{one.name}: {' '.join(f'{k}={x}' for k, x in one.env.items())}")
            rec = self.bits(one, one)
            v = {"arms": names, "group": self.key(one), "visit": None, "lost": rec} if isinstance(rec, str) else {"arms": names, "group": self.key(one), "visit": rec["id"]}
            visits.append(v)
            self.save()
        what, why = report.Result(self.out).bits(v)
        self.say(f"  {'equal, bit by bit' if what == 'same' else why}")
        if what == "same":
            return True
        if what == "changed" and not asked:
            if "again" not in v:
                self.say("  the control once more, before a knob is blamed")
                rec = self.bits(arms[0], None)
                v["again"] = None if isinstance(rec, str) else rec["id"]
                self.save()
            if other := report.Result(self.out).unsteady(v):
                self.say(f"  the control gives other bits too, {other}")
                return False                # one start differs from the next, so taking the arms apart would show nothing
            asked = v["again"] is not None
        if len(arms) > 1:
            self.halves(arms, asked)
        return False

    def halves(self, arms: list, asked: bool) -> bool:
        a, b = arms[:len(arms) // 2], arms[len(arms) // 2:]
        self.part(b, asked, known=self.part(a, asked))
        return False

    def run(self) -> str:
        """Returns "done" or "paused"."""
        if self.m.strict:
            return self.strict()
        self.save()
        todo = [(a, b) for g in self.groups() for b in range(self.m.blocks) for a in (g if b % 2 == 0 else g[::-1])]
        done = {(x["arm"], x["block"]) for x in self.st["blocks"]}
        self.prepare([c for a in self.arms for c in suites.expand(a.specs)])
        try:
            for a, b in todo:
                if (a.name, b) in done or a.name in self.st["failed"]:
                    continue
                if self.over():
                    self.say(f"\nthe budget of {self.opts['budget']} minutes is used up")
                    return "paused"
                self.block(a, b)
        finally:
            self.sampler.close()
        return "done"

    def solo(self):
        """Every case of the only arm in one visit, without a control."""
        self.save()
        arm = self.arms[0]
        cases = suites.expand(arm.specs)
        self.prepare(cases)
        try:
            rec = self.visit(arm, None, "solo", cases)
            rec["memory"] = metrics.quarters(self.sampler.between(rec["t0"], rec["t1"]))
            write_json(os.path.join(self.out, f"visit-{rec['id']:03d}.json"), rec)
        except Down as e:
            self.say(f"  the engine was lost: {e}")
        finally:
            self.sampler.close()

    def prepare(self, cases):
        wants = {k: v for c in cases for k, v in c.wants.items()}
        wants |= {"warm/prefill": {"kind": "text", "tokens": 16384, "seed": "warm"}, **{f"warm/{i}": {"kind": "chat", "tokens": 400, "seed": f"warm/{i}", "topic": i} for i in range(max(map(width, cases)))}}
        self.decoder = Prompts(self.opts["settings"], self.out)
        self.say("building the prompts")
        self.prompts = self.decoder.build(wants)
        if missing := self.watch():
            self.sampler.close()
            raise Give(f"no measurements from {' and '.join(f'rank {r}' for r in missing)} (arcflash/bench/env.sh sample), so clocks, memory and other programs there are unknown")

    def watch(self) -> list:
        """Starts the measurements on both nodes, again if they ran before. Returns the ranks that send nothing."""
        if self.sampler is not None:
            self.sampler.close()
        self.sampler = self.pair.sampler()
        return self.sampler.wait(60)

    def groups(self) -> list:
        out: dict = {}
        for a in self.arms:
            out.setdefault(a.group, []).append(a)
        starts = [str(g[0].start) for g in out.values()]
        return sorted(out.values(), key=lambda g: (not g[0].runtime, starts.index(str(g[0].start)) if g[0].runtime else 0))      # few starts first, restarts later


# ----------------------------------------------------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------------------------------------------------
def estimate_strict(arms: list) -> dict:
    """Without taking a shared start apart. "slow": the hours if the engine has half its speed with float sums in a fixed order. "worst": the most
    starts that one knob with other bits costs, and the minutes of these."""
    seconds, starts, visits, worst, groups = 0.0, 0, 0, (0, 0.0), {}
    for a in arms:
        groups.setdefault(a.group, []).append(a)
    switched = []

    def search(n):
        """Starts until the one of n arms is found in the worst place, see Runner.part"""
        a, b = n // 2, n - n // 2
        return 0 if n < 2 else 1 + max(search(a) + 1, search(b) or 1)
    for g in groups.values():
        shared = len({a.together or a.name for a in g if not a.runtime})
        begun = any(a.runtime for a in g) and g[0].start in switched
        switched += [g[0].start] if any(a.runtime for a in g) else []
        n = 2 + sum(a.runtime for a in g) + shared
        starts += shared + (not begun)
        visits += n
        one = sum(c.seconds for c in suites.expand(g[0].specs)) + STRICT_OVERHEAD
        seconds += n * one
        for label in {a.together for a in g if a.together}:
            more = 1 + search(sum(a.together == label for a in g))
            worst = max(worst, (more, more * (one + BOOT_SECONDS) / 60))
    return {"visits": visits, "starts": starts, "minutes": (seconds + starts * BOOT_SECONDS) / 60, "slow": (2 * seconds + starts * BOOT_SECONDS) / 60, "worst": worst}


def estimate(m: mx.Matrix, arms: list) -> dict:
    if m.strict:
        return estimate_strict(arms)
    seconds, starts, visits, seen, started = 0.0, 0, 0, {}, []
    for a in arms:
        cases = suites.expand(a.specs)
        speed = sum(c.seconds * c.reps for c in cases if not c.check)
        checks = sum(c.seconds for c in cases if c.check)
        new = a.group not in seen
        seen[a.group] = True
        first = a.runtime and a.start not in started
        v = (3 * m.blocks + new + first) if speed else 0
        k = (1 + (2 if new else 0)) if checks else 0
        visits += v + k
        starts += first if a.runtime else (v or k)
        started += [a.start] if a.runtime else []
        seconds += v * (speed + OVERHEAD) + k * (checks + OVERHEAD)
    return {"visits": visits, "starts": starts, "minutes": (seconds + starts * BOOT_SECONDS) / 60}


def show_plan(m: mx.Matrix, arms: list, skipped: list, engine: str) -> str:
    e = estimate(m, arms)
    out = [f"{m.name}: {m.about}", f"preset {m.profile}{''.join(f' {k}={v}' for k, v in m.env.items())}, engine {engine}", ""]
    w = max([len(a.name) for a in arms] + [4])
    for a in arms:
        bits = f"group {a.together}" if a.together else "same tokens" if a.same_bits else "+".join(c for c in a.classes if c in af_config.NUMERIC) or "tokens may change"
        on = f" on top of {' '.join(f'{k}={v}' for k, v in a.base_env.items())}" if a.base_env else ""
        out.append(f"  {a.name:<{w}}  {'switch ' if a.runtime else 'restart'}  {bits:<17}  {' '.join(f'{k}={v}' for k, v in a.env.items())}{on}")
    for a in skipped:
        out.append(f"  {a.name:<{w}}  skipped, this engine has no {', '.join(a.missing)}")
    specs = {tuple(a.specs): [x.name for x in arms if x.specs == a.specs] for a in arms}
    out.append("")
    for s, names in specs.items():
        out.append(f"cases{'' if len(specs) == 1 else ' of ' + ', '.join(names)}: " + ", ".join(f"{c.name}{f' x{c.reps}' if c.reps > 1 else ''}" for c in suites.expand(list(s))))
    if m.strict:
        out += ["order: the control twice, then every arm once. Arms with the same start run together and are taken apart only if that start gives other bits",
                f"{e['visits']} visits, {e['starts']} starts of the engine, about {e['minutes'] / 60:.1f} h (estimate from upstream's published speeds)",
                f"Nobody has measured how much slower the engine is with float sums in a fixed order. At half the speed it would be about {e['slow'] / 60:.1f} h"]
        if e["worst"][0]:
            out.append(f"One knob with other bits in a shared start costs up to {e['worst'][0]} more starts to find it, about {e['worst'][1]:.0f} minutes")
        return "\n".join(out)
    order = " ".join([BASE, *(x for a in arms[:3] for x in (a.name, a.name, BASE))]) + (" ..." if len(arms) > 3 else "")
    out += [f"order: {order}{f', {m.blocks} times' if m.blocks > 1 else ''}",
            f"{e['visits']} visits, {e['starts']} starts of the engine, about {e['minutes'] / 60:.1f} h (estimate from upstream's published speeds)"]
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------------------------------
def registry_path(settings: dict | None) -> str:
    return settings["registry"] if settings else os.path.join(ROOT, "include", "af_knobs.def")


def choose(m: mx.Matrix, a, registry: dict) -> tuple[list, list]:
    """(arms that run, arms this engine cannot run)"""
    if a.arms:
        names = a.arms.split(",")
        if bad := [n for n in names if n not in [x.name for x in m.arms]]:
            raise mx.MatrixError(f"no arm {bad[0]!r}, known: {', '.join(x.name for x in m.arms)}")
        m.arms = [x for x in m.arms if x.name in names]
    if a.suites:
        suites.expand(a.suites)
        for x in m.arms:
            x.specs = list(a.suites)
    for kv in a.set or []:
        n, eq, v = kv.partition("=")
        arm, colon, name = n.partition(":")
        if not eq:
            raise mx.MatrixError(f"--set needs NAME=VALUE or ARM:NAME=VALUE, not {kv}")
        if not colon:
            m.env[n] = v
        elif target := next((x for x in m.arms if x.name == arm), None):
            target.env[name] = v
        else:
            raise mx.MatrixError(f"--set {kv}: no arm {arm}")
    if a.set:
        m.missing = mx.check_env(m.env, registry, "--set")
        for x in m.arms:
            x.missing = mx.check_env({**x.base_env, **x.env}, registry, f"--set, arm {x.name}")
            mx.classify(x, registry)
    mx.check_suites(m, "--suites or --set")
    if m.strict:
        for x in m.arms:
            mx.check_strict(x, suites.expand(x.specs), [], "--suites or --set")
    if a.blocks:
        m.blocks = a.blocks
    if a.restarts:
        for x in m.arms:
            x.runtime = False
    for x in m.arms:
        x.missing = m.missing + x.missing
    return [x for x in m.arms if not x.missing], [x for x in m.arms if x.missing]


def cmd_check(knobs: str, say=print) -> int:
    reg = af_config.load_registry(knobs)
    bad = 0
    for path in sorted(glob.glob(os.path.join(HERE, "matrix", "*.json"))):
        name = os.path.basename(path)[:-5]
        try:
            m = mx.load(name, reg)
        except mx.MatrixError as e:
            say(f"FAIL  {e}")
            bad += 1
            continue
        missing = sorted({n for a in m.arms for n in m.missing + a.missing})
        say(f"ok    {name}: {len(m.arms)} arms, about {estimate(m, m.arms)['minutes'] / 60:.1f} h (estimate)" + (f", not in this engine: {', '.join(missing)}" if missing else ""))
        for x in m.arms:
            if x.proven_by and (left := mx.not_proven(x, reg)):
                say(f"FAIL  {name}: {x.name} has {', '.join(left)}, which matrix {x.proven_by} does not compare bit by bit")
                bad += 1
            if not m.covers and m.profile != "upstream" and (left := [s for s in x.untested() if s != "exact" or not x.proven_by]):
                say(f"FAIL  {name}: {x.name} {'must not' if x.same_bits else 'can'} change tokens and does not run {', '.join(left)}")
                bad += 1
        if m.strict:
            left, extra = mx.unproven(m, reg)
            for n in left:
                say(f"FAIL  {name}: {n} is SAME_BITS and has neither an arm nor a reason in leaves_out")
            for n in extra:
                say(f"FAIL  {name}: leaves_out names {n}, which is no SAME_BITS knob or has an arm")
            bad += len(left) + len(extra)
        if m.covers:
            left, extra = mx.uncovered(m, reg)
            for n in left:
                say(f"FAIL  {name}: preset {m.covers} sets {n}, no arm turns it off")
            for n in extra:
                say(f"FAIL  {name}: an arm changes {n}, which preset {m.covers} does not set")
            bad += len(left) + len(extra)
    return 1 if bad else 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan", "run", "solo", "stop", "report", "sheet", "compare", "check"))
    ap.add_argument("what", nargs="*")
    ap.add_argument("--arms"); ap.add_argument("--suites", nargs="+"); ap.add_argument("--blocks", type=int); ap.add_argument("--set", action="append")
    ap.add_argument("--restarts", action="store_true"); ap.add_argument("--skip-missing", action="store_true"); ap.add_argument("--budget", type=float)
    ap.add_argument("--resume"); ap.add_argument("--out"); ap.add_argument("--all", action="store_true"); ap.add_argument("--fill", type=int); ap.add_argument("--html")
    ap.add_argument("--cool", default="60:60", help="wait before a visit until both GPUs are below C degrees, at most S seconds (C:S)")
    return ap


def main(argv=None, pair_class=Pair) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            return cmd_check(a.what[0] if a.what else registry_path(None))
        if a.cmd == "sheet":
            got = sheet.Folders(a.what)
            rows = sheet.rows(got, sheet.later(af_config.load_registry(registry_path(None))) if a.all else [])
            if a.html:
                with open(a.html, "w", encoding="utf-8") as f:
                    f.write(sheet.web(got, rows))
            print(f"written to {a.html}" if a.html else sheet.page(got, rows))
            return 0
        if a.cmd in ("report", "compare"):
            if len(a.what) != (1 if a.cmd == "report" else 2):
                ap.error(f"{a.cmd} needs {'one folder' if a.cmd == 'report' else 'two folders'}")
            if a.cmd == "report" and os.path.exists(os.path.join(a.what[0], "stop.json")):
                print(stopcheck.table(read_json(os.path.join(a.what[0], "run.json")), read_json(os.path.join(a.what[0], "stop.json"))))
                return 0
            print(report.show(report.Result(a.what[0]), a.all) if a.cmd == "report" else report.compare(*(report.Result(x) for x in a.what)))
            return 0
        return {"solo": solo, "stop": stop}.get(a.cmd, plan_or_run)(a, ap, pair_class)
    except (mx.MatrixError, af_config.ConfigError, report.ReportError, ValueError) as e:
        print(f"ab.py: {e}", file=sys.stderr)
        return 2
    except Give as e:
        print(f"ab.py: {e}", file=sys.stderr)
        return 1
    finally:
        suites.stand_for(suites.NAMES)      # --resume can have changed it


def one_preset(a, pair_class) -> tuple:
    """(preset, env of --set, folder, pair, its settings, registry) of a command that starts one preset"""
    preset, env = a.what[0], {}
    for kv in a.set or []:
        n, eq, v = kv.partition("=")
        if not eq:
            raise mx.MatrixError(f"--set needs NAME=VALUE, not {kv}")
        env[n] = v
    if preset not in af_config.preset_names(os.path.join(ARCFLASH, "presets")):
        raise mx.MatrixError(f"no preset {preset!r}")
    out = os.path.abspath(a.out or os.path.join(ARCFLASH, "results", f"{a.cmd}-{preset}-{time.strftime('%Y%m%d-%H%M%S')}"))
    pair = pair_class(out, print)
    live = pair.settings(preset, {k: v for k, v in env.items() if k == "AF_ENGINE"})
    registry = af_config.load_registry(registry_path(live))
    if missing := mx.check_env(env, registry, "--set"):
        raise mx.MatrixError(f"this engine has no {', '.join(missing)}")
    return preset, env, out, pair, live, registry


def stop(a, ap, pair_class) -> int:
    """The stop check of stopcheck.py"""
    if len(a.what) != 1:
        ap.error("stop needs one preset")
    preset, env, out, pair, live, registry = one_preset(a, pair_class)
    if "AF_SESSION_DISK" not in registry or preset == "upstream" or env.get("AF_NEUTRAL") == "1":
        raise Give("this engine has no AF_SESSION_DISK, so there are no session files to check. Nothing was started" if "AF_SESSION_DISK" not in registry else
                   "session files are off in upstream's behaviour")
    env = {"AF_SESSION_DISK": "1", **env}
    settings = pair.settings(preset, bench_env(preset, env, registry))["settings"]
    folder = os.path.join(os.path.dirname(settings["AF_SESSION_HOST_DIR"].rstrip("/")), stopcheck.FOLDER)
    env["AF_SESSION_HOST_DIR"] = folder
    fill, longest = a.fill or int(stopcheck.SHARE * int(settings["AF_POOL_TOKENS"])), int(settings["AF_CTX"])
    want = stopcheck.wants(fill, longest)
    n = want["stop/0"]["tokens"]
    print(f"{preset}: {stopcheck.PROMPTS} prompts of {n:,} tokens, three starts, two stops and one kill, about {stopcheck.minutes(fill, longest, BOOT_SECONDS):.0f} min (estimate). "
          f"The files go to {folder} on both nodes")
    os.makedirs(out, exist_ok=True)
    run = {"schema": 1, "matrix": f"stop-{preset}", "about": "", "stop": True, "profile": preset, "env": env, "engine": live["engine_id"], "started": now_iso(), "arms": {}}
    write_json(os.path.join(out, "run.json"), run)
    print(f"results: {out}")
    tool = Prompts(settings, out)
    print("building the prompts")
    prompts = tool.build(want)
    start = lambda: os.path.join(pair.boot(preset, bench_env(preset, env, registry), smoke=False)["plan"]["settings"]["AF_RUN_DIR"]["value"], "engine.sock")
    check = stopcheck.Check(pair, start, folder, prompts, tool.decode, print, lambda d: write_json(os.path.join(out, "stop.json"), d))
    try:
        check.run()
    except KeyboardInterrupt:
        print("\ninterrupted. The pair may still be up with benchmark settings")
        return 130
    except stopcheck.NoFiles as e:
        raise Give(str(e)) from e
    except (ec.EngineDown, ec.EngineStuck, ec.Refused, Down) as e:
        check.d["lost"] = f"{e}. {pair.ended()}"
        check.d["failed"].append(f"the engine was lost: {check.d['lost']}")
        check.d["result"] = stopcheck.verdict(check.d)
        write_json(os.path.join(out, "stop.json"), check.d)
    print("\n" + stopcheck.table(run, check.d))
    return 0 if check.d.get("result", ("",))[0] == "PASSED" else 1


def solo(a, ap, pair_class) -> int:
    if len(a.what) != 1 or not a.suites:
        ap.error("solo needs one preset and --suites")
    preset, env, out, pair, live, registry = one_preset(a, pair_class)
    cases = suites.expand(a.suites)
    print(f"{preset}: {', '.join(c.name for c in cases)}, about {(BOOT_SECONDS + OVERHEAD + sum(c.seconds * c.reps for c in cases)) / 60:.0f} min (estimate)")
    resolved = pair.settings(preset, bench_env(preset, env, registry))
    os.makedirs(out, exist_ok=True)
    m = mx.Matrix(f"solo-{preset}", "", preset, env, [mx.Arm("solo", {}, [], specs=list(a.suites))])
    mx.check_suites(m, "--suites")
    c, _, s = a.cool.partition(":")
    write_json(os.path.join(out, "run.json"), {"schema": 1, "matrix": m.name, "about": "", "profile": preset, "env": env, "engine": live["engine_id"], "started": now_iso(), "arms": {},
                                               "control_changes": af_config.can_change(resolved["knobs"], registry)})
    print(f"results: {out}")
    try:
        Runner(m, m.arms, out, pair, {"settings": resolved["settings"], "registry": registry, "cool_c": float(c), "cool_s": float(s or 60)}).solo()
    except KeyboardInterrupt:
        print("\ninterrupted. The pair is still up with benchmark settings")
        return 130
    res = report.Result(out)
    print("\n" + report.show(res))
    return 0 if all("failed" not in r and not r["problems"] and not any(x.get("wrong") for x in r["runs"]) for r in res.visits.values()) else 1


def plan_or_run(a, ap, pair_class) -> int:
    if a.resume:
        saved = read_json(os.path.join(a.resume, "run.json"))
        if new := [n for n in ("arms", "suites", "blocks", "set", "restarts", "skip_missing") if getattr(a, n)] + ["matrix"] * bool(a.what):
            raise mx.MatrixError(f"--resume goes on with the options of the first start, only --budget can be new, not {new[0].replace('_', '-')}")
        for k, v in saved["args"].items():
            setattr(a, k, v)
        suites.stand_for(saved.get("names") or suites.OLDER)      # the cases of the first start, whatever is the default by now
        if not any(kv.startswith("AF_ENGINE=") for kv in a.set or []):      # a newer build must not end the run
            a.set = [*(a.set or []), f"AF_ENGINE={saved['engine']}"]
        out = os.path.abspath(a.resume)
        a.what = [os.path.join(out, "matrix.json")]         # as it was then
    elif len(a.what) != 1:
        ap.error(f"{a.cmd} needs one matrix")
    else:
        out = os.path.abspath(a.out or os.path.join(ARCFLASH, "results", f"{os.path.basename(a.what[0]).removesuffix('.json')}-{time.strftime('%Y%m%d-%H%M%S')}"))
    try:
        pre = {kv.split("=", 1)[0]: kv.split("=", 1)[1] for kv in a.set or [] if "=" in kv}
        with open(mx.find(a.what[0]), encoding="utf-8") as f:
            profile = json.load(f).get("profile", "")
        live = pair_class(out, print).settings(profile, {k: v for k, v in pre.items() if k == "AF_ENGINE"})
    except (Give, OSError) as e:
        if a.cmd == "run":
            raise
        print(f"(settings of this machine are not used: {e})\n")
        live = None
    registry = af_config.load_registry(registry_path(live))
    m = mx.load(a.what[0], registry)
    arms, skipped = choose(m, a, registry)
    engine = (live or {}).get("engine_id") or "not built"
    if m.strict and mx.STRICT in m.missing:
        why = f"this engine has no {mx.STRICT}. Without it two runs of the same input do not have to give the same bits, so no knob can be proven. Nothing was started"
        if a.cmd == "run":
            raise Give(why)
        print(show_plan(m, m.arms, [], engine) + f"\n\n{why}")
        return 0
    print(show_plan(m, arms, skipped, engine) if arms else
          "\n".join(["no arm can run with this engine", *(f"  {x.name} needs {', '.join(x.missing)}" for x in skipped)]))
    if a.cmd == "plan":
        return 0
    if skipped and not a.skip_missing and not m.strict:
        raise Give("some arms need knobs that this engine does not have, see above. --skip-missing leaves them out")
    if not arms:
        return 1
    if ask := [f"--set {x.name}:{k}=..." for x in arms for k, v in x.env.items() if v == "?"]:
        raise Give(f"this matrix needs {' '.join(ask)}")
    c, _, s = a.cool.partition(":")
    pair = pair_class(out, print)
    resolved = pair.settings(m.profile, bench_env(m.profile, m.env, registry))
    os.makedirs(out, exist_ok=True)
    if a.resume:
        if saved["engine"] != engine:
            raise Give(f"the run was started with engine {saved['engine']}, now {engine} is selected")
    else:
        shutil.copyfile(mx.find(a.what[0]), os.path.join(out, "matrix.json"))
        keep = ("arms", "suites", "blocks", "set", "restarts", "skip_missing", "cool")
        write_json(os.path.join(out, "run.json"), {"schema": 1, "matrix": m.name, "about": m.about, "profile": m.profile, "env": m.env, "ablation": bool(m.covers), "engine": engine, "started": now_iso(),
                   "args": {k: getattr(a, k) for k in keep}, "names": suites.NAMES, "blocks": m.blocks,
                   "arms": {x.name: {"env": x.env, "base_env": x.base_env, "touches": x.touches, "about": x.about, "same_bits": x.same_bits, "runtime": x.runtime,
                                    "changes": x.changes, "classes": x.classes, "untested": [] if m.covers else x.untested(), "group": group_key(x),
                                    "proven_by": x.proven_by, "missing": x.missing} for x in (m.arms if m.strict else arms)},
                   "strict": m.strict, "leaves_out": m.leaves_out,
                   "control_changes": af_config.can_change(resolved["knobs"], registry)})
    r = Runner(m, arms, out, pair, {"settings": resolved["settings"], "registry": registry, "budget": a.budget, "cool_c": float(c), "cool_s": float(s or 60)})
    print(f"\nresults: {out}")
    again = f"python3 arcflash/bench/ab.py run --resume {out}"
    try:
        end = r.run()
    except KeyboardInterrupt:
        print(f"\ninterrupted. The pair is still up with benchmark settings. Go on with: {again}")
        return 130
    except Give as e:
        print(f"\nstopped: {e}\nGo on after fixing it with: {again}")
        return 1
    print("\n" + report.table(report.Result(out)))
    if end not in ("done", "paused"):
        print("\nstopped: off against off differs, so a difference says nothing about a knob. No knob was compared")
        return 1
    print("\nThe pair is still up with benchmark settings (local address only). Start a preset or run ./stop-arcflash.sh" if end == "done" else f"\npaused. Go on with: {again}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
