"""The page for the owner's decision: one row per knob, in plain words. Takes any number of result folders, finished or not. Reads only.

A row is a set of knobs that were switched together. When several values of it were measured, the best one makes the row and the others are named. Two runs of
the same value: the newer one with a measurement counts. Runs of the matrices strict and ablation and of ab.py stop add their result to the rows of the others.
A result of the strict matrix counts for the engine it ran on and for exactly the knobs that were switched there."""
from __future__ import annotations

import glob
import html
import json
import math
import os
import shutil
import textwrap

import matrix as mx
import report
import suites

HERE = os.path.dirname(os.path.abspath(__file__))
FREE_GIB = 3.0              # below this a preset is not fit to serve
SECTIONS = ("YOUR DECISION", "TURN ON", "KEEP ON", "MEASURE AGAIN", "LEAVE OFF", "DO NOT USE", "NOT MEASURED YET")
CLASS = {"SAME_BITS": "no", "PREFILL_NUM": "yes, last digits while reading", "DECODE_NUM": "yes, last digits or word choice while writing", "FIX": "only where they were wrong"}
TESTS = {"score": "likelihood of a text", "needle": "codes hidden in a long prompt", "agree": "replies against the exact path", "sampled": "replies written at a temperature, read by the exact path", "exact": "same tokens", "paused": "a prompt read with pauses",
         "crosstalk": "many requests at once"}
CASES = {("prefill", "tok_s"): "reading {}", ("decode", "tok_s"): "writing for {}", ("decode", "whole_tok_s"): "from the question to the last word for {}", ("mixed", "stream_tok_s"): "3 replies while a {} prompt is read",
         ("mixed", "prefill_tok_s"): "a {} prompt read beside 3 replies", ("late", "short_ttft_ms"): "wait of a short request behind a {} prompt", ("late", "prefill_tok_s"): "that {} prompt itself",
         ("burst", "last_ttft_ms"): "first word for {} short questions beside 3 replies", ("burst", "pause_ms"): "pause of 3 replies when {} short questions arrive",
         ("fanout", "last_ttft_ms"): "first word for {} clients with a common beginning", ("sessions", "turn_ttft_ms"): "first word of a turn, {} conversations", ("image", "ttft_ms"): "first word for a picture of {} pixels"}
ASKED = {"direct": "answered without thinking", "short": "with short questions", "system": "with a system prompt",
         "program": "writing a program", "greedy": "at temperature 0"}      # suites.ASKS
WORDS = {"KEEP": "faster", "NO GAIN": "no gain", "HURTS": "slower", "MIXED": "faster and slower", "FAILED": "failed a check", "OPEN": "not clear", "PASSED": "checks passed", "NEEDED": "needed",
         "NO EFFECT": "no effect", "DROP": "better without it"}
HEAD = ("knob", "what it does", "can it change answers?", "speed (+ is faster)", "quality", "memory left", "recommendation")


def plain() -> dict:
    with open(os.path.join(HERE, "plain.json"), encoding="utf-8") as f:
        return json.load(f)


def size(n: int) -> str:
    return f"{n // 1048576}M" if n % 1048576 == 0 else f"{n // 1024}K" if n % 1024 == 0 else f"{n:,}"


def case_name(case: str, metric: str) -> tuple[str, str]:
    """("reading {}", "128K")"""
    suite, what = case.split("/")
    what, _, kind = what.partition("+")
    n, at, more = what.partition("@")
    if suite == "decode":
        n = n[1:]
        what = clients(n) + (f" with {size(int(more))} each" if at else "") + (f" {ASKED[kind]}" if kind else "")
    elif suite in ("burst", "fanout", "sessions"):
        what = n
    elif suite == "image":
        what = f"{n} x {n}"
    else:
        what = size(int(n))
    return CASES.get((suite, metric), f"{suite} {metric} {{}}"), what


def clients(n) -> str:
    return f"{n} client{'s' * (str(n) != '1')}"


def listed(cases: list) -> list:
    """[("reading {}", "128K", "+5.1%"), ...] as ["reading 64K +5.0%, 128K +5.1%", ...]. Only names that end with the size can share a line"""
    out: dict = {}
    for group, what, value in cases:
        if group.endswith("{}"):
            out.setdefault(group, []).append(f"{what} {value}".strip())
        else:
            out[group + what] = [f"{group.format(what)} {value}".strip()]
    return [g[:-2] + ", ".join(v) if g.endswith("{}") else v[0] for g, v in out.items()]


# ----------------------------------------------------------------------------------------------------------------------
# What was measured
# ----------------------------------------------------------------------------------------------------------------------
def speed(res, arm: str, flip=False) -> tuple[list, list]:
    """(lines, changes in percent that count). flip: the arm turned a part off, so what the part gives is the other way round."""
    (eff, lost), ver = res.compared(arm), res.verdicts(arm)
    gain = lambda k: 100 * (math.exp(-eff[k][2].effect if flip else eff[k][2].effect) - 1)
    text = lambda k: f"{gain(k):+.1f}%" if math.isfinite(gain(k)) else "nothing without it"
    of = lambda *words: [k for k, v in ver.items() if v in words]
    moved, noisy, flat, not_shown = of("WIN", "LOSS"), of("NOISY"), of("FLAT"), of("NOT SHOWN")
    lines = listed([(*case_name(*k), text(k)) for k in moved])
    if noisy:
        lines.append("cannot tell: " + ", ".join(listed([(*case_name(*k), text(k)) for k in noisy])))
    if not_shown:
        lines.append("other cases moved as much: " + ", ".join(listed([(*case_name(*k), text(k)) for k in not_shown])))
    if flat:
        lines.append(f"no change above {max(eff[k][2].limit_percent for k in flat):.1f}%: " + ", ".join(listed([(*case_name(*k), "") for k in flat])))
    for why in dict.fromkeys(lost.values()):
        lines.append("not judged: " + ", ".join(listed([(*case_name(*k), "") for k, x in lost.items() if x == why])) + f" ({why})")
    return lines, [gain(k) for k in moved]


def quality(res, arm: str) -> list:
    """[(ok, bad or open, text)] of every check that ran and of those that are missing"""
    d, out = res.run["arms"][arm], []
    if (x := res.exact(arm)) and x["stable"] + len(x["unstable"]):
        n = x["stable"]
        text = f"same tokens in {x['equal']} of {n} replies" + (f" ({len(x['unstable'])} not comparable)" if x["unstable"] else "")
        text += "" if x["equal"] == n else ", it must not change any" if d["same_bits"] else ", other ones are allowed here"
        out.append(("open" if not n else "bad" if d["same_bits"] and x["equal"] < n else "ok", text))
    if s := res.score(arm):
        worst = max(s, key=lambda x: abs(x["mean"]))
        out.append(("ok" if abs(worst["mean"]) <= max(report.SCORE_LIMIT, 2 * worst["noise"]) else "bad",
                    f"likelihood of a text {'unchanged' if not worst['mean'] else format(worst['mean'], '+.5f')}" + (f" (up to {report.SCORE_LIMIT} is accepted)" if worst["mean"] else "")))
    if n := res.needles(arm):
        out.append(("ok" if all(f >= c for _, f, c, _ in n) else "bad", "hidden codes found: " + ", ".join(f"{f} of {of} in {size(int(c.split('/')[1]))}" for c, f, _, of in n)))
    if g := res.agree(arm):
        out.append(("ok" if all(a >= b - limit for _, a, b, limit in g) else "bad", "words the exact path would choose too: " + ", ".join(
            f"{a:.1f}% with {case_name('decode/c' + c.split('/')[1], 'tok_s')[1]} (knob off {b:.1f}%)" for c, a, b, _ in g)))
    if g := res.sampled(arm):
        out.append(("ok" if all(r["impossible"] <= n and sum(r["reply_nll"]) / len(r["reply_nll"]) - b <= limit for r, b, limit, n in g) else "bad", "words that sampling could never give: " + ", ".join(
            f"{r['impossible']} of {r['rows']} with {case_name('decode/c' + r['case'].split('/')[1], 'tok_s')[1]}" for r, *_ in g)))
    burst = [r for r, _ in res.talks(arm) if "unread" in r]
    if burst:
        wrong = sum(len(r["wrong"]) for r in burst)
        out.append(("bad" if wrong else "ok", f"many requests at once: {sum(r['right'] for r in burst)} of {sum(r['asked'] for r in burst)} have their own code word" + (f", {wrong} WRONG" if wrong else "")))
    out += [("ok" if abs(r["shift"]) <= res.pause_limit(ref) else "bad", f"likelihood of a {size(int(r['case'].split('/')[1]))} prompt read with pauses " + (f"{r['shift']:+.5f}" if r["shift"] else "unchanged"))
            for r, ref in res.talks(arm) if "shift" in r and (all(r["during"]) or abs(r["shift"]) > res.pause_limit(ref))]          # without a pause it says nothing
    if why := res.unclear(arm):
        out.append(("open", why))
    why = res.state["failed"].get(arm) or res.check_failure(arm)
    if why and not any(k == "bad" for k, _ in out):
        out.insert(0, ("bad", why))
    out += [("open", f"NOT TESTED: {TESTS.get(s.partition(' ')[0], s)}" + (f" with {clients(n)}" if (n := s.partition(' ')[2]) else "")) for s in d.get("untested", []) if res.blocks_of([arm])]
    return sorted(out, key=lambda x: ("bad", "open", "ok").index(x[0]))


def memory(res, arm: str) -> tuple[str, float | None]:
    """(text, the lower one of both ranks)"""
    m = res.memory(arm) if res.blocks_of([arm]) else None
    if m is None:
        return "", None
    text = " and ".join(f"{b:.1f}" for _, b in m) + " GiB"
    if any(abs(b - a) >= report.MEMORY_STEP for a, b in m):
        text += " (" + ", ".join(f"{b - a:+.1f}" for a, b in m) + ")"
    return text, min(b for _, b in m)


def copies(res, arm: str) -> str:
    """The optional copies in memory, only where every visit has a start of its own"""
    have = None if res.run["arms"][arm]["runtime"] else res.copies(arm)
    return f"optional copies (BF16+INT8+u8): {have[0]}" if have and have[0] == have[1] else f"optional copies (BF16+INT8+u8): {have[1]}. Knob off: {have[0]}" if have else ""


def answers(d: dict) -> str:
    kinds = [k for k in d.get("classes", []) if k != "SAME_BITS"]
    if "AF_PROFILE" in d["env"] or "AF_ENGINE" in d["env"]:
        n = len(d.get("changes", []))
        return f"yes, {n} of its knobs can" if n else "no knob in it can"
    if not kinds:
        return "no (SAME_BITS)" if d["same_bits"] else "yes, a launch setting"
    return "; ".join(f"{CLASS.get(k, k)} ({k})" for k in kinds)


def bits(proof: tuple) -> tuple[str, str]:
    """One entry of quality for a result of the strict matrix"""
    word, why = proof
    return {"PROVEN": "ok", "DIFFERENT": "bad"}.get(word, "open"), {"PROVEN": f"PROVEN: the same numbers with it on and off{why and ', ' + why}", "DIFFERENT": f"DIFFERENT bits: {why}"}.get(word, f"bits not compared: {why}")


def advice(word: str, why: str, d: dict, proof, low: float | None, moved: list) -> tuple[str, str]:
    """The verdict of a run as something to do. moved: the changes of speed that count"""
    better, worse = "faster" if max(moved, default=0) > 0 else "more free memory", "slower" if min(moved, default=0) < 0 else "less free memory"
    if word == "OPEN" and why == "not measured yet":
        return "NOT MEASURED YET", ""
    if d["classes"] == ["FIX"]:
        return "KEEP ON", "corrections of errors, they stay on whatever they cost"
    if word == "FAILED":
        return "DO NOT USE", "the engine was lost with it" if "the engine was lost" in why else "a check failed, see quality"
    if proof and proof[0] == "DIFFERENT":
        return "DO NOT USE", "it must not change any bit, but it does"
    if low is not None and low < FREE_GIB and word in ("KEEP", "MIXED", "NO GAIN", "NEEDED"):
        return "DO NOT USE", f"only {low:.1f} GiB stay free, {FREE_GIB:.0f} are needed"
    if "AF_POOL_TOKENS" in d["env"] and word in ("KEEP", "MIXED", "NO GAIN", "HURTS"):
        return "YOUR DECISION", f"room for {size(int(d['env']['AF_POOL_TOKENS']))} tokens. What it costs is under speed and memory"
    if word == "KEEP":
        if not d["same_bits"]:
            return "YOUR DECISION", f"{better}, and it passed its quality checks, but it can change answers"
        return "TURN ON", f"{better}, " + ("proven to give the same numbers" if proof and proof[0] == "PROVEN" else "same tokens. Not proven bit by bit" + (f": {proof[1]}" if proof else ", ab.py run strict does that"))
    if word == "OPEN":
        return "MEASURE AGAIN", ("the control did not have all optional copies in memory" if "the control does not have all optional copies" in why else
                                 "the machine was disturbed during the run" if why.startswith("disturbed") else f"{better}, but a quality check is missing" if d.get("untested") and moved else
                                 "the machine varied too much, --blocks 2 tells more" if "cannot tell" in why or "perhaps worse" in why else why)
    return {"MIXED": ("YOUR DECISION", f"{better} in some cases, {worse} in others"), "NO GAIN": ("LEAVE OFF", "no gain"), "HURTS": ("LEAVE OFF", worse),
            "PASSED": ("MEASURE AGAIN", "its checks passed, its speed was not measured"), "SAME": ("KEEP ON", "as fast as before, as it should be"), "MOVED": ("MEASURE AGAIN", why),
            "NEEDED": ("KEEP ON", "the full set is slower without it"), "NO EFFECT": ("LEAVE OFF", "makes no difference in the full set"), "DROP": ("LEAVE OFF", "the full set is faster without it")
            }.get(word, ("MEASURE AGAIN", why))


# ----------------------------------------------------------------------------------------------------------------------
# Rows
# ----------------------------------------------------------------------------------------------------------------------
class Folders:
    """Whatever the folders hold, and what is wrong with the others."""
    def __init__(self, paths: list):
        self.runs, self.strict, self.stops, self.notes = [], [], [], []
        for p in paths:
            try:
                if os.path.exists(os.path.join(p, "stop.json")):
                    with open(os.path.join(p, "run.json"), encoding="utf-8") as f, open(os.path.join(p, "stop.json"), encoding="utf-8") as g:
                        self.stops.append((json.load(f), json.load(g), p))
                    continue
                r = report.Result(p)
                _ = r.run["started"], r.run["engine"]
                if not r.run["arms"]:
                    self.notes.append(f"{p}: one visit without a comparison, no row")
                else:
                    (self.strict if r.run.get("strict") else self.runs).append(r)
            except (report.ReportError, OSError, ValueError, KeyError) as e:
                self.notes.append(f"{p}: left out, {e}")
        for x in (self.runs, self.strict):
            x.sort(key=lambda r: r.run["started"])

    @property
    def every(self) -> list:
        return self.runs + self.strict

    def fake(self) -> bool:
        return any(v.get("device") == "FAKE" for r in self.every for v in r.visits.values()) or any(d.get("device") == "FAKE" for _, d, _ in self.stops)

    def proof(self, own: dict, base: dict, engine: str) -> tuple | None:
        """(word, reason) of the strict runs for `own` switched on top of `base` in this engine. A run that was cut short hides no earlier result."""
        words, found = lambda env: " ".join(f"{k}={v}" for k, v in env.items()), []
        for r in reversed(self.strict):
            for a, d in r.run["arms"].items():
                if not own.items() <= d["env"].items():             # what its control had on too is not judged by it
                    continue
                word, why = r.decision(a)
                more = {k: v for k, v in d["env"].items() if k not in own}
                other = {k: v for k, v in {**d["base_env"], **base}.items() if (k in base) != (k in d["base_env"]) or d["base_env"][k] != base[k]}
                if word == "PROVEN":
                    why = ", ".join([f"together with {words(more)}"] * bool(more) + [f"on top of {words(d['base_env']) or 'nothing else'}"] * bool(other))
                elif word == "DIFFERENT" and more:
                    word, why = "NOT COMPARED", f"other bits together with {words(more)}, which of them does it is not known"
                if r.run["engine"] != engine and word != "NOT COMPARED":
                    word, why = "NOT COMPARED", f"{word} only in another build of the engine ({r.run['engine']})"
                found.append((word == "NOT COMPARED", bool(more), bool(other), len(found), word, why))
        if found and not (best := min(found))[0]:
            return best[4:]
        if len(own) > 1 and all((p := self.proof({k: v}, base, engine)) and p[0] == "PROVEN" for k, v in own.items()):
            return "NOT COMPARED", "each knob on its own is PROVEN, together they did not run"
        return min(found)[4:] if found else None


ORDER = ("KEEP", "NEEDED", "MIXED", "PASSED", "OPEN", "NO GAIN", "NO EFFECT", "HURTS", "DROP", "FAILED")


def rows(f: Folders, matrices: list) -> list:
    text, out, groups = plain(), [], {}
    for r in f.runs:
        for a, d in r.run["arms"].items():
            groups.setdefault((bool(r.run.get("ablation")), tuple(sorted(d["env"])), tuple(sorted(d["base_env"].items()))), []).append((r, a, d))
    words = lambda env: " ".join(f"{k}={v}" for k, v in env.items())

    def what(d):
        if len(d["env"]) > 2 or {"AF_PROFILE", "AF_ENGINE"} & set(d["env"]):
            return (d.get("about") or "several knobs at once")[:1].upper() + (d.get("about") or "several knobs at once")[1:] + "."
        return " ".join(dict.fromkeys(text.get(k, "") for k in d["env"])).strip() or d.get("about", "")

    singles = {}
    for (ablation, names, base), found in groups.items():
        latest: dict = {}
        for r, a, d in found:               # the newer run counts, if it measured anything
            old = latest.get(words(d["env"]))
            if old is None or r.decision(a) != ("OPEN", "not measured yet"):
                latest[words(d["env"])] = (r, a, d)
        got = [(*x, *speed(x[0], x[1], ablation)) for x in latest.values()]
        got.sort(key=lambda x: (ORDER.index(w) if (w := x[0].decision(x[1])[0]) in ORDER else 4, -max(x[4], default=0)))
        r, a, d, lines, moved = got[0]
        word, why = r.decision(a)
        proof = f.proof(d["env"], d["base_env"], r.run["engine"]) if d["same_bits"] and not ablation else None
        mem, low = memory(r, a)
        tips = advice(word, why, d, proof, low, moved)
        good = quality(r, a)
        if proof:
            good.insert(0, bits(proof))
        others = [f"{words(x[2]['env'])} {WORDS.get(w := x[0].decision(x[1])[0], w)}" + (f" ({max(x[4], key=abs):+.1f}%)" if x[4] else "") for x in got[1:]]
        row = {"knob": ("without " + ", ".join(names) if ablation else words(d["env"])), "on": words(d["base_env"]), "others": others, "what": what(d), "answers": answers(d),
               "speed": lines or ["not measured, a check failed first" if word == "FAILED" else "not measured yet"], "quality": good or [("open", "not tested")], "memory": mem, "copies": copies(r, a), "advice": tips[0], "why": tips[1], "gain": max(moved, default=0.0),
               "whole": bool({"AF_PROFILE", "AF_ENGINE"} & set(d["env"])), "names": set(names), "ablation": ablation}
        if not ablation:
            singles.setdefault(names, row)
        elif names in singles:
            singles[names]["speed"].append(f"inside the full set {WORDS.get(word, word)}: " + (", ".join(lines) or "not measured yet"))
            continue
        out.append(row)

    seen = set().union(*(r["names"] for r in out)) if out else set()
    for r in reversed(f.strict):                # knobs that only a strict run has seen
        for a, d in r.run["arms"].items():
            if set(d["env"]) <= seen:
                continue
            seen |= set(d["env"])
            word, why = proof = f.proof(d["env"], d["base_env"], r.run["engine"])
            out.append({"knob": words(d["env"]), "on": words(d["base_env"]), "others": [], "what": what(d), "answers": answers(d), "speed": ["not measured yet"], "quality": [bits(proof)],
                        "memory": "", "advice": "DO NOT USE" if word == "DIFFERENT" else "NOT MEASURED YET", "why": "it must not change any bit, but it does" if word == "DIFFERENT" else "",
                        "gain": 0.0, "whole": False, "names": set(d["env"]), "ablation": False})
    for run, d, _ in f.stops:
        word, why = d.get("result") or ("OPEN", "the check did not get to its end")
        seen.add("AF_SESSION_DISK")
        s = d["steps"]
        full, again = s.get("fill"), s.get("again")
        out.append({"knob": "AF_SESSION_DISK=1", "on": "", "others": [], "what": text["AF_SESSION_DISK"], "answers": "no (SAME_BITS)",
                    "speed": [f"after a restart the first word for a prompt of {full['prompt_tokens'] // full['asked']:,} tokens comes after {again['ttft_ms'] / 1000:.1f} s instead of {full['ttft_ms'] / 1000:.1f} s"]
                    if full and again else ["not measured yet"],
                    "quality": [({"PASSED": "ok", "OPEN": "open"}.get(word, "bad"), f"stop check {word}: {why}")] + (
                        [("ok", f"a stop with a full pool takes {s['stop']['seconds']:.0f} s")] if "stop" in s else []),
                    "memory": "", "advice": {"PASSED": "YOUR DECISION", "OPEN": "MEASURE AGAIN"}.get(word, "DO NOT USE"),
                    "why": "conversations stay on disk, with what users wrote" if word == "PASSED" else why, "gain": 0.0, "whole": False, "names": {"AF_SESSION_DISK"}, "ablation": False})
    for name, m in matrices:                    # and what no run has seen
        for a in m.arms:
            if set(a.env) - seen and not {"AF_PROFILE", "AF_ENGINE"} & set(a.env):
                seen |= set(a.env)
                d = {"env": a.env, "about": a.about, "same_bits": a.same_bits, "classes": a.classes, "changes": a.changes}
                out.append({"knob": " ".join(a.env), "on": words(a.base_env), "others": [], "what": what(d), "answers": answers(d), "speed": ["not measured yet"], "quality": [("open", "not tested")],
                            "memory": "", "advice": "NOT MEASURED YET", "why": f"ab.py run {name}", "gain": 0.0, "whole": False, "names": set(a.env), "ablation": False})
    return sorted(out, key=lambda r: (r["whole"], SECTIONS.index(r["advice"]), -r["gain"]))


def later(registry: dict) -> list:
    """The shipped matrices that measure one knob at a time."""
    out = []
    for p in sorted(glob.glob(os.path.join(HERE, "matrix", "*.json"))):
        m = mx.load(os.path.basename(p)[:-5], registry)
        if not m.strict and not m.covers and not any({"AF_PROFILE", "AF_ENGINE"} & set(a.env) for a in m.arms):
            out.append((m.name, m))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------------------------------------------------
FAKE = "FAKE ENGINE. These numbers are made up and only show what the page looks like."


def cells(r: dict) -> list:
    """The seven cells as lists of lines"""
    knob = [r["knob"]] + ([f"on top of {r['on']}"] if r["on"] else []) + [f"also tried: {x}" for x in r["others"]]
    return [knob, [r["what"]], [r["answers"]], r["speed"], [t for _, t in r["quality"]], [x for x in (r["memory"], r.get("copies")) if x], [r["advice"]] + ([r["why"]] if r["why"] else [])]


def head(f: Folders, rs: list) -> list:
    n = [r["advice"] for r in rs if not r["whole"]]
    return ["Every knob is a decision of its own. Nothing on this page is switched on by itself.",
            ", ".join(f"{n.count(s)} {s.lower()}" for s in SECTIONS if s in n) or "no result yet"]


def foot(f: Folders) -> list:
    line = lambda run, device, folder: (f"{run['matrix']}: preset {run['profile']}{''.join(f' {k}={v}' for k, v in run['env'].items())}, engine {run['engine']}, "
                                        f"{run['started'][:16].replace('T', ' ')}, {device or 'device not recorded'}, folder {os.path.basename(os.path.normpath(folder))}")
    out = [line(r.run, ", ".join(sorted({v["device"] for v in r.visits.values() if v.get("device")})), r.folder) for r in f.every]
    return out + [line(run, d.get("device"), folder) for run, d, folder in f.stops] + f.notes


def page(f: Folders, rs: list, width=None) -> str:
    """For a terminal"""
    total = max(130, min(width or shutil.get_terminal_size((176, 40)).columns, 220))
    share = (25, 27, 17, 29, 33, 13, 22)
    w = [max(12, (total - 12) * s // sum(share)) for s in share]

    def line(cols):
        got = [[y for x in c for y in (textwrap.wrap(x, n, subsequent_indent=" ", break_on_hyphens=False) or [""])] for c, n in zip(cols, w)]
        return "\n".join("  ".join((c[i] if i < len(c) else "").ljust(n) for c, n in zip(got, w)).rstrip() for i in range(max(map(len, got))))
    out = ([FAKE, ""] if f.fake() else []) + head(f, rs) + ["", line([[h] for h in HEAD]), "  ".join("-" * n for n in w)]
    whole = False
    for r in rs:
        if r["whole"] and not whole:
            whole = True
            out += ["Whole sets", ""]
        out += [line(cells(r)), ""]
    return "\n".join(out + ["measured with"] + [f"  {x}" for x in foot(f)])


CSS = """
:root{color-scheme:light dark;--bg:#fff;--fg:#1d2127;--dim:#5b6470;--line:#d9dde3;--head:#f4f5f7;--ok:#0f6b3f;--okb:#e3f4ea;--ask:#7a4b00;--askb:#fdf0d5;--no:#a3221c;--nob:#fbe6e4;--off:#48505b;--offb:#eceef1}
@media(prefers-color-scheme:dark){:root{--bg:#15181c;--fg:#e6e9ed;--dim:#9aa4b0;--line:#30363d;--head:#1d2126;--ok:#7bd6a3;--okb:#17372a;--ask:#f0c674;--askb:#3b2f14;--no:#f4a19b;--nob:#43201e;--off:#b9c1cb;--offb:#2a2f36}}
body{margin:0;padding:24px;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
h1{font-size:20px;margin:0 0 4px}p{margin:0 0 6px;color:var(--dim);max-width:80ch}
.fake{background:var(--nob);color:var(--no);font-weight:600;padding:10px 14px;border-radius:6px;margin:0 0 16px;max-width:none}
.box{overflow-x:auto;margin:16px 0;border:1px solid var(--line);border-radius:6px}
table{border-collapse:collapse;width:100%;min-width:1180px}
th,td{text-align:left;vertical-align:top;padding:10px 12px;border-bottom:1px solid var(--line)}
tr:last-child td{border-bottom:0}th{background:var(--head);font-size:12px;color:var(--dim);font-weight:600}
td:nth-child(1){min-width:170px}td:nth-child(2){min-width:180px}td:nth-child(4),td:nth-child(5){min-width:210px}td:nth-child(7){min-width:170px}
code{font:12.5px/1.4 ui-monospace,Menlo,monospace;overflow-wrap:anywhere}
.dim{color:var(--dim);font-size:12.5px}div+div{margin-top:3px}.bad{color:var(--no);font-weight:600}.open{color:var(--ask)}
.tag{display:inline-block;padding:2px 8px;border-radius:10px;font-size:12px;font-weight:600;white-space:nowrap}
.g{color:var(--ok);background:var(--okb)}.y{color:var(--ask);background:var(--askb)}.r{color:var(--no);background:var(--nob)}.n{color:var(--off);background:var(--offb)}
ul{color:var(--dim);font-size:12.5px;padding-left:18px;overflow-wrap:anywhere}
"""
TAG = {"YOUR DECISION": "y", "TURN ON": "g", "KEEP ON": "g", "DO NOT USE": "r"}


def web(f: Folders, rs: list) -> str:
    """The same as a page that needs nothing from outside"""
    e = html.escape
    div = lambda lines, cls="": "".join(f"<div{f' class={cls}' if cls else ''}>{e(x)}</div>" for x in lines)

    def row(r):
        c = cells(r)
        return ("<tr><td>" + f"<div><code>{e(c[0][0])}</code></div>" + div(c[0][1:], "dim") + f"</td><td>{div(c[1])}</td><td>{div(c[2])}</td><td>{div(c[3])}</td><td>"
                + "".join(f"<div{'' if k == 'ok' else f' class={k}'}>{e(t)}</div>" for k, t in r["quality"]) + f"</td><td>{div(c[5])}</td>"
                f"<td><div><span class=\"tag {TAG.get(r['advice'], 'n')}\">{e(r['advice'].capitalize())}</span></div>{div(c[6][1:])}</td></tr>")
    table = lambda some: "<div class=box><table><thead><tr>" + "".join(f"<th>{e(h.capitalize())}</th>" for h in HEAD) + "</tr></thead><tbody>" + "\n".join(map(row, some)) + "</tbody></table></div>"
    single, whole = [r for r in rs if not r["whole"]], [r for r in rs if r["whole"]]
    return (f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content=\"width=device-width\"><title>ArcFlash knobs</title><style>{CSS}</style><body>"
            + (f"<p class=fake>{e(FAKE)}</p>" if f.fake() else "") + "<h1>ArcFlash, one row per knob</h1>" + "".join(f"<p>{e(x)}</p>" for x in head(f, rs))
            + (table(single) if single else "") + ("<h1>Whole sets</h1>" + table(whole) if whole else "")
            + "<p>Measured with</p><ul>" + "".join(f"<li>{e(x)}</li>" for x in foot(f)) + "</ul></body></html>\n")
