"""Turns the records of a run into tables and decisions. Reads only."""
from __future__ import annotations

import glob
import json
import math
import os

import stats
import suites

BASE = "base"
SCORE_LIMIT = 0.002         # nats per token, for arms that may change numerics
REPLY_LIMIT = 0.02          # nats per token of replies written at a temperature. They are other replies in every run, so this is coarse
AGREE_LIMIT = 1.0           # percent of the tokens, for the same arms. Both limits are first guesses until there are runs on hardware
MEMORY_STEP = 0.1           # GiB that count as a change
# The optional copies of matrices that a rank makes when it has room for all of them: BF16 matrices, INT8 matrices and their GiB, the u8 table of the LM head.
# Seen in every start of the real pair with enough memory. The engine stops at 1,200 MiB of INT8. Their number alone says too little: with less room
# small matrices take the place of large ones, and a start with 47 of 0.91 GiB was seen, too.
COPIES = {"bet1a_n": 2, "optc_n": 47, "optc_gib": 1.17, "pca_u8": True}
COPY_SWITCHES = {"NC_PREFILL_BF16_SHADOW": ("bet1a_n",), "NC_FITQ2_OPTC_SHADOW": ("optc_n", "optc_gib"), "NC_FITQ2_PCA_U8_SHADOW": ("pca_u8",)}      # 0 turns them off
ABLATION = {"KEEP": "DROP", "NO GAIN": "NO EFFECT", "HURTS": "NEEDED"}


class ReportError(Exception):
    pass


def mid(rec) -> float:
    return (rec["t0"] + rec["t1"]) / 2


def copies(rec: dict) -> list:
    """The optional copies of rank 0 and rank 1 in the order of COPIES. None if the log of that rank was not read"""
    boot = [(rec.get("boot") or {}).get(r) or {} for r in ("rank0", "rank1")]
    return [[f.get(k) or 0 for k in COPIES] if "pca_u8" in f else None for f in boot]


def all_copies(plan: dict) -> list:
    """What copies() gives for a rank with room for every copy that the settings of its start leave on"""
    passed = plan.get("passthrough", {})
    off = {k for n, ks in COPY_SWITCHES.items() if passed.get(n, {}).get("value") in ("0", "off") for k in ks}
    return [0 if k in off else v for k, v in COPIES.items()]


def copies_text(have: list) -> str:
    one = lambda c: "unknown" if c is None else f"{c[0]}+{c[1]}+{int(c[3])} ({c[2]:.2f} GiB)"
    return f"{one(have[0])} on both ranks" if have[0] == have[1] else f"{one(have[0])} on rank 0 and {one(have[1])} on rank 1"


def counts(rec: dict) -> dict:
    """{(case, metric): the values that count, one per repetition}. Kept in the record because every table asks for them many times"""
    if "_medians" not in rec:
        got, reps = {}, {}
        for r in rec["runs"]:
            reps[r["case"]] = reps.get(r["case"], 0) + 1
            left = suites.COMMON_RATE if r["case"].startswith("decode/") and r["metrics"] and suites.apart(r) else ()
            for k, v in r["metrics"].items():
                if k not in left and math.isfinite(v):
                    got.setdefault((r["case"], k), []).append(v)
        rec["_values"] = got
        rec["_medians"] = {k: stats.median(v) for k, v in got.items() if len(v) == reps[k[0]]}
    return rec["_values"]


def medians(rec: dict) -> dict:
    """{(case, metric): median over the repetitions}. Only what every repetition has: a number from the good ones alone would hide the others"""
    counts(rec)
    return rec["_medians"]


def ran(recs: list, case: str) -> list:
    """The visits that have this case"""
    return [r for r in recs if any(x["case"] == case for x in r["runs"])]


def usable(recs: list, case: str, metric: str) -> int:
    """The repetitions whose number counts"""
    return sum(len(counts(r).get((case, metric), [])) for r in recs)


def absent(recs: list, case: str, metric: str, sides=()) -> str:
    """Why these visits have no number of this kind that can be used, or nothing. sides: those of the control and those of the arm, to say which of them lack it"""
    each = lambda count: f": {count(sides[0])} of the control, {count(sides[1])} of the arm" if sides else ""
    if len(have := ran(recs, case)) < len(recs):
        return f"the case ran only in {len(have)} of {len(recs)} visits" + each(lambda some: len(ran(some, case)))
    k, n = usable(recs, case, metric), sum(x["case"] == case for r in recs for x in r["runs"])
    if k == n:
        return ""
    good = f"only in {k} of {n} repetitions" + each(lambda some: usable(some, case, metric)) if k else ""
    if case.startswith("decode/") and metric in suites.COMMON_RATE:
        return f"all clients wrote together for long enough {good or 'in no repetition'}"
    return f"recorded {good}" if good else "not recorded"


def label(case: str, metric: str) -> str:
    """The name of a number. The metric is left out where a verdict has only one"""
    return case if len(suites.MAIN[case.split("/")[0]]) == 1 else f"{case} {metric}"


def named(lost: dict) -> str:
    """{(case, metric): why} in words, one entry per reason"""
    out: dict = {}
    for k, why in lost.items():
        out.setdefault(why, []).append(label(*k))
    return "; ".join(f"{', '.join(v)} ({why})" for why, v in out.items())


def main_metrics(recs: list) -> list:
    """[(case, metric)] of the numbers that make a verdict, for every case that any of these visits ran"""
    return [(c, m) for c in dict.fromkeys(r["case"] for rec in recs for r in rec["runs"]) for m, _ in suites.MAIN.get(c.split("/")[0], [])]


def talk(r: dict) -> str:
    """One entry of crosstalk or paused in words."""
    if "skipped" in r:
        return f"not run, the engine said: {r['skipped']}"
    if "shift" in r:
        same = "the same reply" if r["differs_at"] is None else f"another reply from token {r['differs_at']} on (not proven either way)"
        return (f"read with pauses {r['shift']:+.6f} nats per token over {r['rows']} tokens (undisturbed {r['mean_nll']:.4f}), largest {r['worst']:.3f}, top token differs in "
                f"{100 * r['top_changed']:.2f}%, {same}. Short requests answered meanwhile: {r['during'][0]} and {r['during'][1]} of {r['of']}")
    if "unread" not in r:
        return f"{r['right']} of {r['asked']} prompts get their own code word when sent alone"
    out = [f"{r['right']} of {r['asked']} replies have their own code word"]
    if r["wrong"]:
        out.append(f"{len(r['wrong'])} WRONG, prompts were mixed")
    if r["other"]:
        out.append(f"{len(r['other'])} of the right ones have other tokens than alone (not proven either way)")
    if r["unread"]:
        out.append(f"{r['unread']} not judged, wrong alone too")
    if r.get("stored"):
        out.append(f"{r['stored']} show nothing, their prompt was stored and not read again")
    if r["left"]:
        out.append(f"{r['left']} clients left halfway")
    return ", ".join(out)


def mixed(r: dict) -> str:
    w = r["wrong"][0]
    who = f"the word of request {w['whose']}" if w["whose"] else f"{w['got']!r}"
    return (f"{r['case']}: PROMPTS MIXED, {len(r['wrong'])} of {r.get('asked', 2 * r.get('of', 0))} replies have a wrong code word. The first: burst {w['burst']}, request {w['request']} "
            f"({w['tokens']} tokens) should say {w['want']} and has {who}")


class Result:
    def __init__(self, folder: str):
        self.folder = folder
        try:
            with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
                self.run = json.load(f)
            with open(os.path.join(folder, "state.json"), encoding="utf-8") as f:
                self.state = json.load(f)
        except (OSError, ValueError) as e:
            raise ReportError(f"{folder} holds no result: {e}") from None
        self.visits, self._scores = {}, {}
        for p in sorted(glob.glob(os.path.join(folder, "visit-*.json"))):
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
            self.visits[r["id"]] = r

    # ---- checks ----
    def checks_of(self, arm: str) -> tuple[list, list]:
        """(valid check records of the arm, those of its control)"""
        good = [r for r in self.visits.values() if r["kind"] == "check" and "failed" not in r and not r["problems"]]
        mine = [r for r in good if r["arm"] == arm]
        return mine, [r for r in good if r["arm"] == BASE and mine and r["group"] == mine[-1]["group"]]

    def scores(self, run: dict) -> dict:
        if run["file"] not in self._scores:
            with open(os.path.join(self.folder, run["file"]), encoding="utf-8") as f:
                self._scores[run["file"]] = json.load(f)
        return self._scores[run["file"]]

    def exact(self, arm: str) -> dict | None:
        """{"equal": n, "stable": n, "unstable": [...], "different": [(case, first differing token)]}"""
        mine, control = self.checks_of(arm)
        if not mine or not any(r["suite"] == "exact" for r in mine[-1]["runs"]):
            return None
        out = {"equal": 0, "stable": 0, "unstable": [], "different": []}
        for run in mine[-1]["runs"]:
            if run["suite"] != "exact":
                continue
            ref = [r for c in control for r in c["runs"] if r["case"] == run["case"]]
            if any(r["prompt_sha256"] != ref[0]["prompt_sha256"] for r in ref) and run["case"] != "exact/turns":
                raise ReportError(f"{run['case']}: the controls did not get the same prompt")
            if not stats.stable([tuple(r["token_sha256"]) for r in ref]):
                out["unstable"].append(run["case"])
                continue
            out["stable"] += 1
            if run["token_sha256"] == ref[0]["token_sha256"]:
                out["equal"] += 1
            else:
                k = next(i for i, (x, y) in enumerate(zip(run["tokens"], ref[0]["tokens"])) if x != y)
                out["different"].append((run["case"], stats.first_difference(run["tokens"][k], ref[0]["tokens"][k])))
        return out

    def needles(self, arm: str) -> list:
        """[(case, found, fewest the control found, of)]"""
        mine, control = self.checks_of(arm)
        out = []
        for run in (mine[-1]["runs"] if mine else []):
            if "found" in run:
                out.append((run["case"], run["found"], min([r["found"] for c in control for r in c["runs"] if r["case"] == run["case"]] or [run["of"]]), run["of"]))
        return out

    def score(self, arm: str) -> list:
        """One entry per case, worst first"""
        mine, control = self.checks_of(arm)
        out = []
        for run in (mine[-1]["runs"] if mine else []):
            ref = [r for c in control for r in c["runs"] if r["case"] == run["case"]]
            if run["suite"] != "score" or not ref:
                continue
            a, b = self.scores(run), self.scores(ref[0])
            d = [x - y for x, y in zip(a["nll"], b["nll"])]
            noise = max(abs(r["mean_nll"] - ref[0]["mean_nll"]) for r in ref)
            out.append({"case": run["case"], "mean": sum(d) / len(d), "worst": max(map(abs, d)), "top_changed": sum(x != y for x, y in zip(a["top"], b["top"])) / len(d),
                        "control": ref[0]["mean_nll"], "noise": noise, "tokens": len(d)})
        return sorted(out, key=lambda s: -s["mean"])

    def agree(self, arm: str) -> list:
        """[(case, percent of the reply that is the first choice of the prefill path, that of all controls, allowed difference)]
        Few tokens allow more: three standard deviations of the difference of two such counts."""
        mine, control = self.checks_of(arm)
        out = []
        for run in (mine[-1]["runs"] if mine else []):
            ref = [r for c in control for r in c["runs"] if r["case"] == run["case"]]
            if "first_choice" in run and ref:
                k, n = sum(r["first_choice"] for r in ref), sum(r["rows"] for r in ref)
                p = (k + 1) / (n + 2)
                out.append((run["case"], 100 * run["first_choice"] / run["rows"], 100 * k / n, max(AGREE_LIMIT, 300 * (p * (1 - p) * (1 / n + 1 / run["rows"])) ** 0.5)))
        return out

    def sampled(self, arm: str) -> list:
        """[(entry, nats per token of the controls' replies, allowed difference, tokens that cannot be: allowed count)]
        Allowed are three standard deviations, from the spread of the replies and of such counts."""
        mine, control = self.checks_of(arm)
        out = []
        for run in (mine[-1]["runs"] if mine else []):
            ref = [r for c in control for r in c["runs"] if r["case"] == run["case"]]
            if "reply_nll" not in run or not ref:
                continue
            both = [run["reply_nll"], [x for r in ref for x in r["reply_nll"]]]
            var = sum(sum((x - sum(v) / len(v)) ** 2 for x in v) / max(1, len(v) - 1) / len(v) for v in both)
            expected = sum(r["impossible"] for r in ref) / sum(r["rows"] for r in ref) * run["rows"]
            out.append((run, sum(both[1]) / len(both[1]), max(REPLY_LIMIT, 3 * var ** 0.5), expected + 3 * (expected + 1) ** 0.5))
        return out

    def talks(self, arm: str) -> list:
        """[(entry of crosstalk or paused, those of its controls)]"""
        mine, control = self.checks_of(arm)
        return [(run, [r for c in control for r in c["runs"] if r["case"] == run["case"]]) for run in (mine[-1]["runs"] if mine else []) if run["suite"] in ("crosstalk", "paused")]

    def unclear(self, arm: str) -> str:
        """Why crosstalk or paused ran and shows nothing."""
        for run, _ in self.talks(arm):
            if run["case"].startswith("crosstalk/alone") and "skipped" not in run and 2 * run["right"] < run["asked"]:
                return f"crosstalk shows nothing, only {run['right']} of {run['asked']} prompts{' with a picture' if run['case'].endswith('+image') else ''} get their own code word even when sent alone"
            if 2 * (n := run.get("unread", 0) + run.get("stored", 0)) > run.get("asked", 0):
                return f"{run['case']} shows nothing, {n} of {run['asked']} replies cannot be judged"
            if "during" in run and not all(run["during"]) and any("paused" in suites.QUALITY_OF.get(c.split("=")[0], ()) for c in self.run["arms"][arm]["changes"]):
                return f"{run['case']} shows nothing, no short request was answered while the prompt was being read"
        return ""

    @staticmethod
    def pause_limit(control: list) -> float:
        """Nats per token that pauses may cost in paused: twice what they cost the control, where that is more than the limit of score"""
        return max([SCORE_LIMIT, *(2 * abs(r["shift"]) for r in control if "shift" in r)])

    def cured(self, arm: str) -> str:
        """The defect of the control that this arm does not have."""
        bad = [r for _, ref in self.talks(arm) for r in ref if r.get("wrong")]
        return f". The control mixes prompts, this arm does not: {len(bad[0]['wrong'])} of {bad[0].get('asked', 2 * bad[0].get('of', 0))} replies in {bad[0]['case']}" if bad else ""

    def check_failure(self, arm: str) -> str:
        same = self.run["arms"][arm]["same_bits"]
        for run, ref in self.talks(arm):
            if run.get("wrong"):
                return mixed(run) + (". The control does it too" if any(r.get("wrong") for r in ref) else "")
            if "skipped" in run and any("skipped" not in r for r in ref):
                return f"{run['case']}: refused, but not by the control: {run['skipped']}"
        x = self.exact(arm)
        if same and x and x["different"]:
            case, at = x["different"][0]
            return f"{case} gives other tokens than the control from token {at} on ({len(x['different'])} of {x['stable']} cases differ), this knob must not change any"
        for case, found, control, of in self.needles(arm):
            if found < control:
                return f"{case}: found {found} of {of} codes, the control {control}"
        for s in self.score(arm):
            if abs(s["mean"]) > max(1e-6 if same and "@" not in s["case"] else SCORE_LIMIT, 2 * s["noise"]):
                return f"{s['case']}: the text got {s['mean']:+.5f} nats per token {'less' if s['mean'] > 0 else 'more'} likely, allowed is {0 if same else SCORE_LIMIT}"
        for case, mine, control, limit in self.agree(arm):
            if mine < control - limit:
                return f"{case}: {mine:.2f}% of the reply is the first choice of the prefill path, the control has {control:.2f}%, allowed are {limit:.1f} points less"
        for run, control, limit, count in self.sampled(arm):
            if run["impossible"] > count:
                return f"{run['case']}: {run['impossible']} of {run['rows']} tokens are so unlikely that sampling cannot give them, the control would have at most {count:.0f}"
            if (more := sum(run["reply_nll"]) / len(run["reply_nll"]) - control) > limit:
                return f"{run['case']}: the replies are {more:.3f} nats per token less likely than those of the control, allowed is {limit:.3f}"
        for run, ref in self.talks(arm):
            if "shift" in run and abs(run["shift"]) > (limit := self.pause_limit(ref)):
                return f"{run['case']}: read with pauses the text got {run['shift']:+.5f} nats per token {'less' if run['shift'] > 0 else 'more'} likely than undisturbed, allowed is {limit:.3g}"
        return ""

    # ---- strict: bit by bit ----
    @staticmethod
    def crowded(case: str) -> bool:
        """Requests that run together. Which of them share a step depends on when they arrive, so equal settings do not have to give equal bits. Other tokens
        there say nothing about a knob, and the same tokens prove nothing."""
        return case == "exact/eight" or "@" in case or case.startswith("crosstalk/") and not case.startswith("crosstalk/alone")

    def change(self, x: dict, y: dict) -> str:
        """The first number of a case that differs between two records, or nothing"""
        if x["suite"] == "score":
            a, b = self.scores(x), self.scores(y)
            for key, what in (("nll", "likelihood"), ("top", "first choice")):
                if d := [i for i, (p, q) in enumerate(zip(a[key], b[key])) if p != q]:
                    return f"{x['case']}: the {what} of token {d[0] + 1} is {a[key][d[0]]!r} instead of {b[key][d[0]]!r}, {len(d)} of {len(a[key])} differ"
            return ""
        for i, (p, q) in enumerate(zip(x["tokens"], y["tokens"])):
            if p != q:
                return f"{x['case']}{f', reply {i + 1}' if len(x['tokens']) > 1 else ''}: other tokens from number {stats.first_difference(p, q)} on"
        return ""

    def against(self, group: str, visit: int) -> dict:
        """{"same": [cases], "changed": ["what"], "crowded": {case: (replies with the tokens of the control, replies)}, "rounded": [scores with too few digits]}"""
        control = {r["case"]: r for r in self.visits[self.state["strict"]["controls"][group][0]]["runs"]}
        out: dict = {"same": [], "changed": [], "crowded": {}, "rounded": []}
        for x in self.visits[visit]["runs"]:
            a = control[x["case"]]
            if x.get("wrong"):
                out["changed"].append(mixed(x))
            elif ("skipped" in x) != ("skipped" in a):
                out["changed"].append(f"{x['case']}: " + (f"refused, but not with the knob off: {x['skipped']}" if "skipped" in x else f"runs, but not with the knob off: {a['skipped']}"))
            elif "skipped" in x:
                continue
            elif self.crowded(x["case"]):
                out["crowded"][x["case"]] = (sum(p == q for p, q in zip(x["tokens"], a["tokens"])), len(x["tokens"])) if "tokens" in x else (0, 0)
            elif why := self.change(x, a):
                out["changed"].append(why)
            else:
                out["rounded" if x["suite"] == "score" and x.get("digits", 6) < 9 else "same"].append(x["case"])
        return out

    def off_off(self, group: str) -> str:
        """Why the two controls of a group do not agree, or nothing"""
        ids = self.state["strict"]["controls"].get(group, [])
        return next(iter(self.against(group, ids[0])["changed"] + self.against(group, ids[1])["changed"]), "") if len(ids) > 1 else ""

    def unsteady(self, v: dict) -> str:
        """What the control gave differently when it ran again beside this visit, or nothing"""
        return next(iter(self.against(v["group"], v["again"])["changed"]), "") if v.get("again") else ""

    def bits(self, v: dict) -> tuple[str, str]:
        """(same, changed or broken, the first difference) of one visit of a strict run"""
        if v["visit"] is None:
            return "broken", f"the engine was lost twice: {v['lost']}"
        rec = self.visits[v["visit"]]
        if bad := rec["problems"] + rec["disturbed"]:
            return "broken", bad[0]
        changed = self.against(v["group"], v["visit"])["changed"]
        return ("changed", changed[0]) if changed else ("same", "")

    def proof(self, arm: str) -> tuple[str, str]:
        """(PROVEN, DIFFERENT or NOT COMPARED, reason)"""
        no, d, s = "NOT COMPARED", self.run["arms"][arm], self.state.get("strict")
        if d.get("missing"):
            return no, f"this engine has no {', '.join(d['missing'])}"
        if s and (why := s["stop"] or self.off_off(d["group"])):
            return no, f"the control does not repeat itself, {why}"
        mine = sorted((v for v in s["visits"] if arm in v["arms"]), key=lambda v: len(v["arms"])) if s else []
        if not mine:
            return no, "not run yet"
        v = mine[0]
        more = [x for x in v["arms"] if x != arm]
        what, why = self.bits(v)
        if what == "changed" and (other := next(filter(None, map(self.unsteady, mine)), "")):
            return no, f"the control gave other bits too when it ran again, {other}"
        if what != "same" and more:
            return no, f"one start together with {', '.join(more)} was not taken apart yet: {why}"
        if what == "broken":
            return no, why
        if what == "changed":
            return "DIFFERENT", why
        small = lambda x: min((u for u in s["visits"] if x in u["arms"]), key=lambda u: len(u["arms"]))
        for u in mine[1:]:
            if self.bits(u)[0] != "same" and all(self.bits(small(x))[0] == "same" for x in u["arms"]):
                return "DIFFERENT", f"only together with {', '.join(x for x in u['arms'] if x != arm)}: {self.bits(u)[1]}"
        got = self.against(v["group"], v["visit"])
        acts = lambda cases: [c for c in cases if suites.matches(c, d["touches"])]
        if not acts(got["same"]):
            if left := acts(got["rounded"]):
                return no, f"it acts in {', '.join(left)}, where the engine prints rounded numbers"
            if left := acts(got["crowded"]):
                k, n = (sum(got["crowded"][c][i] for c in left) for i in (0, 1))
                return no, f"it acts only where requests run together, and there not even equal settings have to give equal bits. {k} of {n} replies had the control's tokens, no prompts were mixed"
            return no, "no case ran in which it acts"
        return "PROVEN", (f"{len(got['same'])} case{'s' * (len(got['same']) != 1)} equal" + (f", in one start with {', '.join(more)}" if more else "") +
                          (f". Rounded numbers in {', '.join(got['rounded'])}" if got["rounded"] else ""))

    # ---- speed ----
    def blocks_of(self, arms) -> list:
        """[(control before, arm visits, control after)] as records"""
        return [(self.visits[b["before"]], [self.visits[i] for i in b["arms"]], self.visits[b["after"]]) for b in self.state["blocks"] if b["arm"] in arms and b["before"]]

    @staticmethod
    def points(use: list, case: str, metric: str, better: str) -> list | None:
        """The blocks as numbers for stats.combine. None when a visit has no value for it or a control has 0. An arm that falls to 0 is infinitely worse"""
        def pt(r, control=True):
            v = medians(r).get((case, metric))
            if v is None or v <= 0 and (control or better == "lower"):
                return None
            return mid(r), stats.log_better(v, better) if v > 0 else -math.inf
        out = [(pt(x), [pt(r, False) for r in rs], pt(y)) for x, rs, y in use]
        return None if any(p is None for x, rs, y in out for p in (x, *rs, y)) else out

    def noise(self, arm: str, case: str, metric: str, better: str) -> float:
        """How much two visits with equal settings differ in this run. Visits after a restart vary more, so the two kinds are kept apart."""
        kind = self.run["arms"][arm]["runtime"]
        every = [p for b in self.blocks_of([a for a, d in self.run["arms"].items() if d["runtime"] == kind]) if (p := self.points([b], case, metric, better))]
        return stats.typical([b for p in every for b in p if all(math.isfinite(v) for _, v in b[1])])

    def compared(self, arm: str, every=False) -> tuple[dict, dict]:
        """({(case, metric): (control value, arm value, Effect)}, {(case, metric): why there is none}). Together these are all cases of all visits of the arm
        and its controls, so that nothing is left out without a word."""
        use = self.blocks_of([arm])
        sides = [list({r["id"]: r for r in some}.values()) for some in ([r for x, _, y in use for r in (x, y)], [r for _, rs, _ in use for r in rs])]     # neighbouring blocks share a control
        visits, out, lost = sorted(sides[0] + sides[1], key=lambda r: r["id"]), {}, {}
        for case, metric in main_metrics(visits) + ([(c, m) for c in dict.fromkeys(c for c, _ in main_metrics(visits)) for m, _ in suites.MORE[c.split("/")[0]]] if every else []):
            better = dict(suites.MAIN[case.split("/")[0]] + suites.MORE[case.split("/")[0]])[metric]
            if why := absent(visits, case, metric, sides):
                lost[(case, metric)] = why
            elif (points := self.points(use, case, metric, better)) is None:
                lost[(case, metric)] = "a value of 0 cannot be compared"
            else:
                c = [medians(r)[(case, metric)] for b in use for r in (b[0], b[2])]
                m = [medians(r)[(case, metric)] for b in use for r in b[1]]
                out[(case, metric)] = (sum(c) / len(c), sum(m) / len(m), stats.combine(points, self.noise(arm, case, metric, better)))
        return out, lost

    def effects(self, arm: str, every=False) -> dict:
        """{(case, metric): (control value, arm value, Effect)}"""
        return self.compared(arm, every)[0]

    def skipped(self, arm: str, every=False) -> dict:
        """{(case, metric): why it was not compared}"""
        return self.compared(arm, every)[1]

    def verdicts(self, arm: str) -> dict:
        eff = self.effects(arm)
        touch = self.run["arms"][arm]["touches"]
        yes = {k: v[2] for k, v in eff.items() if suites.matches(k[0], touch, k[1])}
        no = {k: v[2] for k, v in eff.items() if k not in yes}
        out = stats.shown(yes, no)
        out.update({k: "moved, not touched" if e.verdict in ("WIN", "LOSS") else "not touched" for k, e in no.items()})
        return out

    def memory(self, arm: str) -> list | None:
        """[(control, arm) for rank 0, (control, arm) for rank 1]: lowest MemAvailable in GiB"""
        blocks = [b for b in self.state["blocks"] if b["arm"] == arm and b["before"]]
        out = []
        for r in ("rank0", "rank1"):
            low = lambda ids: min((v for i in ids if (v := self.visits[i]["host"][r]["mem_avail_min_gib"]) is not None), default=None)
            a, b = low([i for x in blocks for i in (x["before"], x["after"])]), low([i for x in blocks for i in x["arms"]])
            if a is None or b is None:
                return None
            out.append((a, b))
        return out

    def copies(self, arm: str) -> tuple[str, str] | None:
        """The optional copies that the control and the arm had in the visits of its blocks, in words"""
        out = []
        for side in ([r for x, _, y in self.blocks_of([arm]) for r in (x, y)], [r for _, rs, _ in self.blocks_of([arm]) for r in rs]):
            seen: dict = {}
            for r in {r["id"]: r for r in side}.values():
                if any(have := copies(r)):
                    seen.setdefault(copies_text(have), []).append(r["id"])
            out.append("; ".join(t + (f" (visit {', '.join(map(str, ids))})" if len(seen) > 1 else "") for t, ids in seen.items()))
        return (out[0], out[1]) if all(out) else None

    def disturbances(self, arm: str) -> list:
        """What disturbed a visit of its blocks in every attempt"""
        return sorted({n for x, rs, y in self.blocks_of([arm]) for r in (x, *rs, y) for n in r["disturbed"]})

    def decision(self, arm: str) -> tuple[str, str]:
        """(word, reason). KEEP, NO GAIN, HURTS, MIXED, OPEN, PASSED or FAILED. An ablation turns parts off, there the first three are
        DROP, NO EFFECT and NEEDED and speak about the part. An arm that must not change anything is SAME or MOVED."""
        if self.run.get("strict"):
            return self.proof(arm)
        word, why = self.judge(arm)
        return ABLATION.get(word, word) if self.run.get("ablation") else word, why

    def judge(self, arm: str) -> tuple[str, str]:
        if why := self.state["failed"].get(arm):
            return "FAILED", why
        if why := self.check_failure(arm):
            return "FAILED", why
        mine = [b for b in self.state["blocks"] if b["arm"] == arm]
        if not mine:
            return "OPEN", "not measured yet"
        why = self.unclear(arm)
        if not mine[0]["before"]:
            return ("OPEN", why) if why else ("PASSED", "only checks were asked for" + self.cured(arm))
        word, said = self.weigh(arm, why)
        lost, touch = self.skipped(arm), self.run["arms"][arm]["touches"]
        acts = lambda pairs: {c for c, m in pairs if not touch or suites.matches(c, touch, m)}
        seen = acts(self.effects(arm))
        blind = [c for c in dict.fromkeys(c for c, _ in lost) if c in acts(lost) - seen]
        if not seen and not ("memory" in touch and self.memory(arm)):
            if word != "OPEN":
                word, said = "OPEN", f"nothing can be judged, {'no number of the cases it changes is usable' if blind else 'no case ran that it changes'}"
        elif blind and word in ("KEEP", "NO GAIN", "SAME"):
            word, said = "OPEN", f"{said}, but {', '.join(blind)} cannot be judged"
        return word, said + (f". Not judged: {named(lost)}" if lost else "")

    def weigh(self, arm: str, why: str) -> tuple[str, str]:
        """judge() for the numbers of speed and memory that can be compared. why: what the checks could not show"""
        eff, ver = self.effects(arm), self.verdicts(arm)
        say = lambda v: [f"{label(*k)} {eff[k][2].percent:+.1f}%" for k, x in ver.items() if x == v]
        win, loss = say("WIN"), say("LOSS")
        unclear = [(k, eff[k][2]) for k, x in ver.items() if x == "NOISY"]
        noisy = [f"{label(*k)} {e.percent:+.1f}% where only more than {e.limit_percent:.1f}% counts" for k, e in unclear]
        if "memory" in self.run["arms"][arm]["touches"] and (mem := self.memory(arm)):
            d = [b - a for a, b in mem]
            text = f"free memory {d[0]:+.2f} / {d[1]:+.2f} GiB"
            if max(d) >= MEMORY_STEP and min(d) > -MEMORY_STEP:
                win.append(text)
            elif min(d) <= -MEMORY_STEP:
                loss.append(text)
        if notes := self.disturbances(arm):
            return "OPEN", f"disturbed in every attempt, {notes[0]}" + (f". Measured all the same: {', '.join(win + loss)}" if win or loss else "")
        if win and loss:
            return "MIXED", "better: " + ", ".join(win) + "; worse: " + ", ".join(loss)
        if loss:
            return "HURTS", ", ".join(loss)
        if win and (left := self.run["arms"][arm].get("untested")):
            return "OPEN", f"{', '.join(win)}. " + ("Its tokens were not compared here: exact" + (f". Matrix {p} compares the bits of its knobs" if (p := self.run["arms"][arm].get("proven_by")) else "") if self.run["arms"][arm]["same_bits"] else
                                                    f"It can change tokens and its quality was not tested here: {', '.join(left)}")
        if win and why:
            return "OPEN", f"{', '.join(win)}, but {why}"
        if win and (worse := [t for t, (_, e) in zip(noisy, unclear) if e.effect < -stats.MIN_EFFECT]):
            return "OPEN", f"{', '.join(win)}, but perhaps worse, add a block: {', '.join(worse)}"
        x = self.exact(arm)
        few = bool(self.run["arms"][arm]["same_bits"] and x and x["stable"] < len(x["unstable"]))
        text = f"only {x['stable']} of {x['stable'] + len(x['unstable'])} replies could be compared, because the control does not repeat itself" if few else ""
        if win:
            return ("OPEN", f"{', '.join(win)}, but {text}") if few else ("KEEP", ", ".join(win))
        if noisy:
            return "OPEN", "this run cannot tell, add a block: " + ", ".join(noisy)
        if not self.run["arms"][arm]["touches"]:
            moved = say("moved, not touched")
            return ("MOVED", "no speed should differ: " + ", ".join(moved)) if moved else ("OPEN", "no speed differs, but " + text) if few else ("SAME", "no speed differs")
        moved = say("NOT SHOWN")
        limit = max((eff[k][2].limit_percent for k, x in ver.items() if x == "FLAT"), default=0)
        return "NO GAIN", "cases it cannot change moved as much: " + ", ".join(moved) if moved else f"no change above {limit:.1f}%, the smallest that this run can show"


def fmt(v: float) -> str:
    return f"{v:,.1f}" if abs(v) < 10000 else f"{v:,.0f}"


def grid(rows: list) -> str:
    w = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  " + "  ".join(str(c).ljust(w[i]) if i in (0, len(w) - 1) else str(c).rjust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows)


def strict_table(res: Result) -> str:
    run, s = res.run, res.state.get("strict") or {"controls": {}, "stop": ""}
    out = [f"{run['matrix']}  preset {run['profile']}{''.join(f' {k}={v}' for k, v in run['env'].items())}  engine {run['engine']}  {run['started']}",
           "No speed. PROVEN: every likelihood that was read and every token id that was written is the same as with the knob off, for one request at a time.",
           "This holds for the cases that ran. While writing only the token ids are compared: a last digit that changes no token is not seen there.", ""]
    pairs = [(k, res.off_off(k)) for k, ids in s["controls"].items() if len(ids) > 1]
    if not pairs:
        out.append("off against off: not run yet")
    for k, why in pairs:
        second = res.against(k, s["controls"][k][1])
        base = next((d["base_env"] for d in run["arms"].values() if d["group"] == k), {})
        out.append(f"off against off{''.join(f' {n}={v}' for n, v in base.items())}: " + (f"DIFFERENT, {why}" if why else f"equal in {len(second['same'] + second['rounded'])} cases" + (
            f". Requests that run together: {sum(k for k, _ in second['crowded'].values())} of {sum(n for _, n in second['crowded'].values())} replies the same" if second["crowded"] else "")))
    decided = {a: res.decision(a) for a in run["arms"]}
    out += ["", *(f"  {a:<{max(map(len, run['arms']))}}  {w:<12}  {' '.join(f'{k}={v}' for k, v in run['arms'][a]['env'].items())}\n"
                  f"  {'':<{max(map(len, run['arms']))}}  {'':<12}  {why}" for a, (w, why) in decided.items()), ""]
    words = [w for w, _ in decided.values()]
    out.append(", ".join(f"{words.count(w)} {w}" for w in ("PROVEN", "DIFFERENT", "NOT COMPARED")) + f" of {len(words)} arms")
    out += [f"left out: {names}: {why}" for names, why in run.get("leaves_out", {}).items()]
    return "\n".join(out)


def table(res: Result, every=False) -> str:
    if res.run.get("strict"):
        return strict_table(res)
    run = res.run
    good = [r for r in res.visits.values() if r["arm"] == BASE and r["kind"] == "speed" and "failed" not in r and not r["problems"]]
    out = [f"{run['matrix']}  preset {run['profile']}{''.join(f' {k}={v}' for k, v in run['env'].items())}  engine {run['engine']}  {run['started']}"]
    if run.get("control_changes"):
        out.append("on in the control too, can change tokens: " + ", ".join(run["control_changes"]))
    decided = {a: res.decision(a) for a in run["arms"]}
    if bad := [x for r in res.visits.values() if r["arm"] == BASE and r["kind"] == "check" for x in r["runs"] if x.get("wrong")]:
        out.append(f"THE CONTROL MIXES PROMPTS. {mixed(bad[0])}")
    out.append("")
    out.append(grid([["arm", "result", "why"], *([a, *decided[a]] for a in run["arms"])]))
    for arm, d in run["arms"].items():
        (eff, lost), ver = res.compared(arm, every), res.verdicts(arm)
        x, nd, sc, ag, sa, tk, mem = res.exact(arm), res.needles(arm), res.score(arm), res.agree(arm), res.sampled(arm), res.talks(arm), res.memory(arm) if eff or lost else None
        if not (eff or lost or x or nd or sc or ag or sa or tk):
            continue
        out += ["", f"{arm}: {' '.join(f'{k}={v}' for k, v in d['env'].items())}{'' if not d['base_env'] else ', control with ' + ' '.join(f'{k}={v}' for k, v in d['base_env'].items())}"
                    f"  ({'one start' if d['runtime'] else 'restarts'})"]
        if d.get("changes"):
            out.append("  can change tokens: " + ", ".join(d["changes"]))
        if eff or lost:
            rows = [["case", "metric", "control", "arm", "change", "controls differ", "counts above", "verdict"]]
            for (c, m), (a, b, e) in eff.items():
                rows.append([c, m, fmt(a), fmt(b), f"{e.percent:+.1f}%", f"{e.spread_percent:.1f}%", f"{e.limit_percent:.1f}%", ver.get((c, m), "")])
            rows += [[c, m, *["-"] * 5, f"not judged, {why}"] for (c, m), why in lost.items()]
            out.append(grid(rows))
        if x:
            t = f"  exact: {x['equal']} of {x['stable']} compared cases have the control's tokens"
            if x["different"]:
                t += ", first difference " + ", ".join(f"{c} at token {k}" for c, k in x["different"])
            if x["unstable"]:
                t += f". Not compared: {len(x['unstable'])}, there the control itself varies: {', '.join(x['unstable'])}"
            out.append(t)
        out += [f"  {c}: {f} of {of} codes, control {k}" for c, f, k, of in nd]
        out += [f"  {s['case']}: {s['mean']:+.6f} nats per token over {s['tokens']} tokens (control {s['control']:.4f}, its own noise {s['noise']:.6f}), largest {s['worst']:.3f}, "
                f"top token differs in {100 * s['top_changed']:.2f}%" for s in sc]
        out += [f"  {c}: {a:.2f}% of the reply is the first choice of the prefill path, control {b:.2f}%" for c, a, b, _ in ag]
        out += [f"  {r['case']}: {written(r)}, control {b:.4f} (three standard deviations are {limit:.4f})" for r, b, limit, _ in sa]
        out += [f"  {r['case']}: {talk(r)}" + "".join(f"\n    control: {talk(q)}" for q in ref[:1]) for r, ref in tk]
        if mem:
            out.append("  lowest free memory: " + ", ".join(f"rank {i} {a:.2f} -> {b:.2f} GiB" for i, (a, b) in enumerate(mem)))
        if not d["runtime"] and (have := res.copies(arm)):
            out.append(f"  optional copies in memory, BF16+INT8+u8: control {have[0]}, arm {have[1]}")
        out += [f"  NOTE, disturbed in every attempt: {n}" for n in res.disturbances(arm)]
        if any(r.get("smoke_failed") for r in res.visits.values() if r["arm"] == arm):
            out.append("  NOTE: the smoke test of the launcher failed")
    if len(good) > 1:
        drift = []
        for k in main_metrics(good):
            v = [x for r in good if (x := medians(r).get(k, 0)) > 0]
            n = len(ran(good, k[0]))
            drift.append(f"{label(*k)} " + (f"{100 * (max(v) / min(v) - 1):.1f}%" if len(v) > 1 else "not comparable") + (f" ({len(v)} of {n} visits)" if len(v) < n else ""))
        out += ["", f"control over all {len(good)} visits: " + ", ".join(drift) + " between the slowest and the fastest"]
    word = "DROP" if run.get("ablation") else "KEEP"
    keep = {k: v for a, (d, _) in decided.items() if d == word for k, v in run["arms"][a]["env"].items()}
    if keep:
        out += ["", f"settings of all {word} arms, still to be tested together: " + " ".join(f"{k}={v}" for k, v in keep.items())]
    lost = [r for r in res.visits.values() if "failed" in r]
    if lost:
        out += ["", *(f"visit {r['id']} ({r['arm']}) was lost: {r['failed']}{' see ' + r['capture'] if r.get('capture') else ''}" for r in lost)]
    return "\n".join(out)


def written(r: dict) -> str:
    """The entry of sampled in words"""
    return (f"{r['impossible']} of {r['rows']} tokens cannot come from sampling ({r['unlikely']} unlikely ones{'' if r['looked'] == r['unlikely'] else ', ' + str(r['looked']) + ' of them'} looked at), "
            f"{sum(r['reply_nll']) / len(r['reply_nll']):.4f} nats per token")


def show(res: Result, every=False) -> str:
    return table(res, every) if res.run["arms"] else solo(res)


def solo(res: Result) -> str:
    """One visit without a control: what was measured and what went wrong."""
    run = res.run
    out = [f"{run['matrix']}{''.join(f' {k}={v}' for k, v in run['env'].items())}  engine {run['engine']}  {run['started']}", "one visit, no control: the numbers say nothing about a gain",
           "knobs that can change tokens: " + (", ".join(run.get("control_changes") or []) or "none is on"), ""]
    for rec in res.visits.values():
        rows = [["case", "metric", "value"], *([c, m, fmt(v)] for (c, m), v in medians(rec).items()),
                *([c, m, f"not counted, {why}"] for c, m in main_metrics([rec]) if (why := absent([rec], c, m)))]
        if len(rows) > 1:
            out.append(grid(rows))
        out += [f"  {r['case']}: {r['found']} of {r['of']} codes" for r in rec["runs"] if "found" in r]
        out += [f"  {r['case']}: {written(r)}" for r in rec["runs"] if "reply_nll" in r]
        out += [f"  {r['case']}: {talk(r)}" for r in rec["runs"] if r["suite"] in ("crosstalk", "paused")]
        out += [f"  FAIL  {mixed(r)}" for r in rec["runs"] if r.get("wrong")]
        out += [f"  FAIL  {x}" for x in rec["problems"]] + [f"  NOTE  {x}" for x in rec["disturbed"]]
        out += [f"  free memory rank {k[-1]}, lowest of each quarter of the time: {', '.join(f'{x:.2f}' for x in v)} GiB" for k, v in (rec.get("memory") or {}).items()]
        if "failed" in rec:
            out.append(f"  FAIL  {rec['failed']}{', see ' + rec['capture'] if rec.get('capture') else ''}")
    return "\n".join(out)


def compare(a: Result, b: Result) -> str:
    """Absolute numbers of two runs. There is no control in common, so nothing here is called a win."""
    out = [f"A  {a.folder}  {a.run['matrix']}  engine {a.run['engine']}  {a.run['started']}", f"B  {b.folder}  {b.run['matrix']}  engine {b.run['engine']}  {b.run['started']}",
           "two separate sessions, no common control: differences below about 3% mean nothing", ""]

    def visits(res, arm):
        return [r for r in res.visits.values() if r["arm"] == arm and r["kind"] == "speed" and "failed" not in r and not r["problems"]]

    def sent(recs, case):
        return {x["prompt_sha256"] for r in recs for x in r["runs"] if x["case"] == case}
    arms = [BASE, *(x for x in a.run["arms"] if x in b.run["arms"])]
    for arm in arms:
        both = [visits(a, arm), visits(b, arm)]
        rows = [["case", "metric", "A", "B", "B against A", ""]]
        for k in main_metrics(both[0] + both[1]):
            got, notes = [], []
            for name, recs in zip("AB", both):
                recs = ran(recs, k[0])
                v = [medians(r)[k] for r in recs if k in medians(r)]
                got.append(stats.median(v) if v else None)
                if not recs:
                    notes.append(f"not in {name}")
                elif why := absent(recs, *k):
                    notes.append(f"{name}: {why}")
            p, q = got
            if None not in got and sent(both[0], k[0]) != sent(both[1], k[0]):
                notes.append("other prompts")
            rows.append([*k, *("-" if v is None else fmt(v) for v in got), "-" if None in got or not p else f"{100 * (q / p - 1):+.1f}%", ", ".join(notes)])
        if len(rows) > 1:
            out += [arm, grid(rows), ""]
    if len(out) == 4:
        out += ["no case in common", ""]
    for name, x, y in (("A", a, b), ("B", b, a)):
        if only := [k for k in x.run["arms"] if k not in y.run["arms"]]:
            out.append(f"only in {name}: {', '.join(only)}")
    for name, r in (("A", a), ("B", b)):
        s = next((v for v in r.visits.values() if v["arm"] == BASE and v.get("settings")), None)
        if s:
            out.append(f"settings {name}: " + " ".join(f"{k}={v}" for k, v in {**s["settings"], **s["knobs"]}.items() if k not in ("AF_WORKER", "AF_MODEL_DIR", "AF_WORKER_MODEL_DIR")))
    return "\n".join(out)
