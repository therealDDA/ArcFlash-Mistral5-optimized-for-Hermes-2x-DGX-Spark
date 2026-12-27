"""Turns the records of a run into tables and decisions. Reads only."""
from __future__ import annotations

import glob
import json
import os

import stats
import suites

BASE = "base"
SCORE_LIMIT = 0.002         # nats per token, for arms that may change numerics
MEMORY_STEP = 0.1           # GiB that count as a change
ABLATION = {"KEEP": "DROP", "NO GAIN": "NO EFFECT", "HURTS": "NEEDED"}


class ReportError(Exception):
    pass


def mid(rec) -> float:
    return (rec["t0"] + rec["t1"]) / 2


def medians(rec: dict) -> dict:
    """{(case, metric): median over the repetitions}"""
    out: dict = {}
    for r in rec["runs"]:
        for k, v in r["metrics"].items():
            out.setdefault((r["case"], k), []).append(v)
    return {k: stats.median(v) for k, v in out.items()}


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
        self.visits = {}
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
        with open(os.path.join(self.folder, run["file"]), encoding="utf-8") as f:
            return json.load(f)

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

    def score(self, arm: str) -> dict | None:
        mine, control = self.checks_of(arm)
        run = next((r for r in (mine[-1]["runs"] if mine else []) if r["suite"] == "score"), None)
        ref = [r for c in control for r in c["runs"] if r["suite"] == "score"]
        if run is None or not ref:
            return None
        a, b = self.scores(run), self.scores(ref[0])
        d = [x - y for x, y in zip(a["nll"], b["nll"])]
        noise = max((abs(r["mean_nll"] - ref[0]["mean_nll"]) for r in ref), default=0.0)
        return {"mean": sum(d) / len(d), "worst": max(map(abs, d)), "top_changed": sum(x != y for x, y in zip(a["top"], b["top"])) / len(d), "control": ref[0]["mean_nll"],
                "noise": noise, "tokens": len(d)}

    def check_failure(self, arm: str) -> str:
        same = self.run["arms"][arm]["same_bits"]
        x = self.exact(arm)
        if same and x and x["different"]:
            case, at = x["different"][0]
            return f"{case} gives other tokens than the control from token {at} on ({len(x['different'])} of {x['stable']} cases differ), this knob must not change any"
        for case, found, control, of in self.needles(arm):
            if found < control:
                return f"{case}: found {found} of {of} codes, the control {control}"
        s = self.score(arm)
        if s and abs(s["mean"]) > max(1e-6 if same else SCORE_LIMIT, 2 * s["noise"]):
            return f"the text got {s['mean']:+.5f} nats per token {'less' if s['mean'] > 0 else 'more'} likely, allowed is {0 if same else SCORE_LIMIT}"
        return ""

    # ---- speed ----
    def effects(self, arm: str, every=False) -> dict:
        """{(case, metric): (control value, arm value, Effect)}"""
        blocks = [b for b in self.state["blocks"] if b["arm"] == arm and b["before"]]
        out = {}
        if not blocks:
            return out
        use = [(self.visits[b["before"]], [self.visits[i] for i in b["arms"]], self.visits[b["after"]]) for b in blocks]
        names = medians(use[0][0])
        for (case, metric) in names:
            suite = case.split("/")[0]
            better = dict(suites.MAIN[suite] + (suites.MORE[suite] if every else [])).get(metric)
            if better is None:
                continue
            get = lambda r: medians(r)[(case, metric)]
            if any(not get(r) > 0 for b in use for r in (b[0], *b[1], b[2])):
                continue
            pt = lambda r: (mid(r), stats.log_better(get(r), better))
            e = stats.combine([(pt(x), [pt(r) for r in rs], pt(y)) for x, rs, y in use])
            c = [get(r) for b in use for r in (b[0], b[2])]
            m = [get(r) for b in use for r in b[1]]
            out[(case, metric)] = (sum(c) / len(c), sum(m) / len(m), e)
        return out

    def verdicts(self, arm: str) -> dict:
        eff = self.effects(arm)
        touch = self.run["arms"][arm]["touches"]
        yes = {k: v[2] for k, v in eff.items() if suites.matches(k[0], touch)}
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

    def decision(self, arm: str) -> tuple[str, str]:
        """(word, reason). KEEP, NO GAIN, HURTS, MIXED, OPEN, PASSED or FAILED. An ablation turns parts off, there the first three are
        DROP, NO EFFECT and NEEDED and speak about the part. An arm that must not change anything is SAME or MOVED."""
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
        if not mine[0]["before"]:
            return "PASSED", "only checks were asked for"
        eff, ver = self.effects(arm), self.verdicts(arm)
        say = lambda v: [f"{c}{'' if len(suites.MAIN[c.split('/')[0]]) == 1 else ' ' + m} {eff[(c, m)][2].percent:+.1f}%" for (c, m), x in ver.items() if x == v]
        win, loss, noisy = say("WIN"), say("LOSS"), say("NOISY")
        if "memory" in self.run["arms"][arm]["touches"] and (mem := self.memory(arm)):
            d = [b - a for a, b in mem]
            text = f"free memory {d[0]:+.2f} / {d[1]:+.2f} GiB"
            if max(d) >= MEMORY_STEP and min(d) > -MEMORY_STEP:
                win.append(text)
            elif min(d) <= -MEMORY_STEP:
                loss.append(text)
        if win and loss:
            return "MIXED", "better: " + ", ".join(win) + "; worse: " + ", ".join(loss)
        if loss:
            return "HURTS", ", ".join(loss)
        if win:
            return "KEEP", ", ".join(win)
        if noisy:
            return "OPEN", "the controls differ too much, add a block: " + ", ".join(noisy)
        if not self.run["arms"][arm]["touches"]:
            moved = say("moved, not touched")
            return ("MOVED", "no speed should differ: " + ", ".join(moved)) if moved else ("SAME", "no speed differs")
        moved = say("NOT SHOWN")
        return "NO GAIN", "cases it cannot change moved as much: " + ", ".join(moved) if moved else "nothing above 1% and twice the difference between the controls"


def fmt(v: float) -> str:
    return f"{v:,.1f}" if abs(v) < 10000 else f"{v:,.0f}"


def grid(rows: list) -> str:
    w = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  " + "  ".join(str(c).ljust(w[i]) if i in (0, len(w) - 1) else str(c).rjust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows)


def table(res: Result, every=False) -> str:
    run = res.run
    good = [r for r in res.visits.values() if r["arm"] == BASE and r["kind"] == "speed" and "failed" not in r and not r["problems"]]
    out = [f"{run['matrix']}  preset {run['profile']}{''.join(f' {k}={v}' for k, v in run['env'].items())}  engine {run['engine']}  {run['started']}"]
    decided = {a: res.decision(a) for a in run["arms"]}
    out.append("")
    out.append(grid([["arm", "result", "why"], *([a, *decided[a]] for a in run["arms"])]))
    for arm, d in run["arms"].items():
        eff, ver = res.effects(arm, every), res.verdicts(arm)
        x, nd, sc, mem = res.exact(arm), res.needles(arm), res.score(arm), res.memory(arm) if eff else None
        if not (eff or x or nd or sc):
            continue
        out += ["", f"{arm}: {' '.join(f'{k}={v}' for k, v in d['env'].items())}{'' if not d['base_env'] else ', control with ' + ' '.join(f'{k}={v}' for k, v in d['base_env'].items())}"
                    f"  ({'one start' if d['runtime'] else 'restarts'})"]
        if eff:
            rows = [["case", "metric", "control", "arm", "change", "controls differ", "verdict"]]
            for (c, m), (a, b, e) in eff.items():
                rows.append([c, m, fmt(a), fmt(b), f"{e.percent:+.1f}%", f"{e.spread_percent:.1f}%", ver.get((c, m), "")])
            out.append(grid(rows))
        if x:
            t = f"  exact: {x['equal']} of {x['stable']} cases have the control's tokens"
            if x["different"]:
                t += ", first difference " + ", ".join(f"{c} at token {k}" for c, k in x["different"])
            if x["unstable"]:
                t += f". Not judged, the control itself varies: {', '.join(x['unstable'])}"
            out.append(t)
        out += [f"  {c}: {f} of {of} codes, control {k}" for c, f, k, of in nd]
        if sc:
            out.append(f"  score: {sc['mean']:+.6f} nats per token over {sc['tokens']} tokens (control {sc['control']:.4f}, its own noise {sc['noise']:.6f}), largest {sc['worst']:.3f}, "
                       f"top token differs in {100 * sc['top_changed']:.2f}%")
        if mem:
            out.append("  lowest free memory: " + ", ".join(f"rank {i} {a:.2f} -> {b:.2f} GiB" for i, (a, b) in enumerate(mem)))
        notes = sorted({n for b in res.state["blocks"] if b["arm"] == arm and b["before"] for i in (b["before"], *b["arms"], b["after"]) for n in res.visits[i]["disturbed"]})
        out += [f"  NOTE, disturbed in every attempt: {n}" for n in notes]
        if any(r.get("smoke_failed") for r in res.visits.values() if r["arm"] == arm):
            out.append("  NOTE: the smoke test of the launcher failed")
    if len(good) > 1:
        keys = [k for k in medians(good[0]) if dict(suites.MAIN[k[0].split("/")[0]]).get(k[1])]
        same = [r for r in good if all(k in medians(r) for k in keys)]
        drift = [(k, max(medians(r)[k] for r in same) / min(medians(r)[k] for r in same) - 1) for k in keys if min(medians(r)[k] for r in same) > 0]
        out += ["", f"control over all {len(same)} visits: " + ", ".join(f"{c} {100 * d:.1f}%" for (c, _), d in drift) + " between the slowest and the fastest"]
    word = "DROP" if run.get("ablation") else "KEEP"
    keep = {k: v for a, (d, _) in decided.items() if d == word for k, v in run["arms"][a]["env"].items()}
    if keep:
        out += ["", f"settings of all {word} arms, still to be tested together: " + " ".join(f"{k}={v}" for k, v in keep.items())]
    lost = [r for r in res.visits.values() if "failed" in r]
    if lost:
        out += ["", *(f"visit {r['id']} ({r['arm']}) was lost: {r['failed']}{' see ' + r['capture'] if r.get('capture') else ''}" for r in lost)]
    return "\n".join(out)


def show(res: Result, every=False) -> str:
    return table(res, every) if res.run["arms"] else solo(res)


def solo(res: Result) -> str:
    """One visit without a control: what was measured and what went wrong."""
    run = res.run
    out = [f"{run['matrix']}{''.join(f' {k}={v}' for k, v in run['env'].items())}  engine {run['engine']}  {run['started']}", "one visit, no control: the numbers say nothing about a gain", ""]
    for rec in res.visits.values():
        rows = [["case", "metric", "value"], *([c, m, fmt(v)] for (c, m), v in medians(rec).items())]
        if len(rows) > 1:
            out.append(grid(rows))
        out += [f"  {r['case']}: {r['found']} of {r['of']} codes" for r in rec["runs"] if "found" in r]
        out += [f"  FAIL  {x}" for x in rec["problems"]] + [f"  NOTE  {x}" for x in rec["disturbed"]]
        out += [f"  free memory rank {k[-1]}, lowest of each quarter of the time: {', '.join(f'{x:.2f}' for x in v)} GiB" for k, v in (rec.get("memory") or {}).items()]
        if "failed" in rec:
            out.append(f"  FAIL  {rec['failed']}{', see ' + rec['capture'] if rec.get('capture') else ''}")
    return "\n".join(out)


def compare(a: Result, b: Result) -> str:
    """Absolute numbers of two runs. There is no control in common, so nothing here is called a win."""
    out = [f"A  {a.folder}  {a.run['matrix']}  engine {a.run['engine']}  {a.run['started']}", f"B  {b.folder}  {b.run['matrix']}  engine {b.run['engine']}  {b.run['started']}",
           "two separate sessions, no common control: differences below about 3% mean nothing", ""]

    def values(res, arm):
        d: dict = {}
        shas: dict = {}
        for r in res.visits.values():
            if r["arm"] == arm and r["kind"] == "speed" and "failed" not in r and not r["problems"]:
                for k, v in medians(r).items():
                    d.setdefault(k, []).append(v)
                for x in r["runs"]:
                    shas.setdefault(x["case"], set()).add(x["prompt_sha256"])
        return d, shas
    arms = [BASE, *(x for x in a.run["arms"] if x in b.run["arms"])]
    for arm in arms:
        (x, sx), (y, sy) = values(a, arm), values(b, arm)
        rows = [["case", "metric", "A", "B", "B against A", ""]]
        for k in x:
            if k in y and dict(suites.MAIN[k[0].split("/")[0]]).get(k[1]):
                p, q = stats.median(x[k]), stats.median(y[k])
                rows.append([*k, fmt(p), fmt(q), f"{100 * (q / p - 1):+.1f}%", "" if sx[k[0]] == sy[k[0]] else "other prompts"])
        if len(rows) > 1:
            out += [arm, grid(rows), ""]
    for name, r in (("A", a), ("B", b)):
        s = next((v for v in r.visits.values() if v["arm"] == BASE and v.get("settings")), None)
        if s:
            out.append(f"settings {name}: " + " ".join(f"{k}={v}" for k, v in {**s["settings"], **s["knobs"]}.items() if k not in ("AF_WORKER", "AF_MODEL_DIR", "AF_WORKER_MODEL_DIR")))
    if len(out) < 7:
        out.append("no case in common")
    return "\n".join(out)
