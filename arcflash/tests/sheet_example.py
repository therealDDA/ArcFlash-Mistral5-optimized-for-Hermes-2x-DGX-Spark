#!/usr/bin/env python3
"""Makes an example of the owner's sheet with the fake engine, to see what the page looks like: sheet_example.py FOLDER [--quick]

All numbers are made up by SIM below. The page says so in its first line. Results and page.html go to FOLDER."""
import json
import os
import shutil
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_ab  # noqa: E402
from test_ab import FakePair, ab  # noqa: E402

SIM = {"effects": {"AF_MOE_M128": {"prefill": 0.052}, "AF_MOE_CHASE": {"prefill": 0.02}, "AF_AR_TRAIN": {"prefill": 0.031}, "AF_TP2_SEQ_TRUNK": {"prefill": 0.044}, "AF_LMHEAD_M32": {"decode8": 0.03},
                   "AF_MULTI_B8_TP2": {"decode8": 0.11}, "AF_MTP_CATCHUP_NOBCAST": {"decode": 0.021}, "AF_MULTI_CONF_CAP": {"decode4": 0.04, "decode8": -0.03}, "AF_PREFILL_YIELD": {"prefill": -0.03},
                   "AF_PROFILE": {"prefill": 0.14, "decode8": 0.09}},
       "tokens": {"AF_TP2_SEQ_TRUNK": 40, "AF_MULTI_B8_TP2": 0.004, "AF_MULTI_CONF_CAP": 0.02, "AF_GDP_PIPE2": 90}, "blind": ["AF_BALANCED_CHUNKS"], "yield": "AF_PREFILL_YIELD", "paused": {"nll": 0.004}}
SPEED, READ = ["prefill 32768 131072", "decode c1 c4 c8"], ["score 65536", "needle 32768"]
RUNS = [("moe", "n256,n128,chase,epi,lmhead", [*SPEED, "exact 100 2048"]), ("trunk", "train4,train2,pipe2,balanced", [*SPEED, "exact 100 2048", *READ]),
        ("seq", "seq", [*SPEED, *READ]), ("decode", "nobcast,b8,conf-cap", [*SPEED, "exact 100 2048", "agree 1 8"]), ("sessions", "yield4,fixes-off", ["late 131072", "prefill 131072", *READ, "paused 32768", "crosstalk 8"]),
        ("strict", "m256,m128,train,nobcast,early", ["exact 100 2048", "score 4096", "crosstalk 8"]), ("stack", "max", [*SPEED, *READ, "agree 1 8"]), ("ablation", "no-m128", SPEED)]


class Example(test_ab.Bench):
    def make(self, top, quick=False):
        self.setUp()
        try:
            with open(os.path.join(test_ab.REPO, "include/af_knobs.def")) as f:
                text = f.read()
            if "AF_STRICT_SUMS" not in text:
                text += '\nAF_KNOB(AF_STRICT_SUMS, GRAPH, PREFILL_NUM, 0, 0, 0, 1, "debug")\n'
            test_ab.write(f"{self.dir}/knobs.def", text)
            self.sim(**SIM, disk={"write": 0.05})
            out = []
            for name, arms, suites in RUNS[1:2] if quick else RUNS:
                out.append(os.path.join(top, name))
                self.assertIn(ab.main(["run", name, "--arms", arms, "--suites", *suites, "--out", out[-1], "--cool", "60:0"], pair_class=FakePair), (0, 1))
            if not quick:
                FakePair.stops, self.out = [], os.path.join(top, "stop")
                out.append(self.out)
                ab.main(["stop", "sprint", "--out", self.out], pair_class=FakePair)
                self.half(top)
                out.append(os.path.join(top, "half"))
            return out
        finally:
            self.doCleanups()

    def half(self, top):
        """A run that was interrupted after its first arm"""
        shutil.copytree(os.path.join(top, "decode"), os.path.join(top, "half"))
        p = os.path.join(top, "half", "state.json")
        with open(p) as f:
            d = json.load(f)
        with open(os.path.join(top, "half", "run.json")) as f:
            run = json.load(f)
        run["matrix"], run["started"] = "half of a run", "2026-01-01T00:00:00"
        run["arms"] = {"wide8": {**run["arms"]["b8"], "env": {"AF_DSA_WIDE8": "1"}, "changes": ["AF_DSA_WIDE8=1 (DECODE_NUM)"], "about": ""}}
        test_ab.write(os.path.join(top, "half", "run.json"), json.dumps(run))
        test_ab.write(p, json.dumps({**d, "blocks": [], "checked": {}}))

    def runTest(self):
        pass


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit("usage: sheet_example.py FOLDER [--quick]")
    top = os.path.abspath(sys.argv[1])
    os.makedirs(top, exist_ok=True)
    out = Example().make(top, "--quick" in sys.argv)
    ab.main(["sheet", *out, "--all", "--html", os.path.join(top, "page.html")])
    ab.main(["sheet", *out])


if __name__ == "__main__":
    main()
