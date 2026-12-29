"""The A/B harness: its statistics, its matrices, and whole runs against a fake engine behind a real socket (fakes/engine.py).

The runs of FakePair skip the launcher and use the simulated times of the fake engine, so their numbers are exact on a busy machine.
Through the launcher does the same with everything real except docker, ssh and the engine.
"""
import contextlib
import glob
import io
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(REPO, "arcflash/bench"))
import ab  # noqa: E402
import af_config  # noqa: E402
import engine_client as ec  # noqa: E402
import matrix as mx  # noqa: E402
import metrics  # noqa: E402
import prompts  # noqa: E402
import report  # noqa: E402
import sheet  # noqa: E402
import stats  # noqa: E402
import suites  # noqa: E402

KNOBS = """
AF_KNOB(AF_ALLOW_RUNTIME_KNOBS, BOOT, SAME_BITS, 0, 0, 0, 1, "bench")
AF_KNOB(AF_SCORE, BOOT, SAME_BITS, 0, 0, 0, 1, "bench")
AF_KNOB(AF_FAST, RUNTIME, SAME_BITS, 0, 0, 0, 4, "5% prefill")
AF_KNOB(AF_NOTHING, RUNTIME, SAME_BITS, 0, 0, 0, 1, "no effect")
AF_KNOB(AF_WIDE, RUNTIME, PREFILL_NUM, 0, 0, 0, 1, "8% prefill, other tokens")
AF_KNOB(AF_BOOT, BOOT, SAME_BITS, 0, 0, 0, 1, "decode, needs a restart")
AF_KNOB(AF_LANES, RUNTIME, DECODE_NUM, 0, 0, 0, 1, "decode, other tokens")
AF_KNOB(AF_ORDERED_UPLOAD, RUNTIME, FIX, 0, 1, 0, 1, "prompts are not mixed")
AF_KNOB(AF_PREFILL_YIELD, RUNTIME, PREFILL_NUM, 0, 0, 0, 64, "pauses")
AF_KNOB(AF_SESSION_DISK, BOOT, SAME_BITS, 0, 0, 0, 1, "session files")
AF_SKNOB(AF_ORDER, BOOT, "a", "text")
"""


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


# ----------------------------------------------------------------------------------------------------------------------
class Statistics(unittest.TestCase):
    @staticmethod
    def block(t0, step, effect, drift, base=100.0):
        """Control, arm, arm, control with a linear drift of the logarithm."""
        v = lambda i, e: (t0 + i * step, math.log(base) + drift * i + e)
        return v(0, 0), [v(1, effect), v(2, effect)], v(3, 0)

    def test_linear_drift_cancels(self):
        for drift in (-0.004, 0.0, 0.004):
            e = stats.combine([self.block(0, 60, math.log(1.05), drift)])
            self.assertAlmostEqual(e.percent, 5.0, places=9)
            self.assertAlmostEqual(e.spread, 3 * abs(drift), places=9)
            self.assertEqual(e.verdict, "WIN")
            self.assertIn(stats.combine([self.block(0, 60, 0.0, drift)]).verdict, ("FLAT", "NOISY"))
        self.assertEqual(stats.combine([self.block(0, 60, 0.0, 0.002)]).verdict, "FLAT")

    def test_two_percent_need_calm_controls(self):
        self.assertEqual(stats.combine([self.block(0, 60, 0.02, 0.003)]).verdict, "WIN")
        self.assertEqual(stats.combine([self.block(0, 60, 0.02, 0.005)]).verdict, "NOISY", "2% that cannot be told from the machine are not nothing")
        self.assertEqual(stats.combine([self.block(0, 60, 0.02, 0.008)]).verdict, "NOISY")
        self.assertEqual(stats.combine([self.block(0, 60, -0.03, 0.003)]).verdict, "LOSS")
        self.assertEqual(stats.combine([self.block(0, 60, 0.008, 0.0)]).verdict, "FLAT", "below 1%")
        self.assertEqual(stats.combine([self.block(0, 60, 0.0, 0.007)], 0.0).verdict, "NOISY", "controls 2.1% apart could hide 2%")

    def test_an_effect_inside_the_control_spread_is_never_shown(self):
        for effect in (0.012, 0.03, 0.08):
            b, arms, a = self.block(0, 60, effect, 0.0)
            for spread in (effect * 0.99, effect * 1.01):
                e = stats.combine([(b, [(t, v + spread * (t - b[0]) / (a[0] - b[0])) for t, v in arms], (a[0], a[1] + spread))], 0.0)
                self.assertAlmostEqual(e.effect, effect, places=9)
                self.assertEqual(e.verdict, "WIN" if spread < effect else "NOISY", (effect, spread))

    def test_controls_that_agree_by_luck(self):
        """One block looks perfect, but elsewhere in the run equal visits differ by 1%."""
        b = [self.block(0, 60, 0.02, 0.0)]
        self.assertEqual(stats.combine(b).verdict, "WIN")
        self.assertEqual(stats.combine(b, 0.01).verdict, "NOISY")
        self.assertEqual(stats.combine(b * 3, 0.01).verdict, "WIN", "three blocks see more than one")
        self.assertAlmostEqual(stats.typical([self.block(0, 60, 0.02, 0.001)]), 0.002, places=9, msg="median of 0.3% between the controls and 0.1% between the arm visits")

    def test_halves_have_to_agree(self):
        b, (x, y), a = self.block(0, 60, 0.0, 0.0)
        split = (b, [(x[0], x[1] + 0.06), (y[0], y[1] - 0.01)], a)
        e = stats.combine([split], 0.0)
        self.assertGreater(e.effect, 0.02)
        self.assertEqual(e.verdict, "NOISY")
        self.assertEqual(stats.combine([split, split], 0.0).verdict, "WIN", "with several blocks their means have to agree")
        down = (b, [(x[0], x[1] - 0.01), (y[0], y[1] - 0.01)], a)
        self.assertEqual(stats.combine([split, split, down], 0.0).verdict, "NOISY")

    def rates(self, sigma, effect, blocks, arms=10, rounds=300):
        """Shares of the verdicts when every visit varies by sigma, as in a run with this many arms"""
        r, n = random.Random(f"{sigma}{effect}{blocks}"), {"WIN": 0, "LOSS": 0, "FLAT": 0, "NOISY": 0}
        g = lambda e=0.0: e + r.gauss(0, sigma)
        for _ in range(rounds):
            run = [[((0, g()), [(1, g(effect)), (2, g(effect))], (3, g())) for _ in range(blocks)] for _ in range(arms)]
            noise = stats.typical([b for a in run for b in a])
            for a in run:
                n[stats.combine(a, noise).verdict] += 1
        return {k: v / rounds / arms for k, v in n.items()}

    def test_how_often_the_verdicts_are_wrong(self):
        for sigma in (0.003, 0.005, 0.01, 0.02):
            for blocks in (1, 2, 3):
                got = self.rates(sigma, 0.0, blocks)
                self.assertLess(got["WIN"] + got["LOSS"], 0.03, f"a knob without effect, {sigma}, {blocks} blocks: {got}")
                got = self.rates(sigma, 0.02, blocks)
                self.assertLess(got["FLAT"] + got["LOSS"], 0.06, f"a knob that gives 2%, {sigma}, {blocks} blocks: {got}")
        self.assertGreater(self.rates(0.003, 0.02, 1)["WIN"], 0.97)
        self.assertGreater(self.rates(0.003, 0.0, 1)["FLAT"], 0.97)
        wins = [self.rates(0.01, 0.02, n)["WIN"] for n in (1, 2, 3)]
        self.assertEqual(wins, sorted(wins), "more blocks find more")
        self.assertGreater(wins[2], wins[0] + 0.15)

    def test_untouched_cases_set_the_floor(self):
        e = lambda x: stats.combine([self.block(0, 60, x, 0.0)])
        got = stats.shown({"a": e(0.03), "b": e(0.06)}, {"c": e(-0.04)})
        self.assertEqual(got, {"a": "NOT SHOWN", "b": "WIN"})
        wild = stats.combine([self.block(0, 60, -0.04, 0.03)])
        self.assertEqual((wild.verdict, stats.shown({"a": e(0.03)}, {"c": wild})), ("NOISY", {"a": "WIN"}), "a case that varies by itself is no evidence")

    def test_bad_blocks(self):
        b, arms, a = self.block(0, 60, 0.0, 0.0)
        with self.assertRaises(ValueError):
            stats.block_effect(a, arms, b)
        with self.assertRaises(ValueError):
            stats.block_effect(b, [(999, 1.0)], a)
        self.assertEqual(stats.Effect().verdict, "INCOMPLETE")
        with self.assertRaises(ValueError):
            stats.log_better(0.0, "higher")

    def test_decode_window_counts_only_the_overlap(self):
        a, b = [i * 0.1 for i in range(100)], [5 + i * 0.1 for i in range(100)]
        w = stats.decode_window([a, b])
        self.assertAlmostEqual(w["tok_s"], 20, delta=0.5)
        self.assertAlmostEqual(w["window_s"], 4.9, places=6)
        with self.assertRaises(ValueError):
            stats.decode_window([[0, 1], [2, 3]])

    def test_first_difference(self):
        self.assertEqual(stats.first_difference([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(stats.first_difference([1, 2], [1, 2, 4]), 2)
        self.assertIsNone(stats.first_difference([1], [1]))
        self.assertIsNone(stats.stable(["a"]))
        self.assertFalse(stats.stable(["a", "b"]))


# ----------------------------------------------------------------------------------------------------------------------
class Samples(unittest.TestCase):
    @staticmethod
    def of(line, n=5):
        return [metrics.parse(line, float(i)) for i in range(n)]

    def test_parse(self):
        s = metrics.parse("1 8388608 61 2400 97 81.5 0x0000000000000020 1", 5.0)
        self.assertEqual((s.rank, s.temp, s.clock, s.throttle, s.processes), (1, 61.0, 2400.0, 0x20, 1))
        self.assertIsNone(metrics.parse("garbage", 0))
        self.assertIsNone(metrics.parse("7 1 2 3 4 5 0x0 1", 0))
        self.assertIsNone(metrics.parse("0 x x x x x 0x0 x", 0.0).mem_kb)

    def test_what_disturbs(self):
        calm = metrics.summary(self.of("0 8388608 61 2400 97 81.5 0x4 1") + self.of("1 9437184 60 2390 97 81.5 0x1 1"))
        self.assertEqual(metrics.disturbed(calm), [])
        self.assertEqual((calm["rank0"]["mem_avail_min_gib"], calm["rank1"]["mem_avail_min_gib"]), (8.0, 9.0))
        hot = metrics.summary(self.of("0 8388608 90 2400 97 81.5 0x20 1") + self.of("1 9437184 60 2390 97 81.5 0x1 2"))
        self.assertEqual(metrics.disturbed(hot), ["rank0: the GPU was held back (software thermal)", "rank1: 2 compute processes on the GPU, expected one"])
        slow = metrics.summary(self.of("0 8388608 61 2200 97 81.5 0x4 1") + self.of("1 9437184 60 2390 97 81.5 0x1 1"))
        self.assertEqual(metrics.disturbed(slow, calm), ["rank0: the GPU ran at 2200 MHz, in the control at 2400 MHz"])
        idle = metrics.summary(self.of("0 8388608 61 300 2 9 0x1 1") + self.of("1 9437184 60 2390 97 81.5 0x1 1"))
        self.assertEqual(metrics.disturbed(idle, calm), [], "the clock of an idle GPU says nothing")
        self.assertEqual(metrics.disturbed(metrics.summary([])), [])

    def test_quarters(self):
        s = [metrics.parse(f"0 {(20 - i // 4) * 1048576} 61 2400 97 81.5 0x4 1", float(i)) for i in range(16)]
        self.assertEqual(metrics.quarters(s), {"rank0": [20.0, 19.0, 18.0, 17.0]})


# ----------------------------------------------------------------------------------------------------------------------
class Suites(unittest.TestCase):
    def test_kinds_of_decode(self):
        c = suites.expand(["decode c4+directx2 c8+short c8+system c8 c8+greedy"])
        self.assertEqual([(x.name, x.reps, ab.width(x)) for x in c],
                         [("decode/c4+direct", 2, 4), ("decode/c8+short", 1, 8), ("decode/c8+system", 1, 8), ("decode/c8", 1, 8), ("decode/c8+greedy", 1, 8)])
        self.assertEqual(ab.width(suites.expand(["burst 5"])[0]), 8)
        for bad in ("decode c4+", "decode c4+other", "decode c4@8192+direct", "decode c4+directx0", "prefill 8+direct", "burst c5"):
            with self.assertRaises(ValueError, msg=bad):
                suites.expand([bad])
        t = prompts.Words()
        want = {k.name: next(iter(k.wants.values())) for k in c}
        direct, short, system = (prompts.build(t, want[f"decode/{k}"]) for k in ("c4+direct", "c8+short", "c8+system"))
        self.assertLessEqual(len(short), 256, "upstream's engine packs prompts up to this length")
        self.assertEqual(direct.index(3), 1)
        self.assertAlmostEqual(system.index(3), 600, delta=20)
        self.assertGreater(len(system) - system.index(3), 900)
        for x in c:
            self.assertTrue(set(suites.ASKS) >= {x.name.partition("+")[2]} and sheet.case_name(x.name, "tok_s")[1])
        self.assertEqual(set(sheet.ASKED), set(suites.ASKS) - {""})
        self.assertEqual({(s, m) for s in suites.SPEED for m, _ in suites.MAIN[s]} - set(sheet.CASES), set(), "every number of a verdict has words for the owner")

    def test_patterns(self):
        self.assertTrue(suites.matches("decode/c8+direct", ["decode/c8"]) and suites.matches("decode/c8", ["decode/* whole_tok_s"], "whole_tok_s"))
        self.assertFalse(suites.matches("decode/c8", ["decode/c8+direct"]) or suites.matches("decode/c8", ["decode/* whole_tok_s"], "tok_s") or suites.matches("decode/c8", ["decode/* whole_tok_s"])
                         or suites.matches("crosstalk/8+quit", ["crosstalk/8"]))

    def test_time_of_a_full_visit(self):
        """The cases about the start of replies came with fewer repetitions elsewhere, so a visit stays about as long as it was"""
        seconds = lambda *s: sum(c.seconds * c.reps for c in suites.expand(list(s)))
        before = seconds("prefill", "decode c1x3 c4x2 c8x2", "mixed", "late", "fanout 1 2 4 8", "sessions")
        self.assertLess(seconds(*suites.SPEED), 1.06 * before)

    def test_expand(self):
        c = suites.expand(["prefill 100x2 200", "decode c1 c4x2 c4@8192x1"])
        self.assertEqual([(x.name, x.reps) for x in c], [("prefill/100", 2), ("prefill/200", 1), ("decode/c1", 1), ("decode/c4", 2), ("decode/c4@8192", 1)])
        self.assertEqual([ab.width(x) for x in c], [1, 1, 1, 4, 4])
        self.assertEqual([x.name for x in suites.expand(["score 100 100@3", "agree 1 8 4@8192"])], ["score/100", "score/100@3", "agree/1", "agree/8", "agree/4@8192"])
        for bad in ("prefill c1", "decode 4", "nonsense", "agree c1", "prefill 0", "prefill 8@9", "exact 100 other", "exact 100 repeat"):
            with self.assertRaises(ValueError, msg=bad):
                suites.expand([bad])
        for s in suites.DEFAULTS:
            self.assertTrue(suites.expand([s]), s)
            self.assertTrue(s in suites.MAIN or s in suites.CHECKS, s)

    def test_prompts_are_exact_and_different(self):
        t = prompts.Words()
        for n in (200, 2048, 16385):
            self.assertEqual(len(prompts.build(t, {"kind": "text", "tokens": n, "seed": "s"})), n)
        a, b = (prompts.build(t, {"kind": "text", "tokens": 3000, "seed": s}) for s in ("x/0", "x/1"))
        self.assertNotEqual(a[1:3], b[1:3], "two cold prompts must not share a prefix")
        self.assertEqual(a, prompts.build(prompts.Words(), {"kind": "text", "tokens": 3000, "seed": "x/0"}))
        ids = prompts.build(t, {"kind": "needle", "tokens": 4000, "seed": "n"})
        where = [ids.index(t.encode_text(x)[0]) / len(ids) for x in prompts.NEEDLES]
        for w, d in zip(where, prompts.DEPTHS):
            self.assertAlmostEqual(w, d, delta=0.03)

    def test_no_prompts_from_a_replacement_tokenizer(self):
        """The server's tokenizer goes on without its package, with other token ids. The benchmark must not."""
        top = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, top)
        for name, text in (("PIL/__init__", ""), ("PIL/Image", "class Image: pass"), ("mistral_common/__init__", "raise ImportError('Unknown version: v15')")):
            os.makedirs(os.path.dirname(os.path.join(top, name)), exist_ok=True)
            write(os.path.join(top, name + ".py"), text)
        want = json.dumps({"a": {"kind": "text", "tokens": 100, "seed": "a"}})
        for cmd, data in (("build", want), ("decode", "[[5, 6]]")):
            p = subprocess.run([sys.executable, os.path.join(REPO, "arcflash/bench/prompts.py"), cmd, "--model-dir", top], input=data, capture_output=True, text=True,
                               env={**os.environ, "PYTHONPATH": top, "PYTHONDONTWRITEBYTECODE": "1"})
            self.assertEqual((p.returncode, p.stdout), (1, ""), p.stderr)
            self.assertRegex(p.stderr.splitlines()[-1], r"^the official tokenizer did not load from \S+ \(.*Unknown version: v15.*\), the benchmark needs mistral-common 1.13.1")


# ----------------------------------------------------------------------------------------------------------------------
class Matrices(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="af-ab-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        write(f"{self.dir}/knobs.def", KNOBS)
        self.reg = af_config.load_registry(f"{self.dir}/knobs.def")

    def load(self, **d):
        base = {"profile": "sprint", "suites": ["prefill 100", "decode c1"], "arms": {"a": {"env": {"AF_FAST": 1}, "touches": ["prefill/*"]}}}
        write(f"{self.dir}/m.json", json.dumps({**base, **d}))
        return mx.load(f"{self.dir}/m.json", self.reg)

    def test_the_shipped_matrices_fit_the_presets(self):
        """Values, names of cases and the coverage of max.conf. Which knobs exist depends on the source tree."""
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = ab.main(["check"])
        self.assertEqual(code, 0, text.getvalue())
        names = {f[:-5] for f in os.listdir(os.path.join(REPO, "arcflash/bench/matrix"))}
        self.assertLessEqual({"kv", "moe", "trunk", "seq", "mem", "decode", "sessions", "full", "ablation", "neutral"}, names)
        for n in names:
            self.assertIn(f"ok    {n}:", text.getvalue())

    def test_classes(self):
        m = self.load(arms={"run": {"env": {"AF_FAST": 1}}, "num": {"env": {"AF_WIDE": 1}}, "boot": {"env": {"AF_BOOT": 1}}, "text": {"env": {"AF_ORDER": "b"}},
                            "slots": {"env": {"AF_SLOTS": 4}}, "raw": {"env": {"NC_MSCCLPP": 0}}, "preset": {"env": {"AF_PROFILE": "turbo"}},
                            "engine": {"env": {"AF_ENGINE": "abc"}}, "on": {"env": {"AF_NOTHING": 1}, "after": ["run"]}})
        got = {a.name: (a.runtime, a.same_bits) for a in m.arms}
        self.assertEqual(got, {"run": (True, True), "num": (True, False), "boot": (False, True), "text": (False, True), "slots": (False, True), "raw": (False, False),
                               "preset": (False, False), "engine": (False, True), "on": (True, True)})
        self.assertEqual(m.arms[-1].base_env, {"AF_FAST": "1"})
        self.assertNotEqual(m.arms[-1].group, m.arms[0].group)

    def test_mistakes(self):
        arm = lambda **a: {"arms": {"a": {"env": {"AF_FAST": 1}, **a}}}
        for d, want in (({"profil": 1}, "unknown field"), ({"profile": "fast"}, "does not exist"), (arm(touches=["prefil/*"]), "did you mean"), (arm(touches=["decode/* whole_toks"]), "no case is called so"),
                        (arm(env={"AF_FAST": 9}), r"outside \[0, 4\]"), (arm(env={"AF_FAST": "x"}), "whole number"), (arm(env={"PATH": "x"}), "no setting"),
                        (arm(env={}), "changes nothing"), ({**arm(), "env": {"AF_FAST": 1}}, "changes nothing"), (arm(after=["b"]), "not an earlier arm"),
                        ({"suites": ["prefill c1"]}, "cannot read"), ({"suites": ["agree"], "profile": "upstream"}, "upstream's behaviour"),
                        ({"suites": ["score"], "arms": {"a": {"env": {"AF_NEUTRAL": 1}}}}, "upstream's behaviour"), ({"arms": {"base": {}}}, "base"), (arm(env={"AF_FAST": True}), "numbers or texts")):
            with self.assertRaisesRegex(mx.MatrixError, want, msg=str(d)):
                self.load(**d)

    def test_quality_that_a_class_needs(self):
        m = self.load(suites=["prefill 100", "score 100"], arms={"wide": {"env": {"AF_WIDE": 1}}, "lanes": {"env": {"AF_LANES": 1}}, "fast": {"env": {"AF_FAST": 1}},
                                                                 "off": {"env": {"AF_LANES": 0, "AF_FAST": 2}}, "max": {"env": {"AF_PROFILE": "max"}}})
        self.assertEqual([a.untested() for a in m.arms[:4]], [["needle"], ["agree"], ["exact"], []])
        self.assertEqual([a.classes for a in m.arms[:4]], [["PREFILL_NUM"], ["DECODE_NUM"], ["SAME_BITS"], ["DECODE_NUM", "SAME_BITS"]])
        self.assertEqual(m.arms[1].changes, ["AF_LANES=1 (DECODE_NUM)"])

    def test_knobs_that_only_sampled_replies_use(self):
        """agree writes at temperature 0 and never enters the graph for several clients, so it would compare such a knob with itself"""
        self.reg = af_config.load_registry(ab.registry_path(None))
        one = lambda *specs, **env: self.load(suites=["decode c4", *specs], arms={"a": {"env": env}}).arms[0].untested()
        for knob in ("AF_MULTI_EVEN2", "AF_MULTI_CONF_CAP", "AF_MULTI_K0"):
            self.assertEqual([one(*s, **{knob: 1}) for s in (["agree 4"], ["agree 4", "sampled 1 8"], ["sampled 4"])], [["sampled"], ["sampled 4"], []], knob)
        self.assertEqual([one(s, AF_MULTI_B8_TP2=1) for s in ("agree 8", "sampled 4", "sampled 8")], [["sampled"], ["sampled 8"], []])
        self.assertEqual([one(s, AF_MULTI_MIXED=v) for v in (3, 7) for s in ("agree 4", "sampled 4")], [["sampled"], [], [], ["agree"]], "with bit 4 greedy replies use it")
        self.assertEqual(one("sampled 4", AF_MULTI_EVEN2=1, AF_DRAFT_CAL_ALL=1), ["agree"], "the other knob needs what its class needs")
        self.assertEqual(one("sampled 4", AF_DRAFT_CAL_ALL=1), ["agree"])
        self.assertEqual(mx.load("even2", self.reg).arms[0].untested(), [])

    def test_the_control_of_h2h_is_the_authors(self):
        reg = af_config.load_registry(ab.registry_path(None))
        m, m8 = mx.load("h2h", reg), mx.load("h2h8", reg)
        for x in (m, m8):
            self.assertEqual((x.profile, x.allow_memory_change, x.any_copies, [a.name for a in x.arms], x.arms[0].base_env), ("upstream", True, "", ["arcflash"], {}))
        self.assertEqual((m.env, m8.env), ({}, {"AF_SLOTS": "8"}))
        self.assertEqual(af_config.load_preset(os.path.join(REPO, "arcflash/presets"), "upstream").values["AF_SLOTS"], "4")
        self.assertIn("NOT the author's default", m8.about)
        self.assertFalse(any(c.name.startswith("decode/c8") for c in suites.expand(m.arms[0].specs)))

    def test_bits_that_another_matrix_proves(self):
        reg = af_config.load_registry(ab.registry_path(None))
        same = next(a for a in mx.load("wave2", reg).arms if a.name == "same")
        self.assertEqual((same.proven_by, same.untested(), mx.not_proven(same, reg)), ("strict", ["exact"], []))
        same.env["AF_NODE_PRIO_TP2"] = "0"
        self.assertEqual(mx.not_proven(same, reg), ["AF_NODE_PRIO_TP2=0"])
        same.proven_by = "decode"
        self.assertEqual(len(mx.not_proven(same, reg)), len(same.env), "a matrix that measures speed proves no bits")

    def test_kwin_leaves_the_bits_to_strict(self):
        reg = af_config.load_registry(ab.registry_path(None))
        for a in mx.load("kwin", reg).arms:
            self.assertEqual((a.proven_by, a.untested(), mx.not_proven(a, reg)), ("strict", ["exact"], []), a.name)
        a.env["AF_NODE_PRIO_TP2"] = "0"
        self.assertEqual(mx.not_proven(a, reg), ["AF_NODE_PRIO_TP2=0"])
        a.proven_by = "decode"
        self.assertEqual(len(mx.not_proven(a, reg)), len(a.env), "a matrix that measures speed proves no bits")

    def test_missing_knobs_are_named(self):
        m = self.load(arms={"a": {"env": {"AF_FAST": 1}}, "b": {"env": {"AF_OTHER": 1}}})
        self.assertEqual([a.missing for a in m.arms], [[], ["AF_OTHER"]])

    def test_plan_counts(self):
        m = self.load(arms={"a": {"env": {"AF_FAST": 1}}, "b": {"env": {"AF_NOTHING": 1}}, "c": {"env": {"AF_BOOT": 1}}}, suites=["prefill 100", "exact 100"])
        e = ab.estimate(m, m.arms)
        self.assertEqual((e["visits"], e["starts"]), (1 + (3 + 3 + 1) + (1 + 1 + 2) + (3 + 1) + (1 + 2), 1 + 4))


# ----------------------------------------------------------------------------------------------------------------------
class FakePair(ab.Pair):
    """Starts the fake engine directly. `script` changes the samples of a visit, `boots` records every start."""
    top = ""
    boots: list = []
    captures: list = []
    lines: dict = {}
    children: list = []
    asked: list = []
    gone: list = []
    stops: list = []
    rank1: dict = {}            # {number of the start: what the log of rank 1 says other than a start with room for all optional copies}
    engine = "engine-1"

    def settings(self, profile, env):
        python = f"{self.top}/python"
        self.asked.append(env.get("AF_ENGINE"))
        if env.get("AF_ENGINE") in self.gone:
            raise ab.Give("the launcher refuses the settings: no such engine")
        return {"registry": f"{self.top}/knobs.def", "engine_dir": self.top, "engine_id": env.get("AF_ENGINE") or self.engine, "state": self.top, "ok": True, "errors": [],
                "settings": {"AF_PYTHON": python, "AF_MODEL_DIR": self.top, "AF_SESSION_HOST_DIR": f"{self.top}/sessions", "AF_POOL_TOKENS": "131072", "AF_CTX": "1048576"},
                "knobs": {k: env.get(k, v.default) for k, v in af_config.load_registry(f"{self.top}/knobs.def").items()}}

    def boot(self, profile, env, smoke):
        FakePair.kill()
        reg = af_config.load_registry(f"{self.top}/knobs.def")
        self.boots.append((env.get("AF_PROFILE", profile), {k: v for k, v in env.items() if k in reg and k not in af_config.BENCH_KNOBS}, smoke))
        if self.boots[-1][0] == "upstream":
            env = {**env, "AF_NEUTRAL": "1"}
        else:
            env = {**{k: str(v.default) for k, v in reg.items()}, **env}
        for f in ("said", "exit_code"):
            if os.path.exists(f"{self.top}/{f}"):
                os.unlink(f"{self.top}/{f}")
        n = len(self.boots)
        sock = f"{self.top}/r{n}"
        os.mkdir(sock)
        p = subprocess.Popen([sys.executable, "-IS", os.path.join(HERE, "fakes/engine.py"), f"{sock}/engine.sock"], stdout=subprocess.DEVNULL,
                             env={**os.environ, "FAKE_STATE": self.top, "FAKE_ENV": json.dumps(env)})
        self.children.append(p)
        end = time.time() + 20
        while ec.health(f"{sock}/engine.sock") is None:
            if time.time() > end or p.poll() is not None:
                raise ab.Down("the fake engine did not start")
            time.sleep(0.02)
        knobs = {k: {"value": env.get(k, v.default), "off": v.off, "source": "x"} for k, v in reg.items()}
        on = lambda name: env.get(f"NC_{name}_SHADOW") != "0"           # a kind that is off is not in the log
        copies = {"pca_u8": on("FITQ2_PCA_U8"), **({"bet1a_n": 2} if on("PREFILL_BF16") else {}), **({"optc_n": 47, "optc_gib": 1.17} if on("FITQ2_OPTC") else {})}
        return {"engine": self.engine, "image": "i", "env_digest": "d", "started": f"boot {n}", "facts": {"rank0": {"rails": 2, **copies}, "rank1": {"rails": 2, **copies, **self.rank1.get(n, {})}}, "smoke_failed": False,
                "plan": {"passthrough": {k: {"value": v, "source": "x"} for k, v in env.items() if k.startswith("NC_")}, "settings": {"AF_RUN_DIR": {"value": sock, "source": "x"}, "AF_PROFILE": {"value": profile, "source": "x"}}, "knobs": knobs}}

    @classmethod
    def kill(cls):
        while cls.children:
            p = cls.children.pop()
            p.kill()
            p.wait()

    def capture(self, name):
        self.captures.append(name)
        return os.path.join(self.out, name)

    def node(self, what, *more):
        """env.sh with one process for both ranks and a folder for each. The real one runs in test_launcher.py"""
        p = self.children[-1] if self.children else None
        if what == "ended":
            code = 139
            with contextlib.suppress(OSError):
                with open(f"{self.top}/exit_code") as f:
                    code = int(f.read())
            if p is None:
                return ["0 unknown x", "1 unknown x"]
            try:
                p.wait(1)
            except subprocess.TimeoutExpired:
                return ["0 running 0", "1 running 0"]
            return ["0 exited 75 (it lost the other rank, start both again)", f"1 exited {code}"]
        if what == "kill":
            for _ in range(200):                    # in the middle of a file, also on a busy machine: hold the engine and look
                p.send_signal(signal.SIGSTOP)
                if any(x.split()[4] != "0" for x in self.files("list", f"{self.top}/sessions-check")):
                    break
                p.send_signal(signal.SIGCONT)
                time.sleep(0.01)
            FakePair.kill()
        if what == "said":
            with contextlib.suppress(OSError):
                with open(f"{self.top}/said") as f:
                    return [f"0 {x}" for x in f.read().splitlines()]
        return self.files(*more) if what == "files" else []

    @staticmethod
    def files(what, folder, nth=1, rank=None, before="inf"):
        out = []
        for r in (0, 1) if rank is None else (int(rank),):
            have = [(os.path.getsize(p), os.path.getmtime(p), p) for p in glob.glob(f"{folder}/rank{r}/*/*") if os.path.isfile(p)]
            seg, half = [x for x in have if "/seg/" in x[2]], [x for x in have if "/seg/" not in x[2]]
            old = sorted((x for x in seg if x[1] <= float(before)), reverse=True)
            if what == "list":
                out.append(f"files {r} {len(seg)} {sum(x[0] for x in seg)} {len(half)}")
            elif what == "drop":
                for x in have:
                    os.unlink(x[2])
            elif len(old) < int(nth):
                out.append(f"{what} {r} none")
            else:
                size, _, p = old[int(nth) - 1]
                with open(p, "r+b") as f:
                    if what == "cut":
                        f.truncate(size // 2)
                    else:
                        f.seek(size // 2)
                        f.write(b"x" * 64)
                out.append(f"{what} {r} {os.path.basename(p)} {size}")
        return out

    def stop(self):
        t0, p = time.time(), self.children.pop()
        p.terminate()
        code = p.wait(120)   # it writes files first, slowly on a busy machine
        said = [x[2:] for x in self.node("said") if "stopping" in x]
        self.stops.append(code)
        return 0, ["stop 2026-01-01", f"rank0 ended {code} after {time.time() - t0:.0f} s", *(f"rank0 {x}" for x in said), f"rank1 ended {code} after 1 s", "both 2 s"]

    def sampler(self):
        pair = self

        class S(metrics.Sampler):
            cooling = False

            def hottest(self):
                self.cooling = True
                try:
                    return super().hottest()
                finally:
                    self.cooling = False

            def between(self, t0, t1):
                if self.cooling:                    # one call of this is one visit, however long that takes on a busy machine
                    return []
                pair.lines["n"] = pair.lines.get("n", 0) + 1
                line = pair.lines.get(pair.lines["n"], "{} 8388608 61 2400 97 81 0x0 1")
                return [metrics.parse(line.format(r), t) for r in (0, 1) for t in (t0, t1)]
        return S(None)

    def guard_lines(self):
        return 0


class Bench(unittest.TestCase):
    """Whole runs: ab.py, real prompts, a real socket, an engine process that can crash. test_checks.py uses it too."""
    SUITES = ["prefill 4096 16384", "decode c1 c4", "exact 100 2048 repeat turns", "needle 4096", "score 3000"]

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="af-ab-", dir="/tmp")        # short enough for a socket path
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.addCleanup(FakePair.kill)
        FakePair.top, FakePair.boots, FakePair.captures, FakePair.lines, FakePair.engine = self.dir, [], [], {}, "engine-1"
        FakePair.asked, FakePair.gone, FakePair.stops, FakePair.rank1 = [], [], [], {}
        write(f"{self.dir}/knobs.def", KNOBS)
        write(f"{self.dir}/python", f'#!/bin/sh\nexec "{sys.executable}" "$@" --tokenizer words\n')
        os.chmod(f"{self.dir}/python", 0o755)

        def when(stream, m, now):
            stream.sent = m["sent"]
            return m["t"]
        self.swap(ec.Stream, "when", when)
        self.swap(suites.Case, "limit", property(lambda c: 15.0))
        self.swap(ab, "WARM_LIMIT", 15)
        self.sim()

    def swap(self, obj, name, value):
        old = obj.__dict__[name]
        setattr(obj, name, value)
        self.addCleanup(setattr, obj, name, old)

    def sim(self, **d):
        # hold: `mixed` and `burst 5` send requests while others write
        write(f"{self.dir}/sim.json", json.dumps({"stamp": True, "hold": [[3, 2400, 32, 1], [suites.RUNNING, 512, 32, 5]], "t0": time.time(), "arms": ["AF_FAST", "AF_NOTHING", "AF_WIDE", "AF_BOOT"],
                                                  "effects": {"AF_FAST": {"prefill": 0.05}, "AF_WIDE": {"prefill": 0.08}, "AF_BOOT": {"decode4": 0.1}}, "tokens": {"AF_WIDE": 40}, **d}))

    ARMS = {"fast": {"env": {"AF_FAST": 1}, "touches": ["prefill/*"]}, "nothing": {"env": {"AF_NOTHING": 1}, "touches": ["prefill/*"]}}
    BOOT = {"boot": {"env": {"AF_BOOT": 1}, "touches": ["decode/c4"]}}

    def go(self, *args, arms=None, cmd="run", expect=0, **matrix):
        write(f"{self.dir}/m.json", json.dumps({"name": "m", "profile": "sprint", "suites": self.SUITES, "arms": arms or self.ARMS, **matrix}))
        self.out = f"{self.dir}/out"
        text = io.StringIO()
        what = [] if "--resume" in args else [f"{self.dir}/m.json", "--out", self.out]
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            code = ab.main([cmd, *what, "--cool", "60:0", *args], pair_class=FakePair)
        self.text = text.getvalue()
        self.assertEqual(code, expect, self.text)
        return report.Result(self.out) if os.path.exists(f"{self.out}/run.json") else None

    @staticmethod
    def order(res, kind=None):
        return [r["arm"] for _, r in sorted(res.visits.items()) if kind in (None, r["kind"])]

    def ab(self, *args, expect=0):
        """Another command of ab.py on the results"""
        text = io.StringIO()
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            code = ab.main(list(args), pair_class=FakePair)
        self.assertEqual(code, expect, text.getvalue())
        return text.getvalue()

    def solo(self, *args, expect=0):
        self.out = f"{self.dir}/out"
        self.text = self.ab("solo", *args, "--cool", "60:0", "--out", self.out, expect=expect)


class Runs(Bench):
    def test_order_switching_and_decisions(self):
        res = self.go(arms={**self.ARMS, **self.BOOT})
        self.assertEqual(self.order(res, "speed"), ["base", "fast", "fast", "base", "nothing", "nothing", "base", "base", "boot", "boot", "base"])
        self.assertEqual([(i, r["arm"]) for i, r in sorted(res.visits.items()) if r["kind"] == "settle"], [(1, "base")], "the first round of the start that is shared is not counted")
        self.assertNotIn(1, [i for b in res.state["blocks"] for i in (b["before"], *b["arms"], b["after"])])
        self.assertEqual(sorted(self.order(res, "check")), ["base"] * 4 + ["boot", "fast", "nothing"])
        self.assertEqual([b[1] for b in FakePair.boots], [{}, {}, {"AF_BOOT": "1"}, {"AF_BOOT": "1"}, {}], "one start for all runtime arms, a restart for every other visit")
        self.assertEqual([b[2] for b in FakePair.boots], [True, False, False, False, False], "one smoke test")
        self.assertEqual({a: res.decision(a)[0] for a in res.run["arms"]}, {"fast": "KEEP", "nothing": "NO GAIN", "boot": "KEEP"}, self.text)
        self.assertIn("prefill/4096 +5.0%", res.decision("fast")[1])
        self.assertRegex(res.decision("boot")[1], r"^decode/c4 tok_s \+10.0%, decode/c4 whole_tok_s \+9.\d%$", "reading the prompts counts in the second number")
        self.assertRegex(self.text, r"decode/c4 +tok_s 111.7  whole_tok_s 10\d.\d\n")
        self.assertIn("settings of all KEEP arms, still to be tested together: AF_FAST=1 AF_BOOT=1", self.text)
        fast = [r for r in res.visits.values() if r["arm"] == "fast"]
        self.assertTrue(all(r["knobs"].get("AF_FAST") == "1" and r["epoch"] == 2 for r in fast), [(r["knobs"], r["epoch"]) for r in fast])
        x = res.exact("fast")
        self.assertEqual((x["equal"], x["stable"], x["unstable"], x["different"]), (4, 4, [], []))
        self.assertEqual(res.needles("fast"), [("needle/4096", 4, 4, 4)])
        self.assertEqual([s["mean"] for s in res.score("fast")], [0])
        self.assertIn("fast", report.table(res, True))

    def test_blocks_alternate(self):
        res = self.go("--blocks", "2", "--suites", "prefill 4096")
        self.assertEqual(self.order(res, "speed"), "base fast fast base nothing nothing base nothing nothing base fast fast base".split())
        self.assertEqual(res.effects("fast")[("prefill/4096", "tok_s")][2].blocks, 2)

    def test_slow_drift_is_removed_and_fast_drift_is_admitted(self):
        self.sim(drift=-0.0015)
        res = self.go("--suites", "prefill 4096x3")
        a, _, e = res.effects("fast")[("prefill/4096", "tok_s")]
        self.assertAlmostEqual(e.percent, 5.0, delta=1.0)
        self.assertEqual(res.decision("nothing")[0], "NO GAIN", self.text)
        shutil.rmtree(self.out)
        self.swap(metrics.Sampler, "hottest", lambda s: time.sleep(0.4))      # makes the visits long enough for a drift of 4% between controls
        self.sim(drift=0.04)
        res = self.go("--suites", "prefill 4096x3")
        self.assertEqual({res.decision(a)[0] for a in self.ARMS}, {"OPEN"}, self.text)
        self.assertIn("this run cannot tell, add a block", self.text)

    def test_first_round_of_an_engine_is_slow(self):
        """As on the real machine. It must not become a control, or every arm behind it looks faster."""
        self.sim(cold={"tokens": 38000, "by": -0.2}, effects={})
        res = self.go("--suites", "prefill 4096 16384")
        a, b, e = res.effects("fast")[("prefill/16384", "tok_s")]
        self.assertAlmostEqual(a, b, delta=0.01 * a, msg=self.text)
        self.assertEqual({res.decision(x)[0] for x in self.ARMS}, {"NO GAIN"}, self.text)
        first = res.visits[1]
        self.assertEqual(first["kind"], "settle")
        self.assertLess(first["runs"][-1]["metrics"]["tok_s"], 0.95 * a, "the test shows nothing if the first round is as fast as the others")

    def test_faster_here_and_perhaps_slower_there(self):
        arms = {"mixed": {"env": {"AF_FAST": 1}, "touches": ["prefill/*", "decode/*"]}}
        self.sim(effects={"AF_FAST": {"prefill": 0.05, "decode1": -0.03}})
        res = self.go("--suites", "prefill 4096", "decode c1", "exact 100", arms=arms)
        self.assertEqual(res.decision("mixed")[0], "MIXED", self.text)
        last = res.visits[res.state["blocks"][0]["after"]]  # the same run, but the second control is 3% slower
        got = next(x for x in last["runs"] if x["case"] == "decode/c1")["metrics"]
        got.update(tok_s=0.97 * got["tok_s"], whole_tok_s=0.97 * got["whole_tok_s"])
        last.pop("_medians", None)
        what, why = res.decision("mixed")
        self.assertEqual(what, "OPEN", why)
        self.assertRegex(why, r"prefill/4096 \+5.0%, but perhaps worse, add a block: decode/c1 tok_s -\d")

    def test_drift_in_cases_the_arm_cannot_touch(self):
        self.sim(effects={"AF_FAST": {"prefill": 0.03, "decode1": -0.05}})
        res = self.go("--suites", "prefill 4096", "decode c1")
        self.assertEqual(res.decision("fast")[0], "NO GAIN", self.text)
        self.assertIn("cases it cannot change moved as much", self.text)
        self.assertIn("moved, not touched", self.text)

    def test_other_tokens(self):
        self.sim(tokens={"AF_FAST": 17})
        res = self.go()
        what, why = res.decision("fast")
        self.assertEqual(what, "FAILED")
        self.assertIn("exact/100 gives other tokens than the control from token 17 on (4 of 4 cases differ)", why)
        self.assertEqual(self.order(res).count("fast"), 2, "one speed visit and one check, then the arm is given up")
        self.assertEqual(res.decision("nothing")[0], "NO GAIN", "the next arm is measured as usual")
        self.assertEqual(self.order(res, "check").count("base"), 3, "the control was asked once more before the arm was blamed")

    def test_numeric_arm_is_judged_by_likelihood_and_needles(self):
        arms = {"wide": {"env": {"AF_WIDE": 1}, "touches": ["prefill/*"]}}
        self.sim(nll={"AF_WIDE": 0.0005})
        res = self.go(arms=arms)
        self.assertEqual(res.decision("wide")[0], "KEEP", self.text)
        self.assertIn("0 of 4 compared cases have the control's tokens, first difference exact/100 at token 40", self.text)
        self.assertAlmostEqual(res.score("wide")[0]["mean"], 0.0005, places=6)
        for sim, want in (({"nll": {"AF_WIDE": 0.01}}, r"\+0.01000 nats per token less likely"), ({"blind": ["AF_WIDE"]}, "found 3 of 4 codes, the control 4")):
            shutil.rmtree(self.out)
            self.sim(**sim)
            res = self.go(arms=arms)
            self.assertEqual(res.decision("wide")[0], "FAILED", self.text)
            self.assertRegex(res.decision("wide")[1], want)

    def test_agreement_judges_knobs_of_the_decode_path(self):
        """Replies of such an arm differ from the control's. What counts is how often a token is the first choice of the prefill path."""
        arms = {"lanes": {"env": {"AF_LANES": 1}, "touches": ["decode/*"]}}
        run = lambda *more: self.go("--suites", "decode c4", "exact 100", "agree 1 8 2@5000", "score 3000 3000@3", *more, arms=arms)
        sim = {"effects": {"AF_LANES": {"decode": 0.06}}}
        self.sim(**sim, tokens={"AF_LANES": 0.004})
        res = run()
        self.assertEqual(res.decision("lanes")[0], "KEEP", self.text)
        got = {c: (round(a, 2), b) for c, a, b, _ in res.agree("lanes")}
        self.assertEqual(got, {"agree/1": (99.22, 100.0), "agree/8": (99.22, 100.0), "agree/2@5000": (99.22, 100.0)})
        self.assertEqual([s["case"] for s in res.score("lanes")], ["score/3000", "score/3000@3"])
        runs = [r for v in res.visits.values() for r in v["runs"] if r["suite"] == "score"]
        self.assertEqual(len({r["file"] for r in runs}), len(runs), "two texts of one visit share a file")
        for r in runs:
            self.assertAlmostEqual(sum(res.scores(r)["nll"]) / len(res.scores(r)["nll"]), r["mean_nll"], 9, r["case"])
        self.assertIn("agree/8: 99.22% of the reply is the first choice of the prefill path, control 100.00%", self.text)
        self.assertIn("can change tokens: AF_LANES=1 (DECODE_NUM)", self.text)
        shutil.rmtree(self.out)
        self.sim(**sim, tokens={"AF_LANES": 0.05})
        res = run()
        self.assertEqual(res.decision("lanes")[0], "FAILED", self.text)
        self.assertRegex(res.decision("lanes")[1], r"agree/1: 94.92% .* the control has 100.00%, allowed are 1.\d points less")

    def test_replies_at_a_temperature_are_read_by_the_prefill_path(self):
        """Greedy requests of several clients do not use the fused graphs, so agree cannot judge those."""
        arms = {"lanes": {"env": {"AF_LANES": 1}, "touches": ["decode/*"]}}
        run = lambda *more: self.go("--suites", "decode c4", "sampled 1x2 8", *more, arms=arms)
        sim = {"effects": {"AF_LANES": {"decode": 0.06}}, "wild": 9.0}
        self.sim(**sim)
        res = run("agree 1")
        self.assertEqual(res.decision("lanes")[0], "KEEP", self.text)
        self.assertEqual([(r["case"], r["rows"], r["impossible"], len(r["reply_nll"])) for r, *_ in res.sampled("lanes")], [("sampled/1", 512, 0, 2), ("sampled/8", 2048, 0, 8)])
        self.assertIn("sampled/8: 0 of 2048 tokens cannot come from sampling (0 unlikely ones looked at)", self.text)
        for older in (False, True):                                     # an engine without the gaps gives the same verdict
            shutil.rmtree(self.out)
            self.sim(**sim, tokens={"AF_LANES": 0.02}, no_score_gap=older)
            res = run()
            self.assertEqual(res.decision("lanes")[0], "FAILED", self.text)
            self.assertRegex(res.decision("lanes")[1], r"sampled/1: 12 of 512 tokens are so unlikely that sampling cannot give them, the control would have at most 3")

    def test_sampled_checks_every_gap_and_keeps_the_older_engine_path(self):
        pair = FakePair(self.dir, print)
        case = suites.sampled(1, tokens=128)
        prompt = list(range(1, 42))

        def run(wild, legacy=False):
            self.sim(tokens={"AF_LANES": 1}, wild=wild, no_score_gap=legacy)
            env = {"AF_LANES": "1", "AF_SCORE": "1", "AF_ALLOW_RUNTIME_KNOBS": "1"}
            plan = pair.boot("sprint", env, False)["plan"]
            sock = plan["settings"]["AF_RUN_DIR"]["value"] + "/engine.sock"
            return case.run(suites.Context(sock, {"sampled/1/0/0": prompt}, list), 0)[0]

        # All but the first token differ from the first choice. Only the older engine re-reads truncated prompts.
        new, old = run(9), run(9, legacy=True)
        self.assertEqual(new["reply_nll"], old["reply_nll"])
        self.assertEqual(new["prompt_tokens"], 2 * len(prompt) + 128)
        self.assertGreater(old["prompt_tokens"], new["prompt_tokens"])
        self.assertEqual((new["unlikely"], new["looked"], new["impossible"]), (127, 127, 127))
        self.assertEqual((old["unlikely"], old["looked"], old["impossible"]), (127, 80, 80))
        self.assertAlmostEqual(new["furthest"], 9 - suites.FLOOR)
        at_cut = run(suites.FLOOR)
        self.assertEqual((at_cut["unlikely"], at_cut["looked"], at_cut["impossible"], at_cut["furthest"]), (0, 0, 0, 0))
        allowed = run(suites.FLOOR + suites.LOOSE)
        self.assertEqual((allowed["unlikely"], allowed["looked"], allowed["impossible"]), (127, 127, 0))

    def test_sampled_takes_the_gaps_of_the_reply_and_refuses_unusable_ones(self):
        case, cut = suites.sampled(1, tokens=5), suites.FLOOR + suites.LOOSE
        above = lambda x: math.nextafter(x, math.inf)

        def drive(sock, streams, limit):
            streams[0].tokens, streams[0].done = [11, 12, 13, 14, 15], {"prompt_tokens": 3, "generated_tokens": 5}

        def run(gap):
            self.swap(ec, "command", lambda sock, name, limit, **kw: {"nll": [0, 0, 2, 4, 6, 8, 10], **({} if gap is None else {"gap": gap})} if name == "score" else {})
            return case.run(suites.Context("", {"sampled/1/0/0": [1, 2, 3]}, list), 0)[0]
        self.swap(ec, "drive", drive)
        self.swap(ec, "health", lambda sock: {"af_score_gap": 1})
        # Three tokens of prompt: the first two rows belong to them, however far from the first choice they are. The first and the last token of the
        # reply are ones that count, so that leaving out either changes a number
        r = run([80, 100, above(cut), suites.FLOOR, cut, 0, above(suites.FLOOR)])
        self.assertEqual((r["rows"], r["reply_nll"], r["unlikely"], r["looked"], r["impossible"]), (5, [6], 3, 3, 1))
        self.assertAlmostEqual(r["furthest"], suites.LOOSE)
        for bad in (None, [], [0] * 6, [0] * 8, [0] * 6 + [-1], [0] * 6 + [math.nan], [0] * 6 + [math.inf], [0] * 6 + [None], [0] * 6 + [True]):
            with self.subTest(bad), self.assertRaises(ec.Refused):
                run(bad)

    def test_a_gain_without_a_quality_test_is_no_keep(self):
        self.sim(effects={"AF_LANES": {"decode": 0.06}, "AF_WIDE": {"prefill": 0.08}})
        arms = {"lanes": {"env": {"AF_LANES": 1}, "touches": ["decode/*"]}, "wide": {"env": {"AF_WIDE": 1}, "touches": ["prefill/*"], "suites": ["prefill 4096", "score 3000"]}}
        res = self.go(arms=arms)
        self.assertEqual({a: res.decision(a)[0] for a in arms}, {"lanes": "OPEN", "wide": "OPEN"}, self.text)
        self.assertRegex(res.decision("lanes")[1], "quality was not tested here: agree$")
        self.assertRegex(res.decision("wide")[1], "quality was not tested here: needle$")

    def test_sheet_has_a_row_per_knob(self):
        self.go(arms={**self.ARMS, "wide": {"env": {"AF_WIDE": 1}, "touches": ["prefill/*"]}})
        rows = sheet.rows(sheet.Folders([self.out]), [])
        self.assertEqual([(r["knob"], r["advice"]) for r in rows], [("AF_WIDE=1", "YOUR DECISION"), ("AF_FAST=1", "TURN ON"), ("AF_NOTHING=1", "LEAVE OFF")])
        self.assertEqual((rows[0]["answers"], rows[0]["speed"][0]), ("yes, last digits while reading (PREFILL_NUM)", "reading 4K +8.0%, 16K +8.0%"))
        self.assertEqual(rows[0]["quality"], [("ok", "same tokens in 0 of 4 replies, other ones are allowed here"), ("ok", "likelihood of a text unchanged"), ("ok", "hidden codes found: 4 of 4 in 4K")])
        self.assertEqual((rows[2]["answers"], rows[2]["quality"][0], rows[2]["memory"]), ("no (SAME_BITS)", ("ok", "same tokens in 4 of 4 replies"), "8.0 and 8.0 GiB"))
        self.assertRegex(rows[2]["speed"][0], r"^no change above \d.\d%: reading 4K, 16K$")
        text = self.ab("sheet", self.out)
        self.assertTrue(text.startswith("FAKE ENGINE. These numbers are made up"), text)
        self.assertLessEqual(max(map(len, text.splitlines())), 220)
        self.assertIn("1 your decision, 1 turn on, 1 leave off", text)

    def test_runtime_arm_on_top_of_one_that_needs_a_start(self):
        """Switching alone would measure the second knob without the first."""
        self.sim(effects={"AF_NOTHING": {"prefill": 0.05}, "AF_FAST": {"prefill": 0.05}}, needs={"AF_NOTHING": "AF_BOOT"})
        res = self.go("--suites", "prefill 4096", "exact 100", arms={**self.ARMS, **self.BOOT, "on": {"env": {"AF_NOTHING": 1}, "touches": ["prefill/*"], "after": ["boot"]},
                                                        "both": {"env": {"AF_NOTHING": 1}, "touches": ["prefill/*"], "after": ["fast"]}})
        self.assertEqual({a: res.decision(a)[0] for a in res.run["arms"]}, {"fast": "KEEP", "nothing": "NO GAIN", "boot": "OPEN", "on": "KEEP", "both": "NO GAIN"}, self.text)
        self.assertEqual(res.decision("boot")[1], "nothing can be judged, no case ran that it changes")
        self.assertEqual([b[1] for b in FakePair.boots], [{}, {"AF_BOOT": "1"}, {}, {"AF_BOOT": "1"}, {"AF_BOOT": "1"}, {}])
        both = [r for r in res.visits.values() if r["arm"] == "both"]
        self.assertTrue(all((r["knobs"].get("AF_FAST"), r["knobs"].get("AF_NOTHING")) == ("1", "1") for r in both), both)
        control = [r for r in res.visits.values() if r["arm"] == "base" and r["group"] == both[0]["group"]]
        self.assertGreater(control[0]["runs"][0]["metrics"]["tok_s"], 3000, "the control of an arm has the settings below it")

    def test_control_that_varies_is_not_held_against_the_arm(self):
        self.sim(wobble=True)
        res = self.go("--suites", "prefill 4096", "exact 100 eight")
        self.assertEqual(res.exact("fast")["unstable"], ["exact/eight"])
        self.assertEqual(res.decision("fast")[0], "KEEP", self.text)
        self.assertIn("Not compared: 1, there the control itself varies: exact/eight", self.text)

    def test_too_few_comparable_replies(self):
        """Nothing was different, but nearly nothing was compared, so SAME_BITS is not shown."""
        self.sim(wobble="always")
        res = self.go("--suites", "prefill 4096", "exact 100 2048 eight")
        self.assertEqual(res.exact("fast")["stable"], 0, self.text)
        self.assertEqual(res.decision("fast")[0], "OPEN", self.text)
        self.assertRegex(res.decision("fast")[1], r"prefill/4096 \+\d.*only 0 of 4 replies could be compared")
        row = next(r for r in sheet.rows(sheet.Folders([self.out]), []) if r["knob"] == "AF_FAST=1")
        self.assertEqual((row["quality"][0], row["advice"]), (("open", "same tokens in 0 of 0 replies (4 not comparable)"), "MEASURE AGAIN"))

    def test_one_crash_is_repeated_two_end_the_arm(self):
        self.sim(crash={"knob": "AF_FAST", "times": 1, "tokens": 300})
        res = self.go()
        self.assertEqual(res.decision("fast")[0], "KEEP", self.text)
        self.assertEqual(len(FakePair.captures), 1)
        self.assertEqual(len(FakePair.boots), 2)
        lost = [r for r in res.visits.values() if "failed" in r]
        self.assertIn("the engine closed the connection", lost[0]["failed"])
        self.assertIn(f"visit {lost[0]['id']} (fast) was lost", self.text)
        for b in res.state["blocks"]:
            self.assertEqual(len({res.visits[i]["boot_id"] for i in (b["before"], *b["arms"], b["after"])}), 1, "a block never spans two starts of the engine")
        shutil.rmtree(self.out)
        os.unlink(f"{self.dir}/crash.count")
        self.sim(crash={"knob": "AF_FAST", "times": 9, "tokens": 300})
        res = self.go()
        self.assertEqual(res.decision("fast")[0], "FAILED")
        self.assertIn("the engine was lost twice", res.decision("fast")[1])
        self.assertEqual(res.decision("nothing")[0], "NO GAIN", self.text)

    def test_crash_and_hang_of_the_control(self):
        self.sim(crash={"knob": "base", "times": 1, "tokens": 200})
        res = self.go("--suites", "prefill 4096", "decode c1", "exact 100")
        self.assertEqual({a: res.decision(a)[0] for a in self.ARMS}, {"fast": "KEEP", "nothing": "NO GAIN"}, self.text)
        self.assertIn("rank 0 ended with code 75 (it lost the other rank, start both again), rank 1 ended with code 139", self.text)
        shutil.rmtree(self.out)
        self.sim(hang={"knob": "AF_NOTHING", "times": 1, "tokens": 700})
        res = self.go("--suites", "prefill 4096", "decode c1", "exact 100")
        self.assertIn("EngineStuck: no complete reply after 15 s", [r for r in res.visits.values() if "failed" in r][0]["failed"])
        self.assertIn("rank 0 still runs, rank 1 still runs", self.text)
        self.assertEqual({a: res.decision(a)[0] for a in self.ARMS}, {"fast": "KEEP", "nothing": "NO GAIN"}, self.text)

    def test_control_that_always_crashes_ends_the_run(self):
        self.sim(crash={"knob": "base", "times": 99, "tokens": 10})
        self.go("--suites", "prefill 4096", expect=1)
        self.assertIn("stopped: the control failed three times", self.text)
        self.assertIn("run --resume", self.text)

    def test_nobody_watches_a_node(self):
        real, made = FakePair.sampler, []

        def sampler(pair):
            made.append(real(pair))
            if len(made) <= blind[0]:                 # rank 1 sends nothing until the measurements are started again
                old = made[-1].between
                made[-1].between = lambda t0, t1: [s for s in old(t0, t1) if s.rank == 0]
            return made[-1]
        self.swap(FakePair, "sampler", sampler)
        blind = [1]
        res = self.go("--suites", "prefill 4096", "exact 100")
        self.assertEqual((len(made), res.decision("fast")[0]), (2, "KEEP"), self.text)
        first = res.visits[min(res.visits)]
        self.assertEqual((first["arm"], first["problems"]), ("base", ["rank 1 was not observed"]))
        shutil.rmtree(self.out)
        made.clear()
        blind = [99]
        res = self.go("--suites", "prefill 4096", "exact 100", expect=1)
        self.assertIn("stopped: rank 1 was not observed, so clocks, memory and other programs there are unknown", self.text)
        self.assertEqual((res.state["failed"], res.state["blocks"]), ({}, []), "no knob is blamed")

    def test_disturbed_visits_are_repeated(self):
        FakePair.lines = {3: "{} 8388608 88 2400 97 81 0x20 1", 5: "{} 8388608 61 2400 97 81 0x0 2", 7: "{} 8388608 61 2100 97 81 0x0 1"}
        res = self.go("--suites", "prefill 4096")
        text = "\n".join(x for r in res.visits.values() for x in r["disturbed"])
        for want in ("held back (software thermal)", "2 compute processes", "ran at 2100 MHz, in the control at 2400"):
            self.assertIn(want, text)
        self.assertEqual(len(self.order(res, "speed")), 7 + 3)
        self.assertEqual({a: res.decision(a)[0] for a in self.ARMS}, {"fast": "OPEN", "nothing": "NO GAIN"}, self.text)
        self.assertIn("Its tokens were not compared here: exact", res.decision("fast")[1])
        self.assertNotIn("NOTE", self.text)

    def with_copies(self, rank1, arms=None, **matrix):
        """A run whose arms may have other optional copies than the control. Says how often the engine was started"""
        before = len(FakePair.boots)
        FakePair.rank1 = {before + n: x for n, x in rank1.items()}
        shutil.rmtree(f"{self.dir}/out", ignore_errors=True)
        res = self.go("--suites", "prefill 4096", "decode c4", "exact 100", arms=arms or self.BOOT, allow_memory_change=True, **matrix)
        return res, len(FakePair.boots) - before

    def test_the_control_needs_all_optional_copies(self):
        few = {"optc_n": 26, "optc_gib": 0.49}
        res, n = self.with_copies({})
        self.assertEqual((res.decision("boot")[0], n), ("KEEP", 4), self.text)
        self.assertIn("optional copies in memory, BF16+INT8+u8: control 2+47+1 (1.17 GiB) on both ranks, arm 2+47+1 (1.17 GiB) on both ranks", self.text)
        for bad in (few, {"optc_gib": 0.91}, {"pca_u8": False}, {"bet1a_n": 0}):
            res, n = self.with_copies({1: bad})
            self.assertEqual((res.decision("boot")[0], n, self.order(res, "start"), self.order(res, "speed")), ("KEEP", 5, ["base"], ["base", "boot", "boot", "base"]), self.text)
            self.assertIn("the control does not have all optional copies", res.visits[1]["disturbed"][0])
            self.assertEqual((res.visits[1]["runs"], res.state["short"]), ([], []), "seen before anything was measured")
        self.assertIn("2+47+1 (1.17 GiB) on rank 0 and 0+47+1 (1.17 GiB) on rank 1. All are 2+47+1 (1.17 GiB) on both ranks", self.text)

    def test_a_control_that_never_has_all_copies_ends_and_says_so(self):
        """Three starts, then it is measured all the same. The second control is not started again for it, but gets its chance"""
        few = {"optc_n": 26, "optc_gib": 0.49}
        res, n = self.with_copies({i: few for i in range(1, 99)})
        self.assertEqual((n, self.order(res, "start"), self.order(res, "speed")), (6, ["base"] * 2, ["base", "boot", "boot", "base"]), self.text)
        word, why = res.decision("boot")
        self.assertEqual(word, "OPEN")
        self.assertRegex(why, r"^disturbed in every attempt, the control does not have all optional copies: .* 2\+26\+1 \(0.49 GiB\) on rank 1.*Measured all the same: decode/c4 tok_s \+10.0%")
        self.assertIn("control 2+47+1 (1.17 GiB) on rank 0 and 2+26+1 (0.49 GiB) on rank 1, arm 2+47+1 (1.17 GiB) on rank 0 and 2+26+1 (0.49 GiB) on rank 1", self.text)
        self.assertIn("NOTE, disturbed in every attempt: the control does not have all optional copies", self.text)
        row = sheet.rows(sheet.Folders([self.out]), [])[0]
        self.assertEqual((row["advice"], row["why"]), ("MEASURE AGAIN", "the control did not have all optional copies in memory"))
        self.assertIn("26+1 (0.49 GiB) on rank 1", " ".join(self.ab("sheet", self.out).split()))
        res, n = self.with_copies({i: few for i in (1, 2, 3)})
        self.assertEqual((n, res.decision("boot")[0], res.state["short"]), (6, "OPEN", []), "the second control had them")
        self.assertRegex(self.text, r"control 2\+47\+1 \(1.17 GiB\) on rank 0 and 2\+26\+1 \(0.49 GiB\) on rank 1 \(visit 3\); 2\+47\+1 \(1.17 GiB\) on both ranks \(visit \d+\), arm")

    def test_both_visits_of_an_arm_need_the_same_copies(self):
        few = {"optc_n": 12, "optc_gib": 0.23}
        res, n = self.with_copies({2: few, 3: few})
        self.assertEqual((n, res.decision("boot")[0]), (4, "KEEP"), "other ones than the control are allowed")
        self.assertIn("arm 2+47+1 (1.17 GiB) on rank 0 and 2+12+1 (0.23 GiB) on rank 1", self.text)
        res, n = self.with_copies({3: few})
        self.assertEqual((n, res.decision("boot")[0], self.order(res, "start")), (5, "KEEP", ["boot"]), self.text)
        self.assertIn("other optional copies than in visit 4 with the same settings: ", self.text)
        res, n = self.with_copies({3: few, 4: few, 5: few})
        self.assertEqual((n, res.decision("boot")[0], self.order(res, "speed")), (6, "OPEN", ["base", "boot", "boot", "base"]), self.text)
        self.assertIn("disturbed in every attempt, other optional copies than in visit 4", res.decision("boot")[1])

    def test_copies_that_are_switched_off_are_not_missing(self):
        """The control of vision is max without any of them. An arm may switch them off, too"""
        off = {f"NC_{x}_SHADOW": 0 for x in ("PREFILL_BF16", "FITQ2_OPTC", "FITQ2_PCA_U8")}
        res, n = self.with_copies({}, env=off)
        self.assertEqual((n, res.decision("boot")[0]), (4, "KEEP"), self.text)
        self.assertIn("control 0+0+0 (0.00 GiB) on both ranks, arm 0+0+0 (0.00 GiB) on both ranks", self.text)
        res, n = self.with_copies({}, arms={"boot": {**self.BOOT["boot"], "env": {"AF_BOOT": 1, **off}}})
        self.assertEqual((n, res.decision("boot")[0]), (4, "KEEP"), self.text)
        self.assertIn("control 2+47+1 (1.17 GiB) on both ranks, arm 0+0+0 (0.00 GiB) on both ranks", self.text)
        res, n = self.with_copies({1: {"pca_u8": False}}, env={"NC_FITQ2_OPTC_SHADOW": 0})
        self.assertEqual((n, res.decision("boot")[0], self.order(res, "start")), (5, "KEEP", ["base"]), "the others are still needed")
        self.assertIn("All are 2+0+1 (0.00 GiB) on both ranks", self.text)

    def test_a_folder_from_before_the_copies_were_compared_goes_on(self):
        real = ab.Runner.block

        def block(r, arm, b):
            if b and "copies" in r.st:
                raise KeyboardInterrupt
            return real(r, arm, b)
        self.swap(ab.Runner, "block", block)
        self.go("--suites", "decode c4", "exact 100", arms=self.BOOT, allow_memory_change=True, blocks=2, expect=130)
        ab.Runner.block = real
        state = ab.read_json(f"{self.out}/state.json")
        ab.write_json(f"{self.out}/state.json", {k: v for k, v in state.items() if k not in ("copies", "short")})
        FakePair.rank1 = {len(FakePair.boots) + 3: {"optc_n": 12, "optc_gib": 0.23}}
        res = self.go("--resume", self.out)
        self.assertEqual((len(res.state["blocks"]), res.decision("boot")[0], self.order(res, "start")), (2, "KEEP", ["boot"]), self.text)

    def test_where_the_copies_of_the_control_do_not_matter(self):
        few = {"optc_n": 8, "optc_gib": 0.14}
        res, n = self.with_copies({i: few for i in range(1, 99)}, any_copies="its preset has no room for them")
        self.assertEqual((n, res.decision("boot")[0]), (4, "KEEP"), self.text)
        res, n = self.with_copies({4: few}, any_copies="its preset has no room for them")
        self.assertEqual((n, res.decision("boot")[0], self.order(res, "start")), (5, "KEEP", ["base"]), "but both of its visits need the same ones")
        res, n = self.with_copies({1: few}, arms=self.ARMS)
        self.assertEqual((n, res.decision("fast")[0]), (1, "KEEP"), "arms that share a start with their control share its copies")
        self.assertNotIn("optional copies", self.text)

    def test_somebody_else_uses_the_engine(self):
        self.sim(foreign=1000)
        res = self.go("--suites", "prefill 4096")
        self.assertIn("somebody else used it", self.text)
        self.assertIn("NOTE, disturbed in every attempt", self.text)
        self.assertEqual(self.order(res).count("fast"), 6, "two visits with two repeats each")
        self.assertEqual({res.decision(a)[0] for a in self.ARMS}, {"OPEN"}, "numbers of a disturbed run decide nothing")
        self.assertRegex(res.decision("fast")[1], r"^disturbed in every attempt, the engine read .* Measured all the same: prefill/4096 \+5.0%$")

    def test_stored_prefix_in_a_cold_test(self):
        self.sim(sticky=True)
        self.go("--suites", "prefill 4096", expect=1)
        self.assertIn("tokens came from a stored prefix in a cold test", self.text)

    def test_refused_requests(self):
        self.sim(refuse=["AF_FAST"])
        res = self.go("--suites", "prefill 4096")
        self.assertIn("the engine refused a request: no page for the request", res.decision("fast")[1])
        self.assertEqual(res.decision("nothing")[0], "NO GAIN", self.text)

    def test_interrupted_and_resumed(self):
        old = ab.Runner.block
        calls = []

        def block(r, arm, b):
            calls.append(arm.name)
            if len(calls) == 2:
                r.visit(arm, arm, "speed", suites.expand(["prefill 4096"]))
                raise KeyboardInterrupt
            return old(r, arm, b)
        self.swap(ab.Runner, "block", block)
        self.go("--suites", "prefill 4096", "exact 100", arms={**self.ARMS, **self.BOOT}, expect=130)
        before = {k: v["t0"] for k, v in report.Result(self.out).visits.items()}
        FakePair.engine = "engine-2"                    # a newer build. The run goes on with its own
        FakePair.gone = ["engine-1"]
        self.go("--resume", self.out, expect=1)
        self.assertIn("no such engine", self.text)
        FakePair.gone = []
        for more in (("--arms", "fast"), ("--set", "AF_ENGINE=engine-2"), ("--suites", "quick"), ("--blocks", "2"), ("--restarts",)):
            self.go("--resume", self.out, *more, expect=2)
            self.assertIn("--resume goes on with the options of the first start", self.text)
        del FakePair.asked[:]
        res = self.go("--resume", self.out)
        self.assertEqual(set(FakePair.asked), {"engine-1"})
        self.assertIn("engine engine-1", self.text)
        self.assertEqual([b["arm"] for b in res.state["blocks"]], ["fast", "nothing", "boot"])
        self.assertEqual({k: res.visits[k]["t0"] for k in before}, before, "old records are kept")
        self.assertEqual(self.order(res, "check").count("fast"), 1, "checks are not repeated")
        self.assertEqual(res.decision("fast")[0], "KEEP", self.text)

    def test_resumed_after_the_default_cases_changed(self):
        """A run that goes on keeps the cases of its first start, or its blocks could not be compared. A folder that does not name them is an older one"""
        self.swap(suites, "PREFIX", 4096)
        real, begun = ab.Runner.block, []

        def block(r, arm, b):
            if b and not begun:
                begun.append(b)
                raise KeyboardInterrupt
            return real(r, arm, b)
        self.swap(ab.Runner, "block", block)
        other = {"defaults": {**suites.DEFAULTS, "decode": "c2", "fanout": "2 3"}, "sets": suites.SETS}
        for names, cases in ((other, ["decode/c2", "fanout/2", "fanout/3"]),
                             (None, ["decode/c1"] * 3 + ["decode/c4"] * 2 + ["decode/c8"] * 2 + ["fanout/1", "fanout/2", "fanout/4", "fanout/8"])):
            del begun[:]
            suites.stand_for(names or suites.OLDER)
            self.go(suites=["decode", "fanout", "exact 100"], arms={"fast": {"env": {"AF_FAST": 1}, "touches": ["fanout/*"]}}, blocks=2, expect=130)
            run = ab.read_json(f"{self.out}/run.json")
            self.assertEqual(run.pop("names"), suites.NAMES)
            ab.write_json(f"{self.out}/run.json", {**run, **({"names": names} if names else {})})
            res = self.go("--resume", self.out)
            speed = [[x["case"] for x in r["runs"]] for r in res.visits.values() if r["kind"] == "speed"]
            self.assertEqual((len(speed), [x for x in speed if x != cases]), (8, []))
            self.assertEqual((res.decision("fast")[0], res.skipped("fast")), ("KEEP", {}), self.text)
            self.assertEqual((suites.DEFAULTS, suites.SETS), (suites.NAMES["defaults"], suites.NAMES["sets"]), "only this run had them")
            shutil.rmtree(self.out)

    def test_budget(self):
        res = self.go("--suites", "prefill 4096", "exact 100", "--budget", "0.0001")
        self.assertIn("is used up", self.text)
        self.assertEqual(res.decision("fast"), ("OPEN", "not measured yet"))
        res = self.go("--resume", self.out)
        self.assertEqual(res.decision("fast")[0], "KEEP", self.text)

    def test_engine_without_commands(self):
        """Upstream's engine: every visit starts it again, no knob is sent, nothing is asked that it does not have."""
        res = self.go("--suites", "prefill 4096", "exact 100", profile="upstream", suites=["exact 100"], arms={"other": {"env": {"AF_ENGINE": "?"}, "touches": []}}, expect=1)
        self.assertIsNone(res)
        self.assertIn("needs --set other:AF_ENGINE=...", self.text)
        res = self.go("--suites", "prefill 4096", "exact 100", "--set", "other:AF_ENGINE=abc", profile="upstream", suites=["exact 100"],
                      arms={"other": {"env": {"AF_ENGINE": "?"}, "touches": []}})
        self.assertEqual(self.order(res, "speed"), ["base", "other", "other", "base"])
        self.assertTrue(all(b[1] == {} for b in FakePair.boots), FakePair.boots)
        self.assertEqual(len(FakePair.boots), 5, "the second check of the control needs an empty engine")
        self.assertEqual(res.decision("other"), ("SAME", "no speed differs"), self.text)
        shutil.rmtree(self.out)
        self.sim(effects={"AF_ENGINE": {"prefill": -0.05}})
        res = self.go("--suites", "prefill 4096", "--set", "other:AF_ENGINE=abc", profile="upstream", suites=["exact 100"], arms={"other": {"env": {"AF_ENGINE": "?"}, "touches": []}})
        self.assertEqual(res.decision("other"), ("MOVED", "no speed should differ: prefill/4096 -5.0%"), self.text)

    def test_ablation_speaks_about_the_part(self):
        self.sim(effects={"AF_FAST": {"prefill": 0.05}, "AF_WIDE": {"prefill": -0.05}}, tokens={})
        res = self.go("--suites", "prefill 4096", profile="sprint", env={"AF_FAST": 1, "AF_WIDE": 1, "AF_NOTHING": 1}, covers="max",
                      arms={"no-fast": {"env": {"AF_FAST": 0}}, "no-wide": {"env": {"AF_WIDE": 0}}, "no-nothing": {"env": {"AF_NOTHING": 0}}})
        self.assertIn("on in the control too, can change tokens: AF_WIDE=1 (PREFILL_NUM)", self.text)
        self.assertEqual({a: res.decision(a)[0] for a in res.run["arms"]}, {"no-fast": "NEEDED", "no-wide": "DROP", "no-nothing": "NO EFFECT"}, self.text)
        self.assertIn("settings of all DROP arms, still to be tested together: AF_WIDE=0", self.text)

    def test_presets_as_arms(self):
        self.go(profile="upstream", suites=["prefill 4096"], arms={"sprint": {"env": {"AF_PROFILE": "sprint"}}})
        self.assertEqual([b[0] for b in FakePair.boots], ["upstream", "sprint", "sprint", "upstream"])

    def test_missing_knob(self):
        arms = {**self.ARMS, "new": {"env": {"AF_FUTURE": 1}}}
        self.go("--suites", "prefill 4096", arms=arms, expect=1)
        self.assertIn("skipped, this engine has no AF_FUTURE", self.text)
        self.assertEqual(FakePair.boots, [])
        self.go("--arms", "new", arms=arms, cmd="plan")
        self.assertIn("  new needs AF_FUTURE", self.text)
        self.go("--suites", "prefill 4096", "--skip-missing", arms=arms)
        self.go("--set", "AF_FAST=77", arms=arms, expect=2)
        self.assertIn("outside [0, 4]", self.text)

    def test_every_speed_suite(self):
        """The cases with several clients: that they run, count their tokens right and give usable numbers."""
        self.swap(suites, "PREFIX", 4096)
        sent, real = [], ec.Stream.__init__

        def keep(stream, *a, **kw):
            real(stream, *a, **kw)
            sent.append(stream.body)
        self.swap(ec.Stream, "__init__", keep)
        res = self.go("--suites", "mixed 20000", "late 40000", "burst 5", "fanout 2 4", "sessions 2", "image 336 1540", "decode c2@6000 c4+direct c8+short c2+system c3+greedy",
                      arms={"nothing": {"env": {"AF_NOTHING": 1}, "touches": ["*"]}})
        rec = next(r for r in res.visits.values() if r["arm"] == "nothing")
        self.assertEqual([r["case"] for r in rec["runs"]],
                         ["mixed/20000", "late/40000", "burst/5", "fanout/2", "fanout/4", "sessions/2", "image/336", "image/1540", "decode/c2@6000", "decode/c4+direct", "decode/c8+short", "decode/c2+system", "decode/c3+greedy"])
        self.assertEqual((rec["problems"], rec["disturbed"]), ([], []))
        by = {r["case"]: r for r in rec["runs"]}
        self.assertEqual(by["fanout/4"]["cached_tokens"], 3 * 4096)
        self.assertGreater(by["sessions/2"]["cached_tokens"], 6 * 10000)
        self.assertEqual(by["decode/c2@6000"]["cached_tokens"], 2 * 4096)
        self.assertEqual([by[c]["generated_tokens"] for c in ("decode/c4+direct", "decode/c8+short", "decode/c2+system", "burst/5")], [4 * 256, 8 * 128, 2 * 256, 3 * 512 + 5 * 64])
        self.assertEqual([by[c]["cached_tokens"] for c in ("decode/c4+direct", "decode/c8+short", "decode/c2+system", "burst/5")], [0] * 4)
        m = by["burst/5"]["metrics"]
        self.assertLess(m["median_ttft_ms"], m["last_ttft_ms"])
        self.assertGreater(m["pause_ms"], 1000 * 100 / 2877, "the running replies stand still while a prompt is read")
        self.assertEqual({len(b["prompt_ids"]) > 1400: b.get("cache_before_suffix") for b in sent if b["max_tokens"] == 256 and b["temperature"]}, {False: 2, True: None},
                         "a direct request carries the hint of the HTTP server, one with a system prompt does not")
        greedy = {tuple(b["prompt_ids"]) for b in sent if b["max_tokens"] == 256 and b["temperature"] == 0}
        self.assertEqual([len(p) > 900 for p in greedy], [True] * 3, "the three clients of the greedy case, and nobody else, ask at temperature 0")
        self.assertEqual({b.get("cache_before_suffix") for b in sent if b["max_tokens"] in (128, 64) and b["temperature"] and b["seed"] < 1000 and len(b["prompt_ids"]) < 250}, {2})
        self.assertEqual({k: v for k, v in res.verdicts("nothing").items() if v != "FLAT"}, {}, self.text)
        self.assertEqual(res.skipped("nothing"), {}, "every number of every case can be judged")

    def test_solo(self):
        self.solo("turbo", "--suites", "long 20000", "decode c4", "mixed 20000", "--set", "AF_FAST=1")
        self.assertEqual(FakePair.boots, [("turbo", {"AF_FAST": "1"}, True)])
        self.assertIn("long/20000: 4 of 4 codes", self.text)
        self.assertRegex(self.text, r"decode/c4 +tok_s +111.7")
        self.assertNotIn("FAIL", self.text)
        shutil.rmtree(self.out)
        self.sim(crash={"knob": "base", "times": 1, "tokens": 100})
        self.solo("turbo", "--suites", "decode c4", expect=1)
        self.assertIn("FAIL  EngineDown", self.text)
        self.solo("nonsense", "--suites", "decode c4", expect=2)
        self.solo("turbo", "--suites", "decode c4", "--set", "AF_FUTURE=1", expect=2)

    def test_long_check(self):
        res = self.go("--suites", "long 20000")
        self.assertEqual(res.decision("fast")[0], "PASSED", self.text)

    def test_compare(self):
        self.go("--suites", "prefill 4096")
        shutil.move(self.out, f"{self.dir}/one")
        self.go("--suites", "prefill 4096 8192")
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            self.assertEqual(ab.main(["compare", f"{self.dir}/one", self.out]), 0)
        self.assertRegex(text.getvalue(), r"prefill/4096 +tok_s +2,877.0 +2,877.0 +\+0.0%")
        self.assertRegex(text.getvalue(), r"prefill/8192 +tok_s +- +2,877.0 +- +not in A\n")
        with contextlib.redirect_stderr(text):
            self.assertEqual(ab.main(["report", self.dir]), 2)


class Verdicts(unittest.TestCase):
    """report.py and sheet.py on made up folders: what happens to a number that some visits do not have. The first case was seen on the real pair on
    December 28: eight clients on upstream's engine never write at the same time."""
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="af-ab-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    @staticmethod
    def c8(whole, common=None, window=9.0):
        m = {"whole_tok_s": whole, "user_tok_s": 20.0, "ttft_ms": 9000.0, "last_ttft_ms": 22900.0, "accept_pct": 43.0}
        return {"suite": "decode", "case": "decode/c8", "generated_tokens": 8 * 512, "token_sha256": ["x"] * 8, "metrics": {**m, **({} if common is None else {"tok_s": common, "gap_p95_ms": 80.0, "window_s": window})}}

    @staticmethod
    def plain(case, **metrics):
        r = {"suite": case.split("/")[0], "case": case, "generated_tokens": 512, "token_sha256": ["x"], "metrics": metrics}
        if r["suite"] == "decode":
            r["metrics"] = {"tok_s": metrics["v"], "whole_tok_s": metrics["v"] * 0.95, "user_tok_s": metrics["v"], "window_s": 512 / metrics["v"]}
        return r

    def folder(self, control, arm, control2=None, arm2=None, touches=("*",), name="a", **run):
        """The visits as lists of repetitions: control, arm, arm, control"""
        d = tempfile.mkdtemp(dir=self.dir)
        host = {f"rank{r}": {"mem_avail_min_gib": 8.0} for r in (0, 1)}
        for i, (who, runs) in enumerate((("base", control), (name, arm), (name, arm if arm2 is None else arm2), ("base", control if control2 is None else control2)), 1):
            write(f"{d}/visit-{i:03d}.json", json.dumps({"id": i, "arm": who, "kind": "speed", "group": "g", "problems": [], "disturbed": [], "host": host, "t0": 100.0 * i, "t1": 100.0 * i + 50,
                                                         "runs": [{"rep": 0, "prompt_sha256": "p", **r} for r in runs]}))
        write(f"{d}/state.json", json.dumps({"blocks": [{"arm": name, "block": 0, "before": 1, "arms": [2, 3], "after": 4}], "failed": {}, "crashes": {}, "checked": {}, "next": 5}))
        write(f"{d}/run.json", json.dumps({"schema": 1, "matrix": "m", "profile": "sprint", "env": {}, "engine": "e", "started": "2026-12-28T16:32:16+00:00", "arms": {name: {
            "env": {"AF_X": "1"}, "base_env": {}, "touches": list(touches), "about": "", "same_bits": False, "runtime": False, "changes": [], "classes": ["DECODE_NUM"], "group": "g"}}, **run}))
        return report.Result(d)

    def sheet_speed(self, res):
        return " | ".join(sheet.rows(sheet.Folders([res.folder]), [])[0]["speed"])

    C1 = staticmethod(lambda v: Verdicts.plain("decode/c1", v=v))

    def test_an_arm_that_loses_the_overlap_is_no_keep(self):
        res = self.folder([self.C1(42), self.c8(120, 140)], [self.C1(44.1), self.c8(60)])
        word, why = res.decision("a")
        self.assertEqual(word, "MIXED", why)
        self.assertIn("worse: decode/c8 whole_tok_s -50.0%", why)
        self.assertIn("Not judged: decode/c8 tok_s (all clients wrote together for long enough only in 2 of 4 repetitions: 2 of the control, 0 of the arm)", why)
        self.assertRegex(report.table(res), r"decode/c8 +tok_s( +-){5} +not judged, all clients wrote together")
        self.assertRegex(report.table(res), r"decode/c8 +whole_tok_s +120.0 +60.0 +-50.0% .*LOSS")
        self.assertIn("from the question to the last word for 1 client +5.0%, 8 clients -50.0%", self.sheet_speed(res))
        self.assertIn("not judged: writing for 8 clients (all clients wrote together", self.sheet_speed(res))
        res = self.folder([self.c8(120, 140)], [self.c8(60)])
        self.assertEqual(res.decision("a")[0], "HURTS", "it was the only case")

    def test_a_control_without_overlap(self):
        """The shape of the run full-20261228-163216: the control never has it, one visit of the arm in one of two repetitions, and there only for a moment"""
        res = self.folder([self.c8(91.0), self.c8(93.2)], [self.c8(94.2), self.c8(94.7, 170.0, 0.2)], arm2=[self.c8(93.9), self.c8(95.5)])
        self.assertEqual(list(res.effects("a")), [("decode/c8", "whole_tok_s")])
        self.assertEqual(res.decision("a")[0], "KEEP")
        self.assertIn("Not judged: decode/c8 tok_s (all clients wrote together for long enough in no repetition)", res.decision("a")[1])
        self.assertIn("decode/c8 tok_s not comparable (0 of 2 visits)", report.table(res))
        res = self.folder([self.c8(60)], [self.c8(120, 140)])
        self.assertIn("decode/c8 whole_tok_s +100.0%", res.decision("a")[1])
        self.assertIn("only in 2 of 4 repetitions: 0 of the control, 2 of the arm)", res.decision("a")[1])

    def test_one_repetition_or_one_visit_without_overlap(self):
        good = [self.c8(120, 140), self.c8(118, 139)]
        for bad in (self.c8(60), self.c8(60, 139, 0.25)):
            res = self.folder(good, good, arm2=[self.c8(120, 140), bad])
            self.assertNotIn(("decode/c8", "tok_s"), res.effects("a"))
            self.assertIn("only in 7 of 8 repetitions", res.decision("a")[1])
            self.assertEqual(res.decision("a")[0], "OPEN", "one of two visits is much slower")
            res = self.folder(good, good, control2=[self.c8(120, 140), bad])
            self.assertIn(("decode/c8", "tok_s"), res.skipped("a"))
        res = self.folder(good, good)
        self.assertEqual((list(res.effects("a")), res.skipped("a"), res.decision("a")[0]), ([("decode/c8", "tok_s"), ("decode/c8", "whole_tok_s")], {}, "NO GAIN"))
        self.assertNotIn("ot judged", res.decision("a")[1] + self.sheet_speed(res))

    def test_the_window_is_measured_against_the_reply(self):
        """512 tokens at 20 tok/s take 25.6 s, a quarter of that is 6.4 s"""
        self.assertEqual([bool(suites.apart(self.c8(75, 100, w))) for w in (9.06, 6.5, 6.3, 0.25)], [False, False, True, True])
        self.assertIn("only 6.3 s", suites.apart(self.c8(75, 100, 6.3)))

    def test_folders_from_before_whole_tok_s(self):
        def old(r):
            r["metrics"].pop("whole_tok_s")
            return r
        res = self.folder([old(self.C1(42))], [old(self.C1(44.1))])
        self.assertEqual(res.decision("a"), ("KEEP", "decode/c1 tok_s +5.0%. Not judged: decode/c1 whole_tok_s (not recorded)"))
        res = self.folder([old(self.C1(42)), old(self.c8(1, 140))], [old(self.C1(44.1)), old(self.c8(1))])
        self.assertEqual(res.decision("a")[0], "OPEN")
        self.assertIn("decode/c1 tok_s +5.0%, but decode/c8 cannot be judged. Not judged: ", res.decision("a")[1])
        res = self.folder([old(self.c8(1, 140))], [old(self.c8(1))])
        self.assertEqual(res.effects("a"), {})
        self.assertRegex(res.decision("a")[1], "^nothing can be judged, no number of the cases it changes is usable. Not judged: decode/c8 tok_s .*; decode/c8 whole_tok_s")
        self.assertIn("not judged: writing for 8 clients", self.sheet_speed(res))
        self.assertEqual(sheet.rows(sheet.Folders([res.folder]), [])[0]["advice"], "MEASURE AGAIN")
        self.assertIn("not judged", report.table(res))
        for arm in (self.C1(42), self.C1(44.1)):        # an ablation that loses the number must not call the part useless
            res = self.folder([old(self.c8(1, 140)), old(self.C1(42))], [old(self.c8(1)), old(arm)], ablation=True)
            self.assertEqual(res.decision("a")[0], "OPEN")
        res = self.folder([self.c8(120, 140)], [self.c8(60)], ablation=True)
        self.assertEqual(res.decision("a")[0], "NEEDED")

    def test_a_number_that_falls_to_zero(self):
        mixed = lambda stream, prefill: self.plain("mixed/32768", stream_tok_s=stream, prefill_tok_s=prefill, gap_p95_ms=1.0)
        res = self.folder([mixed(50.0, 2000.0)], [mixed(0.0, 2100.0)])
        word, why = res.decision("a")
        self.assertEqual((word, why), ("MIXED", "better: mixed/32768 prefill_tok_s +5.0%; worse: mixed/32768 stream_tok_s -100.0%"))
        self.assertIn("LOSS", report.table(res, True))
        self.assertIn("-100.0%", self.sheet_speed(res))
        self.assertIn("nothing without it", self.sheet_speed(self.folder([mixed(50.0, 2000.0)], [mixed(0.0, 2100.0)], ablation=True)))
        res = self.folder([mixed(50.0, 2000.0)], [mixed(0.0, 2100.0)], arm2=[mixed(50.0, 2100.0)])
        self.assertEqual(res.decision("a")[0], "OPEN", "one of its two visits")
        res = self.folder([mixed(0.0, 2000.0)], [mixed(50.0, 2100.0)])
        self.assertIn("Not judged: mixed/32768 stream_tok_s (a value of 0 cannot be compared)", res.decision("a")[1])

    def test_names_come_from_every_visit(self):
        res = self.folder([self.C1(42)], [self.C1(42)], control2=[self.C1(42), self.plain("prefill/4096", tok_s=3000.0)])
        self.assertEqual(res.skipped("a"), {("prefill/4096", "tok_s"): "the case ran only in 1 of 4 visits: 1 of the control, 0 of the arm"})
        self.assertEqual(res.decision("a")[0], "OPEN", "it can change everything")
        res = self.folder([self.C1(42)], [self.C1(44.1)], control2=[self.C1(42), self.plain("prefill/4096", tok_s=3000.0)], touches=["decode/*"])
        self.assertEqual(res.decision("a"), ("KEEP", "decode/c1 tok_s +5.0%, decode/c1 whole_tok_s +5.0%. Not judged: prefill/4096 (the case ran only in 1 of 4 visits: 1 of the control, 0 of the arm)"))
        burst = lambda **m: self.plain("burst/5", last_ttft_ms=900.0, **m)
        res = self.folder([burst(pause_ms=100.0)], [burst(pause_ms=100.0)], arm2=[burst()])
        self.assertIn("burst/5 pause_ms (recorded only in 3 of 4 repetitions: 2 of the control, 1 of the arm)", res.decision("a")[1])

    def test_a_number_that_is_none(self):
        """NaN compares as false with everything, so it must not get as far as a verdict"""
        nan = float("nan")
        for control, arm in ((nan, 60), (120, nan), (float("inf"), 60)):
            res = self.folder([self.C1(42), self.c8(control, control)], [self.C1(44.1), self.c8(arm, arm)])
            self.assertEqual(res.decision("a")[0], "OPEN", (control, arm))
            self.assertIn("decode/c8 whole_tok_s (recorded only in 2 of 4 repetitions", res.decision("a")[1])

    def test_blocks_that_share_a_control(self):
        """before a a between a a after: the visit in the middle is one visit"""
        res = self.folder([self.c8(120, 140)], [self.c8(121)])
        for i in (5, 6, 7):
            res.visits[i] = {**json.loads(json.dumps(res.visits[(i - 1) % 3 + 1])), "id": i, "t0": 100.0 * i, "t1": 100.0 * i + 50}
        res.state["blocks"].append({"arm": "a", "block": 1, "before": 4, "arms": [5, 6], "after": 7})
        self.assertEqual([res.visits[i]["arm"] for i in range(1, 8)], ["base", "a", "a", "base", "a", "a", "base"])
        self.assertIn("only in 3 of 7 repetitions: 3 of the control, 0 of the arm", res.skipped("a")[("decode/c8", "tok_s")])

    def test_a_knob_for_the_start_touches_one_of_the_numbers(self):
        """Prompts that are read faster beside running replies move whole_tok_s of decode and not tok_s. That is no drift of the machine."""
        def runs(whole, stream):
            return [self.c8(whole, 140), self.plain("mixed/32768", stream_tok_s=stream, prefill_tok_s=2000.0)]
        touches = ["mixed/*", "decode/* whole_tok_s"]
        res = self.folder(runs(90, 50.0), runs(108, 55.0), touches=touches)
        self.assertEqual(res.decision("a"), ("KEEP", "decode/c8 whole_tok_s +20.0%, mixed/32768 stream_tok_s +10.0%"))
        self.assertEqual(res.verdicts("a")[("decode/c8", "tok_s")], "not touched")
        self.assertEqual(self.folder(runs(90, 50.0), runs(108, 55.0), touches=touches[:1]).decision("a")[0], "NO GAIN", "without that word it looks like drift")

    def test_compare_names_what_is_missing(self):
        a, b = self.folder([self.c8(91.0)], [self.c8(94.0)]), self.folder([self.C1(42), self.c8(100, 140)], [self.C1(42), self.c8(100, 140)])
        text = report.compare(a, b)
        self.assertRegex(text, r"decode/c8 +tok_s +- +140.0 +- +A: all clients wrote together for long enough in no repetition")
        self.assertRegex(text, r"decode/c8 +whole_tok_s +91.0 +100.0 +\+9.9%")
        self.assertRegex(text, r"decode/c1 +whole_tok_s +- +39.9 +- +not in A")
        text = report.compare(a, self.folder([self.c8(91.0)], [self.c8(94.0)], name="b"))
        self.assertRegex(text, r"\nonly in A: a\nonly in B: b$")

    def test_progress_and_solo_name_it_too(self):
        said = []
        r = ab.Runner.__new__(ab.Runner)
        r.say = said.append
        for x in (self.c8(75.0, 101.7), self.c8(91.0), self.c8(94.7, 170.0, 0.25)):
            r.progress(x)
        self.assertEqual([x.strip() for x in said], ["decode/c8        tok_s 101.7  whole_tok_s 75.0",
                                                     "decode/c8        tok_s -  whole_tok_s 91.0  (tok_s does not count, the first reply ended before the last one began)",
                                                     "decode/c8        tok_s 170.0  whole_tok_s 94.7  (tok_s does not count, all clients wrote together for only 0.2 s)"])
        res = self.folder([self.c8(91.0)], [self.c8(94.0)])
        res.run["arms"] = {}
        self.assertRegex(report.show(res), r"decode/c8 +tok_s +not counted, all clients wrote together")


class Watching(unittest.TestCase):
    def test_wait_for_both_nodes(self):
        line = "echo $r 8388608 61 2400 97 81 0x0 1"
        for script, want in ((f"r=0; {line}; sleep 0.3; r=1; {line}; sleep 20", []), (f"r=0; {line}; sleep 20", [1]), ("exit 3", [0, 1])):
            s = metrics.Sampler(["bash", "-c", script])
            self.addCleanup(s.close)
            t = time.time()
            self.assertEqual(s.wait(2), want, script)
            self.assertLess(time.time() - t, 3)
        self.assertEqual(metrics.Sampler(None).wait(9), [])

    def test_unobserved(self):
        at = lambda r, *ts: [metrics.parse(f"{r} 8388608 61 2400 97 81 0x0 1", t) for t in ts]
        self.assertEqual(metrics.unobserved(at(0, *range(100, 200)) + at(1, *range(101, 200, 9)), 100, 200), [])
        self.assertEqual(metrics.unobserved(at(0, *range(100, 160)), 100, 200), ["rank 0 was not observed for 41 s", "rank 1 was not observed"])
        self.assertEqual(metrics.unobserved(at(0, 105) + at(1, 105), 100, 102), [], "a line shortly after a short visit counts")


# ----------------------------------------------------------------------------------------------------------------------
@unittest.skipUnless(sys.platform == "linux" and shutil.which("flock") and shutil.which("setsid"), "needs Linux")
class ThroughTheLauncher(unittest.TestCase):
    """ab.py as a command on the fake pair of lab.py: start-arcflash.sh, env.sh, hang-capture.sh and prompts.py are the real ones."""
    def setUp(self):
        import lab
        self.lab = lab.Lab()
        self.addCleanup(self.lab.close)
        shutil.rmtree(self.lab.engine)
        knobs = KNOBS + 'AF_SKNOB(AF_SESSION_DIR, BOOT, "", "folder")\nAF_KNOB(AF_LOG_KNOBS, BOOT, FIX, 0, 1, 0, 1, "print knobs")\nAF_KNOB(AF_OP_RING, BOOT, SAME_BITS, 0, 0, 0, 1, "set by the launcher")\n'
        self.lab.engine = lab.make_dist(os.path.join(self.lab.repo, "arcflash/dist"), knobs=knobs)
        write(f"{self.lab.repo}/include/af_knobs.def", knobs)
        for r in (0, 1):
            write(f"{self.lab.state}/node{r}/processes", "4242\n")

    def sim(self, **d):
        self.lab.flag("sim.json", json.dumps({"scale": 0.01, "arms": ["AF_FAST", "AF_BOOT"], "effects": {"AF_FAST": {"prefill": 0.3}}, **d}))

    def ab(self, *args, expect=0, **kw):
        p = subprocess.run([sys.executable, f"{self.lab.repo}/arcflash/bench/ab.py", *args], env=self.lab.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=400, **kw)
        self.text = p.stdout
        if p.returncode != expect:
            for x in sorted(glob.glob(f"{self.lab.repo}/arcflash/results/*/start-*.txt"))[-1:]:
                with open(x) as f:
                    self.text += f.read()[-3000:]
        self.assertEqual(p.returncode, expect, self.text)
        got = sorted(glob.glob(f"{self.lab.repo}/arcflash/results/*/state.json"))
        return report.Result(os.path.dirname(got[-1])) if got else None

    def matrix(self, arms, **d):
        write(f"{self.lab.dir}/m.json", json.dumps({"name": "m", "profile": "sprint", "suites": ["prefill 16384x2", "decode c4", "exact 100 2048 repeat", "needle 4096", "score 3000"], "arms": arms, **d}))
        return f"{self.lab.dir}/m.json"

    def test_run(self):
        self.sim(crash={"knob": "AF_BOOT", "times": 1, "tokens": 400, "code": 75})
        m = self.matrix({"fast": {"env": {"AF_FAST": 1}, "touches": ["prefill/*"]}, "boot": {"env": {"AF_BOOT": 1}, "touches": ["decode/*"], "suites": ["prefill 16384", "decode c4"]}})
        self.ab("plan", m)
        self.assertIn("about", self.text)
        self.assertEqual(self.lab.runs(), [], "a plan starts nothing")
        res = self.ab("run", m, "--cool", "60:5")
        self.assertEqual(res.decision("fast")[0], "KEEP", self.text)
        self.assertRegex(self.text, r"visit \d+ \(boot\) was lost: EngineDown")
        lost = next(r for r in res.visits.values() if "failed" in r)
        self.assertIn("rank 0 ended with code 75 (it lost the other rank, start both again), rank 1 still runs", lost["failed"])
        self.assertTrue(os.path.exists(f"{res.folder}/{lost['capture']}/summary.txt"), os.listdir(res.folder))
        rec = next(r for r in res.visits.values() if r["arm"] == "fast")
        self.assertEqual((rec["settings"]["AF_HOST"], rec["settings"]["AF_WATCHDOG"], rec["knobs"]["AF_FAST"]), ("127.0.0.1", "0", "1"))
        self.assertEqual(rec["problems"] + rec["disturbed"], [])
        self.assertEqual((rec["host"]["rank0"]["gpu_mhz_p50"], rec["host"]["rank1"]["processes"]), (2400, 1), rec["host"])
        self.assertGreater(rec["host"]["rank1"]["mem_avail_min_gib"], 100)
        self.assertTrue(rec["boot"]["rank0"], "the facts of the start are in the record")
        sent = [a for _, a in self.lab.runs()]
        self.assertTrue(all("AF_ALLOW_RUNTIME_KNOBS=1" in a and "AF_SCORE=1" in a for a in sent))
        self.assertEqual(sum("AF_FAST=1" in a for a in sent), 0, "a runtime knob is switched, not started")
        self.assertEqual({n for n, a in self.lab.runs() if "AF_BOOT=1" in a}, {0, 1})
        self.ab("report", res.folder, "--all")
        self.assertIn("ttft_ms", self.text)

    def test_stop_check(self):
        """The stop check with the real commands on both nodes: stop, exit codes, kill, damage, removal."""
        folder = [f"{self.lab.state}/node{r}/home/.cache/arcflash-m5/sessions-check" for r in (0, 1)]
        self.sim(disk={"write": 0.3})
        with open(f"{self.lab.repo}/arcflash/local.sh", "a") as f:
            f.write("AF_STOP_WAIT=20\n")            # twelve files take 3.6 s, the 2 s of the other tests are for engines without files
        self.ab("stop", "sprint", "--fill", "60000")
        self.assertIn("PASSED: both ranks stopped by themselves", self.text)
        self.assertRegex(self.text, r"stop with a full pool  \d+ s in all, rank 0 \d+ s with code 0, rank 1 \d+ s with code 0")
        self.assertRegex(self.text, r"damaged by us          rank 0 rank0/seg/\S+ cut in half, rank 1 rank1/seg/\S+ 64 bytes changed")
        self.assertIn("rank 0 [session] a stored prefix could not be read (damaged)", self.text)
        self.assertEqual([f for d in folder for _, _, x in os.walk(d) for f in x], [])
        self.assertTrue(all(os.path.isdir(d) for d in folder))
        env = lambda *a: subprocess.run(["bash", f"{self.lab.repo}/arcflash/bench/env.sh", *a], env=self.lab.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
        write(f"{self.lab.state}/node0/home/precious.afs", "x")
        self.assertIn("refused 0", env("files", "drop", f"{self.lab.state}/node0/home"))
        self.assertTrue(os.path.exists(f"{self.lab.state}/node0/home/precious.afs"), "only a folder with the name of the check")
        self.assertEqual(env("ended").splitlines(), ["0 unknown x", "1 unknown x"])
        for label, ends in ((None, 0), ("engine-1", 137)):          # a container that only has the same name is left alone
            for r in (0, 1):
                self.lab.container(r, "arcflash-m5", label=label)
            self.assertEqual(env("kill").count("arcflash-m5 is not ours"), 0 if label else 2)
            self.assertEqual([self.lab.containers(r)["arcflash-m5"]["State"]["ExitCode"] for r in (0, 1)], [ends, ends], label)

    def test_presets_and_interruption(self):
        self.sim()
        m = self.matrix({"sprint": {"env": {"AF_PROFILE": "sprint"}, "touches": ["*"]}}, profile="upstream", suites=["prefill 16384", "decode c1", "exact 100"])
        p = subprocess.Popen([sys.executable, f"{self.lab.repo}/arcflash/bench/ab.py", "run", m], env=self.lab.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        end = time.time() + 120
        while len(glob.glob(f"{self.lab.repo}/arcflash/results/*/visit-*.json")) < 2 and time.time() < end and p.poll() is None:
            time.sleep(0.1)
        p.send_signal(signal.SIGINT)
        out, _ = p.communicate(timeout=120)
        self.assertEqual(p.returncode, 130, out)
        folder = re.search(r"--resume (\S+)", out)[1]
        res = self.ab("run", "--resume", folder)
        self.assertEqual([b["arm"] for b in res.state["blocks"]], ["sprint"])
        neutral = ["AF_NEUTRAL=1" in a for n, a in self.lab.runs() if n == 0]
        self.assertIn(True, neutral)
        self.assertIn(False, neutral)
        self.assertFalse(any("AF_NEUTRAL=1" in a and "AF_SCORE=1" in a for _, a in self.lab.runs()))


if __name__ == "__main__":
    unittest.main()
