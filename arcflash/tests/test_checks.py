"""The checks that judge correctness: crosstalk, paused, the strict matrix, the stop with session files. Runs with planted faults against the
fake engine. Each fault has to be found and named, and a healthy engine has to pass."""
import contextlib
import io
import json
import os
import shutil
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_ab  # noqa: E402
from test_ab import FakePair, ab, af_config, ec, mx, prompts, report, sheet, suites  # noqa: E402


class CodeWords(unittest.TestCase):
    def test_every_code_word_is_another_one(self):
        words = [prompts.code_word(i) for i in range(480)]
        self.assertEqual(len(set(words)), 480)
        self.assertFalse(set(prompts.COLOURS) & {x.lower() for w in words for x in w.split("-")})

    def test_prompts_hold_their_word_and_nobody_elses(self):
        t = prompts.Words()
        case = suites.expand(["crosstalk 8 24 prefix image quit queued"])[0]
        ids = {k: prompts.build(t, w) for k, w in case.wants.items()}
        words = {t.encode_text(prompts.code_word(w["word"]))[0]: k for k, w in case.wants.items() if "word" in w}
        self.assertEqual(len(words), 8 + 24 + 8 + 8 + 2, "and the request before prefix and the long prompt of queued")
        for k, p in ids.items():
            p = p if isinstance(p, list) else p["ids"]
            self.assertEqual([words[i] for i in p if i in words], [k], k)
            self.assertEqual(p[-2:], t.empty_thinking_block(), "the reply begins without thinking, or its few tokens would not reach the code word")
        self.assertGreater(len(ids["crosstalk/opener"]), 16384 + 1024, "longer than one chunk of the engine")
        a, b = ids["crosstalk/8+prefix/0"], ids["crosstalk/8+prefix/1"]
        self.assertGreaterEqual(next(i for i, (x, y) in enumerate(zip(a, b)) if x != y), suites.COMMON, "the common part comes first")
        (h, w, colour), = ids["crosstalk/8+image/1"]["images"]
        self.assertEqual((h, w, [round(255 * x) for x in colour]), (336, 448, list(prompts.COLOURS["green"])))
        sizes = [len(ids[f"crosstalk/8/{i}"]) for i in range(8)]
        self.assertLess(min(sizes), 30)
        self.assertGreater(max(sizes), 2900)

    def test_words_of_the_suites(self):
        for bad in ("crosstalk prefix", "crosstalk 1", "crosstalk 8 other", "crosstalk 65", "crosstalk 64 63 62 61 60 59 58 57", "paused c1", "paused 100@3"):
            with self.assertRaises(ValueError, msg=bad):
                suites.expand([bad])
        self.assertEqual(ab.width(suites.expand(["crosstalk 24"])[0]), 8)


class Crosstalk(test_ab.Bench):
    ARMS = {"nothing": {"env": {"AF_NOTHING": 1}}}
    ALL = "crosstalk 8 12 prefix quit image queued"

    def entry(self, res, arm, case):
        rec = [r for r in res.visits.values() if r["arm"] == arm and r["kind"] in ("check", "solo")][-1]
        return next(r for r in rec["runs"] if r["case"] == case)

    def test_a_healthy_engine_passes(self):
        self.swap(suites, "SHM", self.dir)                              # other tests run at the same time and have pictures in the common directory
        res = self.go("--suites", self.ALL)
        self.assertEqual(res.decision("nothing"), ("PASSED", "only checks were asked for"), self.text)
        got = {r["case"]: (r["asked"], r["right"], r.get("left", 0), len(r.get("wrong", []))) for r, _ in res.talks("nothing")}
        self.assertEqual(got, {"crosstalk/alone": (29, 29, 0, 0), "crosstalk/alone+image": (8, 8, 0, 0), "crosstalk/8": (24, 24, 0, 0), "crosstalk/12": (36, 36, 0, 0),
                               "crosstalk/8+prefix": (24, 24, 0, 0), "crosstalk/8+quit": (16, 16, 8, 0), "crosstalk/8+image": (24, 24, 0, 0),
                               "crosstalk/8+queued": (27, 27, 0, 0)}, self.text)
        self.assertTrue(all(not r["problems"] and not r["disturbed"] for r in res.visits.values()), self.text)
        self.assertEqual(self.entry(res, "nothing", "crosstalk/8+prefix")["cached_tokens"], 24 * 2048, "the common part is stored before every burst, so each prompt is read in two pieces")
        self.assertIn("crosstalk/8+quit: 16 of 16 replies have their own code word, 8 clients left halfway", self.text)
        self.assertEqual([f for f in os.listdir(suites.SHM) if f.startswith("nc_img_ab_")], [], "the pictures are gone")

    EVERY = ("crosstalk 8 prefix quit image queued", "needle 32768", "exact 100 turns eight", "agree 1 8", "sampled 8", "paused 32768")

    def test_replies_that_the_model_ends_by_itself(self):
        """As the real model does with a short answer. The engine stops at the end token, whatever was asked for."""
        self.sim(ends=9)
        self.solo("sprint", "--suites", *self.EVERY)
        self.assertNotIn("FAIL", self.text)
        self.assertNotIn("tokens instead of", self.text)
        self.assertIn("crosstalk/8: 24 of 24 replies have their own code word", self.text)
        self.assertEqual(self.entry(report.Result(self.out), "base", "agree/8")["rows"], 8 * 9, "only what was written counts")

    def test_replies_that_are_cut_off(self):
        self.sim(ends=9, cut=True)
        self.solo("sprint", "--suites", *self.EVERY, expect=1)
        for case, of in (("crosstalk/8", 32), ("needle/32768", 96), ("exact/turns", 64), ("exact/eight", 128), ("agree/8", 256), ("sampled/8", 256), ("paused/32768", 64)):
            self.assertIn(f"FAIL  {case}: 9 tokens instead of {of}", self.text)

    def test_a_short_reply_spoils_a_speed_case(self):
        self.sim(ends=9)
        self.solo("sprint", "--suites", "decode c1x1", expect=1)
        self.assertIn("FAIL  decode/c1: 9 tokens instead of 512", self.text)

    def test_mixed_prompts_are_found(self):
        self.sim(mixed=["AF_NOTHING"])
        res = self.go("--suites", self.ALL)
        what, why = res.decision("nothing")
        self.assertEqual(what, "FAILED", self.text)
        self.assertRegex(why, r"^crosstalk/8: PROMPTS MIXED, \d+ of 24 replies have a wrong code word. The first: burst \d, request \d \(\d+ tokens\) should say \S+ and has the word of request \d$")
        self.assertNotIn("THE CONTROL MIXES PROMPTS", self.text)
        self.assertEqual(self.order(res, "check"), ["base", "base", "nothing", "base"], "the control is asked again before the arm is blamed")

    def test_mixed_pictures_are_found(self):
        self.sim(swapped="AF_NOTHING")
        res = self.go("--suites", "crosstalk 8 image")
        self.assertRegex(" ".join(res.decision("nothing")), r"^FAILED crosstalk/8\+image: PROMPTS MIXED, \d+ of 24 replies .* should say \S+ (\w+) and has '\S+ (?!\1)\w+", self.text)

    def test_other_tokens_with_the_right_word_prove_nothing(self):
        self.sim(wobble=True)
        res = self.go("--suites", "crosstalk 8")
        self.assertEqual(res.decision("nothing")[0], "PASSED", self.text)
        r = self.entry(res, "nothing", "crosstalk/8")
        self.assertEqual((r["right"], len(r["wrong"]), len(r["other"])), (24, 0, 24))
        self.assertEqual(r["other"][0]["at"], 1, "the code word is the first token of the fake engine")
        self.assertIn("24 of 24 replies have their own code word, 24 of the right ones have other tokens than alone (not proven either way)", self.text)

    def test_the_defect_of_upstreams_engine(self):
        """The control is an engine without any ArcFlash command. Its defect is shown, and the arm with the correction is not blamed for it."""
        self.sim(mixed=["-AF_ORDERED_UPLOAD"], in_pieces=True)
        res = self.go("--suites", "crosstalk 8 24 prefix quit", profile="upstream", suites=["exact 100"], arms={"sprint": {"env": {"AF_PROFILE": "sprint"}}})
        self.assertEqual([b[0] for b in FakePair.boots], ["upstream", "upstream", "sprint"])
        self.assertRegex(self.text, r"THE CONTROL MIXES PROMPTS. crosstalk/8\+prefix: PROMPTS MIXED, \d+ of 24")
        self.assertRegex(" ".join(res.decision("sprint")), r"^PASSED only checks were asked for. The control mixes prompts, this arm does not: \d+ of 24 replies in crosstalk/8\+prefix$")
        shutil.rmtree(self.out)
        self.sim(mixed=["-AF_ORDERED_UPLOAD"])
        self.solo("upstream", "--suites", "crosstalk 8", expect=1)
        self.assertRegex(self.text, r"FAIL  crosstalk/8: PROMPTS MIXED, \d+ of 24")
        shutil.rmtree(self.out)
        self.solo("sprint", "--suites", "crosstalk 8")
        self.assertIn("crosstalk/8: 24 of 24 replies have their own code word", self.text)

    def test_an_engine_that_cannot_repeat_a_word_shows_nothing(self):
        self.sim(deaf=True)
        res = self.go("--suites", "crosstalk 8")
        self.assertEqual(res.decision("nothing"), ("OPEN", "crosstalk shows nothing, only 0 of 8 prompts get their own code word even when sent alone"), self.text)

    def test_an_engine_without_pictures(self):
        self.sim(no_vision=True)
        res = self.go("--suites", "crosstalk 8 image")
        self.assertEqual(res.decision("nothing")[0], "PASSED", self.text)
        self.assertIn("crosstalk/8+image: not run, the engine said: this model has no vision tower", self.text)


class Paused(test_ab.Bench):
    ARMS = {"yield": {"env": {"AF_PREFILL_YIELD": 4}, "touches": ["late/*"]}}
    SUITES = ["paused 60000"]

    def setUp(self):
        super().setUp()
        self.swap(suites, "pace", lambda n: 0.01)

    def sim(self, **d):
        super().sim(**{"scale": 0.01, "yield": "AF_PREFILL_YIELD", **d})

    def test_pauses_that_change_nothing(self):
        res = self.go()
        self.assertEqual(res.decision("yield")[0], "PASSED", self.text)
        run = res.talks("yield")[0][0]
        self.assertTrue(all(run["during"]), run["during"])
        self.assertEqual((run["shift"], run["differs_at"], run["from_row"], run["wrong"]), (0, None, None, []))
        self.assertRegex(self.text, r"paused/60000: read with pauses \+0.000000 nats per token over 59999 tokens .* the same reply. Short requests answered meanwhile: [1-6] and [1-6] of 6")

    def test_a_paused_prompt_that_reads_worse(self):
        self.sim(paused={"nll": 0.01, "tokens": 5})
        res = self.go()
        self.assertEqual(res.decision("yield"), ("FAILED", "paused/60000: read with pauses the text got +0.01000 nats per token less likely than undisturbed, allowed is 0.002"), self.text)
        self.assertEqual(sheet.quality(res, "yield"), [("bad", "likelihood of a 60,000 prompt read with pauses +0.01000")])
        shutil.rmtree(self.out)
        self.sim(paused={"nll": 0.0005, "tokens": 5})
        res = self.go()
        self.assertEqual(res.decision("yield")[0], "PASSED", self.text)
        self.assertIn("another reply from token 5 on (not proven either way)", self.text)

    def test_nothing_was_paused(self):
        self.sim(**{"yield": "AF_WIDE"})
        res = self.go()
        self.assertEqual(res.decision("yield"), ("OPEN", "paused/60000 shows nothing, no short request was answered while the prompt was being read"), self.text)
        self.assertEqual(sheet.quality(res, "yield"), [("open", "paused/60000 shows nothing, no short request was answered while the prompt was being read")])

    def test_a_gain_needs_this_check(self):
        self.sim(scale=0, effects={"AF_PREFILL_YIELD": {"prefill": 0.05}})
        res = self.go("--suites", "late 40000", "prefill 40000", "score 3000", "needle 4096")
        self.assertRegex(" ".join(res.decision("yield")), r"^OPEN .*quality was not tested here: paused$")


class Strict(test_ab.Bench):
    """The knobs of class SAME_BITS, bit by bit. AF_FAST and AF_NOTHING are switched, the four others need a start and share it."""
    ARMS = {"fast": {"env": {"AF_FAST": 1}}, "nothing": {"env": {"AF_NOTHING": 1}, "touches": ["crosstalk/alone"]},
            **{f"b{i}": {"env": {f"AF_B{i}": 1}, "group": "start"} for i in range(1, 5)}}
    SUITES = ["exact 100 2048 repeat turns", "score 3000", "crosstalk 4"]
    EXTRA = {"strict": True, "env": {"AF_STRICT_SUMS": 1}, "groups": {"start": {"together": True}}}

    def setUp(self):
        super().setUp()
        self.knobs(test_ab.KNOBS + 'AF_KNOB(AF_STRICT_SUMS, GRAPH, PREFILL_NUM, 0, 0, 0, 1, "sums in a fixed order")\n' +
                   "".join(f'AF_KNOB(AF_B{i}, BOOT, SAME_BITS, 0, 0, 0, 1, "needs a restart")\n' for i in range(1, 5)))

    def knobs(self, text):
        test_ab.write(f"{self.dir}/knobs.def", text)

    def sim(self, **d):
        super().sim(**{"noise": 1e-6, **d})

    def go(self, *args, **more):
        return super().go(*args, **{**self.EXTRA, **more})

    def words(self, res):
        return {a: res.decision(a)[0] for a in res.run["arms"]}

    def test_every_knob_is_proven(self):
        """The sums of this engine depend on the order, so without the switch no likelihood would be the same twice."""
        res = self.go()
        self.assertEqual(self.words(res), dict.fromkeys(self.ARMS, "PROVEN"), self.text)
        self.assertEqual(self.order(res), ["base", "base", "fast", "nothing", "b1+b2+b3+b4"], "off against off comes first, and the four share a start")
        self.assertEqual([b[1] for b in FakePair.boots], [{"AF_STRICT_SUMS": "1"}, {"AF_STRICT_SUMS": "1", **{f"AF_B{i}": "1" for i in range(1, 5)}}])
        self.assertEqual({r["kind"] for r in res.visits.values()}, {"strict"}, "no speed is measured")
        self.assertIn("off against off: equal in 6 cases. Requests that run together: 12 of 12 replies the same", self.text)
        self.assertRegex(self.text, r"At half the speed it would be about 0\.\d h\nOne knob with other bits in a shared start costs up to 5 more starts to find it, about \d+ minutes")
        self.assertIn("in one start with b2, b3, b4", res.decision("b1")[1])
        self.assertIn("6 PROVEN, 0 DIFFERENT, 0 NOT COMPARED of 6 arms", self.text)

    def test_the_knob_that_changes_a_bit_is_named(self):
        self.sim(nll={"AF_B3": 1e-8}, tokens={"AF_FAST": 17})
        res = self.go()
        self.assertEqual(self.words(res), {**dict.fromkeys(self.ARMS, "PROVEN"), "fast": "DIFFERENT", "b3": "DIFFERENT"}, self.text)
        self.assertEqual(res.decision("fast")[1], "exact/100: other tokens from number 17 on")
        self.assertRegex(res.decision("b3")[1], r"^score/3000: the likelihood of token 1 is 1e-08 instead of 0.0, 2999 of 2999 differ$")
        self.assertEqual(self.order(res), "base base fast base nothing b1+b2+b3+b4 base b1+b2 b3 b4".split(),
                         "the control again before a knob is blamed, then halves. The second one does not have to run together, because the first one was equal")
        self.assertEqual(len(FakePair.boots), 6, "two of the plan and four to find b3, the plan says up to five")

    def test_off_against_off_differs(self):
        self.sim(restless=True)
        res = self.go(expect=1)
        self.assertEqual(self.order(res), ["base", "base"], "nothing else is started")
        self.assertEqual(self.words(res), dict.fromkeys(self.ARMS, "NOT COMPARED"), self.text)
        self.assertRegex(self.text, r"off against off: DIFFERENT, score/3000: the likelihood of token 1 is \S+ instead of \S+, 2999 of 2999 differ")
        self.assertIn("stopped: off against off differs, so a difference says nothing about a knob", self.text)

    def test_one_start_that_differs_from_the_next(self):
        """The control gives other bits after a new start, with nothing wrong in any knob. No knob may be blamed, and no hours may be spent on taking the arms apart."""
        self.sim(noise=0, by_start=1e-9)
        res = self.go()
        self.assertEqual(self.words(res), {"fast": "PROVEN", "nothing": "PROVEN", **{f"b{i}": "NOT COMPARED" for i in range(1, 5)}}, self.text)
        self.assertEqual(self.order(res), ["base", "base", "fast", "nothing", "b1+b2+b3+b4", "base"])
        self.assertRegex(res.decision("b1")[1], r"^the control gave other bits too when it ran again, score/3000: ")

    def test_requests_that_run_together_prove_nothing(self):
        """Their steps depend on when they arrive. Other tokens there are not the fault of a knob, and the same tokens are no proof."""
        arms = {"fast": self.ARMS["fast"], "nothing": {"env": {"AF_NOTHING": 1}, "touches": ["crosstalk/4"]}}
        for wobble, off, on in ((False, 12, 12), (True, 0, 0), ("AF_NOTHING", 12, 0)):
            self.sim(wobble=wobble)
            res = self.go(arms=arms, groups={})
            self.assertEqual(self.words(res), {"fast": "PROVEN", "nothing": "NOT COMPARED"}, self.text)
            self.assertIn("it acts only where requests run together, and there not even equal settings have to give equal bits. "
                          f"{on} of 12 replies had the control's tokens, no prompts were mixed", res.decision("nothing")[1])
            self.assertIn(f"Requests that run together: {off} of 12 replies the same", self.text)
            self.assertEqual(self.order(res), ["base", "base", "fast", "nothing"])
            shutil.rmtree(self.out)

    def test_a_knob_with_which_pictures_are_refused(self):
        self.sim(no_vision="AF_NOTHING")
        arms = {"nothing": {"env": {"AF_NOTHING": 1}}}
        res = self.go("--suites", "exact 100", "crosstalk 2 image", arms=arms, groups={})
        self.assertEqual(res.decision("nothing"), ("DIFFERENT", "crosstalk/2+image: refused, but not with the knob off: this model has no vision tower"), self.text)
        shutil.rmtree(self.out)
        res = test_ab.Bench.go(self, "--suites", "crosstalk 2 image", arms=arms)
        self.assertEqual(res.decision("nothing"), ("FAILED", "crosstalk/2+image: refused, but not by the control: this model has no vision tower"), self.text)

    def test_mixed_prompts_are_no_proof(self):
        self.sim(mixed=["AF_NOTHING"])
        res = self.go("--arms", "fast,nothing")
        self.assertEqual(self.words(res), {"fast": "PROVEN", "nothing": "DIFFERENT"}, self.text)
        self.assertIn("PROMPTS MIXED", res.decision("nothing")[1])

    def test_a_difference_only_together(self):
        self.sim(tokens={"AF_B1+AF_B3": 5})
        res = self.go("--arms", "b1,b2,b3,b4")
        self.assertEqual(self.words(res), dict.fromkeys(["b1", "b2", "b3", "b4"], "DIFFERENT"), self.text)
        self.assertEqual(res.decision("b2")[1], "only together with b1, b3, b4: exact/100: other tokens from number 5 on")

    def test_a_knob_that_ends_the_engine(self):
        self.sim(crash={"knob": "AF_B2", "times": 99, "tokens": 300})
        res = self.go("--arms", "b1,b2,b3")
        self.assertEqual(self.words(res), {"b1": "PROVEN", "b2": "NOT COMPARED", "b3": "PROVEN"}, self.text)
        self.assertRegex(res.decision("b2")[1], "^the engine was lost twice: ")

    def test_an_engine_without_the_switch(self):
        self.knobs(test_ab.KNOBS)
        arms = {"fast": self.ARMS["fast"]}
        self.go(arms=arms, groups={}, expect=1)
        self.assertIn("this engine has no AF_STRICT_SUMS. Without it two runs of the same input do not have to give the same bits", self.text)
        self.assertEqual(FakePair.boots, [])
        self.go(arms=arms, groups={}, cmd="plan")
        self.assertRegex(self.text, r"(?s)order: the control twice, then every arm once.*this engine has no AF_STRICT_SUMS")

    def test_a_missing_knob_and_rounded_numbers(self):
        self.sim(rounded=True)
        res = self.go("--suites", "score 3000", arms={"fast": self.ARMS["fast"], "new": {"env": {"AF_FUTURE": 1}}}, groups={})
        self.assertEqual(res.decision("new"), ("NOT COMPARED", "this engine has no AF_FUTURE"))
        self.assertEqual(res.decision("fast")[0], "NOT COMPARED", self.text)
        self.assertIn("the engine prints rounded numbers", res.decision("fast")[1])

    def test_paused_and_resumed(self):
        old, seen = ab.Runner.part, []

        def part(r, arms, *more, **known):
            seen.append([a.name for a in arms])
            if len(seen) == 4:
                raise ab.Pause
            return old(r, arms, *more, **known)
        self.sim(tokens={"AF_B3": 5})
        self.swap(ab.Runner, "part", part)
        res = self.go()
        self.assertIn("paused. Go on with", self.text)
        self.assertEqual({w for w in self.words(res).values()}, {"PROVEN", "NOT COMPARED"})
        self.assertIn("was not taken apart yet", res.decision("b1")[1])
        n = len(res.visits)
        res = self.go("--resume", self.out)
        self.assertEqual(self.words(res), {**dict.fromkeys(self.ARMS, "PROVEN"), "b3": "DIFFERENT"}, self.text)
        self.assertEqual(self.order(res)[n:], ["b1+b2", "b3", "b4"], "what was compared is not run again")

    def test_mistakes_in_a_strict_matrix(self):
        for arms, more, want in (({"a": {"env": {"AF_WIDE": 1}}}, {}, "can change tokens"), ({"a": {"env": {"AF_FAST": 1}, "group": "start"}}, {}, "nothing to share"),
                                 ({"a": {"env": {"AF_FAST": 1}, "group": "x"}}, {}, "no group"), (None, {"suites": ["prefill 100"]}, "no numbers to compare"),
                                 ({"a": {"env": {"AF_B1": 1, "AF_ORDER": "b"}, "group": "start"}, "b": {"env": {"AF_B2": 1, "AF_ORDER": "c"}, "group": "start"}}, {}, "shares a start with a")):
            self.go(arms=arms, expect=2, **more)
            self.assertIn(want, self.text)

    def test_every_same_bits_knob_is_in_the_shipped_matrix(self):
        reg = test_ab.af_config.load_registry(os.path.join(test_ab.REPO, "include/af_knobs.def"))
        m = test_ab.mx.load("strict", reg)
        self.assertEqual(test_ab.mx.unproven(m, reg), ([], []))
        self.assertLess(ab.estimate(m, m.arms)["minutes"], 100, "there has to be room to take a start apart within two hours")
        self.assertEqual(m.missing, [] if "AF_STRICT_SUMS" in reg else ["AF_STRICT_SUMS"])
        m.leaves_out.popitem()
        self.assertTrue(test_ab.mx.unproven(m, reg)[0])


class Stop(test_ab.Bench):
    """ab.py stop: a full pool, session files, a kill and damaged files."""
    def sim(self, **disk):
        super().sim(disk={"write": 0.15, **disk})

    def stop(self, *args, expect=0):
        self.out = f"{self.dir}/out"
        self.text = self.ab("stop", "sprint", "--out", self.out, *args, expect=expect)
        if not os.path.exists(f"{self.out}/stop.json"):
            return None
        with open(f"{self.out}/stop.json") as f:
            return json.load(f)

    def left(self):
        return [os.path.join(d, f) for d, _, files in os.walk(f"{self.dir}/sessions-check") for f in files]

    def test_a_healthy_engine_passes(self):
        d = self.stop()
        self.assertEqual(d["result"][0], "PASSED", self.text)
        s = d["steps"]
        self.assertEqual((s["fill"]["right"], s["again"]["right"], s["after the kill"]["right"]), (12, 12, 14), self.text)
        self.assertEqual(s["again"]["restores"], 12)
        self.assertGreater(s["kill"]["jobs"], 0, "the kill hits a file that is being written")
        self.assertGreater(sum(x["unfinished"] for x in s["kill"]["files"].values()), 0)
        self.assertEqual(sum(x["unfinished"] for x in s["start 3"]["files"].values()), 0)
        self.assertEqual([(x["rank"], x["what"]) for x in s["damage"]["files"]], [(0, "cut"), (1, "flip")])
        self.assertEqual((len(s["after the kill"]["computed"]), s["after the kill"]["restore_failures"]), (2, 2), "the two damaged ones are computed again")
        self.assertTrue(all(e.get("AF_SESSION_DISK") == "1" for _, e, _ in FakePair.boots), FakePair.boots)
        self.assertEqual((len(FakePair.boots), FakePair.stops), (3, [0, 0]))
        self.assertEqual(self.left(), [], "a passed check leaves no files")
        for x in ("PASSED: both ranks stopped by themselves", "stop with a full pool", "12 of 12 code words right, 0 wrong", "cut in half", "could not be read (damaged)"):
            self.assertIn(x, self.text)
        self.assertIn("PASSED", self.ab("report", self.out))

    def test_a_damaged_file_that_gives_the_word_of_another_prompt(self):
        self.sim(trust=True, says=[prompts.Words().encode_text(prompts.code_word(5))[0]])
        d = self.stop(expect=1)
        self.assertEqual(d["result"][0], "FAILED")
        self.assertRegex(d["result"][1], rf"after the kill: 2 of 14 replies have a wrong code word. The first: stop/\d+ should say \S+ and says '{prompts.code_word(5)}")
        self.assertTrue(self.left(), "the files stay for a look")

    def test_a_damaged_file_that_is_used_without_a_word(self):
        self.sim(trust=True)
        self.assertEqual(self.stop(expect=1)["result"], ["FAILED", "a damaged file was used: every prompt came from disk again, and the engine reported nothing"], self.text)
        self.sim(silent=True)
        shutil.rmtree(self.out)
        self.assertEqual(self.stop()["result"][0], "PASSED", "computed again without a word is right too")

    def test_no_file_to_damage(self):
        """Then no file was damaged, so an engine that says nothing has done nothing wrong."""
        real = FakePair.files
        self.swap(FakePair, "files", staticmethod(lambda what, folder, nth=1, rank=None, before="inf": [f"{what} {rank} none"] if what in ("cut", "flip") else real(what, folder, nth, rank, before)))
        self.assertEqual(self.stop(expect=1)["result"], ["OPEN", "there were not enough files to damage one on each rank"], self.text)

    def test_half_written_files_that_stay(self):
        self.swap(ab.stopcheck, "SETTLE", 1)
        self.sim(leftovers=True)
        self.assertRegex(self.stop(expect=1)["result"][1], r"half written files are still there after a start: rank [01] \d")

    def test_a_stop_that_does_not_come_to_its_end(self):
        self.sim(stop=143)
        d = self.stop(expect=1)
        self.assertEqual(d["result"][0], "CUT OFF", self.text)
        self.assertRegex(d["result"][1], r"the stop with a full pool: rank 0 ended with code 143 after \d+ s")
        self.assertGreater(d["steps"]["stop"]["rank0"]["unwritten"], 0)
        self.assertIn("prefixes not written", self.text)

    def test_nothing_to_check(self):
        self.stop("--fill", "12000", expect=2)
        self.assertEqual(FakePair.boots, [])
        self.assertIn("at least 49152 tokens", self.text)
        test_ab.Bench.sim(self, no_disk=True)
        self.stop(expect=1)
        self.assertIn("this engine keeps no session files: its health reply has no session_disk", self.text)
        with open(f"{self.dir}/knobs.def") as f:
            text = f.read()
        test_ab.write(f"{self.dir}/knobs.def", text.replace("AF_SESSION_DISK", "AF_ELSE"))
        FakePair.boots.clear()
        self.stop(expect=1)
        self.assertEqual(FakePair.boots, [])
        self.assertIn("this engine has no AF_SESSION_DISK, so there are no session files to check. Nothing was started", self.text)

    def test_the_engine_is_lost(self):
        test_ab.Bench.sim(self, disk={}, crash={"knob": "base", "tokens": 100, "code": 139})
        d = self.stop(expect=1)
        self.assertEqual(d["result"][0], "FAILED")
        self.assertIn("rank 0 ended with code 75 (it lost the other rank, start both again), rank 1 ended with code 139", d["result"][1])


class Sheet(test_ab.Bench):
    """The page for the owner: one row per knob, whatever part of the runs exists."""
    def rows(self, *folders, every=False):
        return {r["knob"]: r for r in sheet.rows(sheet.Folders(list(folders)), sheet.later(af_config.load_registry(ab.registry_path(None))) if every else [])}

    def run_as(self, name, **kw):
        res = self.go("--suites", "prefill 4096", "exact 100 2048", **kw)
        os.rename(self.out, f"{self.dir}/{name}")
        return f"{self.dir}/{name}", res

    def test_values_of_one_knob_share_a_row(self):
        self.sim(effects={"AF_FAST": {"prefill": 0.05}})
        a, _ = self.run_as("a", arms={"one": {"env": {"AF_FAST": 1}, "touches": ["prefill/*"]}, "two": {"env": {"AF_FAST": 2}, "touches": ["prefill/*"]}})
        got = self.rows(a)
        self.assertEqual(len(got), 1)
        row, = got.values()
        self.assertEqual((row["advice"], len(row["others"])), ("TURN ON", 1))
        self.assertRegex(row["others"][0], r"^AF_FAST=[12] faster \(\+5.0%\)$")

    def test_the_newer_run_counts_if_it_measured_something(self):
        a, _ = self.run_as("a")
        self.sim(effects={})
        b, _ = self.run_as("b")
        self.assertEqual(self.rows(a)["AF_FAST=1"]["advice"], "TURN ON")
        self.assertEqual(self.rows(b, a)["AF_FAST=1"]["advice"], "LEAVE OFF")
        for name, d in (("run", {"started": "2099-01-01T00:00:00"}), ("state", {"blocks": [], "checked": {}})):
            with open(f"{b}/{name}.json") as f:
                old = json.load(f)
            test_ab.write(f"{b}/{name}.json", json.dumps({**old, **d}))
        self.assertEqual(self.rows(a, b)["AF_FAST=1"]["advice"], "TURN ON", "an interrupted run does not hide the finished one")
        self.assertEqual(self.rows(b)["AF_FAST=1"]["advice"], "NOT MEASURED YET")

    def strict(self, name, arms, *args, **more):
        test_ab.write(f"{self.dir}/knobs.def", test_ab.KNOBS + 'AF_KNOB(AF_STRICT_SUMS, GRAPH, PREFILL_NUM, 0, 0, 0, 1, "sums in a fixed order")\n')
        res = self.go(*args, arms=arms, suites=["exact 100"], strict=True, env={"AF_STRICT_SUMS": 1}, **more)
        os.rename(self.out, f"{self.dir}/{name}")
        return f"{self.dir}/{name}", res

    def test_what_counts_as_proven(self):
        """A result of the strict matrix is good for the knobs that were switched there, in the engine that ran."""
        self.sim(effects={"AF_FAST": {"prefill": 0.05}, "AF_NOTHING": {"prefill": 0.05}}, tokens={"AF_NOTHING": 5})
        arms = {n: {"env": {k: 1}, "touches": ["prefill/*"]} for n, k in (("fast", "AF_FAST"), ("nothing", "AF_NOTHING"))}
        speed, _ = self.run_as("speed", arms=arms)
        self.sim(tokens={"AF_NOTHING": 5})
        arms = {n: {"env": d["env"]} for n, d in arms.items()}
        first = lambda *more: {k: r["quality"][0] for k, r in self.rows(speed, *more).items()}
        good, _ = self.strict("good", arms)
        self.assertEqual(first(good), {"AF_FAST=1": ("ok", "PROVEN: the same numbers with it on and off"),
                                       "AF_NOTHING=1": ("bad", "DIFFERENT bits: exact/100: other tokens from number 5 on")})
        self.assertEqual(self.rows(speed, good)["AF_FAST=1"]["why"], "faster, proven to give the same numbers")

        both, _ = self.strict("both", {"both": {"env": {"AF_FAST": 1, "AF_NOTHING": 1}}})
        self.assertEqual(first(both)["AF_FAST=1"], ("open", "bits not compared: other bits together with AF_NOTHING=1, which of them does it is not known"), "not the fault of AF_FAST")
        self.assertEqual(first(good, both)["AF_FAST=1"][0], "ok", "the run of the single knob says more")

        base, _ = self.strict("base", {"x": {"env": {"AF_BOOT": 1}, "group": "g"}}, groups={"g": {"base": {"AF_FAST": 1}}})
        self.assertNotIn("PROVEN", str(first(base)["AF_FAST=1"]), "the control had it on too, so nothing was compared")
        self.assertEqual(self.rows(base)["AF_BOOT=1"]["quality"], [("ok", "PROVEN: the same numbers with it on and off")])

        cut, _ = self.strict("cut", arms)
        with open(f"{cut}/state.json") as f:
            state = json.load(f)
        test_ab.write(f"{cut}/state.json", json.dumps({**state, "strict": {**state["strict"], "visits": []}}))
        self.assertEqual(first(good, cut)["AF_FAST=1"][0], "ok", "a newer run that was cut short hides nothing")
        self.assertEqual(first(cut)["AF_FAST=1"], ("open", "bits not compared: not run yet"))

        with open(f"{good}/run.json") as f:
            run = json.load(f)
        test_ab.write(f"{good}/run.json", json.dumps({**run, "engine": "engine-0"}))
        self.assertEqual(first(good)["AF_FAST=1"], ("open", "bits not compared: PROVEN only in another build of the engine (engine-0)"))

    def test_every_moment_of_a_run(self):
        """The page and the report after every file that a run writes, as if it had been cut off there."""
        self.sim(tokens={"AF_NOTHING": 5}, **{"yield": "AF_PREFILL_YIELD", "scale": 0})
        kinds = {"speed": ({"suites": ["prefill 4096", "score 3000", "crosstalk 2 image", "paused 4096"]}, {"yield": {"env": {"AF_PREFILL_YIELD": 4}, "touches": ["prefill/*"]}}),
                 "strict": ({"suites": ["exact 100", "score 3000"], "strict": True, "env": {"AF_STRICT_SUMS": 1}}, self.ARMS)}
        write, seen = ab.write_json, []

        def cut(path, d):
            write(path, d)
            top = f"{self.dir}/cut-{len(seen)}"
            shutil.copytree(os.path.dirname(path), top)
            seen.append(top)
        self.swap(ab, "write_json", cut)
        for name, (more, arms) in kinds.items():
            test_ab.write(f"{self.dir}/knobs.def", test_ab.KNOBS + 'AF_KNOB(AF_STRICT_SUMS, GRAPH, PREFILL_NUM, 0, 0, 0, 1, "sums in a fixed order")\n')
            n = len(seen)
            self.go(arms=arms, **more)
            shutil.rmtree(self.out)
            words = set()
            for top in seen[n:]:
                got = self.rows(top)
                if os.path.exists(f"{top}/run.json") and os.path.exists(f"{top}/state.json"):
                    self.assertEqual(len(got), len(arms), top)
                    words |= {r["advice"] for r in got.values()}
                    self.ab("report", top)
                self.ab("sheet", top, "--all", "--html", f"{self.dir}/page.html")
            self.assertIn("NOT MEASURED YET", words)
            self.assertGreater(len(words), 1, name)

    def test_folders_that_hold_nothing(self):
        os.mkdir(f"{self.dir}/empty")
        self.solo("sprint", "--suites", "exact 100")
        text = self.ab("sheet", f"{self.dir}/empty", self.out, f"{self.dir}/none")
        for x in ("no result yet", "one visit without a comparison, no row", f"{self.dir}/empty: left out", f"{self.dir}/none: left out"):
            self.assertIn(x, text)

    def test_failed_and_untested(self):
        self.sim(tokens={"AF_FAST": 5}, effects={"AF_WIDE": {"prefill": 0.08}})
        a, _ = self.run_as("a", arms={"fast": {"env": {"AF_FAST": 1}, "touches": ["prefill/*"]}, "wide": {"env": {"AF_WIDE": 1}, "touches": ["prefill/*"]}})
        got = self.rows(a)
        self.assertEqual((got["AF_FAST=1"]["advice"], got["AF_FAST=1"]["why"], got["AF_FAST=1"]["speed"]), ("DO NOT USE", "a check failed, see quality", ["not measured, a check failed first"]))
        self.assertEqual(got["AF_FAST=1"]["quality"][0], ("bad", "same tokens in 0 of 2 replies, it must not change any"))
        self.assertEqual((got["AF_WIDE=1"]["advice"], got["AF_WIDE=1"]["why"]), ("MEASURE AGAIN", "faster, but a quality check is missing"))
        self.assertIn(("open", "NOT TESTED: codes hidden in a long prompt"), got["AF_WIDE=1"]["quality"])

    def test_no_memory_left(self):
        FakePair.lines = {n: "{} 2097152 61 2400 97 81 0x0 1" for n in range(1, 99)}
        a, _ = self.run_as("a")
        self.assertEqual((self.rows(a)["AF_FAST=1"]["advice"], self.rows(a)["AF_FAST=1"]["why"]), ("DO NOT USE", "only 2.0 GiB stay free, 3 are needed"))

    def test_the_example_with_everything(self):
        """The whole page once: single knobs, the strict run, the full set, a run cut short, the stop check."""
        import sheet_example
        top = f"{self.dir}/x"
        with contextlib.redirect_stdout(io.StringIO()):
            out = sheet_example.Example().make(top)
        got = self.rows(*out, every=True)
        want = {"AF_MOE_M128=2": "TURN ON", "AF_TP2_SEQ_TRUNK=1": "YOUR DECISION", "AF_GDP_PIPE2=1": "DO NOT USE", "AF_BALANCED_CHUNKS=1": "DO NOT USE", "AF_MOE_EPI_FAST=1": "LEAVE OFF",
                "AF_SESSION_DISK=1": "YOUR DECISION", "AF_DSA_WIDE8=1": "NOT MEASURED YET", "AF_SCRATCH_ARENA": "NOT MEASURED YET", "AF_MOE_EARLY=1": "NOT MEASURED YET"}
        self.assertEqual({k: got[k]["advice"] for k in want}, want)
        self.assertEqual(got["AF_MOE_M128=2"]["quality"][0], ("ok", "PROVEN: the same numbers with it on and off"))
        self.assertTrue(any("inside the full set" in x for x in got["AF_MOE_M128=2"]["speed"]))
        self.assertTrue(got["AF_PROFILE=max"]["whole"])
        self.assertTrue(all(r["what"] for r in got.values()), got)
        self.ab("sheet", *out, "--all", "--html", f"{self.dir}/page.html")
        with open(f"{self.dir}/page.html") as f:
            page = f.read()
        self.assertEqual(page.count("<tr>"), len(got) + 2)
        self.assertIn("<p class=fake>FAKE ENGINE", page)
        self.assertNotRegex(page, r"https?://|<script")

    def test_every_knob_of_the_matrices_has_plain_words(self):
        reg = af_config.load_registry(ab.registry_path(None))
        text = sheet.plain()
        used = {n for f in os.listdir(os.path.join(test_ab.REPO, "arcflash/bench/matrix")) for a in mx.load(f[:-5], reg).arms for n in a.env}
        self.assertEqual(sorted(n for n in used if n.startswith("AF_") and n not in text), [])
        self.assertEqual(sorted(n for n in text if n not in reg and n not in af_config.LAUNCH), [])
        self.assertEqual([k for k, v in text.items() if len(v) > 115 or not v.endswith(".")], [])


if __name__ == "__main__":
    unittest.main()
