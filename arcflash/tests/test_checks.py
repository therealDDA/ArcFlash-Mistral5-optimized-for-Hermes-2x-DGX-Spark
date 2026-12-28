"""The checks that judge correctness: crosstalk, paused, the strict matrix, the stop with session files. Runs with planted faults against the
fake engine. Each fault has to be found and named, and a healthy engine has to pass."""
import json
import os
import shutil
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_ab  # noqa: E402
from test_ab import FakePair, ab, ec, prompts, report, suites  # noqa: E402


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
        self.assertEqual(len(words), 8 + 24 + 8 + 8)
        for k, p in ids.items():
            p = p if isinstance(p, list) else p["ids"]
            self.assertEqual([words[i] for i in p if i in words], [k] if "opener" not in k else [], k)
        a, b = ids["crosstalk/8+prefix/0"], ids["crosstalk/8+prefix/1"]
        self.assertGreaterEqual(next(i for i, (x, y) in enumerate(zip(a, b)) if x != y), suites.COMMON, "the common part comes first")
        (h, w, colour), = ids["crosstalk/8+image/1"]["images"]
        self.assertEqual((h, w, [round(255 * x) for x in colour]), (336, 448, list(prompts.COLOURS["green"])))
        sizes = [len(ids[f"crosstalk/8/{i}"]) for i in range(8)]
        self.assertLess(min(sizes), 30)
        self.assertGreater(max(sizes), 2900)

    def test_words_of_the_suites(self):
        for bad in ("crosstalk prefix", "crosstalk 1", "crosstalk 8 other", "crosstalk 65", "paused c1", "paused 100@3"):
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
        res = self.go("--suites", self.ALL)
        self.assertEqual(res.decision("nothing"), ("PASSED", "only checks were asked for"), self.text)
        got = {r["case"]: (r["asked"], r["right"], r.get("left", 0), len(r.get("wrong", []))) for r, _ in res.talks("nothing")}
        self.assertEqual(got, {"crosstalk/alone": (36, 36, 0, 0), "crosstalk/8": (24, 24, 0, 0), "crosstalk/12": (36, 36, 0, 0), "crosstalk/8+prefix": (24, 24, 0, 0),
                               "crosstalk/8+quit": (16, 16, 8, 0), "crosstalk/8+image": (24, 24, 0, 0), "crosstalk/8+queued": (24, 24, 0, 0)}, self.text)
        self.assertTrue(all(not r["problems"] and not r["disturbed"] for r in res.visits.values()), self.text)
        self.assertGreater(self.entry(res, "nothing", "crosstalk/8+prefix")["cached_tokens"], 2048, "the common part is stored once")
        self.assertIn("crosstalk/8+quit: 16 of 16 replies have their own code word, 8 clients left halfway", self.text)
        self.assertEqual([f for f in os.listdir(suites.SHM) if f.startswith("nc_img_ab_")], [], "the pictures are gone")

    def test_mixed_prompts_are_found(self):
        self.sim(mixed=["AF_NOTHING"])
        res = self.go("--suites", self.ALL)
        what, why = res.decision("nothing")
        self.assertEqual(what, "FAILED", self.text)
        self.assertRegex(why, r"^crosstalk/8: PROMPTS MIXED, \d+ of 24 replies have a wrong code word. The first: burst \d, request \d \(\d+ tokens\) should say \S+ and has the word of request \d$")
        self.assertNotIn("THE CONTROL MIXES PROMPTS", self.text)
        self.assertEqual(self.order(res, "check"), ["base", "base", "nothing", "base"], "the control is asked again before the arm is blamed")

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
        self.sim(mixed=["-AF_ORDERED_UPLOAD"])
        res = self.go("--suites", "crosstalk 8 24 prefix quit", profile="upstream", suites=["exact 100"], arms={"sprint": {"env": {"AF_PROFILE": "sprint"}}})
        self.assertEqual([b[0] for b in FakePair.boots], ["upstream", "upstream", "sprint"])
        self.assertRegex(self.text, r"THE CONTROL MIXES PROMPTS. crosstalk/8: PROMPTS MIXED, \d+ of 24")
        self.assertRegex(" ".join(res.decision("sprint")), r"^PASSED only checks were asked for. The control mixes prompts, this arm does not: \d+ of 24 replies in crosstalk/8$")
        shutil.rmtree(self.out)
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
        shutil.rmtree(self.out)
        self.sim(paused={"nll": 0.0005, "tokens": 5})
        res = self.go()
        self.assertEqual(res.decision("yield")[0], "PASSED", self.text)
        self.assertIn("another reply from token 5 on (not proven either way)", self.text)

    def test_nothing_was_paused(self):
        self.sim(**{"yield": "AF_WIDE"})
        res = self.go()
        self.assertEqual(res.decision("yield"), ("OPEN", "paused/60000 shows nothing, no short request was answered while the prompt was being read"), self.text)

    def test_a_gain_needs_this_check(self):
        self.sim(scale=0, effects={"AF_PREFILL_YIELD": {"prefill": 0.05}})
        res = self.go("--suites", "late 40000", "prefill 40000", "score 3000", "needle 4096")
        self.assertRegex(" ".join(res.decision("yield")), r"^OPEN .*quality was not tested here: paused$")


if __name__ == "__main__":
    unittest.main()
