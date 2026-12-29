"""Offline reader against small, hand-computed samples, independent of CUDA."""
import argparse
import contextlib
import io
import pathlib
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import af_cycle

# Two rows in the first lane over one block of H=128 and L=1536.
HEADER = "[af-cycle-batch] v=1 id=17 steps=2 dropped=0 mode=2 shape=g0/0,s128/1536\n"
STEP = ("[af-cycle] id=17 i=0 b=2 r=3 graph=7 valid=1 emit=2 catch=0 host_us=80000,52,-1 lanes=m/11/1/0/0/0,z/12/0/0/0/0 "
        "ns=4000000,4010000,76000000,79000000,79900000 waves=2/0/3200000/3930000 "
        "bytes=3440640,3440640,2580480,139712 added=2580480,860160,0,0,0,0 routes=20/20 stats=0/0/0.7/0.33/-1.109/0.21 "
        "overlap_ns=18000000/0/0/0,53000000/16000000/3000000/1000000\n")
FALLBACK = "[af-cycle] id=17 i=1 b=1 r=2 graph=0 valid=0 emit=2 catch=1 host_us=36000,23,45 lanes=c/13/1/1/6/1\n"


class TestReader(unittest.TestCase):
    def test_basic(self):
        bs = list(af_cycle.read(io.StringIO("unrelated\n" + HEADER + "prefix " + STEP + FALLBACK)))
        args = argparse.Namespace(skip=0, min_steps=1, tails=False, calibration=True, rows=True, bw=240.0)
        result = af_cycle.report(bs, args)
        self.assertEqual(len(result["groups"]), 2)
        s = result["groups"]["mode2/B2"]
        self.assertAlmostEqual(s["fused_outside_ms"], 0.1)
        self.assertAlmostEqual(s["fused_split_ms"], 0.01)
        self.assertAlmostEqual(s["fused_added_mb"][1], 0.86016)
        self.assertAlmostEqual(s["fused_mtp_ms"], 3.2)
        self.assertAlmostEqual(s["fused_decisions_ms"], 0.07)
        self.assertAlmostEqual(s["smqa_exposed_ms"], 3.0)
        self.assertAlmostEqual(s["calibration"]["d1/q3"]["survived"], 0)
        args.tails = True
        result = af_cycle.report(bs, args)
        self.assertEqual(result["groups"]["mode2/B1"]["c"]["accepted"], 1)
        args.skip = 1
        self.assertNotIn("mode2/B2", af_cycle.report(bs, args)["groups"])

    def test_copy_only(self):
        # The extra ten experts are first needed by depth 6 of lane 1 (code 6*7).
        raw = ("[af-cycle] id=17 i=0 b=2 r=14 graph=7 valid=1 emit=2 catch=2 host_us=80000,52,-1 "
               "lanes=c/11/6/0/12/0,c/12/6/0/12/0 draft_mask=0 "
               "ns=4000000,4010000,76000000,79000000,79900000 waves=- "
               "bytes=3440640,3440640,1720320,139712 added=1720320,0,0,0,0,0,1720320 "
               "first=42/1720320 routes=20/20 stats=- overlap_ns=18000000/0/0/0,53000000/16000000/3000000/1000000\n")
        def parse(row):
            return list(af_cycle.read(io.StringIO(HEADER + row + FALLBACK)))[0]["steps"][0]
        x = parse(raw)
        self.assertEqual(x["waves"], [])
        self.assertEqual(x["mtp_ms"], 0)
        self.assertEqual(af_cycle.prefix_bytes(x, [6, 5]), 1720320)
        self.assertEqual(af_cycle.prefix_bytes(x, [5, 6]), 3440640)
        for bad in (raw.replace("draft_mask=0", "draft_mask=1"), raw.replace("draft_mask=0 ", ""),
                    raw.replace("first=42/", "first=49/"), raw.replace("waves=-", "waves=2/0/1/2")):
            with self.assertRaises(ValueError):
                parse(bad)

    def test_join_busy_interval(self):
        x = {"slot": 2, "pos": 982}
        step = dict(i=0, b=1, emit=2, lanes=[x])
        one = dict(id=1, steps=[step], dropped=0)
        two = dict(id=2, steps=[step, dict(b=2, emit=3, lanes=[dict(x, pos=984), {"slot": 5, "pos": 985}])], dropped=0)
        code = dict(id=4, steps=[dict(step, lanes=[dict(x, pos=1020)])], dropped=0)
        a = dict(case="decode/c2", prompt_tokens=1967, generated_tokens=7, rep=0, mtp=dict(cycles=3))
        b = dict(case="decode/c1+program", prompt_tokens=1020, generated_tokens=3, rep=1, mtp=dict(cycles=1))
        runs = dict(runs=[a, b, dict(case="exact")])
        result = af_cycle.join_visit([one, two, code], runs)
        self.assertEqual([(r["id"], r["case"]) for r in result], [(2, a["case"]), (4, b["case"])])
        for bad in ([two], [two, two, code], [code, two], [dict(two, dropped=2), code]):
            with self.assertRaises(ValueError):
                af_cycle.join_visit(bad, runs)

    def test_invalid(self):
        valid = HEADER + STEP + FALLBACK
        for old, new in (("id=17 i=1", "id=16 i=1"), ("i=1", "i=2"), ("r=3", "r=2"), ("4000000,", "5000000,"),
                         ("20/20", "21/21"), ("valid=1", "valid=0"), ("860160", "860161"), ("0.33", "nan"),
                         ("0.21", "2.1"), ("steps=2", "steps=3"), ("s128", "s256"), ("v=1", "v=2"), (HEADER, "")):
            with self.subTest(key=old), self.assertRaises(ValueError):
                list(af_cycle.read(io.StringIO(valid.replace(old, new))))

    def test_lane_history(self):
        s = HEADER + STEP.replace(" ns=", " prior=0/0.6/0.4/0.2/0.1/0.05,5/0.7/0.5/0.3/0.1/0.02 ns=").replace(
            "0.21 ", "0.21/1.72 ") + FALLBACK.replace("lanes=c", "lanes=h")
        b = next(af_cycle.read(io.StringIO(s)))
        self.assertEqual(b["steps"][0]["lanes"][1]["slot"], 5)
        self.assertEqual(b["steps"][0]["lanes"][1]["ema"][1], 0.5)
        self.assertEqual(b["steps"][0]["entropy"][(0, 0)], 1.72)
        self.assertEqual(b["steps"][1]["lanes"][0]["kind"], "h")
        for old, new in ((",5/0.7", ",0/0.7"), ("0.02 ", "1.2 "), ("1.72 ", "nan "),
                         ("mode=2", "mode=1"), ("18000000/", "-1/"), ("0,53000000", "0/53000000")):
            with self.subTest(key=old), self.assertRaises(ValueError):
                list(af_cycle.read(io.StringIO(s.replace(old, new))))

    def test_unused_and_predictable_confidence(self):
        data = HEADER + STEP.replace(" stats=", " unused=1/0.15/0.12/-2.1203/2.54 stats=") + FALLBACK
        row = next(af_cycle.read(io.StringIO(data)))["steps"][0]
        self.assertEqual(row["unused"][1][3], 2.54)
        self.assertEqual(af_cycle.summary([row], 240)["k0_skipped_verifications"], 1)
        self.assertEqual(af_cycle.calibration([row])["d1/q3"]["n"], 1)
        for bad in ("0/0.15", "1/nan", "-1/0.15", "2/0.15"):
            with self.assertRaises(ValueError):
                list(af_cycle.read(io.StringIO(data.replace("1/0.15", bad))))
        row["lanes"][0].update(slot=4, ema=[0.5, 0.3], tau=2, a=1, k=2, stop=1)
        row["stats"][0, 1] = (0.93, 0.82, -0.2, 0.6)
        result = af_cycle.calibration([row])
        for key in ("prev_q3", "prev_pmax7", "prior3", "slot4", "q8"):
            cell = result["d2/" + key]
            self.assertEqual((cell["survived"], cell["emitted"]), (1, 0))

    def test_reprice(self):
        s = HEADER + STEP.replace(" ns=", " verify=0/0.6/0.01,0/0.6/0.01 ns=").replace(
            " routes=", " first=1/860160 routes=") + FALLBACK
        row = next(af_cycle.read(io.StringIO(s)))["steps"][0]
        self.assertEqual(af_cycle.prefix_bytes(row, [0, 0]), 2580480)
        self.assertEqual(af_cycle.prefix_bytes(row, [1, 0]), 3440640)
        with self.assertRaises(ValueError):
            af_cycle.prefix_bytes(row, [1, 1])
        for old, new in (("1/860160", "1/3"), ("1/860160", "5/860160"), ("1/860160", "1/430080,1/430080"),
                         ("verify=0/0.6", "verify=2/0.6"), ("verify=0/0.6", "verify=0/nan"), ("first=1/", "first=0/")):
            with self.subTest(key=old), self.assertRaises(ValueError):
                list(af_cycle.read(io.StringIO(s.replace(old, new))))
        mixed = dict(b=2, lanes=[dict(k=2),dict(k=2)], added=[100, 30, 30, 0, 0, 0],
                     first={(1, 2): 30, (0, 2): 20, (2, 0): 10})
        self.assertEqual(af_cycle.prefix_bytes(mixed, [0, 2]), 150)
        self.assertEqual(af_cycle.prefix_bytes(mixed, [1, 2]), 150)
        self.assertEqual(af_cycle.prefix_bytes(mixed, [2, 1]), 140)
        self.assertEqual(af_cycle.prefix_bytes(mixed, [2, 2]), 160)
        self.assertEqual(af_cycle.prefix_bytes(dict(b=1, lanes=[dict(k=2)], added=[10, 4, 3]), [1]), 14)

    def test_unsplit(self):
        f = HEADER + STEP.replace("ns=4000000,", "ns=0,") + FALLBACK
        row = next(af_cycle.read(io.StringIO(f)))["steps"][0]
        self.assertAlmostEqual(row["draft_ms"], 4.01)
        self.assertEqual(row["split_ms"], 0.0)


ROOT2 = HEADER.replace("v=1", "v=2 fused=1 epoch_us=100,200")
CMD = STEP.replace("i=0", "i=1 f=1").replace(" ns=", " routed_ns=70000000/1 unsplit_join_ns=0,0 ns=")
FALL = FALLBACK.replace("i=1", "i=0 f=0")
MASTER = ROOT2 + FALL + CMD
WORKER = (ROOT2.replace("cycle-batch", "cycle-peer-batch").replace("steps=2", "steps=1") +
          "[af-cycle-peer] id=17 f=1 b=2 r=3 graph=7 valid=1 ns=3990000,4000000,75000000,78000000,79000000 "
          "waves=2/0/3200000/3930000 routed_ns=69900000/1\n")


class Paired(unittest.TestCase):
    def paired(self, a=MASTER, b=WORKER, issues=None):
        return af_cycle.join_peer(list(af_cycle.read(io.StringIO(a), issues=issues)),
                                  list(af_cycle.read(io.StringIO(b), peer=True, issues=issues)), issues=issues)

    def test_fallback_before_fused(self):
        paired = self.paired()
        xs = paired[0]["steps"]
        self.assertEqual(xs[0]["f"], 0)
        self.assertNotIn("peer", xs[0])
        self.assertEqual(xs[1]["peer"]["f"], 1)
        s = af_cycle.summary(xs, 240)
        self.assertEqual(s["fused"], 1)
        self.assertEqual(s["paired"], 1)
        self.assertAlmostEqual(s["fused_core_ms"], 80.052)
        self.assertAlmostEqual(s["duration_delta_0_minus_1"]["trunk_ms"]["median_ms"], .99)
        self.assertAlmostEqual(s["routed_gaps"][0]["median_ms"], 70)
        self.assertAlmostEqual(s["peer_routed_gaps"][0]["median_ms"], 69.9)
        self.assertEqual(s["split_rows"], {"3": 1})
        self.assertEqual(s["outside_by_previous_catch"]["positive"]["n"], 1)
        self.assertEqual(s["depth_histogram"], {"0": 1, "1": 2})

    def test_worker_empty(self):
        b = FALLBACK.replace("i=1", "i=0 f=0")
        a = ROOT2.replace("steps=2", "steps=1").replace("fused=1", "fused=0") + b
        w = WORKER.splitlines()[0].replace("steps=1", "steps=0").replace("fused=1", "fused=0")
        self.assertEqual(len(self.paired(a, w)), 1)

    def test_shard_and_metadata(self):
        # One 128-wide block goes to the lower rank if full H has odd tile count.
        a = next(af_cycle.read(io.StringIO(MASTER)))
        b = next(af_cycle.read(io.StringIO(WORKER), peer=True))
        a["shape"][1] = ("s", 256, 1536)
        self.assertEqual(len(af_cycle.join_peer([a], [b])), 1)
        for key, bad in (("f=1 ", "f=2 "), ("r=3", "r=4"), ("b=2 ", "b=3 "), ("graph=7", "graph=6"),
                         ("s128", "s256"), ("0/1\n", "0/0\n"), ("69900000", "99900000"),
                         ("v=2", "v=3"), ("steps=1", "steps=2"), ("valid=1", "valid=0")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.paired(b=WORKER.replace(key, bad))
        with self.assertRaises(ValueError):
            self.paired(a=MASTER.replace("f=0", "f=1"))
        with self.assertRaises(ValueError):
            self.paired(a=MASTER.replace("dropped=0", "dropped=2"))
        with self.assertRaises(ValueError):
            self.paired(b="")

    def test_skip_bad_gpu_keep_host_counters(self):
        for old, replacement in (("valid=1", "valid=0"), ("70000000", "99999999"), ("0.33", "nan")):
            issues = []
            bs = self.paired(a=MASTER.replace(old, replacement), issues=issues)
            self.assertEqual(len(issues), 1)
            self.assertTrue(issues[0]["reason"])
            self.assertEqual(issues[0]["r"], "3")
            self.assertEqual(issues[0]["k"], ["1", "0"])
            self.assertEqual(sum(x["emit"] for x in bs[0]["steps"]), 4)
            self.assertTrue(bs[0]["steps"][1]["rejected"])
            args = argparse.Namespace(skip=0, min_steps=1, tails=True, calibration=False, rows=False, bw=240)
            self.assertEqual(list(af_cycle.report(bs, args)["groups"]), ["mode2/B1"])
        issues = []
        xs = self.paired(b=WORKER.replace("r=3", "r=4"), issues=issues)[0]["steps"]
        self.assertTrue(xs[1]["rejected"])
        self.assertEqual(issues[0]["k"], [1, 0])

    def test_resync_and_visit(self):
        # Retain the next independent interval and do not relabel ambiguous repetitions.
        issues = []
        logs = ROOT2 + FALL + MASTER.replace("id=17", "id=18")
        bs = list(af_cycle.read(io.StringIO(logs), issues=issues))
        self.assertEqual([b["id"] for b in bs], [18])
        self.assertIn("truncated", issues[0]["reason"])
        case = dict(case="decode/c1", rep=1, prompt_tokens=12, generated_tokens=4, mtp={"cycles": 2})
        run = dict(id=5, steps=[dict(lanes=[dict(slot=0, pos=12)], emit=3, b=2)], dropped=0)
        wrong = dict(case, prompt_tokens=13)
        got = af_cycle.join_visit([run], dict(runs=[wrong, case]), issues=issues)
        self.assertEqual([x["id"] for x in got], [5])
        self.assertEqual(af_cycle.join_visit([run], dict(runs=[case, case]), issues=issues), [])

    def test_outliers(self):
        p = af_cycle.robust([2, 2, 2, 2, 110])
        self.assertEqual((p["median_ms"], p["outliers"]), (2, 1))
        self.assertEqual(af_cycle.robust([0, 0, 0, 0, .0001])["outliers"], 0)
        self.assertEqual(af_cycle.robust([0, 0, 0, 100])["outliers"], 0)

    def test_overflow_loses_the_interval_once(self):
        bad = ROOT2.replace("steps=2 dropped=0", "steps=2048 dropped=37") + FALL*2048
        issues = []
        batches = list(af_cycle.read(io.StringIO(bad + MASTER.replace("id=17", "id=20")), issues=issues))
        self.assertEqual([b["id"] for b in batches], [20])
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["lost_steps"], 2085)
        self.assertIn("overflow", issues[0]["reason"])
        with self.assertRaisesRegex(ValueError, "overflow"):
            list(af_cycle.read(io.StringIO(bad)))

    def test_per_rep_and_removed(self):
        first = self.paired()[0]
        first.update(case="decode/c2", rep=0)
        second = self.paired()[0]
        second.update(case="decode/c2", rep=1, id=18, steps=second["steps"][1:])
        args = argparse.Namespace(skip=0, min_steps=2, tails=True, calibration=False, rows=False, bw=240)
        result = af_cycle.report([first, second], args)
        a, b = result["batches"]
        self.assertAlmostEqual(a["median_core_ms"], (36.023 + 80.052)/2)
        self.assertEqual(a["median_sync_ms"], 58)
        self.assertAlmostEqual(a["median_post_ms"], .0375)
        self.assertEqual((b["eligible"], b["removed"], b["median_core_ms"]), (1, "--min-steps 2", None))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            af_cycle.table(dict(result, rejected=[]))
        self.assertIn("rep=0 B=2 n=2", output.getvalue())
        self.assertIn("rep=1 B=2 removed by --min-steps 2", output.getvalue())

    def test_overflow_on_either_rank(self):
        for root, worker, lost in ((1, 0, 3), (0, 1, 2), (1, 1, 3)):
            errors = []
            data = {"main": MASTER.replace("dropped=0", f"dropped={root}") + MASTER.replace("id=17", "id=18"),
                    "worker": WORKER.replace("dropped=0", f"dropped={worker}") + WORKER.replace("id=17", "id=18")}
            with patch("builtins.open", side_effect=lambda name, **kw: io.StringIO(data[name])):
                batches = af_cycle.load_file("main", peer="worker", issues=errors)
            self.assertEqual([b["id"] for b in batches], [18])
            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0]["lost_steps"], lost)

    def test_sync_envelope(self):
        issues = []
        bad = MASTER.replace("80000,52", "78000,52")
        xs = self.paired(a=bad, issues=issues)[0]["steps"]
        self.assertEqual(len(issues), 1)
        self.assertIn("exceeds host sync", xs[1]["rejected"])
        with self.assertRaisesRegex(ValueError, "exceeds host sync"):
            self.paired(a=bad)
        self.paired(a=MASTER.replace("80000,52", "79899,52"))


if __name__ == "__main__":
    unittest.main()
