"""Offline reader against small, hand-computed samples, independent of CUDA."""
import argparse
import io
import pathlib
import sys
import unittest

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


if __name__ == "__main__":
    unittest.main()
