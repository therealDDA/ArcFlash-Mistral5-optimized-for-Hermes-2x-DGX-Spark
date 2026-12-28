import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import af_moe_census as c


def lines(rank):
    for i in range(4):
        h = 1536 + (128 if rank == 0 and i % 2 else 0)
        active = 400 if i % 2 else 320
        peak = 25 if i % 2 else 32
        yield f"host {c.TAG} v=1 i={i} t=1000 e=512 h={h} l=1536 tile=128 active={active} peak={peak} " \
              f"slots=10000 c64={active} c128={active} observed={active} ok=1\n"


class Reader(unittest.TestCase):
    def test_pair(self):
        r = c.compare(c.records(lines(0)), c.records(lines(1)), 1000, layers=2, passes=2)
        self.assertEqual(len(r["passes"]), 2)
        for w in r["passes"]:
            self.assertGreater(w["rank0"]["weighted_unique"], 360)
            self.assertEqual(w["rank1"]["weighted_unique"], 360)
            self.assertEqual(w["rank1"]["tiles"], 720)
            self.assertEqual(w["rank0"]["estimated_unique_MB"], w["rank0"]["estimated_tile_MB"])

    def test_corrupt(self):
        line = next(lines(0))
        for x,y in [("i=0","i=1"),("ok=1","ok=0"),("l=1536","l=1"),("peak=32","peak=28"),
                    ("active=320","active=321"),("c64=320","c64=680"),("e=512","e=16"),("observed=320","observed=319"),
                    ("slots=10000","slots=9999"),("t=1000","t=5"),("v=1","v=2"),("i=0","v=1")]:
            with self.subTest(x=x), self.assertRaises(ValueError):
                c.records([line.replace(x,y)])

    def test_missing(self):
        a,b = c.records(lines(0)), c.records(lines(1))
        for kwargs in (dict(rows=800), dict(rows=1000,layers=3), dict(rows=1000,experts=16),
                       dict(rows=1000,layers=2,passes=1)):
            with self.assertRaises(ValueError):
                c.compare(a,b,**kwargs)
        with self.assertRaises(ValueError):
            c.compare(a,b[:3],1000,2)
        b[2]["peak"] += 1
        with self.assertRaises(ValueError):
            c.compare(a,b,1000,2)

    def test_multiple_tiles(self):
        line = f"{c.TAG} v=1 i=0 t=129 e=16 h=1536 l=1536 tile=64 active=10 peak=129 slots=1290 c64=30 c128=20 observed=30 ok=1"
        v = c.traffic(c.records([line]))
        self.assertEqual(v["weighted_unique"], 10)
        self.assertAlmostEqual(v["estimated_tile_MB"], 3*v["estimated_unique_MB"])


if __name__ == "__main__":
    unittest.main()
