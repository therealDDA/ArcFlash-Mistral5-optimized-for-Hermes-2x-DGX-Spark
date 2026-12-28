"""lib/boot_facts.py: the judgement on both boot logs, and that every message it relies on still exists in src/."""
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "arcflash/lib"))
import boot_facts as B  # noqa: E402

WANT = {"rails": 2, "kv_tokens": 4194304, "slots": 8, "resident_gib": [106.43, 109.26]}


def logs(pages=16384, slots=8):
    with open(os.path.join(HERE, "fixtures/boot.txt")) as f:
        text = f.read()
    out = []
    for r in "01":
        t = text.replace("@RANK@", r).replace("@PAGES@", str(pages)).replace("@TOKENS@", str(pages * 256)).replace("@SLOTS@", str(slots))
        keep = [x[2:] if x.startswith(r + ":") else x for x in t.splitlines() if x[:1] != "#" and not x.startswith("10"[int(r)] + ":")]
        out.append("\n".join(keep) + "\n")
    return out


def judge(a, b, **want):
    return B.judge(B.facts(a), B.facts(b), {**WANT, **want})


class BootFacts(unittest.TestCase):
    def test_good_pair(self):
        a, b = logs()
        self.assertEqual(judge(a, b), ("ready", [], []))
        f = B.facts(a)
        self.assertEqual((f["rails"], f["hcas"], f["kv_tokens"], f["slots"], f["bet1a_n"], f["optc_n"], f["pca_u8"]),
                         (2, ["rocep1s0f0", "roceP2p1s0f0"], 4194304, 8, 5, 47, True))
        self.assertEqual((f["us_11k"], f["rs_ag_gbs"]), (16.1, 21.4))

    def test_waiting(self):
        a, b = logs()
        cut = lambda t: "\n".join(t.splitlines()[:4])
        self.assertEqual(judge(cut(a), b)[:2], ("waiting", ["rank 0"]))
        self.assertEqual(judge("", "")[0], "waiting")
        self.assertEqual(judge(a.replace("[daemon] Listening", "x"), b)[:2], ("waiting", ["engine socket"]))

    def test_failures(self):
        a, b = logs()
        line = next(x for x in a.splitlines() if "Mesh RDMA ACTIVE" in x)
        for text, want in ((a.replace("(2 rails: rocep1s0f0+roceP2p1s0f0", "(1 rail: rocep1s0f0"), "1 rail(s) (rocep1s0f0), expected 2"),
                           (a.replace(line, "[rdma] " + B.SOURCE["nccl_off"]), "RDMA is off"),
                           (a.replace(line, "[rdma] " + B.SOURCE["nccl_selftest"]), "self test failed"),
                           (a.replace(line, ""), "RDMA report is missing"),
                           (a.replace("4194304 tokens", "1638400 tokens"), "1638400 tokens, expected 4194304"),
                           (a.replace("8 concurrent slots (max", "4 concurrent slots (max"), "4 slots, expected 8"),
                           (a + "CUDA error at src/engine.cu:42 (cudaMalloc): out of memory\n", "CUDA error at src/engine.cu:42"),
                           (a + "[af] knob problems: AF_X unknown\n", "rejected a knob"),
                           (a.replace("NemoChonk-Flash-422B (", "NemoChonk-Nano-95B ("), "expected Flash")):
            state, why, _ = judge(text, b)
            self.assertEqual(state, "failed", want)
            self.assertTrue(any(want in w for w in why), (want, why))

    def test_split_pool_reports_tokens(self):
        """A split pool has half the pages with 512 tokens each. The token count is what has to match."""
        a, b = (t.replace("16384 physical pages", "8192 physical pages") for t in logs())
        self.assertEqual(judge(a, b)[0], "ready")

    def test_warnings(self):
        a, b = logs()
        for x, y, want in ((a.replace("11 KiB AR = 16.1", "11 KiB AR = 40.0"), b, "us_11k is 40.0"),
                           (a.replace("RS+AG = 21.4", "RS+AG = 11.0"), b, "all-reduce rate is 11.0"),
                           (a, b.replace("admitted 47 matrices (1.17", "admitted 9 matrices (0.21"), "Option-C shadows differ"),
                           (a.replace("[fitq2] TP=2 scratch alias pool active", "x"), b, "scratch alias pool"),
                           (a.replace("108.46 GiB", "112.0 GiB"), b, "the memory plan says 108.4")):
            state, why, warn = judge(x, y)
            self.assertEqual((state, why), ("ready", []))
            self.assertTrue(any(want in w for w in warn), (want, warn))

    def test_knob_digest(self):
        a, b = logs()
        self.assertEqual(judge(a + "[af] rank 0 digest=aa11 X=1\n", b + "[af] rank 1 digest=aa11 X=1\n")[0], "ready")
        self.assertIn("different ArcFlash knobs", judge(a + "[af] rank 0 digest=aa11\n", b + "[af] rank 1 digest=bb22\n")[1][0])

    def test_messages_exist_in_the_source(self):
        src = ""
        for top in ("src", "include"):
            for d, _, files in os.walk(os.path.join(REPO, top)):
                for n in sorted(files):
                    if n.endswith((".cu", ".cpp", ".h", ".cuh")):
                        with open(os.path.join(d, n), encoding="utf-8", errors="replace") as f:
                            src += f.read()
        src = re.sub(r'"\s*\n\s*"', "", src)            # joined string literals
        for key, text in B.SOURCE.items():
            self.assertIn(text, src, f"{key}: the engine no longer prints this, update lib/boot_facts.py")


if __name__ == "__main__":
    unittest.main()
